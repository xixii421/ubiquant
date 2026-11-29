#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float4 load_f4_cs(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 load_f4_ca(const float4* ptr) {
    return __ldg(ptr);
}

// ============================================================================
// Specialized Kernel 1: K=4, S=4, P=2, dil=1, D % 4 == 0, D <= 1024
// Zero overlap in H, W, D! Aligned float4 loads, register-only accumulation,
// single warp-shuffle + tiny warp-boundary exchange at the end.
// ============================================================================
template <int W_PER_CTA>
__global__ void maxpool3d_k4_s4_p2_d1_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W, int D,
    int Ho, int Wo, int Do
) {
    const int d4 = D >> 2; // 256 for D=1024
    const int tid = threadIdx.x;
    const int h_o = blockIdx.y;
    const int w_o_base = blockIdx.x * W_PER_CTA;

    __shared__ float warp_tail[32]; // max 32 warps

    const int h_start = h_o * 4 - 2;
    const int h_lo = (h_start < 0) ? 0 : h_start;
    const int h_hi = (h_start + 4 > H) ? H : (h_start + 4);

    #pragma unroll 1
    for (int wi = 0; wi < W_PER_CTA; ++wi) {
        const int w_o = w_o_base + wi;
        if (w_o >= Wo) break;

        const int w_start = w_o * 4 - 2;
        const int w_lo = (w_start < 0) ? 0 : w_start;
        const int w_hi = (w_start + 4 > W) ? W : (w_start + 4);

        float acc_hi = -INFINITY;
        float acc_lo = -INFINITY;

        if (tid < d4) {
            for (int h = h_lo; h < h_hi; ++h) {
                const size_t h_off = (size_t)h * (size_t)W;
                for (int w = w_lo; w < w_hi; ++w) {
                    const float4* row4 = reinterpret_cast<const float4*>(input + (h_off + (size_t)w) * (size_t)D);
                    float4 v = load_f4_cs(row4 + tid);
                    acc_hi = fmaxf(acc_hi, fmaxf(v.x, v.y));
                    acc_lo = fmaxf(acc_lo, fmaxf(v.z, v.w));
                }
            }
        }

        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 31) {
            warp_tail[warp] = acc_lo;
        }
        float prev_lo = __shfl_up_sync(0xffffffffu, acc_lo, 1);
        __syncthreads();

        if (lane == 0) {
            prev_lo = (warp == 0) ? -INFINITY : warp_tail[warp - 1];
        }

        float* out_row = output + ((size_t)h_o * (size_t)Wo + (size_t)w_o) * (size_t)Do;
        if (tid < d4) {
            out_row[tid] = fmaxf(prev_lo, acc_hi);
            if (tid == d4 - 1 && d4 < Do) {
                out_row[d4] = acc_lo;
            }
        }
        if (wi + 1 < W_PER_CTA) __syncthreads();
    }
}

// ============================================================================
// Specialized Kernel 2: K=7, S=3, P=3, dil=1, D == 1024 (Do == 342)
// Single-pass fused H-streaming separable kernel using Block-of-3 decomposition!
// - Zero D-halo (entire 1024-float row loaded by 256 threads via aligned float4)
// - W-streaming in 2 registers (B_w_prev, B_w_curr)
// - H-streaming in 2 SMEM buffers (B_h_prev, B_h_curr) of size TW x 342
// ============================================================================
template <int TW>
__global__ void maxpool3d_k7_s3_p3_d1_1024_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 1024;
    constexpr int Do = 342;
    const int tid = threadIdx.x; // 0..351 (11 warps)

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    // Partition Ho evenly across h_chunks
    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    extern __shared__ float smem[];
    // Layout:
    // smem_row: 1030 floats (3 padding left + 1024 data + 3 padding right)
    // B_h_prev: TW * 344 floats
    // B_h_curr: TW * 344 floats
    constexpr int DO_STRIDE = 344;
    float* smem_row = smem;
    float* B_h_prev = smem_row + 1032;
    float* B_h_curr = B_h_prev + TW * DO_STRIDE;

    // Init padding on smem_row once
    if (tid < 3) {
        smem_row[tid] = -INFINITY;
        smem_row[3 + D + tid] = -INFINITY;
    }

    // Init B_h_curr to -INFINITY (represents B_h[h0 - 1] when h0 == 0)
    if (tid < Do) {
        #pragma unroll
        for (int wi = 0; wi < TW; ++wi) {
            B_h_prev[wi * DO_STRIDE + tid] = -INFINITY;
            B_h_curr[wi * DO_STRIDE + tid] = -INFINITY;
        }
    }
    __syncthreads();

    auto compute_dmax_for_row = [&](int h_in, int w_in) -> float {
        if (tid < 256) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)h_in * (size_t)W + (size_t)w_in) * (size_t)D);
            float4 v = load_f4_ca(row4 + tid);
            int base = 3 + (tid << 2);
            smem_row[base + 0] = v.x;
            smem_row[base + 1] = v.y;
            smem_row[base + 2] = v.z;
            smem_row[base + 3] = v.w;
        }
        __syncthreads();
        float dm = -INFINITY;
        if (tid < Do) {
            // Window for d_out=tid is [3*tid - 3, ..., 3*tid + 3], shifted by +3 => [3*tid .. 3*tid + 6]
            int b = tid * 3;
            float v0 = smem_row[b + 0];
            float v1 = smem_row[b + 1];
            float v2 = smem_row[b + 2];
            float v3 = smem_row[b + 3];
            float v4 = smem_row[b + 4];
            float v5 = smem_row[b + 5];
            float v6 = smem_row[b + 6];
            dm = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), v6));
        }
        __syncthreads();
        return dm;
    };

    // Process one h_in plane across all w_out in [w0, w1)
    // mode == 0: q_h start (emit h_out = emit_h if emit_h >= 0, shift B_h_prev=B_h_curr, B_h_curr=p)
    // mode == 1: accumulate into B_h_curr
    // mode == 2: final emit only (q_h == h1)
    auto process_plane = [&](int h_in, int mode, int emit_h) {
        const bool h_valid = ((unsigned)h_in < (unsigned)H);
        float B_w_prev = -INFINITY;
        float B_w_curr = -INFINITY;

        if (!h_valid) {
            if (tid < Do) {
                if (mode == 0) {
                    for (int wi = 0; wi < tw_act; ++wi) {
                        int idx = wi * DO_STRIDE + tid;
                        float bp = B_h_prev[idx];
                        float bc = B_h_curr[idx];
                        if (emit_h >= 0) {
                            output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] = fmaxf(bp, bc);
                        }
                        B_h_prev[idx] = bc;
                        B_h_curr[idx] = -INFINITY;
                    }
                } else if (mode == 2) {
                    for (int wi = 0; wi < tw_act; ++wi) {
                        int idx = wi * DO_STRIDE + tid;
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] = fmaxf(B_h_prev[idx], B_h_curr[idx]);
                    }
                }
            }
            return;
        }

        for (int q_w = w0 - 1; q_w <= w1; ++q_w) {
            int r0 = q_w * 3;
            float d0 = ((unsigned)r0 < (unsigned)W) ? compute_dmax_for_row(h_in, r0) : -INFINITY;

            if (q_w >= w0 + 1) {
                int wi = q_w - 1 - w0;
                if (tid < Do) {
                    float p2d = fmaxf(fmaxf(B_w_prev, B_w_curr), d0);
                    int idx = wi * DO_STRIDE + tid;
                    if (mode == 0) {
                        float bp = B_h_prev[idx];
                        float bc = B_h_curr[idx];
                        if (emit_h >= 0) {
                            output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                                fmaxf(fmaxf(bp, bc), p2d);
                        }
                        B_h_prev[idx] = bc;
                        B_h_curr[idx] = p2d;
                    } else if (mode == 1) {
                        B_h_curr[idx] = fmaxf(B_h_curr[idx], p2d);
                    } else {
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                            fmaxf(fmaxf(B_h_prev[idx], B_h_curr[idx]), p2d);
                    }
                }
            }

            if (q_w == w1) break;

            B_w_prev = B_w_curr;
            B_w_curr = d0;
            int r1 = r0 + 1;
            if ((unsigned)r1 < (unsigned)W) {
                float d1 = compute_dmax_for_row(h_in, r1);
                B_w_curr = fmaxf(B_w_curr, d1);
            }
            int r2 = r0 + 2;
            if ((unsigned)r2 < (unsigned)W) {
                float d2 = compute_dmax_for_row(h_in, r2);
                B_w_curr = fmaxf(B_w_curr, d2);
            }
        }
    };

    for (int q_h = h0 - 1; q_h <= h1; ++q_h) {
        int p0 = q_h * 3;
        if (q_h == h1) {
            process_plane(p0, 2, h1 - 1);
            break;
        }
        int emit_h = (q_h >= h0 + 1) ? (q_h - 1) : -1;
        process_plane(p0, 0, emit_h);
        if ((unsigned)(p0 + 1) < (unsigned)H) process_plane(p0 + 1, 1, -1);
        if ((unsigned)(p0 + 2) < (unsigned)H) process_plane(p0 + 2, 1, -1);
    }
}

// ============================================================================
// Specialized Kernel 3: K=5, S=2, P=2, dil=2, D == 1024 (Do == 511)
// Skips ALL odd H planes and ALL odd W rows (4x input traffic reduction!).
// Effective subgrid: 512 x 512 x 512 with K=5, S=1, P_left=1, P_right=2.
// Split D into 2 tiles (TD = 256), 256 threads per CTA.
// ============================================================================
template <int TW>
__global__ void maxpool3d_k5_s2_p2_d2_1024_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 1024;
    constexpr int Do = 511;
    constexpr int TD = 256;
    const int UH = (H + 1) >> 1; // 512
    const int UW = (W + 1) >> 1; // 512
    const int UD = 512;

    const int tid = threadIdx.x; // 0..255
    const int d_tile = blockIdx.x; // 0 or 1
    const int d0 = d_tile * TD;
    const int d_act = (d0 + TD <= Do) ? TD : (Do - d0);

    const int w0 = blockIdx.y * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.z) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.z + 1)) / h_chunks;
    if (h0 >= h1) return;

    extern __shared__ float smem[];
    // smem_e: 264 floats (covers u_d in [d0 - 1, d0 + TD + 2] => 260 floats)
    // ring: 4 * TW * TD floats
    float* smem_e = smem;
    float* ring = smem + 264;

    // For d_out = d0 + tid, needed u_d are [d0 + tid - 1, ..., d0 + tid + 3]
    // Shift by -(d0 - 1): smem_e[idx] stores u_d = d0 - 1 + idx, for idx in [0, 260)
    // Even indices u_d map to float index 2*u_d, which in float4 is f4_idx = u_d >> 1, lane (u_d & 1 ? z : x)
    // Wait: d0 is 0 or 256 (even!). So d0 - 1 is -1 or 255 (odd!).
    // Load 132 float4s covering u_d in [d0 - 2, d0 + 261]:
    // Specifically f4_start = (d0 == 0) ? 0 : 127; (u_d = 2*f4_start .. 2*f4_start + 1)
    const int f4_start = (d0 == 0) ? 0 : 127;
    const int f4_count = (d0 == 0) ? 130 : 129; // covers up to u_d = 259 (for d0=0) or u_d = 511 (for d0=256)

    auto compute_dmax_for_row = [&](int u_h, int u_w) -> float {
        if (tid < f4_count) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)(u_h << 1) * (size_t)W + (size_t)(u_w << 1)) * (size_t)D);
            float4 v = load_f4_ca(row4 + f4_start + tid);
            int u0 = (f4_start + tid) << 1;
            int s0 = u0 - (d0 - 1);
            if ((unsigned)s0 < 260u) smem_e[s0] = v.x;
            if ((unsigned)(s0 + 1) < 260u) smem_e[s0 + 1] = v.z;
        }
        if (tid < 4) {
            if (d0 == 0 && tid == 0) smem_e[0] = -INFINITY; // u_d = -1
            if (d0 > 0) {
                // u_d = 512, 513, 514 map to s = 512 - 255 = 257, 258, 259
                int s = (UD - (d0 - 1)) + tid;
                if (s < 260) smem_e[s] = -INFINITY;
            }
        }
        __syncthreads();
        float dm = -INFINITY;
        if (tid < d_act) {
            float a = smem_e[tid + 0];
            float b = smem_e[tid + 1];
            float c = smem_e[tid + 2];
            float d = smem_e[tid + 3];
            float e = smem_e[tid + 4];
            dm = fmaxf(fmaxf(fmaxf(a, b), fmaxf(c, d)), e);
        }
        __syncthreads();
        return dm;
    };

    const int u_h_start = h0 - 1;
    const int u_h_end = h1 + 2; // inclusive: last h_out is h1-1, needs u_h = (h1-1)+3 = h1+2

    for (int u_h = u_h_start; u_h <= u_h_end; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const int slot = (u_h - u_h_start) & 3;
        const bool do_emit = (u_h >= h0 + 3);
        const int emit_h = u_h - 3;

        if (!h_valid) {
            if (tid < d_act) {
                for (int wi = 0; wi < tw_act; ++wi) {
                    int base = wi * TD + tid;
                    if (do_emit) {
                        float r0 = ring[0 * TW * TD + base];
                        float r1 = ring[1 * TW * TD + base];
                        float r2 = ring[2 * TW * TD + base];
                        float r3 = ring[3 * TW * TD + base];
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + (d0 + tid)] =
                            fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
                    }
                    ring[slot * TW * TD + base] = -INFINITY;
                }
            }
            continue;
        }

        // Stream W across u_w in [w0 - 1, w1 + 2]
        float w_r0 = -INFINITY, w_r1 = -INFINITY, w_r2 = -INFINITY, w_r3 = -INFINITY;
        const int u_w_start = w0 - 1;
        const int u_w_end = w1 + 2;

        for (int u_w = u_w_start; u_w <= u_w_end; ++u_w) {
            float cur = ((unsigned)u_w < (unsigned)UW) ? compute_dmax_for_row(u_h, u_w) : -INFINITY;
            if (u_w >= w0 + 3) {
                int wi = u_w - 3 - w0;
                if (tid < d_act) {
                    float p2d = fmaxf(fmaxf(fmaxf(w_r0, w_r1), fmaxf(w_r2, w_r3)), cur);
                    int base = wi * TD + tid;
                    if (do_emit) {
                        float r0 = ring[0 * TW * TD + base];
                        float r1 = ring[1 * TW * TD + base];
                        float r2 = ring[2 * TW * TD + base];
                        float r3 = ring[3 * TW * TD + base];
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + (d0 + tid)] =
                            fmaxf(fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)), p2d);
                    }
                    ring[slot * TW * TD + base] = p2d;
                }
            }
            w_r0 = w_r1;
            w_r1 = w_r2;
            w_r2 = w_r3;
            w_r3 = cur;
        }
    }
}

// ============================================================================
// Specialized Kernel 4: K=3, S=2, P=1, dil=1, D == 512 (Do == 256)
// Single-pass fused H-streaming separable kernel!
// 128 threads load entire 512-float row via float4 (2 d_out per thread).
// Zero SMEM for D (warp shuffle), zero SMEM for W (1 reg), 16 KB SMEM (or regs) for H!
// ============================================================================
template <int TW>
__global__ void maxpool3d_k3_s2_p1_d1_512_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 512;
    constexpr int Do = 256;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float warp_last[4];

    // Keep H previous odd plane directly in registers! (TW * 2 floats = 32 regs for TW=16)
    float prev_h0[TW];
    float prev_h1[TW];
    #pragma unroll
    for (int wi = 0; wi < TW; ++wi) {
        prev_h0[wi] = -INFINITY;
        prev_h1[wi] = -INFINITY;
    }

    auto load_dmax_pair = [&](int h_in, int w_in, float& out0, float& out1) {
        const float4* row4 = reinterpret_cast<const float4*>(
            input + ((size_t)h_in * (size_t)W + (size_t)w_in) * (size_t)D);
        float4 v = load_f4_ca(row4 + tid);
        if (lane == 31) warp_last[warp] = v.w;
        float prev_w = __shfl_up_sync(0xffffffffu, v.w, 1);
        __syncthreads();
        if (lane == 0) {
            prev_w = (warp == 0) ? -INFINITY : warp_last[warp - 1];
        }
        // d_out = 2*tid: [4*tid - 1, 4*tid, 4*tid + 1]
        // d_out = 2*tid + 1: [4*tid + 1, 4*tid + 2, 4*tid + 3]
        out0 = fmaxf(prev_w, fmaxf(v.x, v.y));
        out1 = fmaxf(v.y, fmaxf(v.z, v.w));
        __syncthreads();
    };

    auto compute_plane_into = [&](int h_in, float dst0[TW], float dst1[TW]) {
        if ((unsigned)h_in >= (unsigned)H) {
            #pragma unroll
            for (int wi = 0; wi < TW; ++wi) {
                dst0[wi] = -INFINITY;
                dst1[wi] = -INFINITY;
            }
            return;
        }
        float prev_w0 = -INFINITY, prev_w1 = -INFINITY;
        int w_pre = w0 * 2 - 1;
        if ((unsigned)w_pre < (unsigned)W) {
            load_dmax_pair(h_in, w_pre, prev_w0, prev_w1);
        }
        for (int wi = 0; wi < tw_act; ++wi) {
            int r0 = (w0 + wi) * 2;
            int r1 = r0 + 1;
            float a0 = -INFINITY, a1 = -INFINITY;
            float b0 = -INFINITY, b1 = -INFINITY;
            if ((unsigned)r0 < (unsigned)W) load_dmax_pair(h_in, r0, a0, a1);
            if ((unsigned)r1 < (unsigned)W) load_dmax_pair(h_in, r1, b0, b1);
            dst0[wi] = fmaxf(prev_w0, fmaxf(a0, b0));
            dst1[wi] = fmaxf(prev_w1, fmaxf(a1, b1));
            prev_w0 = b0;
            prev_w1 = b1;
        }
    };

    // Prime prev_h from plane 2*h0 - 1
    int h_pre = h0 * 2 - 1;
    if ((unsigned)h_pre < (unsigned)H) {
        compute_plane_into(h_pre, prev_h0, prev_h1);
    }

    float cur0[TW], cur1[TW], nxt0[TW], nxt1[TW];
    for (int h_o = h0; h_o < h1; ++h_o) {
        int p0 = h_o * 2;
        int p1 = p0 + 1;
        compute_plane_into(p0, cur0, cur1);
        compute_plane_into(p1, nxt0, nxt1);

        for (int wi = 0; wi < tw_act; ++wi) {
            float res0 = fmaxf(prev_h0[wi], fmaxf(cur0[wi], nxt0[wi]));
            float res1 = fmaxf(prev_h1[wi], fmaxf(cur1[wi], nxt1[wi]));
            float2* out2 = reinterpret_cast<float2*>(
                output + ((size_t)h_o * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do);
            out2[tid] = make_float2(res0, res1);
            prev_h0[wi] = nxt0[wi];
            prev_h1[wi] = nxt1[wi];
        }
    }
}

// ============================================================================
// Specialized Kernel 5: K=3, S=3, P=1, dil=3, D == 512 (Do == 170)
// Skips 8/9 of all input rows! Only indices 3*u + 2 are ever read.
// ============================================================================
template <int TW>
__global__ void maxpool3d_k3_s3_p1_d3_512_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 512;
    constexpr int Do = 170;
    const int UH = (H >= 3) ? ((H - 3) / 3 + 1) : 0; // 170 for H=512
    const int UW = (W >= 3) ? ((W - 3) / 3 + 1) : 0; // 170 for W=512

    const int tid = threadIdx.x; // 0..191 (6 warps)
    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float smem_row[D];
    // For K=3, S'=1 on u = 0..169: window for out is [out - 1, out, out + 1]
    // Wait: h_in = 3*h_o + 3*m - 1 = 3*(h_o + m - 1) + 2 => u in [h_o - 1, h_o, h_o + 1]!
    float r0[TW], r1[TW];
    #pragma unroll
    for (int wi = 0; wi < TW; ++wi) {
        r0[wi] = -INFINITY;
        r1[wi] = -INFINITY;
    }

    auto compute_dmax_for_row = [&](int u_h, int u_w) -> float {
        if (tid < 128) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)(3 * u_h + 2) * (size_t)W + (size_t)(3 * u_w + 2)) * (size_t)D);
            float4 v = load_f4_ca(row4 + tid);
            int base = tid << 2;
            smem_row[base + 0] = v.x;
            smem_row[base + 1] = v.y;
            smem_row[base + 2] = v.z;
            smem_row[base + 3] = v.w;
        }
        __syncthreads();
        float dm = -INFINITY;
        if (tid < Do) {
            // u_d in [tid - 1, tid, tid + 1] => d_in = 3*u_d + 2
            int d_m = 3 * (tid - 1) + 2;
            int d_c = 3 * tid + 2;
            int d_p = 3 * (tid + 1) + 2;
            float vm = (d_m >= 0) ? smem_row[d_m] : -INFINITY;
            float vc = smem_row[d_c];
            float vp = (d_p < D) ? smem_row[d_p] : -INFINITY;
            dm = fmaxf(vm, fmaxf(vc, vp));
        }
        __syncthreads();
        return dm;
    };

    const int u_h_start = h0 - 1;
    const int u_h_end = h1; // inclusive: last h_o = h1 - 1 needs u_h = h1
    for (int u_h = u_h_start; u_h <= u_h_end; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const bool do_emit = (u_h >= h0 + 1);
        const int emit_h = u_h - 1;

        float w_r0 = -INFINITY, w_r1 = -INFINITY;
        for (int u_w = w0 - 1; u_w <= w1; ++u_w) {
            float cur = (h_valid && (unsigned)u_w < (unsigned)UW)
                        ? compute_dmax_for_row(u_h, u_w)
                        : -INFINITY;
            if (u_w >= w0 + 1) {
                int wi = u_w - 1 - w0;
                float p2d = fmaxf(w_r0, fmaxf(w_r1, cur));
                if (do_emit && tid < Do) {
                    output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                        fmaxf(r0[wi], fmaxf(r1[wi], p2d));
                }
                r0[wi] = r1[wi];
                r1[wi] = p2d;
            }
            w_r0 = w_r1;
            w_r1 = cur;
        }
    }
}

// ============================================================================
// Specialized Kernel 6: K=2, S=2, P=0, dil=2, D == 256 (Do == 127)
// Skips 3/4 of all input rows! Only even indices 2*u are ever read.
// ============================================================================
template <int TW>
__global__ void maxpool3d_k2_s2_p0_d2_256_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 256;
    constexpr int Do = 127;
    const int UH = (H + 1) >> 1; // 128
    const int UW = (W + 1) >> 1; // 128

    const int tid = threadIdx.x; // 0..127
    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float smem_e[128];
    float prev_h[TW];
    #pragma unroll
    for (int wi = 0; wi < TW; ++wi) prev_h[wi] = -INFINITY;

    auto compute_dmax_for_row = [&](int u_h, int u_w) -> float {
        if (tid < 64) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)(u_h << 1) * (size_t)W + (size_t)(u_w << 1)) * (size_t)D);
            float4 v = load_f4_ca(row4 + tid);
            smem_e[(tid << 1) + 0] = v.x;
            smem_e[(tid << 1) + 1] = v.z;
        }
        __syncthreads();
        float dm = -INFINITY;
        if (tid < Do) {
            dm = fmaxf(smem_e[tid], smem_e[tid + 1]);
        }
        __syncthreads();
        return dm;
    };

    for (int u_h = h0; u_h <= h1; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const bool do_emit = (u_h >= h0 + 1);
        const int emit_h = u_h - 1;

        float prev_w = -INFINITY;
        for (int u_w = w0; u_w <= w1; ++u_w) {
            float cur = (h_valid && (unsigned)u_w < (unsigned)UW)
                        ? compute_dmax_for_row(u_h, u_w)
                        : -INFINITY;
            if (u_w >= w0 + 1) {
                int wi = u_w - 1 - w0;
                float p2d = fmaxf(prev_w, cur);
                if (do_emit && tid < Do) {
                    output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                        fmaxf(prev_h[wi], p2d);
                }
                prev_h[wi] = p2d;
            }
            prev_w = cur;
        }
    }
}

// ============================================================================
// General Fallback Kernel (correct for ALL valid H, W, D, K, S, P, dilation)
// ============================================================================
__global__ void maxpool3d_general_kernel(
    const float* __restrict__ input,
    int K, int S, int P, int dil,
    float* __restrict__ output,
    int H, int W, int D,
    int Ho, int Wo, int Do
) {
    const int d_o = blockIdx.x * blockDim.x + threadIdx.x;
    const int w_o = blockIdx.y;
    const int h_o = blockIdx.z;
    if (d_o >= Do) return;

    const int h_base = h_o * S - P;
    const int w_base = w_o * S - P;
    const int d_base = d_o * S - P;

    float best = -INFINITY;
    for (int m = 0; m < K; ++m) {
        int h = h_base + m * dil;
        if ((unsigned)h >= (unsigned)H) continue;
        size_t h_off = (size_t)h * (size_t)W;
        for (int n = 0; n < K; ++n) {
            int w = w_base + n * dil;
            if ((unsigned)w >= (unsigned)W) continue;
            const float* row = input + (h_off + (size_t)w) * (size_t)D;
            for (int o = 0; o < K; ++o) {
                int d = d_base + o * dil;
                if ((unsigned)d < (unsigned)D) {
                    best = fmaxf(best, __ldg(row + d));
                }
            }
        }
    }
    output[((size_t)h_o * (size_t)Wo + (size_t)w_o) * (size_t)Do + (size_t)d_o] = best;
}

} // namespace

extern "C" void solution(
    const float* input,
    int kernel_size, int stride, int padding, int dilation,
    float* output,
    size_t H, size_t W, size_t D
) {
    const int Hi = (int)H, Wi = (int)W, Di = (int)D;
    const int Ho = (Hi + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int Wo = (Wi + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int Do = (Di + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    if (Ho <= 0 || Wo <= 0 || Do <= 0) return;

    // 1. K=4, S=4, P=2, dil=1, D % 4 == 0, D <= 1024
    if (kernel_size == 4 && stride == 4 && padding == 2 && dilation == 1 &&
        (Di % 4 == 0) && Di > 0 && Di <= 1024 && Do == Di / 4 + 1) {
        constexpr int W_PER_CTA = 4;
        int d4 = Di >> 2;
        int threads = ((d4 + 31) / 32) * 32;
        dim3 grid((Wo + W_PER_CTA - 1) / W_PER_CTA, Ho);
        maxpool3d_k4_s4_p2_d1_kernel<W_PER_CTA><<<grid, threads>>>(
            input, output, Hi, Wi, Di, Ho, Wo, Do);
        return;
    }

    // 2. K=7, S=3, P=3, dil=1, D == 1024
    if (kernel_size == 7 && stride == 3 && padding == 3 && dilation == 1 &&
        Di == 1024 && Do == 342) {
        constexpr int TW = 14;
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 12) ? 12 : Ho;
        dim3 grid(w_tiles, h_chunks);
        size_t smem_bytes = (1032 + 2 * TW * 344) * sizeof(float);
        cudaFuncSetAttribute(maxpool3d_k7_s3_p3_d1_1024_kernel<TW>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        maxpool3d_k7_s3_p3_d1_1024_kernel<TW><<<grid, 352, smem_bytes>>>(
            input, output, Hi, Wi, Ho, Wo, h_chunks);
        return;
    }

    // 3. K=5, S=2, P=2, dil=2, D == 1024
    if (kernel_size == 5 && stride == 2 && padding == 2 && dilation == 2 &&
        Di == 1024 && Do == 511) {
        constexpr int TW = 12;
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 8) ? 8 : Ho;
        dim3 grid(2, w_tiles, h_chunks);
        size_t smem_bytes = (264 + 4 * TW * 256) * sizeof(float);
        cudaFuncSetAttribute(maxpool3d_k5_s2_p2_d2_1024_kernel<TW>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        maxpool3d_k5_s2_p2_d2_1024_kernel<TW><<<grid, 256, smem_bytes>>>(
            input, output, Hi, Wi, Ho, Wo, h_chunks);
        return;
    }

    // 4. K=3, S=2, P=1, dil=1, D == 512
    if (kernel_size == 3 && stride == 2 && padding == 1 && dilation == 1 &&
        Di == 512 && Do == 256) {
        constexpr int TW = 16;
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 16) ? 16 : Ho;
        dim3 grid(w_tiles, h_chunks);
        maxpool3d_k3_s2_p1_d1_512_kernel<TW><<<grid, 128>>>(
            input, output, Hi, Wi, Ho, Wo, h_chunks);
        return;
    }

    // 5. K=3, S=3, P=1, dil=3, D == 512
    if (kernel_size == 3 && stride == 3 && padding == 1 && dilation == 3 &&
        Di == 512 && Do == 170) {
        constexpr int TW = 10;
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 10) ? 10 : Ho;
        dim3 grid(w_tiles, h_chunks);
        maxpool3d_k3_s3_p1_d3_512_kernel<TW><<<grid, 192>>>(
            input, output, Hi, Wi, Ho, Wo, h_chunks);
        return;
    }

    // 6. K=2, S=2, P=0, dil=2, D == 256
    if (kernel_size == 2 && stride == 2 && padding == 0 && dilation == 2 &&
        Di == 256 && Do == 127) {
        constexpr int TW = 8;
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 8) ? 8 : Ho;
        dim3 grid(w_tiles, h_chunks);
        maxpool3d_k2_s2_p0_d2_256_kernel<TW><<<grid, 128>>>(
            input, output, Hi, Wi, Ho, Wo, h_chunks);
        return;
    }

    // General fallback
    dim3 blk(256);
    dim3 grid((Do + 255) / 256, Wo, Ho);
    maxpool3d_general_kernel<<<grid, blk>>>(
        input, kernel_size, stride, padding, dilation, output, Hi, Wi, Di, Ho, Wo, Do);
}
