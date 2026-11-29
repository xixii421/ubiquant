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

__device__ __forceinline__ float4 fmaxf4(const float4& a, const float4& b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

// ============================================================================
// Specialized Kernel 1: K=4, S=4, P=2, dil=1, D % 4 == 0, D <= 1024
// Zero overlap in H, W, D! Interior fast path issues 4 float4 loads in flight
// per h-plane (high MLP) with zero SMEM in main loop.
// ============================================================================
template <int W_PER_CTA>
__global__ __launch_bounds__(256) void maxpool3d_k4_s4_p2_d1_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W, int D,
    int Ho, int Wo, int Do
) {
    const int d4 = D >> 2;
    const int tid = threadIdx.x;
    const int h_o = blockIdx.y;
    const int w_o_base = blockIdx.x * W_PER_CTA;

    __shared__ float warp_tail[2][8]; // double-buffered to avoid extra __syncthreads

    const int h_start = h_o * 4 - 2;
    const bool h_interior = (h_start >= 0 && h_start + 4 <= H);
    const int h_lo = (h_start < 0) ? 0 : h_start;
    const int h_hi = (h_start + 4 > H) ? H : (h_start + 4);

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;

    #pragma unroll 1
    for (int wi = 0; wi < W_PER_CTA; ++wi) {
        const int w_o = w_o_base + wi;
        if (w_o >= Wo) break;

        const int w_start = w_o * 4 - 2;
        float acc_hi = -INFINITY;
        float acc_lo = -INFINITY;

        if (tid < d4) {
            if (h_interior && w_start >= 0 && w_start + 4 <= W) {
                // Fast interior path: 4x4 fully in-bounds, 4 loads in flight per h!
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float* base = input + ((size_t)(h_start + m) * W_sz + (size_t)w_start) * D_sz;
                    float4 v0 = load_f4_cs(reinterpret_cast<const float4*>(base + 0 * D_sz) + tid);
                    float4 v1 = load_f4_cs(reinterpret_cast<const float4*>(base + 1 * D_sz) + tid);
                    float4 v2 = load_f4_cs(reinterpret_cast<const float4*>(base + 2 * D_sz) + tid);
                    float4 v3 = load_f4_cs(reinterpret_cast<const float4*>(base + 3 * D_sz) + tid);
                    float4 vmax = fmaxf4(fmaxf4(v0, v1), fmaxf4(v2, v3));
                    acc_hi = fmaxf(acc_hi, fmaxf(vmax.x, vmax.y));
                    acc_lo = fmaxf(acc_lo, fmaxf(vmax.z, vmax.w));
                }
            } else {
                const int w_lo = (w_start < 0) ? 0 : w_start;
                const int w_hi = (w_start + 4 > W) ? W : (w_start + 4);
                for (int h = h_lo; h < h_hi; ++h) {
                    const size_t h_off = (size_t)h * W_sz;
                    for (int w = w_lo; w < w_hi; ++w) {
                        const float4* row4 = reinterpret_cast<const float4*>(input + (h_off + (size_t)w) * D_sz);
                        float4 v = load_f4_cs(row4 + tid);
                        acc_hi = fmaxf(acc_hi, fmaxf(v.x, v.y));
                        acc_lo = fmaxf(acc_lo, fmaxf(v.z, v.w));
                    }
                }
            }
        }

        const int buf = wi & 1;
        if (lane == 31) {
            warp_tail[buf][warp] = acc_lo;
        }
        float prev_lo = __shfl_up_sync(0xffffffffu, acc_lo, 1);
        __syncthreads();

        if (lane == 0) {
            prev_lo = (warp == 0) ? -INFINITY : warp_tail[buf][warp - 1];
        }

        float* out_row = output + ((size_t)h_o * (size_t)Wo + (size_t)w_o) * (size_t)Do;
        if (tid < d4) {
            out_row[tid] = fmaxf(prev_lo, acc_hi);
            if (tid == d4 - 1 && d4 < Do) {
                out_row[d4] = acc_lo;
            }
        }
    }
}

// ============================================================================
// Specialized Kernel 2: K=7, S=3, P=3, dil=1, D == 1024 (Do == 342)
// 2D COMMUTATIVE BLOCK-OF-3 FUSION!
// - Along W: fuses r1 & r2 into max(r1, r2) in registers BEFORE SMEM!
//   Loads 3 float4s (r0, r1, r2) in flight simultaneously, 1 sync per 3 rows!
// - Along H: fuses planes p1 & p2 into max(p1, p2) in registers BEFORE SMEM!
//   Loads 6 float4s (p1.r0..r2, p2.r0..r2) in flight simultaneously, 1 sync per 6 rows!
// - Cuts SMEM traffic by 2.25x, D-max compute by 2.25x, barriers by 6x!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(352) void maxpool3d_k7_s3_p3_d1_1024_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 1024;
    constexpr int Do = 342;
    constexpr int ROW_STRIDE = 1032; // 3 left pad + 1024 + 5 right pad
    constexpr int DO_STRIDE = 344;
    const int tid = threadIdx.x; // 0..351 (11 warps)

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    extern __shared__ float smem[];
    // 2 ping-pong sets of 2 rows each = 4 * 1032 floats (~16.5 KB) -> ONLY 1 __syncthreads() per triplet!
    float* smem_rows = smem; // [2][2][ROW_STRIDE]
    float* B_h_prev = smem_rows + 4 * ROW_STRIDE;
    float* B_h_curr = B_h_prev + TW * DO_STRIDE;

    // Initialize left/right -INF padding for all 4 row buffers once
    if (tid < 3) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            smem_rows[b * ROW_STRIDE + tid] = -INFINITY;
            smem_rows[b * ROW_STRIDE + 3 + D + tid] = -INFINITY;
        }
    }
    if (tid < Do) {
        #pragma unroll
        for (int wi = 0; wi < TW; ++wi) {
            B_h_prev[wi * DO_STRIDE + tid] = -INFINITY;
            B_h_curr[wi * DO_STRIDE + tid] = -INFINITY;
        }
    }
    __syncthreads();

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;

    auto dmax_from_buf = [&](const float* buf) -> float {
        int b = tid * 3;
        float v0 = buf[b + 0];
        float v1 = buf[b + 1];
        float v2 = buf[b + 2];
        float v3 = buf[b + 3];
        float v4 = buf[b + 4];
        float v5 = buf[b + 5];
        float v6 = buf[b + 6];
        return fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), v6));
    };

    auto store_f4_to_buf = [&](float* buf, const float4& v) {
        int base = 3 + (tid << 2);
        buf[base + 0] = v.x;
        buf[base + 1] = v.y;
        buf[base + 2] = v.z;
        buf[base + 3] = v.w;
    };

    int ping = 0;

    // Process single plane p0 (mode 0: emit + shift + set B_h_curr; mode 2: final emit only)
    auto process_single_plane = [&](int h_in, int mode, int emit_h) {
        if ((unsigned)h_in >= (unsigned)H) {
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
                } else {
                    for (int wi = 0; wi < tw_act; ++wi) {
                        int idx = wi * DO_STRIDE + tid;
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] = fmaxf(B_h_prev[idx], B_h_curr[idx]);
                    }
                }
            }
            return;
        }

        const float* plane_ptr = input + (size_t)h_in * W_sz * D_sz;
        float B_w_prev = -INFINITY;
        float B_w_curr = -INFINITY;

        for (int q_w = w0 - 1; q_w <= w1; ++q_w) {
            int r0 = q_w * 3;
            int r1 = r0 + 1;
            int r2 = r0 + 2;
            const bool v_r0 = ((unsigned)r0 < (unsigned)W);
            const bool v_r1 = (q_w < w1) && ((unsigned)r1 < (unsigned)W);
            const bool v_r2 = (q_w < w1) && ((unsigned)r2 < (unsigned)W);

            float* buf0 = smem_rows + (ping * 2 + 0) * ROW_STRIDE;
            float* buf12 = smem_rows + (ping * 2 + 1) * ROW_STRIDE;
            ping ^= 1;

            if (tid < 256) {
                if (v_r0) {
                    float4 f0 = load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r0 * D_sz) + tid);
                    store_f4_to_buf(buf0, f0);
                }
                if (v_r1 || v_r2) {
                    float4 f1 = v_r1 ? load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r1 * D_sz) + tid)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    float4 f2 = v_r2 ? load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r2 * D_sz) + tid)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    store_f4_to_buf(buf12, fmaxf4(f1, f2));
                }
            }
            __syncthreads();

            float d0 = (v_r0 && tid < Do) ? dmax_from_buf(buf0) : -INFINITY;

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
                    } else {
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                            fmaxf(fmaxf(B_h_prev[idx], B_h_curr[idx]), p2d);
                    }
                }
            }

            if (q_w == w1) break;

            float d12 = ((v_r1 || v_r2) && tid < Do) ? dmax_from_buf(buf12) : -INFINITY;
            B_w_prev = B_w_curr;
            B_w_curr = fmaxf(d0, d12);
        }
    };

    // Process TWO planes p1 and p2 FUSED together into B_h_curr! (6 rows in flight!)
    auto process_two_planes_fused = [&](int h1_in, int h2_in) {
        const bool v_h1 = ((unsigned)h1_in < (unsigned)H);
        const bool v_h2 = ((unsigned)h2_in < (unsigned)H);
        if (!v_h1 && !v_h2) return;

        const float* plane1 = v_h1 ? (input + (size_t)h1_in * W_sz * D_sz) : nullptr;
        const float* plane2 = v_h2 ? (input + (size_t)h2_in * W_sz * D_sz) : nullptr;
        float B_w_prev = -INFINITY;
        float B_w_curr = -INFINITY;

        for (int q_w = w0 - 1; q_w <= w1; ++q_w) {
            int r0 = q_w * 3;
            int r1 = r0 + 1;
            int r2 = r0 + 2;
            const bool v_r0 = ((unsigned)r0 < (unsigned)W);
            const bool v_r1 = (q_w < w1) && ((unsigned)r1 < (unsigned)W);
            const bool v_r2 = (q_w < w1) && ((unsigned)r2 < (unsigned)W);

            float* buf0 = smem_rows + (ping * 2 + 0) * ROW_STRIDE;
            float* buf12 = smem_rows + (ping * 2 + 1) * ROW_STRIDE;
            ping ^= 1;

            if (tid < 256) {
                if (v_r0) {
                    float4 a0 = v_h1 ? load_f4_ca(reinterpret_cast<const float4*>(plane1 + (size_t)r0 * D_sz) + tid)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    float4 b0 = v_h2 ? load_f4_ca(reinterpret_cast<const float4*>(plane2 + (size_t)r0 * D_sz) + tid)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    store_f4_to_buf(buf0, fmaxf4(a0, b0));
                }
                if (v_r1 || v_r2) {
                    float4 m12 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    if (v_r1) {
                        if (v_h1) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane1 + (size_t)r1 * D_sz) + tid));
                        if (v_h2) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane2 + (size_t)r1 * D_sz) + tid));
                    }
                    if (v_r2) {
                        if (v_h1) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane1 + (size_t)r2 * D_sz) + tid));
                        if (v_h2) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane2 + (size_t)r2 * D_sz) + tid));
                    }
                    store_f4_to_buf(buf12, m12);
                }
            }
            __syncthreads();

            float d0 = (v_r0 && tid < Do) ? dmax_from_buf(buf0) : -INFINITY;

            if (q_w >= w0 + 1) {
                int wi = q_w - 1 - w0;
                if (tid < Do) {
                    float p2d = fmaxf(fmaxf(B_w_prev, B_w_curr), d0);
                    int idx = wi * DO_STRIDE + tid;
                    B_h_curr[idx] = fmaxf(B_h_curr[idx], p2d);
                }
            }

            if (q_w == w1) break;

            float d12 = ((v_r1 || v_r2) && tid < Do) ? dmax_from_buf(buf12) : -INFINITY;
            B_w_prev = B_w_curr;
            B_w_curr = fmaxf(d0, d12);
        }
    };

    for (int q_h = h0 - 1; q_h <= h1; ++q_h) {
        int p0 = q_h * 3;
        if (q_h == h1) {
            process_single_plane(p0, 2, h1 - 1);
            break;
        }
        int emit_h = (q_h >= h0 + 1) ? (q_h - 1) : -1;
        process_single_plane(p0, 0, emit_h);
        process_two_planes_fused(p0 + 1, p0 + 2);
    }
}

// ============================================================================
// Specialized Kernel 3: K=5, S=2, P=2, dil=2, D == 1024 (Do == 510!)
// Skips ALL odd H planes and ALL odd W rows (4x input traffic reduction!).
// Effective subgrid: 512 x 512 x 512 with K=5, S=1, P_left=1, P_right=2.
// Double-buffered smem_e -> ONLY 1 __syncthreads() per row!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(256) void maxpool3d_k5_s2_p2_d2_1024_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 1024;
    constexpr int Do = 510;
    constexpr int TD = 256;
    constexpr int SMEM_E_STRIDE = 264;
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
    // 2 ping-pong buffers for smem_e (2 * 264 floats) -> 1 __syncthreads() per row!
    float* smem_e_base = smem;
    float* ring = smem + 2 * SMEM_E_STRIDE;

    const int f4_start = (d0 == 0) ? 0 : 127;
    const int f4_count = (d0 == 0) ? 130 : 129;

    // Pre-init boundary -INF in both ping-pong buffers once!
    if (tid < 4) {
        for (int p = 0; p < 2; ++p) {
            float* se = smem_e_base + p * SMEM_E_STRIDE;
            if (d0 == 0 && tid == 0) se[0] = -INFINITY;
            if (d0 > 0) {
                int s = (UD - (d0 - 1)) + tid;
                if (s < 260) se[s] = -INFINITY;
            }
        }
    }
    __syncthreads();

    int ping = 0;
    auto compute_dmax_for_row = [&](int u_h, int u_w) -> float {
        float* se = smem_e_base + ping * SMEM_E_STRIDE;
        ping ^= 1;
        if (tid < f4_count) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)(u_h << 1) * (size_t)W + (size_t)(u_w << 1)) * (size_t)D);
            float4 v = load_f4_ca(row4 + f4_start + tid);
            int u0 = (f4_start + tid) << 1;
            int s0 = u0 - (d0 - 1);
            if ((unsigned)s0 < 260u) se[s0] = v.x;
            if ((unsigned)(s0 + 1) < 260u) se[s0 + 1] = v.z;
        }
        __syncthreads();
        float dm = -INFINITY;
        if (tid < d_act) {
            float a = se[tid + 0];
            float b = se[tid + 1];
            float c = se[tid + 2];
            float d = se[tid + 3];
            float e = se[tid + 4];
            dm = fmaxf(fmaxf(fmaxf(a, b), fmaxf(c, d)), e);
        }
        return dm;
    };

    const int u_h_start = h0 - 1;
    const int u_h_end = h1 + 2;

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
// Zero stack frame! Only 16 KB SMEM for prev_h (TW x 256 floats).
// Loads 2 rows (r0, r1) in flight per w_out with 1 single __syncthreads()!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(128) void maxpool3d_k3_s2_p1_d1_512_kernel(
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

    __shared__ float warp_last[2][8]; // ping-pong [2][4*2]
    __shared__ float2 prev_h[TW][128]; // 16 KB for TW=16, ZERO stack spills!

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    int ping = 0;

    auto load_dmax_single = [&](const float* plane_ptr, int r, float& out0, float& out1) {
        const float4* row4 = reinterpret_cast<const float4*>(plane_ptr + (size_t)r * D_sz);
        float4 v = load_f4_ca(row4 + tid);
        int p = ping; ping ^= 1;
        if (lane == 31) warp_last[p][warp] = v.w;
        float prev_w = __shfl_up_sync(0xffffffffu, v.w, 1);
        __syncthreads();
        if (lane == 0) prev_w = (warp == 0) ? -INFINITY : warp_last[p][warp - 1];
        out0 = fmaxf(prev_w, fmaxf(v.x, v.y));
        out1 = fmaxf(v.y, fmaxf(v.z, v.w));
    };

    auto load_dmax_pair_rows = [&](const float* plane_ptr, int r0, int r1,
                                   float& a0, float& a1, float& b0, float& b1) {
        const bool vr0 = ((unsigned)r0 < (unsigned)W);
        const bool vr1 = ((unsigned)r1 < (unsigned)W);
        float4 va = vr0 ? load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r0 * D_sz) + tid)
                        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 vb = vr1 ? load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r1 * D_sz) + tid)
                        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        int p = ping; ping ^= 1;
        if (lane == 31) {
            warp_last[p][warp] = va.w;
            warp_last[p][4 + warp] = vb.w;
        }
        float pa = __shfl_up_sync(0xffffffffu, va.w, 1);
        float pb = __shfl_up_sync(0xffffffffu, vb.w, 1);
        __syncthreads();
        if (lane == 0) {
            pa = (warp == 0) ? -INFINITY : warp_last[p][warp - 1];
            pb = (warp == 0) ? -INFINITY : warp_last[p][4 + warp - 1];
        }
        a0 = fmaxf(pa, fmaxf(va.x, va.y));
        a1 = fmaxf(va.y, fmaxf(va.z, va.w));
        b0 = fmaxf(pb, fmaxf(vb.x, vb.y));
        b1 = fmaxf(vb.y, fmaxf(vb.z, vb.w));
    };

    // mode 0: init prev_h = p2d
    // mode 1: prev_h = max(prev_h, p2d)
    // mode 2: emit output[h_o] = max(prev_h, p2d); prev_h = p2d
    auto process_plane = [&](int h_in, int mode, int emit_h) {
        if ((unsigned)h_in >= (unsigned)H) {
            if (mode == 0) {
                for (int wi = 0; wi < tw_act; ++wi) prev_h[wi][tid] = make_float2(-INFINITY, -INFINITY);
            } else if (mode == 2) {
                for (int wi = 0; wi < tw_act; ++wi) {
                    float2* out2 = reinterpret_cast<float2*>(
                        output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do);
                    out2[tid] = prev_h[wi][tid];
                    prev_h[wi][tid] = make_float2(-INFINITY, -INFINITY);
                }
            }
            return;
        }
        const float* plane_ptr = input + (size_t)h_in * W_sz * D_sz;
        float prev_w0 = -INFINITY, prev_w1 = -INFINITY;
        int w_pre = w0 * 2 - 1;
        if ((unsigned)w_pre < (unsigned)W) {
            load_dmax_single(plane_ptr, w_pre, prev_w0, prev_w1);
        }
        for (int wi = 0; wi < tw_act; ++wi) {
            int r0 = (w0 + wi) * 2;
            float a0, a1, b0, b1;
            load_dmax_pair_rows(plane_ptr, r0, r0 + 1, a0, a1, b0, b1);
            float p0 = fmaxf(prev_w0, fmaxf(a0, b0));
            float p1 = fmaxf(prev_w1, fmaxf(a1, b1));
            prev_w0 = b0;
            prev_w1 = b1;

            if (mode == 0) {
                prev_h[wi][tid] = make_float2(p0, p1);
            } else if (mode == 1) {
                float2 old = prev_h[wi][tid];
                prev_h[wi][tid] = make_float2(fmaxf(old.x, p0), fmaxf(old.y, p1));
            } else {
                float2 old = prev_h[wi][tid];
                float2* out2 = reinterpret_cast<float2*>(
                    output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do);
                out2[tid] = make_float2(fmaxf(old.x, p0), fmaxf(old.y, p1));
                prev_h[wi][tid] = make_float2(p0, p1);
            }
        }
    };

    process_plane(h0 * 2 - 1, 0, -1);
    for (int h_o = h0; h_o < h1; ++h_o) {
        process_plane(h_o * 2, 1, -1);
        process_plane(h_o * 2 + 1, 2, h_o);
    }
}

// ============================================================================
// Specialized Kernel 5: K=3, S=3, P=1, dil=3, D == 512 (Do == 170)
// Zero stack frame! Double-buffered smem_row -> 1 sync per row.
// ============================================================================
template <int TW>
__global__ __launch_bounds__(192) void maxpool3d_k3_s3_p1_d3_512_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 512;
    constexpr int Do = 170;
    const int UH = (H >= 3) ? ((H - 3) / 3 + 1) : 0;
    const int UW = (W >= 3) ? ((W - 3) / 3 + 1) : 0;

    const int tid = threadIdx.x; // 0..191
    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float smem_row[2][D];
    __shared__ float ring_h[2][TW][172]; // ~13.8 KB, zero stack spills!
    if (tid < Do) {
        #pragma unroll
        for (int wi = 0; wi < TW; ++wi) {
            ring_h[0][wi][tid] = -INFINITY;
            ring_h[1][wi][tid] = -INFINITY;
        }
    }
    __syncthreads();

    int ping = 0;
    auto compute_dmax_for_row = [&](int u_h, int u_w) -> float {
        float* sr = smem_row[ping];
        ping ^= 1;
        if (tid < 128) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)(3 * u_h + 2) * (size_t)W + (size_t)(3 * u_w + 2)) * (size_t)D);
            float4 v = load_f4_ca(row4 + tid);
            int base = tid << 2;
            sr[base + 0] = v.x;
            sr[base + 1] = v.y;
            sr[base + 2] = v.z;
            sr[base + 3] = v.w;
        }
        __syncthreads();
        float dm = -INFINITY;
        if (tid < Do) {
            int d_m = 3 * (tid - 1) + 2;
            int d_c = 3 * tid + 2;
            int d_p = 3 * (tid + 1) + 2;
            float vm = (d_m >= 0) ? sr[d_m] : -INFINITY;
            float vc = sr[d_c];
            float vp = (d_p < D) ? sr[d_p] : -INFINITY;
            dm = fmaxf(vm, fmaxf(vc, vp));
        }
        return dm;
    };

    const int u_h_start = h0 - 1;
    const int u_h_end = h1;
    for (int u_h = u_h_start; u_h <= u_h_end; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const bool do_emit = (u_h >= h0 + 1);
        const int emit_h = u_h - 1;
        const int slot = (u_h - u_h_start) & 1;

        float w_r0 = -INFINITY, w_r1 = -INFINITY;
        for (int u_w = w0 - 1; u_w <= w1; ++u_w) {
            float cur = (h_valid && (unsigned)u_w < (unsigned)UW)
                        ? compute_dmax_for_row(u_h, u_w)
                        : -INFINITY;
            if (u_w >= w0 + 1) {
                int wi = u_w - 1 - w0;
                float p2d = fmaxf(w_r0, fmaxf(w_r1, cur));
                if (tid < Do) {
                    if (do_emit) {
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                            fmaxf(ring_h[0][wi][tid], fmaxf(ring_h[1][wi][tid], p2d));
                    }
                    ring_h[slot][wi][tid] = p2d;
                }
            }
            w_r0 = w_r1;
            w_r1 = cur;
        }
    }
}

// ============================================================================
// Specialized Kernel 6: K=2, S=2, P=0, dil=2, D == 256 (Do == 127)
// ============================================================================
template <int TW>
__global__ __launch_bounds__(128) void maxpool3d_k2_s2_p0_d2_256_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int h_chunks
) {
    constexpr int D = 256;
    constexpr int Do = 127;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int tid = threadIdx.x;
    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float smem_e[2][128];
    __shared__ float prev_h[TW][128];
    if (tid < Do) {
        #pragma unroll
        for (int wi = 0; wi < TW; ++wi) prev_h[wi][tid] = -INFINITY;
    }
    __syncthreads();

    int ping = 0;
    auto compute_dmax_for_row = [&](int u_h, int u_w) -> float {
        float* se = smem_e[ping];
        ping ^= 1;
        if (tid < 64) {
            const float4* row4 = reinterpret_cast<const float4*>(
                input + ((size_t)(u_h << 1) * (size_t)W + (size_t)(u_w << 1)) * (size_t)D);
            float4 v = load_f4_ca(row4 + tid);
            se[(tid << 1) + 0] = v.x;
            se[(tid << 1) + 1] = v.z;
        }
        __syncthreads();
        return (tid < Do) ? fmaxf(se[tid], se[tid + 1]) : -INFINITY;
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
                if (tid < Do) {
                    if (do_emit) {
                        output[((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + tid] =
                            fmaxf(prev_h[wi][tid], p2d);
                    }
                    prev_h[wi][tid] = p2d;
                }
            }
            prev_w = cur;
        }
    }
}

// ============================================================================
// General Fallback Kernel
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
        constexpr int TW = 18; // 342 / 18 = 19 exact tiles!
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 12) ? 12 : Ho;
        dim3 grid(w_tiles, h_chunks);
        constexpr size_t smem_bytes = (4 * 1032 + 2 * TW * 344) * sizeof(float);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(maxpool3d_k7_s3_p3_d1_1024_kernel<TW>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            attr_set = true;
        }
        maxpool3d_k7_s3_p3_d1_1024_kernel<TW><<<grid, 352, smem_bytes>>>(
            input, output, Hi, Wi, Ho, Wo, h_chunks);
        return;
    }

    // 3. K=5, S=2, P=2, dil=2, D == 1024 (Do == 510!)
    if (kernel_size == 5 && stride == 2 && padding == 2 && dilation == 2 &&
        Di == 1024 && Do == 510) {
        constexpr int TW = 11; // 46 KB SMEM -> 2 CTAs/SM on L4, 4 CTAs/SM on H20!
        int w_tiles = (Wo + TW - 1) / TW;
        int h_chunks = (Ho >= 6) ? 6 : Ho;
        dim3 grid(2, w_tiles, h_chunks);
        constexpr size_t smem_bytes = (2 * 264 + 4 * TW * 256) * sizeof(float);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(maxpool3d_k5_s2_p2_d2_1024_kernel<TW>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            attr_set = true;
        }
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
