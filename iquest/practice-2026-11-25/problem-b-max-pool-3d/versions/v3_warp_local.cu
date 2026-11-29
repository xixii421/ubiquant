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

__device__ __forceinline__ float4 load_f4_l2_256b(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void store_f32_cs(float* ptr, float val) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(ptr), "f"(val));
}

__device__ __forceinline__ void store_f2_cs(float2* ptr, float2 val) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(ptr), "f"(val.x), "f"(val.y));
}

__device__ __forceinline__ float4 fmaxf4(const float4& a, const float4& b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

// ============================================================================
// Specialized Kernel 1: K=4, S=4, P=2, dil=1, D % 4 == 0, D <= 1024
// Zero overlap in H, W, D! Uses L1::no_allocate.L2::256B streaming loads,
// 8 float4 loads in flight per interior step, and streaming stores.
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

    __shared__ float warp_tail[2][8];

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
                #pragma unroll
                for (int m = 0; m < 4; m += 2) {
                    const float* b0 = input + ((size_t)(h_start + m + 0) * W_sz + (size_t)w_start) * D_sz;
                    const float* b1 = input + ((size_t)(h_start + m + 1) * W_sz + (size_t)w_start) * D_sz;
                    float4 a0 = load_f4_l2_256b(reinterpret_cast<const float4*>(b0 + 0 * D_sz) + tid);
                    float4 a1 = load_f4_l2_256b(reinterpret_cast<const float4*>(b0 + 1 * D_sz) + tid);
                    float4 a2 = load_f4_l2_256b(reinterpret_cast<const float4*>(b0 + 2 * D_sz) + tid);
                    float4 a3 = load_f4_l2_256b(reinterpret_cast<const float4*>(b0 + 3 * D_sz) + tid);
                    float4 c0 = load_f4_l2_256b(reinterpret_cast<const float4*>(b1 + 0 * D_sz) + tid);
                    float4 c1 = load_f4_l2_256b(reinterpret_cast<const float4*>(b1 + 1 * D_sz) + tid);
                    float4 c2 = load_f4_l2_256b(reinterpret_cast<const float4*>(b1 + 2 * D_sz) + tid);
                    float4 c3 = load_f4_l2_256b(reinterpret_cast<const float4*>(b1 + 3 * D_sz) + tid);
                    float4 m0 = fmaxf4(fmaxf4(a0, a1), fmaxf4(a2, a3));
                    float4 m1 = fmaxf4(fmaxf4(c0, c1), fmaxf4(c2, c3));
                    float4 vmax = fmaxf4(m0, m1);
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
                        float4 v = load_f4_l2_256b(row4 + tid);
                        acc_hi = fmaxf(acc_hi, fmaxf(v.x, v.y));
                        acc_lo = fmaxf(acc_lo, fmaxf(v.z, v.w));
                    }
                }
            }
        }

        const int buf = wi & 1;
        if (lane == 31) warp_tail[buf][warp] = acc_lo;
        float prev_lo = __shfl_up_sync(0xffffffffu, acc_lo, 1);
        __syncthreads();

        if (lane == 0) {
            prev_lo = (warp == 0) ? -INFINITY : warp_tail[buf][warp - 1];
        }

        float* out_row = output + ((size_t)h_o * (size_t)Wo + (size_t)w_o) * (size_t)Do;
        if (tid < d4) {
            store_f32_cs(out_row + tid, fmaxf(prev_lo, acc_hi));
            if (tid == d4 - 1 && d4 < Do) {
                store_f32_cs(out_row + d4, acc_lo);
            }
        }
    }
}

// ============================================================================
// Specialized Kernel 2: K=7, S=3, P=3, dil=1, D == 1024 (Do == 342)
// 100% WARP-INDEPENDENT! ZERO __syncthreads()! 2D Block-of-3 Commutative Fusion!
// Each warp owns 32 d_out x TW w_out and streams TH h_out slices.
// ============================================================================
template <int TW, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void maxpool3d_k7_s3_p3_d1_1024_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int w_tiles, int h_chunks
) {
    constexpr int D = 1024;
    constexpr int Do = 342;
    constexpr int D_TILES = 11; // 11 * 32 = 352 >= 342
    constexpr int BUF_LEN = 108;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    const int total_wd_warps = D_TILES * w_tiles;
    if (global_warp >= total_wd_warps) return;

    const int d_tile = global_warp % D_TILES;
    const int w_tile = global_warp / D_TILES;

    const int d0 = d_tile * 32;
    const int d_act = (d0 + 32 <= Do) ? 32 : (Do - d0);
    const int w0 = w_tile * TW;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    // Warp-private SMEM: ZERO __syncthreads() needed anywhere!
    __shared__ float s_buf0[WARPS_PER_CTA][BUF_LEN];
    __shared__ float s_buf12[WARPS_PER_CTA][BUF_LEN];
    __shared__ float s_Bh_prev[WARPS_PER_CTA][TW][32];
    __shared__ float s_Bh_curr[WARPS_PER_CTA][TW][32];

    float* buf0 = s_buf0[warp];
    float* buf12 = s_buf12[warp];

    const int f4_start = (d0 == 0) ? 0 : ((3 * d0) / 4 - 1);
    const int f4_end_raw = (3 * d0 + 100) / 4;
    const int f4_end = (f4_end_raw > 256) ? 256 : f4_end_raw;
    const int f4_cnt = f4_end - f4_start; // <= 26
    const int buf_shift = (d0 == 0) ? 3 : 0;
    const int read_off = (d0 == 0) ? 0 : 1;

    // Initialize left/right -INF padding once
    if (d0 == 0 && lane < 3) {
        buf0[lane] = -INFINITY;
        buf12[lane] = -INFINITY;
    }
    if (f4_end == 256 && lane < 4) {
        int tail = buf_shift + (f4_cnt << 2) + lane;
        if (tail < BUF_LEN) {
            buf0[tail] = -INFINITY;
            buf12[tail] = -INFINITY;
        }
    }
    #pragma unroll
    for (int wi = 0; wi < TW; ++wi) {
        s_Bh_prev[warp][wi][lane] = -INFINITY;
        s_Bh_curr[warp][wi][lane] = -INFINITY;
    }
    __syncwarp();

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;

    auto dmax_buf = [&](const float* b) -> float {
        int idx = read_off + lane * 3;
        float v0 = b[idx + 0];
        float v1 = b[idx + 1];
        float v2 = b[idx + 2];
        float v3 = b[idx + 3];
        float v4 = b[idx + 4];
        float v5 = b[idx + 5];
        float v6 = b[idx + 6];
        return fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), v6));
    };

    auto store_f4 = [&](float* b, const float4& v) {
        int base = buf_shift + (lane << 2);
        b[base + 0] = v.x;
        b[base + 1] = v.y;
        b[base + 2] = v.z;
        b[base + 3] = v.w;
    };

    auto process_single_plane = [&](int h_in, int mode, int emit_h) {
        if ((unsigned)h_in >= (unsigned)H) {
            if (lane < d_act) {
                if (mode == 0) {
                    for (int wi = 0; wi < tw_act; ++wi) {
                        float bp = s_Bh_prev[warp][wi][lane];
                        float bc = s_Bh_curr[warp][wi][lane];
                        if (emit_h >= 0) {
                            store_f32_cs(output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + (d0 + lane),
                                         fmaxf(bp, bc));
                        }
                        s_Bh_prev[warp][wi][lane] = bc;
                        s_Bh_curr[warp][wi][lane] = -INFINITY;
                    }
                } else {
                    for (int wi = 0; wi < tw_act; ++wi) {
                        store_f32_cs(output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + (d0 + lane),
                                     fmaxf(s_Bh_prev[warp][wi][lane], s_Bh_curr[warp][wi][lane]));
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

            if (lane < f4_cnt) {
                if (v_r0) {
                    float4 f0 = load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r0 * D_sz) + f4_start + lane);
                    store_f4(buf0, f0);
                }
                if (v_r1 || v_r2) {
                    float4 f1 = v_r1 ? load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r1 * D_sz) + f4_start + lane)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    float4 f2 = v_r2 ? load_f4_ca(reinterpret_cast<const float4*>(plane_ptr + (size_t)r2 * D_sz) + f4_start + lane)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    store_f4(buf12, fmaxf4(f1, f2));
                }
            }
            __syncwarp();

            float d0_val = (v_r0 && lane < d_act) ? dmax_buf(buf0) : -INFINITY;

            if (q_w >= w0 + 1) {
                int wi = q_w - 1 - w0;
                if (lane < d_act) {
                    float p2d = fmaxf(fmaxf(B_w_prev, B_w_curr), d0_val);
                    if (mode == 0) {
                        float bp = s_Bh_prev[warp][wi][lane];
                        float bc = s_Bh_curr[warp][wi][lane];
                        if (emit_h >= 0) {
                            store_f32_cs(output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + (d0 + lane),
                                         fmaxf(fmaxf(bp, bc), p2d));
                        }
                        s_Bh_prev[warp][wi][lane] = bc;
                        s_Bh_curr[warp][wi][lane] = p2d;
                    } else {
                        store_f32_cs(output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + (d0 + lane),
                                     fmaxf(fmaxf(s_Bh_prev[warp][wi][lane], s_Bh_curr[warp][wi][lane]), p2d));
                    }
                }
            }

            if (q_w == w1) break;

            float d12_val = ((v_r1 || v_r2) && lane < d_act) ? dmax_buf(buf12) : -INFINITY;
            B_w_prev = B_w_curr;
            B_w_curr = fmaxf(d0_val, d12_val);
            __syncwarp();
        }
    };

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

            if (lane < f4_cnt) {
                if (v_r0) {
                    float4 a0 = v_h1 ? load_f4_ca(reinterpret_cast<const float4*>(plane1 + (size_t)r0 * D_sz) + f4_start + lane)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    float4 b0 = v_h2 ? load_f4_ca(reinterpret_cast<const float4*>(plane2 + (size_t)r0 * D_sz) + f4_start + lane)
                                     : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    store_f4(buf0, fmaxf4(a0, b0));
                }
                if (v_r1 || v_r2) {
                    float4 m12 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    if (v_r1) {
                        if (v_h1) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane1 + (size_t)r1 * D_sz) + f4_start + lane));
                        if (v_h2) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane2 + (size_t)r1 * D_sz) + f4_start + lane));
                    }
                    if (v_r2) {
                        if (v_h1) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane1 + (size_t)r2 * D_sz) + f4_start + lane));
                        if (v_h2) m12 = fmaxf4(m12, load_f4_ca(reinterpret_cast<const float4*>(plane2 + (size_t)r2 * D_sz) + f4_start + lane));
                    }
                    store_f4(buf12, m12);
                }
            }
            __syncwarp();

            float d0_val = (v_r0 && lane < d_act) ? dmax_buf(buf0) : -INFINITY;

            if (q_w >= w0 + 1) {
                int wi = q_w - 1 - w0;
                if (lane < d_act) {
                    float p2d = fmaxf(fmaxf(B_w_prev, B_w_curr), d0_val);
                    s_Bh_curr[warp][wi][lane] = fmaxf(s_Bh_curr[warp][wi][lane], p2d);
                }
            }

            if (q_w == w1) break;

            float d12_val = ((v_r1 || v_r2) && lane < d_act) ? dmax_buf(buf12) : -INFINITY;
            B_w_prev = B_w_curr;
            B_w_curr = fmaxf(d0_val, d12_val);
            __syncwarp();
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
// 100% WARP-INDEPENDENT! ZERO __syncthreads()! ZERO SMEM for D (100% shfl)!
// Skips ALL odd H planes & odd W rows (4x traffic reduction).
// Each warp handles 64 d_out (2 per lane -> 8-byte aligned float2 stores!) x TW w_out.
// Unrolls 2 rows in flight per W step for higher MLP!
// ============================================================================
template <int TW, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void maxpool3d_k5_s2_p2_d2_1024_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int w_tiles, int h_chunks
) {
    constexpr int D = 1024;
    constexpr int Do = 510;
    constexpr int D_TILES = 8; // 8 * 64 = 512 >= 510
    constexpr int UD = 512;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    if (global_warp >= D_TILES * w_tiles) return;

    const int d_tile = global_warp % D_TILES;
    const int w_tile = global_warp / D_TILES;

    const int d0 = d_tile * 64;
    const int w0 = w_tile * TW;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    const bool lane_writes = (d0 + (lane << 1) < Do); // both d0 and Do=510 are even -> float2 exact!

    // Warp-private H ring buffer: 4 * TW * 32 float2 = 8 KB/warp for TW=8 -> ZERO __syncthreads()!
    __shared__ float2 ring[WARPS_PER_CTA][4][TW][32];

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const int f4_base = d0 >> 1; // d0 / 2 float4s

    auto dmax_from_row_f4 = [&](const float* row, const float4& v) -> float2 {
        float e0 = v.x;
        float e1 = v.z;
        float prev_e1 = __shfl_up_sync(0xffffffffu, e1, 1);
        float next_e0 = __shfl_down_sync(0xffffffffu, e0, 1);
        float next_e1 = __shfl_down_sync(0xffffffffu, e1, 1);
        float next2_e0 = __shfl_down_sync(0xffffffffu, e0, 2);

        if (lane == 0) {
            prev_e1 = (d0 > 0) ? __ldg(row + ((d0 - 1) << 1)) : -INFINITY;
        }
        if (lane == 30) {
            next2_e0 = (d0 + 64 < UD) ? __ldg(row + ((d0 + 64) << 1)) : -INFINITY;
        }
        if (lane == 31) {
            if (d0 + 64 < UD) {
                float4 vr0 = load_f4_ca(reinterpret_cast<const float4*>(row) + f4_base + 32);
                next_e0 = vr0.x;
                next_e1 = vr0.z;
                next2_e0 = (d0 + 66 < UD) ? __ldg(row + ((d0 + 66) << 1)) : -INFINITY;
            } else {
                next_e0 = -INFINITY;
                next_e1 = -INFINITY;
                next2_e0 = -INFINITY;
            }
        }
        float mid = fmaxf(fmaxf(e0, e1), fmaxf(next_e0, next_e1));
        return make_float2(fmaxf(prev_e1, mid), fmaxf(mid, next2_e0));
    };

    const int u_h_start = h0 - 1;
    const int u_h_end = h1 + 2;

    for (int u_h = u_h_start; u_h <= u_h_end; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const int slot = (u_h - u_h_start) & 3;
        const bool do_emit = (u_h >= h0 + 3);
        const int emit_h = u_h - 3;

        if (!h_valid) {
            if (lane_writes) {
                for (int wi = 0; wi < tw_act; ++wi) {
                    if (do_emit) {
                        float2 r0 = ring[warp][0][wi][lane];
                        float2 r1 = ring[warp][1][wi][lane];
                        float2 r2 = ring[warp][2][wi][lane];
                        float2 r3 = ring[warp][3][wi][lane];
                        float2 res = make_float2(
                            fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x)),
                            fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y)));
                        float2* out2 = reinterpret_cast<float2*>(
                            output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + d0);
                        store_f2_cs(out2 + lane, res);
                    }
                    ring[warp][slot][wi][lane] = make_float2(-INFINITY, -INFINITY);
                }
            }
            continue;
        }

        const float* plane_ptr = input + (size_t)(u_h << 1) * W_sz * D_sz;
        float2 w0r = make_float2(-INFINITY, -INFINITY);
        float2 w1r = make_float2(-INFINITY, -INFINITY);
        float2 w2r = make_float2(-INFINITY, -INFINITY);
        float2 w3r = make_float2(-INFINITY, -INFINITY);

        const int u_w_start = w0 - 1;
        const int u_w_end = w1 + 2;

        // Issue 2 rows in flight at a time for 2x MLP!
        int u_w = u_w_start;
        for (; u_w + 1 <= u_w_end; u_w += 2) {
            const bool va = ((unsigned)u_w < (unsigned)UW);
            const bool vb = ((unsigned)(u_w + 1) < (unsigned)UW);
            const float* row_a = va ? (plane_ptr + (size_t)(u_w << 1) * D_sz) : nullptr;
            const float* row_b = vb ? (plane_ptr + (size_t)((u_w + 1) << 1) * D_sz) : nullptr;

            float4 fa = va ? load_f4_ca(reinterpret_cast<const float4*>(row_a) + f4_base + lane)
                           : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float4 fb = vb ? load_f4_ca(reinterpret_cast<const float4*>(row_b) + f4_base + lane)
                           : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

            float2 cura = va ? dmax_from_row_f4(row_a, fa) : make_float2(-INFINITY, -INFINITY);
            float2 curb = vb ? dmax_from_row_f4(row_b, fb) : make_float2(-INFINITY, -INFINITY);

            // Step A (u_w)
            if (u_w >= w0 + 3) {
                int wi = u_w - 3 - w0;
                float2 p2d = make_float2(
                    fmaxf(fmaxf(fmaxf(w0r.x, w1r.x), fmaxf(w2r.x, w3r.x)), cura.x),
                    fmaxf(fmaxf(fmaxf(w0r.y, w1r.y), fmaxf(w2r.y, w3r.y)), cura.y));
                if (do_emit && lane_writes) {
                    float2 r0 = ring[warp][0][wi][lane];
                    float2 r1 = ring[warp][1][wi][lane];
                    float2 r2 = ring[warp][2][wi][lane];
                    float2 r3 = ring[warp][3][wi][lane];
                    float2 res = make_float2(
                        fmaxf(fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x)), p2d.x),
                        fmaxf(fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y)), p2d.y));
                    float2* out2 = reinterpret_cast<float2*>(
                        output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + d0);
                    store_f2_cs(out2 + lane, res);
                }
                ring[warp][slot][wi][lane] = p2d;
            }
            w0r = w1r; w1r = w2r; w2r = w3r; w3r = cura;

            // Step B (u_w + 1)
            if (u_w + 1 >= w0 + 3) {
                int wi = u_w + 1 - 3 - w0;
                float2 p2d = make_float2(
                    fmaxf(fmaxf(fmaxf(w0r.x, w1r.x), fmaxf(w2r.x, w3r.x)), curb.x),
                    fmaxf(fmaxf(fmaxf(w0r.y, w1r.y), fmaxf(w2r.y, w3r.y)), curb.y));
                if (do_emit && lane_writes) {
                    float2 r0 = ring[warp][0][wi][lane];
                    float2 r1 = ring[warp][1][wi][lane];
                    float2 r2 = ring[warp][2][wi][lane];
                    float2 r3 = ring[warp][3][wi][lane];
                    float2 res = make_float2(
                        fmaxf(fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x)), p2d.x),
                        fmaxf(fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y)), p2d.y));
                    float2* out2 = reinterpret_cast<float2*>(
                        output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + d0);
                    store_f2_cs(out2 + lane, res);
                }
                ring[warp][slot][wi][lane] = p2d;
            }
            w0r = w1r; w1r = w2r; w2r = w3r; w3r = curb;
        }
        // Tail single row if (u_w_end - u_w_start + 1) is odd
        if (u_w <= u_w_end) {
            const bool va = ((unsigned)u_w < (unsigned)UW);
            const float* row_a = va ? (plane_ptr + (size_t)(u_w << 1) * D_sz) : nullptr;
            float4 fa = va ? load_f4_ca(reinterpret_cast<const float4*>(row_a) + f4_base + lane)
                           : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float2 cura = va ? dmax_from_row_f4(row_a, fa) : make_float2(-INFINITY, -INFINITY);
            if (u_w >= w0 + 3) {
                int wi = u_w - 3 - w0;
                float2 p2d = make_float2(
                    fmaxf(fmaxf(fmaxf(w0r.x, w1r.x), fmaxf(w2r.x, w3r.x)), cura.x),
                    fmaxf(fmaxf(fmaxf(w0r.y, w1r.y), fmaxf(w2r.y, w3r.y)), cura.y));
                if (do_emit && lane_writes) {
                    float2 r0 = ring[warp][0][wi][lane];
                    float2 r1 = ring[warp][1][wi][lane];
                    float2 r2 = ring[warp][2][wi][lane];
                    float2 r3 = ring[warp][3][wi][lane];
                    float2 res = make_float2(
                        fmaxf(fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x)), p2d.x),
                        fmaxf(fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y)), p2d.y));
                    float2* out2 = reinterpret_cast<float2*>(
                        output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + d0);
                    store_f2_cs(out2 + lane, res);
                }
                ring[warp][slot][wi][lane] = p2d;
            }
        }
    }
}

// ============================================================================
// Specialized Kernel 4: K=3, S=2, P=1, dil=1, D == 512 (Do == 256)
// 100% WARP-INDEPENDENT! ZERO __syncthreads()! ZERO SMEM for D!
// Each warp owns 64 d_out (32 float4s -> 100% warp-shuffle D-max) x TW w_out.
// ============================================================================
template <int TW, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void maxpool3d_k3_s2_p1_d1_512_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int w_tiles, int h_chunks
) {
    constexpr int D = 512;
    constexpr int Do = 256;
    constexpr int D_TILES = 4; // 4 * 64 = 256 exact!

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    if (global_warp >= D_TILES * w_tiles) return;

    const int d_tile = global_warp % D_TILES;
    const int w_tile = global_warp / D_TILES;

    const int d0 = d_tile * 64;
    const int f4_base = d_tile * 32;
    const int w0 = w_tile * TW;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float2 prev_h[WARPS_PER_CTA][TW][32]; // 2 KB/warp for TW=8

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;

    auto dmax_row = [&](const float* row, const float4& v) -> float2 {
        float prev_w = __shfl_up_sync(0xffffffffu, v.w, 1);
        if (lane == 0) {
            prev_w = (d0 > 0) ? __ldg(row + (d0 << 1) - 1) : -INFINITY;
        }
        return make_float2(fmaxf(prev_w, fmaxf(v.x, v.y)), fmaxf(v.y, fmaxf(v.z, v.w)));
    };

    auto process_plane = [&](int h_in, int mode, int emit_h) {
        if ((unsigned)h_in >= (unsigned)H) {
            if (mode == 0) {
                for (int wi = 0; wi < tw_act; ++wi) prev_h[warp][wi][lane] = make_float2(-INFINITY, -INFINITY);
            } else if (mode == 2) {
                for (int wi = 0; wi < tw_act; ++wi) {
                    float2* out2 = reinterpret_cast<float2*>(
                        output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + d0);
                    store_f2_cs(out2 + lane, prev_h[warp][wi][lane]);
                    prev_h[warp][wi][lane] = make_float2(-INFINITY, -INFINITY);
                }
            }
            return;
        }

        const float* plane_ptr = input + (size_t)h_in * W_sz * D_sz;
        float2 prev_w = make_float2(-INFINITY, -INFINITY);
        int w_pre = w0 * 2 - 1;
        if ((unsigned)w_pre < (unsigned)W) {
            const float* rp = plane_ptr + (size_t)w_pre * D_sz;
            float4 vp = load_f4_ca(reinterpret_cast<const float4*>(rp) + f4_base + lane);
            prev_w = dmax_row(rp, vp);
        }

        for (int wi = 0; wi < tw_act; ++wi) {
            int r0 = (w0 + wi) * 2;
            int r1 = r0 + 1;
            const bool vr0 = ((unsigned)r0 < (unsigned)W);
            const bool vr1 = ((unsigned)r1 < (unsigned)W);
            const float* ptr0 = vr0 ? (plane_ptr + (size_t)r0 * D_sz) : nullptr;
            const float* ptr1 = vr1 ? (plane_ptr + (size_t)r1 * D_sz) : nullptr;

            float4 va = vr0 ? load_f4_ca(reinterpret_cast<const float4*>(ptr0) + f4_base + lane)
                            : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float4 vb = vr1 ? load_f4_ca(reinterpret_cast<const float4*>(ptr1) + f4_base + lane)
                            : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

            float2 da = vr0 ? dmax_row(ptr0, va) : make_float2(-INFINITY, -INFINITY);
            float2 db = vr1 ? dmax_row(ptr1, vb) : make_float2(-INFINITY, -INFINITY);

            float2 p2d = make_float2(
                fmaxf(prev_w.x, fmaxf(da.x, db.x)),
                fmaxf(prev_w.y, fmaxf(da.y, db.y)));
            prev_w = db;

            if (mode == 0) {
                prev_h[warp][wi][lane] = p2d;
            } else if (mode == 1) {
                float2 old = prev_h[warp][wi][lane];
                prev_h[warp][wi][lane] = make_float2(fmaxf(old.x, p2d.x), fmaxf(old.y, p2d.y));
            } else {
                float2 old = prev_h[warp][wi][lane];
                float2* out2 = reinterpret_cast<float2*>(
                    output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + d0);
                store_f2_cs(out2 + lane, make_float2(fmaxf(old.x, p2d.x), fmaxf(old.y, p2d.y)));
                prev_h[warp][wi][lane] = p2d;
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
// 100% WARP-INDEPENDENT! ZERO __syncthreads()! ZERO SMEM for D!
// Direct strided-3 __ldg + __shfl_up/down_sync (each 32B sector fully utilized).
// ============================================================================
template <int TW, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void maxpool3d_k3_s3_p1_d3_512_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int w_tiles, int h_chunks
) {
    constexpr int D = 512;
    constexpr int Do = 170;
    constexpr int D_TILES = 6; // 6 * 32 = 192 >= 170
    const int UH = (H >= 3) ? ((H - 3) / 3 + 1) : 0;
    const int UW = (W >= 3) ? ((W - 3) / 3 + 1) : 0;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    if (global_warp >= D_TILES * w_tiles) return;

    const int d_tile = global_warp % D_TILES;
    const int w_tile = global_warp / D_TILES;

    const int d0 = d_tile * 32;
    const int u_d = d0 + lane;
    const int d_in = 3 * u_d + 2;
    const bool lane_valid = (u_d < Do);

    const int w0 = w_tile * TW;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float ring_h[WARPS_PER_CTA][2][TW][32];
    #pragma unroll
    for (int wi = 0; wi < TW; ++wi) {
        ring_h[warp][0][wi][lane] = -INFINITY;
        ring_h[warp][1][wi][lane] = -INFINITY;
    }

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;

    auto dmax_row = [&](const float* row) -> float {
        float val = (d_in < D) ? __ldg(row + d_in) : -INFINITY;
        float prev = __shfl_up_sync(0xffffffffu, val, 1);
        float next = __shfl_down_sync(0xffffffffu, val, 1);
        if (lane == 0) {
            int dm = 3 * (d0 - 1) + 2;
            prev = (dm >= 0) ? __ldg(row + dm) : -INFINITY;
        }
        if (lane == 31) {
            int dp = 3 * (d0 + 32) + 2;
            next = (dp < D) ? __ldg(row + dp) : -INFINITY;
        }
        return fmaxf(prev, fmaxf(val, next));
    };

    const int u_h_start = h0 - 1;
    const int u_h_end = h1;
    for (int u_h = u_h_start; u_h <= u_h_end; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const bool do_emit = (u_h >= h0 + 1);
        const int emit_h = u_h - 1;
        const int slot = (u_h - u_h_start) & 1;

        const float* plane_ptr = h_valid ? (input + (size_t)(3 * u_h + 2) * W_sz * D_sz) : nullptr;
        float w_r0 = -INFINITY, w_r1 = -INFINITY;

        for (int u_w = w0 - 1; u_w <= w1; ++u_w) {
            float cur = (h_valid && (unsigned)u_w < (unsigned)UW)
                        ? dmax_row(plane_ptr + (size_t)(3 * u_w + 2) * D_sz)
                        : -INFINITY;
            if (u_w >= w0 + 1) {
                int wi = u_w - 1 - w0;
                float p2d = fmaxf(w_r0, fmaxf(w_r1, cur));
                if (do_emit && lane_valid) {
                    store_f32_cs(output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do + u_d,
                                 fmaxf(ring_h[warp][0][wi][lane], fmaxf(ring_h[warp][1][wi][lane], p2d)));
                }
                ring_h[warp][slot][wi][lane] = p2d;
            }
            w_r0 = w_r1;
            w_r1 = cur;
        }
    }
}

// ============================================================================
// Specialized Kernel 6: K=2, S=2, P=0, dil=2, D == 256 (Do == 127)
// 100% WARP-INDEPENDENT! ZERO __syncthreads()! ZERO SMEM for D!
// ============================================================================
template <int TW, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32) void maxpool3d_k2_s2_p0_d2_256_warp_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo,
    int w_tiles, int h_chunks
) {
    constexpr int D = 256;
    constexpr int Do = 127;
    constexpr int D_TILES = 2; // 2 * 64 = 128 >= 127
    constexpr int UD = 128;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp;
    if (global_warp >= D_TILES * w_tiles) return;

    const int d_tile = global_warp % D_TILES;
    const int w_tile = global_warp / D_TILES;

    const int d0 = d_tile * 64;
    const int f4_base = d0 >> 1;
    const int w0 = w_tile * TW;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = (Ho * (int)blockIdx.y) / h_chunks;
    const int h1 = (Ho * ((int)blockIdx.y + 1)) / h_chunks;
    if (h0 >= h1) return;

    __shared__ float2 prev_h[WARPS_PER_CTA][TW][32];
    #pragma unroll
    for (int wi = 0; wi < TW; ++wi) prev_h[warp][wi][lane] = make_float2(-INFINITY, -INFINITY);

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;

    auto dmax_row = [&](const float* row) -> float2 {
        float4 v = load_f4_ca(reinterpret_cast<const float4*>(row) + f4_base + lane);
        float e0 = v.x, e1 = v.z;
        float next_e0 = __shfl_down_sync(0xffffffffu, e0, 1);
        if (lane == 31) {
            next_e0 = (d0 + 64 < UD) ? __ldg(row + ((d0 + 64) << 1)) : -INFINITY;
        }
        return make_float2(fmaxf(e0, e1), fmaxf(e1, next_e0));
    };

    for (int u_h = h0; u_h <= h1; ++u_h) {
        const bool h_valid = ((unsigned)u_h < (unsigned)UH);
        const bool do_emit = (u_h >= h0 + 1);
        const int emit_h = u_h - 1;
        const float* plane_ptr = h_valid ? (input + (size_t)(u_h << 1) * W_sz * D_sz) : nullptr;

        float2 prev_w = make_float2(-INFINITY, -INFINITY);
        for (int u_w = w0; u_w <= w1; ++u_w) {
            float2 cur = (h_valid && (unsigned)u_w < (unsigned)UW)
                         ? dmax_row(plane_ptr + (size_t)(u_w << 1) * D_sz)
                         : make_float2(-INFINITY, -INFINITY);
            if (u_w >= w0 + 1) {
                int wi = u_w - 1 - w0;
                float2 p2d = make_float2(fmaxf(prev_w.x, cur.x), fmaxf(prev_w.y, cur.y));
                if (do_emit) {
                    float2 old = prev_h[warp][wi][lane];
                    float* out_row = output + ((size_t)emit_h * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do;
                    int d_a = d0 + (lane << 1);
                    if (d_a < Do) store_f32_cs(out_row + d_a, fmaxf(old.x, p2d.x));
                    if (d_a + 1 < Do) store_f32_cs(out_row + d_a + 1, fmaxf(old.y, p2d.y));
                }
                prev_h[warp][wi][lane] = p2d;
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

    // 2. K=7, S=3, P=3, dil=1, D == 1024 (100% warp-local, zero __syncthreads!)
    if (kernel_size == 7 && stride == 3 && padding == 3 && dilation == 1 &&
        Di == 1024 && Do == 342) {
        constexpr int TW = 8;
        constexpr int WARPS = 4;
        int w_tiles = (Wo + TW - 1) / TW;
        int total_warps = 11 * w_tiles;
        int wd_ctas = (total_warps + WARPS - 1) / WARPS;
        int h_chunks = (Ho >= 4) ? 4 : Ho; // 4 chunks -> 48 MB L2 working set (< 60 MB H20 L2!)
        dim3 grid(wd_ctas, h_chunks);
        maxpool3d_k7_s3_p3_d1_1024_warp_kernel<TW, WARPS><<<grid, WARPS * 32>>>(
            input, output, Hi, Wi, Ho, Wo, w_tiles, h_chunks);
        return;
    }

    // 3. K=5, S=2, P=2, dil=2, D == 1024 (100% warp-local, zero __syncthreads, float2 stores!)
    if (kernel_size == 5 && stride == 2 && padding == 2 && dilation == 2 &&
        Di == 1024 && Do == 510) {
        constexpr int TW = 8;
        constexpr int WARPS = 4;
        int w_tiles = (Wo + TW - 1) / TW;
        int total_warps = 8 * w_tiles;
        int wd_ctas = (total_warps + WARPS - 1) / WARPS;
        int h_chunks = (Ho >= 6) ? 6 : Ho;
        dim3 grid(wd_ctas, h_chunks);
        maxpool3d_k5_s2_p2_d2_1024_warp_kernel<TW, WARPS><<<grid, WARPS * 32>>>(
            input, output, Hi, Wi, Ho, Wo, w_tiles, h_chunks);
        return;
    }

    // 4. K=3, S=2, P=1, dil=1, D == 512 (100% warp-local, zero __syncthreads!)
    if (kernel_size == 3 && stride == 2 && padding == 1 && dilation == 1 &&
        Di == 512 && Do == 256) {
        constexpr int TW = 8;
        constexpr int WARPS = 4;
        int w_tiles = (Wo + TW - 1) / TW;
        int total_warps = 4 * w_tiles;
        int wd_ctas = (total_warps + WARPS - 1) / WARPS;
        int h_chunks = (Ho >= 16) ? 16 : Ho;
        dim3 grid(wd_ctas, h_chunks);
        maxpool3d_k3_s2_p1_d1_512_warp_kernel<TW, WARPS><<<grid, WARPS * 32>>>(
            input, output, Hi, Wi, Ho, Wo, w_tiles, h_chunks);
        return;
    }

    // 5. K=3, S=3, P=1, dil=3, D == 512 (100% warp-local, zero __syncthreads!)
    if (kernel_size == 3 && stride == 3 && padding == 1 && dilation == 3 &&
        Di == 512 && Do == 170) {
        constexpr int TW = 4;
        constexpr int WARPS = 4;
        int w_tiles = (Wo + TW - 1) / TW;
        int total_warps = 6 * w_tiles;
        int wd_ctas = (total_warps + WARPS - 1) / WARPS;
        int h_chunks = (Ho >= 17) ? 17 : Ho;
        dim3 grid(wd_ctas, h_chunks);
        maxpool3d_k3_s3_p1_d3_512_warp_kernel<TW, WARPS><<<grid, WARPS * 32>>>(
            input, output, Hi, Wi, Ho, Wo, w_tiles, h_chunks);
        return;
    }

    // 6. K=2, S=2, P=0, dil=2, D == 256 (100% warp-local, zero __syncthreads!)
    if (kernel_size == 2 && stride == 2 && padding == 0 && dilation == 2 &&
        Di == 256 && Do == 127) {
        constexpr int TW = 4;
        constexpr int WARPS = 4;
        int w_tiles = (Wo + TW - 1) / TW;
        int total_warps = 2 * w_tiles;
        int wd_ctas = (total_warps + WARPS - 1) / WARPS;
        int h_chunks = (Ho >= 16) ? 16 : Ho;
        dim3 grid(wd_ctas, h_chunks);
        maxpool3d_k2_s2_p0_d2_256_warp_kernel<TW, WARPS><<<grid, WARPS * 32>>>(
            input, output, Hi, Wi, Ho, Wo, w_tiles, h_chunks);
        return;
    }

    // General fallback
    dim3 blk(256);
    dim3 grid((Do + 255) / 256, Wo, Ho);
    maxpool3d_general_kernel<<<grid, blk>>>(
        input, kernel_size, stride, padding, dilation, output, Hi, Wi, Di, Ho, Wo, Do);
}
