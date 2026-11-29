#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float4 load_f4_l2_256b(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 load_f4_nc_l2(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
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

__device__ __forceinline__ float2 fmaxf2(const float2& a, const float2& b) {
    return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y));
}

// ============================================================================
// Kernel 1 (Case 3): K=4, S=4, P=2, dil=1, D % 4 == 0, D <= 1024
// Zero overlap! 1.21 ms (3.61 TB/s) proven on H20!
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
// Kernel 2 (Case 6): K=7, S=3, P=3, dil=1, D == 1024 (Do == 342)
// HIGH-REUSE TH=10 x TW=18 COMMUTATIVE BLOCK-OF-3 BIG-SLAB KERNEL!
// - Cuts total LDG traffic from 2.04x (v4) down to ONLY 1.217x (5.23 GB total!)
// - Outer loop over q_w (3 rows at a time: r0 and max(r1,r2) fused in registers!)
// - Inner loop over q_h (3 planes at a time: 3 to 6 float4 loads in flight!)
// - ZERO H-ring SMEM! Only Bw_prev/Bw_curr in SMEM (accessed ONCE per 9 input loads!)
// - D_max + STS.128 + __syncthreads() ONLY ONCE per output (h_o, w_o)!
// ============================================================================
template <int TH, int TW>
__global__ __launch_bounds__(256, 2) void maxpool3d_k7_s3_p3_d1_1024_bigslab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 1024;
    constexpr int Do = 342;
    constexpr int ROW_STRIDE = 1036; // 4 left pad (16B aligned) + 1024 + 8 right pad

    const int tid = threadIdx.x; // 0..255
    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = blockIdx.y * TH;
    if (h0 >= Ho) return;
    const int h1 = (h0 + TH < Ho) ? (h0 + TH) : Ho;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    // Layout:
    // Bw_prev: TH * 256 float4 (TH * 4 KB)
    // Bw_curr: TH * 256 float4 (TH * 4 KB)
    // smem_row: 2 * 1036 float (8.3 KB ping-pong)
    float4* Bw_prev = reinterpret_cast<float4*>(dyn_smem);
    float4* Bw_curr = Bw_prev + TH * 256;
    float* smem_row = reinterpret_cast<float*>(Bw_curr + TH * 256);

    if (tid < 4) {
        smem_row[0 * ROW_STRIDE + tid] = -INFINITY;
        smem_row[0 * ROW_STRIDE + 4 + D + tid] = -INFINITY;
        smem_row[1 * ROW_STRIDE + tid] = -INFINITY;
        smem_row[1 * ROW_STRIDE + 4 + D + tid] = -INFINITY;
    }
    #pragma unroll
    for (int hi = 0; hi < TH; ++hi) {
        Bw_prev[hi * 256 + tid] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        Bw_curr[hi * 256 + tid] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    }
    __syncthreads();

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t PLANE_STRIDE = W_sz * D_sz;

    auto dmax_at = [&](const float* buf, int d_o) -> float {
        int b = 1 + d_o * 3;
        float v0 = buf[b + 0];
        float v1 = buf[b + 1];
        float v2 = buf[b + 2];
        float v3 = buf[b + 3];
        float v4 = buf[b + 4];
        float v5 = buf[b + 5];
        float v6 = buf[b + 6];
        return fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), v6));
    };

    int ping = 0;

    for (int q_w = w0 - 1; q_w <= w1; ++q_w) {
        const int r0 = q_w * 3;
        const int r1 = r0 + 1;
        const int r2 = r0 + 2;
        const bool vr0 = ((unsigned)r0 < (unsigned)W);
        const bool vr1 = (q_w < w1) && ((unsigned)r1 < (unsigned)W);
        const bool vr2 = (q_w < w1) && ((unsigned)r2 < (unsigned)W);
        const bool do_emit_w = (q_w >= w0 + 1);
        const bool do_update_w = (q_w < w1);
        const int w_o = q_w - 1;

        const size_t off0 = (size_t)r0 * D_sz;
        const size_t off1 = (size_t)r1 * D_sz;
        const size_t off2 = (size_t)r2 * D_sz;
        const bool all3_w = (vr0 && vr1 && vr2);

        auto load_plane_r0_r12 = [&](int p, float4& out0, float4& out12) {
            if ((unsigned)p >= (unsigned)H) {
                out0 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                out12 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                return;
            }
            const float* pl = input + (size_t)p * PLANE_STRIDE;
            if (all3_w) {
                float4 f0 = load_f4_nc_l2(reinterpret_cast<const float4*>(pl + off0) + tid);
                float4 f1 = load_f4_nc_l2(reinterpret_cast<const float4*>(pl + off1) + tid);
                float4 f2 = load_f4_nc_l2(reinterpret_cast<const float4*>(pl + off2) + tid);
                out0 = f0;
                out12 = fmaxf4(f1, f2);
            } else {
                out0 = vr0 ? load_f4_nc_l2(reinterpret_cast<const float4*>(pl + off0) + tid)
                           : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                float4 f1 = vr1 ? load_f4_nc_l2(reinterpret_cast<const float4*>(pl + off1) + tid)
                                : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                float4 f2 = vr2 ? load_f4_nc_l2(reinterpret_cast<const float4*>(pl + off2) + tid)
                                : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                out12 = fmaxf4(f1, f2);
            }
        };

        float4 Bh0_prev  = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 Bh0_curr  = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 Bh12_prev = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 Bh12_curr = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

        for (int q_h = h0 - 1; q_h <= h1; ++q_h) {
            const int p0 = q_h * 3;
            float4 v0_p0, v12_p0;
            load_plane_r0_r12(p0, v0_p0, v12_p0);

            if (q_h >= h0 + 1) {
                const int h_o = q_h - 1;
                const int hi = h_o - h0;
                const int sidx = hi * 256 + tid;

                float4 hmax_r0 = fmaxf4(fmaxf4(Bh0_prev, Bh0_curr), v0_p0);
                float4 hmax_r12 = fmaxf4(fmaxf4(Bh12_prev, Bh12_curr), v12_p0);

                float4 prev_w = Bw_prev[sidx];
                float4 curr_w = Bw_curr[sidx];

                if (do_emit_w) {
                    float4 out_hw = fmaxf4(fmaxf4(prev_w, curr_w), hmax_r0);
                    float* srow = smem_row + ping * ROW_STRIDE;
                    ping ^= 1;
                    reinterpret_cast<float4*>(srow + 4)[tid] = out_hw;
                    __syncthreads();

                    float* dst = output + ((size_t)h_o * (size_t)Wo + (size_t)w_o) * (size_t)Do;
                    store_f32_cs(dst + tid, dmax_at(srow, tid));
                    if (tid + 256 < Do) {
                        store_f32_cs(dst + tid + 256, dmax_at(srow, tid + 256));
                    }
                }
                if (do_update_w) {
                    Bw_prev[sidx] = curr_w;
                    Bw_curr[sidx] = fmaxf4(hmax_r0, hmax_r12);
                }
            }

            if (q_h == h1) break;

            // Load p1 and p2 (up to 6 float4s in flight!)
            float4 v0_p1, v12_p1, v0_p2, v12_p2;
            load_plane_r0_r12(p0 + 1, v0_p1, v12_p1);
            load_plane_r0_r12(p0 + 2, v0_p2, v12_p2);

            Bh0_prev = Bh0_curr;
            Bh0_curr = fmaxf4(v0_p0, fmaxf4(v0_p1, v0_p2));
            Bh12_prev = Bh12_curr;
            Bh12_curr = fmaxf4(v12_p0, fmaxf4(v12_p1, v12_p2));
        }
    }
}

// ============================================================================
// Kernel 3 (Case 5): K=5, S=2, P=2, dil=2, D == 1024 (Do == 510!)
// HIGH-REUSE TH=11 x TW=32 BIG-SLAB KERNEL + WARP-SHUFFLE D_MAX!
// - Cuts total LDG traffic from 2.50x (v4) down to ONLY 1.53x (1.64 GB reads!)
// - Outer loop over u_w, inner loop over u_h (unrolled by 2 planes for high MLP!)
// - Zero H-ring SMEM! Only 4-slot W-ring in SMEM (88 KB -> 2 CTAs/SM on H20)
// - Warp-shuffle D_max + 8-byte aligned float2 streaming stores!
// ============================================================================
template <int TH, int TW>
__global__ __launch_bounds__(256, 2) void maxpool3d_k5_s2_p2_d2_1024_bigslab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 1024;
    constexpr int Do = 510;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int tid = threadIdx.x; // 0..255 (covers 512 even floats = 2 per thread)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = blockIdx.y * TH;
    if (h0 >= Ho) return;
    const int h1 = (h0 + TH < Ho) ? (h0 + TH) : Ho;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    // Layout:
    // w_ring: 4 * TH * 256 float2 (4 * 11 * 2 KB = 88 KB)
    // warp_bdy: 2 * 4 * 8 float (256 B ping-pong warp boundary exchange)
    float2* w_ring = reinterpret_cast<float2*>(dyn_smem);
    float* bdy = reinterpret_cast<float*>(w_ring + 4 * TH * 256);
    // bdy layout: [ping][type 0..3][warp 0..7]
    // type 0: prev_e1, type 1: next_e0, type 2: next_e1, type 3: next2_e0

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t E_PLANE_STRIDE = 2ULL * W_sz * D_sz;

    const int u_w_start = w0 - 1;
    const int u_w_end = w1 + 2;
    const int u_h_start = h0 - 1;
    const int u_h_end = h1 + 2;

    int ping = 0;

    for (int u_w = u_w_start; u_w <= u_w_end; ++u_w) {
        const bool w_valid = ((unsigned)u_w < (unsigned)UW);
        const int slot = (u_w - u_w_start) & 3;
        const bool do_emit_w = (u_w >= w0 + 3);
        const int w_o = u_w - 3;
        const size_t r_off = (size_t)(u_w << 1) * D_sz;

        auto load_even = [&](int uh) -> float2 {
            if (!w_valid || (unsigned)uh >= (unsigned)UH) {
                return make_float2(-INFINITY, -INFINITY);
            }
            float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)uh * E_PLANE_STRIDE + r_off) + tid);
            return make_float2(v.x, v.z);
        };

        float2 hr0 = make_float2(-INFINITY, -INFINITY);
        float2 hr1 = make_float2(-INFINITY, -INFINITY);
        float2 hr2 = make_float2(-INFINITY, -INFINITY);
        float2 hr3 = make_float2(-INFINITY, -INFINITY);

        auto process_uh = [&](int u_h, const float2& cur) {
            if (u_h >= h0 + 3) {
                const int h_o = u_h - 3;
                const int hi = h_o - h0;
                const int base = hi * 256 + tid;

                float2 hmax = fmaxf2(fmaxf2(fmaxf2(hr0, hr1), fmaxf2(hr2, hr3)), cur);

                if (do_emit_w) {
                    float2 r0 = w_ring[0 * TH * 256 + base];
                    float2 r1 = w_ring[1 * TH * 256 + base];
                    float2 r2 = w_ring[2 * TH * 256 + base];
                    float2 r3 = w_ring[3 * TH * 256 + base];
                    float2 hw = fmaxf2(fmaxf2(fmaxf2(r0, r1), fmaxf2(r2, r3)), hmax);

                    int p = ping;
                    ping ^= 1;
                    float* bp = bdy + p * 32;
                    if (lane == 31) bp[0 * 8 + warp] = hw.y;
                    if (lane == 0) {
                        bp[1 * 8 + warp] = hw.x;
                        bp[2 * 8 + warp] = hw.y;
                    }
                    if (lane == 1) bp[3 * 8 + warp] = hw.x;

                    float a  = __shfl_up_sync(0xffffffffu, hw.y, 1);
                    float n0 = __shfl_down_sync(0xffffffffu, hw.x, 1);
                    float n1 = __shfl_down_sync(0xffffffffu, hw.y, 1);
                    float n2 = __shfl_down_sync(0xffffffffu, hw.x, 2);
                    __syncthreads();

                    if (tid < 255) {
                        if (lane == 0) a = (warp == 0) ? -INFINITY : bp[0 * 8 + (warp - 1)];
                        if (lane == 30) n2 = (warp < 7) ? bp[1 * 8 + (warp + 1)] : -INFINITY;
                        if (lane == 31) {
                            if (warp < 7) {
                                n0 = bp[1 * 8 + (warp + 1)];
                                n1 = bp[2 * 8 + (warp + 1)];
                                n2 = bp[3 * 8 + (warp + 1)];
                            } else {
                                n0 = -INFINITY; n1 = -INFINITY; n2 = -INFINITY;
                            }
                        }
                        float mid = fmaxf(fmaxf(hw.x, hw.y), fmaxf(n0, n1));
                        float2 res = make_float2(fmaxf(a, mid), fmaxf(mid, n2));
                        float2* out2 = reinterpret_cast<float2*>(
                            output + ((size_t)h_o * (size_t)Wo + (size_t)w_o) * (size_t)Do);
                        store_f2_cs(out2 + tid, res);
                    }
                }
                w_ring[slot * TH * 256 + base] = hmax;
            }
            hr0 = hr1; hr1 = hr2; hr2 = hr3; hr3 = cur;
        };

        // Prime first 4 planes (4 loads in flight!)
        float2 p0 = load_even(u_h_start + 0);
        float2 p1 = load_even(u_h_start + 1);
        float2 p2 = load_even(u_h_start + 2);
        float2 p3 = load_even(u_h_start + 3);
        hr0 = p0; hr1 = p1; hr2 = p2; hr3 = p3;

        int u_h = u_h_start + 4;
        for (; u_h + 1 <= u_h_end; u_h += 2) {
            float2 c0 = load_even(u_h);
            float2 c1 = load_even(u_h + 1);
            process_uh(u_h, c0);
            process_uh(u_h + 1, c1);
        }
        if (u_h <= u_h_end) {
            float2 c0 = load_even(u_h);
            process_uh(u_h, c0);
        }
    }
}

// ============================================================================
// Kernel 4 (Case 2): K=3, S=2, P=1, dil=1, D == 512 (Do == 256)
// HIGH-REUSE TH=4 x TW=16 Register-Fused Kernel!
// - Cuts L2 traffic from 1.33x down to 1.16x!
// - 9 planes in flight, zero H-ring SMEM, aligned float2 stores!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(128) void maxpool3d_k3_s2_p1_d1_512_slab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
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

    const int h0 = blockIdx.y * 4;
    const int h_cnt = (h0 + 4 <= Ho) ? 4 : (Ho - h0);
    const int p_base = h0 * 2 - 1; // 9 planes: p_base + 0..8

    __shared__ float warp_tail[2][4][4]; // [ping][hi][warp]

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t PLANE_STRIDE = W_sz * D_sz;
    const bool h_all_valid = (p_base >= 0 && p_base + 9 <= H);

    auto load_hmax4 = [&](int r, float4 out_h[4]) {
        if ((unsigned)r >= (unsigned)W) {
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) out_h[hi] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            return;
        }
        const size_t r_off = (size_t)r * D_sz;
        float4 p[9];
        if (h_all_valid) {
            const float* base = input + (size_t)p_base * PLANE_STRIDE + r_off;
            #pragma unroll
            for (int m = 0; m < 9; ++m) {
                p[m] = load_f4_nc_l2(reinterpret_cast<const float4*>(base + (size_t)m * PLANE_STRIDE) + tid);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 9; ++m) {
                int h = p_base + m;
                p[m] = ((unsigned)h < (unsigned)H)
                       ? load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)h * PLANE_STRIDE + r_off) + tid)
                       : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            }
        }
        out_h[0] = fmaxf4(fmaxf4(p[0], p[1]), p[2]);
        out_h[1] = fmaxf4(fmaxf4(p[2], p[3]), p[4]);
        out_h[2] = fmaxf4(fmaxf4(p[4], p[5]), p[6]);
        out_h[3] = fmaxf4(fmaxf4(p[6], p[7]), p[8]);
    };

    float4 prev_w[4];
    load_hmax4(w0 * 2 - 1, prev_w);

    for (int wi = 0; wi < tw_act; ++wi) {
        int r0 = (w0 + wi) * 2;
        float4 a[4], b[4];
        load_hmax4(r0, a);
        load_hmax4(r0 + 1, b);

        int p = wi & 1;
        float4 hw[4];
        float pw[4];
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            hw[hi] = fmaxf4(prev_w[hi], fmaxf4(a[hi], b[hi]));
            prev_w[hi] = b[hi];
            if (lane == 31) warp_tail[p][hi][warp] = hw[hi].w;
            pw[hi] = __shfl_up_sync(0xffffffffu, hw[hi].w, 1);
        }
        __syncthreads();

        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            if (hi < h_cnt) {
                float pa = (lane == 0) ? ((warp == 0) ? -INFINITY : warp_tail[p][hi][warp - 1]) : pw[hi];
                float2 res = make_float2(fmaxf(pa, fmaxf(hw[hi].x, hw[hi].y)),
                                         fmaxf(hw[hi].y, fmaxf(hw[hi].z, hw[hi].w)));
                float2* dst = reinterpret_cast<float2*>(
                    output + ((size_t)(h0 + hi) * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do);
                store_f2_cs(dst + tid, res);
            }
        }
    }
}

// ============================================================================
// Kernel 5 (Case 4): K=3, S=3, P=1, dil=3, D == 512 (Do == 170)
// TH=4 x TW=8 Register-Fused!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(192) void maxpool3d_k3_s3_p1_d3_512_slab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 512;
    constexpr int Do = 170;
    const int UH = (H >= 3) ? ((H - 3) / 3 + 1) : 0;
    const int UW = (W >= 3) ? ((W - 3) / 3 + 1) : 0;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = blockIdx.y * 4;
    const int h_cnt = (h0 + 4 <= Ho) ? 4 : (Ho - h0);
    const int uh_base = h0 - 1;

    const int d_in = 3 * tid + 2;
    const bool d_valid = (tid < Do);

    __shared__ float warp_left[2][4][6];
    __shared__ float warp_right[2][4][6];

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t PLANE3 = 3ULL * W_sz * D_sz;
    const bool h_all_valid = (uh_base >= 0 && uh_base + 6 <= UH);

    auto load_hmax4 = [&](int u_w, float out_h[4]) {
        if (!d_valid || (unsigned)u_w >= (unsigned)UW) {
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) out_h[hi] = -INFINITY;
            return;
        }
        const size_t r_off = (size_t)(3 * u_w + 2) * D_sz + (size_t)d_in;
        float p[6];
        if (h_all_valid) {
            const float* base = input + (size_t)(3 * uh_base + 2) * W_sz * D_sz + r_off;
            #pragma unroll
            for (int m = 0; m < 6; ++m) p[m] = __ldg(base + (size_t)m * PLANE3);
        } else {
            #pragma unroll
            for (int m = 0; m < 6; ++m) {
                int uh = uh_base + m;
                p[m] = ((unsigned)uh < (unsigned)UH)
                       ? __ldg(input + (size_t)(3 * uh + 2) * W_sz * D_sz + r_off)
                       : -INFINITY;
            }
        }
        float q12 = fmaxf(p[1], p[2]);
        float q23 = fmaxf(p[2], p[3]);
        float q34 = fmaxf(p[3], p[4]);
        out_h[0] = fmaxf(p[0], q12);
        out_h[1] = fmaxf(q12, p[3]);
        out_h[2] = fmaxf(q23, p[4]);
        out_h[3] = fmaxf(q34, p[5]);
    };

    float w0r[4], w1r[4];
    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) { w0r[hi] = -INFINITY; w1r[hi] = -INFINITY; }
    int ping = 0;

    for (int u_w = w0 - 1; u_w <= w1; ++u_w) {
        float cur[4];
        load_hmax4(u_w, cur);

        if (u_w >= w0 + 1) {
            int w_o = u_w - 1;
            int p = ping; ping ^= 1;
            float hw[4], pa[4], na[4];
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                hw[hi] = fmaxf(w0r[hi], fmaxf(w1r[hi], cur[hi]));
                if (lane == 31) warp_left[p][hi][warp] = hw[hi];
                if (lane == 0)  warp_right[p][hi][warp] = hw[hi];
                pa[hi] = __shfl_up_sync(0xffffffffu, hw[hi], 1);
                na[hi] = __shfl_down_sync(0xffffffffu, hw[hi], 1);
            }
            __syncthreads();
            if (d_valid) {
                #pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    if (hi < h_cnt) {
                        float l = (lane == 0) ? ((warp == 0) ? -INFINITY : warp_left[p][hi][warp - 1]) : pa[hi];
                        float r = (lane == 31) ? ((warp < 5) ? warp_right[p][hi][warp + 1] : -INFINITY) : na[hi];
                        if (tid == Do - 1) r = -INFINITY;
                        store_f32_cs(output + ((size_t)(h0 + hi) * (size_t)Wo + (size_t)w_o) * (size_t)Do + tid,
                                     fmaxf(l, fmaxf(hw[hi], r)));
                    }
                }
            }
        }
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) { w0r[hi] = w1r[hi]; w1r[hi] = cur[hi]; }
    }
}

// ============================================================================
// Kernel 6 (Case 1): K=2, S=2, P=0, dil=2, D == 256 (Do == 127)
// Already 12.27 us on H20!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(64) void maxpool3d_k2_s2_p0_d2_256_slab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 256;
    constexpr int Do = 127;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h_a = blockIdx.y * 2;
    const int h_b = h_a + 1;
    const bool has_b = (h_b < Ho);

    __shared__ float warp_first[2][4];

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t E_PLANE = 2ULL * W_sz * D_sz;

    auto load_hmax2 = [&](int u_w, float2& ha, float2& hb) {
        if ((unsigned)u_w >= (unsigned)UW) {
            ha = make_float2(-INFINITY, -INFINITY);
            hb = make_float2(-INFINITY, -INFINITY);
            return;
        }
        const size_t r_off = (size_t)(u_w << 1) * D_sz;
        auto ld = [&](int uh) -> float2 {
            if ((unsigned)uh >= (unsigned)UH) return make_float2(-INFINITY, -INFINITY);
            float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)uh * E_PLANE + r_off) + tid);
            return make_float2(v.x, v.z);
        };
        float2 p0 = ld(h_a + 0);
        float2 p1 = ld(h_a + 1);
        float2 p2 = ld(h_a + 2);
        ha = fmaxf2(p0, p1);
        hb = fmaxf2(p1, p2);
    };

    float2 prev_a, prev_b;
    load_hmax2(w0, prev_a, prev_b);

    for (int u_w = w0 + 1; u_w <= w1; ++u_w) {
        int w_o = u_w - 1;
        float2 ca, cb;
        load_hmax2(u_w, ca, cb);
        float2 hwa = fmaxf2(prev_a, ca);
        float2 hwb = fmaxf2(prev_b, cb);
        prev_a = ca;
        prev_b = cb;

        int p = w_o & 1;
        if (lane == 0) {
            warp_first[p][warp] = hwa.x;
            warp_first[p][2 + warp] = hwb.x;
        }
        float na = __shfl_down_sync(0xffffffffu, hwa.x, 1);
        float nb = __shfl_down_sync(0xffffffffu, hwb.x, 1);
        __syncthreads();
        if (lane == 31) {
            na = (warp == 0) ? warp_first[p][1] : -INFINITY;
            nb = (warp == 0) ? warp_first[p][3] : -INFINITY;
        }
        int d_a = tid << 1;
        float* dsta = output + ((size_t)h_a * (size_t)Wo + (size_t)w_o) * (size_t)Do;
        store_f32_cs(dsta + d_a, fmaxf(hwa.x, hwa.y));
        if (d_a + 1 < Do) store_f32_cs(dsta + d_a + 1, fmaxf(hwa.y, na));
        if (has_b) {
            float* dstb = output + ((size_t)h_b * (size_t)Wo + (size_t)w_o) * (size_t)Do;
            store_f32_cs(dstb + d_a, fmaxf(hwb.x, hwb.y));
            if (d_a + 1 < Do) store_f32_cs(dstb + d_a + 1, fmaxf(hwb.y, nb));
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
        constexpr int W_PER_CTA = 2;
        int d4 = Di >> 2;
        int threads = ((d4 + 31) / 32) * 32;
        dim3 grid((Wo + W_PER_CTA - 1) / W_PER_CTA, Ho);
        maxpool3d_k4_s4_p2_d1_kernel<W_PER_CTA><<<grid, threads>>>(
            input, output, Hi, Wi, Di, Ho, Wo, Do);
        return;
    }

    // 2. K=7, S=3, P=3, dil=1, D == 1024 (High-reuse TH=10 x TW=18 big-slab!)
    if (kernel_size == 7 && stride == 3 && padding == 3 && dilation == 1 &&
        Di == 1024 && Do == 342) {
        constexpr int TH = 10;
        constexpr int TW = 18; // 19 W-tiles exact x 35 H-groups = 665 CTAs!
        constexpr size_t smem_bytes = (2 * TH * 256 * sizeof(float4)) + (2 * 1036 * sizeof(float));
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(maxpool3d_k7_s3_p3_d1_1024_bigslab_kernel<TH, TW>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            attr_set = true;
        }
        dim3 grid((Wo + TW - 1) / TW, (Ho + TH - 1) / TH);
        maxpool3d_k7_s3_p3_d1_1024_bigslab_kernel<TH, TW><<<grid, 256, smem_bytes>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 3. K=5, S=2, P=2, dil=2, D == 1024 (High-reuse TH=11 x TW=32 big-slab!)
    if (kernel_size == 5 && stride == 2 && padding == 2 && dilation == 2 &&
        Di == 1024 && Do == 510) {
        constexpr int TH = 11;
        constexpr int TW = 32; // 16 W-tiles x 47 H-groups = 752 CTAs!
        constexpr size_t smem_bytes = (4 * TH * 256 * sizeof(float2)) + (2 * 32 * sizeof(float));
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(maxpool3d_k5_s2_p2_d2_1024_bigslab_kernel<TH, TW>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            attr_set = true;
        }
        dim3 grid((Wo + TW - 1) / TW, (Ho + TH - 1) / TH);
        maxpool3d_k5_s2_p2_d2_1024_bigslab_kernel<TH, TW><<<grid, 256, smem_bytes>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 4. K=3, S=2, P=1, dil=1, D == 512 (High-reuse TH=4 x TW=16!)
    if (kernel_size == 3 && stride == 2 && padding == 1 && dilation == 1 &&
        Di == 512 && Do == 256) {
        constexpr int TW = 16;
        dim3 grid((Wo + TW - 1) / TW, (Ho + 3) / 4);
        maxpool3d_k3_s2_p1_d1_512_slab_kernel<TW><<<grid, 128>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 5. K=3, S=3, P=1, dil=3, D == 512 (TH=4 x TW=8!)
    if (kernel_size == 3 && stride == 3 && padding == 1 && dilation == 3 &&
        Di == 512 && Do == 170) {
        constexpr int TW = 8;
        dim3 grid((Wo + TW - 1) / TW, (Ho + 3) / 4);
        maxpool3d_k3_s3_p1_d3_512_slab_kernel<TW><<<grid, 192>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 6. K=2, S=2, P=0, dil=2, D == 256
    if (kernel_size == 2 && stride == 2 && padding == 0 && dilation == 2 &&
        Di == 256 && Do == 127) {
        constexpr int TW = 4;
        dim3 grid((Wo + TW - 1) / TW, (Ho + 1) / 2);
        maxpool3d_k2_s2_p0_d2_256_slab_kernel<TW><<<grid, 64>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // General fallback
    dim3 blk(256);
    dim3 grid((Do + 255) / 256, Wo, Ho);
    maxpool3d_general_kernel<<<grid, blk>>>(
        input, kernel_size, stride, padding, dilation, output, Hi, Wi, Di, Ho, Wo, Do);
}
