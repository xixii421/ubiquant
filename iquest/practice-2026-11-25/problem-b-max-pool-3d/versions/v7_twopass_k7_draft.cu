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

__device__ __forceinline__ float2 load_f2_l2_256b(const float2* ptr) {
    float2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.f32 {%0, %1}, [%2];"
                 : "=f"(v.x), "=f"(v.y)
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
// TWO-PASS BLOCK-OF-3 (H+DW Fused -> 320 MB float2 -> 1D H Combine)!
// Pass 1:
//   - Each CTA owns 1 disjoint q_h (3 planes: 3*q_h, 3*q_h+1, 3*q_h+2) x TW w_o!
//   - ZERO H overlap (1.000x HBM3 reads!), only 1.074x W overlap (TW=18)!
//   - Issues 9 float4 loads in flight (3 planes x 3 rows) just like Case 3!
//   - 100% register-only H+W reduction, 1 STS.128 + 1 sync per 9 input rows!
//   - Writes coalesced float2(P0, Bh) = 320 MB total!
// Pass 2:
//   - Ultra-fast 1D H-streaming kernel over flat (w_o, d_o):
//     output[q_h] = max(Bh[q_h - 1], Bh[q_h], P0[q_h + 1])!
//   - Reads 320 MB once, writes 160 MB once -> ~0.13 ms on H20!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(256) void maxpool3d_k7_s3_p3_pass1_kernel(
    const float* __restrict__ input,
    float2* __restrict__ tmp,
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

    const int q_h = blockIdx.y; // 0..Ho-1
    const int p0 = q_h * 3;
    const int p1 = p0 + 1;
    const int p2 = p0 + 2;
    const bool vp0 = (p0 < H);
    const bool vp1 = (p1 < H);
    const bool vp2 = (p2 < H);

    // Ping-pong SMEM for P0 and Bh rows (16.6 KB -> 6 CTAs/SM on H20!)
    __shared__ __align__(16) float smem[2][2][ROW_STRIDE];
    if (tid < 4) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            smem[p][0][tid] = -INFINITY;
            smem[p][1][tid] = -INFINITY;
            smem[p][0][4 + D + tid] = -INFINITY;
            smem[p][1][4 + D + tid] = -INFINITY;
        }
    }
    __syncthreads();

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t PLANE_STRIDE = W_sz * D_sz;
    const float* pl0 = vp0 ? (input + (size_t)p0 * PLANE_STRIDE) : nullptr;
    const float* pl1 = vp1 ? (input + (size_t)p1 * PLANE_STRIDE) : nullptr;
    const float* pl2 = vp2 ? (input + (size_t)p2 * PLANE_STRIDE) : nullptr;
    const bool all3_h = (vp0 && vp1 && vp2);

    auto load_row_p0_bh = [&](int r, float4& out_p0, float4& out_bh) {
        if ((unsigned)r >= (unsigned)W) {
            out_p0 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            out_bh = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            return;
        }
        const size_t r_off = (size_t)r * D_sz;
        if (all3_h) {
            float4 v0 = load_f4_l2_256b(reinterpret_cast<const float4*>(pl0 + r_off) + tid);
            float4 v1 = load_f4_l2_256b(reinterpret_cast<const float4*>(pl1 + r_off) + tid);
            float4 v2 = load_f4_l2_256b(reinterpret_cast<const float4*>(pl2 + r_off) + tid);
            out_p0 = v0;
            out_bh = fmaxf4(v0, fmaxf4(v1, v2));
        } else {
            float4 v0 = vp0 ? load_f4_l2_256b(reinterpret_cast<const float4*>(pl0 + r_off) + tid)
                            : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float4 v1 = vp1 ? load_f4_l2_256b(reinterpret_cast<const float4*>(pl1 + r_off) + tid)
                            : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float4 v2 = vp2 ? load_f4_l2_256b(reinterpret_cast<const float4*>(pl2 + r_off) + tid)
                            : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            out_p0 = v0;
            out_bh = fmaxf4(v0, fmaxf4(v1, v2));
        }
    };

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

    float4 Bp0_prev = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 Bp0_curr = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 Bbh_prev = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 Bbh_curr = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    int ping = 0;

    for (int q_w = w0 - 1; q_w <= w1; ++q_w) {
        int r0 = q_w * 3;
        float4 p0_r0, bh_r0;
        load_row_p0_bh(r0, p0_r0, bh_r0);

        if (q_w >= w0 + 1) {
            int w_o = q_w - 1;
            float4 out_p0 = fmaxf4(fmaxf4(Bp0_prev, Bp0_curr), p0_r0);
            float4 out_bh = fmaxf4(fmaxf4(Bbh_prev, Bbh_curr), bh_r0);

            int p = ping;
            ping ^= 1;
            reinterpret_cast<float4*>(smem[p][0] + 4)[tid] = out_p0;
            reinterpret_cast<float4*>(smem[p][1] + 4)[tid] = out_bh;
            __syncthreads();

            float2* dst = tmp + ((size_t)q_h * (size_t)Wo + (size_t)w_o) * (size_t)Do;
            store_f2_cs(dst + tid, make_float2(dmax_at(smem[p][0], tid), dmax_at(smem[p][1], tid)));
            if (tid + 256 < Do) {
                store_f2_cs(dst + tid + 256,
                            make_float2(dmax_at(smem[p][0], tid + 256), dmax_at(smem[p][1], tid + 256)));
            }
        }

        if (q_w == w1) break;

        float4 p0_r1, bh_r1, p0_r2, bh_r2;
        load_row_p0_bh(r0 + 1, p0_r1, bh_r1);
        load_row_p0_bh(r0 + 2, p0_r2, bh_r2);
        Bp0_prev = Bp0_curr;
        Bp0_curr = fmaxf4(p0_r0, fmaxf4(p0_r1, p0_r2));
        Bbh_prev = Bbh_curr;
        Bbh_curr = fmaxf4(bh_r0, fmaxf4(bh_r1, bh_r2));
    }
}

template <int TH_CHUNK>
__global__ __launch_bounds__(256) void maxpool3d_k7_s3_p3_pass2_kernel(
    const float2* __restrict__ tmp,
    float* __restrict__ output,
    int Ho,
    size_t plane_elems
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane_elems) return;

    const int h0 = blockIdx.y * TH_CHUNK;
    const int h1 = (h0 + TH_CHUNK < Ho) ? (h0 + TH_CHUNK) : Ho;

    float bh_prev = (h0 > 0) ? load_f2_l2_256b(tmp + (size_t)(h0 - 1) * plane_elems + idx).y : -INFINITY;
    float2 curr = load_f2_l2_256b(tmp + (size_t)h0 * plane_elems + idx);

    for (int h_o = h0; h_o < h1; ++h_o) {
        float2 nxt = (h_o + 1 < Ho) ? load_f2_l2_256b(tmp + (size_t)(h_o + 1) * plane_elems + idx)
                                    : make_float2(-INFINITY, -INFINITY);
        float res = fmaxf(fmaxf(bh_prev, curr.y), nxt.x);
        store_f32_cs(output + (size_t)h_o * plane_elems + idx, res);
        bh_prev = curr.y;
        curr = nxt;
    }
}

// ============================================================================
// Kernel 3 (Case 5): K=5, S=2, P=2, dil=2, D == 1024 (Do == 510!)
// v4-STYLE REGISTER-FUSED TH=6 x TW=32 + 1-SYNC ZERO-CONFLICT WARP-SHUFFLE D_MAX!
// - Cuts LDG traffic from 2.50x (v4) -> 1.875x (1.667x H * 1.125x W)!
// - ZERO H-ring SMEM! ZERO W-ring SMEM! Only 1.5 KB warp-boundary SMEM!
// - 10 even planes in flight, 1 single __syncthreads() emits ALL 6 h_o rows!
// - 8-byte aligned float2 streaming stores!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(256) void maxpool3d_k5_s2_p2_d2_1024_slab6_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 1024;
    constexpr int Do = 510;
    constexpr int TH = 6;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int tid = threadIdx.x; // 0..255 (512 even floats = 2 per thread)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = blockIdx.y * TH;
    const int h_cnt = (h0 + TH <= Ho) ? TH : (Ho - h0);
    const int uh_base = h0 - 1; // 10 even planes: uh_base + 0..9

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t E_PLANE_STRIDE = 2ULL * W_sz * D_sz;
    const bool h_all_valid = (uh_base >= 0 && uh_base + 10 <= UH);

    // Ping-pong warp-boundary SMEM: 2 * 6 * 8 * 4 floats = 1536 bytes!
    __shared__ float w_prev_e1[2][TH][8];
    __shared__ float w_next_e0[2][TH][8];
    __shared__ float w_next_e1[2][TH][8];
    __shared__ float w_next2_e0[2][TH][8];

    auto load_hmax6 = [&](int u_w, float2 out_h[TH]) {
        if ((unsigned)u_w >= (unsigned)UW) {
            #pragma unroll
            for (int hi = 0; hi < TH; ++hi) out_h[hi] = make_float2(-INFINITY, -INFINITY);
            return;
        }
        const size_t r_off = (size_t)(u_w << 1) * D_sz;
        float2 p[10];
        if (h_all_valid) {
            const float* base = input + (size_t)uh_base * E_PLANE_STRIDE + r_off;
            #pragma unroll
            for (int m = 0; m < 10; ++m) {
                float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(base + (size_t)m * E_PLANE_STRIDE) + tid);
                p[m] = make_float2(v.x, v.z);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 10; ++m) {
                int uh = uh_base + m;
                if ((unsigned)uh < (unsigned)UH) {
                    float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)uh * E_PLANE_STRIDE + r_off) + tid);
                    p[m] = make_float2(v.x, v.z);
                } else {
                    p[m] = make_float2(-INFINITY, -INFINITY);
                }
            }
        }
        // Pair-max reuse across 6 sliding 5-wide windows over p[0..9]!
        float2 q12 = fmaxf2(p[1], p[2]);
        float2 q23 = fmaxf2(p[2], p[3]);
        float2 q34 = fmaxf2(p[3], p[4]);
        float2 q45 = fmaxf2(p[4], p[5]);
        float2 q56 = fmaxf2(p[5], p[6]);
        float2 q67 = fmaxf2(p[6], p[7]);
        float2 q78 = fmaxf2(p[7], p[8]);
        out_h[0] = fmaxf2(fmaxf2(p[0], q12), q34); // [0..4]
        out_h[1] = fmaxf2(fmaxf2(q12, q34), p[5]); // [1..5]
        out_h[2] = fmaxf2(fmaxf2(q23, q45), p[6]); // [2..6]
        out_h[3] = fmaxf2(fmaxf2(q34, q56), p[7]); // [3..7]
        out_h[4] = fmaxf2(fmaxf2(q45, q67), p[8]); // [4..8]
        out_h[5] = fmaxf2(fmaxf2(q56, q78), p[9]); // [5..9]
    };

    float2 wr0[TH], wr1[TH], wr2[TH], wr3[TH];
    #pragma unroll
    for (int hi = 0; hi < TH; ++hi) {
        wr0[hi] = make_float2(-INFINITY, -INFINITY);
        wr1[hi] = make_float2(-INFINITY, -INFINITY);
        wr2[hi] = make_float2(-INFINITY, -INFINITY);
        wr3[hi] = make_float2(-INFINITY, -INFINITY);
    }

    const int u_w_start = w0 - 1;
    const int u_w_end = w1 + 2;
    int ping = 0;

    for (int u_w = u_w_start; u_w <= u_w_end; ++u_w) {
        float2 cur[TH];
        load_hmax6(u_w, cur);

        if (u_w >= w0 + 3) {
            int w_o = u_w - 3;
            int p = ping;
            ping ^= 1;

            float2 hw[TH];
            float pe1[TH], ne0[TH], ne1[TH], n2e0[TH];

            #pragma unroll
            for (int hi = 0; hi < TH; ++hi) {
                hw[hi] = fmaxf2(fmaxf2(fmaxf2(wr0[hi], wr1[hi]), fmaxf2(wr2[hi], wr3[hi])), cur[hi]);
                if (lane == 31) w_prev_e1[p][hi][warp] = hw[hi].y;
                if (lane == 0) {
                    w_next_e0[p][hi][warp] = hw[hi].x;
                    w_next_e1[p][hi][warp] = hw[hi].y;
                }
                if (lane == 1) w_next2_e0[p][hi][warp] = hw[hi].x;

                pe1[hi]  = __shfl_up_sync(0xffffffffu, hw[hi].y, 1);
                ne0[hi]  = __shfl_down_sync(0xffffffffu, hw[hi].x, 1);
                ne1[hi]  = __shfl_down_sync(0xffffffffu, hw[hi].y, 1);
                n2e0[hi] = __shfl_down_sync(0xffffffffu, hw[hi].x, 2);
            }
            __syncthreads();

            if (tid < 255) {
                #pragma unroll
                for (int hi = 0; hi < TH; ++hi) {
                    if (hi < h_cnt) {
                        float a = pe1[hi];
                        float n0 = ne0[hi];
                        float n1 = ne1[hi];
                        float n2 = n2e0[hi];
                        if (lane == 0) a = (warp == 0) ? -INFINITY : w_prev_e1[p][hi][warp - 1];
                        if (lane == 30) n2 = (warp < 7) ? w_next_e0[p][hi][warp + 1] : -INFINITY;
                        if (lane == 31) {
                            if (warp < 7) {
                                n0 = w_next_e0[p][hi][warp + 1];
                                n1 = w_next_e1[p][hi][warp + 1];
                                n2 = w_next2_e0[p][hi][warp + 1];
                            } else {
                                n0 = -INFINITY; n1 = -INFINITY; n2 = -INFINITY;
                            }
                        }
                        float mid = fmaxf(fmaxf(hw[hi].x, hw[hi].y), fmaxf(n0, n1));
                        float2 res = make_float2(fmaxf(a, mid), fmaxf(mid, n2));
                        float2* out2 = reinterpret_cast<float2*>(
                            output + ((size_t)(h0 + hi) * (size_t)Wo + (size_t)w_o) * (size_t)Do);
                        store_f2_cs(out2 + tid, res);
                    }
                }
            }
        }

        #pragma unroll
        for (int hi = 0; hi < TH; ++hi) {
            wr0[hi] = wr1[hi];
            wr1[hi] = wr2[hi];
            wr2[hi] = wr3[hi];
            wr3[hi] = cur[hi];
        }
    }
}

// ============================================================================
// Kernel 4 (Case 2): K=3, S=2, P=1, dil=1, D == 512 (Do == 256)
// TH=2 x TW=16 (48 regs -> 6 CTAs/SM on H20, 1.03x W-overlap!)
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

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;
    const int tw_act = w1 - w0;

    const int h_a = blockIdx.y * 2;
    const int h_b = h_a + 1;
    const bool has_b = (h_b < Ho);
    const int p_base = h_a * 2 - 1;

    __shared__ float warp_tail[2][8];

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t PLANE_STRIDE = W_sz * D_sz;
    const bool h_all_valid = (p_base >= 0 && p_base + 5 <= H);

    auto load_hmax2 = [&](int r, float4& ha, float4& hb) {
        if ((unsigned)r >= (unsigned)W) {
            ha = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            hb = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            return;
        }
        const size_t r_off = (size_t)r * D_sz;
        if (h_all_valid) {
            const float* base = input + (size_t)p_base * PLANE_STRIDE + r_off;
            float4 p0 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 0 * PLANE_STRIDE) + tid);
            float4 p1 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 1 * PLANE_STRIDE) + tid);
            float4 p2 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 2 * PLANE_STRIDE) + tid);
            float4 p3 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 3 * PLANE_STRIDE) + tid);
            float4 p4 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 4 * PLANE_STRIDE) + tid);
            ha = fmaxf4(fmaxf4(p0, p1), p2);
            hb = fmaxf4(fmaxf4(p2, p3), p4);
        } else {
            float4 p[5];
            #pragma unroll
            for (int m = 0; m < 5; ++m) {
                int h = p_base + m;
                p[m] = ((unsigned)h < (unsigned)H)
                       ? load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)h * PLANE_STRIDE + r_off) + tid)
                       : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            }
            ha = fmaxf4(fmaxf4(p[0], p[1]), p[2]);
            hb = fmaxf4(fmaxf4(p[2], p[3]), p[4]);
        }
    };

    float4 prev_a, prev_b;
    load_hmax2(w0 * 2 - 1, prev_a, prev_b);

    for (int wi = 0; wi < tw_act; ++wi) {
        int r0 = (w0 + wi) * 2;
        float4 a0, b0, a1, b1;
        load_hmax2(r0, a0, b0);
        load_hmax2(r0 + 1, a1, b1);

        float4 hwa = fmaxf4(prev_a, fmaxf4(a0, a1));
        float4 hwb = fmaxf4(prev_b, fmaxf4(b0, b1));
        prev_a = a1;
        prev_b = b1;

        int p = wi & 1;
        if (lane == 31) {
            warp_tail[p][warp] = hwa.w;
            warp_tail[p][4 + warp] = hwb.w;
        }
        float pa = __shfl_up_sync(0xffffffffu, hwa.w, 1);
        float pb = __shfl_up_sync(0xffffffffu, hwb.w, 1);
        __syncthreads();
        if (lane == 0) {
            pa = (warp == 0) ? -INFINITY : warp_tail[p][warp - 1];
            pb = (warp == 0) ? -INFINITY : warp_tail[p][4 + warp - 1];
        }

        float2 resa = make_float2(fmaxf(pa, fmaxf(hwa.x, hwa.y)), fmaxf(hwa.y, fmaxf(hwa.z, hwa.w)));
        float2* dsta = reinterpret_cast<float2*>(
            output + ((size_t)h_a * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do);
        store_f2_cs(dsta + tid, resa);

        if (has_b) {
            float2 resb = make_float2(fmaxf(pb, fmaxf(hwb.x, hwb.y)), fmaxf(hwb.y, fmaxf(hwb.z, hwb.w)));
            float2* dstb = reinterpret_cast<float2*>(
                output + ((size_t)h_b * (size_t)Wo + (size_t)(w0 + wi)) * (size_t)Do);
            store_f2_cs(dstb + tid, resb);
        }
    }
}

// ============================================================================
// Kernel 5 (Case 4): K=3, S=3, P=1, dil=3, D == 512 (Do == 170)
// TH=2 x TW=8 (29 regs -> high occupancy, 40 us -> ~35 us!)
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

    const int h_a = blockIdx.y * 2;
    const int h_b = h_a + 1;
    const bool has_b = (h_b < Ho);
    const int uh_base = h_a - 1;

    const int d_in = 3 * tid + 2;
    const bool d_valid = (tid < Do);

    __shared__ float warp_left[2][12];
    __shared__ float warp_right[2][12];

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t PLANE3 = 3ULL * W_sz * D_sz;
    const bool h_all_valid = (uh_base >= 0 && uh_base + 4 <= UH);

    auto load_hmax2 = [&](int u_w, float& ha, float& hb) {
        if (!d_valid || (unsigned)u_w >= (unsigned)UW) {
            ha = -INFINITY; hb = -INFINITY;
            return;
        }
        const size_t r_off = (size_t)(3 * u_w + 2) * D_sz + (size_t)d_in;
        float p0, p1, p2, p3;
        if (h_all_valid) {
            const float* base = input + (size_t)(3 * uh_base + 2) * W_sz * D_sz + r_off;
            p0 = __ldg(base + 0 * PLANE3);
            p1 = __ldg(base + 1 * PLANE3);
            p2 = __ldg(base + 2 * PLANE3);
            p3 = __ldg(base + 3 * PLANE3);
        } else {
            auto ld = [&](int uh) -> float {
                return ((unsigned)uh < (unsigned)UH)
                       ? __ldg(input + (size_t)(3 * uh + 2) * W_sz * D_sz + r_off)
                       : -INFINITY;
            };
            p0 = ld(uh_base + 0); p1 = ld(uh_base + 1);
            p2 = ld(uh_base + 2); p3 = ld(uh_base + 3);
        }
        float mid = fmaxf(p1, p2);
        ha = fmaxf(p0, mid);
        hb = fmaxf(mid, p3);
    };

    float wa0 = -INFINITY, wa1 = -INFINITY;
    float wb0 = -INFINITY, wb1 = -INFINITY;
    int ping = 0;

    for (int u_w = w0 - 1; u_w <= w1; ++u_w) {
        float ca, cb;
        load_hmax2(u_w, ca, cb);

        if (u_w >= w0 + 1) {
            int w_o = u_w - 1;
            float hwa = fmaxf(wa0, fmaxf(wa1, ca));
            float hwb = fmaxf(wb0, fmaxf(wb1, cb));

            int p = ping; ping ^= 1;
            if (lane == 31) { warp_left[p][warp] = hwa; warp_left[p][6 + warp] = hwb; }
            if (lane == 0)  { warp_right[p][warp] = hwa; warp_right[p][6 + warp] = hwb; }
            float pa = __shfl_up_sync(0xffffffffu, hwa, 1);
            float na = __shfl_down_sync(0xffffffffu, hwa, 1);
            float pb = __shfl_up_sync(0xffffffffu, hwb, 1);
            float nb = __shfl_down_sync(0xffffffffu, hwb, 1);
            __syncthreads();
            if (lane == 0) {
                pa = (warp == 0) ? -INFINITY : warp_left[p][warp - 1];
                pb = (warp == 0) ? -INFINITY : warp_left[p][6 + warp - 1];
            }
            if (lane == 31) {
                na = (warp < 5) ? warp_right[p][warp + 1] : -INFINITY;
                nb = (warp < 5) ? warp_right[p][6 + warp + 1] : -INFINITY;
            }
            if (d_valid) {
                if (tid == Do - 1) { na = -INFINITY; nb = -INFINITY; }
                store_f32_cs(output + ((size_t)h_a * (size_t)Wo + (size_t)w_o) * (size_t)Do + tid,
                             fmaxf(pa, fmaxf(hwa, na)));
                if (has_b) {
                    store_f32_cs(output + ((size_t)h_b * (size_t)Wo + (size_t)w_o) * (size_t)Do + tid,
                                 fmaxf(pb, fmaxf(hwb, nb)));
                }
            }
        }
        wa0 = wa1; wa1 = ca;
        wb0 = wb1; wb1 = cb;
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

static float2* g_tmp_k7 = nullptr;
static size_t g_tmp_k7_cap = 0;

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

    // 2. K=7, S=3, P=3, dil=1, D == 1024 (2-Pass Block-of-3: 1.000x HBM3 reads!)
    if (kernel_size == 7 && stride == 3 && padding == 3 && dilation == 1 &&
        Di == 1024 && Do == 342) {
        const size_t plane_elems = (size_t)Wo * (size_t)Do;
        const size_t total_elems = (size_t)Ho * plane_elems;
        if (total_elems > g_tmp_k7_cap) {
            if (g_tmp_k7) cudaFree(g_tmp_k7);
            cudaMalloc(&g_tmp_k7, total_elems * sizeof(float2));
            g_tmp_k7_cap = total_elems;
        }
        constexpr int TW = 18; // 19 W-tiles exact x 342 q_h = 6,498 CTAs!
        dim3 grid1((Wo + TW - 1) / TW, Ho);
        maxpool3d_k7_s3_p3_pass1_kernel<TW><<<grid1, 256>>>(
            input, g_tmp_k7, Hi, Wi, Ho, Wo);

        constexpr int TH_CHUNK = 16;
        dim3 grid2((unsigned)((plane_elems + 255) / 256), (Ho + TH_CHUNK - 1) / TH_CHUNK);
        maxpool3d_k7_s3_p3_pass2_kernel<TH_CHUNK><<<grid2, 256>>>(
            g_tmp_k7, output, Ho, plane_elems);
        return;
    }

    // 3. K=5, S=2, P=2, dil=2, D == 1024 (v4-style TH=6 x TW=32, 1-sync shfl D_max!)
    if (kernel_size == 5 && stride == 2 && padding == 2 && dilation == 2 &&
        Di == 1024 && Do == 510) {
        constexpr int TW = 32; // 16 W-tiles x 85 H-groups = 1,360 CTAs!
        dim3 grid((Wo + TW - 1) / TW, (Ho + 5) / 6);
        maxpool3d_k5_s2_p2_d2_1024_slab6_kernel<TW><<<grid, 256>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 4. K=3, S=2, P=1, dil=1, D == 512 (TH=2 x TW=16, 48 regs!)
    if (kernel_size == 3 && stride == 2 && padding == 1 && dilation == 1 &&
        Di == 512 && Do == 256) {
        constexpr int TW = 16;
        dim3 grid((Wo + TW - 1) / TW, (Ho + 1) / 2);
        maxpool3d_k3_s2_p1_d1_512_slab_kernel<TW><<<grid, 128>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 5. K=3, S=3, P=1, dil=3, D == 512 (TH=2 x TW=8, 29 regs!)
    if (kernel_size == 3 && stride == 3 && padding == 1 && dilation == 3 &&
        Di == 512 && Do == 170) {
        constexpr int TW = 8;
        dim3 grid((Wo + TW - 1) / TW, (Ho + 1) / 2);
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
