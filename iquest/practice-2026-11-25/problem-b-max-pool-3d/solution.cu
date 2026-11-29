#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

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
// Zero overlap! 8 float4 loads in flight, 3.58+ TB/s on H20!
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
// L2-SLAB TH=2 x TW Register-Fused Kernel!
// - Zero H-ring-buffer SMEM!
// - 256 threads load ALL 1024 floats of a row (100% active on loads!)
// - Computes H-max over 10 planes (2 h_o outputs sharing 4 middle planes!)
//   and Block-of-3 W-max 100% IN REGISTERS!
// - Only ONE STS.128 + __syncthreads() + D_max per TWO output rows (120 KB input per barrier!)
// - blockIdx.y = h_pair keeps all SMs locked in the same <=40 MB L2 slab!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(256, 3) void maxpool3d_k7_s3_p3_d1_1024_slab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 1024;
    constexpr int Do = 342;
    constexpr int ROW_STRIDE = 1036; // 4 left pad (16B aligned!) + 1024 + 8 right pad

    const int tid = threadIdx.x; // 0..255
    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h_a = blockIdx.y * 2;
    const int h_b = h_a + 1;
    const bool has_b = (h_b < Ho);
    const int p_base = h_a * 3 - 3; // planes p_base + 0..9

    // Ping-pong SMEM for 2 output rows (a and b): 2 * 2 * 1036 * 4B = 16.6 KB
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
    const bool h_all_valid = (p_base >= 0 && p_base + 10 <= H);

    // Compute H-max across planes p_base+0..9 for a single row r (10 float4s in flight!)
    auto load_hmax_pair = [&](int r, float4& ha, float4& hb) {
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
            float4 p5 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 5 * PLANE_STRIDE) + tid);
            float4 p6 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 6 * PLANE_STRIDE) + tid);
            float4 p7 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 7 * PLANE_STRIDE) + tid);
            float4 p8 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 8 * PLANE_STRIDE) + tid);
            float4 p9 = load_f4_nc_l2(reinterpret_cast<const float4*>(base + 9 * PLANE_STRIDE) + tid);
            float4 mid = fmaxf4(fmaxf4(p3, p4), fmaxf4(p5, p6));
            ha = fmaxf4(fmaxf4(p0, fmaxf4(p1, p2)), mid);
            hb = fmaxf4(mid, fmaxf4(p7, fmaxf4(p8, p9)));
        } else {
            float4 mid = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float4 lo = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            float4 hi = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            #pragma unroll
            for (int m = 0; m < 10; ++m) {
                int h = p_base + m;
                if ((unsigned)h < (unsigned)H) {
                    float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)h * PLANE_STRIDE + r_off) + tid);
                    if (m < 3) lo = fmaxf4(lo, v);
                    else if (m < 7) mid = fmaxf4(mid, v);
                    else hi = fmaxf4(hi, v);
                }
            }
            ha = fmaxf4(lo, mid);
            hb = fmaxf4(mid, hi);
        }
    };

    auto dmax_at = [&](const float* buf, int d_o) -> float {
        int b = 1 + d_o * 3; // data starts at index 4; window [3*d_o-3 .. 3*d_o+3] shifted by +4 => [3*d_o+1 .. 3*d_o+7]
        float v0 = buf[b + 0];
        float v1 = buf[b + 1];
        float v2 = buf[b + 2];
        float v3 = buf[b + 3];
        float v4 = buf[b + 4];
        float v5 = buf[b + 5];
        float v6 = buf[b + 6];
        return fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), v6));
    };

    float4 Ba_prev = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 Ba_curr = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 Bb_prev = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 Bb_curr = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    int ping = 0;

    for (int q_w = w0 - 1; q_w <= w1; ++q_w) {
        int r0 = q_w * 3;
        float4 ha0, hb0;
        load_hmax_pair(r0, ha0, hb0);

        if (q_w >= w0 + 1) {
            int w_o = q_w - 1;
            float4 out_a = fmaxf4(fmaxf4(Ba_prev, Ba_curr), ha0);
            float4 out_b = fmaxf4(fmaxf4(Bb_prev, Bb_curr), hb0);

            int p = ping;
            ping ^= 1;
            reinterpret_cast<float4*>(smem[p][0] + 4)[tid] = out_a;
            if (has_b) reinterpret_cast<float4*>(smem[p][1] + 4)[tid] = out_b;
            __syncthreads();

            float* dst_a = output + ((size_t)h_a * (size_t)Wo + (size_t)w_o) * (size_t)Do;
            store_f32_cs(dst_a + tid, dmax_at(smem[p][0], tid));
            if (tid + 256 < Do) {
                store_f32_cs(dst_a + tid + 256, dmax_at(smem[p][0], tid + 256));
            }
            if (has_b) {
                float* dst_b = output + ((size_t)h_b * (size_t)Wo + (size_t)w_o) * (size_t)Do;
                store_f32_cs(dst_b + tid, dmax_at(smem[p][1], tid));
                if (tid + 256 < Do) {
                    store_f32_cs(dst_b + tid + 256, dmax_at(smem[p][1], tid + 256));
                }
            }
        }

        if (q_w == w1) break;

        float4 ha1, hb1, ha2, hb2;
        load_hmax_pair(r0 + 1, ha1, hb1);
        load_hmax_pair(r0 + 2, ha2, hb2);
        Ba_prev = Ba_curr;
        Ba_curr = fmaxf4(ha0, fmaxf4(ha1, ha2));
        Bb_prev = Bb_curr;
        Bb_curr = fmaxf4(hb0, fmaxf4(hb1, hb2));
    }
}

// ============================================================================
// Kernel 3 (Case 5): K=5, S=2, P=2, dil=2, D == 1024 (Do == 510!)
// L2-SLAB TH=4 x TW Register-Fused Kernel!
// - Skips ALL odd H planes & odd W rows (4x traffic reduction: 1.074 GB total!)
// - Zero H-ring-buffer SMEM!
// - 8 even planes per CTA = 16 MB << 60 MB H20 L2!
// - 256 threads load ALL 512 even floats of a row (8 float4 loads in flight!)
// - Computes 4 h_o x TW w_o 100% IN REGISTERS, then 1 warp-shuffle D_max + float2 stores!
// ============================================================================
template <int TW>
__global__ __launch_bounds__(256) void maxpool3d_k5_s2_p2_d2_1024_slab_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int H, int W,
    int Ho, int Wo
) {
    constexpr int D = 1024;
    constexpr int Do = 510;
    const int UH = (H + 1) >> 1;
    const int UW = (W + 1) >> 1;

    const int tid = threadIdx.x; // 0..255 (covers 512 even floats = 2 per thread!)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h0 = blockIdx.y * 4;
    const int h_cnt = (h0 + 4 <= Ho) ? 4 : (Ho - h0);
    const int uh_base = h0 - 1; // 8 even planes: uh_base + 0..7

    const size_t W_sz = (size_t)W;
    const size_t D_sz = (size_t)D;
    const size_t E_PLANE_STRIDE = 2ULL * W_sz * D_sz; // stride of 2 planes!
    const bool h_all_valid = (uh_base >= 0 && uh_base + 8 <= UH);

    // Tiny SMEM for 5-wide D_max across the 8 warps (256 threads -> 512 even floats)
    // Only 2 floats left + 3 floats right per warp boundary = 2 * 4 * 516 floats?
    // Even simpler: 4 * 516 floats = 8.2 KB ping-pong? No, just 4 * 516 = 8.2 KB (1 sync emits ALL 4 h_o at once!)
    __shared__ float smem_d[4][516]; // [h_i][0..515]: idx 0 = -inf, 1..512 = even floats, 513..515 = -inf
    if (tid == 0) {
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            smem_d[hi][0] = -INFINITY;
            smem_d[hi][513] = -INFINITY;
            smem_d[hi][514] = -INFINITY;
            smem_d[hi][515] = -INFINITY;
        }
    }
    __syncthreads();

    // Load 8 even planes for row u_w and compute 4 H-maxed float2s in registers!
    auto load_hmax4 = [&](int u_w, float2 out_h[4]) {
        if ((unsigned)u_w >= (unsigned)UW) {
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) out_h[hi] = make_float2(-INFINITY, -INFINITY);
            return;
        }
        const size_t r_off = (size_t)(u_w << 1) * D_sz;
        float2 p[8];
        if (h_all_valid) {
            const float* base = input + (size_t)uh_base * E_PLANE_STRIDE + r_off;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(base + (size_t)m * E_PLANE_STRIDE) + tid);
                p[m] = make_float2(v.x, v.z);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int uh = uh_base + m;
                if ((unsigned)uh < (unsigned)UH) {
                    float4 v = load_f4_nc_l2(reinterpret_cast<const float4*>(input + (size_t)uh * E_PLANE_STRIDE + r_off) + tid);
                    p[m] = make_float2(v.x, v.z);
                } else {
                    p[m] = make_float2(-INFINITY, -INFINITY);
                }
            }
        }
        // Shared pair/triple maxes for 5-wide sliding window over p[0..7]!
        float2 q12 = fmaxf2(p[1], p[2]);
        float2 q23 = fmaxf2(p[2], p[3]);
        float2 q34 = fmaxf2(p[3], p[4]);
        float2 q45 = fmaxf2(p[4], p[5]);
        float2 q56 = fmaxf2(p[5], p[6]);
        out_h[0] = fmaxf2(fmaxf2(p[0], q12), q34); // [0..4]
        out_h[1] = fmaxf2(fmaxf2(q12, q34), p[5]); // [1..5]
        out_h[2] = fmaxf2(fmaxf2(q23, q45), p[6]); // [2..6]
        out_h[3] = fmaxf2(fmaxf2(q34, q56), p[7]); // [3..7]
    };

    // 4-deep W sliding window for each of the 4 h_o outputs (32 floats = 32 regs!)
    float2 wr0[4], wr1[4], wr2[4], wr3[4];
    #pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        wr0[hi] = make_float2(-INFINITY, -INFINITY);
        wr1[hi] = make_float2(-INFINITY, -INFINITY);
        wr2[hi] = make_float2(-INFINITY, -INFINITY);
        wr3[hi] = make_float2(-INFINITY, -INFINITY);
    }

    const int u_w_start = w0 - 1;
    const int u_w_end = w1 + 2;

    for (int u_w = u_w_start; u_w <= u_w_end; ++u_w) {
        float2 cur[4];
        load_hmax4(u_w, cur);

        if (u_w >= w0 + 3) {
            int w_o = u_w - 3;
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi) {
                float2 hw = fmaxf2(fmaxf2(fmaxf2(wr0[hi], wr1[hi]), fmaxf2(wr2[hi], wr3[hi])), cur[hi]);
                smem_d[hi][1 + (tid << 1) + 0] = hw.x;
                smem_d[hi][1 + (tid << 1) + 1] = hw.y;
            }
            __syncthreads();

            if (tid < 255) { // 255 * 2 = 510 exact!
                #pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    if (hi < h_cnt) {
                        int b = tid << 1;
                        float a = smem_d[hi][b + 0];
                        float c = smem_d[hi][b + 1];
                        float d = smem_d[hi][b + 2];
                        float e = smem_d[hi][b + 3];
                        float f = smem_d[hi][b + 4];
                        float g = smem_d[hi][b + 5];
                        float mid = fmaxf(fmaxf(c, d), fmaxf(e, f));
                        float2 res = make_float2(fmaxf(a, mid), fmaxf(mid, g));
                        float2* out2 = reinterpret_cast<float2*>(
                            output + ((size_t)(h0 + hi) * (size_t)Wo + (size_t)w_o) * (size_t)Do);
                        store_f2_cs(out2 + tid, res);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            wr0[hi] = wr1[hi];
            wr1[hi] = wr2[hi];
            wr2[hi] = wr3[hi];
            wr3[hi] = cur[hi];
        }
    }
    (void)lane; (void)warp;
}

// ============================================================================
// Kernel 4 (Case 2): K=3, S=2, P=1, dil=1, D == 512 (Do == 256)
// L2-SLAB TH=2 x TW Register-Fused Kernel!
// - Zero H-ring-buffer SMEM! Only 64 B warp_tail SMEM!
// - 5 planes = 5 MB << 60 MB H20 L2!
// - 128 threads load ALL 512 floats (5 float4 loads in flight!)
// - Warp-shuffle D_max ONCE per (h_o, w_o) + aligned float2 stores!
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

    const int h_a = blockIdx.y * 2;
    const int h_b = h_a + 1;
    const bool has_b = (h_b < Ho);
    const int p_base = h_a * 2 - 1; // 5 planes: p_base + 0..4

    __shared__ float warp_tail[2][8]; // ping-pong [2][4*2]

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
// L2-SLAB TH=2 x TW Register-Fused Kernel!
// - Skips 8/9 of all input rows! Zero H-ring-buffer SMEM!
// - 4 active planes = 1.4 MB << 60 MB H20 L2!
// - Direct strided-3 __ldg + 1-sync D_max!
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

    const int tid = threadIdx.x; // 0..191 (tid < 170 active)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int w0 = blockIdx.x * TW;
    if (w0 >= Wo) return;
    const int w1 = (w0 + TW < Wo) ? (w0 + TW) : Wo;

    const int h_a = blockIdx.y * 2;
    const int h_b = h_a + 1;
    const bool has_b = (h_b < Ho);
    const int uh_base = h_a - 1; // 4 active planes: uh_base + 0..3

    const int d_in = 3 * tid + 2;
    const bool d_valid = (tid < Do);

    __shared__ float warp_left[2][12];  // [ping][2 * 6]
    __shared__ float warp_right[2][12]; // [ping][2 * 6]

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
// L2-SLAB TH=2 x TW Register-Fused! 64 threads = entire 256-float row!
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

    const int tid = threadIdx.x; // 0..63 (2 warps)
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
        constexpr int W_PER_CTA = 4;
        int d4 = Di >> 2;
        int threads = ((d4 + 31) / 32) * 32;
        dim3 grid((Wo + W_PER_CTA - 1) / W_PER_CTA, Ho);
        maxpool3d_k4_s4_p2_d1_kernel<W_PER_CTA><<<grid, threads>>>(
            input, output, Hi, Wi, Di, Ho, Wo, Do);
        return;
    }

    // 2. K=7, S=3, P=3, dil=1, D == 1024 (L2-slab TH=2 x TW=6 register-fused!)
    if (kernel_size == 7 && stride == 3 && padding == 3 && dilation == 1 &&
        Di == 1024 && Do == 342) {
        constexpr int TW = 6; // 342 / 6 = 57 W-tiles; 171 H-pairs -> 9,747 CTAs!
        dim3 grid((Wo + TW - 1) / TW, (Ho + 1) / 2);
        maxpool3d_k7_s3_p3_d1_1024_slab_kernel<TW><<<grid, 256>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 3. K=5, S=2, P=2, dil=2, D == 1024 (L2-slab TH=4 x TW=16 register-fused!)
    if (kernel_size == 5 && stride == 2 && padding == 2 && dilation == 2 &&
        Di == 1024 && Do == 510) {
        constexpr int TW = 16; // 32 W-tiles x 128 H-quads = 4,096 CTAs!
        dim3 grid((Wo + TW - 1) / TW, (Ho + 3) / 4);
        maxpool3d_k5_s2_p2_d2_1024_slab_kernel<TW><<<grid, 256>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 4. K=3, S=2, P=1, dil=1, D == 512 (L2-slab TH=2 x TW=8 register-fused!)
    if (kernel_size == 3 && stride == 2 && padding == 1 && dilation == 1 &&
        Di == 512 && Do == 256) {
        constexpr int TW = 8; // 32 W-tiles x 128 H-pairs = 4,096 CTAs!
        dim3 grid((Wo + TW - 1) / TW, (Ho + 1) / 2);
        maxpool3d_k3_s2_p1_d1_512_slab_kernel<TW><<<grid, 128>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 5. K=3, S=3, P=1, dil=3, D == 512 (L2-slab TH=2 x TW=4 register-fused!)
    if (kernel_size == 3 && stride == 3 && padding == 1 && dilation == 3 &&
        Di == 512 && Do == 170) {
        constexpr int TW = 4; // 43 W-tiles x 85 H-pairs = 3,655 CTAs!
        dim3 grid((Wo + TW - 1) / TW, (Ho + 1) / 2);
        maxpool3d_k3_s3_p1_d3_512_slab_kernel<TW><<<grid, 192>>>(
            input, output, Hi, Wi, Ho, Wo);
        return;
    }

    // 6. K=2, S=2, P=0, dil=2, D == 256 (L2-slab TH=2 x TW=4 register-fused!)
    if (kernel_size == 2 && stride == 2 && padding == 0 && dilation == 2 &&
        Di == 256 && Do == 127) {
        constexpr int TW = 4; // 32 W-tiles x 64 H-pairs = 2,048 CTAs!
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
