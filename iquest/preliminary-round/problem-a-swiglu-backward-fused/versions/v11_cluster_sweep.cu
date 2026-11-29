#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef V11_CFG
#define V11_CFG 1
#endif

namespace {

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void swiglu_bwd_pair(
    float d0, float d1,
    __nv_bfloat162 p2, __nv_bfloat162 u2,
    __nv_bfloat162& dp2, __nv_bfloat162& du2) {
    float2 pf = __bfloat1622float2(p2);
    float2 uf = __bfloat1622float2(u2);

    float s0 = rcp_approx(1.0f + __expf(-pf.x));
    float v0 = pf.x * s0;
    float ds0 = fmaf(v0, 1.0f - s0, s0);
    float dp0 = d0 * (uf.x * ds0);
    float du0 = d0 * v0;

    float s1 = rcp_approx(1.0f + __expf(-pf.y));
    float v1 = pf.y * s1;
    float ds1 = fmaf(v1, 1.0f - s1, s1);
    float dp1 = d1 * (uf.y * ds1);
    float du1 = d1 * v1;

    dp2 = __float22bfloat162_rn(make_float2(dp0, dp1));
    du2 = __float22bfloat162_rn(make_float2(du0, du1));
}

__device__ __forceinline__ int epi_swz_c4(int c4, int r) {
    return c4 ^ (r & 7) ^ ((c4 >> 3) & 1);
}

__global__ void grouped_gemm_swiglu_general(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ wd,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {
    constexpr int T = 16;
    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;
    if (row >= m || col >= i_dim) return;

    int lo = 0, hi = e - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= row) lo = mid + 1;
        else hi = mid;
    }
    int exp_id = lo;
    const __nv_bfloat16* dy_row = dy + (size_t)row * h;
    const __nv_bfloat16* wd_row = wd + ((size_t)exp_id * i_dim + col) * h;

    float acc = 0.0f;
    for (int k = 0; k < h; ++k) {
        acc = fmaf(__bfloat162float(dy_row[k]), __bfloat162float(wd_row[k]), acc);
    }

    size_t idx = (size_t)row * i_dim + col;
    float p_val = __bfloat162float(p[idx]);
    float u_val = __bfloat162float(u[idx]);
    float s = rcp_approx(1.0f + __expf(-p_val));
    float v = p_val * s;
    float ds = fmaf(v, 1.0f - s, s);
    dp[idx] = __float2bfloat16_rn(acc * (u_val * ds));
    du[idx] = __float2bfloat16_rn(acc * v);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ void warpgroup_reg_alloc_232() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
}

__device__ __forceinline__ void warpgroup_reg_dealloc_40() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
}

__device__ __forceinline__ void warpgroup_bar_sync(int bar_id) {
    asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
}

__device__ __forceinline__ uint32_t get_cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}

__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;\n"
                 "barrier.cluster.wait.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cluster(uint64_t* mbar, uint32_t target_rank) {
    uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint32_t remote_addr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                 : "=r"(remote_addr) : "r"(local_addr), "r"(target_rank));
    asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n"
                 :: "r"(remote_addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, int phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@!P1 bra.uni LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mbar) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, int c2, uint64_t* mbar) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void tma_load_3d_multicast(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, int c2,
    uint64_t* mbar, uint16_t cta_mask) {
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
        " [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr), "h"(cta_mask) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = static_cast<uint64_t>((addr >> 4) & 0x3FFFU);
    desc |= (1ULL << 16);
    desc |= (64ULL << 32);
    desc |= (1ULL << 62);
    return desc;
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_bf16(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, %66, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n256k16_bf16(
    float (&d)[128], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103, "
        " %104, %105, %106, %107, %108, %109, %110, %111, "
        " %112, %113, %114, %115, %116, %117, %118, %119, "
        " %120, %121, %122, %123, %124, %125, %126, %127}, "
        "%128, %129, %130, 1, 1, 0, 0;\n"
        : "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),
          "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
          "+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),
          "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
          "+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),
          "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
          "+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),
          "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
          "+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),
          "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
          "+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),
          "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
          "+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),
          "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
          "+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),
          "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
          "+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),
          "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
          "+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),
          "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
          "+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),
          "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
          "+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),
          "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
          "+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
          "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
          "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
          "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
          "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

__device__ __forceinline__ void run_epi_64x128(
    const float* acc_ptr, float* sEpi,
    const __nv_bfloat16* p, const __nv_bfloat16* u,
    __nv_bfloat16* dp, __nv_bfloat16* du,
    size_t strideI, int row_off, int col_off,
    int epi_bm, int epi_bn, int epi_hi,
    int local_tid, int wg_id) {
    const int warp_in_wg = local_tid >> 5;
    const int lane_id = local_tid & 31;
    const int gid = lane_id >> 2;
    const int tid_g = (lane_id & 3) << 1;
    const int s_row = (warp_in_wg << 3) + gid;
    const int c_sub2 = tid_g & 2;

    const int epi_r = local_tid >> 4;
    const int epi_c_lane = local_tid & 15;
    const int epi_c = epi_c_lane << 3;
    const int c4_r_lo = epi_c_lane << 1;
    const int c4_r_hi = c4_r_lo + 1;

    #pragma unroll
    for (int r_half = 0; r_half < 2; ++r_half) {
        #pragma unroll
        for (int n_i = 0; n_i < 16; ++n_i) {
            int c4 = ((n_i << 3) + tid_g) >> 2;
            int sc = (epi_swz_c4(c4, s_row) << 2) | c_sub2;
            float d0 = (r_half == 0) ? acc_ptr[n_i * 4 + 0] : acc_ptr[n_i * 4 + 2];
            float d1 = (r_half == 0) ? acc_ptr[n_i * 4 + 1] : acc_ptr[n_i * 4 + 3];
            *reinterpret_cast<float2*>(&sEpi[(s_row << 7) + sc]) = make_float2(d0, d1);
        }
        warpgroup_bar_sync(wg_id);

        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            int lr0 = ((pair * 2) << 3) + epi_r;
            int lr1 = ((pair * 2 + 1) << 3) + epi_r;
            int g_row0 = epi_bm + row_off + ((lr0 >> 3) << 4) + (r_half << 3) + (lr0 & 7);
            int g_row1 = epi_bm + row_off + ((lr1 >> 3) << 4) + (r_half << 3) + (lr1 & 7);
            bool v0 = (g_row0 < epi_hi);
            bool v1 = (g_row1 < epi_hi);
            size_t idx0 = (size_t)g_row0 * strideI + (epi_bn + col_off + epi_c);
            size_t idx1 = (size_t)g_row1 * strideI + (epi_bn + col_off + epi_c);

            uint4 p0, u0, p1, u1;
            if (v0) {
                p0 = *reinterpret_cast<const uint4*>(&p[idx0]);
                u0 = *reinterpret_cast<const uint4*>(&u[idx0]);
            }
            if (v1) {
                p1 = *reinterpret_cast<const uint4*>(&p[idx1]);
                u1 = *reinterpret_cast<const uint4*>(&u[idx1]);
            }

            if (v0) {
                const float4 d_lo = *reinterpret_cast<const float4*>(
                    &sEpi[(lr0 << 7) + (epi_swz_c4(c4_r_lo, lr0) << 2)]);
                const float4 d_hi = *reinterpret_cast<const float4*>(
                    &sEpi[(lr0 << 7) + (epi_swz_c4(c4_r_hi, lr0) << 2)]);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
                const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                uint4 dp_v, du_v;
                __nv_bfloat162* dp2 = reinterpret_cast<__nv_bfloat162*>(&dp_v);
                __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&du_v);
                swiglu_bwd_pair(d_lo.x, d_lo.y, p2[0], u2[0], dp2[0], du2[0]);
                swiglu_bwd_pair(d_lo.z, d_lo.w, p2[1], u2[1], dp2[1], du2[1]);
                swiglu_bwd_pair(d_hi.x, d_hi.y, p2[2], u2[2], dp2[2], du2[2]);
                swiglu_bwd_pair(d_hi.z, d_hi.w, p2[3], u2[3], dp2[3], du2[3]);
                *reinterpret_cast<uint4*>(&dp[idx0]) = dp_v;
                *reinterpret_cast<uint4*>(&du[idx0]) = du_v;
            }
            if (v1) {
                const float4 d_lo = *reinterpret_cast<const float4*>(
                    &sEpi[(lr1 << 7) + (epi_swz_c4(c4_r_lo, lr1) << 2)]);
                const float4 d_hi = *reinterpret_cast<const float4*>(
                    &sEpi[(lr1 << 7) + (epi_swz_c4(c4_r_hi, lr1) << 2)]);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
                const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                uint4 dp_v, du_v;
                __nv_bfloat162* dp2 = reinterpret_cast<__nv_bfloat162*>(&dp_v);
                __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&du_v);
                swiglu_bwd_pair(d_lo.x, d_lo.y, p2[0], u2[0], dp2[0], du2[0]);
                swiglu_bwd_pair(d_lo.z, d_lo.w, p2[1], u2[1], dp2[1], du2[1]);
                swiglu_bwd_pair(d_hi.x, d_hi.y, p2[2], u2[2], dp2[2], du2[2]);
                swiglu_bwd_pair(d_hi.z, d_hi.w, p2[3], u2[3], dp2[3], du2[3]);
                *reinterpret_cast<uint4*>(&dp[idx1]) = dp_v;
                *reinterpret_cast<uint4*>(&du[idx1]) = du_v;
            }
        }
        warpgroup_bar_sync(wg_id);
    }
}

#endif

constexpr int MAX_SMEM_E = 1024;

// ============================================================================
// Kernel 1: Non-cluster Hopper SM90a
//   MODE = 0: 128x256 Cooperative (4 warps/WG -> count=8 on empty_mbar, ZERO BAR.SYNC!)
//   MODE = 1: 128x128 Ping-Pong (4 warps/WG -> count=4 on empty_mbar & mma_turn_mbar, ZERO BAR.SYNC!)
//   MODE = 2: 64x128  Ping-Pong (1x m64n128k16, count=4 on empty_mbar & mma_turn_mbar, ZERO BAR.SYNC!)
// ============================================================================
template <int MODE, int BM, int BN, int STAGES, int GROUP_M, int WAIT_DEPTH>
__global__ void __launch_bounds__(384, 1)
grouped_gemm_v11_single(
    const __grid_constant__ CUtensorMap tmap_dy,
    const __grid_constant__ CUtensorMap tmap_wd,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int BK = 64;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BN * BK;
    constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;
    constexpr uint32_t STAGE_TX_BYTES = static_cast<uint32_t>(STAGE_ELEMS * sizeof(__nv_bfloat16));
    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>((STAGE_ELEMS * 2) >> 4);
    constexpr int EPI_FLOATS_PER_WG = 32 * 128;
    constexpr bool IS_PINGPONG = (MODE == 1 || MODE == 2);

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* smem_stages = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    float* sEpi_base = reinterpret_cast<float*>(smem_stages + STAGES * STAGE_ELEMS);
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(sEpi_base + 2 * EPI_FLOATS_PER_WG);
    uint64_t* empty_mbar = full_mbar + STAGES;
    uint64_t* mma_turn_mbar = empty_mbar + STAGES;
    int* s_cu = reinterpret_cast<int*>(mma_turn_mbar + 2);
    int* s_tile_prefix = s_cu + (e + 1);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;
    const bool is_warp_leader = ((local_tid & 31) == 0);
    const int num_n_tiles = i_dim / BN;
    const int num_k = h >> 6;

    for (int idx = tid; idx <= e; idx += 384) {
        s_cu[idx] = cu_seqlens[idx];
    }
    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            mbarrier_init(&full_mbar[st], 1);
            // 1 arrival per warp (4 warps/WG): count=4 for Ping-Pong, count=8 for 2-WG Cooperative!
            mbarrier_init(&empty_mbar[st], IS_PINGPONG ? 4 : 8);
        }
        if constexpr (IS_PINGPONG) {
            mbarrier_init(&mma_turn_mbar[0], 4);
            mbarrier_init(&mma_turn_mbar[1], 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

        int acc_tiles = 0;
        s_tile_prefix[0] = 0;
        for (int ex = 0; ex < e; ++ex) {
            int len = s_cu[ex + 1] - s_cu[ex];
            int mt = (len > 0) ? ((len + BM - 1) / BM) : 0;
            acc_tiles += mt * num_n_tiles;
            s_tile_prefix[ex + 1] = acc_tiles;
        }
    }
    __syncthreads();

    const int total_tiles = s_tile_prefix[e];
    if (total_tiles == 0) return;

    auto decode_tile_coords = [&](int tile_id, int& cur_ex, int& ex_out, int& bm_out, int& bn_out, int& hi_out) {
        while (cur_ex + 1 < e && s_tile_prefix[cur_ex + 1] <= tile_id) cur_ex++;
        ex_out = cur_ex;
        const int lo = s_cu[cur_ex];
        hi_out = s_cu[cur_ex + 1];
        const int local_tile = tile_id - s_tile_prefix[cur_ex];
        const int num_m_tiles = (hi_out - lo + BM - 1) / BM;
        const int num_in_grp = GROUP_M * num_n_tiles;
        const int grp_id = local_tile / num_in_grp;
        const int first_m = grp_id * GROUP_M;
        const int grp_sz_m = min(num_m_tiles - first_m, GROUP_M);
        const int in_grp = local_tile - grp_id * num_in_grp;
        bm_out = lo + (first_m + (in_grp % grp_sz_m)) * BM;
        bn_out = (in_grp / grp_sz_m) * BN;
    };

    if (wg_id == 0) {
        warpgroup_reg_dealloc_40();
        if (tid == 0) {
            int prod_st = 0, prod_ph = 1, cur_ex = 0;
            auto load_tile = [&](int tile_id) {
                int ex, bm, bn, hi;
                decode_tile_coords(tile_id, cur_ex, ex, bm, bn, hi);
                for (int kt = 0; kt < num_k; ++kt) {
                    mbarrier_wait_parity(&empty_mbar[prod_st], prod_ph);
                    mbarrier_arrive_expect_tx(&full_mbar[prod_st], STAGE_TX_BYTES);
                    __nv_bfloat16* sA = smem_stages + prod_st * STAGE_ELEMS;
                    __nv_bfloat16* sB = sA + A_ELEMS;
                    int k_off = kt << 6;
                    tma_load_2d(sA, &tmap_dy, k_off, bm, &full_mbar[prod_st]);
                    if constexpr (BN == 256) {
                        tma_load_3d(sB, &tmap_wd, k_off, bn, ex, &full_mbar[prod_st]);
                        tma_load_3d(sB + 128 * BK, &tmap_wd, k_off, bn + 128, ex, &full_mbar[prod_st]);
                    } else {
                        tma_load_3d(sB, &tmap_wd, k_off, bn, ex, &full_mbar[prod_st]);
                    }
                    if (++prod_st == STAGES) { prod_st = 0; prod_ph ^= 1; }
                }
            };
            if constexpr (IS_PINGPONG) {
                const int stride_tiles = gridDim.x << 1;
                for (int base = blockIdx.x << 1; base < total_tiles; base += stride_tiles) {
                    load_tile(base);
                    if (base + 1 < total_tiles) load_tile(base + 1);
                }
            } else {
                for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                    load_tile(tile_id);
                }
            }
        }
    } else {
        warpgroup_reg_alloc_232();
        const int cwg = wg_id - 1;
        const int other_cwg = cwg ^ 1;
        float* sEpi = sEpi_base + cwg * EPI_FLOATS_PER_WG;
        const size_t strideI = (size_t)i_dim;

        if constexpr (MODE == 1) {
            // 128x128 Ping-Pong (2x wgmma.m64n128k16)
            const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_stages);
            const uint64_t desc_A1 = make_wgmma_desc_sw128(smem_stages + 64 * BK);
            const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_stages + A_ELEMS);
            const int stride_tiles = gridDim.x << 1;

            int cur_ex = 0, iter = cwg, turn_ph = cwg ^ 1;
            for (int tile_id = (blockIdx.x << 1) + cwg; tile_id < total_tiles; tile_id += stride_tiles) {
                int ex, bm, bn, hi;
                decode_tile_coords(tile_id, cur_ex, ex, bm, bn, hi);

                float acc0[64], acc1[64];
                int g_base = iter * num_k;
                int st = g_base % STAGES;
                int ph = (g_base / STAGES) & 1;

                mbarrier_wait_parity(&mma_turn_mbar[cwg], turn_ph);
                turn_ph ^= 1;

                // kt = 0 (hoisted -> zero C7519/C7520 warnings!)
                mbarrier_wait_parity(&full_mbar[st], ph);
                {
                    uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                    uint64_t dA0 = desc_A0 + off, dA1 = desc_A1 + off, dB = desc_B0 + off;
                    wgmma_fence();
                    wgmma_m64n128k16_bf16<0>(acc0, dA0 + 0, dB + 0);
                    wgmma_m64n128k16_bf16<0>(acc1, dA1 + 0, dB + 0);
                    wgmma_m64n128k16_bf16<1>(acc0, dA0 + 2, dB + 2);
                    wgmma_m64n128k16_bf16<1>(acc1, dA1 + 2, dB + 2);
                    wgmma_m64n128k16_bf16<1>(acc0, dA0 + 4, dB + 4);
                    wgmma_m64n128k16_bf16<1>(acc1, dA1 + 4, dB + 4);
                    wgmma_m64n128k16_bf16<1>(acc0, dA0 + 6, dB + 6);
                    wgmma_m64n128k16_bf16<1>(acc1, dA1 + 6, dB + 6);
                    wgmma_commit_group();
                }
                int rel_st = st;
                if (++st == STAGES) { st = 0; ph ^= 1; }

                if constexpr (WAIT_DEPTH == 1) {
                    for (int kt = 1; kt < num_k; ++kt) {
                        mbarrier_wait_parity(&full_mbar[st], ph);
                        uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                        uint64_t dA0 = desc_A0 + off, dA1 = desc_A1 + off, dB = desc_B0 + off;
                        wgmma_fence();
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 0, dB + 0);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 0, dB + 0);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 2, dB + 2);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 2, dB + 2);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 4, dB + 4);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 4, dB + 4);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 6, dB + 6);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 6, dB + 6);
                        wgmma_commit_group();

                        wgmma_wait_group<1>();
                        if (is_warp_leader) mbarrier_arrive(&empty_mbar[rel_st]);
                        rel_st = st;
                        if (++st == STAGES) { st = 0; ph ^= 1; }
                    }
                    if (is_warp_leader) mbarrier_arrive(&mma_turn_mbar[other_cwg]);
                    wgmma_wait_group<0>();
                    if (is_warp_leader) mbarrier_arrive(&empty_mbar[rel_st]);
                } else {
                    // WAIT_DEPTH == 2: hoist kt = 1
                    if (num_k >= 2) {
                        mbarrier_wait_parity(&full_mbar[st], ph);
                        uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                        uint64_t dA0 = desc_A0 + off, dA1 = desc_A1 + off, dB = desc_B0 + off;
                        wgmma_fence();
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 0, dB + 0);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 0, dB + 0);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 2, dB + 2);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 2, dB + 2);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 4, dB + 4);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 4, dB + 4);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 6, dB + 6);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 6, dB + 6);
                        wgmma_commit_group();
                        if (++st == STAGES) { st = 0; ph ^= 1; }
                    }
                    for (int kt = 2; kt < num_k; ++kt) {
                        mbarrier_wait_parity(&full_mbar[st], ph);
                        uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                        uint64_t dA0 = desc_A0 + off, dA1 = desc_A1 + off, dB = desc_B0 + off;
                        wgmma_fence();
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 0, dB + 0);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 0, dB + 0);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 2, dB + 2);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 2, dB + 2);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 4, dB + 4);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 4, dB + 4);
                        wgmma_m64n128k16_bf16<1>(acc0, dA0 + 6, dB + 6);
                        wgmma_m64n128k16_bf16<1>(acc1, dA1 + 6, dB + 6);
                        wgmma_commit_group();

                        wgmma_wait_group<2>();
                        if (is_warp_leader) mbarrier_arrive(&empty_mbar[rel_st]);
                        if (++rel_st == STAGES) rel_st = 0;
                        if (++st == STAGES) { st = 0; ph ^= 1; }
                    }
                    if (is_warp_leader) mbarrier_arrive(&mma_turn_mbar[other_cwg]);
                    wgmma_wait_group<0>();
                    if (is_warp_leader) {
                        mbarrier_arrive(&empty_mbar[rel_st]);
                        if (num_k >= 2) {
                            if (++rel_st == STAGES) rel_st = 0;
                            mbarrier_arrive(&empty_mbar[rel_st]);
                        }
                    }
                }

                run_epi_64x128(acc0, sEpi, p, u, dp, du, strideI, 0,  0, bm, bn, hi, local_tid, wg_id);
                run_epi_64x128(acc1, sEpi, p, u, dp, du, strideI, 64, 0, bm, bn, hi, local_tid, wg_id);
                iter += 2;
            }
        } else if constexpr (MODE == 2) {
            // 64x128 Ping-Pong (1x wgmma.m64n128k16)
            const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_stages);
            const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_stages + A_ELEMS);
            const int stride_tiles = gridDim.x << 1;

            int cur_ex = 0, iter = cwg, turn_ph = cwg ^ 1;
            for (int tile_id = (blockIdx.x << 1) + cwg; tile_id < total_tiles; tile_id += stride_tiles) {
                int ex, bm, bn, hi;
                decode_tile_coords(tile_id, cur_ex, ex, bm, bn, hi);

                float acc[64];
                int g_base = iter * num_k;
                int st = g_base % STAGES;
                int ph = (g_base / STAGES) & 1;

                mbarrier_wait_parity(&mma_turn_mbar[cwg], turn_ph);
                turn_ph ^= 1;

                mbarrier_wait_parity(&full_mbar[st], ph);
                {
                    uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                    uint64_t dA = desc_A0 + off, dB = desc_B0 + off;
                    wgmma_fence();
                    wgmma_m64n128k16_bf16<0>(acc, dA + 0, dB + 0);
                    wgmma_m64n128k16_bf16<1>(acc, dA + 2, dB + 2);
                    wgmma_m64n128k16_bf16<1>(acc, dA + 4, dB + 4);
                    wgmma_m64n128k16_bf16<1>(acc, dA + 6, dB + 6);
                    wgmma_commit_group();
                }
                int prev_st = st;
                if (++st == STAGES) { st = 0; ph ^= 1; }

                for (int kt = 1; kt < num_k; ++kt) {
                    mbarrier_wait_parity(&full_mbar[st], ph);
                    uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                    uint64_t dA = desc_A0 + off, dB = desc_B0 + off;
                    wgmma_fence();
                    wgmma_m64n128k16_bf16<1>(acc, dA + 0, dB + 0);
                    wgmma_m64n128k16_bf16<1>(acc, dA + 2, dB + 2);
                    wgmma_m64n128k16_bf16<1>(acc, dA + 4, dB + 4);
                    wgmma_m64n128k16_bf16<1>(acc, dA + 6, dB + 6);
                    wgmma_commit_group();

                    wgmma_wait_group<1>();
                    if (is_warp_leader) mbarrier_arrive(&empty_mbar[prev_st]);
                    prev_st = st;
                    if (++st == STAGES) { st = 0; ph ^= 1; }
                }

                if (is_warp_leader) mbarrier_arrive(&mma_turn_mbar[other_cwg]);
                wgmma_wait_group<0>();
                if (is_warp_leader) mbarrier_arrive(&empty_mbar[prev_st]);

                run_epi_64x128(acc, sEpi, p, u, dp, du, strideI, 0, 0, bm, bn, hi, local_tid, wg_id);
                iter += 2;
            }
        } else {
            // MODE == 0: 128x256 Cooperative (8 warp-leader arrivals on empty_mbar, ZERO BAR.SYNC!)
            const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_stages + cwg * (64 * BK));
            const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_stages + A_ELEMS);

            int cur_ex = 0, st = 0, ph = 0;
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int ex, bm, bn, hi;
                decode_tile_coords(tile_id, cur_ex, ex, bm, bn, hi);
                float acc[128];

                mbarrier_wait_parity(&full_mbar[st], ph);
                {
                    uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                    uint64_t dA = desc_A0 + off, dB = desc_B0 + off;
                    wgmma_fence();
                    wgmma_m64n256k16_bf16<0>(acc, dA + 0, dB + 0);
                    wgmma_m64n256k16_bf16<1>(acc, dA + 2, dB + 2);
                    wgmma_m64n256k16_bf16<1>(acc, dA + 4, dB + 4);
                    wgmma_m64n256k16_bf16<1>(acc, dA + 6, dB + 6);
                    wgmma_commit_group();
                }
                int prev_st = st;
                if (++st == STAGES) { st = 0; ph ^= 1; }

                for (int kt = 1; kt < num_k; ++kt) {
                    mbarrier_wait_parity(&full_mbar[st], ph);
                    uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                    uint64_t dA = desc_A0 + off, dB = desc_B0 + off;
                    wgmma_fence();
                    wgmma_m64n256k16_bf16<1>(acc, dA + 0, dB + 0);
                    wgmma_m64n256k16_bf16<1>(acc, dA + 2, dB + 2);
                    wgmma_m64n256k16_bf16<1>(acc, dA + 4, dB + 4);
                    wgmma_m64n256k16_bf16<1>(acc, dA + 6, dB + 6);
                    wgmma_commit_group();

                    wgmma_wait_group<1>();
                    if (is_warp_leader) mbarrier_arrive(&empty_mbar[prev_st]);
                    prev_st = st;
                    if (++st == STAGES) { st = 0; ph ^= 1; }
                }
                wgmma_wait_group<0>();
                if (is_warp_leader) mbarrier_arrive(&empty_mbar[prev_st]);

                run_epi_64x128(&acc[0],  sEpi, p, u, dp, du, strideI, cwg * 64, 0,   bm, bn, hi, local_tid, wg_id);
                run_epi_64x128(&acc[64], sEpi, p, u, dp, du, strideI, cwg * 64, 128, bm, bn, hi, local_tid, wg_id);
            }
        }
    }
#else
    (void)tmap_dy; (void)tmap_wd; (void)p; (void)u; (void)cu_seqlens;
    (void)dp; (void)du; (void)m; (void)h; (void)i_dim; (void)e;
#endif
}

// ============================================================================
// Kernel 2: 2-CTA Cluster TMA Multicast 128x128 Ping-Pong (__cluster_dims__(2,1,1))
//   4 warp-leaders per WG: rank 0 empty_mbar count = 8, rank 1 empty_mbar count = 4!
// ============================================================================
template <int STAGES, int GROUP_M>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
grouped_gemm_v11_128x128_pp_mcast2(
    const __grid_constant__ CUtensorMap tmap_dy,
    const __grid_constant__ CUtensorMap tmap_wd,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int A_ELEMS = BM * BK;
    constexpr int B_ELEMS = BN * BK;
    constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;
    constexpr uint32_t STAGE_TX_BYTES = static_cast<uint32_t>(STAGE_ELEMS * sizeof(__nv_bfloat16));
    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>((STAGE_ELEMS * 2) >> 4);
    constexpr int EPI_FLOATS_PER_WG = 32 * 128;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* smem_stages = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    float* sEpi_base = reinterpret_cast<float*>(smem_stages + STAGES * STAGE_ELEMS);
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(sEpi_base + 2 * EPI_FLOATS_PER_WG);
    uint64_t* empty_mbar = full_mbar + STAGES;
    uint64_t* mma_turn_mbar = empty_mbar + STAGES;
    int* s_cu = reinterpret_cast<int*>(mma_turn_mbar + 2);
    int* s_tile_prefix = s_cu + (e + 1);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int local_tid = tid & 127;
    const bool is_warp_leader = ((local_tid & 31) == 0);
    const uint32_t rank = get_cluster_rank();
    const int cluster_id = blockIdx.x >> 1;
    const int num_clusters = gridDim.x >> 1;
    const int num_n_tiles = i_dim >> 7;
    const int num_k = h >> 6;

    for (int idx = tid; idx <= e; idx += 384) {
        s_cu[idx] = cu_seqlens[idx];
    }
    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            mbarrier_init(&full_mbar[st], 1);
            mbarrier_init(&empty_mbar[st], (rank == 0) ? 8 : 4);
        }
        mbarrier_init(&mma_turn_mbar[0], 4);
        mbarrier_init(&mma_turn_mbar[1], 4);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

        int acc_tiles = 0;
        s_tile_prefix[0] = 0;
        for (int ex = 0; ex < e; ++ex) {
            int len = s_cu[ex + 1] - s_cu[ex];
            int mt = (len > 0) ? ((len + BM - 1) >> 7) : 0;
            acc_tiles += mt * num_n_tiles;
            s_tile_prefix[ex + 1] = acc_tiles;
        }
    }
    __syncthreads();
    cluster_sync();

    const int total_tiles = s_tile_prefix[e];
    if (total_tiles == 0) return;

    auto decode_tile_coords = [&](int tile_id, int& cur_ex, int& ex_out, int& bm_out, int& bn_out, int& hi_out) {
        while (cur_ex + 1 < e && s_tile_prefix[cur_ex + 1] <= tile_id) cur_ex++;
        ex_out = cur_ex;
        const int lo = s_cu[cur_ex];
        hi_out = s_cu[cur_ex + 1];
        const int local_tile = tile_id - s_tile_prefix[cur_ex];
        const int num_m_tiles = (hi_out - lo + BM - 1) >> 7;
        const int num_in_grp = GROUP_M * num_n_tiles;
        const int grp_id = local_tile / num_in_grp;
        const int first_m = grp_id * GROUP_M;
        const int grp_sz_m = min(num_m_tiles - first_m, GROUP_M);
        const int in_grp = local_tile - grp_id * num_in_grp;
        bm_out = lo + ((first_m + (in_grp % grp_sz_m)) << 7);
        bn_out = (in_grp / grp_sz_m) << 7;
    };

    const int stride_tiles = num_clusters << 2;

    if (wg_id == 0) {
        warpgroup_reg_dealloc_40();
        if (tid == 0) {
            int prod_st = 0, prod_ph = 1;
            int cur_ex0 = 0, cur_ex1 = 0;

            for (int base = cluster_id << 2; base < total_tiles; base += stride_tiles) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int t0 = base + (sub << 1);
                    int t1 = t0 + 1;
                    int my_tile = t0 + (int)rank;
                    if (my_tile >= total_tiles) break;

                    int ex0, bm0, bn0, hi0;
                    decode_tile_coords(t0, cur_ex0, ex0, bm0, bn0, hi0);

                    bool has_t1 = (t1 < total_tiles);
                    int ex1 = -1, bm1 = 0, bn1 = -1, hi1 = 0;
                    if (has_t1) {
                        decode_tile_coords(t1, cur_ex1, ex1, bm1, bn1, hi1);
                    }
                    bool same_b = has_t1 && (ex0 == ex1) && (bn0 == bn1);

                    int my_ex = (rank == 0) ? ex0 : ex1;
                    int my_bm = (rank == 0) ? bm0 : bm1;
                    int my_bn = (rank == 0) ? bn0 : bn1;

                    for (int kt = 0; kt < num_k; ++kt) {
                        mbarrier_wait_parity(&empty_mbar[prod_st], prod_ph);
                        mbarrier_arrive_expect_tx(&full_mbar[prod_st], STAGE_TX_BYTES);

                        __nv_bfloat16* sA = smem_stages + prod_st * STAGE_ELEMS;
                        __nv_bfloat16* sB = sA + A_ELEMS;
                        int k_off = kt << 6;
                        tma_load_2d(sA, &tmap_dy, k_off, my_bm, &full_mbar[prod_st]);

                        if (rank == 0) {
                            if (same_b) {
                                tma_load_3d_multicast(sB, &tmap_wd, k_off, my_bn, my_ex, &full_mbar[prod_st], 0x3);
                            } else {
                                tma_load_3d(sB, &tmap_wd, k_off, my_bn, my_ex, &full_mbar[prod_st]);
                            }
                        } else {
                            if (!same_b) {
                                tma_load_3d(sB, &tmap_wd, k_off, my_bn, my_ex, &full_mbar[prod_st]);
                            }
                        }
                        if (++prod_st == STAGES) { prod_st = 0; prod_ph ^= 1; }
                    }
                }
            }
        }
    } else {
        warpgroup_reg_alloc_232();
        const int cwg = wg_id - 1;
        const int other_cwg = cwg ^ 1;
        float* sEpi = sEpi_base + cwg * EPI_FLOATS_PER_WG;
        const size_t strideI = (size_t)i_dim;

        const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_stages);
        const uint64_t desc_A1 = make_wgmma_desc_sw128(smem_stages + 64 * BK);
        const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_stages + A_ELEMS);

        int cur_ex = 0, iter = cwg, turn_ph = cwg ^ 1;
        for (int tile_id = (cluster_id << 2) + (cwg << 1) + (int)rank;
             tile_id < total_tiles;
             tile_id += stride_tiles) {

            int ex, bm, bn, hi;
            decode_tile_coords(tile_id, cur_ex, ex, bm, bn, hi);

            float acc0[64], acc1[64];
            int g_base = iter * num_k;
            int st = g_base % STAGES;
            int ph = (g_base / STAGES) & 1;

            mbarrier_wait_parity(&mma_turn_mbar[cwg], turn_ph);
            turn_ph ^= 1;

            const bool no_partner = (rank == 0) && (tile_id + 1 >= total_tiles);
            auto release_stage = [&](int rel) {
                if (is_warp_leader) {
                    mbarrier_arrive(&empty_mbar[rel]);
                    if (rank == 1) {
                        mbarrier_arrive_cluster(&empty_mbar[rel], 0);
                    } else if (no_partner) {
                        mbarrier_arrive(&empty_mbar[rel]);
                    }
                }
            };

            mbarrier_wait_parity(&full_mbar[st], ph);
            {
                uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                uint64_t dA0 = desc_A0 + off, dA1 = desc_A1 + off, dB = desc_B0 + off;
                wgmma_fence();
                wgmma_m64n128k16_bf16<0>(acc0, dA0 + 0, dB + 0);
                wgmma_m64n128k16_bf16<0>(acc1, dA1 + 0, dB + 0);
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 2, dB + 2);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 2, dB + 2);
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 4, dB + 4);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 4, dB + 4);
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 6, dB + 6);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 6, dB + 6);
                wgmma_commit_group();
            }
            int prev_st = st;
            if (++st == STAGES) { st = 0; ph ^= 1; }

            for (int kt = 1; kt < num_k; ++kt) {
                mbarrier_wait_parity(&full_mbar[st], ph);
                uint64_t off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
                uint64_t dA0 = desc_A0 + off, dA1 = desc_A1 + off, dB = desc_B0 + off;
                wgmma_fence();
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 0, dB + 0);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 0, dB + 0);
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 2, dB + 2);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 2, dB + 2);
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 4, dB + 4);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 4, dB + 4);
                wgmma_m64n128k16_bf16<1>(acc0, dA0 + 6, dB + 6);
                wgmma_m64n128k16_bf16<1>(acc1, dA1 + 6, dB + 6);
                wgmma_commit_group();

                wgmma_wait_group<1>();
                release_stage(prev_st);
                prev_st = st;
                if (++st == STAGES) { st = 0; ph ^= 1; }
            }

            if (is_warp_leader) mbarrier_arrive(&mma_turn_mbar[other_cwg]);
            wgmma_wait_group<0>();
            release_stage(prev_st);

            run_epi_64x128(acc0, sEpi, p, u, dp, du, strideI, 0,  0, bm, bn, hi, local_tid, wg_id);
            run_epi_64x128(acc1, sEpi, p, u, dp, du, strideI, 64, 0, bm, bn, hi, local_tid, wg_id);
            iter += 2;
        }
    }
    cluster_sync();
#else
    (void)tmap_dy; (void)tmap_wd; (void)p; (void)u; (void)cu_seqlens;
    (void)dp; (void)du; (void)m; (void)h; (void)i_dim; (void)e;
#endif
}

typedef CUresult (*cuTensorMapEncodeTiled_fn)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

cuTensorMapEncodeTiled_fn get_tma_encode_fn() {
    static cuTensorMapEncodeTiled_fn fn = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void* ptr = nullptr;
        if (cudaGetDriverEntryPointByVersion(
                "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault) == cudaSuccess) {
            fn = reinterpret_cast<cuTensorMapEncodeTiled_fn>(ptr);
        }
    }
    return fn;
}

struct DeviceInfo {
    int sms, major, minor, max_optin_smem;
};

const DeviceInfo& get_device_info() {
    static DeviceInfo info{0, 0, 0, 0};
    if (info.sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&info.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&info.major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&info.minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&info.max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    }
    return info;
}

bool make_tmap_dy(CUtensorMap& tmap, const __nv_bfloat16* dy, int m, int h, int bm) {
    auto fn = get_tma_encode_fn();
    if (!fn) return false;
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(h), static_cast<cuuint64_t>(m)};
    cuuint64_t gstride[1] = {static_cast<cuuint64_t>(h) * sizeof(__nv_bfloat16)};
    cuuint32_t bdim[2] = {64U, static_cast<cuuint32_t>(bm)};
    cuuint32_t estride[2] = {1U, 1U};
    return fn(&tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
              const_cast<__nv_bfloat16*>(dy), gdim, gstride, bdim, estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool make_tmap_wd(CUtensorMap& tmap, const __nv_bfloat16* wd, int e, int i_dim, int h) {
    auto fn = get_tma_encode_fn();
    if (!fn) return false;
    cuuint64_t gdim[3] = {
        static_cast<cuuint64_t>(h),
        static_cast<cuuint64_t>(i_dim),
        static_cast<cuuint64_t>(e)
    };
    cuuint64_t gstride[2] = {
        static_cast<cuuint64_t>(h) * sizeof(__nv_bfloat16),
        static_cast<cuuint64_t>(i_dim) * static_cast<cuuint64_t>(h) * sizeof(__nv_bfloat16)
    };
    cuuint32_t bdim[3] = {64U, 128U, 1U};
    cuuint32_t estride[3] = {1U, 1U, 1U};
    return fn(&tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
              const_cast<__nv_bfloat16*>(wd), gdim, gstride, bdim, estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int MODE, int BM, int BN, int STAGES, int GROUP_M, int WAIT_DEPTH>
bool try_launch_single(
    const __nv_bfloat16* dy, const __nv_bfloat16* wd,
    const __nv_bfloat16* p, const __nv_bfloat16* u,
    const int* cu_seqlens, __nv_bfloat16* dp, __nv_bfloat16* du,
    int m, int h, int i_dim, int e, const DeviceInfo& dev_info) {

    constexpr int BK = 64;
    size_t smem_bytes = STAGES * (BM * BK + BN * BK) * sizeof(__nv_bfloat16) +
                        2 * 32 * 128 * sizeof(float) +
                        (2 * STAGES + 2) * sizeof(uint64_t) +
                        2 * (size_t)(e + 1) * sizeof(int);
    smem_bytes = (smem_bytes + 127) & ~size_t(127);
    if ((int)smem_bytes > dev_info.max_optin_smem) return false;

    struct TmaCache {
        const __nv_bfloat16 *dy = nullptr, *wd = nullptr;
        int m = 0, h = 0, i_dim = 0, e = 0;
        CUtensorMap tmap_dy{}, tmap_wd{};
        bool valid = false;
    };
    static TmaCache cache;
    if (!cache.valid || cache.dy != dy || cache.wd != wd ||
        cache.m != m || cache.h != h || cache.i_dim != i_dim || cache.e != e) {
        if (!make_tmap_dy(cache.tmap_dy, dy, m, h, BM)) return false;
        if (!make_tmap_wd(cache.tmap_wd, wd, e, i_dim, h)) return false;
        cache.dy = dy; cache.wd = wd; cache.m = m; cache.h = h; cache.i_dim = i_dim; cache.e = e;
        cache.valid = true;
    }

    auto kernel = grouped_gemm_v11_single<MODE, BM, BN, STAGES, GROUP_M, WAIT_DEPTH>;
    static size_t max_smem_set = 0;
    if (smem_bytes > max_smem_set) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) != cudaSuccess)
            return false;
        max_smem_set = smem_bytes;
    }

    int max_m_tiles = (m + BM - 1) / BM + e;
    int max_tiles = max_m_tiles * (i_dim / BN);
    int max_ctas = (MODE == 1 || MODE == 2) ? ((max_tiles + 1) >> 1) : max_tiles;
    int grid_x = dev_info.sms;
    if (grid_x > max_ctas) grid_x = max_ctas;
    if (grid_x < 1) grid_x = 1;

    kernel<<<grid_x, 384, smem_bytes>>>(
        cache.tmap_dy, cache.tmap_wd, p, u, cu_seqlens, dp, du, m, h, i_dim, e);
    return true;
}

template <int STAGES, int GROUP_M>
bool try_launch_mcast2(
    const __nv_bfloat16* dy, const __nv_bfloat16* wd,
    const __nv_bfloat16* p, const __nv_bfloat16* u,
    const int* cu_seqlens, __nv_bfloat16* dp, __nv_bfloat16* du,
    int m, int h, int i_dim, int e, const DeviceInfo& dev_info) {

    constexpr int BM = 128, BN = 128, BK = 64;
    size_t smem_bytes = STAGES * (BM * BK + BN * BK) * sizeof(__nv_bfloat16) +
                        2 * 32 * 128 * sizeof(float) +
                        (2 * STAGES + 2) * sizeof(uint64_t) +
                        2 * (size_t)(e + 1) * sizeof(int);
    smem_bytes = (smem_bytes + 127) & ~size_t(127);
    if ((int)smem_bytes > dev_info.max_optin_smem) return false;

    struct TmaCache {
        const __nv_bfloat16 *dy = nullptr, *wd = nullptr;
        int m = 0, h = 0, i_dim = 0, e = 0;
        CUtensorMap tmap_dy{}, tmap_wd{};
        bool valid = false;
    };
    static TmaCache cache;
    if (!cache.valid || cache.dy != dy || cache.wd != wd ||
        cache.m != m || cache.h != h || cache.i_dim != i_dim || cache.e != e) {
        if (!make_tmap_dy(cache.tmap_dy, dy, m, h, BM)) return false;
        if (!make_tmap_wd(cache.tmap_wd, wd, e, i_dim, h)) return false;
        cache.dy = dy; cache.wd = wd; cache.m = m; cache.h = h; cache.i_dim = i_dim; cache.e = e;
        cache.valid = true;
    }

    auto kernel = grouped_gemm_v11_128x128_pp_mcast2<STAGES, GROUP_M>;
    static size_t max_smem_set = 0;
    if (smem_bytes > max_smem_set) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) != cudaSuccess)
            return false;
        max_smem_set = smem_bytes;
    }

    int max_m_tiles = (m + BM - 1) / BM + e;
    int max_tiles = max_m_tiles * (i_dim / BN);
    int max_clusters = (max_tiles + 3) >> 2;
    int num_clusters = dev_info.sms >> 1;
    if (num_clusters > max_clusters) num_clusters = max_clusters;
    if (num_clusters < 1) num_clusters = 1;
    int grid_x = num_clusters << 1;

    kernel<<<grid_x, 384, smem_bytes>>>(
        cache.tmap_dy, cache.tmap_wd, p, u, cu_seqlens, dp, du, m, h, i_dim, e);
    return true;
}

} // namespace

extern "C" void solution(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* wd,
    const __nv_bfloat16* p,
    const __nv_bfloat16* u,
    const int* cu_seqlens,
    __nv_bfloat16* dp,
    __nv_bfloat16* du,
    int m, int h, int i, int e) {

    if (m <= 0 || h <= 0 || i <= 0 || e <= 0) return;

    const auto& dev_info = get_device_info();
    const bool aligned_ptrs =
        (((uintptr_t)dy | (uintptr_t)wd | (uintptr_t)p |
          (uintptr_t)u | (uintptr_t)dp | (uintptr_t)du) & 15) == 0;

    if (dev_info.major == 9 && dev_info.minor == 0 &&
        (h & 63) == 0 && e <= MAX_SMEM_E && aligned_ptrs) {
        bool ok = false;
#if V11_CFG == 0
        // 128x256 Cooperative (4 warps/WG -> count=8, ZERO BAR.SYNC!)
        if ((i & 255) == 0) ok = try_launch_single<0, 128, 256, 4, 8, 1>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e, dev_info);
#elif V11_CFG == 1
        // 128x128 Ping-Pong, STAGES=5, GROUP_M=8, WAIT_DEPTH=1 (reference)
        if ((i & 127) == 0) ok = try_launch_single<1, 128, 128, 5, 8, 1>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e, dev_info);
#elif V11_CFG == 2
        // 128x128 Ping-Pong, STAGES=5, GROUP_M=8, WAIT_DEPTH=2 (hoisted kt=0,1)
        if ((i & 127) == 0) ok = try_launch_single<1, 128, 128, 5, 8, 2>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e, dev_info);
#elif V11_CFG == 3
        // 128x128 Ping-Pong, STAGES=5, GROUP_M=16, WAIT_DEPTH=1
        if ((i & 127) == 0) ok = try_launch_single<1, 128, 128, 5, 16, 1>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e, dev_info);
#elif V11_CFG == 4
        // 128x128 Ping-Pong + 2-CTA Cluster TMA Multicast! STAGES=5, GROUP_M=8
        if ((i & 127) == 0) ok = try_launch_mcast2<5, 8>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e, dev_info);
#elif V11_CFG == 5
        // 64x128 Ping-Pong, STAGES=7, GROUP_M=8 (small-M specialist!)
        if ((i & 127) == 0) ok = try_launch_single<2, 64, 128, 7, 8, 1>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e, dev_info);
#endif
        if (ok) return;
    }

    dim3 block(16, 16);
    dim3 grid((i + 15) / 16, (m + 15) / 16);
    grouped_gemm_swiglu_general<<<grid, block>>>(
        dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
}
