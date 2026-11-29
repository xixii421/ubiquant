#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

// ============================================================================
// Fast Math Helpers
// ============================================================================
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

// ============================================================================
// General Fallback Kernel (arbitrary H, I, E, unaligned pointers/shapes)
// ============================================================================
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

// ============================================================================
// Hopper SM90a TMA + Mbarrier + WGMMA Primitives (N = 32, 64, 128, 256)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ void warpgroup_reg_alloc_232() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
}

__device__ __forceinline__ void warpgroup_reg_dealloc_40() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
}

__device__ __forceinline__ void warpgroup_bar_sync_wg(int cwg) {
    if (cwg == 0) {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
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

// Hardware-sleeping wait (0 SMEM busy-spin, 0 BAR.SYNC needed in K-loop!)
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
    desc |= (1ULL << 16);   // LBO = 16B >> 4
    desc |= (64ULL << 32);  // SBO = 1024B >> 4 (8 rows * 128B/row)
    desc |= (1ULL << 62);   // 128B swizzle
    return desc;
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n32k16_bf16(
    float* d, uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
        "%16, %17, %18, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_bf16(
    float* d, uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_bf16(
    float* d, uint64_t desc_a, uint64_t desc_b) {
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
    float* d, uint64_t desc_a, uint64_t desc_b) {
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

template <int N_WGMMA, int SCALE_D>
__device__ __forceinline__ void wgmma_dispatch(float* acc, uint64_t dA, uint64_t dB) {
    if constexpr (N_WGMMA == 256) wgmma_m64n256k16_bf16<SCALE_D>(acc, dA, dB);
    else if constexpr (N_WGMMA == 128) wgmma_m64n128k16_bf16<SCALE_D>(acc, dA, dB);
    else if constexpr (N_WGMMA == 64) wgmma_m64n64k16_bf16<SCALE_D>(acc, dA, dB);
    else wgmma_m64n32k16_bf16<SCALE_D>(acc, dA, dB);
}

template <int N_WGMMA, int STAGES, uint64_t STAGE_DESC_STRIDE>
__device__ __forceinline__ void run_kloop_and_handoff(
    float* acc, int g_base, int num_k,
    uint64_t desc_A0, uint64_t desc_B0,
    uint64_t* full_mbar, uint64_t* empty_mbar,
    uint64_t* other_turn_mbar, int local_tid) {
    // kt = 0 (SCALE_D = 0)
    {
        int st = g_base & (STAGES - 1);
        int ph = (g_base >> 2) & 1;
        mbarrier_wait_parity(&full_mbar[st], ph);

        uint64_t st_off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
        uint64_t dA = desc_A0 + st_off;
        uint64_t dB = desc_B0 + st_off;
        wgmma_fence();
        wgmma_dispatch<N_WGMMA, 0>(acc, dA + 0, dB + 0);
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 2, dB + 2);
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 4, dB + 4);
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 6, dB + 6);
        wgmma_commit_group();
    }
    int prev_st = g_base & (STAGES - 1);

    // Pipelined K-loop: NO BAR.SYNC inside! Hardware-sleeping mbarrier wait!
    for (int kt = 1; kt < num_k; ++kt) {
        int g = g_base + kt;
        int st = g & (STAGES - 1);
        int ph = (g >> 2) & 1;
        mbarrier_wait_parity(&full_mbar[st], ph);

        uint64_t st_off = static_cast<uint64_t>(st) * STAGE_DESC_STRIDE;
        uint64_t dA = desc_A0 + st_off;
        uint64_t dB = desc_B0 + st_off;
        wgmma_fence();
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 0, dB + 0);
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 2, dB + 2);
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 4, dB + 4);
        wgmma_dispatch<N_WGMMA, 1>(acc, dA + 6, dB + 6);
        wgmma_commit_group();

        wgmma_wait_group<1>();
        if (local_tid == 0) {
            mbarrier_arrive(&empty_mbar[prev_st]);
        }
        prev_st = st;
    }

    // Hand off Tensor Core to other WG immediately!
    if (local_tid == 0) {
        mbarrier_arrive(other_turn_mbar);
    }

    wgmma_wait_group<0>();
    if (local_tid == 0) {
        mbarrier_arrive(&empty_mbar[prev_st]);
    }
}

template <int N_WGMMA, int EPI_STRIDE>
__device__ __forceinline__ void run_transposed_epilogue(
    const float* acc, float* sEpi,
    const __nv_bfloat16* p, const __nv_bfloat16* u,
    __nv_bfloat16* dp, __nv_bfloat16* du,
    size_t strideI, int bi, int bm, int hi, int local_tid, int cwg) {
    const int warp_in_wg = local_tid >> 5;
    const int lane_id = local_tid & 31;
    const int gid = lane_id >> 2;
    const int tid_g = (lane_id & 3) << 1;
    const int i0 = (warp_in_wg << 4) + gid;
    const int i1 = i0 + 8;

    const int epi_r = local_tid >> 3;
    const int epi_c = (local_tid & 7) << 3;

    constexpr int NUM_SLICES = N_WGMMA >> 5;
    #pragma unroll
    for (int sl = 0; sl < NUM_SLICES; ++sl) {
        int m_slice_base = bm + (sl << 5);
        if (m_slice_base < hi) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                int n_idx = (sl << 2) + ns;
                int mr = (ns << 3) + tid_g;
                sEpi[(mr + 0) * EPI_STRIDE + i0] = acc[n_idx * 4 + 0];
                sEpi[(mr + 1) * EPI_STRIDE + i0] = acc[n_idx * 4 + 1];
                sEpi[(mr + 0) * EPI_STRIDE + i1] = acc[n_idx * 4 + 2];
                sEpi[(mr + 1) * EPI_STRIDE + i1] = acc[n_idx * 4 + 3];
            }
            warpgroup_bar_sync_wg(cwg);

            int lr0 = epi_r;
            int lr1 = 16 + epi_r;
            int g_row0 = m_slice_base + lr0;
            int g_row1 = m_slice_base + lr1;
            bool v0 = (g_row0 < hi);
            bool v1 = (g_row1 < hi);
            size_t idx0 = (size_t)g_row0 * strideI + (bi + epi_c);
            size_t idx1 = (size_t)g_row1 * strideI + (bi + epi_c);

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
                const float4 d_lo = *reinterpret_cast<const float4*>(&sEpi[lr0 * EPI_STRIDE + epi_c]);
                const float4 d_hi = *reinterpret_cast<const float4*>(&sEpi[lr0 * EPI_STRIDE + epi_c + 4]);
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
                const float4 d_lo = *reinterpret_cast<const float4*>(&sEpi[lr1 * EPI_STRIDE + epi_c]);
                const float4 d_hi = *reinterpret_cast<const float4*>(&sEpi[lr1 * EPI_STRIDE + epi_c + 4]);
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
            warpgroup_bar_sync_wg(cwg);
        }
    }
}

#endif // __CUDA_ARCH__ == 900

// ============================================================================
// v9: Hopper SM90a TRANSPOSED Ping-Pong TMA + Dynamic-N WGMMA (D_e^T = Wd @ dy^T)
//
// Why Transposed (A = Wd[e] along I [64], B = dy[lo:hi] along M_e [N <= 256])?
//  1. I (1536 / 2560) is ALWAYS an exact multiple of 64 -> 0.00% padding waste on A!
//  2. Variable expert length M_e goes on WGMMA's flexible N dimension:
//     full 256-token tiles use wgmma.m64n256k16, while tail tiles dynamically
//     select N in {32, 64, 128, 256} -> slashes avg256 M-padding waste from ~15% to ~2%!
//  3. 4x lower Wd traffic (8 KB/stage vs 32 KB/stage) + adjacent I-tiles share dy in L2!
//  4. NO BAR.SYNC inside K-loop (hardware-sleeping mbarrier_wait_parity on all 128
//     consumer threads + 1-thread empty_mbar arrive) + 4-stage unrolled K-loop!
//  5. Free in-SMEM transpose through 8.5 KB/WG padded sEpi[32][68] -> 100% coalesced
//     128-bit (uint4) LDG.128 / STG.128 along contiguous I, 100% hidden by Ping-Pong!
// ============================================================================
constexpr int MAX_SMEM_E = 1024;

template <int GROUP_I>
__global__ void __launch_bounds__(384, 1)
grouped_gemm_swiglu_hopper_transposed_pingpong(
    const __grid_constant__ CUtensorMap tmap_wd,
    const __grid_constant__ CUtensorMap tmap_dy,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int BM_I = 64;   // along I (exact divisor of 1536 and 2560!)
    constexpr int BN_M = 256;  // max tokens per tile along M_e
    constexpr int BK = 64;
    constexpr int STAGES = 4;
    constexpr int A_ELEMS = BM_I * BK;              // 4096 BF16 = 8 KB (Wd)
    constexpr int B_ELEMS = BN_M * BK;              // 16384 BF16 = 32 KB (dy)
    constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;  // 20480 BF16 = 40 KB
    constexpr uint32_t TX_BYTES_FULL = static_cast<uint32_t>((A_ELEMS + B_ELEMS) * 2);     // 40 KB
    constexpr uint32_t TX_BYTES_HALF = static_cast<uint32_t>((A_ELEMS + 128 * BK) * 2);    // 24 KB
    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>((STAGE_ELEMS * 2) >> 4);
    constexpr int EPI_STRIDE = 68;                  // +4 float padding -> 0 bank conflicts on transpose!
    constexpr int EPI_FLOATS_PER_WG = 32 * EPI_STRIDE; // 2176 floats = 8,704 B (~8.5 KB/WG)

    // SMEM Layout (~179 KB <= 227 KB opt-in on H20):
    //  [0 .. 160 KB)   : 4-stage TMA ring buffer (4 x 40 KB, 1024B aligned)
    //  [160 .. 177 KB) : sEpi[2][32 * 68] floats
    //  [177 KB ..)     : mbarriers (80 B) + s_cu + s_tile_prefix
    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* smem_stages = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    float* sEpi_base = reinterpret_cast<float*>(smem_stages + STAGES * STAGE_ELEMS);
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(
        (reinterpret_cast<uintptr_t>(sEpi_base + 2 * EPI_FLOATS_PER_WG) + 15) & ~uintptr_t(15));
    uint64_t* empty_mbar = full_mbar + STAGES;
    uint64_t* mma_turn_mbar = empty_mbar + STAGES;
    int* s_cu = reinterpret_cast<int*>(mma_turn_mbar + 2);
    int* s_tile_prefix = s_cu + (e + 1);

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;         // 0 = Producer, 1 = WG1, 2 = WG2
    const int local_tid = tid & 127;
    const int num_i_tiles = i_dim >> 6; // i_dim / 64 (24 for A, 40 for B)
    const int num_k = h >> 6;           // h / 64 (24 for A, 48 for B)

    for (int idx = tid; idx <= e; idx += 384) {
        s_cu[idx] = cu_seqlens[idx];
    }
    __syncthreads();

    if (tid == 0) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            mbarrier_init(&full_mbar[st], 1);
            mbarrier_init(&empty_mbar[st], 1);
        }
        mbarrier_init(&mma_turn_mbar[0], 1);
        mbarrier_init(&mma_turn_mbar[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

        int acc_tiles = 0;
        s_tile_prefix[0] = 0;
        for (int ex = 0; ex < e; ++ex) {
            int len = s_cu[ex + 1] - s_cu[ex];
            int mt = (len > 0) ? ((len + BN_M - 1) >> 8) : 0;
            acc_tiles += mt * num_i_tiles;
            s_tile_prefix[ex + 1] = acc_tiles;
        }
    }
    __syncthreads();

    const int total_tiles = s_tile_prefix[e];
    if (total_tiles == 0) return;

    // Decode tile_id -> (ex, bi along I, bm along M, hi, valid_m = min(256, hi - bm))
    // Group consecutive I-tiles (GROUP_I) so WG1 & WG2 share the SAME dy[bm:bm+N] in L2!
    auto decode_tile_coords = [&](int tile_id, int& cur_ex, int& ex_out,
                                  int& bi_out, int& bm_out, int& hi_out, int& valid_m_out) {
        while (cur_ex + 1 < e && s_tile_prefix[cur_ex + 1] <= tile_id) {
            cur_ex++;
        }
        ex_out = cur_ex;
        const int lo = s_cu[cur_ex];
        hi_out = s_cu[cur_ex + 1];
        const int local_tile = tile_id - s_tile_prefix[cur_ex];
        const int num_m_tiles = (hi_out - lo + BN_M - 1) >> 8;

        const int num_in_grp = GROUP_I * num_m_tiles;
        const int grp_id = local_tile / num_in_grp;
        const int first_i = grp_id * GROUP_I;
        const int grp_sz_i = min(num_i_tiles - first_i, GROUP_I);
        const int in_grp = local_tile - grp_id * num_in_grp;
        const int ti = first_i + (in_grp % grp_sz_i);
        const int tm = in_grp / grp_sz_i;

        bi_out = ti << 6;
        bm_out = lo + (tm << 8);
        valid_m_out = min(BN_M, hi_out - bm_out);
    };

    const int stride_tiles = gridDim.x << 1;

    if (wg_id == 0) {
        // ====================================================================
        // PRODUCER WARPGROUP (40 regs/thread, tid == 0 issues TMA!)
        // ====================================================================
        warpgroup_reg_dealloc_40();
        if (tid == 0) {
            int g_step = 0;
            int cur_ex = 0;

            for (int base_tile = blockIdx.x << 1; base_tile < total_tiles; base_tile += stride_tiles) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int tile_id = base_tile + sub;
                    if (tile_id >= total_tiles) break;

                    int ex, bi, bm, hi, valid_m;
                    decode_tile_coords(tile_id, cur_ex, ex, bi, bm, hi, valid_m);
                    const bool need_hi_b = (valid_m > 128);
                    const uint32_t tx_bytes = need_hi_b ? TX_BYTES_FULL : TX_BYTES_HALF;

                    for (int kt = 0; kt < num_k; ++kt) {
                        int st = g_step & (STAGES - 1);
                        int wait_ph = ((g_step >> 2) & 1) ^ 1;

                        mbarrier_wait_parity(&empty_mbar[st], wait_ph);
                        mbarrier_arrive_expect_tx(&full_mbar[st], tx_bytes);

                        __nv_bfloat16* sA = smem_stages + st * STAGE_ELEMS;
                        __nv_bfloat16* sB0 = sA + A_ELEMS;
                        int k_off = kt << 6;

                        tma_load_3d(sA, &tmap_wd, k_off, bi, ex, &full_mbar[st]);
                        tma_load_2d(sB0, &tmap_dy, k_off, bm, &full_mbar[st]);
                        if (need_hi_b) {
                            tma_load_2d(sB0 + (128 * BK), &tmap_dy, k_off, bm + 128, &full_mbar[st]);
                        }
                        g_step++;
                    }
                }
            }
        }
    } else {
        // ====================================================================
        // PING-PONG CONSUMER WARPGROUPS 1 & 2 (232 regs/thread each)
        // ====================================================================
        warpgroup_reg_alloc_232();

        const int cwg = wg_id - 1;
        const int other_cwg = cwg ^ 1;
        const size_t strideI = (size_t)i_dim;
        float* sEpi = sEpi_base + cwg * EPI_FLOATS_PER_WG;

        const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_stages);
        const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_stages + A_ELEMS);

        int cur_ex = 0;
        int iter = cwg;
        int turn_phase = cwg ^ 1;

        for (int tile_id = (blockIdx.x << 1) + cwg; tile_id < total_tiles; tile_id += stride_tiles) {
            int ex, bi, bm, hi, valid_m;
            decode_tile_coords(tile_id, cur_ex, ex, bi, bm, hi, valid_m);

            int g_base = iter * num_k;

            // Wait for our Ping-Pong turn on the Tensor Core (sleeping hardware wait!)
            mbarrier_wait_parity(&mma_turn_mbar[cwg], turn_phase);
            turn_phase ^= 1;

            if (valid_m > 128) {
                float acc[128];
                run_kloop_and_handoff<256, STAGES, STAGE_DESC_STRIDE>(
                    acc, g_base, num_k, desc_A0, desc_B0, full_mbar, empty_mbar, &mma_turn_mbar[other_cwg], local_tid);
                run_transposed_epilogue<256, EPI_STRIDE>(
                    acc, sEpi, p, u, dp, du, strideI, bi, bm, hi, local_tid, cwg);
            } else if (valid_m > 64) {
                float acc[64];
                run_kloop_and_handoff<128, STAGES, STAGE_DESC_STRIDE>(
                    acc, g_base, num_k, desc_A0, desc_B0, full_mbar, empty_mbar, &mma_turn_mbar[other_cwg], local_tid);
                run_transposed_epilogue<128, EPI_STRIDE>(
                    acc, sEpi, p, u, dp, du, strideI, bi, bm, hi, local_tid, cwg);
            } else if (valid_m > 32) {
                float acc[32];
                run_kloop_and_handoff<64, STAGES, STAGE_DESC_STRIDE>(
                    acc, g_base, num_k, desc_A0, desc_B0, full_mbar, empty_mbar, &mma_turn_mbar[other_cwg], local_tid);
                run_transposed_epilogue<64, EPI_STRIDE>(
                    acc, sEpi, p, u, dp, du, strideI, bi, bm, hi, local_tid, cwg);
            } else {
                float acc[16];
                run_kloop_and_handoff<32, STAGES, STAGE_DESC_STRIDE>(
                    acc, g_base, num_k, desc_A0, desc_B0, full_mbar, empty_mbar, &mma_turn_mbar[other_cwg], local_tid);
                run_transposed_epilogue<32, EPI_STRIDE>(
                    acc, sEpi, p, u, dp, du, strideI, bi, bm, hi, local_tid, cwg);
            }

            iter += 2;
        }
    }
#else
    (void)tmap_wd; (void)tmap_dy; (void)p; (void)u; (void)cu_seqlens;
    (void)dp; (void)du; (void)m; (void)h; (void)i_dim; (void)e;
#endif
}

// ============================================================================
// Host TMA TensorMap Builder & Descriptor Cache (public shapes/ptrs only)
// ============================================================================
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
    int sms;
    int major;
    int minor;
    int max_optin_smem;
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

bool make_tmap_wd_64(CUtensorMap& tmap, const __nv_bfloat16* wd, int e, int i_dim, int h) {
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
    cuuint32_t bdim[3] = {64U, 64U, 1U};
    cuuint32_t estride[3] = {1U, 1U, 1U};
    CUresult res = fn(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
        const_cast<__nv_bfloat16*>(wd),
        gdim, gstride, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS;
}

bool make_tmap_dy_128(CUtensorMap& tmap, const __nv_bfloat16* dy, int m, int h) {
    auto fn = get_tma_encode_fn();
    if (!fn) return false;
    cuuint64_t gdim[2] = {static_cast<cuuint64_t>(h), static_cast<cuuint64_t>(m)};
    cuuint64_t gstride[1] = {static_cast<cuuint64_t>(h) * sizeof(__nv_bfloat16)};
    cuuint32_t bdim[2] = {64U, 128U};
    cuuint32_t estride[2] = {1U, 1U};
    CUresult res = fn(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<__nv_bfloat16*>(dy),
        gdim, gstride, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return res == CUDA_SUCCESS;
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
        (h & 63) == 0 && (i & 63) == 0 && e <= MAX_SMEM_E && aligned_ptrs) {

        constexpr int BM_I = 64, BN_M = 256, BK = 64, STAGES = 4;
        constexpr size_t ring_bytes = STAGES * (BM_I * BK + BN_M * BK) * sizeof(__nv_bfloat16);
        constexpr size_t epi_bytes = 2 * 32 * 68 * sizeof(float) + 16;
        constexpr size_t mbar_bytes = (2 * STAGES + 2) * sizeof(uint64_t);
        size_t smem_bytes = ring_bytes + epi_bytes + mbar_bytes + 2 * (size_t)(e + 1) * sizeof(int);
        smem_bytes = (smem_bytes + 127) & ~size_t(127);

        if ((int)smem_bytes <= dev_info.max_optin_smem) {
            struct TmaCache {
                const __nv_bfloat16* dy = nullptr;
                const __nv_bfloat16* wd = nullptr;
                int m = 0, h = 0, i_dim = 0, e = 0;
                CUtensorMap tmap_wd{};
                CUtensorMap tmap_dy{};
                bool valid = false;
            };
            static TmaCache cache;
            bool ok = true;
            if (!cache.valid || cache.dy != dy || cache.wd != wd ||
                cache.m != m || cache.h != h || cache.i_dim != i || cache.e != e) {
                ok = make_tmap_wd_64(cache.tmap_wd, wd, e, i, h) &&
                     make_tmap_dy_128(cache.tmap_dy, dy, m, h);
                if (ok) {
                    cache.dy = dy; cache.wd = wd;
                    cache.m = m; cache.h = h; cache.i_dim = i; cache.e = e;
                    cache.valid = true;
                }
            }

            if (ok) {
                auto kernel = grouped_gemm_swiglu_hopper_transposed_pingpong<8>;
                static size_t max_smem_set = 0;
                if (smem_bytes > max_smem_set) {
                    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes) == cudaSuccess) {
                        max_smem_set = smem_bytes;
                    } else {
                        ok = false;
                    }
                }
                if (ok) {
                    int max_m_tiles = (m + BN_M - 1) / BN_M + e;
                    int max_tiles = max_m_tiles * (i / BM_I);
                    int max_ctas = (max_tiles + 1) >> 1;
                    int grid_x = dev_info.sms;
                    if (grid_x > max_ctas) grid_x = max_ctas;
                    if (grid_x < 1) grid_x = 1;

                    kernel<<<grid_x, 384, smem_bytes>>>(
                        cache.tmap_wd, cache.tmap_dy, p, u, cu_seqlens, dp, du, m, h, i, e);
                    return;
                }
            }
        }
    }

    dim3 block(16, 16);
    dim3 grid((i + 15) / 16, (m + 15) / 16);
    grouped_gemm_swiglu_general<<<grid, block>>>(
        dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
}
