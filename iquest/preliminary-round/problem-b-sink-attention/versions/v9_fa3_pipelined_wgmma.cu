#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

static constexpr float LOG2E = 1.44269504088896340736f;

struct FastDivmod {
    uint32_t d;
    uint32_t mul;
    uint32_t shr;
};

static inline FastDivmod make_fast_divmod(int d_in) {
    uint32_t d = (uint32_t)d_in;
    FastDivmod fm;
    fm.d = d;
    if (d == 1) {
        fm.mul = 0; fm.shr = 0; return fm;
    }
    uint32_t s = 0;
    while ((1u << s) < d) ++s;
    if ((d & (d - 1)) == 0) {
        fm.mul = 0; fm.shr = s; return fm;
    }
    uint32_t sh = s - 1;
    uint64_t m = ((1ULL << (32 + sh)) + d - 1) / d;
    fm.mul = (uint32_t)m;
    fm.shr = sh;
    return fm;
}

template <int FIXED_GROUP>
__device__ __forceinline__ void divmod_group(int u, FastDivmod fm, int& q, int& r) {
    if constexpr (FIXED_GROUP > 0) {
        q = u / FIXED_GROUP;
        r = u - q * FIXED_GROUP;
    } else {
        if (fm.d == 1) {
            q = u; r = 0;
        } else if (fm.mul == 0) {
            q = u >> fm.shr; r = u & (fm.d - 1);
        } else {
            q = __umulhi((uint32_t)u, fm.mul) >> fm.shr;
            r = u - q * (int)fm.d;
        }
    }
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16_addr(uint32_t addr, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_zfill_addr(uint32_t addr, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_full_addr(uint32_t addr, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_ca_16_full_addr(uint32_t addr, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// ============================================================================
// Hopper sm_90a Wide WGMMA Helpers (128B Swizzle Strip Layout)
// ============================================================================
// Tile [ROWS, D] stored as (D/64) vertical strips of [ROWS, 64] BF16.
// Within each strip: row r, 16B chunk c8 in 0..7 -> byte offset:
//   (strip * ROWS + row) * 128 + ((c8 ^ (row & 7)) * 16)
// For K-major (Q, K, Sink): LBO = 16B (1), SBO = 1024B (64), layout_type = 1 (128B swizzle).
// For MN-major (V): LBO = ROWS * 128B (stride between 64-col strips!), SBO = 1024B (64).

template <int ROWS>
__device__ __forceinline__ uint32_t strip_swz_bytes(int row, int col_chunk) {
    int strip = col_chunk >> 3;
    int c8    = col_chunk & 7;
    int swz_c = c8 ^ (row & 7);
    return (uint32_t)(((strip * ROWS + row) << 7) + (swz_c << 4));
}

__device__ __forceinline__ uint64_t make_wgmma_desc_k(uint32_t smem_addr) {
    uint64_t desc = (uint64_t)((smem_addr >> 4) & 0x3FFF);
    desc |= (uint64_t(1) << 16);
    desc |= (uint64_t(64) << 32);
    desc |= (uint64_t(1) << 62);
    return desc;
}

template <int BN>
__device__ __forceinline__ uint64_t make_wgmma_desc_v_mn(uint32_t smem_addr) {
    // LBO = BN * 128 bytes -> (BN * 128) >> 4 = BN * 8
    // SBO = 1024 bytes -> 64
    uint64_t desc = (uint64_t)((smem_addr >> 4) & 0x3FFF);
    desc |= (uint64_t((BN * 8) & 0x3FFF) << 16);
    desc |= (uint64_t(64) << 32);
    desc |= (uint64_t(1) << 62);
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// SS m64n8k16 (Q @ K_sink^T)
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n8k16(
    float d[4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %6, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

// SS m64n64k16 (Q @ K^T for BN=64)
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n64k16(
    float d[8][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

// SS m64n128k16 (FULL-WIDTH Q @ K^T for BN=128!)
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n128k16(
    float d[16][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]),  "+f"(d[0][1]),  "+f"(d[0][2]),  "+f"(d[0][3]),
          "+f"(d[1][0]),  "+f"(d[1][1]),  "+f"(d[1][2]),  "+f"(d[1][3]),
          "+f"(d[2][0]),  "+f"(d[2][1]),  "+f"(d[2][2]),  "+f"(d[2][3]),
          "+f"(d[3][0]),  "+f"(d[3][1]),  "+f"(d[3][2]),  "+f"(d[3][3]),
          "+f"(d[4][0]),  "+f"(d[4][1]),  "+f"(d[4][2]),  "+f"(d[4][3]),
          "+f"(d[5][0]),  "+f"(d[5][1]),  "+f"(d[5][2]),  "+f"(d[5][3]),
          "+f"(d[6][0]),  "+f"(d[6][1]),  "+f"(d[6][2]),  "+f"(d[6][3]),
          "+f"(d[7][0]),  "+f"(d[7][1]),  "+f"(d[7][2]),  "+f"(d[7][3]),
          "+f"(d[8][0]),  "+f"(d[8][1]),  "+f"(d[8][2]),  "+f"(d[8][3]),
          "+f"(d[9][0]),  "+f"(d[9][1]),  "+f"(d[9][2]),  "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
          "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
          "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]),
          "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

// RS m64n64k16 trans_b=1 (P @ V for D=64)
__device__ __forceinline__ void wgmma_rs_m64n64k16_tnspB(
    float d[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(1)
    );
}

// RS m64n128k16 trans_b=1 (FULL-WIDTH P @ V for D=128 and 2x for D=256!)
__device__ __forceinline__ void wgmma_rs_m64n128k16_tnspB(
    float d[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, p, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0][0]),  "+f"(d[0][1]),  "+f"(d[0][2]),  "+f"(d[0][3]),
          "+f"(d[1][0]),  "+f"(d[1][1]),  "+f"(d[1][2]),  "+f"(d[1][3]),
          "+f"(d[2][0]),  "+f"(d[2][1]),  "+f"(d[2][2]),  "+f"(d[2][3]),
          "+f"(d[3][0]),  "+f"(d[3][1]),  "+f"(d[3][2]),  "+f"(d[3][3]),
          "+f"(d[4][0]),  "+f"(d[4][1]),  "+f"(d[4][2]),  "+f"(d[4][3]),
          "+f"(d[5][0]),  "+f"(d[5][1]),  "+f"(d[5][2]),  "+f"(d[5][3]),
          "+f"(d[6][0]),  "+f"(d[6][1]),  "+f"(d[6][2]),  "+f"(d[6][3]),
          "+f"(d[7][0]),  "+f"(d[7][1]),  "+f"(d[7][2]),  "+f"(d[7][3]),
          "+f"(d[8][0]),  "+f"(d[8][1]),  "+f"(d[8][2]),  "+f"(d[8][3]),
          "+f"(d[9][0]),  "+f"(d[9][1]),  "+f"(d[9][2]),  "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
          "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
          "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]),
          "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(1)
    );
}

// ============================================================================
// Strip-Swizzled cp.async Loaders
// ============================================================================

template <int D, int ROWS, int NUM_THREADS, bool USE_CG, bool CHECK_BOUNDS>
__device__ __forceinline__ void load_tile_strip_cp_async(
    uint32_t smem_base_addr,
    const __nv_bfloat16* __restrict__ gmem_base,
    int row_stride_bf16,
    int start_row,
    int max_rows,
    int tid)
{
    constexpr int D_CHUNKS = D / 8;
    constexpr int TOTAL_CHUNKS = ROWS * D_CHUNKS;
    if constexpr (!CHECK_BOUNDS) {
        const __nv_bfloat16* base = gmem_base + (size_t)start_row * row_stride_bf16;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            const void* src = static_cast<const void*>(base + (size_t)r * row_stride_bf16 + c * 8);
            uint32_t dst = smem_base_addr + strip_swz_bytes<ROWS>(r, c);
            if constexpr (USE_CG) cp_async_cg_16_full_addr(dst, src);
            else cp_async_ca_16_full_addr(dst, src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int gr = start_row + r;
            int valid = (gr < max_rows);
            const void* src = valid
                ? static_cast<const void*>(gmem_base + (size_t)gr * row_stride_bf16 + c * 8)
                : static_cast<const void*>(gmem_base);
            uint32_t dst = smem_base_addr + strip_swz_bytes<ROWS>(r, c);
            if constexpr (USE_CG) cp_async_cg_16_zfill_addr(dst, src, valid ? 16 : 0);
            else cp_async_ca_16_addr(dst, src, valid ? 16 : 0);
        }
    }
}

template <int D, int BM, int NUM_THREADS, int FIXED_GROUP>
__device__ __forceinline__ void load_q_gqa_strip_cp_async(
    uint32_t smem_base_addr,
    const __nv_bfloat16* __restrict__ q_seq_g_base,
    int q_token_stride_bf16,
    int u_start,
    int max_u,
    FastDivmod fm_group,
    int tid)
{
    constexpr int D_CHUNKS = D / 8;
    constexpr int TOTAL_CHUNKS = BM * D_CHUNKS;
    if (u_start + BM <= max_u) {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int q_local, hr;
            divmod_group<FIXED_GROUP>(u_start + r, fm_group, q_local, hr);
            const void* src = static_cast<const void*>(
                q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8);
            cp_async_ca_16_full_addr(smem_base_addr + strip_swz_bytes<BM>(r, c), src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int u = u_start + r;
            int valid = (u < max_u);
            int q_local = 0, hr = 0;
            if (valid) divmod_group<FIXED_GROUP>(u, fm_group, q_local, hr);
            const void* src = valid
                ? static_cast<const void*>(q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8)
                : static_cast<const void*>(q_seq_g_base);
            cp_async_ca_16_addr(smem_base_addr + strip_swz_bytes<BM>(r, c), src, valid ? 16 : 0);
        }
    }
}

// ============================================================================
// WGMMA Issue Helpers: Q @ K^T (SS) and P @ V (RS)
// ============================================================================

template <int D, int BM, int BN>
__device__ __forceinline__ void issue_qk_wgmma(
    float s_acc[BN / 8][4], uint32_t sQ_wg_addr, uint32_t sK_addr)
{
    constexpr int D_STRIPS = D / 64;
    constexpr uint32_t Q_STRIP_BYTES = (uint32_t)(BM * 128);
    constexpr uint32_t K_STRIP_BYTES = (uint32_t)(BN * 128);

    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES;
        uint32_t k_s = sK_addr    + (uint32_t)ds * K_STRIP_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t desc_a = make_wgmma_desc_k(q_s + (uint32_t)(ks * 32));
            uint64_t desc_b = make_wgmma_desc_k(k_s + (uint32_t)(ks * 32));
            if constexpr (BN == 64) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n64k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n64k16<1>(s_acc, desc_a, desc_b);
            } else { // BN == 128: single full-width m64n128k16!
                if (ds == 0 && ks == 0) wgmma_ss_m64n128k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n128k16<1>(s_acc, desc_a, desc_b);
            }
        }
    }
}

template <int D, int BN>
__device__ __forceinline__ void issue_pv_wgmma(
    float o_acc[D / 8][4], const uint32_t p_reg[BN / 16][4], uint32_t sV_addr)
{
    constexpr int N_PAIRS = BN / 16;
    constexpr uint32_t V_STRIP_BYTES = (uint32_t)(BN * 128);

    #pragma unroll
    for (int nt_pair = 0; nt_pair < N_PAIRS; ++nt_pair) {
        uint32_t pa0 = p_reg[nt_pair][0];
        uint32_t pa1 = p_reg[nt_pair][1];
        uint32_t pa2 = p_reg[nt_pair][2];
        uint32_t pa3 = p_reg[nt_pair][3];
        uint32_t k_off = (uint32_t)(nt_pair * 16 * 128);
        if constexpr (D == 64) {
            uint64_t desc_v = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
            wgmma_rs_m64n64k16_tnspB(o_acc, pa0, pa1, pa2, pa3, desc_v);
        } else if constexpr (D == 128) {
            // Full-width m64n128k16 spanning 2 strips (LBO = BN * 128)!
            uint64_t desc_v = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
            wgmma_rs_m64n128k16_tnspB(o_acc, pa0, pa1, pa2, pa3, desc_v);
        } else { // D == 256: two full-width m64n128k16 tiles (d=0..127 and d=128..255)!
            uint64_t desc_v0 = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
            uint64_t desc_v1 = make_wgmma_desc_v_mn<BN>(sV_addr + 2u * V_STRIP_BYTES + k_off);
            wgmma_rs_m64n128k16_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[0]),  pa0, pa1, pa2, pa3, desc_v0);
            wgmma_rs_m64n128k16_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[16]), pa0, pa1, pa2, pa3, desc_v1);
        }
    }
}

// ============================================================================
// FA3 2-Stage Software-Pipelined WGMMA Kernel (4-buffer K/V + Softmax-PV Overlap!)
// ============================================================================

template <int D, int BM, int BN, bool OVERLAP_INIT, int FIXED_GROUP, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM / 64) * 128, MIN_BLOCKS)
sink_flash_attn_fa3_v9_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, FastDivmod fm_group,
    int num_tiles_max, int swz_tiles)
{
    constexpr int NUM_THREADS = (BM / 64) * 128;
    constexpr int D_STRIPS = D / 64;
    constexpr int D_TILES  = D / 8;
    constexpr int N_TILES  = BN / 8;
    constexpr int N_PAIRS  = BN / 16;
    constexpr uint32_t Q_BYTES          = (uint32_t)(BM * D * 2);
    constexpr uint32_t SINK_BYTES       = (uint32_t)(8 * D * 2);
    constexpr uint32_t KV_TILE_BYTES    = (uint32_t)(BN * D * 2);
    constexpr uint32_t Q_STRIP_BYTES    = (uint32_t)(BM * 128);
    constexpr uint32_t SINK_STRIP_BYTES = 8u * 128u;

    int seq_id, g, tile_id;
    if (swz_tiles > 0) {
        seq_id = 0;
        g = blockIdx.y;
        int tile_grp_rev = (gridDim.z - 1) - blockIdx.z;
        tile_id = tile_grp_rev * swz_tiles + (swz_tiles - 1 - blockIdx.x);
        if (tile_id >= num_tiles_max) return;
    } else {
        seq_id  = blockIdx.x;
        g       = blockIdx.y;
        tile_id = num_tiles_max - 1 - blockIdx.z;
    }

    const int group  = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d;
    const int h_base = g * group;

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;

    const int max_u = lq * group;
    const int u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id];
    const int ke = cu_seqlens_k[seq_id + 1];
    const int lk = ke - ks;

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;
    const int warp_in_wg = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int u_valid = min(BM, max_u - u_start);
    const int u_last = u_start + u_valid - 1;

    int q_first, dummy_r, q_last;
    divmod_group<FIXED_GROUP>(u_start, fm_group, q_first, dummy_r);
    divmod_group<FIXED_GROUP>(u_last, fm_group, q_last, dummy_r);

    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);

    const int min_vis_count = min(lk, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    extern __shared__ uint4 smem[];
    const uint32_t smem_base  = smem_u32(smem);
    const uint32_t sQ_addr    = smem_base;
    const uint32_t sSink_addr = sQ_addr + Q_BYTES;
    const uint32_t sK0_addr   = OVERLAP_INIT ? (sSink_addr + SINK_BYTES) : sSink_addr;
    const uint32_t sV0_addr   = sK0_addr + 2u * KV_TILE_BYTES; // 4-buffer: sK0, sK1, sV0, sV1
    const uint32_t sQ_wg_addr = sQ_addr + (uint32_t)(wg_id * 64 * 128);

    const int q_stride = hq * D;
    const int kv_stride = hkv * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* k_seq_ptr = k + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* v_seq_ptr = v + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    // 1. Load Q + 8 sink keys (and K[0], V[0] immediately if OVERLAP_INIT!)
    load_q_gqa_strip_cp_async<D, BM, NUM_THREADS, FIXED_GROUP>(sQ_addr, q_seq_ptr, q_stride, u_start, max_u, fm_group, tid);
    load_tile_strip_cp_async<D, 8, NUM_THREADS, false, false>(sSink_addr, sk_ptr, D, 0, 8, tid);
    cp_async_commit();

    if constexpr (OVERLAP_INIT) {
        if (n_kv_tiles > 0) {
            if (BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sK0_addr, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sV0_addr, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sK0_addr, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sV0_addr, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            }
            cp_async_wait<2>();
        } else {
            cp_async_wait<0>();
        }
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    // 2. Compute 8 sink logits via WGMMA m64n8k16
    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s  = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES;
        uint32_t sk_s = sSink_addr + (uint32_t)ds * SINK_STRIP_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t desc_a = make_wgmma_desc_k(q_s  + (uint32_t)(ks * 32));
            uint64_t desc_b = make_wgmma_desc_k(sk_s + (uint32_t)(ks * 32));
            if (ds == 0 && ks == 0) wgmma_ss_m64n8k16<0>(sink_s, desc_a, desc_b);
            else                    wgmma_ss_m64n8k16<1>(sink_s, desc_a, desc_b);
        }
    }
    wgmma_commit();
    wgmma_wait<0>();

    float m0 = fmaxf(sink_s[0], sink_s[1]);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));

    float m1 = fmaxf(sink_s[2], sink_s[3]);
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float m0_s = m0 * scale_log2;
    float m1_s = m1 * scale_log2;

    float l0 = fast_exp2(fmaf(sink_s[0], scale_log2, -m0_s)) + fast_exp2(fmaf(sink_s[1], scale_log2, -m0_s));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);

    float l1 = fast_exp2(fmaf(sink_s[2], scale_log2, -m1_s)) + fast_exp2(fmaf(sink_s[3], scale_log2, -m1_s));
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    const int m_row_in_cta = wg_id * 64 + warp_in_wg * 16;
    const int u0 = u_start + m_row_in_cta + group_id;
    const int u1 = u0 + 8;

    if (n_kv_tiles > 0) {
        if constexpr (!OVERLAP_INIT) {
            __syncthreads();
            if (BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sK0_addr, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sV0_addr, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sK0_addr, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sV0_addr, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            }
        }

        int q0_loc, q1_loc, hr0_d, hr1_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0_d);
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

        // ---- PROLOGUE: Tile t = 0 (Q @ K[0]^T + softmax -> p_reg) ----
        cp_async_wait<1>();
        __syncthreads();

        if (n_kv_tiles > 1) {
            if (2 * BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sK0_addr + KV_TILE_BYTES, k_seq_ptr, kv_stride, BN, lk, tid);
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sK0_addr + KV_TILE_BYTES, k_seq_ptr, kv_stride, BN, lk, tid);
            }
            cp_async_commit();
        }

        float s_acc[N_TILES][4];
        wgmma_fence();
        issue_qk_wgmma<D, BM, BN>(s_acc, sQ_wg_addr, sK0_addr);
        wgmma_commit();
        wgmma_wait<0>();

        if (0 >= n_full_tiles) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int col0 = nt * 8 + tid_in_grp * 2;
                int col1 = col0 + 1;
                if (col0 > lim0) s_acc[nt][0] = -INFINITY;
                if (col1 > lim0) s_acc[nt][1] = -INFINITY;
                if (col0 > lim1) s_acc[nt][2] = -INFINITY;
                if (col1 > lim1) s_acc[nt][3] = -INFINITY;
            }
        }

        float m0_new = m0, m1_new = m1;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            m0_new = fmaxf(m0_new, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m1_new = fmaxf(m1_new, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 2));

        float alpha0 = (m0_new > m0) ? fast_exp2((m0 - m0_new) * scale_log2) : 1.0f;
        float alpha1 = (m1_new > m1) ? fast_exp2((m1 - m1_new) * scale_log2) : 1.0f;
        m0 = m0_new;
        m1 = m1_new;
        float m0_sc = m0 * scale_log2;
        float m1_sc = m1 * scale_log2;

        uint32_t p_reg[N_PAIRS][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
            float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_sc));
            float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_sc));
            float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_sc));
            float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_sc));
            float q00 = fast_exp2(fmaf(s_acc[nt + 1][0], scale_log2, -m0_sc));
            float q01 = fast_exp2(fmaf(s_acc[nt + 1][1], scale_log2, -m0_sc));
            float q10 = fast_exp2(fmaf(s_acc[nt + 1][2], scale_log2, -m1_sc));
            float q11 = fast_exp2(fmaf(s_acc[nt + 1][3], scale_log2, -m1_sc));
            l0_tile += (p00 + p01) + (q00 + q01);
            l1_tile += (p10 + p11) + (q10 + q11);
            p_reg[nt / 2][0] = pack_bf16x2(p00, p01);
            p_reg[nt / 2][1] = pack_bf16x2(p10, p11);
            p_reg[nt / 2][2] = pack_bf16x2(q00, q01);
            p_reg[nt / 2][3] = pack_bf16x2(q10, q11);
        }
        l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 2);
        l0 = l0 * alpha0 + l0_tile;
        l1 = l1 * alpha1 + l1_tile;

        // Wait for V[0] (K[1] is behind it if n_kv_tiles > 1)
        if (n_kv_tiles > 1) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (n_kv_tiles > 1) {
            if (2 * BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sV0_addr + KV_TILE_BYTES, v_seq_ptr, kv_stride, BN, lk, tid);
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sV0_addr + KV_TILE_BYTES, v_seq_ptr, kv_stride, BN, lk, tid);
            }
            cp_async_commit();
        }

        // ---- STEADY-STATE FA3 PIPELINE: overlap Q@K[t+1]^T + P[t]@V[t] + Softmax(t+1)! ----
        for (int t = 0; t + 1 < n_kv_tiles; ++t) {
            const int nxt = t + 1;
            uint32_t sK_cur = sK0_addr + ((t & 1) ? KV_TILE_BYTES : 0u);
            uint32_t sK_nxt = sK0_addr + ((nxt & 1) ? KV_TILE_BYTES : 0u);
            uint32_t sV_cur = sV0_addr + ((t & 1) ? KV_TILE_BYTES : 0u);

            // Wait for K[t+1] (V[t+1] is behind it -> wait<1>)
            cp_async_wait<1>();
            __syncthreads();

            // Prefetch K[t+2] into sK_cur (sK_cur was consumed before prev syncthreads!)
            if (t + 2 < n_kv_tiles) {
                int k2_row = (t + 2) * BN;
                if (k2_row + BN <= lk) {
                    load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sK_cur, k_seq_ptr, kv_stride, k2_row, lk, tid);
                } else {
                    load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sK_cur, k_seq_ptr, kv_stride, k2_row, lk, tid);
                }
                cp_async_commit();
            }

            // Issue Q@K[t+1]^T (Group 1) AND P[t]@V[t] (Group 2) BACK-TO-BACK!
            wgmma_fence();
            issue_qk_wgmma<D, BM, BN>(s_acc, sQ_wg_addr, sK_nxt);
            wgmma_commit(); // Group 1: S[t+1]

            issue_pv_wgmma<D, BN>(o_acc, p_reg, sV_cur);
            wgmma_commit(); // Group 2: O += P[t] @ V[t]

            // Wait ONLY for Group 1 (S[t+1]) while Group 2 (P[t]@V[t]) executes in Tensor Core!!
            wgmma_wait<1>();

            // OVERLAPPED SOFTMAX(t+1): runs 100% in parallel with P[t]@V[t]!!
            if (nxt >= n_full_tiles) {
                const int k_base = nxt * BN;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    int col1 = col0 + 1;
                    if (col0 > lim0) s_acc[nt][0] = -INFINITY;
                    if (col1 > lim0) s_acc[nt][1] = -INFINITY;
                    if (col0 > lim1) s_acc[nt][2] = -INFINITY;
                    if (col1 > lim1) s_acc[nt][3] = -INFINITY;
                }
            }

            float m0_n = m0, m1_n = m1;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1));
            m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
            m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1));
            m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));

            bool ch0 = (m0_n > m0);
            bool ch1 = (m1_n > m1);
            float a0 = ch0 ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
            float a1 = ch1 ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
            m0 = m0_n;
            m1 = m1_n;
            float m0_scaled = m0 * scale_log2;
            float m1_scaled = m1 * scale_log2;

            float l0_t = 0.0f, l1_t = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_scaled));
                float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_scaled));
                float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_scaled));
                float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_scaled));
                s_acc[nt][0] = p00;
                s_acc[nt][1] = p01;
                s_acc[nt][2] = p10;
                s_acc[nt][3] = p11;
                l0_t += p00 + p01;
                l1_t += p10 + p11;
            }
            l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1);
            l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
            l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1);
            l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
            l0 = l0 * a0 + l0_t;
            l1 = l1 * a1 + l1_t;

            // Now wait for Group 2 (P[t]@V[t]) to complete before updating o_acc & p_reg!
            wgmma_wait<0>();

            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= a0;
                    o_acc[dt][1] *= a0;
                    o_acc[dt][2] *= a1;
                    o_acc[dt][3] *= a1;
                }
            }

            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                p_reg[nt / 2][0] = pack_bf16x2(s_acc[nt][0],     s_acc[nt][1]);
                p_reg[nt / 2][1] = pack_bf16x2(s_acc[nt][2],     s_acc[nt][3]);
                p_reg[nt / 2][2] = pack_bf16x2(s_acc[nt + 1][0], s_acc[nt + 1][1]);
                p_reg[nt / 2][3] = pack_bf16x2(s_acc[nt + 1][2], s_acc[nt + 1][3]);
            }

            // Wait for V[t+1] (K[t+2] is behind it if t+2 < n_kv_tiles)
            if (t + 2 < n_kv_tiles) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();

            // Prefetch V[t+2] into sV_cur (sV_cur finished P[t]@V[t] before wgmma_wait<0>() & syncthreads!)
            if (t + 2 < n_kv_tiles) {
                int v2_row = (t + 2) * BN;
                if (v2_row + BN <= lk) {
                    load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sV_cur, v_seq_ptr, kv_stride, v2_row, lk, tid);
                } else {
                    load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sV_cur, v_seq_ptr, kv_stride, v2_row, lk, tid);
                }
                cp_async_commit();
            }
        }

        // ---- EPILOGUE: Final P[last] @ V[last] ----
        uint32_t sV_last = sV0_addr + (((n_kv_tiles - 1) & 1) ? KV_TILE_BYTES : 0u);
        wgmma_fence();
        issue_pv_wgmma<D, BN>(o_acc, p_reg, sV_last);
        wgmma_commit();
        wgmma_wait<0>();
    }

    // Write normalized BF16 output & FP32 LSE
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_base) * D;

    if (u0 < max_u) {
        int q0_loc, hr0;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0);
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(
            out_seq_base + (size_t)q0_loc * q_stride + (size_t)hr0 * D);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            dst0[dt * 4 + tid_in_grp] = pack_bf16x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (tid_in_grp == 0) {
            lse[(size_t)(h_base + hr0) * total_q + (qs + q0_loc)] = m0 * scale + logf(l0);
        }
    }
    if (u1 < max_u) {
        int q1_loc, hr1;
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1);
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(
            out_seq_base + (size_t)q1_loc * q_stride + (size_t)hr1 * D);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            dst1[dt * 4 + tid_in_grp] = pack_bf16x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (tid_in_grp == 0) {
            lse[(size_t)(h_base + hr1) * total_q + (qs + q1_loc)] = m1 * scale + logf(l1);
        }
    }
}

template <int D, int BM, int BN, bool OVERLAP_INIT, int FIXED_GROUP, int MIN_BLOCKS>
static void launch_v9_impl(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int max_u_max = max_seqlen_q * group;
    int num_tiles_max = (max_u_max + BM - 1) / BM;
    if (num_tiles_max == 0 || batch == 0 || total_q == 0) return;

    size_t q_bytes    = (size_t)BM * D * 2;
    size_t sink_bytes = (size_t)8 * D * 2;
    size_t kv_bytes   = (size_t)4 * BN * D * 2; // 4-buffer K0, K1, V0, V1
    size_t smem_bytes = OVERLAP_INIT
        ? (q_bytes + sink_bytes + kv_bytes)
        : (q_bytes + (kv_bytes > sink_bytes ? kv_bytes : sink_bytes));

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            sink_flash_attn_fa3_v9_kernel<D, BM, BN, OVERLAP_INIT, FIXED_GROUP, MIN_BLOCKS>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        attr_set = true;
    }

    FastDivmod fm_group = make_fast_divmod(group);
    dim3 grid;
    int swz_tiles = 0;
    if (batch == 1 && num_tiles_max >= 16) {
        swz_tiles = 8;
        int num_grps = (num_tiles_max + swz_tiles - 1) / swz_tiles;
        grid = dim3(swz_tiles, hkv, num_grps);
    } else {
        grid = dim3(batch, hkv, num_tiles_max);
    }
    dim3 block((BM / 64) * 128);
    sink_flash_attn_fa3_v9_kernel<D, BM, BN, OVERLAP_INIT, FIXED_GROUP, MIN_BLOCKS><<<grid, block, smem_bytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
        out, lse, total_q, hq, hkv, fm_group, num_tiles_max, swz_tiles);
}

template <int D, int BM, int BN, bool OVERLAP_INIT, int MIN_BLOCKS>
static void launch_v9(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    if (hq / hkv == 6) {
        launch_v9_impl<D, BM, BN, OVERLAP_INIT, 6, MIN_BLOCKS>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else {
        launch_v9_impl<D, BM, BN, OVERLAP_INIT, 0, MIN_BLOCKS>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}

} // namespace

extern "C" void solution(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q,
    const int* cu_seqlens_k,
    __nv_bfloat16* out,
    float* lse,
    int batch, int total_q, int total_k,
    int hq, int hkv, int d,
    int max_seqlen_q, int max_seqlen_k)
{
    (void)total_k; (void)max_seqlen_k;
    if (batch <= 0 || total_q <= 0 || max_seqlen_q <= 0) return;

    if (d == 64) {
        // 1 warpgroup (BM=64), BN=64 (m64n64k16!), 4-buf + OVERLAP_INIT: 41 KB SMEM -> 4 blocks/SM!
        launch_v9<64, 64, 64, true, 4>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 128) {
        // 2 warpgroups (BM=128), BN=128 (full-width m64n128k16 for QK & PV!), 4-buf: 160 KB SMEM!
        launch_v9<128, 128, 128, false, 1>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 256) {
        // 2 warpgroups (BM=128), BN=64 (m64n64k16 QK, 2x m64n128k16 PV!), 4-buf: 192 KB SMEM!
        launch_v9<256, 128, 64, false, 1>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
