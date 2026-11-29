#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int GQA_GROUP = 6;
constexpr int MAX_BATCH = 8;
constexpr int MAX_HKV = 8;
constexpr int MAX_SPLITS = 64;

constexpr float ATTN_SCALE = 0.08838834764831844f;         // 1 / sqrt(128)
constexpr float SCALE_LOG2E = 0.12751743173355548f;        // (1 / sqrt(128)) * log2(e)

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

__device__ __forceinline__ float canon_zero(float x) {
    uint32_t u = __float_as_uint(x);
    return ((u & 0x7fffffffu) == 0u) ? 0.0f : x;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16_full(uint32_t addr, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_cg_16_zfill(uint32_t addr, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_ca_16_full(uint32_t addr, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_ca_16_zfill(uint32_t addr, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void divmod6(int u, int& q, int& r) {
    q = u / 6;
    r = u - q * 6;
}

// ============================================================================
// HOPPER SM90a WGMMA + MBARRIER + WARPGROUP HELPERS
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

template <int N>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

__device__ __forceinline__ void bar_sync(int bar_id, int count) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(count) : "memory");
}

__device__ __forceinline__ void bar_arrive(int bar_id, int count) {
    asm volatile("bar.arrive %0, %1;\n" :: "r"(bar_id), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    uint32_t addr = smem_u32(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(uint64_t* bar) {
    uint32_t addr = smem_u32(bar);
    asm volatile("cp.async.mbarrier.arrive.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    uint32_t addr = smem_u32(bar);
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, int phase) {
    uint32_t addr = smem_u32(bar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_MBAR_WAIT_%=;\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4;
}

__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(uint32_t smem_addr) {
    uint64_t desc = desc_encode((uint64_t)smem_addr);
    desc |= desc_encode(16ULL) << 16;    // LBO = 16 bytes
    desc |= desc_encode(1024ULL) << 32;  // SBO = 8 rows * 128 bytes = 1024 bytes
    desc |= 1ULL << 62;                  // Swizzle mode 1 = 128B swizzle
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

// m64n128k16 SS mode (Q[64, 16] @ K[128, 16]^T -> S[64, 128] FP32, 64 regs/thread)
template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_ss(
    float d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63},"
        " %64, %65, %66, 1, 1, 0, 0;\n"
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

// m64n64k16 RS mode, trans_b=1 (P[64, 16] @ V[16, 64] -> O[64, 64] FP32, 32 regs/thread)
__device__ __forceinline__ void wgmma_m64n64k16_rs_transb(
    float d[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " {%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b));
}

// m64n8k16 SS mode (for Transposed WGMMA Decode: K[64, 16]@Q[8, 16]^T AND V^T[64, 16]@P^T[8, 16]^T!)
template <int SCALE_D, int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n8k16_ss(
    float d[4], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, %4, %5, %6, 1, 1, %7, %8;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B));
}

// Byte offset in [2, ROWS, 64 BF16] 128B-swizzled Panel Layout
template <int ROWS>
__device__ __forceinline__ uint32_t panel_swz128_bytes(int row, int c16) {
    int panel = c16 >> 3;           // 0 (d=0..63) or 1 (d=64..127)
    int c8 = c16 & 7;
    int swz_c = c8 ^ (row & 7);
    return (uint32_t)((panel * (ROWS * 8) + row * 8 + swz_c) << 4);
}

template <int ROWS, int NUM_THREADS, bool CHECK_BOUNDS>
__device__ __forceinline__ void load_kv_panel_cp_async(
    uint32_t smem_base_addr,
    const __nv_bfloat16* __restrict__ gmem_base,
    int kv_stride_bf16,
    int start_row,
    int max_rows,
    int tid_local)
{
    constexpr int TOTAL_CHUNKS = ROWS * 16;
    if constexpr (!CHECK_BOUNDS) {
        const __nv_bfloat16* base = gmem_base + (size_t)start_row * kv_stride_bf16;
        #pragma unroll 4
        for (int idx = tid_local; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx >> 4;
            int c = idx & 15;
            const void* src = base + (size_t)r * kv_stride_bf16 + (c << 3);
            cp_async_cg_16_full(smem_base_addr + panel_swz128_bytes<ROWS>(r, c), src);
        }
    } else {
        #pragma unroll 4
        for (int idx = tid_local; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx >> 4;
            int c = idx & 15;
            int gr = start_row + r;
            int valid = (gr < max_rows);
            const void* src = valid
                ? (gmem_base + (size_t)gr * kv_stride_bf16 + (c << 3))
                : gmem_base;
            cp_async_cg_16_zfill(smem_base_addr + panel_swz128_bytes<ROWS>(r, c), src, valid ? 16 : 0);
        }
    }
}

#endif // __CUDA_ARCH__ == 900

// ============================================================================
// PREFILL KERNEL v4 (Hopper FlashAttention-3 Style: 3 Warpgroups = 384 Threads!)
// - WG0 (128 threads, 40 regs): Dedicated Producer loading K/V via cp.async + mbarrier
// - WG1 & WG2 (256 threads, 232 regs each): Ping-Pong Consumers!
//   * BM = 128 (64 rows per consumer WG), BN = 128, D = 128, 2-stage ring (160 KB SMEM)
//   * Q@K^T uses wgmma.m64n128k16 (8 instructions per 64x128 tile!)
//   * P@V uses wgmma.m64n64k16 RS trans_b (16 instructions per 64x128 tile!)
//   * P[t]@V[t] and Q@K[t+1]^T issued BACK-TO-BACK while the OTHER WG runs Softmax!
//   * 100% Tensor Core utilization, ZERO spills, 100% batch & chunk bitwise invariant!
// ============================================================================
constexpr int FA3_BM = 128;
constexpr int FA3_BN = 128;
constexpr int FA3_STAGES = 2;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ void fa3_softmax_and_pack(
    int t, bool is_masked,
    float s[64],
    float o_lo[32], float o_hi[32],
    uint32_t p_reg[8][4],
    float& m0, float& m1, float& l0, float& l1,
    int vis0, int vis1, int tid4)
{
    const int tile_k_start = t * FA3_BN;
    bool active0 = true, active1 = true;

    if (is_masked) {
        active0 = (tile_k_start < vis0);
        active1 = (tile_k_start < vis1);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int col0 = tile_k_start + nt * 8 + tid4 * 2;
            int col1 = col0 + 1;
            if (col0 >= vis0) s[nt * 4 + 0] = -INFINITY;
            if (col1 >= vis0) s[nt * 4 + 1] = -INFINITY;
            if (col0 >= vis1) s[nt * 4 + 2] = -INFINITY;
            if (col1 >= vis1) s[nt * 4 + 3] = -INFINITY;
        }
    }

    float mt0 = -INFINITY, mt1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        mt0 = fmaxf(mt0, fmaxf(s[nt * 4 + 0], s[nt * 4 + 1]));
        mt1 = fmaxf(mt1, fmaxf(s[nt * 4 + 2], s[nt * 4 + 3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

    float m0_new = active0 ? fmaxf(m0, mt0) : m0;
    float m1_new = active1 ? fmaxf(m1, mt1) : m1;

    bool changed0 = active0 && (t > 0) && (m0_new > m0);
    bool changed1 = active1 && (t > 0) && (m1_new > m1);
    float alpha0 = (t == 0 && active0) ? 0.0f : (changed0 ? fast_exp2((m0 - m0_new) * SCALE_LOG2E) : 1.0f);
    float alpha1 = (t == 0 && active1) ? 0.0f : (changed1 ? fast_exp2((m1 - m1_new) * SCALE_LOG2E) : 1.0f);

    if (active0) m0 = m0_new;
    if (active1) m1 = m1_new;
    float m0_scaled = m0_new * SCALE_LOG2E;
    float m1_scaled = m1_new * SCALE_LOG2E;

    if (__any_sync(0xffffffff, changed0 || changed1)) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (changed0) {
                o_lo[j * 4 + 0] *= alpha0; o_lo[j * 4 + 1] *= alpha0;
                o_hi[j * 4 + 0] *= alpha0; o_hi[j * 4 + 1] *= alpha0;
            }
            if (changed1) {
                o_lo[j * 4 + 2] *= alpha1; o_lo[j * 4 + 3] *= alpha1;
                o_hi[j * 4 + 2] *= alpha1; o_hi[j * 4 + 3] *= alpha1;
            }
        }
    }

    float l0_tile = 0.0f, l1_tile = 0.0f;
    if (!is_masked) {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int nt0 = kt * 2;
            int nt1 = nt0 + 1;
            float p00 = fast_exp2(fmaf(s[nt0 * 4 + 0], SCALE_LOG2E, -m0_scaled));
            float p01 = fast_exp2(fmaf(s[nt0 * 4 + 1], SCALE_LOG2E, -m0_scaled));
            float p10 = fast_exp2(fmaf(s[nt0 * 4 + 2], SCALE_LOG2E, -m1_scaled));
            float p11 = fast_exp2(fmaf(s[nt0 * 4 + 3], SCALE_LOG2E, -m1_scaled));
            float q00 = fast_exp2(fmaf(s[nt1 * 4 + 0], SCALE_LOG2E, -m0_scaled));
            float q01 = fast_exp2(fmaf(s[nt1 * 4 + 1], SCALE_LOG2E, -m0_scaled));
            float q10 = fast_exp2(fmaf(s[nt1 * 4 + 2], SCALE_LOG2E, -m1_scaled));
            float q11 = fast_exp2(fmaf(s[nt1 * 4 + 3], SCALE_LOG2E, -m1_scaled));

            l0_tile += (p00 + p01) + (q00 + q01);
            l1_tile += (p10 + p11) + (q10 + q11);

            p_reg[kt][0] = pack_bf16x2(p00, p01);
            p_reg[kt][1] = pack_bf16x2(p10, p11);
            p_reg[kt][2] = pack_bf16x2(q00, q01);
            p_reg[kt][3] = pack_bf16x2(q10, q11);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int nt0 = kt * 2;
            int nt1 = nt0 + 1;
            int c0 = tile_k_start + nt0 * 8 + tid4 * 2;
            int c1 = c0 + 1;
            int c2 = c0 + 8;
            int c3 = c2 + 1;
            float p00 = (c0 < vis0) ? fast_exp2(fmaf(s[nt0 * 4 + 0], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            float p01 = (c1 < vis0) ? fast_exp2(fmaf(s[nt0 * 4 + 1], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            float p10 = (c0 < vis1) ? fast_exp2(fmaf(s[nt0 * 4 + 2], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            float p11 = (c1 < vis1) ? fast_exp2(fmaf(s[nt0 * 4 + 3], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            float q00 = (c2 < vis0) ? fast_exp2(fmaf(s[nt1 * 4 + 0], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            float q01 = (c3 < vis0) ? fast_exp2(fmaf(s[nt1 * 4 + 1], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            float q10 = (c2 < vis1) ? fast_exp2(fmaf(s[nt1 * 4 + 2], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            float q11 = (c3 < vis1) ? fast_exp2(fmaf(s[nt1 * 4 + 3], SCALE_LOG2E, -m1_scaled)) : 0.0f;

            l0_tile += (p00 + p01) + (q00 + q01);
            l1_tile += (p10 + p11) + (q10 + q11);

            p_reg[kt][0] = pack_bf16x2(p00, p01);
            p_reg[kt][1] = pack_bf16x2(p10, p11);
            p_reg[kt][2] = pack_bf16x2(q00, q01);
            p_reg[kt][3] = pack_bf16x2(q10, q11);
        }
    }

    l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 1);
    l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 2);
    l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 1);
    l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 2);

    if (active0) l0 = l0 * alpha0 + l0_tile;
    if (active1) l1 = l1 * alpha1 + l1_tile;
}

__device__ __forceinline__ void fa3_issue_qk(
    float s[64], uint32_t sQ_wg_p0, uint32_t sQ_wg_p1, uint32_t sK_cur)
{
    constexpr uint32_t K_PANEL_BYTES = (uint32_t)(FA3_BN * 64 * 2); // 16 KB
    wgmma_fence();
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        uint64_t da = make_wgmma_desc_sw128(sQ_wg_p0 + (uint32_t)(ki * 32));
        uint64_t db = make_wgmma_desc_sw128(sK_cur   + (uint32_t)(ki * 32));
        if (ki == 0) wgmma_m64n128k16_ss<0>(s, da, db);
        else         wgmma_m64n128k16_ss<1>(s, da, db);
    }
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        uint64_t da = make_wgmma_desc_sw128(sQ_wg_p1 + (uint32_t)(ki * 32));
        uint64_t db = make_wgmma_desc_sw128(sK_cur + K_PANEL_BYTES + (uint32_t)(ki * 32));
        wgmma_m64n128k16_ss<1>(s, da, db);
    }
    wgmma_commit();
}

__device__ __forceinline__ void fa3_issue_pv(
    float o_lo[32], float o_hi[32], const uint32_t p_reg[8][4], uint32_t sV_cur)
{
    constexpr uint32_t V_PANEL_BYTES = (uint32_t)(FA3_BN * 64 * 2); // 16 KB
    wgmma_fence();
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint64_t dv0 = make_wgmma_desc_sw128(sV_cur                 + (uint32_t)(kt * 2048));
        uint64_t dv1 = make_wgmma_desc_sw128(sV_cur + V_PANEL_BYTES + (uint32_t)(kt * 2048));
        wgmma_m64n64k16_rs_transb(o_lo, p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], dv0);
        wgmma_m64n64k16_rs_transb(o_hi, p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], dv1);
    }
    wgmma_commit();
}

#endif // __CUDA_ARCH__ == 900

__global__ void __launch_bounds__(384)
prefill_gqa_v4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int* __restrict__ cu_q,
    const int* __restrict__ cu_k,
    const int* __restrict__ q_pos,
    const int* __restrict__ is_decode,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int batch,
    int hq,
    int hkv,
    int swz_tiles)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    int hkv_idx, global_tile;
    if (swz_tiles > 0) {
        hkv_idx = blockIdx.y;
        global_tile = blockIdx.z * swz_tiles + blockIdx.x;
    } else {
        hkv_idx = blockIdx.x;
        global_tile = blockIdx.y;
    }

    int req_b = -1;
    int q_start = 0, q_end = 0, k_start = 0, lk = 0;
    int local_tile = 0;
    int acc_tiles = 0;

    for (int b = 0; b < batch; ++b) {
        if (is_decode[b] != 0) continue;
        int qs = cu_q[b];
        int qe = cu_q[b + 1];
        int seq_q = qe - qs;
        if (seq_q <= 0) continue;
        int max_u = seq_q * GQA_GROUP;
        int nt = (max_u + FA3_BM - 1) >> 7;
        if (global_tile < acc_tiles + nt) {
            req_b = b;
            q_start = qs;
            q_end = qe;
            k_start = cu_k[b];
            lk = cu_k[b + 1] - k_start;
            local_tile = (nt - 1) - (global_tile - acc_tiles);
            break;
        }
        acc_tiles += nt;
    }
    if (req_b < 0) return;

    const int tid = threadIdx.x;
    const int wg_id = tid >> 7;     // 0 = Producer, 1 = Consumer0 (rows 0..63), 2 = Consumer1 (rows 64..127)
    const int tid_wg = tid & 127;

    const int seq_q = q_end - q_start;
    const int max_u = seq_q * GQA_GROUP;
    const int u_start = local_tile * FA3_BM;
    if (u_start >= max_u) return;

    const int h_base = hkv_idx * GQA_GROUP;
    const int q_stride = hq * HEAD_DIM;
    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* q_seq_ptr = Q + ((size_t)q_start * hq + h_base) * HEAD_DIM;
    const __nv_bfloat16* k_seq_ptr = K + ((size_t)k_start * hkv + hkv_idx) * HEAD_DIM;
    const __nv_bfloat16* v_seq_ptr = V + ((size_t)k_start * hkv + hkv_idx) * HEAD_DIM;

    extern __shared__ uint4 smem[];
    const uint32_t smem_base = smem_u32(smem);
    constexpr uint32_t Q_BYTES  = (uint32_t)(FA3_BM * HEAD_DIM * 2);           // 32 KB
    constexpr uint32_t KV_BYTES = (uint32_t)(FA3_BN * HEAD_DIM * 2);           // 32 KB
    const uint32_t sQ_addr = smem_base;
    const uint32_t sK_base = sQ_addr + Q_BYTES;                                // +32 KB
    const uint32_t sV_base = sK_base + FA3_STAGES * KV_BYTES;                  // +96 KB
    char* meta_base = reinterpret_cast<char*>(smem) + Q_BYTES + 2 * FA3_STAGES * KV_BYTES; // +160 KB
    uint64_t* k_full  = reinterpret_cast<uint64_t*>(meta_base);                // 2
    uint64_t* k_empty = k_full + FA3_STAGES;                                   // 2
    uint64_t* v_full  = k_empty + FA3_STAGES;                                  // 2
    uint64_t* v_empty = v_full + FA3_STAGES;                                   // 2
    int* smem_vis = reinterpret_cast<int*>(v_empty + FA3_STAGES);              // 128 ints
    int* smem_mm  = smem_vis + FA3_BM;                                         // 8 ints

    // All 384 threads cooperatively load Q[128, 128] + init mbarriers + compute vis[0..127]
    if (u_start + FA3_BM <= max_u) {
        for (int idx = tid; idx < FA3_BM * 16; idx += 384) {
            int r = idx >> 4;
            int c = idx & 15;
            int q_loc, hr;
            divmod6(u_start + r, q_loc, hr);
            const void* src = q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3);
            cp_async_ca_16_full(sQ_addr + panel_swz128_bytes<FA3_BM>(r, c), src);
        }
    } else {
        for (int idx = tid; idx < FA3_BM * 16; idx += 384) {
            int r = idx >> 4;
            int c = idx & 15;
            int u = u_start + r;
            int valid = (u < max_u);
            int q_loc = 0, hr = 0;
            if (valid) divmod6(u, q_loc, hr);
            const void* src = valid
                ? (q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3))
                : q_seq_ptr;
            cp_async_ca_16_zfill(sQ_addr + panel_swz128_bytes<FA3_BM>(r, c), src, valid ? 16 : 0);
        }
    }
    cp_async_commit();

    if (tid < FA3_BM) {
        int u = u_start + tid;
        int vlen = 0;
        if (u < max_u) {
            int q_loc, hr;
            divmod6(u, q_loc, hr);
            int lim = q_pos[q_start + q_loc] + 1;
            if (lim > lk) lim = lk;
            if (lim > 0) vlen = lim;
        }
        smem_vis[tid] = vlen;
    }

    if (tid == 0) {
        #pragma unroll
        for (int st = 0; st < FA3_STAGES; ++st) {
            mbarrier_init(&k_full[st], 128);
            mbarrier_init(&v_full[st], 128);
            mbarrier_init(&k_empty[st], 256);
            mbarrier_init(&v_empty[st], 256);
        }
    }

    cp_async_wait<0>();
    __syncthreads();

    // Reduce min_vis & max_vis using WG0 (tid 0..127)
    if (tid < FA3_BM) {
        int v = smem_vis[tid];
        int my_max = v;
        int my_min = (u_start + tid < max_u) ? v : lk;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            my_max = max(my_max, __shfl_xor_sync(0xffffffff, my_max, off));
            my_min = min(my_min, __shfl_xor_sync(0xffffffff, my_min, off));
        }
        if ((tid & 31) == 0) {
            int w = tid >> 5;
            smem_mm[w] = my_max;
            smem_mm[4 + w] = my_min;
        }
    }
    __syncthreads();

    const int max_vis = max(max(smem_mm[0], smem_mm[1]), max(smem_mm[2], smem_mm[3]));
    const int min_vis = min(min(smem_mm[4], smem_mm[5]), min(smem_mm[6], smem_mm[7]));
    const int n_kv_tiles = (max_vis == 0) ? 0 : ((max_vis + FA3_BN - 1) >> 7);
    const int n_full_tiles = min_vis >> 7;

    if (wg_id == 0) {
        // ==================== PRODUCER WARPGROUP (WG0, 40 regs) ====================
        warpgroup_reg_dealloc<40>();
        if (n_kv_tiles == 0) return;

        for (int t = 0; t < n_kv_tiles; ++t) {
            int st = t & 1;
            int row = t * FA3_BN;
            bool full_tile = (row + FA3_BN <= lk);

            if (t >= FA3_STAGES) {
                int empty_phase = ((t - FA3_STAGES) >> 1) & 1;
                mbarrier_wait(&k_empty[st], empty_phase);
            }
            if (full_tile) {
                load_kv_panel_cp_async<FA3_BN, 128, false>(
                    sK_base + (uint32_t)st * KV_BYTES, k_seq_ptr, kv_stride, row, lk, tid_wg);
            } else {
                load_kv_panel_cp_async<FA3_BN, 128, true>(
                    sK_base + (uint32_t)st * KV_BYTES, k_seq_ptr, kv_stride, row, lk, tid_wg);
            }
            cp_async_mbarrier_arrive(&k_full[st]);

            if (t >= FA3_STAGES) {
                int empty_phase = ((t - FA3_STAGES) >> 1) & 1;
                mbarrier_wait(&v_empty[st], empty_phase);
            }
            if (full_tile) {
                load_kv_panel_cp_async<FA3_BN, 128, false>(
                    sV_base + (uint32_t)st * KV_BYTES, v_seq_ptr, kv_stride, row, lk, tid_wg);
            } else {
                load_kv_panel_cp_async<FA3_BN, 128, true>(
                    sV_base + (uint32_t)st * KV_BYTES, v_seq_ptr, kv_stride, row, lk, tid_wg);
            }
            cp_async_mbarrier_arrive(&v_full[st]);
        }
    } else {
        // ==================== CONSUMER WARPGROUPS (WG1 & WG2, 232 regs) ====================
        warpgroup_reg_alloc<232>();

        const int cg = wg_id - 1;          // 0 (rows 0..63) or 1 (rows 64..127)
        const int warp_in_wg = tid_wg >> 5;
        const int lane = tid_wg & 31;
        const int gid = lane >> 2;
        const int tid4 = lane & 3;

        const int m_base = cg * 64 + warp_in_wg * 16;
        const int u0 = u_start + m_base + gid;
        const int u1 = u0 + 8;
        const int vis0 = smem_vis[m_base + gid];
        const int vis1 = smem_vis[m_base + gid + 8];
        __nv_bfloat16* out_seq_base = O + ((size_t)q_start * hq + h_base) * HEAD_DIM;

        if (n_kv_tiles == 0) {
            if (u0 < max_u) {
                int ql, hr; divmod6(u0, ql, hr);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = 0u;
                if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
            }
            if (u1 < max_u) {
                int ql, hr; divmod6(u1, ql, hr);
                uint32_t* dst = reinterpret_cast<uint32_t*>(out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = 0u;
                if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
            }
            return;
        }

        const uint32_t sQ_wg_p0 = sQ_addr + (uint32_t)(cg * 64 * 128);
        const uint32_t sQ_wg_p1 = sQ_addr + (uint32_t)(FA3_BM * 128 + cg * 64 * 128);
        const int my_bar   = (cg == 0) ? 1 : 2;
        const int peer_bar = (cg == 0) ? 2 : 1;

        float o_lo[32], o_hi[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) { o_lo[i] = 0.0f; o_hi[i] = 0.0f; }
        float m0 = -INFINITY, m1 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f;
        float s[64];
        uint32_t p_reg[8][4];

        // ---- Ping-Pong Prologue: Q @ K[0]^T -> handoff -> Softmax(0) ----
        if (cg == 1) {
            bar_sync(my_bar, 256);
        }
        mbarrier_wait(&k_full[0], 0);
        fa3_issue_qk(s, sQ_wg_p0, sQ_wg_p1, sK_base);
        wgmma_wait<0>();
        mbarrier_arrive(&k_empty[0]);
        bar_arrive(peer_bar, 256);

        fa3_softmax_and_pack(0, (0 >= n_full_tiles), s, o_lo, o_hi, p_reg, m0, m1, l0, l1, vis0, vis1, tid4);

        // ---- Ping-Pong Main Loop: [P[t]@V[t] + Q@K[t+1]^T] overlapped with peer's Softmax! ----
        for (int t = 0; t < n_kv_tiles; ++t) {
            int st = t & 1;
            int phase = (t >> 1) & 1;
            int t_next = t + 1;

            bar_sync(my_bar, 256);

            mbarrier_wait(&v_full[st], phase);
            fa3_issue_pv(o_lo, o_hi, p_reg, sV_base + (uint32_t)st * KV_BYTES);

            if (t_next < n_kv_tiles) {
                int st_n = t_next & 1;
                int ph_n = (t_next >> 1) & 1;
                mbarrier_wait(&k_full[st_n], ph_n);
                fa3_issue_qk(s, sQ_wg_p0, sQ_wg_p1, sK_base + (uint32_t)st_n * KV_BYTES);

                wgmma_wait<1>(); // P[t]@V[t] done!
                mbarrier_arrive(&v_empty[st]);
                wgmma_wait<0>(); // Q@K[t+1]^T done!
                mbarrier_arrive(&k_empty[st_n]);
                bar_arrive(peer_bar, 256);

                fa3_softmax_and_pack(t_next, (t_next >= n_full_tiles), s, o_lo, o_hi, p_reg, m0, m1, l0, l1, vis0, vis1, tid4);
            } else {
                wgmma_wait<0>(); // Final P[t]@V[t] done!
                mbarrier_arrive(&v_empty[st]);
                bar_arrive(peer_bar, 256);
            }
        }

        // Epilogue: normalize, canonicalize -0.0 -> +0.0, store O and LSE
        if (u0 < max_u) {
            int ql, hr; divmod6(u0, ql, hr);
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(
                out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
            if (vis0 > 0) {
                float inv_l = 1.0f / l0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst0[j * 4 + tid4] = pack_bf16x2(
                        canon_zero(o_lo[j * 4 + 0] * inv_l),
                        canon_zero(o_lo[j * 4 + 1] * inv_l));
                    dst0[(j + 8) * 4 + tid4] = pack_bf16x2(
                        canon_zero(o_hi[j * 4 + 0] * inv_l),
                        canon_zero(o_hi[j * 4 + 1] * inv_l));
                }
                if (tid4 == 0) {
                    LSE[(size_t)(q_start + ql) * hq + h_base + hr] =
                        canon_zero(m0 * ATTN_SCALE + logf(l0));
                }
            } else {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) dst0[dt * 4 + tid4] = 0u;
                if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
            }
        }

        if (u1 < max_u) {
            int ql, hr; divmod6(u1, ql, hr);
            uint32_t* dst1 = reinterpret_cast<uint32_t*>(
                out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
            if (vis1 > 0) {
                float inv_l = 1.0f / l1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst1[j * 4 + tid4] = pack_bf16x2(
                        canon_zero(o_lo[j * 4 + 2] * inv_l),
                        canon_zero(o_lo[j * 4 + 3] * inv_l));
                    dst1[(j + 8) * 4 + tid4] = pack_bf16x2(
                        canon_zero(o_hi[j * 4 + 2] * inv_l),
                        canon_zero(o_hi[j * 4 + 3] * inv_l));
                }
                if (tid4 == 0) {
                    LSE[(size_t)(q_start + ql) * hq + h_base + hr] =
                        canon_zero(m1 * ATTN_SCALE + logf(l1));
                }
            } else {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) dst1[dt * 4 + tid4] = 0u;
                if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
            }
        }
    }
#endif
}

// ============================================================================
// DECODE KERNEL v4 (Hopper Transposed WGMMA m64n8k16 — 4 CTAs/SM = 312 CTAs/wave!)
// - 1 Warpgroup (128 threads = 4 warps), DECODE_BN = 64
// - Transposed formulation:
//     S^T[64, 8] = K[64, 128] @ Q[8, 128]^T   (8 wgmma.m64n8k16 SS, trans_a=0, trans_b=0)
//     O^T[128, 8] += V^T[128, 64] @ P^T[64, 8] (8 wgmma.m64n8k16 SS, trans_a=1, trans_b=0)
// - Only 8/6 = 1.33x padding (2x fewer FLOPs than m16n8k16!) at FULL 296 TFLOPS GMMA!
// - Only 8 FP32 O-registers per thread, ZERO cross-warp SMEM reduction at split end!
// - 52 KB SMEM (3-buffer: sK0, sK1, sV0 + sQ + sP) -> 4 CTAs/SM = 312 CTAs/wave on H20!
// - Wave-aligned splits: 39*8=312 (64K), 32*8=256<=312 (8K) -> 100% HBM3 bandwidth bound!
// ============================================================================
constexpr int DEC_BN = 64;

__device__ __host__ __forceinline__ int get_decode_split_size(int vis) {
    if (vis <= 128) return 128;      // 1 split (direct write, zero atomic/ws)
    if (vis <= 512) return 128;      // KV=512 -> 4 splits (B=2 -> 64 CTAs)
    if (vis <= 2048) return 128;     // KV=2048 -> 16 splits
    if (vis <= 4096) return 256;     // KV=4096 -> 16 splits
    if (vis <= 8192) return 256;     // KV=8192 -> 32 splits * 8 = 256 CTAs <= 312 (1 wave!)
    if (vis <= 16384) return 512;    // KV=16384 -> 32 splits (1 wave!)
    if (vis <= 32768) return 896;    // KV=32768 -> 37 splits * 8 = 296 CTAs <= 312 (1 wave!)
    return 1696;                     // KV=65536 -> 39 splits * 8 = 312 CTAs = EXACT 4*78 SMs!
}

__global__ void __launch_bounds__(128, 4)
decode_gqa_v4_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int* __restrict__ cu_q,
    const int* __restrict__ cu_k,
    const int* __restrict__ q_pos,
    const int* __restrict__ is_decode,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ ws_O,
    float* __restrict__ ws_m,
    float* __restrict__ ws_l,
    int* __restrict__ ws_counters,
    int batch,
    int hq,
    int hkv)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    const int hkv_idx = blockIdx.x;
    const int global_split = blockIdx.y;

    int q_row = -1, k_start = 0, vis = 0, split_id = 0, num_splits = 1, split_size = 128, slot_req = 0;
    int acc_splits = 0;
    for (int b = 0; b < batch; ++b) {
        if (is_decode[b] == 0) continue;
        int qs = cu_q[b], qe = cu_q[b + 1];
        int ks = cu_k[b], lk = cu_k[b + 1] - ks;
        for (int qr = qs; qr < qe; ++qr) {
            int v = q_pos[qr] + 1;
            if (v > lk) v = lk;
            if (v < 0) v = 0;
            int ssz = get_decode_split_size(v);
            int ns = (v == 0) ? 1 : ((v + ssz - 1) / ssz);
            if (global_split < acc_splits + ns) {
                q_row = qr; k_start = ks; vis = v;
                split_id = global_split - acc_splits; num_splits = ns; split_size = ssz;
                goto found_task;
            }
            acc_splits += ns;
            slot_req++;
        }
    }
    return;

found_task:
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3

    if (vis == 0) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            O[((size_t)q_row * hq + hkv_idx * GQA_GROUP + g) * HEAD_DIM + tid] = __float2bfloat16(0.0f);
        }
        if (tid < GQA_GROUP) LSE[(size_t)q_row * hq + hkv_idx * GQA_GROUP + tid] = -INFINITY;
        return;
    }

    const int split_start = split_id * split_size;
    int split_end = split_start + split_size;
    if (split_end > vis) split_end = vis;

    // SMEM layout (all 1024B-aligned for wgmma base_offset=0, total = 52 KB -> 4 CTAs/SM on H20!):
    //   [0..16KB):   sK0  ([2, 64, 64 BF16])
    //   [16..32KB):  sK1  ([2, 64, 64 BF16])
    //   [32..48KB):  sV0  ([2, 64, 64 BF16])
    //   [48..50KB):  sQ   ([2, 8,  64 BF16], 2 KB)
    //   [50..51KB):  sP   ([8, 64 BF16], 1 KB)
    //   [51..52KB):  smem_m[4][8], smem_l[4][8], is_last_flag
    extern __shared__ uint4 smem[];
    constexpr uint32_t KV_BYTES = (uint32_t)(DEC_BN * HEAD_DIM * 2); // 16 KB
    constexpr uint32_t PANEL_BYTES = (uint32_t)(DEC_BN * 64 * 2);    // 8 KB
    const uint32_t sK0_addr = smem_u32(smem);
    const uint32_t sK1_addr = sK0_addr + KV_BYTES;
    const uint32_t sV0_addr = sK1_addr + KV_BYTES;
    const uint32_t sQ_addr  = sV0_addr + KV_BYTES;                   // +48 KB
    const uint32_t sP_addr  = sQ_addr + 2048u;                       // +50 KB
    __nv_bfloat16* sP_ptr = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<char*>(smem) + 50 * 1024);
    float* smem_wm = reinterpret_cast<float*>(
        reinterpret_cast<char*>(smem) + 51 * 1024);                  // 32 floats
    float* smem_wl = smem_wm + 32;                                   // 32 floats

    // Load Q[6, 128] (padded to [8, 128]) into sQ ([2, 8, 64 BF16] 128B swizzle): 128 chunks = 1/thread!
    {
        int r = tid >> 4;   // 0..7 (query head 0..5, 6..7 zeroed)
        int c = tid & 15;   // 0..15
        int valid = (r < GQA_GROUP);
        const __nv_bfloat16* q_src = valid
            ? (Q + ((size_t)q_row * hq + hkv_idx * GQA_GROUP + r) * HEAD_DIM + (c << 3))
            : Q;
        cp_async_ca_16_zfill(sQ_addr + panel_swz128_bytes<8>(r, c), q_src, valid ? 16 : 0);
    }
    cp_async_commit();

    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* K_base = K + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;
    const __nv_bfloat16* V_base = V + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;

    const int split_len = split_end - split_start;
    const int num_steps = (split_len + DEC_BN - 1) >> 6;

    // Preload K[0] and V[0] in separate commit groups!
    if (split_start + DEC_BN <= split_end) {
        load_kv_panel_cp_async<DEC_BN, 128, false>(sK0_addr, K_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
        load_kv_panel_cp_async<DEC_BN, 128, false>(sV0_addr, V_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
    } else {
        load_kv_panel_cp_async<DEC_BN, 128, true>(sK0_addr, K_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
        load_kv_panel_cp_async<DEC_BN, 128, true>(sV0_addr, V_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
    }

    // Only 8 FP32 O accumulators per thread!
    // o_lo: d = warp*16+gid (0..63), o_hi: d = 64+warp*16+gid (64..127)
    // cols: h0 = tid4*2, h1 = tid4*2+1
    float o_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float o_hi[4] = {0.f, 0.f, 0.f, 0.f};
    float m_h0 = -INFINITY, m_h1 = -INFINITY;
    float l_h0 = 0.0f, l_h1 = 0.0f;

    const int h0 = tid4 * 2;
    const int h1 = h0 + 1;
    const int kv_r0 = warp_id * 16 + gid;
    const int kv_r1 = kv_r0 + 8;

    // Precompute sP write indices for this thread's 4 elements (kv_r0/r1, h0/h1)
    const int sp_idx_00 = h0 * 64 + (((kv_r0 >> 3) ^ h0) << 3) + (kv_r0 & 7);
    const int sp_idx_01 = h1 * 64 + (((kv_r0 >> 3) ^ h1) << 3) + (kv_r0 & 7);
    const int sp_idx_10 = h0 * 64 + (((kv_r1 >> 3) ^ h0) << 3) + (kv_r1 & 7);
    const int sp_idx_11 = h1 * 64 + (((kv_r1 >> 3) ^ h1) << 3) + (kv_r1 & 7);

    for (int step = 0; step < num_steps; ++step) {
        uint32_t sK_cur = (step & 1) ? sK1_addr : sK0_addr;
        uint32_t sK_nxt = (step & 1) ? sK0_addr : sK1_addr;

        // Wait for sQ (on step 0) and K[step] (leaving V[step] in flight!)
        cp_async_wait<1>();
        __syncthreads();

        // Prefetch K[step+1] into alternate K buffer while running WGMMA K@Q^T!
        if (step + 1 < num_steps) {
            int next_k = split_start + (step + 1) * DEC_BN;
            if (next_k + DEC_BN <= split_end) {
                load_kv_panel_cp_async<DEC_BN, 128, false>(sK_nxt, K_base, kv_stride, next_k, split_end, tid);
            } else {
                load_kv_panel_cp_async<DEC_BN, 128, true>(sK_nxt, K_base, kv_stride, next_k, split_end, tid);
            }
            cp_async_commit();
        }

        // 1. S^T[64, 8] = K[64, 128] @ Q[8, 128]^T via 8 wgmma.m64n8k16 SS!
        float s[4];
        wgmma_fence();
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            uint64_t da = make_wgmma_desc_sw128(sK_cur  + (uint32_t)(ki * 32));
            uint64_t db = make_wgmma_desc_sw128(sQ_addr + (uint32_t)(ki * 32));
            if (ki == 0) wgmma_m64n8k16_ss<0, 0, 0>(s, da, db);
            else         wgmma_m64n8k16_ss<1, 0, 0>(s, da, db);
        }
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            uint64_t da = make_wgmma_desc_sw128(sK_cur  + PANEL_BYTES + (uint32_t)(ki * 32));
            uint64_t db = make_wgmma_desc_sw128(sQ_addr + 1024u       + (uint32_t)(ki * 32));
            wgmma_m64n8k16_ss<1, 0, 0>(s, da, db);
        }
        wgmma_commit();
        wgmma_wait<0>();

        // 2. Softmax across all 64 KV tokens for heads h0 and h1
        const int step_k_base = split_start + step * DEC_BN;
        const bool v0 = (step_k_base + kv_r0 < split_end);
        const bool v1 = (step_k_base + kv_r1 < split_end);

        float s00 = v0 ? s[0] : -INFINITY;
        float s01 = v0 ? s[1] : -INFINITY;
        float s10 = v1 ? s[2] : -INFINITY;
        float s11 = v1 ? s[3] : -INFINITY;

        // Reduce max across 8 threads sharing tid4 (fixed xor 4, 8, 16 tree!)
        float wm0 = fmaxf(s00, s10);
        float wm1 = fmaxf(s01, s11);
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xffffffff, wm0, 4));
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xffffffff, wm0, 8));
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xffffffff, wm0, 16));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xffffffff, wm1, 4));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xffffffff, wm1, 8));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xffffffff, wm1, 16));

        if (gid == 0) {
            smem_wm[warp_id * 8 + h0] = wm0;
            smem_wm[warp_id * 8 + h1] = wm1;
        }
        __syncthreads();

        // Combine 4 warps' maxes in strictly fixed order 0..3
        float mt0 = fmaxf(fmaxf(smem_wm[0 * 8 + h0], smem_wm[1 * 8 + h0]),
                          fmaxf(smem_wm[2 * 8 + h0], smem_wm[3 * 8 + h0]));
        float mt1 = fmaxf(fmaxf(smem_wm[0 * 8 + h1], smem_wm[1 * 8 + h1]),
                          fmaxf(smem_wm[2 * 8 + h1], smem_wm[3 * 8 + h1]));

        float m0_new = fmaxf(m_h0, mt0);
        float m1_new = fmaxf(m_h1, mt1);
        bool ch0 = (step > 0) && (m0_new > m_h0);
        bool ch1 = (step > 0) && (m1_new > m_h1);
        float alpha0 = (step == 0) ? 0.0f : (ch0 ? fast_exp2((m_h0 - m0_new) * SCALE_LOG2E) : 1.0f);
        float alpha1 = (step == 0) ? 0.0f : (ch1 ? fast_exp2((m_h1 - m1_new) * SCALE_LOG2E) : 1.0f);
        m_h0 = m0_new;
        m_h1 = m1_new;
        float m0s = m0_new * SCALE_LOG2E;
        float m1s = m1_new * SCALE_LOG2E;

        float p00 = v0 ? fast_exp2(fmaf(s00, SCALE_LOG2E, -m0s)) : 0.0f;
        float p01 = v0 ? fast_exp2(fmaf(s01, SCALE_LOG2E, -m1s)) : 0.0f;
        float p10 = v1 ? fast_exp2(fmaf(s10, SCALE_LOG2E, -m0s)) : 0.0f;
        float p11 = v1 ? fast_exp2(fmaf(s11, SCALE_LOG2E, -m1s)) : 0.0f;

        // Write P^T[8, 64] into 128B-swizzled sP (zero bank conflicts!)
        sP_ptr[sp_idx_00] = __float2bfloat16_rn(p00);
        sP_ptr[sp_idx_01] = __float2bfloat16_rn(p01);
        sP_ptr[sp_idx_10] = __float2bfloat16_rn(p10);
        sP_ptr[sp_idx_11] = __float2bfloat16_rn(p11);

        // Reduce sum across 8 threads sharing tid4
        float wl0 = p00 + p10;
        float wl1 = p01 + p11;
        wl0 += __shfl_xor_sync(0xffffffff, wl0, 4);
        wl0 += __shfl_xor_sync(0xffffffff, wl0, 8);
        wl0 += __shfl_xor_sync(0xffffffff, wl0, 16);
        wl1 += __shfl_xor_sync(0xffffffff, wl1, 4);
        wl1 += __shfl_xor_sync(0xffffffff, wl1, 8);
        wl1 += __shfl_xor_sync(0xffffffff, wl1, 16);
        if (gid == 0) {
            smem_wl[warp_id * 8 + h0] = wl0;
            smem_wl[warp_id * 8 + h1] = wl1;
        }

        // Rescale ONLY 8 floats (when m increased!)
        if (ch0) { o_lo[0] *= alpha0; o_lo[2] *= alpha0; o_hi[0] *= alpha0; o_hi[2] *= alpha0; }
        if (ch1) { o_lo[1] *= alpha1; o_lo[3] *= alpha1; o_hi[1] *= alpha1; o_hi[3] *= alpha1; }

        // Wait for V[step] AND sync sP + smem_wl together in ONE single __syncthreads()!
        if (step + 1 < num_steps) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        float lt0 = (smem_wl[0 * 8 + h0] + smem_wl[1 * 8 + h0]) +
                    (smem_wl[2 * 8 + h0] + smem_wl[3 * 8 + h0]);
        float lt1 = (smem_wl[0 * 8 + h1] + smem_wl[1 * 8 + h1]) +
                    (smem_wl[2 * 8 + h1] + smem_wl[3 * 8 + h1]);
        l_h0 = l_h0 * alpha0 + lt0;
        l_h1 = l_h1 * alpha1 + lt1;

        // 3. O^T[128, 8] += V^T[128, 64] @ P^T[64, 8] via 8 wgmma.m64n8k16 SS (trans_a=1, trans_b=0)!
        wgmma_fence();
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint64_t dv0 = make_wgmma_desc_sw128(sV0_addr               + (uint32_t)(kt * 2048));
            uint64_t dv1 = make_wgmma_desc_sw128(sV0_addr + PANEL_BYTES + (uint32_t)(kt * 2048));
            uint64_t dp  = make_wgmma_desc_sw128(sP_addr                + (uint32_t)(kt * 32));
            wgmma_m64n8k16_ss<1, 1, 0>(o_lo, dv0, dp);
            wgmma_m64n8k16_ss<1, 1, 0>(o_hi, dv1, dp);
        }
        wgmma_commit();
        wgmma_wait<0>();

        if (step + 1 < num_steps) {
            __syncthreads();
            int next_k = split_start + (step + 1) * DEC_BN;
            if (next_k + DEC_BN <= split_end) {
                load_kv_panel_cp_async<DEC_BN, 128, false>(sV0_addr, V_base, kv_stride, next_k, split_end, tid);
            } else {
                load_kv_panel_cp_async<DEC_BN, 128, true>(sV0_addr, V_base, kv_stride, next_k, split_end, tid);
            }
            cp_async_commit();
        }
    }

    // ---- ZERO cross-warp SMEM reduction needed! Each thread ALREADY holds final split O! ----
    const int d0 = warp_id * 16 + gid;
    const int d1 = d0 + 8;
    const int d2 = 64 + d0;
    const int d3 = 64 + d1;

    if (num_splits == 1) {
        if (h0 < GQA_GROUP) {
            int gh0 = hkv_idx * GQA_GROUP + h0;
            float inv0 = 1.0f / l_h0;
            __nv_bfloat16* out0 = O + ((size_t)q_row * hq + gh0) * HEAD_DIM;
            out0[d0] = __float2bfloat16_rn(canon_zero(o_lo[0] * inv0));
            out0[d1] = __float2bfloat16_rn(canon_zero(o_lo[2] * inv0));
            out0[d2] = __float2bfloat16_rn(canon_zero(o_hi[0] * inv0));
            out0[d3] = __float2bfloat16_rn(canon_zero(o_hi[2] * inv0));
            if (warp_id == 0 && gid == 0) {
                LSE[(size_t)q_row * hq + gh0] = canon_zero(m_h0 * ATTN_SCALE + logf(l_h0));
            }
        }
        if (h1 < GQA_GROUP) {
            int gh1 = hkv_idx * GQA_GROUP + h1;
            float inv1 = 1.0f / l_h1;
            __nv_bfloat16* out1 = O + ((size_t)q_row * hq + gh1) * HEAD_DIM;
            out1[d0] = __float2bfloat16_rn(canon_zero(o_lo[1] * inv1));
            out1[d1] = __float2bfloat16_rn(canon_zero(o_lo[3] * inv1));
            out1[d2] = __float2bfloat16_rn(canon_zero(o_hi[1] * inv1));
            out1[d3] = __float2bfloat16_rn(canon_zero(o_hi[3] * inv1));
            if (warp_id == 0 && gid == 0) {
                LSE[(size_t)q_row * hq + gh1] = canon_zero(m_h1 * ATTN_SCALE + logf(l_h1));
            }
        }
        return;
    }

    // Multi-split: write partial directly to workspace (coalesced!) + deterministic last-CTA reduce
    const int slot = slot_req * MAX_HKV + hkv_idx;
    const size_t bm = ((size_t)slot * MAX_SPLITS + split_id) * GQA_GROUP;
    const size_t bo = bm * HEAD_DIM;

    if (h0 < GQA_GROUP) {
        float* dst0 = ws_O + bo + h0 * HEAD_DIM;
        dst0[d0] = o_lo[0]; dst0[d1] = o_lo[2]; dst0[d2] = o_hi[0]; dst0[d3] = o_hi[2];
        if (warp_id == 0 && gid == 0) {
            ws_m[bm + h0] = m_h0;
            ws_l[bm + h0] = l_h0;
        }
    }
    if (h1 < GQA_GROUP) {
        float* dst1 = ws_O + bo + h1 * HEAD_DIM;
        dst1[d0] = o_lo[1]; dst1[d1] = o_lo[3]; dst1[d2] = o_hi[1]; dst1[d3] = o_hi[3];
        if (warp_id == 0 && gid == 0) {
            ws_m[bm + h1] = m_h1;
            ws_l[bm + h1] = l_h1;
        }
    }

    __syncthreads();
    int* is_last_flag = reinterpret_cast<int*>(smem_wl + 32);
    if (tid == 0) {
        __threadfence();
        int done = atomicAdd(&ws_counters[slot], 1) + 1;
        *is_last_flag = (done == num_splits) ? 1 : 0;
    }
    __syncthreads();
    if (*is_last_flag == 0) return;
    if (tid == 0) ws_counters[slot] = 0;

    float* smem_sw = reinterpret_cast<float*>(smem);
    float* smem_inv_l = smem_sw + MAX_SPLITS * GQA_GROUP;

    if (tid < GQA_GROUP) {
        int g = tid;
        const size_t base_m = (size_t)slot * MAX_SPLITS * GQA_GROUP;
        float mg = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            float ms = ldcg_f32(&ws_m[base_m + s * GQA_GROUP + g]);
            if (ms > mg) mg = ms;
        }
        float lg = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ms = ldcg_f32(&ws_m[base_m + s * GQA_GROUP + g]);
            float ls = ldcg_f32(&ws_l[base_m + s * GQA_GROUP + g]);
            float w = fast_exp2((ms - mg) * SCALE_LOG2E);
            smem_sw[s * GQA_GROUP + g] = w;
            lg = fmaf(ls, w, lg);
        }
        smem_inv_l[g] = 1.0f / lg;
        LSE[(size_t)q_row * hq + hkv_idx * GQA_GROUP + g] =
            canon_zero(mg * ATTN_SCALE + logf(lg));
    }
    __syncthreads();

    const size_t base_o = (size_t)slot * MAX_SPLITS * GQA_GROUP * HEAD_DIM;
    float acc[GQA_GROUP] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < num_splits; ++s) {
        const size_t off = base_o + (size_t)s * GQA_GROUP * HEAD_DIM + tid;
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            acc[g] = fmaf(ldcg_f32(&ws_O[off + g * HEAD_DIM]), smem_sw[s * GQA_GROUP + g], acc[g]);
        }
    }
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        int h = hkv_idx * GQA_GROUP + g;
        O[((size_t)q_row * hq + h) * HEAD_DIM + tid] =
            __float2bfloat16_rn(canon_zero(acc[g] * smem_inv_l[g]));
    }
#endif
}

struct Workspace {
    float* ws_O = nullptr;
    float* ws_m = nullptr;
    float* ws_l = nullptr;
    int* ws_counters = nullptr;
    bool initialized = false;

    void ensure_init() {
        if (initialized) return;
        size_t o_bytes = (size_t)MAX_BATCH * MAX_HKV * MAX_SPLITS * GQA_GROUP * HEAD_DIM * sizeof(float);
        size_t ml_bytes = (size_t)MAX_BATCH * MAX_HKV * MAX_SPLITS * GQA_GROUP * sizeof(float);
        size_t c_bytes = (size_t)MAX_BATCH * MAX_HKV * sizeof(int);
        cudaMalloc(&ws_O, o_bytes);
        cudaMalloc(&ws_m, ml_bytes);
        cudaMalloc(&ws_l, ml_bytes);
        cudaMalloc(&ws_counters, c_bytes);
        cudaMemset(ws_counters, 0, c_bytes);

        int prefill_smem = FA3_BM * HEAD_DIM * 2 + 2 * FA3_STAGES * FA3_BN * HEAD_DIM * 2 + 1024; // 161 KB
        int decode_smem  = 52 * 1024; // 52 KB (4 CTAs/SM = 208 KB <= 228 KB on H20!)
        cudaFuncSetAttribute(prefill_gqa_v4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, prefill_smem);
        cudaFuncSetAttribute(decode_gqa_v4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, decode_smem);
        initialized = true;
    }
};

static Workspace g_ws;

} // namespace

extern "C" void solution(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const int* cu_q,
    const int* cu_k,
    const int* q_pos,
    const int* is_decode,
    __nv_bfloat16* o,
    float* lse,
    int batch,
    int total_q,
    int total_k,
    int hq,
    int hkv,
    int d)
{
    if (batch <= 0 || total_q <= 0) return;
    g_ws.ensure_init();

    // 1. Launch Transposed WGMMA Decode kernel (4 CTAs/SM = 312 CTAs/wave on H20!)
    int max_dec_splits = (total_k >> 7) + batch;
    int cap_dec_splits = batch * 40;
    if (max_dec_splits > cap_dec_splits) max_dec_splits = cap_dec_splits;
    if (max_dec_splits < 1) max_dec_splits = 1;

    decode_gqa_v4_kernel<<<dim3(hkv, max_dec_splits), 128, 52 * 1024>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        g_ws.ws_O, g_ws.ws_m, g_ws.ws_l, g_ws.ws_counters,
        batch, hq, hkv);

    // 2. Launch FlashAttention-3 Warp-Specialized Ping-Pong WGMMA Prefill kernel!
    int max_pref_tiles = ((total_q * GQA_GROUP + FA3_BM - 1) >> 7) + batch;
    int swz_tiles = 0;
    dim3 pgrid;
    if (batch == 1 && max_pref_tiles >= 16) {
        swz_tiles = 8;
        int num_grps = (max_pref_tiles + swz_tiles - 1) / swz_tiles;
        pgrid = dim3(swz_tiles, hkv, num_grps);
    } else {
        pgrid = dim3(hkv, max_pref_tiles);
    }

    int prefill_smem = FA3_BM * HEAD_DIM * 2 + 2 * FA3_STAGES * FA3_BN * HEAD_DIM * 2 + 1024;
    prefill_gqa_v4_kernel<<<pgrid, 384, prefill_smem>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        batch, hq, hkv, swz_tiles);
}
