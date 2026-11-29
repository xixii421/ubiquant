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

// Canonicalize -0.0f -> +0.0f bit-exact (prevents +0/-0 mismatch across chunk/batch layouts)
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

__device__ __forceinline__ void ldmatrix_x4_addr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans_addr(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t swz_bytes_d128(int row, int chunk) {
    return (uint32_t)((row * 16 + (chunk ^ (row & 7))) << 4);
}

__device__ __forceinline__ void divmod6(int u, int& q, int& r) {
    q = u / 6;
    r = u - q * 6;
}

// ============================================================================
// HOPPER WGMMA (SM90a) HELPERS
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4;
}

// 128B swizzle descriptor for a [ROWS, 64 BF16] panel (row stride = 128 bytes, SBO = 1024 bytes)
// Works for BOTH K-major (Q, K) AND MN-major (V) with m64n64k16!
__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(uint32_t smem_addr) {
    uint64_t desc = desc_encode((uint64_t)smem_addr);
    desc |= desc_encode(16ULL) << 16;    // LBO = 16 bytes (unused for 128B single-atom)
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

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_ss(
    float d[32], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " %32, %33, %34, 1, 1, 0, 0;\n"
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
    int tid)
{
    constexpr int TOTAL_CHUNKS = ROWS * 16;
    if constexpr (!CHECK_BOUNDS) {
        const __nv_bfloat16* base = gmem_base + (size_t)start_row * kv_stride_bf16;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx >> 4;
            int c = idx & 15;
            const void* src = base + (size_t)r * kv_stride_bf16 + (c << 3);
            cp_async_cg_16_full(smem_base_addr + panel_swz128_bytes<ROWS>(r, c), src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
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
// HOPPER WGMMA PREFILL KERNEL (SM90a — NVIDIA H20!)
// - BM=128 (2 warpgroups = 8 warps = 256 threads), BN=64, D=128
// - GQA-packed M: u = q_local * 6 + hr
// - 3-stage cp.async ring buffer for K and V (32KB sQ + 48KB sK + 48KB sV = 128KB SMEM)
// - wgmma.mma_async m64n64k16 (SS for Q@K^T, RS trans_b for P@V) -> unlocks 100% H20 GMMA!
// - 100% batch-invariant AND chunk-invariant!
// ============================================================================
constexpr int WGMMA_BM = 128;
constexpr int WGMMA_BN = 64;
constexpr int WGMMA_STAGES = 3;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

template <bool IS_MASKED>
__device__ __forceinline__ void run_wgmma_kv_tile(
    int t, int n_kv_tiles, int lk, int kv_stride,
    const __nv_bfloat16* __restrict__ k_seq_ptr,
    const __nv_bfloat16* __restrict__ v_seq_ptr,
    uint32_t sQ_wg_p0, uint32_t sQ_wg_p1,
    uint32_t sK_base, uint32_t sV_base,
    float o_lo[32], float o_hi[32],
    float& m0, float& m1, float& l0, float& l1,
    int vis0, int vis1,
    int tid4, int tid)
{
    constexpr uint32_t KV_BYTES = (uint32_t)(WGMMA_BN * HEAD_DIM * 2); // 16 KB
    constexpr uint32_t PANEL_BYTES = (uint32_t)(WGMMA_BN * 64 * 2);    // 8 KB

    int cur_st = t % WGMMA_STAGES;
    uint32_t sK_cur = sK_base + (uint32_t)cur_st * KV_BYTES;
    uint32_t sV_cur = sV_base + (uint32_t)cur_st * KV_BYTES;

    // 3-stage commit queue invariant (2 __syncthreads() per tile, 100% overlapped & race-free):
    //   Before loop: commit K[0], V[0], and (if n_kv_tiles > 1) K[1]
    //   Start of tile t: wait<2> (or wait<1> on last tile) -> K[t] ready!
    //   During Q@K[t]^T: load V[t+1] into stage (t+1)%3, commit
    //   Wait<2> (or wait<0> on last tile) -> V[t] ready!
    //   During P@V[t]: load K[t+2] into stage (t+2)%3, commit

    if (t + 1 < n_kv_tiles) cp_async_wait<2>();
    else cp_async_wait<1>();
    __syncthreads();

    // 1. S = Q @ K[t]^T via 8 back-to-back Hopper WGMMA m64n64k16 (SS mode)!
    float s[32];
    wgmma_fence();
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        uint64_t da = make_wgmma_desc_sw128(sQ_wg_p0 + (uint32_t)(ki * 32));
        uint64_t db = make_wgmma_desc_sw128(sK_cur   + (uint32_t)(ki * 32));
        if (ki == 0) wgmma_m64n64k16_ss<0>(s, da, db);
        else         wgmma_m64n64k16_ss<1>(s, da, db);
    }
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        uint64_t da = make_wgmma_desc_sw128(sQ_wg_p1 + (uint32_t)(ki * 32));
        uint64_t db = make_wgmma_desc_sw128(sK_cur + PANEL_BYTES + (uint32_t)(ki * 32));
        wgmma_m64n64k16_ss<1>(s, da, db);
    }
    wgmma_commit();

    // Issue V[t+1] prefetch while WGMMA Q@K^T is executing asynchronously!
    if (t + 1 < n_kv_tiles) {
        int st_v1 = (t + 1) % WGMMA_STAGES;
        uint32_t sV_nxt = sV_base + (uint32_t)st_v1 * KV_BYTES;
        int next_row = (t + 1) * WGMMA_BN;
        if (!IS_MASKED && next_row + WGMMA_BN <= lk) {
            load_kv_panel_cp_async<WGMMA_BN, 256, false>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
        } else {
            load_kv_panel_cp_async<WGMMA_BN, 256, true>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
        }
        cp_async_commit();
    }

    wgmma_wait<0>();

    // 2. Online Softmax + P packing into p_reg[4][4]
    const int tile_k_start = t * WGMMA_BN;
    bool active0 = true, active1 = true;
    if constexpr (IS_MASKED) {
        active0 = (tile_k_start < vis0);
        active1 = (tile_k_start < vis1);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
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
    for (int nt = 0; nt < 8; ++nt) {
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

    uint32_t p_reg[4][4];
    float l0_tile = 0.0f, l1_tile = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int nt0 = kt * 2;
        int nt1 = nt0 + 1;
        float p00, p01, p10, p11, q00, q01, q10, q11;
        if constexpr (!IS_MASKED) {
            p00 = fast_exp2(fmaf(s[nt0 * 4 + 0], SCALE_LOG2E, -m0_scaled));
            p01 = fast_exp2(fmaf(s[nt0 * 4 + 1], SCALE_LOG2E, -m0_scaled));
            p10 = fast_exp2(fmaf(s[nt0 * 4 + 2], SCALE_LOG2E, -m1_scaled));
            p11 = fast_exp2(fmaf(s[nt0 * 4 + 3], SCALE_LOG2E, -m1_scaled));
            q00 = fast_exp2(fmaf(s[nt1 * 4 + 0], SCALE_LOG2E, -m0_scaled));
            q01 = fast_exp2(fmaf(s[nt1 * 4 + 1], SCALE_LOG2E, -m0_scaled));
            q10 = fast_exp2(fmaf(s[nt1 * 4 + 2], SCALE_LOG2E, -m1_scaled));
            q11 = fast_exp2(fmaf(s[nt1 * 4 + 3], SCALE_LOG2E, -m1_scaled));
        } else {
            int c0 = tile_k_start + nt0 * 8 + tid4 * 2;
            int c1 = c0 + 1;
            int c2 = c0 + 8;
            int c3 = c2 + 1;
            p00 = (c0 < vis0) ? fast_exp2(fmaf(s[nt0 * 4 + 0], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            p01 = (c1 < vis0) ? fast_exp2(fmaf(s[nt0 * 4 + 1], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            p10 = (c0 < vis1) ? fast_exp2(fmaf(s[nt0 * 4 + 2], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            p11 = (c1 < vis1) ? fast_exp2(fmaf(s[nt0 * 4 + 3], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            q00 = (c2 < vis0) ? fast_exp2(fmaf(s[nt1 * 4 + 0], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            q01 = (c3 < vis0) ? fast_exp2(fmaf(s[nt1 * 4 + 1], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            q10 = (c2 < vis1) ? fast_exp2(fmaf(s[nt1 * 4 + 2], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            q11 = (c3 < vis1) ? fast_exp2(fmaf(s[nt1 * 4 + 3], SCALE_LOG2E, -m1_scaled)) : 0.0f;
        }
        l0_tile += (p00 + p01) + (q00 + q01);
        l1_tile += (p10 + p11) + (q10 + q11);

        p_reg[kt][0] = pack_bf16x2(p00, p01);
        p_reg[kt][1] = pack_bf16x2(p10, p11);
        p_reg[kt][2] = pack_bf16x2(q00, q01);
        p_reg[kt][3] = pack_bf16x2(q10, q11);
    }

    l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 1);
    l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 2);
    l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 1);
    l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 2);

    if (active0) l0 = l0 * alpha0 + l0_tile;
    if (active1) l1 = l1 * alpha1 + l1_tile;

    // Wait for V[t] to arrive
    if (t + 1 < n_kv_tiles) cp_async_wait<2>();
    else cp_async_wait<0>();
    __syncthreads();

    // 3. O += P @ V[t] via 8 back-to-back Hopper WGMMA m64n64k16 (RS mode, trans_b = 1)!
    wgmma_fence();
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        uint64_t dv0 = make_wgmma_desc_sw128(sV_cur               + (uint32_t)(kt * 2048));
        uint64_t dv1 = make_wgmma_desc_sw128(sV_cur + PANEL_BYTES + (uint32_t)(kt * 2048));
        wgmma_m64n64k16_rs_transb(o_lo, p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], dv0);
        wgmma_m64n64k16_rs_transb(o_hi, p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], dv1);
    }
    wgmma_commit();

    // Issue K[t+2] prefetch into stage (t+2)%3 while WGMMA P@V is executing!
    if (t + 2 < n_kv_tiles) {
        int st_k2 = (t + 2) % WGMMA_STAGES;
        uint32_t sK_nxt2 = sK_base + (uint32_t)st_k2 * KV_BYTES;
        int next2_row = (t + 2) * WGMMA_BN;
        if (!IS_MASKED && next2_row + WGMMA_BN <= lk) {
            load_kv_panel_cp_async<WGMMA_BN, 256, false>(sK_nxt2, k_seq_ptr, kv_stride, next2_row, lk, tid);
        } else {
            load_kv_panel_cp_async<WGMMA_BN, 256, true>(sK_nxt2, k_seq_ptr, kv_stride, next2_row, lk, tid);
        }
        cp_async_commit();
    }

    wgmma_wait<0>();
}

#endif // __CUDA_ARCH__ == 900

// Fallback MMA prefill tile for non-SM90 (L4/G4 verification)
template <bool IS_MASKED>
__device__ __forceinline__ void run_mma_prefill_tile_fallback(
    int t, int n_kv_tiles, int lk, int kv_stride,
    const __nv_bfloat16* __restrict__ k_seq_ptr,
    const __nv_bfloat16* __restrict__ v_seq_ptr,
    uint32_t sK0_addr, uint32_t sV0_addr,
    const uint32_t q_reg[8][4],
    float o_acc[16][4],
    float& m0, float& m1, float& l0, float& l1,
    int vis0, int vis1,
    int lane, int tid4, int tid)
{
    constexpr int BN = 64;
    constexpr uint32_t KV_BYTES = (uint32_t)(BN * HEAD_DIM * 2);
    uint32_t sK_cur = sK0_addr + ((t & 1) ? KV_BYTES : 0u);
    uint32_t sK_nxt = sK0_addr + (!(t & 1) ? KV_BYTES : 0u);
    uint32_t sV_cur = sV0_addr + ((t & 1) ? KV_BYTES : 0u);
    uint32_t sV_nxt = sV0_addr + (!(t & 1) ? KV_BYTES : 0u);

    cp_async_wait<1>();
    __syncthreads();

    if (t + 1 < n_kv_tiles) {
        int next_row = (t + 1) * BN;
        #pragma unroll
        for (int idx = tid; idx < BN * 16; idx += 256) {
            int r = idx >> 4, c = idx & 15;
            int gr = next_row + r;
            int valid = (gr < lk);
            const void* src = valid ? (k_seq_ptr + (size_t)gr * kv_stride + (c << 3)) : k_seq_ptr;
            cp_async_cg_16_zfill(sK_nxt + swz_bytes_d128(r, c), src, valid ? 16 : 0);
        }
        cp_async_commit();
    }

    float s_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) { s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.f; }
    const int k_r_lane = ((lane >> 4) << 3) + (lane & 7);
    const int k_c_lane = (lane >> 3) & 1;

    #pragma unroll
    for (int ks_i = 0; ks_i < 8; ++ks_i) {
        int kc = ks_i * 2 + k_c_lane;
        #pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
            uint32_t kb0, kb1, kb2, kb3;
            ldmatrix_x4_addr(kb0, kb1, kb2, kb3, sK_cur + swz_bytes_d128(nt * 8 + k_r_lane, kc));
            mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                              q_reg[ks_i][0], q_reg[ks_i][1], q_reg[ks_i][2], q_reg[ks_i][3], kb0, kb1,
                              s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            mma_m16n8k16_bf16(s_acc[nt+1][0], s_acc[nt+1][1], s_acc[nt+1][2], s_acc[nt+1][3],
                              q_reg[ks_i][0], q_reg[ks_i][1], q_reg[ks_i][2], q_reg[ks_i][3], kb2, kb3,
                              s_acc[nt+1][0], s_acc[nt+1][1], s_acc[nt+1][2], s_acc[nt+1][3]);
        }
    }

    const int tile_k_start = t * BN;
    bool active0 = true, active1 = true;
    if constexpr (IS_MASKED) {
        active0 = (tile_k_start < vis0);
        active1 = (tile_k_start < vis1);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = tile_k_start + nt * 8 + tid4 * 2;
            if (c0 >= vis0) s_acc[nt][0] = -INFINITY;
            if (c0 + 1 >= vis0) s_acc[nt][1] = -INFINITY;
            if (c0 >= vis1) s_acc[nt][2] = -INFINITY;
            if (c0 + 1 >= vis1) s_acc[nt][3] = -INFINITY;
        }
    }
    float mt0 = -INFINITY, mt1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

    float m0_new = active0 ? fmaxf(m0, mt0) : m0;
    float m1_new = active1 ? fmaxf(m1, mt1) : m1;
    bool ch0 = active0 && (t > 0) && (m0_new > m0);
    bool ch1 = active1 && (t > 0) && (m1_new > m1);
    float a0 = (t == 0 && active0) ? 0.f : (ch0 ? fast_exp2((m0 - m0_new) * SCALE_LOG2E) : 1.f);
    float a1 = (t == 0 && active1) ? 0.f : (ch1 ? fast_exp2((m1 - m1_new) * SCALE_LOG2E) : 1.f);
    if (active0) m0 = m0_new;
    if (active1) m1 = m1_new;
    float m0s = m0_new * SCALE_LOG2E, m1s = m1_new * SCALE_LOG2E;
    if (__any_sync(0xffffffff, ch0 || ch1)) {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            if (ch0) { o_acc[dt][0] *= a0; o_acc[dt][1] *= a0; }
            if (ch1) { o_acc[dt][2] *= a1; o_acc[dt][3] *= a1; }
        }
    }
    if (t + 1 < n_kv_tiles) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    if (t + 1 < n_kv_tiles) {
        int next_row = (t + 1) * BN;
        #pragma unroll
        for (int idx = tid; idx < BN * 16; idx += 256) {
            int r = idx >> 4, c = idx & 15;
            int gr = next_row + r;
            int valid = (gr < lk);
            const void* src = valid ? (v_seq_ptr + (size_t)gr * kv_stride + (c << 3)) : v_seq_ptr;
            cp_async_cg_16_zfill(sV_nxt + swz_bytes_d128(r, c), src, valid ? 16 : 0);
        }
        cp_async_commit();
    }
    float l0t = 0.f, l1t = 0.f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
        int c0 = tile_k_start + nt * 8 + tid4 * 2;
        float p00 = (!IS_MASKED || c0 < vis0)     ? fast_exp2(fmaf(s_acc[nt][0], SCALE_LOG2E, -m0s)) : 0.f;
        float p01 = (!IS_MASKED || c0 + 1 < vis0) ? fast_exp2(fmaf(s_acc[nt][1], SCALE_LOG2E, -m0s)) : 0.f;
        float p10 = (!IS_MASKED || c0 < vis1)     ? fast_exp2(fmaf(s_acc[nt][2], SCALE_LOG2E, -m1s)) : 0.f;
        float p11 = (!IS_MASKED || c0 + 1 < vis1) ? fast_exp2(fmaf(s_acc[nt][3], SCALE_LOG2E, -m1s)) : 0.f;
        float q00 = (!IS_MASKED || c0 + 8 < vis0) ? fast_exp2(fmaf(s_acc[nt+1][0], SCALE_LOG2E, -m0s)) : 0.f;
        float q01 = (!IS_MASKED || c0 + 9 < vis0) ? fast_exp2(fmaf(s_acc[nt+1][1], SCALE_LOG2E, -m0s)) : 0.f;
        float q10 = (!IS_MASKED || c0 + 8 < vis1) ? fast_exp2(fmaf(s_acc[nt+1][2], SCALE_LOG2E, -m1s)) : 0.f;
        float q11 = (!IS_MASKED || c0 + 9 < vis1) ? fast_exp2(fmaf(s_acc[nt+1][3], SCALE_LOG2E, -m1s)) : 0.f;
        l0t += (p00 + p01) + (q00 + q01);
        l1t += (p10 + p11) + (q10 + q11);
        uint32_t pa0 = pack_bf16x2(p00, p01), pa1 = pack_bf16x2(p10, p11);
        uint32_t pa2 = pack_bf16x2(q00, q01), pa3 = pack_bf16x2(q10, q11);
        int vr = (nt >> 1) * 16 + (lane & 15);
        #pragma unroll
        for (int dt = 0; dt < 16; dt += 2) {
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_x4_trans_addr(vb0, vb1, vb2, vb3, sV_cur + swz_bytes_d128(vr, dt + (lane >> 4)));
            mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                              pa0, pa1, pa2, pa3, vb0, vb1,
                              o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
            mma_m16n8k16_bf16(o_acc[dt+1][0], o_acc[dt+1][1], o_acc[dt+1][2], o_acc[dt+1][3],
                              pa0, pa1, pa2, pa3, vb2, vb3,
                              o_acc[dt+1][0], o_acc[dt+1][1], o_acc[dt+1][2], o_acc[dt+1][3]);
        }
    }
    l0t += __shfl_xor_sync(0xffffffff, l0t, 1); l0t += __shfl_xor_sync(0xffffffff, l0t, 2);
    l1t += __shfl_xor_sync(0xffffffff, l1t, 1); l1t += __shfl_xor_sync(0xffffffff, l1t, 2);
    if (active0) l0 = l0 * a0 + l0t;
    if (active1) l1 = l1 * a1 + l1t;
}

__global__ void __launch_bounds__(256, 1)
prefill_gqa_v3_kernel(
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
        int nt = (max_u + WGMMA_BM - 1) >> 7;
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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int seq_q = q_end - q_start;
    const int max_u = seq_q * GQA_GROUP;
    const int u_start = local_tile * WGMMA_BM;
    if (u_start >= max_u) return;

    const int h_base = hkv_idx * GQA_GROUP;
    const int q_stride = hq * HEAD_DIM;
    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* q_seq_ptr = Q + ((size_t)q_start * hq + h_base) * HEAD_DIM;
    const __nv_bfloat16* k_seq_ptr = K + ((size_t)k_start * hkv + hkv_idx) * HEAD_DIM;
    const __nv_bfloat16* v_seq_ptr = V + ((size_t)k_start * hkv + hkv_idx) * HEAD_DIM;

    extern __shared__ uint4 smem[];
    const uint32_t smem_base = smem_u32(smem);
    const int m_base = warp_id * 16;
    const int u0 = u_start + m_base + gid;
    const int u1 = u0 + 8;

    __nv_bfloat16* out_seq_base = O + ((size_t)q_start * hq + h_base) * HEAD_DIM;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    // ---- HOPPER SM90a WGMMA PATH ----
    constexpr uint32_t Q_BYTES  = (uint32_t)(WGMMA_BM * HEAD_DIM * 2);           // 32 KB
    constexpr uint32_t KV_BYTES = (uint32_t)(WGMMA_BN * HEAD_DIM * 2);           // 16 KB
    const uint32_t sQ_addr = smem_base;
    const uint32_t sK_base = sQ_addr + Q_BYTES;                                  // +32 KB
    const uint32_t sV_base = sK_base + WGMMA_STAGES * KV_BYTES;                  // +80 KB
    int* smem_vis = reinterpret_cast<int*>(
        reinterpret_cast<char*>(smem) + Q_BYTES + 2 * WGMMA_STAGES * KV_BYTES);  // +128 KB

    // Load Q[128, 128] into [2, 128, 64] 128B-swizzled Panel Layout
    if (u_start + WGMMA_BM <= max_u) {
        #pragma unroll
        for (int idx = tid; idx < WGMMA_BM * 16; idx += 256) {
            int r = idx >> 4;
            int c = idx & 15;
            int q_loc, hr;
            divmod6(u_start + r, q_loc, hr);
            const void* src = q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3);
            cp_async_ca_16_full(sQ_addr + panel_swz128_bytes<WGMMA_BM>(r, c), src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < WGMMA_BM * 16; idx += 256) {
            int r = idx >> 4;
            int c = idx & 15;
            int u = u_start + r;
            int valid = (u < max_u);
            int q_loc = 0, hr = 0;
            if (valid) divmod6(u, q_loc, hr);
            const void* src = valid
                ? (q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3))
                : q_seq_ptr;
            cp_async_ca_16_zfill(sQ_addr + panel_swz128_bytes<WGMMA_BM>(r, c), src, valid ? 16 : 0);
        }
    }
    cp_async_commit();

    if (tid < WGMMA_BM) {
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

    cp_async_wait<0>();
    __syncthreads();

    int my_max = 0, my_min = lk;
    if (tid < WGMMA_BM) {
        int v = smem_vis[tid];
        my_max = v;
        if (u_start + tid < max_u) my_min = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_max = max(my_max, __shfl_xor_sync(0xffffffff, my_max, off));
        my_min = min(my_min, __shfl_xor_sync(0xffffffff, my_min, off));
    }
    int* smem_mm = smem_vis + WGMMA_BM;
    if (lane == 0 && warp_id < 4) {
        smem_mm[warp_id] = my_max;
        smem_mm[4 + warp_id] = my_min;
    }
    __syncthreads();

    int max_vis = max(max(smem_mm[0], smem_mm[1]), max(smem_mm[2], smem_mm[3]));
    int min_vis = min(min(smem_mm[4], smem_mm[5]), min(smem_mm[6], smem_mm[7]));
    const int vis0 = smem_vis[m_base + gid];
    const int vis1 = smem_vis[m_base + gid + 8];

    if (max_vis == 0) {
        if (u0 < max_u) {
            int q0_loc, hr0;
            divmod6(u0, q0_loc, hr0);
            uint32_t* dst0 = reinterpret_cast<uint32_t*>(
                out_seq_base + (size_t)q0_loc * q_stride + (size_t)hr0 * HEAD_DIM);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) dst0[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + q0_loc) * hq + h_base + hr0] = -INFINITY;
        }
        if (u1 < max_u) {
            int q1_loc, hr1;
            divmod6(u1, q1_loc, hr1);
            uint32_t* dst1 = reinterpret_cast<uint32_t*>(
                out_seq_base + (size_t)q1_loc * q_stride + (size_t)hr1 * HEAD_DIM);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) dst1[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + q1_loc) * hq + h_base + hr1] = -INFINITY;
        }
        return;
    }

    const int n_kv_tiles = (max_vis + WGMMA_BN - 1) >> 6;
    const int n_full_tiles = min_vis >> 6;

    // Preload K[0], V[0], and (if n_kv_tiles > 1) K[1]!
    if (WGMMA_BN <= lk) {
        load_kv_panel_cp_async<WGMMA_BN, 256, false>(sK_base, k_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
        load_kv_panel_cp_async<WGMMA_BN, 256, false>(sV_base, v_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
    } else {
        load_kv_panel_cp_async<WGMMA_BN, 256, true>(sK_base, k_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
        load_kv_panel_cp_async<WGMMA_BN, 256, true>(sV_base, v_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
    }
    if (n_kv_tiles > 1) {
        if (2 * WGMMA_BN <= lk) {
            load_kv_panel_cp_async<WGMMA_BN, 256, false>(sK_base + KV_BYTES, k_seq_ptr, kv_stride, WGMMA_BN, lk, tid);
        } else {
            load_kv_panel_cp_async<WGMMA_BN, 256, true>(sK_base + KV_BYTES, k_seq_ptr, kv_stride, WGMMA_BN, lk, tid);
        }
        cp_async_commit();
    }

    const int wg = tid >> 7; // 0 or 1
    const uint32_t sQ_wg_p0 = sQ_addr + (uint32_t)(wg * 64 * 128);
    const uint32_t sQ_wg_p1 = sQ_addr + (uint32_t)(WGMMA_BM * 128 + wg * 64 * 128);

    float o_lo[32], o_hi[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { o_lo[i] = 0.0f; o_hi[i] = 0.0f; }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (int t = 0; t < n_full_tiles; ++t) {
        run_wgmma_kv_tile<false>(
            t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
            sQ_wg_p0, sQ_wg_p1, sK_base, sV_base,
            o_lo, o_hi, m0, m1, l0, l1, vis0, vis1, tid4, tid);
    }
    for (int t = n_full_tiles; t < n_kv_tiles; ++t) {
        run_wgmma_kv_tile<true>(
            t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
            sQ_wg_p0, sQ_wg_p1, sK_base, sV_base,
            o_lo, o_hi, m0, m1, l0, l1, vis0, vis1, tid4, tid);
    }

    if (u0 < max_u) {
        int q0_loc, hr0;
        divmod6(u0, q0_loc, hr0);
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(
            out_seq_base + (size_t)q0_loc * q_stride + (size_t)hr0 * HEAD_DIM);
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
                LSE[(size_t)(q_start + q0_loc) * hq + h_base + hr0] =
                    canon_zero(m0 * ATTN_SCALE + logf(l0));
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) dst0[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + q0_loc) * hq + h_base + hr0] = -INFINITY;
        }
    }

    if (u1 < max_u) {
        int q1_loc, hr1;
        divmod6(u1, q1_loc, hr1);
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(
            out_seq_base + (size_t)q1_loc * q_stride + (size_t)hr1 * HEAD_DIM);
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
                LSE[(size_t)(q_start + q1_loc) * hq + h_base + hr1] =
                    canon_zero(m1 * ATTN_SCALE + logf(l1));
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) dst1[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + q1_loc) * hq + h_base + hr1] = -INFINITY;
        }
    }

#else
    // ---- FALLBACK MMA PATH (for non-SM90 verification on L4/G4) ----
    constexpr uint32_t KV_BYTES = (uint32_t)(64 * HEAD_DIM * 2); // 16 KB
    const uint32_t sQ_addr = smem_base;
    const uint32_t sK0_addr = smem_base;
    const uint32_t sV0_addr = smem_base + 2u * KV_BYTES;
    int* smem_vis = reinterpret_cast<int*>(reinterpret_cast<char*>(smem) + 4u * KV_BYTES);

    #pragma unroll
    for (int idx = tid; idx < WGMMA_BM * 16; idx += 256) {
        int r = idx >> 4, c = idx & 15;
        int u = u_start + r;
        int valid = (u < max_u);
        int q_loc = 0, hr = 0;
        if (valid) divmod6(u, q_loc, hr);
        const void* src = valid ? (q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3)) : q_seq_ptr;
        cp_async_ca_16_zfill(sQ_addr + swz_bytes_d128(r, c), src, valid ? 16 : 0);
    }
    cp_async_commit();
    if (tid < WGMMA_BM) {
        int u = u_start + tid, vlen = 0;
        if (u < max_u) {
            int q_loc, hr; divmod6(u, q_loc, hr);
            int lim = q_pos[q_start + q_loc] + 1;
            if (lim > lk) lim = lk;
            if (lim > 0) vlen = lim;
        }
        smem_vis[tid] = vlen;
    }
    cp_async_wait<0>();
    __syncthreads();

    int my_max = 0, my_min = lk;
    if (tid < WGMMA_BM) {
        my_max = smem_vis[tid];
        if (u_start + tid < max_u) my_min = smem_vis[tid];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_max = max(my_max, __shfl_xor_sync(0xffffffff, my_max, off));
        my_min = min(my_min, __shfl_xor_sync(0xffffffff, my_min, off));
    }
    int* smem_mm = smem_vis + WGMMA_BM;
    if (lane == 0 && warp_id < 4) { smem_mm[warp_id] = my_max; smem_mm[4 + warp_id] = my_min; }

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks_i = 0; ks_i < 8; ++ks_i) {
        ldmatrix_x4_addr(q_reg[ks_i][0], q_reg[ks_i][1], q_reg[ks_i][2], q_reg[ks_i][3],
                         sQ_addr + swz_bytes_d128(m_base + (lane & 15), ks_i * 2 + (lane >> 4)));
    }
    __syncthreads();

    int max_vis = max(max(smem_mm[0], smem_mm[1]), max(smem_mm[2], smem_mm[3]));
    int min_vis = min(min(smem_mm[4], smem_mm[5]), min(smem_mm[6], smem_mm[7]));
    const int vis0 = smem_vis[m_base + gid];
    const int vis1 = smem_vis[m_base + gid + 8];
    if (max_vis == 0) {
        if (u0 < max_u) {
            int ql, hr; divmod6(u0, ql, hr);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
            for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
        }
        if (u1 < max_u) {
            int ql, hr; divmod6(u1, ql, hr);
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
            for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
        }
        return;
    }

    const int n_kv_tiles = (max_vis + 63) >> 6;
    const int n_full_tiles = min_vis >> 6;
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        int r = idx >> 4, c = idx & 15;
        int valid = (r < lk);
        cp_async_cg_16_zfill(sK0_addr + swz_bytes_d128(r, c), valid ? (k_seq_ptr + (size_t)r * kv_stride + (c << 3)) : k_seq_ptr, valid ? 16 : 0);
    }
    cp_async_commit();
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        int r = idx >> 4, c = idx & 15;
        int valid = (r < lk);
        cp_async_cg_16_zfill(sV0_addr + swz_bytes_d128(r, c), valid ? (v_seq_ptr + (size_t)r * kv_stride + (c << 3)) : v_seq_ptr, valid ? 16 : 0);
    }
    cp_async_commit();

    float o_acc[16][4];
    for (int dt = 0; dt < 16; ++dt) o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    for (int t = 0; t < n_full_tiles; ++t) {
        run_mma_prefill_tile_fallback<false>(t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
                                             sK0_addr, sV0_addr, q_reg, o_acc, m0, m1, l0, l1, vis0, vis1, lane, tid4, tid);
    }
    for (int t = n_full_tiles; t < n_kv_tiles; ++t) {
        run_mma_prefill_tile_fallback<true>(t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
                                            sK0_addr, sV0_addr, q_reg, o_acc, m0, m1, l0, l1, vis0, vis1, lane, tid4, tid);
    }
    if (u0 < max_u) {
        int ql, hr; divmod6(u0, ql, hr);
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
        if (vis0 > 0) {
            float il = 1.f / l0;
            for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = pack_bf16x2(canon_zero(o_acc[dt][0]*il), canon_zero(o_acc[dt][1]*il));
            if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = canon_zero(m0 * ATTN_SCALE + logf(l0));
        } else {
            for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
        }
    }
    if (u1 < max_u) {
        int ql, hr; divmod6(u1, ql, hr);
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_seq_base + (size_t)ql * q_stride + (size_t)hr * HEAD_DIM);
        if (vis1 > 0) {
            float il = 1.f / l1;
            for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = pack_bf16x2(canon_zero(o_acc[dt][2]*il), canon_zero(o_acc[dt][3]*il));
            if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = canon_zero(m1 * ATTN_SCALE + logf(l1));
        } else {
            for (int dt = 0; dt < 16; ++dt) dst[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)(q_start + ql) * hq + h_base + hr] = -INFINITY;
        }
    }
#endif
}

// ============================================================================
// DECODE KERNEL v3 (is_decode == 1)
// Upgraded Tensor-Core Split-KV (4 CTAs/SM on H20 = 312 CTAs/wave!)
// - 4 warps (128 threads), DECODE_BN = 64, 3-buffer SMEM (48 KB: sK0, sK1, sV0 -> 4 CTAs/SM!)
// - Staggered K/V cp.async (Q@K^T overlaps V load & K_next prefetch!)
// - Bounds-check-free interior cp.async, double-buffered ldmatrix, skip unchanged o_acc rescale
// - Wave-aligned split sizes for H20's 78 SMs (39*8=312 for 64K, 32*8=256<=312 for 8K)
// - Deterministic single-kernel last-CTA reduction in fixed split order, ZERO CPU sync!
// ============================================================================
constexpr int DECODE_BN = 64;

__device__ __host__ __forceinline__ int get_decode_split_size(int vis) {
    if (vis <= 128) return 128;      // 1 split (direct write, zero atomic/ws!)
    if (vis <= 512) return 128;      // KV=512 -> 4 splits (B=2 -> 64 CTAs, tiny 4-split reduce)
    if (vis <= 2048) return 128;     // KV=2048 -> 16 splits
    if (vis <= 4096) return 256;     // KV=4096 -> 16 splits
    if (vis <= 8192) return 256;     // KV=8192 -> 32 splits * 8 = 256 CTAs <= 312 (1 wave on H20!)
    if (vis <= 16384) return 512;    // KV=16384 -> 32 splits (1 wave!)
    if (vis <= 32768) return 896;    // KV=32768 -> 37 splits * 8 = 296 CTAs <= 312 (1 wave!)
    return 1696;                     // KV=65536 -> 39 splits * 8 = 312 CTAs = EXACT 4*78 SMs!
}

template <bool CHECK_BOUNDS>
__device__ __forceinline__ void load_decode_kv_async(
    uint32_t smem_addr,
    const __nv_bfloat16* __restrict__ gmem_base,
    int kv_stride,
    int start_row,
    int max_rows,
    int tid)
{
    constexpr int TOTAL_CHUNKS = DECODE_BN * 16; // 1024 uint4s across 128 threads = 8/thread
    if constexpr (!CHECK_BOUNDS) {
        const __nv_bfloat16* base = gmem_base + (size_t)start_row * kv_stride;
        #pragma unroll 4
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            cp_async_cg_16_full(smem_addr + swz_bytes_d128(r, c),
                                base + (size_t)r * kv_stride + (c << 3));
        }
    } else {
        #pragma unroll 4
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gr = start_row + r;
            int valid = (gr < max_rows);
            const void* src = valid ? (gmem_base + (size_t)gr * kv_stride + (c << 3)) : gmem_base;
            cp_async_cg_16_zfill(smem_addr + swz_bytes_d128(r, c), src, valid ? 16 : 0);
        }
    }
}

__global__ void __launch_bounds__(128, 3)
decode_gqa_v3_kernel(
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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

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

    // 3-buffer SMEM (48 KB): sK0 (16 KB), sK1 (16 KB), sV0 (16 KB) -> 4 CTAs/SM on H20!
    extern __shared__ uint4 smem[];
    constexpr uint32_t KV_BYTES = (uint32_t)(DECODE_BN * HEAD_DIM * 2); // 16 KB
    const uint32_t sK0_addr = smem_u32(smem);
    const uint32_t sK1_addr = sK0_addr + KV_BYTES;
    const uint32_t sV0_addr = sK1_addr + KV_BYTES;

    // Load Q[6, 128] into half-registers (16 uint32 regs)
    uint32_t q_r0[8], q_r2[8];
    const __nv_bfloat16* q_head_ptr = (gid < GQA_GROUP)
        ? (Q + ((size_t)q_row * hq + hkv_idx * GQA_GROUP + gid) * HEAD_DIM)
        : nullptr;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int d0 = kt * 16 + tid4 * 2;
        q_r0[kt] = (gid < GQA_GROUP) ? *reinterpret_cast<const uint32_t*>(q_head_ptr + d0) : 0u;
        q_r2[kt] = (gid < GQA_GROUP) ? *reinterpret_cast<const uint32_t*>(q_head_ptr + d0 + 8) : 0u;
    }

    float o_acc[16][2];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; }
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* K_base = K + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;
    const __nv_bfloat16* V_base = V + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;

    const int split_len = split_end - split_start;
    const int num_steps = (split_len + DECODE_BN - 1) >> 6;

    const int k_r_off = warp_id * 16 + ((lane >> 4) << 3) + (lane & 7);
    const int k_c_off = (lane >> 3) & 1;
    const int v_r_off = warp_id * 16 + (lane & 15);
    const int v_c_off = lane >> 4;

    // Preload K[0] and V[0] in separate commit groups!
    if (split_start + DECODE_BN <= split_end) {
        load_decode_kv_async<false>(sK0_addr, K_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
        load_decode_kv_async<false>(sV0_addr, V_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
    } else {
        load_decode_kv_async<true>(sK0_addr, K_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
        load_decode_kv_async<true>(sV0_addr, V_base, kv_stride, split_start, split_end, tid);
        cp_async_commit();
    }

    for (int step = 0; step < num_steps; ++step) {
        uint32_t sK_cur = (step & 1) ? sK1_addr : sK0_addr;
        uint32_t sK_nxt = (step & 1) ? sK0_addr : sK1_addr;

        // Wait for K[step] (V[step] still in flight!)
        cp_async_wait<1>();
        __syncthreads();

        // Prefetch K[step+1] into alternate K buffer
        if (step + 1 < num_steps) {
            int next_k = split_start + (step + 1) * DECODE_BN;
            if (next_k + DECODE_BN <= split_end) {
                load_decode_kv_async<false>(sK_nxt, K_base, kv_stride, next_k, split_end, tid);
            } else {
                load_decode_kv_async<true>(sK_nxt, K_base, kv_stride, next_k, split_end, tid);
            }
            cp_async_commit();
        }

        const int warp_k_start = split_start + step * DECODE_BN + warp_id * 16;
        const bool warp_active = (warp_k_start < split_end);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float dummy0 = 0.0f, dummy1 = 0.0f;

        if (warp_active) {
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4_addr(kb0, kb1, kb2, kb3,
                                 sK_cur + swz_bytes_d128(k_r_off, kt * 2 + k_c_off));
                mma_m16n8k16_bf16(s0, s1, dummy0, dummy1, q_r0[kt], 0u, q_r2[kt], 0u, kb0, kb1, s0, s1, 0.f, 0.f);
                mma_m16n8k16_bf16(s2, s3, dummy0, dummy1, q_r0[kt], 0u, q_r2[kt], 0u, kb2, kb3, s2, s3, 0.f, 0.f);
            }
        }

        uint32_t pa0 = 0u, pa2 = 0u;
        if (warp_active) {
            int j0 = warp_k_start + tid4 * 2;
            int j1 = j0 + 1;
            int j2 = j0 + 8;
            int j3 = j2 + 1;

            if (j0 >= split_end) s0 = -INFINITY;
            if (j1 >= split_end) s1 = -INFINITY;
            if (j2 >= split_end) s2 = -INFINITY;
            if (j3 >= split_end) s3 = -INFINITY;

            float mt = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, 2));

            float m_new = fmaxf(m_cur, mt);
            bool changed = (step > 0) && (m_new > m_cur);
            float alpha = (step == 0) ? 0.0f : (changed ? fast_exp2((m_cur - m_new) * SCALE_LOG2E) : 1.0f);
            m_cur = m_new;
            float m_scaled = m_new * SCALE_LOG2E;

            float p0 = (j0 < split_end) ? fast_exp2(fmaf(s0, SCALE_LOG2E, -m_scaled)) : 0.0f;
            float p1 = (j1 < split_end) ? fast_exp2(fmaf(s1, SCALE_LOG2E, -m_scaled)) : 0.0f;
            float p2 = (j2 < split_end) ? fast_exp2(fmaf(s2, SCALE_LOG2E, -m_scaled)) : 0.0f;
            float p3 = (j3 < split_end) ? fast_exp2(fmaf(s3, SCALE_LOG2E, -m_scaled)) : 0.0f;

            float lt = (p0 + p1) + (p2 + p3);
            lt += __shfl_xor_sync(0xffffffff, lt, 1);
            lt += __shfl_xor_sync(0xffffffff, lt, 2);
            l_cur = l_cur * alpha + lt;

            if (__any_sync(0xffffffff, changed)) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (changed) { o_acc[dt][0] *= alpha; o_acc[dt][1] *= alpha; }
                }
            }
            pa0 = pack_bf16x2(p0, p1);
            pa2 = pack_bf16x2(p2, p3);
        }

        // Wait for V[step] to arrive
        if (step + 1 < num_steps) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int dt = 0; dt < 16; dt += 2) {
                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans_addr(vb0, vb1, vb2, vb3,
                                       sV0_addr + swz_bytes_d128(v_r_off, dt + v_c_off));
                mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], dummy0, dummy1,
                                  pa0, 0u, pa2, 0u, vb0, vb1, o_acc[dt][0], o_acc[dt][1], 0.f, 0.f);
                mma_m16n8k16_bf16(o_acc[dt + 1][0], o_acc[dt + 1][1], dummy0, dummy1,
                                  pa0, 0u, pa2, 0u, vb2, vb3, o_acc[dt + 1][0], o_acc[dt + 1][1], 0.f, 0.f);
            }
        }

        // Wait for warps to finish reading sV0, then prefetch V[step+1] into sV0!
        if (step + 1 < num_steps) {
            __syncthreads();
            int next_k = split_start + (step + 1) * DECODE_BN;
            if (next_k + DECODE_BN <= split_end) {
                load_decode_kv_async<false>(sV0_addr, V_base, kv_stride, next_k, split_end, tid);
            } else {
                load_decode_kv_async<true>(sV0_addr, V_base, kv_stride, next_k, split_end, tid);
            }
            cp_async_commit();
        }
    }

    // ---- Cross-warp reduction inside CTA (strictly fixed order w = 0..3) ----
    __syncthreads();
    float* smem_wO = reinterpret_cast<float*>(smem);
    float* smem_wm = smem_wO + 4 * GQA_GROUP * HEAD_DIM;
    float* smem_wl = smem_wm + 4 * GQA_GROUP;

    if (gid < GQA_GROUP) {
        if (tid4 == 0) {
            smem_wm[warp_id * GQA_GROUP + gid] = m_cur;
            smem_wl[warp_id * GQA_GROUP + gid] = l_cur;
        }
        float* dst_o = smem_wO + (warp_id * GQA_GROUP + gid) * HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst_o[dt * 8 + tid4 * 2 + 0] = o_acc[dt][0];
            dst_o[dt * 8 + tid4 * 2 + 1] = o_acc[dt][1];
        }
    }
    __syncthreads();

    float split_m[GQA_GROUP], split_l[GQA_GROUP], split_o[GQA_GROUP];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        float mg = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float mw = smem_wm[w * GQA_GROUP + g];
            if (mw > mg) mg = mw;
        }
        float lg = 0.0f, og = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lw = smem_wl[w * GQA_GROUP + g];
            if (lw > 0.0f) {
                float scale_w = fast_exp2((smem_wm[w * GQA_GROUP + g] - mg) * SCALE_LOG2E);
                lg = fmaf(lw, scale_w, lg);
                og = fmaf(smem_wO[(w * GQA_GROUP + g) * HEAD_DIM + tid], scale_w, og);
            }
        }
        split_m[g] = mg;
        split_l[g] = lg;
        split_o[g] = og;
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int h = hkv_idx * GQA_GROUP + g;
            float inv_l = 1.0f / split_l[g];
            O[((size_t)q_row * hq + h) * HEAD_DIM + tid] =
                __float2bfloat16_rn(canon_zero(split_o[g] * inv_l));
            if (tid == 0) {
                LSE[(size_t)q_row * hq + h] = canon_zero(split_m[g] * ATTN_SCALE + logf(split_l[g]));
            }
        }
        return;
    }

    const int slot = slot_req * MAX_HKV + hkv_idx;
    const size_t bm = ((size_t)slot * MAX_SPLITS + split_id) * GQA_GROUP;
    const size_t bo = bm * HEAD_DIM;

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) ws_O[bo + g * HEAD_DIM + tid] = split_o[g];
    if (tid < GQA_GROUP) {
        ws_m[bm + tid] = split_m[tid];
        ws_l[bm + tid] = split_l[tid];
    }

    __syncthreads();
    int* is_last_flag = reinterpret_cast<int*>(smem_wl + 4 * GQA_GROUP);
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
}

struct Workspace {
    float* ws_O = nullptr;
    float* ws_m = nullptr;
    float* ws_l = nullptr;
    int* ws_counters = nullptr;
    int max_smem = 0;
    int cc_major = 0;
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

        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);

        int prefill_smem = (cc_major == 9)
            ? (WGMMA_BM * HEAD_DIM * 2 + 2 * WGMMA_STAGES * WGMMA_BN * HEAD_DIM * 2 + 576)
            : (4 * 64 * HEAD_DIM * 2 + 576);
        int decode_smem = 3 * DECODE_BN * HEAD_DIM * 2;
        cudaFuncSetAttribute(prefill_gqa_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, prefill_smem);
        cudaFuncSetAttribute(decode_gqa_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, decode_smem);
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

    // 1. Launch Upgraded Tensor-Core Decode kernel (4 CTAs/SM = 312 CTAs/wave on H20!)
    int max_dec_splits = (total_k >> 7) + batch;
    int cap_dec_splits = batch * 40;
    if (max_dec_splits > cap_dec_splits) max_dec_splits = cap_dec_splits;
    if (max_dec_splits < 1) max_dec_splits = 1;

    int decode_smem = 3 * DECODE_BN * HEAD_DIM * 2; // 48 KB
    decode_gqa_v3_kernel<<<dim3(hkv, max_dec_splits), 128, decode_smem>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        g_ws.ws_O, g_ws.ws_m, g_ws.ws_l, g_ws.ws_counters,
        batch, hq, hkv);

    // 2. Launch Hopper WGMMA Prefill kernel (SM90a) / fallback MMA (non-SM90)
    int max_pref_tiles = ((total_q * GQA_GROUP + WGMMA_BM - 1) >> 7) + batch;
    int swz_tiles = 0;
    dim3 pgrid;
    if (batch == 1 && max_pref_tiles >= 16) {
        swz_tiles = 8;
        int num_grps = (max_pref_tiles + swz_tiles - 1) / swz_tiles;
        pgrid = dim3(swz_tiles, hkv, num_grps);
    } else {
        pgrid = dim3(hkv, max_pref_tiles);
    }

    int prefill_smem = (g_ws.cc_major == 9)
        ? (WGMMA_BM * HEAD_DIM * 2 + 2 * WGMMA_STAGES * WGMMA_BN * HEAD_DIM * 2 + 576)
        : (4 * 64 * HEAD_DIM * 2 + 576);
    prefill_gqa_v3_kernel<<<pgrid, 256, prefill_smem>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        batch, hq, hkv, swz_tiles);
}
