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
// Hopper sm_90a WGMMA Helpers (128B Swizzle Strip Layout)
// ============================================================================
// Each tile [ROWS, D] is stored as (D/64) vertical strips of [ROWS, 64] BF16.
// Within each strip [ROWS, 64] (128 bytes per row), chunk c in 0..7 of row r
// sits at byte offset: r * 128 + ((c ^ (r & 7)) * 16).
// Every 8 rows form an exact 1024-byte 128B-swizzle atom (SBO = 1024 bytes).
// All tile bases are multiples of 1024 bytes -> base_offset_ = 0!

template <int ROWS>
__device__ __forceinline__ uint32_t strip_swz_bytes(int row, int col_chunk) {
    int strip = col_chunk >> 3;        // 0 .. D/64 - 1
    int c8    = col_chunk & 7;         // 0 .. 7
    int swz_c = c8 ^ (row & 7);
    return (uint32_t)(((strip * ROWS + row) << 7) + (swz_c << 4));
}

__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(uint32_t smem_addr) {
    // start_address = (smem_addr >> 4) & 0x3FFF
    // LBO = 16 bytes -> (16 >> 4) = 1 at bits 16..29
    // SBO = 1024 bytes -> (1024 >> 4) = 64 at bits 32..45
    // base_offset = 0 at bits 49..51
    // layout_type = 1 (128B swizzle) at bits 62..63
    uint64_t desc = (uint64_t)((smem_addr >> 4) & 0x3FFF);
    desc |= (uint64_t(1) << 16);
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

// SS mode: m64n8k16 (for Q @ K_sink^T, 8 sink keys!)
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

// SS mode: m64n32k16 (for D=64 BN=32 Q @ K^T)
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n32k16(
    float d[4][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

// SS mode: m64n64k16 (for Q @ K^T with BN=64 or 2x for BN=128)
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

// RS mode: m64n64k16 with trans_b=1 (MN-major V strip [BN, 64]!)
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
// KV Tile Step using Hopper WGMMA (SS for Q@K^T, RS for P@V)
// ============================================================================

template <int D, int BM, int BN, int BUF_MODE, bool IS_MASKED>
__device__ __forceinline__ void run_kv_tile_wgmma(
    int t, int n_kv_tiles, int lk, int kv_stride,
    const __nv_bfloat16* __restrict__ k_seq_ptr,
    const __nv_bfloat16* __restrict__ v_seq_ptr,
    uint32_t sQ_wg_addr, // sQ base + wg_id * 64 * 128
    uint32_t sK0_addr, uint32_t sV0_addr,
    float o_acc[D / 64][8][4],
    float& m0, float& m1, float& l0, float& l1,
    float scale_log2, int lim0, int lim1,
    int tid_in_grp, int tid)
{
    constexpr int NUM_THREADS = (BM / 64) * 128;
    constexpr int D_STRIPS = D / 64;
    constexpr int N_TILES = BN / 8;
    constexpr uint32_t KV_TILE_BYTES = (uint32_t)(BN * D * 2);
    constexpr uint32_t Q_STRIP_BYTES = (uint32_t)(BM * 128);
    constexpr uint32_t K_STRIP_BYTES = (uint32_t)(BN * 128);

    uint32_t sK_cur = sK0_addr + ((BUF_MODE >= 3 && (t & 1)) ? KV_TILE_BYTES : 0u);
    uint32_t sK_nxt = sK0_addr + ((BUF_MODE >= 3 && !(t & 1)) ? KV_TILE_BYTES : 0u);
    uint32_t sV_cur = sV0_addr + ((BUF_MODE == 4 && (t & 1)) ? KV_TILE_BYTES : 0u);
    uint32_t sV_nxt = sV0_addr + ((BUF_MODE == 4 && !(t & 1)) ? KV_TILE_BYTES : 0u);

    // Wait for K[t]
    cp_async_wait<1>();
    __syncthreads();

    if constexpr (BUF_MODE >= 3) {
        if (t + 1 < n_kv_tiles) {
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sK_nxt, k_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sK_nxt, k_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }

    // 1. S = Q @ K[t]^T via Hopper WGMMA (SS mode, 128B swizzle)
    float s_acc[N_TILES][4];
    wgmma_fence();
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES;
        uint32_t k_s = sK_cur     + (uint32_t)ds * K_STRIP_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t desc_a = make_wgmma_desc_sw128(q_s + (uint32_t)(ks * 32));
            if constexpr (BN == 32) {
                uint64_t desc_b = make_wgmma_desc_sw128(k_s + (uint32_t)(ks * 32));
                if (ds == 0 && ks == 0) wgmma_ss_m64n32k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n32k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 64) {
                uint64_t desc_b = make_wgmma_desc_sw128(k_s + (uint32_t)(ks * 32));
                if (ds == 0 && ks == 0) wgmma_ss_m64n64k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n64k16<1>(s_acc, desc_a, desc_b);
            } else { // BN == 128: two m64n64k16 tiles (n=0..63, n=64..127)
                uint64_t desc_b0 = make_wgmma_desc_sw128(k_s + (uint32_t)(ks * 32));
                uint64_t desc_b1 = make_wgmma_desc_sw128(k_s + 64u * 128u + (uint32_t)(ks * 32));
                if (ds == 0 && ks == 0) {
                    wgmma_ss_m64n64k16<0>(reinterpret_cast<float(&)[8][4]>(s_acc[0]), desc_a, desc_b0);
                    wgmma_ss_m64n64k16<0>(reinterpret_cast<float(&)[8][4]>(s_acc[8]), desc_a, desc_b1);
                } else {
                    wgmma_ss_m64n64k16<1>(reinterpret_cast<float(&)[8][4]>(s_acc[0]), desc_a, desc_b0);
                    wgmma_ss_m64n64k16<1>(reinterpret_cast<float(&)[8][4]>(s_acc[8]), desc_a, desc_b1);
                }
            }
        }
    }
    wgmma_commit();
    wgmma_wait<0>();

    if constexpr (BUF_MODE == 2) {
        if (t + 1 < n_kv_tiles) {
            __syncthreads();
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sK0_addr, k_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sK0_addr, k_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }

    // 2. Causal mask (boundary tiles only)
    if constexpr (IS_MASKED) {
        const int k_base = t * BN;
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

    // 3. Online softmax
    float m0_new = m0;
    float m1_new = m1;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        m0_new = fmaxf(m0_new, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        m1_new = fmaxf(m1_new, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 1));
    m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 2));
    m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 1));
    m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 2));

    bool changed0 = (m0_new > m0);
    bool changed1 = (m1_new > m1);
    float alpha0 = changed0 ? fast_exp2((m0 - m0_new) * scale_log2) : 1.0f;
    float alpha1 = changed1 ? fast_exp2((m1 - m1_new) * scale_log2) : 1.0f;
    m0 = m0_new;
    m1 = m1_new;
    float m0_scaled = m0 * scale_log2;
    float m1_scaled = m1 * scale_log2;

    if (__any_sync(0xffffffff, changed0 || changed1)) {
        #pragma unroll
        for (int ds = 0; ds < D_STRIPS; ++ds) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[ds][dt][0] *= alpha0;
                o_acc[ds][dt][1] *= alpha0;
                o_acc[ds][dt][2] *= alpha1;
                o_acc[ds][dt][3] *= alpha1;
            }
        }
    }

    uint32_t p_reg[N_TILES / 2][4];
    float l0_tile = 0.0f;
    float l1_tile = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt += 2) {
        float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_scaled));
        float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_scaled));
        float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_scaled));
        float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_scaled));

        float q00 = fast_exp2(fmaf(s_acc[nt + 1][0], scale_log2, -m0_scaled));
        float q01 = fast_exp2(fmaf(s_acc[nt + 1][1], scale_log2, -m0_scaled));
        float q10 = fast_exp2(fmaf(s_acc[nt + 1][2], scale_log2, -m1_scaled));
        float q11 = fast_exp2(fmaf(s_acc[nt + 1][3], scale_log2, -m1_scaled));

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

    // Wait for V[t]
    if (t + 1 < n_kv_tiles) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    if constexpr (BUF_MODE == 4) {
        if (t + 1 < n_kv_tiles) {
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }

    // 4. O += P @ V[t] via Hopper WGMMA (RS mode, MN-major 128B swizzle!)
    wgmma_fence();
    #pragma unroll
    for (int nt_pair = 0; nt_pair < N_TILES / 2; ++nt_pair) {
        uint32_t pa0 = p_reg[nt_pair][0];
        uint32_t pa1 = p_reg[nt_pair][1];
        uint32_t pa2 = p_reg[nt_pair][2];
        uint32_t pa3 = p_reg[nt_pair][3];
        uint32_t k_off_bytes = (uint32_t)(nt_pair * 16 * 128);
        #pragma unroll
        for (int ds = 0; ds < D_STRIPS; ++ds) {
            uint64_t desc_v = make_wgmma_desc_sw128(sV_cur + (uint32_t)ds * K_STRIP_BYTES + k_off_bytes);
            wgmma_rs_m64n64k16_tnspB(o_acc[ds], pa0, pa1, pa2, pa3, desc_v);
        }
    }
    wgmma_commit();
    wgmma_wait<0>();

    if constexpr (BUF_MODE <= 3) {
        if (t + 1 < n_kv_tiles) {
            __syncthreads();
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, false>(sV0_addr, v_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_strip_cp_async<D, BN, NUM_THREADS, true, true>(sV0_addr, v_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }
}

template <int D, int BM, int BN, bool OVERLAP_INIT, int BUF_MODE, int FIXED_GROUP, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM / 64) * 128, MIN_BLOCKS)
sink_flash_attn_wgmma_kernel(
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
    constexpr uint32_t Q_BYTES       = (uint32_t)(BM * D * 2);
    constexpr uint32_t SINK_BYTES    = (uint32_t)(8 * D * 2);
    constexpr uint32_t KV_TILE_BYTES = (uint32_t)(BN * D * 2);
    constexpr uint32_t Q_STRIP_BYTES = (uint32_t)(BM * 128);
    constexpr uint32_t SINK_STRIP_BYTES = 8u * 128u; // 1024 bytes per strip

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
    const int wg_id = tid >> 7;         // 0 or 1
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
    const uint32_t sV0_addr   = sK0_addr + ((BUF_MODE >= 3) ? (2u * KV_TILE_BYTES) : KV_TILE_BYTES);

    // Warpgroup wg_id reads rows [wg_id*64 .. wg_id*64+63] of each Q strip!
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

    // 2. Compute 8 sink logits via Hopper WGMMA m64n8k16 (SS mode)
    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s  = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES;
        uint32_t sk_s = sSink_addr + (uint32_t)ds * SINK_STRIP_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t desc_a = make_wgmma_desc_sw128(q_s  + (uint32_t)(ks * 32));
            uint64_t desc_b = make_wgmma_desc_sw128(sk_s + (uint32_t)(ks * 32));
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

    float o_acc[D_STRIPS][8][4];
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[ds][dt][0] = 0.0f;
            o_acc[ds][dt][1] = 0.0f;
            o_acc[ds][dt][2] = 0.0f;
            o_acc[ds][dt][3] = 0.0f;
        }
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

        for (int t = 0; t < n_full_tiles; ++t) {
            run_kv_tile_wgmma<D, BM, BN, BUF_MODE, false>(
                t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
                sQ_wg_addr, sK0_addr, sV0_addr, o_acc,
                m0, m1, l0, l1, scale_log2, lim0, lim1, tid_in_grp, tid);
        }
        for (int t = n_full_tiles; t < n_kv_tiles; ++t) {
            run_kv_tile_wgmma<D, BM, BN, BUF_MODE, true>(
                t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
                sQ_wg_addr, sK0_addr, sV0_addr, o_acc,
                m0, m1, l0, l1, scale_log2, lim0, lim1, tid_in_grp, tid);
        }
    }

    // Direct epilogue
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_base) * D;

    if (u0 < max_u) {
        int q0_loc, hr0;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0);
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(
            out_seq_base + (size_t)q0_loc * q_stride + (size_t)hr0 * D);
        #pragma unroll
        for (int ds = 0; ds < D_STRIPS; ++ds) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst0[(ds * 8 + dt) * 4 + tid_in_grp] = pack_bf16x2(o_acc[ds][dt][0] * inv_l0, o_acc[ds][dt][1] * inv_l0);
            }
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
        for (int ds = 0; ds < D_STRIPS; ++ds) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst1[(ds * 8 + dt) * 4 + tid_in_grp] = pack_bf16x2(o_acc[ds][dt][2] * inv_l1, o_acc[ds][dt][3] * inv_l1);
            }
        }
        if (tid_in_grp == 0) {
            lse[(size_t)(h_base + hr1) * total_q + (qs + q1_loc)] = m1 * scale + logf(l1);
        }
    }
}

template <int D, int BM, int BN, bool OVERLAP_INIT, int BUF_MODE, int FIXED_GROUP, int MIN_BLOCKS>
static void launch_wgmma_impl(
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
    size_t kv_bytes   = (size_t)BUF_MODE * BN * D * 2;
    size_t smem_bytes = OVERLAP_INIT
        ? (q_bytes + sink_bytes + kv_bytes)
        : (q_bytes + (kv_bytes > sink_bytes ? kv_bytes : sink_bytes));

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            sink_flash_attn_wgmma_kernel<D, BM, BN, OVERLAP_INIT, BUF_MODE, FIXED_GROUP, MIN_BLOCKS>,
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
    sink_flash_attn_wgmma_kernel<D, BM, BN, OVERLAP_INIT, BUF_MODE, FIXED_GROUP, MIN_BLOCKS><<<grid, block, smem_bytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
        out, lse, total_q, hq, hkv, fm_group, num_tiles_max, swz_tiles);
}

template <int D, int BM, int BN, bool OVERLAP_INIT, int BUF_MODE, int MIN_BLOCKS>
static void launch_wgmma(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    if (hq / hkv == 6) {
        launch_wgmma_impl<D, BM, BN, OVERLAP_INIT, BUF_MODE, 6, MIN_BLOCKS>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else {
        launch_wgmma_impl<D, BM, BN, OVERLAP_INIT, BUF_MODE, 0, MIN_BLOCKS>(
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
        // 1 warpgroup (BM=64), BN=32, 4-buf + OVERLAP_INIT: 25 KB SMEM, ~96 regs -> 4+ blocks/SM!
        launch_wgmma<64, 64, 32, true, 4, 4>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 128) {
        // 2 warpgroups (BM=128), BN=128, 4-buf: 32 KB sQ + 128 KB KV = 160 KB SMEM!
        launch_wgmma<128, 128, 128, false, 4, 1>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 256) {
        // 2 warpgroups (BM=128), BN=64, 4-buf: 64 KB sQ + 128 KB KV = 192 KB SMEM!
        launch_wgmma<256, 128, 64, false, 4, 1>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
