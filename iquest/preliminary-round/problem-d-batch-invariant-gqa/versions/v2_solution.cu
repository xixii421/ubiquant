#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int GQA_GROUP = 6;
constexpr int PREFILL_BM = 128;  // 8 warps (256 threads), GQA-packed u = q_local * 6 + hr
constexpr int PREFILL_BN = 128;  // 128 KV tokens per tile (4-buf=128KB on H20, 3-buf=96KB on G4)
constexpr int MAX_BATCH = 8;
constexpr int MAX_HKV = 8;
constexpr int MAX_SPLITS = 64;

constexpr float ATTN_SCALE = 0.08838834764831844f;         // 1 / sqrt(128)
constexpr float LN2 = 0.6931471805599453f;                 // ln(2)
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

__device__ __forceinline__ uint2 ldcg_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t swz_bytes_d128(int row, int chunk) {
    return (uint32_t)((row * 16 + (chunk ^ (row & 7))) << 4);
}

// Fast exact divmod by 6 for non-negative u < 65536
__device__ __forceinline__ void divmod6(int u, int& q, int& r) {
    q = u / 6;
    r = u - q * 6;
}

// Deterministic split size strictly as a function of visible_len ONLY -> 100% batch-invariant
// Wave-aligned for NVIDIA H20 (78 SMs, 8 Hkv -> 39*8=312=4*78, 29*8=232~3*78)
__device__ __host__ __forceinline__ int get_decode_split_size(int vis) {
    if (vis <= 128) return 128;      // 1 split (direct write, zero workspace/atomic)
    if (vis <= 512) return 64;       // KV=512 -> 8 splits (B=2 -> 128 CTAs)
    if (vis <= 2048) return 128;     // KV=2048 -> 16 splits
    if (vis <= 4096) return 256;     // KV=4096 -> 16 splits
    if (vis <= 8192) return 288;     // KV=8192 -> 29 splits * 8 = 232 CTAs (fits 3*78=234 in 1 wave!)
    if (vis <= 16384) return 512;    // KV=16384 -> 32 splits
    if (vis <= 32768) return 864;    // KV=32768 -> 38 splits * 8 = 304 CTAs
    return 1696;                     // KV=65536 -> 39 splits * 8 = 312 CTAs = EXACTLY 4*78 SMs!
}

// ============================================================================
// PREFILL KERNEL v2 (is_decode == 0)
// - BM=128 (8 warps, 256 threads), BN=128, D=128
// - GQA-packed M dimension: u = q_local * 6 + hr -> 6x KV reuse, contiguous Q/O
// - 4-buffer (128 KB SMEM on H20) / 3-buffer (96 KB SMEM on G4) staggered K/V pipeline
// - Double-buffered ldmatrix, fused ex2.approx.ftz + cvt.rn.bf16x2 + P@V (ZERO SPILLS!)
// - Split interior/causal loops, 100% batch-invariant AND chunk-invariant!
// ============================================================================
template <int ROWS, int NUM_THREADS, bool CHECK_BOUNDS>
__device__ __forceinline__ void load_kv_cp_async(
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
            cp_async_cg_16_full(smem_base_addr + swz_bytes_d128(r, c), src);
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
            cp_async_cg_16_zfill(smem_base_addr + swz_bytes_d128(r, c), src, valid ? 16 : 0);
        }
    }
}

template <int BUF_MODE, bool IS_MASKED>
__device__ __forceinline__ void run_prefill_kv_tile(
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
    constexpr int NUM_THREADS = 256;
    constexpr int N_TILES = PREFILL_BN / 8; // 16
    constexpr uint32_t KV_TILE_BYTES = (uint32_t)(PREFILL_BN * HEAD_DIM * 2); // 32 KB

    uint32_t sK_cur = sK0_addr + ((t & 1) ? KV_TILE_BYTES : 0u);
    uint32_t sK_nxt = sK0_addr + (!(t & 1) ? KV_TILE_BYTES : 0u);
    uint32_t sV_cur = sV0_addr + ((BUF_MODE == 4 && (t & 1)) ? KV_TILE_BYTES : 0u);
    uint32_t sV_nxt = sV0_addr + ((BUF_MODE == 4 && !(t & 1)) ? KV_TILE_BYTES : 0u);

    // Wait for K[t] (leaving V[t] in flight during Q @ K^T!)
    cp_async_wait<1>();
    __syncthreads();

    // Prefetch K[t+1] into alternate K buffer while computing Q @ K[t]^T
    if (t + 1 < n_kv_tiles) {
        int next_row = (t + 1) * PREFILL_BN;
        if (!IS_MASKED && next_row + PREFILL_BN <= lk) {
            load_kv_cp_async<PREFILL_BN, NUM_THREADS, false>(sK_nxt, k_seq_ptr, kv_stride, next_row, lk, tid);
        } else {
            load_kv_cp_async<PREFILL_BN, NUM_THREADS, true>(sK_nxt, k_seq_ptr, kv_stride, next_row, lk, tid);
        }
        cp_async_commit();
    }

    // 1. S = Q @ K[t]^T -> [16, 128] FP32 (16 n=8 tiles x 4 floats)
    float s_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
    }

    const int k_r_lane = ((lane >> 4) << 3) + (lane & 7);
    const int k_c_lane = (lane >> 3) & 1;

    #pragma unroll
    for (int ks_i = 0; ks_i < 8; ++ks_i) {
        uint32_t qa0 = q_reg[ks_i][0];
        uint32_t qa1 = q_reg[ks_i][1];
        uint32_t qa2 = q_reg[ks_i][2];
        uint32_t qa3 = q_reg[ks_i][3];
        int kc = ks_i * 2 + k_c_lane;

        uint32_t kb0, kb1, kb2, kb3;
        ldmatrix_x4_addr(kb0, kb1, kb2, kb3, sK_cur + swz_bytes_d128(k_r_lane, kc));

        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
            uint32_t nb0, nb1, nb2, nb3;
            if (nt + 2 < N_TILES) {
                int kr = (nt + 2) * 8 + k_r_lane;
                ldmatrix_x4_addr(nb0, nb1, nb2, nb3, sK_cur + swz_bytes_d128(kr, kc));
            }
            mma_m16n8k16_bf16(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                qa0, qa1, qa2, qa3, kb0, kb1,
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            mma_m16n8k16_bf16(
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                qa0, qa1, qa2, qa3, kb2, kb3,
                s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3]);
            if (nt + 2 < N_TILES) {
                kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
            }
        }
    }

    const int tile_k_start = t * PREFILL_BN;
    bool active0 = true, active1 = true;
    if constexpr (IS_MASKED) {
        active0 = (tile_k_start < vis0);
        active1 = (tile_k_start < vis1);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int col0 = tile_k_start + nt * 8 + tid4 * 2;
            int col1 = col0 + 1;
            if (col0 >= vis0) s_acc[nt][0] = -INFINITY;
            if (col1 >= vis0) s_acc[nt][1] = -INFINITY;
            if (col0 >= vis1) s_acc[nt][2] = -INFINITY;
            if (col1 >= vis1) s_acc[nt][3] = -INFINITY;
        }
    }

    // 2. Row-max reduction (deterministic fixed tree across tid4 = 0..3)
    float mt0 = -INFINITY, mt1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        mt0 = fmaxf(mt0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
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

    // Skip rescaling O when m did not increase (100% bit-identical: x * 1.0f == x!)
    if (__any_sync(0xffffffff, changed0 || changed1)) {
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            if (changed0) { o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0; }
            if (changed1) { o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1; }
        }
    }

    // Wait for V[t] to arrive
    if (t + 1 < n_kv_tiles) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    // In 4-buffer mode, immediately prefetch V[t+1] into alternate V buffer
    if constexpr (BUF_MODE == 4) {
        if (t + 1 < n_kv_tiles) {
            int next_row = (t + 1) * PREFILL_BN;
            if (!IS_MASKED && next_row + PREFILL_BN <= lk) {
                load_kv_cp_async<PREFILL_BN, NUM_THREADS, false>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_kv_cp_async<PREFILL_BN, NUM_THREADS, true>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }

    // 3. Fused ex2.approx.ftz + cvt.rn.bf16x2 + P @ V (double-buffered ldmatrix_x4_trans, ZERO p_reg array!)
    float l0_tile = 0.0f;
    float l1_tile = 0.0f;
    const int v_r_lane = lane & 15;
    const int v_c_lane = lane >> 4;

    #pragma unroll
    for (int nt = 0; nt < N_TILES; nt += 2) {
        float p00, p01, p10, p11, q00, q01, q10, q11;
        if constexpr (!IS_MASKED) {
            p00 = fast_exp2(fmaf(s_acc[nt][0], SCALE_LOG2E, -m0_scaled));
            p01 = fast_exp2(fmaf(s_acc[nt][1], SCALE_LOG2E, -m0_scaled));
            p10 = fast_exp2(fmaf(s_acc[nt][2], SCALE_LOG2E, -m1_scaled));
            p11 = fast_exp2(fmaf(s_acc[nt][3], SCALE_LOG2E, -m1_scaled));
            q00 = fast_exp2(fmaf(s_acc[nt + 1][0], SCALE_LOG2E, -m0_scaled));
            q01 = fast_exp2(fmaf(s_acc[nt + 1][1], SCALE_LOG2E, -m0_scaled));
            q10 = fast_exp2(fmaf(s_acc[nt + 1][2], SCALE_LOG2E, -m1_scaled));
            q11 = fast_exp2(fmaf(s_acc[nt + 1][3], SCALE_LOG2E, -m1_scaled));
        } else {
            int c0 = tile_k_start + nt * 8 + tid4 * 2;
            int c1 = c0 + 1;
            int c2 = c0 + 8;
            int c3 = c2 + 1;
            p00 = (c0 < vis0) ? fast_exp2(fmaf(s_acc[nt][0], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            p01 = (c1 < vis0) ? fast_exp2(fmaf(s_acc[nt][1], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            p10 = (c0 < vis1) ? fast_exp2(fmaf(s_acc[nt][2], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            p11 = (c1 < vis1) ? fast_exp2(fmaf(s_acc[nt][3], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            q00 = (c2 < vis0) ? fast_exp2(fmaf(s_acc[nt + 1][0], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            q01 = (c3 < vis0) ? fast_exp2(fmaf(s_acc[nt + 1][1], SCALE_LOG2E, -m0_scaled)) : 0.0f;
            q10 = (c2 < vis1) ? fast_exp2(fmaf(s_acc[nt + 1][2], SCALE_LOG2E, -m1_scaled)) : 0.0f;
            q11 = (c3 < vis1) ? fast_exp2(fmaf(s_acc[nt + 1][3], SCALE_LOG2E, -m1_scaled)) : 0.0f;
        }

        l0_tile += (p00 + p01) + (q00 + q01);
        l1_tile += (p10 + p11) + (q10 + q11);

        uint32_t pa0 = pack_bf16x2(p00, p01);
        uint32_t pa1 = pack_bf16x2(p10, p11);
        uint32_t pa2 = pack_bf16x2(q00, q01);
        uint32_t pa3 = pack_bf16x2(q10, q11);

        int vr = (nt >> 1) * 16 + v_r_lane;
        uint32_t vb0, vb1, vb2, vb3;
        ldmatrix_x4_trans_addr(vb0, vb1, vb2, vb3, sV_cur + swz_bytes_d128(vr, v_c_lane));

        #pragma unroll
        for (int dt = 0; dt < 16; dt += 2) {
            uint32_t nv0, nv1, nv2, nv3;
            if (dt + 2 < 16) {
                ldmatrix_x4_trans_addr(nv0, nv1, nv2, nv3, sV_cur + swz_bytes_d128(vr, (dt + 2) + v_c_lane));
            }
            if constexpr (!IS_MASKED) {
                mma_m16n8k16_bf16(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                mma_m16n8k16_bf16(
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3],
                    pa0, pa1, pa2, pa3, vb2, vb3,
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3]);
            } else {
                float d0, d1, d2, d3;
                mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                if (active0) { o_acc[dt][0] = d0; o_acc[dt][1] = d1; }
                if (active1) { o_acc[dt][2] = d2; o_acc[dt][3] = d3; }

                mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    pa0, pa1, pa2, pa3, vb2, vb3,
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3]);
                if (active0) { o_acc[dt + 1][0] = d0; o_acc[dt + 1][1] = d1; }
                if (active1) { o_acc[dt + 1][2] = d2; o_acc[dt + 1][3] = d3; }
            }
            if (dt + 2 < 16) {
                vb0 = nv0; vb1 = nv1; vb2 = nv2; vb3 = nv3;
            }
        }
    }

    l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 1);
    l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 2);
    l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 1);
    l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 2);

    if (active0) l0 = l0 * alpha0 + l0_tile;
    if (active1) l1 = l1 * alpha1 + l1_tile;

    // In 3-buffer mode, wait for all warps to finish reading sV0 before loading V[t+1]
    if constexpr (BUF_MODE == 3) {
        if (t + 1 < n_kv_tiles) {
            __syncthreads();
            int next_row = (t + 1) * PREFILL_BN;
            if (!IS_MASKED && next_row + PREFILL_BN <= lk) {
                load_kv_cp_async<PREFILL_BN, NUM_THREADS, false>(sV0_addr, v_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_kv_cp_async<PREFILL_BN, NUM_THREADS, true>(sV0_addr, v_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }
}

template <int BUF_MODE>
__global__ void __launch_bounds__(256, 1)
prefill_gqa_v2_kernel(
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
        // L2 KV-head swizzling for batch == 1 (8 consecutive Q tiles share L2 KV!)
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
        int nt = (max_u + PREFILL_BM - 1) >> 7;
        if (global_tile < acc_tiles + nt) {
            req_b = b;
            q_start = qs;
            q_end = qe;
            k_start = cu_k[b];
            lk = cu_k[b + 1] - k_start;
            // Reverse tile order (longest causal tiles first!)
            local_tile = (nt - 1) - (global_tile - acc_tiles);
            break;
        }
        acc_tiles += nt;
    }
    if (req_b < 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3

    const int seq_q = q_end - q_start;
    const int max_u = seq_q * GQA_GROUP;
    const int u_start = local_tile * PREFILL_BM;
    if (u_start >= max_u) return;

    const int h_base = hkv_idx * GQA_GROUP;
    const int q_stride = hq * HEAD_DIM;
    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* q_seq_ptr = Q + ((size_t)q_start * hq + h_base) * HEAD_DIM;
    const __nv_bfloat16* k_seq_ptr = K + ((size_t)k_start * hkv + hkv_idx) * HEAD_DIM;
    const __nv_bfloat16* v_seq_ptr = V + ((size_t)k_start * hkv + hkv_idx) * HEAD_DIM;

    extern __shared__ uint4 smem[];
    const uint32_t smem_base = smem_u32(smem);
    constexpr uint32_t KV_TILE_BYTES = (uint32_t)(PREFILL_BN * HEAD_DIM * 2); // 32 KB
    // Q is loaded into SMEM[0..32KB) once, unpacked into q_reg[8][4], then SMEM is reused for K/V!
    const uint32_t sQ_addr = smem_base;
    const uint32_t sK0_addr = smem_base;
    const uint32_t sV0_addr = sK0_addr + 2u * KV_TILE_BYTES;
    // Place smem_vis[128] (512 bytes) safely after all KV buffers
    int* smem_vis = reinterpret_cast<int*>(
        reinterpret_cast<char*>(smem) + (size_t)BUF_MODE * KV_TILE_BYTES);

    // 1. Load Q[128, 128] GQA-packed into sQ via cp.async + compute vis[0..127]
    if (u_start + PREFILL_BM <= max_u) {
        #pragma unroll
        for (int idx = tid; idx < PREFILL_BM * 16; idx += 256) {
            int r = idx >> 4;
            int c = idx & 15;
            int q_loc, hr;
            divmod6(u_start + r, q_loc, hr);
            const void* src = q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3);
            cp_async_ca_16_full(sQ_addr + swz_bytes_d128(r, c), src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < PREFILL_BM * 16; idx += 256) {
            int r = idx >> 4;
            int c = idx & 15;
            int u = u_start + r;
            int valid = (u < max_u);
            int q_loc = 0, hr = 0;
            if (valid) divmod6(u, q_loc, hr);
            const void* src = valid
                ? (q_seq_ptr + (size_t)q_loc * q_stride + (size_t)hr * HEAD_DIM + (c << 3))
                : q_seq_ptr;
            cp_async_ca_16_zfill(sQ_addr + swz_bytes_d128(r, c), src, valid ? 16 : 0);
        }
    }
    cp_async_commit();

    if (tid < PREFILL_BM) {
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

    // Compute max_vis and min_vis across valid rows in this CTA
    // Note: in a 128-row GQA tile, there are at most 22 distinct tokens (128/6 + 1),
    // but checking all 128 entries in SMEM via warp/CTA or simple loop is tiny (<40 ns).
    // Even faster: lane reduces 4 entries -> warp reduces -> shared! Actually 128 rows:
    // since each warp only needs min/max, let's compute via SMEM reduction (only once per CTA!).
    int my_max = 0;
    int my_min = lk;
    if (tid < PREFILL_BM) {
        int v = smem_vis[tid];
        my_max = v;
        if (u_start + tid < max_u) my_min = v;
    }
    // Warp reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_max = max(my_max, __shfl_xor_sync(0xffffffff, my_max, off));
        my_min = min(my_min, __shfl_xor_sync(0xffffffff, my_min, off));
    }
    // Store 4 warp results (only warps 0..3 cover tid 0..127)
    int* smem_mm = smem_vis + PREFILL_BM; // 8 ints
    if (lane == 0 && warp_id < 4) {
        smem_mm[warp_id] = my_max;
        smem_mm[4 + warp_id] = my_min;
    }

    // Load Q into registers q_reg[8][4] using ldmatrix_x4 BEFORE reusing SMEM for K/V!
    const int m_base = warp_id * 16;
    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks_i = 0; ks_i < 8; ++ks_i) {
        int qr = m_base + (lane & 15);
        int qc = ks_i * 2 + (lane >> 4);
        ldmatrix_x4_addr(
            q_reg[ks_i][0], q_reg[ks_i][1], q_reg[ks_i][2], q_reg[ks_i][3],
            sQ_addr + swz_bytes_d128(qr, qc));
    }
    __syncthreads();

    int max_vis = max(max(smem_mm[0], smem_mm[1]), max(smem_mm[2], smem_mm[3]));
    int min_vis = min(min(smem_mm[4], smem_mm[5]), min(smem_mm[6], smem_mm[7]));

    const int u0 = u_start + m_base + gid;
    const int u1 = u0 + 8;
    const int vis0 = smem_vis[m_base + gid];
    const int vis1 = smem_vis[m_base + gid + 8];

    __nv_bfloat16* out_seq_base = O + ((size_t)q_start * hq + h_base) * HEAD_DIM;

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

    const int n_kv_tiles = (max_vis + PREFILL_BN - 1) >> 7;
    const int n_full_tiles = min_vis >> 7;

    // Prefetch K[0] and V[0] in two separate commit groups so Q@K[0]^T overlaps V[0]!
    if (PREFILL_BN <= lk) {
        load_kv_cp_async<PREFILL_BN, 256, false>(sK0_addr, k_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
        load_kv_cp_async<PREFILL_BN, 256, false>(sV0_addr, v_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
    } else {
        load_kv_cp_async<PREFILL_BN, 256, true>(sK0_addr, k_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
        load_kv_cp_async<PREFILL_BN, 256, true>(sV0_addr, v_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    // Split interior (100% unmasked) loop and causal/boundary tail loop
    for (int t = 0; t < n_full_tiles; ++t) {
        run_prefill_kv_tile<BUF_MODE, false>(
            t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
            sK0_addr, sV0_addr, q_reg, o_acc,
            m0, m1, l0, l1, vis0, vis1, lane, tid4, tid);
    }
    for (int t = n_full_tiles; t < n_kv_tiles; ++t) {
        run_prefill_kv_tile<BUF_MODE, true>(
            t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
            sK0_addr, sV0_addr, q_reg, o_acc,
            m0, m1, l0, l1, vis0, vis1, lane, tid4, tid);
    }

    // Epilogue: normalize, canonicalize -0.0 -> +0.0, write BF16 O and FP32 LSE
    if (u0 < max_u) {
        int q0_loc, hr0;
        divmod6(u0, q0_loc, hr0);
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(
            out_seq_base + (size_t)q0_loc * q_stride + (size_t)hr0 * HEAD_DIM);
        if (vis0 > 0) {
            float inv_l = 1.0f / l0;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst0[dt * 4 + tid4] = pack_bf16x2(
                    canon_zero(o_acc[dt][0] * inv_l),
                    canon_zero(o_acc[dt][1] * inv_l));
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
            for (int dt = 0; dt < 16; ++dt) {
                dst1[dt * 4 + tid4] = pack_bf16x2(
                    canon_zero(o_acc[dt][2] * inv_l),
                    canon_zero(o_acc[dt][3] * inv_l));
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
}

// ============================================================================
// DECODE KERNEL v2 (is_decode == 1)
// Warp32 Direct Streaming Split-KV with Deterministic Last-CTA Reduction
// - 4 warps (128 threads), 14 KB SMEM, 126 regs, 0 spills -> 4 CTAs/SM (16 warps/SM on H20!)
// - 1 warp (32 threads) per KV token (4 dims = 8B/thread -> 256B coalesced load), 4x unrolled!
// - Wave-aligned split sizes for H20's 78 SMs (39*8=312=4*78 for 64K, 29*8=232 for 8K)
// - 100% batch-invariant, ZERO CPU sync, ZERO cudaMemset
// ============================================================================
__global__ void __launch_bounds__(128, 4)
decode_gqa_v2_kernel(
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
    constexpr int NUM_WARPS = 4;
    constexpr int UNROLL_K = 4;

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
    if (vis == 0) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            O[((size_t)q_row * hq + hkv_idx * GQA_GROUP + g) * HEAD_DIM + tid] = __float2bfloat16(0.0f);
        }
        if (tid < GQA_GROUP) {
            LSE[(size_t)q_row * hq + hkv_idx * GQA_GROUP + tid] = -INFINITY;
        }
        return;
    }

    const int split_start = split_id * split_size;
    int split_end = split_start + split_size;
    if (split_end > vis) split_end = vis;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Load Q[6, 4 dims] into FP32 registers (pre-scaled by SCALE_LOG2E)
    float q_r[GQA_GROUP][4];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        const __nv_bfloat16* qp = Q + ((size_t)q_row * hq + hkv_idx * GQA_GROUP + g) * HEAD_DIM + lane * 4;
        uint2 qv = *reinterpret_cast<const uint2*>(qp);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]);
        float2 f1 = __bfloat1622float2(qb[1]);
        q_r[g][0] = f0.x * SCALE_LOG2E;
        q_r[g][1] = f0.y * SCALE_LOG2E;
        q_r[g][2] = f1.x * SCALE_LOG2E;
        q_r[g][3] = f1.y * SCALE_LOG2E;
    }

    float o_r[GQA_GROUP][4];
    float m_r[GQA_GROUP];
    float l_r[GQA_GROUP];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        m_r[g] = -INFINITY;
        l_r[g] = 0.0f;
        o_r[g][0] = 0.f; o_r[g][1] = 0.f; o_r[g][2] = 0.f; o_r[g][3] = 0.f;
    }

    const size_t kv_stride = (size_t)hkv * HEAD_DIM;
    const __nv_bfloat16* K_base = K + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM + lane * 4;
    const __nv_bfloat16* V_base = V + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM + lane * 4;

    int k_idx = split_start + warp_id;

    // Main loop: 4 tokens per warp per iteration (16 tokens/CTA, 8 outstanding LDG.CG.64/thread)
    for (; k_idx + (UNROLL_K - 1) * NUM_WARPS < split_end; k_idx += UNROLL_K * NUM_WARPS) {
        uint2 kv[UNROLL_K], vv[UNROLL_K];
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            kv[u] = ldcg_u2(K_base + (size_t)(k_idx + u * NUM_WARPS) * kv_stride);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            vv[u] = ldcg_u2(V_base + (size_t)(k_idx + u * NUM_WARPS) * kv_stride);
        }

        float kf[UNROLL_K][4], vf[UNROLL_K][4];
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv[u]);
            float2 f0 = __bfloat1622float2(kb[0]);
            float2 f1 = __bfloat1622float2(kb[1]);
            kf[u][0] = f0.x; kf[u][1] = f0.y; kf[u][2] = f1.x; kf[u][3] = f1.y;

            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv[u]);
            float2 v0 = __bfloat1622float2(vb[0]);
            float2 v1 = __bfloat1622float2(vb[1]);
            vf[u][0] = v0.x; vf[u][1] = v0.y; vf[u][2] = v1.x; vf[u][3] = v1.y;
        }

        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float sc[UNROLL_K];
            #pragma unroll
            for (int u = 0; u < UNROLL_K; ++u) {
                float s = q_r[g][0] * kf[u][0];
                s = fmaf(q_r[g][1], kf[u][1], s);
                s = fmaf(q_r[g][2], kf[u][2], s);
                s = fmaf(q_r[g][3], kf[u][3], s);
                s += __shfl_xor_sync(0xffffffff, s, 1);
                s += __shfl_xor_sync(0xffffffff, s, 2);
                s += __shfl_xor_sync(0xffffffff, s, 4);
                s += __shfl_xor_sync(0xffffffff, s, 8);
                s += __shfl_xor_sync(0xffffffff, s, 16);
                sc[u] = s;
            }
            float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            float m_new = fmaxf(m_r[g], mt);

            float p0 = fast_exp2(sc[0] - m_new);
            float p1 = fast_exp2(sc[1] - m_new);
            float p2 = fast_exp2(sc[2] - m_new);
            float p3 = fast_exp2(sc[3] - m_new);
            float lp = (p0 + p1) + (p2 + p3);

            if (m_new > m_r[g]) {
                float alpha = (l_r[g] == 0.0f) ? 0.0f : fast_exp2(m_r[g] - m_new);
                l_r[g] = l_r[g] * alpha + lp;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float ov = o_r[g][j] * alpha;
                    ov = fmaf(p0, vf[0][j], ov);
                    ov = fmaf(p1, vf[1][j], ov);
                    ov = fmaf(p2, vf[2][j], ov);
                    ov = fmaf(p3, vf[3][j], ov);
                    o_r[g][j] = ov;
                }
                m_r[g] = m_new;
            } else {
                l_r[g] += lp;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float ov = o_r[g][j];
                    ov = fmaf(p0, vf[0][j], ov);
                    ov = fmaf(p1, vf[1][j], ov);
                    ov = fmaf(p2, vf[2][j], ov);
                    ov = fmaf(p3, vf[3][j], ov);
                    o_r[g][j] = ov;
                }
            }
        }
    }

    // Remainder tokens
    for (; k_idx < split_end; k_idx += NUM_WARPS) {
        uint2 kv0 = ldcg_u2(K_base + (size_t)k_idx * kv_stride);
        uint2 vv0 = ldcg_u2(V_base + (size_t)k_idx * kv_stride);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv0);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv0);
        float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
        float2 vf0 = __bfloat1622float2(vb[0]), vf1 = __bfloat1622float2(vb[1]);

        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float s = q_r[g][0] * kf0.x;
            s = fmaf(q_r[g][1], kf0.y, s);
            s = fmaf(q_r[g][2], kf1.x, s);
            s = fmaf(q_r[g][3], kf1.y, s);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 8);
            s += __shfl_xor_sync(0xffffffff, s, 16);

            float m_new = fmaxf(m_r[g], s);
            float p0 = fast_exp2(s - m_new);
            if (m_new > m_r[g]) {
                float alpha = (l_r[g] == 0.0f) ? 0.0f : fast_exp2(m_r[g] - m_new);
                l_r[g] = l_r[g] * alpha + p0;
                o_r[g][0] = fmaf(p0, vf0.x, o_r[g][0] * alpha);
                o_r[g][1] = fmaf(p0, vf0.y, o_r[g][1] * alpha);
                o_r[g][2] = fmaf(p0, vf1.x, o_r[g][2] * alpha);
                o_r[g][3] = fmaf(p0, vf1.y, o_r[g][3] * alpha);
                m_r[g] = m_new;
            } else {
                l_r[g] += p0;
                o_r[g][0] = fmaf(p0, vf0.x, o_r[g][0]);
                o_r[g][1] = fmaf(p0, vf0.y, o_r[g][1]);
                o_r[g][2] = fmaf(p0, vf1.x, o_r[g][2]);
                o_r[g][3] = fmaf(p0, vf1.y, o_r[g][3]);
            }
        }
    }

    // Cross-warp reduction inside CTA (strictly fixed order w = 0..3)
    __shared__ float smem_wO[NUM_WARPS][GQA_GROUP][HEAD_DIM];
    __shared__ float smem_wm[NUM_WARPS][GQA_GROUP];
    __shared__ float smem_wl[NUM_WARPS][GQA_GROUP];
    __shared__ int is_last_flag;

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        if (lane == 0) {
            smem_wm[warp_id][g] = m_r[g];
            smem_wl[warp_id][g] = l_r[g];
        }
        smem_wO[warp_id][g][lane * 4 + 0] = o_r[g][0];
        smem_wO[warp_id][g][lane * 4 + 1] = o_r[g][1];
        smem_wO[warp_id][g][lane * 4 + 2] = o_r[g][2];
        smem_wO[warp_id][g][lane * 4 + 3] = o_r[g][3];
    }
    __syncthreads();

    float sm[GQA_GROUP], sl[GQA_GROUP], so[GQA_GROUP];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        float mg = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float mw = smem_wm[w][g];
            if (mw > mg) mg = mw;
        }
        float lg = 0.0f, og = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float lw = smem_wl[w][g];
            if (lw > 0.0f) {
                float sw = fast_exp2(smem_wm[w][g] - mg);
                lg = fmaf(lw, sw, lg);
                og = fmaf(smem_wO[w][g][tid], sw, og);
            }
        }
        sm[g] = mg; sl[g] = lg; so[g] = og;
    }

    if (num_splits == 1) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int h = hkv_idx * GQA_GROUP + g;
            O[((size_t)q_row * hq + h) * HEAD_DIM + tid] = __float2bfloat16_rn(canon_zero(so[g] / sl[g]));
            if (tid == 0) {
                LSE[(size_t)q_row * hq + h] = canon_zero(sm[g] * LN2 + logf(sl[g]));
            }
        }
        return;
    }

    const int slot = slot_req * MAX_HKV + hkv_idx;
    const size_t bm = ((size_t)slot * MAX_SPLITS + split_id) * GQA_GROUP;
    const size_t bo = bm * HEAD_DIM;

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) ws_O[bo + g * HEAD_DIM + tid] = so[g];
    if (tid < GQA_GROUP) {
        ws_m[bm + tid] = sm[tid];
        ws_l[bm + tid] = sl[tid];
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        int done = atomicAdd(&ws_counters[slot], 1) + 1;
        is_last_flag = (done == num_splits) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_flag) return;
    if (tid == 0) ws_counters[slot] = 0;

    __shared__ float smem_sw[MAX_SPLITS][GQA_GROUP];
    __shared__ float smem_inv_l[GQA_GROUP];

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
            float w = fast_exp2(ms - mg);
            smem_sw[s][g] = w;
            lg = fmaf(ls, w, lg);
        }
        smem_inv_l[g] = 1.0f / lg;
        LSE[(size_t)q_row * hq + hkv_idx * GQA_GROUP + g] = canon_zero(mg * LN2 + logf(lg));
    }
    __syncthreads();

    const size_t base_o = (size_t)slot * MAX_SPLITS * GQA_GROUP * HEAD_DIM;
    float acc[GQA_GROUP] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < num_splits; ++s) {
        const size_t off = base_o + (size_t)s * GQA_GROUP * HEAD_DIM + tid;
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            acc[g] = fmaf(ldcg_f32(&ws_O[off + g * HEAD_DIM]), smem_sw[s][g], acc[g]);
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

        int smem_4buf = 4 * PREFILL_BN * HEAD_DIM * 2 + 576;
        int smem_3buf = 3 * PREFILL_BN * HEAD_DIM * 2 + 576;
        if (max_smem >= smem_4buf) {
            cudaFuncSetAttribute(prefill_gqa_v2_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_4buf);
        }
        cudaFuncSetAttribute(prefill_gqa_v2_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_3buf);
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

    // 1. Launch Decode kernel (handles all requests with is_decode[b] == 1)
    // Tight upper bound on total decode splits from host scalars:
    // min split size is 64 (for vis <= 512), max splits per req is 39 (for vis <= 65536)
    int max_dec_splits = (total_k >> 6) + batch;
    int cap_dec_splits = batch * 40;
    if (max_dec_splits > cap_dec_splits) max_dec_splits = cap_dec_splits;
    if (max_dec_splits < 1) max_dec_splits = 1;

    decode_gqa_v2_kernel<<<dim3(hkv, max_dec_splits), 128>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        g_ws.ws_O, g_ws.ws_m, g_ws.ws_l, g_ws.ws_counters,
        batch, hq, hkv);

    // 2. Launch Prefill kernel (handles all requests with is_decode[b] == 0)
    int max_pref_tiles = ((total_q * GQA_GROUP + PREFILL_BM - 1) >> 7) + batch;
    int swz_tiles = 0;
    dim3 pgrid;
    if (batch == 1 && max_pref_tiles >= 16) {
        swz_tiles = 8;
        int num_grps = (max_pref_tiles + swz_tiles - 1) / swz_tiles;
        pgrid = dim3(swz_tiles, hkv, num_grps);
    } else {
        pgrid = dim3(hkv, max_pref_tiles);
    }

    int smem_4buf = 4 * PREFILL_BN * HEAD_DIM * 2 + 576;
    if (g_ws.max_smem >= smem_4buf) {
        prefill_gqa_v2_kernel<4><<<pgrid, 256, smem_4buf>>>(
            q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
            batch, hq, hkv, swz_tiles);
    } else {
        int smem_3buf = 3 * PREFILL_BN * HEAD_DIM * 2 + 576;
        prefill_gqa_v2_kernel<3><<<pgrid, 256, smem_3buf>>>(
            q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
            batch, hq, hkv, swz_tiles);
    }
}
