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

__device__ __forceinline__ void fast_divmod(int u, FastDivmod fm, int& q, int& r) {
    if (fm.d == 1) {
        q = u; r = 0;
    } else if (fm.mul == 0) {
        q = u >> fm.shr; r = u & (fm.d - 1);
    } else {
        q = __umulhi((uint32_t)u, fm.mul) >> fm.shr;
        r = u - q * (int)fm.d;
    }
}

// Non-volatile pure arithmetic PTX so ptxas freely schedules MUFU.EX2 with HMMA/FFMA!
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

__device__ __forceinline__ void cp_async_ca_16(void* dst, const void* src, int src_bytes) {
    uint32_t addr = smem_u32(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_zfill(void* dst, const void* src, int src_bytes) {
    uint32_t addr = smem_u32(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_cg_16_full(void* dst, const void* src) {
    uint32_t addr = smem_u32(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_ca_16_full(void* dst, const void* src) {
    uint32_t addr = smem_u32(dst);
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

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

template <int D_CHUNKS>
__device__ __forceinline__ int swz_idx(int row, int chunk) {
    return row * D_CHUNKS + (chunk ^ (row & 7));
}

template <int D, int ROWS, int NUM_THREADS, bool USE_CG, bool CHECK_BOUNDS>
__device__ __forceinline__ void load_tile_cp_async(
    uint4* __restrict__ smem,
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
            if constexpr (USE_CG) {
                cp_async_cg_16_full(&smem[swz_idx<D_CHUNKS>(r, c)], src);
            } else {
                cp_async_ca_16_full(&smem[swz_idx<D_CHUNKS>(r, c)], src);
            }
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
            if constexpr (USE_CG) {
                cp_async_cg_16_zfill(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
            } else {
                cp_async_ca_16(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
            }
        }
    }
}

template <int D, int BM, int NUM_THREADS>
__device__ __forceinline__ void load_q_gqa_cp_async(
    uint4* __restrict__ smem,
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
            fast_divmod(u_start + r, fm_group, q_local, hr);
            const void* src = static_cast<const void*>(
                q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8);
            cp_async_ca_16_full(&smem[swz_idx<D_CHUNKS>(r, c)], src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int u = u_start + r;
            int valid = (u < max_u);
            int q_local = 0, hr = 0;
            if (valid) fast_divmod(u, fm_group, q_local, hr);
            const void* src = valid
                ? static_cast<const void*>(q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8)
                : static_cast<const void*>(q_seq_g_base);
            cp_async_ca_16(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
        }
    }
}

template <int D, int BM, int BN, bool Q_IN_REG, int BUF_MODE, bool IS_MASKED, bool FUSE_EX2_PV>
__device__ __forceinline__ void run_kv_tile(
    int t, int n_kv_tiles, int lk, int kv_stride,
    const __nv_bfloat16* __restrict__ k_seq_ptr,
    const __nv_bfloat16* __restrict__ v_seq_ptr,
    uint4* sQ, uint4* sK0, uint4* sK1, uint4* sV0, uint4* sV1,
    const uint32_t q_reg[Q_IN_REG ? (D / 16) : 1][4],
    float o_acc[D / 8][4],
    float& m0, float& m1, float& l0, float& l1,
    float scale_log2, int lim0, int lim1,
    int m_base, int lane, int tid_in_grp, int tid)
{
    constexpr int NUM_THREADS = (BM / 16) * 32;
    constexpr int D_CHUNKS = D / 8;
    constexpr int K_STEPS = D / 16;
    constexpr int N_TILES = BN / 8;
    constexpr int D_TILES = D / 8;

    uint4* sK_cur = (BUF_MODE >= 3 && (t & 1)) ? sK1 : sK0;
    uint4* sK_nxt = (BUF_MODE >= 3 && !(t & 1)) ? sK1 : sK0;
    uint4* sV_cur = (BUF_MODE == 4 && (t & 1)) ? sV1 : sV0;
    uint4* sV_nxt = (BUF_MODE == 4 && !(t & 1)) ? sV1 : sV0;

    cp_async_wait<1>();
    __syncthreads();

    if constexpr (BUF_MODE >= 3) {
        if (t + 1 < n_kv_tiles) {
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sK_nxt, k_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sK_nxt, k_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }

    float s_acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        s_acc[nt][0] = 0.0f;
        s_acc[nt][1] = 0.0f;
        s_acc[nt][2] = 0.0f;
        s_acc[nt][3] = 0.0f;
    }

    #pragma unroll (D == 256 ? 2 : K_STEPS)
    for (int ks_i = 0; ks_i < K_STEPS; ++ks_i) {
        uint32_t qa0, qa1, qa2, qa3;
        if constexpr (Q_IN_REG) {
            qa0 = q_reg[ks_i][0];
            qa1 = q_reg[ks_i][1];
            qa2 = q_reg[ks_i][2];
            qa3 = q_reg[ks_i][3];
        } else {
            int qr = m_base + (lane & 15);
            int qc = ks_i * 2 + (lane >> 4);
            ldmatrix_x4(qa0, qa1, qa2, qa3, &sQ[swz_idx<D_CHUNKS>(qr, qc)]);
        }

        uint32_t kb0, kb1, kb2, kb3;
        {
            int kr = ((lane >> 4) << 3) + (lane & 7);
            int kc = ks_i * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(kb0, kb1, kb2, kb3, &sK_cur[swz_idx<D_CHUNKS>(kr, kc)]);
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
            uint32_t nb0, nb1, nb2, nb3;
            if (nt + 2 < N_TILES) {
                int kr = (nt + 2) * 8 + ((lane >> 4) << 3) + (lane & 7);
                int kc = ks_i * 2 + ((lane >> 3) & 1);
                ldmatrix_x4(nb0, nb1, nb2, nb3, &sK_cur[swz_idx<D_CHUNKS>(kr, kc)]);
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

    if constexpr (BUF_MODE == 2) {
        if (t + 1 < n_kv_tiles) {
            __syncthreads();
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sK0, k_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sK0, k_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }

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
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }
    }

    if constexpr (!FUSE_EX2_PV) {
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

        if (t + 1 < n_kv_tiles) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if constexpr (BUF_MODE == 4) {
            if (t + 1 < n_kv_tiles) {
                int next_row = (t + 1) * BN;
                if (!IS_MASKED && next_row + BN <= lk) {
                    load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
                } else {
                    load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
                }
                cp_async_commit();
            }
        }

        #pragma unroll
        for (int nt_pair = 0; nt_pair < N_TILES / 2; ++nt_pair) {
            uint32_t pa0 = p_reg[nt_pair][0];
            uint32_t pa1 = p_reg[nt_pair][1];
            uint32_t pa2 = p_reg[nt_pair][2];
            uint32_t pa3 = p_reg[nt_pair][3];

            int vr = nt_pair * 16 + (lane & 15);
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV_cur[swz_idx<D_CHUNKS>(vr, (lane >> 4))]);
            #pragma unroll
            for (int dt = 0; dt < D_TILES; dt += 2) {
                uint32_t nv0, nv1, nv2, nv3;
                if (dt + 2 < D_TILES) {
                    ldmatrix_x4_trans(nv0, nv1, nv2, nv3, &sV_cur[swz_idx<D_CHUNKS>(vr, (dt + 2) + (lane >> 4))]);
                }
                mma_m16n8k16_bf16(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                mma_m16n8k16_bf16(
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3],
                    pa0, pa1, pa2, pa3, vb2, vb3,
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3]);
                if (dt + 2 < D_TILES) {
                    vb0 = nv0; vb1 = nv1; vb2 = nv2; vb3 = nv3;
                }
            }
        }
    } else {
        // FUSE_EX2_PV: wait V[t] first, then overlap ex2 + pack_bf16x2 with P @ V[t] MMAs!
        // Saves 28 registers for BN=128 and hides SFU latency inside Tensor Core pipeline!
        if (t + 1 < n_kv_tiles) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        if constexpr (BUF_MODE == 4) {
            if (t + 1 < n_kv_tiles) {
                int next_row = (t + 1) * BN;
                if (!IS_MASKED && next_row + BN <= lk) {
                    load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
                } else {
                    load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sV_nxt, v_seq_ptr, kv_stride, next_row, lk, tid);
                }
                cp_async_commit();
            }
        }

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

            uint32_t pa0 = pack_bf16x2(p00, p01);
            uint32_t pa1 = pack_bf16x2(p10, p11);
            uint32_t pa2 = pack_bf16x2(q00, q01);
            uint32_t pa3 = pack_bf16x2(q10, q11);

            int vr = (nt / 2) * 16 + (lane & 15);
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV_cur[swz_idx<D_CHUNKS>(vr, (lane >> 4))]);
            #pragma unroll
            for (int dt = 0; dt < D_TILES; dt += 2) {
                uint32_t nv0, nv1, nv2, nv3;
                if (dt + 2 < D_TILES) {
                    ldmatrix_x4_trans(nv0, nv1, nv2, nv3, &sV_cur[swz_idx<D_CHUNKS>(vr, (dt + 2) + (lane >> 4))]);
                }
                mma_m16n8k16_bf16(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                mma_m16n8k16_bf16(
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3],
                    pa0, pa1, pa2, pa3, vb2, vb3,
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3]);
                if (dt + 2 < D_TILES) {
                    vb0 = nv0; vb1 = nv1; vb2 = nv2; vb3 = nv3;
                }
            }
        }
        l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 2);

        l0 = l0 * alpha0 + l0_tile;
        l1 = l1 * alpha1 + l1_tile;
    }

    if constexpr (BUF_MODE <= 3) {
        if (t + 1 < n_kv_tiles) {
            __syncthreads();
            int next_row = (t + 1) * BN;
            if (!IS_MASKED && next_row + BN <= lk) {
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sV0, v_seq_ptr, kv_stride, next_row, lk, tid);
            } else {
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sV0, v_seq_ptr, kv_stride, next_row, lk, tid);
            }
            cp_async_commit();
        }
    }
}

template <int D, int BM, int BN, bool Q_IN_REG, bool OVERLAP_INIT, int BUF_MODE, bool DIRECT_EPILOGUE, bool FUSE_EX2_PV, int MIN_BLOCKS>
__global__ void __launch_bounds__(BM * 2, MIN_BLOCKS)
sink_flash_attn_v6_kernel(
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
    constexpr int NUM_WARPS = BM / 16;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D_CHUNKS = D / 8;
    constexpr int K_STEPS = D / 16;
    constexpr int D_TILES = D / 8;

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

    const int group  = (int)fm_group.d;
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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int u_valid = min(BM, max_u - u_start);
    const int u_last = u_start + u_valid - 1;

    int q_first, dummy_r, q_last;
    fast_divmod(u_start, fm_group, q_first, dummy_r);
    fast_divmod(u_last, fm_group, q_last, dummy_r);

    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);

    const int min_vis_count = min(lk, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    extern __shared__ uint4 smem[];
    uint4* sQ    = smem;
    uint4* sSink = smem + BM * D_CHUNKS;
    uint4* sKV_base = OVERLAP_INIT ? (sSink + 8 * D_CHUNKS)
                                   : (Q_IN_REG ? smem : (smem + BM * D_CHUNKS));

    constexpr int KV_TILE_U4 = BN * D_CHUNKS;
    uint4* sK0 = sKV_base;
    uint4* sK1 = (BUF_MODE >= 3) ? (sK0 + KV_TILE_U4) : sK0;
    uint4* sV0 = (BUF_MODE >= 3) ? (sK1 + KV_TILE_U4) : (sK0 + KV_TILE_U4);
    uint4* sV1 = (BUF_MODE == 4) ? (sV0 + KV_TILE_U4) : sV0;

    const int q_stride = hq * D;
    const int kv_stride = hkv * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* k_seq_ptr = k + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* v_seq_ptr = v + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    load_q_gqa_cp_async<D, BM, NUM_THREADS>(sQ, q_seq_ptr, q_stride, u_start, max_u, fm_group, tid);
    load_tile_cp_async<D, 8, NUM_THREADS, false, false>(sSink, sk_ptr, D, 0, 8, tid);
    cp_async_commit();

    if constexpr (OVERLAP_INIT) {
        if (n_kv_tiles > 0) {
            if (BN <= lk) {
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sK0, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sV0, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            } else {
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sK0, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sV0, v_seq_ptr, kv_stride, 0, lk, tid);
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

    uint32_t q_reg[Q_IN_REG ? K_STEPS : 1][4];
    float sink_s[4] = {0.f, 0.f, 0.f, 0.f};

    const int m_base = warp_id * 16;
    #pragma unroll
    for (int ks_i = 0; ks_i < K_STEPS; ++ks_i) {
        uint32_t qa0, qa1, qa2, qa3;
        int qr = m_base + (lane & 15);
        int qc = ks_i * 2 + (lane >> 4);
        ldmatrix_x4(qa0, qa1, qa2, qa3, &sQ[swz_idx<D_CHUNKS>(qr, qc)]);
        if constexpr (Q_IN_REG) {
            q_reg[ks_i][0] = qa0;
            q_reg[ks_i][1] = qa1;
            q_reg[ks_i][2] = qa2;
            q_reg[ks_i][3] = qa3;
        }
        uint32_t sb0, sb1;
        int sr = lane & 7;
        int sc = ks_i * 2 + ((lane >> 3) & 1);
        ldmatrix_x2(sb0, sb1, &sSink[swz_idx<D_CHUNKS>(sr, sc)]);
        mma_m16n8k16_bf16(
            sink_s[0], sink_s[1], sink_s[2], sink_s[3],
            qa0, qa1, qa2, qa3, sb0, sb1,
            sink_s[0], sink_s[1], sink_s[2], sink_s[3]);
    }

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

    const int u0 = u_start + m_base + group_id;
    const int u1 = u0 + 8;

    if (n_kv_tiles > 0) {
        if constexpr (!OVERLAP_INIT) {
            __syncthreads();
            if (BN <= lk) {
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sK0, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_cp_async<D, BN, NUM_THREADS, true, false>(sV0, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            } else {
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sK0, k_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
                load_tile_cp_async<D, BN, NUM_THREADS, true, true>(sV0, v_seq_ptr, kv_stride, 0, lk, tid);
                cp_async_commit();
            }
        }

        int q0_loc, q1_loc, hr0_d, hr1_d;
        fast_divmod(u0, fm_group, q0_loc, hr0_d);
        fast_divmod(u1, fm_group, q1_loc, hr1_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

        // Fast loop: 100% unmasked interior tiles (no causal branches!)
        for (int t = 0; t < n_full_tiles; ++t) {
            run_kv_tile<D, BM, BN, Q_IN_REG, BUF_MODE, false, FUSE_EX2_PV>(
                t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
                sQ, sK0, sK1, sV0, sV1, q_reg, o_acc,
                m0, m1, l0, l1, scale_log2, lim0, lim1,
                m_base, lane, tid_in_grp, tid);
        }
        // Tail loop: causal / OOB boundary tiles
        for (int t = n_full_tiles; t < n_kv_tiles; ++t) {
            run_kv_tile<D, BM, BN, Q_IN_REG, BUF_MODE, true, FUSE_EX2_PV>(
                t, n_kv_tiles, lk, kv_stride, k_seq_ptr, v_seq_ptr,
                sQ, sK0, sK1, sV0, sV1, q_reg, o_acc,
                m0, m1, l0, l1, scale_log2, lim0, lim1,
                m_base, lane, tid_in_grp, tid);
        }
    }

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_base) * D;

    if constexpr (DIRECT_EPILOGUE) {
        if (u0 < max_u) {
            int q0_loc, hr0;
            fast_divmod(u0, fm_group, q0_loc, hr0);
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
            fast_divmod(u1, fm_group, q1_loc, hr1);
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
    } else {
        __syncthreads();
        uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(smem);
        constexpr int ROW_U32 = D / 2;

        const int sm_r0 = m_base + group_id;
        const int sm_r1 = sm_r0 + 8;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            sOut_u32[sm_r0 * ROW_U32 + dt * 4 + tid_in_grp] = pack_bf16x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            sOut_u32[sm_r1 * ROW_U32 + dt * 4 + tid_in_grp] = pack_bf16x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }

        if (tid_in_grp == 0) {
            if (u0 < max_u) {
                int q0_loc, hr0;
                fast_divmod(u0, fm_group, q0_loc, hr0);
                lse[(size_t)(h_base + hr0) * total_q + (qs + q0_loc)] = m0 * scale + logf(l0);
            }
            if (u1 < max_u) {
                int q1_loc, hr1;
                fast_divmod(u1, fm_group, q1_loc, hr1);
                lse[(size_t)(h_base + hr1) * total_q + (qs + q1_loc)] = m1 * scale + logf(l1);
            }
        }

        __syncthreads();

        uint4* sOut_u4 = smem;
        constexpr int TOTAL_OUT_CHUNKS = BM * D_CHUNKS;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_OUT_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int u = u_start + r;
            if (u < max_u) {
                int q_loc, hr;
                fast_divmod(u, fm_group, q_loc, hr);
                uint4* dst = reinterpret_cast<uint4*>(
                    out_seq_base + (size_t)q_loc * q_stride + (size_t)hr * D + c * 8);
                *dst = sOut_u4[r * D_CHUNKS + c];
            }
        }
    }
}

static int get_max_smem_optin() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    }
    return cached;
}

template <int D, int BM, int BN, bool Q_IN_REG, bool OVERLAP_INIT, int BUF_MODE, bool DIRECT_EPILOGUE, bool FUSE_EX2_PV, int MIN_BLOCKS>
static void launch_v6(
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

    constexpr int D_CHUNKS = D / 8;
    size_t smem_bytes;
    if constexpr (OVERLAP_INIT) {
        smem_bytes = (size_t)(BM + 8 + BUF_MODE * BN) * D_CHUNKS * sizeof(uint4);
    } else if constexpr (Q_IN_REG) {
        size_t kv_bytes = (size_t)(BUF_MODE * BN) * D_CHUNKS * sizeof(uint4);
        size_t qs_bytes = (size_t)(BM + 8) * D_CHUNKS * sizeof(uint4);
        smem_bytes = kv_bytes > qs_bytes ? kv_bytes : qs_bytes;
    } else {
        size_t kv_bytes = (size_t)(BUF_MODE * BN) * D_CHUNKS * sizeof(uint4);
        size_t s_bytes  = (size_t)8 * D_CHUNKS * sizeof(uint4);
        size_t tail = kv_bytes > s_bytes ? kv_bytes : s_bytes;
        smem_bytes = (size_t)BM * D_CHUNKS * sizeof(uint4) + tail;
    }

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            sink_flash_attn_v6_kernel<D, BM, BN, Q_IN_REG, OVERLAP_INIT, BUF_MODE, DIRECT_EPILOGUE, FUSE_EX2_PV, MIN_BLOCKS>,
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
    dim3 block(BM * 2);
    sink_flash_attn_v6_kernel<D, BM, BN, Q_IN_REG, OVERLAP_INIT, BUF_MODE, DIRECT_EPILOGUE, FUSE_EX2_PV, MIN_BLOCKS><<<grid, block, smem_bytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
        out, lse, total_q, hq, hkv, fm_group, num_tiles_max, swz_tiles);
}

} // namespace

#ifndef V6_FUSE_EX2
#define V6_FUSE_EX2 1
#endif
#ifndef V6_D64_BM
#define V6_D64_BM 64
#endif
#ifndef V6_D128_BN
#define V6_D128_BN 128
#endif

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

    int max_smem = get_max_smem_optin();

    if (d == 64) {
        launch_v6<64, V6_D64_BM, 32, true, true, 4, true, (V6_FUSE_EX2 != 0), 2>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 128) {
#if V6_D128_BN == 64
        launch_v6<128, 128, 64, true, false, 4, true, (V6_FUSE_EX2 != 0), 1>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
#else
        if (max_smem >= 140 * 1024) {
            launch_v6<128, 128, 128, true, false, 4, true, (V6_FUSE_EX2 != 0), 1>(
                q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else {
            launch_v6<128, 128, 128, true, false, 3, true, (V6_FUSE_EX2 != 0), 1>(
                q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        }
#endif
    } else if (d == 256) {
        if (max_smem >= 196 * 1024) {
            launch_v6<256, 128, 64, false, false, 4, true, (V6_FUSE_EX2 != 0), 1>(
                q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else {
            launch_v6<256, 128, 32, false, false, 2, true, (V6_FUSE_EX2 != 0), 1>(
                q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
                out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        }
    }
}
