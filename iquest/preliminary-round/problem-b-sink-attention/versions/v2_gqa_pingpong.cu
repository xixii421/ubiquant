#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

static constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* dst, const void* src, int src_bytes) {
    uint32_t addr = smem_u32(dst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(src), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src, int src_bytes) {
    uint32_t addr = smem_u32(dst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(src), "r"(src_bytes)
    );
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
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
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

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <int D_CHUNKS>
__device__ __forceinline__ int swz_idx(int row, int chunk) {
    return row * D_CHUNKS + (chunk ^ (row & 7));
}

template <int D, int ROWS, int NUM_THREADS, bool USE_CG>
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
            cp_async_cg_16(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
        } else {
            cp_async_ca_16(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
        }
    }
}

template <int D, int BM, int NUM_THREADS>
__device__ __forceinline__ void load_q_gqa_cp_async(
    uint4* __restrict__ smem,
    const __nv_bfloat16* __restrict__ q_seq_g_base, // q + (qs * hq + g * group) * D
    int q_token_stride_bf16, // hq * D
    int u_start,
    int max_u, // lq * group
    int group,
    int tid)
{
    constexpr int D_CHUNKS = D / 8;
    constexpr int TOTAL_CHUNKS = BM * D_CHUNKS;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
        int r = idx / D_CHUNKS;
        int c = idx % D_CHUNKS;
        int u = u_start + r;
        int valid = (u < max_u);
        int q_local = valid ? (u / group) : 0;
        int hr      = valid ? (u - q_local * group) : 0;
        const void* src = valid
            ? static_cast<const void*>(q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8)
            : static_cast<const void*>(q_seq_g_base);
        cp_async_ca_16(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
    }
}

template <int D, int BM, int BN, bool Q_IN_REG, bool GQA_PACK>
__global__ void __launch_bounds__(BM * 2)
sink_flash_attn_v2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, int group,
    int num_tiles_max)
{
    constexpr int NUM_WARPS = BM / 16;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D_CHUNKS = D / 8;
    constexpr int K_STEPS = D / 16;
    constexpr int N_TILES = BN / 8;
    constexpr int D_TILES = D / 8;

    int g, h_single, tile_id, seq_id;
    if constexpr (GQA_PACK) {
        // Grid: (num_tiles_max, hkv, batch) — or swizzled for LPT!
        // Put seq_id in x, g in y, tile_rev in z for batch > 1 LPT across all seqs;
        // Wait: for batch == 1, grid is (hkv, num_tiles_max, 1) -> tile_rev in y!
        // Unified: grid = (batch_or_g, g_or_tile, tile_rev)
        seq_id  = blockIdx.x;
        g       = blockIdx.y;
        tile_id = num_tiles_max - 1 - blockIdx.z; // LPT reverse causal order across all seqs!
        h_single = g * group;
    } else {
        h_single = blockIdx.x;
        g        = h_single / group;
        tile_id  = num_tiles_max - 1 - blockIdx.y;
        seq_id   = blockIdx.z;
    }

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;

    const int max_u = GQA_PACK ? (lq * group) : lq;
    const int u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id];
    const int ke = cu_seqlens_k[seq_id + 1];
    const int lk = ke - ks;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int tid_in_grp = lane & 3; // 0..3

    const int u_valid = min(BM, max_u - u_start);
    const int u_last = u_start + u_valid - 1;

    const int q_first = GQA_PACK ? (u_start / group) : u_start;
    const int q_last  = GQA_PACK ? (u_last / group)  : u_last;

    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);

    const int min_vis_count = min(lk, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    extern __shared__ uint4 smem[];
    // 2-buffer K/V ping-pong layout:
    // If Q_IN_REG:
    //   sK: [BN, D_CHUNKS], sV: [BN, D_CHUNKS]
    //   Before loop: sQ = smem ([BM, D_CHUNKS]), sSink = smem + BM * D_CHUNKS ([8, D_CHUNKS])
    //   After loop:  sOut = smem ([BM, D_CHUNKS]) for coalesced STG.128!
    // If !Q_IN_REG:
    //   sQ: [BM, D_CHUNKS] (kept alive through loop)
    //   sK: [BN, D_CHUNKS]
    //   sV: [BN, D_CHUNKS]
    //   Before loop: sSink = sK ([8, D_CHUNKS])
    //   After loop:  sOut = sQ ([BM, D_CHUNKS]) for coalesced STG.128!
    uint4* sQ    = smem;
    uint4* sK    = Q_IN_REG ? smem : (smem + BM * D_CHUNKS);
    uint4* sV    = sK + BN * D_CHUNKS;
    uint4* sSink = Q_IN_REG ? (smem + BM * D_CHUNKS) : sK;

    const int q_stride = hq * D;
    const int kv_stride = hkv * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_single) * D;
    const __nv_bfloat16* k_seq_ptr = k + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* v_seq_ptr = v + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    // 1. Load Q tile + 8 sink keys into SMEM
    if constexpr (GQA_PACK) {
        load_q_gqa_cp_async<D, BM, NUM_THREADS>(sQ, q_seq_ptr, q_stride, u_start, max_u, group, tid);
    } else {
        load_tile_cp_async<D, BM, NUM_THREADS, false>(sQ, q_seq_ptr, q_stride, u_start, lq, tid);
    }
    load_tile_cp_async<D, 8, NUM_THREADS, false>(sSink, sk_ptr, D, 0, 8, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Load Q into registers (if Q_IN_REG) and compute 8 sink logits (unscaled!)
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
            qa0, qa1, qa2, qa3,
            sb0, sb1,
            sink_s[0], sink_s[1], sink_s[2], sink_s[3]);
    }

    // Initialize unscaled m0, m1 and l0, l1 directly from 8 sink logits!
    float m0 = fmaxf(sink_s[0], sink_s[1]);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));

    float m1 = fmaxf(sink_s[2], sink_s[3]);
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float m0_s = m0 * scale_log2;
    float m1_s = m1 * scale_log2;

    float l0 = exp2f(fmaf(sink_s[0], scale_log2, -m0_s)) + exp2f(fmaf(sink_s[1], scale_log2, -m0_s));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);

    float l1 = exp2f(fmaf(sink_s[2], scale_log2, -m1_s)) + exp2f(fmaf(sink_s[3], scale_log2, -m1_s));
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
        // Done reading sQ/sSink -> safe to overwrite sK and sV
        __syncthreads();

        // Prefetch K[0] and V[0]
        load_tile_cp_async<D, BN, NUM_THREADS, true>(sK, k_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
        load_tile_cp_async<D, BN, NUM_THREADS, true>(sV, v_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();

        const int q0_loc = GQA_PACK ? (u0 / group) : u0;
        const int q1_loc = GQA_PACK ? (u1 / group) : u1;
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

        for (int t = 0; t < n_kv_tiles; ++t) {
            // Wait for K[t] (V[t] is behind it -> wait<1>)
            cp_async_wait<1>();
            __syncthreads();

            // Compute S = Q @ K[t]^T with double-buffered kb loads
            float s_acc[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                s_acc[nt][0] = 0.0f;
                s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f;
                s_acc[nt][3] = 0.0f;
            }

            #pragma unroll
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
                    ldmatrix_x4(kb0, kb1, kb2, kb3, &sK[swz_idx<D_CHUNKS>(kr, kc)]);
                }

                #pragma unroll
                for (int nt = 0; nt < N_TILES; nt += 2) {
                    uint32_t nb0, nb1, nb2, nb3;
                    if (nt + 2 < N_TILES) {
                        int kr = (nt + 2) * 8 + ((lane >> 4) << 3) + (lane & 7);
                        int kc = ks_i * 2 + ((lane >> 3) & 1);
                        ldmatrix_x4(nb0, nb1, nb2, nb3, &sK[swz_idx<D_CHUNKS>(kr, kc)]);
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

            // All warps done reading sK -> immediately start prefetching K[t+1] into sK!
            if (t + 1 < n_kv_tiles) {
                __syncthreads();
                load_tile_cp_async<D, BN, NUM_THREADS, true>(sK, k_seq_ptr, kv_stride, (t + 1) * BN, lk, tid);
                cp_async_commit();
            }

            // Apply causal mask only on boundary tiles
            if (t >= n_full_tiles) {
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

            // Online softmax (unscaled m, fused FMA for exp2f!)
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

            float alpha0 = exp2f((m0 - m0_new) * scale_log2);
            float alpha1 = exp2f((m1 - m1_new) * scale_log2);
            m0 = m0_new;
            m1 = m1_new;
            float m0_scaled = m0 * scale_log2;
            float m1_scaled = m1 * scale_log2;

            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            uint32_t p_reg[N_TILES / 2][4];
            float l0_tile = 0.0f;
            float l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                float p00 = exp2f(fmaf(s_acc[nt][0], scale_log2, -m0_scaled));
                float p01 = exp2f(fmaf(s_acc[nt][1], scale_log2, -m0_scaled));
                float p10 = exp2f(fmaf(s_acc[nt][2], scale_log2, -m1_scaled));
                float p11 = exp2f(fmaf(s_acc[nt][3], scale_log2, -m1_scaled));

                float q00 = exp2f(fmaf(s_acc[nt + 1][0], scale_log2, -m0_scaled));
                float q01 = exp2f(fmaf(s_acc[nt + 1][1], scale_log2, -m0_scaled));
                float q10 = exp2f(fmaf(s_acc[nt + 1][2], scale_log2, -m1_scaled));
                float q11 = exp2f(fmaf(s_acc[nt + 1][3], scale_log2, -m1_scaled));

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

            // Wait for V[t] (K[t+1] is behind it if t+1 < n_kv_tiles)
            if (t + 1 < n_kv_tiles) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // Compute O += P @ V[t] with double-buffered vb loads
            #pragma unroll
            for (int nt_pair = 0; nt_pair < N_TILES / 2; ++nt_pair) {
                uint32_t pa0 = p_reg[nt_pair][0];
                uint32_t pa1 = p_reg[nt_pair][1];
                uint32_t pa2 = p_reg[nt_pair][2];
                uint32_t pa3 = p_reg[nt_pair][3];

                int vr = nt_pair * 16 + (lane & 15);
                uint32_t vb0, vb1, vb2, vb3;
                {
                    int vc = (lane >> 4);
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV[swz_idx<D_CHUNKS>(vr, vc)]);
                }

                #pragma unroll
                for (int dt = 0; dt < D_TILES; dt += 2) {
                    uint32_t nv0, nv1, nv2, nv3;
                    if (dt + 2 < D_TILES) {
                        int vc = (dt + 2) + (lane >> 4);
                        ldmatrix_x4_trans(nv0, nv1, nv2, nv3, &sV[swz_idx<D_CHUNKS>(vr, vc)]);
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

            // Done reading sV -> immediately start prefetching V[t+1] into sV!
            if (t + 1 < n_kv_tiles) {
                __syncthreads();
                load_tile_cp_async<D, BN, NUM_THREADS, true>(sV, v_seq_ptr, kv_stride, (t + 1) * BN, lk, tid);
                cp_async_commit();
            }
        }
    }

    // Epilogue: stage normalized BF16 output through SMEM for 100% coalesced STG.128!
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;

    // Wait for SMEM to be free before writing sOut = smem
    __syncthreads();
    __nv_bfloat162* sOut_bf2 = reinterpret_cast<__nv_bfloat162*>(smem);
    constexpr int ROW_BF2 = D / 2;

    const int sm_r0 = m_base + group_id;
    const int sm_r1 = sm_r0 + 8;
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        sOut_bf2[sm_r0 * ROW_BF2 + dt * 4 + tid_in_grp] = __floats2bfloat162_rn(
            o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        sOut_bf2[sm_r1 * ROW_BF2 + dt * 4 + tid_in_grp] = __floats2bfloat162_rn(
            o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
    }

    // Write LSE in parallel while SMEM stores complete
    if (tid_in_grp == 0) {
        if (u0 < max_u) {
            int q0_loc = GQA_PACK ? (u0 / group) : u0;
            int h0     = GQA_PACK ? (h_single + (u0 - q0_loc * group)) : h_single;
            lse[(size_t)h0 * total_q + (qs + q0_loc)] = m0 * scale + logf(l0);
        }
        if (u1 < max_u) {
            int q1_loc = GQA_PACK ? (u1 / group) : u1;
            int h1     = GQA_PACK ? (h_single + (u1 - q1_loc * group)) : h_single;
            lse[(size_t)h1 * total_q + (qs + q1_loc)] = m1 * scale + logf(l1);
        }
    }

    __syncthreads();

    // Coalesced 128-bit stores from sOut -> global out!
    uint4* sOut_u4 = smem;
    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_single) * D;
    constexpr int TOTAL_OUT_CHUNKS = BM * D_CHUNKS;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_OUT_CHUNKS; idx += NUM_THREADS) {
        int r = idx / D_CHUNKS;
        int c = idx % D_CHUNKS;
        int u = u_start + r;
        if (u < max_u) {
            int q_loc = GQA_PACK ? (u / group) : u;
            int hr    = GQA_PACK ? (u - q_loc * group) : 0;
            uint4* dst = reinterpret_cast<uint4*>(
                out_seq_base + (size_t)q_loc * q_stride + (size_t)hr * D + c * 8);
            *dst = sOut_u4[r * D_CHUNKS + c];
        }
    }
}

template <int D, int BM, int BN, bool Q_IN_REG, bool GQA_PACK>
static void launch_v2(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int max_u_max = GQA_PACK ? (max_seqlen_q * group) : max_seqlen_q;
    int num_tiles_max = (max_u_max + BM - 1) / BM;
    if (num_tiles_max == 0 || batch == 0 || total_q == 0) return;

    constexpr int D_CHUNKS = D / 8;
    size_t smem_bytes;
    if constexpr (Q_IN_REG) {
        size_t kv_bytes = (size_t)(2 * BN) * D_CHUNKS * sizeof(uint4);
        size_t qs_bytes = (size_t)(BM + 8) * D_CHUNKS * sizeof(uint4);
        smem_bytes = kv_bytes > qs_bytes ? kv_bytes : qs_bytes;
    } else {
        size_t q_bytes  = (size_t)BM * D_CHUNKS * sizeof(uint4);
        size_t kv_bytes = (size_t)(2 * BN) * D_CHUNKS * sizeof(uint4);
        smem_bytes = q_bytes + kv_bytes;
    }

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            sink_flash_attn_v2_kernel<D, BM, BN, Q_IN_REG, GQA_PACK>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        attr_set = true;
    }

    dim3 grid;
    if constexpr (GQA_PACK) {
        grid = dim3(batch, hkv, num_tiles_max);
    } else {
        grid = dim3(hq, num_tiles_max, batch);
    }
    dim3 block(BM * 2);
    sink_flash_attn_v2_kernel<D, BM, BN, Q_IN_REG, GQA_PACK><<<grid, block, smem_bytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
        out, lse, total_q, hq, hkv, group, num_tiles_max);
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
    (void)total_k;
    (void)max_seqlen_k;
    if (batch <= 0 || total_q <= 0 || max_seqlen_q <= 0) return;

    if (d == 64) {
        launch_v2<64, 64, 32, true, true>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 128) {
        launch_v2<128, 64, 64, true, true>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 256) {
        launch_v2<256, 64, 64, false, true>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
