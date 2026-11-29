#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

static constexpr float LOG2E = 1.44269504088896340736f;
static constexpr float LN2   = 0.69314718055994530942f;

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

template <int D, int ROWS, int NUM_THREADS>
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
        cp_async_ca_16(&smem[swz_idx<D_CHUNKS>(r, c)], src, valid ? 16 : 0);
    }
}

template <int D, int BM, int BN, bool Q_IN_REG>
__global__ void __launch_bounds__(BM * 2)
sink_flash_attn_v1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv,
    int num_q_tiles_max)
{
    constexpr int NUM_WARPS = BM / 16;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D_CHUNKS = D / 8;
    constexpr int K_STEPS = D / 16;
    constexpr int N_TILES = BN / 8;
    constexpr int D_TILES = D / 8;

    const int h = blockIdx.x;
    const int q_tile = num_q_tiles_max - 1 - blockIdx.y; // LPT reverse causal order
    const int seq_id = blockIdx.z;

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;
    const int q_start = q_tile * BM;
    if (q_start >= lq) return;

    const int ks = cu_seqlens_k[seq_id];
    const int ke = cu_seqlens_k[seq_id + 1];
    const int lk = ke - ks;

    const int group = hq / hkv;
    const int g = h / group;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;      // 0..7
    const int tid_in_grp = lane & 3;     // 0..3

    const int q_rows_valid = min(BM, lq - q_start);
    const int q_last = q_start + q_rows_valid - 1;
    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);

    const int min_vis_count = min(lk, q_start + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    extern __shared__ uint4 smem[];
    // Layout:
    // If Q_IN_REG:
    //   sK[0]: [BN, D_CHUNKS]
    //   sK[1]: [BN, D_CHUNKS]
    //   sV:    [BN, D_CHUNKS]
    //   Before K/V loop, sQ overlays sK[0] (BM <= BN or fits in 2*BN), sSink overlays after sQ.
    // If !Q_IN_REG:
    //   sQ:    [BM, D_CHUNKS]
    //   sK[0]: [BN, D_CHUNKS]
    //   sK[1]: [BN, D_CHUNKS]
    //   sV:    [BN, D_CHUNKS]
    //   Before K/V loop, sSink overlays sK[0].
    uint4* sQ    = smem;
    uint4* sK0   = Q_IN_REG ? smem : (smem + BM * D_CHUNKS);
    uint4* sK1   = sK0 + BN * D_CHUNKS;
    uint4* sV    = sK1 + BN * D_CHUNKS;
    uint4* sSink = Q_IN_REG ? (smem + BM * D_CHUNKS) : sK0;

    const int q_stride = hq * D;
    const int kv_stride = hkv * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h) * D;
    const __nv_bfloat16* k_seq_ptr = k + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* v_seq_ptr = v + ((size_t)ks * hkv + g) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    // 1. Load Q tile and 8 sink keys into SMEM
    load_tile_cp_async<D, BM, NUM_THREADS>(sQ, q_seq_ptr, q_stride, q_start, lq, tid);
    load_tile_cp_async<D, 8, NUM_THREADS>(sSink, sk_ptr, D, 0, 8, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    // Load Q into registers (if Q_IN_REG) and compute 8 sink logits simultaneously!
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

    // Initialize online softmax state (m_log2, l_sum) directly from the 8 sink tokens!
    // Sink values are 0, so O accumulator starts at 0.
    float ts0 = sink_s[0] * scale_log2;
    float ts1 = sink_s[1] * scale_log2;
    float ts2 = sink_s[2] * scale_log2;
    float ts3 = sink_s[3] * scale_log2;

    float m0 = fmaxf(ts0, ts1);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));

    float m1 = fmaxf(ts2, ts3);
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float l0 = exp2f(ts0 - m0) + exp2f(ts1 - m0);
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);

    float l1 = exp2f(ts2 - m1) + exp2f(ts3 - m1);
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

    if (n_kv_tiles > 0) {
        // Ensure all warps finished reading sQ and sSink before overwriting sK0 / sV
        __syncthreads();

        // Prefetch K[0] into sK0, V[0] into sV
        load_tile_cp_async<D, BN, NUM_THREADS>(sK0, k_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();
        load_tile_cp_async<D, BN, NUM_THREADS>(sV, v_seq_ptr, kv_stride, 0, lk, tid);
        cp_async_commit();

        const int row0_limit = q_start + m_base + group_id + causal_offset;
        const int row1_limit = row0_limit + 8;

        for (int t = 0; t < n_kv_tiles; ++t) {
            uint4* sK_cur  = (t & 1) ? sK1 : sK0;
            uint4* sK_next = (t & 1) ? sK0 : sK1;

            // Wait for K[t] (V[t] may still be in flight behind it -> wait<1>)
            cp_async_wait<1>();
            __syncthreads();

            // Prefetch K[t+1] into sK_next
            if (t + 1 < n_kv_tiles) {
                load_tile_cp_async<D, BN, NUM_THREADS>(sK_next, k_seq_ptr, kv_stride, (t + 1) * BN, lk, tid);
                cp_async_commit();
            }

            // Compute S = Q @ K[t]^T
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

                #pragma unroll
                for (int nt = 0; nt < N_TILES; nt += 2) {
                    uint32_t kb0, kb1, kb2, kb3;
                    int kr = nt * 8 + ((lane >> 4) << 3) + (lane & 7);
                    int kc = ks_i * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(kb0, kb1, kb2, kb3, &sK_cur[swz_idx<D_CHUNKS>(kr, kc)]);

                    mma_m16n8k16_bf16(
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                        qa0, qa1, qa2, qa3, kb0, kb1,
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
                    mma_m16n8k16_bf16(
                        s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3],
                        qa0, qa1, qa2, qa3, kb2, kb3,
                        s_acc[nt + 1][0], s_acc[nt + 1][1], s_acc[nt + 1][2], s_acc[nt + 1][3]);
                }
            }

            // Scale & causal mask (only needed when t >= n_full_tiles)
            if (t >= n_full_tiles) {
                const int k_base = t * BN;
                const int lim0 = min(lk - 1, row0_limit);
                const int lim1 = min(lk - 1, row1_limit);
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    int col1 = col0 + 1;
                    s_acc[nt][0] = (col0 <= lim0) ? (s_acc[nt][0] * scale_log2) : -INFINITY;
                    s_acc[nt][1] = (col1 <= lim0) ? (s_acc[nt][1] * scale_log2) : -INFINITY;
                    s_acc[nt][2] = (col0 <= lim1) ? (s_acc[nt][2] * scale_log2) : -INFINITY;
                    s_acc[nt][3] = (col1 <= lim1) ? (s_acc[nt][3] * scale_log2) : -INFINITY;
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    s_acc[nt][0] *= scale_log2;
                    s_acc[nt][1] *= scale_log2;
                    s_acc[nt][2] *= scale_log2;
                    s_acc[nt][3] *= scale_log2;
                }
            }

            // Online softmax update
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

            float alpha0 = exp2f(m0 - m0_new);
            float alpha1 = exp2f(m1 - m1_new);
            m0 = m0_new;
            m1 = m1_new;

            // Rescale O accumulator
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            // Exponentiate S -> P (packed bf16x2 directly into MMA A operands!) and accumulate l
            uint32_t p_reg[N_TILES / 2][4];
            float l0_tile = 0.0f;
            float l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                float p00 = exp2f(s_acc[nt][0] - m0);
                float p01 = exp2f(s_acc[nt][1] - m0);
                float p10 = exp2f(s_acc[nt][2] - m1);
                float p11 = exp2f(s_acc[nt][3] - m1);

                float q00 = exp2f(s_acc[nt + 1][0] - m0);
                float q01 = exp2f(s_acc[nt + 1][1] - m0);
                float q10 = exp2f(s_acc[nt + 1][2] - m1);
                float q11 = exp2f(s_acc[nt + 1][3] - m1);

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
            if (t + 1 < n_kv_tiles) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            // Compute O += P @ V[t]
            #pragma unroll
            for (int nt_pair = 0; nt_pair < N_TILES / 2; ++nt_pair) {
                uint32_t pa0 = p_reg[nt_pair][0];
                uint32_t pa1 = p_reg[nt_pair][1];
                uint32_t pa2 = p_reg[nt_pair][2];
                uint32_t pa3 = p_reg[nt_pair][3];

                int vr = nt_pair * 16 + (lane & 15);
                #pragma unroll
                for (int dt = 0; dt < D_TILES; dt += 2) {
                    uint32_t vb0, vb1, vb2, vb3;
                    int vc = dt + (lane >> 4);
                    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &sV[swz_idx<D_CHUNKS>(vr, vc)]);

                    mma_m16n8k16_bf16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pa0, pa1, pa2, pa3, vb0, vb1,
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                    mma_m16n8k16_bf16(
                        o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3],
                        pa0, pa1, pa2, pa3, vb2, vb3,
                        o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3]);
                }
            }

            if (t + 1 < n_kv_tiles) {
                __syncthreads();
                load_tile_cp_async<D, BN, NUM_THREADS>(sV, v_seq_ptr, kv_stride, (t + 1) * BN, lk, tid);
                cp_async_commit();
            }
        }
    }

    // Epilogue: normalize O and write out & lse
    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;

    const int r0_local = q_start + m_base + group_id;
    const int r1_local = r0_local + 8;

    __nv_bfloat16* out_seq_ptr = out + ((size_t)qs * hq + h) * D;

    if (r0_local < lq) {
        __nv_bfloat162* out_row0 = reinterpret_cast<__nv_bfloat162*>(
            out_seq_ptr + (size_t)r0_local * q_stride);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            out_row0[dt * 4 + tid_in_grp] = __floats2bfloat162_rn(
                o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (tid_in_grp == 0) {
            lse[(size_t)h * total_q + (qs + r0_local)] = m0 * LN2 + logf(l0);
        }
    }

    if (r1_local < lq) {
        __nv_bfloat162* out_row1 = reinterpret_cast<__nv_bfloat162*>(
            out_seq_ptr + (size_t)r1_local * q_stride);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            out_row1[dt * 4 + tid_in_grp] = __floats2bfloat162_rn(
                o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (tid_in_grp == 0) {
            lse[(size_t)h * total_q + (qs + r1_local)] = m1 * LN2 + logf(l1);
        }
    }
}

template <int D, int BM, int BN, bool Q_IN_REG>
static void launch_v1(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int num_q_tiles_max = (max_seqlen_q + BM - 1) / BM;
    if (num_q_tiles_max == 0 || batch == 0 || total_q == 0) return;

    constexpr int D_CHUNKS = D / 8;
    size_t smem_bytes;
    if constexpr (Q_IN_REG) {
        size_t kv_bytes = (size_t)(3 * BN) * D_CHUNKS * sizeof(uint4);
        size_t qs_bytes = (size_t)(BM + 8) * D_CHUNKS * sizeof(uint4);
        smem_bytes = kv_bytes > qs_bytes ? kv_bytes : qs_bytes;
    } else {
        size_t q_bytes  = (size_t)BM * D_CHUNKS * sizeof(uint4);
        size_t kv_bytes = (size_t)(3 * BN) * D_CHUNKS * sizeof(uint4);
        smem_bytes = q_bytes + kv_bytes;
    }

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            sink_flash_attn_v1_kernel<D, BM, BN, Q_IN_REG>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        attr_set = true;
    }

    dim3 grid(hq, num_q_tiles_max, batch);
    dim3 block(BM * 2); // BM/16 warps * 32 threads
    sink_flash_attn_v1_kernel<D, BM, BN, Q_IN_REG><<<grid, block, smem_bytes>>>(
        q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
        out, lse, total_q, hq, hkv, num_q_tiles_max);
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
        launch_v1<64, 64, 64, true>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 128) {
        launch_v1<128, 64, 64, true>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 256) {
        launch_v1<256, 64, 32, false>(
            q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k,
            out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
