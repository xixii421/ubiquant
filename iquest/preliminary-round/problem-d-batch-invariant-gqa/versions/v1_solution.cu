#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int GQA_GROUP = 6;
constexpr int PREFILL_BM = 16;   // tokens per CTA (x 6 heads = 96 Q rows across 6 warps)
constexpr int PREFILL_BN = 64;   // KV tokens per SMEM tile
constexpr int DECODE_BN = 64;    // KV tokens per SMEM tile (4 warps x 16 tokens/warp)
constexpr int MAX_BATCH = 8;
constexpr int MAX_HKV = 8;
constexpr int MAX_SPLITS = 64;

constexpr float LN2 = 0.6931471805599453f;                 // ln(2)
constexpr float SCALE_LOG2E = 0.12751743173355548f;        // (1 / sqrt(128)) * log2(e)

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t dst = smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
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

__device__ __forceinline__ float ex2_approx(float x) {
    float res;
    asm volatile("ex2.approx.f32 %0, %1;\n" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ uint32_t pack_bf162(float f0, float f1) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<uint32_t*>(&b2);
}

// Canonicalize -0.0f -> +0.0f bit-exact (prevents +0/-0 mismatch across chunk/batch layouts)
__device__ __forceinline__ float canon_zero(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) == 0u) return 0.0f;
    return x;
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

// Deterministic split size strictly as a function of visible_len ONLY -> 100% batch-invariant
__device__ __host__ __forceinline__ int get_decode_split_size(int visible_len) {
    if (visible_len <= 128) return 128;    // 1 split
    if (visible_len <= 2048) return 128;   // 512 -> 4 splits, 2048 -> 16 splits
    if (visible_len <= 12288) return 256;  // 4096 -> 16, 8192 -> 32 splits
    if (visible_len <= 24576) return 512;  // 16384 -> 32 splits
    return 1024;                           // 32768 -> 32, 65536 -> 64 splits
}

// Cooperative load of a [BN, 128] BF16 tile of K or V into XOR-swizzled SMEM
template <int BN, int NUM_THREADS>
__device__ __forceinline__ void load_kv_tile_async(
    __nv_bfloat16* __restrict__ smem_tile,
    const __nv_bfloat16* __restrict__ gmem_base, // points to [k_start, hkv_idx, 0]
    int kv_stride_elems,                          // hkv * 128
    int tile_k_start,
    int lk,
    int tid) {
    // BN * 16 uint4 vectors total
    constexpr int TOTAL_VECS = BN * 16;
    #pragma unroll
    for (int i = tid; i < TOTAL_VECS; i += NUM_THREADS) {
        int r = i >> 4;
        int c = i & 15;
        int swz_c = c ^ (r & 7);
        __nv_bfloat16* dst = smem_tile + ((r << 4) + swz_c) * 8;
        int k_idx = tile_k_start + r;
        if (k_idx < lk) {
            const __nv_bfloat16* src = gmem_base + (size_t)k_idx * kv_stride_elems + (c << 3);
            cp_async_cg_16(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
}

// ============================================================================
// PREFILL KERNEL (is_decode == 0)
// 6 warps (192 threads) per CTA:
//   - Each CTA owns 16 query tokens x 6 heads (1 full GQA group for 1 hkv)
//   - Warp w (0..5) computes head hkv*6 + w for all 16 tokens independently
//   - Fixed K/V tile BN=64 starting strictly at logical key indices 0, 64, 128, ...
//   - 2-stage cp.async pipeline for K and V (64 KB SMEM -> 2 CTAs/SM on H20)
//   - 100% batch-invariant AND chunk-invariant (including seq_q=1 tail chunks)
// ============================================================================
__global__ void __launch_bounds__(192, 2)
prefill_gqa_kernel(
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
    int hkv) {
    const int hkv_idx = blockIdx.x;
    const int global_tile = blockIdx.y;

    // Map global_tile -> (req_b, local_tile_reversed) directly on GPU (<= 7 requests)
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
        int nt = (seq_q + PREFILL_BM - 1) >> 4;
        if (global_tile < acc_tiles + nt) {
            req_b = b;
            q_start = qs;
            q_end = qe;
            k_start = cu_k[b];
            lk = cu_k[b + 1] - k_start;
            // Schedule longest tiles first for causal load balancing!
            local_tile = (nt - 1) - (global_tile - acc_tiles);
            break;
        }
        acc_tiles += nt;
    }
    if (req_b < 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..5 -> query head within GQA group
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int tid4 = lane & 3;      // 0..3

    const int q_tile_base = q_start + local_tile * PREFILL_BM;
    const int head_q = hkv_idx * GQA_GROUP + warp_id;

    // Load visible_len for all 16 tokens in this tile into SMEM
    extern __shared__ char smem_raw[];
    // 2 stages of K [64, 128] BF16 (32 KB) + 2 stages of V [64, 128] BF16 (32 KB)
    __nv_bfloat16* smem_K0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* smem_K1 = smem_K0 + PREFILL_BN * HEAD_DIM;
    __nv_bfloat16* smem_V0 = smem_K1 + PREFILL_BN * HEAD_DIM;
    __nv_bfloat16* smem_V1 = smem_V0 + PREFILL_BN * HEAD_DIM;
    int* smem_vis = reinterpret_cast<int*>(smem_V1 + PREFILL_BN * HEAD_DIM); // 16 ints

    if (tid < PREFILL_BM) {
        int row = q_tile_base + tid;
        int vlen = 0;
        if (row < q_end) {
            int pos = q_pos[row];
            int lim = pos + 1;
            if (lim > lk) lim = lk;
            if (lim > 0) vlen = lim;
        }
        smem_vis[tid] = vlen;
    }
    __syncthreads();

    // Compute min_vis (over valid rows) and max_vis (over all 16 rows)
    int max_vis = 0;
    int min_vis = lk;
    #pragma unroll
    for (int r = 0; r < PREFILL_BM; ++r) {
        int v = smem_vis[r];
        if (v > max_vis) max_vis = v;
        if (q_tile_base + r < q_end) {
            if (v < min_vis) min_vis = v;
        }
    }

    const int row0 = q_tile_base + gid;
    const int row1 = q_tile_base + gid + 8;
    const bool valid0 = (row0 < q_end);
    const bool valid1 = (row1 < q_end);
    const int vis0 = smem_vis[gid];
    const int vis1 = smem_vis[gid + 8];

    // Fast exit if entire Q tile has empty visible sets
    if (max_vis == 0) {
        if (valid0) {
            uint32_t* o_ptr = reinterpret_cast<uint32_t*>(
                O + ((size_t)row0 * hq + head_q) * HEAD_DIM);
            #pragma unroll
            for (int c = tid4; c < 64; c += 4) o_ptr[c] = 0u;
            if (tid4 == 0) LSE[(size_t)row0 * hq + head_q] = -INFINITY;
        }
        if (valid1) {
            uint32_t* o_ptr = reinterpret_cast<uint32_t*>(
                O + ((size_t)row1 * hq + head_q) * HEAD_DIM);
            #pragma unroll
            for (int c = tid4; c < 64; c += 4) o_ptr[c] = 0u;
            if (tid4 == 0) LSE[(size_t)row1 * hq + head_q] = -INFINITY;
        }
        return;
    }

    // Load Q[16, 128] for this warp's head_q directly into registers (32 uint32)
    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_row0_ptr = valid0 ? (Q + ((size_t)row0 * hq + head_q) * HEAD_DIM) : nullptr;
    const __nv_bfloat16* q_row1_ptr = valid1 ? (Q + ((size_t)row1 * hq + head_q) * HEAD_DIM) : nullptr;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int d0 = kt * 16 + tid4 * 2;
        int d1 = d0 + 8;
        q_reg[kt][0] = valid0 ? *reinterpret_cast<const uint32_t*>(q_row0_ptr + d0) : 0u;
        q_reg[kt][1] = valid1 ? *reinterpret_cast<const uint32_t*>(q_row1_ptr + d0) : 0u;
        q_reg[kt][2] = valid0 ? *reinterpret_cast<const uint32_t*>(q_row0_ptr + d1) : 0u;
        q_reg[kt][3] = valid1 ? *reinterpret_cast<const uint32_t*>(q_row1_ptr + d1) : 0u;
    }

    // Output accumulators O[16, 128] FP32 (16 n=8 tiles x 4 floats = 64 regs)
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* K_base = K + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;
    const __nv_bfloat16* V_base = V + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;

    const int num_tiles = (max_vis + PREFILL_BN - 1) >> 6;
    const int num_full_tiles = min_vis >> 6;

    // Precompute lane-invariant indices for ldmatrix
    const int mat_id = lane >> 3;
    const int lane_r7 = lane & 7;
    const int k_mat_r_off = (mat_id >= 2 ? 8 : 0) + lane_r7;
    const int k_mat_c_off = (mat_id & 1);
    const int v_mat_r_off = ((mat_id & 1) ? 8 : 0) + lane_r7;
    const int v_mat_c_off = (mat_id >= 2 ? 1 : 0);

    // Stage 0 prefetch: K[0] and V[0]
    load_kv_tile_async<PREFILL_BN, 192>(smem_K0, K_base, kv_stride, 0, lk, tid);
    load_kv_tile_async<PREFILL_BN, 192>(smem_V0, V_base, kv_stride, 0, lk, tid);
    cp_async_commit();

    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        const int stage = tile_idx & 1;
        const int next_tile = tile_idx + 1;

        // Prefetch next K & V tile into alternate stage
        if (next_tile < num_tiles) {
            __nv_bfloat16* next_K = (stage == 0) ? smem_K1 : smem_K0;
            __nv_bfloat16* next_V = (stage == 0) ? smem_V1 : smem_V0;
            load_kv_tile_async<PREFILL_BN, 192>(next_K, K_base, kv_stride, next_tile * PREFILL_BN, lk, tid);
            load_kv_tile_async<PREFILL_BN, 192>(next_V, V_base, kv_stride, next_tile * PREFILL_BN, lk, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        __nv_bfloat16* cur_K = (stage == 0) ? smem_K0 : smem_K1;
        __nv_bfloat16* cur_V = (stage == 0) ? smem_V0 : smem_V1;

        // 1. S = Q @ K^T -> [16, 64] FP32 (8 n=8 tiles x 4 floats)
        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t a0 = q_reg[kt][0];
            uint32_t a1 = q_reg[kt][1];
            uint32_t a2 = q_reg[kt][2];
            uint32_t a3 = q_reg[kt][3];
            int c_base = kt * 2 + k_mat_c_off;

            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                int r = nt2 * 16 + k_mat_r_off;
                int swz_c = c_base ^ (r & 7);
                uint32_t addr = smem_u32(cur_K + ((r << 4) + swz_c) * 8);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, addr);

                int n0 = nt2 * 2;
                mma_m16n8k16_bf16(
                    s[n0][0], s[n0][1], s[n0][2], s[n0][3],
                    a0, a1, a2, a3, b0_0, b1_0,
                    s[n0][0], s[n0][1], s[n0][2], s[n0][3]);
                mma_m16n8k16_bf16(
                    s[n0 + 1][0], s[n0 + 1][1], s[n0 + 1][2], s[n0 + 1][3],
                    a0, a1, a2, a3, b0_1, b1_1,
                    s[n0 + 1][0], s[n0 + 1][1], s[n0 + 1][2], s[n0 + 1][3]);
            }
        }

        // 2. Online Softmax + P packing
        uint32_t p_reg[4][4]; // 4 k=16 tiles x 4 uint32 (A operand for P @ V)
        const int tile_k_start = tile_idx * PREFILL_BN;

        if (tile_idx < num_full_tiles) {
            // FAST UNMASKED PATH: every valid row has all 64 keys visible!
            float mt0 = -INFINITY, mt1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] *= SCALE_LOG2E;
                s[nt][1] *= SCALE_LOG2E;
                s[nt][2] *= SCALE_LOG2E;
                s[nt][3] *= SCALE_LOG2E;
                mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
                mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
            }
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

            float m0_new = fmaxf(m0, mt0);
            float m1_new = fmaxf(m1, mt1);
            float alpha0 = (tile_idx == 0) ? 0.0f : ex2_approx(m0 - m0_new);
            float alpha1 = (tile_idx == 0) ? 0.0f : ex2_approx(m1 - m1_new);

            float lt0 = 0.0f, lt1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p0 = ex2_approx(s[nt][0] - m0_new);
                float p1 = ex2_approx(s[nt][1] - m0_new);
                float p2 = ex2_approx(s[nt][2] - m1_new);
                float p3 = ex2_approx(s[nt][3] - m1_new);
                lt0 += (p0 + p1);
                lt1 += (p2 + p3);
                int kt = nt >> 1;
                if ((nt & 1) == 0) {
                    p_reg[kt][0] = pack_bf162(p0, p1);
                    p_reg[kt][1] = pack_bf162(p2, p3);
                } else {
                    p_reg[kt][2] = pack_bf162(p0, p1);
                    p_reg[kt][3] = pack_bf162(p2, p3);
                }
            }
            lt0 += __shfl_xor_sync(0xffffffff, lt0, 1);
            lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
            lt1 += __shfl_xor_sync(0xffffffff, lt1, 1);
            lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);

            m0 = m0_new;
            m1 = m1_new;
            l0 = l0 * alpha0 + lt0;
            l1 = l1 * alpha1 + lt1;

            if (tile_idx > 0) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
            }

            // 3. O += P @ V
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int r = kt * 16 + v_mat_r_off;
                uint32_t a0 = p_reg[kt][0];
                uint32_t a1 = p_reg[kt][1];
                uint32_t a2 = p_reg[kt][2];
                uint32_t a3 = p_reg[kt][3];

                #pragma unroll
                for (int dt2 = 0; dt2 < 8; ++dt2) {
                    int c = dt2 * 2 + v_mat_c_off;
                    int swz_c = c ^ (r & 7);
                    uint32_t addr = smem_u32(cur_V + ((r << 4) + swz_c) * 8);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, addr);

                    int d0 = dt2 * 2;
                    mma_m16n8k16_bf16(
                        o_acc[d0][0], o_acc[d0][1], o_acc[d0][2], o_acc[d0][3],
                        a0, a1, a2, a3, b0_0, b1_0,
                        o_acc[d0][0], o_acc[d0][1], o_acc[d0][2], o_acc[d0][3]);
                    mma_m16n8k16_bf16(
                        o_acc[d0 + 1][0], o_acc[d0 + 1][1], o_acc[d0 + 1][2], o_acc[d0 + 1][3],
                        a0, a1, a2, a3, b0_1, b1_1,
                        o_acc[d0 + 1][0], o_acc[d0 + 1][1], o_acc[d0 + 1][2], o_acc[d0 + 1][3]);
                }
            }
        } else {
            // MASKED / CAUSAL TAIL PATH (100% identical math for active lanes; untouched state for inactive rows)
            const bool active0 = (tile_k_start < vis0);
            const bool active1 = (tile_k_start < vis1);

            float mt0 = -INFINITY, mt1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int j0 = tile_k_start + nt * 8 + tid4 * 2;
                int j1 = j0 + 1;
                s[nt][0] = (j0 < vis0) ? (s[nt][0] * SCALE_LOG2E) : -INFINITY;
                s[nt][1] = (j1 < vis0) ? (s[nt][1] * SCALE_LOG2E) : -INFINITY;
                s[nt][2] = (j0 < vis1) ? (s[nt][2] * SCALE_LOG2E) : -INFINITY;
                s[nt][3] = (j1 < vis1) ? (s[nt][3] * SCALE_LOG2E) : -INFINITY;
                mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
                mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
            }
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

            float m0_new = active0 ? fmaxf(m0, mt0) : m0;
            float m1_new = active1 ? fmaxf(m1, mt1) : m1;
            float alpha0 = active0 ? ((tile_idx == 0) ? 0.0f : ex2_approx(m0 - m0_new)) : 1.0f;
            float alpha1 = active1 ? ((tile_idx == 0) ? 0.0f : ex2_approx(m1 - m1_new)) : 1.0f;

            float lt0 = 0.0f, lt1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int j0 = tile_k_start + nt * 8 + tid4 * 2;
                int j1 = j0 + 1;
                float p0 = (j0 < vis0) ? ex2_approx(s[nt][0] - m0_new) : 0.0f;
                float p1 = (j1 < vis0) ? ex2_approx(s[nt][1] - m0_new) : 0.0f;
                float p2 = (j0 < vis1) ? ex2_approx(s[nt][2] - m1_new) : 0.0f;
                float p3 = (j1 < vis1) ? ex2_approx(s[nt][3] - m1_new) : 0.0f;
                lt0 += (p0 + p1);
                lt1 += (p2 + p3);
                int kt = nt >> 1;
                if ((nt & 1) == 0) {
                    p_reg[kt][0] = pack_bf162(p0, p1);
                    p_reg[kt][1] = pack_bf162(p2, p3);
                } else {
                    p_reg[kt][2] = pack_bf162(p0, p1);
                    p_reg[kt][3] = pack_bf162(p2, p3);
                }
            }
            lt0 += __shfl_xor_sync(0xffffffff, lt0, 1);
            lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
            lt1 += __shfl_xor_sync(0xffffffff, lt1, 1);
            lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);

            if (active0) {
                m0 = m0_new;
                l0 = l0 * alpha0 + lt0;
            }
            if (active1) {
                m1 = m1_new;
                l1 = l1 * alpha1 + lt1;
            }

            if (tile_idx > 0) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (active0) { o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0; }
                    if (active1) { o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1; }
                }
            }

            // O += P @ V (only commit updates for active rows so inactive rows stay bit-untouched!)
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int r = kt * 16 + v_mat_r_off;
                uint32_t a0 = p_reg[kt][0];
                uint32_t a1 = p_reg[kt][1];
                uint32_t a2 = p_reg[kt][2];
                uint32_t a3 = p_reg[kt][3];

                #pragma unroll
                for (int dt2 = 0; dt2 < 8; ++dt2) {
                    int c = dt2 * 2 + v_mat_c_off;
                    int swz_c = c ^ (r & 7);
                    uint32_t addr = smem_u32(cur_V + ((r << 4) + swz_c) * 8);
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, addr);

                    int d0 = dt2 * 2;
                    float n0, n1, n2, n3;
                    mma_m16n8k16_bf16(
                        n0, n1, n2, n3,
                        a0, a1, a2, a3, b0_0, b1_0,
                        o_acc[d0][0], o_acc[d0][1], o_acc[d0][2], o_acc[d0][3]);
                    if (active0) { o_acc[d0][0] = n0; o_acc[d0][1] = n1; }
                    if (active1) { o_acc[d0][2] = n2; o_acc[d0][3] = n3; }

                    mma_m16n8k16_bf16(
                        n0, n1, n2, n3,
                        a0, a1, a2, a3, b0_1, b1_1,
                        o_acc[d0 + 1][0], o_acc[d0 + 1][1], o_acc[d0 + 1][2], o_acc[d0 + 1][3]);
                    if (active0) { o_acc[d0 + 1][0] = n0; o_acc[d0 + 1][1] = n1; }
                    if (active1) { o_acc[d0 + 1][2] = n2; o_acc[d0 + 1][3] = n3; }
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize, canonicalize -0.0 -> +0.0, write BF16 O and FP32 LSE
    if (valid0) {
        uint32_t* o_ptr = reinterpret_cast<uint32_t*>(
            O + ((size_t)row0 * hq + head_q) * HEAD_DIM);
        if (vis0 > 0) {
            float inv_l = 1.0f / l0;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float v0 = canon_zero(o_acc[dt][0] * inv_l);
                float v1 = canon_zero(o_acc[dt][1] * inv_l);
                o_ptr[dt * 4 + tid4] = pack_bf162(v0, v1);
            }
            if (tid4 == 0) {
                LSE[(size_t)row0 * hq + head_q] = canon_zero(m0 * LN2 + logf(l0));
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) o_ptr[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)row0 * hq + head_q] = -INFINITY;
        }
    }

    if (valid1) {
        uint32_t* o_ptr = reinterpret_cast<uint32_t*>(
            O + ((size_t)row1 * hq + head_q) * HEAD_DIM);
        if (vis1 > 0) {
            float inv_l = 1.0f / l1;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float v0 = canon_zero(o_acc[dt][2] * inv_l);
                float v1 = canon_zero(o_acc[dt][3] * inv_l);
                o_ptr[dt * 4 + tid4] = pack_bf162(v0, v1);
            }
            if (tid4 == 0) {
                LSE[(size_t)row1 * hq + head_q] = canon_zero(m1 * LN2 + logf(l1));
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) o_ptr[dt * 4 + tid4] = 0u;
            if (tid4 == 0) LSE[(size_t)row1 * hq + head_q] = -INFINITY;
        }
    }
}

// ============================================================================
// DECODE KERNEL (is_decode == 1)
// Single-Kernel Tensor-Core Split-KV with Deterministic Last-CTA Reduction!
// - 4 warps (128 threads) per CTA, 2-stage cp.async pipeline (64 KB SMEM -> 3 CTAs/SM on H20)
// - Each CTA processes one split of (decode_req, hkv)
// - Within each 64-token KV step, warp w (0..3) computes 16 tokens for all 6 heads via mma.sync
//   (using half-register optimization: rows 8..15 unused -> ~70 regs/thread!)
// - Warps combine in fixed order 0..3 -> writes partial_O/m/l -> atomicAdd -> last CTA reduces
//   splits strictly in fixed order 0..num_splits-1 via L1-bypassing ld.global.cg!
// - ZERO CPU sync, ZERO cudaMemset, ZERO second kernel launch, 100% batch-invariant!
// ============================================================================
__global__ void __launch_bounds__(128, 3)
decode_gqa_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int* __restrict__ cu_q,
    const int* __restrict__ cu_k,
    const int* __restrict__ q_pos,
    const int* __restrict__ is_decode,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ ws_O,      // [MAX_BATCH * MAX_HKV * MAX_SPLITS * 6 * 128]
    float* __restrict__ ws_m,      // [MAX_BATCH * MAX_HKV * MAX_SPLITS * 6]
    float* __restrict__ ws_l,      // [MAX_BATCH * MAX_HKV * MAX_SPLITS * 6]
    int* __restrict__ ws_counters, // [MAX_BATCH * MAX_HKV]
    int batch,
    int hq,
    int hkv) {
    const int hkv_idx = blockIdx.x;
    const int global_split = blockIdx.y;

    // Map global_split -> (decode_slot, q_row, k_start, visible_len, split_id, num_splits, split_size)
    int q_row = -1;
    int k_start = 0;
    int visible_len = 0;
    int split_id = 0;
    int num_splits = 1;
    int split_size = 128;
    int slot_req = 0;
    int acc_splits = 0;

    for (int b = 0; b < batch; ++b) {
        if (is_decode[b] == 0) continue;
        int qs = cu_q[b];
        int qe = cu_q[b + 1];
        int ks = cu_k[b];
        int lk = cu_k[b + 1] - ks;
        for (int qr = qs; qr < qe; ++qr) {
            int pos = q_pos[qr];
            int vis = pos + 1;
            if (vis > lk) vis = lk;
            if (vis < 0) vis = 0;
            int ssz = get_decode_split_size(vis);
            int ns = (vis == 0) ? 1 : ((vis + ssz - 1) / ssz);
            if (global_split < acc_splits + ns) {
                q_row = qr;
                k_start = ks;
                visible_len = vis;
                split_id = global_split - acc_splits;
                num_splits = ns;
                split_size = ssz;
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
    const int gid = lane >> 2;      // 0..7 (0..5 are our 6 query heads!)
    const int tid4 = lane & 3;      // 0..3

    // Fast path for empty visible set
    if (visible_len == 0) {
        // 128 threads write 6 * 128 BF16 zeros & 6 -inf LSE
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int h = hkv_idx * GQA_GROUP + g;
            O[((size_t)q_row * hq + h) * HEAD_DIM + tid] = __float2bfloat16(0.0f);
        }
        if (tid < GQA_GROUP) {
            LSE[(size_t)q_row * hq + hkv_idx * GQA_GROUP + tid] = -INFINITY;
        }
        return;
    }

    const int split_start = split_id * split_size;
    int split_end = split_start + split_size;
    if (split_end > visible_len) split_end = visible_len;

    // Shared memory layout:
    // K0 [64, 128] BF16 (16 KB) + K1 [64, 128] BF16 (16 KB)
    // V0 [64, 128] BF16 (16 KB) + V1 [64, 128] BF16 (16 KB)
    // Total = 64 KB! (Reused after loop for warp reduction and last-CTA reduction!)
    extern __shared__ char smem_raw[];
    __nv_bfloat16* smem_K0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* smem_K1 = smem_K0 + DECODE_BN * HEAD_DIM;
    __nv_bfloat16* smem_V0 = smem_K1 + DECODE_BN * HEAD_DIM;
    __nv_bfloat16* smem_V1 = smem_V0 + DECODE_BN * HEAD_DIM;

    // Load Q[6, 128] into half-registers (rows 0..5 -> gid 0..5; rows 8..15 unused = 0)
    uint32_t q_r0[8], q_r2[8];
    const __nv_bfloat16* q_head_ptr = (gid < GQA_GROUP)
        ? (Q + ((size_t)q_row * hq + hkv_idx * GQA_GROUP + gid) * HEAD_DIM)
        : nullptr;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int d0 = kt * 16 + tid4 * 2;
        int d1 = d0 + 8;
        q_r0[kt] = (gid < GQA_GROUP) ? *reinterpret_cast<const uint32_t*>(q_head_ptr + d0) : 0u;
        q_r2[kt] = (gid < GQA_GROUP) ? *reinterpret_cast<const uint32_t*>(q_head_ptr + d1) : 0u;
    }

    // Half-register O accumulators: only rows 0..7 (d0, d1) kept -> 32 regs!
    float o_acc[16][2];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
    }
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const int kv_stride = hkv * HEAD_DIM;
    const __nv_bfloat16* K_base = K + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;
    const __nv_bfloat16* V_base = V + (size_t)k_start * kv_stride + hkv_idx * HEAD_DIM;

    const int split_len = split_end - split_start;
    const int num_steps = (split_len + DECODE_BN - 1) >> 6;

    // Precompute ldmatrix offsets
    const int mat_id = lane >> 3;
    const int lane_r7 = lane & 7;
    const int k_mat_r_off = warp_id * 16 + (mat_id >= 2 ? 8 : 0) + lane_r7;
    const int k_mat_c_off = (mat_id & 1);
    const int v_mat_r_off = warp_id * 16 + ((mat_id & 1) ? 8 : 0) + lane_r7;
    const int v_mat_c_off = (mat_id >= 2 ? 1 : 0);

    // Stage 0 prefetch
    load_kv_tile_async<DECODE_BN, 128>(smem_K0, K_base, kv_stride, split_start, split_end, tid);
    load_kv_tile_async<DECODE_BN, 128>(smem_V0, V_base, kv_stride, split_start, split_end, tid);
    cp_async_commit();

    for (int step = 0; step < num_steps; ++step) {
        const int stage = step & 1;
        const int next_step = step + 1;
        if (next_step < num_steps) {
            __nv_bfloat16* next_K = (stage == 0) ? smem_K1 : smem_K0;
            __nv_bfloat16* next_V = (stage == 0) ? smem_V1 : smem_V0;
            int next_k_start = split_start + next_step * DECODE_BN;
            load_kv_tile_async<DECODE_BN, 128>(next_K, K_base, kv_stride, next_k_start, split_end, tid);
            load_kv_tile_async<DECODE_BN, 128>(next_V, V_base, kv_stride, next_k_start, split_end, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int warp_k_start = split_start + step * DECODE_BN + warp_id * 16;
        if (warp_k_start < split_end) {
            __nv_bfloat16* cur_K = (stage == 0) ? smem_K0 : smem_K1;
            __nv_bfloat16* cur_V = (stage == 0) ? smem_V0 : smem_V1;

            // S = Q[6, 128] @ K[16, 128]^T -> 2 n=8 tiles (4 floats for rows 0..7)
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float dummy0 = 0.0f, dummy1 = 0.0f;

            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int c_base = kt * 2 + k_mat_c_off;
                int swz_c = c_base ^ (k_mat_r_off & 7);
                uint32_t addr = smem_u32(cur_K + ((k_mat_r_off << 4) + swz_c) * 8);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, addr);

                mma_m16n8k16_bf16(
                    s0, s1, dummy0, dummy1,
                    q_r0[kt], 0u, q_r2[kt], 0u, b0_0, b1_0,
                    s0, s1, 0.0f, 0.0f);
                mma_m16n8k16_bf16(
                    s2, s3, dummy0, dummy1,
                    q_r0[kt], 0u, q_r2[kt], 0u, b0_1, b1_1,
                    s2, s3, 0.0f, 0.0f);
            }

            // Online softmax over this warp's 16 keys
            int j0 = warp_k_start + tid4 * 2;
            int j1 = j0 + 1;
            int j2 = j0 + 8;
            int j3 = j2 + 1;

            s0 = (j0 < split_end) ? (s0 * SCALE_LOG2E) : -INFINITY;
            s1 = (j1 < split_end) ? (s1 * SCALE_LOG2E) : -INFINITY;
            s2 = (j2 < split_end) ? (s2 * SCALE_LOG2E) : -INFINITY;
            s3 = (j3 < split_end) ? (s3 * SCALE_LOG2E) : -INFINITY;

            float mt = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffff, mt, 2));

            float m_new = fmaxf(m_cur, mt);
            float alpha = (step == 0) ? 0.0f : ex2_approx(m_cur - m_new);

            float p0 = (j0 < split_end) ? ex2_approx(s0 - m_new) : 0.0f;
            float p1 = (j1 < split_end) ? ex2_approx(s1 - m_new) : 0.0f;
            float p2 = (j2 < split_end) ? ex2_approx(s2 - m_new) : 0.0f;
            float p3 = (j3 < split_end) ? ex2_approx(s3 - m_new) : 0.0f;

            float lt = (p0 + p1) + (p2 + p3);
            lt += __shfl_xor_sync(0xffffffff, lt, 1);
            lt += __shfl_xor_sync(0xffffffff, lt, 2);

            m_cur = m_new;
            l_cur = l_cur * alpha + lt;

            if (step > 0) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }

            uint32_t pa0 = pack_bf162(p0, p1);
            uint32_t pa2 = pack_bf162(p2, p3);

            // O += P[6, 16] @ V[16, 128]
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                int c = dt2 * 2 + v_mat_c_off;
                int swz_c = c ^ (v_mat_r_off & 7);
                uint32_t addr = smem_u32(cur_V + ((v_mat_r_off << 4) + swz_c) * 8);
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, addr);

                int d0 = dt2 * 2;
                mma_m16n8k16_bf16(
                    o_acc[d0][0], o_acc[d0][1], dummy0, dummy1,
                    pa0, 0u, pa2, 0u, b0_0, b1_0,
                    o_acc[d0][0], o_acc[d0][1], 0.0f, 0.0f);
                mma_m16n8k16_bf16(
                    o_acc[d0 + 1][0], o_acc[d0 + 1][1], dummy0, dummy1,
                    pa0, 0u, pa2, 0u, b0_1, b1_1,
                    o_acc[d0 + 1][0], o_acc[d0 + 1][1], 0.0f, 0.0f);
            }
        }
        __syncthreads();
    }

    // ---- Cross-warp reduction inside the CTA (strictly fixed order w = 0, 1, 2, 3) ----
    // Reuse SMEM:
    //   warp_O: [4, 6, 128] floats (12 KB)
    //   warp_m: [4, 6] floats
    //   warp_l: [4, 6] floats
    float* smem_wO = reinterpret_cast<float*>(smem_raw);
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

    // 128 threads: tid handles dimension d = tid for all 6 heads!
    float split_m[GQA_GROUP];
    float split_l[GQA_GROUP];
    float split_o[GQA_GROUP];

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        float mg = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float mw = smem_wm[w * GQA_GROUP + g];
            if (mw > mg) mg = mw;
        }
        float lg = 0.0f;
        float og = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float lw = smem_wl[w * GQA_GROUP + g];
            if (lw > 0.0f) {
                float scale_w = ex2_approx(smem_wm[w * GQA_GROUP + g] - mg);
                lg = fmaf(lw, scale_w, lg);
                og = fmaf(smem_wO[(w * GQA_GROUP + g) * HEAD_DIM + tid], scale_w, og);
            }
        }
        split_m[g] = mg;
        split_l[g] = lg;
        split_o[g] = og;
    }

    // If num_splits == 1: write O and LSE directly (ZERO workspace/atomic traffic!)
    if (num_splits == 1) {
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            int h = hkv_idx * GQA_GROUP + g;
            float inv_l = 1.0f / split_l[g];
            float out_val = canon_zero(split_o[g] * inv_l);
            O[((size_t)q_row * hq + h) * HEAD_DIM + tid] = __float2bfloat16_rn(out_val);
            if (tid == 0) {
                LSE[(size_t)q_row * hq + h] = canon_zero(split_m[g] * LN2 + logf(split_l[g]));
            }
        }
        return;
    }

    // ---- Multi-split path: write partial to workspace, deterministic last-CTA reduce ----
    const int slot = slot_req * MAX_HKV + hkv_idx;
    const size_t base_split_m = ((size_t)slot * MAX_SPLITS + split_id) * GQA_GROUP;
    const size_t base_split_o = base_split_m * HEAD_DIM;

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        ws_O[base_split_o + g * HEAD_DIM + tid] = split_o[g];
    }
    if (tid < GQA_GROUP) {
        ws_m[base_split_m + tid] = split_m[tid];
        ws_l[base_split_m + tid] = split_l[tid];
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

    // ONLY the last CTA runs here! Reset counter to 0 for next invocation.
    if (tid == 0) {
        ws_counters[slot] = 0;
    }

    // Reuse SMEM for split weights w[MAX_SPLITS][6] and inv_l[6]
    float* smem_sw = reinterpret_cast<float*>(smem_raw);                 // 64 * 6 floats
    float* smem_inv_l = smem_sw + MAX_SPLITS * GQA_GROUP;               // 6 floats

    // Threads 0..5 each reduce m and l for one head g = tid in strictly fixed split order 0..num_splits-1
    if (tid < GQA_GROUP) {
        int g = tid;
        const size_t slot_m_base = (size_t)slot * MAX_SPLITS * GQA_GROUP;
        float mg = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            float ms = ldcg_f32(&ws_m[slot_m_base + s * GQA_GROUP + g]);
            if (ms > mg) mg = ms;
        }
        float lg = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ms = ldcg_f32(&ws_m[slot_m_base + s * GQA_GROUP + g]);
            float ls = ldcg_f32(&ws_l[slot_m_base + s * GQA_GROUP + g]);
            float w = ex2_approx(ms - mg);
            smem_sw[s * GQA_GROUP + g] = w;
            lg = fmaf(ls, w, lg);
        }
        smem_inv_l[g] = 1.0f / lg;
        int h = hkv_idx * GQA_GROUP + g;
        LSE[(size_t)q_row * hq + h] = canon_zero(mg * LN2 + logf(lg));
    }
    __syncthreads();

    // All 128 threads reduce O[:, d=tid] in strictly fixed split order 0..num_splits-1
    const size_t slot_o_base = (size_t)slot * MAX_SPLITS * GQA_GROUP * HEAD_DIM;
    float acc[GQA_GROUP];
    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) acc[g] = 0.0f;

    for (int s = 0; s < num_splits; ++s) {
        const size_t so_off = slot_o_base + (size_t)s * GQA_GROUP * HEAD_DIM + tid;
        #pragma unroll
        for (int g = 0; g < GQA_GROUP; ++g) {
            float val = ldcg_f32(&ws_O[so_off + g * HEAD_DIM]);
            acc[g] = fmaf(val, smem_sw[s * GQA_GROUP + g], acc[g]);
        }
    }

    #pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        int h = hkv_idx * GQA_GROUP + g;
        float out_val = canon_zero(acc[g] * smem_inv_l[g]);
        O[((size_t)q_row * hq + h) * HEAD_DIM + tid] = __float2bfloat16_rn(out_val);
    }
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

        // Configure dynamic shared memory opt-in (>48 KB)
        int prefill_smem = (2 * 2 * PREFILL_BN * HEAD_DIM) * sizeof(__nv_bfloat16) + 64;
        int decode_smem = (2 * 2 * DECODE_BN * HEAD_DIM) * sizeof(__nv_bfloat16);
        cudaFuncSetAttribute(prefill_gqa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, prefill_smem);
        cudaFuncSetAttribute(decode_gqa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, decode_smem);
        initialized = true;
    }
};

static Workspace g_ws;

} // namespace

// Note: q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse are device pointers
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
    int d) {
    if (batch <= 0 || total_q <= 0) return;
    g_ws.ensure_init();

    // 1. Launch Decode kernel (handles all requests with is_decode[b] == 1)
    int max_dec_splits = (total_k >> 7) + batch;
    int cap_dec_splits = batch * MAX_SPLITS;
    if (max_dec_splits > cap_dec_splits) max_dec_splits = cap_dec_splits;
    if (max_dec_splits < 1) max_dec_splits = 1;

    int decode_smem = (2 * 2 * DECODE_BN * HEAD_DIM) * sizeof(__nv_bfloat16);
    decode_gqa_kernel<<<dim3(hkv, max_dec_splits), 128, decode_smem>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        g_ws.ws_O, g_ws.ws_m, g_ws.ws_l, g_ws.ws_counters,
        batch, hq, hkv);

    // 2. Launch Prefill kernel (handles all requests with is_decode[b] == 0)
    int max_pref_tiles = ((total_q + PREFILL_BM - 1) >> 4) + batch;
    int prefill_smem = (2 * 2 * PREFILL_BN * HEAD_DIM) * sizeof(__nv_bfloat16) + 64;
    prefill_gqa_kernel<<<dim3(hkv, max_pref_tiles), 192, prefill_smem>>>(
        q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
        batch, hq, hkv);
}
