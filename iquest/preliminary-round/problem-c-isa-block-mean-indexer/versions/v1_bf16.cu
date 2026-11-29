#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

// ============================================================================
// Constants for ISA Block-Mean Indexer
// ============================================================================
static constexpr int CONST_E = 3072;
static constexpr int CONST_H = 8;
static constexpr int CONST_D = 128;
static constexpr int CONST_HD = 1024;
static constexpr int CONST_BK = 4;
static constexpr int CONST_SUFFIX = 32;
static constexpr int CONST_COMP = 512;
static constexpr float CONST_NORM_EPS = 1e-5f;
static constexpr float CONST_INV_SQRT_D = 0.08838834764831844f; // 1 / sqrt(128)

// Precomputed inv_freq[j] = 1e4 ^ (-2*j / 64) for j = 0..31
__device__ __constant__ float c_inv_freq[32] = {
    1.0000000000000000f, 0.7498942093324559f, 0.5623413251903491f, 0.4216965034285822f,
    0.3162277660168379f, 0.2371373705661655f, 0.1778279410038923f, 0.1333521432163324f,
    0.1000000000000000f, 0.0749894209332456f, 0.0562341325190349f, 0.0421696503428582f,
    0.0316227766016838f, 0.0237137370566166f, 0.0177827941003892f, 0.0133352143216332f,
    0.0100000000000000f, 0.0074989420933246f, 0.0056234132519035f, 0.0042169650342858f,
    0.0031622776601684f, 0.0023713737056617f, 0.0017782794100389f, 0.0013335214321633f,
    0.0010000000000000f, 0.0007498942093325f, 0.0005623413251903f, 0.0004216965034286f,
    0.0003162277660168f, 0.0002371373705662f, 0.0001778279410039f, 0.0001333521432163f
};

// ============================================================================
// PTX Helpers
// ============================================================================
__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ int swz32(int row, int c8) {
    return c8 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int swz128(int row, int c8) {
    return c8 ^ (row & 7);
}

// ============================================================================
// Persistent Workspace Manager
// ============================================================================
struct Workspace {
    void* ptr = nullptr;
    size_t cap = 0;

    void* ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) cudaFree(ptr);
            size_t alloc_bytes = (bytes + 1048575ULL) & ~1048575ULL;
            cudaMalloc(&ptr, alloc_bytes);
            cap = alloc_bytes;
        }
        return ptr;
    }

    ~Workspace() {
        if (ptr) cudaFree(ptr);
    }
};

static Workspace g_ws;

static inline size_t align256(size_t x) {
    return (x + 255ULL) & ~255ULL;
}

// ============================================================================
// Kernel 0: Trivial rows (visible_blocks <= 544 -> output 0..p, then -1)
// ============================================================================
__global__ void fill_trivial_rows_kernel(
    int* __restrict__ out,
    int B, int Tq, int Tc, int n_trivial, int topk
) {
    int r = blockIdx.x;
    if (r >= B * n_trivial) return;
    int b = r / n_trivial;
    int i = r % n_trivial;
    int p = Tc + i;
    int* row_out = out + (size_t)(b * Tq + i) * topk;

    int tid = threadIdx.x;
    int n_vec = topk >> 2; // 544 int4s
    for (int v = tid; v < n_vec; v += blockDim.x) {
        int t0 = v << 2;
        int4 val;
        val.x = (t0     <= p) ? (t0    ) : -1;
        val.y = (t0 + 1 <= p) ? (t0 + 1) : -1;
        val.z = (t0 + 2 <= p) ? (t0 + 2) : -1;
        val.w = (t0 + 3 <= p) ? (t0 + 3) : -1;
        reinterpret_cast<int4*>(row_out)[v] = val;
    }
}

// ============================================================================
// Kernel 1A: Prefill Q Projection + Fused RMSNorm + Partial RoPE
// Computes Q_out[M_q, 8, 128] BF16 from hidden_new[B, Tq, 3072] and W_q[1024, 3072]
// Tile: BM=64, BN=128 (= 1 head!), BK=32, STAGES=3, 128 threads (2x2 warps)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void q_proj_norm_rope_prefill_kernel(
    const __nv_bfloat16* __restrict__ hidden_new, // [B, Tq, 3072]
    const __nv_bfloat16* __restrict__ w_q,        // [1024, 3072]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [128]
    __nv_bfloat16* __restrict__ q_out,            // [M_q, 8, 128]
    int B, int Tq, int Tc, int i_start, int M_q_per_b
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    // Grid: (num_m_tiles, 8)
    int m_block = blockIdx.x * BM;
    int head = blockIdx.y;
    int n_block = head * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1; // 0, 1 (each 32 rows)
    int warp_n = warp_id & 1;  // 0, 1 (each 64 cols)

    // Shared memory union: 36 KB for GEMM pipeline, reused as 33.8 KB for epilogue
    __shared__ union {
        struct {
            __nv_bfloat16 sA[STAGES][BM][BK]; // 3 * 64 * 32 * 2 = 12 KB
            __nv_bfloat16 sB[STAGES][BN][BK]; // 3 * 128 * 32 * 2 = 24 KB
        } gemm;
        float sOut[BM][132];                  // 64 * 132 * 4 = 33.8 KB
    } smem;

    // Precompute row pointers for this CTA's 64 rows (each thread loads 2 A rows per stage)
    int a_row0 = tid >> 2;       // 0..31
    int a_c8   = tid & 3;        // 0..3 (8 BF16s each -> 32)
    int a_row1 = a_row0 + 32;    // 32..63

    auto get_hidden_row_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_q) return nullptr;
        int b = r_idx / M_q_per_b;
        int i = i_start + (r_idx % M_q_per_b);
        return hidden_new + (size_t)(b * Tq + i) * CONST_E;
    };

    const __nv_bfloat16* ptr_a0 = get_hidden_row_ptr(m_block + a_row0);
    const __nv_bfloat16* ptr_a1 = get_hidden_row_ptr(m_block + a_row1);

    // B loading: 128 rows x 32 cols = 512 uint4s -> 4 uint4s per thread
    int b_row_base = tid >> 2; // 0..31
    int b_c8 = tid & 3;        // 0..3

    auto load_stage = [&](int stage, int k_off) {
        // Load A (64 x 32)
        {
            int dst_c8 = swz32(a_row0, a_c8);
            if (ptr_a0) {
                cp_async_ca_16(&smem.gemm.sA[stage][a_row0][dst_c8 * 8], ptr_a0 + k_off + a_c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&smem.gemm.sA[stage][a_row0][dst_c8 * 8]) = make_uint4(0, 0, 0, 0);
            }
            int dst_c8_1 = swz32(a_row1, a_c8);
            if (ptr_a1) {
                cp_async_ca_16(&smem.gemm.sA[stage][a_row1][dst_c8_1 * 8], ptr_a1 + k_off + a_c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&smem.gemm.sA[stage][a_row1][dst_c8_1 * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load B (128 x 32)
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int br = b_row_base + u * 32;
            int dst_c8 = swz32(br, b_c8);
            cp_async_ca_16(
                &smem.gemm.sB[stage][br][dst_c8 * 8],
                w_q + (size_t)(n_block + br) * CONST_E + k_off + b_c8 * 8
            );
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK; // 96
    load_stage(0, 0);
    load_stage(1, BK);

    // Accumulators: 2 m16 tiles x 8 n8 tiles x 4 floats = 64 regs
    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4); // 0 or 1
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3); // 0..7 or 8..15
    int b_ld_k8 = ((lane >> 3) & 1); // 0 or 1

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 2 < NUM_K) {
            load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        }
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        int st = kt % STAGES;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int c8 = swz32(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                            cvta_smem(&smem.gemm.sA[st][r][c8 * 8]));
            }

            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int c8 = swz32(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3],
                            cvta_smem(&smem.gemm.sB[st][r][c8 * 8]));
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][2], rb[nj][3]
                    );
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    __syncthreads();

    // Store FP32 accumulators into smem.sOut[64][132]
    int g_id = lane >> 2;     // 0..7
    int t_id = lane & 3;      // 0..3
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = warp_n * 64 + ni * 8 + t_id * 2;
            smem.sOut[r0][c0]     = acc[mi][ni][0];
            smem.sOut[r0][c0 + 1] = acc[mi][ni][1];
            smem.sOut[r1][c0]     = acc[mi][ni][2];
            smem.sOut[r1][c0 + 1] = acc[mi][ni][3];
        }
    }
    __syncthreads();

    // Fused RMSNorm + Partial RoPE!
    // Each warp handles 16 rows sequentially; 32 lanes each own dims (lane, lane+32, lane+64, lane+96)
    float nw0 = __bfloat162float(q_norm_w[lane]);
    float nw1 = __bfloat162float(q_norm_w[lane + 32]);
    float nw2 = __bfloat162float(q_norm_w[lane + 64]);
    float nw3 = __bfloat162float(q_norm_w[lane + 96]);
    float inv_f = c_inv_freq[lane];

    for (int row = warp_id; row < BM; row += 4) {
        int r_idx = m_block + row;
        if (r_idx >= M_q) continue;

        float x0 = smem.sOut[row][lane];
        float x1 = smem.sOut[row][lane + 32];
        float x2 = smem.sOut[row][lane + 64];
        float x3 = smem.sOut[row][lane + 96];

        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            ss += __shfl_xor_sync(0xffffffff, ss, off);
        }
        float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

        x0 = x0 * inv_rms * nw0;
        x1 = x1 * inv_rms * nw1;
        x2 = x2 * inv_rms * nw2;
        x3 = x3 * inv_rms * nw3;

        int i_local = i_start + (r_idx % M_q_per_b);
        int pos = Tc + i_local;
        float s, c;
        sincosf((float)pos * inv_f, &s, &c);
        float y0 = x0 * c - x1 * s;
        float y1 = x1 * c + x0 * s;

        __nv_bfloat16* dst = q_out + ((size_t)r_idx * CONST_H + head) * CONST_D;
        dst[lane]      = __float2bfloat16_rn(y0);
        dst[lane + 32] = __float2bfloat16_rn(y1);
        dst[lane + 64] = __float2bfloat16_rn(x2);
        dst[lane + 96] = __float2bfloat16_rn(x3);
    }
}

// ============================================================================
// Kernel 1B: Split-K Q Projection for Small M_q (Decode: M_q = 64 or 256)
// Tile: BM=64, BN=64, BK=32, STAGES=3, 128 threads (2x2 warps)
// Writes FP32 partial sums to q_partial[split_k, M_q, 1024]
// ============================================================================
__global__ __launch_bounds__(128, 4)
void q_proj_splitk_kernel(
    const __nv_bfloat16* __restrict__ hidden_new, // [B, Tq, 3072]
    const __nv_bfloat16* __restrict__ w_q,        // [1024, 3072]
    float* __restrict__ q_partial,                // [split_k, M_q, 1024]
    int B, int Tq, int i_start, int M_q_per_b, int split_k
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    int m_block = blockIdx.x * BM;
    int n_block = blockIdx.y * BN;
    int sk = blockIdx.z;

    int total_k_tiles = CONST_E / BK; // 96
    int k_tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
    int k_tile_start = sk * k_tiles_per_split;
    int k_tile_end = min(total_k_tiles, k_tile_start + k_tiles_per_split);
    if (k_tile_start >= k_tile_end) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1; // 0, 1 (32 rows each)
    int warp_n = warp_id & 1;  // 0, 1 (32 cols each)

    __shared__ __nv_bfloat16 sA[STAGES][BM][BK]; // 12 KB
    __shared__ __nv_bfloat16 sB[STAGES][BN][BK]; // 12 KB

    int row0 = tid >> 2; // 0..31
    int row1 = row0 + 32;
    int c8   = tid & 3;  // 0..3

    auto get_hidden_row_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_q) return nullptr;
        int b = r_idx / M_q_per_b;
        int i = i_start + (r_idx % M_q_per_b);
        return hidden_new + (size_t)(b * Tq + i) * CONST_E;
    };

    const __nv_bfloat16* ptr_a0 = get_hidden_row_ptr(m_block + row0);
    const __nv_bfloat16* ptr_a1 = get_hidden_row_ptr(m_block + row1);

    auto load_stage = [&](int stage, int k_off) {
        int d0 = swz32(row0, c8);
        int d1 = swz32(row1, c8);
        if (ptr_a0) cp_async_ca_16(&sA[stage][row0][d0 * 8], ptr_a0 + k_off + c8 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][row0][d0 * 8]) = make_uint4(0, 0, 0, 0);
        if (ptr_a1) cp_async_ca_16(&sA[stage][row1][d1 * 8], ptr_a1 + k_off + c8 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][row1][d1 * 8]) = make_uint4(0, 0, 0, 0);

        cp_async_ca_16(&sB[stage][row0][d0 * 8], w_q + (size_t)(n_block + row0) * CONST_E + k_off + c8 * 8);
        cp_async_ca_16(&sB[stage][row1][d1 * 8], w_q + (size_t)(n_block + row1) * CONST_E + k_off + c8 * 8);
        cp_async_commit();
    };

    int n_iters = k_tile_end - k_tile_start;
    load_stage(0, k_tile_start * BK);
    if (n_iters > 1) load_stage(1, (k_tile_start + 1) * BK);

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);

    for (int it = 0; it < n_iters; ++it) {
        if (it + 2 < n_iters) {
            load_stage((it + 2) % STAGES, (k_tile_start + it + 2) * BK);
        }
        if (it + 1 < n_iters) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        int st = it % STAGES;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz32(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            uint32_t rb[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz32(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][2], rb[nj][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    // Write FP32 partials directly (coalesced float2)
    float* dst_base = q_partial + (size_t)sk * M_q * CONST_HD;
    int g_id = lane >> 2;
    int t_id = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_block + warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = n_block + warp_n * 32 + ni * 8 + t_id * 2;
            if (r0 < M_q) {
                *reinterpret_cast<float2*>(dst_base + (size_t)r0 * CONST_HD + c0) =
                    make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            }
            if (r1 < M_q) {
                *reinterpret_cast<float2*>(dst_base + (size_t)r1 * CONST_HD + c0) =
                    make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

__global__ void q_splitk_reduce_norm_rope_kernel(
    const float* __restrict__ q_partial,        // [split_k, M_q, 1024]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    __nv_bfloat16* __restrict__ q_out,          // [M_q, 8, 128]
    int M_q, int M_q_per_b, int Tc, int i_start, int split_k
) {
    // 1 warp per (r_idx, head)
    int wh = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wh >= M_q * CONST_H) return;
    int r_idx = wh >> 3;
    int head  = wh & 7;
    int lane  = threadIdx.x & 31;

    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    size_t stride = (size_t)M_q * CONST_HD;
    size_t off = (size_t)r_idx * CONST_HD + head * CONST_D;
    for (int sk = 0; sk < split_k; ++sk) {
        const float* p = q_partial + sk * stride + off;
        x0 += p[lane];
        x1 += p[lane + 32];
        x2 += p[lane + 64];
        x3 += p[lane + 96];
    }

    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, sh);
    }
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

    x0 = x0 * inv_rms * __bfloat162float(q_norm_w[lane]);
    x1 = x1 * inv_rms * __bfloat162float(q_norm_w[lane + 32]);
    x2 = x2 * inv_rms * __bfloat162float(q_norm_w[lane + 64]);
    x3 = x3 * inv_rms * __bfloat162float(q_norm_w[lane + 96]);

    int pos = Tc + i_start + (r_idx % M_q_per_b);
    float s, c;
    sincosf((float)pos * c_inv_freq[lane], &s, &c);
    float y0 = x0 * c - x1 * s;
    float y1 = x1 * c + x0 * s;

    __nv_bfloat16* dst = q_out + off;
    dst[lane]      = __float2bfloat16_rn(y0);
    dst[lane + 32] = __float2bfloat16_rn(y1);
    dst[lane + 64] = __float2bfloat16_rn(x2);
    dst[lane + 96] = __float2bfloat16_rn(x3);
}

// ============================================================================
// Kernel 2: K Projection (Prefill only, when M_k_per_b > 0)
// Computes ik_new[B, M_k_per_b, 128] FP32 from hidden_new[B, Tq, 3072] and W_k[128, 3072]
// Notice: output is FP32 so block mean accumulates exact FP32 before BF16 round-trip!
// Tile: BM=64, BN=128, BK=32, STAGES=3, 128 threads (2x2 warps)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_proj_kernel(
    const __nv_bfloat16* __restrict__ hidden_new, // [B, Tq, 3072]
    const __nv_bfloat16* __restrict__ w_k,        // [128, 3072]
    float* __restrict__ ik_new,                   // [B, M_k_per_b, 128]
    int B, int Tq, int M_k_per_b
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    int M_k = B * M_k_per_b;
    int m_block = blockIdx.x * BM;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    __shared__ __nv_bfloat16 sA[STAGES][BM][BK]; // 12 KB
    __shared__ __nv_bfloat16 sB[STAGES][BN][BK]; // 24 KB

    int a_row0 = tid >> 2;
    int a_row1 = a_row0 + 32;
    int a_c8   = tid & 3;

    auto get_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_k) return nullptr;
        int b = r_idx / M_k_per_b;
        int t = r_idx % M_k_per_b;
        return hidden_new + (size_t)(b * Tq + t) * CONST_E;
    };
    const __nv_bfloat16* ptr_a0 = get_ptr(m_block + a_row0);
    const __nv_bfloat16* ptr_a1 = get_ptr(m_block + a_row1);

    auto load_stage = [&](int stage, int k_off) {
        int d0 = swz32(a_row0, a_c8);
        int d1 = swz32(a_row1, a_c8);
        if (ptr_a0) cp_async_ca_16(&sA[stage][a_row0][d0 * 8], ptr_a0 + k_off + a_c8 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][a_row0][d0 * 8]) = make_uint4(0, 0, 0, 0);
        if (ptr_a1) cp_async_ca_16(&sA[stage][a_row1][d1 * 8], ptr_a1 + k_off + a_c8 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][a_row1][d1 * 8]) = make_uint4(0, 0, 0, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int br = a_row0 + u * 32;
            int db = swz32(br, a_c8);
            cp_async_ca_16(&sB[stage][br][db * 8], w_k + (size_t)br * CONST_E + k_off + a_c8 * 8);
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK;
    load_stage(0, 0);
    load_stage(1, BK);

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 2 < NUM_K) load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        int st = kt % STAGES;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz32(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz32(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][2], rb[nj][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    int g_id = lane >> 2;
    int t_id = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_block + warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = warp_n * 64 + ni * 8 + t_id * 2;
            if (r0 < M_k) {
                *reinterpret_cast<float2*>(ik_new + (size_t)r0 * CONST_D + c0) =
                    make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            }
            if (r1 < M_k) {
                *reinterpret_cast<float2*>(ik_new + (size_t)r1 * CONST_D + c0) =
                    make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        }
    }
}

// ============================================================================
// Kernel 3: Prepare Block Keys (Prefill path)
// Computes block_keys[B, N_comp_max, 128] BF16:
//   mean(4 tokens in FP32) -> BF16 round-trip -> RMSNorm -> Partial RoPE(n*4)
// 16 threads per block (2 blocks per warp), 128 threads = 8 blocks per CTA
// ============================================================================
__global__ void prepare_block_keys_kernel(
    const __nv_bfloat16* __restrict__ cached_ik, // [B, Tc, 128]
    const float* __restrict__ ik_new,            // [B, M_k_per_b, 128] (may be null if M_k_per_b==0)
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128]
    __nv_bfloat16* __restrict__ block_keys,      // [B, N_comp_max, 128]
    int B, int Tc, int M_k_per_b, int N_comp_max
) {
    int total_blocks = B * N_comp_max;
    int blk_global = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (blk_global >= total_blocks) return;

    int b = blk_global / N_comp_max;
    int n = blk_global % N_comp_max;
    int lane16 = threadIdx.x & 15;
    int d0 = lane16 * 8;

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int t_base = n * CONST_BK;

    const __nv_bfloat16* ck_b = cached_ik + (size_t)b * Tc * CONST_D;
    const float* kn_b = ik_new ? (ik_new + (size_t)b * M_k_per_b * CONST_D) : nullptr;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int t = t_base + r;
        if (t < Tc) {
            uint4 raw = *reinterpret_cast<const uint4*>(ck_b + (size_t)t * CONST_D + d0);
            const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] += __bfloat162float(bf[j]);
        } else {
            const float4 f0 = *reinterpret_cast<const float4*>(kn_b + (size_t)(t - Tc) * CONST_D + d0);
            const float4 f1 = *reinterpret_cast<const float4*>(kn_b + (size_t)(t - Tc) * CONST_D + d0 + 4);
            v[0] += f0.x; v[1] += f0.y; v[2] += f0.z; v[3] += f0.w;
            v[4] += f1.x; v[5] += f1.y; v[6] += f1.z; v[7] += f1.w;
        }
    }

    // FP32 mean -> forced BF16 round-trip -> FP32
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = __bfloat162float(__float2bfloat16_rn(v[j] * 0.25f));
        ss += v[j] * v[j];
    }
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        ss += __shfl_xor_sync(hw_mask, ss, off, 16);
    }
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

    uint4 w_raw = *reinterpret_cast<const uint4*>(k_norm_w + d0);
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&w_raw);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = v[j] * inv_rms * __bfloat162float(w_bf[j]);
    }

    // Partial RoPE on dims 0..63 (lane16 < 8). Partner is lane16 ^ 4!
    float pos_f = (float)t_base;
    float out_v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float partner = __shfl_xor_sync(hw_mask, v[j], 4, 16);
        if (lane16 < 8) {
            int freq_idx = (lane16 & 3) * 8 + j;
            float s, c;
            sincosf(pos_f * c_inv_freq[freq_idx], &s, &c);
            out_v[j] = (lane16 < 4) ? (v[j] * c - partner * s) : (v[j] * c + partner * s);
        } else {
            out_v[j] = v[j];
        }
    }

    uint4 out_pack;
    __nv_bfloat16* dst_bf = reinterpret_cast<__nv_bfloat16*>(&out_pack);
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst_bf[j] = __float2bfloat16_rn(out_v[j]);
    *reinterpret_cast<uint4*>(block_keys + (size_t)blk_global * CONST_D + d0) = out_pack;
}

// ============================================================================
// Kernel 4A: Prefill BF16 Tensor Core Scoring
// Q: [B, M_q_per_b, 8, 128], K: [B, N_comp_max, 128] -> scores: [B, M_q_per_b, N_comp_max]
// CTA tile: BQ=16 queries (BM=128 rows of Q), loops over BN=64 blocks of K
// 256 threads (8 warps = 4x2 over 128x64), Q stays resident in SMEM, 2-stage cp.async K
// ============================================================================
__global__ __launch_bounds__(256, 2)
void scoring_prefill_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_all,      // [B, M_q_per_b, 8, 128]
    const __nv_bfloat16* __restrict__ block_keys, // [B, N_comp_max, 128]
    float* __restrict__ scores,                   // [B, M_q_per_b, scores_stride]
    int B, int Tc, int i_start, int M_q_per_b, int N_comp_max, int scores_stride, int n_chunk
) {
    constexpr int BQ = 16;
    constexpr int BM = BQ * CONST_H; // 128
    constexpr int BN = 64;

    int num_q_tiles = (M_q_per_b + BQ - 1) / BQ;
    // Reverse schedule Q tiles so longest-running causal tiles start first (LPT)
    int q_tile = num_q_tiles - 1 - blockIdx.x;
    int q0 = q_tile * BQ;
    int n_begin = blockIdx.y * n_chunk;
    int b = blockIdx.z;

    int q_end = min(M_q_per_b, q0 + BQ);
    int p_max_tile = Tc + i_start + (q_end - 1);
    int max_suffix_start = (p_max_tile / CONST_BK + 1) - CONST_SUFFIX;
    int n_end = min(min(N_comp_max, n_begin + n_chunk), max_suffix_start);
    if (n_begin >= n_end) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1; // 0..3 (each 32 rows = 4 queries)
    int warp_n = warp_id & 1;  // 0..1 (each 32 cols = 4 n8 tiles)

    // Dynamic SMEM: sQ[128][128] (32 KB) + sK[2][64][128] (32 KB) = 64 KB
    extern __shared__ __nv_bfloat16 dyn_smem[];
    auto sQ = reinterpret_cast<__nv_bfloat16 (*)[CONST_D]>(dyn_smem);
    auto sK = reinterpret_cast<__nv_bfloat16 (*)[BN][CONST_D]>(dyn_smem + BM * CONST_D);

    // Load Q_tile [128, 128] ONCE into XOR-swizzled sQ
    // 128 * 16 = 2048 uint4s -> 8 uint4s per thread
    const __nv_bfloat16* q_b = q_all + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = (q_end - q0) * CONST_H;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 256;
        int r = idx >> 4;   // 0..127
        int c8 = idx & 15;  // 0..15
        int sc = swz128(r, c8);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[r][sc * 8], q_b + (size_t)(q0 * CONST_H + r) * CONST_D + c8 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    const __nv_bfloat16* k_b = block_keys + (size_t)b * N_comp_max * CONST_D;
    auto load_k_stage = [&](int stage, int n_off) {
        // 64 * 16 = 1024 uint4s -> 4 uint4s per thread
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 256;
            int r = idx >> 4;  // 0..63
            int c8 = idx & 15; // 0..15
            int sc = swz128(r, c8);
            int gn = n_off + r;
            if (gn < n_end) {
                cp_async_ca_16(&sK[stage][r][sc * 8], k_b + (size_t)gn * CONST_D + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&sK[stage][r][sc * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    int n_steps = (n_end - n_begin + BN - 1) / BN;
    load_k_stage(0, n_begin);
    cp_async_wait<0>();
    __syncthreads();

    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);
    int g_id = lane >> 2; // 0..7
    int t_id = lane & 3;  // 0..3

    float* scores_b = scores + (size_t)b * M_q_per_b * scores_stride;

    for (int step = 0; step < n_steps; ++step) {
        int cur_st = step & 1;
        int nxt_st = cur_st ^ 1;
        if (step + 1 < n_steps) {
            load_k_stage(nxt_st, n_begin + (step + 1) * BN);
        }

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        // Full D=128 reduction: 8 steps of k=16
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 8]));
            }
            uint32_t rb[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz128(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[cur_st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][2], rb[nj][3]
                    );
                }
            }
        }

        // In-register ReLU + 8-head warp-shuffle sum + D^(-1/2) scaling + coalesced float2 store
        int n_base = n_begin + step * BN + warp_n * 32;
        // Pack 4 queries x 4 n8-tiles into coalesced stores:
        // After shfl_xor(4,8,16), all 8 g_id lanes hold identical sums.
        // Let g_id 0..3 write ni = g_id for q0, q1 (from mi=0) and g_id 4..7 write ni = g_id-4 for q2, q3 (from mi=1)!
        float red[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float v0 = fmaxf(0.0f, acc[mi][ni][0]);
                float v1 = fmaxf(0.0f, acc[mi][ni][1]);
                float v2 = fmaxf(0.0f, acc[mi][ni][2]);
                float v3 = fmaxf(0.0f, acc[mi][ni][3]);
                v0 += __shfl_xor_sync(0xffffffff, v0, 4);
                v1 += __shfl_xor_sync(0xffffffff, v1, 4);
                v2 += __shfl_xor_sync(0xffffffff, v2, 4);
                v3 += __shfl_xor_sync(0xffffffff, v3, 4);
                v0 += __shfl_xor_sync(0xffffffff, v0, 8);
                v1 += __shfl_xor_sync(0xffffffff, v1, 8);
                v2 += __shfl_xor_sync(0xffffffff, v2, 8);
                v3 += __shfl_xor_sync(0xffffffff, v3, 8);
                v0 += __shfl_xor_sync(0xffffffff, v0, 16);
                v1 += __shfl_xor_sync(0xffffffff, v1, 16);
                v2 += __shfl_xor_sync(0xffffffff, v2, 16);
                v3 += __shfl_xor_sync(0xffffffff, v3, 16);
                red[mi][ni][0] = v0 * CONST_INV_SQRT_D;
                red[mi][ni][1] = v1 * CONST_INV_SQRT_D;
                red[mi][ni][2] = v2 * CONST_INV_SQRT_D;
                red[mi][ni][3] = v3 * CONST_INV_SQRT_D;
            }
        }

        int my_mi = (g_id >> 2); // 0 or 1
        int my_ni = (g_id & 3);  // 0..3
        int col = n_base + my_ni * 8 + t_id * 2;
        int q_idx0 = q0 + warp_m * 4 + my_mi * 2;
        int q_idx1 = q_idx0 + 1;

        float s00 = red[my_mi][my_ni][0];
        float s01 = red[my_mi][my_ni][1];
        float s10 = red[my_mi][my_ni][2];
        float s11 = red[my_mi][my_ni][3];

        if (q_idx0 < q_end && col + 1 < n_end) {
            *reinterpret_cast<float2*>(scores_b + (size_t)q_idx0 * scores_stride + col) = make_float2(s00, s01);
        } else if (q_idx0 < q_end && col < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col] = s00;
        }
        if (q_idx1 < q_end && col + 1 < n_end) {
            *reinterpret_cast<float2*>(scores_b + (size_t)q_idx1 * scores_stride + col) = make_float2(s10, s11);
        } else if (q_idx1 < q_end && col < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col] = s10;
        }

        if (step + 1 < n_steps) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 4B: Fused Decode Key-Prep + BF16 Tensor Core Scoring
// Used when M_k_per_b == 0 && M_q_per_b <= 8 (e.g. decode_b8_16k, decode_b32_128k)
// Reads cached_ik ONCE -> block mean -> BF16 round -> RMSNorm -> Partial RoPE -> sK -> MMA -> scores
// 128 threads (4 warps = 2x2 over 64x64), Q[64][128] resident in SMEM
// ============================================================================
__global__ __launch_bounds__(128, 4)
void fused_decode_key_score_kernel(
    const __nv_bfloat16* __restrict__ q_all,     // [B, M_q_per_b, 8, 128]
    const __nv_bfloat16* __restrict__ cached_ik, // [B, Tc, 128]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128]
    float* __restrict__ scores,                  // [B, M_q_per_b, scores_stride]
    int B, int Tc, int M_q_per_b, int N_comp_max, int scores_stride, int n_chunk
) {
    constexpr int BM = 64; // up to 8 queries * 8 heads
    constexpr int BN = 64;

    int b = blockIdx.y;
    int n_begin = blockIdx.x * n_chunk;
    int n_end = min(N_comp_max, n_begin + n_chunk);
    if (n_begin >= n_end) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1; // 0..1 (32 rows = 4 queries)
    int warp_n = warp_id & 1;  // 0..1 (32 cols = 4 n8 tiles)

    __shared__ __nv_bfloat16 sQ[BM][CONST_D]; // 16 KB
    __shared__ __nv_bfloat16 sK[BN][CONST_D]; // 16 KB

    // Load Q[b] into XOR-swizzled sQ (64*16 = 1024 uint4s -> 8 per thread)
    const __nv_bfloat16* q_b = q_all + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = M_q_per_b * CONST_H;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        int sc = swz128(r, c8);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[r][sc * 8], q_b + (size_t)r * CONST_D + c8 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    // Preload k_norm_w[8] for this lane16 in registers!
    int lane16 = tid & 15;
    int half_warp_id = tid >> 4; // 0..7 (8 half-warps across 128 threads)
    int d0 = lane16 * 8;
    uint4 w_raw = *reinterpret_cast<const uint4*>(k_norm_w + d0);
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(&w_raw);
    float nw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) nw[j] = __bfloat162float(w_bf[j]);

    // Preload inv_freq[8] for lane16 < 8
    float invf[8];
    if (lane16 < 8) {
        int fbase = (lane16 & 3) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) invf[j] = c_inv_freq[fbase + j];
    }

    const __nv_bfloat16* ck_b = cached_ik + (size_t)b * Tc * CONST_D;
    float* scores_b = scores + (size_t)b * M_q_per_b * scores_stride;

    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);
    int g_id = lane >> 2;
    int t_id = lane & 3;

    cp_async_wait<0>();
    __syncthreads();

    for (int n0 = n_begin; n0 < n_end; n0 += BN) {
        // 8 half-warps each prepare 8 blocks -> 64 blocks total into sK
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int local_n = iter * 8 + half_warp_id;
            int gn = n0 + local_n;
            int sc = swz128(local_n, lane16);
            if (gn < n_end) {
                int t_base = gn * CONST_BK;
                const __nv_bfloat16* p0 = ck_b + (size_t)t_base * CONST_D + d0;
                uint4 r0 = *reinterpret_cast<const uint4*>(p0);
                uint4 r1 = *reinterpret_cast<const uint4*>(p0 + CONST_D);
                uint4 r2 = *reinterpret_cast<const uint4*>(p0 + 2 * CONST_D);
                uint4 r3 = *reinterpret_cast<const uint4*>(p0 + 3 * CONST_D);
                const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&r0);
                const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&r1);
                const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&r2);
                const __nv_bfloat16* b3 = reinterpret_cast<const __nv_bfloat16*>(&r3);

                float v[8];
                float ss = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sum = __bfloat162float(b0[j]) + __bfloat162float(b1[j]) +
                                __bfloat162float(b2[j]) + __bfloat162float(b3[j]);
                    float m = __bfloat162float(__float2bfloat16_rn(sum * 0.25f));
                    v[j] = m;
                    ss += m * m;
                }
                const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    ss += __shfl_xor_sync(hw_mask, ss, off, 16);
                }
                float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = v[j] * inv_rms * nw[j];

                float pos_f = (float)t_base;
                uint4 pack;
                __nv_bfloat16* dst_bf = reinterpret_cast<__nv_bfloat16*>(&pack);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float partner = __shfl_xor_sync(hw_mask, v[j], 4, 16);
                    float y;
                    if (lane16 < 8) {
                        float s, c;
                        sincosf(pos_f * invf[j], &s, &c);
                        y = (lane16 < 4) ? (v[j] * c - partner * s) : (v[j] * c + partner * s);
                    } else {
                        y = v[j];
                    }
                    dst_bf[j] = __float2bfloat16_rn(y);
                }
                *reinterpret_cast<uint4*>(&sK[local_n][sc * 8]) = pack;
            } else {
                *reinterpret_cast<uint4*>(&sK[local_n][sc * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // MMA Scoring: sQ[64][128] x sK[64][128]^T
        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 8]));
            }
            uint32_t rb[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz128(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][2], rb[nj][3]
                    );
                }
            }
        }

        float red[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float v0 = fmaxf(0.0f, acc[mi][ni][0]);
                float v1 = fmaxf(0.0f, acc[mi][ni][1]);
                float v2 = fmaxf(0.0f, acc[mi][ni][2]);
                float v3 = fmaxf(0.0f, acc[mi][ni][3]);
                v0 += __shfl_xor_sync(0xffffffff, v0, 4);
                v1 += __shfl_xor_sync(0xffffffff, v1, 4);
                v2 += __shfl_xor_sync(0xffffffff, v2, 4);
                v3 += __shfl_xor_sync(0xffffffff, v3, 4);
                v0 += __shfl_xor_sync(0xffffffff, v0, 8);
                v1 += __shfl_xor_sync(0xffffffff, v1, 8);
                v2 += __shfl_xor_sync(0xffffffff, v2, 8);
                v3 += __shfl_xor_sync(0xffffffff, v3, 8);
                v0 += __shfl_xor_sync(0xffffffff, v0, 16);
                v1 += __shfl_xor_sync(0xffffffff, v1, 16);
                v2 += __shfl_xor_sync(0xffffffff, v2, 16);
                v3 += __shfl_xor_sync(0xffffffff, v3, 16);
                red[mi][ni][0] = v0 * CONST_INV_SQRT_D;
                red[mi][ni][1] = v1 * CONST_INV_SQRT_D;
                red[mi][ni][2] = v2 * CONST_INV_SQRT_D;
                red[mi][ni][3] = v3 * CONST_INV_SQRT_D;
            }
        }

        int my_mi = (g_id >> 2);
        int my_ni = (g_id & 3);
        int col = n0 + warp_n * 32 + my_ni * 8 + t_id * 2;
        int q_idx0 = warp_m * 4 + my_mi * 2;
        int q_idx1 = q_idx0 + 1;

        if (q_idx0 < M_q_per_b && col + 1 < n_end) {
            *reinterpret_cast<float2*>(scores_b + (size_t)q_idx0 * scores_stride + col) =
                make_float2(red[my_mi][my_ni][0], red[my_mi][my_ni][1]);
        } else if (q_idx0 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col] = red[my_mi][my_ni][0];
        }
        if (q_idx1 < M_q_per_b && col + 1 < n_end) {
            *reinterpret_cast<float2*>(scores_b + (size_t)q_idx1 * scores_stride + col) =
                make_float2(red[my_mi][my_ni][2], red[my_mi][my_ni][3]);
        } else if (q_idx1 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col] = red[my_mi][my_ni][2];
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 5: Exact 3-Pass Radix-Select Top-512 + Order-Preserving Expand
// 1 CTA (256 threads = 8 warps) per active query row.
// No sorting needed! Preserves ascending block index order & exact tie-breaking!
// ============================================================================
__device__ __forceinline__ uint32_t score_to_key(float s) {
    return (s > 0.0f) ? __float_as_uint(s) : 0u;
}

// Block-wide exclusive prefix sum for 256 threads (binary 0/1 values -> fast ballot!)
__device__ __forceinline__ int block_excl_scan_bool(bool pred, int& block_total, int* s_warp_totals) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    unsigned mask = __ballot_sync(0xffffffff, pred);
    int w_count = __popc(mask);
    int lane_prefix = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_warp_totals[warp_id] = w_count;
    __syncthreads();
    int w_offset = 0;
    if (warp_id == 0) {
        int val = (lane < 8) ? s_warp_totals[lane] : 0;
        int inc = val;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int up = __shfl_up_sync(0xffffffff, inc, d);
            if (lane >= d) inc += up;
        }
        if (lane < 8) s_warp_totals[lane] = inc - val;
        if (lane == 7) s_warp_totals[8] = inc;
    }
    __syncthreads();
    w_offset = s_warp_totals[warp_id];
    block_total = s_warp_totals[8];
    return w_offset + lane_prefix;
}

// Find threshold bucket `b` scanning NBINS-1 down to 0 so that
// sum_{j > b} hist[j] < target <= sum_{j >= b} hist[j].
// Writes found_bucket and found_gt_count into shared scalars.
template <int NBINS>
__device__ __forceinline__ void find_radix_bucket(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
    // 256 threads, NBINS is 2048 (8/thread) or 1024 (4/thread)
    constexpr int PER_T = NBINS / 256;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    // Reverse order: thread 0 owns the HIGHEST bins [NBINS-1 .. NBINS-PER_T]
    int t_sum = 0;
    int base_rev = tid * PER_T;
    #pragma unroll
    for (int k = 0; k < PER_T; ++k) {
        int bin = (NBINS - 1) - (base_rev + k);
        t_sum += s_hist[bin];
    }

    // Inclusive scan across warp
    int w_inc = t_sum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffff, w_inc, d);
        if (lane >= d) w_inc += up;
    }
    if (lane == 31) s_warp_sums[warp_id] = w_inc;
    __syncthreads();

    if (warp_id == 0) {
        int v = (lane < 8) ? s_warp_sums[lane] : 0;
        int inc = v;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int up = __shfl_up_sync(0xffffffff, inc, d);
            if (lane >= d) inc += up;
        }
        if (lane < 8) s_warp_sums[lane] = inc - v;
    }
    __syncthreads();

    int my_end = s_warp_sums[warp_id] + w_inc;
    int my_start = my_end - t_sum;

    if (my_start < target && target <= my_end) {
        int running = my_start;
        #pragma unroll
        for (int k = 0; k < PER_T; ++k) {
            int bin = (NBINS - 1) - (base_rev + k);
            int cnt = s_hist[bin];
            if (running + cnt >= target) {
                s_warp_sums[8] = bin;
                s_warp_sums[9] = running;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();
    out_bucket = s_warp_sums[8];
    out_gt = s_warp_sums[9];
}

__global__ __launch_bounds__(256, 2)
void radix_topk_expand_kernel(
    const float* __restrict__ scores, // [B, M_q_per_b, scores_stride]
    int* __restrict__ out,            // [B, Tq, topk]
    int B, int Tq, int Tc, int i_start, int M_q_per_b, int scores_stride, int topk
) {
    int r = blockIdx.x;
    int M_q = B * M_q_per_b;
    if (r >= M_q) return;

    int b = r / M_q_per_b;
    int i = i_start + (r % M_q_per_b);
    int p = Tc + i;
    int vis_blocks = p / CONST_BK + 1;
    int suffix_start = vis_blocks - CONST_SUFFIX; // N competitive blocks (> 512)
    int N = suffix_start;

    const float* row_scores = scores + (size_t)r * scores_stride;
    int* row_out = out + (size_t)(b * Tq + i) * topk;

    int tid = threadIdx.x;

    // SMEM: 32 KB cache (used if N <= 8192) + 8 KB hist + 2 KB sel + misc = ~42.5 KB
    __shared__ uint32_t s_keys[8192];
    __shared__ uint32_t s_hist[2048];
    __shared__ int s_sel[CONST_COMP];
    __shared__ int s_warp[12];

    const bool use_smem = (N <= 8192);

    // ---- Pass 1: bits 30..20 (2048 bins) ----
    #pragma unroll
    for (int k = tid; k < 2048; k += 256) s_hist[k] = 0;
    __syncthreads();

    if (use_smem) {
        for (int n = tid; n < N; n += 256) {
            uint32_t key = score_to_key(row_scores[n]);
            s_keys[n] = key;
            atomicAdd(&s_hist[key >> 20], 1u);
        }
    } else {
        for (int n = tid; n < N; n += 256) {
            uint32_t key = score_to_key(row_scores[n]);
            atomicAdd(&s_hist[key >> 20], 1u);
        }
    }
    __syncthreads();

    int b1, gt1;
    find_radix_bucket<2048>(s_hist, CONST_COMP, s_warp, b1, gt1);
    int rem = CONST_COMP - gt1;
    uint32_t prefix = (uint32_t)b1 << 20;

    uint32_t threshold = 0;
    bool exact_cut_gt = false; // if true, select all keys >= threshold

    if ((int)s_hist[b1] == rem) {
        threshold = prefix;
        exact_cut_gt = true;
    } else {
        // ---- Pass 2: bits 19..10 (1024 bins) ----
        #pragma unroll
        for (int k = tid; k < 1024; k += 256) s_hist[k] = 0;
        __syncthreads();

        if (use_smem) {
            for (int n = tid; n < N; n += 256) {
                uint32_t key = s_keys[n];
                if ((key >> 20) == (uint32_t)b1) {
                    atomicAdd(&s_hist[(key >> 10) & 1023u], 1u);
                }
            }
        } else {
            for (int n = tid; n < N; n += 256) {
                uint32_t key = score_to_key(row_scores[n]);
                if ((key >> 20) == (uint32_t)b1) {
                    atomicAdd(&s_hist[(key >> 10) & 1023u], 1u);
                }
            }
        }
        __syncthreads();

        int b2, gt2;
        find_radix_bucket<1024>(s_hist, rem, s_warp, b2, gt2);
        rem -= gt2;
        prefix |= ((uint32_t)b2 << 10);

        if ((int)s_hist[b2] == rem) {
            threshold = prefix;
            exact_cut_gt = true;
        } else {
            // ---- Pass 3: bits 9..0 (1024 bins) ----
            #pragma unroll
            for (int k = tid; k < 1024; k += 256) s_hist[k] = 0;
            __syncthreads();

            uint32_t p20 = prefix >> 10;
            if (use_smem) {
                for (int n = tid; n < N; n += 256) {
                    uint32_t key = s_keys[n];
                    if ((key >> 10) == p20) {
                        atomicAdd(&s_hist[key & 1023u], 1u);
                    }
                }
            } else {
                for (int n = tid; n < N; n += 256) {
                    uint32_t key = score_to_key(row_scores[n]);
                    if ((key >> 10) == p20) {
                        atomicAdd(&s_hist[key & 1023u], 1u);
                    }
                }
            }
            __syncthreads();

            int b3, gt3;
            find_radix_bucket<1024>(s_hist, rem, s_warp, b3, gt3);
            rem -= gt3;
            threshold = prefix | (uint32_t)b3;
        }
    }

    // ---- Order-preserving collect of top-512 block IDs in strictly ascending order ----
    int eq_seen = 0;
    int out_pos = 0;

    for (int base = 0; base < N; base += 256) {
        int n = base + tid;
        uint32_t key = 0;
        bool valid = (n < N);
        if (valid) {
            key = use_smem ? s_keys[n] : score_to_key(row_scores[n]);
        }
        bool is_sel;
        if (exact_cut_gt) {
            is_sel = valid && (key >= threshold);
        } else {
            bool is_gt = valid && (key > threshold);
            bool is_eq = valid && (key == threshold);
            int chunk_eq = 0;
            int eq_prefix = block_excl_scan_bool(is_eq, chunk_eq, s_warp);
            is_sel = is_gt || (is_eq && (eq_seen + eq_prefix < rem));
            eq_seen += chunk_eq;
        }
        int chunk_sel = 0;
        int sel_prefix = block_excl_scan_bool(is_sel, chunk_sel, s_warp);
        if (is_sel) {
            s_sel[out_pos + sel_prefix] = n;
        }
        out_pos += chunk_sel;
        if (out_pos >= CONST_COMP) break;
    }
    __syncthreads();

    // ---- Vectorized coalesced expansion of 512 competitive + 32 suffix blocks ----
    int4* out4 = reinterpret_cast<int4*>(row_out);
    // 512 competitive blocks (2 per thread)
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 256;
        int t0 = s_sel[idx] << 2;
        out4[idx] = make_int4(t0, t0 + 1, t0 + 2, t0 + 3);
    }
    // 32 mandatory suffix blocks (threads 0..31)
    if (tid < CONST_SUFFIX) {
        int blk = suffix_start + tid;
        int t0 = blk << 2;
        int4 val;
        val.x = (t0     <= p) ? (t0    ) : -1;
        val.y = (t0 + 1 <= p) ? (t0 + 1) : -1;
        val.z = (t0 + 2 <= p) ? (t0 + 2) : -1;
        val.w = (t0 + 3 <= p) ? (t0 + 3) : -1;
        out4[CONST_COMP + tid] = val;
    }
}

// ============================================================================
// Entry Point
// ============================================================================
extern "C" void solution(
    const __nv_bfloat16* hidden_new,
    const __nv_bfloat16* cached_ik,
    const __nv_bfloat16* w_q,
    const __nv_bfloat16* w_k,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    int* out,
    int batch, int t_q, int t_c,
    int hidden, int n_heads, int head_dim, int block_size, int topk
) {
    if (batch <= 0 || t_q <= 0) return;

    const int n_budget = topk / block_size; // 544
    const int i_start = std::max(0, n_budget * block_size - t_c);
    const int n_trivial = std::min(t_q, i_start);

    // 1. Fill trivial queries where visible_blocks <= 544
    if (n_trivial > 0) {
        fill_trivial_rows_kernel<<<batch * n_trivial, 256>>>(out, batch, t_q, t_c, n_trivial, topk);
    }
    if (i_start >= t_q) return;

    const int M_q_per_b = t_q - i_start;
    const int M_q = batch * M_q_per_b;
    const int p_max = t_c + t_q - 1;
    const int vis_max = p_max / block_size + 1;
    const int N_comp_max = vis_max - CONST_SUFFIX;
    const int scores_stride = (N_comp_max + 3) & ~3;
    const int needed_ik_tokens = N_comp_max * block_size;
    const int M_k_per_b = std::max(0, needed_ik_tokens - t_c);
    const int M_k = batch * M_k_per_b;

    const bool use_fused_decode = (M_k_per_b == 0 && M_q_per_b <= 8);
    const bool use_q_splitk = (M_q < 512);
    const int split_k = (M_q <= 128) ? 8 : 4;

    // Compute workspace sizes
    size_t sz_q_out     = align256((size_t)M_q * CONST_HD * sizeof(__nv_bfloat16));
    size_t sz_q_partial = use_q_splitk ? align256((size_t)split_k * M_q * CONST_HD * sizeof(float)) : 0;
    size_t sz_ik_new    = (M_k > 0) ? align256((size_t)M_k * CONST_D * sizeof(float)) : 0;
    size_t sz_bkeys     = (!use_fused_decode) ? align256((size_t)batch * N_comp_max * CONST_D * sizeof(__nv_bfloat16)) : 0;
    size_t sz_scores    = align256((size_t)M_q * scores_stride * sizeof(float));

    char* ws = reinterpret_cast<char*>(g_ws.ensure(sz_q_out + sz_q_partial + sz_ik_new + sz_bkeys + sz_scores));
    size_t off = 0;
    __nv_bfloat16* q_out = reinterpret_cast<__nv_bfloat16*>(ws + off); off += sz_q_out;
    float* q_partial     = use_q_splitk ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_q_partial;
    float* ik_new        = (M_k > 0) ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_ik_new;
    __nv_bfloat16* bkeys = (!use_fused_decode) ? reinterpret_cast<__nv_bfloat16*>(ws + off) : nullptr; off += sz_bkeys;
    float* scores        = reinterpret_cast<float*>(ws + off); off += sz_scores;

    // 2. Q Projection + RMSNorm + Partial RoPE
    if (use_q_splitk) {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_kernel<<<grid, 128>>>(hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k);
        int total_warps = M_q * CONST_H;
        int red_blocks = (total_warps + 7) / 8;
        q_splitk_reduce_norm_rope_kernel<<<red_blocks, 256>>>(
            q_partial, q_norm_w, q_out, M_q, M_q_per_b, t_c, i_start, split_k
        );
    } else {
        dim3 grid((M_q + 63) / 64, CONST_H);
        q_proj_norm_rope_prefill_kernel<<<grid, 128>>>(
            hidden_new, w_q, q_norm_w, q_out, batch, t_q, t_c, i_start, M_q_per_b
        );
    }

    // 3. Key Preparation + Scoring
    if (use_fused_decode) {
        int n_chunk = (N_comp_max >= 16384) ? 512 : 256;
        dim3 grid((N_comp_max + n_chunk - 1) / n_chunk, batch);
        fused_decode_key_score_kernel<<<grid, 128>>>(
            q_out, cached_ik, k_norm_w, scores, batch, t_c, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    } else {
        if (M_k > 0) {
            k_proj_kernel<<<(M_k + 63) / 64, 128>>>(hidden_new, w_k, ik_new, batch, t_q, M_k_per_b);
        }
        int total_blocks = batch * N_comp_max;
        prepare_block_keys_kernel<<<(total_blocks + 7) / 8, 128>>>(
            cached_ik, ik_new, k_norm_w, bkeys, batch, t_c, M_k_per_b, N_comp_max
        );
        int n_chunk = (N_comp_max >= 4096) ? 2048 : 1024;
        dim3 grid((M_q_per_b + 15) / 16, (N_comp_max + n_chunk - 1) / n_chunk, batch);
        static bool smem_configured = false;
        constexpr size_t score_smem = (128 + 2 * 64) * CONST_D * sizeof(__nv_bfloat16);
        if (!smem_configured) {
            cudaFuncSetAttribute(scoring_prefill_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, score_smem);
            smem_configured = true;
        }
        scoring_prefill_bf16_kernel<<<grid, 256, score_smem>>>(
            q_out, bkeys, scores, batch, t_c, i_start, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    }

    // 4. Exact Radix-Select Top-512 + Order-Preserving Expand
    radix_topk_expand_kernel<<<M_q, 256>>>(
        scores, out, batch, t_q, t_c, i_start, M_q_per_b, scores_stride, topk
    );
}
