#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

// ============================================================================
// PTX Helpers
// ============================================================================
__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_ptr, const void* gmem_ptr, int src_size) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void swiglu_bwd_pair(
    float d0, float d1,
    __nv_bfloat162 p2, __nv_bfloat162 u2,
    __nv_bfloat162& dp2, __nv_bfloat162& du2) {
    float2 pf = __bfloat1622float2(p2);
    float2 uf = __bfloat1622float2(u2);

    float s0 = 1.0f / (1.0f + __expf(-pf.x));
    float v0 = pf.x * s0;
    float ds0 = fmaf(v0, 1.0f - s0, s0);
    float dp0 = d0 * (uf.x * ds0);
    float du0 = d0 * v0;

    float s1 = 1.0f / (1.0f + __expf(-pf.y));
    float v1 = pf.y * s1;
    float ds1 = fmaf(v1, 1.0f - s1, s1);
    float dp1 = d1 * (uf.y * ds1);
    float du1 = d1 * v1;

    dp2 = __float22bfloat162_rn(make_float2(dp0, dp1));
    du2 = __float22bfloat162_rn(make_float2(du0, du1));
}

// ============================================================================
// General Fallback Kernel (arbitrary H, I, E, unaligned boundaries)
// ============================================================================
__global__ void grouped_gemm_swiglu_general(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ wd,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {
    constexpr int T = 16;

    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;

    // Each row finds its expert via binary search on cu_seqlens
    int exp_id = 0;
    if (row < m) {
        int lo = 0, hi = e - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid + 1] <= row) lo = mid + 1;
            else hi = mid;
        }
        exp_id = lo;
    }
    // All rows in a 16-row block might span multiple experts!
    // So compute directly without sharing B across different experts.
    if (row >= m || col >= i_dim) return;
    const __nv_bfloat16* dy_row = dy + (size_t)row * h;
    const __nv_bfloat16* wd_row = wd + ((size_t)exp_id * i_dim + col) * h;

    float acc = 0.0f;
    for (int k = 0; k < h; ++k) {
        acc = fmaf(__bfloat162float(dy_row[k]), __bfloat162float(wd_row[k]), acc);
    }

    size_t idx = (size_t)row * i_dim + col;
    float p_val = __bfloat162float(p[idx]);
    float u_val = __bfloat162float(u[idx]);
    float s = 1.0f / (1.0f + __expf(-p_val));
    float v = p_val * s;
    float ds = fmaf(v, 1.0f - s, s);
    dp[idx] = __float2bfloat16_rn(acc * (u_val * ds));
    du[idx] = __float2bfloat16_rn(acc * v);
}

// ============================================================================
// High-Throughput Persistent Grouped GEMM + Fused SwiGLU Backward Kernel
//
// Template parameters:
//   BM: 64 or 128
//   BN: 128
//   BK: 64 (8 chunks of 16B = 128B/row -> 0-conflict XOR swizzle `chunk ^ (row & 7)`)
//   STAGES: 3 (or 4)
//   WARPS_M: BM / 32 (2 for BM=64, 4 for BM=128)
//   WARPS_N: BN / 64 (2 for BN=128)
//   GROUP_M: L2 swizzle group height within each expert
//
// Preconditions:
//   H % 64 == 0, I % 128 == 0, E <= MAX_E (2048)
// ============================================================================
constexpr int MAX_SMEM_E = 1024;

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int GROUP_M>
__global__ void grouped_gemm_swiglu_persistent(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ wd,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {

    constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM_TILES = (BM / WARPS_M) / 16; // 2 (32 rows per warp)
    constexpr int WN_TILES = (BN / WARPS_N) / 8;  // 8 (64 cols per warp)
    constexpr int K_CHUNKS = BK / 8;              // 8 chunks of 16B
    constexpr int A_STAGE_ELEMS = BM * BK;
    constexpr int B_STAGE_ELEMS = BN * BK;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* sA_base = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB_base = sA_base + STAGES * A_STAGE_ELEMS;
    int* s_cu = reinterpret_cast<int*>(sB_base + STAGES * B_STAGE_ELEMS);
    int* s_tile_prefix = s_cu + (e + 1);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int num_n_tiles = i_dim / BN;
    const int num_k = h / BK;

    // 1. Load cu_seqlens[0..e] into SMEM and build expert tile prefix sums
    for (int idx = tid; idx <= e; idx += NUM_THREADS) {
        s_cu[idx] = cu_seqlens[idx];
    }
    __syncthreads();

    if (tid == 0) {
        int acc_tiles = 0;
        s_tile_prefix[0] = 0;
        for (int ex = 0; ex < e; ++ex) {
            int len = s_cu[ex + 1] - s_cu[ex];
            int mt = (len > 0) ? ((len + BM - 1) / BM) : 0;
            acc_tiles += mt * num_n_tiles;
            s_tile_prefix[ex + 1] = acc_tiles;
        }
    }
    __syncthreads();

    const int total_tiles = s_tile_prefix[e];
    if (total_tiles == 0) return;

    // Precompute cp.async coordinates for A (BM x 8 chunks) and B (BN x 8 chunks)
    // Each 8 consecutive threads load 1 row (8 chunks of 16B = 128B)
    constexpr int ROWS_PER_STEP = NUM_THREADS / K_CHUNKS; // 16 for 128T, 32 for 256T
    constexpr int A_ITERS = BM / ROWS_PER_STEP;           // 4
    constexpr int B_ITERS = BN / ROWS_PER_STEP;           // 8 (for 128T) or 4 (for 256T)

    const int cp_row_base = tid >> 3;     // 0 .. ROWS_PER_STEP-1
    const int cp_chunk = tid & 7;         // 0 .. 7
    const int cp_k_elem = cp_chunk << 3;  // 0, 8, ..., 56

    // Precompute ldmatrix coordinates for A and B
    const int wm_base = warp_m * (BM / WARPS_M);
    const int wn_base = warp_n * (BN / WARPS_N);

    // A: ldmatrix.x4 loads 16 rows x 16 cols (2 chunks)
    // lane 0..15 -> row = lane & 15, chunk_sub = lane >> 4 (0 or 1)
    const int ldm_a_row = lane_id & 15;
    const int ldm_a_sub = lane_id >> 4;
    const int a_row_m0 = wm_base + ldm_a_row;
    const int a_row_m1 = wm_base + 16 + ldm_a_row;
    const int a_xor_m0 = a_row_m0 & 7;
    const int a_xor_m1 = a_row_m1 & 7; // same as a_xor_m0 since +16 doesn't change & 7

    // B: ldmatrix.x4 (non-transposed!) loads 2 N-tiles (16 rows of wd) x 16 cols (2 chunks)
    // lane 0..7   -> n=0..7,  k_sub=0 (r0 = b0 of n0)
    // lane 8..15  -> n=0..7,  k_sub=1 (r1 = b1 of n0)
    // lane 16..23 -> n=8..15, k_sub=0 (r2 = b0 of n1)
    // lane 24..31 -> n=8..15, k_sub=1 (r3 = b1 of n1)
    const int ldm_b_n_off = ((lane_id >> 4) << 3) + (lane_id & 7); // 0..15
    const int ldm_b_k_sub = (lane_id >> 3) & 1;                     // 0 or 1
    const int b_xor = ldm_b_n_off & 7; // since wn_base and np*16 are multiples of 16

    // Epilogue lane coordinates within each 16x8 MMA tile
    const int gid = lane_id >> 2;
    const int tid_g = (lane_id & 3) << 1;

    const size_t strideH = (size_t)h;
    const size_t strideI = (size_t)i_dim;
    const size_t expert_wd_stride = (size_t)i_dim * strideH;

    // Persistent loop over tiles
    int cur_ex = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        // Advance expert pointer monotonically (binary search or linear advance)
        while (cur_ex + 1 < e && s_tile_prefix[cur_ex + 1] <= tile_id) {
            cur_ex++;
        }
        const int ex = cur_ex;
        const int lo = s_cu[ex];
        const int hi = s_cu[ex + 1];
        const int local_tile = tile_id - s_tile_prefix[ex];
        const int num_m_tiles = (hi - lo + BM - 1) / BM;

        // Swizzled (tm, tn) within expert for L2 locality on both wd[ex] and dy
        int tm, tn;
        {
            const int num_in_grp = GROUP_M * num_n_tiles;
            const int grp_id = local_tile / num_in_grp;
            const int first_m = grp_id * GROUP_M;
            const int grp_sz_m = min(num_m_tiles - first_m, GROUP_M);
            const int in_grp = local_tile - grp_id * num_in_grp;
            tm = first_m + (in_grp % grp_sz_m);
            tn = in_grp / grp_sz_m;
        }

        const int bm = lo + tm * BM;
        const int bn = tn * BN;

        // Precompute per-row src_size (0 or 16) and global pointers for A and B
        const __nv_bfloat16* A_ptrs[A_ITERS];
        int A_sizes[A_ITERS];
        int A_swz_cols[A_ITERS];
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int r_tile = cp_row_base + it * ROWS_PER_STEP;
            int g_row = bm + r_tile;
            bool valid = (g_row < hi);
            A_sizes[it] = valid ? 16 : 0;
            A_ptrs[it] = dy + (size_t)(valid ? g_row : lo) * strideH + cp_k_elem;
            A_swz_cols[it] = (cp_chunk ^ (r_tile & 7)) << 3;
        }

        const __nv_bfloat16* wd_ex = wd + (size_t)ex * expert_wd_stride;
        const __nv_bfloat16* B_ptrs[B_ITERS];
        int B_swz_cols[B_ITERS];
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            int n_tile = cp_row_base + it * ROWS_PER_STEP;
            B_ptrs[it] = wd_ex + (size_t)(bn + n_tile) * strideH + cp_k_elem;
            B_swz_cols[it] = (cp_chunk ^ (n_tile & 7)) << 3;
        }

        auto issue_stage = [&](int st, int kt) {
            int k_off = kt * BK;
            __nv_bfloat16* sA = sA_base + st * A_STAGE_ELEMS;
            __nv_bfloat16* sB = sB_base + st * B_STAGE_ELEMS;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int r_tile = cp_row_base + it * ROWS_PER_STEP;
                cp_async_cg_16_pred(&sA[r_tile * BK + A_swz_cols[it]], A_ptrs[it] + k_off, A_sizes[it]);
            }
            #pragma unroll
            for (int it = 0; it < B_ITERS; ++it) {
                int n_tile = cp_row_base + it * ROWS_PER_STEP;
                cp_async_cg_16(&sB[n_tile * BK + B_swz_cols[it]], B_ptrs[it] + k_off);
            }
            cp_async_commit();
        };

        // Zero accumulators
        float acc[WM_TILES][WN_TILES][4];
        #pragma unroll
        for (int m_i = 0; m_i < WM_TILES; ++m_i)
            #pragma unroll
            for (int n_i = 0; n_i < WN_TILES; ++n_i)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[m_i][n_i][r] = 0.0f;

        // Preload STAGES - 1 stages into SMEM
        constexpr int PRELOAD = STAGES - 1;
        #pragma unroll
        for (int s = 0; s < PRELOAD; ++s) {
            if (s < num_k) issue_stage(s, s);
        }
        if (num_k > PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int smem_read = 0;
        int smem_write = PRELOAD;

        for (int kt = 0; kt < num_k; ++kt) {
            if (kt + PRELOAD < num_k) {
                issue_stage(smem_write, kt + PRELOAD);
            }

            const __nv_bfloat16* sA = sA_base + smem_read * A_STAGE_ELEMS;
            const __nv_bfloat16* sB = sB_base + smem_read * B_STAGE_ELEMS;

            // BK = 64 -> 4 sub-steps of K = 16
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k_chunk_base = ks * 2;
                int a_col0 = ((k_chunk_base + ldm_a_sub) ^ a_xor_m0) << 3;
                int a_col1 = ((k_chunk_base + ldm_a_sub) ^ a_xor_m1) << 3;

                uint32_t ra[2][4];
                ldmatrix_x4(ra[0][0], ra[0][1], ra[0][2], ra[0][3], &sA[a_row_m0 * BK + a_col0]);
                ldmatrix_x4(ra[1][0], ra[1][1], ra[1][2], ra[1][3], &sA[a_row_m1 * BK + a_col1]);

                int b_col = ((k_chunk_base + ldm_b_k_sub) ^ b_xor) << 3;
                uint32_t rb[2][4];
                ldmatrix_x4(rb[0][0], rb[0][1], rb[0][2], rb[0][3],
                            &sB[(wn_base + ldm_b_n_off) * BK + b_col]);

                #pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    int rc = np & 1, rn = rc ^ 1;
                    if (np + 1 < WN_TILES / 2) {
                        int next_n = wn_base + (np + 1) * 16 + ldm_b_n_off;
                        ldmatrix_x4(rb[rn][0], rb[rn][1], rb[rn][2], rb[rn][3],
                                    &sB[next_n * BK + b_col]);
                    }
                    int n0 = np * 2;
                    int n1 = n0 + 1;
                    #pragma unroll
                    for (int m_i = 0; m_i < WM_TILES; ++m_i) {
                        mma_m16n8k16_bf16(acc[m_i][n0][0], acc[m_i][n0][1], acc[m_i][n0][2], acc[m_i][n0][3],
                                          ra[m_i][0], ra[m_i][1], ra[m_i][2], ra[m_i][3], rb[rc][0], rb[rc][1]);
                        mma_m16n8k16_bf16(acc[m_i][n1][0], acc[m_i][n1][1], acc[m_i][n1][2], acc[m_i][n1][3],
                                          ra[m_i][0], ra[m_i][1], ra[m_i][2], ra[m_i][3], rb[rc][2], rb[rc][3]);
                    }
                }
            }

            if (kt + PRELOAD < num_k) {
                cp_async_wait<PRELOAD - 1>();
                __syncthreads();
            } else if (kt + 1 < num_k) {
                cp_async_wait<0>();
                __syncthreads();
            }

            smem_read = (smem_read + 1 == STAGES) ? 0 : smem_read + 1;
            smem_write = (smem_write + 1 == STAGES) ? 0 : smem_write + 1;
        }

        // Fused FP32 SwiGLU Backward Epilogue -> BF16 dP and dU
        #pragma unroll
        for (int m_i = 0; m_i < WM_TILES; ++m_i) {
            int r0 = bm + wm_base + m_i * 16 + gid;
            int r1 = r0 + 8;
            if (r0 < hi) {
                size_t row_off0 = (size_t)r0 * strideI;
                #pragma unroll
                for (int n_i = 0; n_i < WN_TILES; ++n_i) {
                    int c = bn + wn_base + n_i * 8 + tid_g;
                    size_t idx = row_off0 + c;
                    __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&p[idx]);
                    __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(&u[idx]);
                    __nv_bfloat162 dp2, du2;
                    swiglu_bwd_pair(acc[m_i][n_i][0], acc[m_i][n_i][1], p2, u2, dp2, du2);
                    *reinterpret_cast<__nv_bfloat162*>(&dp[idx]) = dp2;
                    *reinterpret_cast<__nv_bfloat162*>(&du[idx]) = du2;
                }
            }
            if (r1 < hi) {
                size_t row_off1 = (size_t)r1 * strideI;
                #pragma unroll
                for (int n_i = 0; n_i < WN_TILES; ++n_i) {
                    int c = bn + wn_base + n_i * 8 + tid_g;
                    size_t idx = row_off1 + c;
                    __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&p[idx]);
                    __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(&u[idx]);
                    __nv_bfloat162 dp2, du2;
                    swiglu_bwd_pair(acc[m_i][n_i][2], acc[m_i][n_i][3], p2, u2, dp2, du2);
                    *reinterpret_cast<__nv_bfloat162*>(&dp[idx]) = dp2;
                    *reinterpret_cast<__nv_bfloat162*>(&du[idx]) = du2;
                }
            }
        }
        // Sync before next persistent tile overwrites SMEM
        __syncthreads();
    }
}

int get_num_sms() {
    static int sms = 0;
    if (sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    return sms;
}

} // namespace

extern "C" void solution(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* wd,
    const __nv_bfloat16* p,
    const __nv_bfloat16* u,
    const int* cu_seqlens,
    __nv_bfloat16* dp,
    __nv_bfloat16* du,
    int m, int h, int i, int e) {

    if (m <= 0 || h <= 0 || i <= 0 || e <= 0) return;

    if ((h & 63) == 0 && (i & 127) == 0 && e <= MAX_SMEM_E) {
        constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3;
        constexpr int WARPS_M = 2, WARPS_N = 2, GROUP_M = 8;
        constexpr size_t base_smem = (STAGES * (BM * BK + BN * BK)) * sizeof(__nv_bfloat16);
        size_t smem_bytes = base_smem + 2 * (size_t)(e + 1) * sizeof(int);
        smem_bytes = (smem_bytes + 15) & ~size_t(15);

        static size_t max_smem_set = 0;
        static int active_blocks_per_sm = 0;
        if (smem_bytes > max_smem_set) {
            cudaFuncSetAttribute(
                grouped_gemm_swiglu_persistent<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP_M>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes);
            max_smem_set = smem_bytes;
        }
        if (active_blocks_per_sm == 0) {
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active_blocks_per_sm,
                grouped_gemm_swiglu_persistent<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP_M>,
                WARPS_M * WARPS_N * 32,
                smem_bytes);
            if (active_blocks_per_sm < 1) active_blocks_per_sm = 1;
        }

        int sms = get_num_sms();
        int max_m_tiles = (m + BM - 1) / BM + e;
        int max_tiles = max_m_tiles * (i / BN);
        int grid_x = sms * active_blocks_per_sm;
        if (grid_x > max_tiles) grid_x = max_tiles;
        if (grid_x < 1) grid_x = 1;

        grouped_gemm_swiglu_persistent<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP_M>
            <<<grid_x, WARPS_M * WARPS_N * 32, smem_bytes>>>(
                dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
        return;
    }

    dim3 block(16, 16);
    dim3 grid((i + 15) / 16, (m + 15) / 16);
    grouped_gemm_swiglu_general<<<grid, block>>>(
        dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
}
