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

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void swiglu_bwd_pair(
    float d0, float d1,
    __nv_bfloat162 p2, __nv_bfloat162 u2,
    __nv_bfloat162& dp2, __nv_bfloat162& du2) {
    float2 pf = __bfloat1622float2(p2);
    float2 uf = __bfloat1622float2(u2);

    float s0 = rcp_approx(1.0f + __expf(-pf.x));
    float v0 = pf.x * s0;
    float ds0 = fmaf(v0, 1.0f - s0, s0);
    float dp0 = d0 * (uf.x * ds0);
    float du0 = d0 * v0;

    float s1 = rcp_approx(1.0f + __expf(-pf.y));
    float v1 = pf.y * s1;
    float ds1 = fmaf(v1, 1.0f - s1, s1);
    float dp1 = d1 * (uf.y * ds1);
    float du1 = d1 * v1;

    dp2 = __float22bfloat162_rn(make_float2(dp0, dp1));
    du2 = __float22bfloat162_rn(make_float2(du0, du1));
}

// Zero-bank-conflict bijection on float4 chunk index c4 in [0..31] for row r in [0..63]
__device__ __forceinline__ int epi_swz_c4(int c4, int r) {
    return c4 ^ (r & 7) ^ ((c4 >> 3) & 1);
}

// ============================================================================
// Hopper SM90a WGMMA Helpers (m64n128k16, K-major 128B swizzle)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// 128B-swizzled K-major SMEM descriptor for [ROWS, BK=64] BF16 (128 bytes/row)
// Base smem_ptr must be 1024-byte aligned.
__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = static_cast<uint64_t>((addr >> 4) & 0x3FFFU);
    desc |= (1ULL << 16);   // LBO = 16B >> 4 (K-major SW128)
    desc |= (64ULL << 32);  // SBO = 1024B >> 4 (8 rows * 128B/row)
    desc |= (1ULL << 62);   // Swizzle mode = 1 (128B swizzle)
    return desc;
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_bf16(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, %66, 1, 1, 0, 0;\n"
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

#else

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

#endif

// ============================================================================
// General Fallback Kernel (arbitrary H, I, E, unaligned pointers/shapes)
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
    if (row >= m || col >= i_dim) return;

    int lo = 0, hi = e - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= row) lo = mid + 1;
        else hi = mid;
    }
    int exp_id = lo;
    const __nv_bfloat16* dy_row = dy + (size_t)row * h;
    const __nv_bfloat16* wd_row = wd + ((size_t)exp_id * i_dim + col) * h;

    float acc = 0.0f;
    for (int k = 0; k < h; ++k) {
        acc = fmaf(__bfloat162float(dy_row[k]), __bfloat162float(wd_row[k]), acc);
    }

    size_t idx = (size_t)row * i_dim + col;
    float p_val = __bfloat162float(p[idx]);
    float u_val = __bfloat162float(u[idx]);
    float s = rcp_approx(1.0f + __expf(-p_val));
    float v = p_val * s;
    float ds = fmaf(v, 1.0f - s, s);
    dp[idx] = __float2bfloat16_rn(acc * (u_val * ds));
    du[idx] = __float2bfloat16_rn(acc * v);
}

// ============================================================================
// High-Throughput Single-Kernel Persistent Grouped GEMM + SwiGLU Backward
//
// On Hopper SM90a (NVIDIA H20):
//  - Uses native 4th-gen Tensor Core `wgmma.mma_async.m64n128k16.f32.bf16.bf16`
//    (2 WarpGroups = 256T, 2 blocks/SM = 4 WarpGroups/SM = 16 warps/SM!)
//  - 3-stage interleaved SMEM (96 KB -> 2 blocks/SM in H20's 228 KB SMEM)
//  - Exact 128B hardware swizzle (`chunk ^ (row & 7)`), K-major A & B
//  - Next-tile `cp.async.cg` prologue into Stage[0..1] overlapped with
//    current-tile 2-slice 64x128 XOR-swizzled `uint4` epilogue in Stage[2]!
//
// On non-SM90 GPUs (L4 sm_89 / Blackwell sm_120):
//  - Seamlessly compiles the verified `mma.sync.m16n8k16` path.
// ============================================================================
constexpr int MAX_SMEM_E = 1024;

template <int GROUP_M>
__global__ void __launch_bounds__(256, 2)
grouped_gemm_swiglu_128x128x64(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ wd,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    const int* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    int m, int h, int i_dim, int e) {

    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 3;
    constexpr int PRELOAD = 2;
    constexpr int NUM_THREADS = 256;
    constexpr int A_ELEMS = BM * BK;               // 8192 BF16 = 16 KB
    constexpr int B_ELEMS = BN * BK;               // 8192 BF16 = 16 KB
    constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS; // 16384 BF16 = 32 KB

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16* smem_stages = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    int* s_cu = reinterpret_cast<int*>(smem_stages + STAGES * STAGE_ELEMS);
    int* s_tile_prefix = s_cu + (e + 1);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int num_n_tiles = i_dim >> 7;
    const int num_k = h >> 6;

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
            int mt = (len > 0) ? ((len + BM - 1) >> 7) : 0;
            acc_tiles += mt * num_n_tiles;
            s_tile_prefix[ex + 1] = acc_tiles;
        }
    }
    __syncthreads();

    const int total_tiles = s_tile_prefix[e];
    if (total_tiles == 0) return;

    // cp.async coordinates (256 threads / 8 chunks = 32 rows/step -> 4 iters)
    // Writes exact 128B swizzle layout: `chunk ^ (row & 7)`!
    const int cp_row = tid >> 3;
    const int cp_chunk = tid & 7;
    const int cp_k_elem = cp_chunk << 3;
    const int cp_swz_col = (cp_chunk ^ (cp_row & 7)) << 3;

    const size_t strideH = (size_t)h;
    const size_t strideI = (size_t)i_dim;
    const size_t expert_wd_stride = (size_t)i_dim * strideH;

    int cur_ex = 0;
    int tile_id = blockIdx.x;
    if (tile_id >= total_tiles) return;

    int cur_bm, cur_bn, cur_lo, cur_hi, cur_a_mask;
    const __nv_bfloat16* cur_A_base;
    const __nv_bfloat16* cur_B_base;

    auto decode_tile = [&](int tid_val) {
        while (cur_ex + 1 < e && s_tile_prefix[cur_ex + 1] <= tid_val) {
            cur_ex++;
        }
        cur_lo = s_cu[cur_ex];
        cur_hi = s_cu[cur_ex + 1];
        const int local_tile = tid_val - s_tile_prefix[cur_ex];
        const int num_m_tiles = (cur_hi - cur_lo + BM - 1) >> 7;

        const int num_in_grp = GROUP_M * num_n_tiles;
        const int grp_id = local_tile / num_in_grp;
        const int first_m = grp_id * GROUP_M;
        const int grp_sz_m = min(num_m_tiles - first_m, GROUP_M);
        const int in_grp = local_tile - grp_id * num_in_grp;
        const int tm = first_m + (in_grp % grp_sz_m);
        const int tn = in_grp / grp_sz_m;

        cur_bm = cur_lo + (tm << 7);
        cur_bn = tn << 7;

        cur_A_base = dy + (size_t)(cur_bm + cp_row) * strideH + cp_k_elem;
        cur_B_base = wd + (size_t)cur_ex * expert_wd_stride + (size_t)(cur_bn + cp_row) * strideH + cp_k_elem;

        int mask = 0;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (cur_bm + cp_row + (it << 5) < cur_hi) mask |= (1 << it);
        }
        cur_a_mask = mask;
    };

    auto issue_stage = [&](int st, int kt) {
        int k_off = kt << 6;
        __nv_bfloat16* sA = smem_stages + st * STAGE_ELEMS;
        __nv_bfloat16* sB = sA + A_ELEMS;

        if (cur_a_mask == 0xF) {
            const __nv_bfloat16* Ap = cur_A_base + k_off;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                cp_async_cg_16(&sA[(cp_row + (it << 5)) * BK + cp_swz_col], Ap + (size_t)(it << 5) * strideH);
            }
        } else {
            const __nv_bfloat16* A_safe = dy + (size_t)cur_lo * strideH + cp_k_elem + k_off;
            const __nv_bfloat16* Ap = cur_A_base + k_off;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                bool valid = (cur_a_mask >> it) & 1;
                const __nv_bfloat16* src = valid ? (Ap + (size_t)(it << 5) * strideH) : A_safe;
                cp_async_cg_16_pred(&sA[(cp_row + (it << 5)) * BK + cp_swz_col], src, valid ? 16 : 0);
            }
        }

        const __nv_bfloat16* Bp = cur_B_base + k_off;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            cp_async_cg_16(&sB[(cp_row + (it << 5)) * BK + cp_swz_col], Bp + (size_t)(it << 5) * strideH);
        }
        cp_async_commit();
    };

    decode_tile(tile_id);

    // Initial prologue: preload stages 0 and 1
    issue_stage(0, 0);
    if (num_k > 1) issue_stage(1, 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    // ========================================================================
    // HOPPER SM90a WGMMA PATH (2 WarpGroups x wgmma.m64n128k16.f32.bf16.bf16)
    // ========================================================================
    const int wg_id = tid >> 7; // 0 (rows 0..63) or 1 (rows 64..127)
    // Stage 0 descriptors; stage `st` simply adds st * (STAGE_ELEMS * 2 >> 4) = st * 2048
    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>((STAGE_ELEMS * 2) >> 4);
    const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_stages + wg_id * (64 * BK));
    const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_stages + A_ELEMS);

    while (true) {
        if (num_k > PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        fence_proxy_async_shared_cta();
        __syncthreads();

        float acc[64];

        // Peel kt = 0 (SCALE_D = 0 initializes acc in hardware, zero branch in K-loop!)
        if (PRELOAD < num_k) {
            issue_stage(PRELOAD, PRELOAD);
        }
        wgmma_fence();
        wgmma_m64n128k16_bf16<0>(acc, desc_A0 + 0, desc_B0 + 0);
        wgmma_m64n128k16_bf16<1>(acc, desc_A0 + 2, desc_B0 + 2);
        wgmma_m64n128k16_bf16<1>(acc, desc_A0 + 4, desc_B0 + 4);
        wgmma_m64n128k16_bf16<1>(acc, desc_A0 + 6, desc_B0 + 6);
        wgmma_commit_group();
        wgmma_wait_group<0>();

        int smem_read = 1;
        int smem_write = 0;

        for (int kt = 1; kt < num_k; ++kt) {
            if (kt + PRELOAD - 1 < num_k) {
                cp_async_wait<PRELOAD - 1>();
            } else {
                cp_async_wait<0>();
            }
            fence_proxy_async_shared_cta();
            __syncthreads();

            if (kt + PRELOAD < num_k) {
                issue_stage(smem_write, kt + PRELOAD);
            }

            uint64_t st_off = static_cast<uint64_t>(smem_read) * STAGE_DESC_STRIDE;
            uint64_t dA = desc_A0 + st_off;
            uint64_t dB = desc_B0 + st_off;

            wgmma_fence();
            wgmma_m64n128k16_bf16<1>(acc, dA + 0, dB + 0);
            wgmma_m64n128k16_bf16<1>(acc, dA + 2, dB + 2);
            wgmma_m64n128k16_bf16<1>(acc, dA + 4, dB + 4);
            wgmma_m64n128k16_bf16<1>(acc, dA + 6, dB + 6);
            wgmma_commit_group();
            wgmma_wait_group<0>();

            smem_read = (smem_read + 1 == STAGES) ? 0 : smem_read + 1;
            smem_write = (smem_write + 1 == STAGES) ? 0 : smem_write + 1;
        }

        // Save epilogue bounds and launch NEXT tile's cp.async into Stage[0..1]
        const int epi_bm = cur_bm;
        const int epi_bn = cur_bn;
        const int epi_hi = cur_hi;

        int next_tile_id = tile_id + gridDim.x;
        bool has_next = (next_tile_id < total_tiles);
        __syncthreads();
        if (has_next) {
            decode_tile(next_tile_id);
            issue_stage(0, 0);
            if (num_k > 1) issue_stage(1, 1);
        }

        // ====================================================================
        // 2-Slice 64x128 XOR-Swizzled Stage-2 Epilogue (EXACT 32 KB, 0 conflicts!)
        // Warp `warp_id` (0..7) owns 16 rows x 128 cols:
        //   r_half=0 -> rows warp_id*16 + 0..7   (stored to s_row = warp_id*8 + gid)
        //   r_half=1 -> rows warp_id*16 + 8..15  (stored to s_row = warp_id*8 + gid)
        // ====================================================================
        {
            float* sEpi = reinterpret_cast<float*>(smem_stages + 2 * STAGE_ELEMS);
            const int gid = lane_id >> 2;         // 0..7
            const int tid_g = (lane_id & 3) << 1; // 0, 2, 4, 6
            const int s_row = (warp_id << 3) + gid; // 0..63
            const int c_sub2 = tid_g & 2;

            const int epi_r = tid >> 4;        // 0..15
            const int epi_c_lane = tid & 15;   // 0..15
            const int epi_c = epi_c_lane << 3; // 0, 8, ..., 120
            const int c4_r_lo = epi_c_lane << 1;
            const int c4_r_hi = c4_r_lo + 1;

            #pragma unroll
            for (int r_half = 0; r_half < 2; ++r_half) {
                #pragma unroll
                for (int n_i = 0; n_i < 16; ++n_i) {
                    int c4 = ((n_i << 3) + tid_g) >> 2;
                    int sc = (epi_swz_c4(c4, s_row) << 2) | c_sub2;
                    float d0 = (r_half == 0) ? acc[n_i * 4 + 0] : acc[n_i * 4 + 2];
                    float d1 = (r_half == 0) ? acc[n_i * 4 + 1] : acc[n_i * 4 + 3];
                    *reinterpret_cast<float2*>(&sEpi[(s_row << 7) + sc]) = make_float2(d0, d1);
                }
                __syncthreads();

                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    int lr0 = ((pair * 2) << 4) + epi_r;
                    int lr1 = ((pair * 2 + 1) << 4) + epi_r;
                    int g_row0 = epi_bm + ((lr0 >> 3) << 4) + (r_half << 3) + (lr0 & 7);
                    int g_row1 = epi_bm + ((lr1 >> 3) << 4) + (r_half << 3) + (lr1 & 7);
                    bool v0 = (g_row0 < epi_hi);
                    bool v1 = (g_row1 < epi_hi);
                    size_t idx0 = (size_t)g_row0 * strideI + (epi_bn + epi_c);
                    size_t idx1 = (size_t)g_row1 * strideI + (epi_bn + epi_c);

                    uint4 p0, u0, p1, u1;
                    if (v0) {
                        p0 = *reinterpret_cast<const uint4*>(&p[idx0]);
                        u0 = *reinterpret_cast<const uint4*>(&u[idx0]);
                    }
                    if (v1) {
                        p1 = *reinterpret_cast<const uint4*>(&p[idx1]);
                        u1 = *reinterpret_cast<const uint4*>(&u[idx1]);
                    }

                    if (v0) {
                        const float4 d_lo = *reinterpret_cast<const float4*>(
                            &sEpi[(lr0 << 7) + (epi_swz_c4(c4_r_lo, lr0) << 2)]);
                        const float4 d_hi = *reinterpret_cast<const float4*>(
                            &sEpi[(lr0 << 7) + (epi_swz_c4(c4_r_hi, lr0) << 2)]);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
                        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                        uint4 dp_v, du_v;
                        __nv_bfloat162* dp2 = reinterpret_cast<__nv_bfloat162*>(&dp_v);
                        __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&du_v);
                        swiglu_bwd_pair(d_lo.x, d_lo.y, p2[0], u2[0], dp2[0], du2[0]);
                        swiglu_bwd_pair(d_lo.z, d_lo.w, p2[1], u2[1], dp2[1], du2[1]);
                        swiglu_bwd_pair(d_hi.x, d_hi.y, p2[2], u2[2], dp2[2], du2[2]);
                        swiglu_bwd_pair(d_hi.z, d_hi.w, p2[3], u2[3], dp2[3], du2[3]);
                        *reinterpret_cast<uint4*>(&dp[idx0]) = dp_v;
                        *reinterpret_cast<uint4*>(&du[idx0]) = du_v;
                    }
                    if (v1) {
                        const float4 d_lo = *reinterpret_cast<const float4*>(
                            &sEpi[(lr1 << 7) + (epi_swz_c4(c4_r_lo, lr1) << 2)]);
                        const float4 d_hi = *reinterpret_cast<const float4*>(
                            &sEpi[(lr1 << 7) + (epi_swz_c4(c4_r_hi, lr1) << 2)]);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
                        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                        uint4 dp_v, du_v;
                        __nv_bfloat162* dp2 = reinterpret_cast<__nv_bfloat162*>(&dp_v);
                        __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&du_v);
                        swiglu_bwd_pair(d_lo.x, d_lo.y, p2[0], u2[0], dp2[0], du2[0]);
                        swiglu_bwd_pair(d_lo.z, d_lo.w, p2[1], u2[1], dp2[1], du2[1]);
                        swiglu_bwd_pair(d_hi.x, d_hi.y, p2[2], u2[2], dp2[2], du2[2]);
                        swiglu_bwd_pair(d_hi.z, d_hi.w, p2[3], u2[3], dp2[3], du2[3]);
                        *reinterpret_cast<uint4*>(&dp[idx1]) = dp_v;
                        *reinterpret_cast<uint4*>(&du[idx1]) = du_v;
                    }
                }
                if (r_half == 0) __syncthreads();
            }
        }

        if (!has_next) break;
        tile_id = next_tile_id;
    }

#else
    // ========================================================================
    // UNIVERSAL MMA.SYNC PATH (sm_80 / sm_89 / sm_120)
    // ========================================================================
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int wm_base = warp_m << 5;
    const int wn_base = warp_n << 6;
    const int ldm_a_row = lane_id & 15;
    const int ldm_a_sub = lane_id >> 4;
    const int a_row0 = wm_base + ldm_a_row;
    const int a_xor = a_row0 & 7;

    const int ldm_b_n_off = ((lane_id >> 4) << 3) + (lane_id & 7);
    const int ldm_b_k_sub = (lane_id >> 3) & 1;
    const int b_xor = ldm_b_n_off & 7;

    while (true) {
        if (num_k > PRELOAD) {
            cp_async_wait<PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float acc[2][8][4];
        #pragma unroll
        for (int m_i = 0; m_i < 2; ++m_i)
            #pragma unroll
            for (int n_i = 0; n_i < 8; ++n_i)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc[m_i][n_i][r] = 0.0f;

        int smem_read = 0;
        int smem_write = PRELOAD;

        uint32_t ra[2][2][4];
        uint32_t rb[2][4];
        {
            const __nv_bfloat16* sA0 = smem_stages;
            const __nv_bfloat16* sB0 = sA0 + A_ELEMS;
            int a_col = (ldm_a_sub ^ a_xor) << 3;
            ldmatrix_x4(ra[0][0][0], ra[0][0][1], ra[0][0][2], ra[0][0][3], &sA0[a_row0 * BK + a_col]);
            ldmatrix_x4(ra[0][1][0], ra[0][1][1], ra[0][1][2], ra[0][1][3], &sA0[(a_row0 + 16) * BK + a_col]);
            int b_col = (ldm_b_k_sub ^ b_xor) << 3;
            ldmatrix_x4(rb[0][0], rb[0][1], rb[0][2], rb[0][3], &sB0[(wn_base + ldm_b_n_off) * BK + b_col]);
        }

        for (int kt = 0; kt < num_k; ++kt) {
            if (kt + PRELOAD < num_k) {
                issue_stage(smem_write, kt + PRELOAD);
            }

            const __nv_bfloat16* sA = smem_stages + smem_read * STAGE_ELEMS;
            const __nv_bfloat16* sB = sA + A_ELEMS;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int rc_a = ks & 1;
                const int rn_a = rc_a ^ 1;
                const int k_chunk = ks << 1;
                const int b_col = ((k_chunk + ldm_b_k_sub) ^ b_xor) << 3;

                if (ks < 3) {
                    int a_col_n = (((k_chunk + 2) + ldm_a_sub) ^ a_xor) << 3;
                    ldmatrix_x4(ra[rn_a][0][0], ra[rn_a][0][1], ra[rn_a][0][2], ra[rn_a][0][3],
                                &sA[a_row0 * BK + a_col_n]);
                    ldmatrix_x4(ra[rn_a][1][0], ra[rn_a][1][1], ra[rn_a][1][2], ra[rn_a][1][3],
                                &sA[(a_row0 + 16) * BK + a_col_n]);
                }

                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int rc_b = np & 1;
                    const int rn_b = rc_b ^ 1;
                    if (np < 3) {
                        ldmatrix_x4(rb[rn_b][0], rb[rn_b][1], rb[rn_b][2], rb[rn_b][3],
                                    &sB[(wn_base + (np + 1) * 16 + ldm_b_n_off) * BK + b_col]);
                    } else if (ks < 3) {
                        int b_col_n = (((k_chunk + 2) + ldm_b_k_sub) ^ b_xor) << 3;
                        ldmatrix_x4(rb[0][0], rb[0][1], rb[0][2], rb[0][3],
                                    &sB[(wn_base + ldm_b_n_off) * BK + b_col_n]);
                    }

                    const int n0 = np << 1;
                    const int n1 = n0 + 1;
                    mma_m16n8k16_bf16(acc[0][n0][0], acc[0][n0][1], acc[0][n0][2], acc[0][n0][3],
                                      ra[rc_a][0][0], ra[rc_a][0][1], ra[rc_a][0][2], ra[rc_a][0][3],
                                      rb[rc_b][0], rb[rc_b][1]);
                    mma_m16n8k16_bf16(acc[0][n1][0], acc[0][n1][1], acc[0][n1][2], acc[0][n1][3],
                                      ra[rc_a][0][0], ra[rc_a][0][1], ra[rc_a][0][2], ra[rc_a][0][3],
                                      rb[rc_b][2], rb[rc_b][3]);
                    mma_m16n8k16_bf16(acc[1][n0][0], acc[1][n0][1], acc[1][n0][2], acc[1][n0][3],
                                      ra[rc_a][1][0], ra[rc_a][1][1], ra[rc_a][1][2], ra[rc_a][1][3],
                                      rb[rc_b][0], rb[rc_b][1]);
                    mma_m16n8k16_bf16(acc[1][n1][0], acc[1][n1][1], acc[1][n1][2], acc[1][n1][3],
                                      ra[rc_a][1][0], ra[rc_a][1][1], ra[rc_a][1][2], ra[rc_a][1][3],
                                      rb[rc_b][2], rb[rc_b][3]);
                }
            }

            smem_read = (smem_read + 1 == STAGES) ? 0 : smem_read + 1;
            smem_write = (smem_write + 1 == STAGES) ? 0 : smem_write + 1;

            if (kt + 1 < num_k) {
                if (kt + PRELOAD < num_k) {
                    cp_async_wait<PRELOAD - 1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();

                const __nv_bfloat16* sA_n = smem_stages + smem_read * STAGE_ELEMS;
                const __nv_bfloat16* sB_n = sA_n + A_ELEMS;
                int a_col = (ldm_a_sub ^ a_xor) << 3;
                ldmatrix_x4(ra[0][0][0], ra[0][0][1], ra[0][0][2], ra[0][0][3], &sA_n[a_row0 * BK + a_col]);
                ldmatrix_x4(ra[0][1][0], ra[0][1][1], ra[0][1][2], ra[0][1][3], &sA_n[(a_row0 + 16) * BK + a_col]);
                int b_col = (ldm_b_k_sub ^ b_xor) << 3;
                ldmatrix_x4(rb[0][0], rb[0][1], rb[0][2], rb[0][3], &sB_n[(wn_base + ldm_b_n_off) * BK + b_col]);
            }
        }

        const int epi_bm = cur_bm;
        const int epi_bn = cur_bn;
        const int epi_hi = cur_hi;

        int next_tile_id = tile_id + gridDim.x;
        bool has_next = (next_tile_id < total_tiles);
        __syncthreads();
        if (has_next) {
            decode_tile(next_tile_id);
            issue_stage(0, 0);
            if (num_k > 1) issue_stage(1, 1);
        }

        {
            float* sEpi = reinterpret_cast<float*>(smem_stages + 2 * STAGE_ELEMS);
            const int gid = lane_id >> 2;
            const int tid_g = (lane_id & 3) << 1;
            const int s_row0 = (warp_m << 4) + gid;
            const int s_row1 = s_row0 + 8;
            const int c_sub2 = tid_g & 2;

            const int epi_r = tid >> 4;
            const int epi_c_lane = tid & 15;
            const int epi_c = epi_c_lane << 3;
            const int c4_r_lo = epi_c_lane << 1;
            const int c4_r_hi = c4_r_lo + 1;

            #pragma unroll
            for (int m_i = 0; m_i < 2; ++m_i) {
                #pragma unroll
                for (int n_i = 0; n_i < 8; ++n_i) {
                    int c4 = (wn_base + (n_i << 3) + tid_g) >> 2;
                    int sc0 = (epi_swz_c4(c4, s_row0) << 2) | c_sub2;
                    int sc1 = (epi_swz_c4(c4, s_row1) << 2) | c_sub2;
                    *reinterpret_cast<float2*>(&sEpi[(s_row0 << 7) + sc0]) =
                        make_float2(acc[m_i][n_i][0], acc[m_i][n_i][1]);
                    *reinterpret_cast<float2*>(&sEpi[(s_row1 << 7) + sc1]) =
                        make_float2(acc[m_i][n_i][2], acc[m_i][n_i][3]);
                }
                __syncthreads();

                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    int lr0 = ((pair * 2) << 4) + epi_r;
                    int lr1 = ((pair * 2 + 1) << 4) + epi_r;
                    int g_row0 = epi_bm + ((lr0 >> 4) << 5) + (m_i << 4) + (lr0 & 15);
                    int g_row1 = epi_bm + ((lr1 >> 4) << 5) + (m_i << 4) + (lr1 & 15);
                    bool v0 = (g_row0 < epi_hi);
                    bool v1 = (g_row1 < epi_hi);
                    size_t idx0 = (size_t)g_row0 * strideI + (epi_bn + epi_c);
                    size_t idx1 = (size_t)g_row1 * strideI + (epi_bn + epi_c);

                    uint4 p0, u0, p1, u1;
                    if (v0) {
                        p0 = *reinterpret_cast<const uint4*>(&p[idx0]);
                        u0 = *reinterpret_cast<const uint4*>(&u[idx0]);
                    }
                    if (v1) {
                        p1 = *reinterpret_cast<const uint4*>(&p[idx1]);
                        u1 = *reinterpret_cast<const uint4*>(&u[idx1]);
                    }

                    if (v0) {
                        const float4 d_lo = *reinterpret_cast<const float4*>(
                            &sEpi[(lr0 << 7) + (epi_swz_c4(c4_r_lo, lr0) << 2)]);
                        const float4 d_hi = *reinterpret_cast<const float4*>(
                            &sEpi[(lr0 << 7) + (epi_swz_c4(c4_r_hi, lr0) << 2)]);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
                        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                        uint4 dp_v, du_v;
                        __nv_bfloat162* dp2 = reinterpret_cast<__nv_bfloat162*>(&dp_v);
                        __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&du_v);
                        swiglu_bwd_pair(d_lo.x, d_lo.y, p2[0], u2[0], dp2[0], du2[0]);
                        swiglu_bwd_pair(d_lo.z, d_lo.w, p2[1], u2[1], dp2[1], du2[1]);
                        swiglu_bwd_pair(d_hi.x, d_hi.y, p2[2], u2[2], dp2[2], du2[2]);
                        swiglu_bwd_pair(d_hi.z, d_hi.w, p2[3], u2[3], dp2[3], du2[3]);
                        *reinterpret_cast<uint4*>(&dp[idx0]) = dp_v;
                        *reinterpret_cast<uint4*>(&du[idx0]) = du_v;
                    }
                    if (v1) {
                        const float4 d_lo = *reinterpret_cast<const float4*>(
                            &sEpi[(lr1 << 7) + (epi_swz_c4(c4_r_lo, lr1) << 2)]);
                        const float4 d_hi = *reinterpret_cast<const float4*>(
                            &sEpi[(lr1 << 7) + (epi_swz_c4(c4_r_hi, lr1) << 2)]);
                        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
                        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                        uint4 dp_v, du_v;
                        __nv_bfloat162* dp2 = reinterpret_cast<__nv_bfloat162*>(&dp_v);
                        __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&du_v);
                        swiglu_bwd_pair(d_lo.x, d_lo.y, p2[0], u2[0], dp2[0], du2[0]);
                        swiglu_bwd_pair(d_lo.z, d_lo.w, p2[1], u2[1], dp2[1], du2[1]);
                        swiglu_bwd_pair(d_hi.x, d_hi.y, p2[2], u2[2], dp2[2], du2[2]);
                        swiglu_bwd_pair(d_hi.z, d_hi.w, p2[3], u2[3], dp2[3], du2[3]);
                        *reinterpret_cast<uint4*>(&dp[idx1]) = dp_v;
                        *reinterpret_cast<uint4*>(&du[idx1]) = du_v;
                    }
                }
                if (m_i == 0) __syncthreads();
            }
        }

        if (!has_next) break;
        tile_id = next_tile_id;
    }
#endif
}

struct DeviceInfo {
    int sms;
    int max_optin_smem;
};

const DeviceInfo& get_device_info() {
    static DeviceInfo info{0, 0};
    if (info.sms == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&info.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&info.max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    }
    return info;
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

    const auto& dev_info = get_device_info();
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3, NUM_THREADS = 256;
    constexpr size_t base_smem = (STAGES * (BM * BK + BN * BK)) * sizeof(__nv_bfloat16);
    size_t smem_bytes = base_smem + 2 * (size_t)(e + 1) * sizeof(int);
    smem_bytes = (smem_bytes + 15) & ~size_t(15);

    const bool aligned_ptrs =
        (((uintptr_t)dy | (uintptr_t)wd | (uintptr_t)p |
          (uintptr_t)u | (uintptr_t)dp | (uintptr_t)du) & 15) == 0;

    if ((h & 63) == 0 && (i & 127) == 0 && e <= MAX_SMEM_E &&
        aligned_ptrs && (int)smem_bytes <= dev_info.max_optin_smem) {

        auto kernel = grouped_gemm_swiglu_128x128x64<8>;
        static size_t max_smem_set = 0;
        static int active_blocks_per_sm = 0;
        if (smem_bytes > max_smem_set) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            max_smem_set = smem_bytes;
        }
        if (active_blocks_per_sm == 0) {
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_sm, kernel, NUM_THREADS, smem_bytes);
            if (active_blocks_per_sm < 1) active_blocks_per_sm = 1;
        }

        int max_m_tiles = (m + BM - 1) / BM + e;
        int max_tiles = max_m_tiles * (i / BN);
        int grid_x = dev_info.sms * active_blocks_per_sm;
        if (grid_x > max_tiles) grid_x = max_tiles;
        if (grid_x < 1) grid_x = 1;

        kernel<<<grid_x, NUM_THREADS, smem_bytes>>>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
        return;
    }

    dim3 block(16, 16);
    dim3 grid((i + 15) / 16, (m + 15) / 16);
    grouped_gemm_swiglu_general<<<grid, block>>>(
        dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
}
