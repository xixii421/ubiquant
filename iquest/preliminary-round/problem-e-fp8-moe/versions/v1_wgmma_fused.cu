#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace {

// ============================================================================
// Constants & Fast Math Helpers
// ============================================================================
static constexpr float FP8_MAX = 448.0f;
static constexpr float INV_FP8_MAX = 1.0f / 448.0f;
static constexpr float SCALE_EPS = 1e-4f;
static constexpr float BETA = 10.0f;
static constexpr float INV_BETA = 0.1f;
static constexpr int MAX_EXPERTS = 256;

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return fast_rcp(1.0f + __expf(-x));
}

__device__ __forceinline__ float situglu_fwd(float g, float u) {
    float tg = fast_tanh(g * INV_BETA);
    float tu = fast_tanh(u * INV_BETA);
    float s  = fast_sigmoid(g);
    return (BETA * tg * s) * (BETA * tu);
}

__device__ __forceinline__ void situglu_bwd(
    float g, float u, float da, float& dgate, float& dup) {
    float tg = fast_tanh(g * INV_BETA);
    float tu = fast_tanh(u * INV_BETA);
    float s  = fast_sigmoid(g);
    float gate_act = BETA * tg * s;
    float up_act   = BETA * tu;
    dgate = da * up_act * (fmaf(-tg, tg, 1.0f) * s + gate_act * (1.0f - s));
    dup   = da * gate_act * fmaf(-tu, tu, 1.0f);
}

__device__ __forceinline__ uint32_t pack_fp8x4(float v0, float v1, float v2, float v3) {
    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Swizzle for [128, 128] BF16 tile: 0 bank conflicts on BOTH row-wise (uint2) and col-wise (r=lane*4+k)
__device__ __forceinline__ int bf16_128_swz(int r, int c) {
    return (c & 3) | (((c >> 2) ^ ((r >> 2) & 31)) << 2);
}

// ============================================================================
// PTX Async Copy & Tensor Core Helpers
// ============================================================================
__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_pred(void* smem_ptr, const void* gmem_ptr, int src_size) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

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

// 128B-swizzled K-major SMEM descriptor for [ROWS, BK=128] FP8 (128 bytes/row)
__device__ __forceinline__ uint64_t make_wgmma_desc_sw128(const void* smem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    uint64_t desc = static_cast<uint64_t>((addr >> 4) & 0x3FFFU);
    desc |= (1ULL << 16);   // LBO = 16B >> 4
    desc |= (64ULL << 32);  // SBO = 1024B >> 4 (8 rows * 128B/row)
    desc |= (1ULL << 62);   // Swizzle mode = 1 (128B swizzle)
    return desc;
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k32_e4m3(
    float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, %66, 1, 1;\n"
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
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif

// ============================================================================
// Device Metadata Layout (recomputed every call on GPU from tokens_per_expert)
// ============================================================================
struct MoeMeta {
    int offsets[MAX_EXPERTS + 1];
    int m_pad_offsets[MAX_EXPERTS + 1];
    int m_tile_prefix[MAX_EXPERTS + 1];
    int lpt_order[MAX_EXPERTS];
    int work_counters[8];
    int valid_r;
    int total_m_tiles;
};

__global__ void build_metadata_kernel(
    const int* __restrict__ tokens_per_expert,
    MoeMeta* __restrict__ meta,
    int e) {
    if (threadIdx.x != 0) return;
    int off = 0;
    int m_pad_off = 0;
    int m_tile_off = 0;
    meta->offsets[0] = 0;
    meta->m_pad_offsets[0] = 0;
    meta->m_tile_prefix[0] = 0;

    int counts[MAX_EXPERTS];
    for (int i = 0; i < e; ++i) {
        int c = tokens_per_expert[i];
        counts[i] = c;
        int tiles = (c + 127) >> 7;
        off += c;
        m_tile_off += tiles;
        m_pad_off += (tiles << 7);
        meta->offsets[i + 1] = off;
        meta->m_tile_prefix[i + 1] = m_tile_off;
        meta->m_pad_offsets[i + 1] = m_pad_off;
        meta->lpt_order[i] = i;
    }
    meta->valid_r = off;
    meta->total_m_tiles = m_tile_off;

    // Insertion sort lpt_order by counts descending (longest K first for wgrad)
    for (int i = 1; i < e; ++i) {
        int key = meta->lpt_order[i];
        int key_c = counts[key];
        int j = i - 1;
        while (j >= 0 && counts[meta->lpt_order[j]] < key_c) {
            meta->lpt_order[j + 1] = meta->lpt_order[j];
            --j;
        }
        meta->lpt_order[j + 1] = key;
    }

    for (int i = 0; i < 8; ++i) {
        meta->work_counters[i] = 0;
    }
}

// Zero dprobs[0..r-1] and invalid tail rows y[valid_r..r-1], dx[valid_r..r-1]
__global__ void zero_dprobs_and_tail_kernel(
    const MoeMeta* __restrict__ meta,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dprobs,
    int r, int h) {
    int valid_r = meta->valid_r;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < r) {
        dprobs[row] = 0.0f;
    }
    // Tail rows (rare on perf cases where valid_r == r, needed for check-A-padding)
    if (valid_r < r) {
        int tail_rows = r - valid_r;
        int total_vec = tail_rows * (h >> 3); // uint4 = 8 BF16
        int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        uint4 z = make_uint4(0, 0, 0, 0);
        uint4* y4 = reinterpret_cast<uint4*>(y + (size_t)valid_r * h);
        uint4* dx4 = reinterpret_cast<uint4*>(dx + (size_t)valid_r * h);
        for (int idx = tid_g; idx < total_vec; idx += stride) {
            y4[idx] = z;
            dx4[idx] = z;
        }
    }
}

// ============================================================================
// Dual Weight Quantizer: BF16 [E, M, K] -> FP8 [E, M, K] + FP8 [E, K, M] + Scale [E, M/128, K/128]
// ============================================================================
__global__ void quant_weight_dual_kernel(
    const __nv_bfloat16* __restrict__ w,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    __nv_fp8_e4m3* __restrict__ w_t_fp8,
    float* __restrict__ w_scale,
    int m_dim, int k_dim) {
    // Grid: (k_dim/128, m_dim/128, e), Block: 256 threads
    const int k_blk = blockIdx.x;
    const int m_blk = blockIdx.y;
    const int ex = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int bm = m_blk << 7;
    const int bk = k_blk << 7;
    const size_t w_ex_off = (size_t)ex * m_dim * k_dim;
    const __nv_bfloat16* W_ex = w + w_ex_off;

    // 256 threads = 16 row-groups x 16 col-chunks (each chunk = 8 BF16 = 16 bytes)
    const int r_base = tid >> 4;     // 0..15
    const int c_chunk = tid & 15;    // 0..15 -> col = c_chunk * 8
    const int c_base = c_chunk << 3; // 0, 8, ..., 120

    uint4 regs[8];
    float local_max = 0.0f;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_base + (it << 4);
        uint4 v = *reinterpret_cast<const uint4*>(&W_ex[(size_t)(bm + r) * k_dim + (bk + c_base)]);
        regs[it] = v;
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f2 = __bfloat1622float2(b2[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        }
    }

    // Block reduce absmax
    __shared__ float s_warp_max[8];
    float wmax = warp_reduce_max(local_max);
    if (lane == 0) s_warp_max[warp_id] = wmax;
    __syncthreads();

    float blk_max = (lane < 8) ? s_warp_max[lane] : 0.0f;
    blk_max = warp_reduce_max(blk_max);
    float clamped = fmaxf(blk_max, SCALE_EPS);
    float scale = clamped * INV_FP8_MAX;
    float inv_scale = FP8_MAX * fast_rcp(clamped);

    if (tid == 0) {
        w_scale[((size_t)ex * (m_dim >> 7) + m_blk) * (k_dim >> 7) + k_blk] = scale;
    }

    // Shared memory transpose buffer: 128 x 132 bytes (padded to avoid bank conflicts on 4-byte reads)
    __shared__ uint8_t s_q[128][132];
    __nv_fp8_e4m3* Wf_ex = w_fp8 + w_ex_off;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_base + (it << 4);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&regs[it]);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);

        uint32_t q0 = pack_fp8x4(f0.x * inv_scale, f0.y * inv_scale, f1.x * inv_scale, f1.y * inv_scale);
        uint32_t q1 = pack_fp8x4(f2.x * inv_scale, f2.y * inv_scale, f3.x * inv_scale, f3.y * inv_scale);

        // Coalesced 8-byte write to w_fp8
        *reinterpret_cast<uint2*>(&Wf_ex[(size_t)(bm + r) * k_dim + (bk + c_base)]) = make_uint2(q0, q1);

        // Store into SMEM for transpose
        *reinterpret_cast<uint32_t*>(&s_q[r][c_base + 0]) = q0;
        *reinterpret_cast<uint32_t*>(&s_q[r][c_base + 4]) = q1;
    }
    __syncthreads();

    // Write transposed w_t_fp8 [E, K, M]: each thread writes 8 rows x 8 cols (uint2 coalesced!)
    __nv_fp8_e4m3* Wt_ex = w_t_fp8 + w_ex_off;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int tr = r_base + (it << 4); // k_loc in 0..127
        uint32_t t0 = (uint32_t)s_q[c_base + 0][tr]
                    | ((uint32_t)s_q[c_base + 1][tr] << 8)
                    | ((uint32_t)s_q[c_base + 2][tr] << 16)
                    | ((uint32_t)s_q[c_base + 3][tr] << 24);
        uint32_t t1 = (uint32_t)s_q[c_base + 4][tr]
                    | ((uint32_t)s_q[c_base + 5][tr] << 8)
                    | ((uint32_t)s_q[c_base + 6][tr] << 16)
                    | ((uint32_t)s_q[c_base + 7][tr] << 24);
        *reinterpret_cast<uint2*>(&Wt_ex[(size_t)(bk + tr) * m_dim + (bm + c_base)]) = make_uint2(t0, t1);
    }
}

// ============================================================================
// Dual Activation Quantizer:
//   MUL_PROBS=false: x [R, H] -> x_row_fp8/scale + x_col_fp8/scale
//   MUL_PROBS=true : (dy [R, H], probs [R]) -> dz_row_fp8/scale + dz_col_fp8/scale
// ============================================================================
template <bool MUL_PROBS>
__global__ void quant_act_dual_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const float* __restrict__ probs,
    const MoeMeta* __restrict__ meta,
    __nv_fp8_e4m3* __restrict__ row_fp8,
    float* __restrict__ row_scale,
    __nv_fp8_e4m3* __restrict__ col_fp8,
    float* __restrict__ col_scale,
    int h, int e, int r_pad) {
    const int k_blk = blockIdx.x;
    const int g_mtile = blockIdx.y;
    const int total_m_tiles = meta->total_m_tiles;
    if (g_mtile >= total_m_tiles) return;

    // Binary search expert from m_tile_prefix
    int lo = 0, hi = e - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (meta->m_tile_prefix[mid + 1] <= g_mtile) lo = mid + 1;
        else hi = mid;
    }
    const int ex = lo;
    const int tm = g_mtile - meta->m_tile_prefix[ex];
    const int row_lo = meta->offsets[ex];
    const int row_hi = meta->offsets[ex + 1];
    const int bm = row_lo + (tm << 7);
    const int m_valid = min(128, row_hi - bm);
    const int m_pad_off = meta->m_pad_offsets[ex];
    const int m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;
    const int col_base = k_blk << 7;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __nv_bfloat16 s_tile[128 * 128]; // 32 KB, swizzled via bf16_128_swz

    // Step 1: Row-wise load, optional probs mul, row FP8 quantize, store to swizzled SMEM
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int r_loc = (warp_id << 4) + it;
        int c_loc = lane << 2; // 4 elements per lane
        int swz_c = bf16_128_swz(r_loc, c_loc);

        if (r_loc < m_valid) {
            int g_row = bm + r_loc;
            uint2 raw = *reinterpret_cast<const uint2*>(&inp[(size_t)g_row * h + col_base + c_loc]);
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);

            if constexpr (MUL_PROBS) {
                float p = probs[g_row];
                f0.x *= p; f0.y *= p; f1.x *= p; f1.y *= p;
                // Round to BF16 to match dz = (dy * p).bfloat16() cleanly
                b0 = __float22bfloat162_rn(f0);
                b1 = __float22bfloat162_rn(f1);
                f0 = __bfloat1622float2(b0);
                f1 = __bfloat1622float2(b1);
                raw.x = *reinterpret_cast<const uint32_t*>(&b0);
                raw.y = *reinterpret_cast<const uint32_t*>(&b1);
            }

            // Store BF16 to SMEM for vertical quantization
            *reinterpret_cast<uint2*>(&s_tile[(r_loc << 7) + swz_c]) = raw;

            // Row absmax across 32 lanes (1x128 block)
            float vmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            vmax = warp_reduce_max(vmax);
            float clamped = fmaxf(vmax, SCALE_EPS);
            float sc = clamped * INV_FP8_MAX;
            float inv_sc = FP8_MAX * fast_rcp(clamped);

            if (lane == 0) {
                row_scale[(size_t)k_blk * r_pad + g_row] = sc;
            }
            uint32_t q4 = pack_fp8x4(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
            *reinterpret_cast<uint32_t*>(&row_fp8[(size_t)g_row * h + col_base + c_loc]) = q4;
        } else {
            // Zero padding in SMEM so col absmax treats padding as 0
            *reinterpret_cast<uint2*>(&s_tile[(r_loc << 7) + swz_c]) = make_uint2(0, 0);
        }
    }

    __syncthreads();

    // Step 2: Col-wise quantize along M (1x128 block per column, 0 bank conflicts!)
    __nv_fp8_e4m3* col_fp8_ex = col_fp8 + (size_t)h * m_pad_off;
    float* col_scale_ex = col_scale + (size_t)h * (m_pad_off >> 7) + (size_t)tm * h;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int c_loc = (warp_id << 4) + it;
        int r0 = lane << 2;
        int swz_c = bf16_128_swz(r0, c_loc);
        float v0 = __bfloat162float(s_tile[((r0 + 0) << 7) + swz_c]);
        float v1 = __bfloat162float(s_tile[((r0 + 1) << 7) + swz_c]);
        float v2 = __bfloat162float(s_tile[((r0 + 2) << 7) + swz_c]);
        float v3 = __bfloat162float(s_tile[((r0 + 3) << 7) + swz_c]);

        float vmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        vmax = warp_reduce_max(vmax);
        float clamped = fmaxf(vmax, SCALE_EPS);
        float sc = clamped * INV_FP8_MAX;
        float inv_sc = FP8_MAX * fast_rcp(clamped);

        if (lane == 0) {
            col_scale_ex[col_base + c_loc] = sc;
        }
        uint32_t q4 = pack_fp8x4(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
        *reinterpret_cast<uint32_t*>(&col_fp8_ex[(size_t)(col_base + c_loc) * m_pad_e + (tm << 7) + r0]) = q4;
    }
}

// ============================================================================
// Reusable 128x128x128 Blockwise FP8 GEMM Inner Loop Device Helper
//   WGRAD_MODE = false: A is [M, K] (1x128 scale in [K/128, r_pad]), B is [N, K] (128x128 scalar scale)
//   WGRAD_MODE = true : A is [M, K] (1x128 scale in [K/128, M]),     B is [N, K] (1x128 scale in [K/128, N])
//
// SMEM layout starting at `smem_base` (1024B aligned):
//   Stage st in [0..STAGES-1]:
//     sA: 16384 B (128x128 FP8, 128B swizzled)
//     sB: 16384 B (128x128 FP8, 128B swizzled)
//   Scales after stages:
//     s_sA[STAGES][128] floats (STAGES * 512 B)
//     s_sB[STAGES][128] floats (STAGES * 512 B)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
static constexpr int GEMM_STAGES = 4;
static constexpr int GEMM_PRELOAD = 3;
#else
static constexpr int GEMM_STAGES = 2;
static constexpr int GEMM_PRELOAD = 1;
#endif
static constexpr int GEMM_STAGE_BYTES = 32768; // 16KB A + 16KB B
static constexpr int GEMM_SCALES_OFFSET = GEMM_STAGES * GEMM_STAGE_BYTES;
static constexpr int GEMM_BASE_SMEM_BYTES = GEMM_SCALES_OFFSET + GEMM_STAGES * 1024;

template <bool WGRAD_MODE>
__device__ __forceinline__ void run_fp8_gemm_128x128(
    float (&final_acc)[64],
    uint8_t* smem_base,
    const __nv_fp8_e4m3* A_tile_base, // points to row bm, col 0
    size_t strideA,
    const __nv_fp8_e4m3* B_tile_base, // points to row bn, col 0
    size_t strideB,
    const float* sA_base,             // points to k_blk=0, row bm (stride sA_k_stride)
    size_t sA_k_stride,
    const float* sB_base,             // if !WGRAD_MODE: points to (ex, n_blk, k=0) or strided by sB_k_stride
    size_t sB_k_stride,
    int m_valid,                      // valid rows in A tile (<=128); for WGRAD_MODE always 128
    int num_k,                        // number of K=128 blocks
    int tid) {

    #pragma unroll
    for (int i = 0; i < 64; ++i) final_acc[i] = 0.0f;
    if (num_k <= 0) return;

    // cp.async coordinates: 256 threads / 8 chunks (16B each) = 32 rows/step -> 4 iters
    const int cp_row = tid >> 3;                          // 0..31
    const int cp_chunk = tid & 7;                         // 0..7
    const int cp_k_off = cp_chunk << 4;                   // 0, 16, ..., 112
    const int cp_swz_col = (cp_chunk ^ (cp_row & 7)) << 4;

    int a_mask = 0xF;
    if constexpr (!WGRAD_MODE) {
        a_mask = 0;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (cp_row + (it << 5) < m_valid) a_mask |= (1 << it);
        }
    }

    float* s_sA = reinterpret_cast<float*>(smem_base + GEMM_SCALES_OFFSET);
    float* s_sB = s_sA + GEMM_STAGES * 128;

    auto issue_stage = [&](int st, int kt) {
        size_t k_byte = (size_t)kt << 7;
        uint8_t* sA = smem_base + st * GEMM_STAGE_BYTES;
        uint8_t* sB = sA + 16384;

        if constexpr (WGRAD_MODE) {
            const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                cp_async_cg_16(sA + ((cp_row + (it << 5)) << 7) + cp_swz_col, Ap + (size_t)(it << 5) * strideA);
            }
        } else {
            if (a_mask == 0xF) {
                const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    cp_async_cg_16(sA + ((cp_row + (it << 5)) << 7) + cp_swz_col, Ap + (size_t)(it << 5) * strideA);
                }
            } else {
                const uint8_t* A_safe = reinterpret_cast<const uint8_t*>(A_tile_base + k_byte + cp_k_off);
                const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    bool v = (a_mask >> it) & 1;
                    cp_async_cg_16_pred(
                        sA + ((cp_row + (it << 5)) << 7) + cp_swz_col,
                        v ? (Ap + (size_t)(it << 5) * strideA) : A_safe,
                        v ? 16 : 0);
                }
            }
        }

        const uint8_t* Bp = reinterpret_cast<const uint8_t*>(B_tile_base + (size_t)cp_row * strideB + k_byte + cp_k_off);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            cp_async_cg_16(sB + ((cp_row + (it << 5)) << 7) + cp_swz_col, Bp + (size_t)(it << 5) * strideB);
        }
        cp_async_commit();

        // Load scales for this K-block into SMEM (coalesced!)
        if (tid < 128) {
            bool v = WGRAD_MODE || (tid < m_valid);
            s_sA[st * 128 + tid] = v ? sA_base[(size_t)kt * sA_k_stride + tid] : 0.0f;
        } else {
            int j = tid - 128;
            if constexpr (WGRAD_MODE) {
                s_sB[st * 128 + j] = sB_base[(size_t)kt * sB_k_stride + j];
            } else if (j == 0) {
                s_sB[st * 128 + 0] = sB_base[(size_t)kt * sB_k_stride];
            }
        }
    };

    // Prologue preload
    #pragma unroll
    for (int s = 0; s < GEMM_PRELOAD; ++s) {
        if (s < num_k) issue_stage(s, s);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    // ========================================================================
    // HOPPER SM90a: 2 Warpgroups x wgmma.m64n128k32.f32.e4m3.e4m3
    // ========================================================================
    const int wg_id = tid >> 7;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = (lane & 3) << 1;
    const int r0 = (warp_id << 4) + gid;
    const int r1 = r0 + 8;

    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>(GEMM_STAGE_BYTES >> 4);
    const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_base + wg_id * (64 * 128));
    const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_base + 16384);

    int smem_read = 0;
    int smem_write = GEMM_PRELOAD % GEMM_STAGES;

    for (int kt = 0; kt < num_k; ++kt) {
        if (kt + GEMM_PRELOAD - 1 < num_k) {
            cp_async_wait<GEMM_PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        fence_proxy_async_shared_cta();
        __syncthreads();

        if (kt + GEMM_PRELOAD < num_k) {
            issue_stage(smem_write, kt + GEMM_PRELOAD);
        }

        uint64_t st_off = static_cast<uint64_t>(smem_read) * STAGE_DESC_STRIDE;
        uint64_t dA = desc_A0 + st_off;
        uint64_t dB = desc_B0 + st_off;

        float w_acc[64];
        wgmma_fence();
        wgmma_m64n128k32_e4m3<0>(w_acc, dA + 0, dB + 0);
        wgmma_m64n128k32_e4m3<1>(w_acc, dA + 2, dB + 2);
        wgmma_m64n128k32_e4m3<1>(w_acc, dA + 4, dB + 4);
        wgmma_m64n128k32_e4m3<1>(w_acc, dA + 6, dB + 6);
        wgmma_commit_group();
        wgmma_wait_group<0>();

        // Blockwise FP32 promotion!
        const float sa0 = s_sA[smem_read * 128 + r0];
        const float sa1 = s_sA[smem_read * 128 + r1];
        if constexpr (!WGRAD_MODE) {
            const float sb = s_sB[smem_read * 128 + 0];
            const float s0 = sa0 * sb;
            const float s1 = sa1 * sb;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                final_acc[i * 4 + 0] = fmaf(w_acc[i * 4 + 0], s0, final_acc[i * 4 + 0]);
                final_acc[i * 4 + 1] = fmaf(w_acc[i * 4 + 1], s0, final_acc[i * 4 + 1]);
                final_acc[i * 4 + 2] = fmaf(w_acc[i * 4 + 2], s1, final_acc[i * 4 + 2]);
                final_acc[i * 4 + 3] = fmaf(w_acc[i * 4 + 3], s1, final_acc[i * 4 + 3]);
            }
        } else {
            const float* sb_ptr = &s_sB[smem_read * 128];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float2 sb2 = *reinterpret_cast<const float2*>(&sb_ptr[(i << 3) + tid_g]);
                final_acc[i * 4 + 0] = fmaf(w_acc[i * 4 + 0], sa0 * sb2.x, final_acc[i * 4 + 0]);
                final_acc[i * 4 + 1] = fmaf(w_acc[i * 4 + 1], sa0 * sb2.y, final_acc[i * 4 + 1]);
                final_acc[i * 4 + 2] = fmaf(w_acc[i * 4 + 2], sa1 * sb2.x, final_acc[i * 4 + 2]);
                final_acc[i * 4 + 3] = fmaf(w_acc[i * 4 + 3], sa1 * sb2.y, final_acc[i * 4 + 3]);
            }
        }

        smem_read = (smem_read + 1 == GEMM_STAGES) ? 0 : smem_read + 1;
        smem_write = (smem_write + 1 == GEMM_STAGES) ? 0 : smem_write + 1;
    }

#else
    // ========================================================================
    // ADA SM89 (L4): 4x2 Warps x mma.m16n8k32.row.col.f32.e4m3.e4m3.f32
    // ========================================================================
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3 (32 rows each)
    const int warp_n = warp_id & 1;  // 0..1 (64 cols each)
    const int gid = lane >> 2;
    const int tid_g = (lane & 3) << 1;

    int smem_read = 0;
    int smem_write = GEMM_PRELOAD % GEMM_STAGES;

    for (int kt = 0; kt < num_k; ++kt) {
        if (kt + GEMM_PRELOAD - 1 < num_k) {
            cp_async_wait<GEMM_PRELOAD - 1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (kt + GEMM_PRELOAD < num_k) {
            issue_stage(smem_write, kt + GEMM_PRELOAD);
        }

        const uint8_t* sA = smem_base + smem_read * GEMM_STAGE_BYTES;
        const uint8_t* sB = sA + 16384;

        float w_acc[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) w_acc[i] = 0.0f;

        // 4 K-steps of k=32
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_chunk0 = ks * 2; // 16-byte chunk index (0, 2, 4, 6)
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = (warp_m << 5) + (mi << 4) + (lane & 15);
                int ach = (k_chunk0 + (lane >> 4)) ^ (ar & 7);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            sA + (ar << 7) + (ach << 4));
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                // Load 2 B tiles (16 rows x 32 bytes) with one ldmatrix.x4
                int sub = lane >> 3; // 0: r0..7 k0, 1: r0..7 k1, 2: r8..15 k0, 3: r8..15 k1
                int br = (warp_n << 6) + (ni << 4) + ((sub & 2) << 2) + (lane & 7);
                int bch = (k_chunk0 + (sub & 1)) ^ (br & 7);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sB + (br << 7) + (bch << 4));

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int idx0 = (mi * 8 + ni * 2 + 0) * 4;
                    int idx1 = (mi * 8 + ni * 2 + 1) * 4;
                    mma_m16n8k32_e4m3(
                        w_acc[idx0 + 0], w_acc[idx0 + 1], w_acc[idx0 + 2], w_acc[idx0 + 3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
                    mma_m16n8k32_e4m3(
                        w_acc[idx1 + 0], w_acc[idx1 + 1], w_acc[idx1 + 2], w_acc[idx1 + 3],
                        a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b2, b3);
                }
            }
        }

        // Blockwise FP32 promotion
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = (warp_m << 5) + (mi << 4) + gid;
            int r1 = r0 + 8;
            float sa0 = s_sA[smem_read * 128 + r0];
            float sa1 = s_sA[smem_read * 128 + r1];
            if constexpr (!WGRAD_MODE) {
                float sb = s_sB[smem_read * 128 + 0];
                float s0 = sa0 * sb;
                float s1 = sa1 * sb;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int idx = (mi * 8 + ni) * 4;
                    final_acc[idx + 0] = fmaf(w_acc[idx + 0], s0, final_acc[idx + 0]);
                    final_acc[idx + 1] = fmaf(w_acc[idx + 1], s0, final_acc[idx + 1]);
                    final_acc[idx + 2] = fmaf(w_acc[idx + 2], s1, final_acc[idx + 2]);
                    final_acc[idx + 3] = fmaf(w_acc[idx + 3], s1, final_acc[idx + 3]);
                }
            } else {
                const float* sb_ptr = &s_sB[smem_read * 128];
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int c = (warp_n << 6) + (ni << 3) + tid_g;
                    float2 sb2 = *reinterpret_cast<const float2*>(&sb_ptr[c]);
                    int idx = (mi * 8 + ni) * 4;
                    final_acc[idx + 0] = fmaf(w_acc[idx + 0], sa0 * sb2.x, final_acc[idx + 0]);
                    final_acc[idx + 1] = fmaf(w_acc[idx + 1], sa0 * sb2.y, final_acc[idx + 1]);
                    final_acc[idx + 2] = fmaf(w_acc[idx + 2], sa1 * sb2.x, final_acc[idx + 2]);
                    final_acc[idx + 3] = fmaf(w_acc[idx + 3], sa1 * sb2.y, final_acc[idx + 3]);
                }
            }
        }

        smem_read = (smem_read + 1 == GEMM_STAGES) ? 0 : smem_read + 1;
        smem_write = (smem_write + 1 == GEMM_STAGES) ? 0 : smem_write + 1;
    }
#endif
}

// Helper to map (reg_idx_pair) -> (row, col) for both SM90a and SM89!
// For each thread, 16 pairs of (r_even, r_odd) = 32 pairs of (col, col+1) across rows:
//   On SM90a: p in 0..15 -> r0 = warp_id*16 + gid, r1 = r0+8, col = p*8 + tid_g
//   On SM89 : p in 0..15 -> mi = p >> 3, ni = p & 7, r0 = warp_m*32 + mi*16 + gid, r1 = r0+8, col = warp_n*64 + ni*8 + tid_g
__device__ __forceinline__ void acc_pair_coords(int tid, int p, int& r0, int& r1, int& col) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = (lane & 3) << 1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    r0 = (warp_id << 4) + gid;
    r1 = r0 + 8;
    col = (p << 3) + tid_g;
#else
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int mi = p >> 3;
    const int ni = p & 7;
    r0 = (warp_m << 5) + (mi << 4) + gid;
    r1 = r0 + 8;
    col = (warp_n << 6) + (ni << 3) + tid_g;
#endif
}

// ============================================================================
// GEMM 1: FC1 Forward + Fused SiTU-GLU + Dual FP8 Quantize of `a`
//   Each tile processes (ex, tm, tn_pair): 128 rows x 256 cols of `pre` = 128 rows x 128 cols of `a`!
// ============================================================================
__global__ void __launch_bounds__(256, 1)
fc1_fwd_fused_kernel(
    const __nv_fp8_e4m3* __restrict__ x_row_fp8,
    const float* __restrict__ x_row_scale,
    const __nv_fp8_e4m3* __restrict__ w1_fp8,
    const float* __restrict__ w1_scale,
    const MoeMeta* __restrict__ meta,
    __nv_bfloat16* __restrict__ pre_bf16,
    __nv_fp8_e4m3* __restrict__ a_row_fp8,
    float* __restrict__ a_row_scale,
    __nv_fp8_e4m3* __restrict__ a_col_fp8,
    float* __restrict__ a_col_scale,
    int h, int f, int e, int r_pad) {

    extern __shared__ uint8_t smem_raw[];
    // First GEMM_BASE_SMEM_BYTES for GEMM stages+scales; then 32 KB for persistent s_a_tile!
    __nv_bfloat16* s_a_tile = reinterpret_cast<__nv_bfloat16*>(smem_raw + GEMM_BASE_SMEM_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_m_tiles = meta->total_m_tiles;
    const int num_f_tiles = f >> 7; // number of 128-col blocks of `a` (256-col pairs of `pre`)
    const int total_tiles = total_m_tiles * num_f_tiles;
    if (total_tiles == 0) return;

    const int num_k = h >> 7;
    const int two_f = f << 1;
    const int num_w1_nblks = two_f >> 7;

    int cur_ex = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        // Group-M swizzle for L2 reuse across global M-tiles x F-tiles
        constexpr int GROUP_M = 8;
        int num_in_grp = GROUP_M * num_f_tiles;
        int grp_id = tile_id / num_in_grp;
        int first_m = grp_id * GROUP_M;
        int grp_sz_m = min(total_m_tiles - first_m, GROUP_M);
        int in_grp = tile_id - grp_id * num_in_grp;
        int g_mtile = first_m + (in_grp % grp_sz_m);
        int f_blk = in_grp / grp_sz_m; // 0 .. f/128 - 1

        // Find expert
        while (cur_ex + 1 < e && meta->m_tile_prefix[cur_ex + 1] <= g_mtile) cur_ex++;
        while (cur_ex > 0 && meta->m_tile_prefix[cur_ex] > g_mtile) cur_ex--;
        const int ex = cur_ex;
        const int tm = g_mtile - meta->m_tile_prefix[ex];
        const int row_lo = meta->offsets[ex];
        const int row_hi = meta->offsets[ex + 1];
        const int bm = row_lo + (tm << 7);
        const int m_valid = min(128, row_hi - bm);
        const int m_pad_off = meta->m_pad_offsets[ex];
        const int m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;

        const __nv_fp8_e4m3* A_base = x_row_fp8 + (size_t)bm * h;
        const float* sA_base = x_row_scale + bm;

        // Process two adjacent N=128 tiles of `pre`: half=0 (cols 0..127 -> a cols 0..63), half=1 (cols 128..255 -> a cols 64..127)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int n_blk = (f_blk << 1) + half;
            const int bn = n_blk << 7;
            const __nv_fp8_e4m3* B_base = w1_fp8 + ((size_t)ex * two_f + bn) * h;
            const float* sB_base = w1_scale + ((size_t)ex * num_w1_nblks + n_blk) * num_k;

            float final_acc[64];
            run_fp8_gemm_128x128<false>(
                final_acc, smem_raw,
                A_base, (size_t)h,
                B_base, (size_t)h,
                sA_base, (size_t)r_pad,
                sB_base, 1,
                m_valid, num_k, tid);

            // Stage pre [128, 128] BF16 into smem_raw (reusing GEMM stage 0 = 32 KB) AND compute a = situglu(g, u) into s_a_tile!
            __syncthreads();
            __nv_bfloat16* s_pre = reinterpret_cast<__nv_bfloat16*>(smem_raw);

            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int r0, r1, col;
                acc_pair_coords(tid, p, r0, r1, col);
                // col is ALWAYS even -> acc[p*4+0]=gate, acc[p*4+1]=up!
                float g0 = final_acc[p * 4 + 0];
                float u0 = final_acc[p * 4 + 1];
                float g1 = final_acc[p * 4 + 2];
                float u1 = final_acc[p * 4 + 3];

                // Store pre BF16 to s_pre (no bank conflict: 2-BF16 = 4B store)
                *reinterpret_cast<__nv_bfloat162*>(&s_pre[(r0 << 7) + col]) = __float22bfloat162_rn(make_float2(g0, u0));
                *reinterpret_cast<__nv_bfloat162*>(&s_pre[(r1 << 7) + col]) = __float22bfloat162_rn(make_float2(g1, u1));

                // Compute SiTU-GLU in FP32 and store BF16 into swizzled s_a_tile!
                int a_col = (half << 6) + (col >> 1);
                __nv_bfloat16 a0 = (r0 < m_valid) ? __float2bfloat16_rn(situglu_fwd(g0, u0)) : __float2bfloat16(0.0f);
                __nv_bfloat16 a1 = (r1 < m_valid) ? __float2bfloat16_rn(situglu_fwd(g1, u1)) : __float2bfloat16(0.0f);
                s_a_tile[(r0 << 7) + bf16_128_swz(r0, a_col)] = a0;
                s_a_tile[(r1 << 7) + bf16_128_swz(r1, a_col)] = a1;
            }
            __syncthreads();

            // Coalesced uint4 store of pre_bf16 [128, 128]
            const int sr = tid >> 4;         // 0..15
            const int sc = (tid & 15) << 3;  // 0, 8, ..., 120
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int r_loc = sr + (it << 4);
                if (r_loc < m_valid) {
                    *reinterpret_cast<uint4*>(&pre_bf16[(size_t)(bm + r_loc) * two_f + bn + sc]) =
                        *reinterpret_cast<const uint4*>(&s_pre[(r_loc << 7) + sc]);
                }
            }
            __syncthreads();
        }

        // Now s_a_tile holds COMPLETE [128, 128] BF16 of `a` (zeros for r >= m_valid)!
        // Dual FP8 Quantize of `a`:
        const int a_col_base = f_blk << 7;

        // 1. Horizontal (1x128 along F) -> a_row_fp8, a_row_scale
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            int r_loc = (warp_id << 4) + it;
            if (r_loc < m_valid) {
                int c_loc = lane << 2;
                int swz_c = bf16_128_swz(r_loc, c_loc);
                uint2 raw = *reinterpret_cast<const uint2*>(&s_a_tile[(r_loc << 7) + swz_c]);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));

                float vmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                vmax = warp_reduce_max(vmax);
                float clamped = fmaxf(vmax, SCALE_EPS);
                float sc = clamped * INV_FP8_MAX;
                float inv_sc = FP8_MAX * fast_rcp(clamped);

                int g_row = bm + r_loc;
                if (lane == 0) {
                    a_row_scale[(size_t)f_blk * r_pad + g_row] = sc;
                }
                uint32_t q4 = pack_fp8x4(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
                *reinterpret_cast<uint32_t*>(&a_row_fp8[(size_t)g_row * f + a_col_base + c_loc]) = q4;
            }
        }

        // 2. Vertical (1x128 along M) -> a_col_fp8, a_col_scale
        __nv_fp8_e4m3* a_col_ex = a_col_fp8 + (size_t)f * m_pad_off;
        float* a_col_sc_ex = a_col_scale + (size_t)f * (m_pad_off >> 7) + (size_t)tm * f;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            int c_loc = (warp_id << 4) + it;
            int r0 = lane << 2;
            int swz_c = bf16_128_swz(r0, c_loc);
            float v0 = __bfloat162float(s_a_tile[((r0 + 0) << 7) + swz_c]);
            float v1 = __bfloat162float(s_a_tile[((r0 + 1) << 7) + swz_c]);
            float v2 = __bfloat162float(s_a_tile[((r0 + 2) << 7) + swz_c]);
            float v3 = __bfloat162float(s_a_tile[((r0 + 3) << 7) + swz_c]);

            float vmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            vmax = warp_reduce_max(vmax);
            float clamped = fmaxf(vmax, SCALE_EPS);
            float sc = clamped * INV_FP8_MAX;
            float inv_sc = FP8_MAX * fast_rcp(clamped);

            if (lane == 0) {
                a_col_sc_ex[a_col_base + c_loc] = sc;
            }
            uint32_t q4 = pack_fp8x4(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
            *reinterpret_cast<uint32_t*>(&a_col_ex[(size_t)(a_col_base + c_loc) * m_pad_e + (tm << 7) + r0]) = q4;
        }
        __syncthreads();
    }
}

// ============================================================================
// GEMM 2: FC2 Forward + Fused `y = probs * z` + Fused `dprobs = sum_h(dy * z)`
// ============================================================================
__global__ void __launch_bounds__(256, 1)
fc2_fwd_fused_kernel(
    const __nv_fp8_e4m3* __restrict__ a_row_fp8,
    const float* __restrict__ a_row_scale,
    const __nv_fp8_e4m3* __restrict__ w2_fp8,
    const float* __restrict__ w2_scale,
    const float* __restrict__ probs,
    const __nv_bfloat16* __restrict__ dy,
    const MoeMeta* __restrict__ meta,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ dprobs,
    int h, int f, int e, int r_pad) {

    extern __shared__ uint8_t smem_raw[];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_m_tiles = meta->total_m_tiles;
    const int num_n_tiles = h >> 7;
    const int total_tiles = total_m_tiles * num_n_tiles;
    if (total_tiles == 0) return;

    const int num_k = f >> 7;
    int cur_ex = 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        constexpr int GROUP_M = 8;
        int num_in_grp = GROUP_M * num_n_tiles;
        int grp_id = tile_id / num_in_grp;
        int first_m = grp_id * GROUP_M;
        int grp_sz_m = min(total_m_tiles - first_m, GROUP_M);
        int in_grp = tile_id - grp_id * num_in_grp;
        int g_mtile = first_m + (in_grp % grp_sz_m);
        int n_blk = in_grp / grp_sz_m;

        while (cur_ex + 1 < e && meta->m_tile_prefix[cur_ex + 1] <= g_mtile) cur_ex++;
        while (cur_ex > 0 && meta->m_tile_prefix[cur_ex] > g_mtile) cur_ex--;
        const int ex = cur_ex;
        const int tm = g_mtile - meta->m_tile_prefix[ex];
        const int row_lo = meta->offsets[ex];
        const int row_hi = meta->offsets[ex + 1];
        const int bm = row_lo + (tm << 7);
        const int m_valid = min(128, row_hi - bm);
        const int bn = n_blk << 7;

        const __nv_fp8_e4m3* A_base = a_row_fp8 + (size_t)bm * f;
        const float* sA_base = a_row_scale + bm;
        const __nv_fp8_e4m3* B_base = w2_fp8 + ((size_t)ex * h + bn) * f;
        const float* sB_base = w2_scale + ((size_t)ex * num_n_tiles + n_blk) * num_k;

        float final_acc[64];
        run_fp8_gemm_128x128<false>(
            final_acc, smem_raw,
            A_base, (size_t)f,
            B_base, (size_t)f,
            sA_base, (size_t)r_pad,
            sB_base, 1,
            m_valid, num_k, tid);

        // Stage z [128, 128] FP32 in smem_raw (64 KB, fits in both SM89 64KB and SM90a 128KB!)
        __syncthreads();
        float* s_z = reinterpret_cast<float*>(smem_raw);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int r0, r1, col;
            acc_pair_coords(tid, p, r0, r1, col);
            *reinterpret_cast<float2*>(&s_z[(r0 << 7) + col]) = make_float2(final_acc[p * 4 + 0], final_acc[p * 4 + 1]);
            *reinterpret_cast<float2*>(&s_z[(r1 << 7) + col]) = make_float2(final_acc[p * 4 + 2], final_acc[p * 4 + 3]);
        }
        __syncthreads();

        // 8 warps x 16 rows each; 32 lanes x 4 cols each -> coalesced dy read, y write, warp-sum dprobs!
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            int r_loc = (warp_id << 4) + it;
            if (r_loc < m_valid) {
                int g_row = bm + r_loc;
                int c_loc = lane << 2;
                float p_val = probs[g_row];
                float4 zv = *reinterpret_cast<const float4*>(&s_z[(r_loc << 7) + c_loc]);

                uint2 dy_raw = *reinterpret_cast<const uint2*>(&dy[(size_t)g_row * h + bn + c_loc]);
                float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dy_raw.x));
                float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dy_raw.y));

                __nv_bfloat162 y0 = __float22bfloat162_rn(make_float2(zv.x * p_val, zv.y * p_val));
                __nv_bfloat162 y1 = __float22bfloat162_rn(make_float2(zv.z * p_val, zv.w * p_val));
                uint2 y_out;
                y_out.x = *reinterpret_cast<const uint32_t*>(&y0);
                y_out.y = *reinterpret_cast<const uint32_t*>(&y1);
                *reinterpret_cast<uint2*>(&y[(size_t)g_row * h + bn + c_loc]) = y_out;

                float dot = fmaf(d0.x, zv.x, fmaf(d0.y, zv.y, fmaf(d1.x, zv.z, d1.y * zv.w)));
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    atomicAdd(&dprobs[g_row], dot);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// GEMM 3: FC2 dgrad (`da = dz @ w2`) + Fused `dsitu` + Dual FP8 Quantize of `dpre`
// ============================================================================
__global__ void __launch_bounds__(256, 1)
fc2_dgrad_dsitu_fused_kernel(
    const __nv_fp8_e4m3* __restrict__ dz_row_fp8,
    const float* __restrict__ dz_row_scale,
    const __nv_fp8_e4m3* __restrict__ w2_t_fp8,
    const float* __restrict__ w2_scale,
    const __nv_bfloat16* __restrict__ pre_bf16,
    const MoeMeta* __restrict__ meta,
    __nv_fp8_e4m3* __restrict__ dpre_row_fp8,
    float* __restrict__ dpre_row_scale,
    __nv_fp8_e4m3* __restrict__ dpre_col_fp8,
    float* __restrict__ dpre_col_scale,
    int h, int f, int e, int r_pad) {

    extern __shared__ uint8_t smem_raw[];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_m_tiles = meta->total_m_tiles;
    const int num_n_tiles = f >> 7;
    const int total_tiles = total_m_tiles * num_n_tiles;
    if (total_tiles == 0) return;

    const int num_k = h >> 7;
    const int two_f = f << 1;
    int cur_ex = 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        constexpr int GROUP_M = 8;
        int num_in_grp = GROUP_M * num_n_tiles;
        int grp_id = tile_id / num_in_grp;
        int first_m = grp_id * GROUP_M;
        int grp_sz_m = min(total_m_tiles - first_m, GROUP_M);
        int in_grp = tile_id - grp_id * num_in_grp;
        int g_mtile = first_m + (in_grp % grp_sz_m);
        int f_blk = in_grp / grp_sz_m; // 0 .. f/128 - 1

        while (cur_ex + 1 < e && meta->m_tile_prefix[cur_ex + 1] <= g_mtile) cur_ex++;
        while (cur_ex > 0 && meta->m_tile_prefix[cur_ex] > g_mtile) cur_ex--;
        const int ex = cur_ex;
        const int tm = g_mtile - meta->m_tile_prefix[ex];
        const int row_lo = meta->offsets[ex];
        const int row_hi = meta->offsets[ex + 1];
        const int bm = row_lo + (tm << 7);
        const int m_valid = min(128, row_hi - bm);
        const int m_pad_off = meta->m_pad_offsets[ex];
        const int m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;
        const int bn = f_blk << 7;

        const __nv_fp8_e4m3* A_base = dz_row_fp8 + (size_t)bm * h;
        const float* sA_base = dz_row_scale + bm;
        const __nv_fp8_e4m3* B_base = w2_t_fp8 + ((size_t)ex * f + bn) * h;
        // w2_scale is [E, H/128, F/128]; k_blk indexes H/128 (stride = F/128 = num_n_tiles)
        const float* sB_base = w2_scale + (size_t)ex * num_k * num_n_tiles + f_blk;

        float final_acc[64];
        run_fp8_gemm_128x128<false>(
            final_acc, smem_raw,
            A_base, (size_t)h,
            B_base, (size_t)h,
            sA_base, (size_t)r_pad,
            sB_base, (size_t)num_n_tiles,
            m_valid, num_k, tid);

        // Process dpre in two halves of 64 `da` cols (= 128 `dpre` cols each)
        // Reuses smem_raw: [0..32KB) = s_da_half [128, 64] FP32, [32KB..64KB) = s_dpre_half [128, 128] BF16!
        float* s_da_half = reinterpret_cast<float*>(smem_raw);
        __nv_bfloat16* s_dpre_half = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);

        __nv_fp8_e4m3* dpre_col_ex = dpre_col_fp8 + (size_t)two_f * m_pad_off;
        float* dpre_col_sc_ex = dpre_col_scale + (size_t)two_f * (m_pad_off >> 7) + (size_t)tm * two_f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            const int da_col_lo = half << 6;
            const int da_col_hi = da_col_lo + 64;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int r0, r1, col;
                acc_pair_coords(tid, p, r0, r1, col);
                if (col >= da_col_lo && col < da_col_hi) {
                    int lc = col - da_col_lo;
                    *reinterpret_cast<float2*>(&s_da_half[(r0 << 6) + lc]) = make_float2(final_acc[p * 4 + 0], final_acc[p * 4 + 1]);
                    *reinterpret_cast<float2*>(&s_da_half[(r1 << 6) + lc]) = make_float2(final_acc[p * 4 + 2], final_acc[p * 4 + 3]);
                }
            }
            __syncthreads();

            const int dpre_kblk = (f_blk << 1) + half;
            const int dpre_col_base = dpre_kblk << 7;

            // Step 1: dsitu + row-wise FP8 quantize + write s_dpre_half
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int r_loc = (warp_id << 4) + it;
                int c_loc = lane << 2; // 4 dpre cols = 2 (gate, up) pairs
                int swz_c = bf16_128_swz(r_loc, c_loc);

                if (r_loc < m_valid) {
                    int g_row = bm + r_loc;
                    float2 da2 = *reinterpret_cast<const float2*>(&s_da_half[(r_loc << 6) + (lane << 1)]);
                    uint2 pre_raw = *reinterpret_cast<const uint2*>(&pre_bf16[(size_t)g_row * two_f + dpre_col_base + c_loc]);
                    float2 gu0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_raw.x));
                    float2 gu1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pre_raw.y));

                    float dg0, du0, dg1, du1;
                    situglu_bwd(gu0.x, gu0.y, da2.x, dg0, du0);
                    situglu_bwd(gu1.x, gu1.y, da2.y, dg1, du1);

                    // Store BF16 dpre to SMEM for vertical quant
                    __nv_bfloat162 dp0 = __float22bfloat162_rn(make_float2(dg0, du0));
                    __nv_bfloat162 dp1 = __float22bfloat162_rn(make_float2(dg1, du1));
                    uint2 dp_raw;
                    dp_raw.x = *reinterpret_cast<const uint32_t*>(&dp0);
                    dp_raw.y = *reinterpret_cast<const uint32_t*>(&dp1);
                    *reinterpret_cast<uint2*>(&s_dpre_half[(r_loc << 7) + swz_c]) = dp_raw;

                    // Quantize row 1x128
                    float vmax = fmaxf(fmaxf(fabsf(dg0), fabsf(du0)), fmaxf(fabsf(dg1), fabsf(du1)));
                    vmax = warp_reduce_max(vmax);
                    float clamped = fmaxf(vmax, SCALE_EPS);
                    float sc = clamped * INV_FP8_MAX;
                    float inv_sc = FP8_MAX * fast_rcp(clamped);

                    if (lane == 0) {
                        dpre_row_scale[(size_t)dpre_kblk * r_pad + g_row] = sc;
                    }
                    uint32_t q4 = pack_fp8x4(dg0 * inv_sc, du0 * inv_sc, dg1 * inv_sc, du1 * inv_sc);
                    *reinterpret_cast<uint32_t*>(&dpre_row_fp8[(size_t)g_row * two_f + dpre_col_base + c_loc]) = q4;
                } else {
                    *reinterpret_cast<uint2*>(&s_dpre_half[(r_loc << 7) + swz_c]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

            // Step 2: Vertical quantize along M -> dpre_col_fp8, dpre_col_scale
            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int c_loc = (warp_id << 4) + it;
                int r0 = lane << 2;
                int swz_c = bf16_128_swz(r0, c_loc);
                float v0 = __bfloat162float(s_dpre_half[((r0 + 0) << 7) + swz_c]);
                float v1 = __bfloat162float(s_dpre_half[((r0 + 1) << 7) + swz_c]);
                float v2 = __bfloat162float(s_dpre_half[((r0 + 2) << 7) + swz_c]);
                float v3 = __bfloat162float(s_dpre_half[((r0 + 3) << 7) + swz_c]);

                float vmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                vmax = warp_reduce_max(vmax);
                float clamped = fmaxf(vmax, SCALE_EPS);
                float sc = clamped * INV_FP8_MAX;
                float inv_sc = FP8_MAX * fast_rcp(clamped);

                if (lane == 0) {
                    dpre_col_sc_ex[dpre_col_base + c_loc] = sc;
                }
                uint32_t q4 = pack_fp8x4(v0 * inv_sc, v1 * inv_sc, v2 * inv_sc, v3 * inv_sc);
                *reinterpret_cast<uint32_t*>(&dpre_col_ex[(size_t)(dpre_col_base + c_loc) * m_pad_e + (tm << 7) + r0]) = q4;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// GEMM 4: FC1 dgrad (`dx = dpre @ w1`)
// ============================================================================
__global__ void __launch_bounds__(256, 1)
fc1_dgrad_kernel(
    const __nv_fp8_e4m3* __restrict__ dpre_row_fp8,
    const float* __restrict__ dpre_row_scale,
    const __nv_fp8_e4m3* __restrict__ w1_t_fp8,
    const float* __restrict__ w1_scale,
    const MoeMeta* __restrict__ meta,
    __nv_bfloat16* __restrict__ dx,
    int h, int f, int e, int r_pad) {

    extern __shared__ uint8_t smem_raw[];
    const int tid = threadIdx.x;

    const int total_m_tiles = meta->total_m_tiles;
    const int num_n_tiles = h >> 7;
    const int total_tiles = total_m_tiles * num_n_tiles;
    if (total_tiles == 0) return;

    const int two_f = f << 1;
    const int num_k = two_f >> 7;
    int cur_ex = 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        constexpr int GROUP_M = 8;
        int num_in_grp = GROUP_M * num_n_tiles;
        int grp_id = tile_id / num_in_grp;
        int first_m = grp_id * GROUP_M;
        int grp_sz_m = min(total_m_tiles - first_m, GROUP_M);
        int in_grp = tile_id - grp_id * num_in_grp;
        int g_mtile = first_m + (in_grp % grp_sz_m);
        int n_blk = in_grp / grp_sz_m;

        while (cur_ex + 1 < e && meta->m_tile_prefix[cur_ex + 1] <= g_mtile) cur_ex++;
        while (cur_ex > 0 && meta->m_tile_prefix[cur_ex] > g_mtile) cur_ex--;
        const int ex = cur_ex;
        const int tm = g_mtile - meta->m_tile_prefix[ex];
        const int row_lo = meta->offsets[ex];
        const int row_hi = meta->offsets[ex + 1];
        const int bm = row_lo + (tm << 7);
        const int m_valid = min(128, row_hi - bm);
        const int bn = n_blk << 7;

        const __nv_fp8_e4m3* A_base = dpre_row_fp8 + (size_t)bm * two_f;
        const float* sA_base = dpre_row_scale + bm;
        const __nv_fp8_e4m3* B_base = w1_t_fp8 + ((size_t)ex * h + bn) * two_f;
        // w1_scale is [E, 2F/128, H/128]; k_blk indexes 2F/128 (stride = H/128 = num_n_tiles)
        const float* sB_base = w1_scale + (size_t)ex * num_k * num_n_tiles + n_blk;

        float final_acc[64];
        run_fp8_gemm_128x128<false>(
            final_acc, smem_raw,
            A_base, (size_t)two_f,
            B_base, (size_t)two_f,
            sA_base, (size_t)r_pad,
            sB_base, (size_t)num_n_tiles,
            m_valid, num_k, tid);

        __syncthreads();
        __nv_bfloat16* s_dx = reinterpret_cast<__nv_bfloat16*>(smem_raw);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int r0, r1, col;
            acc_pair_coords(tid, p, r0, r1, col);
            *reinterpret_cast<__nv_bfloat162*>(&s_dx[(r0 << 7) + col]) = __float22bfloat162_rn(make_float2(final_acc[p * 4 + 0], final_acc[p * 4 + 1]));
            *reinterpret_cast<__nv_bfloat162*>(&s_dx[(r1 << 7) + col]) = __float22bfloat162_rn(make_float2(final_acc[p * 4 + 2], final_acc[p * 4 + 3]));
        }
        __syncthreads();

        const int sr = tid >> 4;
        const int sc = (tid & 15) << 3;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int r_loc = sr + (it << 4);
            if (r_loc < m_valid) {
                *reinterpret_cast<uint4*>(&dx[(size_t)(bm + r_loc) * h + bn + sc]) =
                    *reinterpret_cast<const uint4*>(&s_dx[(r_loc << 7) + sc]);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// GEMM 5 & 6: Wgrad (`dw = dw_prev + A_col @ B_col.T`) with LPT + Dynamic Work Queue
//   dw2: M_out = H,  N_out = F, A_col = dz_col,   B_col = a_col
//   dw1: M_out = 2F, N_out = H, A_col = dpre_col, B_col = x_col
// ============================================================================
__global__ void __launch_bounds__(256, 1)
wgrad_fused_kernel(
    const __nv_fp8_e4m3* __restrict__ a_col_fp8,
    const float* __restrict__ a_col_scale,
    const __nv_fp8_e4m3* __restrict__ b_col_fp8,
    const float* __restrict__ b_col_scale,
    const float* __restrict__ dw_prev,
    float* __restrict__ dw_out,
    MoeMeta* __restrict__ meta,
    int counter_idx,
    int m_out, int n_out, int e) {

    extern __shared__ uint8_t smem_raw[];
    const int tid = threadIdx.x;

    const int num_m_tiles = m_out >> 7;
    const int num_n_tiles = n_out >> 7;
    const int tiles_per_exp = num_m_tiles * num_n_tiles;
    const int total_tiles = e * tiles_per_exp;
    if (total_tiles == 0) return;

    int* s_tile_id = reinterpret_cast<int*>(smem_raw + GEMM_BASE_SMEM_BYTES);

    while (true) {
        if (tid == 0) {
            *s_tile_id = atomicAdd(&meta->work_counters[counter_idx], 1);
        }
        __syncthreads();
        int tile_id = *s_tile_id;
        if (tile_id >= total_tiles) break;

        int exp_rank = tile_id / tiles_per_exp;
        int local_tile = tile_id - exp_rank * tiles_per_exp;
        int ex = meta->lpt_order[exp_rank];

        constexpr int GROUP_M = 8;
        int num_in_grp = GROUP_M * num_n_tiles;
        int grp_id = local_tile / num_in_grp;
        int first_m = grp_id * GROUP_M;
        int grp_sz_m = min(num_m_tiles - first_m, GROUP_M);
        int in_grp = local_tile - grp_id * num_in_grp;
        int m_blk = first_m + (in_grp % grp_sz_m);
        int n_blk = in_grp / grp_sz_m;

        const int bm = m_blk << 7;
        const int bn = n_blk << 7;
        const int m_pad_off = meta->m_pad_offsets[ex];
        const int m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;
        const int num_k = m_pad_e >> 7;

        const __nv_fp8_e4m3* A_base = a_col_fp8 + (size_t)m_out * m_pad_off + (size_t)bm * m_pad_e;
        const float* sA_base = a_col_scale + (size_t)m_out * (m_pad_off >> 7) + bm;
        const __nv_fp8_e4m3* B_base = b_col_fp8 + (size_t)n_out * m_pad_off + (size_t)bn * m_pad_e;
        const float* sB_base = b_col_scale + (size_t)n_out * (m_pad_off >> 7) + bn;

        float final_acc[64];
        run_fp8_gemm_128x128<true>(
            final_acc, smem_raw,
            A_base, (size_t)m_pad_e,
            B_base, (size_t)m_pad_e,
            sA_base, (size_t)m_out,
            sB_base, (size_t)n_out,
            128, num_k, tid);

        // Epilogue: dw_out = dw_prev + final_acc (coalesced float4!)
        __syncthreads();
        float* s_out = reinterpret_cast<float*>(smem_raw);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int r0, r1, col;
            acc_pair_coords(tid, p, r0, r1, col);
            *reinterpret_cast<float2*>(&s_out[(r0 << 7) + col]) = make_float2(final_acc[p * 4 + 0], final_acc[p * 4 + 1]);
            *reinterpret_cast<float2*>(&s_out[(r1 << 7) + col]) = make_float2(final_acc[p * 4 + 2], final_acc[p * 4 + 3]);
        }
        __syncthreads();

        const size_t dw_ex_off = (size_t)ex * m_out * n_out;
        const float* prev_ex = dw_prev + dw_ex_off;
        float* out_ex = dw_out + dw_ex_off;

        // 256 threads = 8 rows x 32 float4 cols (32 * 4 = 128 cols!) -> 16 iters
        const int sr = tid >> 5;
        const int sc = (tid & 31) << 2;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            int r_loc = sr + (it << 3);
            size_t g_off = (size_t)(bm + r_loc) * n_out + bn + sc;
            float4 pv = *reinterpret_cast<const float4*>(&prev_ex[g_off]);
            float4 gv = *reinterpret_cast<const float4*>(&s_out[(r_loc << 7) + sc]);
            pv.x += gv.x; pv.y += gv.y; pv.z += gv.z; pv.w += gv.w;
            *reinterpret_cast<float4*>(&out_ex[g_off]) = pv;
        }
        __syncthreads();
    }
}

// ============================================================================
// General Fallback Kernels (only if h % 128 != 0 || f % 128 != 0)
// ============================================================================
__global__ void fallback_fwd_bwd_kernel(
    const __nv_bfloat16* x, const float* probs, const int* tokens_per_expert,
    const __nv_bfloat16* w1, const __nv_bfloat16* w2, const __nv_bfloat16* dy,
    __nv_bfloat16* y, __nv_bfloat16* dx, float* dprobs,
    float* dw1, float* dw2, int r, int h, int f, int e) {
    // Simple 1-thread-per-row FP32 reference fallback for tiny non-128 shapes
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= r) return;

    int off = 0, ex = -1;
    for (int i = 0; i < e; ++i) {
        int c = tokens_per_expert[i];
        if (row >= off && row < off + c) { ex = i; break; }
        off += c;
    }
    if (ex < 0) {
        dprobs[row] = 0.0f;
        for (int j = 0; j < h; ++j) {
            y[(size_t)row * h + j] = __float2bfloat16(0.0f);
            dx[(size_t)row * h + j] = __float2bfloat16(0.0f);
        }
        return;
    }

    float p = probs[row];
    const __nv_bfloat16* xr = x + (size_t)row * h;
    const __nv_bfloat16* dyr = dy + (size_t)row * h;
    const __nv_bfloat16* w1e = w1 + (size_t)ex * (2 * f) * h;
    const __nv_bfloat16* w2e = w2 + (size_t)ex * h * f;
    float* dw1e = dw1 + (size_t)ex * (2 * f) * h;
    float* dw2e = dw2 + (size_t)ex * h * f;

    // Small temporary arrays via dynamic global/local? Fallback only for tiny shapes (f<=512, h<=512)
    float a_buf[512];
    float g_buf[512];
    float u_buf[512];
    for (int j = 0; j < f; ++j) {
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < h; ++k) {
            float xv = __bfloat162float(xr[k]);
            g = fmaf(xv, __bfloat162float(w1e[(size_t)(2 * j) * h + k]), g);
            u = fmaf(xv, __bfloat162float(w1e[(size_t)(2 * j + 1) * h + k]), u);
        }
        g_buf[j] = g;
        u_buf[j] = u;
        a_buf[j] = situglu_fwd(g, u);
    }

    float dp_sum = 0.0f;
    float dz_buf[512];
    for (int i = 0; i < h; ++i) {
        float z = 0.0f;
        for (int j = 0; j < f; ++j) {
            z = fmaf(a_buf[j], __bfloat162float(w2e[(size_t)i * f + j]), z);
        }
        y[(size_t)row * h + i] = __float2bfloat16_rn(z * p);
        float dyv = __bfloat162float(dyr[i]);
        dp_sum = fmaf(dyv, z, dp_sum);
        float dz = dyv * p;
        dz_buf[i] = dz;
        for (int j = 0; j < f; ++j) {
            atomicAdd(&dw2e[(size_t)i * f + j], dz * a_buf[j]);
        }
    }
    dprobs[row] = dp_sum;

    float dx_buf[512];
    for (int i = 0; i < h; ++i) dx_buf[i] = 0.0f;
    for (int j = 0; j < f; ++j) {
        float da = 0.0f;
        for (int i = 0; i < h; ++i) {
            da = fmaf(dz_buf[i], __bfloat162float(w2e[(size_t)i * f + j]), da);
        }
        float dg, du;
        situglu_bwd(g_buf[j], u_buf[j], da, dg, du);
        for (int k = 0; k < h; ++k) {
            dx_buf[k] = fmaf(dg, __bfloat162float(w1e[(size_t)(2 * j) * h + k]), dx_buf[k]);
            dx_buf[k] = fmaf(du, __bfloat162float(w1e[(size_t)(2 * j + 1) * h + k]), dx_buf[k]);
            float xv = __bfloat162float(xr[k]);
            atomicAdd(&dw1e[(size_t)(2 * j) * h + k], dg * xv);
            atomicAdd(&dw1e[(size_t)(2 * j + 1) * h + k], du * xv);
        }
    }
    for (int i = 0; i < h; ++i) {
        dx[(size_t)row * h + i] = __float2bfloat16_rn(dx_buf[i]);
    }
}

// ============================================================================
// Persistent Workspace & Device Attributes Manager
// ============================================================================
static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;
static int g_num_sms = 0;
static int g_smem_gemm = 0;
static int g_smem_fc1 = 0;
static bool g_attrs_inited = false;

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

static void ensure_workspace(size_t needed) {
    if (needed > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        cudaMalloc(&g_ws, needed);
        g_ws_bytes = needed;
    }
}

static void init_device_attrs() {
    if (g_attrs_inited) return;
    int cc_major = 0;
    cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    int stages = (cc_major == 9) ? 4 : 2;
    int base_bytes = stages * 32768 + stages * 1024;
    g_smem_gemm = base_bytes + 256;
    g_smem_fc1 = base_bytes + 32768;
    cudaFuncSetAttribute(fc1_fwd_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_fc1);
    cudaFuncSetAttribute(fc2_fwd_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_gemm);
    cudaFuncSetAttribute(fc2_dgrad_dsitu_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_gemm);
    cudaFuncSetAttribute(fc1_dgrad_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_gemm);
    cudaFuncSetAttribute(wgrad_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_gemm);
    g_attrs_inited = true;
}

} // namespace

extern "C" void solution(
    const __nv_bfloat16* x,
    const int* indice,
    const float* probs,
    const int* tokens_per_expert,
    const __nv_bfloat16* w1,
    const __nv_bfloat16* w2,
    const __nv_bfloat16* dy,
    const float* dw1_prev,
    const float* dw2_prev,
    __nv_bfloat16* y,
    __nv_bfloat16* dx,
    float* dprobs,
    float* dw1,
    float* dw2,
    int r, int h, int f, int e, int k) {

    (void)indice;
    (void)k;

    // Handle R == 0 cleanly
    if (r == 0) {
        if (e > 0 && h > 0 && f > 0) {
            cudaMemcpyAsync(dw1, dw1_prev, (size_t)e * (2 * f) * h * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(dw2, dw2_prev, (size_t)e * h * f * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        return;
    }

    // Defensive fallback for non-128 H/F or very large E
    if ((h & 127) != 0 || (f & 127) != 0 || e > MAX_EXPERTS) {
        cudaMemcpyAsync(dw1, dw1_prev, (size_t)e * (2 * f) * h * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(dw2, dw2_prev, (size_t)e * h * f * sizeof(float), cudaMemcpyDeviceToDevice);
        int blocks = (r + 127) / 128;
        fallback_fwd_bwd_kernel<<<blocks, 128>>>(
            x, probs, tokens_per_expert, w1, w2, dy, y, dx, dprobs, dw1, dw2, r, h, f, e);
        return;
    }

    init_device_attrs();

    const int two_f = f << 1;
    const size_t r_pad = ((size_t)r + 127) & ~size_t(127);
    const size_t max_m_tiles = (size_t)((r + 127) >> 7) + (size_t)e;
    const size_t max_m_pad = max_m_tiles << 7;

    // Partition workspace (all 256-byte aligned)
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> size_t {
        size_t p = off;
        off += align256(bytes);
        return p;
    };

    size_t off_meta          = alloc(sizeof(MoeMeta));
    size_t off_pre           = alloc((size_t)r * two_f * sizeof(__nv_bfloat16));
    size_t off_x_row_fp8     = alloc((size_t)r * h);
    size_t off_x_row_scale   = alloc((size_t)(h >> 7) * r_pad * sizeof(float));
    size_t off_x_col_fp8     = alloc((size_t)h * max_m_pad);
    size_t off_x_col_scale   = alloc((size_t)h * max_m_tiles * sizeof(float));
    size_t off_dz_row_fp8    = alloc((size_t)r * h);
    size_t off_dz_row_scale  = alloc((size_t)(h >> 7) * r_pad * sizeof(float));
    size_t off_dz_col_fp8    = alloc((size_t)h * max_m_pad);
    size_t off_dz_col_scale  = alloc((size_t)h * max_m_tiles * sizeof(float));
    size_t off_a_row_fp8     = alloc((size_t)r * f);
    size_t off_a_row_scale   = alloc((size_t)(f >> 7) * r_pad * sizeof(float));
    size_t off_a_col_fp8     = alloc((size_t)f * max_m_pad);
    size_t off_a_col_scale   = alloc((size_t)f * max_m_tiles * sizeof(float));
    size_t off_dpre_row_fp8  = alloc((size_t)r * two_f);
    size_t off_dpre_row_sc   = alloc((size_t)(two_f >> 7) * r_pad * sizeof(float));
    size_t off_dpre_col_fp8  = alloc((size_t)two_f * max_m_pad);
    size_t off_dpre_col_sc   = alloc((size_t)two_f * max_m_tiles * sizeof(float));
    size_t off_w1_fp8        = alloc((size_t)e * two_f * h);
    size_t off_w1_t_fp8      = alloc((size_t)e * h * two_f);
    size_t off_w1_scale      = alloc((size_t)e * (two_f >> 7) * (h >> 7) * sizeof(float));
    size_t off_w2_fp8        = alloc((size_t)e * h * f);
    size_t off_w2_t_fp8      = alloc((size_t)e * f * h);
    size_t off_w2_scale      = alloc((size_t)e * (h >> 7) * (f >> 7) * sizeof(float));

    ensure_workspace(off);
    uint8_t* ws = static_cast<uint8_t*>(g_ws);

    MoeMeta* meta             = reinterpret_cast<MoeMeta*>(ws + off_meta);
    __nv_bfloat16* pre_bf16   = reinterpret_cast<__nv_bfloat16*>(ws + off_pre);
    __nv_fp8_e4m3* x_row_fp8  = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_x_row_fp8);
    float* x_row_scale        = reinterpret_cast<float*>(ws + off_x_row_scale);
    __nv_fp8_e4m3* x_col_fp8  = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_x_col_fp8);
    float* x_col_scale        = reinterpret_cast<float*>(ws + off_x_col_scale);
    __nv_fp8_e4m3* dz_row_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_dz_row_fp8);
    float* dz_row_scale       = reinterpret_cast<float*>(ws + off_dz_row_scale);
    __nv_fp8_e4m3* dz_col_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_dz_col_fp8);
    float* dz_col_scale       = reinterpret_cast<float*>(ws + off_dz_col_scale);
    __nv_fp8_e4m3* a_row_fp8  = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_a_row_fp8);
    float* a_row_scale        = reinterpret_cast<float*>(ws + off_a_row_scale);
    __nv_fp8_e4m3* a_col_fp8  = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_a_col_fp8);
    float* a_col_scale        = reinterpret_cast<float*>(ws + off_a_col_scale);
    __nv_fp8_e4m3* dpre_r_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_dpre_row_fp8);
    float* dpre_r_scale       = reinterpret_cast<float*>(ws + off_dpre_row_sc);
    __nv_fp8_e4m3* dpre_c_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_dpre_col_fp8);
    float* dpre_c_scale       = reinterpret_cast<float*>(ws + off_dpre_col_sc);
    __nv_fp8_e4m3* w1_fp8     = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_w1_fp8);
    __nv_fp8_e4m3* w1_t_fp8   = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_w1_t_fp8);
    float* w1_scale           = reinterpret_cast<float*>(ws + off_w1_scale);
    __nv_fp8_e4m3* w2_fp8     = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_w2_fp8);
    __nv_fp8_e4m3* w2_t_fp8   = reinterpret_cast<__nv_fp8_e4m3*>(ws + off_w2_t_fp8);
    float* w2_scale           = reinterpret_cast<float*>(ws + off_w2_scale);

    // Step 0: Metadata + zero dprobs & tail rows
    build_metadata_kernel<<<1, 1>>>(tokens_per_expert, meta, e);
    zero_dprobs_and_tail_kernel<<<(r + 255) / 256, 256>>>(meta, y, dx, dprobs, r, h);

    // Step 1: Dual quantize inputs & weights
    {
        dim3 grid_act(h >> 7, (unsigned int)max_m_tiles);
        quant_act_dual_kernel<false><<<grid_act, 256>>>(
            x, nullptr, meta, x_row_fp8, x_row_scale, x_col_fp8, x_col_scale, h, e, (int)r_pad);
        quant_act_dual_kernel<true><<<grid_act, 256>>>(
            dy, probs, meta, dz_row_fp8, dz_row_scale, dz_col_fp8, dz_col_scale, h, e, (int)r_pad);
    }
    {
        dim3 grid_w1(h >> 7, two_f >> 7, e);
        quant_weight_dual_kernel<<<grid_w1, 256>>>(w1, w1_fp8, w1_t_fp8, w1_scale, two_f, h);
        dim3 grid_w2(f >> 7, h >> 7, e);
        quant_weight_dual_kernel<<<grid_w2, 256>>>(w2, w2_fp8, w2_t_fp8, w2_scale, h, f);
    }

    const int smem_fc1 = g_smem_fc1;
    const int smem_gemm = g_smem_gemm;
    const int persist_grid = g_num_sms;

    // Step 2: GEMM 1 - FC1 Forward + SiTU-GLU + Dual quant `a`
    fc1_fwd_fused_kernel<<<persist_grid, 256, smem_fc1>>>(
        x_row_fp8, x_row_scale, w1_fp8, w1_scale, meta,
        pre_bf16, a_row_fp8, a_row_scale, a_col_fp8, a_col_scale,
        h, f, e, (int)r_pad);

    // Step 3: GEMM 2 - FC2 Forward + y + dprobs
    fc2_fwd_fused_kernel<<<persist_grid, 256, smem_gemm>>>(
        a_row_fp8, a_row_scale, w2_fp8, w2_scale, probs, dy, meta,
        y, dprobs, h, f, e, (int)r_pad);

    // Step 4: GEMM 3 - FC2 dgrad + dsitu + Dual quant `dpre`
    fc2_dgrad_dsitu_fused_kernel<<<persist_grid, 256, smem_gemm>>>(
        dz_row_fp8, dz_row_scale, w2_t_fp8, w2_scale, pre_bf16, meta,
        dpre_r_fp8, dpre_r_scale, dpre_c_fp8, dpre_c_scale,
        h, f, e, (int)r_pad);

    // Step 5: GEMM 4 - FC1 dgrad -> dx
    fc1_dgrad_kernel<<<persist_grid, 256, smem_gemm>>>(
        dpre_r_fp8, dpre_r_scale, w1_t_fp8, w1_scale, meta,
        dx, h, f, e, (int)r_pad);

    // Step 6: GEMM 5 - FC2 wgrad (dw2 = dw2_prev + dz.T @ a)
    wgrad_fused_kernel<<<persist_grid, 256, smem_gemm>>>(
        dz_col_fp8, dz_col_scale, a_col_fp8, a_col_scale,
        dw2_prev, dw2, meta, 0, h, f, e);

    // Step 7: GEMM 6 - FC1 wgrad (dw1 = dw1_prev + dpre.T @ x)
    wgrad_fused_kernel<<<persist_grid, 256, smem_gemm>>>(
        dpre_c_fp8, dpre_c_scale, x_col_fp8, x_col_scale,
        dw1_prev, dw1, meta, 1, two_f, h, e);
}
