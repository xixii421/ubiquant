#include <cuda.h>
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
// PTX Async Copy, Barrier & Tensor Core Helpers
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

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_4_pred(void* smem_ptr, const void* gmem_ptr, int src_size) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

template <int N>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

__device__ __forceinline__ void consumer_sync() {
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
}

__device__ __forceinline__ void producer_sync() {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, int count) {
    uint32_t addr = cvta_smem(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(uint64_t* bar) {
    uint32_t addr = cvta_smem(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    uint32_t addr = cvta_smem(bar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    uint32_t addr = cvta_smem(bar);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, int phase) {
    uint32_t addr = cvta_smem(bar);
    asm volatile(
        "{\n"
        "  .reg .pred P1;\n"
        "  LAB_WAIT_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "  @!P1 bra.uni LAB_WAIT_%=;\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* mbar) {
    uint32_t dst_addr = cvta_smem(smem_dst);
    uint32_t mbar_addr = cvta_smem(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, int c2, uint64_t* mbar) {
    uint32_t dst_addr = cvta_smem(smem_dst);
    uint32_t mbar_addr = cvta_smem(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4}], [%5];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_addr) : "memory");
}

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

// Execute full BK=128 (4x k=32 WGMMAs) + commit in one clean helper
__device__ __forceinline__ void issue_wgmma_k128(
    float (&w_acc)[64], uint64_t dA, uint64_t dB) {
    wgmma_fence();
    wgmma_m64n128k32_e4m3<0>(w_acc, dA + 0, dB + 0);
    wgmma_m64n128k32_e4m3<1>(w_acc, dA + 2, dB + 2);
    wgmma_m64n128k32_e4m3<1>(w_acc, dA + 4, dB + 4);
    wgmma_m64n128k32_e4m3<1>(w_acc, dA + 6, dB + 6);
    wgmma_commit_group();
}

#else

__device__ __forceinline__ void consumer_sync() { __syncthreads(); }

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
    if (valid_r < r) {
        int tail_rows = r - valid_r;
        int total_vec = tail_rows * (h >> 3);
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
// Optimized Dual Weight Quantizer: BF16 [E, M, K] -> FP8 [E, M, K] + FP8 [E, K, M] + Scale
// Uses 4x4 byte-matrix transpose via uint32_t SMEM reads + __byte_perm (0 byte-load stalls!)
// ============================================================================
__global__ void quant_weight_dual_kernel(
    const __nv_bfloat16* __restrict__ w,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    __nv_fp8_e4m3* __restrict__ w_t_fp8,
    float* __restrict__ w_scale,
    int m_dim, int k_dim) {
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
    const int c_chunk = tid & 15;    // 0..15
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

    // SMEM [128][33] uint32_t (stride 33 words = 132 bytes, odd -> 0 bank conflicts on col reads!)
    __shared__ uint32_t s_q[128][33];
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

        *reinterpret_cast<uint2*>(&Wf_ex[(size_t)(bm + r) * k_dim + (bk + c_base)]) = make_uint2(q0, q1);
        s_q[r][(c_chunk << 1) + 0] = q0;
        s_q[r][(c_chunk << 1) + 1] = q1;
    }
    __syncthreads();

    // Fast 4x4 byte transpose using 32-bit SMEM reads + __byte_perm!
    // 256 threads = 32 k_groups (4 k-rows each = 128 k-rows) x 8 m_groups (each does 4 iterations of 4 m-cols = 128 m-cols!)
    // Actually map: k4 = tid & 31 (0..31 -> k_rows = k4*4 .. k4*4+3), m_grp = tid >> 5 (0..7)
    // Wait: to keep global writes coalesced across threads in a warp (consecutive m_cols for SAME k-row!):
    //   m4 = tid & 31 (0..31 -> m_cols = m4*4 .. m4*4+3 -> 32 threads x 4B = 128B coalesced store!)
    //   k_grp = tid >> 5 (0..7 -> 4 iters of k4 = k_grp + it*8 -> 32 k4-blocks = 128 k-rows!)
    __nv_fp8_e4m3* Wt_ex = w_t_fp8 + w_ex_off;
    const int m4 = tid & 31;       // 0..31 -> m rows m4*4 + 0..3
    const int k_grp = tid >> 5;    // 0..7
    const int m_r0 = m4 << 2;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int k4 = k_grp + (it << 3); // 0..31 -> k cols k4*4 + 0..3
        uint32_t r0 = s_q[m_r0 + 0][k4];
        uint32_t r1 = s_q[m_r0 + 1][k4];
        uint32_t r2 = s_q[m_r0 + 2][k4];
        uint32_t r3 = s_q[m_r0 + 3][k4];

        // 4x4 byte matrix transpose in 6 __byte_perm instructions!
        uint32_t t0 = __byte_perm(r0, r1, 0x5140); // [r0.b0, r1.b0, r0.b1, r1.b1]
        uint32_t t1 = __byte_perm(r2, r3, 0x5140); // [r2.b0, r3.b0, r2.b1, r3.b1]
        uint32_t t2 = __byte_perm(r0, r1, 0x7362); // [r0.b2, r1.b2, r0.b3, r1.b3]
        uint32_t t3 = __byte_perm(r2, r3, 0x7362); // [r2.b2, r3.b2, r2.b3, r3.b3]

        uint32_t c0 = __byte_perm(t0, t1, 0x5410); // [r0.b0, r1.b0, r2.b0, r3.b0]
        uint32_t c1 = __byte_perm(t0, t1, 0x7632); // [r0.b1, r1.b1, r2.b1, r3.b1]
        uint32_t c2 = __byte_perm(t2, t3, 0x5410); // [r0.b2, r1.b2, r2.b2, r3.b2]
        uint32_t c3 = __byte_perm(t2, t3, 0x7632); // [r0.b3, r1.b3, r2.b3, r3.b3]

        int k_base = bk + (k4 << 2);
        *reinterpret_cast<uint32_t*>(&Wt_ex[(size_t)(k_base + 0) * m_dim + bm + m_r0]) = c0;
        *reinterpret_cast<uint32_t*>(&Wt_ex[(size_t)(k_base + 1) * m_dim + bm + m_r0]) = c1;
        *reinterpret_cast<uint32_t*>(&Wt_ex[(size_t)(k_base + 2) * m_dim + bm + m_r0]) = c2;
        *reinterpret_cast<uint32_t*>(&Wt_ex[(size_t)(k_base + 3) * m_dim + bm + m_r0]) = c3;
    }
}

// ============================================================================
// Dual Activation Quantizer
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

    __shared__ __nv_bfloat16 s_tile[128 * 128];

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        int r_loc = (warp_id << 4) + it;
        int c_loc = lane << 2;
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
                b0 = __float22bfloat162_rn(f0);
                b1 = __float22bfloat162_rn(f1);
                f0 = __bfloat1622float2(b0);
                f1 = __bfloat1622float2(b1);
                raw.x = *reinterpret_cast<const uint32_t*>(&b0);
                raw.y = *reinterpret_cast<const uint32_t*>(&b1);
            }

            *reinterpret_cast<uint2*>(&s_tile[(r_loc << 7) + swz_c]) = raw;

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
            *reinterpret_cast<uint2*>(&s_tile[(r_loc << 7) + swz_c]) = make_uint2(0, 0);
        }
    }

    __syncthreads();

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
// Hopper SM90a 3-Warpgroup Warp-Specialized Persistent Pipeline Helpers
//   Producer WG (wg_id == 0, 128T, 40 regs): async cp.async + mbarrier arrive
//   Consumer WGs (wg_id == 1, 2, 256T, 232 regs): double-buffered w_acc[2][64]
//     with wgmma_wait_group<1>() -> 100% overlapped QGMMA + FP32 promotion!
//
// SMEM layout (starting at 1024B-aligned `smem_raw`):
//   [0 .. STAGES * 32768):                  sA, sB stages (16KB + 16KB each)
//   [STAGES * 32768 .. +STAGES * 1024):     s_sA[STAGES][128], s_sB[STAGES][128]
//   [+0 .. +256):                           full_bar[STAGES], empty_bar[STAGES], tile ring
//   [EPI_OFFSET ..):                        dedicated epilogue SMEM (32KB or 64KB)
// ============================================================================
static constexpr int STAGE_BYTES = 32768;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

template <int STAGES>
struct SmemLayout {
    static constexpr int SCALES_OFF = STAGES * STAGE_BYTES;
    static constexpr int BAR_OFF    = SCALES_OFF + STAGES * 1024;
    static constexpr int EPI_OFF    = BAR_OFF + 1024; // 1KB for bars + wgrad tile ring
};

template <int STAGES>
struct TmaActSmemLayout {
    static constexpr int BAR_OFF = STAGES * STAGE_BYTES;
    static constexpr int EPI_OFF = BAR_OFF + 1024; // No scale SMEM needed!
};

template <int STAGES>
__device__ __forceinline__ void tma_producer_act_k_loop(
    uint8_t* smem_base,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    int& p_stage,
    int& p_empty_phase,
    int& p_issued,
    const CUtensorMap* tmap_A,
    const CUtensorMap* tmap_B,
    int bm,
    int bn,
    int ex,
    int num_k) {
    if (num_k <= 0) return;
    constexpr uint32_t TX_BYTES = 32768; // 16KB A + 16KB B

    for (int kt = 0; kt < num_k; ++kt) {
        if (p_issued >= STAGES) {
            mbarrier_wait(&empty_bar[p_stage], p_empty_phase);
        }

        uint8_t* sA = smem_base + p_stage * STAGE_BYTES;
        uint8_t* sB = sA + 16384;
        int k_coord = kt << 7;

        mbarrier_arrive_expect_tx(&full_bar[p_stage], TX_BYTES);
        tma_load_2d(sA, tmap_A, k_coord, bm, &full_bar[p_stage]);
        tma_load_3d(sB, tmap_B, k_coord, bn, ex, &full_bar[p_stage]);

        p_issued++;
        if (++p_stage == STAGES) {
            p_stage = 0;
            p_empty_phase ^= 1;
        }
    }
}

__device__ __forceinline__ void promote_w_acc_direct(
    float (&final_acc)[64],
    const float (&w_acc)[64],
    float s0,
    float s1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        final_acc[i * 4 + 0] = fmaf(w_acc[i * 4 + 0], s0, final_acc[i * 4 + 0]);
        final_acc[i * 4 + 1] = fmaf(w_acc[i * 4 + 1], s0, final_acc[i * 4 + 1]);
        final_acc[i * 4 + 2] = fmaf(w_acc[i * 4 + 2], s1, final_acc[i * 4 + 2]);
        final_acc[i * 4 + 3] = fmaf(w_acc[i * 4 + 3], s1, final_acc[i * 4 + 3]);
    }
}

template <int STAGES>
__device__ __forceinline__ void consumer_tma_act_k_loop(
    float (&final_acc)[64],
    uint8_t* smem_base,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    int& c_stage,
    int& c_phase,
    const float* sA_base,
    size_t sA_k_stride,
    const float* sB_base,
    size_t sB_k_stride,
    int m_valid,
    int num_k,
    int c_tid) {

    #pragma unroll
    for (int i = 0; i < 64; ++i) final_acc[i] = 0.0f;
    if (num_k <= 0) return;

    const int c_wg = c_tid >> 7;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    const int gid = lane >> 2;
    const int r0 = (warp_id << 4) + gid;
    const int r1 = r0 + 8;
    const bool v0 = (r0 < m_valid);
    const bool v1 = (r1 < m_valid);

    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>(STAGE_BYTES >> 4);
    const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_base + c_wg * (64 * 128));
    const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_base + 16384);

    uint64_t dA_cur = desc_A0 + static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;
    uint64_t dB_cur = desc_B0 + static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;

    auto advance = [&]() {
        if (++c_stage == STAGES) {
            c_stage = 0;
            c_phase ^= 1;
            dA_cur = desc_A0;
            dB_cur = desc_B0;
        } else {
            dA_cur += STAGE_DESC_STRIDE;
            dB_cur += STAGE_DESC_STRIDE;
        }
    };

    float w_acc0[64];
    float w_acc1[64];

    // Peel kt = 0 -> w_acc0
    mbarrier_wait(&full_bar[c_stage], c_phase);
    issue_wgmma_k128(w_acc0, dA_cur, dB_cur);
    int prev_stage = c_stage;
    advance();

    int kt = 1;
    for (; kt + 1 < num_k; kt += 2) {
        // kt (odd): issue w_acc1, prefetch scales for kt - 1, wait w_acc0, release stage, promote
        mbarrier_wait(&full_bar[c_stage], c_phase);
        issue_wgmma_k128(w_acc1, dA_cur, dB_cur);

        float sa0 = v0 ? __ldg(&sA_base[(size_t)(kt - 1) * sA_k_stride + r0]) : 0.0f;
        float sa1 = v1 ? __ldg(&sA_base[(size_t)(kt - 1) * sA_k_stride + r1]) : 0.0f;
        float sb  = __ldg(&sB_base[(size_t)(kt - 1) * sB_k_stride]);
        wgmma_wait_group<1>();
        if (lane == 0) mbarrier_arrive(&empty_bar[prev_stage]);
        promote_w_acc_direct(final_acc, w_acc0, sa0 * sb, sa1 * sb);
        prev_stage = c_stage;
        advance();

        // kt + 1 (even): issue w_acc0, prefetch scales for kt, wait w_acc1, release stage, promote
        mbarrier_wait(&full_bar[c_stage], c_phase);
        issue_wgmma_k128(w_acc0, dA_cur, dB_cur);

        sa0 = v0 ? __ldg(&sA_base[(size_t)kt * sA_k_stride + r0]) : 0.0f;
        sa1 = v1 ? __ldg(&sA_base[(size_t)kt * sA_k_stride + r1]) : 0.0f;
        sb  = __ldg(&sB_base[(size_t)kt * sB_k_stride]);
        wgmma_wait_group<1>();
        if (lane == 0) mbarrier_arrive(&empty_bar[prev_stage]);
        promote_w_acc_direct(final_acc, w_acc1, sa0 * sb, sa1 * sb);
        prev_stage = c_stage;
        advance();
    }

    if (kt < num_k) {
        mbarrier_wait(&full_bar[c_stage], c_phase);
        issue_wgmma_k128(w_acc1, dA_cur, dB_cur);

        float sa0 = v0 ? __ldg(&sA_base[(size_t)(kt - 1) * sA_k_stride + r0]) : 0.0f;
        float sa1 = v1 ? __ldg(&sA_base[(size_t)(kt - 1) * sA_k_stride + r1]) : 0.0f;
        float sb  = __ldg(&sB_base[(size_t)(kt - 1) * sB_k_stride]);
        wgmma_wait_group<1>();
        if (lane == 0) mbarrier_arrive(&empty_bar[prev_stage]);
        promote_w_acc_direct(final_acc, w_acc0, sa0 * sb, sa1 * sb);
        prev_stage = c_stage;
        advance();

        sa0 = v0 ? __ldg(&sA_base[(size_t)kt * sA_k_stride + r0]) : 0.0f;
        sa1 = v1 ? __ldg(&sA_base[(size_t)kt * sA_k_stride + r1]) : 0.0f;
        sb  = __ldg(&sB_base[(size_t)kt * sB_k_stride]);
        wgmma_wait_group<0>();
        if (lane == 0) mbarrier_arrive(&empty_bar[prev_stage]);
        promote_w_acc_direct(final_acc, w_acc1, sa0 * sb, sa1 * sb);
    } else {
        float sa0 = v0 ? __ldg(&sA_base[(size_t)(kt - 1) * sA_k_stride + r0]) : 0.0f;
        float sa1 = v1 ? __ldg(&sA_base[(size_t)(kt - 1) * sA_k_stride + r1]) : 0.0f;
        float sb  = __ldg(&sB_base[(size_t)(kt - 1) * sB_k_stride]);
        wgmma_wait_group<0>();
        if (lane == 0) mbarrier_arrive(&empty_bar[prev_stage]);
        promote_w_acc_direct(final_acc, w_acc0, sa0 * sb, sa1 * sb);
    }
}

template <int STAGES, bool WGRAD_MODE>
__device__ __forceinline__ void producer_run_k_loop(
    uint8_t* smem_base,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    int& p_stage,
    int& p_empty_phase,
    int& p_issued,
    const __nv_fp8_e4m3* A_tile_base,
    size_t strideA,
    const __nv_fp8_e4m3* B_tile_base,
    size_t strideB,
    const float* sA_base,
    size_t sA_k_stride,
    const float* sB_base,
    size_t sB_k_stride,
    int m_valid,
    int num_k,
    int p_tid) {
    if (num_k <= 0) return;

    // 128 producer threads / 8 chunks (16B each) = 16 rows/step -> 8 iters
    const int cp_row = p_tid >> 3;        // 0..15
    const int cp_chunk = p_tid & 7;       // 0..7
    const int cp_k_off = cp_chunk << 4;
    const int cp_swz_col = (cp_chunk ^ (cp_row & 7)) << 4;

    int a_mask = 0xFF;
    if constexpr (!WGRAD_MODE) {
        a_mask = 0;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            if (cp_row + (it << 4) < m_valid) a_mask |= (1 << it);
        }
    }

    float* s_sA = reinterpret_cast<float*>(smem_base + SmemLayout<STAGES>::SCALES_OFF);
    float* s_sB = s_sA + STAGES * 128;

    for (int kt = 0; kt < num_k; ++kt) {
        if (p_issued >= STAGES) {
            mbarrier_wait(&empty_bar[p_stage], p_empty_phase);
        }

        size_t k_byte = (size_t)kt << 7;
        uint8_t* sA = smem_base + p_stage * STAGE_BYTES;
        uint8_t* sB = sA + 16384;

        if constexpr (WGRAD_MODE) {
            const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
            uint8_t* sAp = sA + (cp_row << 7) + cp_swz_col;
            #pragma unroll 1
            for (int it = 0; it < 8; ++it) {
                cp_async_cg_16(sAp, Ap);
                Ap += (strideA << 4);
                sAp += (16 << 7);
            }
        } else {
            if (a_mask == 0xFF) {
                const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
                uint8_t* sAp = sA + (cp_row << 7) + cp_swz_col;
                #pragma unroll 1
                for (int it = 0; it < 8; ++it) {
                    cp_async_cg_16(sAp, Ap);
                    Ap += (strideA << 4);
                    sAp += (16 << 7);
                }
            } else {
                const uint8_t* A_safe = reinterpret_cast<const uint8_t*>(A_tile_base + k_byte + cp_k_off);
                const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
                uint8_t* sAp = sA + (cp_row << 7) + cp_swz_col;
                #pragma unroll 1
                for (int it = 0; it < 8; ++it) {
                    bool v = (a_mask >> it) & 1;
                    cp_async_cg_16_pred(sAp, v ? Ap : A_safe, v ? 16 : 0);
                    Ap += (strideA << 4);
                    sAp += (16 << 7);
                }
            }
        }

        const uint8_t* Bp = reinterpret_cast<const uint8_t*>(B_tile_base + (size_t)cp_row * strideB + k_byte + cp_k_off);
        uint8_t* sBp = sB + (cp_row << 7) + cp_swz_col;
        #pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            cp_async_cg_16(sBp, Bp);
            Bp += (strideB << 4);
            sBp += (16 << 7);
        }

        // Async scale loads via cp.async.ca (4B each, tracked by the SAME mbarrier!)
        if constexpr (WGRAD_MODE) {
            cp_async_ca_4(&s_sA[p_stage * 128 + p_tid], &sA_base[(size_t)kt * sA_k_stride + p_tid]);
            cp_async_ca_4(&s_sB[p_stage * 128 + p_tid], &sB_base[(size_t)kt * sB_k_stride + p_tid]);
        } else {
            bool v = (p_tid < m_valid);
            cp_async_ca_4_pred(
                &s_sA[p_stage * 128 + p_tid],
                v ? &sA_base[(size_t)kt * sA_k_stride + p_tid] : sA_base,
                v ? 4 : 0);
            if (p_tid == 0) {
                cp_async_ca_4(&s_sB[p_stage * 128 + 0], &sB_base[(size_t)kt * sB_k_stride]);
            }
        }

        cp_async_mbarrier_arrive(&full_bar[p_stage]);

        p_issued++;
        if (++p_stage == STAGES) {
            p_stage = 0;
            p_empty_phase ^= 1;
        }
    }
}

template <bool WGRAD_MODE>
__device__ __forceinline__ void promote_w_acc(
    float (&final_acc)[64],
    const float (&w_acc)[64],
    const float* s_sA_stage,
    const float* s_sB_stage,
    int r0, int r1, int tid_g) {
    const float sa0 = s_sA_stage[r0];
    const float sa1 = s_sA_stage[r1];
    if constexpr (!WGRAD_MODE) {
        const float sb = s_sB_stage[0];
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
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float2 sb2 = *reinterpret_cast<const float2*>(&s_sB_stage[(i << 3) + tid_g]);
            final_acc[i * 4 + 0] = fmaf(w_acc[i * 4 + 0], sa0 * sb2.x, final_acc[i * 4 + 0]);
            final_acc[i * 4 + 1] = fmaf(w_acc[i * 4 + 1], sa0 * sb2.y, final_acc[i * 4 + 1]);
            final_acc[i * 4 + 2] = fmaf(w_acc[i * 4 + 2], sa1 * sb2.x, final_acc[i * 4 + 2]);
            final_acc[i * 4 + 3] = fmaf(w_acc[i * 4 + 3], sa1 * sb2.y, final_acc[i * 4 + 3]);
        }
    }
}

// Double-buffered WGMMA consumer loop: 100% back-to-back QGMMA overlapped with FP32 promotion!
template <int STAGES, bool WGRAD_MODE, bool DOUBLE_BUF_ACC>
__device__ __forceinline__ void consumer_run_k_loop(
    float (&final_acc)[64],
    uint8_t* smem_base,
    uint64_t* full_bar,
    uint64_t* empty_bar,
    int& c_stage,
    int& c_phase,
    int num_k,
    int c_tid) {

    #pragma unroll
    for (int i = 0; i < 64; ++i) final_acc[i] = 0.0f;
    if (num_k <= 0) return;

    const int c_wg = c_tid >> 7;      // 0 or 1
    const int warp_id = c_tid >> 5;   // 0..7
    const int lane = c_tid & 31;
    const int gid = lane >> 2;
    const int tid_g = (lane & 3) << 1;
    const int r0 = (warp_id << 4) + gid;
    const int r1 = r0 + 8;

    constexpr uint64_t STAGE_DESC_STRIDE = static_cast<uint64_t>(STAGE_BYTES >> 4);
    const uint64_t desc_A0 = make_wgmma_desc_sw128(smem_base + c_wg * (64 * 128));
    const uint64_t desc_B0 = make_wgmma_desc_sw128(smem_base + 16384);

    const float* s_sA = reinterpret_cast<const float*>(smem_base + SmemLayout<STAGES>::SCALES_OFF);
    const float* s_sB = s_sA + STAGES * 128;

    auto advance = [&]() {
        if (++c_stage == STAGES) {
            c_stage = 0;
            c_phase ^= 1;
        }
    };

    if constexpr (DOUBLE_BUF_ACC) {
        float w_acc0[64];
        float w_acc1[64];

        // Peel kt = 0 -> w_acc0
        mbarrier_wait(&full_bar[c_stage], c_phase);
        fence_proxy_async_shared_cta();
        uint64_t st_off = static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;
        issue_wgmma_k128(w_acc0, desc_A0 + st_off, desc_B0 + st_off);
        int prev_stage = c_stage;
        advance();

        int kt = 1;
        // Unrolled by 2 so w_acc0 / w_acc1 stay in pure static registers!
        for (; kt + 1 < num_k; kt += 2) {
            // kt (odd): issue w_acc1, wait w_acc0, promote w_acc0
            mbarrier_wait(&full_bar[c_stage], c_phase);
            fence_proxy_async_shared_cta();
            uint64_t off1 = static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;
            issue_wgmma_k128(w_acc1, desc_A0 + off1, desc_B0 + off1);

            wgmma_wait_group<1>();
            promote_w_acc<WGRAD_MODE>(final_acc, w_acc0, &s_sA[prev_stage * 128], &s_sB[prev_stage * 128], r0, r1, tid_g);
            mbarrier_arrive(&empty_bar[prev_stage]);
            prev_stage = c_stage;
            advance();

            // kt + 1 (even): issue w_acc0, wait w_acc1, promote w_acc1
            mbarrier_wait(&full_bar[c_stage], c_phase);
            fence_proxy_async_shared_cta();
            uint64_t off0 = static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;
            issue_wgmma_k128(w_acc0, desc_A0 + off0, desc_B0 + off0);

            wgmma_wait_group<1>();
            promote_w_acc<WGRAD_MODE>(final_acc, w_acc1, &s_sA[prev_stage * 128], &s_sB[prev_stage * 128], r0, r1, tid_g);
            mbarrier_arrive(&empty_bar[prev_stage]);
            prev_stage = c_stage;
            advance();
        }

        if (kt < num_k) {
            // Final odd step: issue w_acc1, wait w_acc0, promote w_acc0, then drain w_acc1
            mbarrier_wait(&full_bar[c_stage], c_phase);
            fence_proxy_async_shared_cta();
            uint64_t off1 = static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;
            issue_wgmma_k128(w_acc1, desc_A0 + off1, desc_B0 + off1);

            wgmma_wait_group<1>();
            promote_w_acc<WGRAD_MODE>(final_acc, w_acc0, &s_sA[prev_stage * 128], &s_sB[prev_stage * 128], r0, r1, tid_g);
            mbarrier_arrive(&empty_bar[prev_stage]);
            prev_stage = c_stage;
            advance();

            wgmma_wait_group<0>();
            promote_w_acc<WGRAD_MODE>(final_acc, w_acc1, &s_sA[prev_stage * 128], &s_sB[prev_stage * 128], r0, r1, tid_g);
            mbarrier_arrive(&empty_bar[prev_stage]);
        } else {
            // Drain final even step w_acc0
            wgmma_wait_group<0>();
            promote_w_acc<WGRAD_MODE>(final_acc, w_acc0, &s_sA[prev_stage * 128], &s_sB[prev_stage * 128], r0, r1, tid_g);
            mbarrier_arrive(&empty_bar[prev_stage]);
        }
    } else {
        float w_acc[64];
        for (int kt = 0; kt < num_k; ++kt) {
            mbarrier_wait(&full_bar[c_stage], c_phase);
            fence_proxy_async_shared_cta();
            uint64_t off = static_cast<uint64_t>(c_stage) * STAGE_DESC_STRIDE;
            issue_wgmma_k128(w_acc, desc_A0 + off, desc_B0 + off);
            wgmma_wait_group<0>();
            promote_w_acc<WGRAD_MODE>(final_acc, w_acc, &s_sA[c_stage * 128], &s_sB[c_stage * 128], r0, r1, tid_g);
            mbarrier_arrive(&empty_bar[c_stage]);
            advance();
        }
    }
}

#else

// ============================================================================
// Ada SM89 (L4) Fallback GEMM Helper (256 threads, STAGES=2)
// ============================================================================
static constexpr int SM89_STAGES = 2;
static constexpr int SM89_SCALES_OFF = SM89_STAGES * STAGE_BYTES;
static constexpr int SM89_BASE_BYTES = SM89_SCALES_OFF + SM89_STAGES * 1024;

template <bool WGRAD_MODE>
__device__ __forceinline__ void run_fp8_gemm_sm89(
    float (&final_acc)[64],
    uint8_t* smem_base,
    const __nv_fp8_e4m3* A_tile_base,
    size_t strideA,
    const __nv_fp8_e4m3* B_tile_base,
    size_t strideB,
    const float* sA_base,
    size_t sA_k_stride,
    const float* sB_base,
    size_t sB_k_stride,
    int m_valid,
    int num_k,
    int tid) {

    #pragma unroll
    for (int i = 0; i < 64; ++i) final_acc[i] = 0.0f;
    if (num_k <= 0) return;

    const int cp_row = tid >> 3;
    const int cp_chunk = tid & 7;
    const int cp_k_off = cp_chunk << 4;
    const int cp_swz_col = (cp_chunk ^ (cp_row & 7)) << 4;

    int a_mask = 0xF;
    if constexpr (!WGRAD_MODE) {
        a_mask = 0;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            if (cp_row + (it << 5) < m_valid) a_mask |= (1 << it);
        }
    }

    float* s_sA = reinterpret_cast<float*>(smem_base + SM89_SCALES_OFF);
    float* s_sB = s_sA + SM89_STAGES * 128;

    auto issue_stage = [&](int st, int kt) {
        size_t k_byte = (size_t)kt << 7;
        uint8_t* sA = smem_base + st * STAGE_BYTES;
        uint8_t* sB = sA + 16384;

        if constexpr (WGRAD_MODE) {
            const uint8_t* Ap = reinterpret_cast<const uint8_t*>(A_tile_base + (size_t)cp_row * strideA + k_byte + cp_k_off);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                cp_async_cg_16(sA + ((cp_row + (it << 5)) << 7) + cp_swz_col, Ap + (size_t)(it << 5) * strideA);
            }
        } else if (a_mask == 0xF) {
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

        const uint8_t* Bp = reinterpret_cast<const uint8_t*>(B_tile_base + (size_t)cp_row * strideB + k_byte + cp_k_off);
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            cp_async_cg_16(sB + ((cp_row + (it << 5)) << 7) + cp_swz_col, Bp + (size_t)(it << 5) * strideB);
        }

        if (tid < 128) {
            bool v = WGRAD_MODE || (tid < m_valid);
            cp_async_ca_4_pred(&s_sA[st * 128 + tid], v ? &sA_base[(size_t)kt * sA_k_stride + tid] : sA_base, v ? 4 : 0);
        } else {
            int j = tid - 128;
            if constexpr (WGRAD_MODE) {
                cp_async_ca_4(&s_sB[st * 128 + j], &sB_base[(size_t)kt * sB_k_stride + j]);
            } else if (j == 0) {
                cp_async_ca_4(&s_sB[st * 128 + 0], &sB_base[(size_t)kt * sB_k_stride]);
            }
        }
        cp_async_commit();
    };

    issue_stage(0, 0);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int gid = lane >> 2;
    const int tid_g = (lane & 3) << 1;

    int smem_read = 0, smem_write = 1;

    for (int kt = 0; kt < num_k; ++kt) {
        cp_async_wait<0>();
        __syncthreads();
        if (kt + 1 < num_k) issue_stage(smem_write, kt + 1);

        const uint8_t* sA = smem_base + smem_read * STAGE_BYTES;
        const uint8_t* sB = sA + 16384;

        float w_acc[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) w_acc[i] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_chunk0 = ks * 2;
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
                int sub = lane >> 3;
                int br = (warp_n << 6) + (ni << 4) + ((sub & 2) << 2) + (lane & 7);
                int bch = (k_chunk0 + (sub & 1)) ^ (br & 7);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sB + (br << 7) + (bch << 4));

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int idx0 = (mi * 8 + ni * 2 + 0) * 4;
                    int idx1 = (mi * 8 + ni * 2 + 1) * 4;
                    mma_m16n8k32_e4m3(w_acc[idx0+0], w_acc[idx0+1], w_acc[idx0+2], w_acc[idx0+3],
                                      a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1);
                    mma_m16n8k32_e4m3(w_acc[idx1+0], w_acc[idx1+1], w_acc[idx1+2], w_acc[idx1+3],
                                      a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b2, b3);
                }
            }
        }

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
        smem_read ^= 1;
        smem_write ^= 1;
    }
}
#endif

// Consumer thread (c_tid in 0..255) accumulator coordinate mapping
__device__ __forceinline__ void acc_pair_coords(int c_tid, int p, int& r0, int& r1, int& col) {
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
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

// Decode grouped swizzled M-tile + N-tile for Act x Weight GEMMs
__device__ __forceinline__ void decode_act_tile(
    int tile_id, int total_m_tiles, int num_n_tiles, int e,
    const MoeMeta* meta, int& cur_ex,
    int& ex, int& tm, int& bm, int& m_valid, int& n_blk) {
    constexpr int GROUP_M = 8;
    int num_in_grp = GROUP_M * num_n_tiles;
    int grp_id = tile_id / num_in_grp;
    int first_m = grp_id * GROUP_M;
    int grp_sz_m = min(total_m_tiles - first_m, GROUP_M);
    int in_grp = tile_id - grp_id * num_in_grp;
    int g_mtile = first_m + (in_grp % grp_sz_m);
    n_blk = in_grp / grp_sz_m;

    while (cur_ex + 1 < e && meta->m_tile_prefix[cur_ex + 1] <= g_mtile) cur_ex++;
    while (cur_ex > 0 && meta->m_tile_prefix[cur_ex] > g_mtile) cur_ex--;
    ex = cur_ex;
    tm = g_mtile - meta->m_tile_prefix[ex];
    int row_lo = meta->offsets[ex];
    int row_hi = meta->offsets[ex + 1];
    bm = row_lo + (tm << 7);
    m_valid = min(128, row_hi - bm);
}

// ============================================================================
// GEMM 1: FC1 Forward + Fused SiTU-GLU + Dual FP8 Quantize of `a`
//   SM90a: 384T (1 Producer WG + 2 Consumer WGs), STAGES=4 + 32KB s_pre + 32KB s_a_tile = 197KB
//   SM89 : 256T, STAGES=2 + 32KB s_a_tile = 98KB
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__global__ void __launch_bounds__(384, 1)
#else
__global__ void __launch_bounds__(256, 1)
#endif
fc1_fwd_fused_kernel(
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_w1,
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
    const int tid = threadIdx.x;
    const int total_m_tiles = meta->total_m_tiles;
    const int num_f_tiles = f >> 7;
    const int total_tiles = total_m_tiles * num_f_tiles;
    if (total_tiles == 0) return;

    const int num_k = h >> 7;
    const int two_f = f << 1;
    const int num_w1_nblks = two_f >> 7;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int STAGES = 4;
    uint64_t* full_bar  = reinterpret_cast<uint64_t*>(smem_raw + TmaActSmemLayout<STAGES>::BAR_OFF);
    uint64_t* empty_bar = full_bar + STAGES;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 1);
            mbarrier_init(&empty_bar[s], 8);
        }
        fence_mbarrier_init();
    }
    __syncthreads();

    const int wg_id = tid >> 7;
    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int p_stage = 0, p_empty_phase = 1, p_issued = 0;
            int cur_ex = 0;
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int ex, tm, bm, m_valid, f_blk;
                decode_act_tile(tile_id, total_m_tiles, num_f_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, f_blk);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int bn = ((f_blk << 1) + half) << 7;
                    tma_producer_act_k_loop<STAGES>(
                        smem_raw, full_bar, empty_bar, p_stage, p_empty_phase, p_issued,
                        &tmap_x, &tmap_w1, bm, bn, ex, num_k);
                }
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();
    const int c_tid = tid - 128;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    __nv_bfloat16* s_pre    = reinterpret_cast<__nv_bfloat16*>(smem_raw + TmaActSmemLayout<STAGES>::EPI_OFF);
    __nv_bfloat16* s_a_tile = reinterpret_cast<__nv_bfloat16*>(smem_raw + TmaActSmemLayout<STAGES>::EPI_OFF + 32768);
    int c_stage = 0, c_phase = 0;
#else
    (void)tmap_x; (void)tmap_w1;
    const int c_tid = tid;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    __nv_bfloat16* s_pre    = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_a_tile = reinterpret_cast<__nv_bfloat16*>(smem_raw + SM89_BASE_BYTES);
#endif

    int cur_ex = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int ex, tm, bm, m_valid, f_blk;
        decode_act_tile(tile_id, total_m_tiles, num_f_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, f_blk);
        const int m_pad_off = meta->m_pad_offsets[ex];
        const int m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int n_blk = (f_blk << 1) + half;
            const int bn = n_blk << 7;
            const float* sA_base = x_row_scale + bm;
            const float* sB_base = w1_scale + ((size_t)ex * num_w1_nblks + n_blk) * num_k;
            float final_acc[64];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
            consumer_tma_act_k_loop<STAGES>(
                final_acc, smem_raw, full_bar, empty_bar, c_stage, c_phase,
                sA_base, (size_t)r_pad, sB_base, 1, m_valid, num_k, c_tid);
#else
            const __nv_fp8_e4m3* A_base = x_row_fp8 + (size_t)bm * h;
            const __nv_fp8_e4m3* B_base = w1_fp8 + ((size_t)ex * two_f + bn) * h;
            run_fp8_gemm_sm89<false>(
                final_acc, smem_raw, A_base, (size_t)h, B_base, (size_t)h,
                sA_base, (size_t)r_pad, sB_base, 1, m_valid, num_k, c_tid);
            consumer_sync();
#endif

            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int r0, r1, col;
                acc_pair_coords(c_tid, p, r0, r1, col);
                float g0 = final_acc[p * 4 + 0];
                float u0 = final_acc[p * 4 + 1];
                float g1 = final_acc[p * 4 + 2];
                float u1 = final_acc[p * 4 + 3];

                *reinterpret_cast<__nv_bfloat162*>(&s_pre[(r0 << 7) + col]) = __float22bfloat162_rn(make_float2(g0, u0));
                *reinterpret_cast<__nv_bfloat162*>(&s_pre[(r1 << 7) + col]) = __float22bfloat162_rn(make_float2(g1, u1));

                int a_col = (half << 6) + (col >> 1);
                __nv_bfloat16 a0 = (r0 < m_valid) ? __float2bfloat16_rn(situglu_fwd(g0, u0)) : __float2bfloat16(0.0f);
                __nv_bfloat16 a1 = (r1 < m_valid) ? __float2bfloat16_rn(situglu_fwd(g1, u1)) : __float2bfloat16(0.0f);
                s_a_tile[(r0 << 7) + bf16_128_swz(r0, a_col)] = a0;
                s_a_tile[(r1 << 7) + bf16_128_swz(r1, a_col)] = a1;
            }
            consumer_sync();

            const int sr = c_tid >> 4;
            const int sc = (c_tid & 15) << 3;
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int r_loc = sr + (it << 4);
                if (r_loc < m_valid) {
                    *reinterpret_cast<uint4*>(&pre_bf16[(size_t)(bm + r_loc) * two_f + bn + sc]) =
                        *reinterpret_cast<const uint4*>(&s_pre[(r_loc << 7) + sc]);
                }
            }
            consumer_sync();
        }

        const int a_col_base = f_blk << 7;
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
        consumer_sync();
    }
}

// ============================================================================
// GEMM 2: FC2 Forward + Fused `y = probs * z` + Fused `dprobs = sum_h(dy * z)`
//   SM90a: 384T, STAGES=5 + 32KB 2-slice epilogue = 198KB
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__global__ void __launch_bounds__(384, 1)
#else
__global__ void __launch_bounds__(256, 1)
#endif
fc2_fwd_fused_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_w2,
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
    const int total_m_tiles = meta->total_m_tiles;
    const int num_n_tiles = h >> 7;
    const int total_tiles = total_m_tiles * num_n_tiles;
    if (total_tiles == 0) return;

    const int num_k = f >> 7;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int STAGES = 5;
    uint64_t* full_bar  = reinterpret_cast<uint64_t*>(smem_raw + TmaActSmemLayout<STAGES>::BAR_OFF);
    uint64_t* empty_bar = full_bar + STAGES;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 1);
            mbarrier_init(&empty_bar[s], 8);
        }
        fence_mbarrier_init();
    }
    __syncthreads();

    const int wg_id = tid >> 7;
    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int p_stage = 0, p_empty_phase = 1, p_issued = 0;
            int cur_ex = 0;
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int ex, tm, bm, m_valid, n_blk;
                decode_act_tile(tile_id, total_m_tiles, num_n_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, n_blk);
                tma_producer_act_k_loop<STAGES>(
                    smem_raw, full_bar, empty_bar, p_stage, p_empty_phase, p_issued,
                    &tmap_a, &tmap_w2, bm, n_blk << 7, ex, num_k);
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();
    const int c_tid = tid - 128;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    float* s_z = reinterpret_cast<float*>(smem_raw + TmaActSmemLayout<STAGES>::EPI_OFF); // 32 KB (64x128 FP32)
    int c_stage = 0, c_phase = 0;
#else
    (void)tmap_a; (void)tmap_w2;
    const int c_tid = tid;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    float* s_z = reinterpret_cast<float*>(smem_raw); // 32 KB slice
#endif

    int cur_ex = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int ex, tm, bm, m_valid, n_blk;
        decode_act_tile(tile_id, total_m_tiles, num_n_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, n_blk);
        const int bn = n_blk << 7;
        const float* sA_base = a_row_scale + bm;
        const float* sB_base = w2_scale + ((size_t)ex * num_n_tiles + n_blk) * num_k;

        float final_acc[64];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        consumer_tma_act_k_loop<STAGES>(
            final_acc, smem_raw, full_bar, empty_bar, c_stage, c_phase,
            sA_base, (size_t)r_pad, sB_base, 1, m_valid, num_k, c_tid);
#else
        const __nv_fp8_e4m3* A_base = a_row_fp8 + (size_t)bm * f;
        const __nv_fp8_e4m3* B_base = w2_fp8 + ((size_t)ex * h + bn) * f;
        run_fp8_gemm_sm89<false>(
            final_acc, smem_raw, A_base, (size_t)f, B_base, (size_t)f,
            sA_base, (size_t)r_pad, sB_base, 1, m_valid, num_k, c_tid);
        consumer_sync();
#endif

        // 2-slice 64x128 FP32 epilogue (32 KB dedicated SMEM -> overlaps with Producer!)
        #pragma unroll
        for (int r_half = 0; r_half < 2; ++r_half) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int r0, r1, col;
                acc_pair_coords(c_tid, p, r0, r1, col);
                int s_row = (r0 >> 4) * 8 + (r0 & 7); // maps 0..7 of each 16-row block into 0..63!
                float v0 = (r_half == 0) ? final_acc[p * 4 + 0] : final_acc[p * 4 + 2];
                float v1 = (r_half == 0) ? final_acc[p * 4 + 1] : final_acc[p * 4 + 3];
                *reinterpret_cast<float2*>(&s_z[(s_row << 7) + col]) = make_float2(v0, v1);
            }
            consumer_sync();

            // 8 warps x 8 rows each = 64 rows in this slice
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int s_row = (warp_id << 3) + it; // 0..63
                int r_loc = ((s_row >> 3) << 4) + (r_half << 3) + (s_row & 7);
                if (r_loc < m_valid) {
                    int g_row = bm + r_loc;
                    int c_loc = lane << 2;
                    float p_val = probs[g_row];
                    float4 zv = *reinterpret_cast<const float4*>(&s_z[(s_row << 7) + c_loc]);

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
            consumer_sync();
        }
    }
}

// ============================================================================
// GEMM 3: FC2 dgrad (`da = dz @ w2`) + Fused `dsitu` + Dual FP8 Quantize of `dpre`
//   SM90a: 384T, STAGES=4 + 32KB s_da_half + 32KB s_dpre_half = 197KB
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__global__ void __launch_bounds__(384, 1)
#else
__global__ void __launch_bounds__(256, 1)
#endif
fc2_dgrad_dsitu_fused_kernel(
    const __grid_constant__ CUtensorMap tmap_dz,
    const __grid_constant__ CUtensorMap tmap_w2t,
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
    const int total_m_tiles = meta->total_m_tiles;
    const int num_n_tiles = f >> 7;
    const int total_tiles = total_m_tiles * num_n_tiles;
    if (total_tiles == 0) return;

    const int num_k = h >> 7;
    const int two_f = f << 1;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int STAGES = 4;
    uint64_t* full_bar  = reinterpret_cast<uint64_t*>(smem_raw + TmaActSmemLayout<STAGES>::BAR_OFF);
    uint64_t* empty_bar = full_bar + STAGES;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 1);
            mbarrier_init(&empty_bar[s], 8);
        }
        fence_mbarrier_init();
    }
    __syncthreads();

    const int wg_id = tid >> 7;
    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int p_stage = 0, p_empty_phase = 1, p_issued = 0;
            int cur_ex = 0;
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int ex, tm, bm, m_valid, f_blk;
                decode_act_tile(tile_id, total_m_tiles, num_n_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, f_blk);
                tma_producer_act_k_loop<STAGES>(
                    smem_raw, full_bar, empty_bar, p_stage, p_empty_phase, p_issued,
                    &tmap_dz, &tmap_w2t, bm, f_blk << 7, ex, num_k);
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();
    const int c_tid = tid - 128;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    float* s_da_half = reinterpret_cast<float*>(smem_raw + TmaActSmemLayout<STAGES>::EPI_OFF);
    __nv_bfloat16* s_dpre_half = reinterpret_cast<__nv_bfloat16*>(smem_raw + TmaActSmemLayout<STAGES>::EPI_OFF + 32768);
    int c_stage = 0, c_phase = 0;
#else
    (void)tmap_dz; (void)tmap_w2t;
    const int c_tid = tid;
    const int warp_id = c_tid >> 5;
    const int lane = c_tid & 31;
    float* s_da_half = reinterpret_cast<float*>(smem_raw);
    __nv_bfloat16* s_dpre_half = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
#endif

    int cur_ex = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int ex, tm, bm, m_valid, f_blk;
        decode_act_tile(tile_id, total_m_tiles, num_n_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, f_blk);
        const int m_pad_off = meta->m_pad_offsets[ex];
        const int m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;
        const float* sA_base = dz_row_scale + bm;
        const float* sB_base = w2_scale + (size_t)ex * num_k * num_n_tiles + f_blk;

        float final_acc[64];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        consumer_tma_act_k_loop<STAGES>(
            final_acc, smem_raw, full_bar, empty_bar, c_stage, c_phase,
            sA_base, (size_t)r_pad, sB_base, (size_t)num_n_tiles, m_valid, num_k, c_tid);
#else
        const __nv_fp8_e4m3* A_base = dz_row_fp8 + (size_t)bm * h;
        const __nv_fp8_e4m3* B_base = w2_t_fp8 + ((size_t)ex * f + (f_blk << 7)) * h;
        run_fp8_gemm_sm89<false>(
            final_acc, smem_raw, A_base, (size_t)h, B_base, (size_t)h,
            sA_base, (size_t)r_pad, sB_base, (size_t)num_n_tiles, m_valid, num_k, c_tid);
#endif

        __nv_fp8_e4m3* dpre_col_ex = dpre_col_fp8 + (size_t)two_f * m_pad_off;
        float* dpre_col_sc_ex = dpre_col_scale + (size_t)two_f * (m_pad_off >> 7) + (size_t)tm * two_f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            consumer_sync();
            const int da_col_lo = half << 6;
            const int da_col_hi = da_col_lo + 64;
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int r0, r1, col;
                acc_pair_coords(c_tid, p, r0, r1, col);
                if (col >= da_col_lo && col < da_col_hi) {
                    int lc = col - da_col_lo;
                    *reinterpret_cast<float2*>(&s_da_half[(r0 << 6) + lc]) = make_float2(final_acc[p * 4 + 0], final_acc[p * 4 + 1]);
                    *reinterpret_cast<float2*>(&s_da_half[(r1 << 6) + lc]) = make_float2(final_acc[p * 4 + 2], final_acc[p * 4 + 3]);
                }
            }
            consumer_sync();

            const int dpre_kblk = (f_blk << 1) + half;
            const int dpre_col_base = dpre_kblk << 7;

            #pragma unroll
            for (int it = 0; it < 16; ++it) {
                int r_loc = (warp_id << 4) + it;
                int c_loc = lane << 2;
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

                    __nv_bfloat162 dp0 = __float22bfloat162_rn(make_float2(dg0, du0));
                    __nv_bfloat162 dp1 = __float22bfloat162_rn(make_float2(dg1, du1));
                    uint2 dp_raw;
                    dp_raw.x = *reinterpret_cast<const uint32_t*>(&dp0);
                    dp_raw.y = *reinterpret_cast<const uint32_t*>(&dp1);
                    *reinterpret_cast<uint2*>(&s_dpre_half[(r_loc << 7) + swz_c]) = dp_raw;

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
            consumer_sync();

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
        consumer_sync();
    }
}

// ============================================================================
// GEMM 4: FC1 dgrad (`dx = dpre @ w1`)
//   SM90a: 384T, STAGES=5 + 32KB epilogue = 198KB
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__global__ void __launch_bounds__(384, 1)
#else
__global__ void __launch_bounds__(256, 1)
#endif
fc1_dgrad_kernel(
    const __grid_constant__ CUtensorMap tmap_dpre,
    const __grid_constant__ CUtensorMap tmap_w1t,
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int STAGES = 5;
    uint64_t* full_bar  = reinterpret_cast<uint64_t*>(smem_raw + TmaActSmemLayout<STAGES>::BAR_OFF);
    uint64_t* empty_bar = full_bar + STAGES;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 1);
            mbarrier_init(&empty_bar[s], 8);
        }
        fence_mbarrier_init();
    }
    __syncthreads();

    const int wg_id = tid >> 7;
    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            int p_stage = 0, p_empty_phase = 1, p_issued = 0;
            int cur_ex = 0;
            for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
                int ex, tm, bm, m_valid, n_blk;
                decode_act_tile(tile_id, total_m_tiles, num_n_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, n_blk);
                tma_producer_act_k_loop<STAGES>(
                    smem_raw, full_bar, empty_bar, p_stage, p_empty_phase, p_issued,
                    &tmap_dpre, &tmap_w1t, bm, n_blk << 7, ex, num_k);
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();
    const int c_tid = tid - 128;
    __nv_bfloat16* s_dx = reinterpret_cast<__nv_bfloat16*>(smem_raw + TmaActSmemLayout<STAGES>::EPI_OFF); // 32 KB
    int c_stage = 0, c_phase = 0;
#else
    (void)tmap_dpre; (void)tmap_w1t;
    const int c_tid = tid;
    __nv_bfloat16* s_dx = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#endif

    int cur_ex = 0;
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        int ex, tm, bm, m_valid, n_blk;
        decode_act_tile(tile_id, total_m_tiles, num_n_tiles, e, meta, cur_ex, ex, tm, bm, m_valid, n_blk);
        const int bn = n_blk << 7;
        const float* sA_base = dpre_row_scale + bm;
        const float* sB_base = w1_scale + (size_t)ex * num_k * num_n_tiles + n_blk;

        float final_acc[64];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        consumer_tma_act_k_loop<STAGES>(
            final_acc, smem_raw, full_bar, empty_bar, c_stage, c_phase,
            sA_base, (size_t)r_pad, sB_base, (size_t)num_n_tiles, m_valid, num_k, c_tid);
#else
        const __nv_fp8_e4m3* A_base = dpre_row_fp8 + (size_t)bm * two_f;
        const __nv_fp8_e4m3* B_base = w1_t_fp8 + ((size_t)ex * h + bn) * two_f;
        run_fp8_gemm_sm89<false>(
            final_acc, smem_raw, A_base, (size_t)two_f, B_base, (size_t)two_f,
            sA_base, (size_t)r_pad, sB_base, (size_t)num_n_tiles, m_valid, num_k, c_tid);
        consumer_sync();
#endif

        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            int r0, r1, col;
            acc_pair_coords(c_tid, p, r0, r1, col);
            *reinterpret_cast<__nv_bfloat162*>(&s_dx[(r0 << 7) + col]) = __float22bfloat162_rn(make_float2(final_acc[p * 4 + 0], final_acc[p * 4 + 1]));
            *reinterpret_cast<__nv_bfloat162*>(&s_dx[(r1 << 7) + col]) = __float22bfloat162_rn(make_float2(final_acc[p * 4 + 2], final_acc[p * 4 + 3]));
        }
        consumer_sync();

        const int sr = c_tid >> 4;
        const int sc = (c_tid & 15) << 3;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int r_loc = sr + (it << 4);
            if (r_loc < m_valid) {
                *reinterpret_cast<uint4*>(&dx[(size_t)(bm + r_loc) * h + bn + sc]) =
                    *reinterpret_cast<const uint4*>(&s_dx[(r_loc << 7) + sc]);
            }
        }
        consumer_sync();
    }
}

// ============================================================================
// GEMM 5 & 6: Wgrad (`dw = dw_prev + A_col @ B_col.T`) with LPT + Dynamic Work Queue
//   SM90a: 384T, STAGES=5 + 32KB 2-slice epilogue + 8-slot tile ring = 198KB
// ============================================================================
__device__ __forceinline__ void decode_wgrad_tile(
    int tile_id, int num_m_tiles, int num_n_tiles, int tiles_per_exp,
    const MoeMeta* meta, int& ex, int& bm, int& bn, int& m_pad_off, int& m_pad_e) {
    int exp_rank = tile_id / tiles_per_exp;
    int local_tile = tile_id - exp_rank * tiles_per_exp;
    ex = meta->lpt_order[exp_rank];

    constexpr int GROUP_M = 8;
    int num_in_grp = GROUP_M * num_n_tiles;
    int grp_id = local_tile / num_in_grp;
    int first_m = grp_id * GROUP_M;
    int grp_sz_m = min(num_m_tiles - first_m, GROUP_M);
    int in_grp = local_tile - grp_id * num_in_grp;
    int m_blk = first_m + (in_grp % grp_sz_m);
    int n_blk = in_grp / grp_sz_m;

    bm = m_blk << 7;
    bn = n_blk << 7;
    m_pad_off = meta->m_pad_offsets[ex];
    m_pad_e = meta->m_pad_offsets[ex + 1] - m_pad_off;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__global__ void __launch_bounds__(384, 1)
#else
__global__ void __launch_bounds__(256, 1)
#endif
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    constexpr int STAGES = 5;
    constexpr int Q_SIZE = 8;
    uint64_t* full_bar      = reinterpret_cast<uint64_t*>(smem_raw + SmemLayout<STAGES>::BAR_OFF);
    uint64_t* empty_bar     = full_bar + STAGES;
    uint64_t* q_ready_bar   = empty_bar + STAGES;       // Q_SIZE bars
    uint64_t* q_free_bar    = q_ready_bar + Q_SIZE;     // Q_SIZE bars
    int*      s_tile_ring   = reinterpret_cast<int*>(q_free_bar + Q_SIZE);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], 128);
            mbarrier_init(&empty_bar[s], 256);
        }
        #pragma unroll
        for (int q = 0; q < Q_SIZE; ++q) {
            mbarrier_init(&q_ready_bar[q], 1);
            mbarrier_init(&q_free_bar[q], 256);
        }
    }
    __syncthreads();

    const int wg_id = tid >> 7;
    if (wg_id == 0) {
        warpgroup_reg_dealloc<40>();
        int p_stage = 0, p_empty_phase = 1, p_issued = 0;
        int q_idx = 0, q_free_phase = 1, q_issued = 0;

        while (true) {
            if (q_issued >= Q_SIZE) {
                mbarrier_wait(&q_free_bar[q_idx], q_free_phase);
            }
            if (tid == 0) {
                int t = atomicAdd(&meta->work_counters[counter_idx], 1);
                s_tile_ring[q_idx] = t;
                mbarrier_arrive(&q_ready_bar[q_idx]);
            }
            producer_sync();
            int tile_id = s_tile_ring[q_idx];
            q_issued++;
            if (++q_idx == Q_SIZE) {
                q_idx = 0;
                q_free_phase ^= 1;
            }
            if (tile_id >= total_tiles) break;

            int ex, bm, bn, m_pad_off, m_pad_e;
            decode_wgrad_tile(tile_id, num_m_tiles, num_n_tiles, tiles_per_exp, meta, ex, bm, bn, m_pad_off, m_pad_e);
            int num_k = m_pad_e >> 7;
            if (num_k > 0) {
                const __nv_fp8_e4m3* A_base = a_col_fp8 + (size_t)m_out * m_pad_off + (size_t)bm * m_pad_e;
                const float* sA_base = a_col_scale + (size_t)m_out * (m_pad_off >> 7) + bm;
                const __nv_fp8_e4m3* B_base = b_col_fp8 + (size_t)n_out * m_pad_off + (size_t)bn * m_pad_e;
                const float* sB_base = b_col_scale + (size_t)n_out * (m_pad_off >> 7) + bn;
                producer_run_k_loop<STAGES, true>(
                    smem_raw, full_bar, empty_bar, p_stage, p_empty_phase, p_issued,
                    A_base, (size_t)m_pad_e, B_base, (size_t)m_pad_e,
                    sA_base, (size_t)m_out, sB_base, (size_t)n_out,
                    128, num_k, tid);
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();
    const int c_tid = tid - 128;
    float* s_out = reinterpret_cast<float*>(smem_raw + SmemLayout<STAGES>::EPI_OFF); // 32 KB (64x128 FP32)
    int c_stage = 0, c_phase = 0;
    int q_idx = 0, q_ready_phase = 0;

    while (true) {
        mbarrier_wait(&q_ready_bar[q_idx], q_ready_phase);
        int tile_id = s_tile_ring[q_idx];
        mbarrier_arrive(&q_free_bar[q_idx]);
        if (++q_idx == Q_SIZE) {
            q_idx = 0;
            q_ready_phase ^= 1;
        }
        if (tile_id >= total_tiles) break;

        int ex, bm, bn, m_pad_off, m_pad_e;
        decode_wgrad_tile(tile_id, num_m_tiles, num_n_tiles, tiles_per_exp, meta, ex, bm, bn, m_pad_off, m_pad_e);
        int num_k = m_pad_e >> 7;

        float final_acc[64];
        consumer_run_k_loop<STAGES, true, true>(
            final_acc, smem_raw, full_bar, empty_bar, c_stage, c_phase, num_k, c_tid);
#else
    const int c_tid = tid;
    float* s_out = reinterpret_cast<float*>(smem_raw);
    int* s_tile_id = reinterpret_cast<int*>(smem_raw + SM89_BASE_BYTES);

    while (true) {
        if (tid == 0) *s_tile_id = atomicAdd(&meta->work_counters[counter_idx], 1);
        __syncthreads();
        int tile_id = *s_tile_id;
        if (tile_id >= total_tiles) break;

        int ex, bm, bn, m_pad_off, m_pad_e;
        decode_wgrad_tile(tile_id, num_m_tiles, num_n_tiles, tiles_per_exp, meta, ex, bm, bn, m_pad_off, m_pad_e);
        int num_k = m_pad_e >> 7;

        const __nv_fp8_e4m3* A_base = a_col_fp8 + (size_t)m_out * m_pad_off + (size_t)bm * m_pad_e;
        const float* sA_base = a_col_scale + (size_t)m_out * (m_pad_off >> 7) + bm;
        const __nv_fp8_e4m3* B_base = b_col_fp8 + (size_t)n_out * m_pad_off + (size_t)bn * m_pad_e;
        const float* sB_base = b_col_scale + (size_t)n_out * (m_pad_off >> 7) + bn;

        float final_acc[64];
        run_fp8_gemm_sm89<true>(
            final_acc, smem_raw, A_base, (size_t)m_pad_e, B_base, (size_t)m_pad_e,
            sA_base, (size_t)m_out, sB_base, (size_t)n_out, 128, num_k, c_tid);
        consumer_sync();
#endif

        // 2-slice 64x128 FP32 epilogue: dw_out = dw_prev + final_acc (coalesced float4!)
        const size_t dw_ex_off = (size_t)ex * m_out * n_out;
        const float* prev_ex = dw_prev + dw_ex_off;
        float* out_ex = dw_out + dw_ex_off;

        const int sr = c_tid >> 5;       // 0..7
        const int sc = (c_tid & 31) << 2; // 0, 4, ..., 124

        #pragma unroll
        for (int r_half = 0; r_half < 2; ++r_half) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                int r0, r1, col;
                acc_pair_coords(c_tid, p, r0, r1, col);
                int s_row = (r0 >> 4) * 8 + (r0 & 7);
                float v0 = (r_half == 0) ? final_acc[p * 4 + 0] : final_acc[p * 4 + 2];
                float v1 = (r_half == 0) ? final_acc[p * 4 + 1] : final_acc[p * 4 + 3];
                *reinterpret_cast<float2*>(&s_out[(s_row << 7) + col]) = make_float2(v0, v1);
            }
            consumer_sync();

            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int s_row = sr + (it << 3); // 0..63
                int r_loc = ((s_row >> 3) << 4) + (r_half << 3) + (s_row & 7);
                size_t g_off = (size_t)(bm + r_loc) * n_out + bn + sc;
                float4 pv = *reinterpret_cast<const float4*>(&prev_ex[g_off]);
                float4 gv = *reinterpret_cast<const float4*>(&s_out[(s_row << 7) + sc]);
                pv.x += gv.x; pv.y += gv.y; pv.z += gv.z; pv.w += gv.w;
                *reinterpret_cast<float4*>(&out_ex[g_off]) = pv;
            }
            consumer_sync();
        }
    }
}

// ============================================================================
// General Fallback Kernel (only if h % 128 != 0 || f % 128 != 0)
// ============================================================================
__global__ void fallback_fwd_bwd_kernel(
    const __nv_bfloat16* x, const float* probs, const int* tokens_per_expert,
    const __nv_bfloat16* w1, const __nv_bfloat16* w2, const __nv_bfloat16* dy,
    __nv_bfloat16* y, __nv_bfloat16* dx, float* dprobs,
    float* dw1, float* dw2, int r, int h, int f, int e) {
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

    float a_buf[512], g_buf[512], u_buf[512];
    for (int j = 0; j < f; ++j) {
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < h; ++k) {
            float xv = __bfloat162float(xr[k]);
            g = fmaf(xv, __bfloat162float(w1e[(size_t)(2 * j) * h + k]), g);
            u = fmaf(xv, __bfloat162float(w1e[(size_t)(2 * j + 1) * h + k]), u);
        }
        g_buf[j] = g; u_buf[j] = u;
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
// Persistent Workspace, Device Attributes & Exact problem-a 2D/3D TMA Encoder
// ============================================================================
typedef CUresult (*cuTensorMapEncodeTiled_fn)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;
static int g_num_sms = 0;
static int g_cc_major = 0;
static int g_gemm_threads = 256;
static int g_smem_fc1 = 0;
static int g_smem_fc2_dgrad = 0;
static int g_smem_act = 0;
static int g_smem_wgrad = 0;
static bool g_attrs_inited = false;
static cuTensorMapEncodeTiled_fn g_tma_encode = nullptr;

struct TmaCache {
    void* ws = nullptr;
    int r = -1, h = -1, f = -1, e = -1;
    CUtensorMap x_row{}, a_row{}, dz_row{}, dpre_row{};
    CUtensorMap w1{}, w1_t{}, w2{}, w2_t{};
    bool valid = false;
};
static TmaCache g_tmaps;

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

static void ensure_workspace(size_t needed) {
    if (needed > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        cudaMalloc(&g_ws, needed);
        g_ws_bytes = needed;
    }
}

static bool make_tmap_act_2d(CUtensorMap& tmap, void* ptr, uint64_t rows, uint64_t cols) {
    if (!g_tma_encode) return false;
    cuuint64_t gdim[2] = { cols, rows };
    cuuint64_t gstride[1] = { cols };
    cuuint32_t bdim[2] = { 128U, 128U };
    cuuint32_t estride[2] = { 1U, 1U };
    return g_tma_encode(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, gdim, gstride, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static bool make_tmap_weight_3d(CUtensorMap& tmap, void* ptr, uint64_t e, uint64_t n_dim, uint64_t k_dim) {
    if (!g_tma_encode) return false;
    cuuint64_t gdim[3] = { k_dim, n_dim, e };
    cuuint64_t gstride[2] = { k_dim, n_dim * k_dim };
    cuuint32_t bdim[3] = { 128U, 128U, 1U };
    cuuint32_t estride[3] = { 1U, 1U, 1U };
    return g_tma_encode(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, ptr, gdim, gstride, bdim, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static void init_device_attrs() {
    if (g_attrs_inited) return;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&g_cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    if (g_cc_major == 9) {
        void* ptr = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault) == cudaSuccess) {
            g_tma_encode = reinterpret_cast<cuTensorMapEncodeTiled_fn>(ptr);
        }
        g_gemm_threads   = 384;
        // STAGES=4 TMA Act (no scale SMEM): 4*32768 + 1024 + 65536 = 197,632 (<= 232,448)
        g_smem_fc1       = 4 * 32768 + 1024 + 65536;
        g_smem_fc2_dgrad = 4 * 32768 + 1024 + 65536;
        // STAGES=5 TMA Act (no scale SMEM): 5*32768 + 1024 + 32768 = 197,632 (<= 232,448)
        g_smem_act       = 5 * 32768 + 1024 + 32768;
        // STAGES=5 cp.async Wgrad (with 5*1024 scale SMEM): 5*32768 + 5*1024 + 1024 + 32768 = 202,752
        g_smem_wgrad     = 5 * 32768 + 5 * 1024 + 1024 + 32768;
    } else {
        g_gemm_threads   = 256;
        int sm89_base    = 2 * 32768 + 2 * 1024;
        g_smem_fc1       = sm89_base + 32768;
        g_smem_fc2_dgrad = sm89_base + 256;
        g_smem_act       = sm89_base + 256;
        g_smem_wgrad     = sm89_base + 256;
    }
    cudaFuncSetAttribute(fc1_fwd_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_fc1);
    cudaFuncSetAttribute(fc2_fwd_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_act);
    cudaFuncSetAttribute(fc2_dgrad_dsitu_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_fc2_dgrad);
    cudaFuncSetAttribute(fc1_dgrad_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_act);
    cudaFuncSetAttribute(wgrad_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_wgrad);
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

    if (r == 0) {
        if (e > 0 && h > 0 && f > 0) {
            cudaMemcpyAsync(dw1, dw1_prev, (size_t)e * (2 * f) * h * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(dw2, dw2_prev, (size_t)e * h * f * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        return;
    }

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
    const size_t r_tma = r_pad + 128; // Guarantees bm + 128 <= r_tma (zero TMA OOB!)
    const size_t max_m_tiles = (size_t)((r + 127) >> 7) + (size_t)e;
    const size_t max_m_pad = max_m_tiles << 7;

    size_t off = 0;
    auto alloc = [&](size_t bytes) -> size_t {
        size_t p = off;
        off += align256(bytes);
        return p;
    };

    size_t off_meta          = alloc(sizeof(MoeMeta));
    size_t off_pre           = alloc((size_t)r * two_f * sizeof(__nv_bfloat16));
    size_t off_x_row_fp8     = alloc(r_tma * h);
    size_t off_x_row_scale   = alloc((size_t)(h >> 7) * r_pad * sizeof(float));
    size_t off_x_col_fp8     = alloc((size_t)h * max_m_pad);
    size_t off_x_col_scale   = alloc((size_t)h * max_m_tiles * sizeof(float));
    size_t off_dz_row_fp8    = alloc(r_tma * h);
    size_t off_dz_row_scale  = alloc((size_t)(h >> 7) * r_pad * sizeof(float));
    size_t off_dz_col_fp8    = alloc((size_t)h * max_m_pad);
    size_t off_dz_col_scale  = alloc((size_t)h * max_m_tiles * sizeof(float));
    size_t off_a_row_fp8     = alloc(r_tma * f);
    size_t off_a_row_scale   = alloc((size_t)(f >> 7) * r_pad * sizeof(float));
    size_t off_a_col_fp8     = alloc((size_t)f * max_m_pad);
    size_t off_a_col_scale   = alloc((size_t)f * max_m_tiles * sizeof(float));
    size_t off_dpre_row_fp8  = alloc(r_tma * two_f);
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

    if (g_cc_major == 9 && (!g_tmaps.valid || g_tmaps.ws != ws || g_tmaps.r != r || g_tmaps.h != h || g_tmaps.f != f || g_tmaps.e != e)) {
        bool ok = true;
        ok &= make_tmap_act_2d(g_tmaps.x_row,    x_row_fp8,  (uint64_t)r_tma, (uint64_t)h);
        ok &= make_tmap_act_2d(g_tmaps.a_row,    a_row_fp8,  (uint64_t)r_tma, (uint64_t)f);
        ok &= make_tmap_act_2d(g_tmaps.dz_row,   dz_row_fp8, (uint64_t)r_tma, (uint64_t)h);
        ok &= make_tmap_act_2d(g_tmaps.dpre_row, dpre_r_fp8, (uint64_t)r_tma, (uint64_t)two_f);
        ok &= make_tmap_weight_3d(g_tmaps.w1,    w1_fp8,     (uint64_t)e, (uint64_t)two_f, (uint64_t)h);
        ok &= make_tmap_weight_3d(g_tmaps.w1_t,  w1_t_fp8,   (uint64_t)e, (uint64_t)h,     (uint64_t)two_f);
        ok &= make_tmap_weight_3d(g_tmaps.w2,    w2_fp8,     (uint64_t)e, (uint64_t)h,     (uint64_t)f);
        ok &= make_tmap_weight_3d(g_tmaps.w2_t,  w2_t_fp8,   (uint64_t)e, (uint64_t)f,     (uint64_t)h);
        g_tmaps.ws = ws; g_tmaps.r = r; g_tmaps.h = h; g_tmaps.f = f; g_tmaps.e = e;
        g_tmaps.valid = ok;
    }

    build_metadata_kernel<<<1, 1>>>(tokens_per_expert, meta, e);
    zero_dprobs_and_tail_kernel<<<(r + 255) / 256, 256>>>(meta, y, dx, dprobs, r, h);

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

    const int persist_grid = g_num_sms;
    const int threads = g_gemm_threads;

    fc1_fwd_fused_kernel<<<persist_grid, threads, g_smem_fc1>>>(
        g_tmaps.x_row, g_tmaps.w1,
        x_row_fp8, x_row_scale, w1_fp8, w1_scale, meta,
        pre_bf16, a_row_fp8, a_row_scale, a_col_fp8, a_col_scale,
        h, f, e, (int)r_pad);

    fc2_fwd_fused_kernel<<<persist_grid, threads, g_smem_act>>>(
        g_tmaps.a_row, g_tmaps.w2,
        a_row_fp8, a_row_scale, w2_fp8, w2_scale, probs, dy, meta,
        y, dprobs, h, f, e, (int)r_pad);

    fc2_dgrad_dsitu_fused_kernel<<<persist_grid, threads, g_smem_fc2_dgrad>>>(
        g_tmaps.dz_row, g_tmaps.w2_t,
        dz_row_fp8, dz_row_scale, w2_t_fp8, w2_scale, pre_bf16, meta,
        dpre_r_fp8, dpre_r_scale, dpre_c_fp8, dpre_c_scale,
        h, f, e, (int)r_pad);

    fc1_dgrad_kernel<<<persist_grid, threads, g_smem_act>>>(
        g_tmaps.dpre_row, g_tmaps.w1_t,
        dpre_r_fp8, dpre_r_scale, w1_t_fp8, w1_scale, meta,
        dx, h, f, e, (int)r_pad);

    wgrad_fused_kernel<<<persist_grid, threads, g_smem_wgrad>>>(
        dz_col_fp8, dz_col_scale, a_col_fp8, a_col_scale,
        dw2_prev, dw2, meta, 0, h, f, e);

    wgrad_fused_kernel<<<persist_grid, threads, g_smem_wgrad>>>(
        dpre_c_fp8, dpre_c_scale, x_col_fp8, x_col_scale,
        dw1_prev, dw1, meta, 1, two_f, h, e);
}
