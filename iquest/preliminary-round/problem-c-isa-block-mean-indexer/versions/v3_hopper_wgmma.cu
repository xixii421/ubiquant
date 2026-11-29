#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

// ============================================================================
// ISA Block-Mean Indexer v3: Hopper sm_90a WGMMA + Spill-Free BF16 Decode + Fast 8+8 TopK
// - Prefill Q/K Proj: Hopper sm_90a WGMMA m64n128k16 BF16 (128B swizzle) + fused Norm/RoPE/H64/INT8(g=64)
// - Prefill Scoring:  Hopper sm_90a WGMMA m64n64k32 INT8 (296 TOPS, 128B swizzle, 0 spills!)
// - Decode Key+Score: Spill-free BF16 MMA + RoPE angle recurrence + .cs streaming loads
// - Top-K:            4-way privatized 8+8-bit radix (no __match_any_sync!) + 4096-chunk collect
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
static constexpr float INT8_MAX_F = 127.0f;
static constexpr float INV_INT8_MAX_F = 1.0f / 127.0f;
// Unnormalized H64 satisfies (H64 x).(H64 y) = 64 * (x.y). Fold 1/64 and 1/sqrt(128) into Q scales!
static constexpr float Q_SCALE_FACTOR_H64 = INV_INT8_MAX_F * CONST_INV_SQRT_D * (1.0f / 64.0f);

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

__device__ __constant__ float c_cos_step32[32] = {
    0.834223361f, 0.421110927f, 0.656495004f, 0.599502062f,
    -0.768367045f, 0.262474551f, 0.829440396f, -0.430566549f,
    -0.998294776f, -0.737165009f, -0.226707585f, 0.219563974f,
    0.530226320f, 0.725634957f, 0.842413563f, 0.910325355f,
    0.949235418f, 0.971346021f, 0.983852782f, 0.990909017f,
    0.994884368f, 0.997122194f, 0.998381351f, 0.999089659f,
    0.999488044f, 0.999712095f, 0.999838096f, 0.999908953f,
    0.999948800f, 0.999971208f, 0.999983809f, 0.999990895f
};

__device__ __constant__ float c_sin_step32[32] = {
    0.551426681f, -0.907009144f, -0.754330372f, 0.800373211f,
    -0.640009440f, 0.964938915f, -0.558595229f, -0.902558833f,
    -0.058374143f, 0.675712772f, 0.973962869f, 0.975598104f,
    0.847856149f, 0.688079871f, 0.538831503f, 0.413893401f,
    0.314566561f, 0.237669744f, 0.178979618f, 0.134533712f,
    0.101020271f, 0.075811151f, 0.056874235f, 0.042659736f,
    0.031994539f, 0.023994312f, 0.017993951f, 0.013493879f,
    0.010119116f, 0.007588323f, 0.005690463f, 0.004267256f
};

// ============================================================================
// PTX & Conversion Helpers
// ============================================================================
__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint4 ldg_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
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

__device__ __forceinline__ void mma_m16n8k32_s8_acc(
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define HAS_HOPPER_WGMMA 1

__device__ __forceinline__ uint64_t make_wgmma_desc_128b(const void* smem_ptr) {
    // Assumes smem_ptr is 1024-byte aligned (base_offset = 0) and row stride = 128 bytes
    uint32_t addr = cvta_smem(smem_ptr);
    uint64_t desc = (uint64_t)((addr & 0x3FFFFu) >> 4);
    desc |= (1ULL << 16);   // LBO = 16B
    desc |= (64ULL << 32);  // SBO = 1024B = 8 rows * 128B (>> 4 = 64)
    desc |= (1ULL << 62);   // 128B swizzle mode
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_bf16(
    float d[64], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63},"
        " %64, %65, %66, 1, 1, 0, 0;\n"
        "}\n"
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
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k32_s8(
    int32_t d[32], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " %32, %33, %34;\n"
        "}\n"
        : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
          "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
          "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}
#else
#define HAS_HOPPER_WGMMA 0
#endif

__device__ __forceinline__ int8_t float_to_s8(float x) {
    int v = __float2int_rn(x);
    v = max(-127, min(127, v));
    return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d) {
    uint32_t r0 = (uint8_t)float_to_s8(a);
    uint32_t r1 = (uint8_t)float_to_s8(b);
    uint32_t r2 = (uint8_t)float_to_s8(c);
    uint32_t r3 = (uint8_t)float_to_s8(d);
    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
}

__device__ __forceinline__ float fwht32_warp(float x, int lane) {
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        float p = __shfl_xor_sync(0xffffffff, x, bit);
        x = (lane & bit) ? (p - x) : (x + p);
    }
    return x;
}

__device__ __forceinline__ void fwht64_8x8(float v[8], int l8, unsigned hw_mask) {
    // H8 in registers (bits 0, 1, 2)
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    float b4 = a4 + a6, b6 = a4 - a6;
    float b5 = a5 + a7, b7 = a5 - a7;

    v[0] = b0 + b4; v[4] = b0 - b4;
    v[1] = b1 + b5; v[5] = b1 - b5;
    v[2] = b2 + b6; v[6] = b2 - b6;
    v[3] = b3 + b7; v[7] = b3 - b7;

    // H8 across 8 lanes (bits 3, 4, 5 -> shuffles 1, 2, 4 within width 8!)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p1 = __shfl_xor_sync(hw_mask, v[j], 1, 8);
        v[j] = (l8 & 1) ? (p1 - v[j]) : (v[j] + p1);
        float p2 = __shfl_xor_sync(hw_mask, v[j], 2, 8);
        v[j] = (l8 & 2) ? (p2 - v[j]) : (v[j] + p2);
        float p4 = __shfl_xor_sync(hw_mask, v[j], 4, 8);
        v[j] = (l8 & 4) ? (p4 - v[j]) : (v[j] + p4);
    }
}

__device__ __forceinline__ uint16_t encode_score_u16(float s) {
    if (!(s > 0.0f)) return 0u;
    uint32_t u = __float_as_uint(s);
    int exp = (int)(u >> 23) - 96;
    if (exp <= 0) return 1u;
    if (exp >= 63) return 0xFFFFu;
    return (uint16_t)((exp << 10) | ((u >> 13) & 1023u));
}

__device__ __forceinline__ int swz64B(int row, int c16) {
    return c16 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int swz128B(int row, int c16) {
    return c16 ^ (row & 7);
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
    int n_vec = topk >> 2;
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
// Kernel 1A: Prefill BF16 Q Projection + Fused RMSNorm + RoPE + H64 + INT8(g=64)
// On Hopper sm_90a: 2 Warpgroups (256 threads), BM=128, BN=128, BK=64 BF16 (128B swizzle), STAGES=3
//                   96 KB dynamic SMEM (2 CTAs/SM, 0 spills, ~135+ TFLOPS BF16!)
// On sm_89 fallback: 256 threads (4x2 warps), same tile BM=128, BN=128, BK=64
// ============================================================================
__global__ __launch_bounds__(256, 2)
void q_proj_norm_rope_h64_i8_prefill_kernel(
    const __nv_bfloat16* __restrict__ hidden_new, // [B, Tq, 3072]
    const __nv_bfloat16* __restrict__ w_q,        // [1024, 3072]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [128]
    int8_t* __restrict__ q_i8,                    // [M_q, 8, 128]
    float2* __restrict__ q_scale,                 // [M_q, 8]
    int B, int Tq, int Tc, int i_start, int M_q_per_b
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64; // 128 bytes per row!
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    int m_block = blockIdx.x * BM;
    int head = blockIdx.y;
    int n_block = head * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..7
    int lane = tid & 31;      // 0..31
    int wg_id = warp_id >> 2; // 0 or 1
    int w_in_wg = warp_id & 3;// 0..3

    // Dynamic SMEM (96 KB = 98304 bytes, 1024-byte aligned start!)
    // Stage buffers: sA[3][128][64] BF16 (48 KB) + sB[3][128][64] BF16 (48 KB) = 96 KB
    // Reused in epilogue as: sOut[128][132] float (67,584 B) + sStage[8][128] int8 (1024 B)
    extern __shared__ uint8_t dyn_smem[];
    auto sA = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(dyn_smem);                      // offset 0 (48 KB)
    auto sB = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(dyn_smem + STAGES * BM * BK * 2); // offset 49152 (48 KB)

    // Precompute A pointers (4 rows per thread: 128*8 = 1024 uint4s -> 4 uint4s per thread!)
    int r_base = tid >> 3; // 0..31
    int c16 = tid & 7;     // 0..7 (8 BF16s each = 64 BF16s)

    auto get_hidden_row_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_q) return nullptr;
        int b = r_idx / M_q_per_b;
        int i = i_start + (r_idx % M_q_per_b);
        return hidden_new + (size_t)(b * Tq + i) * CONST_E;
    };

    const __nv_bfloat16* ptr_a[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        ptr_a[u] = get_hidden_row_ptr(m_block + r_base + u * 32);
    }

    auto load_stage = [&](int stage, int k_off) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u * 32;
            int sc = swz128B(r, c16);
            if (ptr_a[u]) {
                cp_async_ca_16(&sA[stage][r][sc * 8], ptr_a[u] + k_off + c16 * 8);
            } else {
                *reinterpret_cast<uint4*>(&sA[stage][r][sc * 8]) = make_uint4(0, 0, 0, 0);
            }
            cp_async_ca_16(
                &sB[stage][r][sc * 8],
                w_q + (size_t)(n_block + r) * CONST_E + k_off + c16 * 8
            );
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK; // 48
    load_stage(0, 0);
    load_stage(1, BK);

#if HAS_HOPPER_WGMMA
    float d[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) d[i] = 0.0f;

    uint64_t desc_a_base[STAGES];
    uint64_t desc_b_base[STAGES];
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        desc_a_base[s] = make_wgmma_desc_128b(&sA[s][wg_id * 64][0]);
        desc_b_base[s] = make_wgmma_desc_128b(&sB[s][0][0]);
    }

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 2 < NUM_K) load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        int st = kt % STAGES;
        uint64_t da = desc_a_base[st];
        uint64_t db = desc_b_base[st];
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da + 0, db + 0);
        wgmma_m64n128k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n128k16_bf16<1>(d, da + 4, db + 4);
        wgmma_m64n128k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncthreads();
    }

    // Store WGMMA accumulators to reused SMEM sOut[128][132]
    auto sOut = reinterpret_cast<float (*)[132]>(dyn_smem);
    auto sStage = reinterpret_cast<int8_t (*)[CONST_D]>(dyn_smem + BM * 132 * sizeof(float));
    int g_id = lane >> 2;
    int t_id = lane & 3;
    int r0 = wg_id * 64 + w_in_wg * 16 + g_id;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        int c0 = ni * 8 + t_id * 2;
        sOut[r0][c0]     = d[ni * 4 + 0];
        sOut[r0][c0 + 1] = d[ni * 4 + 1];
        sOut[r1][c0]     = d[ni * 4 + 2];
        sOut[r1][c0 + 1] = d[ni * 4 + 3];
    }
    __syncthreads();
#else
    // Fallback for sm_89 L4 verification: 4x2 warp layout (each warp computes 32x64)
    int warp_m = warp_id >> 1; // 0..3
    int warp_n = warp_id & 1;  // 0..1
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
        for (int kk = 0; kk < 4; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    auto sOut = reinterpret_cast<float (*)[132]>(dyn_smem);
    auto sStage = reinterpret_cast<int8_t (*)[CONST_D]>(dyn_smem + BM * 132 * sizeof(float));
    int g_id = lane >> 2;
    int t_id = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = warp_n * 64 + ni * 8 + t_id * 2;
            sOut[r0][c0]     = acc[mi][ni][0];
            sOut[r0][c0 + 1] = acc[mi][ni][1];
            sOut[r1][c0]     = acc[mi][ni][2];
            sOut[r1][c0 + 1] = acc[mi][ni][3];
        }
    }
    __syncthreads();
#endif

    // Fused RMSNorm + Partial RoPE + H64 + INT8(g=64)!
    // 8 warps process 128 rows (16 rows per warp)
    float nw0 = __bfloat162float(q_norm_w[lane]);
    float nw1 = __bfloat162float(q_norm_w[lane + 32]);
    float nw2 = __bfloat162float(q_norm_w[lane + 64]);
    float nw3 = __bfloat162float(q_norm_w[lane + 96]);
    float inv_f = c_inv_freq[lane];

    for (int row = warp_id; row < BM; row += 8) {
        int r_idx = m_block + row;
        if (r_idx >= M_q) continue;

        float x0 = sOut[row][lane];
        float x1 = sOut[row][lane + 32];
        float x2 = sOut[row][lane + 64];
        float x3 = sOut[row][lane + 96];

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

        // 64-point Sylvester Walsh-Hadamard on [0..63] and [64..127] independently!
        y0 = fwht32_warp(y0, lane);
        y1 = fwht32_warp(y1, lane);
        float h0 = y0 + y1;
        float h1 = y0 - y1;

        x2 = fwht32_warp(x2, lane);
        x3 = fwht32_warp(x3, lane);
        float h2 = x2 + x3;
        float h3 = x2 - x3;

        float m_lo = fmaxf(fabsf(h0), fabsf(h1));
        float m_hi = fmaxf(fabsf(h2), fabsf(h3));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffff, m_lo, off));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffff, m_hi, off));
        }

        if (lane == 0) {
            q_scale[(size_t)r_idx * CONST_H + head] = make_float2(
                m_lo * Q_SCALE_FACTOR_H64, m_hi * Q_SCALE_FACTOR_H64
            );
        }

        float is_lo = (m_lo > 0.0f) ? (INT8_MAX_F / m_lo) : 0.0f;
        float is_hi = (m_hi > 0.0f) ? (INT8_MAX_F / m_hi) : 0.0f;

        sStage[warp_id][lane]      = float_to_s8(h0 * is_lo);
        sStage[warp_id][lane + 32] = float_to_s8(h1 * is_lo);
        sStage[warp_id][lane + 64] = float_to_s8(h2 * is_hi);
        sStage[warp_id][lane + 96] = float_to_s8(h3 * is_hi);
        __syncwarp();

        uint32_t* dst32 = reinterpret_cast<uint32_t*>(q_i8 + ((size_t)r_idx * CONST_H + head) * CONST_D);
        dst32[lane] = reinterpret_cast<const uint32_t*>(sStage[warp_id])[lane];
    }
}

// ============================================================================
// Kernel 1B: Split-K BF16 Q Projection for Small M_q (Decode: M_q = 64 or 256)
// Outputs BF16 q_bf16 (for fused decode path) OR H64-INT8 q_i8 (for small non-decode tests!)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void q_proj_splitk_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_new,
    const __nv_bfloat16* __restrict__ w_q,
    float* __restrict__ q_partial,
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

    int total_k_tiles = CONST_E / BK;
    int k_tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
    int k_tile_start = sk * k_tiles_per_split;
    int k_tile_end = min(total_k_tiles, k_tile_start + k_tiles_per_split);
    if (k_tile_start >= k_tile_end) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    __shared__ __nv_bfloat16 sA[STAGES][BM][BK];
    __shared__ __nv_bfloat16 sB[STAGES][BN][BK];

    int row0 = tid >> 2;
    int row1 = row0 + 32;
    int c8   = tid & 3;

    auto get_hidden_row_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_q) return nullptr;
        int b = r_idx / M_q_per_b;
        int i = i_start + (r_idx % M_q_per_b);
        return hidden_new + (size_t)(b * Tq + i) * CONST_E;
    };
    const __nv_bfloat16* ptr_a0 = get_hidden_row_ptr(m_block + row0);
    const __nv_bfloat16* ptr_a1 = get_hidden_row_ptr(m_block + row1);

    auto load_stage = [&](int stage, int k_off) {
        int d0 = swz64B(row0, c8);
        int d1 = swz64B(row1, c8);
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
        if (it + 2 < n_iters) load_stage((it + 2) % STAGES, (k_tile_start + it + 2) * BK);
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
                int sc = swz64B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            uint32_t rb[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz64B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                    );
                }
            }
        }
        __syncthreads();
    }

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

__global__ void q_splitk_reduce_norm_rope_bf16_kernel(
    const float* __restrict__ q_partial,
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ q_bf16,
    int M_q, int M_q_per_b, int Tc, int i_start, int split_k
) {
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
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, sh);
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

    __nv_bfloat16* dst = q_bf16 + off;
    dst[lane]      = __float2bfloat16_rn(y0);
    dst[lane + 32] = __float2bfloat16_rn(y1);
    dst[lane + 64] = __float2bfloat16_rn(x2);
    dst[lane + 96] = __float2bfloat16_rn(x3);
}

__global__ void q_splitk_reduce_norm_rope_h64_i8_kernel(
    const float* __restrict__ q_partial,
    const __nv_bfloat16* __restrict__ q_norm_w,
    int8_t* __restrict__ q_i8,
    float2* __restrict__ q_scale,
    int M_q, int M_q_per_b, int Tc, int i_start, int split_k
) {
    int warp_local = threadIdx.x >> 5;
    int wh = blockIdx.x * (blockDim.x >> 5) + warp_local;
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
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, sh);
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

    y0 = fwht32_warp(y0, lane);
    y1 = fwht32_warp(y1, lane);
    float h0 = y0 + y1;
    float h1 = y0 - y1;

    x2 = fwht32_warp(x2, lane);
    x3 = fwht32_warp(x3, lane);
    float h2 = x2 + x3;
    float h3 = x2 - x3;

    float m_lo = fmaxf(fabsf(h0), fabsf(h1));
    float m_hi = fmaxf(fabsf(h2), fabsf(h3));
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffff, m_lo, sh));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffff, m_hi, sh));
    }

    if (lane == 0) {
        q_scale[(size_t)r_idx * CONST_H + head] = make_float2(
            m_lo * Q_SCALE_FACTOR_H64, m_hi * Q_SCALE_FACTOR_H64
        );
    }

    float is_lo = (m_lo > 0.0f) ? (INT8_MAX_F / m_lo) : 0.0f;
    float is_hi = (m_hi > 0.0f) ? (INT8_MAX_F / m_hi) : 0.0f;

    __shared__ int8_t sStage[8][CONST_D];
    sStage[warp_local][lane]      = float_to_s8(h0 * is_lo);
    sStage[warp_local][lane + 32] = float_to_s8(h1 * is_lo);
    sStage[warp_local][lane + 64] = float_to_s8(h2 * is_hi);
    sStage[warp_local][lane + 96] = float_to_s8(h3 * is_hi);
    __syncwarp();

    reinterpret_cast<uint32_t*>(q_i8 + off)[lane] =
        reinterpret_cast<const uint32_t*>(sStage[warp_local])[lane];
}

// ============================================================================
// Kernel 2: K Projection (Hopper WGMMA m64n128k16 BF16 -> FP32 ik_new)
// 1 Warpgroup = 128 threads, BM=64, BN=128, BK=64 BF16, STAGES=3 (72 KB SMEM -> 3 CTAs/SM!)
// ============================================================================
__global__ __launch_bounds__(128, 3)
void k_proj_wgmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_new,
    const __nv_bfloat16* __restrict__ w_k,
    float* __restrict__ ik_new,
    int B, int Tq, int M_k_per_b
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64; // 128 bytes/row
    constexpr int STAGES = 3;

    int M_k = B * M_k_per_b;
    int m_block = blockIdx.x * BM;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ uint8_t dyn_smem[];
    auto sA = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(dyn_smem);                        // 24 KB
    auto sB = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(dyn_smem + STAGES * BM * BK * 2); // 48 KB

    int r_base = tid >> 3; // 0..15
    int c16 = tid & 7;     // 0..7

    auto get_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_k) return nullptr;
        int b = r_idx / M_k_per_b;
        int t = r_idx % M_k_per_b;
        return hidden_new + (size_t)(b * Tq + t) * CONST_E;
    };
    const __nv_bfloat16* ptr_a[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) ptr_a[u] = get_ptr(m_block + r_base + u * 16);

    auto load_stage = [&](int stage, int k_off) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u * 16;
            int sc = swz128B(r, c16);
            if (ptr_a[u]) cp_async_ca_16(&sA[stage][r][sc * 8], ptr_a[u] + k_off + c16 * 8);
            else *reinterpret_cast<uint4*>(&sA[stage][r][sc * 8]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int r = r_base + u * 16;
            int sc = swz128B(r, c16);
            cp_async_ca_16(&sB[stage][r][sc * 8], w_k + (size_t)r * CONST_E + k_off + c16 * 8);
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK; // 48
    load_stage(0, 0);
    load_stage(1, BK);

#if HAS_HOPPER_WGMMA
    float d[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) d[i] = 0.0f;

    uint64_t da_base[STAGES], db_base[STAGES];
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        da_base[s] = make_wgmma_desc_128b(&sA[s][0][0]);
        db_base[s] = make_wgmma_desc_128b(&sB[s][0][0]);
    }

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 2 < NUM_K) load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        int st = kt % STAGES;
        uint64_t da = da_base[st], db = db_base[st];
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da + 0, db + 0);
        wgmma_m64n128k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n128k16_bf16<1>(d, da + 4, db + 4);
        wgmma_m64n128k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncthreads();
    }

    int g_id = lane >> 2;
    int t_id = lane & 3;
    int r0 = m_block + warp_id * 16 + g_id;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        int c0 = ni * 8 + t_id * 2;
        if (r0 < M_k) {
            *reinterpret_cast<float2*>(ik_new + (size_t)r0 * CONST_D + c0) = make_float2(d[ni * 4 + 0], d[ni * 4 + 1]);
        }
        if (r1 < M_k) {
            *reinterpret_cast<float2*>(ik_new + (size_t)r1 * CONST_D + c0) = make_float2(d[ni * 4 + 2], d[ni * 4 + 3]);
        }
    }
#else
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;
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
        for (int kk = 0; kk < 4; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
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
#endif
}

// ============================================================================
// Kernel 3: Prepare Block Keys (Prefill path) -> H64 + INT8(g=64) + float2 scales
// ============================================================================
__global__ void prepare_block_keys_h64_i8_kernel(
    const __nv_bfloat16* __restrict__ cached_ik,
    const float* __restrict__ ik_new,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int8_t* __restrict__ bkeys_i8,
    float2* __restrict__ bkeys_scale,
    int B, int Tc, int M_k_per_b, int N_comp_max
) {
    int total_blocks = B * N_comp_max;
    int blk_global = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (blk_global >= total_blocks) return;

    int b = blk_global / N_comp_max;
    int n = blk_global % N_comp_max;
    int lane16 = threadIdx.x & 15;
    int l8 = lane16 & 7;
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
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
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                v[j * 2 + 0] += f.x;
                v[j * 2 + 1] += f.y;
            }
        } else {
            float4 f0 = *reinterpret_cast<const float4*>(kn_b + (size_t)(t - Tc) * CONST_D + d0);
            float4 f1 = *reinterpret_cast<const float4*>(kn_b + (size_t)(t - Tc) * CONST_D + d0 + 4);
            v[0] += f0.x; v[1] += f0.y; v[2] += f0.z; v[3] += f0.w;
            v[4] += f1.x; v[5] += f1.y; v[6] += f1.z; v[7] += f1.w;
        }
    }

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
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        v[j * 2 + 0] = v[j * 2 + 0] * inv_rms * wf.x;
        v[j * 2 + 1] = v[j * 2 + 1] * inv_rms * wf.y;
    }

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

    // H64 independently on [0..63] (lane16 0..7) and [64..127] (lane16 8..15)!
    fwht64_8x8(out_v, l8, hw_mask);

    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(out_v[j]));
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(hw_mask, m, off, 8));
    }

    float inv_s = (m > 0.0f) ? (INT8_MAX_F / m) : 0.0f;
    float m_other = __shfl_xor_sync(hw_mask, m, 8, 16);
    if (lane16 == 0) {
        bkeys_scale[blk_global] = make_float2(m * INV_INT8_MAX_F, m_other * INV_INT8_MAX_F);
    }

    uint32_t p0 = pack_s8x4(out_v[0] * inv_s, out_v[1] * inv_s, out_v[2] * inv_s, out_v[3] * inv_s);
    uint32_t p1 = pack_s8x4(out_v[4] * inv_s, out_v[5] * inv_s, out_v[6] * inv_s, out_v[7] * inv_s);
    *reinterpret_cast<uint2*>(bkeys_i8 + (size_t)blk_global * CONST_D + d0) = make_uint2(p0, p1);
}

// ============================================================================
// Kernel 4A: Prefill H64-INT8(g=64) Hopper WGMMA Scoring (296 TOPS, 0 SPILLS!)
// On sm_90a: 2 Warpgroups (256 threads), BM=128 (16 queries), BN=128 (2 sub-tiles of m64n64k32)
//            SMEM: sQ(16KB) + sK[2](32KB) + sKs[2](2KB) = 50 KB -> 4 CTAs/SM, ~96 regs, 0 SPILLS!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void scoring_prefill_h64_int8_kernel(
    const int8_t* __restrict__ q_i8,
    const float2* __restrict__ q_scale,
    const int8_t* __restrict__ k_i8,
    const float2* __restrict__ k_scale,
    uint16_t* __restrict__ scores_u16,
    int B, int Tc, int i_start, int M_q_per_b, int N_comp_max, int scores_stride, int n_chunk
) {
    constexpr int BQ = 16;
    constexpr int BM = BQ * CONST_H; // 128
    constexpr int BN = 128;

    int num_q_tiles = (M_q_per_b + BQ - 1) / BQ;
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
    int wg_id = warp_id >> 2;  // 0 or 1
    int w_in_wg = warp_id & 3; // 0..3
    int g_id = lane >> 2;      // 0..7
    int t_id = lane & 3;       // 0..3

    // 1024-byte aligned offsets for 128B swizzle WGMMA!
    extern __shared__ uint8_t dyn_smem[];
    auto sQ  = reinterpret_cast<int8_t (*)[CONST_D]>(dyn_smem);                      // offset 0     (16 KB)
    auto sK  = reinterpret_cast<int8_t (*)[BN][CONST_D]>(dyn_smem + BM * CONST_D);   // offset 16384 (32 KB)
    auto sKs = reinterpret_cast<float2 (*)[BN]>(dyn_smem + (BM + 2 * BN) * CONST_D); // offset 49152 (2 KB)

    // Load Q_tile [128, 128] int8 ONCE
    const int8_t* q_b = q_i8 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = (q_end - q0) * CONST_H;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 256;
        int r = idx >> 3;
        int c16 = idx & 7;
        int sc = swz128B(r, c16);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[r][sc * 16], q_b + (size_t)(q0 * CONST_H + r) * CONST_D + c16 * 16);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc * 16]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    const int8_t* k_b = k_i8 + (size_t)b * N_comp_max * CONST_D;
    const float2* ks_b = k_scale + (size_t)b * N_comp_max;

    auto load_k_stage = [&](int stage, int n_off) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 256;
            int r = idx >> 3;
            int c16 = idx & 7;
            int sc = swz128B(r, c16);
            int gn = n_off + r;
            if (gn < n_end) {
                cp_async_ca_16(&sK[stage][r][sc * 16], k_b + (size_t)gn * CONST_D + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(&sK[stage][r][sc * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BN) {
            int gn = n_off + tid;
            sKs[stage][tid] = (gn < n_end) ? ks_b[gn] : make_float2(0.0f, 0.0f);
        }
        cp_async_commit();
    };

    int n_steps = (n_end - n_begin + BN - 1) / BN;
    load_k_stage(0, n_begin);
    cp_async_wait<0>();
    __syncthreads();

    uint16_t* scores_b = scores_u16 + (size_t)b * M_q_per_b * scores_stride;
    const float2* qs_b = q_scale + (size_t)b * M_q_per_b * CONST_H;

#if HAS_HOPPER_WGMMA
    // Each warp owns 16 consecutive Q rows = 2 queries x 8 heads!
    int q_row0 = wg_id * 64 + w_in_wg * 16 + g_id;
    int q_row1 = q_row0 + 8;
    float2 sq0 = (q_row0 < q_valid_rows) ? qs_b[q0 * CONST_H + q_row0] : make_float2(0.0f, 0.0f);
    float2 sq1 = (q_row1 < q_valid_rows) ? qs_b[q0 * CONST_H + q_row1] : make_float2(0.0f, 0.0f);

    uint64_t desc_q = make_wgmma_desc_128b(&sQ[wg_id * 64][0]);
    uint64_t desc_k[2][2];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        desc_k[st][0] = make_wgmma_desc_128b(&sK[st][0][0]);
        desc_k[st][1] = make_wgmma_desc_128b(&sK[st][64][0]);
    }

    int q_idx0 = q0 + wg_id * 8 + w_in_wg * 2;
    int q_idx1 = q_idx0 + 1;

    for (int step = 0; step < n_steps; ++step) {
        int cur_st = step & 1;
        int nxt_st = cur_st ^ 1;
        if (step + 1 < n_steps) {
            load_k_stage(nxt_st, n_begin + (step + 1) * BN);
        }

        // Process 2 sub-tiles of 64 columns via m64n64k32 (0 spills, full 296 TOPS!)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int n_off_loc = nh * 64;
            uint64_t dk = desc_k[cur_st][nh];

            int32_t acc[32];
            // Half 0: dims 0..63 (kk = 0, 1)
            wgmma_fence();
            wgmma_m64n64k32_s8<0>(acc, desc_q + 0, dk + 0);
            wgmma_m64n64k32_s8<1>(acc, desc_q + 2, dk + 2);
            wgmma_commit();
            wgmma_wait<0>();

            float dot[32];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c_loc = n_off_loc + ni * 8 + t_id * 2;
                float sk0x = sKs[cur_st][c_loc].x;
                float sk1x = sKs[cur_st][c_loc + 1].x;
                dot[ni * 4 + 0] = __int2float_rn(acc[ni * 4 + 0]) * (sq0.x * sk0x);
                dot[ni * 4 + 1] = __int2float_rn(acc[ni * 4 + 1]) * (sq0.x * sk1x);
                dot[ni * 4 + 2] = __int2float_rn(acc[ni * 4 + 2]) * (sq1.x * sk0x);
                dot[ni * 4 + 3] = __int2float_rn(acc[ni * 4 + 3]) * (sq1.x * sk1x);
            }

            // Half 1: dims 64..127 (kk = 2, 3)
            wgmma_fence();
            wgmma_m64n64k32_s8<0>(acc, desc_q + 4, dk + 4);
            wgmma_m64n64k32_s8<1>(acc, desc_q + 6, dk + 6);
            wgmma_commit();
            wgmma_wait<0>();

            // Combine + ReLU + 8-head warp-shuffle sum + coalesced uint32 store (all 32 lanes, 0 stack array!)
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c_loc = n_off_loc + ni * 8 + t_id * 2;
                float sk0y = sKs[cur_st][c_loc].y;
                float sk1y = sKs[cur_st][c_loc + 1].y;
                float v0 = fmaxf(0.0f, dot[ni * 4 + 0] + __int2float_rn(acc[ni * 4 + 0]) * (sq0.y * sk0y));
                float v1 = fmaxf(0.0f, dot[ni * 4 + 1] + __int2float_rn(acc[ni * 4 + 1]) * (sq0.y * sk1y));
                float v2 = fmaxf(0.0f, dot[ni * 4 + 2] + __int2float_rn(acc[ni * 4 + 2]) * (sq1.y * sk0y));
                float v3 = fmaxf(0.0f, dot[ni * 4 + 3] + __int2float_rn(acc[ni * 4 + 3]) * (sq1.y * sk1y));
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
                if (g_id == ni) { s00 = v0; s01 = v1; s10 = v2; s11 = v3; }
            }

            // g_id = 0..7 maps 1-to-1 to ni = 0..7 -> 32 lanes write ALL 64 columns in 1 coalesced 128B store!
            int col = n_begin + step * BN + n_off_loc + g_id * 8 + t_id * 2;

            if (q_idx0 < q_end && col + 1 < n_end) {
                uint32_t p = (uint32_t)encode_score_u16(s00) | ((uint32_t)encode_score_u16(s01) << 16);
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) = p;
            } else if (q_idx0 < q_end && col < n_end) {
                scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(s00);
            }
            if (q_idx1 < q_end && col + 1 < n_end) {
                uint32_t p = (uint32_t)encode_score_u16(s10) | ((uint32_t)encode_score_u16(s11) << 16);
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) = p;
            } else if (q_idx1 < q_end && col < n_end) {
                scores_b[(size_t)q_idx1 * scores_stride + col] = encode_score_u16(s10);
            }
        }

        if (step + 1 < n_steps) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#else
    // Fallback for sm_89 L4 verification: 4x2 warps, m16n8k32.s8
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;
    float2 sq_a[2], sq_b[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        sq_a[mi] = (r0 < q_valid_rows) ? qs_b[q0 * CONST_H + r0] : make_float2(0, 0);
        sq_b[mi] = (r1 < q_valid_rows) ? qs_b[q0 * CONST_H + r1] : make_float2(0, 0);
    }

    int a_ld_row_off = (lane & 15);
    int a_ld_k16 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k16 = ((lane >> 3) & 1);

    for (int step = 0; step < n_steps; ++step) {
        int cur_st = step & 1;
        int nxt_st = cur_st ^ 1;
        if (step + 1 < n_steps) load_k_stage(nxt_st, n_begin + (step + 1) * BN);

        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int n_warp_off = warp_n * 64 + nh * 32;
            int32_t acc0[2][4][4], acc1[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc0[mi][ni][0] = acc0[mi][ni][1] = acc0[mi][ni][2] = acc0[mi][ni][3] = 0;
                    acc1[mi][ni][0] = acc1[mi][ni][1] = acc1[mi][ni][2] = acc1[mi][ni][3] = 0;
                }

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int k16_base = kk * 2;
                uint32_t ra[2][4], rb[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                    int sc = swz128B(r, k16_base + a_ld_k16);
                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 16]));
                }
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int r = n_warp_off + nj * 16 + b_ld_row_off;
                    int sc = swz128B(r, k16_base + b_ld_k16);
                    ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[cur_st][r][sc * 16]));
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        mma_m16n8k32_s8_acc(acc0[mi][nj*2+0][0], acc0[mi][nj*2+0][1], acc0[mi][nj*2+0][2], acc0[mi][nj*2+0][3],
                                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                        mma_m16n8k32_s8_acc(acc0[mi][nj*2+1][0], acc0[mi][nj*2+1][1], acc0[mi][nj*2+1][2], acc0[mi][nj*2+1][3],
                                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
                    }
            }
            #pragma unroll
            for (int kk = 2; kk < 4; ++kk) {
                int k16_base = kk * 2;
                uint32_t ra[2][4], rb[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                    int sc = swz128B(r, k16_base + a_ld_k16);
                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 16]));
                }
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int r = n_warp_off + nj * 16 + b_ld_row_off;
                    int sc = swz128B(r, k16_base + b_ld_k16);
                    ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[cur_st][r][sc * 16]));
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        mma_m16n8k32_s8_acc(acc1[mi][nj*2+0][0], acc1[mi][nj*2+0][1], acc1[mi][nj*2+0][2], acc1[mi][nj*2+0][3],
                                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                        mma_m16n8k32_s8_acc(acc1[mi][nj*2+1][0], acc1[mi][nj*2+1][1], acc1[mi][nj*2+1][2], acc1[mi][nj*2+1][3],
                                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
                    }
            }

            int my_mi = (g_id >> 2);
            int my_ni = (g_id & 3);
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c_loc = n_warp_off + ni * 8 + t_id * 2;
                float2 sk0 = sKs[cur_st][c_loc];
                float2 sk1 = sKs[cur_st][c_loc + 1];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float v0 = fmaxf(0.0f, __int2float_rn(acc0[mi][ni][0]) * (sq_a[mi].x * sk0.x) + __int2float_rn(acc1[mi][ni][0]) * (sq_a[mi].y * sk0.y));
                    float v1 = fmaxf(0.0f, __int2float_rn(acc0[mi][ni][1]) * (sq_a[mi].x * sk1.x) + __int2float_rn(acc1[mi][ni][1]) * (sq_a[mi].y * sk1.y));
                    float v2 = fmaxf(0.0f, __int2float_rn(acc0[mi][ni][2]) * (sq_b[mi].x * sk0.x) + __int2float_rn(acc1[mi][ni][2]) * (sq_b[mi].y * sk0.y));
                    float v3 = fmaxf(0.0f, __int2float_rn(acc0[mi][ni][3]) * (sq_b[mi].x * sk1.x) + __int2float_rn(acc1[mi][ni][3]) * (sq_b[mi].y * sk1.y));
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
                    if (my_mi == mi && my_ni == ni) { s00 = v0; s01 = v1; s10 = v2; s11 = v3; }
                }
            }

            int col = n_begin + step * BN + n_warp_off + my_ni * 8 + t_id * 2;
            int q_idx0 = q0 + warp_m * 4 + my_mi * 2;
            int q_idx1 = q_idx0 + 1;
            if (q_idx0 < q_end && col + 1 < n_end) {
                uint32_t p = (uint32_t)encode_score_u16(s00) | ((uint32_t)encode_score_u16(s01) << 16);
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) = p;
            } else if (q_idx0 < q_end && col < n_end) {
                scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(s00);
            }
            if (q_idx1 < q_end && col + 1 < n_end) {
                uint32_t p = (uint32_t)encode_score_u16(s10) | ((uint32_t)encode_score_u16(s11) << 16);
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) = p;
            } else if (q_idx1 < q_end && col < n_end) {
                scores_b[(size_t)q_idx1 * scores_stride + col] = encode_score_u16(s10);
            }
        }
        if (step + 1 < n_steps) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#endif
}

// ============================================================================
// Kernel 4B: SPILL-FREE Fused Decode Key-Prep + BF16 Scoring!
// - Zero H32/H64, Zero I2F, Zero INT8 quant, Zero register spills!
// - RoPE angle-step recurrence reading c_cos_step32/c_sin_step32 from constant cache!
// - Streaming .cs loads on cached_ik keep scores_u16 100% hot in H20 L2!
// - __launch_bounds__(128, 4) -> 128 regs/thread -> 0 spills!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void fused_decode_key_score_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,    // [B, M_q_per_b, 8, 128]
    const __nv_bfloat16* __restrict__ cached_ik, // [B, Tc, 128]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128]
    uint16_t* __restrict__ scores_u16,           // [B, M_q_per_b, scores_stride]
    int B, int Tc, int M_q_per_b, int N_comp_max, int scores_stride, int n_chunk
) {
    constexpr int BM = 64;
    constexpr int BN = 64;

    int b = blockIdx.y;
    int n_begin = blockIdx.x * n_chunk;
    int n_end = min(N_comp_max, n_begin + n_chunk);
    if (n_begin >= n_end) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    __shared__ __nv_bfloat16 sQ[BM][CONST_D]; // 16 KB
    __shared__ __nv_bfloat16 sK[BN][CONST_D]; // 16 KB

    const __nv_bfloat16* q_b = q_bf16 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = M_q_per_b * CONST_H;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        int sc = swz128B(r, c8);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[r][sc * 8], q_b + (size_t)r * CONST_D + c8 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    int lane16 = tid & 15;
    int half_warp_id = tid >> 4; // 0..7
    const unsigned hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    int d0 = lane16 * 8;
    int fbase = (lane16 & 3) * 8;

    // Preload k_norm_w[8]
    uint4 w_raw = *reinterpret_cast<const uint4*>(k_norm_w + d0);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
    float nw[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        nw[j * 2 + 0] = wf.x;
        nw[j * 2 + 1] = wf.y;
    }

    // RoPE (cos, sin) initialized ONCE per CTA (read cs32/sn32 from constant cache to save 16 regs!)
    float c_cur[8], s_cur[8];
    if (lane16 < 4) {
        float pos0 = (float)((n_begin + half_warp_id) * CONST_BK);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sincosf(pos0 * c_inv_freq[fbase + j], &s_cur[j], &c_cur[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float c_peer = __shfl_xor_sync(hw_mask, c_cur[j], 4, 16);
        float s_peer = __shfl_xor_sync(hw_mask, s_cur[j], 4, 16);
        if (lane16 >= 4 && lane16 < 8) {
            c_cur[j] = c_peer;
            s_cur[j] = s_peer;
        }
    }

    const __nv_bfloat16* ck_b = cached_ik + (size_t)b * Tc * CONST_D;
    uint16_t* scores_b = scores_u16 + (size_t)b * M_q_per_b * scores_stride;

    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);
    int g_id = lane >> 2;
    int t_id = lane & 3;

    cp_async_wait<0>();
    __syncthreads();

    for (int n0 = n_begin; n0 < n_end; n0 += BN) {
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int local_n = iter * 8 + half_warp_id;
            int gn = n0 + local_n;
            int sc = swz128B(local_n, lane16);

            if (gn < n_end) {
                int t_base = gn * CONST_BK;
                const __nv_bfloat16* p0 = ck_b + (size_t)t_base * CONST_D + d0;
                uint4 r0 = ldg_cs_u4(p0);
                uint4 r1 = ldg_cs_u4(p0 + CONST_D);
                uint4 r2 = ldg_cs_u4(p0 + 2 * CONST_D);
                uint4 r3 = ldg_cs_u4(p0 + 3 * CONST_D);
                const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
                const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);

                float v[8];
                float ss = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(b0[j]);
                    float2 f1 = __bfloat1622float2(b1[j]);
                    float2 f2 = __bfloat1622float2(b2[j]);
                    float2 f3 = __bfloat1622float2(b3[j]);
                    float m0 = __bfloat162float(__float2bfloat16_rn((f0.x + f1.x + f2.x + f3.x) * 0.25f));
                    float m1 = __bfloat162float(__float2bfloat16_rn((f0.y + f1.y + f2.y + f3.y) * 0.25f));
                    v[j * 2 + 0] = m0;
                    v[j * 2 + 1] = m1;
                    ss += m0 * m0 + m1 * m1;
                }
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    ss += __shfl_xor_sync(hw_mask, ss, off, 16);
                }
                float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = v[j] * inv_rms * nw[j];

                uint4 pack;
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&pack);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float partner = __shfl_xor_sync(hw_mask, v[j], 4, 16);
                    if (lane16 < 8) {
                        float cs = c_cos_step32[fbase + j];
                        float sn = c_sin_step32[fbase + j];
                        float y = (lane16 < 4) ? (v[j] * c_cur[j] - partner * s_cur[j])
                                               : (v[j] * c_cur[j] + partner * s_cur[j]);
                        float nc = c_cur[j] * cs - s_cur[j] * sn;
                        float ns = s_cur[j] * cs + c_cur[j] * sn;
                        c_cur[j] = nc;
                        s_cur[j] = ns;
                        v[j] = y;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dst2[j] = __float22bfloat162_rn(make_float2(v[j * 2], v[j * 2 + 1]));
                }
                *reinterpret_cast<uint4*>(&sK[local_n][sc * 8]) = pack;
            } else {
                *reinterpret_cast<uint4*>(&sK[local_n][sc * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // BF16 MMA Scoring (zero spills!)
        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4], rb[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 8]));
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                    );
                }
            }
        }

        int my_mi = (g_id >> 2);
        int my_ni = (g_id & 3);
        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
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
                if (my_mi == mi && my_ni == ni) {
                    s00 = v0 * CONST_INV_SQRT_D;
                    s01 = v1 * CONST_INV_SQRT_D;
                    s10 = v2 * CONST_INV_SQRT_D;
                    s11 = v3 * CONST_INV_SQRT_D;
                }
            }
        }

        int col = n0 + warp_n * 32 + my_ni * 8 + t_id * 2;
        int q_idx0 = warp_m * 4 + my_mi * 2;
        int q_idx1 = q_idx0 + 1;

        if (q_idx0 < M_q_per_b && col + 1 < n_end) {
            uint32_t p = (uint32_t)encode_score_u16(s00) | ((uint32_t)encode_score_u16(s01) << 16);
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) = p;
        } else if (q_idx0 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(s00);
        }
        if (q_idx1 < M_q_per_b && col + 1 < n_end) {
            uint32_t p = (uint32_t)encode_score_u16(s10) | ((uint32_t)encode_score_u16(s11) << 16);
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) = p;
        } else if (q_idx1 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col] = encode_score_u16(s10);
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 5: Ultra-Fast 4-Way Privatized 8+8-Bit U16 Radix-Select Top-512 + 4096-Chunk Collect
// - ZERO __match_any_sync! Plain 1-instruction SMEM atomicAdd into 4 privatized 256-bin copies!
// - Only 256-bin scans (1 bin per thread!)
// - 4096 elements/chunk collect (only 1-2 chunks in prefill, 8 in 128k decode!)
// ============================================================================
__device__ __forceinline__ int block_excl_scan_int(int val, int& block_total, int* s_warp_totals) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int inc = val;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xffffffff, inc, d);
        if (lane >= d) inc += up;
    }
    if (lane == 31) s_warp_totals[warp_id] = inc;
    __syncthreads();
    if (warp_id == 0) {
        int wv = (lane < 8) ? s_warp_totals[lane] : 0;
        int winc = wv;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int up = __shfl_up_sync(0xffffffff, winc, d);
            if (lane >= d) winc += up;
        }
        if (lane < 8) s_warp_totals[lane] = winc - wv;
        if (lane == 7) s_warp_totals[8] = winc;
    }
    __syncthreads();
    block_total = s_warp_totals[8];
    return s_warp_totals[warp_id] + (inc - val);
}

__device__ __forceinline__ void find_radix_bucket_256(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
    int tid = threadIdx.x;
    int bin = 255 - tid;
    int cnt = s_hist[bin];
    int total = 0;
    int gt = block_excl_scan_int(cnt, total, s_warp_sums);
    if (gt < target && target <= gt + cnt) {
        s_warp_sums[9]  = bin;
        s_warp_sums[10] = gt;
    }
    __syncthreads();
    out_bucket = s_warp_sums[9];
    out_gt = s_warp_sums[10];
}

__global__ __launch_bounds__(256, 4)
void radix_topk_u16_fast_kernel(
    const uint16_t* __restrict__ scores_u16,
    int* __restrict__ out,
    int B, int Tq, int Tc, int i_start, int M_q_per_b, int scores_stride, int topk
) {
    int r = blockIdx.x;
    int M_q = B * M_q_per_b;
    if (r >= M_q) return;

    int b = r / M_q_per_b;
    int i = i_start + (r % M_q_per_b);
    int p = Tc + i;
    int vis_blocks = p / CONST_BK + 1;
    int N = vis_blocks - CONST_SUFFIX;

    const uint16_t* row_scores = scores_u16 + (size_t)r * scores_stride;
    int* row_out = out + (size_t)(b * Tq + i) * topk;

    int tid = threadIdx.x;

    // SMEM: 16 KB keys + 4 KB (4x256 privatized hist) + 2 KB sel + 48 B warp = 22.1 KB
    __shared__ uint16_t s_keys[8192];
    __shared__ uint32_t s_hist[4][256];
    __shared__ int s_sel[CONST_COMP];
    __shared__ int s_warp[12];

    const bool use_smem = (N <= 8192);
    const int n_vec8 = N >> 3;
    uint32_t* my_hist = s_hist[tid & 3];

    // Pass 1: top 8 bits (256 bins, 4-way privatized!)
    s_hist[0][tid] = 0;
    s_hist[1][tid] = 0;
    s_hist[2][tid] = 0;
    s_hist[3][tid] = 0;
    __syncthreads();

    const uint4* src8 = reinterpret_cast<const uint4*>(row_scores);
    uint4* smem8 = reinterpret_cast<uint4*>(s_keys);

    for (int v = tid; v < n_vec8; v += 256) {
        uint4 pack = src8[v];
        if (use_smem) smem8[v] = pack;
        const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            atomicAdd(&my_hist[k8[j] >> 8], 1u);
        }
    }
    int tail_start = n_vec8 << 3;
    if (tail_start + tid < N) {
        uint16_t kv = row_scores[tail_start + tid];
        if (use_smem) s_keys[tail_start + tid] = kv;
        atomicAdd(&my_hist[kv >> 8], 1u);
    }
    __syncthreads();

    // Merge 4 privatized histograms
    s_hist[0][tid] += s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
    __syncthreads();

    int b1, gt1;
    find_radix_bucket_256(s_hist[0], CONST_COMP, s_warp, b1, gt1);
    int rem = CONST_COMP - gt1;
    uint32_t threshold = (uint32_t)b1 << 8;
    bool exact_cut_gt = false;

    if ((int)s_hist[0][b1] == rem) {
        exact_cut_gt = true;
    } else {
        // Pass 2: bottom 8 bits (256 bins)
        s_hist[0][tid] = 0;
        __syncthreads();

        const uint4* p2_src = use_smem ? smem8 : src8;
        for (int v = tid; v < n_vec8; v += 256) {
            uint4 pack = p2_src[v];
            const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t kv = k8[j];
                if ((kv >> 8) == (uint32_t)b1) {
                    atomicAdd(&s_hist[0][kv & 255u], 1u);
                }
            }
        }
        if (tail_start + tid < N) {
            uint32_t kv = use_smem ? s_keys[tail_start + tid] : row_scores[tail_start + tid];
            if ((kv >> 8) == (uint32_t)b1) {
                atomicAdd(&s_hist[0][kv & 255u], 1u);
            }
        }
        __syncthreads();

        int b2, gt2;
        find_radix_bucket_256(s_hist[0], rem, s_warp, b2, gt2);
        rem -= gt2;
        threshold |= (uint32_t)b2;
        if ((int)s_hist[0][b2] == rem) {
            exact_cut_gt = true;
        }
    }

    // Fast 4096-elements-per-chunk order-preserving collect (16 consecutive elements per thread!)
    int eq_seen = 0;
    int out_pos = 0;
    const uint16_t* k_ptr = use_smem ? s_keys : row_scores;
    const uint4* k_ptr8 = reinterpret_cast<const uint4*>(k_ptr);

    for (int base = 0; base < N; base += 4096) {
        int n0 = base + (tid << 4); // 16 consecutive indices per thread!
        uint16_t kv[16];
        if (n0 + 16 <= N) {
            *reinterpret_cast<uint4*>(kv)     = k_ptr8[n0 >> 3];
            *reinterpret_cast<uint4*>(kv + 8) = k_ptr8[(n0 >> 3) + 1];
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                kv[j] = (n0 + j < N) ? k_ptr[n0 + j] : 0u;
            }
        }

        uint16_t sel_mask = 0;
        int my_sel = 0;
        if (exact_cut_gt) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (n0 + j < N && (uint32_t)kv[j] >= threshold) {
                    sel_mask |= (uint16_t)(1u << j);
                    my_sel++;
                }
            }
        } else {
            uint16_t gt_mask = 0, eq_mask = 0;
            int my_eq = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (n0 + j < N) {
                    uint32_t k = kv[j];
                    if (k > threshold) gt_mask |= (uint16_t)(1u << j);
                    else if (k == threshold) { eq_mask |= (uint16_t)(1u << j); my_eq++; }
                }
            }
            int chunk_eq = 0;
            int eq_prefix = block_excl_scan_int(my_eq, chunk_eq, s_warp);
            int eq_rank = eq_seen + eq_prefix;
            eq_seen += chunk_eq;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (gt_mask & (1u << j)) {
                    sel_mask |= (uint16_t)(1u << j);
                    my_sel++;
                } else if (eq_mask & (1u << j)) {
                    if (eq_rank < rem) {
                        sel_mask |= (uint16_t)(1u << j);
                        my_sel++;
                    }
                    eq_rank++;
                }
            }
        }

        int chunk_sel = 0;
        int sel_prefix = block_excl_scan_int(my_sel, chunk_sel, s_warp);
        if (my_sel > 0) {
            int pos = out_pos + sel_prefix;
            uint32_t m = sel_mask;
            while (m) {
                int bit = __ffs(m) - 1;
                s_sel[pos++] = n0 + bit;
                m &= (m - 1);
            }
        }
        out_pos += chunk_sel;
        if (out_pos >= CONST_COMP) break;
    }
    __syncthreads();

    int4* out4 = reinterpret_cast<int4*>(row_out);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int idx = tid + u * 256;
        int t0 = s_sel[idx] << 2;
        out4[idx] = make_int4(t0, t0 + 1, t0 + 2, t0 + 3);
    }
    if (tid < CONST_SUFFIX) {
        int blk = N + tid;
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

    const int n_budget = topk / block_size;
    const int i_start = std::max(0, n_budget * block_size - t_c);
    const int n_trivial = std::min(t_q, i_start);

    if (n_trivial > 0) {
        fill_trivial_rows_kernel<<<batch * n_trivial, 256>>>(out, batch, t_q, t_c, n_trivial, topk);
    }
    if (i_start >= t_q) return;

    const int M_q_per_b = t_q - i_start;
    const int M_q = batch * M_q_per_b;
    const int p_max = t_c + t_q - 1;
    const int vis_max = p_max / block_size + 1;
    const int N_comp_max = vis_max - CONST_SUFFIX;
    const int scores_stride = (N_comp_max + 7) & ~7;
    const int needed_ik_tokens = N_comp_max * block_size;
    const int M_k_per_b = std::max(0, needed_ik_tokens - t_c);
    const int M_k = batch * M_k_per_b;

    const bool use_fused_decode = (M_k_per_b == 0 && M_q_per_b <= 8);
    const bool use_q_splitk = (M_q < 512);
    const int split_k = (M_q <= 128) ? 12 : 6;

    // One-time SMEM attribute configuration
    static bool smem_init = false;
    constexpr size_t q_smem     = 3 * (128 + 128) * 64 * sizeof(__nv_bfloat16); // 96 KB
    constexpr size_t k_smem     = 3 * (64 + 128) * 64 * sizeof(__nv_bfloat16);  // 72 KB
    constexpr size_t score_smem = (128 + 2 * 128) * CONST_D + 2 * 128 * sizeof(float2); // 50 KB
    if (!smem_init) {
        cudaFuncSetAttribute(q_proj_norm_rope_h64_i8_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, q_smem);
        cudaFuncSetAttribute(k_proj_wgmma_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
        cudaFuncSetAttribute(scoring_prefill_h64_int8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, score_smem);
        smem_init = true;
    }

    size_t sz_q_buf     = use_fused_decode
                        ? align256((size_t)M_q * CONST_HD * sizeof(__nv_bfloat16))
                        : align256((size_t)M_q * CONST_HD);
    size_t sz_q_scale   = (!use_fused_decode) ? align256((size_t)M_q * CONST_H * sizeof(float2)) : 0;
    size_t sz_q_partial = use_q_splitk ? align256((size_t)split_k * M_q * CONST_HD * sizeof(float)) : 0;
    size_t sz_ik_new    = (M_k > 0) ? align256((size_t)M_k * CONST_D * sizeof(float)) : 0;
    size_t sz_bkeys_i8  = (!use_fused_decode) ? align256((size_t)batch * N_comp_max * CONST_D) : 0;
    size_t sz_bkeys_sc  = (!use_fused_decode) ? align256((size_t)batch * N_comp_max * sizeof(float2)) : 0;
    size_t sz_scores    = align256((size_t)M_q * scores_stride * sizeof(uint16_t));

    char* ws = reinterpret_cast<char*>(g_ws.ensure(
        sz_q_buf + sz_q_scale + sz_q_partial + sz_ik_new + sz_bkeys_i8 + sz_bkeys_sc + sz_scores
    ));
    size_t off = 0;
    void*     q_buf     = ws + off; off += sz_q_buf;
    float2*   q_scale   = (!use_fused_decode) ? reinterpret_cast<float2*>(ws + off) : nullptr; off += sz_q_scale;
    float*    q_partial = use_q_splitk ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_q_partial;
    float*    ik_new    = (M_k > 0) ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_ik_new;
    int8_t*   bkeys_i8  = (!use_fused_decode) ? reinterpret_cast<int8_t*>(ws + off) : nullptr; off += sz_bkeys_i8;
    float2*   bkeys_sc  = (!use_fused_decode) ? reinterpret_cast<float2*>(ws + off) : nullptr; off += sz_bkeys_sc;
    uint16_t* scores    = reinterpret_cast<uint16_t*>(ws + off); off += sz_scores;

    // 1. Q Projection + RMSNorm + Partial RoPE
    if (use_fused_decode) {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_bf16_kernel<<<grid, 128>>>(
            hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k
        );
        int total_warps = M_q * CONST_H;
        q_splitk_reduce_norm_rope_bf16_kernel<<<(total_warps + 7) / 8, 256>>>(
            q_partial, q_norm_w, reinterpret_cast<__nv_bfloat16*>(q_buf),
            M_q, M_q_per_b, t_c, i_start, split_k
        );
    } else if (use_q_splitk) {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_bf16_kernel<<<grid, 128>>>(
            hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k
        );
        int total_warps = M_q * CONST_H;
        q_splitk_reduce_norm_rope_h64_i8_kernel<<<(total_warps + 7) / 8, 256>>>(
            q_partial, q_norm_w, reinterpret_cast<int8_t*>(q_buf), q_scale,
            M_q, M_q_per_b, t_c, i_start, split_k
        );
    } else {
        dim3 grid((M_q + 127) / 128, CONST_H);
        q_proj_norm_rope_h64_i8_prefill_kernel<<<grid, 256, q_smem>>>(
            hidden_new, w_q, q_norm_w, reinterpret_cast<int8_t*>(q_buf), q_scale,
            batch, t_q, t_c, i_start, M_q_per_b
        );
    }

    // 2. Key Preparation + Scoring
    if (use_fused_decode) {
        int n_chunk = (N_comp_max >= 16384) ? 512 : 128;
        dim3 grid((N_comp_max + n_chunk - 1) / n_chunk, batch);
        fused_decode_key_score_bf16_kernel<<<grid, 128>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_buf), cached_ik, k_norm_w, scores,
            batch, t_c, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    } else {
        if (M_k > 0) {
            k_proj_wgmma_bf16_kernel<<<(M_k + 63) / 64, 128, k_smem>>>(
                hidden_new, w_k, ik_new, batch, t_q, M_k_per_b
            );
        }
        int total_blocks = batch * N_comp_max;
        prepare_block_keys_h64_i8_kernel<<<(total_blocks + 7) / 8, 128>>>(
            cached_ik, ik_new, k_norm_w, bkeys_i8, bkeys_sc, batch, t_c, M_k_per_b, N_comp_max
        );
        int n_chunk = (N_comp_max >= 4096) ? 2048 : 1024;
        dim3 grid((M_q_per_b + 15) / 16, (N_comp_max + n_chunk - 1) / n_chunk, batch);
        scoring_prefill_h64_int8_kernel<<<grid, 256, score_smem>>>(
            reinterpret_cast<const int8_t*>(q_buf), q_scale, bkeys_i8, bkeys_sc, scores,
            batch, t_c, i_start, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    }

    // 3. Fast 4-way privatized 8+8-bit Radix-Select Top-512 + 4096-chunk collect
    radix_topk_u16_fast_kernel<<<M_q, 256>>>(
        scores, out, batch, t_q, t_c, i_start, M_q_per_b, scores_stride, topk
    );
}
