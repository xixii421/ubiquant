#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

// ============================================================================
// ISA Block-Mean Indexer v4: Pure BF16 Hopper sm_90a WGMMA + Spill-Free Decode + Fast 8+8 TopK
// - Q Proj:  Hopper WGMMA m64n128k16 BF16 (BM=128, BN=128, BK=64, 128B swizzle, proxy fence)
//            + fused RMSNorm + Partial RoPE -> coalesced BF16 store
// - K Proj:  Hopper WGMMA m64n128k16 BF16 (BM=64, BN=128, BK=64, 128B swizzle, proxy fence)
// - Scoring: Hopper WGMMA m64n128k16 BF16 (BM=128 [16 queries], BN=128 [2-stage], 96 KB SMEM)
//            + in-register ReLU + 8-head warp-shuffle sum + encode_score_u16
// - Decode:  Spill-free fused Key-Prep + BF16 MMA + RoPE recurrence + .cs streaming loads
// - Top-K:   4-way privatized 8+8-bit radix (no __match_any_sync) + 4096-chunk collect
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
// PTX & Helper Primitives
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

__device__ __forceinline__ void fence_proxy_async_smem() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
#else
#define HAS_HOPPER_WGMMA 0
#endif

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
// Kernel 1A: Prefill BF16 WGMMA Q Projection + Fused RMSNorm + Partial RoPE -> BF16
// 2 Warpgroups (256 threads), BM=128, BN=128 (1 head), BK=64 BF16, STAGES=3 (96 KB SMEM)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void q_proj_norm_rope_bf16_wgmma_kernel(
    const __nv_bfloat16* __restrict__ hidden_new, // [B, Tq, 3072]
    const __nv_bfloat16* __restrict__ w_q,        // [1024, 3072]
    const __nv_bfloat16* __restrict__ q_norm_w,   // [128]
    __nv_bfloat16* __restrict__ q_bf16,           // [M_q, 8, 128]
    int B, int Tq, int Tc, int i_start, int M_q_per_b
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    int m_block = blockIdx.x * BM;
    int head = blockIdx.y;
    int n_block = head * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ uint8_t dyn_smem[];
    auto sA = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(dyn_smem);
    auto sB = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(dyn_smem + STAGES * BM * BK * 2);

    int r_base = tid >> 3;
    int c16 = tid & 7;

    auto get_hidden_row_ptr = [&](int r_idx) -> const __nv_bfloat16* {
        if (r_idx >= M_q) return nullptr;
        int b = r_idx / M_q_per_b;
        int i = i_start + (r_idx % M_q_per_b);
        return hidden_new + (size_t)(b * Tq + i) * CONST_E;
    };

    const __nv_bfloat16* ptr_a[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) ptr_a[u] = get_hidden_row_ptr(m_block + r_base + u * 32);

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
    int wg_id = warp_id >> 2;
    int w_in_wg = warp_id & 3;
    float d[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) d[i] = 0.0f;

    uint64_t desc_a_base[STAGES], desc_b_base[STAGES];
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
        fence_proxy_async_smem();

        int st = kt % STAGES;
        uint64_t da = desc_a_base[st], db = desc_b_base[st];
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da + 0, db + 0);
        wgmma_m64n128k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n128k16_bf16<1>(d, da + 4, db + 4);
        wgmma_m64n128k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncthreads();
    }

    auto sOut = reinterpret_cast<float (*)[132]>(dyn_smem);
    auto sStage = reinterpret_cast<__nv_bfloat16 (*)[CONST_D]>(dyn_smem + BM * 132 * sizeof(float));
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
            uint32_t ra[2][4], rb[4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k16_bf16(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                    mma_m16n8k16_bf16(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
                }
        }
        __syncthreads();
    }

    auto sOut = reinterpret_cast<float (*)[132]>(dyn_smem);
    auto sStage = reinterpret_cast<__nv_bfloat16 (*)[CONST_D]>(dyn_smem + BM * 132 * sizeof(float));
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

    // Fused RMSNorm + Partial RoPE -> coalesced 256-byte BF16 store!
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
        for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
        float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

        x0 = x0 * inv_rms * nw0;
        x1 = x1 * inv_rms * nw1;
        x2 = x2 * inv_rms * nw2;
        x3 = x3 * inv_rms * nw3;

        int pos = Tc + i_start + (r_idx % M_q_per_b);
        float s, c;
        sincosf((float)pos * inv_f, &s, &c);
        float y0 = x0 * c - x1 * s;
        float y1 = x1 * c + x0 * s;

        sStage[warp_id][lane]      = __float2bfloat16_rn(y0);
        sStage[warp_id][lane + 32] = __float2bfloat16_rn(y1);
        sStage[warp_id][lane + 64] = __float2bfloat16_rn(x2);
        sStage[warp_id][lane + 96] = __float2bfloat16_rn(x3);
        __syncwarp();

        // Coalesced 256-byte store (32 lanes x 8 bytes = 256 bytes!)
        uint2* dst2 = reinterpret_cast<uint2*>(q_bf16 + ((size_t)r_idx * CONST_H + head) * CONST_D);
        dst2[lane] = reinterpret_cast<const uint2*>(sStage[warp_id])[lane];
    }
}

// ============================================================================
// Kernel 1B: Split-K BF16 Q Projection for Small M_q (Decode: M_q = 64 or 256)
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
            uint32_t ra[2][4], rb[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz64B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz64B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                    mma_m16n8k16_bf16(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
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
            if (r0 < M_q) *reinterpret_cast<float2*>(dst_base + (size_t)r0 * CONST_HD + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            if (r1 < M_q) *reinterpret_cast<float2*>(dst_base + (size_t)r1 * CONST_HD + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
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

// ============================================================================
// Kernel 2: K Projection (Hopper WGMMA m64n128k16 BF16 -> FP32 ik_new)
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
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    int M_k = B * M_k_per_b;
    int m_block = blockIdx.x * BM;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ uint8_t dyn_smem[];
    auto sA = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(dyn_smem);
    auto sB = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(dyn_smem + STAGES * BM * BK * 2);

    int r_base = tid >> 3;
    int c16 = tid & 7;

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

    constexpr int NUM_K = CONST_E / BK;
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
        fence_proxy_async_smem();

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
        if (r0 < M_k) *reinterpret_cast<float2*>(ik_new + (size_t)r0 * CONST_D + c0) = make_float2(d[ni * 4 + 0], d[ni * 4 + 1]);
        if (r1 < M_k) *reinterpret_cast<float2*>(ik_new + (size_t)r1 * CONST_D + c0) = make_float2(d[ni * 4 + 2], d[ni * 4 + 3]);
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
            uint32_t ra[2][4], rb[4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k16_bf16(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                    mma_m16n8k16_bf16(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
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
            if (r0 < M_k) *reinterpret_cast<float2*>(ik_new + (size_t)r0 * CONST_D + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            if (r1 < M_k) *reinterpret_cast<float2*>(ik_new + (size_t)r1 * CONST_D + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
#endif
}

// ============================================================================
// Kernel 3: Prepare Block Keys (Prefill path) -> BF16
// ============================================================================
__global__ void prepare_block_keys_bf16_kernel(
    const __nv_bfloat16* __restrict__ cached_ik,
    const float* __restrict__ ik_new,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ bkeys_bf16,
    int B, int Tc, int M_k_per_b, int N_comp_max
) {
    int total_blocks = B * N_comp_max;
    int blk_global = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (blk_global >= total_blocks) return;

    int b = blk_global / N_comp_max;
    int n = blk_global % N_comp_max;
    int lane16 = threadIdx.x & 15;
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
    for (int off = 8; off >= 1; off >>= 1) ss += __shfl_xor_sync(hw_mask, ss, off, 16);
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

    uint4 pack;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&pack);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst2[j] = __float22bfloat162_rn(make_float2(out_v[j * 2], out_v[j * 2 + 1]));
    }
    *reinterpret_cast<uint4*>(bkeys_bf16 + (size_t)blk_global * CONST_D + d0) = pack;
}

// ============================================================================
// Kernel 4A: Prefill BF16 Hopper WGMMA Scoring (m64n128k16, 128B swizzle, 96 KB SMEM, 0 spills!)
// 2 Warpgroups (256 threads), BM=128 (16 queries), BN=128 (2-stage cp.async)
// sQ[2][128][64] (32 KB) + sK[2][2][128][64] (64 KB) = 96 KB -> 2 CTAs/SM (4 warpgroups/SM)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void scoring_prefill_bf16_wgmma_kernel(
    const __nv_bfloat16* __restrict__ q_bf16, // [B, M_q_per_b, 8, 128]
    const __nv_bfloat16* __restrict__ k_bf16, // [B, N_comp_max, 128]
    uint16_t* __restrict__ scores_u16,        // [B, M_q_per_b, scores_stride]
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
    int g_id = lane >> 2;
    int t_id = lane & 3;

    // All offsets exact multiples of 16384 (1024B aligned for 128B swizzle WGMMA!)
    extern __shared__ uint8_t dyn_smem[];
    auto sQ = reinterpret_cast<__nv_bfloat16 (*)[BM][64]>(dyn_smem);           // 2 * 16 KB = 32 KB
    auto sK = reinterpret_cast<__nv_bfloat16 (*)[2][BN][64]>(dyn_smem + 32768); // 2 * 32 KB = 64 KB

    // Load Q_tile [128, 128] BF16 -> sQ[half][r][swz128B(r, c16)*8] ONCE (2048 uint4s -> 8/thread)
    const __nv_bfloat16* q_b = q_bf16 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = (q_end - q0) * CONST_H;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 256;
        int r = idx >> 4;     // 0..127
        int c8 = idx & 15;    // 0..15
        int half = c8 >> 3;   // 0 or 1
        int c16 = c8 & 7;     // 0..7
        int sc = swz128B(r, c16);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[half][r][sc * 8], q_b + (size_t)(q0 * CONST_H + r) * CONST_D + c8 * 8);
        } else {
            *reinterpret_cast<uint4*>(&sQ[half][r][sc * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    const __nv_bfloat16* k_b = k_bf16 + (size_t)b * N_comp_max * CONST_D;
    auto load_k_stage = [&](int stage, int n_off) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int idx = tid + u * 256;
            int r = idx >> 4;
            int c8 = idx & 15;
            int half = c8 >> 3;
            int c16 = c8 & 7;
            int sc = swz128B(r, c16);
            int gn = n_off + r;
            if (gn < n_end) {
                cp_async_ca_16(&sK[stage][half][r][sc * 8], k_b + (size_t)gn * CONST_D + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&sK[stage][half][r][sc * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    int n_steps = (n_end - n_begin + BN - 1) / BN;
    load_k_stage(0, n_begin);
    cp_async_wait<0>();
    __syncthreads();

    uint16_t* scores_b = scores_u16 + (size_t)b * M_q_per_b * scores_stride;

#if HAS_HOPPER_WGMMA
    int wg_id = warp_id >> 2;
    int w_in_wg = warp_id & 3;
    uint64_t dq0 = make_wgmma_desc_128b(&sQ[0][wg_id * 64][0]);
    uint64_t dq1 = make_wgmma_desc_128b(&sQ[1][wg_id * 64][0]);
    uint64_t dk0[2], dk1[2];
    dk0[0] = make_wgmma_desc_128b(&sK[0][0][0][0]);
    dk1[0] = make_wgmma_desc_128b(&sK[0][1][0][0]);
    dk0[1] = make_wgmma_desc_128b(&sK[1][0][0][0]);
    dk1[1] = make_wgmma_desc_128b(&sK[1][1][0][0]);

    int q_idx0 = q0 + wg_id * 8 + w_in_wg * 2;
    int q_idx1 = q_idx0 + 1;

    for (int step = 0; step < n_steps; ++step) {
        int cur_st = step & 1;
        int nxt_st = cur_st ^ 1;
        fence_proxy_async_smem();

        if (step + 1 < n_steps) {
            load_k_stage(nxt_st, n_begin + (step + 1) * BN);
        }

        float d[64];
        uint64_t k0 = dk0[cur_st], k1 = dk1[cur_st];
        wgmma_fence();
        wgmma_m64n128k16_bf16<0>(d, dq0 + 0, k0 + 0);
        wgmma_m64n128k16_bf16<1>(d, dq0 + 2, k0 + 2);
        wgmma_m64n128k16_bf16<1>(d, dq0 + 4, k0 + 4);
        wgmma_m64n128k16_bf16<1>(d, dq0 + 6, k0 + 6);
        wgmma_m64n128k16_bf16<1>(d, dq1 + 0, k1 + 0);
        wgmma_m64n128k16_bf16<1>(d, dq1 + 2, k1 + 2);
        wgmma_m64n128k16_bf16<1>(d, dq1 + 4, k1 + 4);
        wgmma_m64n128k16_bf16<1>(d, dq1 + 6, k1 + 6);
        wgmma_commit();
        wgmma_wait<0>();

        // In-register ReLU + 8-head warp-shuffle sum + 2x coalesced 128B stores (0 stack!)
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            float v0 = fmaxf(0.0f, d[ni * 4 + 0]);
            float v1 = fmaxf(0.0f, d[ni * 4 + 1]);
            float v2 = fmaxf(0.0f, d[ni * 4 + 2]);
            float v3 = fmaxf(0.0f, d[ni * 4 + 3]);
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
            if (ni == g_id) {
                a00 = v0 * CONST_INV_SQRT_D; a01 = v1 * CONST_INV_SQRT_D;
                a10 = v2 * CONST_INV_SQRT_D; a11 = v3 * CONST_INV_SQRT_D;
            }
            if (ni == g_id + 8) {
                b00 = v0 * CONST_INV_SQRT_D; b01 = v1 * CONST_INV_SQRT_D;
                b10 = v2 * CONST_INV_SQRT_D; b11 = v3 * CONST_INV_SQRT_D;
            }
        }

        int colA = n_begin + step * BN + g_id * 8 + t_id * 2;
        int colB = colA + 64;
        if (q_idx0 < q_end) {
            if (colA + 1 < n_end) {
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + colA) =
                    (uint32_t)encode_score_u16(a00) | ((uint32_t)encode_score_u16(a01) << 16);
            } else if (colA < n_end) {
                scores_b[(size_t)q_idx0 * scores_stride + colA] = encode_score_u16(a00);
            }
            if (colB + 1 < n_end) {
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + colB) =
                    (uint32_t)encode_score_u16(b00) | ((uint32_t)encode_score_u16(b01) << 16);
            } else if (colB < n_end) {
                scores_b[(size_t)q_idx0 * scores_stride + colB] = encode_score_u16(b00);
            }
        }
        if (q_idx1 < q_end) {
            if (colA + 1 < n_end) {
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + colA) =
                    (uint32_t)encode_score_u16(a10) | ((uint32_t)encode_score_u16(a11) << 16);
            } else if (colA < n_end) {
                scores_b[(size_t)q_idx1 * scores_stride + colA] = encode_score_u16(a10);
            }
            if (colB + 1 < n_end) {
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + colB) =
                    (uint32_t)encode_score_u16(b10) | ((uint32_t)encode_score_u16(b11) << 16);
            } else if (colB < n_end) {
                scores_b[(size_t)q_idx1 * scores_stride + colB] = encode_score_u16(b10);
            }
        }

        if (step + 1 < n_steps) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
#else
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;
    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);

    for (int step = 0; step < n_steps; ++step) {
        int cur_st = step & 1;
        int nxt_st = cur_st ^ 1;
        if (step + 1 < n_steps) load_k_stage(nxt_st, n_begin + (step + 1) * BN);

        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int n_warp_off = warp_n * 64 + nh * 32;
            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    int k8_base = kk * 2;
                    uint32_t ra[2][4], rb[2][4];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                        int sc = swz128B(r, k8_base + a_ld_k8);
                        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[half][r][sc * 8]));
                    }
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        int r = n_warp_off + nj * 16 + b_ld_row_off;
                        int sc = swz128B(r, k8_base + b_ld_k8);
                        ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[cur_st][half][r][sc * 8]));
                    }
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
                        #pragma unroll
                        for (int nj = 0; nj < 2; ++nj) {
                            mma_m16n8k16_bf16(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                              ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                            mma_m16n8k16_bf16(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                              ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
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
                    v0 += __shfl_xor_sync(0xffffffff, v0, 4); v1 += __shfl_xor_sync(0xffffffff, v1, 4);
                    v2 += __shfl_xor_sync(0xffffffff, v2, 4); v3 += __shfl_xor_sync(0xffffffff, v3, 4);
                    v0 += __shfl_xor_sync(0xffffffff, v0, 8); v1 += __shfl_xor_sync(0xffffffff, v1, 8);
                    v2 += __shfl_xor_sync(0xffffffff, v2, 8); v3 += __shfl_xor_sync(0xffffffff, v3, 8);
                    v0 += __shfl_xor_sync(0xffffffff, v0, 16); v1 += __shfl_xor_sync(0xffffffff, v1, 16);
                    v2 += __shfl_xor_sync(0xffffffff, v2, 16); v3 += __shfl_xor_sync(0xffffffff, v3, 16);
                    if (my_mi == mi && my_ni == ni) {
                        s00 = v0 * CONST_INV_SQRT_D; s01 = v1 * CONST_INV_SQRT_D;
                        s10 = v2 * CONST_INV_SQRT_D; s11 = v3 * CONST_INV_SQRT_D;
                    }
                }
            }

            int col = n_begin + step * BN + n_warp_off + my_ni * 8 + t_id * 2;
            int q_idx0 = q0 + warp_m * 4 + my_mi * 2;
            int q_idx1 = q_idx0 + 1;
            if (q_idx0 < q_end && col + 1 < n_end) {
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) =
                    (uint32_t)encode_score_u16(s00) | ((uint32_t)encode_score_u16(s01) << 16);
            } else if (q_idx0 < q_end && col < n_end) {
                scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(s00);
            }
            if (q_idx1 < q_end && col + 1 < n_end) {
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) =
                    (uint32_t)encode_score_u16(s10) | ((uint32_t)encode_score_u16(s11) << 16);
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
// Kernel 4B: SPILL-FREE Fused Decode Key-Prep + BF16 Scoring
// ============================================================================
__global__ __launch_bounds__(128, 4)
void fused_decode_key_score_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ cached_ik,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint16_t* __restrict__ scores_u16,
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

    __shared__ __nv_bfloat16 sQ[BM][CONST_D];
    __shared__ __nv_bfloat16 sK[BN][CONST_D];

    const __nv_bfloat16* q_b = q_bf16 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = M_q_per_b * CONST_H;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        int sc = swz128B(r, c8);
        if (r < q_valid_rows) cp_async_ca_16(&sQ[r][sc * 8], q_b + (size_t)r * CONST_D + c8 * 8);
        else *reinterpret_cast<uint4*>(&sQ[r][sc * 8]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit();

    int lane16 = tid & 15;
    int half_warp_id = tid >> 4;
    const unsigned hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    int d0 = lane16 * 8;
    int fbase = (lane16 & 3) * 8;

    uint4 w_raw = *reinterpret_cast<const uint4*>(k_norm_w + d0);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
    float nw[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(w2[j]);
        nw[j * 2 + 0] = wf.x;
        nw[j * 2 + 1] = wf.y;
    }

    float c_cur[8], s_cur[8];
    if (lane16 < 4) {
        float pos0 = (float)((n_begin + half_warp_id) * CONST_BK);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sincosf(pos0 * c_inv_freq[fbase + j], &s_cur[j], &c_cur[j]);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float c_peer = __shfl_xor_sync(hw_mask, c_cur[j], 4, 16);
        float s_peer = __shfl_xor_sync(hw_mask, s_cur[j], 4, 16);
        if (lane16 >= 4 && lane16 < 8) { c_cur[j] = c_peer; s_cur[j] = s_peer; }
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
                    v[j * 2 + 0] = m0; v[j * 2 + 1] = m1;
                    ss += m0 * m0 + m1 * m1;
                }
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) ss += __shfl_xor_sync(hw_mask, ss, off, 16);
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
                        c_cur[j] = nc; s_cur[j] = ns;
                        v[j] = y;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) dst2[j] = __float22bfloat162_rn(make_float2(v[j * 2], v[j * 2 + 1]));
                *reinterpret_cast<uint4*>(&sK[local_n][sc * 8]) = pack;
            } else {
                *reinterpret_cast<uint4*>(&sK[local_n][sc * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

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
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k16_bf16(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                    mma_m16n8k16_bf16(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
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
                v0 += __shfl_xor_sync(0xffffffff, v0, 4); v1 += __shfl_xor_sync(0xffffffff, v1, 4);
                v2 += __shfl_xor_sync(0xffffffff, v2, 4); v3 += __shfl_xor_sync(0xffffffff, v3, 4);
                v0 += __shfl_xor_sync(0xffffffff, v0, 8); v1 += __shfl_xor_sync(0xffffffff, v1, 8);
                v2 += __shfl_xor_sync(0xffffffff, v2, 8); v3 += __shfl_xor_sync(0xffffffff, v3, 8);
                v0 += __shfl_xor_sync(0xffffffff, v0, 16); v1 += __shfl_xor_sync(0xffffffff, v1, 16);
                v2 += __shfl_xor_sync(0xffffffff, v2, 16); v3 += __shfl_xor_sync(0xffffffff, v3, 16);
                if (my_mi == mi && my_ni == ni) {
                    s00 = v0 * CONST_INV_SQRT_D; s01 = v1 * CONST_INV_SQRT_D;
                    s10 = v2 * CONST_INV_SQRT_D; s11 = v3 * CONST_INV_SQRT_D;
                }
            }
        }

        int col = n0 + warp_n * 32 + my_ni * 8 + t_id * 2;
        int q_idx0 = warp_m * 4 + my_mi * 2;
        int q_idx1 = q_idx0 + 1;
        if (q_idx0 < M_q_per_b && col + 1 < n_end) {
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) =
                (uint32_t)encode_score_u16(s00) | ((uint32_t)encode_score_u16(s01) << 16);
        } else if (q_idx0 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(s00);
        }
        if (q_idx1 < M_q_per_b && col + 1 < n_end) {
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) =
                (uint32_t)encode_score_u16(s10) | ((uint32_t)encode_score_u16(s11) << 16);
        } else if (q_idx1 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col] = encode_score_u16(s10);
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 5: Fast 4-Way Privatized 8+8-Bit U16 Radix-Select Top-512 + 4096-Chunk Collect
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

    __shared__ uint16_t s_keys[8192];
    __shared__ uint32_t s_hist[4][256];
    __shared__ int s_sel[CONST_COMP];
    __shared__ int s_warp[12];

    const bool use_smem = (N <= 8192);
    const int n_vec8 = N >> 3;
    uint32_t* my_hist = s_hist[tid & 3];

    s_hist[0][tid] = 0; s_hist[1][tid] = 0; s_hist[2][tid] = 0; s_hist[3][tid] = 0;
    __syncthreads();

    const uint4* src8 = reinterpret_cast<const uint4*>(row_scores);
    uint4* smem8 = reinterpret_cast<uint4*>(s_keys);

    for (int v = tid; v < n_vec8; v += 256) {
        uint4 pack = src8[v];
        if (use_smem) smem8[v] = pack;
        const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(&my_hist[k8[j] >> 8], 1u);
    }
    int tail_start = n_vec8 << 3;
    if (tail_start + tid < N) {
        uint16_t kv = row_scores[tail_start + tid];
        if (use_smem) s_keys[tail_start + tid] = kv;
        atomicAdd(&my_hist[kv >> 8], 1u);
    }
    __syncthreads();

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
        s_hist[0][tid] = 0;
        __syncthreads();
        const uint4* p2_src = use_smem ? smem8 : src8;
        for (int v = tid; v < n_vec8; v += 256) {
            uint4 pack = p2_src[v];
            const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t kv = k8[j];
                if ((kv >> 8) == (uint32_t)b1) atomicAdd(&s_hist[0][kv & 255u], 1u);
            }
        }
        if (tail_start + tid < N) {
            uint32_t kv = use_smem ? s_keys[tail_start + tid] : row_scores[tail_start + tid];
            if ((kv >> 8) == (uint32_t)b1) atomicAdd(&s_hist[0][kv & 255u], 1u);
        }
        __syncthreads();

        int b2, gt2;
        find_radix_bucket_256(s_hist[0], rem, s_warp, b2, gt2);
        rem -= gt2;
        threshold |= (uint32_t)b2;
        if ((int)s_hist[0][b2] == rem) exact_cut_gt = true;
    }

    int eq_seen = 0;
    int out_pos = 0;
    const uint16_t* k_ptr = use_smem ? s_keys : row_scores;
    const uint4* k_ptr8 = reinterpret_cast<const uint4*>(k_ptr);

    for (int base = 0; base < N; base += 4096) {
        int n0 = base + (tid << 4);
        uint16_t kv[16];
        if (n0 + 16 <= N) {
            *reinterpret_cast<uint4*>(kv)     = k_ptr8[n0 >> 3];
            *reinterpret_cast<uint4*>(kv + 8) = k_ptr8[(n0 >> 3) + 1];
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) kv[j] = (n0 + j < N) ? k_ptr[n0 + j] : 0u;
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
                if (gt_mask & (1u << j)) { sel_mask |= (uint16_t)(1u << j); my_sel++; }
                else if (eq_mask & (1u << j)) {
                    if (eq_rank < rem) { sel_mask |= (uint16_t)(1u << j); my_sel++; }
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

    static bool smem_init = false;
    constexpr size_t q_smem     = 3 * (128 + 128) * 64 * sizeof(__nv_bfloat16); // 96 KB
    constexpr size_t k_smem     = 3 * (64 + 128) * 64 * sizeof(__nv_bfloat16);  // 72 KB
    constexpr size_t score_smem = 32768 + 65536;                                // 96 KB
    if (!smem_init) {
        cudaFuncSetAttribute(q_proj_norm_rope_bf16_wgmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, q_smem);
        cudaFuncSetAttribute(k_proj_wgmma_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
        cudaFuncSetAttribute(scoring_prefill_bf16_wgmma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, score_smem);
        smem_init = true;
    }

    size_t sz_q_bf16    = align256((size_t)M_q * CONST_HD * sizeof(__nv_bfloat16));
    size_t sz_q_partial = use_q_splitk ? align256((size_t)split_k * M_q * CONST_HD * sizeof(float)) : 0;
    size_t sz_ik_new    = (M_k > 0) ? align256((size_t)M_k * CONST_D * sizeof(float)) : 0;
    size_t sz_bkeys     = (!use_fused_decode) ? align256((size_t)batch * N_comp_max * CONST_D * sizeof(__nv_bfloat16)) : 0;
    size_t sz_scores    = align256((size_t)M_q * scores_stride * sizeof(uint16_t));

    char* ws = reinterpret_cast<char*>(g_ws.ensure(sz_q_bf16 + sz_q_partial + sz_ik_new + sz_bkeys + sz_scores));
    size_t off = 0;
    __nv_bfloat16* q_bf16    = reinterpret_cast<__nv_bfloat16*>(ws + off); off += sz_q_bf16;
    float*         q_partial = use_q_splitk ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_q_partial;
    float*         ik_new    = (M_k > 0) ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_ik_new;
    __nv_bfloat16* bkeys     = (!use_fused_decode) ? reinterpret_cast<__nv_bfloat16*>(ws + off) : nullptr; off += sz_bkeys;
    uint16_t*      scores    = reinterpret_cast<uint16_t*>(ws + off); off += sz_scores;

    // 1. Q Projection + RMSNorm + Partial RoPE -> q_bf16
    if (use_q_splitk) {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_bf16_kernel<<<grid, 128>>>(
            hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k
        );
        int total_warps = M_q * CONST_H;
        q_splitk_reduce_norm_rope_bf16_kernel<<<(total_warps + 7) / 8, 256>>>(
            q_partial, q_norm_w, q_bf16, M_q, M_q_per_b, t_c, i_start, split_k
        );
    } else {
        dim3 grid((M_q + 127) / 128, CONST_H);
        q_proj_norm_rope_bf16_wgmma_kernel<<<grid, 256, q_smem>>>(
            hidden_new, w_q, q_norm_w, q_bf16, batch, t_q, t_c, i_start, M_q_per_b
        );
    }

    // 2. Key Preparation + Scoring
    if (use_fused_decode) {
        int n_chunk = (N_comp_max >= 16384) ? 512 : 128;
        dim3 grid((N_comp_max + n_chunk - 1) / n_chunk, batch);
        fused_decode_key_score_bf16_kernel<<<grid, 128>>>(
            q_bf16, cached_ik, k_norm_w, scores,
            batch, t_c, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    } else {
        if (M_k > 0) {
            k_proj_wgmma_bf16_kernel<<<(M_k + 63) / 64, 128, k_smem>>>(
                hidden_new, w_k, ik_new, batch, t_q, M_k_per_b
            );
        }
        int total_blocks = batch * N_comp_max;
        prepare_block_keys_bf16_kernel<<<(total_blocks + 7) / 8, 128>>>(
            cached_ik, ik_new, k_norm_w, bkeys, batch, t_c, M_k_per_b, N_comp_max
        );
        int n_chunk = (N_comp_max >= 4096) ? 2048 : 1024;
        dim3 grid((M_q_per_b + 15) / 16, (N_comp_max + n_chunk - 1) / n_chunk, batch);
        scoring_prefill_bf16_wgmma_kernel<<<grid, 256, score_smem>>>(
            q_bf16, bkeys, scores, batch, t_c, i_start, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    }

    // 3. Fast 4-way privatized 8+8-bit Radix-Select Top-512 + 4096-chunk collect
    radix_topk_u16_fast_kernel<<<M_q, 256>>>(
        scores, out, batch, t_q, t_c, i_start, M_q_per_b, scores_stride, topk
    );
}
