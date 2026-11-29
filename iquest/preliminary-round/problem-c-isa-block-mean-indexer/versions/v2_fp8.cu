#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

// ============================================================================
// Constants for ISA Block-Mean Indexer (v2: FP8 Tensor Core + RoPE Recurrence + U16 2-Pass TopK)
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
static constexpr float FP8_E4M3_MAX = 448.0f;
static constexpr float INV_FP8_E4M3_MAX = 1.0f / 448.0f;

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

// cos(32 * inv_freq[j]) and sin(32 * inv_freq[j]) for stride-8 block recurrence (dt = 32)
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

__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// Monotonic 16-bit score encoding: 6-bit exponent (range 2^-31..2^32) + 10-bit mantissa (0.048% err)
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
// Kernel 1P: Fused Per-Row BF16 -> FP8 (e4m3) Quantization for Prefill
// Quantizes hidden_new [B*Tq, 3072], w_q [1024, 3072], and w_k [128, 3072] in ONE launch!
// 1 CTA (128 threads) per row of 3072 elements -> 3 uint4s (24 BF16s) per thread, 1 HBM read!
// ============================================================================
__global__ __launch_bounds__(128, 8)
void quantize_prefill_inputs_fp8_kernel(
    const __nv_bfloat16* __restrict__ hidden_new, // [M_h, 3072]
    const __nv_bfloat16* __restrict__ w_q,        // [1024, 3072]
    const __nv_bfloat16* __restrict__ w_k,        // [128, 3072]
    uint8_t* __restrict__ h_fp8,                  // [M_h, 3072]
    float* __restrict__ h_scale,                  // [M_h]
    uint8_t* __restrict__ wq_fp8,                 // [1024, 3072]
    float* __restrict__ wq_scale,                 // [1024]
    uint8_t* __restrict__ wk_fp8,                 // [128, 3072]
    float* __restrict__ wk_scale,                 // [128]
    int M_h, int quant_wk
) {
    int row = blockIdx.x;
    const __nv_bfloat16* src;
    uint8_t* dst;
    float* dst_scale;

    if (row < M_h) {
        src = hidden_new + (size_t)row * CONST_E;
        dst = h_fp8 + (size_t)row * CONST_E;
        dst_scale = h_scale + row;
    } else if (row < M_h + CONST_HD) {
        int r = row - M_h;
        src = w_q + (size_t)r * CONST_E;
        dst = wq_fp8 + (size_t)r * CONST_E;
        dst_scale = wq_scale + r;
    } else {
        int r = row - M_h - CONST_HD;
        if (!quant_wk || r >= CONST_D) return;
        src = w_k + (size_t)r * CONST_E;
        dst = wk_fp8 + (size_t)r * CONST_E;
        dst_scale = wk_scale + r;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    // Load 3 uint4s (24 BF16s) per thread -> 128 * 24 = 3072 exact!
    float vals[24];
    float local_max = 0.0f;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        int v_idx = tid + u * 128; // 0..383
        uint4 raw = src4[v_idx];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            vals[u * 8 + j * 2 + 0] = f.x;
            vals[u * 8 + j * 2 + 1] = f.y;
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    // Block-wide max reduction
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, off));
    }
    __shared__ float s_max[4];
    if (lane == 0) s_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < 4) ? s_max[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
        if (lane == 0) {
            s_max[0] = m;
            *dst_scale = m * INV_FP8_E4M3_MAX;
        }
    }
    __syncthreads();
    float m_all = s_max[0];
    float inv_s = (m_all > 0.0f) ? (FP8_E4M3_MAX / m_all) : 0.0f;

    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        int v_idx = tid + u * 128;
        uint32_t p0 = pack_fp8x4(
            vals[u * 8 + 0] * inv_s, vals[u * 8 + 1] * inv_s,
            vals[u * 8 + 2] * inv_s, vals[u * 8 + 3] * inv_s
        );
        uint32_t p1 = pack_fp8x4(
            vals[u * 8 + 4] * inv_s, vals[u * 8 + 5] * inv_s,
            vals[u * 8 + 6] * inv_s, vals[u * 8 + 7] * inv_s
        );
        dst2[v_idx] = make_uint2(p0, p1);
    }
}

// ============================================================================
// Kernel 1A: Prefill FP8 Q Projection + Fused RMSNorm + Partial RoPE + Two-Half FP8 Quant
// Computes q_fp8 [M_q, 8, 128] + q_scale [M_q, 8] (float2: s0*INV_SQRT_D, s1*INV_SQRT_D)
// Tile: BM=64, BN=128 (1 head!), BK=64 FP8, STAGES=3, 128 threads (2x2 warps)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void q_proj_norm_rope_fp8_prefill_kernel(
    const uint8_t* __restrict__ h_fp8,          // [B*Tq, 3072]
    const float* __restrict__ h_scale,          // [B*Tq]
    const uint8_t* __restrict__ wq_fp8,         // [1024, 3072]
    const float* __restrict__ wq_scale,         // [1024]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    uint8_t* __restrict__ q_fp8,                // [M_q, 8, 128]
    float2* __restrict__ q_scale,               // [M_q, 8]
    int B, int Tq, int Tc, int i_start, int M_q_per_b
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64; // 64 bytes/row = 4 chunks of 16 bytes
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    int m_block = blockIdx.x * BM;
    int head = blockIdx.y;
    int n_block = head * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1; // 0, 1 (32 rows)
    int warp_n = warp_id & 1;  // 0, 1 (64 cols)

    __shared__ union {
        struct {
            uint8_t sA[STAGES][BM][BK]; // 3 * 64 * 64 = 12 KB
            uint8_t sB[STAGES][BN][BK]; // 3 * 128 * 64 = 24 KB
        } gemm;
        float sOut[BM][132];            // 64 * 132 * 4 = 33.8 KB
    } smem;

    int a_row0 = tid >> 2; // 0..31
    int a_row1 = a_row0 + 32;
    int a_c16  = tid & 3;  // 0..3

    auto get_h_row = [&](int r_idx) -> int {
        if (r_idx >= M_q) return -1;
        int b = r_idx / M_q_per_b;
        int i = i_start + (r_idx % M_q_per_b);
        return b * Tq + i;
    };

    int hr0 = get_h_row(m_block + a_row0);
    int hr1 = get_h_row(m_block + a_row1);
    const uint8_t* ptr_a0 = (hr0 >= 0) ? (h_fp8 + (size_t)hr0 * CONST_E) : nullptr;
    const uint8_t* ptr_a1 = (hr1 >= 0) ? (h_fp8 + (size_t)hr1 * CONST_E) : nullptr;

    auto load_stage = [&](int stage, int k_off) {
        int d0 = swz64B(a_row0, a_c16);
        int d1 = swz64B(a_row1, a_c16);
        if (ptr_a0) cp_async_ca_16(&smem.gemm.sA[stage][a_row0][d0 * 16], ptr_a0 + k_off + a_c16 * 16);
        else *reinterpret_cast<uint4*>(&smem.gemm.sA[stage][a_row0][d0 * 16]) = make_uint4(0, 0, 0, 0);
        if (ptr_a1) cp_async_ca_16(&smem.gemm.sA[stage][a_row1][d1 * 16], ptr_a1 + k_off + a_c16 * 16);
        else *reinterpret_cast<uint4*>(&smem.gemm.sA[stage][a_row1][d1 * 16]) = make_uint4(0, 0, 0, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int br = a_row0 + u * 32;
            int db = swz64B(br, a_c16);
            cp_async_ca_16(
                &smem.gemm.sB[stage][br][db * 16],
                wq_fp8 + (size_t)(n_block + br) * CONST_E + k_off + a_c16 * 16
            );
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK; // 48
    load_stage(0, 0);
    load_stage(1, BK);

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int a_ld_row_off = (lane & 15);
    int a_ld_k16 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k16 = ((lane >> 3) & 1);

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 2 < NUM_K) load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        int st = kt % STAGES;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k16_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz64B(r, k16_base + a_ld_k16);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                            cvta_smem(&smem.gemm.sA[st][r][sc * 16]));
            }
            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz64B(r, k16_base + b_ld_k16);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3],
                            cvta_smem(&smem.gemm.sB[st][r][sc * 16]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k32_fp8(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k32_fp8(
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

    // Fused dequant + RMSNorm + Partial RoPE + Two-Half FP8 Quantization!
    float nw0 = __bfloat162float(q_norm_w[lane]);
    float nw1 = __bfloat162float(q_norm_w[lane + 32]);
    float nw2 = __bfloat162float(q_norm_w[lane + 64]);
    float nw3 = __bfloat162float(q_norm_w[lane + 96]);
    float ws0 = wq_scale[n_block + lane];
    float ws1 = wq_scale[n_block + lane + 32];
    float ws2 = wq_scale[n_block + lane + 64];
    float ws3 = wq_scale[n_block + lane + 96];
    float inv_f = c_inv_freq[lane];

    for (int row = warp_id; row < BM; row += 4) {
        int r_idx = m_block + row;
        if (r_idx >= M_q) continue;
        int hr = get_h_row(r_idx);
        float hs = h_scale[hr];

        float x0 = smem.sOut[row][lane]      * (hs * ws0);
        float x1 = smem.sOut[row][lane + 32] * (hs * ws1);
        float x2 = smem.sOut[row][lane + 64] * (hs * ws2);
        float x3 = smem.sOut[row][lane + 96] * (hs * ws3);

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

        // Two-half max_abs: lo = [0..63] (y0, y1), hi = [64..127] (x2, x3)
        float max_lo = fmaxf(fabsf(y0), fabsf(y1));
        float max_hi = fmaxf(fabsf(x2), fabsf(x3));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            max_lo = fmaxf(max_lo, __shfl_xor_sync(0xffffffff, max_lo, off));
            max_hi = fmaxf(max_hi, __shfl_xor_sync(0xffffffff, max_hi, off));
        }

        float inv_s_lo = (max_lo > 0.0f) ? (FP8_E4M3_MAX / max_lo) : 0.0f;
        float inv_s_hi = (max_hi > 0.0f) ? (FP8_E4M3_MAX / max_hi) : 0.0f;

        if (lane == 0) {
            // Fold CONST_INV_SQRT_D into Q scales!
            q_scale[(size_t)r_idx * CONST_H + head] = make_float2(
                max_lo * (INV_FP8_E4M3_MAX * CONST_INV_SQRT_D),
                max_hi * (INV_FP8_E4M3_MAX * CONST_INV_SQRT_D)
            );
        }

        uint8_t* dst = q_fp8 + ((size_t)r_idx * CONST_H + head) * CONST_D;
        dst[lane]      = (uint8_t)__nv_cvt_float_to_fp8(y0 * inv_s_lo, __NV_SATFINITE, __NV_E4M3);
        dst[lane + 32] = (uint8_t)__nv_cvt_float_to_fp8(y1 * inv_s_lo, __NV_SATFINITE, __NV_E4M3);
        dst[lane + 64] = (uint8_t)__nv_cvt_float_to_fp8(x2 * inv_s_hi, __NV_SATFINITE, __NV_E4M3);
        dst[lane + 96] = (uint8_t)__nv_cvt_float_to_fp8(x3 * inv_s_hi, __NV_SATFINITE, __NV_E4M3);
    }
}

// ============================================================================
// Kernel 1B: Split-K BF16 Q Projection for Small M_q (Decode: M_q = 64 or 256)
// Keeps direct BF16 read of W_q (6 MB) to avoid extra HBM traffic, then reduces +
// RMSNorm + RoPE + Two-Half FP8 Quantization directly into q_fp8 & q_scale!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void q_proj_splitk_bf16_kernel(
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

__global__ void q_splitk_reduce_norm_rope_fp8_kernel(
    const float* __restrict__ q_partial,        // [split_k, M_q, 1024]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    uint8_t* __restrict__ q_fp8,                // [M_q, 8, 128]
    float2* __restrict__ q_scale,               // [M_q, 8]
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

    float max_lo = fmaxf(fabsf(y0), fabsf(y1));
    float max_hi = fmaxf(fabsf(x2), fabsf(x3));
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        max_lo = fmaxf(max_lo, __shfl_xor_sync(0xffffffff, max_lo, sh));
        max_hi = fmaxf(max_hi, __shfl_xor_sync(0xffffffff, max_hi, sh));
    }

    float inv_s_lo = (max_lo > 0.0f) ? (FP8_E4M3_MAX / max_lo) : 0.0f;
    float inv_s_hi = (max_hi > 0.0f) ? (FP8_E4M3_MAX / max_hi) : 0.0f;

    if (lane == 0) {
        q_scale[(size_t)r_idx * CONST_H + head] = make_float2(
            max_lo * (INV_FP8_E4M3_MAX * CONST_INV_SQRT_D),
            max_hi * (INV_FP8_E4M3_MAX * CONST_INV_SQRT_D)
        );
    }

    uint8_t* dst = q_fp8 + off;
    dst[lane]      = (uint8_t)__nv_cvt_float_to_fp8(y0 * inv_s_lo, __NV_SATFINITE, __NV_E4M3);
    dst[lane + 32] = (uint8_t)__nv_cvt_float_to_fp8(y1 * inv_s_lo, __NV_SATFINITE, __NV_E4M3);
    dst[lane + 64] = (uint8_t)__nv_cvt_float_to_fp8(x2 * inv_s_hi, __NV_SATFINITE, __NV_E4M3);
    dst[lane + 96] = (uint8_t)__nv_cvt_float_to_fp8(x3 * inv_s_hi, __NV_SATFINITE, __NV_E4M3);
}

// ============================================================================
// Kernel 2: K Projection (FP8 when Prefill, BF16 when Small)
// Writes FP32 ik_new[B, M_k_per_b, 128]
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_proj_fp8_kernel(
    const uint8_t* __restrict__ h_fp8,  // [B*Tq, 3072]
    const float* __restrict__ h_scale,  // [B*Tq]
    const uint8_t* __restrict__ wk_fp8, // [128, 3072]
    const float* __restrict__ wk_scale, // [128]
    float* __restrict__ ik_new,         // [B, M_k_per_b, 128]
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
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;

    __shared__ uint8_t sA[STAGES][BM][BK];
    __shared__ uint8_t sB[STAGES][BN][BK];

    int a_row0 = tid >> 2;
    int a_row1 = a_row0 + 32;
    int a_c16  = tid & 3;

    auto get_h_row = [&](int r_idx) -> int {
        if (r_idx >= M_k) return -1;
        int b = r_idx / M_k_per_b;
        int t = r_idx % M_k_per_b;
        return b * Tq + t;
    };
    int hr0 = get_h_row(m_block + a_row0);
    int hr1 = get_h_row(m_block + a_row1);
    const uint8_t* ptr_a0 = (hr0 >= 0) ? (h_fp8 + (size_t)hr0 * CONST_E) : nullptr;
    const uint8_t* ptr_a1 = (hr1 >= 0) ? (h_fp8 + (size_t)hr1 * CONST_E) : nullptr;

    auto load_stage = [&](int stage, int k_off) {
        int d0 = swz64B(a_row0, a_c16);
        int d1 = swz64B(a_row1, a_c16);
        if (ptr_a0) cp_async_ca_16(&sA[stage][a_row0][d0 * 16], ptr_a0 + k_off + a_c16 * 16);
        else *reinterpret_cast<uint4*>(&sA[stage][a_row0][d0 * 16]) = make_uint4(0, 0, 0, 0);
        if (ptr_a1) cp_async_ca_16(&sA[stage][a_row1][d1 * 16], ptr_a1 + k_off + a_c16 * 16);
        else *reinterpret_cast<uint4*>(&sA[stage][a_row1][d1 * 16]) = make_uint4(0, 0, 0, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int br = a_row0 + u * 32;
            int db = swz64B(br, a_c16);
            cp_async_ca_16(&sB[stage][br][db * 16], wk_fp8 + (size_t)br * CONST_E + k_off + a_c16 * 16);
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK; // 48
    load_stage(0, 0);
    load_stage(1, BK);

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int a_ld_row_off = (lane & 15);
    int a_ld_k16 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k16 = ((lane >> 3) & 1);

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 2 < NUM_K) load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        int st = kt % STAGES;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k16_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz64B(r, k16_base + a_ld_k16);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 16]));
            }
            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz64B(r, k16_base + b_ld_k16);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 16]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    mma_m16n8k32_fp8(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                        rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k32_fp8(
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
        float hs0 = (r0 < M_k) ? h_scale[get_h_row(r0)] : 0.0f;
        float hs1 = (r1 < M_k) ? h_scale[get_h_row(r1)] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = warp_n * 64 + ni * 8 + t_id * 2;
            float2 ws = *reinterpret_cast<const float2*>(wk_scale + c0);
            if (r0 < M_k) {
                *reinterpret_cast<float2*>(ik_new + (size_t)r0 * CONST_D + c0) =
                    make_float2(acc[mi][ni][0] * hs0 * ws.x, acc[mi][ni][1] * hs0 * ws.y);
            }
            if (r1 < M_k) {
                *reinterpret_cast<float2*>(ik_new + (size_t)r1 * CONST_D + c0) =
                    make_float2(acc[mi][ni][2] * hs1 * ws.x, acc[mi][ni][3] * hs1 * ws.y);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ hidden_new,
    const __nv_bfloat16* __restrict__ w_k,
    float* __restrict__ ik_new,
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

    __shared__ __nv_bfloat16 sA[STAGES][BM][BK];
    __shared__ __nv_bfloat16 sB[STAGES][BN][BK];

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
        int d0 = swz64B(a_row0, a_c8);
        int d1 = swz64B(a_row1, a_c8);
        if (ptr_a0) cp_async_ca_16(&sA[stage][a_row0][d0 * 8], ptr_a0 + k_off + a_c8 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][a_row0][d0 * 8]) = make_uint4(0, 0, 0, 0);
        if (ptr_a1) cp_async_ca_16(&sA[stage][a_row1][d1 * 8], ptr_a1 + k_off + a_c8 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][a_row1][d1 * 8]) = make_uint4(0, 0, 0, 0);

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int br = a_row0 + u * 32;
            int db = swz64B(br, a_c8);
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
                int sc = swz64B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            uint32_t rb[4][4];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                int r = warp_n * 64 + nj * 16 + b_ld_row_off;
                int sc = swz64B(r, k8_base + b_ld_k8);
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
// Kernel 3: Prepare Block Keys (Prefill path) -> FP8 + Two-Half Scales
// ============================================================================
__global__ void prepare_block_keys_fp8_kernel(
    const __nv_bfloat16* __restrict__ cached_ik, // [B, Tc, 128]
    const float* __restrict__ ik_new,            // [B, M_k_per_b, 128]
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128]
    uint8_t* __restrict__ bkeys_fp8,             // [B, N_comp_max, 128]
    float2* __restrict__ bkeys_scale,            // [B, N_comp_max]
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

    // Partial RoPE on dims 0..63 (lane16 < 8)
    float pos_f = (float)t_base;
    float out_v[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float partner = __shfl_xor_sync(hw_mask, v[j], 4, 16);
        float y;
        if (lane16 < 8) {
            int freq_idx = (lane16 & 3) * 8 + j;
            float s, c;
            sincosf(pos_f * c_inv_freq[freq_idx], &s, &c);
            y = (lane16 < 4) ? (v[j] * c - partner * s) : (v[j] * c + partner * s);
        } else {
            y = v[j];
        }
        out_v[j] = y;
        local_max = fmaxf(local_max, fabsf(y));
    }

    // Two-half max reduction across 8-lane quarter-warps (0..7 = lo, 8..15 = hi)
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(hw_mask, local_max, off, 8));
    }
    float inv_s = (local_max > 0.0f) ? (FP8_E4M3_MAX / local_max) : 0.0f;

    float max_other = __shfl_xor_sync(hw_mask, local_max, 8, 16);
    if (lane16 == 0) {
        bkeys_scale[blk_global] = make_float2(local_max * INV_FP8_E4M3_MAX, max_other * INV_FP8_E4M3_MAX);
    }

    uint32_t p0 = pack_fp8x4(out_v[0] * inv_s, out_v[1] * inv_s, out_v[2] * inv_s, out_v[3] * inv_s);
    uint32_t p1 = pack_fp8x4(out_v[4] * inv_s, out_v[5] * inv_s, out_v[6] * inv_s, out_v[7] * inv_s);
    *reinterpret_cast<uint2*>(bkeys_fp8 + (size_t)blk_global * CONST_D + d0) = make_uint2(p0, p1);
}

// ============================================================================
// Kernel 4A: Prefill FP8 Tensor Core Scoring
// Q: [B, M_q_per_b, 8, 128] FP8 + q_scale [B, M_q_per_b, 8] float2 (folded INV_SQRT_D)
// K: [B, N_comp_max, 128] FP8 + k_scale [B, N_comp_max] float2
// Output: scores_u16 [B, M_q_per_b, scores_stride] uint16_t (encode_score_u16)
// CTA: BQ=16 (BM=128), BN=128 per step (2-stage cp.async), 256 threads (4x2 warps)
// SMEM: sQ[128][128] (16 KB) + sK[2][128][128] (32 KB) + sK_scale[2][128] (2 KB) = 50 KB -> 4 CTAs/SM on H20!
// ============================================================================
__global__ __launch_bounds__(256, 3)
void scoring_prefill_fp8_kernel(
    const uint8_t* __restrict__ q_fp8,    // [B, M_q_per_b, 8, 128]
    const float2* __restrict__ q_scale,   // [B, M_q_per_b, 8]
    const uint8_t* __restrict__ k_fp8,    // [B, N_comp_max, 128]
    const float2* __restrict__ k_scale,   // [B, N_comp_max]
    uint16_t* __restrict__ scores_u16,    // [B, M_q_per_b, scores_stride]
    int B, int Tc, int i_start, int M_q_per_b, int N_comp_max, int scores_stride, int n_chunk
) {
    constexpr int BQ = 16;
    constexpr int BM = BQ * CONST_H; // 128
    constexpr int BN = 128;

    int num_q_tiles = (M_q_per_b + BQ - 1) / BQ;
    int q_tile = num_q_tiles - 1 - blockIdx.x; // LPT reverse schedule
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
    int warp_m = warp_id >> 1; // 0..3 (32 rows = 4 queries)
    int warp_n = warp_id & 1;  // 0..1 (64 cols, processed in 2 sub-tiles of 32 cols!)

    extern __shared__ uint8_t dyn_smem[];
    auto sQ = reinterpret_cast<uint8_t (*)[CONST_D]>(dyn_smem);                                      // 16 KB
    auto sK = reinterpret_cast<uint8_t (*)[BN][CONST_D]>(dyn_smem + BM * CONST_D);                   // 32 KB
    auto sKs = reinterpret_cast<float2 (*)[BN]>(dyn_smem + (BM + 2 * BN) * CONST_D);                 // 2 KB

    // Load Q_tile [128, 128] FP8 ONCE (128 * 8 = 1024 uint4s -> 4 per thread)
    const uint8_t* q_b = q_fp8 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = (q_end - q0) * CONST_H;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 256;
        int r = idx >> 3;   // 0..127
        int c16 = idx & 7;  // 0..7
        int sc = swz128B(r, c16);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[r][sc * 16], q_b + (size_t)(q0 * CONST_H + r) * CONST_D + c16 * 16);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc * 16]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    // Load this lane's Q scales into registers ONCE!
    const float2* qs_b = q_scale + (size_t)b * M_q_per_b * CONST_H;
    int g_id = lane >> 2; // 0..7
    int t_id = lane & 3;  // 0..3
    float2 sq_a[2], sq_b[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        sq_a[mi] = (r0 < q_valid_rows) ? qs_b[q0 * CONST_H + r0] : make_float2(0.0f, 0.0f);
        sq_b[mi] = (r1 < q_valid_rows) ? qs_b[q0 * CONST_H + r1] : make_float2(0.0f, 0.0f);
    }

    const uint8_t* k_b = k_fp8 + (size_t)b * N_comp_max * CONST_D;
    const float2* ks_b = k_scale + (size_t)b * N_comp_max;

    auto load_k_stage = [&](int stage, int n_off) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 256;
            int r = idx >> 3;   // 0..127
            int c16 = idx & 7;  // 0..7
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

    int a_ld_row_off = (lane & 15);
    int a_ld_k16 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k16 = ((lane >> 3) & 1);

    uint16_t* scores_b = scores_u16 + (size_t)b * M_q_per_b * scores_stride;

    for (int step = 0; step < n_steps; ++step) {
        int cur_st = step & 1;
        int nxt_st = cur_st ^ 1;
        if (step + 1 < n_steps) {
            load_k_stage(nxt_st, n_begin + (step + 1) * BN);
        }

        // Process warp's 64 columns in 2 sub-tiles of 32 columns (keeps regs <= 96 -> high occupancy!)
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int n_warp_off = warp_n * 64 + nh * 32;

            float acc0[2][4][4];
            float acc1[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc0[mi][ni][0] = acc0[mi][ni][1] = acc0[mi][ni][2] = acc0[mi][ni][3] = 0.0f;
                    acc1[mi][ni][0] = acc1[mi][ni][1] = acc1[mi][ni][2] = acc1[mi][ni][3] = 0.0f;
                }

            // First half: dims 0..63 (kk = 0, 1) -> acc0
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                int k16_base = kk * 2;
                uint32_t ra[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                    int sc = swz128B(r, k16_base + a_ld_k16);
                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 16]));
                }
                uint32_t rb[2][4];
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int r = n_warp_off + nj * 16 + b_ld_row_off;
                    int sc = swz128B(r, k16_base + b_ld_k16);
                    ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[cur_st][r][sc * 16]));
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        mma_m16n8k32_fp8(
                            acc0[mi][nj * 2 + 0][0], acc0[mi][nj * 2 + 0][1],
                            acc0[mi][nj * 2 + 0][2], acc0[mi][nj * 2 + 0][3],
                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                        );
                        mma_m16n8k32_fp8(
                            acc0[mi][nj * 2 + 1][0], acc0[mi][nj * 2 + 1][1],
                            acc0[mi][nj * 2 + 1][2], acc0[mi][nj * 2 + 1][3],
                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                        );
                    }
                }
            }

            // Second half: dims 64..127 (kk = 2, 3) -> acc1
            #pragma unroll
            for (int kk = 2; kk < 4; ++kk) {
                int k16_base = kk * 2;
                uint32_t ra[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                    int sc = swz128B(r, k16_base + a_ld_k16);
                    ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 16]));
                }
                uint32_t rb[2][4];
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    int r = n_warp_off + nj * 16 + b_ld_row_off;
                    int sc = swz128B(r, k16_base + b_ld_k16);
                    ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[cur_st][r][sc * 16]));
                }
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int nj = 0; nj < 2; ++nj) {
                        mma_m16n8k32_fp8(
                            acc1[mi][nj * 2 + 0][0], acc1[mi][nj * 2 + 0][1],
                            acc1[mi][nj * 2 + 0][2], acc1[mi][nj * 2 + 0][3],
                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                        );
                        mma_m16n8k32_fp8(
                            acc1[mi][nj * 2 + 1][0], acc1[mi][nj * 2 + 1][1],
                            acc1[mi][nj * 2 + 1][2], acc1[mi][nj * 2 + 1][3],
                            ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                        );
                    }
                }
            }

            // Combine two halves + ReLU + 8-head warp-shuffle sum + uint16_t encode
            float red[2][4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c_loc = n_warp_off + ni * 8 + t_id * 2;
                float2 sk0 = sKs[cur_st][c_loc];
                float2 sk1 = sKs[cur_st][c_loc + 1];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0 = acc0[mi][ni][0] * (sq_a[mi].x * sk0.x) + acc1[mi][ni][0] * (sq_a[mi].y * sk0.y);
                    float d1 = acc0[mi][ni][1] * (sq_a[mi].x * sk1.x) + acc1[mi][ni][1] * (sq_a[mi].y * sk1.y);
                    float d2 = acc0[mi][ni][2] * (sq_b[mi].x * sk0.x) + acc1[mi][ni][2] * (sq_b[mi].y * sk0.y);
                    float d3 = acc0[mi][ni][3] * (sq_b[mi].x * sk1.x) + acc1[mi][ni][3] * (sq_b[mi].y * sk1.y);
                    float v0 = fmaxf(0.0f, d0);
                    float v1 = fmaxf(0.0f, d1);
                    float v2 = fmaxf(0.0f, d2);
                    float v3 = fmaxf(0.0f, d3);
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
                    red[mi][ni][0] = v0;
                    red[mi][ni][1] = v1;
                    red[mi][ni][2] = v2;
                    red[mi][ni][3] = v3;
                }
            }

            int my_mi = (g_id >> 2);
            int my_ni = (g_id & 3);
            int col = n_begin + step * BN + n_warp_off + my_ni * 8 + t_id * 2;
            int q_idx0 = q0 + warp_m * 4 + my_mi * 2;
            int q_idx1 = q_idx0 + 1;

            if (q_idx0 < q_end && col + 1 < n_end) {
                uint32_t p = (uint32_t)encode_score_u16(red[my_mi][my_ni][0]) |
                             ((uint32_t)encode_score_u16(red[my_mi][my_ni][1]) << 16);
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) = p;
            } else if (q_idx0 < q_end && col < n_end) {
                scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(red[my_mi][my_ni][0]);
            }
            if (q_idx1 < q_end && col + 1 < n_end) {
                uint32_t p = (uint32_t)encode_score_u16(red[my_mi][my_ni][2]) |
                             ((uint32_t)encode_score_u16(red[my_mi][my_ni][3]) << 16);
                *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) = p;
            } else if (q_idx1 < q_end && col < n_end) {
                scores_b[(size_t)q_idx1 * scores_stride + col] = encode_score_u16(red[my_mi][my_ni][2]);
            }
        }

        if (step + 1 < n_steps) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// ============================================================================
// Kernel 4B: Ultra-Fast Fused Decode Key-Prep + FP8 Tensor Core Scoring
// Eliminates 98.5% of sincosf() via angle-step recurrence (+32 dt per iter)!
// Streaming .cs loads on cached_ik keep scores_u16 (16.8 MB) 100% hot in H20 L2!
// SMEM: sQ[64][128] (8 KB) + sK[64][128] (8 KB) + sKs[64] (512 B) = 16.5 KB -> 8+ CTAs/SM!
// ============================================================================
__global__ __launch_bounds__(128, 6)
void fused_decode_key_score_fp8_kernel(
    const uint8_t* __restrict__ q_fp8,           // [B, M_q_per_b, 8, 128]
    const float2* __restrict__ q_scale,          // [B, M_q_per_b, 8]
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
    int warp_m = warp_id >> 1; // 0..1 (32 rows = 4 queries)
    int warp_n = warp_id & 1;  // 0..1 (32 cols = 4 n8 tiles)

    __shared__ uint8_t sQ[BM][CONST_D]; // 8 KB
    __shared__ uint8_t sK[BN][CONST_D]; // 8 KB
    __shared__ float2 sKs[BN];          // 512 B

    // Load Q[b] [64, 128] FP8 ONCE (64 * 8 = 512 uint4s -> 4 per thread)
    const uint8_t* q_b = q_fp8 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = M_q_per_b * CONST_H;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 128;
        int r = idx >> 3;
        int c16 = idx & 7;
        int sc = swz128B(r, c16);
        if (r < q_valid_rows) {
            cp_async_ca_16(&sQ[r][sc * 16], q_b + (size_t)r * CONST_D + c16 * 16);
        } else {
            *reinterpret_cast<uint4*>(&sQ[r][sc * 16]) = make_uint4(0, 0, 0, 0);
        }
    }
    cp_async_commit();

    const float2* qs_b = q_scale + (size_t)b * M_q_per_b * CONST_H;
    int g_id = lane >> 2;
    int t_id = lane & 3;
    float2 sq_a[2], sq_b[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        sq_a[mi] = (r0 < q_valid_rows) ? qs_b[r0] : make_float2(0.0f, 0.0f);
        sq_b[mi] = (r1 < q_valid_rows) ? qs_b[r1] : make_float2(0.0f, 0.0f);
    }

    int lane16 = tid & 15;
    int half_warp_id = tid >> 4; // 0..7
    const unsigned hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    int d0 = lane16 * 8;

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

    // Initialize RoPE (cos, sin) ONCE at gn_start = n_begin + half_warp_id (only lane16 < 4 computes sincosf!)
    float c_cur[8], s_cur[8], cs32[8], sn32[8];
    if (lane16 < 8) {
        int fbase = (lane16 & 3) * 8;
        float pos0 = (float)((n_begin + half_warp_id) * CONST_BK);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            cs32[j] = c_cos_step32[fbase + j];
            sn32[j] = c_sin_step32[fbase + j];
            if (lane16 < 4) {
                sincosf(pos0 * c_inv_freq[fbase + j], &s_cur[j], &c_cur[j]);
            }
        }
    }
    // Broadcast c_cur, s_cur from lane16 0..3 to lane16 4..7!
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
    int a_ld_k16 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k16 = ((lane >> 3) & 1);

    cp_async_wait<0>();
    __syncthreads();

    for (int n0 = n_begin; n0 < n_end; n0 += BN) {
        // 8 half-warps each prepare 8 blocks (stride +8 -> dt = +32)
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int local_n = iter * 8 + half_warp_id;
            int gn = n0 + local_n;
            int c16 = lane16 >> 1;
            int sub8 = (lane16 & 1) * 8;
            int sc = swz128B(local_n, c16);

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

                float out_v[8];
                float local_max = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float partner = __shfl_xor_sync(hw_mask, v[j], 4, 16);
                    float y;
                    if (lane16 < 8) {
                        y = (lane16 < 4) ? (v[j] * c_cur[j] - partner * s_cur[j])
                                         : (v[j] * c_cur[j] + partner * s_cur[j]);
                        // Advance angle by +32 * inv_freq in 2 FMAs!
                        float nc = c_cur[j] * cs32[j] - s_cur[j] * sn32[j];
                        float ns = s_cur[j] * cs32[j] + c_cur[j] * sn32[j];
                        c_cur[j] = nc;
                        s_cur[j] = ns;
                    } else {
                        y = v[j];
                    }
                    out_v[j] = y;
                    local_max = fmaxf(local_max, fabsf(y));
                }

                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    local_max = fmaxf(local_max, __shfl_xor_sync(hw_mask, local_max, off, 8));
                }
                float inv_s = (local_max > 0.0f) ? (FP8_E4M3_MAX / local_max) : 0.0f;
                float max_other = __shfl_xor_sync(hw_mask, local_max, 8, 16);
                if (lane16 == 0) {
                    sKs[local_n] = make_float2(local_max * INV_FP8_E4M3_MAX, max_other * INV_FP8_E4M3_MAX);
                }
                uint32_t p0_f8 = pack_fp8x4(out_v[0] * inv_s, out_v[1] * inv_s, out_v[2] * inv_s, out_v[3] * inv_s);
                uint32_t p1_f8 = pack_fp8x4(out_v[4] * inv_s, out_v[5] * inv_s, out_v[6] * inv_s, out_v[7] * inv_s);
                *reinterpret_cast<uint2*>(&sK[local_n][sc * 16 + sub8]) = make_uint2(p0_f8, p1_f8);
            } else {
                if (lane16 == 0) sKs[local_n] = make_float2(0.0f, 0.0f);
                *reinterpret_cast<uint2*>(&sK[local_n][sc * 16 + sub8]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        // FP8 MMA Scoring: sQ[64][128] x sK[64][128]^T
        float acc0[2][4][4];
        float acc1[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc0[mi][ni][0] = acc0[mi][ni][1] = acc0[mi][ni][2] = acc0[mi][ni][3] = 0.0f;
                acc1[mi][ni][0] = acc1[mi][ni][1] = acc1[mi][ni][2] = acc1[mi][ni][3] = 0.0f;
            }

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k16_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k16_base + a_ld_k16);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 16]));
            }
            uint32_t rb[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k16_base + b_ld_k16);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[r][sc * 16]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k32_fp8(
                        acc0[mi][nj * 2 + 0][0], acc0[mi][nj * 2 + 0][1],
                        acc0[mi][nj * 2 + 0][2], acc0[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k32_fp8(
                        acc0[mi][nj * 2 + 1][0], acc0[mi][nj * 2 + 1][1],
                        acc0[mi][nj * 2 + 1][2], acc0[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                    );
                }
            }
        }

        #pragma unroll
        for (int kk = 2; kk < 4; ++kk) {
            int k16_base = kk * 2;
            uint32_t ra[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k16_base + a_ld_k16);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sQ[r][sc * 16]));
            }
            uint32_t rb[2][4];
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k16_base + b_ld_k16);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[r][sc * 16]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    mma_m16n8k32_fp8(
                        acc1[mi][nj * 2 + 0][0], acc1[mi][nj * 2 + 0][1],
                        acc1[mi][nj * 2 + 0][2], acc1[mi][nj * 2 + 0][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]
                    );
                    mma_m16n8k32_fp8(
                        acc1[mi][nj * 2 + 1][0], acc1[mi][nj * 2 + 1][1],
                        acc1[mi][nj * 2 + 1][2], acc1[mi][nj * 2 + 1][3],
                        ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]
                    );
                }
            }
        }

        float red[2][4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c_loc = warp_n * 32 + ni * 8 + t_id * 2;
            float2 sk0 = sKs[c_loc];
            float2 sk1 = sKs[c_loc + 1];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                float d0 = acc0[mi][ni][0] * (sq_a[mi].x * sk0.x) + acc1[mi][ni][0] * (sq_a[mi].y * sk0.y);
                float d1 = acc0[mi][ni][1] * (sq_a[mi].x * sk1.x) + acc1[mi][ni][1] * (sq_a[mi].y * sk1.y);
                float d2 = acc0[mi][ni][2] * (sq_b[mi].x * sk0.x) + acc1[mi][ni][2] * (sq_b[mi].y * sk0.y);
                float d3 = acc0[mi][ni][3] * (sq_b[mi].x * sk1.x) + acc1[mi][ni][3] * (sq_b[mi].y * sk1.y);
                float v0 = fmaxf(0.0f, d0);
                float v1 = fmaxf(0.0f, d1);
                float v2 = fmaxf(0.0f, d2);
                float v3 = fmaxf(0.0f, d3);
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
                red[mi][ni][0] = v0;
                red[mi][ni][1] = v1;
                red[mi][ni][2] = v2;
                red[mi][ni][3] = v3;
            }
        }

        int my_mi = (g_id >> 2);
        int my_ni = (g_id & 3);
        int col = n0 + warp_n * 32 + my_ni * 8 + t_id * 2;
        int q_idx0 = warp_m * 4 + my_mi * 2;
        int q_idx1 = q_idx0 + 1;

        if (q_idx0 < M_q_per_b && col + 1 < n_end) {
            uint32_t p = (uint32_t)encode_score_u16(red[my_mi][my_ni][0]) |
                         ((uint32_t)encode_score_u16(red[my_mi][my_ni][1]) << 16);
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col) = p;
        } else if (q_idx0 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col] = encode_score_u16(red[my_mi][my_ni][0]);
        }
        if (q_idx1 < M_q_per_b && col + 1 < n_end) {
            uint32_t p = (uint32_t)encode_score_u16(red[my_mi][my_ni][2]) |
                         ((uint32_t)encode_score_u16(red[my_mi][my_ni][3]) << 16);
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col) = p;
        } else if (q_idx1 < M_q_per_b && col < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col] = encode_score_u16(red[my_mi][my_ni][2]);
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 5: Ultra-Fast 2-Pass U16 Radix-Select Top-512 + 2048-Chunk Collect + Expand
// - 10-bit (1024 bins) + 6-bit (64 bins) with __match_any_sync warp aggregation
// - Vectorized uint4 (8 uint16_t) loads
// - 2048 elements per chunk in order-preserving collect (7x-32x fewer barriers!)
// - Only ~22.5 KB SMEM -> 4+ blocks/SM on H20!
// ============================================================================
__device__ __forceinline__ void warp_hist_add(uint32_t* hist, uint32_t bin) {
    unsigned active = __activemask();
    unsigned peers = __match_any_sync(active, bin);
    int leader = __ffs(peers) - 1;
    if ((threadIdx.x & 31) == leader) {
        atomicAdd(&hist[bin], __popc(peers));
    }
}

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

__device__ __forceinline__ void find_radix_bucket_1024(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int t_sum = 0;
    int base_rev = tid * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        t_sum += s_hist[1023 - (base_rev + k)];
    }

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
        for (int k = 0; k < 4; ++k) {
            int bin = 1023 - (base_rev + k);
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

__device__ __forceinline__ void find_radix_bucket_64(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
    // Only warp 0 scans all 64 bins (2 bins per lane -> 5 shuffles, 1 sync!)
    int tid = threadIdx.x;
    if (tid < 32) {
        int b_hi = 63 - tid * 2;
        int b_lo = b_hi - 1;
        int c_hi = s_hist[b_hi];
        int c_lo = s_hist[b_lo];
        int sum2 = c_hi + c_lo;
        int inc = sum2;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int up = __shfl_up_sync(0xffffffff, inc, d);
            if (tid >= d) inc += up;
        }
        int start = inc - sum2;
        if (start < target && target <= inc) {
            if (start + c_hi >= target) {
                s_warp_sums[8] = b_hi;
                s_warp_sums[9] = start;
            } else {
                s_warp_sums[8] = b_lo;
                s_warp_sums[9] = start + c_hi;
            }
        }
    }
    __syncthreads();
    out_bucket = s_warp_sums[8];
    out_gt = s_warp_sums[9];
}

__global__ __launch_bounds__(256, 4)
void radix_topk_u16_expand_kernel(
    const uint16_t* __restrict__ scores_u16, // [B, M_q_per_b, scores_stride]
    int* __restrict__ out,                   // [B, Tq, topk]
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

    // SMEM: 16 KB keys + 4 KB hist + 2 KB sel + 48 B warp = 22.1 KB
    __shared__ uint16_t s_keys[8192];
    __shared__ uint32_t s_hist[1024];
    __shared__ int s_sel[CONST_COMP];
    __shared__ int s_warp[12];

    const bool use_smem = (N <= 8192);
    const int n_vec8 = N >> 3;

    // ---- Pass 1: top 10 bits (key >> 6, 1024 bins) with vectorized uint4 loads ----
    #pragma unroll
    for (int k = tid; k < 1024; k += 256) s_hist[k] = 0;
    __syncthreads();

    const uint4* src8 = reinterpret_cast<const uint4*>(row_scores);
    uint4* smem8 = reinterpret_cast<uint4*>(s_keys);

    for (int v = tid; v < n_vec8; v += 256) {
        uint4 pack = src8[v];
        if (use_smem) smem8[v] = pack;
        const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            warp_hist_add(s_hist, (uint32_t)(k8[j] >> 6));
        }
    }
    int tail_start = n_vec8 << 3;
    if (tail_start + tid < N) {
        uint16_t kv = row_scores[tail_start + tid];
        if (use_smem) s_keys[tail_start + tid] = kv;
        warp_hist_add(s_hist, (uint32_t)(kv >> 6));
    }
    __syncthreads();

    int b1, gt1;
    find_radix_bucket_1024(s_hist, CONST_COMP, s_warp, b1, gt1);
    int rem = CONST_COMP - gt1;
    uint32_t threshold = (uint32_t)b1 << 6;
    bool exact_cut_gt = false;

    if ((int)s_hist[b1] == rem) {
        exact_cut_gt = true;
    } else {
        // ---- Pass 2: bottom 6 bits (key & 63, 64 bins) ----
        if (tid < 64) s_hist[tid] = 0;
        __syncthreads();

        const uint4* p2_src = use_smem ? smem8 : src8;
        for (int v = tid; v < n_vec8; v += 256) {
            uint4 pack = p2_src[v];
            const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t kv = k8[j];
                if ((kv >> 6) == (uint32_t)b1) {
                    warp_hist_add(s_hist, kv & 63u);
                }
            }
        }
        if (tail_start + tid < N) {
            uint32_t kv = use_smem ? s_keys[tail_start + tid] : row_scores[tail_start + tid];
            if ((kv >> 6) == (uint32_t)b1) {
                warp_hist_add(s_hist, kv & 63u);
            }
        }
        __syncthreads();

        int b2, gt2;
        find_radix_bucket_64(s_hist, rem, s_warp, b2, gt2);
        rem -= gt2;
        threshold |= (uint32_t)b2;
        if ((int)s_hist[b2] == rem) {
            exact_cut_gt = true;
        }
    }

    // ---- Fast 2048-elements-per-chunk order-preserving collect ----
    int eq_seen = 0;
    int out_pos = 0;
    const uint16_t* k_ptr = use_smem ? s_keys : row_scores;
    const uint4* k_ptr8 = reinterpret_cast<const uint4*>(k_ptr);

    for (int base = 0; base < N; base += 2048) {
        int n0 = base + (tid << 3); // 8 consecutive indices per thread!
        uint16_t kv[8];
        if (n0 + 8 <= N) {
            uint4 pack = k_ptr8[n0 >> 3];
            *reinterpret_cast<uint4*>(kv) = pack;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                kv[j] = (n0 + j < N) ? k_ptr[n0 + j] : 0u;
            }
        }

        uint8_t sel_mask = 0;
        int my_sel = 0;
        if (exact_cut_gt) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (n0 + j < N && (uint32_t)kv[j] >= threshold) {
                    sel_mask |= (1u << j);
                    my_sel++;
                }
            }
        } else {
            uint8_t gt_mask = 0, eq_mask = 0;
            int my_eq = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (n0 + j < N) {
                    uint32_t k = kv[j];
                    if (k > threshold) {
                        gt_mask |= (1u << j);
                    } else if (k == threshold) {
                        eq_mask |= (1u << j);
                        my_eq++;
                    }
                }
            }
            int chunk_eq = 0;
            int eq_prefix = block_excl_scan_int(my_eq, chunk_eq, s_warp);
            int eq_rank = eq_seen + eq_prefix;
            eq_seen += chunk_eq;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (gt_mask & (1u << j)) {
                    sel_mask |= (1u << j);
                    my_sel++;
                } else if (eq_mask & (1u << j)) {
                    if (eq_rank < rem) {
                        sel_mask |= (1u << j);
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
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (sel_mask & (1u << j)) {
                    s_sel[pos++] = n0 + j;
                }
            }
        }
        out_pos += chunk_sel;
        if (out_pos >= CONST_COMP) break;
    }
    __syncthreads();

    // ---- Vectorized coalesced int4 expansion ----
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
    const bool use_fp8_proj = (M_q >= 512);
    const int split_k = (M_q <= 128) ? 12 : 6;
    const int M_h_total = batch * t_q;

    // Workspace layout
    size_t sz_h_fp8     = use_fp8_proj ? align256((size_t)M_h_total * CONST_E) : 0;
    size_t sz_h_scale   = use_fp8_proj ? align256((size_t)M_h_total * sizeof(float)) : 0;
    size_t sz_wq_fp8    = use_fp8_proj ? align256((size_t)CONST_HD * CONST_E) : 0;
    size_t sz_wq_scale  = use_fp8_proj ? align256((size_t)CONST_HD * sizeof(float)) : 0;
    size_t sz_wk_fp8    = (use_fp8_proj && M_k > 0) ? align256((size_t)CONST_D * CONST_E) : 0;
    size_t sz_wk_scale  = (use_fp8_proj && M_k > 0) ? align256((size_t)CONST_D * sizeof(float)) : 0;

    size_t sz_q_fp8     = align256((size_t)M_q * CONST_HD);
    size_t sz_q_scale   = align256((size_t)M_q * CONST_H * sizeof(float2));
    size_t sz_q_partial = (!use_fp8_proj) ? align256((size_t)split_k * M_q * CONST_HD * sizeof(float)) : 0;
    size_t sz_ik_new    = (M_k > 0) ? align256((size_t)M_k * CONST_D * sizeof(float)) : 0;
    size_t sz_bkeys_fp8 = (!use_fused_decode) ? align256((size_t)batch * N_comp_max * CONST_D) : 0;
    size_t sz_bkeys_sc  = (!use_fused_decode) ? align256((size_t)batch * N_comp_max * sizeof(float2)) : 0;
    size_t sz_scores    = align256((size_t)M_q * scores_stride * sizeof(uint16_t));

    size_t total_ws = sz_h_fp8 + sz_h_scale + sz_wq_fp8 + sz_wq_scale + sz_wk_fp8 + sz_wk_scale
                    + sz_q_fp8 + sz_q_scale + sz_q_partial + sz_ik_new
                    + sz_bkeys_fp8 + sz_bkeys_sc + sz_scores;
    char* ws = reinterpret_cast<char*>(g_ws.ensure(total_ws));
    size_t off = 0;

    uint8_t* h_fp8      = use_fp8_proj ? reinterpret_cast<uint8_t*>(ws + off) : nullptr; off += sz_h_fp8;
    float*   h_scale    = use_fp8_proj ? reinterpret_cast<float*>(ws + off)   : nullptr; off += sz_h_scale;
    uint8_t* wq_fp8     = use_fp8_proj ? reinterpret_cast<uint8_t*>(ws + off) : nullptr; off += sz_wq_fp8;
    float*   wq_scale   = use_fp8_proj ? reinterpret_cast<float*>(ws + off)   : nullptr; off += sz_wq_scale;
    uint8_t* wk_fp8     = (use_fp8_proj && M_k > 0) ? reinterpret_cast<uint8_t*>(ws + off) : nullptr; off += sz_wk_fp8;
    float*   wk_scale   = (use_fp8_proj && M_k > 0) ? reinterpret_cast<float*>(ws + off)   : nullptr; off += sz_wk_scale;

    uint8_t* q_fp8      = reinterpret_cast<uint8_t*>(ws + off); off += sz_q_fp8;
    float2*  q_scale    = reinterpret_cast<float2*>(ws + off);  off += sz_q_scale;
    float*   q_partial  = (!use_fp8_proj) ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_q_partial;
    float*   ik_new     = (M_k > 0) ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_ik_new;
    uint8_t* bkeys_fp8  = (!use_fused_decode) ? reinterpret_cast<uint8_t*>(ws + off) : nullptr; off += sz_bkeys_fp8;
    float2*  bkeys_sc   = (!use_fused_decode) ? reinterpret_cast<float2*>(ws + off)  : nullptr; off += sz_bkeys_sc;
    uint16_t* scores    = reinterpret_cast<uint16_t*>(ws + off); off += sz_scores;

    // 1. Q Projection + RMSNorm + Partial RoPE -> q_fp8 + q_scale
    if (use_fp8_proj) {
        int q_rows = M_h_total + CONST_HD + (M_k > 0 ? CONST_D : 0);
        quantize_prefill_inputs_fp8_kernel<<<q_rows, 128>>>(
            hidden_new, w_q, w_k, h_fp8, h_scale, wq_fp8, wq_scale, wk_fp8, wk_scale,
            M_h_total, (M_k > 0) ? 1 : 0
        );
        dim3 grid((M_q + 63) / 64, CONST_H);
        q_proj_norm_rope_fp8_prefill_kernel<<<grid, 128>>>(
            h_fp8, h_scale, wq_fp8, wq_scale, q_norm_w, q_fp8, q_scale,
            batch, t_q, t_c, i_start, M_q_per_b
        );
    } else {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_bf16_kernel<<<grid, 128>>>(
            hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k
        );
        int total_warps = M_q * CONST_H;
        q_splitk_reduce_norm_rope_fp8_kernel<<<(total_warps + 7) / 8, 256>>>(
            q_partial, q_norm_w, q_fp8, q_scale, M_q, M_q_per_b, t_c, i_start, split_k
        );
    }

    // 2. Key Preparation + Scoring
    if (use_fused_decode) {
        int n_chunk = (N_comp_max >= 16384) ? 512 : 128;
        dim3 grid((N_comp_max + n_chunk - 1) / n_chunk, batch);
        fused_decode_key_score_fp8_kernel<<<grid, 128>>>(
            q_fp8, q_scale, cached_ik, k_norm_w, scores,
            batch, t_c, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    } else {
        if (M_k > 0) {
            if (use_fp8_proj) {
                k_proj_fp8_kernel<<<(M_k + 63) / 64, 128>>>(
                    h_fp8, h_scale, wk_fp8, wk_scale, ik_new, batch, t_q, M_k_per_b
                );
            } else {
                k_proj_bf16_kernel<<<(M_k + 63) / 64, 128>>>(
                    hidden_new, w_k, ik_new, batch, t_q, M_k_per_b
                );
            }
        }
        int total_blocks = batch * N_comp_max;
        prepare_block_keys_fp8_kernel<<<(total_blocks + 7) / 8, 128>>>(
            cached_ik, ik_new, k_norm_w, bkeys_fp8, bkeys_sc, batch, t_c, M_k_per_b, N_comp_max
        );
        int n_chunk = (N_comp_max >= 4096) ? 2048 : 1024;
        dim3 grid((M_q_per_b + 15) / 16, (N_comp_max + n_chunk - 1) / n_chunk, batch);
        static bool smem_configured = false;
        constexpr size_t score_smem = (128 + 2 * 128) * CONST_D + 2 * 128 * sizeof(float2);
        if (!smem_configured) {
            cudaFuncSetAttribute(scoring_prefill_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, score_smem);
            smem_configured = true;
        }
        scoring_prefill_fp8_kernel<<<grid, 256, score_smem>>>(
            q_fp8, q_scale, bkeys_fp8, bkeys_sc, scores,
            batch, t_c, i_start, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    }

    // 3. Ultra-fast 2-Pass U16 Radix-Select Top-512 + Expand
    radix_topk_u16_expand_kernel<<<M_q, 256>>>(
        scores, out, batch, t_q, t_c, i_start, M_q_per_b, scores_stride, topk
    );
}
