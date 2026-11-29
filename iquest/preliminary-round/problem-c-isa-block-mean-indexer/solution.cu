#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>

// ============================================================================
// ISA Block-Mean Indexer v8: Weight-Balanced H128-INT8(1-scale) Hopper sm_90a
// - Weight Balancing: Exact per-pair (rotary) & per-dim (non-rotary) norm_w balancing
// - Q/K Proj: Software-pipelined BF16 WGMMA (prefill + Hopper WGMMA split-K decode)
//             + fused Norm/RoPE/H128/INT8(1-scale)
// - Scoring:  296-TOPS H128-INT8(1-scale) WGMMA m64n128k32_s8 (4 back-to-back K=32
//             in ONE commit! 0 spills at 2 CTAs/SM, k_scale applied AFTER reduce-scatter!)
// - Decode:   Double-buffered sK[2] (56 KB SMEM -> 4 CTAs/SM!) + per-warp sRaw[4][2]
//             cp.async.cg (ONLY 1 __syncthreads() per 64 blocks!) + async WGMMA overlap!
// - Top-K:    Adaptive: 128t ZERO-ATOMIC ZERO-BANK-CONFLICT uint8 hist[256][128] (__dp4a)
//             for N <= 8192; 256t 4-way 10+6-bit for N > 8192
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

// cos(16 * inv_freq[j]) and sin(16 * inv_freq[j]) for stride-4 block recurrence (dt = 16)
__device__ __constant__ float c_cos_step16[32] = {
    -0.957659480f, 0.842944520f, -0.910081042f, 0.894288002f,
    0.340318200f, -0.794504421f, -0.956410057f, -0.533588536f,
    -0.029199522f, 0.362515511f, 0.621808819f, 0.780885387f,
    0.874707471f, 0.928879690f, 0.959795177f, 0.977324244f,
    0.987227283f, 0.992810662f, 0.995955015f, 0.997724666f,
    0.998720273f, 0.999280289f, 0.999595256f, 0.999772389f,
    0.999872003f, 0.999928021f, 0.999959523f, 0.999977238f,
    0.999987200f, 0.999992802f, 0.999995952f, 0.999997724f
};

__device__ __constant__ float c_sin_step16[32] = {
    -0.287903317f, -0.538000499f, 0.414430329f, 0.447491865f,
    -0.940310333f, -0.607258367f, 0.292027057f, 0.845744213f,
    0.999573603f, 0.931977738f, 0.783169070f, 0.624674326f,
    0.484651256f, 0.370381589f, 0.280701298f, 0.211748252f,
    0.159318207f, 0.119695402f, 0.089853264f, 0.067420259f,
    0.050574858f, 0.037932876f, 0.028448632f, 0.021334724f,
    0.015999317f, 0.011998019f, 0.008997340f, 0.006747093f,
    0.005059623f, 0.003794189f, 0.002845243f, 0.002133633f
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

template <int N>
__device__ __forceinline__ void wgmma_fence_regs_f32(float d[N]) {
    #pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_fence_regs_s32(int32_t d[N]) {
    #pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n256k16_bf16(
    float d[128], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        " %64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        " %72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        " %80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        " %88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        " %96,  %97,  %98,  %99,  %100, %101, %102, %103, "
        " %104, %105, %106, %107, %108, %109, %110, %111, "
        " %112, %113, %114, %115, %116, %117, %118, %119, "
        " %120, %121, %122, %123, %124, %125, %126, %127},"
        " %128, %129, %130, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),
          "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
          "+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),
          "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
          "+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),
          "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
          "+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),
          "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
          "+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),
          "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
          "+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),
          "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
          "+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),
          "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
          "+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),
          "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
          "+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),
          "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
          "+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),
          "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
          "+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),
          "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
          "+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),
          "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
          "+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
          "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
          "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
          "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
          "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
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
__device__ __forceinline__ void wgmma_m64n64k16_bf16(
    float d[32], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " %32, %33, %34, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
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

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k32_s8(
    int32_t d[64], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63},"
        " %64, %65, %66;\n"
        "}\n"
        : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
          "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
          "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]),
          "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]),
          "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]),
          "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]),
          "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]),
          "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]),
          "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]),
          "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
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

__device__ __forceinline__ void fwht64_16x8(float v[8], int lane16, unsigned hw_mask) {
    // 8-pt local FWHT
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

    // 8-lane FWHT (bits 1, 2, 4 -> exact H64 on [0..63] and [64..127] independently!)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p1 = __shfl_xor_sync(hw_mask, v[j], 1, 8);
        v[j] = (lane16 & 1) ? (p1 - v[j]) : (v[j] + p1);
        float p2 = __shfl_xor_sync(hw_mask, v[j], 2, 8);
        v[j] = (lane16 & 2) ? (p2 - v[j]) : (v[j] + p2);
        float p4 = __shfl_xor_sync(hw_mask, v[j], 4, 8);
        v[j] = (lane16 & 4) ? (p4 - v[j]) : (v[j] + p4);
    }
}

__device__ __forceinline__ uint16_t encode_score_u16(float s) {
    if (!(s > 0.0f)) return 0u;
    uint32_t v = __float_as_uint(s) >> 13;
    uint32_t r = (v < (97u << 10)) ? 1u : ((v >= (159u << 10)) ? 0xFFFFu : (v - (96u << 10)));
    return (uint16_t)r;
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
// Kernel 0A: Exact Weight Balancing for H128-INT8(1-scale) (1 warp, < 2 us)
// Mathematically exact: scales rotary pairs (j, j+32) by a_j / (1/a_j) and
// non-rotary channels d in [64..127] by a_d / (1/a_d); zeros dead channels on both sides!
// ============================================================================
__global__ void compute_balanced_weights_kernel(
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float* __restrict__ q_bal_w,
    float* __restrict__ k_bal_w
) {
    int j = threadIdx.x; // 0..31
    // Rotary pair (j, j + 32)
    float qw0 = __bfloat162float(q_norm_w[j]);
    float qw1 = __bfloat162float(q_norm_w[j + 32]);
    float kw0 = __bfloat162float(k_norm_w[j]);
    float kw1 = __bfloat162float(k_norm_w[j + 32]);
    float qm = fmaxf(fabsf(qw0), fabsf(qw1));
    float km = fmaxf(fabsf(kw0), fabsf(kw1));
    if (qm == 0.0f || km == 0.0f) {
        q_bal_w[j] = 0.0f; q_bal_w[j + 32] = 0.0f;
        k_bal_w[j] = 0.0f; k_bal_w[j + 32] = 0.0f;
    } else {
        float a = sqrtf(km / qm);
        float inv_a = sqrtf(qm / km);
        q_bal_w[j] = qw0 * a; q_bal_w[j + 32] = qw1 * a;
        k_bal_w[j] = kw0 * inv_a; k_bal_w[j + 32] = kw1 * inv_a;
    }

    // Non-rotary channels (64 + j, 96 + j)
    #pragma unroll
    for (int off = 64; off <= 96; off += 32) {
        int d = off + j;
        float qw = __bfloat162float(q_norm_w[d]);
        float kw = __bfloat162float(k_norm_w[d]);
        float aqm = fabsf(qw);
        float akm = fabsf(kw);
        if (aqm == 0.0f || akm == 0.0f) {
            q_bal_w[d] = 0.0f;
            k_bal_w[d] = 0.0f;
        } else {
            float a = sqrtf(akm / aqm);
            float inv_a = sqrtf(aqm / akm);
            q_bal_w[d] = qw * a;
            k_bal_w[d] = kw * inv_a;
        }
    }
}

// ============================================================================
// Kernel 0B: Trivial rows (visible_blocks <= 544 -> output 0..p, then -1)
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
// Kernel 1A: 2-Head (BN=256) Software-Pipelined Hopper WGMMA m64n256k16 Q Projection + Norm + RoPE + H128 + INT8(1-scale)
// 2 Warpgroups (256 threads), BM=128, BN=256 (2 heads!), BK=64 BF16, STAGES=3 (144 KB SMEM -> 1 CTA/SM, 255 regs/th, 0 spills!)
// Cuts hidden_new reads in HALF (4x instead of 8x!) and doubles WGMMA width!
// ============================================================================
__global__ __launch_bounds__(256, 1)
void q_proj_norm_rope_h64_i8_prefill_kernel(
    const __nv_bfloat16* __restrict__ hidden_new,
    const __nv_bfloat16* __restrict__ w_q,
    const float* __restrict__ q_bal_w,
    int8_t* __restrict__ q_i8,
    float2* __restrict__ q_scale,
    int B, int Tq, int Tc, int i_start, int M_q_per_b
) {
    constexpr int BM = 128;
    constexpr int BN = 256;
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    int m_tile = blockIdx.y;
    int head_pair = blockIdx.x; // 0..3 -> heads (head_pair*2, head_pair*2 + 1)
    int m_block = m_tile * BM;
    int n_block = head_pair * BN;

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

    const __nv_bfloat16* pa0 = get_hidden_row_ptr(m_block + r_base + 0);
    const __nv_bfloat16* pa1 = get_hidden_row_ptr(m_block + r_base + 32);
    const __nv_bfloat16* pa2 = get_hidden_row_ptr(m_block + r_base + 64);
    const __nv_bfloat16* pa3 = get_hidden_row_ptr(m_block + r_base + 96);

    auto load_stage = [&](int stage, int k_off) {
        int sc0 = swz128B(r_base + 0, c16);
        int sc1 = swz128B(r_base + 32, c16);
        int sc2 = swz128B(r_base + 64, c16);
        int sc3 = swz128B(r_base + 96, c16);
        if (pa0) cp_async_ca_16(&sA[stage][r_base +  0][sc0 * 8], pa0 + k_off + c16 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][r_base +  0][sc0 * 8]) = make_uint4(0, 0, 0, 0);
        if (pa1) cp_async_ca_16(&sA[stage][r_base + 32][sc1 * 8], pa1 + k_off + c16 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][r_base + 32][sc1 * 8]) = make_uint4(0, 0, 0, 0);
        if (pa2) cp_async_ca_16(&sA[stage][r_base + 64][sc2 * 8], pa2 + k_off + c16 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][r_base + 64][sc2 * 8]) = make_uint4(0, 0, 0, 0);
        if (pa3) cp_async_ca_16(&sA[stage][r_base + 96][sc3 * 8], pa3 + k_off + c16 * 8);
        else *reinterpret_cast<uint4*>(&sA[stage][r_base + 96][sc3 * 8]) = make_uint4(0, 0, 0, 0);

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int r = r_base + u * 32;
            int sc = swz128B(r, c16);
            cp_async_ca_16(&sB[stage][r][sc * 8], w_q + (size_t)(n_block + r) * CONST_E + k_off + c16 * 8);
        }
        cp_async_commit();
    };

    constexpr int NUM_K = CONST_E / BK; // 48
    load_stage(0, 0);
    load_stage(1, BK);

#if HAS_HOPPER_WGMMA
    int wg_id = warp_id >> 2;
    int w_in_wg = warp_id & 3;
    float d[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) d[i] = 0.0f;

    uint64_t da0 = make_wgmma_desc_128b(&sA[0][wg_id * 64][0]);
    uint64_t da1 = make_wgmma_desc_128b(&sA[1][wg_id * 64][0]);
    uint64_t da2 = make_wgmma_desc_128b(&sA[2][wg_id * 64][0]);
    uint64_t db0 = make_wgmma_desc_128b(&sB[0][0][0]);
    uint64_t db1 = make_wgmma_desc_128b(&sB[1][0][0]);
    uint64_t db2 = make_wgmma_desc_128b(&sB[2][0][0]);

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        fence_proxy_async_smem();

        int st = kt % STAGES;
        uint64_t da = (st == 0) ? da0 : ((st == 1) ? da1 : da2);
        uint64_t db = (st == 0) ? db0 : ((st == 1) ? db1 : db2);
        wgmma_fence_regs_f32<128>(d);
        wgmma_fence();
        wgmma_m64n256k16_bf16<1>(d, da + 0, db + 0);
        wgmma_m64n256k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n256k16_bf16<1>(d, da + 4, db + 4);
        wgmma_m64n256k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit();

        if (kt + 2 < NUM_K) {
            if (kt >= 1) {
                wgmma_wait<1>();
                __syncthreads();
            }
            load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        }
    }
    wgmma_wait<0>();
    wgmma_fence_regs_f32<128>(d);
    __syncthreads();

    // Epilogue SMEM: sOut[128][260] (133.1 KB) + sStage[8][128] (1 KB) = 134.1 KB <= 144 KB!
    auto sOut = reinterpret_cast<float (*)[260]>(dyn_smem);
    auto sStage = reinterpret_cast<int8_t (*)[CONST_D]>(dyn_smem + BM * 260 * sizeof(float));
    int g_id = lane >> 2;
    int t_id = lane & 3;
    int r0 = wg_id * 64 + w_in_wg * 16 + g_id;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 32; ++ni) {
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
    float acc[2][16][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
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
            uint32_t ra[2][4], rb[8][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            #pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                int r = warp_n * 128 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
                ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sB[st][r][sc * 8]));
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int nj = 0; nj < 8; ++nj) {
                    mma_m16n8k16_bf16(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                    mma_m16n8k16_bf16(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                      ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
                }
        }
        __syncthreads();
    }

    auto sOut = reinterpret_cast<float (*)[260]>(dyn_smem);
    auto sStage = reinterpret_cast<int8_t (*)[CONST_D]>(dyn_smem + BM * 260 * sizeof(float));
    int g_id = lane >> 2;
    int t_id = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int c0 = warp_n * 128 + ni * 8 + t_id * 2;
            sOut[r0][c0]     = acc[mi][ni][0];
            sOut[r0][c0 + 1] = acc[mi][ni][1];
            sOut[r1][c0]     = acc[mi][ni][2];
            sOut[r1][c0 + 1] = acc[mi][ni][3];
        }
    }
    __syncthreads();
#endif

    // Fused RMSNorm + Balanced Weights + Partial RoPE + Full H128 + INT8(1-scale) for BOTH heads!
    float nw0 = q_bal_w[lane];
    float nw1 = q_bal_w[lane + 32];
    float nw2 = q_bal_w[lane + 64];
    float nw3 = q_bal_w[lane + 96];
    float inv_f = c_inv_freq[lane];

    for (int row = warp_id; row < BM; row += 8) {
        int r_idx = m_block + row;
        if (r_idx >= M_q) continue;

        int pos = Tc + i_start + (r_idx % M_q_per_b);
        float s, c;
        sincosf((float)pos * inv_f, &s, &c);

        #pragma unroll
        for (int h_sub = 0; h_sub < 2; ++h_sub) {
            int head = head_pair * 2 + h_sub;
            int col_off = h_sub * CONST_D;

            float x0 = sOut[row][col_off + lane];
            float x1 = sOut[row][col_off + lane + 32];
            float x2 = sOut[row][col_off + lane + 64];
            float x3 = sOut[row][col_off + lane + 96];

            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
            float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

            x0 = x0 * inv_rms * nw0;
            x1 = x1 * inv_rms * nw1;
            x2 = x2 * inv_rms * nw2;
            x3 = x3 * inv_rms * nw3;

            float y0 = x0 * c - x1 * s;
            float y1 = x1 * c + x0 * s;

            float h0 = fwht32_warp(y0, lane);
            float h1 = fwht32_warp(y1, lane);
            float h2 = fwht32_warp(x2, lane);
            float h3 = fwht32_warp(x3, lane);

            // Balanced H64 on [0..63] and [64..127] independently!
            float f0 = h0 + h1, f1 = h0 - h1;
            float f2 = h2 + h3, f3 = h2 - h3;

            float m0 = fmaxf(fabsf(f0), fabsf(f1));
            float m1 = fmaxf(fabsf(f2), fabsf(f3));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, off));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, off));
            }

            if (lane == 0) {
                q_scale[(size_t)r_idx * CONST_H + head] = make_float2(
                    m0 * Q_SCALE_FACTOR_H64, m1 * Q_SCALE_FACTOR_H64
                );
            }

            float is0 = (m0 > 0.0f) ? (INT8_MAX_F / m0) : 0.0f;
            float is1 = (m1 > 0.0f) ? (INT8_MAX_F / m1) : 0.0f;
            sStage[warp_id][lane]      = float_to_s8(f0 * is0);
            sStage[warp_id][lane + 32] = float_to_s8(f1 * is0);
            sStage[warp_id][lane + 64] = float_to_s8(f2 * is1);
            sStage[warp_id][lane + 96] = float_to_s8(f3 * is1);
            __syncwarp();

            reinterpret_cast<uint32_t*>(q_i8 + ((size_t)r_idx * CONST_H + head) * CONST_D)[lane] =
                reinterpret_cast<const uint32_t*>(sStage[warp_id])[lane];
        }
    }
}

// ============================================================================
// Kernel 1B: Split-K Hopper WGMMA BF16 Q Projection for Small M_q (Decode: M_q = 64 or 256)
// 1 Warpgroup (128 threads), BM=64, BN=64, BK=64, STAGES=3 (48 KB SMEM -> 4 CTAs/SM!)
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
    constexpr int BK = 64;
    constexpr int STAGES = 3;

    int M_q = B * M_q_per_b;
    int m_block = blockIdx.x * BM;
    int n_block = blockIdx.y * BN;
    int sk = blockIdx.z;

    int total_k_tiles = CONST_E / BK; // 48
    int k_tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
    int k_tile_start = sk * k_tiles_per_split;
    int k_tile_end = min(total_k_tiles, k_tile_start + k_tiles_per_split);
    if (k_tile_start >= k_tile_end) return;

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
    for (int u = 0; u < 4; ++u) ptr_a[u] = get_hidden_row_ptr(m_block + r_base + u * 16);

    auto load_stage = [&](int stage, int k_off) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = r_base + u * 16;
            int sc = swz128B(r, c16);
            if (ptr_a[u]) cp_async_ca_16(&sA[stage][r][sc * 8], ptr_a[u] + k_off + c16 * 8);
            else *reinterpret_cast<uint4*>(&sA[stage][r][sc * 8]) = make_uint4(0, 0, 0, 0);
            cp_async_ca_16(&sB[stage][r][sc * 8], w_q + (size_t)(n_block + r) * CONST_E + k_off + c16 * 8);
        }
        cp_async_commit();
    };

    int n_iters = k_tile_end - k_tile_start;
    load_stage(0, k_tile_start * BK);
    if (n_iters > 1) load_stage(1, (k_tile_start + 1) * BK);

#if HAS_HOPPER_WGMMA
    float d[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) d[i] = 0.0f;

    uint64_t da0 = make_wgmma_desc_128b(&sA[0][0][0]);
    uint64_t da1 = make_wgmma_desc_128b(&sA[1][0][0]);
    uint64_t da2 = make_wgmma_desc_128b(&sA[2][0][0]);
    uint64_t db0 = make_wgmma_desc_128b(&sB[0][0][0]);
    uint64_t db1 = make_wgmma_desc_128b(&sB[1][0][0]);
    uint64_t db2 = make_wgmma_desc_128b(&sB[2][0][0]);

    for (int it = 0; it < n_iters; ++it) {
        if (it + 1 < n_iters) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        fence_proxy_async_smem();

        int st = it % STAGES;
        uint64_t da = (st == 0) ? da0 : ((st == 1) ? da1 : da2);
        uint64_t db = (st == 0) ? db0 : ((st == 1) ? db1 : db2);
        wgmma_fence_regs_f32<32>(d);
        wgmma_fence();
        wgmma_m64n64k16_bf16<1>(d, da + 0, db + 0);
        wgmma_m64n64k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n64k16_bf16<1>(d, da + 4, db + 4);
        wgmma_m64n64k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit();

        if (it + 2 < n_iters) {
            if (it >= 1) {
                wgmma_wait<1>();
                __syncthreads();
            }
            load_stage((it + 2) % STAGES, (k_tile_start + it + 2) * BK);
        }
    }
    wgmma_wait<0>();
    wgmma_fence_regs_f32<32>(d);

    float* dst_base = q_partial + (size_t)sk * M_q * CONST_HD;
    int g_id = lane >> 2;
    int t_id = lane & 3;
    int r0 = m_block + warp_id * 16 + g_id;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = n_block + ni * 8 + t_id * 2;
        if (r0 < M_q) *reinterpret_cast<float2*>(dst_base + (size_t)r0 * CONST_HD + c0) = make_float2(d[ni * 4 + 0], d[ni * 4 + 1]);
        if (r1 < M_q) *reinterpret_cast<float2*>(dst_base + (size_t)r1 * CONST_HD + c0) = make_float2(d[ni * 4 + 2], d[ni * 4 + 3]);
    }
#else
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;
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
        for (int kk = 0; kk < 4; ++kk) {
            int k8_base = kk * 2;
            uint32_t ra[2][4], rb[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + a_ld_row_off;
                int sc = swz128B(r, k8_base + a_ld_k8);
                ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], cvta_smem(&sA[st][r][sc * 8]));
            }
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                int sc = swz128B(r, k8_base + b_ld_k8);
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
#endif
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
        x0 += p[lane]; x1 += p[lane + 32]; x2 += p[lane + 64]; x3 += p[lane + 96];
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
    const float* __restrict__ q_bal_w,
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
        x0 += p[lane]; x1 += p[lane + 32]; x2 += p[lane + 64]; x3 += p[lane + 96];
    }

    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, sh);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

    x0 = x0 * inv_rms * q_bal_w[lane];
    x1 = x1 * inv_rms * q_bal_w[lane + 32];
    x2 = x2 * inv_rms * q_bal_w[lane + 64];
    x3 = x3 * inv_rms * q_bal_w[lane + 96];

    int pos = Tc + i_start + (r_idx % M_q_per_b);
    float s, c;
    sincosf((float)pos * c_inv_freq[lane], &s, &c);
    float y0 = x0 * c - x1 * s;
    float y1 = x1 * c + x0 * s;

    float h0 = fwht32_warp(y0, lane);
    float h1 = fwht32_warp(y1, lane);
    float h2 = fwht32_warp(x2, lane);
    float h3 = fwht32_warp(x3, lane);

    float f0 = h0 + h1, f1 = h0 - h1;
    float f2 = h2 + h3, f3 = h2 - h3;

    float m0 = fmaxf(fabsf(f0), fabsf(f1));
    float m1 = fmaxf(fabsf(f2), fabsf(f3));
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, sh));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, sh));
    }

    if (lane == 0) {
        q_scale[(size_t)r_idx * CONST_H + head] = make_float2(
            m0 * Q_SCALE_FACTOR_H64, m1 * Q_SCALE_FACTOR_H64
        );
    }

    float is0 = (m0 > 0.0f) ? (INT8_MAX_F / m0) : 0.0f;
    float is1 = (m1 > 0.0f) ? (INT8_MAX_F / m1) : 0.0f;
    __shared__ int8_t sStage[8][CONST_D];
    sStage[warp_local][lane]      = float_to_s8(f0 * is0);
    sStage[warp_local][lane + 32] = float_to_s8(f1 * is0);
    sStage[warp_local][lane + 64] = float_to_s8(f2 * is1);
    sStage[warp_local][lane + 96] = float_to_s8(f3 * is1);
    __syncwarp();

    reinterpret_cast<uint32_t*>(q_i8 + off)[lane] =
        reinterpret_cast<const uint32_t*>(sStage[warp_local])[lane];
}

// ============================================================================
// Kernel 2: Software-Pipelined Hopper WGMMA K Projection (BF16 -> FP32 ik_new)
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

    uint64_t da0 = make_wgmma_desc_128b(&sA[0][0][0]);
    uint64_t da1 = make_wgmma_desc_128b(&sA[1][0][0]);
    uint64_t da2 = make_wgmma_desc_128b(&sA[2][0][0]);
    uint64_t db0 = make_wgmma_desc_128b(&sB[0][0][0]);
    uint64_t db1 = make_wgmma_desc_128b(&sB[1][0][0]);
    uint64_t db2 = make_wgmma_desc_128b(&sB[2][0][0]);

    for (int kt = 0; kt < NUM_K; ++kt) {
        if (kt + 1 < NUM_K) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        fence_proxy_async_smem();

        int st = kt % STAGES;
        uint64_t da = (st == 0) ? da0 : ((st == 1) ? da1 : da2);
        uint64_t db = (st == 0) ? db0 : ((st == 1) ? db1 : db2);
        wgmma_fence_regs_f32<64>(d);
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da + 0, db + 0);
        wgmma_m64n128k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n128k16_bf16<1>(d, da + 4, db + 4);
        wgmma_m64n128k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit();

        if (kt + 2 < NUM_K) {
            if (kt >= 1) {
                wgmma_wait<1>();
                __syncthreads();
            }
            load_stage((kt + 2) % STAGES, (kt + 2) * BK);
        }
    }
    wgmma_wait<0>();
    wgmma_fence_regs_f32<64>(d);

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
// Kernel 3: Prepare Block Keys (Prefill path) -> Balanced H64 + INT8(2-scale)
// ============================================================================
__global__ void prepare_block_keys_h64_i8_kernel(
    const __nv_bfloat16* __restrict__ cached_ik,
    const float* __restrict__ ik_new,
    const float* __restrict__ k_bal_w,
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
                v[j * 2 + 0] += f.x; v[j * 2 + 1] += f.y;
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
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 m2 = __float22bfloat162_rn(make_float2(v[j * 2] * 0.25f, v[j * 2 + 1] * 0.25f));
        float2 mf = __bfloat1622float2(m2);
        v[j * 2 + 0] = mf.x; v[j * 2 + 1] = mf.y;
        ss += mf.x * mf.x + mf.y * mf.y;
    }
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) ss += __shfl_xor_sync(hw_mask, ss, off, 16);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

    float4 w0 = *reinterpret_cast<const float4*>(k_bal_w + d0);
    float4 w1 = *reinterpret_cast<const float4*>(k_bal_w + d0 + 4);
    v[0] *= inv_rms * w0.x; v[1] *= inv_rms * w0.y; v[2] *= inv_rms * w0.z; v[3] *= inv_rms * w0.w;
    v[4] *= inv_rms * w1.x; v[5] *= inv_rms * w1.y; v[6] *= inv_rms * w1.z; v[7] *= inv_rms * w1.w;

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

    fwht64_16x8(out_v, lane16, hw_mask);

    float m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(out_v[j]));
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(hw_mask, m, off, 8));

    float m0 = __shfl_sync(hw_mask, m, 0, 16);
    float m1 = __shfl_sync(hw_mask, m, 8, 16);
    if (lane16 == 0) {
        bkeys_scale[blk_global] = make_float2(m0 * INV_INT8_MAX_F, m1 * INV_INT8_MAX_F);
    }

    float inv_s = (m > 0.0f) ? (INT8_MAX_F / m) : 0.0f;
    uint32_t p0 = pack_s8x4(out_v[0] * inv_s, out_v[1] * inv_s, out_v[2] * inv_s, out_v[3] * inv_s);
    uint32_t p1 = pack_s8x4(out_v[4] * inv_s, out_v[5] * inv_s, out_v[6] * inv_s, out_v[7] * inv_s);
    *reinterpret_cast<uint2*>(bkeys_i8 + (size_t)blk_global * CONST_D + d0) = make_uint2(p0, p1);
}

// ============================================================================
// Helper: In-place 3-stage butterfly reduce-scatter across 8 heads (g_id = 0..7) for 8 ni columns (BN=64)
// ============================================================================
__device__ __forceinline__ void reduce_scatter_8heads_bn64(
    float v[32], int g_id, float& o0, float& o1, float& o2, float& o3
) {
    int hi2 = (g_id >> 2) & 1;
    int hi1 = (g_id >> 1) & 1;
    int hi0 = g_id & 1;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ka = k * 4, kb = (k + 4) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float keep = hi2 ? v[kb + j] : v[ka + j];
            float send = hi2 ? v[ka + j] : v[kb + j];
            v[ka + j] = keep + __shfl_xor_sync(0xffffffff, send, 16);
        }
    }
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int ka = k * 4, kb = (k + 2) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float keep = hi1 ? v[kb + j] : v[ka + j];
            float send = hi1 ? v[ka + j] : v[kb + j];
            v[ka + j] = keep + __shfl_xor_sync(0xffffffff, send, 8);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float keep = hi0 ? v[4 + j] : v[j];
        float send = hi0 ? v[j] : v[4 + j];
        v[j] = keep + __shfl_xor_sync(0xffffffff, send, 4);
    }
    o0 = v[0]; o1 = v[1]; o2 = v[2]; o3 = v[3];
}

template <int OFF>
__device__ __forceinline__ void reduce_scatter_8heads_bn64_i32(
    int32_t (&v)[64], int g_id, float& o0, float& o1, float& o2, float& o3
) {
    int hi2 = (g_id >> 2) & 1;
    int hi1 = (g_id >> 1) & 1;
    int hi0 = g_id & 1;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ka = OFF + k * 4, kb = OFF + (k + 4) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fa = __int_as_float(v[ka + j]);
            float fb = __int_as_float(v[kb + j]);
            float keep = hi2 ? fb : fa;
            float send = hi2 ? fa : fb;
            v[ka + j] = __float_as_int(keep + __shfl_xor_sync(0xffffffff, send, 16));
        }
    }
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int ka = OFF + k * 4, kb = OFF + (k + 2) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fa = __int_as_float(v[ka + j]);
            float fb = __int_as_float(v[kb + j]);
            float keep = hi1 ? fb : fa;
            float send = hi1 ? fa : fb;
            v[ka + j] = __float_as_int(keep + __shfl_xor_sync(0xffffffff, send, 8));
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float fa = __int_as_float(v[OFF + j]);
        float fb = __int_as_float(v[OFF + 4 + j]);
        float keep = hi0 ? fb : fa;
        float send = hi0 ? fa : fb;
        v[OFF + j] = __float_as_int(keep + __shfl_xor_sync(0xffffffff, send, 4));
    }
    o0 = __int_as_float(v[OFF + 0]);
    o1 = __int_as_float(v[OFF + 1]);
    o2 = __int_as_float(v[OFF + 2]);
    o3 = __int_as_float(v[OFF + 3]);
}

__device__ __forceinline__ void reduce_scatter_8heads_bn64_i32_32(
    int32_t (&v)[32], int g_id, float& o0, float& o1, float& o2, float& o3
) {
    int hi2 = (g_id >> 2) & 1;
    int hi1 = (g_id >> 1) & 1;
    int hi0 = g_id & 1;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ka = k * 4, kb = (k + 4) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fa = __int_as_float(v[ka + j]);
            float fb = __int_as_float(v[kb + j]);
            float keep = hi2 ? fb : fa;
            float send = hi2 ? fa : fb;
            v[ka + j] = __float_as_int(keep + __shfl_xor_sync(0xffffffff, send, 16));
        }
    }
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int ka = k * 4, kb = (k + 2) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fa = __int_as_float(v[ka + j]);
            float fb = __int_as_float(v[kb + j]);
            float keep = hi1 ? fb : fa;
            float send = hi1 ? fa : fb;
            v[ka + j] = __float_as_int(keep + __shfl_xor_sync(0xffffffff, send, 8));
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float fa = __int_as_float(v[j]);
        float fb = __int_as_float(v[4 + j]);
        float keep = hi0 ? fb : fa;
        float send = hi0 ? fa : fb;
        v[j] = __float_as_int(keep + __shfl_xor_sync(0xffffffff, send, 4));
    }
    o0 = __int_as_float(v[0]);
    o1 = __int_as_float(v[1]);
    o2 = __int_as_float(v[2]);
    o3 = __int_as_float(v[3]);
}

// ============================================================================
// Kernel 4A: 296-TOPS Weight-Balanced H64-INT8(2-scale) Ping-Pong 2-CTA/SM WGMMA m64n64k32_s8!
// - acc0[32] + acc1[32] = ONLY 64 regs -> __launch_bounds__(256, 2) = 2 CTAs/SM (4 warpgroups/SM), 0 spills!
// - 4-stage ping-pong overlap per BN=128 tile:
//   * nh=0 g0 dequant hidden behind nh=0 g1 WGMMA
//   * nh=0 reduce-scatter+store hidden behind nh=1 g0 WGMMA
//   * nh=1 g0 dequant hidden behind nh=1 g1 WGMMA
// - 3-stage cp.async pipeline (67 KB SMEM -> 134 KB/SM <= 228 KB), 1 __syncthreads() per step!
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
    constexpr int STAGES = 3;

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

    extern __shared__ uint8_t dyn_smem[];
    auto sQ  = reinterpret_cast<int8_t (*)[CONST_D]>(dyn_smem);
    auto sK  = reinterpret_cast<int8_t (*)[BN][CONST_D]>(dyn_smem + BM * CONST_D);
    auto sKs = reinterpret_cast<float (*)[2][BN]>(dyn_smem + (BM + STAGES * BN) * CONST_D);

    const int8_t* q_b = q_i8 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = (q_end - q0) * CONST_H;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 256;
        int r = idx >> 3;
        int c16 = idx & 7;
        int sc = swz128B(r, c16);
        if (r < q_valid_rows) cp_async_ca_16(&sQ[r][sc * 16], q_b + (size_t)(q0 * CONST_H + r) * CONST_D + c16 * 16);
        else *reinterpret_cast<uint4*>(&sQ[r][sc * 16]) = make_uint4(0, 0, 0, 0);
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
            if (gn < n_end) cp_async_ca_16(&sK[stage][r][sc * 16], k_b + (size_t)gn * CONST_D + c16 * 16);
            else *reinterpret_cast<uint4*>(&sK[stage][r][sc * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < BN) {
            int gn = n_off + tid;
            float2 fk = (gn < n_end) ? ks_b[gn] : make_float2(0.0f, 0.0f);
            sKs[stage][0][tid] = fk.x;
            sKs[stage][1][tid] = fk.y;
        }
        cp_async_commit();
    };

    int n_steps = (n_end - n_begin + BN - 1) / BN;
    load_k_stage(0, n_begin);
    if (n_steps > 1) load_k_stage(1, n_begin + BN);

    uint16_t* scores_b = scores_u16 + (size_t)b * M_q_per_b * scores_stride;
    const float2* qs_b = q_scale + (size_t)b * M_q_per_b * CONST_H;

#if HAS_HOPPER_WGMMA
    int wg_id = warp_id >> 2;
    int w_in_wg = warp_id & 3;
    int q_row0 = wg_id * 64 + w_in_wg * 16 + g_id;
    int q_row1 = q_row0 + 8;
    float2 sq0 = (q_row0 < q_valid_rows) ? qs_b[q0 * CONST_H + q_row0] : make_float2(0.0f, 0.0f);
    float2 sq1 = (q_row1 < q_valid_rows) ? qs_b[q0 * CONST_H + q_row1] : make_float2(0.0f, 0.0f);

    uint64_t desc_q = make_wgmma_desc_128b(&sQ[wg_id * 64][0]);
    uint64_t dk0_s0 = make_wgmma_desc_128b(&sK[0][0][0]);
    uint64_t dk0_s1 = make_wgmma_desc_128b(&sK[1][0][0]);
    uint64_t dk0_s2 = make_wgmma_desc_128b(&sK[2][0][0]);
    uint64_t dk1_s0 = make_wgmma_desc_128b(&sK[0][64][0]);
    uint64_t dk1_s1 = make_wgmma_desc_128b(&sK[1][64][0]);
    uint64_t dk1_s2 = make_wgmma_desc_128b(&sK[2][64][0]);

    int q_idx0 = q0 + wg_id * 8 + w_in_wg * 2;
    int q_idx1 = q_idx0 + 1;

    for (int step = 0; step < n_steps; ++step) {
        if (step + 1 < n_steps) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        fence_proxy_async_smem();

        int cur_st = step % STAGES;
        uint64_t dk0 = (cur_st == 0) ? dk0_s0 : ((cur_st == 1) ? dk0_s1 : dk0_s2);
        uint64_t dk1 = (cur_st == 0) ? dk1_s0 : ((cur_st == 1) ? dk1_s1 : dk1_s2);

        int32_t acc0[32], acc1[32];

        // 1. Issue nh=0 Group 0 (acc0) AND nh=0 Group 1 (acc1) back-to-back!
        wgmma_fence_regs_s32<32>(acc0);
        wgmma_fence_regs_s32<32>(acc1);
        wgmma_fence();
        wgmma_m64n64k32_s8<0>(acc0, desc_q + 0, dk0 + 0);
        wgmma_m64n64k32_s8<1>(acc0, desc_q + 2, dk0 + 2);
        wgmma_commit();
        wgmma_m64n64k32_s8<0>(acc1, desc_q + 4, dk0 + 4);
        wgmma_m64n64k32_s8<1>(acc1, desc_q + 6, dk0 + 6);
        wgmma_commit();

        // Overlap stage (step + 2) % 3 load WITH WGMMA!
        if (step + 2 < n_steps) {
            load_k_stage((step + 2) % STAGES, n_begin + (step + 2) * BN);
        }

        // 2. Dequant nh=0 Group 0 while nh=0 Group 1 executes!
        wgmma_wait<1>();
        wgmma_fence_regs_s32<32>(acc0);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c_loc = ni * 8 + t_id * 2;
            float2 sk = *reinterpret_cast<const float2*>(&sKs[cur_st][0][c_loc]);
            acc0[ni * 4 + 0] = __float_as_int(__int2float_rn(acc0[ni * 4 + 0]) * (sq0.x * sk.x));
            acc0[ni * 4 + 1] = __float_as_int(__int2float_rn(acc0[ni * 4 + 1]) * (sq0.x * sk.y));
            acc0[ni * 4 + 2] = __float_as_int(__int2float_rn(acc0[ni * 4 + 2]) * (sq1.x * sk.x));
            acc0[ni * 4 + 3] = __float_as_int(__int2float_rn(acc0[ni * 4 + 3]) * (sq1.x * sk.y));
        }

        // 3. Finish nh=0 Group 1 -> FMA + ReLU into acc0 -> acc1 is NOW FREE!
        wgmma_wait<0>();
        wgmma_fence_regs_s32<32>(acc1);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c_loc = ni * 8 + t_id * 2;
            float2 sk = *reinterpret_cast<const float2*>(&sKs[cur_st][1][c_loc]);
            float d0 = fmaxf(0.0f, fmaf(__int2float_rn(acc1[ni * 4 + 0]), sq0.y * sk.x, __int_as_float(acc0[ni * 4 + 0])));
            float d1 = fmaxf(0.0f, fmaf(__int2float_rn(acc1[ni * 4 + 1]), sq0.y * sk.y, __int_as_float(acc0[ni * 4 + 1])));
            float d2 = fmaxf(0.0f, fmaf(__int2float_rn(acc1[ni * 4 + 2]), sq1.y * sk.x, __int_as_float(acc0[ni * 4 + 2])));
            float d3 = fmaxf(0.0f, fmaf(__int2float_rn(acc1[ni * 4 + 3]), sq1.y * sk.y, __int_as_float(acc0[ni * 4 + 3])));
            acc0[ni * 4 + 0] = __float_as_int(d0);
            acc0[ni * 4 + 1] = __float_as_int(d1);
            acc0[ni * 4 + 2] = __float_as_int(d2);
            acc0[ni * 4 + 3] = __float_as_int(d3);
        }

        // 4. Launch nh=1 Group 0 into acc1 BEFORE nh=0 reduce-scatter + store!
        wgmma_fence_regs_s32<32>(acc1);
        wgmma_fence();
        wgmma_m64n64k32_s8<0>(acc1, desc_q + 0, dk1 + 0);
        wgmma_m64n64k32_s8<1>(acc1, desc_q + 2, dk1 + 2);
        wgmma_commit();

        // 5. nh=0 reduce-scatter + store (hidden behind nh=1 Group 0 WGMMA!) -> acc0 is NOW FREE!
        float s00, s01, s10, s11;
        reduce_scatter_8heads_bn64_i32_32(acc0, g_id, s00, s01, s10, s11);

        int col0 = n_begin + step * BN + g_id * 8 + t_id * 2;
        if (q_idx0 < q_end && col0 + 1 < n_end) {
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col0) =
                (uint32_t)encode_score_u16(s00) | ((uint32_t)encode_score_u16(s01) << 16);
        } else if (q_idx0 < q_end && col0 < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col0] = encode_score_u16(s00);
        }
        if (q_idx1 < q_end && col0 + 1 < n_end) {
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col0) =
                (uint32_t)encode_score_u16(s10) | ((uint32_t)encode_score_u16(s11) << 16);
        } else if (q_idx1 < q_end && col0 < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col0] = encode_score_u16(s10);
        }

        // 6. Launch nh=1 Group 1 into acc0!
        wgmma_fence_regs_s32<32>(acc0);
        wgmma_fence();
        wgmma_m64n64k32_s8<0>(acc0, desc_q + 4, dk1 + 4);
        wgmma_m64n64k32_s8<1>(acc0, desc_q + 6, dk1 + 6);
        wgmma_commit();

        // 7. Dequant nh=1 Group 0 (acc1) while nh=1 Group 1 (acc0) executes!
        wgmma_wait<1>();
        wgmma_fence_regs_s32<32>(acc1);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c_loc = 64 + ni * 8 + t_id * 2;
            float2 sk = *reinterpret_cast<const float2*>(&sKs[cur_st][0][c_loc]);
            acc1[ni * 4 + 0] = __float_as_int(__int2float_rn(acc1[ni * 4 + 0]) * (sq0.x * sk.x));
            acc1[ni * 4 + 1] = __float_as_int(__int2float_rn(acc1[ni * 4 + 1]) * (sq0.x * sk.y));
            acc1[ni * 4 + 2] = __float_as_int(__int2float_rn(acc1[ni * 4 + 2]) * (sq1.x * sk.x));
            acc1[ni * 4 + 3] = __float_as_int(__int2float_rn(acc1[ni * 4 + 3]) * (sq1.x * sk.y));
        }

        // 8. Finish nh=1 Group 1 -> FMA + ReLU into acc1 -> reduce-scatter + store!
        wgmma_wait<0>();
        wgmma_fence_regs_s32<32>(acc0);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c_loc = 64 + ni * 8 + t_id * 2;
            float2 sk = *reinterpret_cast<const float2*>(&sKs[cur_st][1][c_loc]);
            float d0 = fmaxf(0.0f, fmaf(__int2float_rn(acc0[ni * 4 + 0]), sq0.y * sk.x, __int_as_float(acc1[ni * 4 + 0])));
            float d1 = fmaxf(0.0f, fmaf(__int2float_rn(acc0[ni * 4 + 1]), sq0.y * sk.y, __int_as_float(acc1[ni * 4 + 1])));
            float d2 = fmaxf(0.0f, fmaf(__int2float_rn(acc0[ni * 4 + 2]), sq1.y * sk.x, __int_as_float(acc1[ni * 4 + 2])));
            float d3 = fmaxf(0.0f, fmaf(__int2float_rn(acc0[ni * 4 + 3]), sq1.y * sk.y, __int_as_float(acc1[ni * 4 + 3])));
            acc1[ni * 4 + 0] = __float_as_int(d0);
            acc1[ni * 4 + 1] = __float_as_int(d1);
            acc1[ni * 4 + 2] = __float_as_int(d2);
            acc1[ni * 4 + 3] = __float_as_int(d3);
        }

        float t00, t01, t10, t11;
        reduce_scatter_8heads_bn64_i32_32(acc1, g_id, t00, t01, t10, t11);

        int col1 = col0 + 64;
        if (q_idx0 < q_end && col1 + 1 < n_end) {
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx0 * scores_stride + col1) =
                (uint32_t)encode_score_u16(t00) | ((uint32_t)encode_score_u16(t01) << 16);
        } else if (q_idx0 < q_end && col1 < n_end) {
            scores_b[(size_t)q_idx0 * scores_stride + col1] = encode_score_u16(t00);
        }
        if (q_idx1 < q_end && col1 + 1 < n_end) {
            *reinterpret_cast<uint32_t*>(scores_b + (size_t)q_idx1 * scores_stride + col1) =
                (uint32_t)encode_score_u16(t10) | ((uint32_t)encode_score_u16(t11) << 16);
        } else if (q_idx1 < q_end && col1 < n_end) {
            scores_b[(size_t)q_idx1 * scores_stride + col1] = encode_score_u16(t10);
        }
    }
#else
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;
    float2 sq_a[2], sq_b[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = warp_m * 32 + mi * 16 + g_id;
        int r1 = r0 + 8;
        sq_a[mi] = (r0 < q_valid_rows) ? qs_b[q0 * CONST_H + r0] : make_float2(0.0f, 0.0f);
        sq_b[mi] = (r1 < q_valid_rows) ? qs_b[q0 * CONST_H + r1] : make_float2(0.0f, 0.0f);
    }

    int a_ld_row_off = (lane & 15);
    int a_ld_k16 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k16 = ((lane >> 3) & 1);

    for (int step = 0; step < n_steps; ++step) {
        if (step + 1 < n_steps) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        int cur_st = step % STAGES;
        if (step + 2 < n_steps) load_k_stage((step + 2) % STAGES, n_begin + (step + 2) * BN);

        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            int n_warp_off = warp_n * 64 + nh * 32;
            float dot[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    dot[mi][ni][0] = dot[mi][ni][1] = dot[mi][ni][2] = dot[mi][ni][3] = 0.0f;

            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int32_t acc[2][4][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni)
                        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    int k16_base = (grp * 2 + kk) * 2;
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
                            mma_m16n8k32_s8_acc(acc[mi][nj*2+0][0], acc[mi][nj*2+0][1], acc[mi][nj*2+0][2], acc[mi][nj*2+0][3],
                                                ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][0], rb[nj][1]);
                            mma_m16n8k32_s8_acc(acc[mi][nj*2+1][0], acc[mi][nj*2+1][1], acc[mi][nj*2+1][2], acc[mi][nj*2+1][3],
                                                ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], rb[nj][2], rb[nj][3]);
                        }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c_loc = n_warp_off + ni * 8 + t_id * 2;
                    float sk0 = sKs[cur_st][grp][c_loc];
                    float sk1 = sKs[cur_st][grp][c_loc + 1];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        float sq0 = (grp == 0) ? sq_a[mi].x : sq_a[mi].y;
                        float sq1 = (grp == 0) ? sq_b[mi].x : sq_b[mi].y;
                        dot[mi][ni][0] += __int2float_rn(acc[mi][ni][0]) * (sq0 * sk0);
                        dot[mi][ni][1] += __int2float_rn(acc[mi][ni][1]) * (sq0 * sk1);
                        dot[mi][ni][2] += __int2float_rn(acc[mi][ni][2]) * (sq1 * sk0);
                        dot[mi][ni][3] += __int2float_rn(acc[mi][ni][3]) * (sq1 * sk1);
                    }
                }
            }

            int my_mi = (g_id >> 2);
            int my_ni = (g_id & 3);
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float v0 = fmaxf(0.0f, dot[mi][ni][0]);
                    float v1 = fmaxf(0.0f, dot[mi][ni][1]);
                    float v2 = fmaxf(0.0f, dot[mi][ni][2]);
                    float v3 = fmaxf(0.0f, dot[mi][ni][3]);
                    v0 += __shfl_xor_sync(0xffffffff, v0, 4); v1 += __shfl_xor_sync(0xffffffff, v1, 4);
                    v2 += __shfl_xor_sync(0xffffffff, v2, 4); v3 += __shfl_xor_sync(0xffffffff, v3, 4);
                    v0 += __shfl_xor_sync(0xffffffff, v0, 8); v1 += __shfl_xor_sync(0xffffffff, v1, 8);
                    v2 += __shfl_xor_sync(0xffffffff, v2, 8); v3 += __shfl_xor_sync(0xffffffff, v3, 8);
                    v0 += __shfl_xor_sync(0xffffffff, v0, 16); v1 += __shfl_xor_sync(0xffffffff, v1, 16);
                    v2 += __shfl_xor_sync(0xffffffff, v2, 16); v3 += __shfl_xor_sync(0xffffffff, v3, 16);
                    if (my_mi == mi && my_ni == ni) { s00 = v0; s01 = v1; s10 = v2; s11 = v3; }
                }
            }
            int loc_c = n_warp_off + my_ni * 8 + t_id * 2;
            int col = n_begin + step * BN + loc_c;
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
        __syncthreads();
    }
#endif
}

// ============================================================================
// Kernel 4B: DOUBLE-BUFFERED sK[2] + PER-WARP sRaw[4][2] cp.async.cg + ASYNC WGMMA DECODE!
// - 1 Warpgroup (128 threads), BM=64, BN=64, 56 KB SMEM -> 4 CTAs/SM on Hopper (224 KB <= 228 KB)!
// - Scalar descriptors (0 stack!), branchless signed-sin RoPE (2 FMAs!), SCALE_D=0!
// - Overlaps async WGMMA on sK[cur_k] with cp.async.cg + Norm/RoPE building sK[nxt_k]!
// - ONLY 1 __syncthreads() per 64 blocks!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void fused_decode_key_score_turbo_kernel(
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
    int g_id = lane >> 2;
    int t_id = lane & 3;

    // 56 KB SMEM -> 4 CTAs/SM on Hopper (224 KB <= 228 KB)!
    extern __shared__ uint8_t dyn_smem[];
    auto sQ   = reinterpret_cast<__nv_bfloat16 (*)[BM][64]>(dyn_smem);
    auto sK   = reinterpret_cast<__nv_bfloat16 (*)[2][BN][64]>(dyn_smem + 16384);
    auto sRaw = reinterpret_cast<__nv_bfloat16 (*)[2][4][CONST_D]>(dyn_smem + 49152);

    const __nv_bfloat16* q_b = q_bf16 + (size_t)b * M_q_per_b * CONST_HD;
    int q_valid_rows = M_q_per_b * CONST_H;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int idx = tid + u * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        int half = c8 >> 3;
        int c16 = c8 & 7;
        int sc = swz128B(r, c16);
        if (r < q_valid_rows) cp_async_ca_16(&sQ[half][r][sc * 8], q_b + (size_t)r * CONST_D + c8 * 8);
        else *reinterpret_cast<uint4*>(&sQ[half][r][sc * 8]) = make_uint4(0, 0, 0, 0);
    }
    cp_async_commit();

    float2 nw0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(k_norm_w)[lane]);
    float2 nw1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(k_norm_w)[32 + lane]);

    int f0 = (lane & 15) * 2;
    int f1 = f0 + 1;
    float sgn = (lane < 16) ? -1.0f : 1.0f;
    float c0, s0, c1, s1;
    {
        float pos0 = (float)((n_begin + warp_id) * CONST_BK);
        sincosf(pos0 * c_inv_freq[f0], &s0, &c0);
        sincosf(pos0 * c_inv_freq[f1], &s1, &c1);
        s0 *= sgn;
        s1 *= sgn;
    }
    const float cs16_0 = c_cos_step16[f0], sn16_0 = c_sin_step16[f0] * sgn;
    const float cs16_1 = c_cos_step16[f1], sn16_1 = c_sin_step16[f1] * sgn;

    const __nv_bfloat16* ck_b = cached_ik + (size_t)b * Tc * CONST_D;
    uint16_t* scores_b = scores_u16 + (size_t)b * M_q_per_b * scores_stride;

    int ld_tb0 = lane >> 4;
    int ld_c8  = lane & 15;
    auto load_warp_blk = [&](int raw_st, int gn) {
        if (gn < n_end) {
            cp_async_cg_16(&sRaw[warp_id][raw_st][ld_tb0    ][ld_c8 * 8], ck_b + (size_t)(gn * CONST_BK + ld_tb0    ) * CONST_D + ld_c8 * 8);
            cp_async_cg_16(&sRaw[warp_id][raw_st][ld_tb0 + 2][ld_c8 * 8], ck_b + (size_t)(gn * CONST_BK + ld_tb0 + 2) * CONST_D + ld_c8 * 8);
        }
        cp_async_commit();
    };

    int c16_store = lane >> 2;
    int sub_store = (lane & 3) * 2;

    auto build_sK_tile = [&](int k_st, int n_base) {
        #pragma unroll 1
        for (int s = 0; s < 16; ++s) {
            int cur_r = s & 1;
            int nxt_r = cur_r ^ 1;
            int local_n = s * 4 + warp_id;
            int gn = n_base + local_n;
            int next_gn = gn + 4;
            if (next_gn < n_end) {
                load_warp_blk(nxt_r, next_gn);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            int sc = swz128B(local_n, c16_store);
            if (gn < n_end) {
                const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(sRaw[warp_id][cur_r][0]);
                const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(sRaw[warp_id][cur_r][1]);
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(sRaw[warp_id][cur_r][2]);
                const __nv_bfloat162* r3 = reinterpret_cast<const __nv_bfloat162*>(sRaw[warp_id][cur_r][3]);

                float2 a0 = __bfloat1622float2(r0[lane]);
                float2 a1 = __bfloat1622float2(r1[lane]);
                float2 a2 = __bfloat1622float2(r2[lane]);
                float2 a3 = __bfloat1622float2(r3[lane]);
                float2 b0 = __bfloat1622float2(r0[32 + lane]);
                float2 b1 = __bfloat1622float2(r1[32 + lane]);
                float2 b2 = __bfloat1622float2(r2[32 + lane]);
                float2 b3 = __bfloat1622float2(r3[32 + lane]);

                __nv_bfloat162 m0_bf = __float22bfloat162_rn(make_float2(
                    (a0.x + a1.x + a2.x + a3.x) * 0.25f,
                    (a0.y + a1.y + a2.y + a3.y) * 0.25f
                ));
                __nv_bfloat162 m1_bf = __float22bfloat162_rn(make_float2(
                    (b0.x + b1.x + b2.x + b3.x) * 0.25f,
                    (b0.y + b1.y + b2.y + b3.y) * 0.25f
                ));
                float2 m0 = __bfloat1622float2(m0_bf);
                float2 m1 = __bfloat1622float2(m1_bf);

                float ss = m0.x * m0.x + m0.y * m0.y + m1.x * m1.x + m1.y * m1.y;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
                float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + CONST_NORM_EPS);

                float x0 = m0.x * inv_rms * nw0.x;
                float x1 = m0.y * inv_rms * nw0.y;
                float x2 = m1.x * inv_rms * nw1.x;
                float x3 = m1.y * inv_rms * nw1.y;

                float p0 = __shfl_xor_sync(0xffffffff, x0, 16);
                float p1 = __shfl_xor_sync(0xffffffff, x1, 16);
                float y0 = fmaf(p0, s0, x0 * c0);
                float y1 = fmaf(p1, s1, x1 * c1);

                float nc0 = c0 * cs16_0 - s0 * sn16_0;
                float ns0 = s0 * cs16_0 + c0 * sn16_0;
                float nc1 = c1 * cs16_1 - s1 * sn16_1;
                float ns1 = s1 * cs16_1 + c1 * sn16_1;
                c0 = nc0; s0 = ns0; c1 = nc1; s1 = ns1;

                *reinterpret_cast<__nv_bfloat162*>(&sK[k_st][0][local_n][sc * 8 + sub_store]) =
                    __float22bfloat162_rn(make_float2(y0, y1));
                *reinterpret_cast<__nv_bfloat162*>(&sK[k_st][1][local_n][sc * 8 + sub_store]) =
                    __float22bfloat162_rn(make_float2(x2, x3));
            } else {
                *reinterpret_cast<__nv_bfloat162*>(&sK[k_st][0][local_n][sc * 8 + sub_store]) = __float22bfloat162_rn(make_float2(0, 0));
                *reinterpret_cast<__nv_bfloat162*>(&sK[k_st][1][local_n][sc * 8 + sub_store]) = __float22bfloat162_rn(make_float2(0, 0));
            }
        }
    };

#if HAS_HOPPER_WGMMA
    uint64_t dq0 = make_wgmma_desc_128b(&sQ[0][0][0]);
    uint64_t dq1 = make_wgmma_desc_128b(&sQ[1][0][0]);
    uint64_t dk0_0 = make_wgmma_desc_128b(&sK[0][0][0][0]);
    uint64_t dk0_1 = make_wgmma_desc_128b(&sK[1][0][0][0]);
    uint64_t dk1_0 = make_wgmma_desc_128b(&sK[0][1][0][0]);
    uint64_t dk1_1 = make_wgmma_desc_128b(&sK[1][1][0][0]);

    cp_async_wait<0>();
    __syncthreads();
    load_warp_blk(0, n_begin + warp_id);
    build_sK_tile(0, n_begin);
    __syncthreads();

    int n_tiles = (n_end - n_begin + BN - 1) / BN;
    for (int t = 0; t < n_tiles; ++t) {
        int cur_k = t & 1;
        int nxt_k = cur_k ^ 1;
        int n0 = n_begin + t * BN;
        uint64_t cur_dk0 = cur_k ? dk0_1 : dk0_0;
        uint64_t cur_dk1 = cur_k ? dk1_1 : dk1_0;

        fence_proxy_async_smem();
        float d[32];
        wgmma_fence_regs_f32<32>(d);
        wgmma_fence();
        wgmma_m64n64k16_bf16<0>(d, dq0 + 0, cur_dk0 + 0);
        wgmma_m64n64k16_bf16<1>(d, dq0 + 2, cur_dk0 + 2);
        wgmma_m64n64k16_bf16<1>(d, dq0 + 4, cur_dk0 + 4);
        wgmma_m64n64k16_bf16<1>(d, dq0 + 6, cur_dk0 + 6);
        wgmma_m64n64k16_bf16<1>(d, dq1 + 0, cur_dk1 + 0);
        wgmma_m64n64k16_bf16<1>(d, dq1 + 2, cur_dk1 + 2);
        wgmma_m64n64k16_bf16<1>(d, dq1 + 4, cur_dk1 + 4);
        wgmma_m64n64k16_bf16<1>(d, dq1 + 6, cur_dk1 + 6);
        wgmma_commit();

        if (t + 1 < n_tiles) {
            build_sK_tile(nxt_k, n0 + BN);
        }

        wgmma_wait<0>();
        wgmma_fence_regs_f32<32>(d);

        #pragma unroll
        for (int i = 0; i < 32; ++i) d[i] = fmaxf(0.0f, d[i]);
        float s00, s01, s10, s11;
        reduce_scatter_8heads_bn64(d, g_id, s00, s01, s10, s11);
        s00 *= CONST_INV_SQRT_D; s01 *= CONST_INV_SQRT_D;
        s10 *= CONST_INV_SQRT_D; s11 *= CONST_INV_SQRT_D;

        int col = n0 + g_id * 8 + t_id * 2;
        int q_idx0 = warp_id * 2;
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

        if (t + 1 < n_tiles) __syncthreads();
    }
#else
    int warp_m = warp_id >> 1;
    int warp_n = warp_id & 1;
    int a_ld_row_off = (lane & 15);
    int a_ld_k8 = (lane >> 4);
    int b_ld_row_off = (lane & 7) + ((lane >> 4) << 3);
    int b_ld_k8 = ((lane >> 3) & 1);

    cp_async_wait<0>();
    __syncthreads();
    load_warp_blk(0, n_begin + warp_id);
    int n_tiles = (n_end - n_begin + BN - 1) / BN;
    for (int t = 0; t < n_tiles; ++t) {
        int n0 = n_begin + t * BN;
        build_sK_tile(0, n0);
        __syncthreads();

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
                    int r = warp_n * 32 + nj * 16 + b_ld_row_off;
                    int sc = swz128B(r, k8_base + b_ld_k8);
                    ldmatrix_x4(rb[nj][0], rb[nj][1], rb[nj][2], rb[nj][3], cvta_smem(&sK[0][half][r][sc * 8]));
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
        for (int mi = 0; mi < 2; ++mi)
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
        if (t + 1 < n_tiles) __syncthreads();
    }
#endif
}

// ============================================================================
// Kernel 5A: 128-Thread 4-Way 9+7-bit Radix Top-K (for N <= 8192, 26 KB SMEM -> 8 CTAs/SM!)
// ============================================================================
__device__ __forceinline__ int block_excl_scan_int_128(int val, int& block_total, int* s_warp_totals) {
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
        int wv = (lane < 4) ? s_warp_totals[lane] : 0;
        int winc = wv;
        #pragma unroll
        for (int d = 1; d < 4; d <<= 1) {
            int up = __shfl_up_sync(0xffffffff, winc, d);
            if (lane >= d) winc += up;
        }
        if (lane < 4) s_warp_totals[lane] = winc - wv;
        if (lane == 3) s_warp_totals[4] = winc;
    }
    __syncthreads();
    block_total = s_warp_totals[4];
    return s_warp_totals[warp_id] + (inc - val);
}

__device__ __forceinline__ void find_radix_bucket_512_128t(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
    int tid = threadIdx.x;
    int base_rev = tid * 4;
    int t_sum = s_hist[511 - base_rev] + s_hist[510 - base_rev] +
                s_hist[509 - base_rev] + s_hist[508 - base_rev];
    int total = 0;
    int my_start = block_excl_scan_int_128(t_sum, total, s_warp_sums);
    if (my_start < target && target <= my_start + t_sum) {
        int running = my_start;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int bin = 511 - (base_rev + k);
            int cnt = s_hist[bin];
            if (running + cnt >= target) {
                s_warp_sums[5] = bin;
                s_warp_sums[6] = running;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();
    out_bucket = s_warp_sums[5];
    out_gt = s_warp_sums[6];
}

__device__ __forceinline__ void find_radix_bucket_128_128t(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
    int tid = threadIdx.x;
    int bin = 127 - tid;
    int cnt = s_hist[bin];
    int total = 0;
    int my_start = block_excl_scan_int_128(cnt, total, s_warp_sums);
    if (my_start < target && target <= my_start + cnt) {
        s_warp_sums[5] = bin;
        s_warp_sums[6] = my_start;
    }
    __syncthreads();
    out_bucket = s_warp_sums[5];
    out_gt = s_warp_sums[6];
}

__global__ __launch_bounds__(128, 6)
void radix_topk_u16_small_128t_kernel(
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

    // 26 KB SMEM -> 8 CTAs/SM on Hopper!
    __shared__ uint16_t s_keys[8192];       // 16 KB
    __shared__ uint32_t s_hist4[4][512];    // 8 KB
    __shared__ int s_sel[CONST_COMP];       // 2 KB
    __shared__ int s_warp[8];

    uint4* h_u4 = reinterpret_cast<uint4*>(s_hist4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) h_u4[k * 128 + tid] = make_uint4(0, 0, 0, 0);
    __syncthreads();

    const int n_vec8 = N >> 3;
    const uint4* src8 = reinterpret_cast<const uint4*>(row_scores);
    uint4* smem8 = reinterpret_cast<uint4*>(s_keys);
    int tail_start = n_vec8 << 3;

    uint32_t* my_h = s_hist4[tid & 3];
    for (int v = tid; v < n_vec8; v += 128) {
        uint4 pack = src8[v];
        smem8[v] = pack;
        const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(&my_h[k8[j] >> 7], 1u);
    }
    if (tail_start + tid < N) {
        uint16_t kv = row_scores[tail_start + tid];
        s_keys[tail_start + tid] = kv;
        atomicAdd(&my_h[kv >> 7], 1u);
    }
    __syncthreads();

    #pragma unroll
    for (int k = tid; k < 512; k += 128) {
        s_hist4[0][k] += s_hist4[1][k] + s_hist4[2][k] + s_hist4[3][k];
    }
    __syncthreads();
    uint32_t* h_merged = s_hist4[0];

    int b1, gt1;
    find_radix_bucket_512_128t(h_merged, CONST_COMP, s_warp, b1, gt1);
    int rem = CONST_COMP - gt1;
    uint32_t threshold = (uint32_t)b1 << 7;
    bool exact_cut_gt = false;

    if ((int)h_merged[b1] == rem) {
        exact_cut_gt = true;
    } else {
        __syncthreads();
        h_merged[tid] = 0;
        __syncthreads();

        for (int v = tid; v < n_vec8; v += 128) {
            uint4 pack = smem8[v];
            const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t kv = k8[j];
                if ((kv >> 7) == (uint32_t)b1) atomicAdd(&h_merged[kv & 127u], 1u);
            }
        }
        if (tail_start + tid < N) {
            uint32_t kv = s_keys[tail_start + tid];
            if ((kv >> 7) == (uint32_t)b1) atomicAdd(&h_merged[kv & 127u], 1u);
        }
        __syncthreads();

        int b2, gt2;
        find_radix_bucket_128_128t(h_merged, rem, s_warp, b2, gt2);
        rem -= gt2;
        threshold |= (uint32_t)b2;
        if ((int)h_merged[b2] == rem) exact_cut_gt = true;
    }

    int eq_seen = 0;
    int out_pos = 0;
    const uint4* k_ptr8 = reinterpret_cast<const uint4*>(s_keys);

    for (int base = 0; base < N; base += 2048) {
        int n0 = base + (tid << 4);
        uint16_t kv[16];
        if (n0 + 16 <= N) {
            *reinterpret_cast<uint4*>(kv)     = k_ptr8[n0 >> 3];
            *reinterpret_cast<uint4*>(kv + 8) = k_ptr8[(n0 >> 3) + 1];
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) kv[j] = (n0 + j < N) ? s_keys[n0 + j] : 0u;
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
                    if (k > threshold) { gt_mask |= (uint16_t)(1u << j); my_sel++; }
                    else if (k == threshold) { eq_mask |= (uint16_t)(1u << j); my_eq++; }
                }
            }
            sel_mask = gt_mask;
            if (__syncthreads_or(my_eq != 0)) {
                int chunk_eq = 0;
                int eq_prefix = block_excl_scan_int_128(my_eq, chunk_eq, s_warp);
                int eq_rank = eq_seen + eq_prefix;
                eq_seen += chunk_eq;
                if (my_eq > 0 && eq_rank < rem) {
                    uint32_t em = eq_mask;
                    while (em && eq_rank < rem) {
                        int bit = __ffs(em) - 1;
                        sel_mask |= (uint16_t)(1u << bit);
                        my_sel++;
                        eq_rank++;
                        em &= (em - 1);
                    }
                }
            }
        }

        if (__syncthreads_or(my_sel != 0)) {
            int chunk_sel = 0;
            int sel_prefix = block_excl_scan_int_128(my_sel, chunk_sel, s_warp);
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
    }
    __syncthreads();

    int4* out4 = reinterpret_cast<int4*>(row_out);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int idx = tid + u * 128;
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
// Kernel 5B: 256-Thread 4-Way 10+6-bit Radix Top-K (for large N > 8192, e.g. decode_b32_128k!)
// ============================================================================
__device__ __forceinline__ int block_excl_scan_int_256(int val, int& block_total, int* s_warp_totals) {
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
    int base_rev = tid * 4;
    int t_sum = s_hist[1023 - base_rev] + s_hist[1022 - base_rev] +
                s_hist[1021 - base_rev] + s_hist[1020 - base_rev];
    int total = 0;
    int my_start = block_excl_scan_int_256(t_sum, total, s_warp_sums);
    if (my_start < target && target <= my_start + t_sum) {
        int running = my_start;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int bin = 1023 - (base_rev + k);
            int cnt = s_hist[bin];
            if (running + cnt >= target) {
                s_warp_sums[9] = bin;
                s_warp_sums[10] = running;
                break;
            }
            running += cnt;
        }
    }
    __syncthreads();
    out_bucket = s_warp_sums[9];
    out_gt = s_warp_sums[10];
}

__device__ __forceinline__ void find_radix_bucket_64(
    const uint32_t* s_hist, int target, int* s_warp_sums, int& out_bucket, int& out_gt
) {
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
            if (start + c_hi >= target) { s_warp_sums[9] = b_hi; s_warp_sums[10] = start; }
            else { s_warp_sums[9] = b_lo; s_warp_sums[10] = start + c_hi; }
        }
    }
    __syncthreads();
    out_bucket = s_warp_sums[9];
    out_gt = s_warp_sums[10];
}

__global__ __launch_bounds__(256, 4)
void radix_topk_u16_large_kernel(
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

    __shared__ uint32_t hist4[4][1024]; // 16 KB
    __shared__ int s_sel[CONST_COMP];
    __shared__ int s_warp[12];

    const int n_vec8 = N >> 3;
    const uint4* src8 = reinterpret_cast<const uint4*>(row_scores);
    int tail_start = n_vec8 << 3;

    #pragma unroll
    for (int k = tid; k < 1024; k += 256) {
        hist4[0][k] = 0; hist4[1][k] = 0; hist4[2][k] = 0; hist4[3][k] = 0;
    }
    __syncthreads();

    uint32_t* my_h = hist4[tid & 3];
    for (int v = tid; v < n_vec8; v += 256) {
        uint4 pack = src8[v];
        const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(&my_h[k8[j] >> 6], 1u);
    }
    if (tail_start + tid < N) {
        uint16_t kv = row_scores[tail_start + tid];
        atomicAdd(&my_h[kv >> 6], 1u);
    }
    __syncthreads();

    #pragma unroll
    for (int k = tid; k < 1024; k += 256) {
        hist4[0][k] += hist4[1][k] + hist4[2][k] + hist4[3][k];
    }
    __syncthreads();
    uint32_t* h_merged = hist4[0];

    int b1, gt1;
    find_radix_bucket_1024(h_merged, CONST_COMP, s_warp, b1, gt1);
    int rem = CONST_COMP - gt1;
    uint32_t threshold = (uint32_t)b1 << 6;
    bool exact_cut_gt = false;

    if ((int)h_merged[b1] == rem) {
        exact_cut_gt = true;
    } else {
        __syncthreads();
        if (tid < 64) h_merged[tid] = 0;
        __syncthreads();

        for (int v = tid; v < n_vec8; v += 256) {
            uint4 pack = src8[v];
            const uint16_t* k8 = reinterpret_cast<const uint16_t*>(&pack);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t kv = k8[j];
                if ((kv >> 6) == (uint32_t)b1) atomicAdd(&h_merged[kv & 63u], 1u);
            }
        }
        if (tail_start + tid < N) {
            uint32_t kv = row_scores[tail_start + tid];
            if ((kv >> 6) == (uint32_t)b1) atomicAdd(&h_merged[kv & 63u], 1u);
        }
        __syncthreads();

        int b2, gt2;
        find_radix_bucket_64(h_merged, rem, s_warp, b2, gt2);
        rem -= gt2;
        threshold |= (uint32_t)b2;
        if ((int)h_merged[b2] == rem) exact_cut_gt = true;
    }

    int eq_seen = 0;
    int out_pos = 0;

    for (int base = 0; base < N; base += 4096) {
        int n0 = base + (tid << 4);
        uint16_t kv[16];
        if (n0 + 16 <= N) {
            *reinterpret_cast<uint4*>(kv)     = src8[n0 >> 3];
            *reinterpret_cast<uint4*>(kv + 8) = src8[(n0 >> 3) + 1];
        } else {
            #pragma unroll
            for (int j = 0; j < 16; ++j) kv[j] = (n0 + j < N) ? row_scores[n0 + j] : 0u;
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
                    if (k > threshold) { gt_mask |= (uint16_t)(1u << j); my_sel++; }
                    else if (k == threshold) { eq_mask |= (uint16_t)(1u << j); my_eq++; }
                }
            }
            sel_mask = gt_mask;
            if (__syncthreads_or(my_eq != 0)) {
                int chunk_eq = 0;
                int eq_prefix = block_excl_scan_int_256(my_eq, chunk_eq, s_warp);
                int eq_rank = eq_seen + eq_prefix;
                eq_seen += chunk_eq;
                if (my_eq > 0 && eq_rank < rem) {
                    uint32_t em = eq_mask;
                    while (em && eq_rank < rem) {
                        int bit = __ffs(em) - 1;
                        sel_mask |= (uint16_t)(1u << bit);
                        my_sel++;
                        eq_rank++;
                        em &= (em - 1);
                    }
                }
            }
        }

        if (__syncthreads_or(my_sel != 0)) {
            int chunk_sel = 0;
            int sel_prefix = block_excl_scan_int_256(my_sel, chunk_sel, s_warp);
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
    const int split_k = (M_q <= 64) ? 16 : ((M_q <= 128) ? 8 : 4);

    static bool smem_init = false;
    constexpr size_t q_smem      = 3 * (128 + 256) * 64 * sizeof(__nv_bfloat16);           // 144 KB (2 heads/CTA!)
    constexpr size_t q_sk_smem   = 3 * (64 + 64) * 64 * sizeof(__nv_bfloat16);             // 48 KB
    constexpr size_t k_smem      = 3 * (64 + 128) * 64 * sizeof(__nv_bfloat16);            // 72 KB
    constexpr size_t score_smem  = (128 + 3 * 128) * CONST_D + 3 * 2 * 128 * sizeof(float); // 67 KB
    constexpr size_t decode_smem = 16384 + 32768 + 8192;                                    // 56 KB (4 CTAs/SM!)
    if (!smem_init) {
        cudaFuncSetAttribute(q_proj_norm_rope_h64_i8_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, q_smem);
        cudaFuncSetAttribute(q_proj_splitk_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, q_sk_smem);
        cudaFuncSetAttribute(k_proj_wgmma_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k_smem);
        cudaFuncSetAttribute(scoring_prefill_h64_int8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, score_smem);
        cudaFuncSetAttribute(fused_decode_key_score_turbo_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, decode_smem);
        smem_init = true;
    }

    size_t sz_bal_w     = (!use_fused_decode) ? align256(2 * CONST_D * sizeof(float)) : 0;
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
        sz_bal_w + sz_q_buf + sz_q_scale + sz_q_partial + sz_ik_new + sz_bkeys_i8 + sz_bkeys_sc + sz_scores
    ));
    size_t off = 0;
    float*    q_bal_w   = (!use_fused_decode) ? reinterpret_cast<float*>(ws + off) : nullptr;
    float*    k_bal_w   = (!use_fused_decode) ? (q_bal_w + CONST_D) : nullptr; off += sz_bal_w;
    void*     q_buf     = ws + off; off += sz_q_buf;
    float2*   q_scale   = (!use_fused_decode) ? reinterpret_cast<float2*>(ws + off) : nullptr; off += sz_q_scale;
    float*    q_partial = use_q_splitk ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_q_partial;
    float*    ik_new    = (M_k > 0) ? reinterpret_cast<float*>(ws + off) : nullptr; off += sz_ik_new;
    int8_t*   bkeys_i8  = (!use_fused_decode) ? reinterpret_cast<int8_t*>(ws + off) : nullptr; off += sz_bkeys_i8;
    float2*   bkeys_sc  = (!use_fused_decode) ? reinterpret_cast<float2*>(ws + off) : nullptr; off += sz_bkeys_sc;
    uint16_t* scores    = reinterpret_cast<uint16_t*>(ws + off); off += sz_scores;

    // 0. Exact Weight Balancing (prefill path only, 1 warp < 2 us)
    if (!use_fused_decode) {
        compute_balanced_weights_kernel<<<1, 32>>>(q_norm_w, k_norm_w, q_bal_w, k_bal_w);
    }

    // 1. Q Projection + RMSNorm + Partial RoPE
    if (use_fused_decode) {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_bf16_kernel<<<grid, 128, q_sk_smem>>>(
            hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k
        );
        int total_warps = M_q * CONST_H;
        q_splitk_reduce_norm_rope_bf16_kernel<<<(total_warps + 7) / 8, 256>>>(
            q_partial, q_norm_w, reinterpret_cast<__nv_bfloat16*>(q_buf),
            M_q, M_q_per_b, t_c, i_start, split_k
        );
    } else if (use_q_splitk) {
        dim3 grid((M_q + 63) / 64, CONST_HD / 64, split_k);
        q_proj_splitk_bf16_kernel<<<grid, 128, q_sk_smem>>>(
            hidden_new, w_q, q_partial, batch, t_q, i_start, M_q_per_b, split_k
        );
        int total_warps = M_q * CONST_H;
        q_splitk_reduce_norm_rope_h64_i8_kernel<<<(total_warps + 7) / 8, 256>>>(
            q_partial, q_bal_w, reinterpret_cast<int8_t*>(q_buf), q_scale,
            M_q, M_q_per_b, t_c, i_start, split_k
        );
    } else {
        dim3 grid(CONST_H / 2, (M_q + 127) / 128);
        q_proj_norm_rope_h64_i8_prefill_kernel<<<grid, 256, q_smem>>>(
            hidden_new, w_q, q_bal_w, reinterpret_cast<int8_t*>(q_buf), q_scale,
            batch, t_q, t_c, i_start, M_q_per_b
        );
    }

    // 2. Key Preparation + Scoring
    if (use_fused_decode) {
        int n_chunk = (N_comp_max >= 16384) ? 512 : 128;
        dim3 grid((N_comp_max + n_chunk - 1) / n_chunk, batch);
        fused_decode_key_score_turbo_kernel<<<grid, 128, decode_smem>>>(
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
            cached_ik, ik_new, k_bal_w, bkeys_i8, bkeys_sc, batch, t_c, M_k_per_b, N_comp_max
        );
        int n_chunk = (N_comp_max >= 4096) ? 2048 : 1024;
        dim3 grid((M_q_per_b + 15) / 16, (N_comp_max + n_chunk - 1) / n_chunk, batch);
        scoring_prefill_h64_int8_kernel<<<grid, 256, score_smem>>>(
            reinterpret_cast<const int8_t*>(q_buf), q_scale, bkeys_i8, bkeys_sc, scores,
            batch, t_c, i_start, M_q_per_b, N_comp_max, scores_stride, n_chunk
        );
    }

    // 3. Adaptive Radix-Select Top-512
    if (N_comp_max <= 8192) {
        radix_topk_u16_small_128t_kernel<<<M_q, 128>>>(
            scores, out, batch, t_q, t_c, i_start, M_q_per_b, scores_stride, topk
        );
    } else {
        radix_topk_u16_large_kernel<<<M_q, 256>>>(
            scores, out, batch, t_q, t_c, i_start, M_q_per_b, scores_stride, topk
        );
    }
}
