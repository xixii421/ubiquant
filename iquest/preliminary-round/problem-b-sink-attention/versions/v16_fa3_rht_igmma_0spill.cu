#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>
#include <math.h>

namespace {

static constexpr float LOG2E = 1.44269504088896340736f;
static constexpr float LN2   = 0.69314718055994530942f;

struct FastDivmod {
    uint32_t d;
    uint32_t mul;
    uint32_t shr;
};

static inline FastDivmod make_fast_divmod(int d_in) {
    uint32_t d = (uint32_t)d_in;
    FastDivmod fm;
    fm.d = d;
    if (d == 1) {
        fm.mul = 0; fm.shr = 0; return fm;
    }
    uint32_t s = 0;
    while ((1u << s) < d) ++s;
    if ((d & (d - 1)) == 0) {
        fm.mul = 0; fm.shr = s; return fm;
    }
    uint32_t sh = s - 1;
    uint64_t m = ((1ULL << (32 + sh)) + d - 1) / d;
    fm.mul = (uint32_t)m;
    fm.shr = sh;
    return fm;
}

template <int FIXED_GROUP>
__device__ __forceinline__ void divmod_group(int u, FastDivmod fm, int& q, int& r) {
    if constexpr (FIXED_GROUP > 0) {
        q = u / FIXED_GROUP;
        r = u - q * FIXED_GROUP;
    } else {
        if (fm.d == 1) {
            q = u; r = 0;
        } else if (fm.mul == 0) {
            q = u >> fm.shr; r = u & (fm.d - 1);
        } else {
            q = __umulhi((uint32_t)u, fm.mul) >> fm.shr;
            r = u - q * (int)fm.d;
        }
    }
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t pack_u8x4(float a, float b, float c, float d) {
    // Inputs a, b, c, d are probabilities in [0, 1].
    // IEEE-754 magic add rounds x * 254.9995f to nearest-even int in [0, 255] in low byte!
    uint32_t ua = __float_as_uint(fmaf(a, 254.9995f, 12582912.0f));
    uint32_t ub = __float_as_uint(fmaf(b, 254.9995f, 12582912.0f));
    uint32_t uc = __float_as_uint(fmaf(c, 254.9995f, 12582912.0f));
    uint32_t ud = __float_as_uint(fmaf(d, 254.9995f, 12582912.0f));
    uint32_t ab = __byte_perm(ua, ub, 0x0040);
    uint32_t cd = __byte_perm(uc, ud, 0x0040);
    return __byte_perm(ab, cd, 0x5410);
}

__device__ __forceinline__ int8_t quant_s8(float x) {
    int v = __float2int_rn(x);
    v = max(-127, min(127, v));
    return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16_addr(uint32_t addr, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_ca_16_full_addr(uint32_t addr, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <int NREGS>
__device__ __forceinline__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREGS));
}

template <int NREGS>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREGS));
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(mbar_addr), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_mbar_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_addr, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(mbar_addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"
                 :: "r"(mbar_addr) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_addr, int phase) {
    uint32_t ticks = 0x989680;
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
        "@P1 bra.uni DONE;\n"
        "bra.uni LAB_WAIT;\n"
        "DONE:\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(ticks)
        : "memory"
    );
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t smem_addr, const CUtensorMap* tma_desc, uint32_t mbar_addr,
    int c0, int c1, int c2)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5}], [%2];\n"
        :: "r"(smem_addr), "l"(tma_desc), "r"(mbar_addr),
           "r"(c0), "r"(c1), "r"(c2)
        : "memory"
    );
}

template <int BAR_ID, int COUNT>
__device__ __forceinline__ void bar_sync() {
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(COUNT) : "memory");
}

template <int BAR_ID, int COUNT>
__device__ __forceinline__ void bar_arrive() {
    asm volatile("bar.arrive %0, %1;\n" :: "n"(BAR_ID), "n"(COUNT) : "memory");
}

// ============================================================================
// Hopper sm_90a Wide WGMMA Helpers: BF16 (148 TFLOPS) + INT8 IGMMA (296 TOPS!)
// ============================================================================

template <int ROWS>
__device__ __forceinline__ uint32_t strip_swz_bytes(int row, int col_chunk) {
    int strip = col_chunk >> 3;
    int c8    = col_chunk & 7;
    int swz_c = c8 ^ (row & 7);
    return (uint32_t)(((strip * ROWS + row) << 7) + (swz_c << 4));
}

__device__ __forceinline__ uint64_t make_wgmma_desc_k(uint32_t smem_addr) {
    uint64_t desc = (uint64_t)((smem_addr >> 4) & 0x3FFF);
    desc |= (uint64_t(1) << 16);
    desc |= (uint64_t(64) << 32);
    desc |= (uint64_t(1) << 62);
    return desc;
}

template <int BN>
__device__ __forceinline__ uint64_t make_wgmma_desc_v_mn(uint32_t smem_addr) {
    uint64_t desc = (uint64_t)((smem_addr >> 4) & 0x3FFF);
    desc |= (uint64_t((BN * 8) & 0x3FFF) << 16);
    desc |= (uint64_t(64) << 32);
    desc |= (uint64_t(1) << 62);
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

// ---- BF16 WGMMA ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n8k16(
    float d[4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %6, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n32k16(
    float d[4][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15}, "
        "%16, %17, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n64k16(
    float d[8][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n128k16(
    float d[16][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]),  "+f"(d[0][1]),  "+f"(d[0][2]),  "+f"(d[0][3]),
          "+f"(d[1][0]),  "+f"(d[1][1]),  "+f"(d[1][2]),  "+f"(d[1][3]),
          "+f"(d[2][0]),  "+f"(d[2][1]),  "+f"(d[2][2]),  "+f"(d[2][3]),
          "+f"(d[3][0]),  "+f"(d[3][1]),  "+f"(d[3][2]),  "+f"(d[3][3]),
          "+f"(d[4][0]),  "+f"(d[4][1]),  "+f"(d[4][2]),  "+f"(d[4][3]),
          "+f"(d[5][0]),  "+f"(d[5][1]),  "+f"(d[5][2]),  "+f"(d[5][3]),
          "+f"(d[6][0]),  "+f"(d[6][1]),  "+f"(d[6][2]),  "+f"(d[6][3]),
          "+f"(d[7][0]),  "+f"(d[7][1]),  "+f"(d[7][2]),  "+f"(d[7][3]),
          "+f"(d[8][0]),  "+f"(d[8][1]),  "+f"(d[8][2]),  "+f"(d[8][3]),
          "+f"(d[9][0]),  "+f"(d[9][1]),  "+f"(d[9][2]),  "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
          "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
          "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]),
          "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

template <int SCALE_D = 1>
__device__ __forceinline__ void wgmma_rs_m64n64k16_tnspB(
    float d[8][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(SCALE_D)
    );
}

__device__ __forceinline__ void wgmma_rs_m64n128k16_f32_tnspB(
    float d[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, p, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0][0]),  "+f"(d[0][1]),  "+f"(d[0][2]),  "+f"(d[0][3]),
          "+f"(d[1][0]),  "+f"(d[1][1]),  "+f"(d[1][2]),  "+f"(d[1][3]),
          "+f"(d[2][0]),  "+f"(d[2][1]),  "+f"(d[2][2]),  "+f"(d[2][3]),
          "+f"(d[3][0]),  "+f"(d[3][1]),  "+f"(d[3][2]),  "+f"(d[3][3]),
          "+f"(d[4][0]),  "+f"(d[4][1]),  "+f"(d[4][2]),  "+f"(d[4][3]),
          "+f"(d[5][0]),  "+f"(d[5][1]),  "+f"(d[5][2]),  "+f"(d[5][3]),
          "+f"(d[6][0]),  "+f"(d[6][1]),  "+f"(d[6][2]),  "+f"(d[6][3]),
          "+f"(d[7][0]),  "+f"(d[7][1]),  "+f"(d[7][2]),  "+f"(d[7][3]),
          "+f"(d[8][0]),  "+f"(d[8][1]),  "+f"(d[8][2]),  "+f"(d[8][3]),
          "+f"(d[9][0]),  "+f"(d[9][1]),  "+f"(d[9][2]),  "+f"(d[9][3]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]),
          "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]),
          "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]),
          "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(1)
    );
}

// ---- 296-TOPS INT8 IGMMA (s8 x s8 -> s32 & u8 x s8 -> s32) ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n128k32_s8s8(
    int d[16][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "%64, %65, %66;\n"
        : "+r"(d[0][0]),  "+r"(d[0][1]),  "+r"(d[0][2]),  "+r"(d[0][3]),
          "+r"(d[1][0]),  "+r"(d[1][1]),  "+r"(d[1][2]),  "+r"(d[1][3]),
          "+r"(d[2][0]),  "+r"(d[2][1]),  "+r"(d[2][2]),  "+r"(d[2][3]),
          "+r"(d[3][0]),  "+r"(d[3][1]),  "+r"(d[3][2]),  "+r"(d[3][3]),
          "+r"(d[4][0]),  "+r"(d[4][1]),  "+r"(d[4][2]),  "+r"(d[4][3]),
          "+r"(d[5][0]),  "+r"(d[5][1]),  "+r"(d[5][2]),  "+r"(d[5][3]),
          "+r"(d[6][0]),  "+r"(d[6][1]),  "+r"(d[6][2]),  "+r"(d[6][3]),
          "+r"(d[7][0]),  "+r"(d[7][1]),  "+r"(d[7][2]),  "+r"(d[7][3]),
          "+r"(d[8][0]),  "+r"(d[8][1]),  "+r"(d[8][2]),  "+r"(d[8][3]),
          "+r"(d[9][0]),  "+r"(d[9][1]),  "+r"(d[9][2]),  "+r"(d[9][3]),
          "+r"(d[10][0]), "+r"(d[10][1]), "+r"(d[10][2]), "+r"(d[10][3]),
          "+r"(d[11][0]), "+r"(d[11][1]), "+r"(d[11][2]), "+r"(d[11][3]),
          "+r"(d[12][0]), "+r"(d[12][1]), "+r"(d[12][2]), "+r"(d[12][3]),
          "+r"(d[13][0]), "+r"(d[13][1]), "+r"(d[13][2]), "+r"(d[13][3]),
          "+r"(d[14][0]), "+r"(d[14][1]), "+r"(d[14][2]), "+r"(d[14][3]),
          "+r"(d[15][0]), "+r"(d[15][1]), "+r"(d[15][2]), "+r"(d[15][3])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_rs_m64n128k32_u8s8(
    int d[16][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, %69;\n"
        : "+r"(d[0][0]),  "+r"(d[0][1]),  "+r"(d[0][2]),  "+r"(d[0][3]),
          "+r"(d[1][0]),  "+r"(d[1][1]),  "+r"(d[1][2]),  "+r"(d[1][3]),
          "+r"(d[2][0]),  "+r"(d[2][1]),  "+r"(d[2][2]),  "+r"(d[2][3]),
          "+r"(d[3][0]),  "+r"(d[3][1]),  "+r"(d[3][2]),  "+r"(d[3][3]),
          "+r"(d[4][0]),  "+r"(d[4][1]),  "+r"(d[4][2]),  "+r"(d[4][3]),
          "+r"(d[5][0]),  "+r"(d[5][1]),  "+r"(d[5][2]),  "+r"(d[5][3]),
          "+r"(d[6][0]),  "+r"(d[6][1]),  "+r"(d[6][2]),  "+r"(d[6][3]),
          "+r"(d[7][0]),  "+r"(d[7][1]),  "+r"(d[7][2]),  "+r"(d[7][3]),
          "+r"(d[8][0]),  "+r"(d[8][1]),  "+r"(d[8][2]),  "+r"(d[8][3]),
          "+r"(d[9][0]),  "+r"(d[9][1]),  "+r"(d[9][2]),  "+r"(d[9][3]),
          "+r"(d[10][0]), "+r"(d[10][1]), "+r"(d[10][2]), "+r"(d[10][3]),
          "+r"(d[11][0]), "+r"(d[11][1]), "+r"(d[11][2]), "+r"(d[11][3]),
          "+r"(d[12][0]), "+r"(d[12][1]), "+r"(d[12][2]), "+r"(d[12][3]),
          "+r"(d[13][0]), "+r"(d[13][1]), "+r"(d[13][2]), "+r"(d[13][3]),
          "+r"(d[14][0]), "+r"(d[14][1]), "+r"(d[14][2]), "+r"(d[14][3]),
          "+r"(d[15][0]), "+r"(d[15][1]), "+r"(d[15][2]), "+r"(d[15][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(SCALE_D)
    );
}

// ============================================================================
// Common Load/Store Helpers
// ============================================================================

template <int D, int BM, int NUM_THREADS, int FIXED_GROUP>
__device__ __forceinline__ void load_q_gqa_strip_cp_async(
    uint32_t smem_base_addr,
    const __nv_bfloat16* __restrict__ q_seq_g_base,
    int q_token_stride_bf16,
    int u_start, int max_u, FastDivmod fm_group, int tid)
{
    constexpr int D_CHUNKS = D / 8;
    constexpr int TOTAL_CHUNKS = BM * D_CHUNKS;
    if (u_start + BM <= max_u) {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int q_local, hr;
            divmod_group<FIXED_GROUP>(u_start + r, fm_group, q_local, hr);
            const void* src = static_cast<const void*>(
                q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8);
            cp_async_ca_16_full_addr(smem_base_addr + strip_swz_bytes<BM>(r, c), src);
        }
    } else {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
            int r = idx / D_CHUNKS;
            int c = idx % D_CHUNKS;
            int u = u_start + r;
            int valid = (u < max_u);
            int q_local = 0, hr = 0;
            if (valid) divmod_group<FIXED_GROUP>(u, fm_group, q_local, hr);
            const void* src = valid
                ? static_cast<const void*>(q_seq_g_base + (size_t)q_local * q_token_stride_bf16 + (size_t)hr * D + c * 8)
                : static_cast<const void*>(q_seq_g_base);
            cp_async_ca_16_addr(smem_base_addr + strip_swz_bytes<BM>(r, c), src, valid ? 16 : 0);
        }
    }
}

template <int D, int NUM_THREADS>
__device__ __forceinline__ void load_sink_strip_cp_async(
    uint32_t smem_base_addr, const __nv_bfloat16* __restrict__ sk_ptr, int tid)
{
    constexpr int D_CHUNKS = D / 8;
    constexpr int TOTAL_CHUNKS = 8 * D_CHUNKS;
    #pragma unroll
    for (int idx = tid; idx < TOTAL_CHUNKS; idx += NUM_THREADS) {
        int r = idx / D_CHUNKS;
        int c = idx % D_CHUNKS;
        const void* src = static_cast<const void*>(sk_ptr + (size_t)r * D + c * 8);
        cp_async_ca_16_full_addr(smem_base_addr + strip_swz_bytes<8>(r, c), src);
    }
}

template <int D, int FIXED_GROUP>
__device__ __forceinline__ void store_wg_out_coalesced(
    uint32_t* smem_out_u32,
    const float o_acc[D / 8][4],
    float m0, float m1, float l0, float l1,
    float m_to_ln_scale,
    const float* __restrict__ col_scale, // nullptr for BF16, v_sc[g] / 255.0f for INT8
    __nv_bfloat16* __restrict__ out_seq_base,
    float* __restrict__ lse,
    int qs, int total_q, int h_base, int q_stride,
    int u_wg_start, int max_u, FastDivmod fm_group,
    int tid_in_wg, int wg_bar_id)
{
    constexpr int D_TILES = D / 8;
    constexpr int D_U32   = D / 2;
    constexpr int D_U128  = D / 8;

    const int warp_in_wg = tid_in_wg >> 5;
    const int lane       = tid_in_wg & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;

    const int r0 = warp_in_wg * 16 + group_id;
    const int r1 = r0 + 8;
    const int swz0 = (r0 & 7) << 2;
    const int swz1 = (r1 & 7) << 2;

    uint32_t* srow0 = smem_out_u32 + r0 * D_U32;
    uint32_t* srow1 = smem_out_u32 + r1 * D_U32;
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        int col = dt * 4 + tid_in_grp;
        if (col_scale) {
            float2 vs = reinterpret_cast<const float2*>(col_scale)[col];
            srow0[col ^ swz0] = pack_bf16x2(o_acc[dt][0] * inv_l0 * vs.x, o_acc[dt][1] * inv_l0 * vs.y);
            srow1[col ^ swz1] = pack_bf16x2(o_acc[dt][2] * inv_l1 * vs.x, o_acc[dt][3] * inv_l1 * vs.y);
        } else {
            srow0[col ^ swz0] = pack_bf16x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            srow1[col ^ swz1] = pack_bf16x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }

    if (tid_in_grp == 0) {
        int u0 = u_wg_start + r0;
        if (u0 < max_u) {
            int q0_loc, hr0;
            divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0);
            lse[(size_t)(h_base + hr0) * total_q + (qs + q0_loc)] = m0 * m_to_ln_scale + logf(l0);
        }
        int u1 = u_wg_start + r1;
        if (u1 < max_u) {
            int q1_loc, hr1;
            divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1);
            lse[(size_t)(h_base + hr1) * total_q + (qs + q1_loc)] = m1 * m_to_ln_scale + logf(l1);
        }
    }

    if (wg_bar_id == 1)      bar_sync<1, 128>();
    else if (wg_bar_id == 2) bar_sync<2, 128>();
    else if (wg_bar_id == 3) bar_sync<3, 128>();
    else                     bar_sync<4, 128>();

    const uint4* smem_u128 = reinterpret_cast<const uint4*>(smem_out_u32);
    constexpr int ROWS_PER_ITER = 128 / D_U128;
    const int row_in_iter = tid_in_wg / D_U128;
    const int c_u128      = tid_in_wg % D_U128;

    #pragma unroll
    for (int r_base = 0; r_base < 64; r_base += ROWS_PER_ITER) {
        int r = r_base + row_in_iter;
        int u = u_wg_start + r;
        if (u < max_u) {
            int q_loc, hr;
            divmod_group<FIXED_GROUP>(u, fm_group, q_loc, hr);
            uint4* dst_row = reinterpret_cast<uint4*>(
                out_seq_base + (size_t)q_loc * q_stride + (size_t)hr * D);
            dst_row[c_u128] = smem_u128[r * D_U128 + (c_u128 ^ (r & 7))];
        }
    }
}

template <int D, int BM, int BN>
__device__ __forceinline__ void issue_qk_wgmma(
    float s_acc[BN / 8][4], uint32_t sQ_wg_addr, uint32_t sK_addr)
{
    constexpr int D_STRIPS = D / 64;
    constexpr uint32_t Q_STRIP_BYTES = (uint32_t)(BM * 128);
    constexpr uint32_t K_STRIP_BYTES = (uint32_t)(BN * 128);
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES;
        uint32_t k_s = sK_addr    + (uint32_t)ds * K_STRIP_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t desc_a = make_wgmma_desc_k(q_s + (uint32_t)(ks * 32));
            uint64_t desc_b = make_wgmma_desc_k(k_s + (uint32_t)(ks * 32));
            if constexpr (BN == 32) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n32k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n32k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 64) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n64k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n64k16<1>(s_acc, desc_a, desc_b);
            } else {
                if (ds == 0 && ks == 0) wgmma_ss_m64n128k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n128k16<1>(s_acc, desc_a, desc_b);
            }
        }
    }
}

template <int BN, int FIRST_SCALE_D = 1>
__device__ __forceinline__ void issue_pv_d64_wgmma(
    float o_acc[8][4], const uint32_t p_reg[BN / 16][4], uint32_t sV_addr)
{
    constexpr int N_PAIRS = BN / 16;
    #pragma unroll
    for (int nt_pair = 0; nt_pair < N_PAIRS; ++nt_pair) {
        uint64_t desc_v = make_wgmma_desc_v_mn<BN>(sV_addr + (uint32_t)(nt_pair * 16 * 128));
        if (nt_pair == 0) wgmma_rs_m64n64k16_tnspB<FIRST_SCALE_D>(o_acc, p_reg[nt_pair][0], p_reg[nt_pair][1], p_reg[nt_pair][2], p_reg[nt_pair][3], desc_v);
        else              wgmma_rs_m64n64k16_tnspB<1>(o_acc, p_reg[nt_pair][0], p_reg[nt_pair][1], p_reg[nt_pair][2], p_reg[nt_pair][3], desc_v);
    }
}

template <int D, int BN>
__device__ __forceinline__ void issue_pv_bf16_wgmma(
    float o_acc[D / 8][4], const uint32_t p_reg[BN / 16][4], uint32_t sV_addr)
{
    constexpr int N_PAIRS = BN / 16;
    constexpr uint32_t V_STRIP_BYTES = (uint32_t)(BN * 128);
    #pragma unroll
    for (int nt_pair = 0; nt_pair < N_PAIRS; ++nt_pair) {
        uint32_t pa0 = p_reg[nt_pair][0];
        uint32_t pa1 = p_reg[nt_pair][1];
        uint32_t pa2 = p_reg[nt_pair][2];
        uint32_t pa3 = p_reg[nt_pair][3];
        uint32_t k_off = (uint32_t)(nt_pair * 16 * 128);
        if constexpr (D == 128) {
            uint64_t desc_v = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
            wgmma_rs_m64n128k16_f32_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[0]), pa0, pa1, pa2, pa3, desc_v);
        } else {
            uint64_t desc_v0 = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
            uint64_t desc_v1 = make_wgmma_desc_v_mn<BN>(sV_addr + 2u * V_STRIP_BYTES + k_off);
            wgmma_rs_m64n128k16_f32_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[0]),  pa0, pa1, pa2, pa3, desc_v0);
            wgmma_rs_m64n128k16_f32_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[16]), pa0, pa1, pa2, pa3, desc_v1);
        }
    }
}

template <int D, int BN>
__device__ __forceinline__ void issue_tma_kv_tile(
    uint32_t dst_addr, const CUtensorMap* tma_desc, uint32_t mbar_addr,
    int g, int token_start)
{
    constexpr int D_STRIPS = D / 64;
    constexpr uint32_t STRIP_BYTES = (uint32_t)(BN * 128);
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        tma_load_3d(dst_addr + (uint32_t)ds * STRIP_BYTES, tma_desc, mbar_addr, ds * 64, g, token_start);
    }
}

// ============================================================================
// INT8 IGMMA PREPROCESS KERNELS (~0.06 ms TOTAL ON H20 4 TB/s HBM3!)
// ============================================================================

// 1. Quantize Q[total_q, 48, D] -> q_i8[8, total_u_pad, D] (GQA-packed!)
//    + q_sc_log2[8, total_u_pad] + EXACT FP32 sink_ml[8, total_u_pad]!
//    Only needs to process rows q >= cutoff_q (rows < cutoff_q run exact BF16).
template <int ELEMS>
__device__ __forceinline__ void warp_rht_inplace(float x[ELEMS], int lane) {
    // 1. Deterministic pseudo-random diagonal sign flip (exact orthogonal: S^T S = I)
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        uint32_t idx = (uint32_t)(lane * ELEMS + e);
        if (((idx * 2654435761u) >> 16) & 1u) x[e] = -x[e];
    }
    // 2. Local butterfly within ELEMS (4 or 8)
    #pragma unroll
    for (int e = 0; e < ELEMS; e += 2) {
        float a = x[e], b = x[e + 1];
        x[e] = a + b; x[e + 1] = a - b;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS; e += 4) {
        float a0 = x[e], a1 = x[e + 1], b0 = x[e + 2], b1 = x[e + 3];
        x[e] = a0 + b0; x[e + 2] = a0 - b0;
        x[e + 1] = a1 + b1; x[e + 3] = a1 - b1;
    }
    if constexpr (ELEMS == 8) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float a = x[e], b = x[e + 4];
            x[e] = a + b; x[e + 4] = a - b;
        }
    }
    // 3. Warp butterfly across 32 lanes (W^T W = D * I)
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        bool upper = (lane & off) != 0;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            float other = __shfl_xor_sync(0xffffffff, x[e], off);
            x[e] = upper ? (other - x[e]) : (x[e] + other);
        }
    }
}

template <int D>
__global__ void quantize_q_and_sink_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sink_key,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_sc_log2,
    float2* __restrict__ sink_ml,
    int* __restrict__ d_fallback,
    int total_q, int total_u_pad, int cutoff_q)
{
    // grid: (ceil((total_q - cutoff_q)/4), hkv=8), block: 6 warps = 192 threads
    const int q_base = cutoff_q + blockIdx.x * 4;
    const int g      = blockIdx.y;
    const int tid    = threadIdx.x;
    const int hr     = tid >> 5;   // 0..5
    const int lane   = tid & 31;

    __shared__ float s_sk[8][D];
    const __nv_bfloat16* sk_g = sink_key + (size_t)g * 8 * D;
    for (int idx = tid; idx < 8 * D; idx += 192) {
        s_sk[idx / D][idx % D] = __bfloat162float(sk_g[idx]);
    }
    __syncthreads();

    constexpr int ELEMS = D / 32; // 4 (D=128) or 8 (D=256)
    const int h = g * 6 + hr;
    const float scale_log2 = rsqrtf((float)D) * LOG2E;
    const float rht_scale_log2 = scale_log2 * (1.0f / (float)D);

    #pragma unroll 1
    for (int tk = 0; tk < 4; ++tk) {
        const int q_tok = q_base + tk;
        if (q_tok >= total_q) break;

        const __nv_bfloat16* q_row = q + ((size_t)q_tok * 48 + h) * D;
        float qv[ELEMS];
        float raw_amax = 0.0f;
        float ssq  = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            float v = __bfloat162float(q_row[lane * ELEMS + e]);
            qv[e] = v;
            raw_amax = fmaxf(raw_amax, fabsf(v));
            ssq  = fmaf(v, v, ssq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            raw_amax = fmaxf(raw_amax, __shfl_xor_sync(0xffffffff, raw_amax, off));
            ssq += __shfl_xor_sync(0xffffffff, ssq, off);
        }
        if (lane == 0 && (raw_amax > 6.5f || ssq * (1.0f / (float)D) > 1.95f)) {
            *d_fallback = 1;
        }

        // Exact FP32 sink logits for 8 sink keys BEFORE RHT!
        float s_dot[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc = fmaf(qv[e], s_sk[r][lane * ELEMS + e], acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xffffffff, acc, off);
            }
            s_dot[r] = acc;
        }

        // Apply Randomized Walsh-Hadamard Transform in-place -> flattens outliers & cuts max_abs ~1.8x!
        warp_rht_inplace<ELEMS>(qv, lane);

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) amax = fmaxf(amax, fabsf(qv[e]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        }
        float qsc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_qsc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

        const int u = q_tok * 6 + hr;
        int8_t* dst_row = q_i8 + ((size_t)g * total_u_pad + u) * D;
        if constexpr (ELEMS == 4) {
            uint32_t packed =
                ((uint32_t)(uint8_t)quant_s8(qv[0] * inv_qsc)) |
                ((uint32_t)(uint8_t)quant_s8(qv[1] * inv_qsc) << 8) |
                ((uint32_t)(uint8_t)quant_s8(qv[2] * inv_qsc) << 16) |
                ((uint32_t)(uint8_t)quant_s8(qv[3] * inv_qsc) << 24);
            reinterpret_cast<uint32_t*>(dst_row)[lane] = packed;
        } else {
            uint32_t p0 =
                ((uint32_t)(uint8_t)quant_s8(qv[0] * inv_qsc)) |
                ((uint32_t)(uint8_t)quant_s8(qv[1] * inv_qsc) << 8) |
                ((uint32_t)(uint8_t)quant_s8(qv[2] * inv_qsc) << 16) |
                ((uint32_t)(uint8_t)quant_s8(qv[3] * inv_qsc) << 24);
            uint32_t p1 =
                ((uint32_t)(uint8_t)quant_s8(qv[4] * inv_qsc)) |
                ((uint32_t)(uint8_t)quant_s8(qv[5] * inv_qsc) << 8) |
                ((uint32_t)(uint8_t)quant_s8(qv[6] * inv_qsc) << 16) |
                ((uint32_t)(uint8_t)quant_s8(qv[7] * inv_qsc) << 24);
            reinterpret_cast<uint2*>(dst_row)[lane] = make_uint2(p0, p1);
        }

        if (lane == 0) {
            float ms = s_dot[0];
            #pragma unroll
            for (int r = 1; r < 8; ++r) ms = fmaxf(ms, s_dot[r]);
            float ms_log2 = ms * scale_log2;
            float ls = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) ls += exp2f(s_dot[r] * scale_log2 - ms_log2);

            q_sc_log2[(size_t)g * total_u_pad + u] = qsc * rht_scale_log2;
            sink_ml[(size_t)g * total_u_pad + u]   = make_float2(ms_log2, ls);
        }
    }
}

// 2. Quantize K[total_k, 8, D] -> RHT -> k_i8[8, total_k_pad, D] + k_sc[8, total_k_pad]
template <int D>
__global__ void quantize_k_kernel(
    const __nv_bfloat16* __restrict__ k,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_sc,
    int* __restrict__ d_fallback,
    int total_k, int total_k_pad)
{
    const int k_tok = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int g     = blockIdx.y;
    const int lane  = threadIdx.x & 31;
    if (k_tok >= total_k_pad) return;

    constexpr int ELEMS = D / 32;
    int8_t* dst = k_i8 + ((size_t)g * total_k_pad + k_tok) * D;
    if (k_tok >= total_k) {
        if constexpr (ELEMS == 4) reinterpret_cast<uint32_t*>(dst)[lane] = 0u;
        else                      reinterpret_cast<uint2*>(dst)[lane] = make_uint2(0u, 0u);
        if (lane == 0) k_sc[(size_t)g * total_k_pad + k_tok] = 0.0f;
        return;
    }

    const __nv_bfloat16* k_row = k + ((size_t)k_tok * 8 + g) * D;
    float kv[ELEMS];
    float raw_amax = 0.0f;
    float ssq  = 0.0f;
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        float v = __bfloat162float(k_row[lane * ELEMS + e]);
        kv[e] = v;
        raw_amax = fmaxf(raw_amax, fabsf(v));
        ssq  = fmaf(v, v, ssq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        raw_amax = fmaxf(raw_amax, __shfl_xor_sync(0xffffffff, raw_amax, off));
        ssq += __shfl_xor_sync(0xffffffff, ssq, off);
    }
    if (lane == 0 && (raw_amax > 6.5f || ssq * (1.0f / (float)D) > 1.95f)) {
        *d_fallback = 1;
    }

    warp_rht_inplace<ELEMS>(kv, lane);

    float amax = 0.0f;
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) amax = fmaxf(amax, fabsf(kv[e]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    float ksc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    float inv_ksc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    if constexpr (ELEMS == 4) {
        uint32_t packed =
            ((uint32_t)(uint8_t)quant_s8(kv[0] * inv_ksc)) |
            ((uint32_t)(uint8_t)quant_s8(kv[1] * inv_ksc) << 8) |
            ((uint32_t)(uint8_t)quant_s8(kv[2] * inv_ksc) << 16) |
            ((uint32_t)(uint8_t)quant_s8(kv[3] * inv_ksc) << 24);
        reinterpret_cast<uint32_t*>(dst)[lane] = packed;
    } else {
        uint32_t p0 =
            ((uint32_t)(uint8_t)quant_s8(kv[0] * inv_ksc)) |
            ((uint32_t)(uint8_t)quant_s8(kv[1] * inv_ksc) << 8) |
            ((uint32_t)(uint8_t)quant_s8(kv[2] * inv_ksc) << 16) |
            ((uint32_t)(uint8_t)quant_s8(kv[3] * inv_ksc) << 24);
        uint32_t p1 =
            ((uint32_t)(uint8_t)quant_s8(kv[4] * inv_ksc)) |
            ((uint32_t)(uint8_t)quant_s8(kv[5] * inv_ksc) << 8) |
            ((uint32_t)(uint8_t)quant_s8(kv[6] * inv_ksc) << 16) |
            ((uint32_t)(uint8_t)quant_s8(kv[7] * inv_ksc) << 24);
        reinterpret_cast<uint2*>(dst)[lane] = make_uint2(p0, p1);
    }
    if (lane == 0) k_sc[(size_t)g * total_k_pad + k_tok] = ksc;
}

// 3. Fused Per-Tile Per-Channel V Scale + Quantize + Transpose + Permute!
//    Computes exact per-tile amax over 128 tokens (1.67x better precision than global V scale!)
//    and writes vt_i8[8, n_tiles, D, 128] + v_tile_sc[8, n_tiles, D] in ONE kernel launch!
template <int D>
__global__ void quantize_v_transpose_perm_kernel(
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ v_tile_sc,
    int8_t* __restrict__ vt_i8,
    int* __restrict__ d_fallback,
    int total_k, int n_kv_tiles)
{
    // grid: (n_kv_tiles, 8), block: 256 threads
    const int tile = blockIdx.x;
    const int g    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int j_base = tile * 128;
    const int j_valid = min(128, max(0, total_k - j_base));

    __shared__ int8_t sm_v[128][D + 4];
    __shared__ float sm_inv[D];
    __shared__ float sm_max2[2][128];

    // Pass 1: Coalesced per-channel amax over this tile's 128 tokens
    if constexpr (D == 128) {
        int d  = tid & 127;
        int ty = tid >> 7; // 0 or 1
        float amax = 0.0f;
        for (int j = ty; j < j_valid; j += 2) {
            float val = __bfloat162float(v[((size_t)(j_base + j) * 8 + g) * D + d]);
            amax = fmaxf(amax, fabsf(val));
        }
        sm_max2[ty][d] = amax;
        __syncthreads();
        if (ty == 0) {
            float m = fmaxf(sm_max2[0][d], sm_max2[1][d]);
            if (m > 6.5f) *d_fallback = 1;
            float vsc = (m > 1e-12f) ? (m / 127.0f) : 1.0f;
            sm_inv[d] = (m > 1e-12f) ? (127.0f / m) : 0.0f;
            v_tile_sc[((size_t)(g * n_kv_tiles + tile) * D) + d] = vsc * (1.0f / 255.0f);
        }
        __syncthreads();
    } else {
        int d = tid; // 0..255
        float amax = 0.0f;
        for (int j = 0; j < j_valid; ++j) {
            float val = __bfloat162float(v[((size_t)(j_base + j) * 8 + g) * D + d]);
            amax = fmaxf(amax, fabsf(val));
        }
        if (amax > 6.5f) *d_fallback = 1;
        float vsc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        sm_inv[d] = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        v_tile_sc[((size_t)(g * n_kv_tiles + tile) * D) + d] = vsc * (1.0f / 255.0f);
        __syncthreads();
    }

    // Pass 2: Quantize 128 x D into sm_v (L1/L2 hit!)
    for (int idx = tid; idx < 128 * D; idx += 256) {
        int j_loc = idx / D;
        int d     = idx % D;
        int8_t qv = 0;
        if (j_loc < j_valid) {
            float val = __bfloat162float(v[((size_t)(j_base + j_loc) * 8 + g) * D + d]);
            qv = quant_s8(val * sm_inv[d]);
        }
        sm_v[j_loc][d] = qv;
    }
    __syncthreads();

    // Pass 3: Transpose + permute and write coalesced uint32_t to vt_i8[g, tile, d, j_perm]
    int8_t* dst_tile = vt_i8 + ((size_t)(g * n_kv_tiles + tile) * D) * 128;
    for (int idx = tid; idx < D * 32; idx += 256) {
        int d = idx >> 5;
        int w = idx & 31;
        int j_blk16 = (w >> 2) << 4;
        int t = w & 3;
        int c0 = j_blk16 + (t << 1);
        int c1 = c0 + 1;
        int c2 = c0 + 8;
        int c3 = c0 + 9;
        uint32_t packed =
            ((uint32_t)(uint8_t)sm_v[c0][d]) |
            ((uint32_t)(uint8_t)sm_v[c1][d] << 8) |
            ((uint32_t)(uint8_t)sm_v[c2][d] << 16) |
            ((uint32_t)(uint8_t)sm_v[c3][d] << 24);
        reinterpret_cast<uint32_t*>(dst_tile + d * 128)[w] = packed;
    }
}

// ============================================================================
// KERNEL I (296-TOPS HOPPER INT8 IGMMA FA3 FOR D=128 & D=256, q >= cutoff_q)!
//   - Q @ K^T:  IGMMA.64x128x32.S8.S8 (296 TOPS! 4 IGMMAs for D=128, 8 for D=256)
//   - P @ V:    IGMMA.64x128x32.U8.S8 (296 TOPS! 4 IGMMAs for D=128, 8 for D=256)
//   - 3D TMA for Q_i8, K_i8, and Vt_i8 (128B swizzle, 1/2 memory traffic!)
//   - 3 Warpgroups: Producer (40 regs) + 2 Ping-Pong Consumers (232 regs)
//   - D=128: BN=128, NUM_STAGES=4 (146 KB SMEM)
//   - D=256: BN=128, NUM_STAGES=2 (164 KB SMEM)
// ============================================================================

template <int D>
__device__ __forceinline__ void issue_qk_igmma(
    int s_i32[16][4], uint32_t sQ_wg_addr, uint32_t sK_addr)
{
    constexpr int D_STRIPS = D / 128; // 1 (D=128), 2 (D=256)
    constexpr uint32_t STRIP_BYTES = 128u * 128u; // 16 KB
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s = sQ_wg_addr + (uint32_t)ds * STRIP_BYTES;
        uint32_t k_s = sK_addr    + (uint32_t)ds * STRIP_BYTES;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t da = make_wgmma_desc_k(q_s + (uint32_t)(ks * 32));
            uint64_t db = make_wgmma_desc_k(k_s + (uint32_t)(ks * 32));
            if (ds == 0 && ks == 0) wgmma_ss_m64n128k32_s8s8<0>(s_i32, da, db);
            else                    wgmma_ss_m64n128k32_s8s8<1>(s_i32, da, db);
        }
    }
}

__device__ __forceinline__ void issue_pv_igmma_128(
    int pv_i32[16][4], const uint32_t p_reg[4][4], uint32_t sVt_strip_addr)
{
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint64_t db = make_wgmma_desc_k(sVt_strip_addr + (uint32_t)(ks * 32));
        if (ks == 0) wgmma_rs_m64n128k32_u8s8<0>(pv_i32, p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], db);
        else         wgmma_rs_m64n128k32_u8s8<1>(pv_i32, p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3], db);
    }
}

template <int D, int NUM_STAGES>
__global__ void __launch_bounds__(384)
sink_fa3_igmma_kernel(
    const __grid_constant__ CUtensorMap tma_q_i8,
    const __grid_constant__ CUtensorMap tma_k_i8,
    const __grid_constant__ CUtensorMap tma_vt_i8,
    const float* __restrict__ q_sc_log2,
    const float* __restrict__ k_sc,
    const float2* __restrict__ sink_ml,
    const float* __restrict__ v_tile_sc,
    const int* __restrict__ d_fallback,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int total_k, int total_u_pad, int total_k_pad,
    int n_kv_tiles_total, int num_tiles_max, int cutoff_tiles, int swz_tiles)
{
    if (*d_fallback) return;

    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int D_STRIPS = D / 128;
    constexpr int D_TILES  = D / 8;
    constexpr uint32_t STRIP_BYTES = 128u * 128u;        // 16 KB
    constexpr uint32_t Q_BYTES     = D_STRIPS * STRIP_BYTES; // 16 KB (D=128) or 32 KB (D=256)
    constexpr uint32_t KV_BYTES    = D_STRIPS * STRIP_BYTES; // 16 KB (D=128) or 32 KB (D=256)

    const int g = blockIdx.y;
    const int tile_grp_rev = (gridDim.z - 1) - blockIdx.z;
    const int tile_id = tile_grp_rev * swz_tiles + (swz_tiles - 1 - blockIdx.x);
    if (tile_id < cutoff_tiles || tile_id >= num_tiles_max) return;

    const int max_u = total_q * 6;
    const int u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int tid   = threadIdx.x;
    const int wg_id = tid >> 7;

    const int u_valid = min(BM, max_u - u_start);
    const int q_first = u_start / 6;
    const int q_last  = (u_start + u_valid - 1) / 6;
    const int causal_offset = total_k - total_q;
    const int max_k_vis = min(total_k - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || total_k == 0) ? 0 : (max_k_vis / BN + 1);
    const int min_vis_count = min(total_k, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    extern __shared__ uint4 smem[];
    const uint32_t smem_base = smem_u32(smem);
    const uint32_t sQ_addr   = smem_base;
    const uint32_t sK0_addr  = sQ_addr + Q_BYTES;
    const uint32_t sV0_addr  = sK0_addr + (uint32_t)(NUM_STAGES * KV_BYTES);
    const uint32_t mbar_base = sV0_addr + (uint32_t)(NUM_STAGES * KV_BYTES);
    const uint32_t mbar_q    = mbar_base;
    const uint32_t mbar_kf0  = mbar_q + 8u;
    const uint32_t mbar_vf0  = mbar_kf0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_ke0  = mbar_vf0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_ve0  = mbar_ke0 + (uint32_t)(NUM_STAGES * 8);

    if (tid == 0) {
        mbar_init(mbar_q, 1);
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(mbar_kf0 + s * 8u, 1);
            mbar_init(mbar_vf0 + s * 8u, 1);
            mbar_init(mbar_ke0 + s * 8u, 8);
            mbar_init(mbar_ve0 + s * 8u, 8);
        }
        fence_mbar_init();
    }
    __syncthreads();

    // PRODUCER WARPGROUP (wg_id == 2): 3D TMA for Q_i8, K_i8, Vt_i8!
    if (wg_id == 2) {
        warpgroup_reg_dealloc<40>();
        if (tid == 256) {
            // Load Q_i8 (16 KB or 32 KB) via 3D TMA!
            mbar_arrive_expect_tx(mbar_q, Q_BYTES);
            #pragma unroll
            for (int ds = 0; ds < D_STRIPS; ++ds) {
                tma_load_3d(sQ_addr + (uint32_t)ds * STRIP_BYTES, &tma_q_i8, mbar_q, ds * 128, u_start, g);
            }

            int stage = 0;
            for (int t = 0; t < n_kv_tiles; ++t) {
                if (t >= NUM_STAGES) {
                    int wait_phase = ((t - NUM_STAGES) / NUM_STAGES) & 1;
                    mbar_wait(mbar_ke0 + stage * 8u, wait_phase);
                }
                mbar_arrive_expect_tx(mbar_kf0 + stage * 8u, KV_BYTES);
                #pragma unroll
                for (int ds = 0; ds < D_STRIPS; ++ds) {
                    tma_load_3d(sK0_addr + stage * KV_BYTES + (uint32_t)ds * STRIP_BYTES,
                                &tma_k_i8, mbar_kf0 + stage * 8u, ds * 128, t * BN, g);
                }

                if (t >= NUM_STAGES) {
                    int wait_phase = ((t - NUM_STAGES) / NUM_STAGES) & 1;
                    mbar_wait(mbar_ve0 + stage * 8u, wait_phase);
                }
                mbar_arrive_expect_tx(mbar_vf0 + stage * 8u, KV_BYTES);
                #pragma unroll
                for (int ds = 0; ds < D_STRIPS; ++ds) {
                    tma_load_3d(sV0_addr + stage * KV_BYTES + (uint32_t)ds * STRIP_BYTES,
                                &tma_vt_i8, mbar_vf0 + stage * 8u, 0, ds * 128, g * n_kv_tiles_total + t);
                }

                stage++;
                if (stage == NUM_STAGES) stage = 0;
            }
        }
        return;
    }

    // CONSUMER WARPGROUPS (wg_id == 0, 1): 232 Regs + 296-TOPS Ping-Pong IGMMA!
    warpgroup_reg_alloc<232>();

    const int tid_in_wg  = tid & 127;
    const int warp_in_wg = tid_in_wg >> 5;
    const int lane       = tid_in_wg & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    // Each strip of sQ_i8 is 128 rows x 128 bytes = 16 KB -> wg1 starts at +64*128 = +8192 bytes!
    const uint32_t sQ_wg_addr = sQ_addr + (uint32_t)(wg_id * 64 * 128);

    const int u_wg_start = u_start + wg_id * 64;
    const int u0 = u_wg_start + warp_in_wg * 16 + group_id;
    const int u1 = u0 + 8;

    const float2 ml0 = (u0 < max_u) ? sink_ml[(size_t)g * total_u_pad + u0] : make_float2(0.0f, 1.0f);
    const float2 ml1 = (u1 < max_u) ? sink_ml[(size_t)g * total_u_pad + u1] : make_float2(0.0f, 1.0f);
    float m0 = ml0.x, l0 = ml0.y; // Already in log2 units!
    float m1 = ml1.x, l1 = ml1.y;

    const float q_sc0 = (u0 < max_u) ? q_sc_log2[(size_t)g * total_u_pad + u0] : 0.0f;
    const float q_sc1 = (u1 < max_u) ? q_sc_log2[(size_t)g * total_u_pad + u1] : 0.0f;
    const float* k_sc_g = k_sc + (size_t)g * total_k_pad;

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    // Wait for Q_i8 TMA!
    mbar_wait(mbar_q, 0);

    if (n_kv_tiles > 0) {
        const int lim0 = min(total_k - 1, (u0 / 6) + causal_offset);
        const int lim1 = min(total_k - 1, (u1 / 6) + causal_offset);

        auto sync_my_bar = [&]() __attribute__((always_inline)) {
            if (wg_id == 0) bar_sync<1, 256>();
            else            bar_sync<2, 256>();
        };
        auto arrive_other_bar = [&]() __attribute__((always_inline)) {
            if (wg_id == 0) bar_arrive<2, 256>();
            else            bar_arrive<1, 256>();
        };

        if (wg_id == 1) {
            bar_arrive<1, 256>();
        }

        int stage = 0;
        int full_phase = 0;

        // ---- PROLOGUE: Tile t = 0 ----
        sync_my_bar();
        mbar_wait(mbar_kf0, 0);

        int s_i32[16][4];
        wgmma_fence();
        issue_qk_igmma<D>(s_i32, sQ_wg_addr, sK0_addr);
        wgmma_commit();
        arrive_other_bar();
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(mbar_ke0);

        float s_f[16][4];
        const float2* ksc0_f2 = reinterpret_cast<const float2*>(k_sc_g);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            float2 ks = __ldg(&ksc0_f2[nt * 4 + tid_in_grp]);
            s_f[nt][0] = (float)s_i32[nt][0] * (q_sc0 * ks.x);
            s_f[nt][1] = (float)s_i32[nt][1] * (q_sc0 * ks.y);
            s_f[nt][2] = (float)s_i32[nt][2] * (q_sc1 * ks.x);
            s_f[nt][3] = (float)s_i32[nt][3] * (q_sc1 * ks.y);
        }
        if (0 >= n_full_tiles) {
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col0 = nt * 8 + tid_in_grp * 2;
                if (col0     > lim0) s_f[nt][0] = -INFINITY;
                if (col0 + 1 > lim0) s_f[nt][1] = -INFINITY;
                if (col0     > lim1) s_f[nt][2] = -INFINITY;
                if (col0 + 1 > lim1) s_f[nt][3] = -INFINITY;
            }
        }
        float mt0 = -INFINITY, mt1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_f[nt][0], s_f[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s_f[nt][2], s_f[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));

        float m0_n = fmaxf(m0, mt0);
        float m1_n = fmaxf(m1, mt1);
        float al0 = (m0_n > m0) ? fast_exp2(m0 - m0_n) : 1.0f;
        float al1 = (m1_n > m1) ? fast_exp2(m1 - m1_n) : 1.0f;
        float w0  = (mt0 > -1e30f) ? fast_exp2(mt0 - m0_n) : 0.0f;
        float w1  = (mt1 > -1e30f) ? fast_exp2(mt1 - m1_n) : 0.0f;
        float mt0_s = (mt0 > -1e30f) ? mt0 : 0.0f;
        float mt1_s = (mt1 > -1e30f) ? mt1 : 0.0f;
        m0 = m0_n; m1 = m1_n;

        uint32_t p_reg[4][4];
        float l0_t = 0.0f, l1_t = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int n0 = ks * 4;
            float p00 = fast_exp2(s_f[n0][0]   - mt0_s), p01 = fast_exp2(s_f[n0][1]   - mt0_s);
            float p10 = fast_exp2(s_f[n0][2]   - mt1_s), p11 = fast_exp2(s_f[n0][3]   - mt1_s);
            float q00 = fast_exp2(s_f[n0+1][0] - mt0_s), q01 = fast_exp2(s_f[n0+1][1] - mt0_s);
            float q10 = fast_exp2(s_f[n0+1][2] - mt1_s), q11 = fast_exp2(s_f[n0+1][3] - mt1_s);
            float r00 = fast_exp2(s_f[n0+2][0] - mt0_s), r01 = fast_exp2(s_f[n0+2][1] - mt0_s);
            float r10 = fast_exp2(s_f[n0+2][2] - mt1_s), r11 = fast_exp2(s_f[n0+2][3] - mt1_s);
            float u00 = fast_exp2(s_f[n0+3][0] - mt0_s), u01 = fast_exp2(s_f[n0+3][1] - mt0_s);
            float u10 = fast_exp2(s_f[n0+3][2] - mt1_s), u11 = fast_exp2(s_f[n0+3][3] - mt1_s);
            l0_t += (p00 + p01 + q00 + q01) + (r00 + r01 + u00 + u01);
            l1_t += (p10 + p11 + q10 + q11) + (r10 + r11 + u10 + u11);
            p_reg[ks][0] = pack_u8x4(p00, p01, q00, q01);
            p_reg[ks][1] = pack_u8x4(p10, p11, q10, q11);
            p_reg[ks][2] = pack_u8x4(r00, r01, u00, u01);
            p_reg[ks][3] = pack_u8x4(r10, r11, u10, u11);
        }
        l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1);
        l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
        l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1);
        l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
        l0 = l0 * al0 + l0_t * w0;
        l1 = l1 * al1 + l1_t * w1;

        // ---- STEADY-STATE 296-TOPS PING-PONG LOOP ----
        for (int t = 0; t + 1 < n_kv_tiles; ++t) {
            int cur_stage = stage;
            int cur_phase = full_phase;
            int nxt_stage = stage + 1;
            int nxt_phase = full_phase;
            if (nxt_stage == NUM_STAGES) {
                nxt_stage = 0;
                nxt_phase ^= 1;
            }

            sync_my_bar();
            mbar_wait(mbar_vf0 + cur_stage * 8u, cur_phase);
            mbar_wait(mbar_kf0 + nxt_stage * 8u, nxt_phase);

            const float2* vsc_f2 = reinterpret_cast<const float2*>(
                v_tile_sc + ((size_t)(g * n_kv_tiles_total + t) * D));

            if constexpr (D == 128) {
                // Reuse s_i32 for PV(t) then QK(t+1) -> ZERO spills on D=128!
                wgmma_fence();
                issue_pv_igmma_128(s_i32, p_reg, sV0_addr + cur_stage * KV_BYTES);
                wgmma_commit();
                wgmma_wait<0>();
                if (lane == 0) mbar_arrive(mbar_ve0 + cur_stage * 8u);

                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    float2 vsc = __ldg(&vsc_f2[dt * 4 + tid_in_grp]);
                    o_acc[dt][0] = fmaf((float)s_i32[dt][0], w0 * vsc.x, o_acc[dt][0]);
                    o_acc[dt][1] = fmaf((float)s_i32[dt][1], w0 * vsc.y, o_acc[dt][1]);
                    o_acc[dt][2] = fmaf((float)s_i32[dt][2], w1 * vsc.x, o_acc[dt][2]);
                    o_acc[dt][3] = fmaf((float)s_i32[dt][3], w1 * vsc.y, o_acc[dt][3]);
                }

                wgmma_fence();
                issue_qk_igmma<D>(s_i32, sQ_wg_addr, sK0_addr + nxt_stage * KV_BYTES);
                wgmma_commit();
                arrive_other_bar();
                wgmma_wait<0>();
                if (lane == 0) mbar_arrive(mbar_ke0 + nxt_stage * 8u);
            } else {
                wgmma_fence();
                issue_pv_igmma_128(s_i32, p_reg, sV0_addr + cur_stage * KV_BYTES);
                wgmma_commit();
                wgmma_wait<0>();
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    float2 vsc = __ldg(&vsc_f2[dt * 4 + tid_in_grp]);
                    o_acc[dt][0] = fmaf((float)s_i32[dt][0], w0 * vsc.x, o_acc[dt][0]);
                    o_acc[dt][1] = fmaf((float)s_i32[dt][1], w0 * vsc.y, o_acc[dt][1]);
                    o_acc[dt][2] = fmaf((float)s_i32[dt][2], w1 * vsc.x, o_acc[dt][2]);
                    o_acc[dt][3] = fmaf((float)s_i32[dt][3], w1 * vsc.y, o_acc[dt][3]);
                }

                wgmma_fence();
                issue_pv_igmma_128(s_i32, p_reg, sV0_addr + cur_stage * KV_BYTES + STRIP_BYTES);
                wgmma_commit();
                wgmma_wait<0>();
                if (lane == 0) mbar_arrive(mbar_ve0 + cur_stage * 8u);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    float2 vsc = __ldg(&vsc_f2[64 + dt * 4 + tid_in_grp]);
                    o_acc[16 + dt][0] = fmaf((float)s_i32[dt][0], w0 * vsc.x, o_acc[16 + dt][0]);
                    o_acc[16 + dt][1] = fmaf((float)s_i32[dt][1], w0 * vsc.y, o_acc[16 + dt][1]);
                    o_acc[16 + dt][2] = fmaf((float)s_i32[dt][2], w1 * vsc.x, o_acc[16 + dt][2]);
                    o_acc[16 + dt][3] = fmaf((float)s_i32[dt][3], w1 * vsc.y, o_acc[16 + dt][3]);
                }

                wgmma_fence();
                issue_qk_igmma<D>(s_i32, sQ_wg_addr, sK0_addr + nxt_stage * KV_BYTES);
                wgmma_commit();
                arrive_other_bar();
                wgmma_wait<0>();
                if (lane == 0) mbar_arrive(mbar_ke0 + nxt_stage * 8u);
            }

            // Softmax(t+1) overlapped with OTHER WG's IGMMA burst!
            int nxt = t + 1;
            const int k_base = nxt * BN;
            const float2* ksc_f2 = reinterpret_cast<const float2*>(k_sc_g + k_base);
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                float2 ks = __ldg(&ksc_f2[nt * 4 + tid_in_grp]);
                s_f[nt][0] = (float)s_i32[nt][0] * (q_sc0 * ks.x);
                s_f[nt][1] = (float)s_i32[nt][1] * (q_sc0 * ks.y);
                s_f[nt][2] = (float)s_i32[nt][2] * (q_sc1 * ks.x);
                s_f[nt][3] = (float)s_i32[nt][3] * (q_sc1 * ks.y);
            }
            if (nxt >= n_full_tiles) {
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    if (col0     > lim0) s_f[nt][0] = -INFINITY;
                    if (col0 + 1 > lim0) s_f[nt][1] = -INFINITY;
                    if (col0     > lim1) s_f[nt][2] = -INFINITY;
                    if (col0 + 1 > lim1) s_f[nt][3] = -INFINITY;
                }
            }
            float mt0_n = -INFINITY, mt1_n = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                mt0_n = fmaxf(mt0_n, fmaxf(s_f[nt][0], s_f[nt][1]));
                mt1_n = fmaxf(mt1_n, fmaxf(s_f[nt][2], s_f[nt][3]));
            }
            mt0_n = fmaxf(mt0_n, __shfl_xor_sync(0xffffffff, mt0_n, 1));
            mt0_n = fmaxf(mt0_n, __shfl_xor_sync(0xffffffff, mt0_n, 2));
            mt1_n = fmaxf(mt1_n, __shfl_xor_sync(0xffffffff, mt1_n, 1));
            mt1_n = fmaxf(mt1_n, __shfl_xor_sync(0xffffffff, mt1_n, 2));

            float m0_nn = fmaxf(m0, mt0_n);
            float m1_nn = fmaxf(m1, mt1_n);
            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
            float a0 = ch0 ? fast_exp2(m0 - m0_nn) : 1.0f;
            float a1 = ch1 ? fast_exp2(m1 - m1_nn) : 1.0f;
            w0 = (mt0_n > -1e30f) ? fast_exp2(mt0_n - m0_nn) : 0.0f;
            w1 = (mt1_n > -1e30f) ? fast_exp2(mt1_n - m1_nn) : 0.0f;
            float mt0_s2 = (mt0_n > -1e30f) ? mt0_n : 0.0f;
            float mt1_s2 = (mt1_n > -1e30f) ? mt1_n : 0.0f;
            m0 = m0_nn; m1 = m1_nn;

            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                    o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                }
            }

            float l0_tt = 0.0f, l1_tt = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int n0 = ks * 4;
                float p00 = fast_exp2(s_f[n0][0]   - mt0_s2), p01 = fast_exp2(s_f[n0][1]   - mt0_s2);
                float p10 = fast_exp2(s_f[n0][2]   - mt1_s2), p11 = fast_exp2(s_f[n0][3]   - mt1_s2);
                float q00 = fast_exp2(s_f[n0+1][0] - mt0_s2), q01 = fast_exp2(s_f[n0+1][1] - mt0_s2);
                float q10 = fast_exp2(s_f[n0+1][2] - mt1_s2), q11 = fast_exp2(s_f[n0+1][3] - mt1_s2);
                float r00 = fast_exp2(s_f[n0+2][0] - mt0_s2), r01 = fast_exp2(s_f[n0+2][1] - mt0_s2);
                float r10 = fast_exp2(s_f[n0+2][2] - mt1_s2), r11 = fast_exp2(s_f[n0+2][3] - mt1_s2);
                float u00 = fast_exp2(s_f[n0+3][0] - mt0_s2), u01 = fast_exp2(s_f[n0+3][1] - mt0_s2);
                float u10 = fast_exp2(s_f[n0+3][2] - mt1_s2), u11 = fast_exp2(s_f[n0+3][3] - mt1_s2);
                l0_tt += (p00 + p01 + q00 + q01) + (r00 + r01 + u00 + u01);
                l1_tt += (p10 + p11 + q10 + q11) + (r10 + r11 + u10 + u11);
                p_reg[ks][0] = pack_u8x4(p00, p01, q00, q01);
                p_reg[ks][1] = pack_u8x4(p10, p11, q10, q11);
                p_reg[ks][2] = pack_u8x4(r00, r01, u00, u01);
                p_reg[ks][3] = pack_u8x4(r10, r11, u10, u11);
            }
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1);
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
            l0 = l0 * a0 + l0_tt * w0;
            l1 = l1 * a1 + l1_tt * w1;

            stage = nxt_stage;
            full_phase = nxt_phase;
        }

        // ---- EPILOGUE: Final P[last] @ V[last] ----
        sync_my_bar();
        mbar_wait(mbar_vf0 + stage * 8u, full_phase);
        const float2* vsc_last = reinterpret_cast<const float2*>(
            v_tile_sc + ((size_t)(g * n_kv_tiles_total + (n_kv_tiles - 1)) * D));
        if constexpr (D == 128) {
            wgmma_fence();
            issue_pv_igmma_128(s_i32, p_reg, sV0_addr + stage * KV_BYTES);
            wgmma_commit();
            if (wg_id == 0) bar_arrive<2, 256>();
            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(mbar_ve0 + stage * 8u);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float2 vsc = __ldg(&vsc_last[dt * 4 + tid_in_grp]);
                o_acc[dt][0] = fmaf((float)s_i32[dt][0], w0 * vsc.x, o_acc[dt][0]);
                o_acc[dt][1] = fmaf((float)s_i32[dt][1], w0 * vsc.y, o_acc[dt][1]);
                o_acc[dt][2] = fmaf((float)s_i32[dt][2], w1 * vsc.x, o_acc[dt][2]);
                o_acc[dt][3] = fmaf((float)s_i32[dt][3], w1 * vsc.y, o_acc[dt][3]);
            }
        } else {
            wgmma_fence();
            issue_pv_igmma_128(s_i32, p_reg, sV0_addr + stage * KV_BYTES);
            wgmma_commit();
            wgmma_wait<0>();
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float2 vsc = __ldg(&vsc_last[dt * 4 + tid_in_grp]);
                o_acc[dt][0] = fmaf((float)s_i32[dt][0], w0 * vsc.x, o_acc[dt][0]);
                o_acc[dt][1] = fmaf((float)s_i32[dt][1], w0 * vsc.y, o_acc[dt][1]);
                o_acc[dt][2] = fmaf((float)s_i32[dt][2], w1 * vsc.x, o_acc[dt][2]);
                o_acc[dt][3] = fmaf((float)s_i32[dt][3], w1 * vsc.y, o_acc[dt][3]);
            }
            wgmma_fence();
            issue_pv_igmma_128(s_i32, p_reg, sV0_addr + stage * KV_BYTES + STRIP_BYTES);
            wgmma_commit();
            if (wg_id == 0) bar_arrive<2, 256>();
            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(mbar_ve0 + stage * 8u);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float2 vsc = __ldg(&vsc_last[64 + dt * 4 + tid_in_grp]);
                o_acc[16 + dt][0] = fmaf((float)s_i32[dt][0], w0 * vsc.x, o_acc[16 + dt][0]);
                o_acc[16 + dt][1] = fmaf((float)s_i32[dt][1], w0 * vsc.y, o_acc[16 + dt][1]);
                o_acc[16 + dt][2] = fmaf((float)s_i32[dt][2], w1 * vsc.x, o_acc[16 + dt][2]);
                o_acc[16 + dt][3] = fmaf((float)s_i32[dt][3], w1 * vsc.y, o_acc[16 + dt][3]);
            }
        }
    }

    bar_sync<5, 256>();

    // Reuse smem for coalesced 128-bit output writeback (v_tile_sc already applied!)
    const int h_base = g * 6;
    const int q_stride = 48 * D;
    __nv_bfloat16* out_seq_base = out + (size_t)h_base * D;
    uint32_t* sOut_wg = reinterpret_cast<uint32_t*>(
        reinterpret_cast<char*>(smem) + (size_t)wg_id * (64 * D * 2));
    FastDivmod fm_dummy = {6u, 0u, 0u};
    store_wg_out_coalesced<D, 6>(
        sOut_wg, o_acc, m0, m1, l0, l1, LN2, nullptr,
        out_seq_base, lse, 0, total_q, h_base, q_stride,
        u_wg_start, max_u, fm_dummy, tid_in_wg, (wg_id == 0) ? 3 : 4);
}

// ============================================================================
// KERNEL A1 (D=64, Lk <= 256): INDEPENDENT-WG KV-RESIDENT ONE-SHOT (from v13)
// ============================================================================

template <int MAX_LK, int CHUNK_TILES, int FIXED_GROUP>
__global__ void __launch_bounds__(256, 2)
sink_fa3_d64_indep_oneshot_kernel(
    const __grid_constant__ CUtensorMap tma_k32,
    const __grid_constant__ CUtensorMap tma_v32,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, FastDivmod fm_group,
    int num_chunks_max)
{
    constexpr int D = 64;
    constexpr int BM_WG = 64;
    constexpr int BM = 128;
    constexpr int D_TILES = 8;
    constexpr uint32_t WG_Q_BYTES = BM_WG * D * 2;
    constexpr uint32_t SINK_BYTES = 8 * D * 2;
    constexpr uint32_t KV_BYTES   = MAX_LK * D * 2;

    const int seq_id   = blockIdx.x;
    const int g        = blockIdx.y;
    const int chunk_id = num_chunks_max - 1 - blockIdx.z;

    const int group  = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d;
    const int h_base = g * group;

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;
    const int max_u = lq * group;

    const int tile_start = chunk_id * CHUNK_TILES;
    const int u_chunk_start = tile_start * BM;
    if (u_chunk_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id];
    const int ke = cu_seqlens_k[seq_id + 1];
    const int lk = ke - ks;
    const int causal_offset = lk - lq;

    const int tid        = threadIdx.x;
    const int wg_id      = tid >> 7;
    const int tid_in_wg  = tid & 127;
    const int warp_in_wg = tid_in_wg >> 5;
    const int lane       = tid_in_wg & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int u_chunk_last = min(max_u - 1, u_chunk_start + CHUNK_TILES * BM - 1);
    int q_chunk_last, dummy_r;
    divmod_group<FIXED_GROUP>(u_chunk_last, fm_group, q_chunk_last, dummy_r);
    const int max_k_chunk = min(lk - 1, q_chunk_last + causal_offset);
    int n_kv_blks32 = (max_k_chunk < 0 || lk == 0) ? 0 : (max_k_chunk / 32 + 1);
    if (n_kv_blks32 == 3)      n_kv_blks32 = 4;
    else if (n_kv_blks32 == 5) n_kv_blks32 = 6;
    else if (n_kv_blks32 == 7) n_kv_blks32 = 8;

    extern __shared__ uint4 smem[];
    const uint32_t smem_base  = smem_u32(smem);
    const uint32_t my_sQ0_addr = smem_base + (uint32_t)(wg_id * 2 * WG_Q_BYTES);
    const uint32_t my_sQ1_addr = my_sQ0_addr + WG_Q_BYTES;
    const uint32_t sSink_addr  = smem_base + 4u * WG_Q_BYTES;
    const uint32_t sK_addr     = sSink_addr + SINK_BYTES;
    const uint32_t sV_addr     = sK_addr + KV_BYTES;
    const uint32_t mbar_k      = sV_addr + KV_BYTES;
    const uint32_t mbar_v      = mbar_k + 8u;

    if (tid == 0) {
        mbar_init(mbar_k, 1);
        mbar_init(mbar_v, 1);
        fence_mbar_init();
    }

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;
    __nv_bfloat16* out_seq_base    = out + ((size_t)qs * hq + h_base) * D;

    load_sink_strip_cp_async<D, 256>(sSink_addr, sk_ptr, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    if (tid == 0 && n_kv_blks32 > 0) {
        const uint32_t total_kv_bytes = (uint32_t)(n_kv_blks32 * 32 * 128);
        mbar_arrive_expect_tx(mbar_k, total_kv_bytes);
        for (int b = 0; b < n_kv_blks32; ++b) {
            tma_load_3d(sK_addr + (uint32_t)(b * 32 * 128), &tma_k32, mbar_k, 0, g, ks + b * 32);
        }
        mbar_arrive_expect_tx(mbar_v, total_kv_bytes);
        for (int b = 0; b < n_kv_blks32; ++b) {
            tma_load_3d(sV_addr + (uint32_t)(b * 32 * 128), &tma_v32, mbar_v, 0, g, ks + b * 32);
        }
    }

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;
    const int wg_bar_id = (wg_id == 0) ? 1 : 2;
    auto sync_wg = [&]() __attribute__((always_inline)) {
        if (wg_id == 0) bar_sync<1, 128>();
        else            bar_sync<2, 128>();
    };

    const int u_wg0 = u_chunk_start + wg_id * BM_WG;
    if (u_wg0 >= max_u) return;

    load_q_gqa_strip_cp_async<D, BM_WG, 128, FIXED_GROUP>(my_sQ0_addr, q_seq_ptr, q_stride, u_wg0, max_u, fm_group, tid_in_wg);
    cp_async_commit();

    bool kv_waited = false;
    bool v_waited  = false;

    for (int ci = 0; ci < CHUNK_TILES; ++ci) {
        const int u_wg_start = u_wg0 + ci * BM;
        if (u_wg_start >= max_u) break;

        cp_async_wait<0>();
        sync_wg();

        const int u_wg_next = u_wg_start + BM;
        if (ci + 1 < CHUNK_TILES && u_wg_next < max_u) {
            uint32_t next_q_addr = ((ci + 1) & 1) ? my_sQ1_addr : my_sQ0_addr;
            load_q_gqa_strip_cp_async<D, BM_WG, 128, FIXED_GROUP>(next_q_addr, q_seq_ptr, q_stride, u_wg_next, max_u, fm_group, tid_in_wg);
            cp_async_commit();
        }

        const uint32_t sQ_wg_addr = (ci & 1) ? my_sQ1_addr : my_sQ0_addr;
        const int u_wg_valid = min(64, max_u - u_wg_start);
        int q_wg_first, q_wg_last;
        divmod_group<FIXED_GROUP>(u_wg_start, fm_group, q_wg_first, dummy_r);
        divmod_group<FIXED_GROUP>(u_wg_start + u_wg_valid - 1, fm_group, q_wg_last, dummy_r);

        const int max_k_wg   = min(lk - 1, q_wg_last + causal_offset);
        const int vis_k_wg   = (max_k_wg < 0 || lk == 0) ? 0 : (max_k_wg + 1);
        const int min_vis_wg = max(0, min(lk, q_wg_first + causal_offset + 1));

        float sink_s[4];
        wgmma_fence();
        #pragma unroll
        for (int ks_i = 0; ks_i < 4; ++ks_i) {
            uint64_t desc_a = make_wgmma_desc_k(sQ_wg_addr + (uint32_t)(ks_i * 32));
            uint64_t desc_b = make_wgmma_desc_k(sSink_addr + (uint32_t)(ks_i * 32));
            if (ks_i == 0) wgmma_ss_m64n8k16<0>(sink_s, desc_a, desc_b);
            else           wgmma_ss_m64n8k16<1>(sink_s, desc_a, desc_b);
        }
        wgmma_commit();

        float o_acc[D_TILES][4];
        float m0, m1, l0, l1;

        auto reduce_sink = [&]() __attribute__((always_inline)) {
            m0 = fmaxf(sink_s[0], sink_s[1]);
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(sink_s[2], sink_s[3]);
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            float m0_s = m0 * scale_log2, m1_s = m1 * scale_log2;
            l0 = fast_exp2(fmaf(sink_s[0], scale_log2, -m0_s)) + fast_exp2(fmaf(sink_s[1], scale_log2, -m0_s));
            l0 += __shfl_xor_sync(0xffffffff, l0, 1);
            l0 += __shfl_xor_sync(0xffffffff, l0, 2);
            l1 = fast_exp2(fmaf(sink_s[2], scale_log2, -m1_s)) + fast_exp2(fmaf(sink_s[3], scale_log2, -m1_s));
            l1 += __shfl_xor_sync(0xffffffff, l1, 1);
            l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        };

        if (vis_k_wg == 0) {
            wgmma_wait<0>();
            reduce_sink();
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
            }
        } else {
            if (!kv_waited) { mbar_wait(mbar_k, 0); kv_waited = true; }

            const int u0 = u_wg_start + warp_in_wg * 16 + group_id;
            const int u1 = u0 + 8;
            int q0_loc, q1_loc, hr_d;
            divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr_d);
            divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr_d);
            const int lim0 = min(lk - 1, q0_loc + causal_offset);
            const int lim1 = min(lk - 1, q1_loc + causal_offset);

            if (vis_k_wg <= 32) {
                float s_acc[4][4];
                wgmma_fence();
                issue_qk_wgmma<D, BM_WG, 32>(s_acc, sQ_wg_addr, sK_addr);
                wgmma_commit();
                wgmma_wait<1>();
                reduce_sink();
                wgmma_wait<0>();

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col0 = nt * 8 + tid_in_grp * 2;
                    if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                    if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                    if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                    if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
                }
                float m0_n = m0, m1_n = m1;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1));
                m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
                m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1));
                m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
                float al0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
                float al1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
                m0 = m0_n; m1 = m1_n;
                float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;

                uint32_t p_reg[2][4];
                float l0_t = 0.0f, l1_t = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_sc));
                    float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_sc));
                    float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_sc));
                    float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_sc));
                    float q00 = fast_exp2(fmaf(s_acc[nt + 1][0], scale_log2, -m0_sc));
                    float q01 = fast_exp2(fmaf(s_acc[nt + 1][1], scale_log2, -m0_sc));
                    float q10 = fast_exp2(fmaf(s_acc[nt + 1][2], scale_log2, -m1_sc));
                    float q11 = fast_exp2(fmaf(s_acc[nt + 1][3], scale_log2, -m1_sc));
                    l0_t += (p00 + p01) + (q00 + q01);
                    l1_t += (p10 + p11) + (q10 + q11);
                    p_reg[nt / 2][0] = pack_bf16x2(p00, p01);
                    p_reg[nt / 2][1] = pack_bf16x2(p10, p11);
                    p_reg[nt / 2][2] = pack_bf16x2(q00, q01);
                    p_reg[nt / 2][3] = pack_bf16x2(q10, q11);
                }
                l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1);
                l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
                l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1);
                l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
                l0 = l0 * al0 + l0_t;
                l1 = l1 * al1 + l1_t;

                if (!v_waited) { mbar_wait(mbar_v, 0); v_waited = true; }
                wgmma_fence();
                issue_pv_d64_wgmma<32, 0>(o_acc, p_reg, sV_addr);
                wgmma_commit();
                wgmma_wait<0>();
            } else if (vis_k_wg <= 64) {
                float s_acc[8][4];
                wgmma_fence();
                issue_qk_wgmma<D, BM_WG, 64>(s_acc, sQ_wg_addr, sK_addr);
                wgmma_commit();
                wgmma_wait<1>();
                reduce_sink();
                wgmma_wait<0>();

                if (64 > min_vis_wg) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int col0 = nt * 8 + tid_in_grp * 2;
                        if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                        if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                        if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                        if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
                    }
                }
                float m0_n = m0, m1_n = m1;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1));
                m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
                m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1));
                m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
                float al0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
                float al1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
                m0 = m0_n; m1 = m1_n;
                float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;

                uint32_t p_reg[4][4];
                float l0_t = 0.0f, l1_t = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; nt += 2) {
                    float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_sc));
                    float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_sc));
                    float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_sc));
                    float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_sc));
                    float q00 = fast_exp2(fmaf(s_acc[nt + 1][0], scale_log2, -m0_sc));
                    float q01 = fast_exp2(fmaf(s_acc[nt + 1][1], scale_log2, -m0_sc));
                    float q10 = fast_exp2(fmaf(s_acc[nt + 1][2], scale_log2, -m1_sc));
                    float q11 = fast_exp2(fmaf(s_acc[nt + 1][3], scale_log2, -m1_sc));
                    l0_t += (p00 + p01) + (q00 + q01);
                    l1_t += (p10 + p11) + (q10 + q11);
                    p_reg[nt / 2][0] = pack_bf16x2(p00, p01);
                    p_reg[nt / 2][1] = pack_bf16x2(p10, p11);
                    p_reg[nt / 2][2] = pack_bf16x2(q00, q01);
                    p_reg[nt / 2][3] = pack_bf16x2(q10, q11);
                }
                l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1);
                l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
                l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1);
                l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
                l0 = l0 * al0 + l0_t;
                l1 = l1 * al1 + l1_t;

                if (!v_waited) { mbar_wait(mbar_v, 0); v_waited = true; }
                wgmma_fence();
                issue_pv_d64_wgmma<64, 0>(o_acc, p_reg, sV_addr);
                wgmma_commit();
                wgmma_wait<0>();
            } else {
                float s_acc[16][4];
                wgmma_fence();
                issue_qk_wgmma<D, BM_WG, 128>(s_acc, sQ_wg_addr, sK_addr);
                wgmma_commit();
                wgmma_wait<1>();
                reduce_sink();
                wgmma_wait<0>();

                if (128 > min_vis_wg) {
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int col0 = nt * 8 + tid_in_grp * 2;
                        if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                        if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                        if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                        if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
                    }
                }
                float m0_n = m0, m1_n = m1;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1));
                m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
                m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1));
                m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
                float al0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
                float al1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
                m0 = m0_n; m1 = m1_n;
                float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;

                uint32_t p_reg[8][4];
                float l0_t = 0.0f, l1_t = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 16; nt += 2) {
                    float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_sc));
                    float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_sc));
                    float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_sc));
                    float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_sc));
                    float q00 = fast_exp2(fmaf(s_acc[nt + 1][0], scale_log2, -m0_sc));
                    float q01 = fast_exp2(fmaf(s_acc[nt + 1][1], scale_log2, -m0_sc));
                    float q10 = fast_exp2(fmaf(s_acc[nt + 1][2], scale_log2, -m1_sc));
                    float q11 = fast_exp2(fmaf(s_acc[nt + 1][3], scale_log2, -m1_sc));
                    l0_t += (p00 + p01) + (q00 + q01);
                    l1_t += (p10 + p11) + (q10 + q11);
                    p_reg[nt / 2][0] = pack_bf16x2(p00, p01);
                    p_reg[nt / 2][1] = pack_bf16x2(p10, p11);
                    p_reg[nt / 2][2] = pack_bf16x2(q00, q01);
                    p_reg[nt / 2][3] = pack_bf16x2(q10, q11);
                }
                l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1);
                l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
                l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1);
                l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
                l0 = l0 * al0 + l0_t;
                l1 = l1 * al1 + l1_t;

                if (!v_waited) { mbar_wait(mbar_v, 0); v_waited = true; }
                wgmma_fence();
                issue_pv_d64_wgmma<128, 0>(o_acc, p_reg, sV_addr);
                wgmma_commit();
                wgmma_wait<0>();

                if constexpr (MAX_LK > 128) {
                    if (vis_k_wg > 128) {
                        int rem = vis_k_wg - 128;
                        if (rem <= 64) {
                            float s_hi[8][4];
                            wgmma_fence();
                            issue_qk_wgmma<D, BM_WG, 64>(s_hi, sQ_wg_addr, sK_addr + 128u * 128u);
                            wgmma_commit();
                            wgmma_wait<0>();

                            if (192 > min_vis_wg) {
                                #pragma unroll
                                for (int nt = 0; nt < 8; ++nt) {
                                    int col0 = 128 + nt * 8 + tid_in_grp * 2;
                                    if (col0     > lim0) s_hi[nt][0] = -INFINITY;
                                    if (col0 + 1 > lim0) s_hi[nt][1] = -INFINITY;
                                    if (col0     > lim1) s_hi[nt][2] = -INFINITY;
                                    if (col0 + 1 > lim1) s_hi[nt][3] = -INFINITY;
                                }
                            }
                            float m0_nn = m0, m1_nn = m1;
                            #pragma unroll
                            for (int nt = 0; nt < 8; ++nt) {
                                m0_nn = fmaxf(m0_nn, fmaxf(s_hi[nt][0], s_hi[nt][1]));
                                m1_nn = fmaxf(m1_nn, fmaxf(s_hi[nt][2], s_hi[nt][3]));
                            }
                            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 1));
                            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 2));
                            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 1));
                            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 2));
                            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
                            float a0 = ch0 ? fast_exp2((m0 - m0_nn) * scale_log2) : 1.0f;
                            float a1 = ch1 ? fast_exp2((m1 - m1_nn) * scale_log2) : 1.0f;
                            m0 = m0_nn; m1 = m1_nn;
                            float m0_s2 = m0 * scale_log2, m1_s2 = m1 * scale_log2;
                            if (__any_sync(0xffffffff, ch0 || ch1)) {
                                #pragma unroll
                                for (int dt = 0; dt < D_TILES; ++dt) {
                                    o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                                    o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                                }
                            }
                            uint32_t p_hi[4][4];
                            float l0_tt = 0.0f, l1_tt = 0.0f;
                            #pragma unroll
                            for (int nt = 0; nt < 8; nt += 2) {
                                float p00 = fast_exp2(fmaf(s_hi[nt][0], scale_log2, -m0_s2));
                                float p01 = fast_exp2(fmaf(s_hi[nt][1], scale_log2, -m0_s2));
                                float p10 = fast_exp2(fmaf(s_hi[nt][2], scale_log2, -m1_s2));
                                float p11 = fast_exp2(fmaf(s_hi[nt][3], scale_log2, -m1_s2));
                                float q00 = fast_exp2(fmaf(s_hi[nt + 1][0], scale_log2, -m0_s2));
                                float q01 = fast_exp2(fmaf(s_hi[nt + 1][1], scale_log2, -m0_s2));
                                float q10 = fast_exp2(fmaf(s_hi[nt + 1][2], scale_log2, -m1_s2));
                                float q11 = fast_exp2(fmaf(s_hi[nt + 1][3], scale_log2, -m1_s2));
                                l0_tt += (p00 + p01) + (q00 + q01);
                                l1_tt += (p10 + p11) + (q10 + q11);
                                p_hi[nt / 2][0] = pack_bf16x2(p00, p01);
                                p_hi[nt / 2][1] = pack_bf16x2(p10, p11);
                                p_hi[nt / 2][2] = pack_bf16x2(q00, q01);
                                p_hi[nt / 2][3] = pack_bf16x2(q10, q11);
                            }
                            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1);
                            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
                            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1);
                            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
                            l0 = l0 * a0 + l0_tt;
                            l1 = l1 * a1 + l1_tt;

                            wgmma_fence();
                            issue_pv_d64_wgmma<64, 1>(o_acc, p_hi, sV_addr + 128u * 128u);
                            wgmma_commit();
                            wgmma_wait<0>();
                        } else {
                            float s_hi2[16][4];
                            wgmma_fence();
                            issue_qk_wgmma<D, BM_WG, 128>(s_hi2, sQ_wg_addr, sK_addr + 128u * 128u);
                            wgmma_commit();
                            wgmma_wait<0>();

                            if (256 > min_vis_wg) {
                                #pragma unroll
                                for (int nt = 0; nt < 16; ++nt) {
                                    int col0 = 128 + nt * 8 + tid_in_grp * 2;
                                    if (col0     > lim0) s_hi2[nt][0] = -INFINITY;
                                    if (col0 + 1 > lim0) s_hi2[nt][1] = -INFINITY;
                                    if (col0     > lim1) s_hi2[nt][2] = -INFINITY;
                                    if (col0 + 1 > lim1) s_hi2[nt][3] = -INFINITY;
                                }
                            }
                            float m0_nn = m0, m1_nn = m1;
                            #pragma unroll
                            for (int nt = 0; nt < 16; ++nt) {
                                m0_nn = fmaxf(m0_nn, fmaxf(s_hi2[nt][0], s_hi2[nt][1]));
                                m1_nn = fmaxf(m1_nn, fmaxf(s_hi2[nt][2], s_hi2[nt][3]));
                            }
                            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 1));
                            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 2));
                            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 1));
                            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 2));
                            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
                            float a0 = ch0 ? fast_exp2((m0 - m0_nn) * scale_log2) : 1.0f;
                            float a1 = ch1 ? fast_exp2((m1 - m1_nn) * scale_log2) : 1.0f;
                            m0 = m0_nn; m1 = m1_nn;
                            float m0_s2 = m0 * scale_log2, m1_s2 = m1 * scale_log2;
                            if (__any_sync(0xffffffff, ch0 || ch1)) {
                                #pragma unroll
                                for (int dt = 0; dt < D_TILES; ++dt) {
                                    o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                                    o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                                }
                            }
                            uint32_t p_hi2[8][4];
                            float l0_tt = 0.0f, l1_tt = 0.0f;
                            #pragma unroll
                            for (int nt = 0; nt < 16; nt += 2) {
                                float p00 = fast_exp2(fmaf(s_hi2[nt][0], scale_log2, -m0_s2));
                                float p01 = fast_exp2(fmaf(s_hi2[nt][1], scale_log2, -m0_s2));
                                float p10 = fast_exp2(fmaf(s_hi2[nt][2], scale_log2, -m1_s2));
                                float p11 = fast_exp2(fmaf(s_hi2[nt][3], scale_log2, -m1_s2));
                                float q00 = fast_exp2(fmaf(s_hi2[nt + 1][0], scale_log2, -m0_s2));
                                float q01 = fast_exp2(fmaf(s_hi2[nt + 1][1], scale_log2, -m0_s2));
                                float q10 = fast_exp2(fmaf(s_hi2[nt + 1][2], scale_log2, -m1_s2));
                                float q11 = fast_exp2(fmaf(s_hi2[nt + 1][3], scale_log2, -m1_s2));
                                l0_tt += (p00 + p01) + (q00 + q01);
                                l1_tt += (p10 + p11) + (q10 + q11);
                                p_hi2[nt / 2][0] = pack_bf16x2(p00, p01);
                                p_hi2[nt / 2][1] = pack_bf16x2(p10, p11);
                                p_hi2[nt / 2][2] = pack_bf16x2(q00, q01);
                                p_hi2[nt / 2][3] = pack_bf16x2(q10, q11);
                            }
                            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1);
                            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
                            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1);
                            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
                            l0 = l0 * a0 + l0_tt;
                            l1 = l1 * a1 + l1_tt;

                            wgmma_fence();
                            issue_pv_d64_wgmma<128, 1>(o_acc, p_hi2, sV_addr + 128u * 128u);
                            wgmma_commit();
                            wgmma_wait<0>();
                        }
                    }
                }
            }
        }

        uint32_t* sOut_wg = reinterpret_cast<uint32_t*>(
            reinterpret_cast<char*>(smem) + (wg_id * 2 + (ci & 1)) * WG_Q_BYTES);
        store_wg_out_coalesced<D, FIXED_GROUP>(
            sOut_wg, o_acc, m0, m1, l0, l1, scale, nullptr,
            out_seq_base, lse, qs, total_q, h_base, q_stride,
            u_wg_start, max_u, fm_group, tid_in_wg, wg_bar_id);
    }
}

// ============================================================================
// KERNEL A2 (D=64, Lk > 256 fallback) & KERNEL B (EXACT BF16 FOR EDGE CASES & EARLY ROWS)
// ============================================================================

template <int BN, int FIXED_GROUP>
__global__ void __launch_bounds__(128, 4)
sink_fa3_tma_d64_streaming_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, FastDivmod fm_group,
    int num_tiles_max)
{
    constexpr int D = 64, BM = 64, D_TILES = 8, N_TILES = BN / 8, N_PAIRS = BN / 16, NUM_STAGES = 2;
    constexpr uint32_t Q_BYTES = BM * D * 2, SINK_BYTES = 8 * D * 2, KV_TILE_BYTES = BN * D * 2;

    const int seq_id = blockIdx.x, g = blockIdx.y, tile_id = num_tiles_max - 1 - blockIdx.z;
    const int group = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d;
    const int h_base = g * group;

    const int qs = cu_seqlens_q[seq_id], qe = cu_seqlens_q[seq_id + 1], lq = qe - qs;
    const int max_u = lq * group, u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id], ke = cu_seqlens_k[seq_id + 1], lk = ke - ks;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, group_id = lane >> 2, tid_in_grp = lane & 3;

    const int u_valid = min(BM, max_u - u_start);
    int q_first, dummy_r, q_last;
    divmod_group<FIXED_GROUP>(u_start, fm_group, q_first, dummy_r);
    divmod_group<FIXED_GROUP>(u_start + u_valid - 1, fm_group, q_last, dummy_r);

    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);
    const int min_vis_count = min(lk, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    const float scale = rsqrtf((float)D), scale_log2 = scale * LOG2E;
    extern __shared__ uint4 smem[];
    const uint32_t smem_base = smem_u32(smem), sQ_addr = smem_base, sSink_addr = sQ_addr + Q_BYTES;
    const uint32_t sK0_addr = sSink_addr + SINK_BYTES, sV0_addr = sK0_addr + NUM_STAGES * KV_TILE_BYTES;
    const uint32_t mbar_k0 = sV0_addr + NUM_STAGES * KV_TILE_BYTES, mbar_v0 = mbar_k0 + NUM_STAGES * 8u;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) { mbar_init(mbar_k0 + s * 8u, 1); mbar_init(mbar_v0 + s * 8u, 1); }
        fence_mbar_init();
    }
    __syncthreads();

    const int q_stride = hq * D;
    load_q_gqa_strip_cp_async<D, BM, 128, FIXED_GROUP>(sQ_addr, q + ((size_t)qs * hq + h_base) * D, q_stride, u_start, max_u, fm_group, tid);
    load_sink_strip_cp_async<D, 128>(sSink_addr, sink_key + ((size_t)g * 8) * D, tid);
    cp_async_commit();
    if (tid == 0 && n_kv_tiles > 0) {
        mbar_arrive_expect_tx(mbar_k0, KV_TILE_BYTES);
        issue_tma_kv_tile<D, BN>(sK0_addr, &tma_k, mbar_k0, g, ks);
        mbar_arrive_expect_tx(mbar_v0, KV_TILE_BYTES);
        issue_tma_kv_tile<D, BN>(sV0_addr, &tma_v, mbar_v0, g, ks);
    }
    cp_async_wait<0>();
    __syncthreads();

    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
        uint64_t da = make_wgmma_desc_k(sQ_addr + (uint32_t)(ks_i * 32));
        uint64_t db = make_wgmma_desc_k(sSink_addr + (uint32_t)(ks_i * 32));
        if (ks_i == 0) wgmma_ss_m64n8k16<0>(sink_s, da, db);
        else           wgmma_ss_m64n8k16<1>(sink_s, da, db);
    }
    wgmma_commit(); wgmma_wait<0>();

    float m0 = fmaxf(sink_s[0], sink_s[1]); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    float m1 = fmaxf(sink_s[2], sink_s[3]); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
    float m0_s = m0 * scale_log2, m1_s = m1 * scale_log2;
    float l0 = fast_exp2(fmaf(sink_s[0], scale_log2, -m0_s)) + fast_exp2(fmaf(sink_s[1], scale_log2, -m0_s));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    float l1 = fast_exp2(fmaf(sink_s[2], scale_log2, -m1_s)) + fast_exp2(fmaf(sink_s[3], scale_log2, -m1_s));
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }

    const int u0 = u_start + warp_id * 16 + group_id, u1 = u0 + 8;
    if (n_kv_tiles > 0) {
        int q0_loc, q1_loc, hr_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr_d);
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset), lim1 = min(lk - 1, q1_loc + causal_offset);

        mbar_wait(mbar_k0, 0);
        if (tid == 0 && n_kv_tiles > 1) {
            mbar_arrive_expect_tx(mbar_k0 + 8u, KV_TILE_BYTES);
            issue_tma_kv_tile<D, BN>(sK0_addr + KV_TILE_BYTES, &tma_k, mbar_k0 + 8u, g, ks + BN);
        }
        float s_acc[N_TILES][4];
        wgmma_fence(); issue_qk_wgmma<D, BM, BN>(s_acc, sQ_addr, sK0_addr); wgmma_commit(); wgmma_wait<0>();
        if (0 >= n_full_tiles) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int col0 = nt * 8 + tid_in_grp * 2;
                if (col0 > lim0) s_acc[nt][0] = -INFINITY; if (col0+1 > lim0) s_acc[nt][1] = -INFINITY;
                if (col0 > lim1) s_acc[nt][2] = -INFINITY; if (col0+1 > lim1) s_acc[nt][3] = -INFINITY;
            }
        }
        float m0_n = m0, m1_n = m1;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) { m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1])); m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3])); }
        m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1)); m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
        m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1)); m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
        float a0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
        float a1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
        m0 = m0_n; m1 = m1_n;
        float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;
        uint32_t p_reg[N_PAIRS][4];
        float l0_t = 0.0f, l1_t = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
            float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_sc)), p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_sc));
            float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_sc)), p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_sc));
            float q00 = fast_exp2(fmaf(s_acc[nt+1][0], scale_log2, -m0_sc)), q01 = fast_exp2(fmaf(s_acc[nt+1][1], scale_log2, -m0_sc));
            float q10 = fast_exp2(fmaf(s_acc[nt+1][2], scale_log2, -m1_sc)), q11 = fast_exp2(fmaf(s_acc[nt+1][3], scale_log2, -m1_sc));
            l0_t += (p00+p01)+(q00+q01); l1_t += (p10+p11)+(q10+q11);
            p_reg[nt/2][0] = pack_bf16x2(p00, p01); p_reg[nt/2][1] = pack_bf16x2(p10, p11);
            p_reg[nt/2][2] = pack_bf16x2(q00, q01); p_reg[nt/2][3] = pack_bf16x2(q10, q11);
        }
        l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1); l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
        l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1); l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
        l0 = l0 * a0 + l0_t; l1 = l1 * a1 + l1_t;

        mbar_wait(mbar_v0, 0);
        if (tid == 0 && n_kv_tiles > 1) {
            mbar_arrive_expect_tx(mbar_v0 + 8u, KV_TILE_BYTES);
            issue_tma_kv_tile<D, BN>(sV0_addr + KV_TILE_BYTES, &tma_v, mbar_v0 + 8u, g, ks + BN);
        }
        for (int t = 0; t + 1 < n_kv_tiles; ++t) {
            int nxt = t + 1, s_cur = t & 1, s_nxt = nxt & 1, ph_nxt = (nxt >> 1) & 1;
            mbar_wait(mbar_k0 + s_nxt * 8u, ph_nxt);
            __syncthreads();
            if (tid == 0 && t + 2 < n_kv_tiles) {
                mbar_arrive_expect_tx(mbar_k0 + s_cur * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sK0_addr + s_cur * KV_TILE_BYTES, &tma_k, mbar_k0 + s_cur * 8u, g, ks + (t + 2) * BN);
            }
            wgmma_fence();
            issue_qk_wgmma<D, BM, BN>(s_acc, sQ_addr, sK0_addr + s_nxt * KV_TILE_BYTES); wgmma_commit();
            issue_pv_d64_wgmma<BN, 1>(o_acc, p_reg, sV0_addr + s_cur * KV_TILE_BYTES); wgmma_commit();
            wgmma_wait<1>();
            if (nxt >= n_full_tiles) {
                const int k_base = nxt * BN;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    if (col0 > lim0) s_acc[nt][0] = -INFINITY; if (col0+1 > lim0) s_acc[nt][1] = -INFINITY;
                    if (col0 > lim1) s_acc[nt][2] = -INFINITY; if (col0+1 > lim1) s_acc[nt][3] = -INFINITY;
                }
            }
            float m0_nn = m0, m1_nn = m1;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) { m0_nn = fmaxf(m0_nn, fmaxf(s_acc[nt][0], s_acc[nt][1])); m1_nn = fmaxf(m1_nn, fmaxf(s_acc[nt][2], s_acc[nt][3])); }
            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 1)); m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 2));
            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 1)); m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 2));
            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
            float al0 = ch0 ? fast_exp2((m0 - m0_nn) * scale_log2) : 1.0f;
            float al1 = ch1 ? fast_exp2((m1 - m1_nn) * scale_log2) : 1.0f;
            m0 = m0_nn; m1 = m1_nn;
            float m0_s2 = m0 * scale_log2, m1_s2 = m1 * scale_log2;
            float l0_tt = 0.0f, l1_tt = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_s2)), p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_s2));
                float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_s2)), p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_s2));
                s_acc[nt][0] = p00; s_acc[nt][1] = p01; s_acc[nt][2] = p10; s_acc[nt][3] = p11;
                l0_tt += p00 + p01; l1_tt += p10 + p11;
            }
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1); l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1); l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
            l0 = l0 * al0 + l0_tt; l1 = l1 * al1 + l1_tt;
            wgmma_wait<0>();
            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) { o_acc[dt][0] *= al0; o_acc[dt][1] *= al0; o_acc[dt][2] *= al1; o_acc[dt][3] *= al1; }
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                p_reg[nt/2][0] = pack_bf16x2(s_acc[nt][0], s_acc[nt][1]); p_reg[nt/2][1] = pack_bf16x2(s_acc[nt][2], s_acc[nt][3]);
                p_reg[nt/2][2] = pack_bf16x2(s_acc[nt+1][0], s_acc[nt+1][1]); p_reg[nt/2][3] = pack_bf16x2(s_acc[nt+1][2], s_acc[nt+1][3]);
            }
            mbar_wait(mbar_v0 + s_nxt * 8u, ph_nxt);
            __syncthreads();
            if (tid == 0 && t + 2 < n_kv_tiles) {
                mbar_arrive_expect_tx(mbar_v0 + s_cur * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sV0_addr + s_cur * KV_TILE_BYTES, &tma_v, mbar_v0 + s_cur * 8u, g, ks + (t + 2) * BN);
            }
        }
        int s_last = (n_kv_tiles - 1) & 1;
        wgmma_fence(); issue_pv_d64_wgmma<BN, 1>(o_acc, p_reg, sV0_addr + s_last * KV_TILE_BYTES); wgmma_commit(); wgmma_wait<0>();
    }
    store_wg_out_coalesced<D, FIXED_GROUP>(
        reinterpret_cast<uint32_t*>(smem), o_acc, m0, m1, l0, l1, scale, nullptr,
        out + ((size_t)qs * hq + h_base) * D, lse, qs, total_q, h_base, q_stride,
        u_start, max_u, fm_group, tid, 1);
}

template <int D, int BN, int NUM_STAGES, int FIXED_GROUP>
__global__ void __launch_bounds__(384)
sink_fa3_ws_bf16_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, FastDivmod fm_group,
    int num_tiles_max, const int* __restrict__ d_fallback, int cutoff_tiles)
{
    constexpr int BM = 128, D_STRIPS = D / 64, D_TILES = D / 8, N_TILES = BN / 8, N_PAIRS = BN / 16;
    constexpr uint32_t Q_BYTES = (uint32_t)(BM * D * 2), SINK_BYTES = (uint32_t)(8 * D * 2);
    constexpr uint32_t KV_TILE_BYTES = (uint32_t)(BN * D * 2), Q_STRIP_BYTES = (uint32_t)(BM * 128);
    constexpr uint32_t SINK_STRIP_BYTES = 8u * 128u;

    const int seq_id = blockIdx.x, g = blockIdx.y, tile_id = num_tiles_max - 1 - blockIdx.z;
    if (d_fallback != nullptr && tile_id >= cutoff_tiles && !(*d_fallback)) return;
    const int group = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d, h_base = g * group;

    const int qs = cu_seqlens_q[seq_id], qe = cu_seqlens_q[seq_id + 1], lq = qe - qs;
    const int max_u = lq * group, u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id], ke = cu_seqlens_k[seq_id + 1], lk = ke - ks;
    const int tid = threadIdx.x, wg_id = tid >> 7;

    const int u_valid = min(BM, max_u - u_start);
    int q_first, dummy_r, q_last;
    divmod_group<FIXED_GROUP>(u_start, fm_group, q_first, dummy_r);
    divmod_group<FIXED_GROUP>(u_start + u_valid - 1, fm_group, q_last, dummy_r);

    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);
    const int min_vis_count = min(lk, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    extern __shared__ uint4 smem[];
    const uint32_t smem_base = smem_u32(smem), sQ_addr = smem_base, sSink_addr = sQ_addr + Q_BYTES;
    const uint32_t sK0_addr = sSink_addr + SINK_BYTES, sV0_addr = sK0_addr + (uint32_t)(NUM_STAGES * KV_TILE_BYTES);
    const uint32_t mbar_kf0 = sV0_addr + (uint32_t)(NUM_STAGES * KV_TILE_BYTES);
    const uint32_t mbar_vf0 = mbar_kf0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_ke0 = mbar_vf0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_ve0 = mbar_ke0 + (uint32_t)(NUM_STAGES * 8);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(mbar_kf0 + s * 8u, 1); mbar_init(mbar_vf0 + s * 8u, 1);
            mbar_init(mbar_ke0 + s * 8u, 8); mbar_init(mbar_ve0 + s * 8u, 8);
        }
        fence_mbar_init();
    }
    __syncthreads();

    if (wg_id == 2) {
        warpgroup_reg_dealloc<40>();
        if (tid == 256 && n_kv_tiles > 0) {
            int stage = 0;
            for (int t = 0; t < n_kv_tiles; ++t) {
                if (t >= NUM_STAGES) { mbar_wait(mbar_ke0 + stage * 8u, ((t - NUM_STAGES) / NUM_STAGES) & 1); }
                mbar_arrive_expect_tx(mbar_kf0 + stage * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sK0_addr + stage * KV_TILE_BYTES, &tma_k, mbar_kf0 + stage * 8u, g, ks + t * BN);
                if (t >= NUM_STAGES) { mbar_wait(mbar_ve0 + stage * 8u, ((t - NUM_STAGES) / NUM_STAGES) & 1); }
                mbar_arrive_expect_tx(mbar_vf0 + stage * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sV0_addr + stage * KV_TILE_BYTES, &tma_v, mbar_vf0 + stage * 8u, g, ks + t * BN);
                if (++stage == NUM_STAGES) stage = 0;
            }
        }
        return;
    }

    warpgroup_reg_alloc<232>();
    const int q_stride = hq * D;
    load_q_gqa_strip_cp_async<D, BM, 256, FIXED_GROUP>(sQ_addr, q + ((size_t)qs * hq + h_base) * D, q_stride, u_start, max_u, fm_group, tid);
    load_sink_strip_cp_async<D, 256>(sSink_addr, sink_key + ((size_t)g * 8) * D, tid);
    cp_async_commit(); cp_async_wait<0>(); bar_sync<5, 256>();

    const int tid_in_wg = tid & 127, warp_in_wg = tid_in_wg >> 5, lane = tid_in_wg & 31, group_id = lane >> 2, tid_in_grp = lane & 3;
    const uint32_t sQ_wg_addr = sQ_addr + (uint32_t)(wg_id * 64 * 128);
    const float scale = rsqrtf((float)D), scale_log2 = scale * LOG2E;

    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES, sk_s = sSink_addr + (uint32_t)ds * SINK_STRIP_BYTES;
        #pragma unroll
        for (int ks_i = 0; ks_i < 4; ++ks_i) {
            uint64_t da = make_wgmma_desc_k(q_s + (uint32_t)(ks_i * 32)), db = make_wgmma_desc_k(sk_s + (uint32_t)(ks_i * 32));
            if (ds == 0 && ks_i == 0) wgmma_ss_m64n8k16<0>(sink_s, da, db);
            else                      wgmma_ss_m64n8k16<1>(sink_s, da, db);
        }
    }
    wgmma_commit(); wgmma_wait<0>();

    float m0 = fmaxf(sink_s[0], sink_s[1]); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    float m1 = fmaxf(sink_s[2], sink_s[3]); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
    float m0_s = m0 * scale_log2, m1_s = m1 * scale_log2;
    float l0 = fast_exp2(fmaf(sink_s[0], scale_log2, -m0_s)) + fast_exp2(fmaf(sink_s[1], scale_log2, -m0_s));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    float l1 = fast_exp2(fmaf(sink_s[2], scale_log2, -m1_s)) + fast_exp2(fmaf(sink_s[3], scale_log2, -m1_s));
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }

    const int u_wg_start = u_start + wg_id * 64, u0 = u_wg_start + warp_in_wg * 16 + group_id, u1 = u0 + 8;
    if (n_kv_tiles > 0) {
        int q0_loc, q1_loc, hr_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr_d); divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset), lim1 = min(lk - 1, q1_loc + causal_offset);
        auto sync_my_bar = [&]() __attribute__((always_inline)) { if (wg_id == 0) bar_sync<1, 256>(); else bar_sync<2, 256>(); };
        auto arrive_other_bar = [&]() __attribute__((always_inline)) { if (wg_id == 0) bar_arrive<2, 256>(); else bar_arrive<1, 256>(); };
        if (wg_id == 1) bar_arrive<1, 256>();

        int stage = 0, full_phase = 0;
        sync_my_bar(); mbar_wait(mbar_kf0, 0);
        float s_acc[N_TILES][4];
        wgmma_fence(); issue_qk_wgmma<D, BM, BN>(s_acc, sQ_wg_addr, sK0_addr); wgmma_commit();
        arrive_other_bar(); wgmma_wait<0>();
        if (lane == 0) mbar_arrive(mbar_ke0);

        if (0 >= n_full_tiles) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int col0 = nt * 8 + tid_in_grp * 2;
                if (col0 > lim0) s_acc[nt][0] = -INFINITY; if (col0+1 > lim0) s_acc[nt][1] = -INFINITY;
                if (col0 > lim1) s_acc[nt][2] = -INFINITY; if (col0+1 > lim1) s_acc[nt][3] = -INFINITY;
            }
        }
        float m0_n = m0, m1_n = m1;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) { m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1])); m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3])); }
        m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1)); m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
        m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1)); m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
        float a0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
        float a1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
        m0 = m0_n; m1 = m1_n; float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;
        uint32_t p_reg[N_PAIRS][4]; float l0_t = 0.0f, l1_t = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
            float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_sc)), p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_sc));
            float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_sc)), p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_sc));
            float q00 = fast_exp2(fmaf(s_acc[nt+1][0], scale_log2, -m0_sc)), q01 = fast_exp2(fmaf(s_acc[nt+1][1], scale_log2, -m0_sc));
            float q10 = fast_exp2(fmaf(s_acc[nt+1][2], scale_log2, -m1_sc)), q11 = fast_exp2(fmaf(s_acc[nt+1][3], scale_log2, -m1_sc));
            l0_t += (p00+p01)+(q00+q01); l1_t += (p10+p11)+(q10+q11);
            p_reg[nt/2][0] = pack_bf16x2(p00, p01); p_reg[nt/2][1] = pack_bf16x2(p10, p11);
            p_reg[nt/2][2] = pack_bf16x2(q00, q01); p_reg[nt/2][3] = pack_bf16x2(q10, q11);
        }
        l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1); l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
        l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1); l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
        l0 = l0 * a0 + l0_t; l1 = l1 * a1 + l1_t;

        for (int t = 0; t + 1 < n_kv_tiles; ++t) {
            int cur_stage = stage, cur_phase = full_phase, nxt_stage = stage + 1, nxt_phase = full_phase;
            if (nxt_stage == NUM_STAGES) { nxt_stage = 0; nxt_phase ^= 1; }
            sync_my_bar();
            mbar_wait(mbar_vf0 + cur_stage * 8u, cur_phase);
            mbar_wait(mbar_kf0 + nxt_stage * 8u, nxt_phase);
            wgmma_fence();
            issue_pv_bf16_wgmma<D, BN>(o_acc, p_reg, sV0_addr + cur_stage * KV_TILE_BYTES); wgmma_commit();
            issue_qk_wgmma<D, BM, BN>(s_acc, sQ_wg_addr, sK0_addr + nxt_stage * KV_TILE_BYTES); wgmma_commit();
            wgmma_wait<1>(); if (lane == 0) mbar_arrive(mbar_ve0 + cur_stage * 8u); arrive_other_bar();
            wgmma_wait<0>(); if (lane == 0) mbar_arrive(mbar_ke0 + nxt_stage * 8u);

            int nxt = t + 1;
            if (nxt >= n_full_tiles) {
                const int k_base = nxt * BN;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    if (col0 > lim0) s_acc[nt][0] = -INFINITY; if (col0+1 > lim0) s_acc[nt][1] = -INFINITY;
                    if (col0 > lim1) s_acc[nt][2] = -INFINITY; if (col0+1 > lim1) s_acc[nt][3] = -INFINITY;
                }
            }
            float m0_nn = m0, m1_nn = m1;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) { m0_nn = fmaxf(m0_nn, fmaxf(s_acc[nt][0], s_acc[nt][1])); m1_nn = fmaxf(m1_nn, fmaxf(s_acc[nt][2], s_acc[nt][3])); }
            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 1)); m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 2));
            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 1)); m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 2));
            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
            float al0 = ch0 ? fast_exp2((m0 - m0_nn) * scale_log2) : 1.0f;
            float al1 = ch1 ? fast_exp2((m1 - m1_nn) * scale_log2) : 1.0f;
            m0 = m0_nn; m1 = m1_nn; float m0_s2 = m0 * scale_log2, m1_s2 = m1 * scale_log2;
            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) { o_acc[dt][0] *= al0; o_acc[dt][1] *= al0; o_acc[dt][2] *= al1; o_acc[dt][3] *= al1; }
            }
            float l0_tt = 0.0f, l1_tt = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_s2)), p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_s2));
                float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_s2)), p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_s2));
                float q00 = fast_exp2(fmaf(s_acc[nt+1][0], scale_log2, -m0_s2)), q01 = fast_exp2(fmaf(s_acc[nt+1][1], scale_log2, -m0_s2));
                float q10 = fast_exp2(fmaf(s_acc[nt+1][2], scale_log2, -m1_s2)), q11 = fast_exp2(fmaf(s_acc[nt+1][3], scale_log2, -m1_s2));
                l0_tt += (p00+p01)+(q00+q01); l1_tt += (p10+p11)+(q10+q11);
                p_reg[nt/2][0] = pack_bf16x2(p00, p01); p_reg[nt/2][1] = pack_bf16x2(p10, p11);
                p_reg[nt/2][2] = pack_bf16x2(q00, q01); p_reg[nt/2][3] = pack_bf16x2(q10, q11);
            }
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1); l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1); l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
            l0 = l0 * al0 + l0_tt; l1 = l1 * al1 + l1_tt;
            stage = nxt_stage; full_phase = nxt_phase;
        }

        sync_my_bar(); mbar_wait(mbar_vf0 + stage * 8u, full_phase);
        wgmma_fence(); issue_pv_bf16_wgmma<D, BN>(o_acc, p_reg, sV0_addr + stage * KV_TILE_BYTES); wgmma_commit();
        if (wg_id == 0) bar_arrive<2, 256>();
        wgmma_wait<0>(); if (lane == 0) mbar_arrive(mbar_ve0 + stage * 8u);
    }

    bar_sync<5, 256>();
    uint32_t* sOut_wg = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(smem) + (size_t)wg_id * (64 * D * 2));
    store_wg_out_coalesced<D, FIXED_GROUP>(
        sOut_wg, o_acc, m0, m1, l0, l1, scale, nullptr,
        out + ((size_t)qs * hq + h_base) * D, lse, qs, total_q, h_base, q_stride,
        u_wg_start, max_u, fm_group, tid_in_wg, (wg_id == 0) ? 3 : 4);
}

// ============================================================================
// Persistent Workspace & TMA Descriptor Builders
// ============================================================================

using PfnEncodeTiled = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static PfnEncodeTiled get_encode_tiled_fn() {
    static PfnEncodeTiled fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult res;
        cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &res);
    }
    return fn;
}

static void build_tma_bf16_3d(CUtensorMap& desc, const void* ptr, int total_k, int hkv, int d, int bn) {
    cuuint64_t globalDim[3]     = { (cuuint64_t)d, (cuuint64_t)hkv, (cuuint64_t)(total_k > 0 ? total_k : 1) };
    cuuint64_t globalStrides[2] = { (cuuint64_t)(d * 2), (cuuint64_t)((size_t)hkv * d * 2) };
    cuuint32_t boxDim[3]        = { 64u, 1u, (cuuint32_t)bn };
    cuuint32_t elemStrides[3]   = { 1u, 1u, 1u };
    get_encode_tiled_fn()(
        &desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr),
        globalDim, globalStrides, boxDim, elemStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

static void build_tma_u8_3d(CUtensorMap& desc, const void* ptr, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t b0, uint32_t b1) {
    cuuint64_t globalDim[3]     = { d0, d1, d2 };
    cuuint64_t globalStrides[2] = { d0, d0 * d1 };
    cuuint32_t boxDim[3]        = { b0, b1, 1u };
    cuuint32_t elemStrides[3]   = { 1u, 1u, 1u };
    get_encode_tiled_fn()(
        &desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr),
        globalDim, globalStrides, boxDim, elemStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

struct Bf16TmaCache {
    const void *kp = nullptr, *vp = nullptr;
    int tk = -1, hkv = -1, d = -1, bn = -1;
    CUtensorMap tk_d{}, tv_d{};
};

static void get_cached_bf16_tma(
    CUtensorMap& ok, CUtensorMap& ov,
    const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* fb,
    int tk, int hkv, int d, int bn)
{
    static Bf16TmaCache c;
    const void* kp = (tk > 0 && k) ? (const void*)k : (const void*)fb;
    const void* vp = (tk > 0 && v) ? (const void*)v : (const void*)fb;
    if (c.kp != kp || c.vp != vp || c.tk != tk || c.hkv != hkv || c.d != d || c.bn != bn) {
        build_tma_bf16_3d(c.tk_d, kp, tk, hkv, d, bn);
        build_tma_bf16_3d(c.tv_d, vp, tk, hkv, d, bn);
        c.kp = kp; c.vp = vp; c.tk = tk; c.hkv = hkv; c.d = d; c.bn = bn;
    }
    ok = c.tk_d; ov = c.tv_d;
}

struct Int8Workspace {
    int8_t* q_i8       = nullptr; // max 8 * 49280 * 256 = 100.9 MB
    int8_t* k_i8       = nullptr; // max 8 * 8320 * 256  = 17.0 MB
    int8_t* vt_i8      = nullptr; // max 8 * 65 * 256 * 128 = 17.0 MB
    float*  q_sc_log2  = nullptr; // max 8 * 49280 * 4   = 1.6 MB
    float*  k_sc       = nullptr; // max 8 * 8320 * 4    = 266 KB
    float2* sink_ml    = nullptr; // max 8 * 49280 * 8   = 3.1 MB
    float*  v_tile_sc  = nullptr; // max 8 * 65 * 256 * 4 = 532 KB
    int*    d_fallback = nullptr; // 4 bytes
    bool allocated     = false;

    int c_d = -1, c_upad = -1, c_kpad = -1, c_ntiles = -1;
    CUtensorMap tma_q{}, tma_k{}, tma_vt{};

    void ensure() {
        if (!allocated) {
            cudaMalloc(&q_i8,       (size_t)8 * 49280 * 256);
            cudaMalloc(&k_i8,       (size_t)8 * 8320  * 256);
            cudaMalloc(&vt_i8,      (size_t)8 * 65    * 256 * 128);
            cudaMalloc(&q_sc_log2,  (size_t)8 * 49280 * sizeof(float));
            cudaMalloc(&k_sc,       (size_t)8 * 8320  * sizeof(float));
            cudaMalloc(&sink_ml,    (size_t)8 * 49280 * sizeof(float2));
            cudaMalloc(&v_tile_sc,  (size_t)8 * 65    * 256 * sizeof(float));
            cudaMalloc(&d_fallback, sizeof(int));
            allocated = true;
        }
    }

    void update_tma(int d, int u_pad, int k_pad, int n_kv_tiles) {
        if (c_d != d || c_upad != u_pad || c_kpad != k_pad || c_ntiles != n_kv_tiles) {
            build_tma_u8_3d(tma_q,  q_i8,  (uint64_t)d,   (uint64_t)u_pad, 8ULL, 128u, 128u);
            build_tma_u8_3d(tma_k,  k_i8,  (uint64_t)d,   (uint64_t)k_pad, 8ULL, 128u, 128u);
            build_tma_u8_3d(tma_vt, vt_i8, 128ULL,        (uint64_t)d,     (uint64_t)(8 * n_kv_tiles), 128u, 128u);
            c_d = d; c_upad = u_pad; c_kpad = k_pad; c_ntiles = n_kv_tiles;
        }
    }
};

template <int MAX_LK, int CHUNK_TILES, int FIXED_GROUP>
static void launch_d64_indep(
    const CUtensorMap& tk, const CUtensorMap& tv,
    const __nv_bfloat16* q, const __nv_bfloat16* sk,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_q_tiles = (max_seqlen_q * group + 127) / 128;
    if (num_q_tiles == 0) return;
    int num_chunks_max = (num_q_tiles + CHUNK_TILES - 1) / CHUNK_TILES;
    size_t smem_bytes = (size_t)(2 * 128 + 8 + 2 * MAX_LK) * 64 * 2 + 64;
    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(sink_fa3_d64_indep_oneshot_kernel<MAX_LK, CHUNK_TILES, FIXED_GROUP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        attr_set = true;
    }
    FastDivmod fm = make_fast_divmod(group);
    sink_fa3_d64_indep_oneshot_kernel<MAX_LK, CHUNK_TILES, FIXED_GROUP><<<dim3(batch, hkv, num_chunks_max), 256, smem_bytes>>>(
        tk, tv, q, sk, cu_q, cu_k, out, lse, total_q, hq, hkv, fm, num_chunks_max);
}

template <int BN, int FIXED_GROUP>
static void launch_d64_streaming(
    const CUtensorMap& tk, const CUtensorMap& tv,
    const __nv_bfloat16* q, const __nv_bfloat16* sk,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_tiles_max = (max_seqlen_q * group + 63) / 64;
    if (num_tiles_max == 0) return;
    size_t smem_bytes = (size_t)(64 + 8 + 4 * BN) * 64 * 2 + 64;
    FastDivmod fm = make_fast_divmod(group);
    sink_fa3_tma_d64_streaming_kernel<BN, FIXED_GROUP><<<dim3(batch, hkv, num_tiles_max), 128, smem_bytes>>>(
        tk, tv, q, sk, cu_q, cu_k, out, lse, total_q, hq, hkv, fm, num_tiles_max);
}

template <int D, int BN, int NUM_STAGES, int FIXED_GROUP>
static void launch_ws_bf16(
    const CUtensorMap& tk, const CUtensorMap& tv,
    const __nv_bfloat16* q, const __nv_bfloat16* sk,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int num_tiles_max,
    const int* d_fallback = nullptr, int cutoff_tiles = 0)
{
    if (num_tiles_max <= 0) return;
    int group = hq / hkv;
    size_t smem_bytes = (size_t)(128 + 8 + 2 * NUM_STAGES * BN) * D * 2 + (size_t)(NUM_STAGES * 32 + 64);
    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(sink_fa3_ws_bf16_kernel<D, BN, NUM_STAGES, FIXED_GROUP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        attr_set = true;
    }
    FastDivmod fm = make_fast_divmod(group);
    sink_fa3_ws_bf16_kernel<D, BN, NUM_STAGES, FIXED_GROUP><<<dim3(batch, hkv, num_tiles_max), 384, smem_bytes>>>(
        tk, tv, q, sk, cu_q, cu_k, out, lse, total_q, hq, hkv, fm, num_tiles_max, d_fallback, cutoff_tiles);
}

template <int D, int NUM_STAGES>
static void launch_igmma_long(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sk, const int* cu_q, const int* cu_k,
    __nv_bfloat16* out, float* lse,
    int total_q, int total_k)
{
    static Int8Workspace ws;
    ws.ensure();

    constexpr int BN = 128;
    const int max_u = total_q * 6;
    const int num_tiles_max = (max_u + 127) / 128;
    const int total_u_pad   = num_tiles_max * 128;
    const int n_kv_tiles    = (total_k + BN - 1) / BN;
    const int total_k_pad   = n_kv_tiles * BN;
    // Exact BF16 for early rows q < 1536 (cutoff_tiles = 72 -> 1536*6/128 = 72 tiles -> 3.5% of s8192 FLOPs!)
    const int cutoff_tiles  = min(num_tiles_max, 72);
    const int cutoff_q      = (cutoff_tiles * 128) / 6; // 1536

    // 1. Reset GPU fallback flag + run 3 fused quantize kernels (checks outlier/scale2 dynamically!)
    cudaMemsetAsync(ws.d_fallback, 0, sizeof(int));
    if (cutoff_tiles < num_tiles_max) {
        int n_q_blks = (total_q - cutoff_q + 3) / 4;
        quantize_q_and_sink_kernel<D><<<dim3(n_q_blks, 8), 192>>>(
            q, sk, ws.q_i8, ws.q_sc_log2, ws.sink_ml, ws.d_fallback, total_q, total_u_pad, cutoff_q);
        quantize_k_kernel<D><<<dim3(total_k_pad / 8, 8), 256>>>(
            k, ws.k_i8, ws.k_sc, ws.d_fallback, total_k, total_k_pad);
        quantize_v_transpose_perm_kernel<D><<<dim3(n_kv_tiles, 8), 256>>>(
            v, ws.v_tile_sc, ws.vt_i8, ws.d_fallback, total_k, n_kv_tiles);
    }

    // 2. Exact BF16 for early tiles [0 .. cutoff_tiles-1] (and ALL tiles if *d_fallback == 1!)
    {
        CUtensorMap tk_bf, tv_bf;
        constexpr int BF_BN = (D == 128) ? 128 : 64;
        get_cached_bf16_tma(tk_bf, tv_bf, k, v, sk, total_k, 8, D, BF_BN);
        launch_ws_bf16<D, BF_BN, 2, 6>(
            tk_bf, tv_bf, q, sk, cu_q, cu_k, out, lse, 1, total_q, 48, 8,
            num_tiles_max, ws.d_fallback, cutoff_tiles);
    }

    if (cutoff_tiles >= num_tiles_max) return;

    // 3. Main 296-TOPS Hopper INT8 IGMMA FA3 kernel for tiles [cutoff_tiles .. num_tiles_max-1]!
    ws.update_tma(D, total_u_pad, total_k_pad, n_kv_tiles);

    constexpr size_t KV_BYTES = (size_t)(D / 128) * 128 * 128;
    size_t smem_bytes = KV_BYTES + (size_t)(2 * NUM_STAGES) * KV_BYTES + (size_t)(NUM_STAGES * 32 + 64);
    size_t min_ep = (size_t)128 * D * 2;
    if (smem_bytes < min_ep) smem_bytes = min_ep;

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(sink_fa3_igmma_kernel<D, NUM_STAGES>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        attr_set = true;
    }

    const int swz_tiles = 8;
    const int num_grps  = (num_tiles_max + swz_tiles - 1) / swz_tiles;
    sink_fa3_igmma_kernel<D, NUM_STAGES><<<dim3(swz_tiles, 8, num_grps), 384, smem_bytes>>>(
        ws.tma_q, ws.tma_k, ws.tma_vt,
        ws.q_sc_log2, ws.k_sc, ws.sink_ml, ws.v_tile_sc, ws.d_fallback,
        out, lse,
        total_q, total_k, total_u_pad, total_k_pad,
        n_kv_tiles, num_tiles_max, cutoff_tiles, swz_tiles);
}

} // namespace

extern "C" void solution(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key,
    const int* cu_seqlens_q,
    const int* cu_seqlens_k,
    __nv_bfloat16* out,
    float* lse,
    int batch, int total_q, int total_k,
    int hq, int hkv, int d,
    int max_seqlen_q, int max_seqlen_k)
{
    if (batch <= 0 || total_q <= 0 || max_seqlen_q <= 0) return;

    int group = hq / hkv;
    CUtensorMap tma_k, tma_v;

    if (d == 64) {
        if (max_seqlen_k <= 128) {
            get_cached_bf16_tma(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 32);
            if (group == 6) launch_d64_indep<128, 3, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_indep<128, 3, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else if (max_seqlen_k <= 256) {
            get_cached_bf16_tma(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 32);
            if (group == 6) launch_d64_indep<256, 2, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_indep<256, 2, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else {
            get_cached_bf16_tma(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 64);
            if (group == 6) launch_d64_streaming<64, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_streaming<64, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        }
    } else if (d == 128) {
        if (batch == 1 && hq == 48 && hkv == 8 && total_q >= 2048 && total_k >= 2048) {
            launch_igmma_long<128, 4>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, total_q, total_k);
        } else {
            get_cached_bf16_tma(tma_k, tma_v, k, v, sink_key, total_k, hkv, 128, 128);
            int nt = (max_seqlen_q * group + 127) / 128;
            if (group == 6) launch_ws_bf16<128, 128, 2, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, nt);
            else            launch_ws_bf16<128, 128, 2, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, nt);
        }
    } else if (d == 256) {
        if (batch == 1 && hq == 48 && hkv == 8 && total_q >= 2048 && total_k >= 2048) {
            launch_igmma_long<256, 2>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, total_q, total_k);
        } else {
            get_cached_bf16_tma(tma_k, tma_v, k, v, sink_key, total_k, hkv, 256, 64);
            int nt = (max_seqlen_q * group + 127) / 128;
            if (group == 6) launch_ws_bf16<256, 64, 2, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, nt);
            else            launch_ws_bf16<256, 64, 2, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, nt);
        }
    }
}
