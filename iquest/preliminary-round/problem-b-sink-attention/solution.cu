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

__device__ __forceinline__ float fast_log2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_ca_16_full_addr(uint32_t addr, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_cg_16_full_addr(uint32_t addr, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(addr), "l"(src));
}

__device__ __forceinline__ void cp_async_cg_16_addr(uint32_t addr, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void st_global_cs_v4(uint4* dst, uint4 val) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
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

// ============================================================================
// Hopper sm_90a Wide WGMMA Helpers (128B Swizzle Strip Layout)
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
__device__ __forceinline__ void wgmma_ss_m64n16k16(
    float d[2][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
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
__device__ __forceinline__ void wgmma_ss_m64n48k16(
    float d[6][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %26, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23}, "
        "%24, %25, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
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
__device__ __forceinline__ void wgmma_ss_m64n80k16(
    float d[10][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %42, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39}, "
        "%40, %41, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
          "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3])
        : "l"(desc_a), "l"(desc_b), "r"(SCALE_D)
    );
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n96k16(
    float d[12][4], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %50, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47}, "
        "%48, %49, p, 1, 1, 0, 0;\n"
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
          "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3])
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

// ============================================================================
// Streaming Q Load (cp.async.cg), Sink Load (cp.async.ca), Coalesced Out + LSE
// ============================================================================

template <int D, int BM, int NUM_THREADS, int FIXED_GROUP>
__device__ __forceinline__ void load_q_gqa_strip_cp_async(
    uint32_t smem_base_addr,
    const __nv_bfloat16* __restrict__ q_seq_g_base,
    int q_token_stride_bf16,
    int u_start,
    int max_u,
    FastDivmod fm_group,
    int tid)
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
            cp_async_cg_16_full_addr(smem_base_addr + strip_swz_bytes<BM>(r, c), src);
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
            cp_async_cg_16_addr(smem_base_addr + strip_swz_bytes<BM>(r, c), src, valid ? 16 : 0);
        }
    }
}

template <int D, int NUM_THREADS>
__device__ __forceinline__ void load_sink_strip_cp_async(
    uint32_t smem_base_addr,
    const __nv_bfloat16* __restrict__ sk_ptr,
    int tid)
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
__device__ __forceinline__ void store_wg_out_coalesced_fast(
    uint32_t* smem_out_u32,
    float* sLSE_wg,
    const float o_acc[D / 8][4],
    float m0, float m1, float l0, float l1,
    float scale,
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
        srow0[col ^ swz0] = pack_bf16x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        srow1[col ^ swz1] = pack_bf16x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
    }

    if (tid_in_grp == 0) {
        sLSE_wg[r0] = fmaf(m0, scale, fast_log2(l0) * LN2);
        sLSE_wg[r1] = fmaf(m1, scale, fast_log2(l1) * LN2);
    }

    if (wg_bar_id == 1)      bar_sync<1, 128>();
    else if (wg_bar_id == 2) bar_sync<2, 128>();
    else if (wg_bar_id == 3) bar_sync<3, 128>();
    else                     bar_sync<4, 128>();

    // Coalesced LSE writeback (zero divmods for FIXED_GROUP==6!)
    if constexpr (FIXED_GROUP == 6) {
        if (tid_in_wg < 66) {
            int hr = tid_in_wg / 11;
            int k  = tid_in_wg - hr * 11;
            int q_base_wg = u_wg_start / 6;
            int hr_base   = u_wg_start - q_base_wg * 6;
            int r0_hr     = (hr >= hr_base) ? (hr - hr_base) : (hr + 6 - hr_base);
            int r         = r0_hr + k * 6;
            if (r < 64 && u_wg_start + r < max_u) {
                int q_loc = q_base_wg + ((hr < hr_base) ? 1 : 0) + k;
                lse[(size_t)(h_base + hr) * total_q + (qs + q_loc)] = sLSE_wg[r];
            }
        }
    } else {
        if (tid_in_wg < 64) {
            int u = u_wg_start + tid_in_wg;
            if (u < max_u) {
                int q_loc, hr;
                divmod_group<FIXED_GROUP>(u, fm_group, q_loc, hr);
                lse[(size_t)(h_base + hr) * total_q + (qs + q_loc)] = sLSE_wg[tid_in_wg];
            }
        }
    }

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
            st_global_cs_v4(&dst_row[c_u128], smem_u128[r * D_U128 + (c_u128 ^ (r & 7))]);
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
            if constexpr (BN == 16) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n16k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n16k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 32) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n32k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n32k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 48) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n48k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n48k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 64) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n64k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n64k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 80) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n80k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n80k16<1>(s_acc, desc_a, desc_b);
            } else if constexpr (BN == 96) {
                if (ds == 0 && ks == 0) wgmma_ss_m64n96k16<0>(s_acc, desc_a, desc_b);
                else                    wgmma_ss_m64n96k16<1>(s_acc, desc_a, desc_b);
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
    int g, int k_row_start)
{
    constexpr int D_STRIPS = D / 64;
    constexpr uint32_t STRIP_BYTES = (uint32_t)(BN * 128);
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        tma_load_3d(dst_addr + (uint32_t)ds * STRIP_BYTES, tma_desc, mbar_addr, ds * 64, g, k_row_start);
    }
}

// ============================================================================
// Device helpers for D=64 one-shot WG computation (0 spills!)
// ============================================================================

template <int N_VAL>
__device__ __forceinline__ void d64_qk_softmax_pv_first(
    float o_acc[8][4], float& m0, float& m1, float& l0, float& l1,
    float sink_s[4], uint32_t sQ_wg_addr, uint32_t sK_addr, uint32_t sV_addr,
    uint32_t mbar_v, bool& v_waited,
    int min_vis_wg, int lim0, int lim1, int tid_in_grp, float scale_log2)
{
    constexpr int NT = N_VAL / 8;
    constexpr int NP = N_VAL / 16;
    float s_acc[NT][4];
    wgmma_fence();
    issue_qk_wgmma<64, 64, N_VAL>(s_acc, sQ_wg_addr, sK_addr);
    wgmma_commit();
    wgmma_wait<1>();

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

    wgmma_wait<0>();

    if (N_VAL > min_vis_wg) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col0 = nt * 8 + tid_in_grp * 2;
            if (col0     > lim0) s_acc[nt][0] = -INFINITY;
            if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
            if (col0     > lim1) s_acc[nt][2] = -INFINITY;
            if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
        }
    }
    float m0_n = m0, m1_n = m1;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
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

    uint32_t p_reg[NP][4];
    float l0_t = 0.0f, l1_t = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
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
    issue_pv_d64_wgmma<N_VAL, 0>(o_acc, p_reg, sV_addr);
    wgmma_commit();
    wgmma_wait<0>();
}

template <int N_HI>
__device__ __forceinline__ void d64_qk_softmax_pv_hi(
    float o_acc[8][4], float& m0, float& m1, float& l0, float& l1,
    uint32_t sQ_wg_addr, uint32_t sK_hi_addr, uint32_t sV_hi_addr,
    int min_vis_wg, int lim0, int lim1, int tid_in_grp, float scale_log2)
{
    constexpr int NT = N_HI / 8;
    constexpr int NP = N_HI / 16;
    float s_hi[NT][4];
    wgmma_fence();
    issue_qk_wgmma<64, 64, N_HI>(s_hi, sQ_wg_addr, sK_hi_addr);
    wgmma_commit();
    wgmma_wait<0>();

    if (128 + N_HI > min_vis_wg) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int col0 = 128 + nt * 8 + tid_in_grp * 2;
            if (col0     > lim0) s_hi[nt][0] = -INFINITY;
            if (col0 + 1 > lim0) s_hi[nt][1] = -INFINITY;
            if (col0     > lim1) s_hi[nt][2] = -INFINITY;
            if (col0 + 1 > lim1) s_hi[nt][3] = -INFINITY;
        }
    }
    float m0_nn = m0, m1_nn = m1;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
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
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
            o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
        }
    }
    uint32_t p_hi[NP][4];
    float l0_tt = 0.0f, l1_tt = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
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
    issue_pv_d64_wgmma<N_HI, 1>(o_acc, p_hi, sV_hi_addr);
    wgmma_commit();
    wgmma_wait<0>();
}

// ============================================================================
// KERNEL A1 (D=64, Lk <= 256): 2-WG (256-thread, 2 CTAs/SM = 4 WGs/SM!) One-Shot!
//   - MAX_LK == 128 (s128_d64): CHUNK_TILES=6 -> 512 CTAs, 1x K/V TMA, fine N in {16,32,48,64,80,96,128}!
//   - MAX_LK == 256 (varlen_d64): CHUNK_TILES=6, reversed z (z=0 heavy hi-half FIRST, z=1 lo-half & L<=128 LAST!),
//     N_hi in {64, 80, 128} so L=193 uses m64n80k16! ZERO worklist overhead, ZERO spills!
//   - Parallel cycle-0 launch: sSink + sQ0 + tma_k64 K/V all fly together!
//   - Coalesced LSE + streaming st.global.cs.v4 Out!
// ============================================================================

template <int MAX_LK, int CHUNK_TILES, int FIXED_GROUP>
__global__ void __launch_bounds__(256, 2)
sink_fa3_d64_2wg_fast_kernel(
    const __grid_constant__ CUtensorMap tma_k64,
    const __grid_constant__ CUtensorMap tma_v64,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, FastDivmod fm_group, int num_chunks_max)
{
    constexpr int D = 64;
    constexpr int BM_WG = 64;
    constexpr int BM = 128;
    constexpr uint32_t WG_Q_BYTES = (uint32_t)(BM_WG * D * 2); // 8 KB
    constexpr uint32_t SINK_BYTES = 8u * D * 2u;               // 1 KB
    constexpr uint32_t KV_BYTES   = (uint32_t)(MAX_LK * D * 2);

    const int seq_id    = blockIdx.x;
    const int g         = blockIdx.y;
    // Reverse chunk order: heavy tail chunks (u >= 768 for L=191/193) launch FIRST!
    const int chunk_idx = num_chunks_max - 1 - blockIdx.z;

    const int group  = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d;
    const int h_base = g * group;

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;
    const int max_u = lq * group;
    const int u_chunk_start = chunk_idx * CHUNK_TILES * BM;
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
    const int n_kv_blks64 = (max_k_chunk < 0 || lk == 0) ? 0 : (max_k_chunk / 64 + 1);

    extern __shared__ uint4 smem[];
    const uint32_t smem_base   = smem_u32(smem);
    const uint32_t my_sQ0_addr = smem_base + (uint32_t)(wg_id * 2 * WG_Q_BYTES);
    const uint32_t my_sQ1_addr = my_sQ0_addr + WG_Q_BYTES;
    const uint32_t sSink_addr  = smem_base + 4u * WG_Q_BYTES;
    const uint32_t sK_addr     = sSink_addr + SINK_BYTES;
    const uint32_t sV_addr     = sK_addr + KV_BYTES;
    const uint32_t lse_off     = 4u * WG_Q_BYTES + SINK_BYTES + 2u * KV_BYTES;
    float* my_sLSE             = reinterpret_cast<float*>(reinterpret_cast<char*>(smem) + lse_off) + wg_id * 64;
    const uint32_t mbar_k      = smem_base + lse_off + 2u * 64u * 4u;
    const uint32_t mbar_v      = mbar_k + 8u;

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;
    __nv_bfloat16* out_seq_base    = out + ((size_t)qs * hq + h_base) * D;

    // Cycle-0 parallel launch: mbar_init + K/V TMA (tma_k64) + sSink + Q(ci=0) ALL at once!
    if (tid == 0) {
        mbar_init(mbar_k, 1);
        mbar_init(mbar_v, 1);
        fence_mbar_init();
        if (n_kv_blks64 > 0) {
            const uint32_t total_kv_bytes = (uint32_t)(n_kv_blks64 * 64 * 128);
            mbar_arrive_expect_tx(mbar_k, total_kv_bytes);
            for (int b = 0; b < n_kv_blks64; ++b) {
                tma_load_3d(sK_addr + (uint32_t)(b * 64 * 128), &tma_k64, mbar_k, 0, g, ks + b * 64);
            }
            mbar_arrive_expect_tx(mbar_v, total_kv_bytes);
            for (int b = 0; b < n_kv_blks64; ++b) {
                tma_load_3d(sV_addr + (uint32_t)(b * 64 * 128), &tma_v64, mbar_v, 0, g, ks + b * 64);
            }
        }
    }

    load_sink_strip_cp_async<D, 256>(sSink_addr, sk_ptr, tid);
    cp_async_commit(); // group 1: sSink

    const int u_wg0 = u_chunk_start + wg_id * BM_WG;
    if (u_wg0 < max_u) {
        load_q_gqa_strip_cp_async<D, BM_WG, 128, FIXED_GROUP>(my_sQ0_addr, q_seq_ptr, q_stride, u_wg0, max_u, fm_group, tid_in_wg);
    }
    cp_async_commit(); // group 2: sQ(ci=0)

    cp_async_wait<1>(); // wait ONLY for sSink!
    __syncthreads();

    if (u_wg0 >= max_u) return;

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;
    const int wg_bar_id = (wg_id == 0) ? 1 : 2;
    auto sync_wg = [&]() __attribute__((always_inline)) {
        if (wg_id == 0) bar_sync<1, 128>();
        else            bar_sync<2, 128>();
    };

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

        float o_acc[8][4];
        float m0, m1, l0, l1;

        if (vis_k_wg == 0) {
            wgmma_wait<0>();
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
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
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

            if (vis_k_wg <= 16) {
                d64_qk_softmax_pv_first<16>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                            mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
            } else if (vis_k_wg <= 32) {
                d64_qk_softmax_pv_first<32>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                            mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
            } else if (vis_k_wg <= 48) {
                d64_qk_softmax_pv_first<48>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                            mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
            } else if (vis_k_wg <= 64) {
                d64_qk_softmax_pv_first<64>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                            mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
            } else if (vis_k_wg <= 80) {
                d64_qk_softmax_pv_first<80>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                            mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
            } else if (vis_k_wg <= 96) {
                d64_qk_softmax_pv_first<96>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                            mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
            } else {
                d64_qk_softmax_pv_first<128>(o_acc, m0, m1, l0, l1, sink_s, sQ_wg_addr, sK_addr, sV_addr,
                                             mbar_v, v_waited, min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
                if constexpr (MAX_LK > 128) {
                    if (vis_k_wg > 128) {
                        int rem = vis_k_wg - 128;
                        if (rem <= 64) {
                            d64_qk_softmax_pv_hi<64>(o_acc, m0, m1, l0, l1, sQ_wg_addr,
                                                     sK_addr + 128u * 128u, sV_addr + 128u * 128u,
                                                     min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
                        } else if (rem <= 80) {
                            d64_qk_softmax_pv_hi<80>(o_acc, m0, m1, l0, l1, sQ_wg_addr,
                                                     sK_addr + 128u * 128u, sV_addr + 128u * 128u,
                                                     min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
                        } else {
                            d64_qk_softmax_pv_hi<128>(o_acc, m0, m1, l0, l1, sQ_wg_addr,
                                                      sK_addr + 128u * 128u, sV_addr + 128u * 128u,
                                                      min_vis_wg, lim0, lim1, tid_in_grp, scale_log2);
                        }
                    }
                }
            }
        }

        uint32_t* ep_smem = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(smem) + (sQ_wg_addr - smem_base));
        store_wg_out_coalesced_fast<D, FIXED_GROUP>(
            ep_smem, my_sLSE, o_acc, m0, m1, l0, l1, scale,
            out_seq_base, lse, qs, total_q, h_base, q_stride,
            u_wg_start, max_u, fm_group, tid_in_wg, wg_bar_id);
    }
}

// ============================================================================
// KERNEL A2 (D=64, Lk > 256 fallback): 1-WG TMA Streaming (4 blocks/SM)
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
    int total_q, int hq, int hkv, FastDivmod fm_group, int num_tiles_max)
{
    constexpr int D = 64;
    constexpr int BM = 64;
    constexpr int D_TILES = 8;
    constexpr int N_TILES = BN / 8;
    constexpr int N_PAIRS = BN / 16;
    constexpr uint32_t Q_BYTES       = (uint32_t)(BM * D * 2);
    constexpr uint32_t SINK_BYTES    = 8u * D * 2u;
    constexpr uint32_t KV_TILE_BYTES = (uint32_t)(BN * D * 2);

    const int seq_id  = blockIdx.x;
    const int g       = blockIdx.y;
    const int tile_id = num_tiles_max - 1 - blockIdx.z;

    const int group  = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d;
    const int h_base = g * group;

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;
    const int max_u = lq * group;
    const int u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id];
    const int ke = cu_seqlens_k[seq_id + 1];
    const int lk = ke - ks;

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;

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
    const uint32_t smem_base  = smem_u32(smem);
    const uint32_t sQ_addr    = smem_base;
    const uint32_t sSink_addr = sQ_addr + Q_BYTES;
    const uint32_t sK0_addr   = sSink_addr + SINK_BYTES;
    const uint32_t sV0_addr   = sK0_addr + 2u * KV_TILE_BYTES;
    float* sLSE               = reinterpret_cast<float*>(reinterpret_cast<char*>(smem) + (Q_BYTES + SINK_BYTES + 4u * KV_TILE_BYTES));
    const uint32_t mbar_k0    = smem_base + (Q_BYTES + SINK_BYTES + 4u * KV_TILE_BYTES + 256u);
    const uint32_t mbar_v0    = mbar_k0 + 16u;

    if (tid == 0) {
        mbar_init(mbar_k0, 1); mbar_init(mbar_k0 + 8u, 1);
        mbar_init(mbar_v0, 1); mbar_init(mbar_v0 + 8u, 1);
        fence_mbar_init();
    }
    __syncthreads();

    if (tid == 0 && n_kv_tiles > 0) {
        mbar_arrive_expect_tx(mbar_k0, KV_TILE_BYTES);
        issue_tma_kv_tile<D, BN>(sK0_addr, &tma_k, mbar_k0, g, ks);
        mbar_arrive_expect_tx(mbar_v0, KV_TILE_BYTES);
        issue_tma_kv_tile<D, BN>(sV0_addr, &tma_v, mbar_v0, g, ks);
        if (n_kv_tiles > 1) {
            mbar_arrive_expect_tx(mbar_k0 + 8u, KV_TILE_BYTES);
            issue_tma_kv_tile<D, BN>(sK0_addr + KV_TILE_BYTES, &tma_k, mbar_k0 + 8u, g, ks + BN);
        }
    }

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    load_q_gqa_strip_cp_async<D, BM, 128, FIXED_GROUP>(sQ_addr, q_seq_ptr, q_stride, u_start, max_u, fm_group, tid);
    load_sink_strip_cp_async<D, 128>(sSink_addr, sk_ptr, tid);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ks_i = 0; ks_i < 4; ++ks_i) {
        uint64_t desc_a = make_wgmma_desc_k(sQ_addr + (uint32_t)(ks_i * 32));
        uint64_t desc_b = make_wgmma_desc_k(sSink_addr + (uint32_t)(ks_i * 32));
        if (ks_i == 0) wgmma_ss_m64n8k16<0>(sink_s, desc_a, desc_b);
        else           wgmma_ss_m64n8k16<1>(sink_s, desc_a, desc_b);
    }
    wgmma_commit();
    wgmma_wait<0>();

    float m0 = fmaxf(sink_s[0], sink_s[1]);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    float m1 = fmaxf(sink_s[2], sink_s[3]);
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float m0_s = m0 * scale_log2, m1_s = m1 * scale_log2;
    float l0 = fast_exp2(fmaf(sink_s[0], scale_log2, -m0_s)) + fast_exp2(fmaf(sink_s[1], scale_log2, -m0_s));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    float l1 = fast_exp2(fmaf(sink_s[2], scale_log2, -m1_s)) + fast_exp2(fmaf(sink_s[3], scale_log2, -m1_s));
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    if (n_kv_tiles > 0) {
        const int u0 = u_start + warp_id * 16 + group_id;
        const int u1 = u0 + 8;
        int q0_loc, q1_loc, hr_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr_d);
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

        mbar_wait(mbar_k0, 0);
        float s_acc[N_TILES][4];
        wgmma_fence();
        issue_qk_wgmma<D, BM, BN>(s_acc, sQ_addr, sK0_addr);
        wgmma_commit();
        wgmma_wait<0>();

        if (0 >= n_full_tiles) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int col0 = nt * 8 + tid_in_grp * 2;
                if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
            }
        }
        float m0_n = m0, m1_n = m1;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1));
        m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
        m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1));
        m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
        float a0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
        float a1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
        m0 = m0_n; m1 = m1_n;
        float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;

        uint32_t p_reg[N_PAIRS][4];
        float l0_t = 0.0f, l1_t = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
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
        l0 = l0 * a0 + l0_t;
        l1 = l1 * a1 + l1_t;

        mbar_wait(mbar_v0, 0);
        if (tid == 0 && n_kv_tiles > 1) {
            mbar_arrive_expect_tx(mbar_v0 + 8u, KV_TILE_BYTES);
            issue_tma_kv_tile<D, BN>(sV0_addr + KV_TILE_BYTES, &tma_v, mbar_v0 + 8u, g, ks + BN);
        }

        for (int t = 0; t + 1 < n_kv_tiles; ++t) {
            int nxt = t + 1;
            int s_cur = t & 1;
            int s_nxt = nxt & 1;
            int ph_nxt = (nxt >> 1) & 1;

            mbar_wait(mbar_k0 + s_nxt * 8u, ph_nxt);
            __syncthreads();
            if (tid == 0 && t + 2 < n_kv_tiles) {
                mbar_arrive_expect_tx(mbar_k0 + s_cur * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sK0_addr + s_cur * KV_TILE_BYTES, &tma_k, mbar_k0 + s_cur * 8u, g, ks + (t + 2) * BN);
            }

            wgmma_fence();
            issue_qk_wgmma<D, BM, BN>(s_acc, sQ_addr, sK0_addr + s_nxt * KV_TILE_BYTES);
            wgmma_commit();
            issue_pv_d64_wgmma<BN>(o_acc, p_reg, sV0_addr + s_cur * KV_TILE_BYTES);
            wgmma_commit();
            wgmma_wait<1>();

            if (nxt >= n_full_tiles) {
                const int k_base = nxt * BN;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                    if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                    if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                    if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
                }
            }

            float m0_nn = m0, m1_nn = m1;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                m0_nn = fmaxf(m0_nn, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m1_nn = fmaxf(m1_nn, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 1));
            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 2));
            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 1));
            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 2));

            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
            float al0 = ch0 ? fast_exp2((m0 - m0_nn) * scale_log2) : 1.0f;
            float al1 = ch1 ? fast_exp2((m1 - m1_nn) * scale_log2) : 1.0f;
            m0 = m0_nn; m1 = m1_nn;
            float m0_s2 = m0 * scale_log2, m1_s2 = m1 * scale_log2;

            float l0_tt = 0.0f, l1_tt = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_s2));
                float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_s2));
                float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_s2));
                float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_s2));
                s_acc[nt][0] = p00; s_acc[nt][1] = p01; s_acc[nt][2] = p10; s_acc[nt][3] = p11;
                l0_tt += p00 + p01;
                l1_tt += p10 + p11;
            }
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1);
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
            l0 = l0 * al0 + l0_tt;
            l1 = l1 * al1 + l1_tt;

            wgmma_wait<0>();

            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
                    o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
                }
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                p_reg[nt / 2][0] = pack_bf16x2(s_acc[nt][0],     s_acc[nt][1]);
                p_reg[nt / 2][1] = pack_bf16x2(s_acc[nt][2],     s_acc[nt][3]);
                p_reg[nt / 2][2] = pack_bf16x2(s_acc[nt + 1][0], s_acc[nt + 1][1]);
                p_reg[nt / 2][3] = pack_bf16x2(s_acc[nt + 1][2], s_acc[nt + 1][3]);
            }

            mbar_wait(mbar_v0 + s_nxt * 8u, ph_nxt);
            __syncthreads();
            if (tid == 0 && t + 2 < n_kv_tiles) {
                mbar_arrive_expect_tx(mbar_v0 + s_cur * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sV0_addr + s_cur * KV_TILE_BYTES, &tma_v, mbar_v0 + s_cur * 8u, g, ks + (t + 2) * BN);
            }
        }

        int s_last = (n_kv_tiles - 1) & 1;
        wgmma_fence();
        issue_pv_d64_wgmma<BN>(o_acc, p_reg, sV0_addr + s_last * KV_TILE_BYTES);
        wgmma_commit();
        wgmma_wait<0>();
    }

    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_base) * D;
    store_wg_out_coalesced_fast<D, FIXED_GROUP>(
        reinterpret_cast<uint32_t*>(smem), sLSE, o_acc, m0, m1, l0, l1, scale,
        out_seq_base, lse, qs, total_q, h_base, q_stride,
        u_start, max_u, fm_group, tid, 1);
}

// ============================================================================
// KERNEL B (D=128 & D=256): Zero-Spill FA3 Concurrent 2-WG + Intra-WG Overlap!
//   - D=128: BN=128, 3K + 3V TMA stages (226 KB), 0 spills
//   - D=256: BN=64,  3K + 2V TMA stages (sSink overlapped in sV[1] -> 224 KB!), 0 spills
//   - Split full-tile loop (ZERO causal branch!) vs diagonal masked loop!
//   - Intra-WG QK(t+1) + PV(t) overlap via wgmma_wait<1>() (Softmax overlaps PV!)
//   - Per-WG private sQ_wg reused for epilogue (ZERO inter-WG epilogue sync!)
//   - Coalesced LSE + streaming st.global.cs.v4.u32 Out + cp.async.cg Q!
// ============================================================================

template <int D, int BN, int K_STAGES, int V_STAGES, int FIXED_GROUP, bool OVERLAP_SINK>
__global__ void __launch_bounds__(384)
sink_fa3_ws_concurrent_opt_kernel(
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, FastDivmod fm_group,
    int num_tiles_max, int swz_tiles)
{
    constexpr int BM = 128;
    constexpr int BM_WG = 64;
    constexpr int D_STRIPS = D / 64;
    constexpr int D_TILES  = D / 8;
    constexpr int N_TILES  = BN / 8;
    constexpr int N_PAIRS  = BN / 16;
    constexpr uint32_t WG_Q_BYTES       = (uint32_t)(BM_WG * D * 2);
    constexpr uint32_t Q_BYTES          = 2u * WG_Q_BYTES;
    constexpr uint32_t SINK_BYTES       = OVERLAP_SINK ? 0u : (uint32_t)(8 * D * 2);
    constexpr uint32_t KV_TILE_BYTES    = (uint32_t)(BN * D * 2);
    constexpr uint32_t WG_Q_STRIP_BYTES = (uint32_t)(BM_WG * 128);
    constexpr uint32_t SINK_STRIP_BYTES = 8u * 128u;

    int seq_id, g, tile_id;
    if (swz_tiles > 0) {
        seq_id = 0;
        g = blockIdx.y;
        int tile_grp_rev = (gridDim.z - 1) - blockIdx.z;
        tile_id = tile_grp_rev * swz_tiles + (swz_tiles - 1 - blockIdx.x);
        if (tile_id >= num_tiles_max) return;
    } else {
        seq_id  = blockIdx.x;
        g       = blockIdx.y;
        tile_id = num_tiles_max - 1 - blockIdx.z;
    }

    const int group  = (FIXED_GROUP > 0) ? FIXED_GROUP : (int)fm_group.d;
    const int h_base = g * group;

    const int qs = cu_seqlens_q[seq_id];
    const int qe = cu_seqlens_q[seq_id + 1];
    const int lq = qe - qs;
    const int max_u = lq * group;
    const int u_start = tile_id * BM;
    if (u_start >= max_u) return;

    const int ks = cu_seqlens_k[seq_id];
    const int ke = cu_seqlens_k[seq_id + 1];
    const int lk = ke - ks;

    const int tid   = threadIdx.x;
    const int wg_id = tid >> 7;

    const int u_valid = min(BM, max_u - u_start);
    const int u_last = u_start + u_valid - 1;
    int q_first, dummy_r, q_last;
    divmod_group<FIXED_GROUP>(u_start, fm_group, q_first, dummy_r);
    divmod_group<FIXED_GROUP>(u_last, fm_group, q_last, dummy_r);

    const int causal_offset = lk - lq;
    const int max_k_vis = min(lk - 1, q_last + causal_offset);
    const int n_kv_tiles = (max_k_vis < 0 || lk == 0) ? 0 : (max_k_vis / BN + 1);
    const int min_vis_count = min(lk, q_first + causal_offset + 1);
    const int n_full_tiles = (min_vis_count <= 0) ? 0 : min(n_kv_tiles, min_vis_count / BN);

    extern __shared__ uint4 smem[];
    const uint32_t smem_base  = smem_u32(smem);
    const uint32_t sQ0_addr   = smem_base;
    const uint32_t sQ1_addr   = sQ0_addr + WG_Q_BYTES;
    const uint32_t sK0_addr   = sQ1_addr + WG_Q_BYTES + SINK_BYTES;
    const uint32_t sV0_addr   = sK0_addr + (uint32_t)(K_STAGES * KV_TILE_BYTES);
    const uint32_t sSink_addr = OVERLAP_SINK ? (sV0_addr + KV_TILE_BYTES) : (sQ1_addr + WG_Q_BYTES);
    const uint32_t meta_off   = Q_BYTES + SINK_BYTES + (uint32_t)((K_STAGES + V_STAGES) * KV_TILE_BYTES);
    float* sLSE_base          = reinterpret_cast<float*>(reinterpret_cast<char*>(smem) + meta_off);
    const uint32_t mbar_kf0   = smem_base + meta_off + 512u;
    const uint32_t mbar_vf0   = mbar_kf0 + (uint32_t)(K_STAGES * 8);
    const uint32_t mbar_ke0   = mbar_vf0 + (uint32_t)(V_STAGES * 8);
    const uint32_t mbar_ve0   = mbar_ke0 + (uint32_t)(K_STAGES * 8);
    const uint32_t mbar_sink_done = mbar_ve0 + (uint32_t)(V_STAGES * 8);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < K_STAGES; ++s) {
            mbar_init(mbar_kf0 + s * 8u, 1);
            mbar_init(mbar_ke0 + s * 8u, 8);
        }
        #pragma unroll
        for (int s = 0; s < V_STAGES; ++s) {
            mbar_init(mbar_vf0 + s * 8u, 1);
            mbar_init(mbar_ve0 + s * 8u, 8);
        }
        if constexpr (OVERLAP_SINK) {
            mbar_init(mbar_sink_done, 8);
        }
        fence_mbar_init();
    }
    __syncthreads();

    // PRODUCER WARPGROUP (wg_id == 2): K leads V by 1 full stage!
    if (wg_id == 2) {
        warpgroup_reg_dealloc<40>();
        if (tid == 256 && n_kv_tiles > 0) {
            int ks_idx = 0, vs_idx = 0;
            mbar_arrive_expect_tx(mbar_kf0, KV_TILE_BYTES);
            issue_tma_kv_tile<D, BN>(sK0_addr, &tma_k, mbar_kf0, g, ks);
            ks_idx = (1 < K_STAGES) ? 1 : 0;

            for (int t = 0; t < n_kv_tiles; ++t) {
                if (t + 1 < n_kv_tiles) {
                    if (t + 1 >= K_STAGES) {
                        int wait_kp = ((t + 1 - K_STAGES) / K_STAGES) & 1;
                        mbar_wait(mbar_ke0 + ks_idx * 8u, wait_kp);
                    }
                    mbar_arrive_expect_tx(mbar_kf0 + ks_idx * 8u, KV_TILE_BYTES);
                    issue_tma_kv_tile<D, BN>(sK0_addr + ks_idx * KV_TILE_BYTES, &tma_k, mbar_kf0 + ks_idx * 8u, g, ks + (t + 1) * BN);
                    ks_idx++;
                    if (ks_idx == K_STAGES) ks_idx = 0;
                }

                if constexpr (OVERLAP_SINK) {
                    if (t == 1) mbar_wait(mbar_sink_done, 0);
                }
                if (t >= V_STAGES) {
                    int wait_vp = ((t - V_STAGES) / V_STAGES) & 1;
                    mbar_wait(mbar_ve0 + vs_idx * 8u, wait_vp);
                }
                mbar_arrive_expect_tx(mbar_vf0 + vs_idx * 8u, KV_TILE_BYTES);
                issue_tma_kv_tile<D, BN>(sV0_addr + vs_idx * KV_TILE_BYTES, &tma_v, mbar_vf0 + vs_idx * 8u, g, ks + t * BN);
                vs_idx++;
                if (vs_idx == V_STAGES) vs_idx = 0;
            }
        }
        return;
    }

    // CONSUMER WARPGROUPS (wg_id == 0, 1): CONCURRENT + INTRA-WG OVERLAP!
    warpgroup_reg_alloc<232>();

    const int tid_in_wg  = tid & 127;
    const int warp_in_wg = tid_in_wg >> 5;
    const int lane       = tid_in_wg & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const uint32_t sQ_wg_addr = (wg_id == 0) ? sQ0_addr : sQ1_addr;
    float* my_sLSE = sLSE_base + wg_id * 64;

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    const int u_wg_start = u_start + wg_id * 64;
    load_q_gqa_strip_cp_async<D, BM_WG, 128, FIXED_GROUP>(sQ_wg_addr, q_seq_ptr, q_stride, u_wg_start, max_u, fm_group, tid_in_wg);
    load_sink_strip_cp_async<D, 256>(sSink_addr, sk_ptr, tid);
    cp_async_commit();
    cp_async_wait<0>();
    bar_sync<5, 256>();

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s  = sQ_wg_addr + (uint32_t)ds * WG_Q_STRIP_BYTES;
        uint32_t sk_s = sSink_addr + (uint32_t)ds * SINK_STRIP_BYTES;
        #pragma unroll
        for (int ks_i = 0; ks_i < 4; ++ks_i) {
            uint64_t desc_a = make_wgmma_desc_k(q_s  + (uint32_t)(ks_i * 32));
            uint64_t desc_b = make_wgmma_desc_k(sk_s + (uint32_t)(ks_i * 32));
            if (ds == 0 && ks_i == 0) wgmma_ss_m64n8k16<0>(sink_s, desc_a, desc_b);
            else                      wgmma_ss_m64n8k16<1>(sink_s, desc_a, desc_b);
        }
    }
    wgmma_commit();
    wgmma_wait<0>();
    if constexpr (OVERLAP_SINK) {
        if (lane == 0) mbar_arrive(mbar_sink_done);
    }

    float m0 = fmaxf(sink_s[0], sink_s[1]);
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    float m1 = fmaxf(sink_s[2], sink_s[3]);
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

    float m0_s = m0 * scale_log2, m1_s = m1 * scale_log2;
    float l0 = fast_exp2(fmaf(sink_s[0], scale_log2, -m0_s)) + fast_exp2(fmaf(sink_s[1], scale_log2, -m0_s));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    float l1 = fast_exp2(fmaf(sink_s[2], scale_log2, -m1_s)) + fast_exp2(fmaf(sink_s[3], scale_log2, -m1_s));
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int u0 = u_wg_start + warp_in_wg * 16 + group_id;
    const int u1 = u0 + 8;

    if (n_kv_tiles > 0) {
        int q0_loc, q1_loc, hr0_d, hr1_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0_d);
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

        mbar_wait(mbar_kf0, 0);
        float s_acc[N_TILES][4];
        wgmma_fence();
        issue_qk_wgmma<D, BM_WG, BN>(s_acc, sQ_wg_addr, sK0_addr);
        wgmma_commit();
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(mbar_ke0);

        if (0 >= n_full_tiles) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int col0 = nt * 8 + tid_in_grp * 2;
                if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
            }
        }
        float m0_n = m0, m1_n = m1;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            m0_n = fmaxf(m0_n, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m1_n = fmaxf(m1_n, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 1));
        m0_n = fmaxf(m0_n, __shfl_xor_sync(0xffffffff, m0_n, 2));
        m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 1));
        m1_n = fmaxf(m1_n, __shfl_xor_sync(0xffffffff, m1_n, 2));
        float a0 = (m0_n > m0) ? fast_exp2((m0 - m0_n) * scale_log2) : 1.0f;
        float a1 = (m1_n > m1) ? fast_exp2((m1 - m1_n) * scale_log2) : 1.0f;
        m0 = m0_n; m1 = m1_n;
        float m0_sc = m0 * scale_log2, m1_sc = m1 * scale_log2;

        uint32_t p_reg[N_PAIRS][4];
        float l0_t = 0.0f, l1_t = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < N_TILES; nt += 2) {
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
        l0 = l0 * a0 + l0_t;
        l1 = l1 * a1 + l1_t;

        int k_nxt_s = (1 < K_STAGES) ? 1 : 0;
        int k_nxt_p = (1 < K_STAGES) ? 0 : 1;
        int v_cur_s = 0;
        int v_cur_p = 0;

        auto step_body = [&](int nxt, bool do_mask) __attribute__((always_inline)) {
            mbar_wait(mbar_kf0 + k_nxt_s * 8u, k_nxt_p);
            mbar_wait(mbar_vf0 + v_cur_s * 8u, v_cur_p);

            wgmma_fence();
            issue_qk_wgmma<D, BM_WG, BN>(s_acc, sQ_wg_addr, sK0_addr + k_nxt_s * KV_TILE_BYTES);
            wgmma_commit(); // Group 1: S[t+1]
            issue_pv_bf16_wgmma<D, BN>(o_acc, p_reg, sV0_addr + v_cur_s * KV_TILE_BYTES);
            wgmma_commit(); // Group 2: O += P[t] @ V[t]

            // Wait S[t+1] -> Softmax(t+1) overlaps PV(t) inside EACH WG!
            wgmma_wait<1>();
            if (lane == 0) mbar_arrive(mbar_ke0 + k_nxt_s * 8u);

            if (do_mask) {
                const int k_base = nxt * BN;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int col0 = k_base + nt * 8 + tid_in_grp * 2;
                    if (col0     > lim0) s_acc[nt][0] = -INFINITY;
                    if (col0 + 1 > lim0) s_acc[nt][1] = -INFINITY;
                    if (col0     > lim1) s_acc[nt][2] = -INFINITY;
                    if (col0 + 1 > lim1) s_acc[nt][3] = -INFINITY;
                }
            }

            float m0_nn = m0, m1_nn = m1;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                m0_nn = fmaxf(m0_nn, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m1_nn = fmaxf(m1_nn, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 1));
            m0_nn = fmaxf(m0_nn, __shfl_xor_sync(0xffffffff, m0_nn, 2));
            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 1));
            m1_nn = fmaxf(m1_nn, __shfl_xor_sync(0xffffffff, m1_nn, 2));

            bool ch0 = (m0_nn > m0), ch1 = (m1_nn > m1);
            float al0 = ch0 ? fast_exp2((m0 - m0_nn) * scale_log2) : 1.0f;
            float al1 = ch1 ? fast_exp2((m1 - m1_nn) * scale_log2) : 1.0f;
            m0 = m0_nn; m1 = m1_nn;
            float m0_s2 = m0 * scale_log2, m1_s2 = m1 * scale_log2;

            float l0_tt = 0.0f, l1_tt = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_s2));
                float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_s2));
                float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_s2));
                float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_s2));
                s_acc[nt][0] = p00; s_acc[nt][1] = p01; s_acc[nt][2] = p10; s_acc[nt][3] = p11;
                l0_tt += p00 + p01;
                l1_tt += p10 + p11;
            }
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1);
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
            l0 = l0 * al0 + l0_tt;
            l1 = l1 * al1 + l1_tt;

            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(mbar_ve0 + v_cur_s * 8u);

            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
                    o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
                }
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                p_reg[nt / 2][0] = pack_bf16x2(s_acc[nt][0],     s_acc[nt][1]);
                p_reg[nt / 2][1] = pack_bf16x2(s_acc[nt][2],     s_acc[nt][3]);
                p_reg[nt / 2][2] = pack_bf16x2(s_acc[nt + 1][0], s_acc[nt + 1][1]);
                p_reg[nt / 2][3] = pack_bf16x2(s_acc[nt + 1][2], s_acc[nt + 1][3]);
            }

            k_nxt_s++;
            if (k_nxt_s == K_STAGES) { k_nxt_s = 0; k_nxt_p ^= 1; }
            v_cur_s++;
            if (v_cur_s == V_STAGES) { v_cur_s = 0; v_cur_p ^= 1; }
        };

        // Loop 1: Full unmasked tiles (ZERO causal branch!)
        const int full_end = max(0, min(n_kv_tiles - 1, n_full_tiles - 1));
        for (int t = 0; t < full_end; ++t) {
            step_body(t + 1, false);
        }
        // Loop 2: Diagonal masked tiles
        for (int t = full_end; t + 1 < n_kv_tiles; ++t) {
            step_body(t + 1, true);
        }

        mbar_wait(mbar_vf0 + v_cur_s * 8u, v_cur_p);
        wgmma_fence();
        issue_pv_bf16_wgmma<D, BN>(o_acc, p_reg, sV0_addr + v_cur_s * KV_TILE_BYTES);
        wgmma_commit();
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(mbar_ve0 + v_cur_s * 8u);
    }

    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_base) * D;
    uint32_t* ep_smem = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(smem) + (sQ_wg_addr - smem_base));
    const int wg_bar_id = (wg_id == 0) ? 3 : 4;
    store_wg_out_coalesced_fast<D, FIXED_GROUP>(
        ep_smem, my_sLSE, o_acc, m0, m1, l0, l1, scale,
        out_seq_base, lse, qs, total_q, h_base, q_stride,
        u_wg_start, max_u, fm_group, tid_in_wg, wg_bar_id);
}

// ============================================================================
// Host TMA Descriptor Builder & Cache
// ============================================================================

using PFN_cuTensorMapEncodeTiled = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
    const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static PFN_cuTensorMapEncodeTiled get_tma_encode_fn() {
    static PFN_cuTensorMapEncodeTiled fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult st;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn),
                                cudaEnableDefault, &st);
    }
    return fn;
}

static inline void build_tma_kv(
    CUtensorMap& desc, const void* ptr, int total_k, int hkv, int d, int bn)
{
    auto fn = get_tma_encode_fn();
    uint64_t safe_k = (total_k > 0) ? (uint64_t)total_k : 1ULL;
    cuuint64_t globalDim[3]     = { (cuuint64_t)d, (cuuint64_t)hkv, safe_k };
    cuuint64_t globalStrides[2] = { (cuuint64_t)d * 2ULL, (cuuint64_t)hkv * (cuuint64_t)d * 2ULL };
    cuuint32_t boxDim[3]        = { 64u, 1u, (cuuint32_t)bn };
    cuuint32_t elemStrides[3]   = { 1u, 1u, 1u };
    fn(&desc, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr),
       globalDim, globalStrides, boxDim, elemStrides,
       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

struct TmaCacheEntry {
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    int total_k = -1, hkv = -1, d = -1, bn = -1;
    CUtensorMap tma_k{}, tma_v{};
};

static inline void get_cached_tma_kv(
    CUtensorMap& out_k, CUtensorMap& out_v,
    const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* fallback_ptr,
    int total_k, int hkv, int d, int bn)
{
    const void* kp = (total_k > 0) ? (const void*)k : (const void*)fallback_ptr;
    const void* vp = (total_k > 0) ? (const void*)v : (const void*)fallback_ptr;
    static TmaCacheEntry cache[8];
    static int next_slot = 0;
    for (int i = 0; i < 8; ++i) {
        if (cache[i].k_ptr == kp && cache[i].v_ptr == vp &&
            cache[i].total_k == total_k && cache[i].hkv == hkv &&
            cache[i].d == d && cache[i].bn == bn) {
            out_k = cache[i].tma_k;
            out_v = cache[i].tma_v;
            return;
        }
    }
    TmaCacheEntry& e = cache[next_slot & 7];
    next_slot++;
    e.k_ptr = kp; e.v_ptr = vp;
    e.total_k = total_k; e.hkv = hkv; e.d = d; e.bn = bn;
    build_tma_kv(e.tma_k, kp, total_k, hkv, d, bn);
    build_tma_kv(e.tma_v, vp, total_k, hkv, d, bn);
    out_k = e.tma_k;
    out_v = e.tma_v;
}

template <int MAX_LK, int CHUNK_TILES, int FIXED_GROUP>
static void launch_d64_2wg_fast(
    const CUtensorMap& tma_k64, const CUtensorMap& tma_v64,
    const __nv_bfloat16* q, const __nv_bfloat16* sk,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_q_tiles = (max_seqlen_q * group + 127) / 128;
    if (num_q_tiles == 0) return;
    int num_chunks_max = (num_q_tiles + CHUNK_TILES - 1) / CHUNK_TILES;
    size_t smem_bytes = (size_t)(2 * 128 + 8 + 2 * MAX_LK) * 64 * 2 + 2 * 64 * 4 + 64;
    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(sink_fa3_d64_2wg_fast_kernel<MAX_LK, CHUNK_TILES, FIXED_GROUP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        attr_set = true;
    }
    FastDivmod fm = make_fast_divmod(group);
    sink_fa3_d64_2wg_fast_kernel<MAX_LK, CHUNK_TILES, FIXED_GROUP><<<dim3(batch, hkv, num_chunks_max), 256, smem_bytes>>>(
        tma_k64, tma_v64, q, sk, cu_q, cu_k, out, lse, total_q, hq, hkv, fm, num_chunks_max);
}

template <int BN, int FIXED_GROUP>
static void launch_d64_streaming(
    const CUtensorMap& tma_k, const CUtensorMap& tma_v,
    const __nv_bfloat16* q, const __nv_bfloat16* sk,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_tiles_max = (max_seqlen_q * group + 63) / 64;
    if (num_tiles_max == 0) return;
    size_t smem_bytes = (size_t)(64 + 8 + 4 * BN) * 64 * 2 + 256 + 64;
    FastDivmod fm = make_fast_divmod(group);
    sink_fa3_tma_d64_streaming_kernel<BN, FIXED_GROUP><<<dim3(batch, hkv, num_tiles_max), 128, smem_bytes>>>(
        tma_k, tma_v, q, sk, cu_q, cu_k, out, lse, total_q, hq, hkv, fm, num_tiles_max);
}

template <int D, int BN, int K_STAGES, int V_STAGES, int FIXED_GROUP, bool OVERLAP_SINK>
static void launch_ws_concurrent_opt(
    const CUtensorMap& tma_k, const CUtensorMap& tma_v,
    const __nv_bfloat16* q, const __nv_bfloat16* sk,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_tiles_max = (max_seqlen_q * group + 127) / 128;
    if (num_tiles_max == 0) return;

    size_t sink_b = OVERLAP_SINK ? 0 : (size_t)8 * D * 2;
    size_t smem_bytes = (size_t)128 * D * 2 + sink_b + (size_t)(K_STAGES + V_STAGES) * BN * D * 2 + 512 + (size_t)((K_STAGES + V_STAGES) * 16 + 64);
    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(sink_fa3_ws_concurrent_opt_kernel<D, BN, K_STAGES, V_STAGES, FIXED_GROUP, OVERLAP_SINK>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        attr_set = true;
    }
    FastDivmod fm = make_fast_divmod(group);
    int swz_tiles = 0;
    dim3 grid;
    if (batch == 1 && num_tiles_max >= 16) {
        swz_tiles = 8;
        int num_grps = (num_tiles_max + swz_tiles - 1) / swz_tiles;
        grid = dim3(swz_tiles, hkv, num_grps);
    } else {
        grid = dim3(batch, hkv, num_tiles_max);
    }
    sink_fa3_ws_concurrent_opt_kernel<D, BN, K_STAGES, V_STAGES, FIXED_GROUP, OVERLAP_SINK><<<grid, 384, smem_bytes>>>(
        tma_k, tma_v, q, sk, cu_q, cu_k, out, lse,
        total_q, hq, hkv, fm, num_tiles_max, swz_tiles);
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
            get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 64);
            if (group == 6) launch_d64_2wg_fast<128, 6, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_2wg_fast<128, 6, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else if (max_seqlen_k <= 256) {
            get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 64);
            if (group == 6) launch_d64_2wg_fast<256, 6, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_2wg_fast<256, 6, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else {
            get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 64);
            if (group == 6) launch_d64_streaming<64, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_streaming<64, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        }
    } else if (d == 128) {
        get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 128, 128);
        if (group == 6) launch_ws_concurrent_opt<128, 128, 3, 3, 6, false>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        else            launch_ws_concurrent_opt<128, 128, 3, 3, 0, false>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 256) {
        get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 256, 64);
        if (group == 6) launch_ws_concurrent_opt<256, 64, 3, 2, 6, true>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        else            launch_ws_concurrent_opt<256, 64, 3, 2, 0, true>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
