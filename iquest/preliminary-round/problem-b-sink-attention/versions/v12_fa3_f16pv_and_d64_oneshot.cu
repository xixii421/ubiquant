#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <stdint.h>
#include <math.h>

namespace {

static constexpr float LOG2E = 1.44269504088896340736f;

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

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf) {
    __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bf);
    float2 f2 = __bfloat1622float2(b2);
    f2.x = fminf(fmaxf(f2.x, -65504.0f), 65504.0f);
    f2.y = fminf(fmaxf(f2.y, -65504.0f), 65504.0f);
    __half2 h2 = __float22half2_rn(f2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void add_f16x2_to_f32(float& a, float& b, uint32_t h_u32) {
    __half2 h2 = *reinterpret_cast<const __half2*>(&h_u32);
    float2 f2 = __half22float2(h2);
    a += f2.x;
    b += f2.y;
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

// ============================================================================
// Hopper sm_90a TMA, Mbarrier, Named Barrier, and Register Reallocation Helpers
// ============================================================================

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
// Hopper sm_90a Wide WGMMA Helpers (BF16->F32 & F16->F16)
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

// FP16-input FP16-accumulate WGMMA m64n128k16 (RS mode, tnspB=1)!
// Output: 32 x uint32_t (each holds 2 FP16 values: d[dt*2+0]=row0, d[dt*2+1]=row1).
template <int SCALE_D>
__device__ __forceinline__ void wgmma_rs_m64n128k16_f16_tnspB(
    uint32_t d[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n"
        "}\n"
        : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
          "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
          "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(SCALE_D)
    );
}

// ============================================================================
// Cooperative Q / Sink Load + ZERO-BANK-CONFLICT Coalesced 128-bit Epilogue!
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

// ZERO-BANK-CONFLICT 128-bit (uint4) SMEM-staged Output Epilogue!
// Swizzles 16B chunks by (r & 7) so all 8 group_ids write distinct SMEM banks!
template <int D, int FIXED_GROUP>
__device__ __forceinline__ void store_wg_out_coalesced(
    uint32_t* smem_out_u32,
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
        int u0 = u_wg_start + r0;
        if (u0 < max_u) {
            int q0_loc, hr0;
            divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0);
            lse[(size_t)(h_base + hr0) * total_q + (qs + q0_loc)] = m0 * scale + logf(l0);
        }
        int u1 = u_wg_start + r1;
        if (u1 < max_u) {
            int q1_loc, hr1;
            divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1);
            lse[(size_t)(h_base + hr1) * total_q + (qs + q1_loc)] = m1 * scale + logf(l1);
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

template <int BN>
__device__ __forceinline__ void issue_pv_d256_bf16_wgmma(
    float o_acc[32][4], const uint32_t p_reg[BN / 16][4], uint32_t sV_addr)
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
        uint64_t desc_v0 = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
        uint64_t desc_v1 = make_wgmma_desc_v_mn<BN>(sV_addr + 2u * V_STRIP_BYTES + k_off);
        wgmma_rs_m64n128k16_f32_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[0]),  pa0, pa1, pa2, pa3, desc_v0);
        wgmma_rs_m64n128k16_f32_tnspB(reinterpret_cast<float(&)[16][4]>(o_acc[16]), pa0, pa1, pa2, pa3, desc_v1);
    }
}

template <int D, int BN>
__device__ __forceinline__ void issue_pv_f16_wgmma(
    uint32_t pv_h[D / 4], const uint32_t p_reg[BN / 16][4], uint32_t sV_addr)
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
            if (nt_pair == 0) wgmma_rs_m64n128k16_f16_tnspB<0>(pv_h, pa0, pa1, pa2, pa3, desc_v);
            else              wgmma_rs_m64n128k16_f16_tnspB<1>(pv_h, pa0, pa1, pa2, pa3, desc_v);
        } else {
            uint64_t desc_v0 = make_wgmma_desc_v_mn<BN>(sV_addr + k_off);
            uint64_t desc_v1 = make_wgmma_desc_v_mn<BN>(sV_addr + 2u * V_STRIP_BYTES + k_off);
            if (nt_pair == 0) {
                wgmma_rs_m64n128k16_f16_tnspB<0>(&pv_h[0],  pa0, pa1, pa2, pa3, desc_v0);
                wgmma_rs_m64n128k16_f16_tnspB<0>(&pv_h[32], pa0, pa1, pa2, pa3, desc_v1);
            } else {
                wgmma_rs_m64n128k16_f16_tnspB<1>(&pv_h[0],  pa0, pa1, pa2, pa3, desc_v0);
                wgmma_rs_m64n128k16_f16_tnspB<1>(&pv_h[32], pa0, pa1, pa2, pa3, desc_v1);
            }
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
// KERNEL A1 (D=64, Lk <= 256): ONE-SHOT WIDE m64n128k16 + OVERLAPPED SINK!
//   - For vis_k_wg <= 32:  1x m64n32k16  (zero loop!)
//   - For vis_k_wg <= 64:  1x m64n64k16  (zero loop!)
//   - For vis_k_wg <= 128: 1x m64n128k16 (zero loop! Covers ALL of s128_d64!)
//   - For vis_k_wg > 128:  1x m64n128k16 + 1x tail (64 or 32), overlapped!
//   - Sink m64n8k16 overlapped with QK!
//   - Zero-bank-conflict 128-bit coalesced SMEM epilogue!
// ============================================================================

template <int MAX_LK, int CHUNK_TILES, int FIXED_GROUP>
__global__ void __launch_bounds__(256, 2)
sink_fa3_d64_oneshot_kernel(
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
    constexpr int BM = 128;
    constexpr int D_TILES = 8;
    constexpr uint32_t Q_TILE_BYTES = BM * D * 2;
    constexpr uint32_t SINK_BYTES   = 8 * D * 2;
    constexpr uint32_t KV_BYTES     = MAX_LK * D * 2;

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
    const uint32_t sQ0_addr   = smem_base;
    const uint32_t sQ1_addr   = sQ0_addr + Q_TILE_BYTES;
    const uint32_t sSink_addr = sQ1_addr + Q_TILE_BYTES;
    const uint32_t sK_addr    = sSink_addr + SINK_BYTES;
    const uint32_t sV_addr    = sK_addr + KV_BYTES;
    const uint32_t mbar_k     = sV_addr + KV_BYTES;
    const uint32_t mbar_v     = mbar_k + 8u;

    if (tid == 0) {
        mbar_init(mbar_k, 1);
        mbar_init(mbar_v, 1);
        fence_mbar_init();
    }
    __syncthreads();

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;
    __nv_bfloat16* out_seq_base    = out + ((size_t)qs * hq + h_base) * D;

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

    // Load sSink + sQ0 (ring slot 0)
    load_sink_strip_cp_async<D, 256>(sSink_addr, sk_ptr, tid);
    load_q_gqa_strip_cp_async<D, BM, 256, FIXED_GROUP>(sQ0_addr, q_seq_ptr, q_stride, u_chunk_start, max_u, fm_group, tid);
    cp_async_commit();

    if (CHUNK_TILES > 1 && u_chunk_start + BM < max_u) {
        load_q_gqa_strip_cp_async<D, BM, 256, FIXED_GROUP>(sQ1_addr, q_seq_ptr, q_stride, u_chunk_start + BM, max_u, fm_group, tid);
    }
    cp_async_commit();

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;
    const int wg_bar_id = (wg_id == 0) ? 1 : 2;

    bool kv_waited = false;
    bool v_waited  = false;

    for (int ci = 0; ci < CHUNK_TILES; ++ci) {
        const int u_tile_start = u_chunk_start + ci * BM;
        if (u_tile_start >= max_u) break;

        if (ci == 0) {
            cp_async_wait<1>();
            __syncthreads();
        } else {
            // Wait for current ring slot Q to finish loading; prefetch ci+1 into the OTHER slot!
            cp_async_wait<0>();
            __syncthreads();
            if (ci + 1 < CHUNK_TILES && u_tile_start + BM < max_u) {
                uint32_t next_q_addr = ((ci + 1) & 1) ? sQ1_addr : sQ0_addr;
                load_q_gqa_strip_cp_async<D, BM, 256, FIXED_GROUP>(next_q_addr, q_seq_ptr, q_stride, u_tile_start + BM, max_u, fm_group, tid);
                cp_async_commit();
            }
        }

        const int u_wg_start = u_tile_start + wg_id * 64;
        if (u_wg_start < max_u) {
            const uint32_t sQ_tile_addr = (ci & 1) ? sQ1_addr : sQ0_addr;
            const uint32_t sQ_wg_addr   = sQ_tile_addr + (uint32_t)(wg_id * 64 * 128);

            const int u_wg_valid = min(64, max_u - u_wg_start);
            int q_wg_first, q_wg_last;
            divmod_group<FIXED_GROUP>(u_wg_start, fm_group, q_wg_first, dummy_r);
            divmod_group<FIXED_GROUP>(u_wg_start + u_wg_valid - 1, fm_group, q_wg_last, dummy_r);

            const int max_k_wg   = min(lk - 1, q_wg_last + causal_offset);
            const int vis_k_wg   = (max_k_wg < 0 || lk == 0) ? 0 : (max_k_wg + 1);
            const int min_vis_wg = max(0, min(lk, q_wg_first + causal_offset + 1));

            // 1. Issue sink m64n8k16 first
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
                if (!kv_waited) {
                    mbar_wait(mbar_k, 0);
                    kv_waited = true;
                }

                const int u0 = u_wg_start + warp_in_wg * 16 + group_id;
                const int u1 = u0 + 8;
                int q0_loc, q1_loc, hr_d;
                divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr_d);
                divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr_d);
                const int lim0 = min(lk - 1, q0_loc + causal_offset);
                const int lim1 = min(lk - 1, q1_loc + causal_offset);

                if (vis_k_wg <= 32) {
                    // ONE-SHOT BN=32 (overlaps sink WGMMA + sink reduction with QK!)
                    float s_acc[4][4];
                    wgmma_fence();
                    issue_qk_wgmma<D, BM, 32>(s_acc, sQ_wg_addr, sK_addr);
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
                    // ONE-SHOT BN=64
                    float s_acc[8][4];
                    wgmma_fence();
                    issue_qk_wgmma<D, BM, 64>(s_acc, sQ_wg_addr, sK_addr);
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
                    // FULL-WIDTH m64n128k16 FOR FIRST 128 KEYS (ZERO LOOP FOR s128_d64!)
                    float s_acc[16][4];
                    wgmma_fence();
                    issue_qk_wgmma<D, BM, 128>(s_acc, sQ_wg_addr, sK_addr);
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

                    if constexpr (MAX_LK > 128) {
                        wgmma_fence();
                        issue_pv_d64_wgmma<128, 0>(o_acc, p_reg, sV_addr);
                        wgmma_commit();
                        wgmma_wait<0>();

                        if (vis_k_wg > 128) {
                            int rem = vis_k_wg - 128;
                            if (rem <= 64) {
                                float s_hi[8][4];
                                wgmma_fence();
                                issue_qk_wgmma<D, BM, 64>(s_hi, sQ_wg_addr, sK_addr + 128u * 128u);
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
                                issue_qk_wgmma<D, BM, 128>(s_hi2, sQ_wg_addr, sK_addr + 128u * 128u);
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
                    } else {
                        wgmma_fence();
                        issue_pv_d64_wgmma<128, 0>(o_acc, p_reg, sV_addr);
                        wgmma_commit();
                        wgmma_wait<0>();
                    }
                }
            }

            uint32_t* sOut_wg = reinterpret_cast<uint32_t*>(
                reinterpret_cast<char*>(smem) + ((ci & 1) * Q_TILE_BYTES) + (wg_id * 64 * 128));
            store_wg_out_coalesced<D, FIXED_GROUP>(
                sOut_wg, o_acc, m0, m1, l0, l1, scale,
                out_seq_base, lse, qs, total_q, h_base, q_stride,
                u_wg_start, max_u, fm_group, tid_in_wg, wg_bar_id);
        }
    }
}

// ============================================================================
// KERNEL A2 (D=64, Lk > 256 fallback): Streaming 3D TMA + Zero-Bank-Conflict Epilogue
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
    constexpr int D = 64;
    constexpr int BM = 64;
    constexpr int D_TILES = 8;
    constexpr int N_TILES = BN / 8;
    constexpr int N_PAIRS = BN / 16;
    constexpr int NUM_STAGES = 2;
    constexpr uint32_t Q_BYTES       = BM * D * 2;
    constexpr uint32_t SINK_BYTES    = 8 * D * 2;
    constexpr uint32_t KV_TILE_BYTES = BN * D * 2;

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

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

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

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    extern __shared__ uint4 smem[];
    const uint32_t smem_base  = smem_u32(smem);
    const uint32_t sQ_addr    = smem_base;
    const uint32_t sSink_addr = sQ_addr + Q_BYTES;
    const uint32_t sK0_addr   = sSink_addr + SINK_BYTES;
    const uint32_t sV0_addr   = sK0_addr + NUM_STAGES * KV_TILE_BYTES;
    const uint32_t mbar_base  = sV0_addr + NUM_STAGES * KV_TILE_BYTES;
    const uint32_t mbar_k0 = mbar_base;
    const uint32_t mbar_v0 = mbar_base + NUM_STAGES * 8u;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(mbar_k0 + s * 8u, 1);
            mbar_init(mbar_v0 + s * 8u, 1);
        }
        fence_mbar_init();
    }
    __syncthreads();

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    load_q_gqa_strip_cp_async<D, BM, 128, FIXED_GROUP>(sQ_addr, q_seq_ptr, q_stride, u_start, max_u, fm_group, tid);
    load_sink_strip_cp_async<D, 128>(sSink_addr, sk_ptr, tid);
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
        uint64_t desc_a = make_wgmma_desc_k(sQ_addr    + (uint32_t)(ks_i * 32));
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

    const int u0 = u_start + warp_id * 16 + group_id;
    const int u1 = u0 + 8;

    if (n_kv_tiles > 0) {
        int q0_loc, q1_loc, hr0_d, hr1_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0_d);
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

        mbar_wait(mbar_k0, 0);
        if (tid == 0 && n_kv_tiles > 1) {
            mbar_arrive_expect_tx(mbar_k0 + 8u, KV_TILE_BYTES);
            issue_tma_kv_tile<D, BN>(sK0_addr + KV_TILE_BYTES, &tma_k, mbar_k0 + 8u, g, ks + BN);
        }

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
    store_wg_out_coalesced<D, FIXED_GROUP>(
        reinterpret_cast<uint32_t*>(smem), o_acc, m0, m1, l0, l1, scale,
        out_seq_base, lse, qs, total_q, h_base, q_stride,
        u_start, max_u, fm_group, tid, 1);
}

// ============================================================================
// KERNEL B (D=128 & D=256): FA3 Warp-Specialized Ping-Pong with:
//   - Q @ K^T: BF16 -> FP32 (100% exact LSE!)
//   - Producer WG converts sV in-place BF16 -> FP16 (128 threads, 100% overlapped!)
//   - P @ V:   wgmma.m64n128k16.f16.f16.f16 (FP16 accum per tile -> FP32 running o_acc!)
//   - Zero-bank-conflict 128-bit coalesced SMEM epilogue!
// ============================================================================

template <int D, int BN, int NUM_STAGES, int FIXED_GROUP, bool USE_F16_PV>
__global__ void __launch_bounds__(384)
sink_fa3_ws_f16pv_kernel(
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
    constexpr int D_STRIPS = D / 64;
    constexpr int D_TILES  = D / 8;
    constexpr int N_TILES  = BN / 8;
    constexpr int N_PAIRS  = BN / 16;
    constexpr uint32_t Q_BYTES          = (uint32_t)(BM * D * 2);
    constexpr uint32_t SINK_BYTES       = (uint32_t)(8 * D * 2);
    constexpr uint32_t KV_TILE_BYTES    = (uint32_t)(BN * D * 2);
    constexpr uint32_t KV_TILE_U32      = KV_TILE_BYTES / 4;
    constexpr uint32_t Q_STRIP_BYTES    = (uint32_t)(BM * 128);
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
    const uint32_t sQ_addr    = smem_base;
    const uint32_t sSink_addr = sQ_addr + Q_BYTES;
    const uint32_t sK0_addr   = sSink_addr + SINK_BYTES;
    const uint32_t sV0_addr   = sK0_addr + (uint32_t)(NUM_STAGES * KV_TILE_BYTES);
    const uint32_t mbar_base  = sV0_addr + (uint32_t)(NUM_STAGES * KV_TILE_BYTES);
    // 5 arrays of NUM_STAGES mbarriers:
    //   kf: TMA K full (count=1)
    //   vt: TMA V raw BF16 full (count=1)
    //   vr: V converted to FP16 ready for consumers (count=128 Producer threads)
    //   ke: K empty (count=8 consumer warps)
    //   ve: V empty (count=8 consumer warps)
    const uint32_t mbar_kf0 = mbar_base;
    const uint32_t mbar_vt0 = mbar_kf0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_vr0 = mbar_vt0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_ke0 = mbar_vr0 + (uint32_t)(NUM_STAGES * 8);
    const uint32_t mbar_ve0 = mbar_ke0 + (uint32_t)(NUM_STAGES * 8);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NUM_STAGES; ++s) {
            mbar_init(mbar_kf0 + s * 8u, 1);
            mbar_init(mbar_vt0 + s * 8u, 1);
            if constexpr (USE_F16_PV) mbar_init(mbar_vr0 + s * 8u, 96);
            mbar_init(mbar_ke0 + s * 8u, 8);
            mbar_init(mbar_ve0 + s * 8u, 8);
        }
        fence_mbar_init();
    }
    __syncthreads();

    // ========================================================================
    // PRODUCER WARPGROUP (wg_id == 2):
    //   - Warp 0 (prod_tid == 0):    Dedicated 3D TMA loop for K & V!
    //   - Warps 1..3 (96 threads):   Dedicated in-place BF16->FP16 converter (if USE_F16_PV)!
    // ========================================================================
    if (wg_id == 2) {
        warpgroup_reg_dealloc<40>();
        const int prod_tid = tid - 256;
        if (n_kv_tiles > 0) {
            if (prod_tid < 32) {
                if (prod_tid == 0) {
                    int stage = 0;
                    for (int t = 0; t < n_kv_tiles; ++t) {
                        if (t >= NUM_STAGES) {
                            int wait_phase = ((t - NUM_STAGES) / NUM_STAGES) & 1;
                            mbar_wait(mbar_ke0 + stage * 8u, wait_phase);
                        }
                        mbar_arrive_expect_tx(mbar_kf0 + stage * 8u, KV_TILE_BYTES);
                        issue_tma_kv_tile<D, BN>(sK0_addr + stage * KV_TILE_BYTES, &tma_k, mbar_kf0 + stage * 8u, g, ks + t * BN);

                        if (t >= NUM_STAGES) {
                            int wait_phase = ((t - NUM_STAGES) / NUM_STAGES) & 1;
                            mbar_wait(mbar_ve0 + stage * 8u, wait_phase);
                        }
                        mbar_arrive_expect_tx(mbar_vt0 + stage * 8u, KV_TILE_BYTES);
                        issue_tma_kv_tile<D, BN>(sV0_addr + stage * KV_TILE_BYTES, &tma_v, mbar_vt0 + stage * 8u, g, ks + t * BN);

                        stage++;
                        if (stage == NUM_STAGES) stage = 0;
                    }
                }
            } else if constexpr (USE_F16_PV) {
                const int cvt_tid = prod_tid - 32; // 0..95
                uint32_t* sV0_u32 = reinterpret_cast<uint32_t*>(
                    reinterpret_cast<char*>(smem) + Q_BYTES + SINK_BYTES + NUM_STAGES * KV_TILE_BYTES);
                int stage = 0;
                int vt_phase = 0;
                for (int t = 0; t < n_kv_tiles; ++t) {
                    mbar_wait(mbar_vt0 + stage * 8u, vt_phase);
                    uint32_t* sv_stage = sV0_u32 + stage * KV_TILE_U32;
                    #pragma unroll 4
                    for (uint32_t i = (uint32_t)cvt_tid; i < KV_TILE_U32; i += 96u) {
                        sv_stage[i] = bf16x2_to_f16x2(sv_stage[i]);
                    }
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    mbar_arrive(mbar_vr0 + stage * 8u);

                    stage++;
                    if (stage == NUM_STAGES) {
                        stage = 0;
                        vt_phase ^= 1;
                    }
                }
            }
        }
        return;
    }

    // ========================================================================
    // CONSUMER WARPGROUPS (wg_id == 0, 1): 232 Regs + FP16-Accum P@V Ping-Pong!
    // ========================================================================
    warpgroup_reg_alloc<232>();

    const int q_stride = hq * D;
    const __nv_bfloat16* q_seq_ptr = q + ((size_t)qs * hq + h_base) * D;
    const __nv_bfloat16* sk_ptr    = sink_key + ((size_t)g * 8) * D;

    load_q_gqa_strip_cp_async<D, BM, 256, FIXED_GROUP>(sQ_addr, q_seq_ptr, q_stride, u_start, max_u, fm_group, tid);
    load_sink_strip_cp_async<D, 256>(sSink_addr, sk_ptr, tid);
    cp_async_commit();
    cp_async_wait<0>();
    bar_sync<5, 256>();

    const int tid_in_wg  = tid & 127;
    const int warp_in_wg = tid_in_wg >> 5;
    const int lane       = tid_in_wg & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const uint32_t sQ_wg_addr = sQ_addr + (uint32_t)(wg_id * 64 * 128);

    const float scale = rsqrtf((float)D);
    const float scale_log2 = scale * LOG2E;

    float sink_s[4];
    wgmma_fence();
    #pragma unroll
    for (int ds = 0; ds < D_STRIPS; ++ds) {
        uint32_t q_s  = sQ_wg_addr + (uint32_t)ds * Q_STRIP_BYTES;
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

    const int u_wg_start = u_start + wg_id * 64;
    const int u0 = u_wg_start + warp_in_wg * 16 + group_id;
    const int u1 = u0 + 8;

    if (n_kv_tiles > 0) {
        int q0_loc, q1_loc, hr0_d, hr1_d;
        divmod_group<FIXED_GROUP>(u0, fm_group, q0_loc, hr0_d);
        divmod_group<FIXED_GROUP>(u1, fm_group, q1_loc, hr1_d);
        const int lim0 = min(lk - 1, q0_loc + causal_offset);
        const int lim1 = min(lk - 1, q1_loc + causal_offset);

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

        float s_acc[N_TILES][4];
        wgmma_fence();
        issue_qk_wgmma<D, BM, BN>(s_acc, sQ_wg_addr, sK0_addr);
        wgmma_commit();
        arrive_other_bar();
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
            if constexpr (USE_F16_PV) {
                p_reg[nt / 2][0] = pack_f16x2(p00, p01);
                p_reg[nt / 2][1] = pack_f16x2(p10, p11);
                p_reg[nt / 2][2] = pack_f16x2(q00, q01);
                p_reg[nt / 2][3] = pack_f16x2(q10, q11);
            } else {
                p_reg[nt / 2][0] = pack_bf16x2(p00, p01);
                p_reg[nt / 2][1] = pack_bf16x2(p10, p11);
                p_reg[nt / 2][2] = pack_bf16x2(q00, q01);
                p_reg[nt / 2][3] = pack_bf16x2(q10, q11);
            }
        }
        l0_t += __shfl_xor_sync(0xffffffff, l0_t, 1);
        l0_t += __shfl_xor_sync(0xffffffff, l0_t, 2);
        l1_t += __shfl_xor_sync(0xffffffff, l1_t, 1);
        l1_t += __shfl_xor_sync(0xffffffff, l1_t, 2);
        l0 = l0 * a0 + l0_t;
        l1 = l1 * a1 + l1_t;

        uint32_t pv_h[USE_F16_PV ? (D / 4) : 1];
        const uint32_t mbar_vready0 = USE_F16_PV ? mbar_vr0 : mbar_vt0;

        // ---- STEADY-STATE FA3 PING-PONG LOOP ----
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

            mbar_wait(mbar_vready0 + cur_stage * 8u, cur_phase);
            mbar_wait(mbar_kf0 + nxt_stage * 8u, nxt_phase);

            wgmma_fence();
            if constexpr (USE_F16_PV) {
                issue_pv_f16_wgmma<D, BN>(pv_h, p_reg, sV0_addr + cur_stage * KV_TILE_BYTES);
            } else {
                issue_pv_d256_bf16_wgmma<BN>(reinterpret_cast<float(&)[32][4]>(o_acc), p_reg, sV0_addr + cur_stage * KV_TILE_BYTES);
            }
            wgmma_commit();
            issue_qk_wgmma<D, BM, BN>(s_acc, sQ_wg_addr, sK0_addr + nxt_stage * KV_TILE_BYTES);
            wgmma_commit();

            wgmma_wait<1>();
            if (lane == 0) mbar_arrive(mbar_ve0 + cur_stage * 8u);
            arrive_other_bar();

            if constexpr (USE_F16_PV) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    add_f16x2_to_f32(o_acc[dt][0], o_acc[dt][1], pv_h[dt * 2 + 0]);
                    add_f16x2_to_f32(o_acc[dt][2], o_acc[dt][3], pv_h[dt * 2 + 1]);
                }
            }

            wgmma_wait<0>();
            if (lane == 0) mbar_arrive(mbar_ke0 + nxt_stage * 8u);

            int nxt = t + 1;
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

            if (__any_sync(0xffffffff, ch0 || ch1)) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    o_acc[dt][0] *= al0; o_acc[dt][1] *= al0;
                    o_acc[dt][2] *= al1; o_acc[dt][3] *= al1;
                }
            }

            float l0_tt = 0.0f, l1_tt = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; nt += 2) {
                float p00 = fast_exp2(fmaf(s_acc[nt][0], scale_log2, -m0_s2));
                float p01 = fast_exp2(fmaf(s_acc[nt][1], scale_log2, -m0_s2));
                float p10 = fast_exp2(fmaf(s_acc[nt][2], scale_log2, -m1_s2));
                float p11 = fast_exp2(fmaf(s_acc[nt][3], scale_log2, -m1_s2));
                float q00 = fast_exp2(fmaf(s_acc[nt + 1][0], scale_log2, -m0_s2));
                float q01 = fast_exp2(fmaf(s_acc[nt + 1][1], scale_log2, -m0_s2));
                float q10 = fast_exp2(fmaf(s_acc[nt + 1][2], scale_log2, -m1_s2));
                float q11 = fast_exp2(fmaf(s_acc[nt + 1][3], scale_log2, -m1_s2));
                l0_tt += (p00 + p01) + (q00 + q01);
                l1_tt += (p10 + p11) + (q10 + q11);
                if constexpr (USE_F16_PV) {
                    p_reg[nt / 2][0] = pack_f16x2(p00, p01);
                    p_reg[nt / 2][1] = pack_f16x2(p10, p11);
                    p_reg[nt / 2][2] = pack_f16x2(q00, q01);
                    p_reg[nt / 2][3] = pack_f16x2(q10, q11);
                } else {
                    p_reg[nt / 2][0] = pack_bf16x2(p00, p01);
                    p_reg[nt / 2][1] = pack_bf16x2(p10, p11);
                    p_reg[nt / 2][2] = pack_bf16x2(q00, q01);
                    p_reg[nt / 2][3] = pack_bf16x2(q10, q11);
                }
            }
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 1);
            l0_tt += __shfl_xor_sync(0xffffffff, l0_tt, 2);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 1);
            l1_tt += __shfl_xor_sync(0xffffffff, l1_tt, 2);
            l0 = l0 * al0 + l0_tt;
            l1 = l1 * al1 + l1_tt;

            stage = nxt_stage;
            full_phase = nxt_phase;
        }

        // ---- EPILOGUE: Final P[last] @ V[last] ----
        sync_my_bar();
        mbar_wait(mbar_vready0 + stage * 8u, full_phase);
        wgmma_fence();
        if constexpr (USE_F16_PV) {
            issue_pv_f16_wgmma<D, BN>(pv_h, p_reg, sV0_addr + stage * KV_TILE_BYTES);
        } else {
            issue_pv_d256_bf16_wgmma<BN>(reinterpret_cast<float(&)[32][4]>(o_acc), p_reg, sV0_addr + stage * KV_TILE_BYTES);
        }
        wgmma_commit();
        if (wg_id == 0) {
            bar_arrive<2, 256>();
        }
        wgmma_wait<0>();
        if (lane == 0) mbar_arrive(mbar_ve0 + stage * 8u);
        if constexpr (USE_F16_PV) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                add_f16x2_to_f32(o_acc[dt][0], o_acc[dt][1], pv_h[dt * 2 + 0]);
                add_f16x2_to_f32(o_acc[dt][2], o_acc[dt][3], pv_h[dt * 2 + 1]);
            }
        }
    }

    bar_sync<5, 256>();

    __nv_bfloat16* out_seq_base = out + ((size_t)qs * hq + h_base) * D;
    uint32_t* sOut_wg = reinterpret_cast<uint32_t*>(
        reinterpret_cast<char*>(smem) + (size_t)wg_id * (64 * D * 2));
    store_wg_out_coalesced<D, FIXED_GROUP>(
        sOut_wg, o_acc, m0, m1, l0, l1, scale,
        out_seq_base, lse, qs, total_q, h_base, q_stride,
        u_wg_start, max_u, fm_group, tid_in_wg, (wg_id == 0) ? 3 : 4);
}

// ============================================================================
// Host TMA Descriptor Builder (Zero -lcuda link dependency, cached across calls)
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

static void build_tma_kv_3d(
    CUtensorMap& desc, const void* ptr, int total_k, int hkv, int d, int bn)
{
    cuuint64_t globalDim[3]     = { (cuuint64_t)d, (cuuint64_t)hkv, (cuuint64_t)(total_k > 0 ? total_k : 1) };
    cuuint64_t globalStrides[2] = { (cuuint64_t)(d * 2), (cuuint64_t)((size_t)hkv * d * 2) };
    cuuint32_t boxDim[3]        = { 64u, 1u, (cuuint32_t)bn };
    cuuint32_t elemStrides[3]   = { 1u, 1u, 1u };
    get_encode_tiled_fn()(
        &desc,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        3,
        const_cast<void*>(ptr),
        globalDim,
        globalStrides,
        boxDim,
        elemStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

struct TmaCache {
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    int total_k = -1, hkv = -1, d = -1, bn = -1;
    CUtensorMap tma_k{};
    CUtensorMap tma_v{};
};

static void get_cached_tma_kv(
    CUtensorMap& out_k, CUtensorMap& out_v,
    const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* fallback_ptr,
    int total_k, int hkv, int d, int bn)
{
    static TmaCache cache;
    const void* kp = (total_k > 0 && k) ? (const void*)k : (const void*)fallback_ptr;
    const void* vp = (total_k > 0 && v) ? (const void*)v : (const void*)fallback_ptr;
    if (cache.k_ptr != kp || cache.v_ptr != vp ||
        cache.total_k != total_k || cache.hkv != hkv || cache.d != d || cache.bn != bn)
    {
        build_tma_kv_3d(cache.tma_k, kp, total_k, hkv, d, bn);
        build_tma_kv_3d(cache.tma_v, vp, total_k, hkv, d, bn);
        cache.k_ptr = kp; cache.v_ptr = vp;
        cache.total_k = total_k; cache.hkv = hkv; cache.d = d; cache.bn = bn;
    }
    out_k = cache.tma_k;
    out_v = cache.tma_v;
}

template <int MAX_LK, int CHUNK_TILES, int FIXED_GROUP>
static void launch_d64_oneshot(
    const CUtensorMap& tma_k32, const CUtensorMap& tma_v32,
    const __nv_bfloat16* q, const __nv_bfloat16* sink_key,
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
        cudaFuncSetAttribute(
            sink_fa3_d64_oneshot_kernel<MAX_LK, CHUNK_TILES, FIXED_GROUP>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        attr_set = true;
    }

    FastDivmod fm_group = make_fast_divmod(group);
    dim3 grid(batch, hkv, num_chunks_max);
    sink_fa3_d64_oneshot_kernel<MAX_LK, CHUNK_TILES, FIXED_GROUP><<<grid, 256, smem_bytes>>>(
        tma_k32, tma_v32, q, sink_key, cu_q, cu_k, out, lse,
        total_q, hq, hkv, fm_group, num_chunks_max);
}

template <int BN, int FIXED_GROUP>
static void launch_d64_streaming(
    const CUtensorMap& tma_k, const CUtensorMap& tma_v,
    const __nv_bfloat16* q, const __nv_bfloat16* sink_key,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_tiles_max = (max_seqlen_q * group + 63) / 64;
    if (num_tiles_max == 0) return;

    size_t smem_bytes = (size_t)(64 + 8 + 4 * BN) * 64 * 2 + 64;
    FastDivmod fm_group = make_fast_divmod(group);
    dim3 grid(batch, hkv, num_tiles_max);
    sink_fa3_tma_d64_streaming_kernel<BN, FIXED_GROUP><<<grid, 128, smem_bytes>>>(
        tma_k, tma_v, q, sink_key, cu_q, cu_k, out, lse,
        total_q, hq, hkv, fm_group, num_tiles_max);
}

template <int D, int BN, int NUM_STAGES, int FIXED_GROUP, bool USE_F16_PV>
static void launch_ws_f16pv(
    const CUtensorMap& tma_k, const CUtensorMap& tma_v,
    const __nv_bfloat16* q, const __nv_bfloat16* sink_key,
    const int* cu_q, const int* cu_k, __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_seqlen_q)
{
    int group = hq / hkv;
    int num_tiles_max = (max_seqlen_q * group + 127) / 128;
    if (num_tiles_max == 0) return;

    size_t smem_bytes = (size_t)(128 + 8 + 2 * NUM_STAGES * BN) * D * 2 + (size_t)(NUM_STAGES * 40 + 64);

    static bool attr_set = false;
    if (!attr_set && smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            sink_fa3_ws_f16pv_kernel<D, BN, NUM_STAGES, FIXED_GROUP, USE_F16_PV>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        attr_set = true;
    }

    FastDivmod fm_group = make_fast_divmod(group);
    dim3 grid;
    int swz_tiles = 0;
    if (batch == 1 && num_tiles_max >= 16) {
        swz_tiles = 8;
        int num_grps = (num_tiles_max + swz_tiles - 1) / swz_tiles;
        grid = dim3(swz_tiles, hkv, num_grps);
    } else {
        grid = dim3(batch, hkv, num_tiles_max);
    }
    sink_fa3_ws_f16pv_kernel<D, BN, NUM_STAGES, FIXED_GROUP, USE_F16_PV><<<grid, 384, smem_bytes>>>(
        tma_k, tma_v, q, sink_key, cu_q, cu_k, out, lse,
        total_q, hq, hkv, fm_group, num_tiles_max, swz_tiles);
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
            get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 32);
            if (group == 6) launch_d64_oneshot<128, 3, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_oneshot<128, 3, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else if (max_seqlen_k <= 256) {
            get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 32);
            if (group == 6) launch_d64_oneshot<256, 2, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_oneshot<256, 2, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        } else {
            get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 64, 64);
            if (group == 6) launch_d64_streaming<64, 6>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else            launch_d64_streaming<64, 0>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        }
    } else if (d == 128) {
        get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 128, 128);
        if (group == 6) launch_ws_f16pv<128, 128, 2, 6, true>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        else            launch_ws_f16pv<128, 128, 2, 0, true>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else if (d == 256) {
        get_cached_tma_kv(tma_k, tma_v, k, v, sink_key, total_k, hkv, 256, 64);
        if (group == 6) launch_ws_f16pv<256, 64, 2, 6, false>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        else            launch_ws_f16pv<256, 64, 2, 0, false>(tma_k, tma_v, q, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
