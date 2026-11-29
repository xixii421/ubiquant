#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern "C" void solution(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* wd,
    const __nv_bfloat16* p,
    const __nv_bfloat16* u,
    const int* cu_seqlens,
    __nv_bfloat16* dp,
    __nv_bfloat16* du,
    int m, int h, int i, int e);

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st = (call);                                            \
        if (st != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, \
                    (int)st);                                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ============================================================================
// Exact FP64 Reference (runs on GPU using cuBLAS DGEMM + FP64 SwiGLU kernel)
// ============================================================================
__global__ void bf16_to_f64_kernel(const __nv_bfloat16* src, double* dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = (double)__bfloat162float(src[idx]);
}

__global__ void swiglu_bwd_f64_ref_kernel(
    const double* D,
    const __nv_bfloat16* p,
    const __nv_bfloat16* u,
    __nv_bfloat16* dp,
    __nv_bfloat16* du,
    size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double d_val = D[idx];
    double p_val = (double)__bfloat162float(p[idx]);
    double u_val = (double)__bfloat162float(u[idx]);
    double s;
    if (p_val >= 0.0) {
        double ez = exp(-p_val);
        s = 1.0 / (1.0 + ez);
    } else {
        double ez = exp(p_val);
        s = ez / (1.0 + ez);
    }
    double v = p_val * s;
    double d_swish = s + v * (1.0 - s);
    double dp_val = d_val * u_val * d_swish;
    double du_val = d_val * v;
    dp[idx] = __double2bfloat16(dp_val);
    du[idx] = __double2bfloat16(du_val);
}

// Direct FP64 reference kernel for small/medium cases (no cuBLAS needed)
__global__ void grouped_gemm_swiglu_f64_direct(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* wd,
    const __nv_bfloat16* p,
    const __nv_bfloat16* u,
    const int* cu_seqlens,
    __nv_bfloat16* dp,
    __nv_bfloat16* du,
    int m, int h, int i_dim, int e) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m || col >= i_dim) return;

    // Find expert via binary search
    int lo_e = 0, hi_e = e - 1;
    while (lo_e < hi_e) {
        int mid = (lo_e + hi_e) >> 1;
        if (cu_seqlens[mid + 1] <= row) lo_e = mid + 1;
        else hi_e = mid;
    }
    int exp_id = lo_e;
    const __nv_bfloat16* dy_row = dy + (size_t)row * h;
    const __nv_bfloat16* wd_row = wd + ((size_t)exp_id * i_dim + col) * h;

    double acc = 0.0;
    for (int k = 0; k < h; ++k) {
        acc += (double)__bfloat162float(dy_row[k]) * (double)__bfloat162float(wd_row[k]);
    }

    size_t out_idx = (size_t)row * i_dim + col;
    double p_val = (double)__bfloat162float(p[out_idx]);
    double u_val = (double)__bfloat162float(u[out_idx]);
    double s;
    if (p_val >= 0.0) {
        double ez = exp(-p_val);
        s = 1.0 / (1.0 + ez);
    } else {
        double ez = exp(p_val);
        s = ez / (1.0 + ez);
    }
    double v = p_val * s;
    double d_swish = s + v * (1.0 - s);
    dp[out_idx] = __double2bfloat16(acc * u_val * d_swish);
    du[out_idx] = __double2bfloat16(acc * v);
}

void compute_fp64_reference(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_dy,
    const __nv_bfloat16* d_wd,
    const __nv_bfloat16* d_p,
    const __nv_bfloat16* d_u,
    const std::vector<int>& h_cu,
    const int* d_cu,
    __nv_bfloat16* d_dp_ref,
    __nv_bfloat16* d_du_ref,
    int m, int h, int i_dim, int e) {
    if (m == 0 || h == 0 || i_dim == 0 || e == 0) return;

    if ((int64_t)m * i_dim <= 4LL * 1024 * 1024) {
        dim3 block(16, 16);
        dim3 grid((i_dim + 15) / 16, (m + 15) / 16);
        grouped_gemm_swiglu_f64_direct<<<grid, block>>>(
            d_dy, d_wd, d_p, d_u, d_cu, d_dp_ref, d_du_ref, m, h, i_dim, e);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Use cuBLAS DGEMM per expert for large M
    double *d_dy64 = nullptr, *d_wd64 = nullptr, *d_D64 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dy64, (size_t)m * h * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_wd64, (size_t)e * i_dim * h * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_D64, (size_t)m * i_dim * sizeof(double)));

    size_t n_dy = (size_t)m * h;
    size_t n_wd = (size_t)e * i_dim * h;
    size_t n_out = (size_t)m * i_dim;
    bf16_to_f64_kernel<<<(n_dy + 255) / 256, 256>>>(d_dy, d_dy64, n_dy);
    bf16_to_f64_kernel<<<(n_wd + 255) / 256, 256>>>(d_wd, d_wd64, n_wd);

    double alpha = 1.0, beta = 0.0;
    for (int ex = 0; ex < e; ++ex) {
        int lo = h_cu[ex], hi = h_cu[ex + 1];
        int len = hi - lo;
        if (len <= 0) continue;
        // Row-major D[len, I] = dy[len, H] @ wd[I, H]^T
        // Col-major: D^T[I, len] = wd^T^T[I, H] @ dy^T[H, len]
        //   wd[I, H] row-major == wd_cm[H, I] col-major -> op(A)=T gives [I, H]
        //   dy[len, H] row-major == dy_cm[H, len] col-major -> op(B)=N gives [H, len]
        CUBLAS_CHECK(cublasDgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            i_dim, len, h,
            &alpha,
            d_wd64 + (size_t)ex * i_dim * h, h,
            d_dy64 + (size_t)lo * h, h,
            &beta,
            d_D64 + (size_t)lo * i_dim, i_dim));
    }
    swiglu_bwd_f64_ref_kernel<<<(n_out + 255) / 256, 256>>>(
        d_D64, d_p, d_u, d_dp_ref, d_du_ref, n_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_dy64));
    CUDA_CHECK(cudaFree(d_wd64));
    CUDA_CHECK(cudaFree(d_D64));
}

// ============================================================================
// Unfused cuBLAS BF16 + FP32 SwiGLU Baseline (for speed reference)
// ============================================================================
__global__ void swiglu_bwd_f32_epilogue(
    const float* __restrict__ D,
    const __nv_bfloat16* __restrict__ p,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ dp,
    __nv_bfloat16* __restrict__ du,
    size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float d_val = D[idx];
    float p_val = __bfloat162float(p[idx]);
    float u_val = __bfloat162float(u[idx]);
    float s = 1.0f / (1.0f + __expf(-p_val));
    float v = p_val * s;
    float d_swish = fmaf(v, 1.0f - s, s);
    dp[idx] = __float2bfloat16_rn(d_val * (u_val * d_swish));
    du[idx] = __float2bfloat16_rn(d_val * v);
}

void run_cublas_unfused_baseline(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_dy,
    const __nv_bfloat16* d_wd,
    const __nv_bfloat16* d_p,
    const __nv_bfloat16* d_u,
    const std::vector<int>& h_cu,
    float* d_D_tmp,
    __nv_bfloat16* d_dp,
    __nv_bfloat16* d_du,
    int m, int h, int i_dim, int e) {
    float alpha = 1.0f, beta = 0.0f;
    for (int ex = 0; ex < e; ++ex) {
        int lo = h_cu[ex], hi = h_cu[ex + 1];
        int len = hi - lo;
        if (len <= 0) continue;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            i_dim, len, h,
            &alpha,
            d_wd + (size_t)ex * i_dim * h, CUDA_R_16BF, h,
            d_dy + (size_t)lo * h, CUDA_R_16BF, h,
            &beta,
            d_D_tmp + (size_t)lo * i_dim, CUDA_R_32F, i_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    size_t n = (size_t)m * i_dim;
    swiglu_bwd_f32_epilogue<<<(n + 255) / 256, 256>>>(d_D_tmp, d_p, d_u, d_dp, d_du, n);
}

// ============================================================================
// GPU Verification Kernel (matches official tolerance: |a-r| <= 0.01 + 0.01*|r|)
// ============================================================================
struct VerifyStats {
    unsigned long long fail_count;
    unsigned long long nonfinite_count;
    float max_abs_err;
    float max_rel_err;
    int first_fail_idx;
    float first_actual;
    float first_ref;
};

__device__ void atomicMaxFloat(float* addr, float val) {
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

__global__ void verify_bf16_kernel(
    const __nv_bfloat16* act,
    const __nv_bfloat16* ref,
    size_t n,
    VerifyStats* stats) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = __bfloat162float(act[idx]);
    float r = __bfloat162float(ref[idx]);
    if (!isfinite(a)) {
        atomicAdd(&stats->nonfinite_count, 1ULL);
        atomicAdd(&stats->fail_count, 1ULL);
        if (atomicCAS(&stats->first_fail_idx, -1, (int)idx) == -1) {
            stats->first_actual = a;
            stats->first_ref = r;
        }
        return;
    }
    float diff = fabsf(a - r);
    float tol = 0.01f + 0.01f * fabsf(r);
    if (diff > tol) {
        atomicAdd(&stats->fail_count, 1ULL);
        if (atomicCAS(&stats->first_fail_idx, -1, (int)idx) == -1) {
            stats->first_actual = a;
            stats->first_ref = r;
        }
    }
    atomicMaxFloat(&stats->max_abs_err, diff);
    float rel = diff / (fabsf(r) + 1e-6f);
    if (fabsf(r) > 0.1f) atomicMaxFloat(&stats->max_rel_err, rel);
}

bool check_tensor_gpu(const __nv_bfloat16* d_act, const __nv_bfloat16* d_ref, size_t n,
                      const char* name, bool verbose = false) {
    if (n == 0) return true;
    VerifyStats h_st{};
    h_st.first_fail_idx = -1;
    VerifyStats* d_st = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st, sizeof(VerifyStats)));
    CUDA_CHECK(cudaMemcpy(d_st, &h_st, sizeof(VerifyStats), cudaMemcpyHostToDevice));
    verify_bf16_kernel<<<(n + 255) / 256, 256>>>(d_act, d_ref, n, d_st);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&h_st, d_st, sizeof(VerifyStats), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_st));

    bool ok = (h_st.fail_count == 0 && h_st.nonfinite_count == 0);
    if (!ok || verbose) {
        printf("    [%s] %s fails=%llu nonfin=%llu max_abs=%.5f max_rel=%.5f",
               name, ok ? "PASS" : "FAIL",
               h_st.fail_count, h_st.nonfinite_count,
               h_st.max_abs_err, h_st.max_rel_err);
        if (!ok) {
            printf(" (first idx=%d act=%.6f ref=%.6f)",
                   h_st.first_fail_idx, h_st.first_actual, h_st.first_ref);
        }
        printf("\n");
    }
    return ok;
}

// ============================================================================
// Distribution Generators (exact match to problem specification)
// ============================================================================
std::vector<int> make_uniform_cu_seqlens(int m, int e, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int> lens(e, m / e);
    int rem = m % e;
    for (int k = 0; k < rem; ++k) lens[k]++;

    int avg = m / e;
    int delta_max = std::max(1, (int)(avg * 0.10));
    std::uniform_int_distribution<int> dist(-delta_max, delta_max);
    std::vector<int> raw(e);
    long long sum = 0;
    for (int k = 0; k < e; ++k) {
        raw[k] = std::max(0, avg + dist(rng));
        sum += raw[k];
    }
    // Adjust to preserve exact total M
    while (sum < m) {
        int idx = rng() % e;
        if (raw[idx] < avg + delta_max) { raw[idx]++; sum++; }
    }
    while (sum > m) {
        int idx = rng() % e;
        if (raw[idx] > std::max(0, avg - delta_max)) { raw[idx]--; sum--; }
    }
    std::vector<int> cu(e + 1, 0);
    for (int k = 0; k < e; ++k) cu[k + 1] = cu[k] + raw[k];
    return cu;
}

std::vector<int> make_skewed_cu_seqlens(int m, int e, uint32_t seed) {
    // 4 hot experts carrying floor(80% * M), 4 empty, 4 tiny (1, 7, 17, 63), rest get remainder; shuffled
    std::mt19937 rng(seed);
    std::vector<int> lens(e, 0);
    int hot_total = (int)std::floor(0.8 * m);
    for (int k = 0; k < 4; ++k) lens[k] = hot_total / 4 + (k < (hot_total % 4) ? 1 : 0);
    // 4..7 remain 0 (empty)
    int tiny[4] = {1, 7, 17, 63};
    int tiny_sum = 0;
    for (int k = 0; k < 4; ++k) { lens[8 + k] = tiny[k]; tiny_sum += tiny[k]; }
    int rest = m - hot_total - tiny_sum;
    int rest_cnt = e - 12;
    for (int k = 0; k < rest_cnt; ++k) {
        lens[12 + k] = rest / rest_cnt + (k < (rest % rest_cnt) ? 1 : 0);
    }
    std::shuffle(lens.begin(), lens.end(), rng);
    std::vector<int> cu(e + 1, 0);
    for (int k = 0; k < e; ++k) cu[k + 1] = cu[k] + lens[k];
    return cu;
}

void fill_bf16_normal(std::vector<__nv_bfloat16>& buf, float stddev, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    for (auto& x : buf) x = __float2bfloat16_rn(dist(rng));
}

__global__ void fill_bf16_normal_kernel(__nv_bfloat16* dst, size_t n, float stddev, uint32_t seed) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= n) return;
    uint32_t s = (uint32_t)idx ^ (seed * 0x9E3779B9u + 0x85EBCA6Bu);
    auto next_u32 = [&]() -> uint32_t {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s * 0x2545F491u;
    };
    float u1 = (next_u32() + 1.0f) * (1.0f / 4294967297.0f);
    float u2 = next_u32() * (6.28318530718f / 4294967296.0f);
    float r = stddev * sqrtf(-2.0f * logf(u1));
    dst[idx] = __float2bfloat16_rn(r * cosf(u2));
    if (idx + 1 < n) dst[idx + 1] = __float2bfloat16_rn(r * sinf(u2));
}

void fill_bf16_normal_gpu(__nv_bfloat16* d_dst, size_t n, float stddev, uint32_t seed) {
    if (n == 0) return;
    size_t pairs = (n + 1) / 2;
    fill_bf16_normal_kernel<<<(pairs + 255) / 256, 256>>>(d_dst, n, stddev, seed);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Single Correctness Test Runner
// ============================================================================
bool run_correctness_case(
    cublasHandle_t cublas,
    const std::string& name,
    int m, int h, int i_dim, int e,
    const std::vector<int>& h_cu,
    const std::vector<__nv_bfloat16>& h_dy,
    const std::vector<__nv_bfloat16>& h_wd,
    const std::vector<__nv_bfloat16>& h_p,
    const std::vector<__nv_bfloat16>& h_u,
    bool check_exact_zeros = false,
    int zero_wd_col = -1,
    int zero_dy_row = -1,
    bool zero_p_all = false,
    bool zero_u_all = false) {
    __nv_bfloat16 *d_dy = nullptr, *d_wd = nullptr, *d_p = nullptr, *d_u = nullptr;
    __nv_bfloat16 *d_dp = nullptr, *d_du = nullptr, *d_dp_ref = nullptr, *d_du_ref = nullptr;
    int* d_cu = nullptr;

    size_t sz_dy = std::max<size_t>(1, (size_t)m * h);
    size_t sz_wd = std::max<size_t>(1, (size_t)e * i_dim * h);
    size_t sz_out = std::max<size_t>(1, (size_t)m * i_dim);

    CUDA_CHECK(cudaMalloc(&d_dy, sz_dy * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wd, sz_wd * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_p, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_u, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dp, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_du, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dp_ref, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_du_ref, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_cu, (e + 1) * sizeof(int)));

    if (m * h > 0) CUDA_CHECK(cudaMemcpy(d_dy, h_dy.data(), (size_t)m * h * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (e * i_dim * h > 0) CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), (size_t)e * i_dim * h * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (m * i_dim > 0) {
        CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), (size_t)m * i_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), (size_t)m * i_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_cu, h_cu.data(), (e + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // Poison outputs with NaN before running solution
    CUDA_CHECK(cudaMemset(d_dp, 0xFF, sz_out * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_du, 0xFF, sz_out * sizeof(__nv_bfloat16)));

    solution(d_dy, d_wd, d_p, d_u, d_cu, d_dp, d_du, m, h, i_dim, e);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    bool ok = true;
    if (m > 0 && h > 0 && i_dim > 0 && e > 0) {
        compute_fp64_reference(cublas, d_dy, d_wd, d_p, d_u, h_cu, d_cu, d_dp_ref, d_du_ref, m, h, i_dim, e);
        bool ok_dp = check_tensor_gpu(d_dp, d_dp_ref, (size_t)m * i_dim, "dP");
        bool ok_du = check_tensor_gpu(d_du, d_du_ref, (size_t)m * i_dim, "dU");
        ok = ok_dp && ok_du;

        if (check_exact_zeros && ok) {
            std::vector<__nv_bfloat16> out_dp((size_t)m * i_dim), out_du((size_t)m * i_dim);
            CUDA_CHECK(cudaMemcpy(out_dp.data(), d_dp, out_dp.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(out_du.data(), d_du, out_du.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            if (zero_wd_col >= 0) {
                for (int r = 0; r < m; ++r) {
                    if (__bfloat162float(out_dp[(size_t)r * i_dim + zero_wd_col]) != 0.0f ||
                        __bfloat162float(out_du[(size_t)r * i_dim + zero_wd_col]) != 0.0f) {
                        printf("    [ZERO_WD_COL] FAIL at row=%d col=%d\n", r, zero_wd_col);
                        ok = false; break;
                    }
                }
            }
            if (zero_dy_row >= 0) {
                for (int c = 0; c < i_dim; ++c) {
                    if (__bfloat162float(out_dp[(size_t)zero_dy_row * i_dim + c]) != 0.0f ||
                        __bfloat162float(out_du[(size_t)zero_dy_row * i_dim + c]) != 0.0f) {
                        printf("    [ZERO_DY_ROW] FAIL at row=%d col=%d\n", zero_dy_row, c);
                        ok = false; break;
                    }
                }
            }
            if (zero_p_all) {
                for (size_t idx = 0; idx < out_du.size(); ++idx) {
                    if (__bfloat162float(out_du[idx]) != 0.0f) {
                        printf("    [ZERO_P -> dU==0] FAIL at idx=%zu val=%f\n", idx, __bfloat162float(out_du[idx]));
                        ok = false; break;
                    }
                }
            }
            if (zero_u_all) {
                for (size_t idx = 0; idx < out_dp.size(); ++idx) {
                    if (__bfloat162float(out_dp[idx]) != 0.0f) {
                        printf("    [ZERO_U -> dP==0] FAIL at idx=%zu val=%f\n", idx, __bfloat162float(out_dp[idx]));
                        ok = false; break;
                    }
                }
            }
        }
    }

    printf("  [%s] %s (M=%d H=%d I=%d E=%d)\n", ok ? "PASS" : "FAIL", name.c_str(), m, h, i_dim, e);

    CUDA_CHECK(cudaFree(d_dy));
    CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_u));
    CUDA_CHECK(cudaFree(d_dp));
    CUDA_CHECK(cudaFree(d_du));
    CUDA_CHECK(cudaFree(d_dp_ref));
    CUDA_CHECK(cudaFree(d_du_ref));
    CUDA_CHECK(cudaFree(d_cu));
    return ok;
}

// ============================================================================
// Performance Case Runner (median of 100 samples after warmup)
// ============================================================================
struct PerfCase {
    const char* name;
    int h, i_dim, m, e;
    bool skewed;
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool skip_perf = false;
    bool skip_cublas = false;
    for (int a = 1; a < argc; ++a) {
        if (strcmp(argv[a], "--correctness-only") == 0) skip_perf = true;
        if (strcmp(argv[a], "--no-cublas") == 0) skip_cublas = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d, %d SMs, L2=%.1f MB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0));

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));

    printf("\n=== 1. Correctness & Edge Case Suite ===\n");
    bool all_ok = true;

    // 1. Official sample: H=1536, I=1536, E=3, cu=[0,1,1,3]
    {
        int m = 3, h = 1536, i_dim = 1536, e = 3;
        std::vector<int> cu = {0, 1, 1, 3};
        std::vector<__nv_bfloat16> dy(m * h), wd((size_t)e * i_dim * h), p(m * i_dim), u(m * i_dim);
        fill_bf16_normal(dy, 0.2f, 101);
        fill_bf16_normal(wd, 0.05f, 102);
        fill_bf16_normal(p, 1.5f, 103);
        fill_bf16_normal(u, 1.0f, 104);
        all_ok &= run_correctness_case(cublas, "sample_1_0_2", m, h, i_dim, e, cu, dy, wd, p, u);
    }

    // 2. Empty M=0
    {
        int m = 0, h = 1536, i_dim = 1536, e = 32;
        std::vector<int> cu(e + 1, 0);
        std::vector<__nv_bfloat16> dy, wd((size_t)e * i_dim * h), p, u;
        all_ok &= run_correctness_case(cublas, "empty_M0", m, h, i_dim, e, cu, dy, wd, p, u);
    }

    // 3. Single row in last expert (31 empty experts)
    {
        int m = 1, h = 1536, i_dim = 1536, e = 32;
        std::vector<int> cu(e + 1, 0);
        cu[e] = 1;
        std::vector<__nv_bfloat16> dy(m * h), wd((size_t)e * i_dim * h), p(m * i_dim), u(m * i_dim);
        fill_bf16_normal(dy, 0.2f, 201);
        fill_bf16_normal(wd, 0.05f, 202);
        fill_bf16_normal(p, 2.0f, 203);
        fill_bf16_normal(u, 1.0f, 204);
        all_ok &= run_correctness_case(cublas, "single_row_last_expert", m, h, i_dim, e, cu, dy, wd, p, u);
    }

    // 4. Unaligned lengths & tail tiles (both size A and size B)
    int dims[2][2] = {{1536, 1536}, {3072, 2560}};
    for (int g = 0; g < 2; ++g) {
        int h = dims[g][0], i_dim = dims[g][1];
        std::vector<int> lens = {0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 0, 255, 257, 0};
        int e = (int)lens.size();
        std::vector<int> cu(e + 1, 0);
        for (int k = 0; k < e; ++k) cu[k + 1] = cu[k] + lens[k];
        int m = cu[e];
        std::vector<__nv_bfloat16> dy((size_t)m * h), wd((size_t)e * i_dim * h), p((size_t)m * i_dim), u((size_t)m * i_dim);
        fill_bf16_normal(dy, 0.15f, 300 + g * 10);
        fill_bf16_normal(wd, 0.04f, 301 + g * 10);
        fill_bf16_normal(p, 2.5f, 302 + g * 10);
        fill_bf16_normal(u, 1.2f, 303 + g * 10);
        all_ok &= run_correctness_case(cublas, g == 0 ? "tail_tiles_A" : "tail_tiles_B",
                                       m, h, i_dim, e, cu, dy, wd, p, u);
    }

    // 5. Four structural zero branches + saturated gate + extreme scales + cancellation
    {
        int h = 1536, i_dim = 1536, e = 8;
        std::vector<int> lens = {1, 0, 17, 63, 64, 65, 0, 130};
        std::vector<int> cu(e + 1, 0);
        for (int k = 0; k < e; ++k) cu[k + 1] = cu[k] + lens[k];
        int m = cu[e];
        std::vector<__nv_bfloat16> dy((size_t)m * h), wd((size_t)e * i_dim * h), p((size_t)m * i_dim), u((size_t)m * i_dim);
        fill_bf16_normal(dy, 0.2f, 401);
        fill_bf16_normal(wd, 0.05f, 402);
        fill_bf16_normal(p, 2.0f, 403);
        fill_bf16_normal(u, 1.0f, 404);

        // Zero wd column 77 and zero dy row 42
        int zcol = 77, zrow = 42;
        for (int ex = 0; ex < e; ++ex)
            for (int k = 0; k < h; ++k)
                wd[((size_t)ex * i_dim + zcol) * h + k] = __float2bfloat16_rn(0.0f);
        for (int k = 0; k < h; ++k)
            dy[(size_t)zrow * h + k] = __float2bfloat16_rn(0.0f);

        all_ok &= run_correctness_case(cublas, "zero_wd_col_and_dy_row", m, h, i_dim, e, cu, dy, wd, p, u,
                                       true, zcol, zrow, false, false);

        // Zero P -> dU == 0
        std::vector<__nv_bfloat16> p_zero((size_t)m * i_dim, __float2bfloat16_rn(0.0f));
        all_ok &= run_correctness_case(cublas, "zero_P_implies_dU_zero", m, h, i_dim, e, cu, dy, wd, p_zero, u,
                                       true, -1, -1, true, false);

        // Zero U -> dP == 0
        std::vector<__nv_bfloat16> u_zero((size_t)m * i_dim, __float2bfloat16_rn(0.0f));
        all_ok &= run_correctness_case(cublas, "zero_U_implies_dP_zero", m, h, i_dim, e, cu, dy, wd, p, u_zero,
                                       true, -1, -1, false, true);

        // Saturated gate (covers extreme positive, extreme negative, -1.27846 zero-crossing, subnormals)
        float sat_vals[] = {-1000.0f, -100.0f, -88.5f, -50.0f, -20.0f, -10.0f,
                            -1.27846f, -1e-6f, -0.0f, 0.0f, 1e-6f, 1.0f, 10.0f, 20.0f, 50.0f, 100.0f, 1000.0f};
        int nsat = (int)(sizeof(sat_vals) / sizeof(sat_vals[0]));
        std::vector<__nv_bfloat16> p_sat((size_t)m * i_dim);
        for (size_t idx = 0; idx < p_sat.size(); ++idx) {
            p_sat[idx] = __float2bfloat16_rn(sat_vals[idx % nsat]);
        }
        all_ok &= run_correctness_case(cublas, "saturated_gate", m, h, i_dim, e, cu, dy, wd, p_sat, u);

        // Dot product cancellation
        std::vector<__nv_bfloat16> dy_can((size_t)m * h), wd_can((size_t)e * i_dim * h);
        for (int r = 0; r < m; ++r) {
            for (int k = 0; k < h; ++k) {
                dy_can[(size_t)r * h + k] = __float2bfloat16_rn((k & 1) ? 16.0f : -16.0f);
            }
            dy_can[(size_t)r * h + (r % h)] = __float2bfloat16_rn(16.5f);
        }
        for (size_t idx = 0; idx < wd_can.size(); ++idx) {
            wd_can[idx] = __float2bfloat16_rn(1.0f);
        }
        all_ok &= run_correctness_case(cublas, "dot_cancellation", m, h, i_dim, e, cu, dy_can, wd_can, p, u);
    }

    // 6. Arbitrary unaligned H and I (general fallback verification)
    {
        int h = 135, i_dim = 71, e = 5;
        std::vector<int> cu = {0, 1, 1, 19, 85, 88};
        int m = cu[e];
        std::vector<__nv_bfloat16> dy((size_t)m * h), wd((size_t)e * i_dim * h), p((size_t)m * i_dim), u((size_t)m * i_dim);
        fill_bf16_normal(dy, 0.3f, 501);
        fill_bf16_normal(wd, 0.1f, 502);
        fill_bf16_normal(p, 2.0f, 503);
        fill_bf16_normal(u, 1.0f, 504);
        all_ok &= run_correctness_case(cublas, "unaligned_H135_I71", m, h, i_dim, e, cu, dy, wd, p, u);
    }

    if (!all_ok) {
        printf("\n!!! CORRECTNESS FAILED — aborting benchmark !!!\n");
        CUBLAS_CHECK(cublasDestroy(cublas));
        return 1;
    }
    printf("All edge-case correctness checks PASSED!\n");

    if (skip_perf) {
        CUBLAS_CHECK(cublasDestroy(cublas));
        return 0;
    }

    // ============================================================================
    // 2. Official 8 Performance Cases (verify FP64 + benchmark 100-sample median)
    // ============================================================================
    printf("\n=== 2. Official 8 Performance Cases (median of 100 GPU samples) ===\n");
    PerfCase cases[8] = {
        {"A_unif_8k ", 1536, 1536,  8192, 32, false},
        {"A_unif_64k", 1536, 1536, 65536, 32, false},
        {"A_skew_8k ", 1536, 1536,  8192, 32, true},
        {"A_skew_64k", 1536, 1536, 65536, 32, true},
        {"B_unif_8k ", 3072, 2560,  8192, 32, false},
        {"B_unif_64k", 3072, 2560, 65536, 32, false},
        {"B_skew_8k ", 3072, 2560,  8192, 32, true},
        {"B_skew_64k", 3072, 2560, 65536, 32, true},
    };

    printf("%-12s | %7s | %8s | %8s | %8s | %7s | %s\n",
           "Case", "Sol(ms)", "TFLOPS", "cuBL(ms)", "Speedup", "Verify", "Shapes");
    printf("-------------+---------+----------+----------+----------+---------+---------------------\n");

    double total_sol_ms = 0.0, total_cublas_ms = 0.0;
    double total_flops = 0.0;

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    for (int ci = 0; ci < 8; ++ci) {
        const auto& c = cases[ci];
        std::vector<int> h_cu = c.skewed
            ? make_skewed_cu_seqlens(c.m, c.e, 1000 + ci)
            : make_uniform_cu_seqlens(c.m, c.e, 1000 + ci);

        size_t n_dy = (size_t)c.m * c.h;
        size_t n_wd = (size_t)c.e * c.i_dim * c.h;
        size_t n_out = (size_t)c.m * c.i_dim;

        __nv_bfloat16 *d_dy, *d_wd, *d_p, *d_u, *d_dp, *d_du, *d_dp_ref, *d_du_ref;
        int* d_cu;
        CUDA_CHECK(cudaMalloc(&d_dy, n_dy * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wd, n_wd * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_p, n_out * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_u, n_out * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dp, n_out * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_du, n_out * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_dp_ref, n_out * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_du_ref, n_out * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_cu, (c.e + 1) * sizeof(int)));

        // Scale inputs so D_e has O(1) std dev (generated on GPU for speed)
        float scale = 1.0f / std::sqrt((float)c.h);
        fill_bf16_normal_gpu(d_dy, n_dy, 1.0f, 2000 + ci * 4 + 0);
        fill_bf16_normal_gpu(d_wd, n_wd, scale, 2000 + ci * 4 + 1);
        fill_bf16_normal_gpu(d_p, n_out, 1.5f, 2000 + ci * 4 + 2);
        fill_bf16_normal_gpu(d_u, n_out, 1.0f, 2000 + ci * 4 + 3);
        CUDA_CHECK(cudaMemcpy(d_cu, h_cu.data(), (c.e + 1) * sizeof(int), cudaMemcpyHostToDevice));

        // Verify against exact FP64 reference first
        solution(d_dy, d_wd, d_p, d_u, d_cu, d_dp, d_du, c.m, c.h, c.i_dim, c.e);
        CUDA_CHECK(cudaDeviceSynchronize());
        compute_fp64_reference(cublas, d_dy, d_wd, d_p, d_u, h_cu, d_cu, d_dp_ref, d_du_ref, c.m, c.h, c.i_dim, c.e);
        bool ok_dp = check_tensor_gpu(d_dp, d_dp_ref, n_out, "dP");
        bool ok_du = check_tensor_gpu(d_du, d_du_ref, n_out, "dU");
        bool ok = ok_dp && ok_du;
        all_ok &= ok;

        CUDA_CHECK(cudaFree(d_dp_ref));
        CUDA_CHECK(cudaFree(d_du_ref));

        // Benchmark solution: 10 warmup + 100 timed samples, take median
        for (int w = 0; w < 10; ++w) {
            solution(d_dy, d_wd, d_p, d_u, d_cu, d_dp, d_du, c.m, c.h, c.i_dim, c.e);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> times(100);
        for (int it = 0; it < 100; ++it) {
            CUDA_CHECK(cudaEventRecord(ev_start));
            solution(d_dy, d_wd, d_p, d_u, d_cu, d_dp, d_du, c.m, c.h, c.i_dim, c.e);
            CUDA_CHECK(cudaEventRecord(ev_stop));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            CUDA_CHECK(cudaEventElapsedTime(&times[it], ev_start, ev_stop));
        }
        std::sort(times.begin(), times.end());
        double med_ms = 0.5 * (times[49] + times[50]);

        // Benchmark unfused cuBLAS baseline
        double cublas_ms = 0.0;
        if (!skip_cublas) {
            float* d_D_tmp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_D_tmp, n_out * sizeof(float)));
            for (int w = 0; w < 5; ++w) {
                run_cublas_unfused_baseline(cublas, d_dy, d_wd, d_p, d_u, h_cu, d_D_tmp, d_dp, d_du, c.m, c.h, c.i_dim, c.e);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ctimes(30);
            for (int it = 0; it < 30; ++it) {
                CUDA_CHECK(cudaEventRecord(ev_start));
                run_cublas_unfused_baseline(cublas, d_dy, d_wd, d_p, d_u, h_cu, d_D_tmp, d_dp, d_du, c.m, c.h, c.i_dim, c.e);
                CUDA_CHECK(cudaEventRecord(ev_stop));
                CUDA_CHECK(cudaEventSynchronize(ev_stop));
                CUDA_CHECK(cudaEventElapsedTime(&ctimes[it], ev_start, ev_stop));
            }
            std::sort(ctimes.begin(), ctimes.end());
            cublas_ms = 0.5 * (ctimes[14] + ctimes[15]);
            CUDA_CHECK(cudaFree(d_D_tmp));
        }

        double flops = 2.0 * (double)c.m * (double)c.h * (double)c.i_dim;
        double tflops = flops / (med_ms * 1e9);
        total_sol_ms += med_ms;
        total_cublas_ms += cublas_ms;
        total_flops += flops;

        printf("%-12s | %7.3f | %8.2f | %8.3f | %7.2fx | %7s | M=%d H=%d I=%d\n",
               c.name, med_ms, tflops, cublas_ms,
               cublas_ms > 0 ? cublas_ms / med_ms : 0.0,
               ok ? "PASS" : "FAIL",
               c.m, c.h, c.i_dim);

        CUDA_CHECK(cudaFree(d_dy));
        CUDA_CHECK(cudaFree(d_wd));
        CUDA_CHECK(cudaFree(d_p));
        CUDA_CHECK(cudaFree(d_u));
        CUDA_CHECK(cudaFree(d_dp));
        CUDA_CHECK(cudaFree(d_du));
        CUDA_CHECK(cudaFree(d_cu));
    }

    printf("-------------+---------+----------+----------+----------+---------+---------------------\n");
    printf("%-12s | %7.3f | %8.2f | %8.3f | %7.2fx | %7s |\n",
           "TOTAL/AVG", total_sol_ms,
           total_flops / (total_sol_ms * 1e9),
           total_cublas_ms,
           total_cublas_ms > 0 ? total_cublas_ms / total_sol_ms : 0.0,
           all_ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUBLAS_CHECK(cublasDestroy(cublas));
    return all_ok ? 0 : 1;
}
