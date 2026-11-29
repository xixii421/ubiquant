#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>

extern "C" void solution(
    const float* input,
    int kernel_size, int stride, int padding, int dilation,
    float* output,
    size_t H, size_t W, size_t D
);

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__global__ void ref_maxpool3d_kernel(
    const float* __restrict__ input,
    int K, int S, int P, int dil,
    float* __restrict__ output,
    int H, int W, int D,
    int Ho, int Wo, int Do
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)Ho * Wo * Do;
    if (idx >= total) return;

    int d_o = (int)(idx % Do);
    size_t tmp = idx / Do;
    int w_o = (int)(tmp % Wo);
    int h_o = (int)(tmp / Wo);

    int h_base = h_o * S - P;
    int w_base = w_o * S - P;
    int d_base = d_o * S - P;

    float best = -INFINITY;
    for (int m = 0; m < K; ++m) {
        int h = h_base + m * dil;
        if ((unsigned)h >= (unsigned)H) continue;
        size_t h_off = (size_t)h * W;
        for (int n = 0; n < K; ++n) {
            int w = w_base + n * dil;
            if ((unsigned)w >= (unsigned)W) continue;
            size_t hw_off = (h_off + w) * D;
            for (int o = 0; o < K; ++o) {
                int d = d_base + o * dil;
                if ((unsigned)d >= (unsigned)D) continue;
                float val = input[hw_off + d];
                best = fmaxf(best, val);
            }
        }
    }
    output[idx] = best;
}

__global__ void init_input_kernel(float* data, size_t n, unsigned int seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned int x = (unsigned int)(idx * 2654435761u) ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    // Range [-100.0, 100.0] to also test negative values properly
    data[idx] = ((float)(x & 0x00FFFFFF) / (float)0x01000000) * 200.0f - 100.0f;
}

__global__ void init_neg_input_kernel(float* data, size_t n, unsigned int seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned int x = (unsigned int)(idx * 2654435761u) ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    // Strictly negative [-1000.0, -1.0] to catch 0-padding bugs!
    data[idx] = -1.0f - ((float)(x & 0x00FFFFFF) / (float)0x01000000) * 999.0f;
}

__global__ void compare_kernel(const float* a, const float* b, size_t n, unsigned int* mismatches) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float va = a[idx], vb = b[idx];
    if (va != vb) {
        unsigned int old = atomicAdd(mismatches, 1u);
        if (old < 5) {
            printf("  MISMATCH at idx=%zu: got=%g ref=%g\n", idx, va, vb);
        }
    }
}

struct Case {
    const char* name;
    int H, W, D, K, S, P, dil;
    bool neg_only;
};

static int out_dim(int N, int K, int S, int P, int dil) {
    return (N + 2 * P - dil * (K - 1) - 1) / S + 1;
}

static int gcd_int(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a;
}

static bool verify_case(const Case& c, float* d_in, float* d_out, float* d_ref, unsigned int* d_mis) {
    size_t in_n = (size_t)c.H * c.W * c.D;
    int Ho = out_dim(c.H, c.K, c.S, c.P, c.dil);
    int Wo = out_dim(c.W, c.K, c.S, c.P, c.dil);
    int Do = out_dim(c.D, c.K, c.S, c.P, c.dil);
    size_t out_n = (size_t)Ho * Wo * Do;

    int blk = 256;
    if (c.neg_only) {
        init_neg_input_kernel<<<(in_n + blk - 1) / blk, blk>>>(d_in, in_n, 12345u + c.K * 97u);
    } else {
        init_input_kernel<<<(in_n + blk - 1) / blk, blk>>>(d_in, in_n, 42u + c.H * 13u + c.K * 97u);
    }
    CUDA_CHECK(cudaMemset(d_out, 0x7F, out_n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ref, 0x7F, out_n * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_mis, 0, sizeof(unsigned int)));

    ref_maxpool3d_kernel<<<(out_n + blk - 1) / blk, blk>>>(
        d_in, c.K, c.S, c.P, c.dil, d_ref, c.H, c.W, c.D, Ho, Wo, Do);
    solution(d_in, c.K, c.S, c.P, c.dil, d_out, c.H, c.W, c.D);
    CUDA_CHECK(cudaGetLastError());

    compare_kernel<<<(out_n + blk - 1) / blk, blk>>>(d_out, d_ref, out_n, d_mis);
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned int mis = 0;
    CUDA_CHECK(cudaMemcpy(&mis, d_mis, sizeof(unsigned int), cudaMemcpyDeviceToHost));
    printf("[VERIFY] %-28s (%4d,%4d,%4d) K=%d S=%d P=%d dil=%d -> (%3d,%3d,%3d) : %s (mismatches=%u)\n",
           c.name, c.H, c.W, c.D, c.K, c.S, c.P, c.dil, Ho, Wo, Do,
           mis == 0 ? "PASS" : "FAIL", mis);
    return mis == 0;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs, L2=%d MB, SMEM/block=%zu KB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024 * 1024), prop.sharedMemPerBlockOptin / 1024);

    // Allocate enough for 1024^3 input (4 GiB) + 511^3 output (534 MB) + 511^3 ref (534 MB)
    size_t max_in = 1024ULL * 1024ULL * 1024ULL;
    size_t max_out = 512ULL * 512ULL * 512ULL;
    float *d_in = nullptr, *d_out = nullptr, *d_ref = nullptr;
    unsigned int *d_mis = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, max_in * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, max_out * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, max_out * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mis, sizeof(unsigned int)));

    std::vector<Case> tests = {
        {"edge_small_1",        8,   8,   8, 2, 2, 0, 1, true},
        {"edge_odd_dims",      17,  23,  31, 3, 2, 1, 1, true},
        {"edge_k4s4p2_small",  16,  20,  24, 4, 4, 2, 1, true},
        {"edge_k7s3p3_small",  19,  25,  32, 7, 3, 3, 1, true},
        {"edge_k5s2p2d2_small",32,  32,  32, 5, 2, 2, 2, true},
        {"edge_k2s2p0d2_small",16,  16,  16, 2, 2, 0, 2, true},
        {"edge_k3s3p1d3_small",27,  27,  27, 3, 3, 1, 3, true},
        {"edge_k3s1p1d2",      33,  29,  37, 3, 1, 1, 2, true},
        {"edge_k4s4p2_neg1024",64,  64,1024, 4, 4, 2, 1, true},
        {"edge_k7s3p3_neg1024",64,  64,1024, 7, 3, 3, 1, true},
        {"edge_k5s2p2d2_neg",  64,  64,1024, 5, 2, 2, 2, true},
        {"edge_k3s2p1_neg512", 64,  64, 512, 3, 2, 1, 1, true},
        {"official_1",        256, 256, 256, 2, 2, 0, 2, false},
        {"official_2",        512, 512, 512, 3, 2, 1, 1, false},
        {"official_3",       1024,1024,1024, 4, 4, 2, 1, false},
        {"official_4",        512, 512, 512, 3, 3, 1, 3, false},
        {"official_5",       1024,1024,1024, 5, 2, 2, 2, false},
        {"official_6",       1024,1024,1024, 7, 3, 3, 1, false},
    };

    bool all_ok = true;
    for (const auto& c : tests) {
        if (!verify_case(c, d_in, d_out, d_ref, d_mis)) all_ok = false;
    }
    if (!all_ok) {
        printf("SOME CORRECTNESS TESTS FAILED!\n");
        return 1;
    }
    printf("ALL %zu CORRECTNESS TESTS PASSED BIT-EXACTLY!\n\n", tests.size());

    // Free d_ref before timing
    CUDA_CHECK(cudaFree(d_ref));

    // Benchmark the 6 official cases
    std::vector<Case> bench_cases(tests.end() - 6, tests.end());
    double total_ms = 0.0;
    double total_min_gb = 0.0;

    printf("%-12s | %-15s | %8s | %9s | %10s\n",
           "Case", "Shape/Params", "Time(ms)", "MinBytes", "EffBW(GB/s)");
    printf("-------------+-----------------+----------+-----------+------------\n");

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (const auto& c : bench_cases) {
        size_t in_n = (size_t)c.H * c.W * c.D;
        int Ho = out_dim(c.H, c.K, c.S, c.P, c.dil);
        int Wo = out_dim(c.W, c.K, c.S, c.P, c.dil);
        int Do = out_dim(c.D, c.K, c.S, c.P, c.dil);
        size_t out_n = (size_t)Ho * Wo * Do;

        int blk = 256;
        init_input_kernel<<<(in_n + blk - 1) / blk, blk>>>(d_in, in_n, 777u);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Warmup
        for (int i = 0; i < 3; ++i) {
            solution(d_in, c.K, c.S, c.P, c.dil, d_out, c.H, c.W, c.D);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        int iters = (c.H >= 1024) ? 10 : 30;
        std::vector<float> times(iters);
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaEventRecord(ev0));
            solution(d_in, c.K, c.S, c.P, c.dil, d_out, c.H, c.W, c.D);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&times[i], ev0, ev1));
        }
        std::sort(times.begin(), times.end());
        double med_ms = times[iters / 2];

        int g = gcd_int(c.S, c.dil);
        // Active H planes and W rows
        int active_H = (c.H + (c.P % g) + g - 1) / g; // approx
        int first_h = ((-c.P) % g + g) % g;
        active_H = (first_h < c.H) ? ((c.H - 1 - first_h) / g + 1) : 0;
        double min_bytes = (double)active_H * active_H * c.D * 4.0 + (double)out_n * 4.0;
        double min_gb = min_bytes / 1e9;
        double eff_bw = min_gb / (med_ms * 1e-3);

        total_ms += med_ms;
        total_min_gb += min_gb;
        printf("%-12s | %4d K%dS%dP%dD%d   | %8.3f | %7.1fMB | %10.1f\n",
               c.name, c.H, c.K, c.S, c.P, c.dil, med_ms, min_bytes / 1e6, eff_bw);
    }

    printf("-------------+-----------------+----------+-----------+------------\n");
    printf("TOTAL        | 6 cases         | %8.3f | %7.2fGB | %10.1f\n",
           total_ms, total_min_gb, total_min_gb / (total_ms * 1e-3));
    printf("Estimated H20 time at 3.5 TB/s equiv BW: %.3f ms (if same efficiency: %.3f ms)\n",
           total_min_gb / 3.5 * 1000.0,
           total_ms * (260.0 / 3500.0));

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_mis));
    return 0;
}
