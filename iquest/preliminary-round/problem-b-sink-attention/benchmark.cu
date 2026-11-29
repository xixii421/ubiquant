#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>
#include <random>
#include <cfloat>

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
    int max_seqlen_q, int max_seqlen_k);

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// Exact FP32 reference kernel (1 warp per (q_global, h))
// Matches the official PyTorch FP32 reference line-by-line.
__global__ void ref_sink_attention_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ sink_key,
    const int* __restrict__ q_to_seq,
    const int* __restrict__ cu_seqlens_q,
    const int* __restrict__ cu_seqlens_k,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ lse,
    int total_q, int hq, int hkv, int d)
{
    int warp_id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    int total_rows = total_q * hq;
    if (warp_id >= total_rows) return;

    int q_idx = warp_id / hq;
    int h = warp_id % hq;
    int group = hq / hkv;
    int g = h / group;

    int seq_id = q_to_seq[q_idx];
    int qs = cu_seqlens_q[seq_id];
    int qe = cu_seqlens_q[seq_id + 1];
    int ks = cu_seqlens_k[seq_id];
    int ke = cu_seqlens_k[seq_id + 1];

    int lq = qe - qs;
    int lk = ke - ks;
    int local_q = q_idx - qs;
    int max_j = local_q + (lk - lq);
    int num_vis = (max_j < 0 || lk == 0) ? 0 : (max_j + 1 < lk ? max_j + 1 : lk);

    float scale = 1.0f / sqrtf((float)d);

    // Load Q row into registers (d <= 256 -> max 8 elements per lane)
    float q_reg[8];
    int n_elem = d / 32;
    const __nv_bfloat16* q_ptr = q + ((size_t)q_idx * hq + h) * d;
    for (int c = 0; c < n_elem; ++c) {
        q_reg[c] = __bfloat162float(q_ptr[lane + c * 32]);
    }

    // 1. Compute 8 sink logits
    float sink_logits[8];
    float max_val = -FLT_MAX;
    for (int r = 0; r < 8; ++r) {
        const __nv_bfloat16* sk_ptr = sink_key + ((size_t)g * 8 + r) * d;
        float dot = 0.0f;
        for (int c = 0; c < n_elem; ++c) {
            dot += q_reg[c] * __bfloat162float(sk_ptr[lane + c * 32]);
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        sink_logits[r] = dot * scale;
        if (sink_logits[r] > max_val) max_val = sink_logits[r];
    }

    // 2. Pass 1 over visible K to find global max_val
    for (int j = 0; j < num_vis; ++j) {
        const __nv_bfloat16* k_ptr = k + ((size_t)(ks + j) * hkv + g) * d;
        float dot = 0.0f;
        for (int c = 0; c < n_elem; ++c) {
            dot += q_reg[c] * __bfloat162float(k_ptr[lane + c * 32]);
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        float s = dot * scale;
        if (s > max_val) max_val = s;
    }

    // 3. Pass 2: exact sum_exp (sink + visible K) and weighted sum of V
    float sum_exp = 0.0f;
    for (int r = 0; r < 8; ++r) {
        sum_exp += expf(sink_logits[r] - max_val);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < num_vis; ++j) {
        const __nv_bfloat16* k_ptr = k + ((size_t)(ks + j) * hkv + g) * d;
        const __nv_bfloat16* v_ptr = v + ((size_t)(ks + j) * hkv + g) * d;
        float dot = 0.0f;
        for (int c = 0; c < n_elem; ++c) {
            dot += q_reg[c] * __bfloat162float(k_ptr[lane + c * 32]);
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        float w = expf(dot * scale - max_val);
        sum_exp += w;
        for (int c = 0; c < n_elem; ++c) {
            acc[c] += w * __bfloat162float(v_ptr[lane + c * 32]);
        }
    }

    float inv_sum = 1.0f / sum_exp;
    __nv_bfloat16* out_ptr = out + ((size_t)q_idx * hq + h) * d;
    for (int c = 0; c < n_elem; ++c) {
        out_ptr[lane + c * 32] = __float2bfloat16_rn(acc[c] * inv_sum);
    }
    if (lane == 0) {
        lse[(size_t)h * total_q + q_idx] = logf(sum_exp) + max_val;
    }
}

struct TestCase {
    std::string name;
    int hq, hkv, d;
    std::vector<int> lens_q;
    std::vector<int> lens_k;
    int init_mode; // 0=normal, 1=hand_sample, 2=zero_sink, 3=strong_sink_pos, 4=strong_sink_neg, 5=zero_q
    bool is_perf;
};

static bool run_test_case(const TestCase& tc, float* out_median_ms, bool do_timing) {
    int batch = (int)tc.lens_q.size();
    std::vector<int> h_cu_q(batch + 1, 0), h_cu_k(batch + 1, 0);
    int max_sq = 0, max_sk = 0;
    for (int i = 0; i < batch; ++i) {
        h_cu_q[i + 1] = h_cu_q[i] + tc.lens_q[i];
        h_cu_k[i + 1] = h_cu_k[i] + tc.lens_k[i];
        max_sq = std::max(max_sq, tc.lens_q[i]);
        max_sk = std::max(max_sk, tc.lens_k[i]);
    }
    int total_q = h_cu_q[batch];
    int total_k = h_cu_k[batch];

    std::vector<int> h_q_to_seq(total_q);
    for (int s = 0; s < batch; ++s) {
        for (int i = h_cu_q[s]; i < h_cu_q[s + 1]; ++i) h_q_to_seq[i] = s;
    }

    size_t sz_q = (size_t)total_q * tc.hq * tc.d;
    size_t sz_kv = (size_t)total_k * tc.hkv * tc.d;
    size_t sz_sink = (size_t)tc.hkv * 8 * tc.d;
    size_t sz_lse = (size_t)tc.hq * total_q;

    std::vector<__nv_bfloat16> h_q(sz_q);
    std::vector<__nv_bfloat16> h_k(sz_kv);
    std::vector<__nv_bfloat16> h_v(sz_kv);
    std::vector<__nv_bfloat16> h_sink(sz_sink);

    std::mt19937 rng(42 + tc.d * 7 + total_q);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    if (tc.init_mode == 1) {
        // Hand sample: Q=0, K=0, sink=0, V[0]=1, V[1]=3
        for (size_t i = 0; i < sz_q; ++i) h_q[i] = __float2bfloat16_rn(0.0f);
        for (size_t i = 0; i < sz_kv; ++i) h_k[i] = __float2bfloat16_rn(0.0f);
        for (size_t i = 0; i < sz_sink; ++i) h_sink[i] = __float2bfloat16_rn(0.0f);
        for (int j = 0; j < total_k; ++j) {
            float val = (j == 0) ? 1.0f : 3.0f;
            for (int c = 0; c < tc.hkv * tc.d; ++c)
                h_v[(size_t)j * tc.hkv * tc.d + c] = __float2bfloat16_rn(val);
        }
    } else {
        for (size_t i = 0; i < sz_q; ++i)
            h_q[i] = __float2bfloat16_rn(tc.init_mode == 5 ? 0.0f : dist(rng));
        for (size_t i = 0; i < sz_kv; ++i) {
            h_k[i] = __float2bfloat16_rn(dist(rng));
            h_v[i] = __float2bfloat16_rn(dist(rng));
        }
        float sink_scale = 1.0f;
        if (tc.init_mode == 2) sink_scale = 0.0f;
        else if (tc.init_mode == 3) sink_scale = 10.0f;
        else if (tc.init_mode == 4) sink_scale = 10.0f;
        for (size_t i = 0; i < sz_sink; ++i) {
            float val = dist(rng) * sink_scale;
            if (tc.init_mode == 3) val = fabsf(val) + 2.0f;
            if (tc.init_mode == 4) val = -fabsf(val) - 2.0f;
            h_sink[i] = __float2bfloat16_rn(val);
        }
        if (tc.init_mode == 3 || tc.init_mode == 4) {
            // Make Q positive-biased so strong sink logits are clearly +high or -high
            for (size_t i = 0; i < sz_q; ++i)
                h_q[i] = __float2bfloat16_rn(fabsf(dist(rng)) + 0.5f);
        }
    }

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_sink = nullptr;
    __nv_bfloat16 *d_out = nullptr, *d_out_ref = nullptr;
    float *d_lse = nullptr, *d_lse_ref = nullptr;
    int *d_cu_q = nullptr, *d_cu_k = nullptr, *d_q_to_seq = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, std::max<size_t>(1, sz_q) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, std::max<size_t>(1, sz_kv) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, std::max<size_t>(1, sz_kv) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sink, std::max<size_t>(1, sz_sink) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, std::max<size_t>(1, sz_q) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, std::max<size_t>(1, sz_q) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_lse, std::max<size_t>(1, sz_lse) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lse_ref, std::max<size_t>(1, sz_lse) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cu_q, (batch + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cu_k, (batch + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_q_to_seq, std::max<size_t>(1, total_q) * sizeof(int)));

    if (sz_q > 0) CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), sz_q * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (sz_kv > 0) {
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), sz_kv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), sz_kv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), sz_sink * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu_q, h_cu_q.data(), (batch + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cu_k, h_cu_k.data(), (batch + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (total_q > 0) CUDA_CHECK(cudaMemcpy(d_q_to_seq, h_q_to_seq.data(), total_q * sizeof(int), cudaMemcpyHostToDevice));

    // Poison output buffers with NaNs to verify full overwrite
    CUDA_CHECK(cudaMemset(d_out, 0xFF, std::max<size_t>(1, sz_q) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_lse, 0xFF, std::max<size_t>(1, sz_lse) * sizeof(float)));

    // Run reference
    if (total_q > 0) {
        int total_rows = total_q * tc.hq;
        int warps_per_block = 4;
        int blocks = (total_rows + warps_per_block - 1) / warps_per_block;
        ref_sink_attention_kernel<<<blocks, warps_per_block * 32>>>(
            d_q, d_k, d_v, d_sink, d_q_to_seq, d_cu_q, d_cu_k,
            d_out_ref, d_lse_ref, total_q, tc.hq, tc.hkv, tc.d);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Run solution
    solution(d_q, d_k, d_v, d_sink, d_cu_q, d_cu_k, d_out, d_lse,
             batch, total_q, total_k, tc.hq, tc.hkv, tc.d, max_sq, max_sk);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify
    std::vector<__nv_bfloat16> h_out(sz_q), h_out_ref(sz_q);
    std::vector<float> h_lse(sz_lse), h_lse_ref(sz_lse);
    if (sz_q > 0) {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sz_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_ref.data(), d_out_ref, sz_q * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lse.data(), d_lse, sz_lse * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_lse_ref.data(), d_lse_ref, sz_lse * sizeof(float), cudaMemcpyDeviceToHost));
    }

    int out_fail = 0, lse_fail = 0;
    float max_out_abs = 0.0f, max_out_ratio = 0.0f;
    float max_lse_abs = 0.0f, max_lse_ratio = 0.0f;

    for (size_t i = 0; i < sz_q; ++i) {
        float got = __bfloat162float(h_out[i]);
        float ref = __bfloat162float(h_out_ref[i]);
        float err = fabsf(got - ref);
        float tol = 5e-3f + 2e-2f * fabsf(ref);
        if (!std::isfinite(got) || err > tol) {
            if (out_fail < 5) {
                fprintf(stderr, "  [OUT FAIL %s] idx=%zu got=%f ref=%f err=%f tol=%f\n",
                        tc.name.c_str(), i, got, ref, err, tol);
            }
            out_fail++;
        }
        max_out_abs = std::max(max_out_abs, err);
        max_out_ratio = std::max(max_out_ratio, err / tol);
    }

    for (size_t i = 0; i < sz_lse; ++i) {
        float got = h_lse[i];
        float ref = h_lse_ref[i];
        float err = fabsf(got - ref);
        float tol = 1e-3f + 1e-3f * fabsf(ref);
        if (!std::isfinite(got) || err > tol) {
            if (lse_fail < 5) {
                fprintf(stderr, "  [LSE FAIL %s] idx=%zu got=%f ref=%f err=%f tol=%f\n",
                        tc.name.c_str(), i, got, ref, err, tol);
            }
            lse_fail++;
        }
        max_lse_abs = std::max(max_lse_abs, err);
        max_lse_ratio = std::max(max_lse_ratio, err / tol);
    }

    bool ok = (out_fail == 0 && lse_fail == 0);
    if (tc.init_mode == 1 && ok) {
        // Double check against analytical hand-computed values
        float o0 = __bfloat162float(h_out[0]);
        float o1 = __bfloat162float(h_out[tc.hq * tc.d]);
        float l0 = h_lse[0], l1 = h_lse[1];
        if (fabsf(o0 - 1.0f/9.0f) > 5e-3f || fabsf(o1 - 4.0f/10.0f) > 5e-3f ||
            fabsf(l0 - logf(9.0f)) > 1e-3f || fabsf(l1 - logf(10.0f)) > 1e-3f) {
            fprintf(stderr, "  [HAND SAMPLE MISMATCH] o0=%f o1=%f l0=%f l1=%f\n", o0, o1, l0, l1);
            ok = false;
        }
    }

    float median_ms = 0.0f;
    if (ok && do_timing) {
        int warmup = 10;
        int iters = 100;
        for (int i = 0; i < warmup; ++i) {
            solution(d_q, d_k, d_v, d_sink, d_cu_q, d_cu_k, d_out, d_lse,
                     batch, total_q, total_k, tc.hq, tc.hkv, tc.d, max_sq, max_sk);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> times(iters);
        cudaEvent_t st, ed;
        CUDA_CHECK(cudaEventCreate(&st));
        CUDA_CHECK(cudaEventCreate(&ed));
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaEventRecord(st));
            solution(d_q, d_k, d_v, d_sink, d_cu_q, d_cu_k, d_out, d_lse,
                     batch, total_q, total_k, tc.hq, tc.hkv, tc.d, max_sq, max_sk);
            CUDA_CHECK(cudaEventRecord(ed));
            CUDA_CHECK(cudaEventSynchronize(ed));
            CUDA_CHECK(cudaEventElapsedTime(&times[i], st, ed));
        }
        CUDA_CHECK(cudaEventDestroy(st));
        CUDA_CHECK(cudaEventDestroy(ed));
        std::sort(times.begin(), times.end());
        median_ms = times[iters / 2];
        if (out_median_ms) *out_median_ms = median_ms;
    }

    double flops = 0.0;
    for (int i = 0; i < batch; ++i) {
        double lq = tc.lens_q[i], lk = tc.lens_k[i];
        // Approximate causal FLOPs when lq == lk
        flops += (2.0 * lq * lk * tc.d + 16.0 * lq * tc.d) * tc.hq;
    }

    if (do_timing) {
        double tflops = (median_ms > 0.0f) ? (flops / (median_ms * 1e-3) / 1e12) : 0.0;
        printf("%-30s | %s | out_r=%.3f lse_r=%.3f | %8.4f ms | %6.2f TFLOPS\n",
               tc.name.c_str(), ok ? "PASS" : "FAIL", max_out_ratio, max_lse_ratio, median_ms, tflops);
    } else {
        printf("%-30s | %s | out_r=%.3f (max=%.5f) lse_r=%.3f (max=%.5f)\n",
               tc.name.c_str(), ok ? "PASS" : "FAIL", max_out_ratio, max_out_abs, max_lse_ratio, max_lse_abs);
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_sink);
    cudaFree(d_out); cudaFree(d_out_ref); cudaFree(d_lse); cudaFree(d_lse_ref);
    cudaFree(d_cu_q); cudaFree(d_cu_k); cudaFree(d_q_to_seq);
    return ok;
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (sm_%d%d, %d SMs, %.1f KB SMEM/SM)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.sharedMemPerMultiprocessor / 1024.0);

    std::vector<TestCase> edge_cases;
    edge_cases.push_back({"hand_sample", 1, 1, 64, {2}, {2}, 1, false});
    edge_cases.push_back({"empty_kv_d64", 48, 8, 64, {7, 0, 65}, {0, 0, 0}, 0, false});
    edge_cases.push_back({"empty_kv_d128", 48, 8, 128, {129, 0, 1}, {0, 0, 0}, 0, false});
    edge_cases.push_back({"empty_kv_d256", 48, 8, 256, {64, 3}, {0, 0}, 0, false});
    edge_cases.push_back({"empty_seq_mixed", 16, 4, 128, {0, 17, 0, 64, 0, 129}, {10, 0, 0, 32, 50, 129}, 0, false});
    edge_cases.push_back({"lq_gt_lk_no_vis", 12, 4, 128, {100, 70}, {30, 0}, 0, false});
    edge_cases.push_back({"lq_lt_lk_decode", 24, 4, 256, {5, 19}, {513, 257}, 0, false});
    edge_cases.push_back({"zero_sink_d128", 48, 8, 128, {63, 129}, {63, 129}, 2, false});
    edge_cases.push_back({"strong_sink_pos_d128", 48, 8, 128, {65, 130}, {65, 130}, 3, false});
    edge_cases.push_back({"strong_sink_neg_d128", 48, 8, 128, {65, 130}, {65, 130}, 4, false});
    edge_cases.push_back({"zero_q_d64", 48, 8, 64, {63, 65}, {63, 65}, 5, false});
    edge_cases.push_back({"zero_q_d256", 16, 4, 256, {33, 129}, {33, 129}, 5, false});
    edge_cases.push_back({"mha_h8_d64", 8, 8, 64, {1, 15, 63, 64, 65, 130}, {1, 15, 63, 64, 65, 130}, 0, false});
    edge_cases.push_back({"mqa_h48_hkv1_d128", 48, 1, 128, {3, 64, 129, 257}, {3, 64, 129, 257}, 0, false});
    edge_cases.push_back({"gqa_h12_hkv4_d256", 12, 4, 256, {7, 63, 65, 191, 193}, {7, 63, 65, 191, 193}, 0, false});

    std::vector<int> b64_s128(64, 128);
    std::vector<int> b64_varlen;
    for (int i = 0; i < 16; ++i) {
        b64_varlen.push_back(63); b64_varlen.push_back(65);
        b64_varlen.push_back(191); b64_varlen.push_back(193);
    }

    std::vector<TestCase> perf_cases;
    perf_cases.push_back({"prefill_b64_s128_d64", 48, 8, 64, b64_s128, b64_s128, 0, true});
    perf_cases.push_back({"prefill_b64_short_varlen_d64", 48, 8, 64, b64_varlen, b64_varlen, 0, true});
    perf_cases.push_back({"prefill_b1_s4096_d128", 48, 8, 128, {4096}, {4096}, 0, true});
    perf_cases.push_back({"prefill_b1_s8192_d128", 48, 8, 128, {8192}, {8192}, 0, true});
    perf_cases.push_back({"prefill_b1_s4097_d256", 48, 8, 256, {4097}, {4097}, 0, true});
    perf_cases.push_back({"prefill_b1_s8191_d256", 48, 8, 256, {8191}, {8191}, 0, true});

    printf("=== Edge Cases (%zu) ===\n", edge_cases.size());
    bool all_ok = true;
    for (const auto& tc : edge_cases) {
        if (!run_test_case(tc, nullptr, false)) all_ok = false;
    }

    printf("\n=== Performance Cases (%zu) ===\n", perf_cases.size());
    float total_ms = 0.0f;
    for (const auto& tc : perf_cases) {
        float ms = 0.0f;
        if (!run_test_case(tc, &ms, true)) all_ok = false;
        total_ms += ms;
    }
    printf("\nTOTAL PERF TIME: %.4f ms | ALL %s\n", total_ms, all_ok ? "PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
