#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <vector>
#include <algorithm>

constexpr int D = 128;
constexpr int G = 6;
constexpr int MAX_BATCH = 8;
constexpr int MAX_HKV = 8;
constexpr int MAX_SPLITS = 64;
constexpr float LN2 = 0.6931471805599453f;
constexpr float SCALE_LOG2E = 0.12751743173355548f;

__device__ __forceinline__ float ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float canon_zero(float x) {
    uint32_t u = __float_as_uint(x);
    return ((u & 0x7fffffffu) == 0u) ? 0.0f : x;
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ldcg_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __host__ __forceinline__ int get_split_size_v2(int vis) {
    if (vis <= 128) return 128;      // 1 split
    if (vis <= 512) return 64;       // 512 -> 8 splits (B=2 -> 128 CTAs!)
    if (vis <= 2048) return 128;     // 2048 -> 16 splits
    if (vis <= 4096) return 256;     // 4096 -> 16 splits
    if (vis <= 8192) return 256;     // 8192 -> 32 splits (256 CTAs)
    if (vis <= 16384) return 512;    // 16384 -> 32 splits
    if (vis <= 32768) return 864;    // 32768 -> 38 splits
    return 1696;                     // 65536 -> 39 splits (312 CTAs = 4*78 SMs!)
}

// 1 WARP (32 threads) per KV token: lane 0..31 owns 4 dims [lane*4 .. lane*4+3] (8 bytes = uint2!)
// 32 * 8 bytes = 256 bytes = 2 exact cache lines, 100% coalesced!
// Q[6][4] = 24 regs, O[6][4] = 24 regs -> ~80 regs/thread -> 6-8 CTAs/SM = 24-32 warps/SM!!
template <int NUM_WARPS, int UNROLL_K>
__global__ void __launch_bounds__(NUM_WARPS * 32, 4)
decode_warp32_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int* __restrict__ cu_q,
    const int* __restrict__ cu_k,
    const int* __restrict__ q_pos,
    const int* __restrict__ is_decode,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ ws_O,
    float* __restrict__ ws_m,
    float* __restrict__ ws_l,
    int* __restrict__ ws_counters,
    int batch, int hq, int hkv)
{
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    const int hkv_idx = blockIdx.x;
    const int global_split = blockIdx.y;

    int q_row = -1, k_start = 0, vis = 0, split_id = 0, num_splits = 1, split_size = 128, slot_req = 0;
    int acc_splits = 0;
    for (int b = 0; b < batch; ++b) {
        if (is_decode[b] == 0) continue;
        int qs = cu_q[b], qe = cu_q[b + 1];
        int ks = cu_k[b], lk = cu_k[b + 1] - ks;
        for (int qr = qs; qr < qe; ++qr) {
            int v = q_pos[qr] + 1;
            if (v > lk) v = lk;
            if (v < 0) v = 0;
            int ssz = get_split_size_v2(v);
            int ns = (v == 0) ? 1 : ((v + ssz - 1) / ssz);
            if (global_split < acc_splits + ns) {
                q_row = qr; k_start = ks; vis = v;
                split_id = global_split - acc_splits; num_splits = ns; split_size = ssz;
                goto found;
            }
            acc_splits += ns;
            slot_req++;
        }
    }
    return;

found:
    const int tid = threadIdx.x;
    if (vis == 0) {
        for (int i = tid; i < G * D; i += NUM_THREADS) {
            int g = i / D, d = i % D;
            O[((size_t)q_row * hq + hkv_idx * G + g) * D + d] = __float2bfloat16(0.0f);
        }
        if (tid < G) LSE[(size_t)q_row * hq + hkv_idx * G + tid] = -INFINITY;
        return;
    }

    const int split_start = split_id * split_size;
    int split_end = split_start + split_size;
    if (split_end > vis) split_end = vis;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Load Q[6, 4 dims] into FP32 registers (24 regs, pre-scaled by SCALE_LOG2E!)
    float q_r[G][4];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const __nv_bfloat16* qp = Q + ((size_t)q_row * hq + hkv_idx * G + g) * D + lane * 4;
        uint2 qv = *reinterpret_cast<const uint2*>(qp);
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        float2 f0 = __bfloat1622float2(qb[0]);
        float2 f1 = __bfloat1622float2(qb[1]);
        q_r[g][0] = f0.x * SCALE_LOG2E;
        q_r[g][1] = f0.y * SCALE_LOG2E;
        q_r[g][2] = f1.x * SCALE_LOG2E;
        q_r[g][3] = f1.y * SCALE_LOG2E;
    }

    float o_r[G][4];
    float m_r[G];
    float l_r[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m_r[g] = -INFINITY;
        l_r[g] = 0.0f;
        o_r[g][0] = 0.f; o_r[g][1] = 0.f; o_r[g][2] = 0.f; o_r[g][3] = 0.f;
    }

    const size_t kv_stride = (size_t)hkv * D;
    const __nv_bfloat16* K_base = K + (size_t)k_start * kv_stride + hkv_idx * D + lane * 4;
    const __nv_bfloat16* V_base = V + (size_t)k_start * kv_stride + hkv_idx * D + lane * 4;

    int k_idx = split_start + warp_id;
    constexpr int STRIDE_K = NUM_WARPS;

    // Main loop: UNROLL_K tokens per warp per iteration!
    for (; k_idx + (UNROLL_K - 1) * STRIDE_K < split_end; k_idx += UNROLL_K * STRIDE_K) {
        uint2 kv[UNROLL_K], vv[UNROLL_K];
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            kv[u] = ldcg_u2(K_base + (size_t)(k_idx + u * STRIDE_K) * kv_stride);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            vv[u] = ldcg_u2(V_base + (size_t)(k_idx + u * STRIDE_K) * kv_stride);
        }

        float kf[UNROLL_K][4];
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv[u]);
            float2 f0 = __bfloat1622float2(kb[0]);
            float2 f1 = __bfloat1622float2(kb[1]);
            kf[u][0] = f0.x; kf[u][1] = f0.y; kf[u][2] = f1.x; kf[u][3] = f1.y;
        }

        float vf[UNROLL_K][4];
        #pragma unroll
        for (int u = 0; u < UNROLL_K; ++u) {
            const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv[u]);
            float2 f0 = __bfloat1622float2(vb[0]);
            float2 f1 = __bfloat1622float2(vb[1]);
            vf[u][0] = f0.x; vf[u][1] = f0.y; vf[u][2] = f1.x; vf[u][3] = f1.y;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float sc[UNROLL_K];
            #pragma unroll
            for (int u = 0; u < UNROLL_K; ++u) {
                float s = q_r[g][0] * kf[u][0];
                s = fmaf(q_r[g][1], kf[u][1], s);
                s = fmaf(q_r[g][2], kf[u][2], s);
                s = fmaf(q_r[g][3], kf[u][3], s);
                s += __shfl_xor_sync(0xffffffff, s, 1);
                s += __shfl_xor_sync(0xffffffff, s, 2);
                s += __shfl_xor_sync(0xffffffff, s, 4);
                s += __shfl_xor_sync(0xffffffff, s, 8);
                s += __shfl_xor_sync(0xffffffff, s, 16);
                sc[u] = s;
            }
            float mt = sc[0];
            #pragma unroll
            for (int u = 1; u < UNROLL_K; ++u) mt = fmaxf(mt, sc[u]);
            float m_new = fmaxf(m_r[g], mt);

            float p[UNROLL_K];
            float lp = 0.0f;
            #pragma unroll
            for (int u = 0; u < UNROLL_K; ++u) {
                p[u] = ex2_ftz(sc[u] - m_new);
                lp += p[u];
            }
            if (m_new > m_r[g]) {
                float alpha = (l_r[g] == 0.0f) ? 0.0f : ex2_ftz(m_r[g] - m_new);
                l_r[g] = l_r[g] * alpha + lp;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float ov = o_r[g][j] * alpha;
                    #pragma unroll
                    for (int u = 0; u < UNROLL_K; ++u) ov = fmaf(p[u], vf[u][j], ov);
                    o_r[g][j] = ov;
                }
                m_r[g] = m_new;
            } else {
                l_r[g] += lp;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float ov = o_r[g][j];
                    #pragma unroll
                    for (int u = 0; u < UNROLL_K; ++u) ov = fmaf(p[u], vf[u][j], ov);
                    o_r[g][j] = ov;
                }
            }
        }
    }

    // Remainder tokens
    for (; k_idx < split_end; k_idx += STRIDE_K) {
        uint2 kv0 = ldcg_u2(K_base + (size_t)k_idx * kv_stride);
        uint2 vv0 = ldcg_u2(V_base + (size_t)k_idx * kv_stride);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv0);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv0);
        float2 kf0 = __bfloat1622float2(kb[0]), kf1 = __bfloat1622float2(kb[1]);
        float2 vf0 = __bfloat1622float2(vb[0]), vf1 = __bfloat1622float2(vb[1]);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = q_r[g][0] * kf0.x;
            s = fmaf(q_r[g][1], kf0.y, s);
            s = fmaf(q_r[g][2], kf1.x, s);
            s = fmaf(q_r[g][3], kf1.y, s);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            s += __shfl_xor_sync(0xffffffff, s, 4);
            s += __shfl_xor_sync(0xffffffff, s, 8);
            s += __shfl_xor_sync(0xffffffff, s, 16);
            float m_new = fmaxf(m_r[g], s);
            float p0 = ex2_ftz(s - m_new);
            if (m_new > m_r[g]) {
                float alpha = (l_r[g] == 0.0f) ? 0.0f : ex2_ftz(m_r[g] - m_new);
                l_r[g] = l_r[g] * alpha + p0;
                o_r[g][0] = fmaf(p0, vf0.x, o_r[g][0] * alpha);
                o_r[g][1] = fmaf(p0, vf0.y, o_r[g][1] * alpha);
                o_r[g][2] = fmaf(p0, vf1.x, o_r[g][2] * alpha);
                o_r[g][3] = fmaf(p0, vf1.y, o_r[g][3] * alpha);
                m_r[g] = m_new;
            } else {
                l_r[g] += p0;
                o_r[g][0] = fmaf(p0, vf0.x, o_r[g][0]);
                o_r[g][1] = fmaf(p0, vf0.y, o_r[g][1]);
                o_r[g][2] = fmaf(p0, vf1.x, o_r[g][2]);
                o_r[g][3] = fmaf(p0, vf1.y, o_r[g][3]);
            }
        }
    }

    __shared__ float smem_wO[NUM_WARPS][G][D];
    __shared__ float smem_wm[NUM_WARPS][G];
    __shared__ float smem_wl[NUM_WARPS][G];
    __shared__ int is_last_flag;

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            smem_wm[warp_id][g] = m_r[g];
            smem_wl[warp_id][g] = l_r[g];
        }
        smem_wO[warp_id][g][lane * 4 + 0] = o_r[g][0];
        smem_wO[warp_id][g][lane * 4 + 1] = o_r[g][1];
        smem_wO[warp_id][g][lane * 4 + 2] = o_r[g][2];
        smem_wO[warp_id][g][lane * 4 + 3] = o_r[g][3];
    }
    __syncthreads();

    const int slot = slot_req * MAX_HKV + hkv_idx;
    if (tid < D) {
        float sm[G], sl[G], so[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float mg = -INFINITY;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float mw = smem_wm[w][g];
                if (mw > mg) mg = mw;
            }
            float lg = 0.0f, og = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                float lw = smem_wl[w][g];
                if (lw > 0.0f) {
                    float sw = ex2_ftz(smem_wm[w][g] - mg);
                    lg = fmaf(lw, sw, lg);
                    og = fmaf(smem_wO[w][g][tid], sw, og);
                }
            }
            sm[g] = mg; sl[g] = lg; so[g] = og;
        }
        if (num_splits == 1) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                int h = hkv_idx * G + g;
                O[((size_t)q_row * hq + h) * D + tid] = __float2bfloat16_rn(canon_zero(so[g] / sl[g]));
                if (tid == 0) LSE[(size_t)q_row * hq + h] = canon_zero(sm[g] * LN2 + logf(sl[g]));
            }
            return;
        }
        const size_t bm = ((size_t)slot * MAX_SPLITS + split_id) * G;
        const size_t bo = bm * D;
        #pragma unroll
        for (int g = 0; g < G; ++g) ws_O[bo + g * D + tid] = so[g];
        if (tid < G) {
            ws_m[bm + tid] = sm[tid];
            ws_l[bm + tid] = sl[tid];
        }
    }
    if (num_splits == 1) return;

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        int done = atomicAdd(&ws_counters[slot], 1) + 1;
        is_last_flag = (done == num_splits) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_flag) return;
    if (tid == 0) ws_counters[slot] = 0;

    __shared__ float smem_sw[MAX_SPLITS][G];
    __shared__ float smem_inv_l[G];

    if (tid < G) {
        int g = tid;
        const size_t base_m = (size_t)slot * MAX_SPLITS * G;
        float mg = -INFINITY;
        for (int s = 0; s < num_splits; ++s) {
            float ms = ldcg_f32(&ws_m[base_m + s * G + g]);
            if (ms > mg) mg = ms;
        }
        float lg = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ms = ldcg_f32(&ws_m[base_m + s * G + g]);
            float ls = ldcg_f32(&ws_l[base_m + s * G + g]);
            float w = ex2_ftz(ms - mg);
            smem_sw[s][g] = w;
            lg = fmaf(ls, w, lg);
        }
        smem_inv_l[g] = 1.0f / lg;
        LSE[(size_t)q_row * hq + hkv_idx * G + g] = canon_zero(mg * LN2 + logf(lg));
    }
    __syncthreads();

    if (tid < D) {
        const size_t base_o = (size_t)slot * MAX_SPLITS * G * D;
        float acc[G] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < num_splits; ++s) {
            const size_t off = base_o + (size_t)s * G * D + tid;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = fmaf(ldcg_f32(&ws_O[off + g * D]), smem_sw[s][g], acc[g]);
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int h = hkv_idx * G + g;
            O[((size_t)q_row * hq + h) * D + tid] = __float2bfloat16_rn(canon_zero(acc[g] * smem_inv_l[g]));
        }
    }
}

int main() {
    const int hq = 48, hkv = 8;
    const int max_k = 131072;
    __nv_bfloat16 *dQ, *dK, *dV, *dO;
    float *dLSE, *wsO, *wsm, *wsl;
    int *dCuQ, *dCuK, *dQpos, *dIsDec, *wsCnt, *l2;
    cudaMalloc(&dQ, 8 * hq * D * 2);
    cudaMalloc(&dK, (size_t)max_k * hkv * D * 2);
    cudaMalloc(&dV, (size_t)max_k * hkv * D * 2);
    cudaMalloc(&dO, 8 * hq * D * 2);
    cudaMalloc(&dLSE, 8 * hq * 4);
    cudaMalloc(&dCuQ, 16 * 4);
    cudaMalloc(&dCuK, 16 * 4);
    cudaMalloc(&dQpos, 16 * 4);
    cudaMalloc(&dIsDec, 16 * 4);
    cudaMalloc(&wsO, (size_t)MAX_BATCH * MAX_HKV * MAX_SPLITS * G * D * 4);
    cudaMalloc(&wsm, (size_t)MAX_BATCH * MAX_HKV * MAX_SPLITS * G * 4);
    cudaMalloc(&wsl, (size_t)MAX_BATCH * MAX_HKV * MAX_SPLITS * G * 4);
    cudaMalloc(&wsCnt, MAX_BATCH * MAX_HKV * 4);
    cudaMemset(wsCnt, 0, MAX_BATCH * MAX_HKV * 4);
    cudaMalloc(&l2, 32 * 1024 * 1024 * 4);

    struct Case { const char* name; std::vector<int> ks; };
    std::vector<Case> cases = {
        {"decode_b2_k512", {512, 512}},
        {"decode_b1_k8192", {8192}},
        {"decode_b1_k65536", {65536}},
        {"decode_b4_varlen", {4096, 16384, 32768, 65536}},
    };

    for (auto& c : cases) {
        int B = c.ks.size();
        std::vector<int> cuq(B + 1, 0), cuk(B + 1, 0), qp(B), isd(B, 1);
        int tot_splits = 0;
        for (int i = 0; i < B; ++i) {
            cuq[i + 1] = i + 1;
            cuk[i + 1] = cuk[i] + c.ks[i];
            qp[i] = c.ks[i] - 1;
            int ssz = get_split_size_v2(c.ks[i]);
            tot_splits += (c.ks[i] + ssz - 1) / ssz;
        }
        cudaMemcpy(dCuQ, cuq.data(), (B + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dCuK, cuk.data(), (B + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dQpos, qp.data(), B * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dIsDec, isd.data(), B * 4, cudaMemcpyHostToDevice);

        auto bench = [&](const char* tag, auto fn) {
            for (int i = 0; i < 10; ++i) fn();
            cudaDeviceSynchronize();
            std::vector<float> ts;
            for (int i = 0; i < 50; ++i) {
                cudaMemset(l2, 0, 32 * 1024 * 1024 * 4);
                cudaEvent_t s, e;
                cudaEventCreate(&s); cudaEventCreate(&e);
                cudaEventRecord(s);
                fn();
                cudaEventRecord(e);
                cudaEventSynchronize(e);
                float ms; cudaEventElapsedTime(&ms, s, e);
                ts.push_back(ms * 1000.0f);
                cudaEventDestroy(s); cudaEventDestroy(e);
            }
            std::sort(ts.begin(), ts.end());
            double gb = (double)cuk[B] * hkv * D * 2 * 2 / 1e9;
            printf("  %-18s %-12s : %7.2f us  (%.2f TB/s)\n", c.name, tag, ts[25], gb / (ts[25] * 1e-6) / 1000.0);
        };

        bench("W32_4w_u2", [&]() {
            decode_warp32_kernel<4, 2><<<dim3(hkv, tot_splits), 128>>>(
                dQ, dK, dV, dCuQ, dCuK, dQpos, dIsDec, dO, dLSE, wsO, wsm, wsl, wsCnt, B, hq, hkv);
        });
        bench("W32_4w_u4", [&]() {
            decode_warp32_kernel<4, 4><<<dim3(hkv, tot_splits), 128>>>(
                dQ, dK, dV, dCuQ, dCuK, dQpos, dIsDec, dO, dLSE, wsO, wsm, wsl, wsCnt, B, hq, hkv);
        });
        bench("W32_8w_u2", [&]() {
            decode_warp32_kernel<8, 2><<<dim3(hkv, tot_splits), 256>>>(
                dQ, dK, dV, dCuQ, dCuK, dQpos, dIsDec, dO, dLSE, wsO, wsm, wsl, wsCnt, B, hq, hkv);
        });
    }
    return 0;
}
