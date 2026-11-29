# IQuest Competition (`preliminary-round`) — Problem B: Sink Attention (8 Sink Tokens)

Fused causal variable-length FlashAttention-3 forward kernel with 8 shared zero-value sink keys per KV head (`BF16` Q/K/V/sink_key/Out, `FP32` LSE), targeting **NVIDIA H20 (`sm_90a`)**.

- **Problem URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/sink-attention-fa3-v1
- **Target GPU**: NVIDIA H20 (`sm_90a`, 78 SMs, 4.0 TB/s HBM3, 60 MB L2, 228 KB SMEM/SM, 148 TFLOPS BF16 dense / 296 TOPS INT8 & FP8 dense)
- **Best Official Accepted Submission**: [`cmx1iymk9meh0v20as16rk146`](https://competition.iquestlab.com/submissions/cmx1iymk9meh0v20as16rk146) (`2026-11-29 15:35:42` CST · `CUDA C++` · `NVIDIA H20`)
  - **Status**: `Accepted` (`12/12` — 6 edge cases + 6 benchmark cases passed)
  - **Official Score**: **`766.4705 pts`**
  - **Total GPU Time**: **`22.91 ms`** (`110,943.86 GFLOPS`)
  - **Leaderboard Snapshot**: `#70–#71` (`@xixii421`)

---

## Directory Structure

- [`solution.cu`](solution.cu) — Final submitted best version (identical to [`versions/v18_fa3_d64_4wg_and_bf16_opt.cu`](versions/v18_fa3_d64_4wg_and_bf16_opt.cu), 2,042 lines / 89,218 chars, **0 bytes spill across all 10 kernels**)
- [`H20_RESULTS.md`](H20_RESULTS.md) — Detailed H20 submission verification log for `cmx1iymk9meh0v20as16rk146`
- [`modal_h100_test.py`](modal_h100_test.py) — Ephemeral Modal H100 `sm_90a` compile (`ptxas -v` + SASS `GMMA`), 19-case exact FP32 PyTorch reference verifier, and 100-run median benchmark harness
- [`benchmark.cu`](benchmark.cu) / [`verify_pytorch.py`](verify_pytorch.py) — Local CUDA & PyTorch FP32 reference harnesses
- [`versions/`](versions/) — Full archived iteration history (`v1`–`v18`)

---

## Official NVIDIA H20 Submission Progression

| Version | Kernel Architecture | Submission ID | Verdict | Total H20 | Official Score |
|---|---|---|---|---:|---:|
| Official Baseline | Reference FA3 Baseline | — | — | `14.09 ms` | `1000.0000` |
| `v7` | Ampere-style `mma.sync.m16n8k16` + 4-buf `cp.async.cg` + GQA packing | [`cmx18y1v78zs29amczqyvw1gl`](https://competition.iquestlab.com/submissions/cmx18y1v78zs29amczqyvw1gl) | Accepted | `40.95 ms` | `450.9539` |
| `v8` | Hopper `sm_90a` `wgmma.m64n64k16` (1-WG, 128B swizzle) | — | Accepted | `29.97 ms` | `562.4155` |
| `v9` | Pipelined `wgmma` + split full/causal loop | — | Accepted | `29.33 ms` | `580.7624` |
| `v10` / `v11` | 3-WG Warp-Specialized TMA Ping-Pong (`m64n128k16`, `setmaxnreg` 40/232) | — | Accepted | `23.09 ms` | `683.5674` |
| `v12` | `D=64` one-shot TMA + `f16.f16.f16` `P@V` experiment (`D=128`) | [`cmx1cu12ffbugq672jeset5ru`](https://competition.iquestlab.com/submissions/cmx1cu12ffbugq672jeset5ru) | Accepted | `22.95 ms` | `710.0008` |
| `v13` | `D=64` independent 2-WG one-shot + `D=128/256` Concurrent 2-WG (3-stage `D=128`) | [`cmx1dguulfxmt3krjzbbyx09h`](https://competition.iquestlab.com/submissions/cmx1dguulfxmt3krjzbbyx09h) | Accepted | `23.09 ms` | `738.9362` |
| `v16` | Experimental RHT + per-row INT8 `IGMMA` (`cutoff_q=1536`) | [`cmx1h2k1rk8ukv20as86uf5c7`](https://competition.iquestlab.com/submissions/cmx1h2k1rk8ukv20as86uf5c7) | Wrong Answer | — | — (failed case 3 timing acc check) |
| **`v18` (`solution.cu`)** | **Zero-spill `D=64` 2-WG `CHUNK_TILES=6` fine-grained `N` + coalesced LSE & streaming Out + `D=128/256` `3K+3V`/`3K+2V` (`OVERLAP_SINK`) Concurrent FA3** | **[`cmx1iymk9meh0v20as16rk146`](https://competition.iquestlab.com/submissions/cmx1iymk9meh0v20as16rk146)** | **Accepted (12/12)** | **`22.91 ms`** | **`766.4705`** |

### Per-Case NVIDIA H20 Breakdown (`v7` → `v12` → `v13` → `v18` vs Official Baseline)

| Test Case | Official Baseline | `v7` (`mma.sync`) | `v12` | `v13` | **`v18` (`solution.cu`)** | `v18` Score (`/250` max) |
|---|---:|---:|---:|---:|---:|---:|
| `prefill_b64_s128_d64` | `89.63 μs` | `148.91 μs` | `111.47 μs` | `96.66 μs` | **`89.23 μs`** (`1.004×` vs Base) | `167.4119` |
| `prefill_b64_short_varlen_d64` | `125.92 μs` | `179.65 μs` | `132.08 μs` | `123.30 μs` | **`115.34 μs`** (`1.092×` vs Base) | `181.9470` |
| `prefill_b1_s4096_d128` | `1.01 ms` | `2.79 ms` | `1.58 ms` | `1.59 ms` | **`1.58 ms`** | `106.7276` |
| `prefill_b1_s8192_d128` | `3.61 ms` | `10.78 ms` | `6.04 ms` | `6.07 ms` | **`6.05 ms`** (`136.3 TFLOPS`) | `99.4954` |
| `prefill_b1_s4097_d256` | `2.07 ms` | `5.57 ms` | `3.11 ms` | `3.14 ms` | **`3.11 ms`** | `110.9349` |
| `prefill_b1_s8191_d256` | `7.18 ms` | `21.47 ms` | `11.97 ms` | `12.07 ms` | **`11.97 ms`** (`137.8 TFLOPS`) | `99.9537` |
| **TOTAL** | `14.09 ms` | `40.95 ms` | `22.95 ms` | `23.09 ms` | **`22.91 ms`** | **`766.4705`** |

---

## Key Architecture & Optimization Highlights (`solution.cu` = `v18`)

1. **Single-Pass Fused Sink Pre-Seeding (`Q @ K_sink^T` via `wgmma.m64n8k16`)**:
   - Computes all 8 sink logits directly via `wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16` and seeds online softmax `(m, l)` with `O = 0` before any KV tile — zero extra workspace/kernel passes and exact empty-KV / zero-visible-key handling.
2. **GQA Head Packing (`u = local_q * group + head_r`) + Compile-Time `FIXED_GROUP = 6`**:
   - Packs all 6 query heads sharing KV head `g` along the CTA `M` dimension (`BM = 128`, `BM_WG = 64`), minimizing causal diagonal padding waste on varlen/short sequences with a general `FastDivmod` path for arbitrary MHA/GQA/MQA.
3. **`D = 64` 2-WG One-Shot TMA (`sink_fa3_d64_2wg_fast_kernel`, 2 CTAs/SM, 0 spills)**:
   - Parallel Cycle-0 launch: `mbar_init`, `tma_k64`/`tma_v64` K/V loads, `sSink` (`cp.async.ca`), and `Q(ci=0)` (`cp.async.cg`) all launch concurrently (`cp_async_wait<1>()`).
   - `CHUNK_TILES = 6` halves K/V TMA loads on `s128_d64` (`512` CTAs) and cuts `varlen_d64` from `2560` to `1024` CTAs with reversed chunk scheduling (heavy `L=191/193` tails first, `L=63/65` last).
   - Fine-grained causal `N ∈ {16, 32, 48, 64, 80, 96, 128}` and `N_hi ∈ {64, 80, 128}` (`L=193` tail uses `m64n80k16` instead of `m64n128k16`), cutting wasted causal FLOPs by ~15% with **0 bytes spill**.
   - **Coalesced LSE writeback** (transposed per `(hr, q_loc)` in SMEM to eliminate 32 KB-strided L2 write amplification) + `fast_log2` + streaming `st.global.cs.v4.u32` `Out` writeback.
   - Beats Official Baseline on **both** `D=64` H20 cases (`89.23 μs` vs `89.63 μs`, `115.34 μs` vs `125.92 μs`).
4. **`D = 128` & `D = 256` 3-WG Warp-Specialized Hopper FA3 (`sink_fa3_ws_concurrent_opt_kernel`, 0 spills)**:
   - Producer WG (`setmaxnreg.dec 40`) leads K by 1 stage ahead of V over 3D 128B-swizzled TMA descriptors (`3K+3V` in 226 KB SMEM for `D=128`; `3K+2V` in 224 KB SMEM for `D=256` by overlapping `sSink` with `sV[1]` gated by `mbar_sink_done`).
   - 2 Consumer WGs (`setmaxnreg.inc 232`) run concurrently with intra-WG `QK(t+1)` + `PV(t)` overlap via `wgmma_wait<1>()` (Softmax runs in parallel with `PV`), split unmasked full-tile vs masked diagonal loops, and per-WG private `sQ_wg` reused for zero-inter-WG-sync coalesced `Out` + `LSE` epilogue.
   - Achieves **137.8 TFLOPS** on NVIDIA H20 (**93.1% of H20's 148 TFLOPS nominal BF16 peak**) and **589.2 TFLOPS** on Modal H100 (`5.52 ms` total on H100, **19/19 exact FP32 reference PASS**, `lse_r = 0.000`).

---

## Key Hardware Findings (Modal H100 + NVIDIA H20)

- **BF16 Roofline on H20**: Pure BF16 `wgmma` on H20 saturates at ~136–138 TFLOPS (92–93% of 148 TFLOPS nominal BF16 peak), and `wgmma.f16.f16.f16` (`v12`) runs at the same 1× (148 TFLOPS) rate on H20.
- **296-TOPS Quantization Experiments**:
  - FP8 E4M3 (`QGMMA`) fails strict FP32 tolerances (`5e-3 + 2e-2*|ref|`, `1e-3 + 1e-3*|lse_ref|`) by `5×–15×` on `N(0, 1)`.
  - Per-row RHT+INT8 (`v16`) reached `out_r = 0.979` on seed 1234 and failed on judge case 3 (`prefill_b1_s4096_d128`).
  - Finer blockwise `H32-INT8(g=32)` for `Q@K^T` + `k32-block u8×i8` for `P@V` (`q >= 1024`) was verified in simulation to pass 4/4 `N(0, 1)` seeds with `0` fails (`out_r = 0.666–0.909`, `lse_r = 0.307–0.417`), noted here as the candidate direction if revisiting for >220 TFLOPS on H20.
