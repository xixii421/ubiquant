# IQuest Competition (`preliminary-round`) — Problem E: FP8 MoE Forward + Backward

Complete routed-expert MLP forward and backward (`x, w1, w2, dy -> y, dx, dprobs, dw1, dw2`) using legal blockwise FP8 (`E4M3FN`, `1×128` activations/gradients, `128×128` weights, `1×128` along token axis for wgrad), targeting **NVIDIA H20 (`sm_90a`)**.

## Directory Structure

- `solution.cu` — latest submitted version (`v3_5_tma_clean.cu`; best H20 score remains `versions/v2_ws_3wg_dblacc.cu` at `100.91 ms` / `964.2918 pts`)
- `verify_and_bench.py` — local FP32 reference verification suite (including `check-empty`, `check-small`, `check-A-padding`, `check-situ-precision`, all 6 `check-fp8-*` granularity tests, and `sm_90a` `ptxas -v` spill check)
- `modal_h100_test.py` — ephemeral Modal H100 (`sm_90a`, CUDA 12.8) full correctness, `compute-sanitizer` (`memcheck` / `synccheck` / `initcheck`), `ptxas -v`, and per-kernel `torch.profiler` harness
- `versions/` — archived iterations:
  - `v1_wgmma_fused.cu` — 2-WG Hopper `wgmma.m64n128k32` + fused SiTU-GLU forward/backward + dual quantizers + direct `dw_prev` accumulation
  - `v2_ws_3wg_dblacc.cu` — **Best H20 (`964.2918 pts`, `100.91 ms`)**: 3-WG warp specialization (`setmaxnreg` 40/232) + async `mbarrier` (`cp.async.mbarrier.arrive.noinc`) + double-buffered `w_acc[2][64]` (`wgmma_wait_group<1>()`) + 4×4 `__byte_perm` weight transpose
  - `v3_tma_2stream.cu` — Pure Hopper 2D TMA + 1D `cp.async.bulk` scales + `24/240` `setmaxnreg` + block-contiguous `[max_m_tiles, DIM, 128]` wgrad layout + zero-SMEM `float2` wgrad epilogue (6 stages) + 2-stream async DAG
  - `v3_1_tma_2stream.cu` — Fix `r_tma = max(r, 128)` for `boxDim <= globalDim`
  - `v3_2_tma_1stream.cu` — Revert to single stream 0 + `fence.mbarrier_init.release.cluster` (passed all checks & `compute-sanitizer` on H100 CUDA 12.8 at `39.91 ms`, WA on H20 CUDA 13.0)
  - `v3_3_tma_nospill.cu` — `wgrad` `40/232` + `STAGES=5` + 32KB coalesced `float4` `.cs` epilogue (Modal H100 experiment; `.cs` slowed `wgrad` from `6.13 ms` to `8.54 ms`)
  - `v3_4_hybrid_tma_act.cu` — Diagnostic split: TMA Act×Weight (`24/240` + 1D `cp.async.bulk`) + `v2.1` `cp.async` `wgrad` (0 spills everywhere; H100 `41.97 ms`, WA on H20 — isolated WA to Act×Weight TMA / 1D bulk / `24/240`)
  - `v3_5_tma_clean.cu` — **First Accepted TMA on H20 (`962.1753 pts`, `101.28 ms`)**: based directly on `v2.1`, replacing Act×Weight GEMMs with 2D activation + 3D weight TMA (`r_tma = r_pad + 128`, `setmaxnreg 40/232`, `empty_bar(8)` warp-leader arrival, **no 1D `cp.async.bulk`**, direct `__ldg` scales with `m_valid` guard); all 5 GEMM kernels 0 spills

## Official NVIDIA H20 Benchmark Progression

| Version | Status | `train-A-uniform` | `train-A-hot` | `train-B-uniform` | `train-B-hot` | **Total GPU Time** | **Contest Points** | Submission |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | — | `7.77 ms` | `7.69 ms` | `25.43 ms` | `25.36 ms` | `66.25 ms` | `1500.0000` | — |
| `v1_wgmma_fused.cu` | Accepted (4/4) | `15.72 ms` | `15.87 ms` | `49.54 ms` | `49.56 ms` | `130.69 ms` | `751.3276` | `cmx1a1qfjauisbc5pjbab4s9q` |
| **`v2_ws_3wg_dblacc.cu`** | **Accepted (4/4)** | **`12.55 ms`** | **`12.55 ms`** | **`37.95 ms`** | **`37.86 ms`** | **`100.91 ms`** | **`964.2918`** | `cmx1c0ixse5rp9amcndz0dkmu` |
| `v3_tma_2stream.cu` | Wrong Answer (0/4) | — | — | — | — | — | — | `cmx1cn8cqf1vrbc5psm1nkk27` |
| `v3_1_tma_2stream.cu` | Wrong Answer (0/4) | — | — | — | — | — | — | `cmx1d837afs079amcfvnc6vcm` |
| `v3_2_tma_1stream.cu` | Wrong Answer (0/4) | — | — | — | — | — | — | `cmx1djqdyg5yh1o94ywx69fvh` |
| `v3_4_hybrid_tma_act.cu` | Wrong Answer (0/4) | — | — | — | — | — | — | `cmx1i5jqtlery1o94fwqc43uw` |
| `v3_5_tma_clean.cu` | Accepted (4/4) | — | — | — | — | `101.28 ms` | `962.1753` | *(screenshot verified, 42/100)* |

## Modal H100 (`sm_90a`) Reference Benchmarks & Key Findings

| Version | `train-A-uniform` | `train-A-hot` | `train-B-uniform` | `train-B-hot` | **H100 Total** | Notes |
|---|---:|---:|---:|---:|---:|---|
| `v2_ws_3wg_dblacc.cu` | `6.246 ms` | `6.132 ms` | `18.860 ms` | `18.388 ms` | `49.627 ms` | `wgrad` `6.25 ms` (32.6%), 4 Act GEMMs `10.77 ms` |
| `v3_2_tma_1stream.cu` | `5.018 ms` | `5.012 ms` | `14.959 ms` | `14.920 ms` | `39.909 ms` | 4 Act GEMMs `7.00 ms` (1.54× faster), `wgrad` `6.13 ms` (41.4%, spilled 240B/476B) |
| `v3_4_hybrid_tma_act.cu` | `5.292 ms` | `5.298 ms` | `15.704 ms` | `15.677 ms` | `41.971 ms` | 0 spills across all 5 GEMM kernels |
| `v3_5_tma_clean.cu` | `5.508 ms` | `5.455 ms` | `16.511 ms` | `16.261 ms` | `43.735 ms` | 0 spills; H20 Accepted (`101.28 ms`) — direct `__ldg` per-K scales avoid 1D bulk WA, while H20 (compute-bound, 316 TFLOPS / 4.0 TB/s) sees similar total time to `v2.1` until `wgrad` TMA + `BN=256`/Ping-Pong/2-CTA multicast are applied |
