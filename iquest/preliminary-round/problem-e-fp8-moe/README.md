# IQuest Competition (`preliminary-round`) — Problem E: FP8 MoE Forward + Backward

Complete routed-expert MLP forward and backward (`x, w1, w2, dy -> y, dx, dprobs, dw1, dw2`) using legal blockwise FP8 (`E4M3FN`, `1×128` activations/gradients, `128×128` weights, `1×128` along token axis for wgrad), targeting **NVIDIA H20 (`sm_90a`)**.

## Directory Structure

- `solution.cu` — latest active implementation
- `verify_and_bench.py` — local FP32 reference verification suite (including `check-empty`, `check-small`, `check-A-padding`, `check-situ-precision`, all 6 `check-fp8-*` granularity tests, and `sm_90a` `ptxas -v` spill check)
- `versions/` — archived iterations:
  - `v1_wgmma_fused.cu` — 2-WG Hopper `wgmma.m64n128k32` + fused SiTU-GLU forward/backward + dual quantizers + direct `dw_prev` accumulation
  - `v2_ws_3wg_dblacc.cu` — 3-WG warp specialization (`setmaxnreg` 40/232) + async `mbarrier` (`cp.async.mbarrier.arrive.noinc`) + double-buffered `w_acc[2][64]` (`wgmma_wait_group<1>()`) + 4×4 `__byte_perm` weight transpose
  - `v3_tma_2stream.cu` — Pure Hopper 2D TMA + 1D TMA (`cuTensorMapEncodeTiled` via `cudaGetDriverEntryPointByVersion`) + `24/240` `setmaxnreg` + block-contiguous `[max_m_tiles, DIM, 128]` wgrad layout + zero-SMEM `float2` wgrad epilogue (6 stages) + 2-stream async DAG

## Official NVIDIA H20 Benchmark Progression

| Version | `train-A-uniform` | `train-A-hot` | `train-B-uniform` | `train-B-hot` | **Total GPU Time** | **Contest Points** | Submission |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | `7.77 ms` | `7.69 ms` | `25.43 ms` | `25.36 ms` | `66.25 ms` | `1500.0000` | — |
| `v1_wgmma_fused.cu` | `15.72 ms` | `15.87 ms` | `49.54 ms` | `49.56 ms` | `130.69 ms` | `751.3276` | `cmx1a1qfjauisbc5pjbab4s9q` |
| `v2_ws_3wg_dblacc.cu` | `12.55 ms` | `12.55 ms` | `37.95 ms` | `37.86 ms` | `100.91 ms` | `964.2918` | `cmx1c0ixse5rp9amcndz0dkmu` |
| `v3_tma_2stream.cu` | *evaluating...* | *evaluating...* | *evaluating...* | *evaluating...* | *evaluating...* | *evaluating...* | *pending* |
