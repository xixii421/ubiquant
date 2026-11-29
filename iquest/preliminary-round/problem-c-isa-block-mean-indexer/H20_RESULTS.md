# Problem C (`ISA Block-Mean Indexer`) — H20 Submissions & Leaderboard Archive

- **Problem URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/isa-block-mean-indexer-v1
- **Target GPU**: NVIDIA H20 (`sm_90a`, 78 SMs, 4.0 TB/s HBM3, 60 MB L2, 148 TFLOPS BF16, 296 TOPS INT8/FP8)
- **Account**: `@xixii421` (`44 / 100` submits used as of `2026-11-29 15:52`)

## Latest & Best Accepted Submission (`v8e_bal_h64_2cta`)

- **Submission ID**: [`cmx1itcbfm1k9bc5pu7qbquok`](https://competition.iquestlab.com/submissions/cmx1itcbfm1k9bc5pu7qbquok)
- **Timestamp / Config**: `2026-11-29 15:31:35.457` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Verdict**: `Accepted` (`4/4` test cases passed, Evaluation time `0:39 / 5:00`)
- **Total GPU Time**: **`2.74 ms`** (`58,180.52 GFLOPS`)
- **Total Score (`Contest points`)**: **`1057.6005`** (Base 1500 / Max 2250)
- **Code Integrity Verified**: Matches local [`solution.cu`](solution.cu) / [`versions/v8e_bal_h64_2cta.cu`](versions/v8e_bal_h64_2cta.cu) (`2,877` lines).

| Test Case | Score (`/562.5` max) | Baseline | H20 Runtime | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `prefill_8k` | `234.5971` | `400.72 μs` | `640.55 μs` | `0.626×` |
| `prefill_chunk_8k_32k` | `267.3853` | `1.05 ms` | `1.47 ms` | `0.714×` |
| `decode_b8_16k` | `293.3858` | `42.56 μs` | `54.40 μs` | `0.782×` |
| `decode_b32_128k` | `262.2323` | `404.51 μs` | `578.47 μs` | `0.699×` |
| **Total** | **`1057.6005`** | `1.90 ms` | **`2.74 ms`** | — |

## Complete Submission History on Problem C (8 Attempts)

| # | Submission ID | Timestamp (Beijing) | Status | Points | Total GPU Time | Throughput | Language |
|---:|---|---|---|---|---:|---:|---|
| 1 | **[`cmx1itcbfm1k9bc5pu7qbquok`](https://competition.iquestlab.com/submissions/cmx1itcbfm1k9bc5pu7qbquok)** | `2026-11-29 15:31:35` | **`Accepted`** | **`1057.6005`** | **`2.74 ms`** | **`58,180.52 GFLOPS`** | `CUDA C++ • H20` |
| 2 | [`cmx1gmdsnjkzlbc5pa6naccu0`](https://competition.iquestlab.com/submissions/cmx1gmdsnjkzlbc5pa6naccu0) | `2026-11-29 14:30:11` | `Accepted` | `1016.9812` | `3.05 ms` | `55,740.17 GFLOPS` | `CUDA C++ • H20` |
| 3 | [`cmx1cxr4cfdjkrebct17hk06l`](https://competition.iquestlab.com/submissions/cmx1cxr4cfdjkrebct17hk06l) | `2026-11-29 12:47:03` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 4 | [`cmx1c3oh5eb92q67239g1ozea`](https://competition.iquestlab.com/submissions/cmx1c3oh5eb92q67239g1ozea) | `2026-11-29 12:23:40` | `Accepted` | `764.4171` | `3.87 ms` | `41,529.72 GFLOPS` | `CUDA C++ • H20` |
| 5 | [`cmx1bg34jd75wbc5p1e07jof9`](https://competition.iquestlab.com/submissions/cmx1bg34jd75wbc5p1e07jof9) | `2026-11-29 12:05:19` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 6 | [`cmx1ab8hwb8dab4kc7czrvnj8`](https://competition.iquestlab.com/submissions/cmx1ab8hwb8dab4kc7czrvnj8) | `2026-11-29 11:33:33` | `Accepted` | `596.2808` | `5.29 ms` | `32,463.67 GFLOPS` | `CUDA C++ • H20` |
| 7 | [`cmx18x2k08y1x9amcbec86w13`](https://competition.iquestlab.com/submissions/cmx18x2k08y1x9amcbec86w13) | `2026-11-29 10:54:33` | `Accepted` | `490.5876` | `5.72 ms` | `26,341.60 GFLOPS` | `CUDA C++ • H20` |
| 8 | [`cmx18axuv82no1o9457w5adze`](https://competition.iquestlab.com/submissions/cmx18axuv82no1o9457w5adze) | `2026-11-29 10:37:20` | `Time Limit Exceeded` | `—` | `—` | `—` | `CUDA C++ • H20` |

## `v6` vs `v8e`: Modal H100 vs Real H20 Calibration

| Case | `v6` H100 | `v6` H20 | `v8e` H100 | `v8e` H20 | H20 Delta (`v8e` vs `v6`) |
|---|---:|---:|---:|---:|---:|
| `prefill_8k` | `359.7 μs` | `641.95 μs` | `290.3 μs` | `640.55 μs` | `-1.40 μs` (`-0.2%`) |
| `prefill_chunk_8k_32k` | `935.1 μs` | `1.77 ms` | `677.4 μs` | `1.47 ms` | **`-300 μs` (`-16.9%`)** |
| `decode_b8_16k` | `46.0 μs` | `53.09 μs` | `49.3 μs` | `54.40 μs` | `+1.31 μs` (`+2.5%`) |
| `decode_b32_128k` | `454.2 μs` | `582.64 μs` | `439.1 μs` | `578.47 μs` | `-4.17 μs` (`-0.7%`) |
| **Total** | `1.795 ms` | `3.05 ms` | `1.456 ms` | **`2.74 ms`** | **`-0.31 ms` (`+40.62 pts`)** |

## Problem C Leaderboard Snapshot (`2026-11-29 15:52`, 321 Ranked)

- **Our Rank (`@xixii421`)**: **#105 / 321** (`1057.6005 pts` · `2.74 ms`, `CUDA C++`, `2026-11-29 15:31:35`)

| Rank | Account | Points | Total GPU Time | Language | Submitted (Beijing) |
|---:|---|---:|---:|---|---|
| 1 | `@hf1s` | `1620.8753` | `1.79 ms` | `CUDA C++` | `2026-11-29 15:48:18` |
| 2 | `@sha7doww` | `1599.7596` | `2.10 ms` | `CUDA C++` | `2026-11-29 15:03:36` |
| 3 | `@foxnihao` | `1593.2107` | `1.98 ms` | `CUDA C++` | `2026-11-29 15:08:37` |
| 4 | `@Jerry-1031` | `1571.1444` | `2.20 ms` | `CUDA C++` | `2026-11-29 15:41:41` |
| 5 | `@nick-haoran` | `1560.3101` | `2.31 ms` | `CUDA C++` | `2026-11-29 13:42:33` |
| 6 | `@XwX-Competition` | `1544.6217` | `1.93 ms` | `CUDA C++` | `2026-11-29 15:24:17` |
| 7 | `@HeZeBang` | `1510.8085` | `1.96 ms` | `CUDA C++` | `2026-11-29 15:42:53` |
| 8 | `@kinyoungW` | `1510.3312` | `1.99 ms` | `CUDA C++` | `2026-11-29 15:35:56` |
| 9 | `@Dino1844` | `1506.9982` | `2.06 ms` | `CUDA C++` | `2026-11-29 15:51:01` |
| 10 | `@HyperbolicCurve` | `1504.6089` | `2.14 ms` | `CUDA C++` | `2026-11-29 15:23:03` |
