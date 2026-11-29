# Problem B (`Sink Attention: 8 Sink Tokens`) — H20 Submissions & Leaderboard Archive

- **Problem URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/sink-attention-fa3-v1
- **Target GPU**: NVIDIA H20 (`sm_90a`, 78 SMs, 4.0 TB/s HBM3, 60 MB L2, 148 TFLOPS BF16, 296 TOPS INT8/FP8)
- **Account**: `@xixii421` (`44 / 100` submits used as of `2026-11-29 15:48`)

## Latest & Best Accepted Submission (`v18_fa3_d64_4wg_and_bf16_opt`)

- **Submission ID**: [`cmx1iymk9meh0v20as16rk146`](https://competition.iquestlab.com/submissions/cmx1iymk9meh0v20as16rk146)
- **Timestamp / Config**: `2026-11-29 15:35:42.018` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Verdict**: `Accepted` (`6/6` benchmark cases + `6/6` edge cases passed, Evaluation time `0:49 / 5:00`)
- **Total GPU Time**: **`22.91 ms`** (`110,943.86 GFLOPS`)
- **Total Score (`Contest points`)**: **`766.4705`** (New best on Problem B; previous best `738.9362`, `+27.5343 pts`)
- **Code Integrity Verified**: Identical to local [`solution.cu`](solution.cu) / [`versions/v18_fa3_d64_4wg_and_bf16_opt.cu`](versions/v18_fa3_d64_4wg_and_bf16_opt.cu) (`2,042` lines / `89,218` chars).

| Test Case | Score (`/250` max) | Baseline | H20 Runtime | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `prefill_b64_s128_d64` | `167.4119` | `89.63 μs` | **`89.23 μs`** | `1.004×` |
| `prefill_b64_short_varlen_d64` | `181.9470` | `125.92 μs` | **`115.34 μs`** | `1.092×` |
| `prefill_b1_s4096_d128` | `106.7276` | `1.01 ms` | `1.58 ms` | `0.639×` |
| `prefill_b1_s8192_d128` | `99.4954` | `3.61 ms` | `6.05 ms` | `0.597×` |
| `prefill_b1_s4097_d256` | `110.9349` | `2.07 ms` | `3.11 ms` | `0.666×` |
| `prefill_b1_s8191_d256` | `99.9537` | `7.18 ms` | `11.97 ms` | `0.600×` |
| **Total** | **`766.4705`** | `14.09 ms` | **`22.91 ms`** | — |

## Complete Submission History on Problem B (10 Attempts)

| # | Submission ID | Timestamp (Beijing) | Status | Points | Total GPU Time | Throughput | Language |
|---:|---|---|---|---|---:|---:|---|
| 1 | **[`cmx1iymk9meh0v20as16rk146`](https://competition.iquestlab.com/submissions/cmx1iymk9meh0v20as16rk146)** | `2026-11-29 15:35:42` | **`Accepted`** | **`766.4705`** | **`22.91 ms`** | **`110,943.86 GFLOPS`** | `CUDA C++ • H20` |
| 2 | [`cmx1h2k1rk8ukv20as86uf5c7`](https://competition.iquestlab.com/submissions/cmx1h2k1rk8ukv20as86uf5c7) | `2026-11-29 14:42:46` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 3 | [`cmx1dguulfxmt3krjzbbyx09h`](https://competition.iquestlab.com/submissions/cmx1dguulfxmt3krjzbbyx09h) | `2026-11-29 13:01:54` | `Accepted` | `738.9362` | `23.09 ms` | `107,761.06 GFLOPS` | `CUDA C++ • H20` |
| 4 | [`cmx1cu12ffbugq672jeset5ru`](https://competition.iquestlab.com/submissions/cmx1cu12ffbugq672jeset5ru) | `2026-11-29 12:44:09` | `Accepted` | `710.0008` | `22.95 ms` | `104,517.24 GFLOPS` | `CUDA C++ • H20` |
| 5 | [`cmx1cidnof0hev20aeykk7o2a`](https://competition.iquestlab.com/submissions/cmx1cidnof0hev20aeykk7o2a) | `2026-11-29 12:35:06` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 6 | [`cmx1bnjwxdf3n3krjo8s7sf5h`](https://competition.iquestlab.com/submissions/cmx1bnjwxdf3n3krjo8s7sf5h) | `2026-11-29 12:11:08` | `Accepted` | `683.5674` | `23.09 ms` | `101,185.07 GFLOPS` | `CUDA C++ • H20` |
| 7 | [`cmx1ajuplbpbo9amcluggzmhe`](https://competition.iquestlab.com/submissions/cmx1ajuplbpbo9amcluggzmhe) | `2026-11-29 11:40:15` | `Accepted` | `676.1891` | `23.57 ms` | `99,912.70 GFLOPS` | `CUDA C++ • H20` |
| 8 | [`cmx19o9aoa7albc5p1qpbog2j`](https://competition.iquestlab.com/submissions/cmx19o9aoa7albc5p1qpbog2j) | `2026-11-29 11:15:41` | `Accepted` | `580.7624` | `29.33 ms` | `84,526.15 GFLOPS` | `CUDA C++ • H20` |
| 9 | [`cmx19aobn9mp9v20ack2oi4ee`](https://competition.iquestlab.com/submissions/cmx19aobn9mp9v20ack2oi4ee) | `2026-11-29 11:05:08` | `Accepted` | `562.4155` | `29.97 ms` | `82,043.17 GFLOPS` | `CUDA C++ • H20` |
| 10 | [`cmx18y1v78zs29amczqyvw1gl`](https://competition.iquestlab.com/submissions/cmx18y1v78zs29amczqyvw1gl) | `2026-11-29 10:55:19` | `Accepted` | `450.9539` | `40.95 ms` | `64,323.02 GFLOPS` | `CUDA C++ • H20` |

## Problem B Leaderboard Snapshot (`2026-11-29 15:48`, 333 Ranked)

- **Our Rank (`@xixii421`)**: **#72 / 333** (`766.4705 pts` · `22.91 ms`, `CUDA C++`, `2026-11-29 15:35:42`)

| Rank | Account | Points | Total GPU Time | Language | Submitted (Beijing) |
|---:|---|---:|---:|---|---|
| 1 | `@sha7doww` | `1149.3796` | `12.98 ms` | `CUDA C++` | `2026-11-29 15:42:25` |
| 2 | `@hf1s` | `1127.9932` | `12.67 ms` | `CUDA C++` | `2026-11-29 15:00:49` |
| 3 | `@BUKOWSKIREAL` | `1110.4521` | `13.14 ms` | `CUDA C++` | `2026-11-29 14:57:58` |
| 4 | `@ZiChenWang114514` | `1069.5293` | `13.35 ms` | `CUDA C++` | `2026-11-29 15:03:23` |
| 5 | `@fvliang` | `1042.0804` | `13.60 ms` | `CUDA C++` | `2026-11-29 15:16:19` |
| 6 | `@Jurmean` | `1036.2559` | `13.49 ms` | `CUDA C++` | `2026-11-29 15:02:27` |
| 7 | `@nick-haoran` | `1024.4922` | `16.48 ms` | `CUDA C++` | `2026-11-29 14:41:41` |
| 8 | `@gE0650` | `1022.7821` | `13.85 ms` | `CUDA C++` | `2026-11-29 15:29:09` |
| 9 | `@kinyoungW` | `1015.6064` | `14.12 ms` | `CUDA C++` | `2026-11-29 15:23:55` |
| 10 | `@foxnihao` | `1008.4053` | `13.97 ms` | `CUDA C++` | `2026-11-29 13:20:56` |
