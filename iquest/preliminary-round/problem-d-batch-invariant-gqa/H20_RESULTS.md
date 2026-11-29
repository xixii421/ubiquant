# Problem D (`Batch-invariant GQA`) — H20 Submissions & Leaderboard Archive

- **Problem URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/batch-invariant-gqa-example-v1
- **Target GPU**: NVIDIA H20 (`sm_90a`)
- **Account**: `@xixii421` (`44 / 100` submits used as of `2026-11-29 15:52`)

## Latest & Best Accepted Submission (`cmx1hsimrkvn43krjyvofr0uv`)

- **Submission ID**: [`cmx1hsimrkvn43krjyvofr0uv`](https://competition.iquestlab.com/submissions/cmx1hsimrkvn43krjyvofr0uv)
- **Timestamp / Config**: `2026-11-29 15:02:57.367` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Verdict**: `Accepted` (`8/8` benchmark cases + `8/8` invariance & edge checks passed, Evaluation time `4:19 / 5:00`)
- **Total GPU Time**: **`21.65 ms`**
- **Total Score (`Contest points`)**: **`841.7891`** (Base 1000 / Max 1500)

| Test Case | Score (`/187.5` max) | Baseline | H20 Runtime | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `decode_b2_k512` | `134.6410` | `12.96 μs` | **`12.03 μs`** | `1.077×` |
| `decode_b1_k8192` | `111.8590` | `22.34 μs` | `24.96 μs` | `0.895×` |
| `decode_b1_k65536` | `120.3952` | `92.03 μs` | `95.55 μs` | `0.963×` |
| `decode_b4_varlen` | `125.0257` | `155.73 μs` | **`155.70 μs`** | `1.000×` |
| `mixed_decode_prefill4096` | `75.2501` | `2.79 ms` | `4.63 ms` | `0.603×` |
| `mixed_decode_dominant` | `118.2340` | `164.95 μs` | `174.38 μs` | `0.946×` |
| `prefill_b1_q8192` | `82.3069` | `3.98 ms` | `6.05 ms` | `0.658×` |
| `prefill_b4_q2048` | `74.0774` | `6.23 ms` | `10.51 ms` | `0.593×` |
| **Total** | **`841.7891`** | `13.45 ms` | **`21.65 ms`** | — |

## Complete Submission History on Problem D (7 Attempts)

| # | Submission ID | Timestamp (Beijing) | Status | Points | Total GPU Time | Language |
|---:|---|---|---|---|---:|---|
| 1 | **[`cmx1hsimrkvn43krjyvofr0uv`](https://competition.iquestlab.com/submissions/cmx1hsimrkvn43krjyvofr0uv)** | `2026-11-29 15:02:57` | **`Accepted`** | **`841.7891`** | **`21.65 ms`** | `CUDA C++ • H20` |
| 2 | [`cmx1gg8wsje4vb4kcqh9kqzi6`](https://competition.iquestlab.com/submissions/cmx1gg8wsje4vb4kcqh9kqzi6) | `2026-11-29 14:25:25` | `Accepted` | `782.4474` | `23.33 ms` | `CUDA C++ • H20` |
| 3 | [`cmx1c7jraee7e3krj0o7n4kn2`](https://competition.iquestlab.com/submissions/cmx1c7jraee7e3krj0o7n4kn2) | `2026-11-29 12:26:40` | `Accepted` | `703.6989` | `24.91 ms` | `CUDA C++ • H20` |
| 4 | [`cmx1bhucwd6rjb4kcv2w0y400`](https://competition.iquestlab.com/submissions/cmx1bhucwd6rjb4kcv2w0y400) | `2026-11-29 12:06:41` | `Accepted` | `680.1680` | `26.59 ms` | `CUDA C++ • H20` |
| 5 | [`cmx1aquyfc1cc9amc7s36u1za`](https://competition.iquestlab.com/submissions/cmx1aquyfc1cc9amc7s36u1za) | `2026-11-29 11:45:42` | `Wrong Answer` | `—` | `—` | `CUDA C++ • H20` |
| 6 | [`cmx1a5nvnb12m9amcyomvycd5`](https://competition.iquestlab.com/submissions/cmx1a5nvnb12m9amcyomvycd5) | `2026-11-29 11:29:13` | `Accepted` | `690.1856` | `25.18 ms` | `CUDA C++ • H20` |
| 7 | [`cmx19hbru9ua0b4kc2u2mxm20`](https://competition.iquestlab.com/submissions/cmx19hbru9ua0b4kc2u2mxm20) | `2026-11-29 11:10:18` | `Accepted` | `391.3204` | `38.92 ms` | `CUDA C++ • H20` |

## Problem D Leaderboard Snapshot (`2026-11-29 15:52`, 315 Ranked)

- **Our Rank (`@xixii421`)**: **#67 / 315** (`841.7891 pts` · `21.65 ms`, `CUDA C++`, `2026-11-29 15:02:57`)

| Rank | Account | Points | Total GPU Time | Language | Submitted (Beijing) |
|---:|---|---:|---:|---|---|
| 1 | `@hf1s` | `1186.7727` | `13.21 ms` | `CUDA C++` | `2026-11-29 15:34:59` |
| 2 | `@sha7doww` | `1120.0290` | `14.70 ms` | `CUDA C++` | `2026-11-29 15:16:27` |
| 3 | `@HeZeBang` | `1103.4151` | `14.47 ms` | `CUDA C++` | `2026-11-29 15:21:11` |
| 4 | `@kinyoungW` | `1059.5360` | `13.01 ms` | `CUDA C++` | `2026-11-29 15:47:29` |
| 5 | `@Jerry-1031` | `1041.5128` | `15.74 ms` | `CUDA C++` | `2026-11-29 14:32:05` |
| 6 | `@Galuisss` | `1035.0792` | `12.94 ms` | `CUDA C++` | `2026-11-29 14:49:08` |
| 7 | `@Fomak-1012` | `1030.4382` | `15.37 ms` | `CUDA C++` | `2026-11-29 14:42:50` |
| 8 | `@Michael-Jackson666` | `1026.6547` | `13.46 ms` | `CUDA C++` | `2026-11-29 15:42:28` |
| 9 | `@WXLL330` | `1018.1970` | `13.66 ms` | `CUDA C++` | `2026-11-29 14:56:15` |
| 10 | `@ZiChenWang114514` | `1015.5579` | `14.18 ms` | `CUDA C++` | `2026-11-29 14:34:54` |
