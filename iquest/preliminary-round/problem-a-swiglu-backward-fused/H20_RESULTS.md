# Problem A (`Grouped GEMM + SwiGLU 反向融合`) — H20 Submissions & Leaderboard Archive

- **Problem URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/q1-swiglu-backward-fused-v1
- **Account**: `@xixii421` (`CUDA C++`, `NVIDIA H20`)
- **Snapshot Time**: `2026-11-29 15:48` (Beijing time)

## Best & Latest Submissions Summary

### Best Accepted Submission (`cmx1afjpmbhrh9amcu91pmbtg`)
- **URL**: https://competition.iquestlab.com/submissions/cmx1afjpmbhrh9amcu91pmbtg
- **Timestamp**: `2026-11-29 11:36:54.925` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Status**: `Accepted` (`8/8` test cases passed, Evaluation time `2:47 / 5:00`)
- **Contest Points**: **`887.5414`** | **Total GPU Time**: **`22.35 ms`** | **Throughput**: `124,586.86 GFLOPS`

| Test Case | Score (`/187.5` max) | Baseline | Runtime | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `shape-a-near_uniform-avg256` | `105.3703` | `294.01 μs` | `348.79 μs` | `0.843×` |
| `shape-a-near_uniform-avg2048` | `118.6188` | `2.12 ms` | `2.24 ms` | `0.946×` |
| `shape-a-very_skewed-avg256` | `106.2145` | `296.56 μs` | `349.01 μs` | `0.850×` |
| `shape-a-very_skewed-avg2048` | `116.4527` | `2.13 ms` | `2.29 ms` | `0.930×` |
| `shape-b-near_uniform-avg256` | `106.1953` | `954.76 μs` | `1.12 ms` | `0.852×` |
| `shape-b-near_uniform-avg2048` | `113.5093` | `6.76 ms` | `7.44 ms` | `0.909×` |
| `shape-b-very_skewed-avg256` | `107.1553` | `959.59 μs` | `1.12 ms` | `0.857×` |
| `shape-b-very_skewed-avg2048` | `114.0252` | `6.79 ms` | `7.44 ms` | `0.913×` |
| **Total** | **`887.5414`** | `~19.50 ms` | **`22.35 ms`** | — |

### Latest Submission (`cmx1ikcwflycfv20ainucjljg`)
- **URL**: https://competition.iquestlab.com/submissions/cmx1ikcwflycfv20ainucjljg
- **Timestamp**: `2026-11-29 15:24:36.305` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Status**: `Accepted` (`8/8` test cases passed, Evaluation time `2:29 / 5:00`)
- **Contest Points**: `784.2523` | **Total GPU Time**: `24.69 ms` | **Throughput**: `109,848.98 GFLOPS`

| Test Case | Score | Baseline | Runtime |
|---|---:|---:|---:|
| `shape-a-near_uniform-avg256` | `81.3808` | `294.01 μs` | `451.60 μs` |
| `shape-a-near_uniform-avg2048` | `102.7103` | `2.12 ms` | `2.58 ms` |
| `shape-a-very_skewed-avg256` | `96.6648` | `296.56 μs` | `383.49 μs` |
| `shape-a-very_skewed-avg2048` | `100.7392` | `2.13 ms` | `2.65 ms` |
| `shape-b-near_uniform-avg256` | `91.7190` | `954.76 μs` | `1.30 ms` |
| `shape-b-near_uniform-avg2048` | `105.4475` | `6.76 ms` | `8.01 ms` |
| `shape-b-very_skewed-avg256` | `101.2493` | `959.59 μs` | `1.18 ms` |
| `shape-b-very_skewed-avg2048` | `104.3414` | `6.79 ms` | `8.13 ms` |

## Complete Submission History on Problem A (10 Attempts)

| # | Submission ID | Timestamp (Beijing) | Status | Points | Total GPU Time | Throughput | Language |
|---:|---|---|---|---|---:|---:|---|
| 1 | [`cmx1ikcwflycfv20ainucjljg`](https://competition.iquestlab.com/submissions/cmx1ikcwflycfv20ainucjljg) | `2026-11-29 15:24:36` | `Accepted` | `784.2523` | `24.69 ms` | `109,848.98 GFLOPS` | `CUDA C++ • H20` |
| 2 | [`cmx1hywo8l5uzrebcepmbc38l`](https://competition.iquestlab.com/submissions/cmx1hywo8l5uzrebcepmbc38l) | `2026-11-29 15:07:55` | `Accepted` | `866.0805` | `22.41 ms` | `121,303.17 GFLOPS` | `CUDA C++ • H20` |
| 3 | [`cmx1h813xkcf3q672awmiboad`](https://competition.iquestlab.com/submissions/cmx1h813xkcf3q672awmiboad) | `2026-11-29 14:47:01` | `Accepted` | `853.0625` | `22.97 ms` | `119,502.63 GFLOPS` | `CUDA C++ • H20` |
| 4 | [`cmx1bbpw1d0z99amcgadciq5o`](https://competition.iquestlab.com/submissions/cmx1bbpw1d0z99amcgadciq5o) | `2026-11-29 12:01:55` | `Accepted` | `821.1627` | `23.44 ms` | `114,667.72 GFLOPS` | `CUDA C++ • H20` |
| 5 | **[`cmx1afjpmbhrh9amcu91pmbtg`](https://competition.iquestlab.com/submissions/cmx1afjpmbhrh9amcu91pmbtg)** | `2026-11-29 11:36:54` | **`Accepted`** | **`887.5414`** | **`22.35 ms`** | **`124,586.86 GFLOPS`** | `CUDA C++ • H20` |
| 6 | [`cmx1accy2bd02q672hni962ob`](https://competition.iquestlab.com/submissions/cmx1accy2bd02q672hni962ob) | `2026-11-29 11:34:26` | `Accepted` | `828.0820` | `23.73 ms` | `116,172.35 GFLOPS` | `CUDA C++ • H20` |
| 7 | [`cmx19qoagadevv20ak5n347n3`](https://competition.iquestlab.com/submissions/cmx19qoagadevv20ak5n347n3) | `2026-11-29 11:17:34` | `Accepted` | `808.3225` | `24.83 ms` | `113,493.49 GFLOPS` | `CUDA C++ • H20` |
| 8 | [`cmx19d7nk9nhfb4kckwyrpmwi`](https://competition.iquestlab.com/submissions/cmx19d7nk9nhfb4kckwyrpmwi) | `2026-11-29 11:07:06` | `Accepted` | `811.3964` | `24.00 ms` | `113,768.07 GFLOPS` | `CUDA C++ • H20` |
| 9 | [`cmx18tbho8wf61o9410icfkn9`](https://competition.iquestlab.com/submissions/cmx18tbho8wf61o9410icfkn9) | `2026-11-29 10:51:38` | `Accepted` | `524.6189` | `37.59 ms` | `73,629.14 GFLOPS` | `CUDA C++ • H20` |
| 10 | [`cmx17pz4l72ju9amce4d7fyst`](https://competition.iquestlab.com/submissions/cmx17pz4l72ju9amce4d7fyst) | `2026-11-29 10:21:02` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |

## Problem A Leaderboard Snapshot (`2026-11-29 15:48`, 356 Ranked)

- **Our Rank (`@xixii421`)**: **#243 / 356** (`887.5414 pts` · `22.35 ms`, `CUDA C++`, `2026-11-29 11:36:54`)

| Rank | Account | Points | Total GPU Time | Language | Submitted (Beijing) |
|---:|---|---:|---:|---|---|
| 1 | `@BUKOWSKIREAL` | `1280.1791` | `16.18 ms` | `CUDA C++` | `2026-11-29 15:04:37` |
| 2 | `@QianqiuerQS` | `1278.4418` | `15.78 ms` | `CUDA C++` | `2026-11-29 15:22:13` |
| 3 | `@HyperbolicCurve` | `1265.7342` | `16.02 ms` | `CUDA C++` | `2026-11-29 15:11:26` |
| 4 | `@kinyoungW` | `1262.1479` | `16.17 ms` | `CUDA C++` | `2026-11-29 15:37:12` |
| 5 | `@pixeli99` | `1254.9486` | `16.46 ms` | `CUDA C++` | `2026-11-29 13:52:52` |
| 6 | `@unrestrainedpointer` | `1250.9793` | `16.49 ms` | `CUDA C++` | `2026-11-29 15:28:24` |
| 7 | `@ackerm0n` | `1249.3232` | `16.07 ms` | `CUDA C++` | `2026-11-29 15:26:31` |
| 8 | `@JZSAWYER` | `1229.9850` | `16.56 ms` | `CUDA C++` | `2026-11-29 14:38:53` |
| 9 | `@hf1s` | `1227.7398` | `16.42 ms` | `CUDA C++` | `2026-11-29 15:29:04` |
| 10 | `@Galuisss` | `1224.4190` | `16.54 ms` | `CUDA C++` | `2026-11-29 15:15:33` |
