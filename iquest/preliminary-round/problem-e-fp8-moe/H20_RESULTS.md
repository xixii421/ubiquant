# Problem E (`FP8 MoE 正反向加速`) — H20 Submissions & Leaderboard Archive

- **Problem URL**: https://competition.iquestlab.com/contests/preliminary-round/problems/fp8-moe-training-example-v1
- **Target GPU**: NVIDIA H20 (`sm_90a`, 296 TFLOPS FP8 dense)
- **Account**: `@xixii421` (`44 / 100` submits used as of `2026-11-29 15:52`)

## Best & Latest Submissions Summary

### Best Accepted Submission (`cmx1c0ixse5rp9amcndz0dkmu`)
- **URL**: https://competition.iquestlab.com/submissions/cmx1c0ixse5rp9amcndz0dkmu
- **Timestamp**: `2026-11-29 12:21:13.317` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Status**: `Accepted` (`4/4` benchmark cases + `10/10` correctness & FP8 granularity checks passed, Evaluation time `2:21 / 10:00`)
- **Contest Points**: **`964.2918`** (Base 1500 / Max 2250) | **Total GPU Time**: **`100.91 ms`** | **Throughput**: `174,736.45 GFLOPS`

| Test Case | Score (`/562.5` max) | Baseline | H20 Runtime | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| `train-A-uniform` | `232.0283` | `7.77 ms` | `12.55 ms` | `0.619×` |
| `train-A-hot` | `229.7816` | `7.69 ms` | `12.55 ms` | `0.613×` |
| `train-B-uniform` | `251.2620` | `25.43 ms` | `37.95 ms` | `0.670×` |
| `train-B-hot` | `251.2200` | `25.36 ms` | `37.86 ms` | `0.670×` |
| **Total** | **`964.2918`** | `66.25 ms` | **`100.91 ms`** | — |

### Latest Accepted Submission (`cmx1iprbzm1kc1o94ted71fjc`)
- **URL**: https://competition.iquestlab.com/submissions/cmx1iprbzm1kc1o94ted71fjc
- **Timestamp**: `2026-11-29 15:28:48.292` (Beijing time) · `CUDA C++` · `NVIDIA H20`
- **Status**: `Accepted` (`4/4` test cases passed, Evaluation time `1:32 / 10:00`)
- **Contest Points**: `962.1753` | **Total GPU Time**: `101.28 ms` | **Throughput**: `174,375.26 GFLOPS`

| Test Case | Score | Baseline | H20 Runtime |
|---|---:|---:|---:|
| `train-A-uniform` | `232.8093` | `7.77 ms` | `12.51 ms` |
| `train-A-hot` | `229.5853` | `7.69 ms` | `12.56 ms` |
| `train-B-uniform` | `250.2241` | `25.43 ms` | `38.11 ms` |
| `train-B-hot` | `249.5566` | `25.36 ms` | `38.11 ms` |

## Complete Submission History on Problem E (9 Attempts)

| # | Submission ID | Timestamp (Beijing) | Status | Points | Total GPU Time | Throughput | Language |
|---:|---|---|---|---|---:|---:|---|
| 1 | [`cmx1iprbzm1kc1o94ted71fjc`](https://competition.iquestlab.com/submissions/cmx1iprbzm1kc1o94ted71fjc) | `2026-11-29 15:28:48` | `Accepted` | `962.1753` | `101.28 ms` | `174,375.26 GFLOPS` | `CUDA C++ • H20` |
| 2 | [`cmx1i5jqtlery1o94fwqc43uw`](https://competition.iquestlab.com/submissions/cmx1i5jqtlery1o94fwqc43uw) | `2026-11-29 15:13:05` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 3 | [`cmx1djqdyg5yh1o94ywx69fvh`](https://competition.iquestlab.com/submissions/cmx1djqdyg5yh1o94ywx69fvh) | `2026-11-29 13:04:09` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 4 | [`cmx1d837afs079amcfvnc6vcm`](https://competition.iquestlab.com/submissions/cmx1d837afs079amcfvnc6vcm) | `2026-11-29 12:55:05` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 5 | [`cmx1cn8cqf1vrbc5psm1nkk27`](https://competition.iquestlab.com/submissions/cmx1cn8cqf1vrbc5psm1nkk27) | `2026-11-29 12:38:52` | `Wrong Answer` | `—` | `—` | `—` | `CUDA C++ • H20` |
| 6 | **[`cmx1c0ixse5rp9amcndz0dkmu`](https://competition.iquestlab.com/submissions/cmx1c0ixse5rp9amcndz0dkmu)** | `2026-11-29 12:21:13` | **`Accepted`** | **`964.2918`** | **`100.91 ms`** | **`174,736.45 GFLOPS`** | `CUDA C++ • H20` |
| 7 | [`cmx1bpd2qdmbsbc5p62f1ogrt`](https://competition.iquestlab.com/submissions/cmx1bpd2qdmbsbc5p62f1ogrt) | `2026-11-29 12:12:32` | `Accepted` | `828.2182` | `117.20 ms` | `150,043.22 GFLOPS` | `CUDA C++ • H20` |
| 8 | [`cmx1at7h5c5bhv20a25p658f2`](https://competition.iquestlab.com/submissions/cmx1at7h5c5bhv20a25p658f2) | `2026-11-29 11:47:32` | `Accepted` | `828.7217` | `117.19 ms` | `150,141.66 GFLOPS` | `CUDA C++ • H20` |
| 9 | [`cmx1a1qfjauisbc5pjbab4s9q`](https://competition.iquestlab.com/submissions/cmx1a1qfjauisbc5pjbab4s9q) | `2026-11-29 11:26:10` | `Accepted` | `751.3276` | `130.69 ms` | `136,228.12 GFLOPS` | `CUDA C++ • H20` |

## Problem E Leaderboard Snapshot (`2026-11-29 15:52`, 311 Ranked)

- **Our Rank (`@xixii421`)**: **#168 / 311** (`964.2918 pts` · `100.91 ms`, `CUDA C++`, `2026-11-29 12:21:13`)

| Rank | Account | Points | Total GPU Time | Language | Submitted (Beijing) |
|---:|---|---:|---:|---|---|
| 1 | `@ZiChenWang114514` | `1482.8218` | `67.05 ms` | `CUDA C++` | `2026-11-29 15:35:11` |
| 2 | `@QianqiuerQS` | `1479.9635` | `67.16 ms` | `CUDA C++` | `2026-11-29 15:10:18` |
| 3 | `@ackerm0n` | `1459.5587` | `68.15 ms` | `CUDA C++` | `2026-11-29 15:43:43` |
| 4 | `@nick-haoran` | `1458.3760` | `68.04 ms` | `CUDA C++` | `2026-11-29 15:26:40` |
| 5 | `@DragonJadeWave` | `1457.6242` | `68.00 ms` | `CUDA C++` | `2026-11-29 15:24:24` |
| 6 | `@tangent5887` | `1454.4255` | `67.94 ms` | `CUDA C++` | `2026-11-29 15:36:43` |
| 7 | `@Fomak-1012` | `1442.5515` | `68.98 ms` | `CUDA C++` | `2026-11-29 15:00:40` |
| 8 | `@fvliang` | `1425.9186` | `69.37 ms` | `CUDA C++` | `2026-11-29 15:37:14` |
| 9 | `@hf1s` | `1425.2390` | `69.46 ms` | `CUDA C++` | `2026-11-29 15:39:27` |
| 10 | `@GyrumAscend` | `1424.1108` | `69.59 ms` | `CUDA C++` | `2026-11-29 13:37:47` |
