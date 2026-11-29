# IQuest Competition — Preliminary Round (`preliminary-round`)

- **Contest URL**: <https://competition.iquestlab.com/contests/preliminary-round>
- **Contest Window**: `2026-11-29 10:00 – 2026-11-29 18:00` (Asia/Shanghai, UTC+8)
- **Target GPU**: `NVIDIA H20` (`sm_90a`, Hopper architecture)
- **Account**: `@xixii421`
- **Archive Snapshot Time**: `2026-11-29 15:48 – 15:52` (UTC+8)
- **Overall Standing (at snapshot)**: **Rank `#107 / 364`** · **Total Score: `4517.6933 / 9000.0000`** (`Base: 6000.0000`, `44 / 100` submits used, first attained `2026-11-29 15:35:42.018`)

---

## 1. Per-Problem Dashboard (`@xixii421` vs. Problem `#1`)

| Problem | Title / Slug | Base / Max Pts | Submits | Our Best Score | Our Best Time | Our Rank | Problem `#1` Leader | `#1` Score / Time | Gap to `#1` | Files |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **A** | SwiGLU Backward Fused (`q1-swiglu-backward-fused-v1`) | `1000 / 1500` | 10 | `887.5414` | `22.35 ms` | `#243 / 356` | `@BUKOWSKIREAL` | `1280.1791` / `16.18 ms` | `-392.6377` | [PROBLEM.md](problem-a-swiglu-backward-fused/PROBLEM.md) · [H20_RESULTS.md](problem-a-swiglu-backward-fused/H20_RESULTS.md) · [solution.cu](problem-a-swiglu-backward-fused/solution.cu) |
| **B** | Sink Attention FA3 (`sink-attention-fa3-v1`) | `1000 / 1500` | 10 | `766.4705` | `22.91 ms` | `#72 / 333` | `@sha7doww` | `1149.3796` / `12.98 ms` | `-382.9091` | [PROBLEM.md](problem-b-sink-attention/PROBLEM.md) · [H20_RESULTS.md](problem-b-sink-attention/H20_RESULTS.md) · [solution.cu](problem-b-sink-attention/solution.cu) |
| **C** | ISA Block-Mean Indexer (`isa-block-mean-indexer-v1`) | `1500 / 2250` | 8 | `1057.6005` | `2.74 ms` | `#105 / 321` | `@hf1s` | `1620.8753` / `1.79 ms` | `-563.2748` | [PROBLEM.md](problem-c-isa-block-mean-indexer/PROBLEM.md) · [H20_RESULTS.md](problem-c-isa-block-mean-indexer/H20_RESULTS.md) · [solution.cu](problem-c-isa-block-mean-indexer/solution.cu) |
| **D** | Batch-Invariant GQA (`batch-invariant-gqa-example-v1`) | `1000 / 1500` | 7 | `841.7891` | `21.65 ms` | `#67 / 315` | `@hf1s` | `1186.7727` / `13.21 ms` | `-344.9836` | [PROBLEM.md](problem-d-batch-invariant-gqa/PROBLEM.md) · [H20_RESULTS.md](problem-d-batch-invariant-gqa/H20_RESULTS.md) · [solution.cu](problem-d-batch-invariant-gqa/solution.cu) |
| **E** | FP8 MoE Training (`fp8-moe-training-example-v1`) | `1500 / 2250` | 9 | `964.2918` | `100.91 ms` | `#168 / 311` | `@ZiChenWang114514` | `1482.8218` / `67.05 ms` | `-518.5300` | [PROBLEM.md](problem-e-fp8-moe/PROBLEM.md) · [H20_RESULTS.md](problem-e-fp8-moe/H20_RESULTS.md) · [solution.cu](problem-e-fp8-moe/solution.cu) |
| **Total** | — | **`6000 / 9000`** | **44** | **`4517.6933`** | — | **`#107 / 364`** | **`@hf1s`** | **`6580.4900`** | **`-2062.7967`** | — |

### Submission IDs (`@xixii421`: Best vs. Latest)

| Problem | Best Submission ID | Best Score / Time / Timestamp | Latest Submission ID | Latest Score / Time / Timestamp |
|---|---|---|---|---|
| **A** | `cmx1afjpmbhrh9amcu91pmbtg` | `887.5414` / `22.35 ms` / `11:36:54` | `cmx1ikcwflycfv20ainucjljg` | `784.2523` / `24.69 ms` / `15:24:36` |
| **B** | `cmx1iymk9meh0v20as16rk146` | `766.4705` / `22.91 ms` / `15:35:42` | *(same as best)* | *(same as best)* |
| **C** | `cmx1itcbfm1k9bc5pu7qbquok` | `1057.6005` / `2.74 ms` / `15:31:35` | *(same as best)* | *(same as best)* |
| **D** | `cmx1hsimrkvn43krjyvofr0uv` | `841.7891` / `21.65 ms` / `15:02:57` | *(same as best)* | *(same as best)* |
| **E** | `cmx1c0ixse5rp9amcndz0dkmu` | `964.2918` / `100.91 ms` / `12:21:13` | `cmx1iprbzm1kc1o94ted71fjc` | `962.1753` / `101.28 ms` / `15:28:48` |

> Note: Full per-case H20 benchmark breakdowns (Baseline vs. Runtime vs. Case Score), complete submission histories, and per-problem Top-10 leaderboards are archived in each problem's `H20_RESULTS.md`.

---

## 2. Overall Contest Standings (Top 15 + `@xixii421`)

*Snapshot taken `2026-11-29 15:48` (UTC+8) · `364` ranked participants.*

| Rank | User | A (1500) | B (1500) | C (2250) | D (1500) | E (2250) | Total (9000) | First Attained (CST) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `@hf1s` | `1227.7398` | `1127.9932` | `1612.7453` | `1186.7727` | `1425.2390` | **`6580.4900`** | `2026-11-29 15:39:27` |
| 2 | `@QianqiuerQS` | `1278.4418` | `1006.3564` | `1472.3622` | `993.3011` | `1479.9635` | **`6230.4250`** | `2026-11-29 15:42:03` |
| 3 | `@BUKOWSKIREAL` | `1280.1791` | `1110.4521` | `1377.7205` | `1006.1985` | `1415.7041` | **`6190.2543`** | `2026-11-29 15:04:37` |
| 4 | `@sha7doww` | `966.4047` | `1149.3796` | `1599.7596` | `1120.0290` | `1351.0073` | **`6186.5802`** | `2026-11-29 15:42:25` |
| 5 | `@kinyoungW` | `1262.1479` | `1015.6064` | `1510.3312` | `1056.1280` | `1303.7469` | **`6147.9604`** | `2026-11-29 15:40:55` |
| 6 | `@HyperbolicCurve` | `1265.7342` | `958.7761` | `1504.6089` | `971.4490` | `1362.3762` | **`6062.9444`** | `2026-11-29 15:37:13` |
| 7 | `@nick-haoran` | `967.2810` | `1024.4922` | `1560.3101` | `927.7908` | `1458.3760` | **`5938.2501`** | `2026-11-29 15:28:37` |
| 8 | `@ZiChenWang114514` | `951.7450` | `1069.5293` | `1413.9408` | `1015.5579` | `1482.8218` | **`5933.5948`** | `2026-11-29 15:37:22` |
| 9 | `@fvliang` | `1037.3482` | `1042.0804` | `1483.5188` | `937.3279` | `1425.9186` | **`5926.1939`** | `2026-11-29 15:37:14` |
| 10 | `@ackerm0n` | `1249.3232` | `938.2705` | `1361.7322` | `905.1515` | `1459.5587` | **`5914.0361`** | `2026-11-29 15:46:59` |
| 11 | `@HeZeBang` | `960.1104` | `964.9983` | `1510.8085` | `1103.4151` | `1371.1146` | **`5910.4469`** | `2026-11-29 15:44:56` |
| 12 | `@Jerry-1031` | `963.4755` | `940.9185` | `1571.1444` | `1041.5128` | `1349.0265` | **`5866.0777`** | `2026-11-29 15:41:41` |
| 13 | `@JZSAWYER` | `1229.9850` | `959.4173` | `1425.4218` | `938.7087` | `1287.5045` | **`5841.0373`** | `2026-11-29 15:32:56` |
| 14 | `@DragonJadeWave` | `1158.8719` | `863.6613` | `1399.1592` | `958.6766` | `1457.6242` | **`5837.9932`** | `2026-11-29 15:42:14` |
| 15 | `@Galuisss` | `1224.4190` | `939.5721` | `1337.3302` | `1035.0792` | `1296.7445` | **`5833.1450`** | `2026-11-29 15:39:22` |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |
| **107** | **`@xixii421`** | **`887.5414`** | **`766.4705`** | **`1057.6005`** | **`841.7891`** | **`964.2918`** | **`4517.6933`** | **`2026-11-29 15:35:42`** |

> Note: On Problem C, `@hf1s` subsequently achieved `1620.8753` on the Problem C leaderboard snapshot (`15:52`), slightly higher than the `1612.7453` shown in the `15:48` overall standings snapshot.

---

## 3. Contest & Submission Rules

### Scoring Formula
- Each problem has a base point budget `totalPoints` (`1000` for A/B/D; `1500` for C/E) evenly split across `N` scored benchmark cases, with each case capped at `1.5×` speedup over the official fixed `baselineMs_t`:
  $$\text{score}_t = \frac{\text{totalPoints}}{N} \cdot \min\!\left(1.5,\; \frac{\text{baselineMs}_t}{\text{runTime}_t}\right), \qquad \text{Score} = \text{round\_half\_up}\!\left(\sum_{t=1}^{N} \text{score}_t,\; 4\right)$$
- All correctness/boundary test cases must pass for a submission to be accepted and ranked. Overall contest score is the sum of each participant's best accepted score across Problems A–E (maximum `9000.0000`).

### Platform & Code Restrictions
- **Supported Languages**: CUDA C++, Triton, CuTe DSL on `NVIDIA H20`.
- **Prohibited APIs / Patterns**:
  - **Triton**: `tl.sort`, `tl.topk` prohibited.
  - **Python**: PyTorch imports/ops, dynamic code execution (`eval`/`exec`/`__import__`), file access, and external processes prohibited.
  - **CUDA C++**: Thrust, `std::sort`, `std::stable_sort`, `qsort` prohibited.
- **Evaluation Limits**:
  - **Daily limit**: None (contest-wide cap of `100` submits per account).
  - **Concurrency**: 1 active evaluation per account across `Run` and `Submit`.
  - **Timeout**: `5 min` default (`10 min` for `fp8-moe-training-example-v1`).
  - **Memory**: `32 GiB` host/container limit.
  - **Code size**: `524,288` characters maximum.

---

## 4. Directory Layout

```text
iquest/preliminary-round/
├── README.md                              # Contest overview, rules, overall Top-15 & 5-problem summary
├── problem-a-swiglu-backward-fused/       # Problem A: SwiGLU Backward Fused
│   ├── PROBLEM.md                         # Verbatim problem statement & reference
│   ├── H20_RESULTS.md                     # Official H20 benchmarks, history & Top-10
│   ├── README.md                          # Engineering & optimization notes
│   ├── solution.cu                        # Current submission source
│   └── versions/                          # Historical kernel iterations
├── problem-b-sink-attention/              # Problem B: Sink Attention (8 Sink Tokens, FA3)
│   ├── PROBLEM.md
│   ├── H20_RESULTS.md
│   ├── README.md
│   ├── solution.cu
│   └── versions/
├── problem-c-isa-block-mean-indexer/      # Problem C: ISA Block-Mean Indexer
│   ├── PROBLEM.md
│   ├── H20_RESULTS.md
│   ├── solution.cu
│   └── versions/
├── problem-d-batch-invariant-gqa/         # Problem D: Batch-Invariant GQA
│   ├── PROBLEM.md
│   ├── H20_RESULTS.md
│   ├── solution.cu
│   └── versions/
└── problem-e-fp8-moe/                     # Problem E: FP8 MoE Training
    ├── PROBLEM.md
    ├── H20_RESULTS.md
    ├── README.md
    ├── solution.cu
    └── versions/
```
