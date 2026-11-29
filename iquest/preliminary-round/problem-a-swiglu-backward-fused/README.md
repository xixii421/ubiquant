# IQuest Competition (`preliminary-round`) — Problem A: Grouped GEMM + SwiGLU Backward Fused

Single-kernel fused MoE backward pass computing $dP$ and $dU$ from $dY$, per-expert weights $W_d$, gate $P$, and up $U$:

$$D_e = dY[lo:hi] \cdot W_d[e]^T, \quad S = \sigma(P), \quad V = P \odot S$$
$$dP = D_e \odot U \odot (S + V(1 - S)), \quad dU = D_e \odot V$$

- **Judge GPU**: NVIDIA H20 (Hopper `sm_90a`, 78 SMs, 4.0 TB/s HBM3, 60 MB L2, 228 KB SMEM/SM, 148 TFLOPS nominal / ~158–162 TFLOPS boost BF16 dense Tensor Core)
- **Fusion Rules**: Single kernel launch per non-empty call (0 launches for empty input); zero global `D` workspace / no output atomics; zero `cu_seqlens` host-device copies; expert segmentation and tile schedule generated freshly on-chip per call.
- **Current Best Official Result**: **`887.5414 / 1500` pts** · **`22.35 ms`** · `8/8 Accepted` (all 48 accuracy edge cases passed) · [`v8` submission `cmx1afjpmbhrh9amcu91pmbtg`](https://competition.iquestlab.com/submissions/cmx1afjpmbhrh9amcu91pmbtg)

---

## Files

| File | Description |
|---|---|
| [`solution.cu`](solution.cu) | **Current best H20 submission (`v8`)**: Hopper `sm_90a` 3-WarpGroup Ping-Pong TMA + Pipelined `wgmma.m64n256k16` (`64×256×64`, `887.5414 pts`, `22.35 ms` on H20) |
| [`benchmark.cu`](benchmark.cu) | Local / Modal verification (11 edge-case suites + 8 official perf cases with GPU-side input gen, exact FP64 reference & unfused cuBLAS BF16 baseline) |
| [`modal_h100_bench.py`](modal_h100_bench.py) | Ephemeral Modal H100 (`sm_90a`, CUDA 12.8.1) compiler, FP64 verifier, and multi-config sweep harness |
| [`versions/v1_mma_64x128x64.cu`](versions/v1_mma_64x128x64.cu) | Baseline persistent `mma.sync.m16n8k16` (`64×128×64`, 3-stage `cp.async.cg`, XOR swizzle, non-transposed `ldmatrix.x4`) |
| [`versions/v3_128x128x64_epi_uint4.cu`](versions/v3_128x128x64_epi_uint4.cu) | `128×128×64` (256T, ≤128 regs / 0 spills), Stage-2 `uint4` coalesced epilogue overlapped with next-tile `cp.async`, `rcp.approx` |
| [`versions/v4_epi2slice_cs_64x128.cu`](versions/v4_epi2slice_cs_64x128.cu) | 2-slice zero-bank-conflict XOR `64×128` Stage-2 epilogue + 2-row `LDG.128` prefetch + tile/cache-hint sweep |
| [`versions/v5_final_128x128x64.cu`](versions/v5_final_128x128x64.cu) | Best `mma.sync` kernel: `265.6 TFLOPS` avg (`1.45×` unfused cuBLAS) on Blackwell G4; `524.62 pts` (`37.59 ms`) on H20 |
| [`versions/v6_wgmma_128x128x64.cu`](versions/v6_wgmma_128x128x64.cu) | First Hopper `sm_90a` WGMMA kernel (`128×128×64`, 2 blk/SM, `wgmma.m64n128k16`, `cp.async.cg`, 128B swizzle): `811.40 pts` (`24.00 ms`) |
| [`versions/v7_hopper_tma_wgmma.cu`](versions/v7_hopper_tma_wgmma.cu) | Warp-Specialized 3-WG TMA + `wgmma_wait_group<1>()` Cooperative (`128×256` for 64k / `64×256` for 8k): `808.32 pts` (`24.83 ms`) |
| [`versions/v8_hopper_pingpong_64x256.cu`](versions/v8_hopper_pingpong_64x256.cu) | **Best H20 submission (`solution.cu`)**: Hopper Ping-Pong 3-WG TMA + `wgmma.m64n256k16` (`64×256×64`, `t_epi ≈ 0.7%`): **`887.54 pts` (`22.35 ms`)** |
| [`versions/v9_hopper_transposed_pingpong.cu`](versions/v9_hopper_transposed_pingpong.cu) | Experimental transposed Ping-Pong (`D^T = W_d @ dY^T`) with dynamic `N ∈ {32, 64, 128, 256}`: `821.16 pts` (`23.44 ms`) |
| [`versions/v10_sweep.cu`](versions/v10_sweep.cu) | Modal H100 sweep (`64×256` PP, `128×128` 5/6-stage interleaved `2× m64n128` PP, zero `BAR.SYNC`, 0 spills) |
| [`versions/v11_cluster_sweep.cu`](versions/v11_cluster_sweep.cu) | Modal H200 sweep (`128×256` Coop, `128×128` PP `wait<1>/<2>`, `64×128` PP; per-warp `mbarrier` arrives) |
| [`versions/v12_hopper_mcast2_128x128_pp.cu`](versions/v12_hopper_mcast2_128x128_pp.cu) | Symmetric 2-CTA Cluster TMA Multicast `128×128` Ping-Pong + streaming `cs` epilogue (`6.35 ms` on H100; `853.06 pts` / `22.97 ms` on H20) |
| [`versions/v13_coop_sweep.cu`](versions/v13_coop_sweep.cu) | Modal H100 `128×256` Coop + 2-CTA Multicast sweep (`6.265 ms`, `872 TFLOPS` pure WGMMA on `N(0,1)` H100) |
| [`versions/v14_hopper_64x256_hybrid.cu`](versions/v14_hopper_64x256_hybrid.cu) | `64×256` Hybrid (N-split Coop for `M≤16384` + 2-CTA Multicast Ping-Pong for `M>16384`): beat `v8` on all 4 H20 `64k` cases (`7.43 / 2.23 ms`), `866.08 pts` (`22.41 ms`) overall |
| [`versions/v15_dual_wg_sweep.cu`](versions/v15_dual_wg_sweep.cu) | Experimental Free-Running Dual-WG (`K/2` stagger) & Adaptive `128×256`/`64×256` Coop sweep on Modal H100 |
| [`versions/v16_hopper_128x256_coop_mcast2.cu`](versions/v16_hopper_128x256_coop_mcast2.cu) | **Best H100 kernel** (`6.064 ms`, `497.21 TFLOPS` avg, `1.39×` cuBLAS, `+45.7%` vs `v8` on H100): `128×256` Coop + 2-CTA Multicast + 4-row-prefetch `cs` epi (`784.25 pts` / `24.69 ms` on H20) |

---

## Official NVIDIA H20 Submission Progression

| Version | Kernel Architecture | Submission | Status | Total GPU Time | Official Score |
|---|---|---|---|---:|---:|
| `v5` | `mma.sync.m16n8k16` `128×128×64` `cp.async.cg` | [`cmx18tbho...`](https://competition.iquestlab.com/submissions/cmx18tbho8wf61o9410icfkn9) | 8/8 Accepted | 37.59 ms | 524.6189 |
| `v6` | Hopper `sm_90a` `wgmma.m64n128k16` 2 blk/SM `cp.async` | [`cmx19d7nk...`](https://competition.iquestlab.com/submissions/cmx19d7nk9nhfb4kckwyrpmwi) | 8/8 Accepted | 24.00 ms | 811.3964 |
| `v7` | Hopper 3-WG TMA Cooperative (`128×256` / `64×256`) | [`cmx19qoag...`](https://competition.iquestlab.com/submissions/cmx19qoagadevv20ak5n347n3) | 8/8 Accepted | 24.83 ms | 808.3225 |
| **`v8`** | **Hopper 3-WG TMA Ping-Pong `64×256×64` (`m64n256k16`)** | **[`cmx1afjpm...`](https://competition.iquestlab.com/submissions/cmx1afjpmbhrh9amcu91pmbtg)** | **8/8 Accepted** | **22.35 ms** | **887.5414** |
| `v9` | Transposed Ping-Pong TMA + dynamic `N ∈ {32,64,128,256}` | [`cmx1bbpw1...`](https://competition.iquestlab.com/submissions/cmx1bbpw1d0z99amcgadciq5o) | 8/8 Accepted | 23.44 ms | 821.1627 |
| `v12` | Hopper `128×128` Ping-Pong + 2-CTA Cluster Multicast + `cs` epi | [`cmx1h813x...`](https://competition.iquestlab.com/submissions/cmx1h813xkcf3q672awmiboad) | 8/8 Accepted | 22.97 ms | 853.0625 |
| `v14` | Hopper `64×256` Hybrid (`8k` N-split Coop / `64k` PP+mcast2) | [`cmx1hywo8...`](https://competition.iquestlab.com/submissions/cmx1hywo8l5uzrebcepmbc38l) | 8/8 Accepted | 22.41 ms | 866.0805 |
| `v16` | Hopper `128×256` Coop + 2-CTA Multicast (`6.064 ms` on H100) | [`cmx1ikcwf...`](https://competition.iquestlab.com/submissions/cmx1ikcwflycfv20ainucjljg) | 8/8 Accepted | 24.69 ms | 784.2523 |

### Key H100 vs H20 Divergence Finding (`v10`–`v16`)
- On **Modal H100 80GB (`sm_90a`, 989 TFLOPS, 3.35 TB/s)**, `v16` (`128×256` Cooperative + 2-CTA Cluster TMA Multicast + 4-row-prefetch `cs` epilogue) achieved **`6.064 ms` (`497.21 TFLOPS` avg, `1.39×` unfused cuBLAS, `+45.7%` faster than `v8`'s `8.838 ms`)**, with pure `N(0,1)` WGMMA reaching **`872.0 TFLOPS`** (vs `558.7 TFLOPS` for single-WG Ping-Pong).
- On **NVIDIA H20 (`sm_90a`, 78 SMs, 148–158 TFLOPS, 4.0 TB/s)**, Tensor Core throughput per SM is **4× lower** than H100 while HBM3 bandwidth is higher:
  1. Single-WG Ping-Pong (`v8`, `v14`) **already saturates** H20's per-SM Tensor Core ceiling (~`140.9 TFLOPS` on `64k`), so dual-WG Cooperative (`v16`) gains no extra Tensor Core throughput on H20 while paying the un-overlapped Cooperative epilogue stall (`B_64k`: `7.43 → 8.01 ms`, `A_64k`: `2.23 → 2.58 ms`).
  2. `BM=128` (`v12`, `v16`) incurs ~`25%` M-padding waste on `near_uniform-avg256` (`256 ± 10%`), whereas `BM=64` (`v8`, `v14`) halves it to `12.5%` (matching the official baseline's exact `1.125×` `64k/8k` ratio).
  3. On all four `64k` cases on H20, `v14`'s upgraded `64×256` Ping-Pong + 2-CTA Multicast slightly beat `v8` (`A_unif_64k: 2.23 ms`, `A_skew_64k: 2.28 ms`, `B_unif_64k: 7.43 ms`, `B_skew_64k: 7.43 ms`), while `v8` remains the best overall H20 submission (`887.5414 pts`, `22.35 ms`).

### Per-Case H20 Breakdown (`v5` → `v6` → `v7` → `v8` vs Official Baseline)

| Test Case | Official Baseline | `v5` (`mma.sync`) | `v6` (WGMMA `cp.async`) | `v7` (TMA Coop) | **`v8` (TMA Ping-Pong)** | `v8` Score (`/125` base) |
|---|---:|---:|---:|---:|---:|---:|
| `shape-a-near_uniform-avg256` | `294.01 μs` | `616.01 μs` | `416.63 μs` | `379.34 μs` | **`348.79 μs`** | `105.3703` |
| `shape-a-near_uniform-avg2048` | `2.12 ms` | `3.86 ms` | `2.48 ms` | `2.66 ms` | **`2.24 ms`** | `118.6188` |
| `shape-a-very_skewed-avg256` | `296.56 μs` | `577.57 μs` | `381.62 μs` | `388.13 μs` | **`349.01 μs`** | `106.2145` |
| `shape-a-very_skewed-avg2048` | `2.13 ms` | `3.90 ms` | `2.53 ms` | `2.73 ms` | **`2.29 ms`** | `116.4527` |
| `shape-b-near_uniform-avg256` | `954.76 μs` | `1.92 ms` | `1.24 ms` | `1.12 ms` | **`1.12 ms`** | `106.1953` |
| `shape-b-near_uniform-avg2048` | `6.76 ms` | `12.35 ms` | `7.81 ms` | `8.14 ms` | **`7.44 ms`** | `113.5093` |
| `shape-b-very_skewed-avg256` | `959.59 μs` | `1.83 ms` | `1.17 ms` | `1.13 ms` | **`1.12 ms`** | `107.1553` |
| `shape-b-very_skewed-avg2048` | `6.79 ms` | `12.53 ms` | `7.98 ms` | `8.27 ms` | **`7.44 ms`** | `114.0252` |
| **TOTAL** | **~19.50 ms** | **37.59 ms** | **24.00 ms** | **24.83 ms** | **22.35 ms** | **887.5414** |

---

## Optimization Methodology & Key Insights

### 1. Roofline & Hardware Characteristics of NVIDIA H20
- H20 has **78 SMs**, **4.0 TB/s HBM3**, **60 MB L2**, **228 KB SMEM/SM**, and **148 TFLOPS nominal (~158–162 TFLOPS boost)** BF16 dense Tensor Core → ridge point is only **~37 FLOP/byte**.
- All 8 official workloads have arithmetic intensity **140–459 FLOP/byte** (strongly compute-bound), and each expert's weight matrix $W_d[e]$ is only **4.72 MB** (Shape A) or **15.73 MB** (Shape B), fitting comfortably inside H20's 60 MB L2 cache when scheduled expert-contiguously.
- Both $dY \in \mathbb{R}^{M \times H}$ and $W_d[e] \in \mathbb{R}^{I \times H}$ are **K-major** (`H` contiguous), directly matching Hopper's native 128B-swizzle K-major `wgmma` (`trans_a = 0, trans_b = 0`) and non-transposed `ldmatrix.x4`.

### 2. Why `mma.sync` (`v5`: 524.6 pts) → Hopper `wgmma` (`v6`: 811.4 pts) Gave +1.57×
- On Blackwell G4 (`sm_120`, 188 SMs), `v5` (`128×128×64` `mma.sync.m16n8k16`) achieved **265.6 TFLOPS avg** (`284.6 TFLOPS` peak on `B_unif_64k`, **1.45× faster than unfused cuBLAS**).
- On Hopper H20 (`sm_90a`), legacy 3rd-gen warp-level `mma.sync` is architecturally capped at ~50–55% of Tensor Core throughput (~83.5 TFLOPS), whereas 4th-gen warpgroup-level `wgmma.mma_async` unlocks full Hopper Tensor Core throughput (`v6` jumped immediately to `140.2 TFLOPS` pure GEMM / `811.4 pts`).

### 3. Why Cooperative TMA (`v7`: 808.3 pts) → Ping-Pong TMA (`v8`: 887.5 pts) Eliminated Epilogue Overhead
Solving the 2×2 linear system between `A_unif_64k` (`24` K-iters) and `B_unif_64k` (`48` K-iters) separates pure GEMM throughput from epilogue overhead:
- **`v6` (`128×128×64`, 2 blk/SM, `cp.async`, `wait<0>`)**: Pure GEMM = `140.2 TFLOPS`, epilogue = `11%` of `A_64k` (partially hidden by 2 blocks/SM).
- **`v7` (`128×256×64`, 1 blk/SM, Cooperative TMA, `wait<1>`)**: Pure GEMM improved to `143.4 TFLOPS`, but because both Consumer WGs entered epilogue simultaneously on a 1-block/SM CTA, the Tensor Core stalled during epilogue (`0.73 ms` on `B_64k`, `16.4%` on `A_64k`).
- **`v8` (`64×256×64`, 1 blk/SM, Ping-Pong TMA, `wgmma.m64n256k16`)**:
  - **3 WarpGroups (384 threads)** with dynamic register reallocation (`setmaxnreg.dec 40` for Producer WG0, `setmaxnreg.inc 232` for Consumer WG1 & WG2).
  - **Ping-Pong Tensor Core handoff (`mma_turn_mbar[2]`)**: While WG1 runs `wgmma.m64n256k16` (`wgmma_wait_group<1>()`, 0 pipeline drain), WG2 executes its SwiGLU backward epilogue in its own dedicated 16 KB XOR-swizzled `sEpi` buffer (`uint4` coalesced `LDG.128`/`STG.128` + 2-SFU `__expf` + `rcp.approx.f32`), and vice versa.
  - **Result**: Epilogue overhead dropped from `16.4%` (`v7`) to **`0.7%`** (`v8`), bringing `A_unif_64k` to `2.24 ms` (**94.9% of official baseline**).
  - Adjacent M-tile pairing (`2*bid`, `2*bid+1`) guarantees WG1 and WG2 hit the exact same $W_d[e, bn:bn+256]$ slice in L2.

### 4. Lesson Learned from `v9` (Transposed Dynamic-N: 821.2 pts)
- Transposing $D_e^T = W_d[e] \cdot dY^T$ to put variable $M_e$ on `wgmma`'s flexible $N \in \{32, 64, 128, 256\}$ reduced theoretical M-padding waste, **but**:
  1. Static strided scheduling across heterogeneous tile weights (`N=256` vs `N=32`, an 8× work ratio) created severe SM load imbalance on `A_unif_8k` (`349 μs → 461 μs`).
  2. Multi-branch `wgmma` + 8-slice transposed epilogue increased register spills (`104B store / 400B load`, including an `LDL` inside the K-loop).

---

## Roadmap for Next Optimization (`v10+` → Targeting 1000+ pts)

All remaining gap between `v8` (`887.5 pts`, `143.4 TFLOPS` pure GEMM) and the Official Baseline (`1000 pts`, `~159.7 TFLOPS` pure GEMM) breaks down into 4 actionable items on top of `v8`:

1. **Remove `BAR.SYNC 1/2, 128` from `v8`'s K-loop**:
   - Currently `v8`'s `wait_mbar_wg` executes `if (local_tid == 0) mbarrier_wait_parity(...)` + `bar.sync 1/2, 128` on every `K=64` iteration.
   - Replacing it with direct hardware-sleeping `mbarrier.try_wait.parity.shared::cta.b64` (`ticks = 0x989680`) on all 128 consumer threads eliminates 24–48 full warpgroup barriers per tile while keeping 1-thread `empty_mbar` arrival.
2. **Zero-spill K-loop + 4-stage compile-time unrolling + single 32 KB `wd` TMA**:
   - Eliminate `v8`'s remaining `32B` stack frame / `40B` spill stores (`0 bytes spill`), unroll the 4-stage ring buffer so `gdesc` stage offsets are compile-time constants, and merge the two `{64, 128, 1}` TMA loads of `wd` into a single `{64, 256, 1}` TMA call.
3. **2-CTA Cluster TMA Multicast (`__cluster_dims__(2, 1, 1)`)**:
   - In `v8`, `wd` (`32 KB/stage`) accounts for 80% of TMA memory traffic. Multicast across a 2-CTA cluster (sharing the same `(ex, bn)` across adjacent `tm` tiles) halves `wd` L2/HBM read bandwidth.
4. **Adaptive scheduling / dynamic tile-queue or smaller `BM` for `avg256` (`M=8192`)**:
   - `BM=64` still incurs ~12.5–15.6% M-padding waste on `avg256` (`256 ± 10%` and 20×`78`-token skewed experts). Solving M-padding without `v9`'s static load imbalance (e.g., tile-splitting or work-balanced ordering inside the single kernel) directly unlocks ~10–14% on all four `avg256` cases.

---

## Colab Blackwell G4 (`sm_120`) Verification Reference (`v5`)

All 11 edge-case tests + 8 official performance cases passed 100% against exact FP64 reference on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 188 SMs, CUDA 13.0):

| Case | `v5` (`mma.sync`, ms) | TFLOPS | cuBLAS Unfused (ms) | Speedup vs cuBLAS |
|---|---:|---:|---:|---:|
| `A_unif_8k` | `0.216` | 179.28 | `0.486` | **2.25×** |
| `A_unif_64k` | `1.178` | 262.55 | `2.229` | **1.89×** |
| `A_skew_8k` | `0.225` | 171.84 | `0.545` | **2.42×** |
| `A_skew_64k` | `1.199` | 257.95 | `2.100` | **1.75×** |
| `B_unif_8k` | `0.612` | 210.57 | `0.943` | **1.54×** |
| `B_unif_64k` | `3.622` | 284.62 | `4.382` | **1.21×** |
| `B_skew_8k` | `0.647` | 199.01 | `1.032` | **1.59×** |
| `B_skew_64k` | `3.654` | 282.07 | `4.689` | **1.28×** |
| **TOTAL / AVG** | **`11.352`** | **`265.59`** | **`16.407`** | **1.45×** |
