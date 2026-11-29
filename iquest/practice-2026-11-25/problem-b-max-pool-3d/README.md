# IQuest Competition (`practice-2026-11-25`) — Problem B: 3D Max Pooling

Perform 3D max pooling over a row-major `float` tensor `input` of shape $H \times W \times D$ with parameters `kernel_size` ($K$), `stride` ($S$), `padding` ($P$, padded with $-\infty$), and `dilation` ($\text{dil}$).

- **Judge GPU**: NVIDIA H20 (Hopper `sm_90`, 78 SMs, 4.0 TB/s HBM3, 60 MB L2)
- **Official Baseline (`T_std`)**: `3.904795 ms` (`3.9048 ms`) across 6 test cases
- **Scoring**: `1000 × min(1.5, T_std / total_GPU_time)` → max `1500.0000` pts
- **Best Official Result**: **`997.5106` pts** · **`3.91 ms`** · `6/6 Accepted` ([submission `cmwvoirhxapecjfcyp26tn2sp`](https://competition.iquestlab.com/submissions/cmwvoirhxapecjfcyp26tn2sp))

---

## Files

| File | Description |
|---|---|
| [`solution.cu`](solution.cu) | Best verified submission (`v4_l2_slab`: L2-Slab `TH×TW` register-fused specialized kernels + general fallback, **997.5106 pts / 3.91 ms on H20**) |
| [`benchmark.cu`](benchmark.cu) | Colab L4 bit-exact verification suite (18 cases, including negative-only inputs & all 6 official shapes) + performance & effective-bandwidth benchmark |
| [`versions/v1_fused_stream.cu`](versions/v1_fused_stream.cu) | `v1`: Initial single-pass `H`-streaming separable kernels (L4 dev) |
| [`versions/v2_2d_fusion.cu`](versions/v2_2d_fusion.cu) | `v2`: Fixed Case 5 `Do=510` dispatch, eliminated stack spills, added 2D commutative block-of-3 fusion (`6.06 ms` / `644.27 pts` on H20) |
| [`versions/v3_warp_local.cu`](versions/v3_warp_local.cu) | `v3`: 100% warp-local zero-`__syncthreads()` streaming kernels (`5.85 ms` / `667.63 pts` on H20) |
| [`versions/v4_l2_slab.cu`](versions/v4_l2_slab.cu) | **`v4` (Best Official)**: L2-Slab `TH×TW` register-fused architecture (`3.91 ms` / **`997.5106 pts`** on H20) |
| [`versions/v5_l2_pinned.cu`](versions/v5_l2_pinned.cu) | `v5`: Hopper PTX `L2::evict_first`/`evict_last` + smaller `TW` (`4.45 ms` / `878.47 pts` on H20; Case 3 hit **`1.21 ms` / `3.61 TB/s`**, Case 1 hit **`12.27 μs`**) |
| [`versions/v6_bigslab.cu`](versions/v6_bigslab.cu) | `v6`: Outer-`W` / Inner-`H` big-slab (`TH=10/11`, `88 KB` SMEM) (`5.28 ms` / `739.85 pts` on H20) |
| [`versions/v7_twopass_k7_draft.cu`](versions/v7_twopass_k7_draft.cu) | `v7` (unsubmitted draft): 2-Pass Block-of-3 `H+DW` for Case 6 (`1.000×` HBM3 reads, `320 MB` `float2` intermediate) + `TH=6×TW=32` 1-sync warp-shuffle `D_max` for Case 5 |

---

## Official NVIDIA H20 Submission History & Per-Case Breakdown

| Version | Submission ID | Case 1 (`256³ K2S2P0D2`) | Case 2 (`512³ K3S2P1D1`) | Case 3 (`1024³ K4S4P2D1`) | Case 4 (`512³ K3S3P1D3`) | Case 5 (`1024³ K5S2P2D2`) | Case 6 (`1024³ K7S3P3D1`) | **Total H20** | **Points** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2` | [`cmwvnwu4c...`](https://competition.iquestlab.com/submissions/cmwvnwu4cajn63z17vmoksbau) | `84.70 μs` | `279.97 μs` | `1.22 ms` | `150.35 μs` | `1.99 ms` | `2.33 ms` | `6.06 ms` | `644.2699` |
| `v3` | [`cmwvo7kqi...`](https://competition.iquestlab.com/submissions/cmwvo7kqialvus1dvp8q7b2yc) | `30.08 μs` | `410.77 μs` | `1.22 ms` | `104.72 μs` | `1.34 ms` | `2.74 ms` | `5.85 ms` | `667.6336` |
| **`v4` (Best)** | [`cmwvoirhx...`](https://competition.iquestlab.com/submissions/cmwvoirhxapecjfcyp26tn2sp) | **`12.32 μs`** | **`186.95 μs`** | `1.22 ms` | **`40.35 μs`** | **`667.96 μs`** | **`1.78 ms`** | **`3.91 ms`** | **`997.5106`** |
| `v5` | [`cmwvorstk...`](https://competition.iquestlab.com/submissions/cmwvorstkaqxss1dvsk7u30o8) | `12.27 μs` | `191.26 μs` | **`1.21 ms`** | `41.90 μs` | `812.76 μs` | `2.17 ms` | `4.45 ms` | `878.4682` |
| `v6` | [`cmwvozzux...`](https://competition.iquestlab.com/submissions/cmwvozzuxasxcyxqhe7mh6o9d) | `12.38 μs` | `209.73 μs` | `1.21 ms` | `42.00 μs` | `1.29 ms` | `2.51 ms` | `5.28 ms` | `739.8493` |

---

## Roofline Analysis & Key Optimization Insights

### 1. Active-Subgrid Skipping via $\gcd(S, \text{dil}) > 1$ (`11.13 GB` True HBM3 Floor)
Whenever $g = \gcd(S, \text{dil}) > 1$, every accessed coordinate satisfies $\text{idx} \equiv -P \pmod g$:
- **Case 1** (`256³, K=2, S=2, P=0, dil=2`): only even $(h, w, d)$ are read → **4× fewer input rows** (`16.8 MB` vs `67.1 MB`).
- **Case 4** (`512³, K=3, S=3, P=1, dil=3`): only indices $\equiv 2 \pmod 3$ are read → **9× fewer input rows** (`59.2 MB` vs `536.9 MB`).
- **Case 5** (`1024³, K=5, S=2, P=2, dil=2`): only even $(h, w, d)$ are read → **4× fewer input rows** (`1.074 GiB` vs `4.295 GiB`), reducing the problem to a `512³` subgrid with $K=5, S'=1, \text{dil}'=1$ and output `510³` (`Do = 510` is even, enabling 8-byte aligned `float2` stores).

Across all 6 cases, the theoretical minimum unique HBM3 traffic (1× active input read + 1× output write) is **`11.13 GB`**.

### 2. Winning `v4` Architecture: L2-Slab `TH × TW` Register-Fused Kernels
- **Why `v2`/`v3` (`H`-streaming) underperformed on H20 (`5.85–6.06 ms`) despite hitting `251.5 GB/s` (97% peak) on L4**:
  - H20 has **10× higher per-SM bandwidth** (`51.3 GB/s/SM` vs `5.2 GB/s/SM` on L4).
  - Long `H`-streaming loops serialized small `LDG → __syncthreads() → LDS` steps with heavy SMEM ring-buffer traffic and low CTA counts (`228–768` CTAs), stalling on DRAM/barrier latency and drifting across planes so halos missed L2.
- **How `v4` jumped from `5.85 ms` → `3.91 ms` (`+330` pts)**:
  - **Commutative `max` reordering**: Reduces `H` and `W` **100% in registers** before doing `D_max` **only once per output `(h_o, w_o)`** (instead of once per input row), eliminating all `H`-ring-buffer SMEM.
  - **High MLP (5–10 `float4` loads in flight per thread)** with Hopper `ld.global.nc.L2::256B` / `L1::no_allocate.L2::256B` and streaming stores `st.global.cs`.
  - **Lockstep `H`-slab scheduling (`grid.y = h_group`)** with `2,048–16,705` CTAs so all 78 SMs work on the same `H` planes simultaneously inside H20's `60 MB` L2 cache:
    - **Case 3 (`K4S4P2`)**: Zero overlap, 8 `float4` loads in flight, warp-shuffle `D` combine → **`1.21–1.22 ms` (`3.58–3.61 TB/s` sustained HBM3!)**.
    - **Case 1 (`K2S2P0D2`)**: `TH=2 × TW=4`, `64` threads/CTA, `29` regs → **`12.32 μs`**.
    - **Case 2 (`K3S2P1D1`)**: `TH=2 × TW=8`, `128` threads/CTA, `48` regs, `64 B` SMEM, aligned `float2` stores → **`186.95 μs` (`3.23 TB/s`)**.
    - **Case 4 (`K3S3P1D3`)**: `TH=2 × TW=4`, direct strided-3 `__ldg` + warp-shuffle `D_max`, `29` regs → **`40.35 μs`**.
    - **Case 5 (`K5S2P2D2`)**: `TH=4 × TW=16`, 8 even planes in flight, shared pair-maxes along `H`, aligned `float2` stores → **`667.96 μs`**.
    - **Case 6 (`K7S3P3D1`)**: `TH=2 × TW=6`, 10 planes in flight (sharing 4 middle planes), Block-of-3 `W` reduction in registers, aligned `STS.128` + bank-conflict-free stride-3 `D_max` → **`1.78 ms`**.

### 3. H20 Hardware Law Discovered (`v4` vs `v5` vs `v6`) & Next Step (`v7` Draft)
Comparing `v4` and `v5` revealed that H20's 78 SMs sustain **`~4.85 TB/s` total `LDG + STG` L2 bandwidth**:
- `v4` Case 6 (`2.04×` LDG = `8.91 GB` / `1.78 ms` = `5.0 TB/s`), `v5` Case 6 (`2.41×` LDG = `10.51 GB` / `2.17 ms` = `4.84 TB/s`).
- `v4` Case 5 (`2.50×` LDG + write = `3.22 GB` / `0.668 ms` = `4.82 TB/s`), `v5` Case 5 (`3.00×` LDG + write = `3.75 GB` / `0.813 ms` = `4.61 TB/s`).
- To break **1150–1200+ pts (`< 3.35 ms`)**, the unsubmitted [`versions/v7_twopass_k7_draft.cu`](versions/v7_twopass_k7_draft.cu) implements:
  1. **Case 6 2-Pass Block-of-3 (`H+DW` → `320 MB` `float2` → 1D `H` combine)**: reduces HBM3 reads to `1.000×` and L2 traffic to `~4.9 GB` (`~1.38–1.41 ms` projected, `-380 μs`).
  2. **Case 5 `TH=6 × TW=32` + 1-sync warp-shuffle `D_max`**: cuts LDG factor from `2.50×` → `1.875×` (`~500 μs` projected, `-165 μs`).

---

## Colab L4 (`sm_89`) Verification & Benchmarks

Correctness suite: **18 / 18 passed bit-exactly (`mismatches = 0`)** across all edge cases (small/odd dimensions, strictly negative inputs verifying `-INFINITY` padding) and all 6 official shapes.

- PyTorch `F.max_pool3d` baseline on Colab L4: **`107.375 ms`** total across the 6 official cases.
- Our `v2` on Colab L4: **`44.254 ms`** (`251.5 GB/s`, **2.43× faster than PyTorch**).
- Our `v4` (best H20 submission) on Colab L4: **`54.739 ms`** (`203.3 GB/s`, **1.96× faster than PyTorch**).

```bash
nvcc -O3 -arch=sm_89 benchmark.cu solution.cu -o bench_mp3d
./bench_mp3d
```
