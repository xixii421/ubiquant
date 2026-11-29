# IQuest Competition (`preliminary-round`) — Problem B: Sink Attention (8 Sink Tokens)

Fused causal variable-length FlashAttention forward kernel with 8 shared zero-value sink keys per KV head (`BF16` Q/K/V/sink_key/Out, `FP32` LSE), targeting **NVIDIA H20 (`sm_90`)**.

## Key Optimizations (`solution.cu` = `versions/v7_zero_spill_opt.cu`)

1. **Single-Pass Online Softmax Sink Pre-Seeding (Zero Intermediate Traffic)**
   - Loads `sink_key[g]` (`8 × D` BF16) once per CTA and computes `Q @ K_sink^T` via a single `m16n8k16` Tensor Core pass right after loading `Q`.
   - Initializes `(m, l)` directly from the 8 sink scores (with `O = 0`), eliminating any separate sink kernel or intermediate buffer read/write, and naturally handling empty KV / zero visible normal keys (`n_kv_tiles == 0`) with zero NaN hazards.
   - For `D = 64`, `OVERLAP_INIT` launches `cp.async(K[0])` and `cp.async(V[0])` at cycle 0 overlapped with `Q + sink` loading and `Q @ K_sink^T` computation.

2. **GQA Head Packing (`u = local_q * group + head_r`) + Compile-Time `FIXED_GROUP = 6`**
   - Packs all `group = Hq / Hkv` query heads of the same KV head `g` consecutively along the CTA `M` dimension, matching the contiguous `[total_q, Hq, D]` memory layout of `q` and `out`.
   - Cuts short-sequence causal diagonal & varlen tail overwork (`[63, 65, 191, 193]`, `4097`) dramatically (up to 3× less compute on `L=65` and 1.56× fewer pairs overall on `prefill_b64_short_varlen_d64`).
   - Specializes `FIXED_GROUP = 6` at compile time (`Hq=48, Hkv=8`) with a fast magic-multiplier `FastDivmod` fallback for general MHA/GQA/MQA.

3. **4-Buffer `cp.async.cg` Pipeline + Zero-Bank-Conflict XOR Swizzle**
   - Unified XOR swizzle `chunk ^ (row & 7)` gives 0 bank conflicts across `D ∈ {64, 128, 256}` for both `cp.async` and `ldmatrix`/`ldmatrix.trans`.
   - 4-buffer `(sK0, sK1, sV0, sV1)` reduces barriers to **only 2 `__syncthreads()` per KV tile** while fully overlapping `K[t+1]` and `V[t+1]` across both GEMMs.
   - Runtime SMEM opt-in detection auto-selects H20's 228 KB SMEM configs (`D=64`: 4-buf `64×32` `25 KB` / `127 regs` / 4 blocks/SM; `D=128`: 4-buf `128×128` `128 KB` / `0 spill`; `D=256`: 4-buf `128×64` `192 KB`).

4. **Fused `ex2.approx.ftz` + `cvt.rn.bf16x2` Inside `P @ V` + Split Interior/Causal Loops**
   - Splits 100% unmasked interior tiles (using bounds-check-free `cp.async.cg ... 16`) from boundary causal tiles.
   - Interleaves non-volatile inline PTX `ex2.approx.ftz.f32` and `cvt.rn.bf16x2.f32` per `nt_pair` inside `P @ V`, overlapping SFU with Tensor Core MMAs and cutting `p_reg` register pressure.
   - LPT reverse causal tile scheduling + 8-tile KV-head L2 swizzling for `batch == 1`.

## Verification & Benchmark Results (NVIDIA RTX PRO 6000 Blackwell G4, `sm_120`, cuBLAS BF16 GEMM Peak = `369.19 TFLOPS`)

- **Correctness**: 15/15 CUDA edge cases + 6/6 performance cases + 14/14 exact PyTorch FP32 reference cross-checks **ALL PASSED** (`lse_r <= 0.001`).

| Case | `v1` | `v4` | `v6` | **`solution.cu` (`v7`)** | `v7` TFLOPS | % of G4 cuBLAS |
|---|---:|---:|---:|---:|---:|---:|
| `prefill_b64_s128_d64` | 0.0595 ms | 0.0625 ms | 0.0564 ms | **0.0544 ms** | 125.76 | (BW-bound) |
| `prefill_b64_short_varlen_d64` | 0.0840 ms | 0.0726 ms | 0.0646 ms | **0.0634 ms** | 133.46 | (BW-bound) |
| `prefill_b1_s4096_d128` | 0.6998 ms | 0.6956 ms | 0.6280 ms | **0.6177 ms** | 334.39 | 90.6% |
| `prefill_b1_s8192_d128` | 2.8476 ms | 2.6387 ms | 2.3724 ms | **2.3365 ms** | 353.28 | **95.7%** |
| `prefill_b1_s4097_d256` | 1.8891 ms | 1.5338 ms | 1.4097 ms | **1.3801 ms** | 299.49 | 81.1% (G4 2-buf) |
| `prefill_b1_s8191_d256` | 7.0838 ms | 5.8043 ms | 5.3263 ms | **5.2157 ms** | 316.44 | 85.7% (G4 2-buf) |
| **TOTAL** | `12.6638 ms` | `10.8075 ms` | `9.8573 ms` | **`9.6678 ms`** | — | — |
