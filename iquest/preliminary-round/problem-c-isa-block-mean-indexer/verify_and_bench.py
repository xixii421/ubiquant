#!/usr/bin/env python3
"""
Exact reference verifier and benchmark harness for IQuest Preliminary Round Problem C:
ISA Block-Mean Indexer (CUDA C++ solution).

Compiles solution.cu into a shared library, tests all edge cases and official
performance cases against the exact FP32 specification reference (with 3-step
judge verification: structure check, exact block set check, cutoff-band tolerance
with strict all-tied check, plus input immutability byte check), and benchmarks
the 4 official cases with CUDA Events.
"""

import ctypes
import math
import os
import subprocess
import sys
import time
import torch


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def partial_rope_ref(x: torch.Tensor, positions: torch.Tensor, rope_dim: int = 64, base: float = 1e4) -> torch.Tensor:
    # x: [..., D], positions: broadcastable to x.shape[:-1]
    device = x.device
    j = torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (base ** (j / rope_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq  # [..., 32]
    emb = torch.cat((freqs, freqs), dim=-1)             # [..., 64]
    half = rope_dim // 2
    rotary, rest = x[..., :rope_dim], x[..., rope_dim:]
    rotated = torch.cat((-rotary[..., half:], rotary[..., :half]), dim=-1)
    return torch.cat((rotary * emb.cos() + rotated * emb.sin(), rest), dim=-1)


@torch.inference_mode()
def reference_scores_and_out(
    hidden_new: torch.Tensor,
    cached_ik: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    block_size: int = 4,
    topk: int = 2176,
    n_suffix: int = 32,
):
    """
    Fast GPU-vectorized exact FP32 reference (TF32 disabled) matching the problem's
    normative specification bit-for-bit.
    Returns (ref_out [B, Tq, K], scores_list, max_vis_abs_list) where scores_list[b][i]
    is competitive scores and max_vis_abs_list[b][i] is max|score_visible| over ALL visible blocks.
    """
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        B, Tq, E = hidden_new.shape
        Tc = cached_ik.shape[1]
        D = w_k.shape[0]
        H = w_q.shape[0] // D
        n_budget = topk // block_size
        n_comp = n_budget - n_suffix
        device = hidden_new.device

        wq_f = w_q.float()
        wk_f = w_k.float()
        qn_f = q_norm_w.float()
        kn_f = k_norm_w.float()

        ref_out = torch.full((B, Tq, topk), -1, dtype=torch.int32, device=device)
        all_meta = []  # per (b, i): (comp_scores_cpu, max_vis_abs, all_vis_equal)

        inv_sqrt_d = D ** -0.5

        for b in range(B):
            hn_f = hidden_new[b].float()
            ck_f = cached_ik[b].float()
            ik_new = hn_f @ wk_f.T  # [Tq, D]
            ik = torch.cat((ck_f, ik_new), dim=0)  # [Tc + Tq, D]
            iq_raw = (hn_f @ wq_f.T).view(Tq, H, D)  # [Tq, H, D]
            pos_q = torch.arange(Tc, Tc + Tq, device=device, dtype=torch.int64)
            iq = partial_rope_ref(rms_norm_ref(iq_raw, qn_f), pos_q.unsqueeze(-1))  # [Tq, H, D]

            total_len = Tc + Tq
            full_blocks = total_len // block_size
            # Full block keys
            if full_blocks > 0:
                ik_full = ik[: full_blocks * block_size].view(full_blocks, block_size, D)
                means = ik_full.mean(dim=1).bfloat16().float()
                pos_k = torch.arange(0, full_blocks, device=device, dtype=torch.int64) * block_size
                full_keys = partial_rope_ref(rms_norm_ref(means, kn_f), pos_k)  # [full_blocks, D]
            else:
                full_keys = torch.empty((0, D), dtype=torch.float32, device=device)

            # Compute scores for all queries vs all full blocks in chunks to save memory
            b_meta = []
            # Process queries in chunks of 512
            q_chunk = 512
            for i0 in range(0, Tq, q_chunk):
                i1 = min(Tq, i0 + q_chunk)
                iq_c = iq[i0:i1]  # [Qc, H, D]
                # Full-block scores: [Qc, full_blocks]
                if full_blocks > 0:
                    # [Qc*H, D] @ [D, full_blocks] -> [Qc, H, full_blocks]
                    # Chunk full_blocks if large
                    dots_sum = torch.zeros((i1 - i0, full_blocks), dtype=torch.float32, device=device)
                    k_chunk = 8192
                    for k0 in range(0, full_blocks, k_chunk):
                        k1 = min(full_blocks, k0 + k_chunk)
                        dots = torch.matmul(iq_c.reshape(-1, D), full_keys[k0:k1].T)
                        dots = dots.view(i1 - i0, H, k1 - k0).relu().sum(dim=1) * inv_sqrt_d
                        dots_sum[:, k0:k1] = dots
                else:
                    dots_sum = torch.empty((i1 - i0, 0), dtype=torch.float32, device=device)

                for i in range(i0, i1):
                    p = Tc + i
                    vis_blocks = p // block_size + 1
                    suffix_start = max(0, vis_blocks - n_suffix)

                    # Score of the last (potentially partial) block
                    last_blk = vis_blocks - 1
                    last_start = last_blk * block_size
                    last_end = p + 1
                    if last_end - last_start < block_size:
                        last_mean = ik[last_start:last_end].mean(dim=0).bfloat16().float()
                        last_key = partial_rope_ref(rms_norm_ref(last_mean, kn_f), torch.tensor(last_start, device=device))
                        last_score = (iq[i] @ last_key).relu().sum() * inv_sqrt_d
                        if vis_blocks > 1:
                            vis_scores = torch.cat((dots_sum[i - i0, :vis_blocks - 1], last_score.view(1)))
                        else:
                            vis_scores = last_score.view(1)
                    else:
                        vis_scores = dots_sum[i - i0, :vis_blocks]

                    max_vis_abs = float(vis_scores.abs().max().item())
                    all_vis_equal = bool((vis_scores == vis_scores[0]).all().item())

                    if vis_blocks <= n_budget:
                        ids = torch.arange(0, p + 1, dtype=torch.int32, device=device)
                        ref_out[b, i, : p + 1] = ids
                        b_meta.append((None, max_vis_abs, all_vis_equal))
                    else:
                        comp_scores = vis_scores[:suffix_start]
                        # Stable descending sort by score (tie-break by smaller index)
                        # Use negative score with stable=True!
                        order = torch.argsort(-comp_scores, stable=True)
                        chosen_comp = order[:n_comp]
                        chosen_suffix = torch.arange(suffix_start, vis_blocks, device=device)
                        chosen = torch.sort(torch.cat((chosen_comp, chosen_suffix))).values
                        # Expand chosen blocks to tokens
                        offsets = torch.arange(block_size, device=device).unsqueeze(0)  # [1, 4]
                        toks = (chosen.unsqueeze(1) * block_size + offsets).reshape(-1)
                        toks = toks[toks <= p].to(torch.int32)
                        ref_out[b, i, : toks.numel()] = toks
                        b_meta.append((comp_scores.cpu(), max_vis_abs, all_vis_equal))
            all_meta.append(b_meta)
        return ref_out, all_meta
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def verify_case(name, lib, hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w,
                block_size=4, topk=2176, check_ref_rows=None):
    B, Tq, E = hidden_new.shape
    Tc = cached_ik.shape[1]
    D = w_k.shape[0]
    H = w_q.shape[0] // D
    n_budget = topk // block_size
    n_suffix = 32
    n_comp = n_budget - n_suffix

    # Save byte copies of inputs for immutability check
    in_bytes = [t.clone() for t in (hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w)]

    out = torch.full((B, Tq, topk), -777, dtype=torch.int32, device=hidden_new.device)

    lib.solution(
        ctypes.c_void_p(hidden_new.data_ptr()),
        ctypes.c_void_p(cached_ik.data_ptr()),
        ctypes.c_void_p(w_q.data_ptr()),
        ctypes.c_void_p(w_k.data_ptr()),
        ctypes.c_void_p(q_norm_w.data_ptr()),
        ctypes.c_void_p(k_norm_w.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(B), ctypes.c_int(Tq), ctypes.c_int(Tc),
        ctypes.c_int(E), ctypes.c_int(H), ctypes.c_int(D),
        ctypes.c_int(block_size), ctypes.c_int(topk),
    )
    torch.cuda.synchronize()

    # Check input immutability
    for idx, (orig, cur) in enumerate(zip(in_bytes, (hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w))):
        if not torch.equal(orig.view(torch.uint8), cur.view(torch.uint8)):
            raise AssertionError(f"[{name}] Input tensor {idx} was modified!")

    ref_out, all_meta = reference_scores_and_out(
        hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, block_size, topk, n_suffix
    )

    # Exact match fast path
    exact_rows = (out == ref_out).all(dim=-1)
    num_exact = int(exact_rows.sum().item())
    total_rows = B * Tq

    if num_exact == total_rows:
        print(f"  [PASS] {name:28s}: {num_exact}/{total_rows} rows BIT-EXACT match!")
        return

    # Detailed 3-step judge check on non-exact rows
    out_cpu = out.cpu()
    ref_cpu = ref_out.cpu()
    max_ratio = 0.0
    diff_rows = 0
    for b in range(B):
        for i in range(Tq):
            if exact_rows[b, i]:
                continue
            diff_rows += 1
            p = Tc + i
            vis_blocks = p // block_size + 1
            suffix_start = max(0, vis_blocks - n_suffix)
            expected_num_blocks = min(n_budget, vis_blocks)

            row = out_cpu[b, i].tolist()
            # Step 1: structure check
            # Find first -1
            valid = []
            seen_pad = False
            for v in row:
                if v == -1:
                    seen_pad = True
                else:
                    if seen_pad:
                        raise AssertionError(f"[{name}] b={b}, i={i}: non -1 ({v}) after -1 padding")
                    if v < 0 or v > p:
                        raise AssertionError(f"[{name}] b={b}, i={i}: token {v} out of [0, {p}]")
                    if valid and v <= valid[-1]:
                        raise AssertionError(f"[{name}] b={b}, i={i}: not strictly ascending at {valid[-1]} -> {v}")
                    valid.append(v)

            # Reconstruct blocks and verify completeness
            blocks = []
            idx = 0
            while idx < len(valid):
                blk = valid[idx] // block_size
                b_start = blk * block_size
                b_end = min(b_start + block_size, p + 1)
                expected_toks = list(range(b_start, b_end))
                got_toks = valid[idx : idx + len(expected_toks)]
                if got_toks != expected_toks:
                    raise AssertionError(
                        f"[{name}] b={b}, i={i}: incomplete block {blk}, expected {expected_toks}, got {got_toks}"
                    )
                blocks.append(blk)
                idx += len(expected_toks)

            if len(blocks) != expected_num_blocks:
                raise AssertionError(
                    f"[{name}] b={b}, i={i}: got {len(blocks)} blocks, expected {expected_num_blocks}"
                )

            # Check mandatory suffix
            suffix_expected = set(range(suffix_start, vis_blocks))
            if not suffix_expected.issubset(set(blocks)):
                raise AssertionError(f"[{name}] b={b}, i={i}: missing mandatory suffix blocks")

            # Step 2 & 3: block set diff + cutoff-band check
            ref_row = [v for v in ref_cpu[b, i].tolist() if v != -1]
            ref_blocks = sorted(set(v // block_size for v in ref_row))
            got_set = set(blocks)
            ref_set = set(ref_blocks)
            if got_set == ref_set:
                continue

            comp_scores, max_vis_abs, all_vis_equal = all_meta[b][i]
            if all_vis_equal:
                raise AssertionError(
                    f"[{name}] b={b}, i={i}: all-tied row mismatch (no tolerance allowed)! "
                    f"symdiff={sorted(got_set ^ ref_set)[:10]}"
                )
            if comp_scores is None:
                raise AssertionError(f"[{name}] b={b}, i={i}: mismatch when vis_blocks <= budget")

            # Find score_cutoff = 512th highest competitive score
            ref_comp = [blk for blk in ref_blocks if blk < suffix_start]
            score_cutoff = float(min(comp_scores[blk].item() for blk in ref_comp))
            tol = 1e-2 + 1e-2 * max_vis_abs
            symdiff = got_set ^ ref_set
            for blk in symdiff:
                s = float(comp_scores[blk].item())
                err = abs(s - score_cutoff)
                ratio = err / tol if tol > 0 else float("inf")
                max_ratio = max(max_ratio, ratio)
                if err > tol:
                    raise AssertionError(
                        f"[{name}] b={b}, i={i}: block {blk} outside cutoff band! "
                        f"|{s:.6f} - {score_cutoff:.6f}| = {err:.6f} > tol {tol:.6f} "
                        f"(max_vis_abs={max_vis_abs:.6f})"
                    )

    print(
        f"  [PASS] {name:28s}: {num_exact}/{total_rows} bit-exact, "
        f"{diff_rows} within tolerance (max err/tol = {max_ratio:.4f})"
    )


def benchmark_case(name, lib, B, Tq, Tc, E=3072, H=8, D=128, block_size=4, topk=2176,
                   warmup=10, iters=100):
    device = torch.device("cuda")
    torch.manual_seed(42)
    hidden_new = torch.randn((B, Tq, E), dtype=torch.bfloat16, device=device) * 0.5
    cached_ik = torch.randn((B, Tc, D), dtype=torch.bfloat16, device=device) * 0.5
    w_q = torch.randn((H * D, E), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(E))
    w_k = torch.randn((D, E), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(E))
    q_norm_w = torch.randn((D,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    k_norm_w = torch.randn((D,), dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    out = torch.empty((B, Tq, topk), dtype=torch.int32, device=device)

    args = (
        ctypes.c_void_p(hidden_new.data_ptr()),
        ctypes.c_void_p(cached_ik.data_ptr()),
        ctypes.c_void_p(w_q.data_ptr()),
        ctypes.c_void_p(w_k.data_ptr()),
        ctypes.c_void_p(q_norm_w.data_ptr()),
        ctypes.c_void_p(k_norm_w.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(B), ctypes.c_int(Tq), ctypes.c_int(Tc),
        ctypes.c_int(E), ctypes.c_int(H), ctypes.c_int(D),
        ctypes.c_int(block_size), ctypes.c_int(topk),
    )

    for _ in range(warmup):
        lib.solution(*args)
    torch.cuda.synchronize()

    times = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        lib.solution(*args)
        end_ev.record()
        torch.cuda.synchronize()
        times.append(start_ev.elapsed_time(end_ev))

    times.sort()
    med = times[len(times) // 2]
    p10 = times[int(len(times) * 0.1)]
    p90 = times[int(len(times) * 0.9)]
    print(f"  [BENCH] {name:24s} (B={B:2d}, Tq={Tq:4d}, Tc={Tc:6d}): median={med:.4f} ms (p10={p10:.4f}, p90={p90:.4f})")
    return med


def main():
    sol_path = sys.argv[1] if len(sys.argv) > 1 else "solution.cu"
    mode = sys.argv[2] if len(sys.argv) > 2 else "all"  # "verify", "bench", "all"

    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc_major}{cc_minor}"
    so_path = "/tmp/libsolution_isa.so"
    cmd = [
        "/usr/local/cuda/bin/nvcc",
        "-O3",
        f"-arch={arch}",
        "--shared",
        "-Xcompiler", "-fPIC",
        sol_path,
        "-o", so_path,
    ]
    print(f"Compiling {sol_path} for {arch}...")
    subprocess.run(cmd, check=True)

    # Also test Hopper sm_90 AND sm_90a (WGMMA) compilation!
    hopper_obj = "/tmp/solution_sm90.o"
    for flag in [["-arch=sm_90"], ["-gencode", "arch=compute_90a,code=sm_90a"]]:
        cmd_h20 = [
            "/usr/local/cuda/bin/nvcc",
            "-O3",
            *flag,
            "-c",
            sol_path,
            "-o", hopper_obj,
        ]
        print(f"Verifying H20 {' '.join(flag)} compilation...")
        subprocess.run(cmd_h20, check=True)
    print("Local, sm_90, and sm_90a WGMMA compilations all succeeded!\n")

    lib = ctypes.CDLL(so_path)
    device = torch.device("cuda")
    E, H, D, Bk, K = 3072, 8, 128, 4, 2176

    def make_inputs(B, Tq, Tc, seed=0, signed_w=True):
        torch.manual_seed(seed)
        hn = torch.randn((B, Tq, E), dtype=torch.bfloat16, device=device) * 0.5
        ck = torch.randn((B, Tc, D), dtype=torch.bfloat16, device=device) * 0.5
        wq = torch.randn((H * D, E), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(E))
        wk = torch.randn((D, E), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(E))
        if signed_w:
            qn = torch.randn((D,), dtype=torch.bfloat16, device=device)
            kn = torch.randn((D,), dtype=torch.bfloat16, device=device)
        else:
            qn = torch.ones((D,), dtype=torch.bfloat16, device=device)
            kn = torch.ones((D,), dtype=torch.bfloat16, device=device)
        return hn, ck, wq, wk, qn, kn

    if mode in ("verify", "all"):
        print("=== Correctness Verification ===")
        # 1. Sample run case
        verify_case("sample_1_3_5", lib, *make_inputs(1, 3, 5, seed=1))
        # 2. Non-4-aligned Tc with competitive selection
        verify_case("unaligned_tc_2501_tq_67", lib, *make_inputs(2, 67, 2501, seed=2))
        verify_case("unaligned_tc_3_tq_2300", lib, *make_inputs(1, 2300, 3, seed=3))
        # 3. Exact 544-block boundary (p=2174, 2175, 2176, 2177, 2178, 2179, 2180)
        verify_case("boundary_544_blocks", lib, *make_inputs(2, 16, 2170, seed=4))
        # 4. All-zero tied row
        hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=5)
        wq.zero_()
        verify_case("all_zero_tied", lib, hn, ck, wq, wk, qn, kn)
        # 5. Non-zero all-tied row (identical cached_ik & w_k=0 & k_norm_w[:64]=0 so RoPE doesn't vary keys)
        hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=6)
        ck.fill_(1.5)
        wk.zero_()
        kn[:64] = 0.0
        qn[:64] = 0.0
        qn[64:] = 1.0
        kn[64:] = 1.0
        verify_case("nonzero_tied_nonrotary", lib, hn, ck, wq, wk, qn, kn)
        # 6. Adversarial non-zero all-tied row (rotary keys non-zero, q rotary zero!)
        hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=7)
        ck.fill_(1.5)
        wk.zero_()
        qn[:64] = 0.0
        qn[64:] = 1.0
        kn[:] = 1.0
        verify_case("nonzero_tied_adv_rope", lib, hn, ck, wq, wk, qn, kn)
        # 7. Signed norm weights (strongly negative/positive)
        hn, ck, wq, wk, qn, kn = make_inputs(2, 32, 4096, seed=8, signed_w=True)
        qn *= -3.0
        kn *= -2.0
        verify_case("signed_norm_weights", lib, hn, ck, wq, wk, qn, kn)
        # 8. All 4 official performance cases!
        verify_case("official_prefill_8k", lib, *make_inputs(1, 8192, 0, seed=101))
        verify_case("official_prefill_chunk", lib, *make_inputs(1, 8192, 24576, seed=102))
        verify_case("official_decode_b8_16k", lib, *make_inputs(8, 8, 16384, seed=103))
        verify_case("official_decode_b32_128k", lib, *make_inputs(32, 8, 131072, seed=104))
        print()

    if mode in ("bench", "all"):
        print(f"=== Performance Benchmark on {torch.cuda.get_device_name(0)} ===")
        t1 = benchmark_case("prefill_8k", lib, 1, 8192, 0)
        t2 = benchmark_case("prefill_chunk_8k_32k", lib, 1, 8192, 24576)
        t3 = benchmark_case("decode_b8_16k", lib, 8, 8, 16384)
        t4 = benchmark_case("decode_b32_128k", lib, 32, 8, 131072)
        print(f"  TOTAL (4 cases): {t1 + t2 + t3 + t4:.4f} ms")


if __name__ == "__main__":
    main()
