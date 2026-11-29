#!/usr/bin/env python3
"""
Ephemeral Modal H100 (sm_90a) compiler, exact FP32 PyTorch verifier, SASS analyzer,
and benchmark runner for Problem B (Sink Attention).

Usage:
    uvx modal run iquest/preliminary-round/problem-b-sink-attention/modal_h100_test.py \
        --cu iquest/preliminary-round/problem-b-sink-attention/versions/v14_fa3_int8_igmma_296tops.cu
    uvx modal run iquest/preliminary-round/problem-b-sink-attention/modal_h100_test.py \
        --cu iquest/preliminary-round/problem-b-sink-attention/versions/v14_fa3_int8_igmma_296tops.cu \
        --ref-cu iquest/preliminary-round/problem-b-sink-attention/versions/v13_fa3_concurrent_wg_test.cu
"""
import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
)

app = modal.App("iquest-prob-b-h100")


def _compile_cu(cu_path: str, so_path: str, label: str) -> bool:
    import subprocess

    nvcc = "/usr/local/cuda/bin/nvcc"
    cmd = [
        nvcc,
        "-O3",
        "-gencode=arch=compute_90a,code=sm_90a",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-Xptxas",
        "-v",
        cu_path,
        "-o",
        so_path,
    ]
    print(f"[{label}] Compile: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[{label}] COMPILE FAILED!")
        print(res.stdout)
        print(res.stderr)
        return False

    print(f"--- [{label}] ptxas -v summary ---")
    for line in res.stderr.splitlines():
        if any(k in line for k in ("Compiling entry", "stack frame", "Used ", "warning", "error", "cmem", "smem")):
            print(" ", line)

    sass_cmd = (
        f"/usr/local/cuda/bin/cuobjdump -sass {so_path} | "
        "grep -oE '\\b[HQIB]GMMA\\.[A-Za-z0-9_.]+' | sort | uniq -c | sort -rn | head -n 20"
    )
    g_res = subprocess.run(["bash", "-c", sass_cmd], capture_output=True, text=True)
    print(f"--- [{label}] SASS GMMA breakdown ---")
    print(g_res.stdout.strip() or "  (none)")
    return True


@app.function(gpu="H100", image=image, timeout=600)
def run_on_h100(cu_src: str, ref_cu_src: str = "", do_verify: bool = True, do_bench: bool = True, stress_acc: bool = True):
    import ctypes
    import math
    import statistics
    import torch

    print(f"GPU: {torch.cuda.get_device_name(0)}, CC: {torch.cuda.get_device_capability(0)}, PyTorch: {torch.__version__}")

    open("/tmp/solution.cu", "w").write(cu_src)
    if not _compile_cu("/tmp/solution.cu", "/tmp/libsol.so", "CANDIDATE"):
        return

    ref_lib = None
    if ref_cu_src:
        open("/tmp/ref_solution.cu", "w").write(ref_cu_src)
        if _compile_cu("/tmp/ref_solution.cu", "/tmp/libref.so", "BASELINE"):
            ref_lib = ctypes.CDLL("/tmp/libref.so")

    def load_lib(path):
        lib = ctypes.CDLL(path)
        lib.solution.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.solution.restype = None
        return lib

    sol_lib = load_lib("/tmp/libsol.so")
    if ref_lib is not None:
        ref_lib = load_lib("/tmp/libref.so")

    @torch.inference_mode()
    def ref_fp32(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
                 batch, total_q, total_k, hq, hkv, d, max_seqlen_q, max_seqlen_k):
        group = hq // hkv
        scale = 1.0 / math.sqrt(d)
        cq, ck = cu_seqlens_q.cpu().tolist(), cu_seqlens_k.cpu().tolist()
        for qs, qe, ks, ke in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
            lq, lk = qe - qs, ke - ks
            if lq == 0:
                continue
            rows = torch.arange(lq, device=q.device)[:, None]
            cols = torch.arange(lk, device=q.device)[None, :]
            invisible = cols > rows + (lk - lq)
            for h in range(hq):
                g = h // group
                qq = q[qs:qe, h].float()
                kk = k[ks:ke, g].float()
                scores = (qq @ kk.T * scale).masked_fill(invisible, -math.inf)
                sink = qq @ sink_key[g].float().T * scale
                z = torch.cat((scores, sink), dim=1)
                weights = z.softmax(dim=1)
                out[qs:qe, h] = (weights[:, :lk] @ v[ks:ke, g].float()).bfloat16()
                lse[h, qs:qe] = z.logsumexp(dim=1)

    def make_inputs(hq, hkv, d, lq_list, lk_list, mode="norm", seed=1234):
        torch.manual_seed(seed)
        cu_q = torch.tensor([0] + list(torch.cumsum(torch.tensor(lq_list), 0).tolist()), dtype=torch.int32, device="cuda")
        cu_k = torch.tensor([0] + list(torch.cumsum(torch.tensor(lk_list), 0).tolist()), dtype=torch.int32, device="cuda")
        total_q = int(cu_q[-1].item())
        total_k = int(cu_k[-1].item())
        max_sq = max(lq_list) if lq_list else 0
        max_sk = max(lk_list) if lk_list else 0

        if mode == "hand":
            q = torch.zeros((total_q, hq, d), dtype=torch.bfloat16, device="cuda")
            k = torch.zeros((total_k, hkv, d), dtype=torch.bfloat16, device="cuda")
            v = torch.empty((total_k, hkv, d), dtype=torch.bfloat16, device="cuda")
            v[0].fill_(1.0)
            v[1].fill_(3.0)
            sink_key = torch.zeros((hkv, 8, d), dtype=torch.bfloat16, device="cuda")
        else:
            q = torch.randn((total_q, hq, d), dtype=torch.bfloat16, device="cuda")
            k = torch.randn((total_k, hkv, d), dtype=torch.bfloat16, device="cuda")
            v = torch.randn((total_k, hkv, d), dtype=torch.bfloat16, device="cuda")
            sink_key = torch.randn((hkv, 8, d), dtype=torch.bfloat16, device="cuda")
            if mode == "zero_sink":
                sink_key.zero_()
            elif mode == "strong_sink":
                q = q.abs() + 0.5
                sink_key = sink_key.abs() * 10.0 + 2.0
            elif mode == "zero_q":
                q.zero_()
            elif mode == "scale2":
                q = (q.float() * 2.0).bfloat16()
                k = (k.float() * 2.0).bfloat16()
            elif mode == "scale05":
                q = (q.float() * 0.5).bfloat16()
                k = (k.float() * 0.5).bfloat16()
            elif mode == "uniform":
                q = (torch.rand((total_q, hq, d), device="cuda") * 2.0 - 1.0).bfloat16()
                k = (torch.rand((total_k, hkv, d), device="cuda") * 2.0 - 1.0).bfloat16()
                v = (torch.rand((total_k, hkv, d), device="cuda") * 2.0 - 1.0).bfloat16()
                sink_key = (torch.rand((hkv, 8, d), device="cuda") * 2.0 - 1.0).bfloat16()
            elif mode == "outlier_k":
                # Stress quantization with sparse outliers in K/V
                k[:, :, 0] *= 8.0
                v[:, :, 0] *= 8.0
        return q, k, v, sink_key, cu_q, cu_k, len(lq_list), total_q, total_k, max_sq, max_sk

    def call_sol(lib, q, k, v, sink_key, cu_q, cu_k, out, lse, batch, total_q, total_k, hq, hkv, d, max_sq, max_sk):
        lib.solution(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), sink_key.data_ptr(),
            cu_q.data_ptr(), cu_k.data_ptr(), out.data_ptr(), lse.data_ptr(),
            batch, total_q, total_k, hq, hkv, d, max_sq, max_sk
        )

    perf_cases = [
        ("prefill_b64_s128_d64", 48, 8, 64, [128] * 64, [128] * 64),
        ("prefill_b64_short_varlen_d64", 48, 8, 64, [63, 65, 191, 193] * 16, [63, 65, 191, 193] * 16),
        ("prefill_b1_s4096_d128", 48, 8, 128, [4096], [4096]),
        ("prefill_b1_s8192_d128", 48, 8, 128, [8192], [8192]),
        ("prefill_b1_s4097_d256", 48, 8, 256, [4097], [4097]),
        ("prefill_b1_s8191_d256", 48, 8, 256, [8191], [8191]),
    ]

    if do_verify:
        edge_cases = [
            ("hand_sample", 1, 1, 64, [2], [2], "hand"),
            ("empty_kv_d64", 48, 8, 64, [7, 0, 65], [0, 0, 0], "norm"),
            ("empty_kv_d128", 48, 8, 128, [129, 0, 1], [0, 0, 0], "norm"),
            ("empty_kv_d256", 48, 8, 256, [64, 3], [0, 0], "norm"),
            ("lq_gt_lk", 16, 4, 128, [100, 70, 0, 13], [30, 0, 10, 50], "norm"),
            ("zero_sink_d128", 48, 8, 128, [63, 129], [63, 129], "zero_sink"),
            ("strong_sink_d128", 48, 8, 128, [65, 130], [65, 130], "strong_sink"),
            ("zero_q_d256", 48, 8, 256, [33, 65], [33, 65], "zero_q"),
            ("mha_d64", 8, 8, 64, [1, 63, 65, 191, 193], [1, 63, 65, 191, 193], "norm"),
            ("mqa_d128", 48, 1, 128, [3, 64, 129], [3, 64, 129], "norm"),
            ("gqa_d256", 48, 8, 256, [63, 193, 257], [63, 193, 257], "norm"),
            ("b1_s1025_d128", 48, 8, 128, [1025], [1025], "norm"),
            ("b1_s1025_d256", 48, 8, 256, [1025], [1025], "norm"),
        ]
        verify_list = edge_cases + [(n, hq, hkv, d, lq, lk, "norm") for n, hq, hkv, d, lq, lk in perf_cases]
        if stress_acc:
            verify_list += [
                ("s4096_d128_zero_sink", 48, 8, 128, [4096], [4096], "zero_sink"),
                ("s4096_d128_strong_sink", 48, 8, 128, [4096], [4096], "strong_sink"),
                ("s4096_d128_zero_q", 48, 8, 128, [4096], [4096], "zero_q"),
                ("s4096_d128_scale2", 48, 8, 128, [4096], [4096], "scale2"),
                ("s4096_d128_scale05", 48, 8, 128, [4096], [4096], "scale05"),
                ("s4096_d128_uniform", 48, 8, 128, [4096], [4096], "uniform"),
                ("s4096_d128_outlier", 48, 8, 128, [4096], [4096], "outlier_k"),
                ("s4097_d256_scale2", 48, 8, 256, [4097], [4097], "scale2"),
                ("s4097_d256_strong_sink", 48, 8, 256, [4097], [4097], "strong_sink"),
                ("s4097_d256_outlier", 48, 8, 256, [4097], [4097], "outlier_k"),
            ]

        print("\n=== EXACT FP32 REFERENCE VERIFICATION ===")
        all_ok = True
        for name, hq, hkv, d, lq_list, lk_list, mode in verify_list:
            q, k, v, sink_key, cu_q, cu_k, batch, total_q, total_k, max_sq, max_sk = make_inputs(
                hq, hkv, d, lq_list, lk_list, mode=mode
            )
            out_ref = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device="cuda")
            lse_ref = torch.empty((hq, total_q), dtype=torch.float32, device="cuda")
            ref_fp32(q, k, v, sink_key, cu_q, cu_k, out_ref, lse_ref,
                     batch, total_q, total_k, hq, hkv, d, max_sq, max_sk)

            out = torch.full((total_q, hq, d), float("nan"), dtype=torch.bfloat16, device="cuda")
            lse = torch.full((hq, total_q), float("nan"), dtype=torch.float32, device="cuda")
            call_sol(sol_lib, q, k, v, sink_key, cu_q, cu_k, out, lse,
                     batch, total_q, total_k, hq, hkv, d, max_sq, max_sk)
            torch.cuda.synchronize()

            out_f, out_ref_f = out.float(), out_ref.float()
            out_err = (out_f - out_ref_f).abs()
            out_tol = 5e-3 + 2e-2 * out_ref_f.abs()
            out_ratio = out_err / out_tol
            out_fin = torch.isfinite(out_f).all().item()
            out_fails = int((~torch.isfinite(out_f) | (out_err > out_tol)).sum().item())

            lse_err = (lse - lse_ref).abs()
            lse_tol = 1e-3 + 1e-3 * lse_ref.abs()
            lse_ratio = lse_err / lse_tol
            lse_fin = torch.isfinite(lse).all().item()
            lse_fails = int((~torch.isfinite(lse) | (lse_err > lse_tol)).sum().item())

            ok = out_fin and lse_fin and out_fails == 0 and lse_fails == 0
            if not ok:
                all_ok = False
            max_or = out_ratio.max().item() if (total_q and out_fin) else float("nan")
            max_lr = lse_ratio.max().item() if (total_q and lse_fin) else float("nan")

            extra = ""
            if not ok and total_q > 0:
                if out_fails > 0 and out_fin:
                    flat_idx = int(out_ratio.argmax().item())
                    tok = flat_idx // (hq * d)
                    rem = flat_idx % (hq * d)
                    h_i = rem // d
                    d_i = rem % d
                    extra += f" | worst_out(q={tok},h={h_i},d={d_i}): got={out_f[tok,h_i,d_i].item():.4f} ref={out_ref_f[tok,h_i,d_i].item():.4f}"
                if lse_fails > 0 and lse_fin:
                    flat_idx = int(lse_ratio.argmax().item())
                    h_i = flat_idx // total_q
                    tok = flat_idx % total_q
                    extra += f" | worst_lse(h={h_i},q={tok}): got={lse[h_i,tok].item():.4f} ref={lse_ref[h_i,tok].item():.4f}"
            print(f"  {name:30s} | {'PASS' if ok else 'FAIL'} | out_r={max_or:6.3f} (fail={out_fails:6d}) | lse_r={max_lr:6.3f} (fail={lse_fails:6d}){extra}")
        print(f"VERIFY SUMMARY: {'ALL PASSED' if all_ok else 'SOME FAILED'}")

    if do_bench:
        print("\n=== H100 BENCHMARK (median of 100 runs, 20 warmup) ===")
        header = f"  {'Case':30s} | {'Cand (ms)':>10s} | {'TFLOPS':>7s}"
        if ref_lib is not None:
            header += f" | {'Base (ms)':>10s} | {'Speedup':>8s}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        cand_total = 0.0
        ref_total = 0.0
        for name, hq, hkv, d, lq_list, lk_list in perf_cases:
            q, k, v, sink_key, cu_q, cu_k, batch, total_q, total_k, max_sq, max_sk = make_inputs(
                hq, hkv, d, lq_list, lk_list, mode="norm", seed=42
            )
            out = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device="cuda")
            lse = torch.empty((hq, total_q), dtype=torch.float32, device="cuda")

            def bench(lib):
                for _ in range(20):
                    call_sol(lib, q, k, v, sink_key, cu_q, cu_k, out, lse,
                             batch, total_q, total_k, hq, hkv, d, max_sq, max_sk)
                torch.cuda.synchronize()
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(100)]
                for i in range(100):
                    starts[i].record()
                    call_sol(lib, q, k, v, sink_key, cu_q, cu_k, out, lse,
                             batch, total_q, total_k, hq, hkv, d, max_sq, max_sk)
                    ends[i].record()
                torch.cuda.synchronize()
                times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
                return statistics.median(times)

            t_cand = bench(sol_lib)
            cand_total += t_cand
            # Causal attention FLOPs: 4 * Hq * D * sum(L*(L+1)/2)
            flops = 4.0 * hq * d * sum(l * (l + 1) / 2.0 for l in lq_list)
            tflops = flops / (t_cand * 1e-3) / 1e12

            line = f"  {name:30s} | {t_cand:10.4f} | {tflops:7.1f}"
            if ref_lib is not None:
                t_ref = bench(ref_lib)
                ref_total += t_ref
                line += f" | {t_ref:10.4f} | {t_ref / t_cand:7.3f}x"
            print(line)

        tot_line = f"  {'TOTAL':30s} | {cand_total:10.4f} | {'':7s}"
        if ref_lib is not None:
            tot_line += f" | {ref_total:10.4f} | {ref_total / cand_total:7.3f}x"
        print(tot_line)


@app.local_entrypoint()
def main(cu: str, ref_cu: str = "", no_verify: bool = False, no_bench: bool = False, no_stress: bool = False):
    cu_src = open(cu).read()
    ref_cu_src = open(ref_cu).read() if ref_cu else ""
    run_on_h100.remote(
        cu_src=cu_src,
        ref_cu_src=ref_cu_src,
        do_verify=not no_verify,
        do_bench=not no_bench,
        stress_acc=not no_stress,
    )
