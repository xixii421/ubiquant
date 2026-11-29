#!/usr/bin/env python3
"""
Local verification and benchmarking harness for Problem E (FP8 MoE Forward+Backward).
Runs on Colab L4 (sm_89) and also compile-checks Hopper sm_90a PTX/register stats.
"""
import argparse
import ctypes
import math
import os
import subprocess
import sys
import time
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BETA1 = 10.0
BETA2 = 10.0


def situglu(gate, up):
    return (BETA1 * torch.tanh(gate / BETA1) * torch.sigmoid(gate)) * (
        BETA2 * torch.tanh(up / BETA2)
    )


def dsitu(gate, up, dout):
    tg, tu = torch.tanh(gate / BETA1), torch.tanh(up / BETA2)
    s = torch.sigmoid(gate)
    dgate = dout * (BETA2 * tu) * ((1 - tg * tg) * s + BETA1 * tg * s * (1 - s))
    dup = dout * (BETA1 * tg * s) * (1 - tu * tu)
    return dgate, dup


@torch.inference_mode()
def reference_fp32(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev):
    r, h = x.shape
    e_local = w1.shape[0]
    y = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dx = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dprobs = torch.zeros_like(probs, dtype=torch.float32)
    dw1 = dw1_prev.clone()
    dw2 = dw2_prev.clone()
    offsets = [0] + tokens_per_expert.cpu().cumsum(dim=0).tolist()
    for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        rows = slice(start, end)
        xe = x[rows].float()
        pre = xe @ w1[expert].float().T
        gate, up = pre[:, 0::2], pre[:, 1::2]
        a = situglu(gate, up)
        z = a @ w2[expert].float().T
        p = probs[rows, 0]
        y[rows] = z * p[:, None]
        dye = dy[rows].float()
        dprobs[rows, 0] = (dye * z).sum(dim=-1)
        dz = dye * p[:, None]
        da = dz @ w2[expert].float()
        dw2[expert] += dz.T @ a
        dgate, dup = dsitu(gate, up, da)
        dpre = torch.empty_like(pre)
        dpre[:, 0::2], dpre[:, 1::2] = dgate, dup
        dx[rows] = dpre @ w1[expert].float()
        dw1[expert] += dpre.T @ xe
    return y.bfloat16(), dx.bfloat16(), dprobs, dw1, dw2


def compile_solution(cu_path: str, so_path: str, check_sm90a: bool = True):
    nvcc = "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc):
        nvcc = "nvcc"

    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    cmd = [
        nvcc,
        "-O3",
        f"-arch={arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-lineinfo",
        cu_path,
        "-o",
        so_path,
    ]
    print(f"[Compile {arch}] {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:\n", res.stdout)
        print("STDERR:\n", res.stderr)
        sys.exit(1)
    if res.stderr.strip():
        print(res.stderr.strip())

    if check_sm90a:
        cubin_path = so_path + ".sm90a.cubin"
        cmd90 = [
            nvcc,
            "-O3",
            "-arch=sm_90a",
            "-cubin",
            "-Xptxas",
            "-v",
            cu_path,
            "-o",
            cubin_path,
        ]
        print(f"[Compile-Check sm_90a] {' '.join(cmd90)}")
        res90 = subprocess.run(cmd90, capture_output=True, text=True)
        if res90.returncode != 0:
            print("SM90a COMPILE FAILED!")
            print("STDOUT:\n", res90.stdout)
            print("STDERR:\n", res90.stderr)
            sys.exit(1)
        print("--- sm_90a ptxas stats ---")
        print(res90.stderr.strip())
        if os.path.exists(cubin_path):
            os.remove(cubin_path)


def load_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.solution.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # indice
        ctypes.c_void_p,  # probs
        ctypes.c_void_p,  # tokens_per_expert
        ctypes.c_void_p,  # w1
        ctypes.c_void_p,  # w2
        ctypes.c_void_p,  # dy
        ctypes.c_void_p,  # dw1_prev
        ctypes.c_void_p,  # dw2_prev
        ctypes.c_void_p,  # y
        ctypes.c_void_p,  # dx
        ctypes.c_void_p,  # dprobs
        ctypes.c_void_p,  # dw1
        ctypes.c_void_p,  # dw2
        ctypes.c_int,     # r
        ctypes.c_int,     # h
        ctypes.c_int,     # f
        ctypes.c_int,     # e
        ctypes.c_int,     # k
    ]
    lib.solution.restype = None
    return lib


def call_solution(lib, x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2):
    r, h = x.shape
    e = w1.shape[0]
    f = w2.shape[2]
    k = 1
    lib.solution(
        x.data_ptr(),
        indice.data_ptr(),
        probs.data_ptr(),
        tpe.data_ptr(),
        w1.data_ptr(),
        w2.data_ptr(),
        dy.data_ptr(),
        dw1_prev.data_ptr(),
        dw2_prev.data_ptr(),
        y.data_ptr(),
        dx.data_ptr(),
        dprobs.data_ptr(),
        dw1.data_ptr(),
        dw2.data_ptr(),
        r,
        h,
        f,
        e,
        k,
    )


def check_metrics(name, outs, refs, limits, valid_r):
    names = ["y", "dx", "dprobs", "dw1", "dw2"]
    ok = True
    parts = []
    for tname, out, ref in zip(names, outs, refs):
        L, M = limits[tname]
        of = out.float()
        rf = ref.float()
        if torch.isnan(of).any() or torch.isinf(of).any():
            print(f"  FAIL [{name}] {tname}: contains NaN/Inf!")
            return False
        # Check padding rows strictly zero for y, dx, dprobs
        if tname in ("y", "dx", "dprobs") and valid_r < out.shape[0]:
            pad_max = of[valid_r:].abs().max().item()
            if pad_max != 0.0:
                print(f"  FAIL [{name}] {tname}: padding rows non-zero (max={pad_max})!")
                ok = False
        if rf.numel() == 0:
            parts.append(f"{tname}=empty")
            continue
        diff = of - rf
        ref_norm = rf.norm().item()
        diff_norm = diff.norm().item()
        rel_l2 = diff_norm / ref_norm if ref_norm > 0 else diff_norm
        rms = math.sqrt((rf * rf).mean().item())
        max_abs = diff.abs().max().item()
        max_norm = max_abs / rms if rms > 0 else max_abs
        passed = (rel_l2 <= L) and (max_norm <= M)
        if not passed:
            ok = False
        mark = "OK" if passed else "FAIL"
        parts.append(f"{tname}:{rel_l2:.4f}/{max_norm:.3f}({mark})")
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name:24s} | " + " | ".join(parts))
    return ok


def make_inputs(r, e, h, f, tpe_list, prev_vals=(0.25, -0.125), seed=42, scale_std=0.2):
    g = torch.Generator(device="cuda").manual_seed(seed)
    tpe = torch.tensor(tpe_list, dtype=torch.int32, device="cuda")
    valid_r = int(tpe.sum().item())
    assert valid_r <= r
    indice = torch.full((r, 1), -1, dtype=torch.int32, device="cuda")
    off = 0
    for ex, cnt in enumerate(tpe_list):
        if cnt > 0:
            indice[off : off + cnt, 0] = ex
        off += cnt
    probs = torch.rand((r, 1), generator=g, dtype=torch.float32, device="cuda") * 0.5 + 0.1
    if valid_r < r:
        probs[valid_r:] = 0.77  # ensure invalid rows are NOT used even if probs != 0
    x = (torch.randn((r, h), generator=g, dtype=torch.float32, device="cuda") * scale_std).bfloat16()
    w1 = (torch.randn((e, 2 * f, h), generator=g, dtype=torch.float32, device="cuda") * (1.0 / math.sqrt(h))).bfloat16()
    w2 = (torch.randn((e, h, f), generator=g, dtype=torch.float32, device="cuda") * (1.0 / math.sqrt(f))).bfloat16()
    dy = (torch.randn((r, h), generator=g, dtype=torch.float32, device="cuda") * scale_std).bfloat16()
    dw1_prev = torch.full((e, 2 * f, h), prev_vals[0], dtype=torch.float32, device="cuda")
    dw2_prev = torch.full((e, h, f), prev_vals[1], dtype=torch.float32, device="cuda")
    return x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev, valid_r


def run_case(lib, name, inputs, limits):
    x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev, valid_r = inputs
    r, h = x.shape
    e = w1.shape[0]
    f = w2.shape[2]
    # Poison preallocated outputs to guarantee full overwrite
    y = torch.full((r, h), 99.0, dtype=torch.bfloat16, device="cuda")
    dx = torch.full((r, h), -77.0, dtype=torch.bfloat16, device="cuda")
    dprobs = torch.full((r, 1), 55.0, dtype=torch.float32, device="cuda")
    dw1 = torch.full((e, 2 * f, h), 33.0, dtype=torch.float32, device="cuda")
    dw2 = torch.full((e, h, f), -44.0, dtype=torch.float32, device="cuda")

    # Save clones of inputs to verify read-only
    x_orig = x.clone()
    w1_orig = w1.clone()
    dw1p_orig = dw1_prev.clone()

    call_solution(lib, x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2)
    torch.cuda.synchronize()

    assert torch.equal(x, x_orig), f"{name}: x was mutated!"
    assert torch.equal(w1, w1_orig), f"{name}: w1 was mutated!"
    assert torch.equal(dw1_prev, dw1p_orig), f"{name}: dw1_prev was mutated!"

    refs = reference_fp32(x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev)
    return check_metrics(name, (y, dx, dprobs, dw1, dw2), refs, limits, valid_r)


def make_uniform_tpe(r, e, seed=1):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, e, (r,), generator=g)
    return torch.bincount(idx, minlength=e).tolist()


def make_hot_tpe(r, e, seed=2):
    g = torch.Generator().manual_seed(seed)
    weights = torch.ones(e)
    weights[:4] = 6.0
    idx = torch.multinomial(weights, r, replacement=True, generator=g)
    return torch.bincount(idx, minlength=e).tolist()


def run_all_checks(lib):
    std_limits = {k: (0.12, 1.3) for k in ("y", "dx", "dprobs", "dw1", "dw2")}
    fp8_limits = {k: (0.12, 3.0) for k in ("y", "dx", "dprobs", "dw1", "dw2")}
    situ_limits = {
        "y": (8e-3, 0.05),
        "dx": (4e-2, 2.0),
        "dprobs": (5e-3, 0.5),
        "dw1": (5e-3, 1.0),
        "dw2": (5e-3, 1.0),
    }

    all_ok = True

    # 1. check-empty
    inp = make_inputs(0, 4, 128, 128, [0, 0, 0, 0])
    all_ok &= run_case(lib, "check-empty", inp, {k: (1e-6, 1e-6) for k in std_limits})

    # 2. check-small (non-128-multiple M, including 0 and 1 and 129)
    inp = make_inputs(520, 6, 256, 256, [0, 1, 7, 129, 255, 128], seed=10)
    all_ok &= run_case(lib, "check-small-256", inp, std_limits)

    # 2b. check-small non-128 H/F (fallback test)
    inp = make_inputs(37, 3, 64, 64, [10, 0, 20], seed=11)
    all_ok &= run_case(lib, "check-small-64", inp, std_limits)

    # 3. check-A-padding
    tpe = [31, 0, 127, 128, 129, 200, 15, 147]  # sum = 777 < 1024
    inp = make_inputs(1024, 8, 1536, 1536, tpe, seed=12)
    all_ok &= run_case(lib, "check-A-padding", inp, std_limits)

    # 4. check-situ-precision (exact FP8 representable values!)
    tpe = [64, 130, 0, 62]
    x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, valid_r = make_inputs(
        256, 4, 256, 256, tpe, seed=13
    )
    g = torch.Generator(device="cuda").manual_seed(13)
    # Small exact integers -> zero FP8 quantization error!
    x = torch.randint(-2, 3, x.shape, generator=g, device="cuda").bfloat16() * 0.25
    w1 = torch.randint(-2, 3, w1.shape, generator=g, device="cuda").bfloat16() * 0.125
    w2 = torch.randint(-2, 3, w2.shape, generator=g, device="cuda").bfloat16() * 0.125
    dy = torch.randint(-2, 3, dy.shape, generator=g, device="cuda").bfloat16() * 0.25
    # Also note: a = situglu(gate, up) may not be exact FP8, so scale w1 very cleanly
    # Actually let's test with constant per-block values so even a is exact FP8!
    x.fill_(0.5)
    w1.fill_(0.0625)
    w2.fill_(0.0625)
    dy.fill_(0.5)
    probs.fill_(0.5)
    all_ok &= run_case(
        lib,
        "check-situ-precision",
        (x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, valid_r),
        situ_limits,
    )

    # 5. Six FP8 granularity checks (H=F=1536, E=32, prev=0)
    H, F, E = 1536, 1536, 32

    # 5a. check-fp8-x-channels
    tpe = make_uniform_tpe(1024, E, seed=20)
    inp = list(make_inputs(1024, E, H, F, tpe, prev_vals=(0.0, 0.0), seed=20))
    ch_scale = torch.ones(H, device="cuda")
    for b in range(H // 128):
        ch_scale[b * 128 : (b + 1) * 128] = 64.0 if (b % 2 == 0) else 0.015625
    inp[0] = (inp[0].float() * ch_scale[None, :]).bfloat16()
    inp[4] = (inp[4].float() / ch_scale[None, None, :]).bfloat16()
    all_ok &= run_case(lib, "check-fp8-x-channels", tuple(inp), fp8_limits)

    # 5b. check-fp8-a-channels
    tpe = make_uniform_tpe(1024, E, seed=21)
    inp = list(make_inputs(1024, E, H, F, tpe, prev_vals=(0.0, 0.0), seed=21))
    f_scale = torch.ones(F, device="cuda")
    for b in range(F // 128):
        f_scale[b * 128 : (b + 1) * 128] = 8.0 if (b % 2 == 0) else 0.125
    # Scale w1 up-rows (odd rows) to vary a channel magnitude, inversely compensate w2
    w1_f = inp[4].float()
    w1_f[:, 1::2, :] *= f_scale[None, :, None]
    inp[4] = w1_f.bfloat16()
    inp[5] = (inp[5].float() / f_scale[None, None, :]).bfloat16()
    all_ok &= run_case(lib, "check-fp8-a-channels", tuple(inp), fp8_limits)

    # 5c. check-fp8-dz-channels
    tpe = make_uniform_tpe(1024, E, seed=22)
    inp = list(make_inputs(1024, E, H, F, tpe, prev_vals=(0.0, 0.0), seed=22))
    inp[6] = (inp[6].float() * ch_scale[None, :]).bfloat16()
    inp[5] = (inp[5].float() / ch_scale[None, :, None]).bfloat16()
    all_ok &= run_case(lib, "check-fp8-dz-channels", tuple(inp), fp8_limits)

    # 5d. check-fp8-dpre-channels
    tpe = make_uniform_tpe(1024, E, seed=23)
    inp = list(make_inputs(1024, E, H, F, tpe, prev_vals=(0.0, 0.0), seed=23))
    f2_scale = torch.ones(2 * F, device="cuda")
    for b in range((2 * F) // 128):
        f2_scale[b * 128 : (b + 1) * 128] = 16.0 if (b % 2 == 0) else 0.0625
    inp[4] = (inp[4].float() * f2_scale[None, :, None]).bfloat16()
    all_ok &= run_case(lib, "check-fp8-dpre-channels", tuple(inp), fp8_limits)

    # 5e. check-fp8-wgrad-x-rows (R=8192)
    tpe = make_uniform_tpe(8192, E, seed=24)
    inp = list(make_inputs(8192, E, H, F, tpe, prev_vals=(0.0, 0.0), seed=24))
    row_scale = torch.ones(8192, device="cuda")
    off = 0
    for cnt in tpe:
        for local_r in range(cnt):
            row_scale[off + local_r] = 32.0 if ((local_r // 128) % 2 == 0) else 0.03125
        off += cnt
    inp[0] = (inp[0].float() * row_scale[:, None]).bfloat16()
    inp[6] = (inp[6].float() / row_scale[:, None]).bfloat16()
    all_ok &= run_case(lib, "check-fp8-wgrad-x-rows", tuple(inp), fp8_limits)

    # 5f. check-fp8-wgrad-a-rows (R=8192)
    tpe = make_uniform_tpe(8192, E, seed=25)
    inp = list(make_inputs(8192, E, H, F, tpe, prev_vals=(0.0, 0.0), seed=25))
    row_scale = torch.ones(8192, device="cuda")
    off = 0
    for cnt in tpe:
        for local_r in range(cnt):
            row_scale[off + local_r] = 32.0 if ((local_r // 128) % 2 == 0) else 0.03125
        off += cnt
    inp[2] = inp[2] * row_scale[:, None]  # scale probs so dz scales with row_scale
    inp[6] = (inp[6].float() * row_scale[:, None]).bfloat16()
    all_ok &= run_case(lib, "check-fp8-wgrad-a-rows", tuple(inp), fp8_limits)

    return all_ok


def bench_cases(lib, iters=10, warmup=3):
    cases = [
        ("train-A-uniform", 49152, 32, 1536, 1536, make_uniform_tpe(49152, 32, 100)),
        ("train-A-hot",     49152, 32, 1536, 1536, make_hot_tpe(49152, 32, 101)),
        ("train-B-uniform", 49152, 48, 3072, 2560, make_uniform_tpe(49152, 48, 102)),
        ("train-B-hot",     49152, 48, 3072, 2560, make_hot_tpe(49152, 48, 103)),
    ]
    total_ms = 0.0
    print("\n=== Benchmark (local GPU) ===")
    for name, r, e, h, f, tpe in cases:
        inp = make_inputs(r, e, h, f, tpe, seed=200)
        x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, valid_r = inp
        y = torch.empty((r, h), dtype=torch.bfloat16, device="cuda")
        dx = torch.empty((r, h), dtype=torch.bfloat16, device="cuda")
        dprobs = torch.empty((r, 1), dtype=torch.float32, device="cuda")
        dw1 = torch.empty((e, 2 * f, h), dtype=torch.float32, device="cuda")
        dw2 = torch.empty((e, h, f), dtype=torch.float32, device="cuda")

        for _ in range(warmup):
            call_solution(lib, x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2)
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            s.record()
            call_solution(lib, x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2)
            en.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(en))
        times.sort()
        med = times[len(times) // 2]
        flops = 18.0 * r * h * f
        tflops = flops / (med * 1e-3) / 1e12
        total_ms += med
        print(f"  {name:18s}: {med:8.3f} ms  ({tflops:6.2f} TFLOPS)")
        del x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2
        torch.cuda.empty_cache()
    print(f"  {'TOTAL':18s}: {total_ms:8.3f} ms")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cu_path")
    p.add_argument("--no-bench", action="store_true")
    p.add_argument("--no-sm90a", action="store_true")
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()

    so_path = "/tmp/libsolution_e.so"
    compile_solution(args.cu_path, so_path, check_sm90a=not args.no_sm90a)
    lib = load_lib(so_path)

    ok = run_all_checks(lib)
    if not ok:
        print("\nSOME CORRECTNESS CHECKS FAILED!")
        sys.exit(1)
    print("\nALL CORRECTNESS CHECKS PASSED!")

    if not args.no_bench:
        bench_cases(lib, iters=args.iters)
