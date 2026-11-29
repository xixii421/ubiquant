#!/usr/bin/env python3
"""
Ephemeral Modal H100 (sm_90a) verification & profiling runner for Problem E.
Usage:
    uvx modal run iquest/preliminary-round/problem-e-fp8-moe/modal_h100_test.py --cu iquest/preliminary-round/problem-e-fp8-moe/solution.cu
"""
import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
)

app = modal.App("iquest-prob-e-h100")


@app.function(gpu="H100", image=image, timeout=300)
def run_on_h100(cu_src: str, vb_src: str, do_bench: bool = True, do_profile: bool = True):
    import ctypes
    import os
    import subprocess
    import sys
    import torch

    open("/tmp/solution.cu", "w").write(cu_src)
    open("/tmp/verify_and_bench.py", "w").write(vb_src)

    print(f"GPU: {torch.cuda.get_device_name(0)}, CC: {torch.cuda.get_device_capability(0)}, PyTorch: {torch.__version__}")
    nvcc = "/usr/local/cuda/bin/nvcc"
    so_path = "/tmp/libprob_e_sm90a.so"
    cmd = [
        nvcc, "-O3", "-arch=sm_90a", "--shared", "-Xcompiler", "-fPIC",
        "-Xptxas", "-v", "/tmp/solution.cu", "-o", so_path,
    ]
    print("[Compile sm_90a]", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("COMPILE FAILED!")
        print(res.stdout)
        print(res.stderr)
        return
    print("--- sm_90a ptxas -v ---")
    for line in res.stderr.splitlines():
        if any(k in line for k in ("Compiling entry", "stack frame", "Used ", "warning", "error")):
            print(line)

    sys.path.insert(0, "/tmp")
    import verify_and_bench as vb

    lib = vb.load_lib(so_path)
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaGetLastError.restype = ctypes.c_int

    def check_cuda_err(tag):
        torch.cuda.synchronize()
        err = cudart.cudaGetLastError()
        if err != 0:
            print(f"!!! CUDA ERROR after {tag}: code={err}")

    # Run all 11 standard checks + extra multi-call / small-r checks!
    std_limits = {k: (0.12, 1.3) for k in ("y", "dx", "dprobs", "dw1", "dw2")}
    fp8_limits = {k: (0.12, 3.0) for k in ("y", "dx", "dprobs", "dw1", "dw2")}
    situ_limits = {
        "y": (8e-3, 0.05),
        "dx": (4e-2, 2.0),
        "dprobs": (5e-3, 0.5),
        "dw1": (5e-3, 1.0),
        "dw2": (5e-3, 1.0),
    }

    print("\n=== Running Full Verification Suite on Real Hopper sm_90a ===")
    ok = vb.run_all_checks(lib)
    check_cuda_err("run_all_checks")

    # Extra stress checks that mimic IQuest judge edge cases!
    print("\n=== Extra Edge-Case Stress Tests ===")
    # A. r < 128 with H=F=128 (check-small!)
    inp = vb.make_inputs(37, 4, 128, 128, [0, 11, 19, 0], seed=50)
    ok &= vb.run_case(lib, "extra-small-r37-h128", inp, std_limits)
    check_cuda_err("extra-small-r37-h128")

    # B. Large A-padding (r=49152, valid_r=40123, preceded by bigger/smaller workspace!)
    tpe_pad = vb.make_uniform_tpe(40123, 32, seed=51)
    inp = vb.make_inputs(49152, 32, 1536, 1536, tpe_pad, seed=51)
    ok &= vb.run_case(lib, "extra-A-padding-49k", inp, std_limits)
    check_cuda_err("extra-A-padding-49k")

    # C. Same shape (r=1024, E=32, H=F=1536), DIFFERENT tokens_per_expert across consecutive calls!
    tpe1 = vb.make_uniform_tpe(1024, 32, seed=60)
    tpe2 = vb.make_hot_tpe(1024, 32, seed=61)
    ok &= vb.run_case(lib, "extra-same-shape-call1", vb.make_inputs(1024, 32, 1536, 1536, tpe1, seed=60), std_limits)
    ok &= vb.run_case(lib, "extra-same-shape-call2", vb.make_inputs(1024, 32, 1536, 1536, tpe2, seed=61), std_limits)
    check_cuda_err("extra-same-shape")

    # D. All invalid rows (r=256, valid_r=0)
    inp = vb.make_inputs(256, 4, 256, 256, [0, 0, 0, 0], seed=62)
    ok &= vb.run_case(lib, "extra-all-invalid-r256", inp, {k: (1e-6, 1e-6) for k in std_limits})
    check_cuda_err("extra-all-invalid-r256")

    # E. Realistic check-situ-precision (varied power-of-2 / exact FP8 values across channels!)
    tpe = [73, 191, 0, 128]
    x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, valid_r = vb.make_inputs(
        400, 4, 256, 256, tpe, seed=70
    )
    g = torch.Generator(device="cuda").manual_seed(70)
    # Exact FP8 E4M3 values: {-1, -0.5, 0, 0.5, 1}
    vals = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device="cuda", dtype=torch.bfloat16)
    x = vals[torch.randint(0, 5, x.shape, generator=g, device="cuda")] * 0.25
    w1 = vals[torch.randint(0, 5, w1.shape, generator=g, device="cuda")] * 0.125
    w2 = vals[torch.randint(0, 5, w2.shape, generator=g, device="cuda")] * 0.125
    dy = vals[torch.randint(0, 5, dy.shape, generator=g, device="cuda")] * 0.25
    ok &= vb.run_case(
        lib, "extra-situ-varied",
        (x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, valid_r),
        std_limits,
    )
    check_cuda_err("extra-situ-varied")

    print(f"\nOVERALL CHECK STATUS: {'ALL PASSED' if ok else 'FAILED'}")

    if do_bench:
        vb.bench_cases(lib, iters=10, warmup=3)

    if do_profile:
        print("\n=== Per-Kernel Profile on H100 (train-B-uniform) ===")
        r, e, h, f = 49152, 48, 3072, 2560
        tpe = vb.make_uniform_tpe(r, e, 102)
        x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, _ = vb.make_inputs(r, e, h, f, tpe, seed=200)
        y = torch.empty((r, h), dtype=torch.bfloat16, device="cuda")
        dx = torch.empty((r, h), dtype=torch.bfloat16, device="cuda")
        dprobs = torch.empty((r, 1), dtype=torch.float32, device="cuda")
        dw1 = torch.empty((e, 2 * f, h), dtype=torch.float32, device="cuda")
        dw2 = torch.empty((e, h, f), dtype=torch.float32, device="cuda")

        for _ in range(2):
            vb.call_solution(lib, x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2)
        torch.cuda.synchronize()

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            vb.call_solution(lib, x, indice, probs, tpe_t, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2)
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


@app.function(gpu="H100", image=image, timeout=300)
def sanitize_on_h100(cu_src: str, vb_src: str):
    import subprocess
    import torch

    open("/tmp/solution.cu", "w").write(cu_src)
    open("/tmp/verify_and_bench.py", "w").write(vb_src)
    nvcc = "/usr/local/cuda/bin/nvcc"
    so_path = "/tmp/libprob_e_sm90a.so"
    cmd = [nvcc, "-O3", "-arch=sm_90a", "-lineinfo", "--shared", "-Xcompiler", "-fPIC", "/tmp/solution.cu", "-o", so_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("COMPILE FAILED:\n", res.stderr)
        return

    driver_py = r'''
import sys, ctypes, torch
sys.path.insert(0, "/tmp")
import verify_and_bench as vb

lib = vb.load_lib("/tmp/libprob_e_sm90a.so")
std_limits = {k: (0.12, 1.3) for k in ("y", "dx", "dprobs", "dw1", "dw2")}
ok = True

# 1. NaN-poisoned padding rows + NaN-poisoned outputs + non-128 aligned M
inp = vb.make_inputs(300, 4, 256, 256, [0, 17, 131, 45], seed=91)
x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev, valid_r = inp
x[valid_r:] = float("nan")
dy[valid_r:] = float("nan")
probs[valid_r:] = float("nan")
y = torch.full((300, 256), float("nan"), dtype=torch.bfloat16, device="cuda")
dx = torch.full((300, 256), float("nan"), dtype=torch.bfloat16, device="cuda")
dprobs = torch.full((300, 1), float("nan"), dtype=torch.float32, device="cuda")
dw1 = torch.full((4, 512, 256), float("nan"), dtype=torch.float32, device="cuda")
dw2 = torch.full((4, 256, 256), float("nan"), dtype=torch.float32, device="cuda")
vb.call_solution(lib, x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev, y, dx, dprobs, dw1, dw2)
torch.cuda.synchronize()
refs = vb.reference_fp32(x, indice, probs, tpe, w1, w2, dy, dw1_prev, dw2_prev)
ok &= vb.check_metrics("nan-poison-pad", (y, dx, dprobs, dw1, dw2), refs, std_limits, valid_r)

# 2. Small r < 128, e=1, h=128, f=128
inp2 = vb.make_inputs(13, 1, 128, 128, [9], seed=92)
ok &= vb.run_case(lib, "small-r13-e1", inp2, std_limits)

# 3. Medium case with multiple K-tiles and multiple M-tiles per expert
inp3 = vb.make_inputs(1024, 8, 512, 512, [200, 0, 130, 50, 256, 128, 1, 199], seed=93)
ok &= vb.run_case(lib, "med-1024-e8", inp3, std_limits)

# 4. Non-default CUDA stream check (simulate PyTorch custom stream!)
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    inp4 = vb.make_inputs(512, 4, 256, 256, [120, 130, 100, 162], seed=94)
    ok &= vb.run_case(lib, "custom-stream", inp4, std_limits)
torch.cuda.synchronize()

print("DRIVER_OK:", ok)
'''
    open("/tmp/driver.py", "w").write(driver_py)

    for tool in ["memcheck", "synccheck", "initcheck"]:
        print(f"\n=== compute-sanitizer --tool {tool} ===")
        r = subprocess.run(
            ["/usr/local/cuda/bin/compute-sanitizer", "--tool", tool, "--error-exitcode", "1", "python", "/tmp/driver.py"],
            capture_output=True, text=True
        )
        print("returncode:", r.returncode)
        print(r.stdout[-4000:])
        if r.stderr.strip():
            print("STDERR:", r.stderr[-2000:])

    # Also test train-B-uniform & train-B-hot correctness directly (without sanitizer overhead)
    print("\n=== train-B-uniform & train-B-hot FP32 Correctness Check ===")
    import sys
    sys.path.insert(0, "/tmp")
    import verify_and_bench as vb
    lib = vb.load_lib(so_path)
    std_limits = {k: (0.12, 1.3) for k in ("y", "dx", "dprobs", "dw1", "dw2")}
    for name, tpe in [
        ("train-A-uniform", vb.make_uniform_tpe(49152, 32, 100)),
        ("train-A-hot", vb.make_hot_tpe(49152, 32, 101)),
        ("train-B-uniform", vb.make_uniform_tpe(49152, 48, 102)),
        ("train-B-hot", vb.make_hot_tpe(49152, 48, 103)),
    ]:
        h, f, e = (1536, 1536, 32) if "A" in name else (3072, 2560, 48)
        inp = vb.make_inputs(49152, e, h, f, tpe, seed=300)
        vb.run_case(lib, name, inp, std_limits)


@app.local_entrypoint()
def main(cu: str = "iquest/preliminary-round/problem-e-fp8-moe/solution.cu", no_bench: bool = False, no_profile: bool = False, sanitize: bool = False):
    cu_src = open(cu).read()
    vb_src = open("iquest/preliminary-round/problem-e-fp8-moe/verify_and_bench.py").read()
    if sanitize:
        sanitize_on_h100.remote(cu_src, vb_src)
    else:
        run_on_h100.remote(cu_src, vb_src, not no_bench, not no_profile)
