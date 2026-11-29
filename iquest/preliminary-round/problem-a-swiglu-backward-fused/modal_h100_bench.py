#!/usr/bin/env python3
"""
Ephemeral Modal H100 (sm_90a) compilation, FP64 verification & benchmark runner
for IQuest preliminary-round Problem A (Grouped GEMM + SwiGLU Backward Fused).

Usage:
    uvx modal run iquest/preliminary-round/problem-a-swiglu-backward-fused/modal_h100_bench.py \
        --cu iquest/preliminary-round/problem-a-swiglu-backward-fused/solution.cu
"""
import modal

image = modal.Image.from_registry(
    "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11"
)

app = modal.App("iquest-prob-a-h100")


@app.function(gpu="H100", image=image, timeout=300)
def run_bench_h100(cu_src: str, bench_src: str, extra_flags: str = "", skip_cublas: bool = False):
    import subprocess

    open("/tmp/solution.cu", "w").write(cu_src)
    open("/tmp/benchmark.cu", "w").write(bench_src)

    nvcc = "/usr/local/cuda/bin/nvcc"
    cmd = [
        nvcc, "-O3", "-std=c++17",
        "-gencode", "arch=compute_90a,code=sm_90a",
        "--ptxas-options=-v",
        "/tmp/benchmark.cu", "/tmp/solution.cu",
        "-lcublas", "-o", "/tmp/bench_h100",
    ]
    if extra_flags.strip():
        cmd.extend(extra_flags.strip().split())

    print("[Compile sm_90a]", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("COMPILE FAILED!")
        print(res.stdout)
        print(res.stderr)
        return

    print("--- ptxas -v (solution.cu) ---")
    for line in res.stderr.splitlines():
        if any(k in line for k in ("Compiling entry", "stack frame", "Used ", "warning", "error", "C75")):
            if "verify_bf16" not in line and "bf16_to_f64" not in line and "swiglu_bwd_f" not in line and "f64_direct" not in line:
                print(line)

    run_cmd = ["/tmp/bench_h100"]
    if skip_cublas:
        run_cmd.append("--no-cublas")
    print("\n--- Running on Real H100 (sm_90a) ---")
    r2 = subprocess.run(run_cmd, capture_output=True, text=True)
    print(r2.stdout)
    if r2.stderr:
        print("STDERR:", r2.stderr)
    print(f"Exit code: {r2.returncode}")


@app.function(gpu="H100", image=image, timeout=300)
def run_sweep_h100(cu_src: str, bench_src: str, cfgs: list[str]):
    import subprocess

    open("/tmp/solution.cu", "w").write(cu_src)
    open("/tmp/benchmark.cu", "w").write(bench_src)

    nvcc = "/usr/local/cuda/bin/nvcc"
    for idx, flags in enumerate(cfgs):
        print(f"\n==================== SWEEP [{idx}] {flags} ====================")
        exe = f"/tmp/bench_h100_{idx}"
        cmd = [
            nvcc, "-O3", "-std=c++17",
            "-gencode", "arch=compute_90a,code=sm_90a",
            "--ptxas-options=-v",
            "/tmp/benchmark.cu", "/tmp/solution.cu",
            "-lcublas", "-o", exe,
        ] + flags.split()
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("COMPILE FAILED:", res.stderr[-1500:])
            continue
        for line in res.stderr.splitlines():
            if any(k in line for k in ("Compiling entry", "stack frame", "Used ", "C75")):
                if any(k in line for k in ("grouped_gemm", "stack frame", "Used ", "C75")):
                    print(line)
        run_cmd = [exe] if idx == 0 else [exe, "--no-cublas"]
        try:
            r2 = subprocess.run(run_cmd, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired as e:
            print(f"RUN TIMED OUT (>60s) for {flags}!", flush=True)
            if e.stdout:
                print(e.stdout.decode(errors="replace")[-1000:], flush=True)
            continue
        for line in r2.stdout.splitlines():
            if any(k in line for k in ("GPU:", "All edge", "FAIL", "Case ", "-----", "A_", "B_", "TOTAL")):
                print(line, flush=True)
        if r2.returncode != 0:
            print("RUN FAILED:", r2.stdout[-1000:], r2.stderr, flush=True)


@app.local_entrypoint()
def main(
    cu: str = "iquest/preliminary-round/problem-a-swiglu-backward-fused/solution.cu",
    bench: str = "iquest/preliminary-round/problem-a-swiglu-backward-fused/benchmark.cu",
    flags: str = "",
    sweep: str = "",
    no_cublas: bool = False,
):
    cu_src = open(cu).read()
    bench_src = open(bench).read()
    if sweep:
        cfgs = [c.strip() for c in sweep.split(";") if c.strip()]
        run_sweep_h100.remote(cu_src, bench_src, cfgs)
    else:
        run_bench_h100.remote(cu_src, bench_src, flags, no_cublas)
