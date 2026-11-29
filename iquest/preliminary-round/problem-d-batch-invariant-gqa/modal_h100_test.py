#!/usr/bin/env python3
"""
Ephemeral Modal H100 (sm_90a) verification & benchmark runner for Problem D (Batch-invariant GQA).
Usage:
    uvx modal run iquest/preliminary-round/problem-d-batch-invariant-gqa/modal_h100_test.py \
        --cu iquest/preliminary-round/problem-d-batch-invariant-gqa/solution.cu
"""
import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
)

app = modal.App("iquest-prob-d-h100")


@app.function(gpu="H100", image=image, timeout=90)
def run_on_h100(cu_src: str, vb_src: str, do_bench: bool = True):
    import os
    import subprocess
    import torch

    open("/tmp/solution.cu", "w").write(cu_src)
    open("/tmp/verify_and_bench.py", "w").write(vb_src)

    print(f"GPU: {torch.cuda.get_device_name(0)}, CC: {torch.cuda.get_device_capability(0)}, PyTorch: {torch.__version__}")
    nvcc = "/usr/local/cuda/bin/nvcc"
    so_path = "/tmp/libprob_d_sm90a.so"
    cmd = [
        nvcc, "-O3", "-gencode=arch=compute_90a,code=sm_90a",
        "--shared", "-Xcompiler", "-fPIC", "-Xptxas", "-v",
        "/tmp/solution.cu", "-o", so_path,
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

    g_res = subprocess.run(
        ["bash", "-c", f"/usr/local/cuda/bin/cuobjdump -sass {so_path} | grep -c GMMA"],
        capture_output=True, text=True,
    )
    print(f"GMMA instructions in sm_90a SASS: {g_res.stdout.strip()}")

    args = ["python3", "-u", "/tmp/verify_and_bench.py", so_path]
    if not do_bench:
        args.append("--no-bench")
    r = subprocess.run(args)
    if r.returncode != 0:
        raise RuntimeError(f"verify_and_bench exited with code {r.returncode}")


@app.local_entrypoint()
def main(
    cu: str = "iquest/preliminary-round/problem-d-batch-invariant-gqa/solution.cu",
    vb: str = "iquest/preliminary-round/problem-d-batch-invariant-gqa/verify_and_bench.py",
    no_bench: bool = False,
):
    cu_src = open(cu).read()
    vb_src = open(vb).read()
    run_on_h100.remote(cu_src, vb_src, do_bench=not no_bench)
