#!/usr/bin/env python3
"""
Ephemeral Modal H100 (sm_90a) verification & profiling runner for Problem C (ISA Block-Mean Indexer).
Usage:
    uvx modal run iquest/preliminary-round/problem-c-isa-block-mean-indexer/modal_h100_test.py --cu iquest/preliminary-round/problem-c-isa-block-mean-indexer/versions/v6_h32_wgmma.cu
"""
import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
)

app = modal.App("iquest-prob-c-h100")


@app.function(gpu="H100", image=image, timeout=300)
def run_on_h100(cu_src: str, vb_src: str, do_bench: bool = True, do_profile: bool = True):
    import ctypes
    import math
    import subprocess
    import sys
    import torch

    open("/tmp/solution.cu", "w").write(cu_src)
    open("/tmp/verify_and_bench.py", "w").write(vb_src)

    print(f"GPU: {torch.cuda.get_device_name(0)}, CC: {torch.cuda.get_device_capability(0)}, PyTorch: {torch.__version__}")
    nvcc = "/usr/local/cuda/bin/nvcc"
    so_path = "/tmp/libprob_c_sm90a.so"
    cmd = [
        nvcc, "-O3", "-gencode", "arch=compute_90a,code=sm_90a",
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

    sys.path.insert(0, "/tmp")
    import verify_and_bench as vb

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

    print("\n=== Correctness Verification on Real Hopper sm_90a ===")
    vb.verify_case("sample_1_3_5", lib, *make_inputs(1, 3, 5, seed=1))
    vb.verify_case("unaligned_tc_2501_tq_67", lib, *make_inputs(2, 67, 2501, seed=2))
    vb.verify_case("unaligned_tc_3_tq_2300", lib, *make_inputs(1, 2300, 3, seed=3))
    vb.verify_case("boundary_544_blocks", lib, *make_inputs(2, 16, 2170, seed=4))

    hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=5)
    wq.zero_()
    vb.verify_case("all_zero_tied", lib, hn, ck, wq, wk, qn, kn)

    hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=6)
    ck.fill_(1.5); wk.zero_(); kn[:64] = 0.0; qn[:64] = 0.0; qn[64:] = 1.0; kn[64:] = 1.0
    vb.verify_case("nonzero_tied_nonrotary", lib, hn, ck, wq, wk, qn, kn)

    hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=7)
    ck.fill_(1.5); wk.zero_(); qn[:64] = 0.0; qn[64:] = 1.0; kn[:] = 1.0
    vb.verify_case("nonzero_tied_adv_rope", lib, hn, ck, wq, wk, qn, kn)

    # Extra adversarial tied: k rotary zero, q rotary non-zero
    hn, ck, wq, wk, qn, kn = make_inputs(1, 8, 3000, seed=77)
    ck.fill_(1.5); wk.zero_(); kn[:64] = 0.0; kn[64:] = 1.0; qn[:] = 1.0
    vb.verify_case("nonzero_tied_k_rot_zero", lib, hn, ck, wq, wk, qn, kn)

    hn, ck, wq, wk, qn, kn = make_inputs(2, 32, 4096, seed=8, signed_w=True)
    qn *= -3.0; kn *= -2.0
    vb.verify_case("signed_norm_weights", lib, hn, ck, wq, wk, qn, kn)

    # Non-trivial prefill with M_q >= 512 and signed norm weights
    vb.verify_case("official_prefill_8k", lib, *make_inputs(1, 8192, 0, seed=101))
    vb.verify_case("official_prefill_chunk", lib, *make_inputs(1, 8192, 24576, seed=102))
    vb.verify_case("official_decode_b8_16k", lib, *make_inputs(8, 8, 16384, seed=103))
    vb.verify_case("official_decode_b32_128k", lib, *make_inputs(32, 8, 131072, seed=104))

    # Extra stress: prefill_chunk with all-positive norm weights (larger scores!)
    vb.verify_case("prefill_chunk_pos_w", lib, *make_inputs(1, 8192, 24576, seed=202, signed_w=False))

    print("\nALL CORRECTNESS TESTS PASSED ON REAL HOPPER SM_90A!")

    if do_bench:
        print(f"\n=== Performance Benchmark on {torch.cuda.get_device_name(0)} ===")
        t1 = vb.benchmark_case("prefill_8k", lib, 1, 8192, 0, warmup=10, iters=50)
        t2 = vb.benchmark_case("prefill_chunk_8k_32k", lib, 1, 8192, 24576, warmup=10, iters=50)
        t3 = vb.benchmark_case("decode_b8_16k", lib, 8, 8, 16384, warmup=10, iters=50)
        t4 = vb.benchmark_case("decode_b32_128k", lib, 32, 8, 131072, warmup=10, iters=50)
        print(f"  TOTAL (4 cases on H100): {t1 + t2 + t3 + t4:.4f} ms")

    if do_profile:
        for name, B, Tq, Tc in [
            ("prefill_8k", 1, 8192, 0),
            ("prefill_chunk_8k_32k", 1, 8192, 24576),
            ("decode_b8_16k", 8, 8, 16384),
            ("decode_b32_128k", 32, 8, 131072),
        ]:
            hn, ck, wq, wk, qn, kn = make_inputs(B, Tq, Tc, seed=42)
            out = torch.empty((B, Tq, K), dtype=torch.int32, device=device)
            args = (
                ctypes.c_void_p(hn.data_ptr()), ctypes.c_void_p(ck.data_ptr()),
                ctypes.c_void_p(wq.data_ptr()), ctypes.c_void_p(wk.data_ptr()),
                ctypes.c_void_p(qn.data_ptr()), ctypes.c_void_p(kn.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(B), ctypes.c_int(Tq), ctypes.c_int(Tc),
                ctypes.c_int(E), ctypes.c_int(H), ctypes.c_int(D),
                ctypes.c_int(Bk), ctypes.c_int(K),
            )
            for _ in range(5):
                lib.solution(*args)
            torch.cuda.synchronize()
            print(f"\n=== Per-Kernel Profile on H100: {name} ===")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                lib.solution(*args)
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))


@app.local_entrypoint()
def main(cu: str = "iquest/preliminary-round/problem-c-isa-block-mean-indexer/solution.cu", no_bench: bool = False, no_profile: bool = False):
    cu_src = open(cu).read()
    vb_src = open("iquest/preliminary-round/problem-c-isa-block-mean-indexer/verify_and_bench.py").read()
    run_on_h100.remote(cu_src, vb_src, not no_bench, not no_profile)
