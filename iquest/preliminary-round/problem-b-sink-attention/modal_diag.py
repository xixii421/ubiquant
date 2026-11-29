#!/usr/bin/env python3
"""Quick Modal H100 diagnostic: SDPA baseline, v14 per-kernel timing, FP8/INT8 accuracy sweep."""
import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
)
app = modal.App("iquest-prob-b-diag")


@app.function(gpu="H100", image=image, timeout=300)
def diagnose():
    import math
    import statistics
    import torch
    import torch.nn.functional as F

    print(f"GPU: {torch.cuda.get_device_name(0)}, PyTorch: {torch.__version__}")

    # 1. Benchmark PyTorch SDPA (cuDNN / FlashAttention) on H100 for the 4 long shapes
    print("\n=== 1. PyTorch SDPA (BF16 causal, no sink) on H100 ===")
    for name, L, D in [("s4096_d128", 4096, 128), ("s8192_d128", 8192, 128),
                       ("s4097_d256", 4097, 256), ("s8191_d256", 8191, 256)]:
        q = torch.randn((1, 48, L, D), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, 8, L, D), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, 8, L, D), dtype=torch.bfloat16, device="cuda")
        for _ in range(10):
            F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize()
        s = [torch.cuda.Event(enable_timing=True) for _ in range(50)]
        e = [torch.cuda.Event(enable_timing=True) for _ in range(50)]
        for i in range(50):
            s[i].record()
            F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            e[i].record()
        torch.cuda.synchronize()
        ms = statistics.median(a.elapsed_time(b) for a, b in zip(s, e))
        flops = 2.0 * 48 * D * L * (L + 1)
        print(f"  {name:14s}: {ms:8.4f} ms | {flops / (ms * 1e-3) / 1e12:6.1f} TFLOPS")

    # 2. Exact FP8 E4M3 / Hadamard / Block-scaled / INT8 accuracy check vs FP32 reference on s8192_d128 & s4097_d256
    print("\n=== 2. Quantization Accuracy Sweep vs Exact FP32 Ref ===")
    torch.manual_seed(1234)

    def hadamard_matrix(n, device):
        H = torch.tensor([[1.0]], device=device)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        return H / math.sqrt(n)

    def quant_fp8_e4m3_per_row(x):
        # x: [..., D] float32 -> quantize per last-dim row
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / 448.0
        q = (x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return q * sc

    def quant_fp8_e4m3_block(x, blk=32):
        # x: [N, D]
        orig_shape = x.shape
        xr = x.reshape(-1, orig_shape[-1] // blk, blk)
        amax = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / 448.0
        q = (xr / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc
        return q.reshape(orig_shape)

    def quant_int8_per_row(x):
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / 127.0
        q = torch.round(x / sc).clamp(-127, 127)
        return q * sc

    def quant_int8_per_tile_ch(x, tile=128):
        # x: [L, D] -> per [tile, 1] per-channel scale
        L, D = x.shape
        pad = (tile - L % tile) % tile
        xp = F.pad(x, (0, 0, 0, pad)).reshape(-1, tile, D)
        amax = xp.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        sc = amax / 127.0
        q = torch.round(xp / sc).clamp(-127, 127) * sc
        return q.reshape(-1, D)[:L]

    for L, D, mode in [(4096, 128, "norm"), (8192, 128, "norm"), (4097, 256, "norm"), (4096, 128, "scale2")]:
        # Test 8 heads (48/6 = 1 full KV group * 8 -> test 12 heads to be fast and accurate)
        H_test = 12
        q_bf = torch.randn((H_test, L, D), dtype=torch.bfloat16, device="cuda")
        k_bf = torch.randn((2, L, D), dtype=torch.bfloat16, device="cuda")
        v_bf = torch.randn((2, L, D), dtype=torch.bfloat16, device="cuda")
        sk_bf = torch.randn((2, 8, D), dtype=torch.bfloat16, device="cuda")
        if mode == "scale2":
            q_bf = (q_bf.float() * 2.0).bfloat16()
            k_bf = (k_bf.float() * 2.0).bfloat16()

        scale = 1.0 / math.sqrt(D)
        rows = torch.arange(L, device="cuda")[:, None]
        cols = torch.arange(L, device="cuda")[None, :]
        inv = cols > rows
        H_mat = hadamard_matrix(D, "cuda")

        # Reference FP32
        ref_outs, ref_lses = [], []
        for h in range(H_test):
            g = h // 6
            qq = q_bf[h].float()
            kk = k_bf[g].float()
            vv = v_bf[g].float()
            s = (qq @ kk.T * scale).masked_fill(inv, -math.inf)
            sk = qq @ sk_bf[g].float().T * scale
            z = torch.cat([s, sk], dim=1)
            w = z.softmax(dim=1)
            ref_outs.append((w[:, :L] @ vv).bfloat16().float())
            ref_lses.append(z.logsumexp(dim=1))

        def eval_scheme(scheme_name, fn):
            max_or, max_lr, ofails, lfails = 0.0, 0.0, 0, 0
            for h in range(H_test):
                g = h // 6
                out_h, lse_h = fn(q_bf[h].float(), k_bf[g].float(), v_bf[g].float(), sk_bf[g].float())
                out_h = out_h.bfloat16().float()
                o_err = (out_h - ref_outs[h]).abs()
                o_tol = 5e-3 + 2e-2 * ref_outs[h].abs()
                l_err = (lse_h - ref_lses[h]).abs()
                l_tol = 1e-3 + 1e-3 * ref_lses[h].abs()
                max_or = max(max_or, (o_err / o_tol).max().item())
                max_lr = max(max_lr, (l_err / l_tol).max().item())
                ofails += int((o_err > o_tol).sum().item())
                lfails += int((l_err > l_tol).sum().item())
            print(f"  [{L}x{D} {mode:6s}] {scheme_name:34s} | out_r={max_or:6.3f} (fail={ofails:6d}) | lse_r={max_lr:6.3f} (fail={lfails:6d})")

        def run_fp8_row(qq, kk, vv, skv):
            s = (quant_fp8_e4m3_per_row(qq) @ quant_fp8_e4m3_per_row(kk).T * scale).masked_fill(inv, -math.inf)
            sk = qq @ skv.T * scale
            z = torch.cat([s, sk], dim=1)
            w = z.softmax(dim=1)
            # P in FP8 (tile-local scaled!) x V in FP8 per-channel
            p_fp8 = quant_fp8_e4m3_per_row(w[:, :L])
            v_fp8 = quant_fp8_e4m3_per_row(vv.T).T
            return p_fp8 @ v_fp8, z.logsumexp(dim=1)

        def run_fp8_hadamard(qq, kk, vv, skv):
            qh = quant_fp8_e4m3_per_row(qq @ H_mat)
            kh = quant_fp8_e4m3_per_row(kk @ H_mat)
            s = (qh @ kh.T * scale).masked_fill(inv, -math.inf)
            sk = qq @ skv.T * scale
            z = torch.cat([s, sk], dim=1)
            w = z.softmax(dim=1)
            p_fp8 = quant_fp8_e4m3_per_row(w[:, :L])
            v_fp8 = quant_fp8_e4m3_per_row(vv.T).T
            return p_fp8 @ v_fp8, z.logsumexp(dim=1)

        def run_fp8_blk32(qq, kk, vv, skv):
            s = (quant_fp8_e4m3_block(qq, 32) @ quant_fp8_e4m3_block(kk, 32).T * scale).masked_fill(inv, -math.inf)
            sk = qq @ skv.T * scale
            z = torch.cat([s, sk], dim=1)
            w = z.softmax(dim=1)
            p_fp8 = quant_fp8_e4m3_per_row(w[:, :L])
            v_fp8 = quant_fp8_e4m3_per_row(vv.T).T
            return p_fp8 @ v_fp8, z.logsumexp(dim=1)

        def run_bf16_qk_fp8_pv(qq, kk, vv, skv):
            s = (qq @ kk.T * scale).masked_fill(inv, -math.inf)
            sk = qq @ skv.T * scale
            z = torch.cat([s, sk], dim=1)
            w = z.softmax(dim=1)
            p_fp8 = quant_fp8_e4m3_per_row(w[:, :L])
            v_fp8 = quant_fp8_e4m3_per_row(vv.T).T
            return p_fp8 @ v_fp8, z.logsumexp(dim=1)

        def run_int8_qk_tile_pv(qq, kk, vv, skv):
            s = (quant_int8_per_row(qq) @ quant_int8_per_row(kk).T * scale).masked_fill(inv, -math.inf)
            sk = qq @ skv.T * scale
            z = torch.cat([s, sk], dim=1)
            w = z.softmax(dim=1)
            v_q = quant_int8_per_tile_ch(vv, 128)
            p_q = quant_fp8_e4m3_per_row(w[:, :L])
            return p_q @ v_q, z.logsumexp(dim=1)

        eval_scheme("FP8 E4M3 per-row QK + PV", run_fp8_row)
        eval_scheme("FP8 E4M3 Hadamard QK + PV", run_fp8_hadamard)
        eval_scheme("FP8 E4M3 blk32 QK + PV", run_fp8_blk32)
        eval_scheme("BF16 QK + FP8 E4M3 PV", run_bf16_qk_fp8_pv)
        eval_scheme("INT8 per-row QK + FP8/tile-i8 PV", run_int8_qk_tile_pv)


@app.local_entrypoint()
def main():
    diagnose.remote()
