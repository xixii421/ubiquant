import ctypes
import math
import sys
import torch


@torch.inference_mode()
def ref_solution(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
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


def main():
    so_path = sys.argv[1] if len(sys.argv) > 1 else "/content/libsolution.so"
    lib = ctypes.CDLL(so_path)
    lib.solution.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
    ]
    lib.solution.restype = None

    torch.manual_seed(1234)
    cases = [
        ("hand_sample", 1, 1, 64, [2], [2], "hand"),
        ("empty_kv_d64", 48, 8, 64, [7, 0, 65], [0, 0, 0], "norm"),
        ("empty_kv_d128", 48, 8, 128, [129, 0, 1], [0, 0, 0], "norm"),
        ("empty_kv_d256", 48, 8, 256, [64, 3], [0, 0], "norm"),
        ("lq_gt_lk", 16, 4, 128, [100, 70, 0, 13], [30, 0, 10, 50], "norm"),
        ("zero_sink", 48, 8, 128, [63, 129], [63, 129], "zero_sink"),
        ("strong_sink", 48, 8, 128, [65, 130], [65, 130], "strong_sink"),
        ("zero_q", 48, 8, 256, [33, 65], [33, 65], "zero_q"),
        ("mha_d64", 8, 8, 64, [1, 63, 65, 191, 193], [1, 63, 65, 191, 193], "norm"),
        ("mqa_d128", 48, 1, 128, [3, 64, 129], [3, 64, 129], "norm"),
        ("gqa_d256", 48, 8, 256, [63, 193, 257], [63, 193, 257], "norm"),
        ("b64_varlen_d64", 48, 8, 64, [63, 65, 191, 193] * 16, [63, 65, 191, 193] * 16, "norm"),
        ("b1_s1025_d128", 48, 8, 128, [1025], [1025], "norm"),
        ("b1_s1025_d256", 48, 8, 256, [1025], [1025], "norm"),
    ]

    all_ok = True
    for name, hq, hkv, d, lq_list, lk_list, mode in cases:
        batch = len(lq_list)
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

        out_ref = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device="cuda")
        lse_ref = torch.empty((hq, total_q), dtype=torch.float32, device="cuda")
        ref_solution(q, k, v, sink_key, cu_q, cu_k, out_ref, lse_ref,
                     batch, total_q, total_k, hq, hkv, d, max_sq, max_sk)

        out = torch.full((total_q, hq, d), float("nan"), dtype=torch.bfloat16, device="cuda")
        lse = torch.full((hq, total_q), float("nan"), dtype=torch.float32, device="cuda")
        lib.solution(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), sink_key.data_ptr(),
            cu_q.data_ptr(), cu_k.data_ptr(), out.data_ptr(), lse.data_ptr(),
            batch, total_q, total_k, hq, hkv, d, max_sq, max_sk
        )
        torch.cuda.synchronize()

        out_f, out_ref_f = out.float(), out_ref.float()
        out_err = (out_f - out_ref_f).abs()
        out_tol = 5e-3 + 2e-2 * out_ref_f.abs()
        out_ok = torch.isfinite(out_f).all().item() and (out_err <= out_tol).all().item()

        lse_err = (lse - lse_ref).abs()
        lse_tol = 1e-3 + 1e-3 * lse_ref.abs()
        lse_ok = torch.isfinite(lse).all().item() and (lse_err <= lse_tol).all().item()

        ok = out_ok and lse_ok
        if not ok:
            all_ok = False
        print(f"{name:20s} | {'PASS' if ok else 'FAIL'} | "
              f"out_r={(out_err / out_tol).max().item() if total_q else 0:.3f} | "
              f"lse_r={(lse_err / lse_tol).max().item() if total_q else 0:.3f}")

    print("\nPYTORCH CROSS-CHECK:", "ALL PASSED" if all_ok else "FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
