import ctypes
import math
import os
import sys
import time
import torch

# Load shared library compiled from solution.cu
SO_PATH = sys.argv[1] if len(sys.argv) > 1 else "./libsolution.so"
lib = ctypes.CDLL(SO_PATH)
lib.solution.argtypes = [
    ctypes.c_void_p,  # q
    ctypes.c_void_p,  # k
    ctypes.c_void_p,  # v
    ctypes.c_void_p,  # cu_q
    ctypes.c_void_p,  # cu_k
    ctypes.c_void_p,  # q_pos
    ctypes.c_void_p,  # is_decode
    ctypes.c_void_p,  # o
    ctypes.c_void_p,  # lse
    ctypes.c_int,     # batch
    ctypes.c_int,     # total_q
    ctypes.c_int,     # total_k
    ctypes.c_int,     # hq
    ctypes.c_int,     # hkv
    ctypes.c_int,     # d
]
lib.solution.restype = None


def call_solution(q, k, v, cu_q, cu_k, q_pos, is_decode):
    assert q.is_cuda and q.is_contiguous() and q.dtype == torch.bfloat16
    assert k.is_cuda and k.is_contiguous() and k.dtype == torch.bfloat16
    assert v.is_cuda and v.is_contiguous() and v.dtype == torch.bfloat16
    assert cu_q.is_cuda and cu_q.is_contiguous() and cu_q.dtype == torch.int32
    assert cu_k.is_cuda and cu_k.is_contiguous() and cu_k.dtype == torch.int32
    assert q_pos.is_cuda and q_pos.is_contiguous() and q_pos.dtype == torch.int32
    assert is_decode.is_cuda and is_decode.is_contiguous() and is_decode.dtype == torch.int32

    total_q, hq, d = q.shape
    total_k, hkv, _ = k.shape
    batch = cu_q.numel() - 1

    # Fill outputs with NaN/garbage to ensure kernel writes every element
    o = torch.full((total_q, hq, d), float("nan"), dtype=torch.bfloat16, device=q.device)
    lse = torch.full((total_q, hq), float("nan"), dtype=torch.float32, device=q.device)

    lib.solution(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        cu_q.data_ptr(),
        cu_k.data_ptr(),
        q_pos.data_ptr(),
        is_decode.data_ptr(),
        o.data_ptr(),
        lse.data_ptr(),
        batch,
        total_q,
        total_k,
        hq,
        hkv,
        d,
    )
    torch.cuda.synchronize()
    return o, lse


@torch.inference_mode()
def fp64_reference(q, k, v, cu_q, cu_k, q_pos):
    q_offsets = cu_q.cpu().tolist()
    k_offsets = cu_k.cpu().tolist()
    positions = q_pos.cpu().tolist()
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    scale = 1.0 / math.sqrt(d)

    out = torch.zeros((total_q, hq, d), dtype=torch.float64, device=q.device)
    lse = torch.full((total_q, hq), -math.inf, dtype=torch.float64, device=q.device)

    for b in range(len(q_offsets) - 1):
        qs, qe = q_offsets[b], q_offsets[b + 1]
        ks, ke = k_offsets[b], k_offsets[b + 1]
        lk = ke - ks
        if qe <= qs:
            continue
        # Process in chunks of 256 query rows to keep FP64 memory bounded
        for r0 in range(qs, qe, 256):
            r1 = min(qe, r0 + 256)
            pos_chunk = torch.tensor(positions[r0:r1], device=q.device, dtype=torch.int64)
            vis_chunk = torch.clamp(pos_chunk + 1, min=0, max=lk)
            max_vis = int(vis_chunk.max().item())
            if max_vis == 0:
                continue
            k_idx = torch.arange(max_vis, device=q.device, dtype=torch.int64)[None, :]
            mask = k_idx < vis_chunk[:, None]  # [R, max_vis]
            non_empty = vis_chunk > 0

            for g_idx in range(hkv):
                h0, h1 = g_idx * group, (g_idx + 1) * group
                qq = q[r0:r1, h0:h1, :].to(torch.float64)  # [R, G, D]
                kk = k[ks:ks + max_vis, g_idx, :].to(torch.float64)  # [max_vis, D]
                vv = v[ks:ks + max_vis, g_idx, :].to(torch.float64)  # [max_vis, D]
                # scores: [R, G, max_vis]
                scores = torch.einsum("rgd,kd->rgk", qq, kk) * scale
                scores = scores.masked_fill(~mask[:, None, :], -math.inf)
                # Compute only for non-empty rows to avoid NaN in softmax
                if non_empty.any():
                    s_ne = scores[non_empty]
                    lse_ne = torch.logsumexp(s_ne, dim=-1)
                    probs = torch.softmax(s_ne, dim=-1)
                    o_ne = torch.einsum("rgk,kd->rgd", probs, vv)
                    out[r0:r1, h0:h1, :][non_empty] = o_ne
                    lse[r0:r1, h0:h1][non_empty] = lse_ne

    return out.to(torch.bfloat16).contiguous(), lse.to(torch.float32).contiguous()


def check_accuracy(name, o, lse, o_ref, lse_ref):
    assert o.shape == o_ref.shape and o.dtype == torch.bfloat16 and o.is_contiguous()
    assert lse.shape == lse_ref.shape and lse.dtype == torch.float32 and lse.is_contiguous()
    assert torch.isfinite(o).all(), f"[{name}] Non-finite values in O!"

    empty_ref = torch.isneginf(lse_ref)
    empty_got = torch.isneginf(lse)
    assert torch.equal(empty_ref, empty_got), f"[{name}] Empty row -inf mask mismatch in LSE!"
    if empty_ref.any():
        o_empty = o[empty_ref]
        assert (o_empty == 0).all(), f"[{name}] Empty row O not zero!"

    o_f = o.float()
    o_rf = o_ref.float()
    o_diff = (o_f - o_rf).abs()
    o_tol = 5e-3 + 2e-2 * o_rf.abs()
    o_bad = o_diff > o_tol
    if o_bad.any():
        idx = o_bad.nonzero()[0].tolist()
        max_rel = (o_diff / o_tol).max().item()
        raise AssertionError(
            f"[{name}] O accuracy failed! max(diff/tol)={max_rel:.4f}, first bad @{idx}: "
            f"got={o_f[tuple(idx)].item()}, ref={o_rf[tuple(idx)].item()}"
        )

    fin = ~empty_ref
    if fin.any():
        assert torch.isfinite(lse[fin]).all(), f"[{name}] Non-finite LSE on non-empty rows!"
        l_diff = (lse[fin] - lse_ref[fin]).abs()
        l_tol = 1e-3 + 1e-3 * lse_ref[fin].abs()
        l_bad = l_diff > l_tol
        if l_bad.any():
            max_rel = (l_diff / l_tol).max().item()
            first = l_bad.nonzero()[0].item()
            raise AssertionError(
                f"[{name}] LSE accuracy failed! max(diff/tol)={max_rel:.4f}, "
                f"got={lse[fin][first].item()}, ref={lse_ref[fin][first].item()}"
            )


def check_bitwise_equal(name, o1, lse1, o2, lse2):
    o1_u = o1.contiguous().view(torch.uint16)
    o2_u = o2.contiguous().view(torch.uint16)
    l1_u = lse1.contiguous().view(torch.uint32)
    l2_u = lse2.contiguous().view(torch.uint32)
    if not torch.equal(o1_u, o2_u):
        diff = (o1_u != o2_u).nonzero()
        idx = diff[0].tolist()
        raise AssertionError(
            f"[{name}] O NOT BITWISE IDENTICAL! {diff.shape[0]} diffs, first @{idx}: "
            f"0x{o1_u[tuple(idx)].item():04x} ({o1[tuple(idx)].float().item()}) vs "
            f"0x{o2_u[tuple(idx)].item():04x} ({o2[tuple(idx)].float().item()})"
        )
    if not torch.equal(l1_u, l2_u):
        diff = (l1_u != l2_u).nonzero()
        idx = diff[0].tolist()
        raise AssertionError(
            f"[{name}] LSE NOT BITWISE IDENTICAL! {diff.shape[0]} diffs, first @{idx}: "
            f"0x{l1_u[tuple(idx)].item():08x} ({lse1[tuple(idx)].item()}) vs "
            f"0x{l2_u[tuple(idx)].item():08x} ({lse2[tuple(idx)].item()})"
        )


def pack_requests(reqs):
    """reqs: list of dicts with q [lq, hq, d], k [lk, hkv, d], v [lk, hkv, d], q_pos [lq], is_decode int"""
    device = reqs[0]["q"].device
    q = torch.cat([r["q"] for r in reqs], dim=0).contiguous()
    k = torch.cat([r["k"] for r in reqs], dim=0).contiguous()
    v = torch.cat([r["v"] for r in reqs], dim=0).contiguous()
    q_pos = torch.cat([r["q_pos"] for r in reqs], dim=0).contiguous()
    cu_q = [0]
    cu_k = [0]
    is_dec = []
    for r in reqs:
        cu_q.append(cu_q[-1] + r["q"].shape[0])
        cu_k.append(cu_k[-1] + r["k"].shape[0])
        is_dec.append(r["is_decode"])
    cu_q_t = torch.tensor(cu_q, dtype=torch.int32, device=device)
    cu_k_t = torch.tensor(cu_k, dtype=torch.int32, device=device)
    is_dec_t = torch.tensor(is_dec, dtype=torch.int32, device=device)
    return q, k, v, cu_q_t, cu_k_t, q_pos, is_dec_t, cu_q


def make_req(lq, lk, hq, hkv, d, is_decode, q_pos_list=None, seed=0, scale=0.5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn((lq, hq, d), generator=g, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)
    k = (torch.randn((lk, hkv, d), generator=g, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)
    v = (torch.randn((lk, hkv, d), generator=g, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)
    if q_pos_list is None:
        if is_decode:
            q_pos = torch.tensor([lk - 1], dtype=torch.int32, device="cuda")
        else:
            q_pos = torch.arange(lk - lq, lk, dtype=torch.int32, device="cuda")
    else:
        q_pos = torch.tensor(q_pos_list, dtype=torch.int32, device="cuda")
    return {"q": q, "k": k, "v": v, "q_pos": q_pos, "is_decode": is_decode}


def slice_chunk(req, start_q, end_q):
    q_sub = req["q"][start_q:end_q].contiguous()
    q_pos_sub = req["q_pos"][start_q:end_q].contiguous()
    max_pos = int(q_pos_sub.max().item()) if q_pos_sub.numel() > 0 else -1
    kv_prefix = max(0, min(req["k"].shape[0], max_pos + 1))
    k_sub = req["k"][:kv_prefix].contiguous()
    v_sub = req["v"][:kv_prefix].contiguous()
    return {"q": q_sub, "k": k_sub, "v": v_sub, "q_pos": q_pos_sub, "is_decode": req["is_decode"]}


def run_all_correctness_tests():
    print("=== Running Correctness & Bitwise Invariance Suite ===")
    D = 128

    # 0. Hand-computed example + immutability check
    q0 = torch.zeros((2, 6, D), dtype=torch.bfloat16, device="cuda")
    k0 = torch.zeros((2, 1, D), dtype=torch.bfloat16, device="cuda")
    v0 = torch.empty((2, 1, D), dtype=torch.bfloat16, device="cuda")
    v0[0].fill_(1.0)
    v0[1].fill_(3.0)
    cu_q0 = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    cu_k0 = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    q_pos0 = torch.tensor([-1, 1], dtype=torch.int32, device="cuda")
    is_dec0 = torch.tensor([0], dtype=torch.int32, device="cuda")
    q0_bak, k0_bak, v0_bak = q0.clone(), k0.clone(), v0.clone()
    o0, lse0 = call_solution(q0, k0, v0, cu_q0, cu_k0, q_pos0, is_dec0)
    assert torch.equal(q0.view(torch.uint16), q0_bak.view(torch.uint16))
    assert torch.equal(k0.view(torch.uint16), k0_bak.view(torch.uint16))
    assert torch.equal(v0.view(torch.uint16), v0_bak.view(torch.uint16))
    o0_ref, lse0_ref = fp64_reference(q0, k0, v0, cu_q0, cu_k0, q_pos0)
    check_accuracy("hand_example", o0, lse0, o0_ref, lse0_ref)
    assert (o0[0].view(torch.uint16) == 0).all()
    assert torch.isneginf(lse0[0]).all()
    assert (o0[1].float() - 2.0).abs().max().item() < 1e-3
    assert (lse0[1] - math.log(2.0)).abs().max().item() < 1e-5
    print("  [PASS] 0. Hand-computed example & input immutability")

    # 1. Sample Run case: Lq=1, Lk=127, Hq/Hkv=6/1 decode + repeat determinism
    req_s = make_req(1, 127, 6, 1, D, 1, seed=101)
    args_s = pack_requests([req_s])[:-1]
    os1, ls1 = call_solution(*args_s)
    os2, ls2 = call_solution(*args_s)
    check_bitwise_equal("sample_repeat", os1, ls1, os2, ls2)
    os_ref, ls_ref = fp64_reference(*args_s[:6])
    check_accuracy("sample_lq1_lk127_h6_1", os1, ls1, os_ref, ls_ref)
    print("  [PASS] 1. Sample case (Lq=1, Lk=127, 6/1) & repeat determinism")

    # 2. Empty KV, negative q_pos, all-masked rows, short tail blocks, signed-zero stress (6/1)
    r_empty_kv = make_req(3, 0, 6, 1, D, 0, q_pos_list=[0, 1, 2], seed=201)
    r_neg_pos = make_req(4, 17, 6, 1, D, 0, q_pos_list=[-5, -1, 0, 16], seed=202)
    r_empty_dec = make_req(1, 0, 6, 1, D, 1, q_pos_list=[0], seed=203)
    r_neg_dec = make_req(1, 33, 6, 1, D, 1, q_pos_list=[-1], seed=204)
    # Signed-zero trap: visible V is all 0.0, future V is -3.5!
    r_zero_trap = make_req(80, 80, 6, 1, D, 0, q_pos_list=list(range(80)), seed=205)
    r_zero_trap["v"][:65].zero_()
    r_zero_trap["v"][65:].fill_(-3.5)

    # Anchor each individually
    for tag, r in [("empty_kv", r_empty_kv), ("neg_pos", r_neg_pos), ("empty_dec", r_empty_dec),
                   ("neg_dec", r_neg_dec), ("zero_trap", r_zero_trap)]:
        args = pack_requests([r])[:-1]
        o, lse = call_solution(*args)
        oref, lref = fp64_reference(*args[:6])
        check_accuracy(tag, o, lse, oref, lref)

    # Zero-trap chunked vs full bitwise check (checks +0 vs -0!)
    o_zt_full, l_zt_full = call_solution(*pack_requests([r_zero_trap])[:-1])
    zt_c1 = slice_chunk(r_zero_trap, 0, 65)
    zt_c2 = slice_chunk(r_zero_trap, 64, 65)  # single-token chunk where visible=65, no future V
    o_zt_c1, l_zt_c1 = call_solution(*pack_requests([zt_c1])[:-1])
    o_zt_c2, l_zt_c2 = call_solution(*pack_requests([zt_c2])[:-1])
    check_bitwise_equal("zero_trap_c1", o_zt_c1, l_zt_c1, o_zt_full[:65], l_zt_full[:65])
    check_bitwise_equal("zero_trap_c2_single", o_zt_c2, l_zt_c2, o_zt_full[64:65], l_zt_full[64:65])

    # Batched empty + neg + zero_trap together
    args_b = pack_requests([r_neg_dec, r_empty_kv, r_zero_trap, r_empty_dec, r_neg_pos])
    ob, lb = call_solution(*args_b[:-1])
    cu_b = args_b[-1]
    check_bitwise_equal("batched_zero_trap", ob[cu_b[2]:cu_b[3]], lb[cu_b[2]:cu_b[3]], o_zt_full, l_zt_full)
    print("  [PASS] 2. Empty KV, negative q_pos, short tails, +0/-0 trap (6/1)")

    # 3-8. Full 48/8 invariance suite matching all 8 correctness scenarios!
    hq, hkv = 48, 8
    dec_64k = make_req(1, 65536, hq, hkv, D, 1, seed=301)
    dec_8k = make_req(1, 8192, hq, hkv, D, 1, seed=302)
    dec_512 = make_req(1, 512, hq, hkv, D, 1, seed=303)
    dec_137 = make_req(1, 137, hq, hkv, D, 1, seed=304)
    pref_full = make_req(513, 513, hq, hkv, D, 0, q_pos_list=list(range(513)), seed=305)
    pref_2 = make_req(129, 257, hq, hkv, D, 0, q_pos_list=list(range(128, 257)), seed=306)

    # Anchors
    o_d64k, l_d64k = call_solution(*pack_requests([dec_64k])[:-1])
    o_d8k, l_d8k = call_solution(*pack_requests([dec_8k])[:-1])
    o_d512, l_d512 = call_solution(*pack_requests([dec_512])[:-1])
    o_d137, l_d137 = call_solution(*pack_requests([dec_137])[:-1])
    o_pf, l_pf = call_solution(*pack_requests([pref_full])[:-1])
    o_p2, l_p2 = call_solution(*pack_requests([pref_2])[:-1])

    # Check FP64 accuracy on anchors
    for tag, r, o, l in [
        ("dec_64k", dec_64k, o_d64k, l_d64k),
        ("dec_8k", dec_8k, o_d8k, l_d8k),
        ("dec_512", dec_512, o_d512, l_d512),
        ("dec_137", dec_137, o_d137, l_d137),
        ("pref_full_513", pref_full, o_pf, l_pf),
        ("pref_2", pref_2, o_p2, l_p2),
    ]:
        args = pack_requests([r])[:-1]
        oref, lref = fp64_reference(*args[:6])
        check_accuracy(tag, o, l, oref, lref)
    print("  [PASS] 3. Anchor FP64 accuracy (48/8 decode up to 64K + prefill 513)")

    # Scenario: Request reorder (prefill + decode swapped)
    a1 = pack_requests([pref_full, dec_8k])
    o1, l1 = call_solution(*a1[:-1])
    a2 = pack_requests([dec_8k, pref_full])
    o2, l2 = call_solution(*a2[:-1])
    check_bitwise_equal("reorder_pref", o1[a1[-1][0]:a1[-1][1]], l1[a1[-1][0]:a1[-1][1]], o_pf, l_pf)
    check_bitwise_equal("reorder_dec", o1[a1[-1][1]:a1[-1][2]], l1[a1[-1][1]:a1[-1][2]], o_d8k, l_d8k)
    check_bitwise_equal("reorder_swap_dec", o2[a2[-1][0]:a2[-1][1]], l2[a2[-1][0]:a2[-1][1]], o_d8k, l_d8k)
    check_bitwise_equal("reorder_swap_pref", o2[a2[-1][1]:a2[-1][2]], l2[a2[-1][1]:a2[-1][2]], o_pf, l_pf)
    print("  [PASS] 4. Request reorder invariance")

    # Scenario: Decode companion changes (same decode batched with multiple prefills)
    a_dc = pack_requests([pref_full, dec_64k, pref_2])
    o_dc, l_dc = call_solution(*a_dc[:-1])
    check_bitwise_equal("dec_companions", o_dc[a_dc[-1][1]:a_dc[-1][2]], l_dc[a_dc[-1][1]:a_dc[-1][2]], o_d64k, l_d64k)

    # Scenario: Prefill companion changes (same prefill batched with multiple decodes)
    a_pc = pack_requests([dec_137, dec_512, pref_full, dec_8k, dec_64k])
    o_pc, l_pc = call_solution(*a_pc[:-1])
    check_bitwise_equal("pref_companions", o_pc[a_pc[-1][2]:a_pc[-1][3]], l_pc[a_pc[-1][2]:a_pc[-1][3]], o_pf, l_pf)
    check_bitwise_equal("varlen_dec_137", o_pc[a_pc[-1][0]:a_pc[-1][1]], l_pc[a_pc[-1][0]:a_pc[-1][1]], o_d137, l_d137)
    check_bitwise_equal("varlen_dec_512", o_pc[a_pc[-1][1]:a_pc[-1][2]], l_pc[a_pc[-1][1]:a_pc[-1][2]], o_d512, l_d512)
    check_bitwise_equal("varlen_dec_8k", o_pc[a_pc[-1][3]:a_pc[-1][4]], l_pc[a_pc[-1][3]:a_pc[-1][4]], o_d8k, l_d8k)
    check_bitwise_equal("varlen_dec_64k", o_pc[a_pc[-1][4]:a_pc[-1][5]], l_pc[a_pc[-1][4]:a_pc[-1][5]], o_d64k, l_d64k)
    print("  [PASS] 5. Companion changes & mixed varlen KV invariance")

    # Scenarios: Chunked prefill first / middle / tail (including single-query tail) + decode + reorder
    c_first = slice_chunk(pref_full, 0, 173)
    c_mid = slice_chunk(pref_full, 173, 389)
    c_tail = slice_chunk(pref_full, 389, 512)
    c_tail1 = slice_chunk(pref_full, 512, 513)  # single-query prefill tail!

    for tag, sl, c in [
        ("chunk_first", slice(0, 173), c_first),
        ("chunk_mid", slice(173, 389), c_mid),
        ("chunk_tail", slice(389, 512), c_tail),
        ("chunk_tail_single", slice(512, 513), c_tail1),
    ]:
        # Batched with decode in both orders
        for order_tag, reqs, idx in [
            ("dec_first", [dec_512, c, dec_137], 1),
            ("chunk_first", [c, dec_64k], 0),
        ]:
            a = pack_requests(reqs)
            oc, lc = call_solution(*a[:-1])
            s0, s1 = a[-1][idx], a[-1][idx + 1]
            check_bitwise_equal(f"{tag}_{order_tag}", oc[s0:s1], lc[s0:s1], o_pf[sl], l_pf[sl])
    print("  [PASS] 6. Chunked prefill (first, middle, tail, single-token tail) bitwise invariance")

    # Large prefill 8192 vs chunked 4096 invariance check (matches perf case 5 & 7!)
    pref_8k = make_req(8192, 8192, hq, hkv, D, 0, q_pos_list=list(range(8192)), seed=401)
    o_p8k, l_p8k = call_solution(*pack_requests([pref_8k])[:-1])
    c_4k = slice_chunk(pref_8k, 4096, 8192)
    a_mix = pack_requests([dec_64k, c_4k])
    o_mix, l_mix = call_solution(*a_mix[:-1])
    check_bitwise_equal("mix_64k_dec", o_mix[0:1], l_mix[0:1], o_d64k, l_d64k)
    check_bitwise_equal("mix_4096_pref", o_mix[1:], l_mix[1:], o_p8k[4096:], l_p8k[4096:])
    print("  [PASS] 7. Large 8K prefill vs mixed(64K decode + 4K chunk) bitwise invariance")
    print("=== ALL CORRECTNESS & INVARIANCE TESTS PASSED! ===\n")


def bench_case(name, reqs, warmup=10, iters=50):
    q, k, v, cu_q, cu_k, q_pos, is_decode, _ = pack_requests(reqs)
    total_q, hq, d = q.shape
    total_k, hkv, _ = k.shape
    batch = cu_q.numel() - 1
    o = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device="cuda")
    lse = torch.empty((total_q, hq), dtype=torch.float32, device="cuda")

    # L2 flush buffer (128 MB)
    l2_flush = torch.empty(32 * 1024 * 1024, dtype=torch.int32, device="cuda")

    def run_once():
        lib.solution(
            q.data_ptr(), k.data_ptr(), v.data_ptr(),
            cu_q.data_ptr(), cu_k.data_ptr(), q_pos.data_ptr(), is_decode.data_ptr(),
            o.data_ptr(), lse.data_ptr(),
            batch, total_q, total_k, hq, hkv, d,
        )

    for _ in range(warmup):
        run_once()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        l2_flush.zero_()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        run_once()
        ev_e.record()
        torch.cuda.synchronize()
        times.append(ev_s.elapsed_time(ev_e))

    times.sort()
    med = times[len(times) // 2]
    p10 = times[len(times) // 10]
    print(f"  {name:28s}: median = {med:8.4f} ms  (p10 = {p10:8.4f} ms)")
    return med


def run_all_benchmarks():
    print(f"=== Benchmarking 8 Performance Cases on {torch.cuda.get_device_name(0)} ===")
    hq, hkv, D = 48, 8, 128

    d_512_a = make_req(1, 512, hq, hkv, D, 1, seed=1)
    d_512_b = make_req(1, 512, hq, hkv, D, 1, seed=2)
    d_4k = make_req(1, 4096, hq, hkv, D, 1, seed=3)
    d_8k = make_req(1, 8192, hq, hkv, D, 1, seed=4)
    d_16k = make_req(1, 16384, hq, hkv, D, 1, seed=5)
    d_32k = make_req(1, 32768, hq, hkv, D, 1, seed=6)
    d_64k = make_req(1, 65536, hq, hkv, D, 1, seed=7)
    p_4k_8k = make_req(4096, 8192, hq, hkv, D, 0, q_pos_list=list(range(4096, 8192)), seed=8)
    p_16_512 = make_req(16, 512, hq, hkv, D, 0, q_pos_list=list(range(496, 512)), seed=9)
    p_8k = make_req(8192, 8192, hq, hkv, D, 0, q_pos_list=list(range(8192)), seed=10)
    p_2k_8k = [make_req(2048, 8192, hq, hkv, D, 0, q_pos_list=list(range(6144, 8192)), seed=11 + i) for i in range(4)]

    cases = [
        ("decode_b2_k512", [d_512_a, d_512_b]),
        ("decode_b1_k8192", [d_8k]),
        ("decode_b1_k65536", [d_64k]),
        ("decode_b4_varlen", [d_4k, d_16k, d_32k, d_64k]),
        ("mixed_decode_prefill4096", [d_64k, p_4k_8k]),
        ("mixed_decode_dominant", [d_4k, d_16k, d_32k, d_64k, p_16_512]),
        ("prefill_b1_q8192", [p_8k]),
        ("prefill_b4_q2048", p_2k_8k),
    ]

    total = 0.0
    for name, reqs in cases:
        total += bench_case(name, reqs)
    print(f"  {'TOTAL':28s}: {total:8.4f} ms")


if __name__ == "__main__":
    run_all_correctness_tests()
    if "--no-bench" not in sys.argv:
        run_all_benchmarks()
