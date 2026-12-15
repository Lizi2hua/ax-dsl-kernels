#!/usr/bin/env python3
"""PYRUN + CRUN verification for Core-Pair Split-KV + FP32 du/pu + in-kernel conv verify kernels."""
import argparse, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["pyrun", "crun"], default="pyrun")
args = ap.parse_args()

os.environ["RUN_MODE"] = "PYRUN" if args.mode == "pyrun" else "CRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from kernels.verify_dflash_1blk import verify_qwen36_dflash_2x8_1blk, verify_qwen36_dflash_4x8_1blk
from scripts.build_mixed_decode import build_256k_multislot_metadata

ax.init(chip_num=1)


def make_inputs(nb=1, max_slots=4, pages=16, S=2, seed=42):
    torch.manual_seed(seed)
    T, H, KH, VH, KD, VD = 8, 2048, 16, 32, 128, 128
    ROWS = S * T
    layout, banks = build_256k_multislot_metadata(nb=nb, max_slots=max_slots, pages=pages)
    for k, v in list(banks.items()):
        if v.dtype == torch.float4_e2m1fn_x2:
            banks[k] = torch.randint(0, 256, v.shape, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        elif v.dtype == torch.float8_e4m3fn:
            if k.startswith("b3_kv"):
                banks[k] = ((torch.rand(v.shape) - 0.5) * 0.25).to(torch.float8_e4m3fn)
            else:
                banks[k] = (torch.rand(v.shape) * 0.3 + 0.1).to(torch.float8_e4m3fn)
        elif "scale2" in k:
            banks[k] = torch.full(v.shape, 0.05, dtype=v.dtype)
        elif "norm" in k:
            banks[k] = torch.ones(v.shape, dtype=v.dtype)
        elif "a_log" in k:
            banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
        elif "dt_bias" in k:
            banks[k] = torch.zeros(v.shape, dtype=v.dtype)
        elif "state_in" in k or "conv_state_in" in k:
            banks[k] = (torch.randn(v.shape) * 0.05).to(v.dtype)
        elif "cos_sin" in k:
            banks[k] = torch.randn(v.shape, dtype=v.dtype) * 0.5
        elif "zeropoint" in k:
            banks[k] = torch.zeros(v.shape, dtype=v.dtype)
        else:
            banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)
    paged_kv = banks.pop("b3_kv0")
    slot_kw = {}
    for s in range(S):
        slot_kw[f"pu{s}"] = torch.zeros((3 * nb, T, VH, VD), dtype=torch.float32)
        slot_kw[f"pk{s}"] = torch.zeros((3 * nb, T, VH, KD), dtype=torch.bfloat16)
        slot_kw[f"pg{s}"] = torch.zeros((3 * nb, T, VH), dtype=torch.float32)
        slot_kw[f"du{s}"] = torch.zeros((3 * nb, T, VH, VD), dtype=torch.float32)
        slot_kw[f"dk{s}"] = torch.zeros((3 * nb, T, VH, KD), dtype=torch.bfloat16)
        slot_kw[f"dg{s}"] = torch.zeros((3 * nb, T, VH), dtype=torch.float32)
        slot_kw[f"cqsnap{s}"] = torch.zeros((3 * nb, T, 3, KH * KD), dtype=torch.bfloat16)
        slot_kw[f"cksnap{s}"] = torch.zeros((3 * nb, T, 3, KH * KD), dtype=torch.bfloat16)
        slot_kw[f"cvsnap{s}"] = torch.zeros((3 * nb, T, 3, VH * VD), dtype=torch.bfloat16)
        slot_kw[f"dflash_taps{s}"] = torch.zeros((9, T, H), dtype=torch.bfloat16)
    x = (torch.randn((ROWS, H)) * 0.3).to(torch.bfloat16)
    return layout, banks, paged_kv, slot_kw, x


def clone_dict(d):
    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in d.items()}


if args.mode == "pyrun":
    from kernels.verify_dflash_1blk import verify_qwen36_dflash_2x8_1blk

    cases = [
        ("edge_0_1", [0, 1], [0, 120]),
        ("odd_even_2_3", [2, 3], [400, 610]),
        ("multi_5_4", [5, 4], [1150, 900]),
    ]
    layout, banks0, kv0, skw0, x0 = make_inputs(nb=1, max_slots=4, pages=16, S=2, seed=42)
    T, H, PAGES = 8, 2048, 16
    pos = torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(3, 16).contiguous()
    indices = torch.arange(PAGES, dtype=torch.int32)
    cloc = torch.zeros((16, 2), dtype=torch.int32)
    for s in range(2):
        for r in range(T):
            cloc[s * T + r, 0] = 14 + s
            cloc[s * T + r, 1] = r

    for cname, hp, vl in cases:
        indptr = torch.tensor([0, hp[0], hp[0] + hp[1]], dtype=torch.int32)
        vlen = torch.tensor(vl, dtype=torch.int32)

        def run_one(split_flag):
            os.environ["AX_VERIFY_SPLIT_KV"] = "1" if split_flag else "0"
            b = clone_dict(banks0)
            kv = kv0.clone()
            skw = clone_dict(skw0)
            out = torch.zeros_like(x0)
            verify_qwen36_dflash_2x8_1blk[4, 4](
                x0.clone(), block_index=torch.tensor([0], dtype=torch.int32), paged_kv_cache=kv,
                position_ids=pos, mamba_slots=torch.tensor([0, 1], dtype=torch.int32),
                nprev=torch.tensor([0, 0], dtype=torch.int32),
                indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
                dflash_tap_slot=torch.tensor([0, 8, 8, 1], dtype=torch.int32),
                output=out, layout=layout, **skw, **b,
            )
            return out, skw["dflash_taps0"], skw["dflash_taps1"], kv

        ref_out, ref_t0, ref_t1, ref_kv = run_one(False)
        sp_out, sp_t0, sp_t1, sp_kv = run_one(True)
        out_diff = (sp_out.float() - ref_out.float()).abs().max().item()
        t0_diff = (sp_t0.float() - ref_t0.float()).abs().max().item()
        t1_diff = (sp_t1.float() - ref_t1.float()).abs().max().item()
        kv_diff = (sp_kv.float() - ref_kv.float()).abs().max().item()
        rel = out_diff / max(ref_out.float().abs().max().item(), 1e-6)
        cos = torch.nn.functional.cosine_similarity(sp_out.float().reshape(1, -1), ref_out.float().reshape(1, -1)).item()
        print(f"PYRUN [{cname}] hp={hp} vl={vl}: out_max_diff={out_diff:.6f} (rel={rel:.5f}, cos={cos:.7f}) tap0={t0_diff:.6f} tap1={t1_diff:.6f} kv={kv_diff:.6f}", flush=True)
        assert not torch.isnan(sp_out).any() and not torch.isinf(sp_out).any(), f"NaN/Inf in {cname}"
        assert cos > 0.9995 and kv_diff == 0.0, f"Mismatch in {cname}: out_diff={out_diff}, rel={rel}, cos={cos}, kv_diff={kv_diff}"
    print("ALL_SPLIT_KV_PYRUN_PASSED", flush=True)
else:
    from kernels.verify_dflash_1blk import verify_qwen36_dflash_4x8_1blk
    os.environ["AX_VERIFY_SPLIT_KV"] = "1"
    layout, banks, paged_kv, slot_kw, x1 = make_inputs(nb=1, max_slots=4, pages=16, S=4, seed=13)
    T, H, S, PAGES = 8, 2048, 4, 16
    ROWS = S * T
    x1[24:] = 0
    banks["b0_attn_state_in"][3 * 3 : 4 * 3] = 0.12345
    banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3] = 0.25
    st3_orig = banks["b0_attn_state_in"][3 * 3 : 4 * 3].clone()
    cq3_orig = banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3].clone()
    pos1 = torch.arange(ROWS, dtype=torch.int32).unsqueeze(0).expand(3, ROWS).contiguous()
    cloc = torch.zeros((ROWS, 2), dtype=torch.int32)
    for s in range(S):
        for r in range(T):
            cloc[s * T + r, 0] = 12 + s if s < 3 else (PAGES - 1)
            cloc[s * T + r, 1] = (10 + r) if s < 3 else 0

    # History pages: [0, 2, 5, 0] -> tests 0, even, odd (>4 unroll), and padded idle slot!
    indptr = torch.tensor([0, 0, 2, 7, 7], dtype=torch.int32)
    indices = torch.arange(PAGES, dtype=torch.int32)
    vlen = torch.tensor([0, 310, 1150, 0], dtype=torch.int32)

    out1 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    t0 = time.time()
    verify_qwen36_dflash_4x8_1blk[4, 4](
        x1, block_index=torch.tensor([0], dtype=torch.int32), paged_kv_cache=paged_kv,
        position_ids=pos1, mamba_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        nprev=torch.tensor([0, 0, 0, 0], dtype=torch.int32), valid_tokens=torch.tensor([24], dtype=torch.int32),
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
        dflash_tap_slot=torch.tensor([0, 8, 8, 1], dtype=torch.int32),
        output=out1, layout=layout, **slot_kw, **banks,
    )
    dt1 = time.time() - t0
    assert not torch.isnan(out1).any() and not torch.isinf(out1).any(), "CRUN Step 1 NaN/Inf!"
    assert (banks["b0_attn_state_in"][3 * 3 : 4 * 3] - st3_orig).abs().max().item() == 0.0
    assert (banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3] - cq3_orig).abs().max().item() == 0.0
    print(f"CRUN STEP 1 (FP32 du/pu + Split-KV hp=[0,2,5,0]) PASS in {dt1:.1f}s! out1_max={out1[:24].float().abs().max().item():.4f}", flush=True)

    # Step 2: swap du->pu and test in-kernel conv restore + FP32 prologue!
    for s in range(S):
        slot_kw[f"pu{s}"], slot_kw[f"du{s}"] = slot_kw[f"du{s}"], torch.zeros_like(slot_kw[f"du{s}"])
        slot_kw[f"pk{s}"], slot_kw[f"dk{s}"] = slot_kw[f"dk{s}"], torch.zeros_like(slot_kw[f"dk{s}"])
        slot_kw[f"pg{s}"], slot_kw[f"dg{s}"] = slot_kw[f"dg{s}"], torch.zeros_like(slot_kw[f"dg{s}"])
    snap0_row2 = slot_kw["cqsnap0"][:, 2].clone()
    out2 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    verify_qwen36_dflash_4x8_1blk[4, 4](
        x1, block_index=torch.tensor([0], dtype=torch.int32), paged_kv_cache=paged_kv,
        position_ids=pos1, mamba_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        nprev=torch.tensor([3, 5, 1, 0], dtype=torch.int32), valid_tokens=torch.tensor([24], dtype=torch.int32),
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
        dflash_tap_slot=torch.tensor([0, 8, 8, 1], dtype=torch.int32),
        output=out2, layout=layout, **slot_kw, **banks,
    )
    assert not torch.isnan(out2).any() and not torch.isinf(out2).any(), "CRUN Step 2 NaN/Inf!"
    conv0_diff = (banks["b0_attn_q_conv_state_in"][0:3, 0] - snap0_row2).abs().max().item()
    st3_diff = (banks["b0_attn_state_in"][3 * 3 : 4 * 3] - st3_orig).abs().max().item()
    cq3_diff = (banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3] - cq3_orig).abs().max().item()
    print(f"CRUN STEP 2 (nprev=[3,5,1,0]) PASS! out2_max={out2[:24].float().abs().max().item():.4f} conv0={conv0_diff:.6f} st3={st3_diff:.6f} cq3={cq3_diff:.6f}", flush=True)
    assert conv0_diff == 0.0 and st3_diff == 0.0 and cq3_diff == 0.0
    print("ALL_SPLIT_KV_CRUN_PASSED", flush=True)
