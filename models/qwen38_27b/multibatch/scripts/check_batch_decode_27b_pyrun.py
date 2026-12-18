#!/usr/bin/env python3
"""PYRUN exactness check of ``batch_decode_qwen38_27b_blocks`` (the ``decode.batch`` kernel).

One block (``nb=2`` blocks in the fixture so the pool stride is the production 3), B = 8, MAX_SLOTS = 8, 12 KV
pages, ``I`` scaled to 4096 for speed, E8M0 scales 114-118 so the BF16 simulation does not overflow. Five live
requests in **non-contiguous** slots with **different history lengths**; every one of them must equal an
independent ``request_count = 1`` run, and the three idle slots must stay bit-exact untouched.

    python scripts/check_batch_decode_27b_pyrun.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "PYRUN")

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn.functional as F

from ax_kernels.models.weights import block_arguments
from kernels.batch_decode_27b import batch_decode_qwen38_27b_blocks

# the production sizes; a reduced configuration (GGML_TINY=1) gives a fast verdict on the kernel's logic
_TINY = os.environ.get("TINY", "0") == "1"
H = int(os.environ.get("CHK_H", "5120"))
I_SMALL = int(os.environ.get("CHK_I", "4096"))
KH, VH, KD, VD = (4, 8, 64, 64) if _TINY else (16, 48, 128, 128)
QH, KVH, HD = (8, 2, 128) if _TINY else (24, 4, 256)
PAGE = 256
# the M-RoPE sections sum to the rotary half width: production 32 = 11 + 11 + 10, the tiny fixture 4 = 2 + 1 + 1
MROPE = (6, 5, 5) if _TINY else (11, 11, 10)


_SCALE_LO = int(os.environ.get("CHK_SCALE_LO", "114"))
_SCALE_HI = int(os.environ.get("CHK_SCALE_HI", "118"))


def rand_mxfp4(shape, g, lo=None, hi=None):
    """Random E2M1 codes + E8M0 group-32 scales small enough for the BF16 simulation.

    ``CHK_SCALE_LO/HI`` move the scales (2^(s - 127)): smaller ones keep the OUTPUT rows from overflowing BF16 in
    the simulation, which the default (114..118) does not guarantee through the attention / MLP of a block.
    """
    lo = _SCALE_LO if lo is None else lo
    hi = _SCALE_HI if hi is None else hi
    k = shape[-1]
    w = torch.randint(0, 256, (*shape[:-1], k // 2), generator=g, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    sc = torch.randint(lo, hi, (*shape[:-1], k // 32), generator=g, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return w, sc


def make_test_block(nb=2, max_slots=8, pages=12, seed=42):
    g = torch.Generator().manual_seed(seed)
    gdn_layers = nb * 3

    # Slot-major GDN state pools [max_slots * gdn_layers, 1, ...]
    state_pool = (torch.randn((max_slots * gdn_layers, 1, VH, KD, VD), generator=g) * 0.05).float()
    q_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=g) * 0.1).to(torch.bfloat16)
    k_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=g) * 0.1).to(torch.bfloat16)
    v_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, VH * VD), generator=g) * 0.1).to(torch.bfloat16)

    def make_gdn():
        w = {}
        for name, (n, k) in (("w_q", (KH * KD, H)), ("w_k", (KH * KD, H)), ("w_v", (VH * VD, H)),
                             ("w_z", (VH * VD, H)), ("w_a", (VH, H)), ("w_b", (VH, H)), ("w_o", (H, VH * VD))):
            w[name], w[name + "_scale"] = rand_mxfp4((nb, n, k), g)
            w[name + "_scale2"] = torch.ones(1, dtype=torch.float32)
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q_conv=(torch.randn((nb, KH * KD, 1, 4), generator=g) * 0.1).to(torch.bfloat16),
            w_k_conv=(torch.randn((nb, KH * KD, 1, 4), generator=g) * 0.1).to(torch.bfloat16),
            w_v_conv=(torch.randn((nb, VH * VD, 1, 4), generator=g) * 0.1).to(torch.bfloat16),
            a_log=(torch.randn((nb, VH), generator=g) * 0.2 - 1.0).float(),
            dt_bias=(torch.randn((nb, VH), generator=g) * 0.1).to(torch.bfloat16),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            **w,
        )

    pos_len = pages * PAGE
    rot = int(HD * 0.25)
    ang = torch.arange(pos_len, dtype=torch.float32)[:, None] / (
        1e7 ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))[None, :]

    def make_gqa():
        w = {}
        for name, (n, k) in (("q", (QH * HD * 2, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, QH * HD))):
            w["w_" + name], w["w_scale_" + name] = rand_mxfp4((nb, n, k), g)
            w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
            w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_norm_q=torch.full((nb, HD), HD ** -0.5, dtype=torch.float32),
            w_norm_k=torch.ones((nb, HD), dtype=torch.bfloat16),
            cos=ang.cos().contiguous(),
            sin=ang.sin().contiguous(),
            **w,
        )

    def make_mlp():
        r = {"w_norm": torch.ones((nb, H), dtype=torch.bfloat16),
             "input_permutation": torch.zeros(1, dtype=torch.int32)}
        for i, (n, k) in enumerate(((I_SMALL, H), (I_SMALL, H), (H, I_SMALL)), 1):
            r[f"w{i}"], r[f"w_scale{i}"] = rand_mxfp4((nb, n, k), g)
            r[f"w_scale2_{i}"] = torch.ones(1, dtype=torch.float32)
            r[f"w_zp_scale{i}"] = torch.zeros(1, dtype=torch.bfloat16)
        return r

    gdn_banks = [make_gdn() for _ in range(3)]
    gqa_bank = make_gqa()
    mlp_banks = [make_mlp() for _ in range(4)]

    layers = []
    for bi in range(nb):
        for phase in range(4):
            mlp_i = {k: (v if v.ndim == 1 or k == "input_permutation" else v[bi]) for k, v in mlp_banks[phase].items()}
            if phase < 3:
                ord_gdn = bi * 3 + phase
                attn_i = {k: (v if v.ndim == 1 else v[bi]) for k, v in gdn_banks[phase].items()}
                attn_i["state_in"] = state_pool[ord_gdn]
                attn_i["q_conv_state_in"] = q_conv_pool[ord_gdn]
                attn_i["k_conv_state_in"] = k_conv_pool[ord_gdn]
                attn_i["v_conv_state_in"] = v_conv_pool[ord_gdn]
                layers.append((None, attn_i, mlp_i))
            else:
                attn_i = {k: (v if k in ("cos", "sin") or v.ndim == 1 else v[bi]) for k, v in gqa_bank.items()}
                layers.append((None, attn_i, mlp_i))

    layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=4)
    bank_tensors["b0_attn_state_in"] = state_pool
    bank_tensors["b0_attn_q_conv_state_in"] = q_conv_pool
    bank_tensors["b0_attn_k_conv_state_in"] = k_conv_pool
    bank_tensors["b0_attn_v_conv_state_in"] = v_conv_pool
    # the FP8 E4M3 paged KV pool of block 0's attention layer
    bank_tensors["b3_kv0"] = (torch.randn((pages, 2, PAGE, KVH, HD), generator=g) * 0.5).to(torch.float8_e4m3fn)
    return layout, bank_tensors


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "16")))
    t0 = time.time()
    B, MAX_SLOTS, PAGES, NB = 8, 8, 12, 2  # nb=2: the pool's per-layer stride is 3 as in production (nb=1 -> 1)
    layout, banks_init = make_test_block(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, seed=42)
    g = torch.Generator().manual_seed(777)

    R = 5
    slots = [3, 0, 7, 2, 5]
    hist_lens = [0, 5, 255, 260, 513]  # 0, a partial page, a full page, a page boundary, two pages + 1
    req_pages = [[], [1], [2], [3, 4], [5, 6, 7]]
    req_write_loc = [(0, 0), (1, 5), (2, 255), (4, 4), (7, 1)]
    req_pos = [0, 5, 255, 260, 513]

    x_init = (torch.randn((B, H), generator=g) * 0.3).to(torch.bfloat16)
    x_init[R:] = 0

    def tables(row0, n):
        """the host's index tables, exactly as the adapter's batch_decode_chunk fills them"""
        pos = torch.zeros((3, B), dtype=torch.int32)
        mamba = torch.zeros((B,), dtype=torch.int32)
        indptr = torch.zeros((B + 1,), dtype=torch.int32)
        indices = torch.zeros((PAGES,), dtype=torch.int32)
        vlen = torch.zeros((B,), dtype=torch.int32)
        cloc = torch.zeros((B, 2), dtype=torch.int32)
        cur = 0
        for i in range(n):
            r = row0 + i
            pos[:, i] = req_pos[r]
            mamba[i] = slots[r]
            indptr[i] = cur
            for pg in req_pages[r]:
                indices[cur] = pg
                cur += 1
            indptr[i + 1] = cur
            vlen[i] = hist_lens[r]
            cloc[i, 0], cloc[i, 1] = req_write_loc[r]
        for i in range(n, B):
            indptr[i + 1] = cur
        return pos, mamba, indptr, indices, vlen, cloc

    # --- 1. batched run (request_count = R) ---
    banks_b = {k: v.clone() for k, v in banks_init.items()}
    x_b = x_init.clone()
    pos, mamba, indptr, indices, vlen, cloc = tables(0, R)
    print(f"Running BATCHED PYRUN (B=8, R={R}, slots={slots}, hist={hist_lens})...", flush=True)
    t1 = time.time()
    batch_decode_qwen38_27b_blocks[4, 4](
        x_b, position_ids=pos, request_count=torch.tensor([R], dtype=torch.int32), mamba_slots=mamba,
        indptr=indptr, indices=indices, valid_kv_len=vlen, cache_location=cloc,
        output=torch.zeros((B, H), dtype=torch.bfloat16), layout=layout,
        block_index=torch.zeros((1,), dtype=torch.int32), paged_kv_cache=banks_b.pop("b3_kv0"),
        mrope_section=MROPE, **banks_b,
    )
    print(f"  batched run: {time.time() - t1:.1f}s", flush=True)

    # --- 2. independent single-request reference runs ---
    banks_r = {k: v.clone() for k, v in banks_init.items()}
    x_ref = []
    for r in range(R):
        xr = torch.zeros((B, H), dtype=torch.bfloat16)
        xr[0] = x_init[r]
        pos1 = torch.zeros((3, B), dtype=torch.int32)
        pos1[:, 0] = req_pos[r]
        mamba1 = torch.zeros((B,), dtype=torch.int32)
        mamba1[0] = slots[r]
        indptr1 = torch.zeros((B + 1,), dtype=torch.int32)
        indices1 = torch.zeros((PAGES,), dtype=torch.int32)
        for j, pg in enumerate(req_pages[r]):
            indices1[j] = pg
        indptr1[1:] = len(req_pages[r])
        vlen1 = torch.zeros((B,), dtype=torch.int32)
        vlen1[0] = hist_lens[r]
        cloc1 = torch.zeros((B, 2), dtype=torch.int32)
        cloc1[0] = torch.tensor(req_write_loc[r])
        print(f"  single-request reference run {r} (slot {slots[r]}, hist {hist_lens[r]})...", flush=True)
        t2 = time.time()
        batch_decode_qwen38_27b_blocks[4, 4](
            xr, position_ids=pos1, request_count=torch.tensor([1], dtype=torch.int32), mamba_slots=mamba1,
            indptr=indptr1, indices=indices1, valid_kv_len=vlen1, cache_location=cloc1,
            output=torch.zeros((B, H), dtype=torch.bfloat16), layout=layout,
            block_index=torch.zeros((1,), dtype=torch.int32), paged_kv_cache=banks_r["b3_kv0"],
            mrope_section=MROPE, **{k: v for k, v in banks_r.items() if k != "b3_kv0"},
        )
        print(f"    done in {time.time() - t2:.1f}s", flush=True)
        x_ref.append(xr[0].clone())

    # --- 3. compare ---
    min_cos = 1.0
    for r in range(R):
        cos = F.cosine_similarity(x_b[r].float(), x_ref[r].float(), dim=0).item()
        max_d = (x_b[r].float() - x_ref[r].float()).abs().max().item()
        min_cos = min(min_cos, cos)
        print(f"  req {r} (slot={slots[r]}, hist={hist_lens[r]:3d}): out_cos={cos:.6f}, max_abs={max_d:.5f}", flush=True)

    ok = True
    for s in range(MAX_SLOTS):
        sl = slice(s * 3 * NB, (s + 1) * 3 * NB)
        st_b = banks_b["b0_attn_state_in"][sl]
        st_r = banks_r["b0_attn_state_in"][sl]
        st_0 = banks_init["b0_attn_state_in"][sl]
        if s in slots:
            moved = (st_b - st_0).abs().max().item()
            st_cos = F.cosine_similarity(st_b.reshape(-1), st_r.reshape(-1), dim=0).item()
            cq_cos = F.cosine_similarity(banks_b["b0_attn_q_conv_state_in"][sl].float().reshape(-1),
                                         banks_r["b0_attn_q_conv_state_in"][sl].float().reshape(-1), dim=0).item()
            print(f"  active slot {s}: state_cos={st_cos:.6f}, conv_cos={cq_cos:.6f} (moved={moved:.4f})", flush=True)
            ok &= st_cos > 0.9999 and cq_cos > 0.9999 and moved > 1e-4
        else:
            d_st = (st_b - st_0).abs().max().item()
            d_cq = (banks_b["b0_attn_q_conv_state_in"][sl].float() - banks_init["b0_attn_q_conv_state_in"][sl].float()).abs().max().item()
            d_cv = (banks_b["b0_attn_v_conv_state_in"][sl].float() - banks_init["b0_attn_v_conv_state_in"][sl].float()).abs().max().item()
            print(f"  idle   slot {s}: untouched state={d_st:.6f} cq={d_cq:.6f} cv={d_cv:.6f} (must be 0)", flush=True)
            ok &= d_st == 0.0 and d_cq == 0.0 and d_cv == 0.0

    kv_b = banks_b["b3_kv0"].float()
    kv_r = banks_r["b3_kv0"].float()
    kv_cos = F.cosine_similarity(kv_b.reshape(-1), kv_r.reshape(-1), dim=0).item()
    kv_eq = torch.equal(banks_b["b3_kv0"].view(torch.uint8), banks_r["b3_kv0"].view(torch.uint8))
    print(f"  FP8 KV (block 0, {PAGES} pages): cos={kv_cos:.6f} bit_exact={kv_eq}", flush=True)
    ok &= min_cos > 0.999 and kv_cos > 0.9999

    print(f"[{'PASS' if ok else 'FAIL'}] batch_decode_27b PYRUN in {time.time() - t0:.1f}s (min out cos {min_cos:.6f})", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
