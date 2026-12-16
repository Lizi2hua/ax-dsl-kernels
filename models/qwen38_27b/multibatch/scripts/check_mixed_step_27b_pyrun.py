#!/usr/bin/env python3
"""PYRUN exactness check of ``mixed_step_qwen38_27b_blocks`` (the ``mixed.step.t128`` kernel).

One 128-row page with four requests — a 64-token prefill starting at cell 0, a 1-token decode with 13 cells of
history, a 12-token prefill continuing at cell 255 (the row before a page boundary), a 1-token decode at cell
260 — packed by the same ``pack()`` the adapter implements (``qo_indptr``, per-row positions and
``cache_location``, ``valid_kv_len = c0``). Each request is then run alone through the same kernel and compared;
slots 1, 4, 5, 6 must stay untouched.

    python scripts/check_mixed_step_27b_pyrun.py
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

import torch
import torch.nn.functional as F

from kernels.mixed_step_27b import mixed_step_qwen38_27b_blocks
from scripts.check_batch_decode_27b_pyrun import H, make_test_block

PAGE = 256


def pack(reqs, rows, cap, pages):
    """The adapter's ragged tables: ``reqs`` = [(slot, c0, x_rows [n, H] bf16)] in request order."""
    x = torch.zeros((rows, H), dtype=torch.bfloat16)
    out = torch.zeros((rows, H), dtype=torch.bfloat16)
    pos = torch.zeros((3, rows), dtype=torch.int32)
    qo = torch.zeros((cap + 1,), dtype=torch.int32)
    mamba = torch.zeros((cap,), dtype=torch.int32)
    indptr = torch.zeros((cap + 1,), dtype=torch.int32)
    indices = torch.zeros((pages,), dtype=torch.int32)
    vlen = torch.zeros((cap,), dtype=torch.int32)
    cloc = torch.zeros((rows, 2), dtype=torch.int32)
    row_cur = page_cur = 0
    for i, (slot, c0, xr) in enumerate(reqs):
        n = xr.shape[0]
        mamba[i] = slot
        vlen[i] = c0  # history = everything before c0
        qo[i] = row_cur
        npages = (c0 + PAGE - 1) // PAGE
        for p in range(npages):
            indices[page_cur + p] = slot * (pages // cap) + p
        page_cur += npages
        indptr[i + 1] = page_cur
        for r in range(n):
            lr = row_cur + r
            c = c0 + r
            x[lr] = xr[r]
            pos[:, lr] = c
            cloc[lr, 0] = slot * (pages // cap) + c // PAGE
            cloc[lr, 1] = c % PAGE
        row_cur += n
        qo[i + 1] = row_cur
    for i in range(len(reqs), cap):
        mamba[i] = 0
        vlen[i] = 0
        qo[i + 1] = row_cur
        indptr[i + 1] = page_cur
    return dict(x=x, output=out, position_ids=pos, qo_indptr=qo, mamba_slots=mamba, indptr=indptr,
                indices=indices, valid_kv_len=vlen, cache_location=cloc), len(reqs)


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "16")))
    t0 = time.time()
    CAP, PAGES, NB, ROWS = 8, 16, 2, 128
    layout, banks_init = make_test_block(nb=NB, max_slots=CAP, pages=PAGES, seed=123)
    g = torch.Generator().manual_seed(555)

    reqs = [  # (slot, c0, rows)
        (3, 0, (torch.randn((64, H), generator=g) * 0.3).to(torch.bfloat16)),    # prefill from cell 0
        (7, 13, (torch.randn((1, H), generator=g) * 0.3).to(torch.bfloat16)),    # decode, 13 cells of history
        (0, 255, (torch.randn((12, H), generator=g) * 0.3).to(torch.bfloat16)),  # prefill to a page boundary
        (2, 260, (torch.randn((1, H), generator=g) * 0.3).to(torch.bfloat16)),   # decode at 260
    ]
    tables, nreq = pack(reqs, ROWS, CAP, PAGES)

    def run(banks, t, n):
        return mixed_step_qwen38_27b_blocks[4, 4](
            t["x"], position_ids=t["position_ids"], qo_indptr=t["qo_indptr"],
            request_count=torch.tensor([n], dtype=torch.int32), mamba_slots=t["mamba_slots"],
            indptr=t["indptr"], indices=t["indices"], valid_kv_len=t["valid_kv_len"],
            cache_location=t["cache_location"], output=t["output"], layout=layout,
            block_index=torch.zeros((1,), dtype=torch.int32), paged_kv_cache=banks["b3_kv0"],
            **{k: v for k, v in banks.items() if k != "b3_kv0"},
        )

    print(f"Running PACKED mixed-step PYRUN ({ROWS} rows, {nreq} requests)...", flush=True)
    banks_b = {k: v.clone() for k, v in banks_init.items()}
    t1 = time.time()
    run(banks_b, tables, nreq)
    print(f"  packed run: {time.time() - t1:.1f}s", flush=True)

    # each request alone
    ok = True
    for i, (slot, c0, xr) in enumerate(reqs):
        banks_r = {k: v.clone() for k, v in banks_init.items()}
        t, _ = pack([(slot, c0, xr)], ROWS, CAP, PAGES)
        print(f"  single request {i} (slot {slot}, c0 {c0}, {xr.shape[0]} rows)...", flush=True)
        t2 = time.time()
        run(banks_r, t, 1)
        print(f"    done in {time.time() - t2:.1f}s", flush=True)
        row0 = tables["qo_indptr"][i].item()
        n = xr.shape[0]
        cos = F.cosine_similarity(tables["output"][row0:row0 + n].float().reshape(-1),
                                  t["output"][:n].float().reshape(-1), dim=0).item()
        sl = slice(slot * 3 * NB, (slot + 1) * 3 * NB)
        st_cos = F.cosine_similarity(banks_b["b0_attn_state_in"][sl].reshape(-1),
                                     banks_r["b0_attn_state_in"][sl].reshape(-1), dim=0).item()
        moved = (banks_b["b0_attn_state_in"][sl] - banks_init["b0_attn_state_in"][sl]).abs().max().item()
        print(f"    out_cos={cos:.6f} state_cos={st_cos:.6f} (moved={moved:.5f})", flush=True)
        ok &= cos > 0.999 and st_cos > 0.999 and moved > 1e-4

    for s in (1, 4, 5, 6):
        sl = slice(s * 3 * NB, (s + 1) * 3 * NB)
        for k in ("b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_v_conv_state_in"):
            d = (banks_b[k][sl].float() - banks_init[k][sl].float()).abs().max().item()
            ok &= d == 0.0
            print(f"  idle slot {s} {k}: untouched={d:.6f}", flush=True)

    print(f"[{'PASS' if ok else 'FAIL'}] mixed_step_27b PYRUN in {time.time() - t0:.1f}s", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
