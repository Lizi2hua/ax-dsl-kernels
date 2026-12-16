#!/usr/bin/env python3
"""Compile the Qwen3.8-27B ``decode.batch`` kernel: B = 8 rows, one token per request, 1 block per call.

Neither BRUN nor CRUN-with-cache works in this venv (``RuntimeError: Unable to load libax_dsl``): the kernel is
compiled to the axmodel and never simulated. The ``--pages`` argument only sizes the metadata (``indices``, the
pools): 1024 = the 256K set; the compiled code is the same.

    python scripts/build_batch_decode_27b.py --rows 8 --max-slots 8 --one-block --out <dir>
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

ROOT = Path(__file__).resolve().parents[1]           # models/qwen38_27b/multibatch
MODEL = ROOT.parent                                   # models/qwen38_27b
for p in (str(ROOT), str(MODEL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import axnn.dsl as ax

from board_io import fix as board_io_fix
from kernels.batch_decode_27b import batch_decode_qwen38_27b_blocks
from scripts.meta_27b import H, build_27b_256k_multislot_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8, choices=[8])
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--one-block", action="store_true", default=True)
    ap.add_argument("--out", default=str(ROOT / "out"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    B = args.rows
    t0 = time.time()
    layout, bank_tensors = build_27b_256k_multislot_metadata(
        nb=args.blocks, max_slots=args.max_slots, pages=args.pages)
    print(f"metadata: {len(bank_tensors)} banks (nb={args.blocks}, B={B}, MAX_SLOTS={args.max_slots}, "
          f"PAGES={args.pages}) in {time.time() - t0:.1f}s", flush=True)

    extra = {}
    if args.one_block:
        extra["paged_kv_cache"] = bank_tensors.pop("b3_kv0")
        for j in range(1, args.blocks):
            bank_tensors.pop(f"b3_kv{j}", None)
        extra["block_index"] = torch.zeros((1,), dtype=torch.int32)

    dst = out_dir / f"qwen38_27b_batch_decode_b{B}{'_1blk' if args.one_block else ''}_s{args.max_slots}_256k_fp8kv.axmodel"
    t1 = time.time()
    builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(out_dir / "output"))(
        batch_decode_qwen38_27b_blocks.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.zeros((B, H), dtype=torch.bfloat16),
        position_ids=torch.zeros((3, B), dtype=torch.int32),
        request_count=torch.tensor([B], dtype=torch.int32),
        mamba_slots=torch.arange(B, dtype=torch.int32),
        indptr=torch.arange(B + 1, dtype=torch.int32),
        indices=torch.arange(args.pages, dtype=torch.int32),
        valid_kv_len=torch.ones((B,), dtype=torch.int32),
        cache_location=torch.zeros((B, 2), dtype=torch.int32),
        output=torch.zeros((B, H), dtype=torch.bfloat16),
        layout=layout,
        **extra,
        **bank_tensors,
    )
    print(f"compiled {dst.name} ({dst.stat().st_size:,} B) in {time.time() - t1:.1f}s", flush=True)
    # FP4 / E8M0 IO are declared u8 with half the last dim, as the board runtime loads them
    changed = board_io_fix(str(dst))
    print(f"board_io.fix: {len(changed)} IO entries rewritten", flush=True)


if __name__ == "__main__":
    main()
