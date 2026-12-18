#!/usr/bin/env python3
"""Compile the Qwen3.8-27B ``mixed.step`` kernels: a ragged 128 / 256-row page, 1 block per call.

    python scripts/build_mixed_step_27b.py --rows 128 --max-slots 8 --out <dir>   # mixed.step.t128
    python scripts/build_mixed_step_27b.py --rows 256 --max-slots 8 --out <dir>   # mixed.step
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent
for p in (str(ROOT), str(MODEL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import axnn.dsl as ax

from board_io import fix as board_io_fix
from kernels.mixed_step_27b import mixed_step_qwen38_27b_blocks
from scripts.meta_27b import H, build_27b_256k_multislot_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=128, choices=[128, 256])
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "out"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    ROWS, CAP = args.rows, args.max_slots
    t0 = time.time()
    layout, bank_tensors = build_27b_256k_multislot_metadata(
        nb=args.blocks, max_slots=CAP, pages=args.pages)
    extra = {"paged_kv_cache": bank_tensors.pop("b3_kv0")}
    for j in range(1, args.blocks):
        bank_tensors.pop(f"b3_kv{j}", None)
    extra["block_index"] = torch.zeros((1,), dtype=torch.int32)
    print(f"metadata: {len(bank_tensors)} banks + 1 paged_kv_cache (1-block, nb={args.blocks}, ROWS={ROWS}, "
          f"CAP={CAP}) in {time.time() - t0:.1f}s", flush=True)

    dst = out_dir / f"qwen38_27b_mixed_step_t{ROWS}_1blk_s{CAP}_256k_fp8kv.axmodel"
    t1 = time.time()
    builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False,
                         dump_path=str(out_dir / f"output_t{ROWS}"))(
        mixed_step_qwen38_27b_blocks.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.zeros((ROWS, H), dtype=torch.bfloat16),
        position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
        qo_indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
        request_count=torch.tensor([1], dtype=torch.int32),
        mamba_slots=torch.arange(CAP, dtype=torch.int32),
        indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
        indices=torch.arange(args.pages, dtype=torch.int32),
        valid_kv_len=torch.zeros((CAP,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
        output=torch.zeros((ROWS, H), dtype=torch.bfloat16),
        layout=layout,
        **extra,
        **bank_tensors,
    )
    print(f"compiled {dst.name} ({dst.stat().st_size:,} B) in {time.time() - t1:.1f}s", flush=True)
    changed = board_io_fix(str(dst))
    print(f"board_io.fix: {len(changed)} IO entries rewritten", flush=True)


if __name__ == "__main__":
    main()
