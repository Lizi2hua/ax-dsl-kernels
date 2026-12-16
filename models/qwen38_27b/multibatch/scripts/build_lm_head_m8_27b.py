#!/usr/bin/env python3
"""Compile the Qwen3.8-27B 8-row fused head (role ``lm_head.verify8``): K = 5120, V = 248320, 8 rows.

    python scripts/build_lm_head_m8_27b.py --rows 8 --out <dir>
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

import numpy as np
import torch
import axnn.dsl as ax

from board_io import fix as board_io_fix
from kernels.lm_head_verify8_27b import HIDDEN, VOCAB, lm_head_verify8_27b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8, choices=[8])
    ap.add_argument("--out", default=str(ROOT / "out"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)
    R = args.rows

    rng = np.random.default_rng(7)
    w = torch.from_numpy(rng.integers(0, 256, size=(VOCAB, HIDDEN // 2), dtype=np.uint8)).view(torch.float4_e2m1fn_x2)
    s = torch.from_numpy(rng.integers(118, 124, size=(VOCAB, HIDDEN // 32), dtype=np.uint8)).view(torch.float8_e8m0fnu)

    dst = out_dir / f"lm_head_combined_n{VOCAB}_k{HIDDEN}_c4_m8_npu4.axmodel"
    t0 = time.time()
    builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(out_dir / "output_head"))(
        lm_head_verify8_27b.func)
    builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
    builder[4, 4](
        torch.zeros((R, HIDDEN), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.float32),
        w,
        s,
        torch.tensor([R], dtype=torch.int32),
        ids=torch.zeros((R,), dtype=torch.int32),
        top_logits=torch.zeros((R,), dtype=torch.float32),
        out=torch.zeros((R, VOCAB), dtype=torch.float32),
    )
    print(f"compiled {dst.name} ({dst.stat().st_size:,} B) in {time.time() - t0:.1f}s", flush=True)
    changed = board_io_fix(str(dst))
    print(f"board_io.fix: {len(changed)} IO entries rewritten", flush=True)


if __name__ == "__main__":
    main()
