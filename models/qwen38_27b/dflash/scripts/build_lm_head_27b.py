#!/usr/bin/env python3
"""Compile Qwen3.8-27B 16-row and 32-row fused LM head verify kernels (lm_head.verify16 / lm_head.verify32)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE.parent
MB = MODEL / "multibatch"
Q36 = MODEL.parent / "qwen36_35b_a3b"
for p in (str(Q36), str(MB), str(MODEL / "decode"), str(MODEL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import axnn.dsl as ax

from board_io import fix as board_io_fix
from kernels.lm_head_online import rmsnorm_gemm

VOCAB, HIDDEN = 248320, 5120


@ax.builder(run_mode=ax.RunMode.CRUN)
def lm_head_verify_m_27b(x, norm_w, w, s, m, *, ids, top_logits, out):
    rows = x.shape[0]
    tile_m = rows
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=out,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(tile_m, 256, tile_m),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=True,
        m_scalar=m,
    )
    return ids, top_logits, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True, choices=[16, 32])
    ap.add_argument("--out", default=str(HERE / "output"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)
    R = args.rows

    rng = np.random.default_rng(7)
    w = torch.from_numpy(rng.integers(0, 256, size=(VOCAB, HIDDEN // 2), dtype=np.uint8)).view(torch.float4_e2m1fn_x2)
    s = torch.from_numpy(rng.integers(118, 124, size=(VOCAB, HIDDEN // 32), dtype=np.uint8)).view(torch.float8_e8m0fnu)

    dst = out_dir / f"lm_head_combined_n{VOCAB}_k{HIDDEN}_c4_m{R}_npu4.axmodel"
    t0 = time.time()
    builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=str(out_dir / f"build_lm_head_m{R}"))(
        lm_head_verify_m_27b.func)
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
