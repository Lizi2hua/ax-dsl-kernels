#!/usr/bin/env python3
"""Compile qwen4_dflash2_draft_8x4_v248320.axmodel and qwen4_verify_8x4_fused_v248320.axmodel."""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[1] / "kernels"))
sys.path.insert(0, str(_THIS.parents[2] / "dflash2" / "kernels"))

from dflash2_draft_8x4 import (
    BLOCK_8X4,
    DRAFT_ROWS_8X4,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    LAYERS,
    MAX_SLOTS,
    S_MAX_8X4,
    SEL_RANK,
    SEL_TOPK,
    qwen4_dflash2_draft_8x4,
)
from qwen4_verify_8x4_fused import qwen4_verify_8x4_fused
from qwen4_verify_8x4_ops import DELTA_T, T_8X4


def compile_draft_8x4(out_dir: Path, vocab: int = 248320):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Compiling qwen4_dflash2_draft_8x4 (5L, S={S_MAX_8X4}, T={BLOCK_8X4}, V={vocab}) ===", flush=True)
    t0 = time.time()
    c = qwen4_dflash2_draft_8x4[4, 4].compile(
        torch.tensor([S_MAX_8X4], dtype=torch.int32),
        torch.arange(S_MAX_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),
        torch.full((S_MAX_8X4, KV_SLOTS), -1, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4,), dtype=torch.int32),
        torch.zeros((MAX_SLOTS, LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((vocab, HIDDEN // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_RANK), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, DRAFT_ROWS_8X4, HIDDEN), dtype=torch.bfloat16),
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_dflash2_draft_8x4_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_dflash2_draft_8x4 in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def compile_verify_8x4(out_dir: Path, vocab: int = 248320, max_pages: int = 1024):
    out_dir.mkdir(parents=True, exist_ok=True)
    p_max = max_pages * 10
    print(f"=== Compiling qwen4_verify_8x4_fused (40L, S={S_MAX_8X4}, T={T_8X4}, V={vocab}, P_max={p_max}) ===", flush=True)
    t0 = time.time()
    c = qwen4_verify_8x4_fused[4, 4].compile(
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.tensor([S_MAX_8X4], dtype=torch.int32),
        torch.arange(S_MAX_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4,), dtype=torch.int32),
        torch.ones((S_MAX_8X4,), dtype=torch.float32),
        torch.full((S_MAX_8X4,), T_8X4, dtype=torch.int32),
        torch.arange(0, S_MAX_8X4 * 2, 2, dtype=torch.int32),
        torch.arange(1, S_MAX_8X4 * 2, 2, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, T_8X4), dtype=torch.int32),
        torch.full((S_MAX_8X4,), T_8X4, dtype=torch.int32),
        torch.zeros((S_MAX_8X4, 2), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, max_pages), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, T_8X4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, 4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, 4, 32), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4,), dtype=torch.int32),
        torch.zeros((MAX_SLOTS, 30, 32, 128, 128), dtype=torch.float32),
        torch.zeros((MAX_SLOTS, 30, 3, 8192), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, 9, 8192), dtype=torch.bfloat16),
        torch.zeros((p_max, 2, 256, 2, 256), dtype=torch.bfloat16),
        torch.zeros((p_max, 64, 128), dtype=torch.bfloat16),
        torch.zeros((p_max, 4, 128), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T, 128), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T, 128), dtype=torch.float32),
        torch.zeros((MAX_SLOTS * 2, 30, 32, DELTA_T), dtype=torch.float32),
        torch.zeros((MAX_SLOTS * 2, 30, DELTA_T, 8192), dtype=torch.bfloat16),
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 8), dtype=torch.float8_e8m0fnu),
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 4096, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.ones((30, 128), dtype=torch.float32),
        torch.zeros((30, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 256), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((10, 8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 2048, 4096), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 2048, 128), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 640, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 640, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        torch.zeros((40, 256, 2048), dtype=torch.bfloat16),
        torch.ones((40, 256), dtype=torch.float32),
        torch.ones((40, 1), dtype=torch.float32),
        torch.zeros((40, 2048, 1), dtype=torch.bfloat16),
        torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 2048, 512), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 2048, 16), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 256, 1024, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 1024, 128), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256, 2), dtype=torch.float32),
        torch.zeros((40, 256, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 2048, 32), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256), dtype=torch.float32),
        torch.zeros((5, 2048, 2048), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, T_8X4), dtype=torch.int32),
        torch.zeros((S_MAX_8X4, T_8X4), dtype=torch.float32),
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, 8192), dtype=torch.bfloat16),
        torch.zeros((S_MAX_8X4, T_8X4, 10, 4, 128), dtype=torch.bfloat16),
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_verify_8x4_fused_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_verify_8x4_fused in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/qtang/qwen4-work/multiuser/build_p3_8x4")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--only", choices=["all", "draft", "verify"], default="all")
    a = ap.parse_args()
    out = Path(a.out)
    if a.only in ("all", "draft"):
        compile_draft_8x4(out, vocab=a.vocab)
    if a.only in ("all", "verify"):
        compile_verify_8x4(out, vocab=a.vocab)


if __name__ == "__main__":
    main()
