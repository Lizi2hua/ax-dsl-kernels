#!/usr/bin/env python3
"""Compile qwen4_verify_4x8_fused_v248320.axmodel and qwen4_lm_head32_v248320.axmodel."""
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

from qwen4_verify_4x8_fused import qwen4_lm_head32, qwen4_verify_4x8_fused
from qwen4_verify_4x8_ops import HIDDEN, MAX_SLOTS, ROWS_4X8, S_MAX, T


def compile_verify_4x8(out_dir: Path, vocab: int = 248320, max_pages: int = 1024):
    out_dir.mkdir(parents=True, exist_ok=True)
    p_max = max_pages * 10
    print(f"=== Compiling qwen4_verify_4x8_fused (40L, S={S_MAX}, T={T}, V={vocab}, P_max={p_max}) ===", flush=True)
    t0 = time.time()
    c = qwen4_verify_4x8_fused[4, 4].compile(
        # Runtime dynamic inputs
        torch.zeros((S_MAX, T, HIDDEN), dtype=torch.bfloat16),        # tok_embd_in
        torch.zeros((S_MAX, T, HIDDEN), dtype=torch.bfloat16),        # ple_embd
        torch.tensor([S_MAX], dtype=torch.int32),                     # active_slots
        torch.arange(S_MAX, dtype=torch.int32),                       # slot_ids
        torch.zeros((S_MAX,), dtype=torch.int32),                     # nprev_i
        torch.ones((S_MAX,), dtype=torch.float32),                    # state_active_f
        torch.full((S_MAX,), T, dtype=torch.int32),                   # verify_rows
        torch.arange(0, S_MAX * 2, 2, dtype=torch.int32),             # prev_delta_idx
        torch.arange(1, S_MAX * 2, 2, dtype=torch.int32),             # out_delta_idx
        torch.zeros((S_MAX, T), dtype=torch.int32),                   # positions
        torch.full((S_MAX,), T, dtype=torch.int32),                   # kv_lengths
        torch.zeros((S_MAX, 2), dtype=torch.int32),                   # cache_locations
        torch.zeros((S_MAX, max_pages), dtype=torch.int32),           # pages
        torch.zeros((S_MAX, T, 32), dtype=torch.bfloat16),            # q_cos
        torch.zeros((S_MAX, T, 32), dtype=torch.bfloat16),            # q_sin
        torch.zeros((S_MAX, 4, 32), dtype=torch.bfloat16),            # index_cos
        torch.zeros((S_MAX, 4, 32), dtype=torch.bfloat16),            # index_sin
        torch.zeros((S_MAX,), dtype=torch.int32),                     # cos_block_base
        # Persistent multi-slot pools
        torch.zeros((MAX_SLOTS, 30, 32, 128, 128), dtype=torch.float32),   # gdn_state_pool
        torch.zeros((MAX_SLOTS, 30, 3, 8192), dtype=torch.bfloat16),       # gdn_conv_pool
        torch.zeros((MAX_SLOTS, 9, 8192), dtype=torch.bfloat16),           # ple_state_pool
        torch.zeros((p_max, 2, 256, 2, 256), dtype=torch.bfloat16),        # qsa_cache
        torch.zeros((p_max, 64, 128), dtype=torch.bfloat16),               # qsa_index_cache
        torch.zeros((p_max, 4, 128), dtype=torch.bfloat16),                # qsa_raw_tail
        torch.zeros((MAX_SLOTS * 2, 30, 32, T, 128), dtype=torch.bfloat16),# delta_k_pool
        torch.zeros((MAX_SLOTS * 2, 30, 32, T, 128), dtype=torch.float32), # delta_u_pool
        torch.zeros((MAX_SLOTS * 2, 30, 32, T), dtype=torch.float32),      # delta_g_pool
        torch.zeros((MAX_SLOTS * 2, 30, T, 8192), dtype=torch.bfloat16),   # delta_conv_pool
        # PLE weights
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        # HC attn/ffn/final weights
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
        # GDN weights (30 layers)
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
        # QSA weights (10 layers)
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
        # MoE weights (40 layers)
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
        # DFlash2 fc + NVFP4 LM Head
        torch.zeros((5, 2048, 2048), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        # Outputs
        torch.zeros((S_MAX, T), dtype=torch.int32),                   # argmax_ids_out
        torch.zeros((S_MAX, T), dtype=torch.float32),                 # argmax_vals_out
        torch.zeros((S_MAX, T, HIDDEN), dtype=torch.bfloat16),        # ctx_raw_out
        torch.zeros((S_MAX, T, HIDDEN), dtype=torch.bfloat16),        # h_final_out
        torch.zeros((S_MAX, T, 8192), dtype=torch.bfloat16),          # ple_norm_out
        torch.zeros((S_MAX, T, 10, 4, 128), dtype=torch.bfloat16),    # qsa_tail_rows_out
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_verify_4x8_fused_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_verify_4x8_fused in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def compile_lm_head32(out_dir: Path, vocab: int = 248320):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Compiling qwen4_lm_head32 (rows={ROWS_4X8}, V={vocab}) ===", flush=True)
    t0 = time.time()
    c = qwen4_lm_head32[4, 4].compile(
        torch.zeros((ROWS_4X8, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((ROWS_4X8, vocab), dtype=torch.float32),
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_lm_head32_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED qwen4_lm_head32 in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/qtang/qwen4-work/multiuser/build")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--only", choices=["all", "verify", "head"], default="all")
    a = ap.parse_args()
    out = Path(a.out)
    if a.only in ("all", "head"):
        compile_lm_head32(out, vocab=a.vocab)
    if a.only in ("all", "verify"):
        compile_verify_4x8(out, vocab=a.vocab)


if __name__ == "__main__":
    main()
