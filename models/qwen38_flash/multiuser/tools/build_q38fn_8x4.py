#!/usr/bin/env python3
"""Compile multi-user DFlash2 kernels for Qwen3.8-Flash-Next (125B-A6B):
  - q38fn_dflash2_draft_8x4.axmodel
  - q38fn_lm_head32.axmodel
  - q38fn_verify_8x4_fused.axmodel
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels"))
import axnn.dsl as ax
if os.environ.get("AX_DSL_NATIVE_DIR"): ax.__path__.insert(0, os.environ["AX_DSL_NATIVE_DIR"])
import axnn.dsl.cache as _ax_cache
import axnn.yamain.command.version as _ax_ver
_ax_ver.version = lambda: "up1214-q38fn-8x4"
_ax_ver.commit = lambda: "1e41fafd7c"
_ax_cache.version = lambda: "up1214-q38fn-8x4"
_ax_cache.commit = lambda: "1e41fafd7c"

from q38fn_dflash2_draft_fused import (
    CONV_TOTAL,
    HEAD_DIM,
    INTER,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    KV_WIDTH,
    LAYERS as DF2_LAYERS,
    Q_WIDTH,
    SEL_RANK,
    SEL_TOPK,
)
from q38fn_dflash2_draft_8x4 import (
    BLOCK_8X4,
    DRAFT_ROWS_8X4,
    MAX_SLOTS,
    S_MAX_8X4,
    q38fn_dflash2_draft_8x4,
)
from q38fn_verify8_ops import (
    GDN_CONV_WIDTH,
    GDN_D,
    GDN_HV,
    GDN_LAYERS,
    GDN_Q_WIDTH,
    GDN_V_WIDTH,
    HC_BRANCHES,
    HC_LOWRANK,
    HIDDEN,
    MOE_EXPERTS,
    MOE_INTER,
    MOE_SH_INTER,
    PLE_HIST,
    PLE_KERN,
    QSA_BLOCKS_PER_PAGE,
    QSA_COMPRESS,
    QSA_D,
    QSA_HKV,
    QSA_IDX_D,
    QSA_LAYERS,
    QSA_PAGE,
    QSA_PAGES_PER_LAYER,
    QSA_ROTARY,
)
from q38fn_verify_8x4_ops import DELTA_T, ROWS_8X4, T_8X4
from q38fn_verify_8x4_fused import q38fn_lm_head32, q38fn_verify_8x4_fused

VOCAB = 248320


def fp4(shape):
    return torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)


def dump_io(axmodel: Path):
    g = onnx.load(str(axmodel), load_external_data=False).graph
    inits = {i.name for i in g.initializer}
    meta = {
        "inputs": [
            {"name": x.name, "dims": [int(d.dim_value) for d in x.type.tensor_type.shape.dim], "dtype": int(x.type.tensor_type.elem_type)}
            for x in g.input if x.name not in inits
        ],
        "outputs": [
            {"name": x.name, "dims": [int(d.dim_value) for d in x.type.tensor_type.shape.dim], "dtype": int(x.type.tensor_type.elem_type)}
            for x in g.output
        ],
    }
    axmodel.with_suffix(".io.json").write_text(json.dumps(meta, indent=2) + "\n")


def compile_draft_8x4(out_dir: Path):
    print("=== Compiling q38fn_dflash2_draft_8x4 (5L, non-causal 4x4, S=1..8, 8 KV heads) ===", flush=True)
    t0 = time.time()
    q38fn_dflash2_draft_8x4.cache_path = out_dir / "cache_draft"
    q38fn_dflash2_draft_8x4.dump_path = out_dir / "dump_draft"
    compiled = q38fn_dflash2_draft_8x4[4, 4].compile(
        torch.tensor([1], dtype=torch.int32),                                           # active_slots
        torch.arange(S_MAX_8X4, dtype=torch.int32),                                     # slot_ids
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),              # noise_embd
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HIDDEN), dtype=torch.bfloat16),              # ctx_raw
        torch.full((S_MAX_8X4, BLOCK_8X4), KV_SLOTS, dtype=torch.int32),                # ctx_slots
        torch.full((S_MAX_8X4, BLOCK_8X4), -1, dtype=torch.int32),                      # ctx_pos
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),            # ctx_cos
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),            # ctx_sin
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),            # noise_cos
        torch.zeros((S_MAX_8X4, BLOCK_8X4, HEAD_DIM), dtype=torch.bfloat16),            # noise_sin
        torch.full((S_MAX_8X4, KV_SLOTS), -1, dtype=torch.int32),                       # kv_pos
        torch.zeros((S_MAX_8X4, BLOCK_8X4), dtype=torch.int32),                         # noise_pos
        torch.ones((S_MAX_8X4,), dtype=torch.int32),                                    # kv_tiles_active
        torch.zeros((MAX_SLOTS, DF2_LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((MAX_SLOTS, DF2_LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                                    # hidden_norm_w
        torch.ones((DF2_LAYERS, HIDDEN), dtype=torch.bfloat16),                         # input_norm_w
        torch.ones((DF2_LAYERS, HIDDEN), dtype=torch.bfloat16),                         # post_norm_w
        torch.ones((DF2_LAYERS, HEAD_DIM), dtype=torch.bfloat16),                       # q_norm_w
        torch.ones((DF2_LAYERS, HEAD_DIM), dtype=torch.bfloat16),                       # k_norm_w
        torch.zeros((DF2_LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),                  # attn_conv_base
        torch.zeros((DF2_LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),                  # mlp_conv_base
        torch.zeros((DF2_LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),              # k_proj_w
        torch.zeros((DF2_LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),              # v_proj_w
        torch.zeros((DF2_LAYERS, Q_WIDTH, HIDDEN), dtype=torch.bfloat16),               # q_proj_w
        torch.zeros((DF2_LAYERS, HIDDEN, Q_WIDTH), dtype=torch.bfloat16),               # o_proj_w
        torch.zeros((DF2_LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((DF2_LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((DF2_LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),            # attn_conv_w
        torch.zeros((DF2_LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),            # mlp_conv_w
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                                    # final_norm_w
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),                          # sel_hidden_w
        fp4((VOCAB, HIDDEN)),                                                           # lm_head_w
        torch.zeros((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),                  # lm_head_s
        torch.ones((1,), dtype=torch.float32),                                          # lm_head_s2
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.float32),        # top16_vals_out
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_TOPK), dtype=torch.int32),          # top16_ids_out
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, SEL_RANK), dtype=torch.float32),        # sel_hidden_out
        torch.empty((S_MAX_8X4, DRAFT_ROWS_8X4, HIDDEN), dtype=torch.bfloat16),         # h3_out
    )
    dst = out_dir / "q38fn_dflash2_draft_8x4.axmodel"
    shutil.copy2(str(compiled), dst)
    dump_io(dst)
    print(f"DRAFT_8X4 COMPILED OK in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_lm_head32(out_dir: Path):
    print("=== Compiling q38fn_lm_head32 (32 rows x 248320 vocab, 1-ahead NVFP4) ===", flush=True)
    t0 = time.time()
    q38fn_lm_head32.cache_path = out_dir / "cache_lmh32"
    q38fn_lm_head32.dump_path = out_dir / "dump_lmh32"
    compiled = q38fn_lm_head32[4, 4].compile(
        torch.empty((ROWS_8X4, HIDDEN), dtype=torch.bfloat16),
        fp4((VOCAB, HIDDEN)),
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
        torch.empty((ROWS_8X4, VOCAB), dtype=torch.float32),
    )
    dst = out_dir / "q38fn_lm_head32.axmodel"
    shutil.copy2(str(compiled), dst)
    dump_io(dst)
    print(f"LM_HEAD32 COMPILED OK in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_verify_8x4(out_dir: Path):
    print("=== Compiling q38fn_verify_8x4_fused (48L, 125B-A6B, S=1..8 x T=4, Slot-Parallel QSA) ===", flush=True)
    t0 = time.time()
    q38fn_verify_8x4_fused.cache_path = out_dir / "cache_v8x4"
    q38fn_verify_8x4_fused.dump_path = out_dir / "dump_v8x4"
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER  # 12288

    args = [
        # Runtime dynamic inputs
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),           # tok_embd_in
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),           # ple_embd
        torch.empty((1,), dtype=torch.int32),                                    # active_slots
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # slot_ids
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # nprev_i
        torch.empty((S_MAX_8X4,), dtype=torch.float32),                          # state_active_f
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # verify_rows
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # prev_delta_idx
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # out_delta_idx
        torch.empty((S_MAX_8X4, T_8X4), dtype=torch.int32),                      # positions
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # kv_lengths
        torch.empty((S_MAX_8X4, 2), dtype=torch.int32),                          # cache_locations
        torch.empty((S_MAX_8X4, QSA_PAGES_PER_LAYER), dtype=torch.int32),        # pages
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),  # q_cos
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),  # q_sin
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),  # index_cos
        torch.empty((S_MAX_8X4, T_8X4, QSA_ROTARY // 2), dtype=torch.bfloat16),  # index_sin
        torch.empty((S_MAX_8X4,), dtype=torch.int32),                            # cos_block_base
        # Persistent multi-slot state pools
        torch.empty((MAX_SLOTS, GDN_LAYERS, GDN_HV, GDN_D, GDN_D), dtype=torch.float32),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_V_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, PLE_HIST, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, GDN_HV, DELTA_T, GDN_D), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, GDN_HV, DELTA_T, GDN_D), dtype=torch.float32),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, GDN_HV, DELTA_T), dtype=torch.float32),
        torch.empty((MAX_SLOTS * 2, GDN_LAYERS, DELTA_T, GDN_CONV_WIDTH), dtype=torch.bfloat16),
        # PLE weights
        torch.empty((HC_BRANCHES * HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        torch.empty((HC_BRANCHES, HIDDEN, PLE_KERN), dtype=torch.bfloat16),
        # GDN HC weights
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((GDN_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((GDN_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, 15), dtype=torch.float32),
        # QSA HC weights
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((QSA_LAYERS, HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN)),
        torch.empty((QSA_LAYERS, HC_BRANCHES, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 18), dtype=torch.float32),
        # Final HC weights
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        torch.empty((3,), dtype=torch.float32),
        # GDN attention weights
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_Q_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_V_WIDTH, HIDDEN)), torch.empty((GDN_LAYERS, GDN_V_WIDTH, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, GDN_HV, HIDDEN)), torch.empty((GDN_LAYERS, GDN_HV, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_Q_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_V_WIDTH, 1, 4), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_D), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, HIDDEN, GDN_V_WIDTH)), torch.empty((GDN_LAYERS, HIDDEN, GDN_V_WIDTH // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        # QSA attention weights
        fp4((QSA_LAYERS, 12288, HIDDEN)), torch.empty((QSA_LAYERS, 12288, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 512, HIDDEN)), torch.empty((QSA_LAYERS, 512, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, 4, 6, 640, 1024)), torch.empty((QSA_LAYERS, 4, 6, 640, 64), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, 640, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        torch.empty((QSA_LAYERS, QSA_IDX_D), dtype=torch.float32),
        # GDN MoE router + shared + expert scales
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((GDN_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        fp4((GDN_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((GDN_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn), torch.empty((GDN_LAYERS, 1), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((GDN_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((GDN_LAYERS, MOE_EXPERTS), dtype=torch.float32),
        # QSA MoE router + shared + expert scales
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN), dtype=torch.bfloat16),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, 1), dtype=torch.float32),
        torch.empty((QSA_LAYERS, HIDDEN, 1), dtype=torch.bfloat16),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, MOE_SH_INTER, HIDDEN)), torch.empty((QSA_LAYERS, MOE_SH_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((QSA_LAYERS, HIDDEN, MOE_SH_INTER)), torch.empty((QSA_LAYERS, HIDDEN, MOE_SH_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, 2), dtype=torch.float32),
        torch.empty((QSA_LAYERS, MOE_EXPERTS, HIDDEN, MOE_INTER // 16), dtype=torch.float8_e4m3fn),
        torch.empty((QSA_LAYERS, MOE_EXPERTS), dtype=torch.float32),
    ]
    for _seg in range(3):
        for _ph in range(4):
            args.append(fp4((4, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN)))
            args.append(fp4((4, MOE_EXPERTS, HIDDEN, MOE_INTER)))
    args.extend([
        torch.empty((5, HIDDEN, HIDDEN), dtype=torch.bfloat16),                         # dflash_fc_w
        fp4((VOCAB, HIDDEN)),                                                           # lm_head_w
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),                  # lm_head_s
        torch.empty((1,), dtype=torch.float32),                                         # lm_head_s2
        # Outputs (6)
        torch.empty((S_MAX_8X4, T_8X4), dtype=torch.int32),                             # argmax_ids_out
        torch.empty((S_MAX_8X4, T_8X4), dtype=torch.float32),                           # argmax_vals_out
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),                  # ctx_raw_out
        torch.empty((S_MAX_8X4, T_8X4, HIDDEN), dtype=torch.bfloat16),                  # h_final_out
        torch.empty((S_MAX_8X4, T_8X4, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),     # ple_norm_out
        torch.empty((S_MAX_8X4, T_8X4, QSA_LAYERS, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),  # qsa_tail_rows_out
    ])

    compiled = q38fn_verify_8x4_fused[4, 4].compile(*args)
    dst = out_dir / "q38fn_verify_8x4_fused.axmodel"
    shutil.copy2(str(compiled), dst)
    dump_io(dst)
    print(f"VERIFY_8X4 COMPILED OK in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "draft", "lm_head32", "verify"], default="all")
    args = ap.parse_args()
    out_dir = Path(os.environ.get("OUT_DIR", str(Path(__file__).resolve().parents[1] / "build_8x4")))
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    if args.only in ("all", "draft"):
        compile_draft_8x4(out_dir)
    if args.only in ("all", "lm_head32"):
        compile_lm_head32(out_dir)
    if args.only in ("all", "verify"):
        compile_verify_8x4(out_dir)


if __name__ == "__main__":
    main()
