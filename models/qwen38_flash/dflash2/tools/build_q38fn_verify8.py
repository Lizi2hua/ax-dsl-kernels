#!/usr/bin/env python3
"""Compile q38fn_verify8_fused.axmodel and q38fn_lm_head8.axmodel for Qwen3.8-Flash-Next (125B-A6B)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
import axnn.dsl as ax
if os.environ.get("AX_DSL_NATIVE_DIR"): ax.__path__.insert(0, os.environ["AX_DSL_NATIVE_DIR"])
import axnn.dsl.cache as _ax_cache
import axnn.yamain.command.version as _ax_ver
_ax_ver.version = lambda: "up1214-q38fn-v8"
_ax_ver.commit = lambda: "1e41fafd7c"
_ax_cache.version = lambda: "up1214-q38fn-v8"
_ax_cache.commit = lambda: "1e41fafd7c"

from q38fn_verify8_fused import q38fn_lm_head8, q38fn_verify8_fused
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
    T,
)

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


def main():
    out_dir = Path(os.environ.get("OUT_DIR", str(Path(__file__).resolve().parents[1] / "build")))
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    dst_h = out_dir / "q38fn_lm_head8.axmodel"
    if not dst_h.exists():
        print("=== Compiling q38fn_lm_head8 ===", flush=True)
        t0 = time.time()
        q38fn_lm_head8.cache_path = out_dir / "cache"
        q38fn_lm_head8.dump_path = out_dir / "dump"
        c_head = q38fn_lm_head8[4, 4].compile(
            torch.empty((T, HIDDEN), dtype=torch.bfloat16),
            fp4((VOCAB, HIDDEN)),
            torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
            torch.empty((1,), dtype=torch.float32),
            torch.empty((T, VOCAB), dtype=torch.float32),
        )
        shutil.copy2(str(c_head), dst_h)
        dump_io(dst_h)
        print(f"LM_HEAD8 COMPILED OK in {time.time()-t0:.1f}s -> {dst_h} ({dst_h.stat().st_size:,} B)", flush=True)
    else:
        print(f"=== Reusing existing {dst_h} ({dst_h.stat().st_size:,} B) ===", flush=True)

    print("=== Compiling q38fn_verify8_fused (48L, 125B-A6B, 3 expert segments, 5 taps [5,15,25,35,45]) ===", flush=True)
    t1 = time.time()
    q38fn_verify8_fused.cache_path = out_dir / "cache"
    q38fn_verify8_fused.dump_path = out_dir / "dump"
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER  # 12288

    args = [
        # Dynamic inputs
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),                          # tok_embd_in
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),                          # ple_embd
        torch.empty((1,), dtype=torch.int32),                                    # nprev_i
        torch.empty((1,), dtype=torch.float32),                                  # state_active_f
        torch.empty((1,), dtype=torch.int32),                                    # verify_rows
        torch.empty((T,), dtype=torch.int32),                                    # positions
        torch.empty((1,), dtype=torch.int32),                                    # kv_length
        torch.empty((2,), dtype=torch.int32),                                    # cache_location
        torch.empty((QSA_PAGES_PER_LAYER,), dtype=torch.int32),                  # pages
        torch.empty((T, QSA_ROTARY // 2), dtype=torch.bfloat16),                 # q_cos
        torch.empty((T, QSA_ROTARY // 2), dtype=torch.bfloat16),                 # q_sin
        torch.empty((4, QSA_ROTARY // 2), dtype=torch.bfloat16),                 # index_cos
        torch.empty((4, QSA_ROTARY // 2), dtype=torch.bfloat16),                 # index_sin
        torch.empty((1,), dtype=torch.int32),                                    # cos_block_base
        # Persistent shared states
        torch.empty((GDN_LAYERS, 1, GDN_HV, GDN_D, GDN_D), dtype=torch.float32), # gdn_state
        torch.empty((GDN_LAYERS, 1, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),      # gdn_q_conv_state
        torch.empty((GDN_LAYERS, 1, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),      # gdn_k_conv_state
        torch.empty((GDN_LAYERS, 1, 3, GDN_V_WIDTH), dtype=torch.bfloat16),      # gdn_v_conv_state
        torch.empty((PLE_HIST, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),      # ple_state
        torch.empty((P_TOTAL, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16),  # qsa_cache
        torch.empty((P_TOTAL, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16),  # qsa_index_cache
        torch.empty((P_TOTAL, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),   # qsa_raw_tail
        # Prev GDN deltas
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.bfloat16),       # prev_k_bank
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.float32),        # prev_u_bank
        torch.empty((GDN_LAYERS, GDN_HV, T), dtype=torch.float32),               # prev_g_bank
        torch.empty((GDN_LAYERS, T, GDN_CONV_WIDTH), dtype=torch.bfloat16),      # prev_conv_bank
        # PLE weights
        torch.empty((HC_BRANCHES * HIDDEN, HIDDEN), dtype=torch.bfloat16),       # ple_key
        torch.empty((HIDDEN, HIDDEN), dtype=torch.bfloat16),                     # ple_value
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),                 # ple_key_norm
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),                 # ple_query_norm
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),                 # ple_conv_norm
        torch.empty((HC_BRANCHES, HIDDEN, PLE_KERN), dtype=torch.bfloat16),      # ple_conv_weight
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
        torch.empty((GDN_LAYERS, 15), dtype=torch.float32),                      # gdn_nvfp4_scales2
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
        torch.empty((QSA_LAYERS, 18), dtype=torch.float32),                      # qsa_nvfp4_scales2
        # Final HC weights
        torch.empty((HC_BRANCHES, HIDDEN), dtype=torch.float32),
        fp4((HC_LOWRANK, HC_BRANCHES * HIDDEN)),
        torch.empty((HC_LOWRANK, HC_BRANCHES * HIDDEN // 16), dtype=torch.float8_e4m3fn),
        fp4((HC_BRANCHES * HIDDEN, HC_LOWRANK)),
        torch.empty((HC_BRANCHES * HIDDEN, HC_LOWRANK // 16), dtype=torch.float8_e4m3fn),
        torch.empty((3,), dtype=torch.float32),                                  # final_gr_nvfp4_scales2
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
    # 3 expert segments x 4 phases x (gate, down) = 24 tensors
    for _seg in range(3):
        for _ph in range(4):
            args.append(fp4((4, MOE_EXPERTS, 2 * MOE_INTER, HIDDEN)))
            args.append(fp4((4, MOE_EXPERTS, HIDDEN, MOE_INTER)))
    # DFlash2 fc + LM head
    args.extend([
        torch.empty((5, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        fp4((VOCAB, HIDDEN)),
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
    ])
    # Outputs (10)
    args.extend([
        torch.empty((T,), dtype=torch.int32),
        torch.empty((T,), dtype=torch.float32),
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((T, QSA_LAYERS, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.bfloat16),
        torch.empty((GDN_LAYERS, GDN_HV, T, GDN_D), dtype=torch.float32),
        torch.empty((GDN_LAYERS, GDN_HV, T), dtype=torch.float32),
        torch.empty((GDN_LAYERS, T, GDN_CONV_WIDTH), dtype=torch.bfloat16),
    ])

    c_v8 = q38fn_verify8_fused[4, 4].compile(*args)
    dst_v8 = out_dir / "q38fn_verify8_fused.axmodel"
    shutil.copy2(str(c_v8), dst_v8)
    dump_io(dst_v8)
    print(f"VERIFY8 COMPILED OK in {time.time()-t1:.1f}s -> {dst_v8} ({dst_v8.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    main()
