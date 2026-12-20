#!/usr/bin/env python3
"""Compile q38fn_dec_batch8.axmodel (48L, 125B-A6B, B=1..8 multi-slot lossless decode)."""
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels"))
import axnn.dsl as ax
if os.environ.get("AX_DSL_NATIVE_DIR"): ax.__path__.insert(0, os.environ["AX_DSL_NATIVE_DIR"])
import axnn.dsl.cache as _ax_cache
import axnn.yamain.command.version as _ax_ver
_ax_ver.version = lambda: "up1214-q38fn-b8"
_ax_ver.commit = lambda: "1e41fafd7c"
_ax_cache.version = lambda: "up1214-q38fn-b8"
_ax_cache.commit = lambda: "1e41fafd7c"

from q38fn_batch8_fused import q38fn_dec_batch8
from q38fn_batch8_ops import (
    B_MAX,
    GDN_D,
    GDN_HV,
    GDN_LAYERS,
    GDN_Q_WIDTH,
    GDN_V_WIDTH,
    HC_BRANCHES,
    HIDDEN,
    MAX_SLOTS,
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
from q38fn_verify8_ops import HC_LOWRANK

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
    out_dir = Path(os.environ.get("OUT_DIR", str(Path(__file__).resolve().parents[1] / "build_b8")))
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    print("=== Compiling q38fn_dec_batch8 (48L, 125B-A6B, B=1..8, Slot-Parallel QSA, 2-exp pipelined MoE) ===", flush=True)
    t0 = time.time()
    q38fn_dec_batch8.cache_path = out_dir / "cache"
    q38fn_dec_batch8.dump_path = out_dir / "dump"
    P_TOTAL = QSA_LAYERS * QSA_PAGES_PER_LAYER  # 12288

    args = [
        # Runtime dynamic inputs
        torch.empty((B_MAX, HIDDEN), dtype=torch.bfloat16),                      # tok_embd_in
        torch.empty((B_MAX, HIDDEN), dtype=torch.bfloat16),                      # ple_embd
        torch.empty((1,), dtype=torch.int32),                                    # active_slots
        torch.empty((B_MAX,), dtype=torch.int32),                                # slot_ids
        torch.empty((B_MAX,), dtype=torch.float32),                              # state_active_f
        torch.empty((B_MAX,), dtype=torch.int32),                                # positions
        torch.empty((B_MAX,), dtype=torch.int32),                                # kv_lengths
        torch.empty((B_MAX, 2), dtype=torch.int32),                              # cache_locations
        torch.empty((B_MAX, QSA_PAGES_PER_LAYER), dtype=torch.int32),            # pages
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),             # q_cos
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),             # q_sin
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),             # index_cos
        torch.empty((B_MAX, QSA_ROTARY // 2), dtype=torch.bfloat16),             # index_sin
        # Persistent multi-slot state pools
        torch.empty((MAX_SLOTS, GDN_LAYERS, GDN_HV, GDN_D, GDN_D), dtype=torch.float32),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_Q_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, GDN_LAYERS, 3, GDN_V_WIDTH), dtype=torch.bfloat16),
        torch.empty((MAX_SLOTS, PLE_HIST, HC_BRANCHES, HIDDEN), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, 2, QSA_PAGE, QSA_HKV, QSA_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_BLOCKS_PER_PAGE, QSA_IDX_D), dtype=torch.bfloat16),
        torch.empty((P_TOTAL, QSA_COMPRESS, QSA_IDX_D), dtype=torch.bfloat16),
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
        fp4((VOCAB, HIDDEN)),
        torch.empty((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
        # Outputs (3)
        torch.empty((B_MAX,), dtype=torch.int32),
        torch.empty((B_MAX,), dtype=torch.float32),
        torch.empty((B_MAX, HIDDEN), dtype=torch.bfloat16),
    ])

    c_b8 = q38fn_dec_batch8[4, 4].compile(*args)
    dst = out_dir / "q38fn_dec_batch8.axmodel"
    shutil.copy2(str(c_b8), dst)
    dump_io(dst)
    print(f"BATCH8 COMPILED OK in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    main()
