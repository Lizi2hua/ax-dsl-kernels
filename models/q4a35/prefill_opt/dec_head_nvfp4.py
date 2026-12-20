"""NVFP4 dec_head kernel (1-row final HC + NVFP4 LM Head -> FP32 logits [1, 248320]).

Reuses dflash2-npu-banks.bin's existing lm_head_w/s/s2 (286 MB NVFP4 vs 524 MB MXFP8),
cutting dec_head latency nearly in half (~2.71 ms -> ~1.4 ms) with zero extra memory!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/data/qtang/qwen4-work/dflash2/kernels")

import torch
torch.set_grad_enabled(False)
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from qwen4_verify8_ops import (
    CORES,
    HC_BRANCHES,
    HIDDEN,
    hc_read_bp,
    _mm_nvfp4,
)


@ax.builder(run_mode="CRUN", enable_cache=False)
def dec_head_nvfp4(
    res_in,             # [1, 4, 2048] FP32
    final_hc_norm,      # [8192] FP32
    final_hc_down,      # [256, 8192] FP8 E4M3
    final_hc_down_scale,# [256, 256] E8M0
    final_hc_up,        # [8192, 256] FP8 E4M3
    final_hc_up_scale,  # [8192, 8] E8M0
    lm_head_w,          # [248320, 1024] NVFP4 packed (logical [248320, 2048])
    lm_head_s,          # [248320, 128] FP8 E4M3
    lm_head_s2,         # [1] FP32
    logits,             # [1, 248320] FP32
):
    core = ax.program_id(0)
    # Load this core's residual branch [1, 2048] FP32 privately in OCM
    x_c = ax.dsl.load(res_in[:, core : core + 1, :]).reshape(1, HIDDEN)

    # Branch-parallel final HC read -> h_final [1, 2048] BF16 (replicated on all 4 cores)
    h_final, _ = hc_read_bp(
        x_c,
        final_hc_norm,
        final_hc_down,
        final_hc_down_scale,
        final_hc_up,
        final_hc_up_scale,
        None,
        None,
        core,
        "dec_fin",
        rows=1,
    )

    # 4-core streaming NVFP4 LM Head -> FP32 logits [1, V]
    vocab = lm_head_w.shape[0]
    tile_n = 1024
    unroll_n = 2
    total_tiles = math.ceil(vocab / tile_n)
    total_groups = total_tiles // unroll_n
    s2 = ax.dsl.load(lm_head_s2)

    for g_idx in range(core, total_groups, CORES):
        base = g_idx * unroll_n * tile_n
        ws, ss, sls = [], [], []
        for u in range(unroll_n):
            off = base + u * tile_n
            end = min(vocab, off + tile_n)
            sls.append(slice(off, end))
            ws.append(ax.dsl.load(lm_head_w[off:end, :]))
            ss.append(ax.dsl.load(lm_head_s[off:end, :]))
        for u in range(unroll_n):
            lg = _mm_nvfp4(h_final, ws[u], ss[u], s2, out_dtype=ax.fp32)
            ax.dsl.store(lg, r=logits[:, sls[u]])

    for t_idx in range(total_groups * unroll_n, total_tiles):
        if t_idx % CORES != core:
            continue
        off = t_idx * tile_n
        end = min(vocab, off + tile_n)
        lg = _mm_nvfp4(
            h_final,
            ax.dsl.load(lm_head_w[off:end, :]),
            ax.dsl.load(lm_head_s[off:end, :]),
            s2,
            out_dtype=ax.fp32,
        )
        ax.dsl.store(lg, r=logits[:, off:end])

    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ax.init(chip_num=1)
    V = 248320
    k = dec_head_nvfp4[4, 4]
    tensors = [
        torch.empty((1, 4, HIDDEN), dtype=torch.float32),
        torch.empty((8192,), dtype=torch.float32),
        torch.empty((256, 8192), dtype=torch.float8_e4m3fn),
        torch.empty((256, 256), dtype=torch.float8_e8m0fnu),
        torch.empty((8192, 256), dtype=torch.float8_e4m3fn),
        torch.empty((8192, 8), dtype=torch.float8_e8m0fnu),
        torch.empty((V, HIDDEN // 2), dtype=torch.float4_e2m1fn_x2),
        torch.empty((V, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.empty((1,), dtype=torch.float32),
        torch.empty((1, V), dtype=torch.float32),
    ]
    t0 = time.monotonic()
    k._prepare_context(tensors, {})
    k._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    k.dump_compiled_axmodel(args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size} B) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
