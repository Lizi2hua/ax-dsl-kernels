#!/usr/bin/env python3
"""Round 17 + Qwen3.6-derived Kernel AX8860 CRUN Benchmark on 70 Dev Machine."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.environ.get("AX_DSL_KERNELS_DIR", str(Path(__file__).resolve().parents[3])))
sys.path.insert(0, "./ax-dsl-kernels/models/deepseek_v4_1_flash")

import torch
import torch.nn.functional as F
import axnn.dsl as ax

from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
from models.deepseek_v4_1_flash.kernels.attention_opt import dsv41_split_kv_lse_merge_c4
from models.deepseek_v4_1_flash.kernels.dspark_c4 import (
    dsv41_dspark_fused_step_c4,
    dsv41_dspark_fused_tail_c4,
)
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.kernels.weights_native import (
    bind_lm_head_tp4,
    bind_moe_native,
)
from tools.bench_r13_board_opt_crun import cos64, make_crun, parse_sim_us

CKPT_DIR = Path("/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash")
OUT_DIR = Path(os.environ.get("DSV41_OUT_DIR", str(Path(__file__).resolve().parents[1] / "output" / "r17_out")))


def run_crun(fn, kwargs: dict, name: str) -> float:
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    make_crun(fn, d)[4, 4](**kwargs)
    return round(float(parse_sim_us(d)), 2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(CKPT_DIR)
    res: dict = {}

    # 1. DSpark Fused Step: BF16 vs MXFP8 Draft Head (real V_shard=32320 weights)
    lm_bf16 = bind_lm_head_tp4(ckpt, rank=0, tp_size=4, fmt="bf16")
    lm_fp8 = bind_lm_head_tp4(ckpt, rank=0, tp_size=4, fmt="mxfp8")
    torch.manual_seed(17)
    taps = (torch.randn((4, 3, 5120)) * 0.25).bfloat16().contiguous()
    seed_w = (torch.randn((5120, 3 * 5120)) * 0.01).bfloat16().contiguous()

    tv_bf, ti_bf = torch.empty((4, 8), dtype=torch.float32), torch.empty((4, 8), dtype=torch.int32)
    us_dsp_bf16 = run_crun(
        dsv41_dspark_fused_step_c4.func,
        dict(taps_3l=taps, seed_proj_w=seed_w, norm_w=lm_bf16["norm_weight"],
             head_w=lm_bf16["head_weight"], head_scale=None,
             local_top2_val=tv_bf, local_top2_id=ti_bf, vocab_offset=0),
        "dsp_bf16",
    )
    tv_fp8, ti_fp8 = torch.empty((4, 8), dtype=torch.float32), torch.empty((4, 8), dtype=torch.int32)
    us_dsp_fp8 = run_crun(
        dsv41_dspark_fused_step_c4.func,
        dict(taps_3l=taps, seed_proj_w=seed_w, norm_w=lm_fp8["norm_weight"],
             head_w=lm_fp8["head_weight"], head_scale=lm_fp8["head_scale"],
             local_top2_val=tv_fp8, local_top2_id=ti_fp8, vocab_offset=0),
        "dsp_fp8",
    )
    top1_bf = ti_bf.gather(1, tv_bf.argmax(dim=-1, keepdim=True)).squeeze(-1)
    top1_fp = ti_fp8.gather(1, tv_fp8.argmax(dim=-1, keepdim=True)).squeeze(-1)
    res["dspark_fused_step_bf16_vs_mxfp8"] = {
        "bf16_us": us_dsp_bf16,
        "mxfp8_us": us_dsp_fp8,
        "saved_us": round(us_dsp_bf16 - us_dsp_fp8, 2),
        "speedup": round(us_dsp_bf16 / us_dsp_fp8, 3) if us_dsp_fp8 > 0 else -1,
        "top1_agreement": float((top1_bf == top1_fp).float().mean().item()),
    }
    print("1. dspark_fused_step:", res["dspark_fused_step_bf16_vs_mxfp8"], flush=True)

    # 2. DSpark 1-Launch Fused Draft Tail (4-stream mHC + RMSNorm + MXFP8 Draft Head + Top-2)
    r_dr = (torch.randn((4, 4, 5120)) * 0.4).bfloat16().contiguous()
    p_dr = torch.zeros((4, 4), dtype=torch.float32); p_dr[:, 0] = 1.0
    tv_tl, ti_tl = torch.empty((4, 8), dtype=torch.float32), torch.empty((4, 8), dtype=torch.int32)
    us_tail_fp8 = run_crun(
        dsv41_dspark_fused_tail_c4.func,
        dict(residual_draft=r_dr, incoming_pre=p_dr, norm_w=lm_fp8["norm_weight"],
             head_w=lm_fp8["head_weight"], head_scale=lm_fp8["head_scale"],
             local_top2_val=tv_tl, local_top2_id=ti_tl, vocab_offset=0),
        "dsp_tail_fp8",
    )
    res["dspark_fused_tail_mxfp8"] = {"mxfp8_us": us_tail_fp8, "d2h_bytes_per_tok": 64}
    print("2. dspark_fused_tail_mxfp8:", res["dspark_fused_tail_mxfp8"], flush=True)

    # 3. 4-Core Batch-Hoisted Split-KV (Qwen3.6 Method #6/#7 adapted to DSV4.1 kv_head=1)
    q4 = (torch.randn((4, 16, 128)) * 0.25).bfloat16().contiguous()
    kp64 = (torch.randn((64, 64, 128)) * 0.25).bfloat16().contiguous()   # 4K ctx
    vp64 = (torch.randn((64, 64, 128)) * 0.25).bfloat16().contiguous()
    out64 = torch.empty_like(q4)
    us_skv_4k = run_crun(
        dsv41_split_kv_lse_merge_c4.func,
        dict(q_lat=q4, k_pages=kp64, v_pages=vp64, out_attn=out64, scale_f32=128**-0.5),
        "split_kv_4k",
    )
    ref64 = (F.softmax((q4.reshape(-1, 128).float() @ kp64.reshape(-1, 128).float().T) * (128**-0.5), dim=-1) @ vp64.reshape(-1, 128).float()).reshape(4, 16, 128).bfloat16()
    res["split_kv_lse_4k_t4"] = {"crun_us": us_skv_4k, "cos_vs_ref": cos64(out64, ref64)}
    print("3. split_kv_lse_4k_t4:", res["split_kv_lse_4k_t4"], flush=True)

    # 4. MoE RBA A/B: opt_down_span=768 vs 1280 (real Layer-2 weights, T=4)
    w_m2 = bind_moe_native(ckpt, 2, rank=0)
    rm = (torch.randn((4, 4, 5120)) * 0.5).bfloat16().contiguous()
    pm = torch.zeros((4, 4), dtype=torch.float32); pm[:, 0] = 1.0
    vm = torch.ones((4,), dtype=torch.uint8)
    for span in (768, 1280):
        us_m = run_crun(
            moe_opt.func,
            dict(
                residual=rm, incoming_pre=pm, valid=vm, **w_m2,
                partial=torch.empty((4, 5120), dtype=torch.bfloat16),
                post=torch.empty((4, 4), dtype=torch.float32),
                comb=torch.empty((4, 4, 4), dtype=torch.float32),
                next_pre=torch.empty_like(pm),
                rank=0, opt_k_prefetch=True, opt_down_span=span,
            ),
            f"moe_span{span}",
        )
        res[f"moe_l2_t4_span{span}"] = {"crun_us": us_m}
        print(f"4. moe_l2_t4_span{span}:", res[f"moe_l2_t4_span{span}"], flush=True)

    out_path = Path("./dsv41_r17_crun_results.json")
    out_path.write_text(json.dumps(res, indent=2))
    print("\nSAVED:", out_path)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
