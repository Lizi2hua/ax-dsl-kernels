#!/usr/bin/env python3
"""Compile Qwen3.8-27B DFlash2 kernels (Draft + FC + CtxPrefill + Target Apply/MixedTap/Verify)."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("RUN_MODE", "CRUN")

THIS = Path(__file__).resolve()
DFLASH_DIR = THIS.parent.parent
MODEL_DIR = DFLASH_DIR.parent
MODELS_ROOT = MODEL_DIR.parent
for p in (str(DFLASH_DIR), str(MODEL_DIR), str(MODEL_DIR / "multibatch"), str(MODELS_ROOT / "qwen36_35b_a3b")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import axnn.dsl as ax
from board_io import fix as board_io_fix
from ax_kernels.models.weights import block_arguments
from kernels.dflash_draft import dflash_ctx_prefill_layers, dflash_fc_proj
from df27b.dflash_draft_27b import dflash_draft_27b, dflash_draft_4x8_27b, dflash_draft_8x8_27b
from df27b.verify_dflash_27b import (
    gdn_apply_t8_bf16,
    mixed_step_qwen38_27b_dflash_blocks,
    verify_qwen38_27b_dflash_1x8_1blk,
    verify_qwen38_27b_dflash_2x8_1blk,
    verify_qwen38_27b_dflash_4x8_1blk,
)
from scripts.meta_27b import build_27b_256k_multislot_metadata

# Draft model geometry (z-lab/Qwen3.8-27B-DFlash2-GGUF)
DF_L = 5
DF_H = 5120
DF_I = 17408
DF_QH = 32
DF_KVH = 8
DF_HD = 128
DF_V = 248320
DF_CONV_ROWS = 4 * (DF_H // 16)  # 1280
DF_TAPS = 5
DF_TAP_SLOTS = 6  # slots 0..4 + sentinel 5

# Target model geometry (Qwen3.8-27B MXFP4)
TG_NB = 16
TG_L = 64
TG_GDN_L = 48
TG_H = 5120
TG_KH = 16
TG_VH = 48
TG_KD = 128
TG_VD = 128


def build_dflash2_27b_metadata(pages=128, ctx_only=False):
    def meta_nvfp4(shape):
        w = torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s = torch.empty((*shape[:-1], shape[-1] // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
        s2 = torch.ones((shape[0], 1) if len(shape) == 3 else (1,), dtype=torch.float32)
        zp = torch.zeros((shape[0], 1), dtype=torch.bfloat16) if len(shape) == 3 else None
        return w, s, s2, zp

    wk, wsk, ws2k, wzk = meta_nvfp4((DF_L, DF_KVH * DF_HD, DF_H))
    wv, wsv, ws2v, wzv = meta_nvfp4((DF_L, DF_KVH * DF_HD, DF_H))
    dummy_kv = torch.empty((DF_L, pages, 2, DF_KVH, 256, DF_HD), dtype=torch.uint8).view(torch.float8_e4m3fn)

    if ctx_only:
        layers = []
        for li in range(DF_L):
            attn = dict(
                w_k=wk[li], w_scale_k=wsk[li], w_scale2_k=ws2k[li],
                w_norm_k=torch.empty((DF_HD,), dtype=torch.float32),
                w_v=wv[li], w_scale_v=wsv[li], w_scale2_v=ws2v[li],
            )
            layers.append((dummy_kv[li], attn, {}))
        layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=1)
        bank_tensors["hidden_norm_w"] = torch.empty((DF_H,), dtype=torch.float32)
        return layout, bank_tensors

    wq, wsq, ws2q, wzq = meta_nvfp4((DF_L, DF_QH * DF_HD, DF_H))
    wo, wso, ws2o, wzo = meta_nvfp4((DF_L, DF_H, DF_QH * DF_HD))
    w1, ws1, ws21, wz1 = meta_nvfp4((DF_L, DF_I, DF_H))
    w2, ws2, ws22, wz2 = meta_nvfp4((DF_L, DF_I, DF_H))
    w3, ws3, ws23, wz3 = meta_nvfp4((DF_L, DF_H, DF_I))
    lmw, lms, lms2, _ = meta_nvfp4((DF_V, DF_H))
    acw, acs, _, _ = meta_nvfp4((DF_L, DF_CONV_ROWS, DF_H))
    fcw, fcs, _, _ = meta_nvfp4((DF_L, DF_CONV_ROWS, DF_H))

    layers = []
    for li in range(DF_L):
        attn = dict(
            w_norm_attn=torch.empty((DF_H,), dtype=torch.float32),
            w_q=wq[li], w_scale_q=wsq[li], w_scale2_q=ws2q[li], w_zeropoint_q=wzq[li],
            w_norm_q=torch.empty((DF_HD,), dtype=torch.float32),
            w_k=wk[li], w_scale_k=wsk[li], w_scale2_k=ws2k[li], w_zeropoint_k=wzk[li],
            w_norm_k=torch.empty((DF_HD,), dtype=torch.float32),
            w_v=wv[li], w_scale_v=wsv[li], w_scale2_v=ws2v[li], w_zeropoint_v=wzv[li],
            w_o=wo[li], w_scale_o=wso[li], w_scale2_o=ws2o[li], w_zeropoint_o=wzo[li],
        )
        mlp = dict(
            w_norm=torch.empty((DF_H,), dtype=torch.float32),
            input_permutation=torch.empty((1,), dtype=torch.int32),
            w1=w1[li], w_scale1=ws1[li], w_scale2_1=ws21[li], w_zp_scale1=wz1[li],
            w2=w2[li], w_scale2=ws2[li], w_scale2_2=ws22[li], w_zp_scale2=wz2[li],
            w3=w3[li], w_scale3=ws3[li], w_scale2_3=ws23[li], w_zp_scale3=wz3[li],
        )
        layers.append((dummy_kv[li], attn, mlp))

    layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=1)
    bank_tensors.update(dict(
        hidden_norm_w=torch.empty((DF_H,), dtype=torch.float32),
        lm_norm_weight=torch.empty((DF_H,), dtype=torch.float32),
        lm_head_weight=lmw, lm_head_scale=lms, lm_head_scale2=lms2,
        df2_attn_conv_w=acw, df2_attn_conv_scale=acs, df2_attn_conv_scale2=torch.empty((DF_L, 1), dtype=torch.float32),
        df2_attn_conv_base=torch.empty((DF_L, 4, DF_H), dtype=torch.bfloat16),
        df2_ffn_conv_w=fcw, df2_ffn_conv_scale=fcs, df2_ffn_conv_scale2=torch.empty((DF_L, 1), dtype=torch.float32),
        df2_ffn_conv_base=torch.empty((DF_L, 4, DF_H), dtype=torch.bfloat16),
    ))
    return layout, bank_tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        required=True,
        choices=[
            "fc8", "fc128", "ctx_prefill", "draft1", "draft4", "draft8",
            "apply", "mixed_t128_dflash", "verify_1x8", "verify_2x8", "verify_4x8",
        ],
    )
    ap.add_argument("--draft-pages", type=int, default=128)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--target-pages", type=int, default=1024)
    ap.add_argument("--out", default=str(DFLASH_DIR / "output"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)
    t0 = time.time()

    def compile_to(fn, dst, dump_name, *c_args, **c_kwargs):
        builder = ax.builder(
            run_mode=ax.RunMode.CRUN,
            enable_cache=False,
            dump_path=str(out_dir / f"build_{dump_name}"),
        )(fn.func)
        builder.simulate_for_1_chip = lambda: builder.dump_compiled_axmodel(dst)
        builder[4, 4](*c_args, **c_kwargs)
        changed = board_io_fix(str(dst))
        print(f"Built {dst.name} ({dst.stat().st_size:,} B, board_io.fix={len(changed)}) in {time.time() - t0:.1f}s", flush=True)

    if args.mode in ("fc8", "fc128"):
        T = 8 if args.mode == "fc8" else 128
        fc_w = torch.empty((DF_TAPS, DF_H, DF_H // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        fc_s = torch.empty((DF_TAPS, DF_H, DF_H // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
        fc_s2 = torch.ones((DF_TAPS,), dtype=torch.float32)
        dst = out_dir / f"qwen38_27b_dflash_fc_t{T}.axmodel"
        compile_to(
            dflash_fc_proj, dst, args.mode,
            torch.empty((DF_TAP_SLOTS, T, DF_H), dtype=torch.bfloat16),
            fc_w=fc_w,
            fc_scale=fc_s,
            fc_scale2=fc_s2,
            ctx_raw=torch.empty((T, DF_H), dtype=torch.bfloat16),
        )

    elif args.mode == "ctx_prefill":
        C = 128
        layout, wdict = build_dflash2_27b_metadata(pages=args.draft_pages, ctx_only=True)
        dst = out_dir / f"qwen38_27b_dflash_ctx_prefill{C}_p{args.draft_pages}.axmodel"
        compile_to(
            dflash_ctx_prefill_layers, dst, args.mode,
            torch.empty((C, DF_H), dtype=torch.bfloat16),
            ctx_valid=torch.empty((1,), dtype=torch.int32),
            ctx_position_ids=torch.empty((C,), dtype=torch.int32),
            ctx_cache_location=torch.empty((C, 2), dtype=torch.int32),
            cos_ctx=torch.empty((C, DF_HD // 2), dtype=torch.float32),
            sin_ctx=torch.empty((C, DF_HD // 2), dtype=torch.float32),
            done_out=torch.empty((1,), dtype=torch.int32),
            layout=layout,
            **wdict,
        )

    elif args.mode == "draft1":
        B = 8
        layout, wdict = build_dflash2_27b_metadata(pages=args.draft_pages)
        dst = out_dir / f"qwen38_27b_dflash2_draft_b8_p{args.draft_pages}_v{DF_V}.axmodel"
        compile_to(
            dflash_draft_27b, dst, args.mode,
            torch.empty((B, DF_H), dtype=torch.bfloat16),
            ctx_raw=torch.empty((B, DF_H), dtype=torch.bfloat16),
            ctx_valid=torch.empty((1,), dtype=torch.int32),
            ctx_position_ids=torch.empty((B,), dtype=torch.int32),
            ctx_cache_location=torch.empty((B, 2), dtype=torch.int32),
            noise_position_ids=torch.empty((B,), dtype=torch.int32),
            indptr=torch.empty((2,), dtype=torch.int32),
            indices=torch.empty((args.draft_pages,), dtype=torch.int32),
            valid_kv_len=torch.empty((1,), dtype=torch.int32),
            cos_ctx=torch.empty((B, DF_HD // 2), dtype=torch.float32),
            sin_ctx=torch.empty((B, DF_HD // 2), dtype=torch.float32),
            cos_noise=torch.empty((B, DF_HD // 2), dtype=torch.float32),
            sin_noise=torch.empty((B, DF_HD // 2), dtype=torch.float32),
            output=torch.empty((B, DF_H), dtype=torch.bfloat16),
            draft_ids=torch.empty((B,), dtype=torch.int32),
            draft_topk_vals=torch.empty((B, 16), dtype=torch.float32),
            draft_topk_ids=torch.empty((B, 16), dtype=torch.int32),
            head_x=torch.empty((B, DF_H), dtype=torch.bfloat16),
            layout=layout,
            **wdict,
        )

    elif args.mode in ("draft4", "draft8"):
        S = 4 if args.mode == "draft4" else 8
        ROWS = S * 8
        layout, wdict = build_dflash2_27b_metadata(pages=args.draft_pages)
        fn = dflash_draft_4x8_27b if S == 4 else dflash_draft_8x8_27b
        dst = out_dir / f"qwen38_27b_dflash2_draft_{S}x8_p{args.draft_pages}_v{DF_V}.axmodel"
        compile_to(
            fn, dst, args.mode,
            torch.empty((ROWS, DF_H), dtype=torch.bfloat16),
            ctx_raw=torch.empty((ROWS, DF_H), dtype=torch.bfloat16),
            ctx_valid=torch.empty((S,), dtype=torch.int32),
            ctx_position_ids=torch.empty((ROWS,), dtype=torch.int32),
            ctx_cache_location=torch.empty((ROWS, 2), dtype=torch.int32),
            noise_position_ids=torch.empty((ROWS,), dtype=torch.int32),
            indptr=torch.empty((S + 1,), dtype=torch.int32),
            indices=torch.empty((args.draft_pages,), dtype=torch.int32),
            valid_kv_len=torch.empty((S,), dtype=torch.int32),
            cos_ctx=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
            sin_ctx=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
            cos_noise=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
            sin_noise=torch.empty((ROWS, DF_HD // 2), dtype=torch.float32),
            output=torch.empty((ROWS, DF_H), dtype=torch.bfloat16),
            draft_ids=torch.empty((ROWS,), dtype=torch.int32),
            draft_topk_vals=torch.empty((ROWS, 16), dtype=torch.float32),
            draft_topk_ids=torch.empty((ROWS, 16), dtype=torch.int32),
            head_x=torch.empty((ROWS, DF_H), dtype=torch.bfloat16),
            layout=layout,
            **wdict,
        )

    elif args.mode == "apply":
        T = 8
        dst = out_dir / "qwen38_27b_gdn_apply_t8_bf16.axmodel"
        compile_to(
            gdn_apply_t8_bf16, dst, args.mode,
            torch.empty((TG_GDN_L, 1, TG_VH, TG_KD, TG_VD), dtype=torch.float32),
            torch.empty((TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16),
            torch.empty((TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16),
            torch.empty((TG_GDN_L, T, TG_VH), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
            torch.empty((TG_GDN_L, 1, TG_VH, TG_KD, TG_VD), dtype=torch.float32),
        )

    elif args.mode == "mixed_t128_dflash":
        T = 128
        layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=args.max_slots, pages=args.target_pages)
        paged_kv = banks["b3_kv0"]
        for bi in range(TG_NB):
            banks.pop(f"b3_kv{bi}", None)
        dst = out_dir / f"qwen38_27b_mixed_step_t128_dflash_1blk_s{args.max_slots}_256k_fp8kv.axmodel"
        compile_to(
            mixed_step_qwen38_27b_dflash_blocks, dst, args.mode,
            torch.zeros((T, TG_H), dtype=torch.bfloat16),
            position_ids=torch.zeros((3, T), dtype=torch.int32),
            qo_indptr=torch.zeros((args.max_slots + 1,), dtype=torch.int32),
            request_count=torch.ones((1,), dtype=torch.int32),
            mamba_slots=torch.arange(args.max_slots, dtype=torch.int32),
            indptr=torch.zeros((args.max_slots + 1,), dtype=torch.int32),
            indices=torch.arange(args.target_pages, dtype=torch.int32),
            valid_kv_len=torch.ones((args.max_slots,), dtype=torch.int32),
            cache_location=torch.zeros((T, 2), dtype=torch.int32),
            block_index=torch.zeros((1,), dtype=torch.int32),
            paged_kv_cache=paged_kv,
            dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
            dflash_taps=torch.zeros((DF_TAP_SLOTS, T, TG_H), dtype=torch.bfloat16),
            output=torch.zeros((T, TG_H), dtype=torch.bfloat16),
            layout=layout,
            **banks,
        )

    else:
        S = {"verify_1x8": 1, "verify_2x8": 2, "verify_4x8": 4}[args.mode]
        T = 8
        ROWS = S * T
        layout, banks = build_27b_256k_multislot_metadata(nb=TG_NB, max_slots=args.max_slots, pages=args.target_pages)
        paged_kv = banks["b3_kv0"]
        for bi in range(TG_NB):
            banks.pop(f"b3_kv{bi}", None)
        slot_kw = {}
        for s in range(S):
            slot_kw[f"pu{s}"] = torch.empty((TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16)
            slot_kw[f"pk{s}"] = torch.empty((TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16)
            slot_kw[f"pg{s}"] = torch.empty((TG_GDN_L, T, TG_VH), dtype=torch.float32)
            slot_kw[f"du{s}"] = torch.empty((TG_GDN_L, T, TG_VH, TG_VD), dtype=torch.bfloat16)
            slot_kw[f"dk{s}"] = torch.empty((TG_GDN_L, T, TG_VH, TG_KD), dtype=torch.bfloat16)
            slot_kw[f"dg{s}"] = torch.empty((TG_GDN_L, T, TG_VH), dtype=torch.float32)
            slot_kw[f"cqsnap{s}"] = torch.empty((TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
            slot_kw[f"cksnap{s}"] = torch.empty((TG_GDN_L, T + 2, TG_KH * TG_KD), dtype=torch.bfloat16)
            slot_kw[f"cvsnap{s}"] = torch.empty((TG_GDN_L, T + 2, TG_VH * TG_VD), dtype=torch.bfloat16)
            slot_kw[f"dflash_taps{s}"] = torch.zeros((DF_TAP_SLOTS, T, TG_H), dtype=torch.bfloat16)
        fn = {1: verify_qwen38_27b_dflash_1x8_1blk, 2: verify_qwen38_27b_dflash_2x8_1blk, 4: verify_qwen38_27b_dflash_4x8_1blk}[S]
        dst = out_dir / f"qwen38_27b_verify_dflash_{S}x8_1blk_bf16_s{args.max_slots}_256k_fp8kv.axmodel"
        compile_to(
            fn, dst, args.mode,
            torch.zeros((ROWS, TG_H), dtype=torch.bfloat16),
            block_index=torch.zeros((1,), dtype=torch.int32),
            paged_kv_cache=paged_kv,
            position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=torch.zeros((S,), dtype=torch.int32),
            indptr=torch.arange(S + 1, dtype=torch.int32),
            indices=torch.arange(args.target_pages, dtype=torch.int32),
            valid_kv_len=torch.ones((S,), dtype=torch.int32),
            cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
            dflash_tap_slot=torch.full((TG_L,), DF_TAP_SLOTS - 1, dtype=torch.int32),
            output=torch.zeros((ROWS, TG_H), dtype=torch.bfloat16),
            layout=layout,
            **slot_kw,
            **banks,
        )


if __name__ == "__main__":
    main()
