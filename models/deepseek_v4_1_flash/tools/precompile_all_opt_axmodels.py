#!/usr/bin/env python3
"""CPU-only parallel precompiler for DeepSeek-V4.1-Flash optimized AX8860 .compiled.axmodel caches.

Uses `compile_and_execute_by_brun(..., execute=False)` so ZERO NPU kernels are launched
and the board remains completely safe while checkpoint weights are being copied.
Supports both MXFP4 (`--precision mxfp4`) and Native Checkpoint Precision (`--precision native`:
MXFP8 dense/shared + BF16 router/hc + FP32 sink + MXFP4 routed experts, cos > 0.9999 vs model.py).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _patch_dynamic_ld_compat() -> None:
    import axnn.dsl as ax

    orig = ax.dsl.dynamic_ld
    if getattr(orig, "_dsv41_compat", False):
        return

    def _compat(x, index, shape=None, dim=(0,), r=None, output_shape=None, **kw):
        if shape is None:
            out_sh = tuple(r.shape) if r is not None else tuple(output_shape)
            shape = ax.dsl.from_numpy(np.array([out_sh[d] for d in dim], dtype=np.int32))
        return orig(x, index, shape, dim=dim, output_shape=output_shape, r=r, **kw)

    _compat._dsv41_compat = True  # type: ignore[attr-defined]
    _compat.__module__ = getattr(orig, "__module__", "axnn.dsl.api.lang.dynamic_ld")
    ax.dsl.dynamic_ld = _compat


def _to_dev(obj, dev: str):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_dev(v, dev) for v in obj)
    return obj


def _make_mxfp4(shape, dev: str, fill_byte: int = 0x22, scale_byte: int = 120):
    w = torch.full(shape, fill_byte, dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    s_shape = (*shape[:-1], (shape[-1] * 2) // 32)
    s = torch.full(s_shape, scale_byte, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    return w, s


def _make_mxfp8(shape, dev: str, scale_byte: int = 120):
    w = torch.zeros(shape, dtype=torch.float8_e4m3fn, device=dev)
    s_shape = (*shape[:-1], shape[-1] // 32)
    s = torch.full(s_shape, scale_byte, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    return w, s


def _make_nvfp4(shape, dev: str, fill_byte: int = 0x22, scale_byte: int = 0x38):
    w = torch.full(shape, fill_byte, dtype=torch.uint8, device=dev).view(torch.float4_e2m1fn_x2)
    s_shape = (*shape[:-1], (shape[-1] * 2) // 16)
    s = torch.full(s_shape, scale_byte, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    return w, s


def _make_attn_weights(layer: int, dev: str, *, prefill_2d: bool = False, precision: str = "mxfp4") -> dict:
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer

    desc = describe_layer(layer)
    w = dict.fromkeys(("wc", "sc", "wg", "sg", "nc", "wk", "sk", "nk", "wi", "si", "wh", "sh"))
    w["base"] = torch.zeros(24, dtype=torch.float32, device=dev)
    w["gain"] = (torch.ones(3, dtype=torch.float32) * 0.1).to(dev)
    w["norm"] = torch.ones(5120, dtype=torch.bfloat16, device=dev)
    w["nq"] = torch.ones(1280, dtype=torch.bfloat16, device=dev)
    w["nkv"] = torch.ones(512, dtype=torch.bfloat16, device=dev)

    if precision == "nvfp4":
        w["hc"] = torch.zeros((24, 20480), dtype=torch.bfloat16, device=dev)
        w["hc_scale"] = None
        w["sink"] = torch.zeros(64, dtype=torch.float32, device=dev)
        w["wqa"], w["sqa"] = _make_nvfp4((1280, 2560), dev)
        w["wkv"], w["skv"] = _make_nvfp4((512, 2560), dev)
        w["woa"], w["soa"] = _make_nvfp4((8192, 2048), dev)
        if desc.mode == "swa" or prefill_2d:
            w["wqb"], w["sqb"] = _make_nvfp4((32768, 640), dev)
            w["wob"], w["sob"] = _make_nvfp4((5120, 4096), dev)
        else:
            w["wqb"], w["sqb"] = _make_nvfp4((2, 32768, 320), dev)
            w["wob"], w["sob"] = _make_nvfp4((8, 5120, 512), dev)
        if desc.mode in ("full", "publish"):
            w["wc"], w["sc"] = _make_nvfp4((512, 2560), dev)
            w["nc"] = torch.ones(512, dtype=torch.bfloat16, device=dev)
            w["wk"], w["sk"] = _make_nvfp4((128, 256), dev)
            w["nk"] = torch.ones(128, dtype=torch.bfloat16, device=dev)
            w["wh"], w["sh"] = _make_nvfp4((32, 2560), dev)
            if desc.mode == "full":
                w["wg"], w["sg"] = _make_nvfp4((512, 2560), dev)
                w["wi"], w["si"] = _make_nvfp4((4096, 640) if prefill_2d else (2, 4096, 320), dev)
            else:
                w["wi"], w["si"] = _make_nvfp4((4096, 640), dev)
        elif desc.mode == "reindex":
            w["wi"], w["si"] = _make_nvfp4((4096, 640) if prefill_2d else (2, 4096, 320), dev)
            w["wh"], w["sh"] = _make_nvfp4((32, 2560), dev)
        return w

    if precision in ("native", "hybrid4"):
        w["hc"] = torch.zeros((24, 20480), dtype=torch.bfloat16, device=dev)
        w["hc_scale"] = None
        w["sink"] = torch.zeros(64, dtype=torch.float32, device=dev)
        w["wqa"], w["sqa"] = _make_mxfp8((1280, 5120), dev)
        w["wkv"], w["skv"] = _make_mxfp8((512, 5120), dev)
        if precision == "hybrid4":
            w["woa"], w["soa"] = _make_mxfp4((8192, 2048), dev)
            if desc.mode == "swa" or prefill_2d:
                w["wqb"], w["sqb"] = _make_mxfp4((32768, 640), dev)
                w["wob"], w["sob"] = _make_mxfp4((5120, 4096), dev)
            else:
                w["wqb"], w["sqb"] = _make_mxfp4((2, 32768, 320), dev)
                w["wob"], w["sob"] = _make_mxfp4((8, 5120, 512), dev)
        else:
            w["woa"], w["soa"] = _make_mxfp8((8192, 4096), dev)
            if desc.mode == "swa" or prefill_2d:
                w["wqb"], w["sqb"] = _make_mxfp8((32768, 1280), dev)
                w["wob"], w["sob"] = _make_mxfp8((5120, 8192), dev)
            else:
                w["wqb"], w["sqb"] = _make_mxfp8((4, 32768, 320), dev)
                w["wob"], w["sob"] = _make_mxfp8((16, 5120, 512), dev)
        if desc.mode in ("full", "publish"):
            w["wc"], w["sc"] = _make_mxfp8((512, 5120), dev)
            w["nc"] = torch.ones(512, dtype=torch.bfloat16, device=dev)
            w["wk"], w["sk"] = _make_mxfp8((128, 512), dev)
            w["nk"] = torch.ones(128, dtype=torch.bfloat16, device=dev)
            w["wh"], w["sh"] = _make_mxfp8((32, 5120), dev)
            if desc.mode == "full":
                w["wg"], w["sg"] = _make_mxfp8((512, 5120), dev)
            w["wi"], w["si"] = _make_mxfp8((4096, 1280) if prefill_2d else (4, 4096, 320), dev)
        elif desc.mode == "reindex":
            w["wi"], w["si"] = _make_mxfp8((4096, 1280) if prefill_2d else (4, 4096, 320), dev)
            w["wh"], w["sh"] = _make_mxfp8((32, 5120), dev)
        return w

    w["hc"], w["hc_scale"] = _make_mxfp4((24, 10240), dev)
    w["sink"] = torch.zeros(64, dtype=torch.bfloat16, device=dev)
    w["wqa"], w["sqa"] = _make_mxfp4((1280, 2560), dev)
    w["wkv"], w["skv"] = _make_mxfp4((512, 2560), dev)
    w["woa"], w["soa"] = _make_mxfp4((8192, 2048), dev)
    if desc.mode == "swa" or prefill_2d:
        w["wqb"], w["sqb"] = _make_mxfp4((32768, 640), dev)
        w["wob"], w["sob"] = _make_mxfp4((5120, 4096), dev)
    else:
        w["wqb"], w["sqb"] = _make_mxfp4((2, 32768, 320), dev)
        w["wob"], w["sob"] = _make_mxfp4((8, 5120, 512), dev)
    if desc.mode in ("full", "publish"):
        w["wc"], w["sc"] = _make_mxfp4((512, 2560), dev)
        w["nc"] = torch.ones(512, dtype=torch.bfloat16, device=dev)
        w["wk"], w["sk"] = _make_mxfp4((128, 256), dev)
        w["nk"] = torch.ones(128, dtype=torch.bfloat16, device=dev)
        w["wh"], w["sh"] = _make_mxfp4((32, 2560), dev)
        if desc.mode == "full":
            w["wg"], w["sg"] = _make_mxfp4((512, 2560), dev)
            w["wi"], w["si"] = _make_mxfp4((4096, 640) if prefill_2d else (2, 4096, 320), dev)
        else:
            w["wi"], w["si"] = _make_mxfp4((4096, 640), dev)
    elif desc.mode == "reindex":
        w["wi"], w["si"] = _make_mxfp4((4096, 640) if prefill_2d else (2, 4096, 320), dev)
        w["wh"], w["sh"] = _make_mxfp4((32, 2560), dev)
    return w


def _make_moe_weights(dev: str, *, n_hot: int = 0, rows: int = 4, precision: str = "mxfp4", moe_tp: int = 1):
    from models.deepseek_v4_1_flash.kernels.moe_opt import build_s2_expert_remap_lut

    assert moe_tp in (1, 2, 4), f"unsupported moe_tp={moe_tp}"
    n_local = (96 * moe_tp) + n_hot
    gu_out = 4608 // moe_tp
    dn_blocks = 4 // moe_tp
    w = {
        "base": torch.zeros(24, dtype=torch.float32, device=dev),
        "gain": (torch.ones(3, dtype=torch.float32) * 0.1).to(dev),
        "norm": torch.ones(5120, dtype=torch.bfloat16, device=dev),
        "bias": torch.zeros(384, dtype=torch.float32, device=dev),
    }
    if precision == "nvfp4":
        w["hc"] = torch.zeros((24, 20480), dtype=torch.bfloat16, device=dev)
        w["hc_scale"] = None
        w["router_bf16"] = torch.zeros((384, 5120), dtype=torch.bfloat16, device=dev)
        w["router_shared_gate_up"], w["router_shared_scale"] = _make_nvfp4((4, 5, 288, 512), dev)
        w["shared_down"], w["shared_down_scale"] = _make_nvfp4((5120, 288), dev)
        w["expert_gate_up"], w["expert_gate_up_scale"] = _make_nvfp4((n_local, 5, gu_out, 512), dev)
        w["expert_down"], w["expert_down_scale"] = _make_nvfp4((n_local, dn_blocks, 5120, 288), dev)
    elif precision in ("native", "hybrid4"):
        w["hc"] = torch.zeros((24, 20480), dtype=torch.bfloat16, device=dev)
        w["hc_scale"] = None
        w["router_bf16"] = torch.zeros((384, 5120), dtype=torch.bfloat16, device=dev)
        if precision == "hybrid4":
            w["router_shared_gate_up"], w["router_shared_scale"] = _make_mxfp4((4, 5, 288, 512), dev)
            w["shared_down"], w["shared_down_scale"] = _make_mxfp4((5120, 288), dev)
        else:
            w["router_shared_gate_up"], w["router_shared_scale"] = _make_mxfp8((4, 5, 288, 1024), dev)
            w["shared_down"], w["shared_down_scale"] = _make_mxfp8((5120, 576), dev)
        w["expert_gate_up"], w["expert_gate_up_scale"] = _make_mxfp4((n_local, 5, gu_out, 512), dev)
        w["expert_down"], w["expert_down_scale"] = _make_mxfp4((n_local, dn_blocks, 5120, 288), dev)
    else:
        w["hc"], w["hc_scale"] = _make_mxfp4((24, 10240), dev)
        w["router_shared_gate_up"], w["router_shared_scale"] = _make_mxfp4((4, 5, 384, 512), dev)
        w["shared_down"], w["shared_down_scale"] = _make_mxfp4((5120, 288), dev)
        w["expert_gate_up"], w["expert_gate_up_scale"] = _make_mxfp4((n_local, 5, gu_out, 512), dev)
        w["expert_down"], w["expert_down_scale"] = _make_mxfp4((n_local, dn_blocks, 5120, 288), dev)
    hot_ids = list(range(n_hot))
    lut = (
        torch.from_numpy(
            build_s2_expert_remap_lut(rows, 96, 0, hot_ids, replica_world=4, assign_mode="expert", compact_1d=True)
        ).to(dev)
        if n_hot > 0
        else None
    )
    return w, lut


def _compile_attn_one(attn_fn, li: int, rows: int, main_rows: int, prefix: int, dev: str, *,
                      verify: bool, opt_share: bool, opt_presel: bool, opt_pref: bool, slab: int,
                      precision: str = "mxfp4") -> None:
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer

    t0 = time.perf_counter()
    aw = _make_attn_weights(li, dev, prefill_2d=not verify, precision=precision)
    st = _to_dev(cache_operands(li, prefix, rows, random_history=False), dev)
    asc = {
        "partial": torch.empty((main_rows, 5120), dtype=torch.bfloat16, device=dev),
        "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
    }
    res = torch.zeros((rows, 4, 5120), dtype=torch.bfloat16, device=dev)
    sc = torch.empty_like(res)
    pre = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
    npre = torch.empty_like(pre)
    prev = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=dev)
    ppost = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
    pcomb = torch.zeros((rows, 4, 4), dtype=torch.float32, device=dev)

    a_kw = dict(
        residual=res, incoming_pre=pre, **aw, **st, **asc,
        next_pre=npre, prev_branch=prev, prev_post=ppost, prev_comb=pcomb, residual_out=sc,
        query_start=0, target_verify=verify,
        opt_share_verify_index=opt_share, opt_preselected=opt_presel,
        opt_prefetch_proj=opt_pref, opt_proj_slab=slab,
    )
    attn_fn.compile_and_execute_by_brun((), a_kw, execute=False)
    mode = describe_layer(li).mode
    print(f"[OK] ATTN({precision:6s}) L{li:02d}({mode:7s}) T={rows:3d} m={main_rows:2d} ctx={prefix:6d} presel={int(opt_presel)} pref={int(opt_pref)} slab={slab} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return mode, getattr(attn_fn, "_cache_key", ""), attn_fn._cache_file_path(attn_fn._cache_key)


def _compile_moe_one(moe_fn, rows: int, n_hot: int, dev: str, *, opt_kp_r: bool, opt_tm: bool,
                     precision: str = "mxfp4") -> None:
    t0 = time.perf_counter()
    mw, lut = _make_moe_weights(dev, n_hot=n_hot, rows=rows, precision=precision)
    res = torch.zeros((rows, 4, 5120), dtype=torch.bfloat16, device=dev)
    sc = torch.empty_like(res)
    pre = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
    npre = torch.empty_like(pre)
    valid = torch.ones(rows, dtype=torch.uint8, device=dev)
    msc = {
        "partial": torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
        "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
    }
    if rows >= 16:
        msc["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev)
    prev = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=dev)
    ppost = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
    pcomb = torch.zeros((rows, 4, 4), dtype=torch.float32, device=dev)
    m_kw = dict(
        residual=res, incoming_pre=pre, valid=valid, **mw, **msc,
        next_pre=npre, prev_branch=prev, prev_post=ppost, prev_comb=pcomb, residual_out=sc,
        rank=0, expert_remap_lut=lut,
        opt_k_prefetch_routed=opt_kp_r, opt_tiled_mhc=opt_tm,
    )
    moe_fn.compile_and_execute_by_brun((), m_kw, execute=False)
    print(f"[OK] MOE ({precision:6s}) T={rows:3d} hot={n_hot:2d} kpref_r={int(opt_kp_r)} tmhc={int(opt_tm)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return getattr(moe_fn, "_cache_key", ""), moe_fn._cache_file_path(moe_fn._cache_key)

def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only precompiler for optimized DeepSeek-V4.1-Flash axmodels")
    ap.add_argument("--device", type=int, required=True, help="Clean AX8860 device ordinal for tensor allocation")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Target cache directory")
    ap.add_argument("--tmp-dir", type=Path, required=True, help="Temporary compilation directory")
    ap.add_argument(
        "--shard",
        choices=("attn_t4", "t8", "t32", "aot_full", "moe_tails_pf", "prefill_only", "large_t", "moe_only", "all"),
        default="all",
    )
    ap.add_argument("--precision", choices=("mxfp4", "native"), default="mxfp4")
    ap.add_argument("--slab", type=int, default=256, help="3D projection slab width for opt_prefetch_proj")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Write deterministic AOT manifest.json")
    args = ap.parse_args()

    import torch_axera  # noqa: F401
    import axnn.dsl as ax
    from models.deepseek_v4_1_flash.kernels.attention_opt import (
        attention_opt,
        dsv41_coarse_to_fine_indexer_64k_c4,
    )
    from models.deepseek_v4_1_flash.kernels.dspark_c4 import dsv41_dspark_fused_tail_c4
    from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
    from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt

    _patch_dynamic_ld_compat()
    dev = f"axera:{args.device}"
    torch.axera.set_device(args.device)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    kw = dict(
        run_mode=ax.RunMode.BRUN,
        enable_cache=True,
        check=ax.Check.NO_CHECK,
        cache_path=str(args.cache_dir),
        dump_path=str(args.tmp_dir),
    )
    attn_fn = ax.builder(**kw)(attention_opt.func); attn_fn[4, 4]
    moe_fn = ax.builder(**kw)(moe_opt.func); moe_fn[4, 4]
    c2f_fn = ax.builder(**kw)(dsv41_coarse_to_fine_indexer_64k_c4.func); c2f_fn[4, 4]
    lmh_fn = ax.builder(**kw)(dsv41_final_mhc_lm_head_c4.func); lmh_fn[4, 4]
    dsp_fn = ax.builder(**kw)(dsv41_dspark_fused_tail_c4.func); dsp_fn[4, 4]

    t_all = time.perf_counter()
    prec = args.precision

    if args.shard in ("attn_t4", "all"):
        _compile_attn_one(attn_fn, 0, 4, 4, 4096, dev, verify=True, opt_share=True, opt_presel=False, opt_pref=True, slab=args.slab, precision=prec)
        for ctx in (4096, 16384, 65536, 131072, 262144):
            for li in (2, 4, 20, 24):
                presel = ctx >= 65536 and li in (2, 20, 24)
                _compile_attn_one(attn_fn, li, 4, 4, ctx, dev, verify=True, opt_share=not presel, opt_presel=presel, opt_pref=True, slab=args.slab, precision=prec)
        for ctx in (65536, 131072, 262144):
            n_pages = ctx // 64
            q_i = torch.zeros((4, 128), dtype=torch.bfloat16, device=dev)
            ck = torch.zeros((n_pages, 128), dtype=torch.bfloat16, device=dev)
            fk = torch.zeros((n_pages, 64, 128), dtype=torch.bfloat16, device=dev)
            tp = torch.empty((4, 256), dtype=torch.int32, device=dev)
            tt = torch.empty((4, 512), dtype=torch.int32, device=dev)
            c2f_fn.compile_and_execute_by_brun(
                (), dict(q_idx=q_i, coarse_k=ck, fine_k=fk, top_pages_out=tp, top_tokens_out=tt), execute=False
            )
            print(f"[OK] C2F  T=  4 ctx={ctx:6d}", flush=True)

    if args.shard in ("moe_only", "moe_tails_pf", "all"):
        for nh in (0, 16, 32):
            _compile_moe_one(moe_fn, 4, nh, dev, opt_kp_r=True, opt_tm=True, precision=prec)
            _compile_moe_one(moe_fn, 4, nh, dev, opt_kp_r=False, opt_tm=True, precision=prec)

    if args.shard in ("moe_tails_pf", "all"):
        for rows in (4, 16, 32):
            res = torch.zeros((rows, 4, 5120), dtype=torch.bfloat16, device=dev)
            pre = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
            nw = torch.ones((5120,), dtype=torch.bfloat16, device=dev)
            hw_bf = torch.zeros((32320, 5120), dtype=torch.bfloat16, device=dev)
            mv = torch.empty((rows, 4), dtype=torch.float32, device=dev)
            mi = torch.empty((rows, 4), dtype=torch.int32, device=dev)
            lmh_fn.compile_and_execute_by_brun(
                (), dict(residual=res, incoming_pre=pre, norm_weight=nw, head_weight=hw_bf,
                         head_scale=None, out_logits=None, local_max_val=mv, local_argmax=mi, vocab_offset=0),
                execute=False,
            )
            hw_fp8 = torch.zeros((32320, 5120), dtype=torch.float8_e4m3fn, device=dev)
            hs_e8 = torch.full((32320, 160), 120, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
            tv = torch.empty((rows, 8), dtype=torch.float32, device=dev)
            ti = torch.empty((rows, 8), dtype=torch.int32, device=dev)
            dsp_fn.compile_and_execute_by_brun(
                (), dict(residual_draft=res, incoming_pre=pre, norm_w=nw, head_w=hw_fp8,
                         head_scale=hs_e8, local_top2_val=tv, local_top2_id=ti, vocab_offset=0),
                execute=False,
            )
            print(f"[OK] TAIL LM-Head + DSpark T={rows:2d}", flush=True)

    if args.shard in ("moe_tails_pf", "prefill_only", "all"):
        for ctx in (4096, 16384):
            for li in (0, 2, 4, 20, 24):
                if ctx == 16384 and li == 0:
                    continue
                _compile_attn_one(attn_fn, li, 256, 64, ctx, dev, verify=False, opt_share=False, opt_presel=False, opt_pref=True, slab=args.slab, precision=prec)
        _compile_moe_one(moe_fn, 256, 0, dev, opt_kp_r=False, opt_tm=False, precision=prec)

    if args.shard in ("t8", "all"):
        rows = 8
        _compile_attn_one(attn_fn, 0, rows, rows, 4096, dev, verify=True, opt_share=True, opt_presel=False, opt_pref=True, slab=args.slab, precision=prec)
        for ctx in (4096, 16384, 65536, 131072, 262144):
            for li in (2, 4, 20, 24):
                presel = ctx >= 65536 and li in (2, 20, 24)
                _compile_attn_one(attn_fn, li, rows, rows, ctx, dev, verify=True, opt_share=not presel, opt_presel=presel, opt_pref=True, slab=args.slab, precision=prec)
        for ctx in (65536, 131072, 262144):
            n_pages = ctx // 64
            q_i = torch.zeros((rows, 128), dtype=torch.bfloat16, device=dev)
            ck = torch.zeros((n_pages, 128), dtype=torch.bfloat16, device=dev)
            fk = torch.zeros((n_pages, 64, 128), dtype=torch.bfloat16, device=dev)
            tp = torch.empty((rows, 256), dtype=torch.int32, device=dev)
            tt = torch.empty((rows, 512), dtype=torch.int32, device=dev)
            c2f_fn.compile_and_execute_by_brun(
                (), dict(q_idx=q_i, coarse_k=ck, fine_k=fk, top_pages_out=tp, top_tokens_out=tt), execute=False
            )
            print(f"[OK] C2F  T={rows:3d} ctx={ctx:6d}", flush=True)
        for nh in (0, 16, 32):
            _compile_moe_one(moe_fn, rows, nh, dev, opt_kp_r=True, opt_tm=True, precision=prec)
        res = torch.zeros((rows, 4, 5120), dtype=torch.bfloat16, device=dev)
        pre = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
        nw = torch.ones((5120,), dtype=torch.bfloat16, device=dev)
        hw_bf = torch.zeros((32320, 5120), dtype=torch.bfloat16, device=dev)
        mv = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        mi = torch.empty((rows, 4), dtype=torch.int32, device=dev)
        lmh_fn.compile_and_execute_by_brun(
            (), dict(residual=res, incoming_pre=pre, norm_weight=nw, head_weight=hw_bf,
                     head_scale=None, out_logits=None, local_max_val=mv, local_argmax=mi, vocab_offset=0),
            execute=False,
        )
        hw_fp8 = torch.zeros((32320, 5120), dtype=torch.float8_e4m3fn, device=dev)
        hs_e8 = torch.full((32320, 160), 120, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
        tv = torch.empty((rows, 8), dtype=torch.float32, device=dev)
        ti = torch.empty((rows, 8), dtype=torch.int32, device=dev)
        dsp_fn.compile_and_execute_by_brun(
            (), dict(residual_draft=res, incoming_pre=pre, norm_w=nw, head_w=hw_fp8,
                     head_scale=hs_e8, local_top2_val=tv, local_top2_id=ti, vocab_offset=0),
            execute=False,
        )
        print(f"[OK] TAIL LM-Head + DSpark T={rows:2d}", flush=True)

    if args.shard in ("large_t", "all"):
        for rows in (16, 32):
            _compile_attn_one(attn_fn, 0, rows, rows, 4096, dev, verify=True, opt_share=True, opt_presel=False, opt_pref=True, slab=args.slab, precision=prec)
            for li in (2, 4, 20, 24):
                _compile_attn_one(attn_fn, li, rows, rows, 4096, dev, verify=True, opt_share=True, opt_presel=False, opt_pref=True, slab=args.slab, precision=prec)
            for li in (2, 4, 20, 24):
                presel = li in (2, 20, 24)
                _compile_attn_one(attn_fn, li, rows, rows, 65536, dev, verify=True, opt_share=not presel, opt_presel=presel, opt_pref=True, slab=args.slab, precision=prec)
            q_i = torch.zeros((rows, 128), dtype=torch.bfloat16, device=dev)
            ck = torch.zeros((1024, 128), dtype=torch.bfloat16, device=dev)
            fk = torch.zeros((1024, 64, 128), dtype=torch.bfloat16, device=dev)
            tp = torch.empty((rows, 256), dtype=torch.int32, device=dev)
            tt = torch.empty((rows, 512), dtype=torch.int32, device=dev)
            c2f_fn.compile_and_execute_by_brun(
                (), dict(q_idx=q_i, coarse_k=ck, fine_k=fk, top_pages_out=tp, top_tokens_out=tt), execute=False
            )
            print(f"[OK] C2F  T={rows:3d} ctx= 65536", flush=True)
            for nh in (0, 16, 32):
                _compile_moe_one(moe_fn, rows, nh, dev, opt_kp_r=False, opt_tm=True, precision=prec)

    if args.shard in ("t32", "aot_full"):
        from models.deepseek_v4_1_flash.tools.aot_runtime import AOTManifest

        manifest = AOTManifest(metadata={"precision": prec, "slab": args.slab, "shard": args.shard})
        target_rows = (32,) if args.shard == "t32" else (4, 8, 16, 32)
        for rows in target_rows:
            for nh in (0, 32):
                ck, pth = _compile_moe_one(moe_fn, rows, nh, dev, opt_kp_r=False, opt_tm=False, precision=prec)
                manifest.record(AOTManifest.make_key("moe_opt", precision=prec, rows=rows, n_hot=nh), pth, cache_key=ck)
            for li in (0, 2, 3, 20, 21, 24):
                mode, ck, pth = _compile_attn_one(
                    attn_fn, li, rows, rows, 4096, dev, verify=True, opt_share=True, opt_presel=False,
                    opt_pref=True, slab=args.slab, precision=prec,
                )
                manifest.record(
                    AOTManifest.make_key("attention_opt", precision=prec, rows=rows, mode=mode, context_len=4096, slab=args.slab),
                    pth, cache_key=ck,
                )
            for li in (2, 3, 20, 21, 24):
                presel = li in (2, 20, 24)
                mode, ck, pth = _compile_attn_one(
                    attn_fn, li, rows, rows, 65536, dev, verify=True, opt_share=not presel, opt_presel=presel,
                    opt_pref=True, slab=args.slab, precision=prec,
                )
                manifest.record(
                    AOTManifest.make_key("attention_opt", precision=prec, rows=rows, mode=mode, context_len=65536, c2f=presel, slab=args.slab),
                    pth, cache_key=ck,
                )
            for ctx in (65536, 131072, 262144):
                n_pages = ctx // 64
                q_i = torch.zeros((rows, 128), dtype=torch.bfloat16, device=dev)
                ck_t = torch.zeros((n_pages, 128), dtype=torch.bfloat16, device=dev)
                fk_t = torch.zeros((n_pages, 64, 128), dtype=torch.bfloat16, device=dev)
                tp = torch.empty((rows, 256), dtype=torch.int32, device=dev)
                tt = torch.empty((rows, 512), dtype=torch.int32, device=dev)
                vp = torch.full((rows,), n_pages, dtype=torch.int32, device=dev)
                c2f_fn.compile_and_execute_by_brun(
                    (), dict(q_idx=q_i, coarse_k=ck_t, fine_k=fk_t, top_pages_out=tp, top_tokens_out=tt, valid_pages=vp),
                    execute=False,
                )
                manifest.record(
                    AOTManifest.make_key("c2f_indexer", precision="bf16", rows=rows, context_len=ctx, valid_pages_mask=True),
                    c2f_fn._cache_file_path(c2f_fn._cache_key), cache_key=c2f_fn._cache_key,
                )
            res = torch.zeros((rows, 4, 5120), dtype=torch.bfloat16, device=dev)
            pre = torch.zeros((rows, 4), dtype=torch.float32, device=dev)
            nw = torch.ones((5120,), dtype=torch.bfloat16, device=dev)
            hw_bf = torch.zeros((32320, 5120), dtype=torch.bfloat16, device=dev)
            mv = torch.empty((rows, 4), dtype=torch.float32, device=dev)
            mi = torch.empty((rows, 4), dtype=torch.int32, device=dev)
            lmh_fn.compile_and_execute_by_brun(
                (), dict(residual=res, incoming_pre=pre, norm_weight=nw, head_weight=hw_bf,
                         head_scale=None, out_logits=None, local_max_val=mv, local_argmax=mi, vocab_offset=0),
                execute=False,
            )
            manifest.record(
                AOTManifest.make_key("lm_head", precision="bf16", rows=rows),
                lmh_fn._cache_file_path(lmh_fn._cache_key), cache_key=lmh_fn._cache_key,
            )
            hw_fp8 = torch.zeros((32320, 5120), dtype=torch.float8_e4m3fn, device=dev)
            hs_e8 = torch.full((32320, 160), 120, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
            tv = torch.empty((rows, 8), dtype=torch.float32, device=dev)
            ti = torch.empty((rows, 8), dtype=torch.int32, device=dev)
            dsp_fn.compile_and_execute_by_brun(
                (), dict(residual_draft=res, incoming_pre=pre, norm_w=nw, head_w=hw_fp8,
                         head_scale=hs_e8, local_top2_val=tv, local_top2_id=ti, vocab_offset=0),
                execute=False,
            )
            manifest.record(
                AOTManifest.make_key("dspark_tail", precision="mxfp8", rows=rows),
                dsp_fn._cache_file_path(dsp_fn._cache_key), cache_key=dsp_fn._cache_key,
            )
        out_m = args.manifest_out or (args.cache_dir / f"aot_manifest_{prec}_{args.shard}.json")
        manifest.save(out_m)
        print(f"[OK] Wrote AOT manifest ({len(manifest.entries)} entries) -> {out_m}", flush=True)

    print(f"SHARD {args.shard} ({prec}) COMPLETE in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
