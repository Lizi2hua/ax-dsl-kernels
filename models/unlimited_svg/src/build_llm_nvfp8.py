#!/usr/bin/env python3
"""Compile 4-core NVFP8 (E4M3 + per-32 E4M3 + FP32 scale2) Unlimited-SVG LLM kernels for AX8860."""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import axnn.dsl as ax  # noqa: E402
from unlimited_svg_text_kernel import (  # noqa: E402
    create_unlimited_svg_kernel,
    enable_nonzero_padding,
    prefixed_group_arguments,
)

H = 1280
HQ = 12
KVH = 12
HD = 128
I_DENSE = 6912
MI = 896
SI = 1792
E = 64
TOPK_EXPERTS = 6
MOE_LAYERS = 11
VOCAB = 129280
ROPE_THETA = 10000.0
MAX_CTX = 32768
HEAD_ROWS_PREFILL = 16
HEAD_ROWS_DECODE = 1


def rope_tables(rows: int):
    inv = ROPE_THETA ** (-torch.arange(0, HD, 2, dtype=torch.float32) / HD)
    ang = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def nv8_dummy(shape):
    assert shape[-1] % 32 == 0
    w = torch.zeros(shape, dtype=torch.float8_e4m3fn)
    s = torch.ones((*shape[:-1], shape[-1] // 32), dtype=torch.float32).to(torch.float8_e4m3fn)
    s2 = torch.ones((1,), dtype=torch.float32)
    return w, s, s2


def attn_weights_nv8():
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.float32),
        "w_norm_q": torch.full((HD,), 1.0 / math.sqrt(HD), dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.float32),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name], w["w_scale2_" + name] = nv8_dummy((n, k))
    return w


def dense_weights_nv8():
    w1, s1, s2_1 = nv8_dummy((I_DENSE, H))
    w2, s2, s2_2 = nv8_dummy((I_DENSE, H))
    w3, s3, s2_3 = nv8_dummy((H, I_DENSE))
    return {
        "w_norm": torch.ones(H, dtype=torch.float32),
        "w1": w1, "w_scale1": s1, "w_scale2_1": s2_1,
        "w2": w2, "w_scale2": s2, "w_scale2_2": s2_2,
        "w3": w3, "w_scale3": s3, "w_scale2_3": s2_3,
    }


def moe_weights_nv8():
    w_sg, s_sg, s2_sg = nv8_dummy((SI, H))
    w_su, s_su, s2_su = nv8_dummy((SI, H))
    w_sd, s_sd, s2_sd = nv8_dummy((H, SI))
    w_g, s_g, _ = nv8_dummy((E, 2 * MI, H))
    w_d, s_d, _ = nv8_dummy((E, H, MI))
    return {
        "input_norm_w": torch.ones(H, dtype=torch.float32),
        "add_residual": True,
        "norm_eps": 1e-6,
        "top_k": TOPK_EXPERTS,
        "num_experts": E,
        "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
        "w_shared_expert_mlp_gate": w_sg, "w_scale_shared_expert_mlp_gate": s_sg, "w_scale2_shared_expert_mlp_gate": s2_sg,
        "w_shared_expert_mlp_up": w_su, "w_scale_shared_expert_mlp_up": s_su, "w_scale2_shared_expert_mlp_up": s2_su,
        "w_shared_expert_mlp_down": w_sd, "w_scale_shared_expert_mlp_down": s_sd, "w_scale2_shared_expert_mlp_down": s2_sd,
        "w_gate": w_g, "w_scale_gate": s_g, "w_scale2_gate": torch.ones((E, 2), dtype=torch.float32),
        "w_down": w_d, "w_scale_down": s_d, "w_scale2_down": torch.ones((E,), dtype=torch.float32),
    }


def head_weights_nv8():
    hw, hs, hs2 = nv8_dummy((VOCAB, H))
    return {
        "head_norm": torch.ones(H, dtype=torch.float32),
        "head_w": hw,
        "head_s": hs,
        "head_s2": hs2,
    }


def make_layouts_nv8(moe_groups: int, pages: int):
    kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
    layouts = []
    tensors = {}
    lay0, w0 = prefixed_group_arguments([(kv_dummy, attn_weights_nv8(), dense_weights_nv8())], "mlp", prefix="g0_")
    w0["g0_kv0"] = torch.zeros((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
    layouts.append(lay0)
    tensors.update(w0)
    for gi in range(1, moe_groups + 1):
        lay, w = prefixed_group_arguments([(kv_dummy, attn_weights_nv8(), moe_weights_nv8())], "moe", prefix=f"g{gi}_")
        w[f"g{gi}_kv0"] = torch.zeros((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
        layouts.append(lay)
        tensors.update(w)
    return tuple(layouts), tensors


def build_text(out: Path, rows: int, pages: int):
    os.environ["USVG_SKIP_UNUSED_HEAD_POST"] = "1"
    os.environ["USVG_INLINE_ARGMAX"] = "1" if rows == 1 else "0"
    moe_groups = MOE_LAYERS if rows == 1 else 1
    lay, bank_weights = make_layouts_nv8(moe_groups, pages)
    weights = dict(head_weights_nv8())
    weights.update(bank_weights)
    cos, sin = rope_tables(MAX_CTX)
    if rows > 256:
        enable_nonzero_padding()
    hr = HEAD_ROWS_PREFILL if rows != 1 else HEAD_ROWS_DECODE
    tag = f"prefill{rows}" if rows != 1 else "decode1"
    cache_dir = out / f"cache_nv8_{tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel = create_unlimited_svg_kernel(
        sorted(weights.keys()),
        wrapper_dir=cache_dir,
        func_name=f"forward_unlimited_svg_nv8_{tag}",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / f"artifacts_nv8_{tag}",
    )
    x = torch.zeros((rows, H), dtype=torch.bfloat16)
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32) if rows != 1 else None
    head_rows = torch.arange(rows - hr, rows, dtype=torch.int32) if rows > hr else torch.arange(hr, dtype=torch.int32)
    head_run = torch.tensor([1], dtype=torch.int32)
    layer0_run = torch.tensor([1], dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    head_topk_v = torch.empty((1, 4096), dtype=torch.float32)
    head_topk_i = torch.empty((1, 4096), dtype=torch.int32)
    head_vmax = torch.empty((1,), dtype=torch.float32)
    head_sumexp = torch.empty((1,), dtype=torch.float32)

    print(f"[llm_nvfp8/{tag}] compiling rows={rows} dense=1 moe={moe_groups} pages={pages} inputs={len(weights)} ...", flush=True)
    t0 = time.perf_counter()
    compiled = Path(kernel[4, 4].compile(
        x, pos, indptr, indices, last, loc, output,
        head_x, head_rows, head_run, layer0_run, head_logits, head_ids,
        head_topk_v, head_topk_i, head_vmax, head_sumexp,
        cos, sin, lay, vt,
        **weights,
    ))
    dt = time.perf_counter() - t0
    dst = out / f"unlimited_svg_{tag}.axmodel"
    shutil.copyfile(compiled, dst)
    print(f"[llm_nvfp8/{tag}] DONE {dt:.1f}s -> {dst} ({dst.stat().st_size} bytes)", flush=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--targets", nargs="+", default=["prefill64", "prefill256", "prefill1024", "decode1"])
    ap.add_argument("--context-pages", type=int, default=128)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pages = args.context_pages + 4  # 132 pages = 32768 + 1024
    rows_map = {"prefill64": 64, "prefill256": 256, "prefill1024": 1024, "decode1": 1}
    for t in args.targets:
        build_text(args.out, rows_map[t], pages)


if __name__ == "__main__":
    main()
