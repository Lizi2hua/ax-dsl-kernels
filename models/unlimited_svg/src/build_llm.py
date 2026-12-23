"""Build and cmodel-verify AX8860 4-core LLM kernels for Unlimited-SVG.

Usage:
  python build_llm.py <out_dir> --target verify-small
  python build_llm.py <out_dir> --target decode --compile-only
  python build_llm.py <out_dir> --target prefill --compile-only
  python build_llm.py <out_dir> --target all --compile-only
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import axnn.dsl as ax  # noqa: E402
from sgl_kernel_axera.quantization import quantize_nvfp4  # noqa: E402
from unlimited_svg_text_kernel import (  # noqa: E402
    TOPK as CHUNK_TOP,
    TOPK_CHUNKS as CHUNK_N,
    create_unlimited_svg_kernel,
    enable_nonzero_padding,
    prefixed_group_arguments,
)

# Exact Unlimited-SVG geometry (10 real heads zero-padded to 12 for 4-core sharding)
H = 1280
HQ_REAL = 10
KVH_REAL = 10
HQ = 12
KVH = 12
HD = 128
I_DENSE_REAL = 6848
I_DENSE = 6912  # zero-padded +64 so 1728/core has even NVFP4 scale groups
E = 64
MI = 896
SI = 1792  # 2 shared experts * 896
TOPK_EXPERTS = 6
VOCAB = 129280
ROPE_THETA = 10000.0
MAX_CTX = 32768
DEFAULT_CONTEXT_PAGES = 128  # 128 * 256 = 32768
HEADROOM_PAGES = 4           # 4 * 256 = 1024 prefill rows
HEAD_ROWS_PREFILL = 16
HEAD_ROWS_DECODE = 1
MOE_LAYERS = 11
ROT = HD

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def rope_tables(rows: int):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    ang = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def nv_random(n: int, k: int, rng: torch.Generator):
    q = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.randint(120, 126, (n, k // 16), generator=rng, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return q, s


def nv_from_f32(w_f32: torch.Tensor):
    q, s, gs = quantize_nvfp4(w_f32.contiguous())
    return q.contiguous(), s.contiguous(), torch.tensor([float(gs.item())], dtype=torch.float32)


def dequant_nvfp4(q: torch.Tensor, s: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    qu = q.view(torch.uint8)
    n, k2 = qu.shape
    k = k2 * 2
    codes = torch.empty((n, k), dtype=torch.long)
    codes[:, 0::2] = (qu & 0x0F).long()
    codes[:, 1::2] = (qu >> 4).long()
    vals = E2M1_LUT[codes].reshape(n, k // 16, 16)
    sf = s.to(torch.float32) * gs.to(torch.float32).reshape(-1, 1)
    return (vals * sf.unsqueeze(-1)).reshape(n, k)


def attn_weights_random(rng: torch.Generator):
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.float32),
        "w_norm_q": torch.full((HD,), 1.0 / math.sqrt(HD), dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.float32),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name] = nv_random(n, k, rng)
        w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
        w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def dense_weights_random(rng: torch.Generator):
    w = {
        "w_norm": torch.ones(H, dtype=torch.float32),
        "input_permutation": torch.zeros(1, dtype=torch.int32),
    }
    for idx, (n, k) in ((1, (I_DENSE, H)), (2, (I_DENSE, H)), (3, (H, I_DENSE))):
        q, s = nv_random(n, k, rng)
        w[f"w{idx}"] = q
        w[f"w_scale{idx}"] = s
        w[f"w_scale2_{idx}"] = torch.ones(1, dtype=torch.float32)
        w[f"w_zp_scale{idx}"] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def moe_weights_random(rng: torch.Generator):
    w = {
        "input_norm_w": torch.ones(H, dtype=torch.float32),
        "add_residual": True,
        "shared_expert_gate": None,
        "norm_eps": 1e-6,
        "top_k": TOPK_EXPERTS,
        "num_experts": E,
        "norm_topk_prob": False,
        "fused_gate_up": True,
        "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
        "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
        "w_scale2_route": torch.ones(1, dtype=torch.float32),
    }
    # Ungated 2x shared expert (intermediate = 1792)
    for name, (n, k) in (("gate", (SI, H)), ("up", (SI, H)), ("down", (H, SI))):
        q, s = nv_random(n, k, rng)
        w[f"w_shared_expert_mlp_{name}"] = q
        w[f"w_scale_shared_expert_mlp_{name}"] = s
        w[f"w_scale2_shared_expert_mlp_{name}"] = torch.ones(1, dtype=torch.float32)
    # Routed experts (E=64, MI=896)
    q, s = nv_random(E * 2 * MI, H, rng)
    q = q.reshape(E, 2 * MI, H // 2)
    s = s.reshape(E, 2 * MI, H // 16)
    s2 = torch.ones(E, 2, dtype=torch.float32)
    w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"] = q, s, s2
    w["w_up"], w["w_scale_up"], w["w_scale2_up"] = q, s, s2
    q, s = nv_random(E * H, MI, rng)
    w["w_down"] = q.reshape(E, H, MI // 2)
    w["w_scale_down"] = s.reshape(E, H, MI // 16)
    w["w_scale2_down"] = torch.ones(E, dtype=torch.float32)
    return w


def head_weights_random(rng: torch.Generator):
    q, s = nv_random(VOCAB, H, rng)
    return {
        "head_norm": torch.ones(H, dtype=torch.float32),
        "head_w": q,
        "head_s": s,
        "head_s2": torch.ones(1, dtype=torch.float32),
    }


def make_layouts_random(moe_groups: int, pages: int, rng: torch.Generator):
    kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
    layouts = []
    tensors = {}
    # Group 0: 1 dense layer (layer 0)
    lay0, w0 = prefixed_group_arguments([(kv_dummy, attn_weights_random(rng), dense_weights_random(rng))], "mlp", prefix="g0_")
    w0["g0_kv0"] = torch.zeros((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
    layouts.append(lay0)
    tensors.update(w0)
    # Groups g1..g<moe_groups>: 1 MoE layer per group (zero-offset page-aligned banks shared with prefill!)
    for gi in range(1, moe_groups + 1):
        lay, w = prefixed_group_arguments([(kv_dummy, attn_weights_random(rng), moe_weights_random(rng))], "moe", prefix=f"g{gi}_")
        w[f"g{gi}_kv0"] = torch.zeros((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
        layouts.append(lay)
        tensors.update(w)
    return tuple(layouts), tensors


def build_text(out: Path, rows: int, pages: int, compile_only: bool, moe_layers: int = MOE_LAYERS):
    rng = torch.Generator().manual_seed(20261217)
    moe_groups = moe_layers if rows == 1 else 1
    lay, bank_weights = make_layouts_random(moe_groups, pages, rng)
    weights = dict(head_weights_random(rng))
    weights.update(bank_weights)
    cos, sin = rope_tables(MAX_CTX)
    if rows > 256:
        enable_nonzero_padding()
    hr = HEAD_ROWS_PREFILL if rows != 1 else HEAD_ROWS_DECODE
    tag = f"prefill{rows}" if rows != 1 else "decode1"
    cache_dir = out / f"cache_{tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel = create_unlimited_svg_kernel(
        sorted(weights.keys()),
        wrapper_dir=cache_dir,
        func_name=f"forward_unlimited_svg_{tag}",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / f"artifacts_{tag}",
    )
    x = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    vt = torch.tensor([rows], dtype=torch.int32) if rows != 1 else None
    head_rows = (
        torch.arange(rows - hr, rows, dtype=torch.int32)
        if rows > hr
        else torch.arange(hr, dtype=torch.int32)
    )
    head_run = torch.ones((1,), dtype=torch.int32)
    layer0_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    topk_v = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    sumexp = torch.empty((1,), dtype=torch.float32)

    t0 = time.time()
    print(
        f"[llm/{tag}] compiling rows={rows} dense=1 moe={moe_layers} pages={pages} "
        f"vocab={VOCAB} head_rows={hr} ...",
        flush=True,
    )
    args = (
        x, pos, indptr, indices, last, loc, output,
        head_x, head_rows, head_run, layer0_run, head_logits, head_ids,
        topk_v, topk_i, vmax, sumexp, cos, sin, lay, vt,
    )
    if compile_only:
        compiled = Path(kernel[4, 4].compile(*args, **weights))
    else:
        kernel[4, 4](*args, **weights)
        cands = sorted(cache_dir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
        compiled = cands[-1]
    dest = out / f"unlimited_svg_{tag}.axmodel"
    shutil.copyfile(compiled, dest)
    print(f"[llm/{tag}] DONE {time.time() - t0:.1f}s -> {dest} ({dest.stat().st_size} bytes)", flush=True)


# ---------- PyTorch Reference for cmodel Verification ----------
def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)) * w.float()


def _rope_neox_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, NH, HD], cos/sin: [T, HD/2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def verify_small(out: Path):
    """Run 1 dense layer + 1 MoE layer on ax8860_cmodel (prefill 256 -> decode 1) vs PyTorch ref."""
    rng = torch.Generator().manual_seed(42)
    pages = 4
    kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)

    def make_attn_real():
        # Create real 10-head weights, zero-pad to 12 heads!
        w = {
            "w_norm_attn": (1.0 + 0.05 * torch.randn(H, generator=rng)).float(),
            "w_norm_q": torch.full((HD,), 1.0 / math.sqrt(HD), dtype=torch.float32),
            "w_norm_k": torch.ones(HD, dtype=torch.float32),
        }
        ref = {"norm": w["w_norm_attn"]}
        for name, (nr, kr, npad, kpad) in (
            ("q", (HQ_REAL * HD, H, HQ * HD, H)),
            ("k", (KVH_REAL * HD, H, KVH * HD, H)),
            ("v", (KVH_REAL * HD, H, KVH * HD, H)),
            ("o", (H, HQ_REAL * HD, H, HQ * HD)),
        ):
            mat = torch.zeros((npad, kpad), dtype=torch.float32)
            mat[:nr, :kr] = torch.randn(nr, kr, generator=rng) * (0.04)
            q, s, gs = nv_from_f32(mat)
            w["w_" + name] = q
            w["w_scale_" + name] = s
            w["w_scale2_" + name] = gs
            w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
            ref[name] = dequant_nvfp4(q, s, gs)[:nr, :kr]
        return w, ref

    def make_dense_real():
        w = {
            "w_norm": (1.0 + 0.05 * torch.randn(H, generator=rng)).float(),
            "input_permutation": torch.zeros(1, dtype=torch.int32),
        }
        ref = {"norm": w["w_norm"]}
        for idx, name, (nr, kr, npad, kpad) in (
            (1, "gate", (I_DENSE_REAL, H, I_DENSE, H)),
            (2, "up", (I_DENSE_REAL, H, I_DENSE, H)),
            (3, "down", (H, I_DENSE_REAL, H, I_DENSE)),
        ):
            mat = torch.zeros((npad, kpad), dtype=torch.float32)
            mat[:nr, :kr] = torch.randn(nr, kr, generator=rng) * 0.03
            q, s, gs = nv_from_f32(mat)
            w[f"w{idx}"] = q
            w[f"w_scale{idx}"] = s
            w[f"w_scale2_{idx}"] = gs
            w[f"w_zp_scale{idx}"] = torch.zeros(1, dtype=torch.bfloat16)
            ref[name] = dequant_nvfp4(q, s, gs)[:nr, :kr]
        return w, ref

    def make_moe_real():
        w_route = (torch.randn(E, H, generator=rng) * 0.1).bfloat16()
        w = {
            "input_norm_w": (1.0 + 0.05 * torch.randn(H, generator=rng)).float(),
            "add_residual": True,
            "shared_expert_gate": None,
            "norm_eps": 1e-6,
            "top_k": TOPK_EXPERTS,
            "num_experts": E,
            "norm_topk_prob": False,
            "fused_gate_up": True,
            "w_route": w_route,
            "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
            "w_scale2_route": torch.ones(1, dtype=torch.float32),
        }
        ref = {"norm": w["input_norm_w"], "route": w_route.float(), "sh": {}, "exp_g": [], "exp_u": [], "exp_d": []}
        for name, (n, k) in (("gate", (SI, H)), ("up", (SI, H)), ("down", (H, SI))):
            mat = torch.randn(n, k, generator=rng) * 0.03
            q, s, gs = nv_from_f32(mat)
            w[f"w_shared_expert_mlp_{name}"] = q
            w[f"w_scale_shared_expert_mlp_{name}"] = s
            w[f"w_scale2_shared_expert_mlp_{name}"] = gs
            ref["sh"][name] = dequant_nvfp4(q, s, gs)
        q_gu = torch.empty((E, 2 * MI, H // 2), dtype=torch.float4_e2m1fn_x2)
        s_gu = torch.empty((E, 2 * MI, H // 16), dtype=torch.float8_e4m3fn)
        gs_gu = torch.empty((E, 2), dtype=torch.float32)
        q_dn = torch.empty((E, H, MI // 2), dtype=torch.float4_e2m1fn_x2)
        s_dn = torch.empty((E, H, MI // 16), dtype=torch.float8_e4m3fn)
        gs_dn = torch.empty((E,), dtype=torch.float32)
        for e in range(E):
            mg = torch.randn(MI, H, generator=rng) * 0.03
            mu = torch.randn(MI, H, generator=rng) * 0.03
            md = torch.randn(H, MI, generator=rng) * 0.03
            qg, sg, gsg = nv_from_f32(mg)
            qu, su, gsu = nv_from_f32(mu)
            qd, sd, gsd = nv_from_f32(md)
            q_gu[e, :MI] = qg
            q_gu[e, MI:] = qu
            s_gu[e, :MI] = sg
            s_gu[e, MI:] = su
            gs_gu[e, 0] = gsg[0]
            gs_gu[e, 1] = gsu[0]
            q_dn[e] = qd
            s_dn[e] = sd
            gs_dn[e] = gsd[0]
            ref["exp_g"].append(dequant_nvfp4(qg, sg, gsg))
            ref["exp_u"].append(dequant_nvfp4(qu, su, gsu))
            ref["exp_d"].append(dequant_nvfp4(qd, sd, gsd))
        w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"] = q_gu, s_gu, gs_gu
        w["w_up"], w["w_scale_up"], w["w_scale2_up"] = q_gu, s_gu, gs_gu
        w["w_down"], w["w_scale_down"], w["w_scale2_down"] = q_dn, s_dn, gs_dn
        return w, ref

    a0, ref_a0 = make_attn_real()
    d0, ref_d0 = make_dense_real()
    a1, ref_a1 = make_attn_real()
    m1, ref_m1 = make_moe_real()

    # Head weights
    h_norm = (1.0 + 0.05 * torch.randn(H, generator=rng)).float()
    h_mat = torch.randn(VOCAB, H, generator=rng) * 0.03
    hq, hs, hgs = nv_from_f32(h_mat)
    ref_head = dequant_nvfp4(hq, hs, hgs)

    lay0, w0 = prefixed_group_arguments([(kv_dummy, a0, d0)], "mlp", prefix="g0_")
    lay1, w1 = prefixed_group_arguments([(kv_dummy, a1, m1)], "moe", prefix="g1_")
    kv0 = torch.zeros((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
    kv1 = torch.zeros((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
    w0["g0_kv0"] = kv0
    w1["g1_kv0"] = kv1
    weights = {"head_norm": h_norm, "head_w": hq, "head_s": hs, "head_s2": hgs, **w0, **w1}
    cos, sin = rope_tables(MAX_CTX)

    # ---- Test 1: Prefill 256 rows (valid_tokens = 12) ----
    n_valid = 12
    x_pre = torch.zeros((256, H), dtype=torch.bfloat16)
    x_pre[:n_valid] = (torch.randn(n_valid, H, generator=rng) * 0.3).bfloat16()
    x_pre_orig = x_pre[:n_valid].clone()
    out_pre = torch.zeros_like(x_pre)
    pos_pre = torch.arange(256, dtype=torch.int32)
    indptr_pre = torch.tensor([0, 0], dtype=torch.int32)
    indices_pre = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    last_pre = torch.tensor([n_valid], dtype=torch.int32)
    loc_pre = torch.tensor([0, 0], dtype=torch.int32)
    vt_pre = torch.tensor([n_valid], dtype=torch.int32)
    hr_pre = torch.arange(HEAD_ROWS_PREFILL, dtype=torch.int32)
    head_run = torch.ones((1,), dtype=torch.int32)
    layer0_run = torch.ones((1,), dtype=torch.int32)
    head_x_pre = torch.zeros((HEAD_ROWS_PREFILL, H), dtype=torch.bfloat16)
    head_logits_pre = torch.zeros((HEAD_ROWS_PREFILL, VOCAB), dtype=torch.float32)
    head_ids_pre = torch.zeros((HEAD_ROWS_PREFILL,), dtype=torch.int32)
    topk_v = torch.zeros((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.zeros((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.zeros((1,), dtype=torch.float32)
    sumexp = torch.zeros((1,), dtype=torch.float32)

    k_pre = create_unlimited_svg_kernel(
        sorted(weights.keys()),
        wrapper_dir=out / "verify_pre256",
        func_name="verify_unlimited_svg_pre256",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=out / "verify_pre256",
        dump_path=out / "verify_pre256_art",
    )
    print("[verify] running prefill256 on ax8860_cmodel ...", flush=True)
    k_pre[4, 4](
        x_pre, pos_pre, indptr_pre, indices_pre, last_pre, loc_pre, out_pre,
        head_x_pre, hr_pre, head_run, layer0_run, head_logits_pre, head_ids_pre,
        topk_v, topk_i, vmax, sumexp, cos, sin, (lay0, lay1), vt_pre,
        **weights,
    )

    # ---- Test 2: Decode 1 row at pos = n_valid (using KV written by prefill!) ----
    x_dec = (torch.randn(1, H, generator=rng) * 0.3).bfloat16()
    x_dec_orig = x_dec.clone()
    out_dec = torch.zeros_like(x_dec)
    pos_dec = torch.tensor([n_valid], dtype=torch.int32)
    indptr_dec = torch.tensor([0, 1], dtype=torch.int32)
    indices_dec = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    last_dec = torch.tensor([n_valid], dtype=torch.int32)
    loc_dec = torch.tensor([0, n_valid], dtype=torch.int32)
    hr_dec = torch.zeros((1,), dtype=torch.int32)
    head_x_dec = torch.zeros((1, H), dtype=torch.bfloat16)
    head_logits_dec = torch.zeros((1, VOCAB), dtype=torch.float32)
    head_ids_dec = torch.zeros((1,), dtype=torch.int32)

    k_dec = create_unlimited_svg_kernel(
        sorted(weights.keys()),
        wrapper_dir=out / "verify_dec1",
        func_name="verify_unlimited_svg_dec1",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=out / "verify_dec1",
        dump_path=out / "verify_dec1_art",
    )
    print("[verify] running decode1 on ax8860_cmodel ...", flush=True)
    k_dec[4, 4](
        x_dec, pos_dec, indptr_dec, indices_dec, last_dec, loc_dec, out_dec,
        head_x_dec, hr_dec, head_run, layer0_run, head_logits_dec, head_ids_dec,
        topk_v, topk_i, vmax, sumexp, cos, sin, (lay0, lay1), None,
        **weights,
    )

    # ---- Pure PyTorch Reference (10 real heads, exact DeepSeek-V2 math) ----
    x_all = torch.cat([x_pre_orig, x_dec_orig], dim=0).float()  # [13, H]
    T = x_all.shape[0]
    c_t, s_t = cos[:T], sin[:T]

    def run_attn_ref(inp, ra):
        xn = _rmsnorm_ref(inp, ra["norm"])
        q = (xn @ ra["q"].T).view(T, HQ_REAL, HD)
        k = (xn @ ra["k"].T).view(T, KVH_REAL, HD)
        v = (xn @ ra["v"].T).view(T, KVH_REAL, HD)
        q = _rope_neox_ref(q, c_t, s_t)
        k = _rope_neox_ref(k, c_t, s_t)
        # causal sdpa
        qh, kh, vh = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(HD)
        mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
        attn = torch.softmax(scores + mask, dim=-1)
        ctx = torch.matmul(attn, vh).transpose(0, 1).reshape(T, HQ_REAL * HD)
        return inp + ctx @ ra["o"].T

    # Layer 0: Dense
    h0 = run_attn_ref(x_all, ref_a0)
    h0n = _rmsnorm_ref(h0, ref_d0["norm"])
    mlp0 = (F.silu(h0n @ ref_d0["gate"].T) * (h0n @ ref_d0["up"].T)) @ ref_d0["down"].T
    h0 = h0 + mlp0

    # Layer 1: MoE (softmax -> top6 NO renorm + ungated shared expert)
    h1 = run_attn_ref(h0, ref_a1)
    h1n = _rmsnorm_ref(h1, ref_m1["norm"])
    sh_out = (F.silu(h1n @ ref_m1["sh"]["gate"].T) * (h1n @ ref_m1["sh"]["up"].T)) @ ref_m1["sh"]["down"].T
    r_probs = torch.softmax(h1n @ ref_m1["route"].T, dim=-1)
    top_w, top_i = torch.topk(r_probs, k=TOPK_EXPERTS, dim=-1)
    moe_out = torch.zeros_like(h1n)
    for t in range(T):
        for k_idx in range(TOPK_EXPERTS):
            eid = int(top_i[t, k_idx].item())
            ew = top_w[t, k_idx]
            eo = (F.silu(h1n[t] @ ref_m1["exp_g"][eid].T) * (h1n[t] @ ref_m1["exp_u"][eid].T)) @ ref_m1["exp_d"][eid].T
            moe_out[t] += ew * eo
    h1 = h1 + sh_out + moe_out

    ref_logits_all = _rmsnorm_ref(h1, h_norm) @ ref_head.T

    def report(label, got, exp):
        g, e = got.float().reshape(-1), exp.float().reshape(-1)
        cos_sim = F.cosine_similarity(g.unsqueeze(0), e.unsqueeze(0)).item()
        max_abs = (g - e).abs().max().item()
        rel_l2 = (g - e).norm().item() / max(e.norm().item(), 1e-12)
        print(f"[verify] {label:25s}: cos={cos_sim:.6f} rel_l2={rel_l2:.5f} max_abs={max_abs:.5f}", flush=True)
        return cos_sim

    c_pre_h = report("prefill hidden[0..11]", out_pre[:n_valid], h1[:n_valid])
    c_pre_l = report("prefill logits[11]", head_logits_pre[n_valid - 1], ref_logits_all[n_valid - 1])
    c_dec_h = report("decode hidden[12]", out_dec[0], h1[n_valid])
    c_dec_l = report("decode logits[12]", head_logits_dec[0], ref_logits_all[n_valid])

    pre_top1_got = int(head_ids_pre[n_valid - 1].item())
    pre_top1_ref = int(ref_logits_all[n_valid - 1].argmax().item())
    dec_top1_got = int(head_ids_dec[0].item())
    dec_top1_ref = int(ref_logits_all[n_valid].argmax().item())
    print(f"[verify] prefill top1: got={pre_top1_got} ref={pre_top1_ref} match={pre_top1_got == pre_top1_ref}")
    print(f"[verify] decode  top1: got={dec_top1_got} ref={dec_top1_ref} match={dec_top1_got == dec_top1_ref}")
    assert c_pre_h > 0.995 and c_pre_l > 0.995 and c_dec_h > 0.995 and c_dec_l > 0.995, "cmodel mismatch!"
    assert pre_top1_got == pre_top1_ref and dec_top1_got == dec_top1_ref, "argmax mismatch!"
    print("[verify] ALL CMODEL CHECKS PASSED!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--target", choices=("verify-small", "decode", "prefill", "all"), default="all")
    ap.add_argument("--context-pages", type=int, default=DEFAULT_CONTEXT_PAGES)
    ap.add_argument("--prefill-rows", type=int, default=1024)
    ap.add_argument("--compile-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    pages = a.context_pages + HEADROOM_PAGES
    if a.target == "verify-small":
        verify_small(a.out)
        return
    if a.target in ("decode", "all"):
        build_text(a.out, 1, pages, a.compile_only)
    if a.target in ("prefill", "all"):
        build_text(a.out, a.prefill_rows, pages, a.compile_only)


if __name__ == "__main__":
    main()
