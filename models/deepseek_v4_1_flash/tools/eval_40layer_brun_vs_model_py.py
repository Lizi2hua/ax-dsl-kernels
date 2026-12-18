#!/usr/bin/env python3
"""40-Layer Layer-by-Layer + Final 129,280-Vocab Logits Real-Silicon (BRUN) Accuracy Audit
against official DeepSeek-V4.1-Flash `inference/model.py` (Native FP8/BF16/FP4 checkpoint).

Strictly read-only on `--checkpoint`. Runs all 40 layers (L00..L39) Attention + 4-rank EP MoE
(with optional S2-32 1D LUT hot-expert replication) and final TP4 BF16 LM-Head on real AX8860
silicon (BRUN), comparing every layer output and final 129,280-vocab logits against the exact
official `model.py` CPU reference.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
import axnn.dsl as ax


def _patch_dynamic_ld_compat() -> None:
    orig = ax.dsl.dynamic_ld

    def _compat(x, index, shape=None, dim=(0,), r=None, output_shape=None, **kw):
        if shape is None:
            out_sh = tuple(r.shape) if r is not None else tuple(output_shape)
            shape = ax.dsl.from_numpy(np.array([out_sh[d] for d in dim], dtype=np.int32))
        return orig(x, index, shape, dim=dim, output_shape=output_shape, r=r, **kw)

    _compat.__module__ = getattr(orig, "__module__", "axnn.dsl.api.lang.dynamic_ld")
    ax.dsl.dynamic_ld = _compat


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double().reshape(-1), b.double().reshape(-1)
    denom = a64.norm() * b64.norm()
    return float((torch.dot(a64, b64) / denom).item()) if denom > 0 else 0.0


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).bfloat16()


def hc_pre(h: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return (h.float() * pre.float().unsqueeze(-1)).sum(dim=1).bfloat16()


def hc_post(branch: torch.Tensor, h: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    mixed = torch.einsum("sji,sjd->sid", comb.float(), h.float())
    return (mixed + post.float().unsqueeze(-1) * branch.float().unsqueeze(1)).bfloat16()


def hc_mixes(h: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
    flat = h.reshape(h.shape[0], -1).float()
    rsqrt = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-20)
    mix = (flat @ hc_fn.float().T) * rsqrt
    pre = torch.sigmoid(mix[:, :4] * hc_scale[0] + hc_base[:4]) + 1e-6
    post = 2.0 * torch.sigmoid(mix[:, 4:8] * hc_scale[1] + hc_base[4:8])
    comb = F.softmax(mix[:, 8:].reshape(-1, 4, 4) * hc_scale[2] + hc_base[8:].reshape(1, 4, 4), dim=-1) + 1e-6
    for i in range(20):
        if i:
            comb = comb / (comb.sum(dim=-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
    return pre, post, comb


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    xf = x.float()
    x1, x2 = xf[..., ::2], xf[..., 1::2]
    if inverse:
        y1 = x1 * cos + x2 * sin
        y2 = -x1 * sin + x2 * cos
    else:
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).reshape_as(x).to(x.dtype)


def fp4_act_quant_e4m3(x: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """Exact model.py act_quant(kv, fp8/fp4 block=16) roundtrip."""
    orig = x.shape
    b = x.float().reshape(-1, group_size)
    amax = b.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(min=1e-12).to(torch.float8_e4m3fn).float()
    q = (b / scale).clamp(-6.0, 6.0)
    ax_v = q.abs()
    levels = torch.where(
        ax_v <= 0.25, torch.zeros_like(ax_v),
        torch.where(ax_v < 0.75, torch.full_like(ax_v, 0.5),
        torch.where(ax_v <= 1.25, torch.full_like(ax_v, 1.0),
        torch.where(ax_v < 1.75, torch.full_like(ax_v, 1.5),
        torch.where(ax_v <= 2.5, torch.full_like(ax_v, 2.0),
        torch.where(ax_v < 3.5, torch.full_like(ax_v, 3.0),
        torch.where(ax_v <= 5.0, torch.full_like(ax_v, 4.0), torch.full_like(ax_v, 6.0)))))))
    )
    return (torch.copysign(levels, q) * scale).reshape(orig).bfloat16()


_E2M1_LEVELS = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def unpack_mxfp4(w_i8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
    bits = w_i8.view(torch.uint8)
    lo = _E2M1_LEVELS[(bits & 15).long()]
    hi = _E2M1_LEVELS[(bits >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(bits.shape[0], bits.shape[1] * 2)
    return vals * s_e8m0.float().repeat_interleave(32, dim=-1)


def _to_dev(obj, dev: str):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description="40-Layer Layer-by-Layer + Final Logits BRUN vs official model.py")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--s2-plan", type=Path, default=None)
    ap.add_argument("--n-hot", type=int, default=32, help="S2 hot experts per layer (0 or 32)")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--slab", type=int, default=256)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt", type=str, default="The capital of France is Paris, and the capital of Japan is Tokyo.")
    args = ap.parse_args()

    import torch_axera  # noqa: F401
    from tokenizers import Tokenizer
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands, rotary
    from ax_kernels.deepseek_v4_1_flash_c4.cache import packed_cache_views
    from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
    from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
    from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
    from models.deepseek_v4_1_flash.kernels.moe_opt import build_s2_expert_remap_lut, moe_opt
    from models.deepseek_v4_1_flash.kernels.weights_native import (
        bind_attn_native,
        bind_moe_native,
        bind_moe_native_hot_replicas,
        pack_mxfp8,
    )

    _patch_dynamic_ld_compat()
    dev = f"axera:{args.device}"
    torch.axera.set_device(args.device)
    torch.set_num_threads(16)

    ckpt_dir = args.checkpoint
    cfg = json.loads((ckpt_dir / "config.json").read_text())["text_config"]
    w_map = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())["weight_map"]
    compress_ratios = cfg["compress_ratios"][: args.n_layers]
    kv_sources = set(cfg["kv_source_layer_ids"])

    def load_raw(name: str) -> torch.Tensor:
        with safe_open(ckpt_dir / w_map[name], framework="pt") as f:
            return f.get_tensor(name)

    def dequant_fp8(name: str) -> torch.Tensor:
        w = load_raw(name + ".weight")
        if (name + ".scale") in w_map:
            s = load_raw(name + ".scale").float().repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
            return w.float() * s[: w.shape[0], : w.shape[1]]
        return w.float()

    tok = Tokenizer.from_file(str(ckpt_dir / "tokenizer.json"))
    enc = tok.encode(args.prompt).ids
    ids = ([0] + enc)[: args.rows] if (not enc or enc[0] != 0) else enc[: args.rows]
    rows = len(ids)
    assert rows == args.rows, f"prompt yielded {rows} tokens < {args.rows}"
    print(f"=== 40L BRUN vs Official model.py: rows={rows}, ids={ids}, dev={dev}, n_hot={args.n_hot} ===", flush=True)

    with safe_open(ckpt_dir / w_map["embed.weight"], framework="pt") as f:
        emb_slice = f.get_slice("embed.weight")
        h_init = torch.stack([emb_slice[i] for i in ids], dim=0).bfloat16()

    h_ref = h_init.unsqueeze(1).repeat(1, 4, 1).contiguous()
    pre_ref = torch.zeros((rows, 4), dtype=torch.float32)
    pre_ref[:, 0] = 1.0
    h_brun = h_ref.clone()
    pre_brun = pre_ref.clone()

    pos = torch.arange(rows, dtype=torch.int32)
    cos_main, sin_main = rotary(pos, 0)
    cos_c1, sin_c1 = rotary(pos, 1)
    cos_c2, sin_c2 = rotary(pos, 2)

    ckpt = Checkpoint(ckpt_dir)
    s2_data = json.loads(args.s2_plan.read_text()) if (args.s2_plan and args.n_hot > 0) else None

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    bkw = dict(
        run_mode=ax.RunMode.BRUN,
        enable_cache=True,
        check=ax.Check.NO_CHECK,
        cache_path=str(args.cache_dir),
        dump_path=str(args.tmp_dir),
    )
    attn_fn = ax.builder(**bkw)(attention_opt.func)
    attn_fn[4, 4]
    moe_fn = ax.builder(**bkw)(moe_opt.func)
    moe_fn[4, 4]
    lmh_fn = ax.builder(**bkw)(dsv41_final_mhc_lm_head_c4.func)
    lmh_fn[4, 4]

    comp_kv_ref = None
    brun_kv_store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    brun_sel_store: dict[int, torch.Tensor] = {}
    layer_records = []
    t_total0 = time.perf_counter()

    valid_d = torch.ones((rows,), dtype=torch.uint8, device=dev)

    for li in range(args.n_layers):
        t_l = time.perf_counter()
        p = f"layers.{li}."
        spec = describe_layer(li)
        ratio = compress_ratios[li]
        is_kv_src = li in kv_sources

        # ===== 1. OFFICIAL model.py ATTENTION REFERENCE =====
        wqa_f = dequant_fp8(p + "attn.wq_a")
        wqb_f = dequant_fp8(p + "attn.wq_b")
        wkv_f = dequant_fp8(p + "attn.wkv")
        woa_f = dequant_fp8(p + "attn.wo_a")
        wob_f = dequant_fp8(p + "attn.wo_b")
        qn_f = load_raw(p + "attn.q_norm.weight").float()
        kvn_f = load_raw(p + "attn.kv_norm.weight").float()
        an_f = load_raw(p + "attn_norm.weight").float()
        sink_f = load_raw(p + "attn.attn_sink").float()
        hc_a_fn_f = load_raw(p + "hc_attn_fn").float()
        hc_a_b_f = load_raw(p + "hc_attn_base").float()
        hc_a_s_f = load_raw(p + "hc_attn_scale").float()

        a_pre_ref, a_post_ref, a_comb_ref = hc_mixes(h_ref, hc_a_fn_f, hc_a_s_f, hc_a_b_f)
        x_a_ref = rmsnorm(hc_pre(h_ref, pre_ref), an_f).float()
        qr = rmsnorm((x_a_ref @ wqa_f.T).bfloat16(), qn_f).float()
        q = (qr @ wqb_f.T).bfloat16().reshape(rows, 64, 512)
        q[..., -64:] = apply_rope(q[..., -64:], cos_main[:, None, :], sin_main[:, None, :], False)
        kv_win = rmsnorm((x_a_ref @ wkv_f.T).bfloat16(), kvn_f)
        kv_win[..., -64:] = apply_rope(kv_win[..., -64:], cos_main, sin_main, False)
        kq_win, ks_win = pack_mxfp8(kv_win.float())
        kv_win = (kq_win.float() * ks_win.float().repeat_interleave(32, dim=-1)).bfloat16()

        if is_kv_src:
            wc_f = dequant_fp8(p + "attn.compressor.wkv")
            nc_f = load_raw(p + "attn.compressor.norm.weight").float()
            if ratio == 1:
                lat = rmsnorm((x_a_ref @ wc_f.T).bfloat16(), nc_f)
                lat[..., -64:] = apply_rope(lat[..., -64:], cos_c1, sin_c1, False)
            else:
                wg_f = dequant_fp8(p + "attn.compressor.wgate")
                cut = rows - (rows % ratio)
                ckv = (x_a_ref[:cut] @ wc_f.T).reshape(-1, ratio, 512)
                csc = (x_a_ref[:cut] @ wg_f.T).reshape(-1, ratio, 512)
                lat = rmsnorm((ckv * F.softmax(csc, dim=1)).sum(dim=1).bfloat16(), nc_f)
                lat[..., -64:] = apply_rope(lat[..., -64:], cos_c2[:cut:ratio], sin_c2[:cut:ratio], False)
            comp_kv_ref = fp4_act_quant_e4m3(lat, 16)

        qf, kvf = q.float(), kv_win.float()
        scores_w = torch.einsum("thd,sd->ths", qf, kvf) * (512.0 ** -0.5)
        scores_w = scores_w + torch.triu(torch.full((rows, rows), float("-inf")), diagonal=1)[:, None, :]
        if ratio > 0 and comp_kv_ref is not None:
            ckvf = comp_kv_ref.float()
            nc_len = ckvf.shape[0]
            scores_c = torch.einsum("thd,sd->ths", qf, ckvf) * (512.0 ** -0.5)
            t_pos = torch.arange(rows)[:, None]
            c_end = (torch.arange(nc_len)[None, :] + 1) * ratio - 1
            scores_c = scores_c + torch.where(c_end <= t_pos, 0.0, float("-inf"))[:, None, :]
            all_scores = torch.cat([scores_w, scores_c, sink_f[None, :, None].expand(rows, 64, 1)], dim=-1)
            all_kv = torch.cat([kvf, ckvf], dim=0)
        else:
            all_scores = torch.cat([scores_w, sink_f[None, :, None].expand(rows, 64, 1)], dim=-1)
            all_kv = kvf
        probs_a = F.softmax(all_scores, dim=-1)[..., :-1]
        o_a = torch.einsum("ths,sd->thd", probs_a, all_kv).bfloat16()
        o_a[..., -64:] = apply_rope(o_a[..., -64:], cos_main[:, None, :], sin_main[:, None, :], True)
        oa = torch.einsum("tgd,grd->tgr", o_a.float().reshape(rows, 8, 4096), woa_f.reshape(8, 1024, 4096)).reshape(rows, 8192).bfloat16().float()
        attn_out_ref = (oa @ wob_f.T).bfloat16()
        h_after_attn_ref = hc_post(attn_out_ref, h_ref, a_post_ref, a_comb_ref)
        del wqa_f, wqb_f, wkv_f, woa_f, wob_f

        # ===== 2. REAL AX8860 SILICON (BRUN) ATTENTION =====
        aw = _to_dev(bind_attn_native(ckpt, li, 0, verify=True), dev)
        st_cpu = cache_operands(li, 0, rows, random_history=False)
        if spec.mode in ("reuse", "reindex") and spec.kv_source in brun_kv_store:
            src_m, src_ms = brun_kv_store[spec.kv_source]
            st_cpu["main"], st_cpu["main_scale"] = packed_cache_views(src_m.clone(), src_ms.clone(), 16, native=True)
        if spec.mode == "reuse" and spec.selection_source in brun_sel_store:
            st_cpu["selected"] = brun_sel_store[spec.selection_source].clone()
        st_d = _to_dev(st_cpu, dev)
        asc_d = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
            "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
            "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
        }
        npre_a_d = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        attn_fn(
            residual=h_brun.to(dev), incoming_pre=pre_brun.to(dev),
            **aw, **st_d, **asc_d, next_pre=npre_a_d,
            query_start=0, target_verify=True, opt_prefetch_q_all_index=True,
            opt_shard_index=False, opt_share_verify_index=False,
            opt_prefetch_proj=True, opt_proj_slab=args.slab,
        )
        torch.axera.synchronize(args.device)
        attn_out_brun = asc_d["partial"].cpu()
        a_post_brun = asc_d["post"].cpu()
        a_comb_brun = asc_d["comb"].cpu()
        a_pre_brun = npre_a_d.cpu()
        if spec.mode in ("full", "publish"):
            brun_kv_store[li] = (st_d["main"].cpu(), st_d["main_scale"].cpu())
        if spec.mode in ("publish", "reindex"):
            brun_sel_store[li] = st_d["selected"].cpu()
        h_after_attn_brun = hc_post(attn_out_brun, h_brun, a_post_brun, a_comb_brun)
        del aw, st_d, asc_d, npre_a_d

        attn_cos = cos_sim(attn_out_brun, attn_out_ref)
        attn_max = (attn_out_brun.float() - attn_out_ref.float()).abs().max().item()

        # ===== 3. OFFICIAL model.py MOE REFERENCE (full 384 experts) =====
        fn_f = load_raw(p + "ffn_norm.weight").float()
        gw_f = load_raw(p + "ffn.gate.weight").float()
        gb_f = load_raw(p + "ffn.gate.bias").float()
        hc_m_fn_f = load_raw(p + "hc_ffn_fn").float()
        hc_m_b_f = load_raw(p + "hc_ffn_base").float()
        hc_m_s_f = load_raw(p + "hc_ffn_scale").float()
        sw1_f = dequant_fp8(p + "ffn.shared_experts.w1")
        sw3_f = dequant_fp8(p + "ffn.shared_experts.w3")
        sw2_f = dequant_fp8(p + "ffn.shared_experts.w2")

        m_pre_ref, m_post_ref, m_comb_ref = hc_mixes(h_after_attn_ref, hc_m_fn_f, hc_m_s_f, hc_m_b_f)
        x_m_ref = rmsnorm(hc_pre(h_after_attn_ref, a_pre_ref), fn_f).float()
        r_scores = torch.sqrt(F.softplus(x_m_ref @ gw_f.T))
        _, r_ids = torch.topk(r_scores + gb_f, k=6, dim=-1)
        r_w = torch.gather(r_scores, 1, r_ids)
        r_w = (r_w / (r_w.sum(dim=-1, keepdim=True) + 1e-20)) * 1.5

        def _ffn(x_in, w1, w3, w2):
            g = F.silu((x_in @ w1.T).bfloat16().float().clamp(max=10.0))
            u = (x_in @ w3.T).bfloat16().float().clamp(-10.0, 10.0)
            return ((g * u).bfloat16().float() @ w2.T).bfloat16()

        moe_out_ref = _ffn(x_m_ref, sw1_f, sw3_f, sw2_f).float()
        for e in torch.unique(r_ids).tolist():
            ew1 = unpack_mxfp4(load_raw(f"{p}ffn.experts.{e}.w1.weight"), load_raw(f"{p}ffn.experts.{e}.w1.scale"))
            ew3 = unpack_mxfp4(load_raw(f"{p}ffn.experts.{e}.w3.weight"), load_raw(f"{p}ffn.experts.{e}.w3.scale"))
            ew2 = unpack_mxfp4(load_raw(f"{p}ffn.experts.{e}.w2.weight"), load_raw(f"{p}ffn.experts.{e}.w2.scale"))
            tok_i, slot_i = torch.where(r_ids == e)
            yt = _ffn(x_m_ref[tok_i], ew1, ew3, ew2).float()
            moe_out_ref.index_add_(0, tok_i, yt * r_w[tok_i, slot_i].unsqueeze(-1))
        moe_out_ref = moe_out_ref.bfloat16()
        h_ref = hc_post(moe_out_ref, h_after_attn_ref, m_post_ref, m_comb_ref)
        pre_ref = m_pre_ref
        del sw1_f, sw3_f, sw2_f

        # ===== 4. REAL AX8860 SILICON (BRUN) 4-RANK EP MOE =====
        hot_ids = (
            s2_data["layers"][str(li)]["plans"][f"n_hot_{args.n_hot}"]["hot_expert_ids"]
            if (s2_data is not None and args.n_hot > 0)
            else []
        )
        moe_sum_brun = torch.zeros((rows, 5120), dtype=torch.float32)
        h_in_d = h_after_attn_brun.to(dev)
        pre_in_d = a_pre_brun.to(dev)
        m_post_brun = m_comb_brun = m_pre_brun = None
        for r in range(4):
            if hot_ids:
                mw = _to_dev(bind_moe_native_hot_replicas(ckpt, li, rank=r, hot_expert_ids=hot_ids), dev)
                lut_d = torch.from_numpy(
                    build_s2_expert_remap_lut(rows, 96, r, hot_ids, replica_world=4, assign_mode="expert", compact_1d=True)
                ).to(dev)
            else:
                mw = _to_dev(bind_moe_native(ckpt, li, rank=r), dev)
                lut_d = None
            msc_d = {
                "partial": torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
                "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
            }
            if rows >= 16:
                msc_d["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev)
            npre_m_d = torch.empty((rows, 4), dtype=torch.float32, device=dev)
            moe_fn(
                residual=h_in_d, incoming_pre=pre_in_d, valid=valid_d,
                **mw, **msc_d, next_pre=npre_m_d,
                rank=r, expert_remap_lut=lut_d,
                opt_k_prefetch_routed=(rows <= 8), opt_tiled_mhc=(rows <= 8),
            )
            torch.axera.synchronize(args.device)
            moe_sum_brun += msc_d["partial"].cpu().float()
            if r == 0:
                m_post_brun = msc_d["post"].cpu()
                m_comb_brun = msc_d["comb"].cpu()
                m_pre_brun = npre_m_d.cpu()
            del mw, lut_d, msc_d, npre_m_d
        del h_in_d, pre_in_d

        moe_out_brun = moe_sum_brun.bfloat16()
        h_brun = hc_post(moe_out_brun, h_after_attn_brun, m_post_brun, m_comb_brun)
        pre_brun = m_pre_brun

        xm_b_chk = rmsnorm(hc_pre(h_after_attn_brun, a_pre_brun), fn_f).float()
        rs_b_chk = torch.sqrt(F.softplus(xm_b_chk @ gw_f.T))
        _, r_ids_brun = torch.topk(rs_b_chk + gb_f, k=6, dim=-1)
        top6_ov = sum(len(set(r_ids[t].tolist()) & set(r_ids_brun[t].tolist())) for t in range(rows)) / (rows * 6)
        moe_cos = cos_sim(moe_out_brun, moe_out_ref)
        moe_max = (moe_out_brun.float() - moe_out_ref.float()).abs().max().item()
        res_cos = cos_sim(h_brun, h_ref)
        res_max = (h_brun.float() - h_ref.float()).abs().max().item()
        dt = time.perf_counter() - t_l
        rec = {
            "layer": li,
            "mode": spec.mode,
            "attn_cos": round(attn_cos, 6),
            "attn_max_abs": round(attn_max, 5),
            "moe_cos": round(moe_cos, 6),
            "moe_max_abs": round(moe_max, 5),
            "cum_res_cos": round(res_cos, 6),
            "cum_res_max_abs": round(res_max, 5),
            "top6_router_overlap": round(top6_ov, 4),
            "elapsed_s": round(dt, 2),
        }
        layer_records.append(rec)
        print(
            f"L{li:02d} ({spec.mode:7s}, {dt:4.1f}s) | "
            f"ATTN cos={attn_cos:.6f} max={attn_max:.4f} | "
            f"MOE cos={moe_cos:.6f} max={moe_max:.4f} | "
            f"CUM_RES cos={res_cos:.6f} max={res_max:.4f}",
            flush=True,
        )

    # ===== 5. FINAL 129,280-VOCAB LOGITS (BRUN TP4 LM-Head vs official model.py) =====
    norm_f = load_raw("norm.weight").float()
    head_f = load_raw("head.weight").float()
    h_final_ref = rmsnorm(hc_pre(h_ref, pre_ref), norm_f).float()
    logits_ref = (h_final_ref @ head_f.T).float()

    h_brun_d = h_brun.to(dev)
    pre_brun_d = pre_brun.to(dev)
    shard_logits = []
    norm_bf16_d = norm_f.bfloat16().to(dev)
    v_total = head_f.shape[0]
    v_loc = v_total // 4
    for r in range(4):
        hw_shard_d = head_f[r * v_loc : (r + 1) * v_loc].bfloat16().contiguous().to(dev)
        out_lg_d = torch.empty((rows, v_loc), dtype=torch.bfloat16, device=dev)
        lmax_d = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        larg_d = torch.empty((rows, 4), dtype=torch.int32, device=dev)
        lmh_fn(
            residual=h_brun_d, incoming_pre=pre_brun_d,
            norm_weight=norm_bf16_d, head_weight=hw_shard_d, head_scale=None,
            out_logits=out_lg_d, local_max_val=lmax_d, local_argmax=larg_d,
            vocab_offset=r * v_loc,
        )
        torch.axera.synchronize(args.device)
        shard_logits.append(out_lg_d.cpu().float())
        del hw_shard_d, out_lg_d, lmax_d, larg_d
    del h_brun_d, pre_brun_d

    logits_brun = torch.cat(shard_logits, dim=-1)
    ref_p = F.softmax(logits_ref, dim=-1)
    ref_top1 = logits_ref.argmax(dim=-1)
    brun_top1 = logits_brun.argmax(dim=-1)
    ref_top5 = logits_ref.topk(5, dim=-1).indices
    brun_top5 = logits_brun.topk(5, dim=-1).indices
    logits_summary = {
        "vocab_size": int(logits_ref.shape[-1]),
        "logits_cos_all": round(cos_sim(logits_brun, logits_ref), 6),
        "logits_cos_last": round(cos_sim(logits_brun[-1], logits_ref[-1]), 6),
        "logits_max_abs": round((logits_brun - logits_ref).abs().max().item(), 5),
        "logits_rmse": round(torch.sqrt(torch.mean((logits_brun - logits_ref) ** 2)).item(), 5),
        "top1_match_rate": round(float((brun_top1 == ref_top1).float().mean().item()), 4),
        "last_token_top1_match": bool(brun_top1[-1].item() == ref_top1[-1].item()),
        "pred_in_ref_top5_rate": round(sum(int(brun_top1[t].item() in ref_top5[t].tolist()) for t in range(rows)) / rows, 4),
        "kl_div": round(float(F.kl_div(F.log_softmax(logits_brun, dim=-1), ref_p, reduction="batchmean").item()), 6),
        "ref_last_top5_ids": ref_top5[-1].tolist(),
        "brun_last_top5_ids": brun_top5[-1].tolist(),
        "ref_last_top5_tokens": [tok.decode([i]) for i in ref_top5[-1].tolist()],
        "brun_last_top5_tokens": [tok.decode([i]) for i in brun_top5[-1].tolist()],
    }

    report = {
        "rows": rows,
        "n_layers": args.n_layers,
        "n_hot": args.n_hot,
        "device": dev,
        "token_ids": ids,
        "total_wall_s": round(time.perf_counter() - t_total0, 1),
        "logits": logits_summary,
        "layers": layer_records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n=== FINAL 40-LAYER REAL AX8860 SILICON (BRUN) LOGITS SUMMARY ===", flush=True)
    print(json.dumps(logits_summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
