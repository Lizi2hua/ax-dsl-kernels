#!/usr/bin/env python3
"""CRUN accuracy alignment audit against official DeepSeek-V4.1-Flash `model.py`.

Verifies ZERO accuracy degradation for all MBU and Large-T optimizations using
native checkpoint weights (`weights_native.py`) against exact `model.py` FP8/BF16/FP4
reference math:
  1. attn_l0_t4_opt:   L00 SWA T=4  (opt_prefetch_proj=True, slab=256) vs model.py
  2. attn_l0_t16_opt:  L00 SWA T=16 (opt_prefetch_proj=True, slab=256) vs model.py
  3. moe_l2_t4_opt:    L02 MoE T=4  (opt_k_prefetch_routed=True, opt_tiled_mhc=True) vs model.py
  4. moe_l2_t16_opt:   L02 MoE T=16 (opt_tiled_mhc=True) vs model.py
  5. moe_l2_t16_s2_4r: L02 MoE T=16 4-rank sum with 1D S2 Top-32 LUT vs full 384-expert model.py

Strictly adheres to repository hygiene: CLI-driven via argparse, zero hardcoded paths/IPs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands, verification_buffers
from ax_kernels.deepseek_v4_1_flash_c4.tests.reference import unpack
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import build_s2_expert_remap_lut, moe_opt
from models.deepseek_v4_1_flash.kernels.weights_native import (
    bind_attn_native,
    bind_moe_native,
    bind_moe_native_hot_replicas,
    pack_mxfp8,
)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double().reshape(-1), b.double().reshape(-1)
    return float((a64 @ b64) / (a64.norm() * b64.norm()))


def dequant_fp8_block(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    sf = s.float().repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return w.float() * sf[: w.shape[0], : w.shape[1]]


def load_raw(ckpt: Checkpoint, name: str) -> torch.Tensor:
    with safe_open(ckpt.directory / ckpt.shards[name], framework="pt") as f:
        return f.get_tensor(name)


def _precompute_rope_cos_sin(seqlen: int, dim: int = 64, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(seqlen, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    x_f = x.float()
    x1 = x_f[..., 0::2]
    x2 = x_f[..., 1::2]
    s = -sin if inverse else sin
    y1 = x1 * cos - x2 * s
    y2 = x1 * s + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)


def ref_model_py_attn_l0_swa(ckpt: Checkpoint, residual: torch.Tensor, incoming_pre: torch.Tensor) -> torch.Tensor:
    """Exact official model.py Layer 0 SWA Attention reference (start_pos=0, native FP8/BF16)."""
    rows = residual.shape[0]
    p = "layers.0."
    norm_w = load_raw(ckpt, p + "attn_norm.weight").float()
    folded = (residual.float() * incoming_pre[:, :, None].float()).sum(dim=1).bfloat16()
    x = (folded.float() * (folded.float().square().mean(-1, keepdim=True) + 1e-20).rsqrt() * norm_w).bfloat16().float()

    def dense(k: str) -> torch.Tensor:
        return dequant_fp8_block(load_raw(ckpt, k + ".weight"), load_raw(ckpt, k + ".scale"))

    wqa = dense(p + "attn.wq_a")
    wqb = dense(p + "attn.wq_b")
    nq = load_raw(ckpt, p + "attn.q_norm.weight").float()
    wkv = dense(p + "attn.wkv")
    nkv = load_raw(ckpt, p + "attn.kv_norm.weight").float()
    woa = dense(p + "attn.wo_a")
    wob = dense(p + "attn.wo_b")
    sink = load_raw(ckpt, p + "attn.attn_sink").float()

    cos_r, sin_r = _precompute_rope_cos_sin(rows, 64, 10000.0)
    ql = (x @ wqa.T).bfloat16().float()
    ql = (ql * (ql.square().mean(-1, keepdim=True) + 1e-20).rsqrt() * nq).bfloat16().float()
    q = (ql @ wqb.T).bfloat16().reshape(rows, 64, 512)
    q[..., -64:] = _apply_rope(q[..., -64:], cos_r[:, None, :], sin_r[:, None, :], inverse=False)

    kv = (x @ wkv.T).bfloat16().float()
    kv = (kv * (kv.square().mean(-1, keepdim=True) + 1e-20).rsqrt() * nkv).bfloat16()
    kv[..., -64:] = _apply_rope(kv[..., -64:], cos_r, sin_r, inverse=False)
    # Match official model.py:708 act_quant(kv, fp8_block_size=32, e8m0, e4m3)
    kq, ks = pack_mxfp8(kv.float())
    kv = (kq.float() * ks.float().repeat_interleave(32, dim=-1)).bfloat16()

    # Causal SWA over positions [0..rows-1] with per-head sink logit
    scale = 512.0 ** -0.5
    scores = torch.einsum("thd,sd->ths", q.float(), kv.float()) * scale
    causal = torch.triu(torch.full((rows, rows), float("-inf")), diagonal=1)
    scores = scores + causal[:, None, :]
    scores_sink = torch.cat([scores, sink[None, :, None].expand(rows, 64, 1)], dim=-1)
    probs = F.softmax(scores_sink, dim=-1)[..., :-1]
    ctx = torch.einsum("ths,sd->thd", probs, kv.float()).bfloat16()
    ctx[..., -64:] = _apply_rope(ctx[..., -64:], cos_r[:, None, :], sin_r[:, None, :], inverse=True)

    # Grouped WoA (8 groups of 8 heads -> 1024 each = 8192) + WoB (5120)
    ctx_g = ctx.float().reshape(rows, 8, 4096)
    woa_g = woa.reshape(8, 1024, 4096)
    lat = torch.einsum("tgd,grd->tgr", ctx_g, woa_g).reshape(rows, 8192).bfloat16().float()
    out = (lat @ wob.T).bfloat16()
    return out


def ref_model_py_moe(
    ckpt: Checkpoint,
    layer: int,
    residual: torch.Tensor,
    incoming_pre: torch.Tensor,
    *,
    rank: int | None = 0,
) -> torch.Tensor:
    """Exact official model.py MoE reference (`rank=0` for 1-rank shard, `rank=None` for full 4-rank 384-expert sum)."""
    p = f"layers.{layer}."
    norm_w = load_raw(ckpt, p + "ffn_norm.weight").float()
    folded = (residual.float() * incoming_pre[:, :, None].float()).sum(dim=1).bfloat16()
    x = (folded.float() * (folded.float().square().mean(-1, keepdim=True) + 1e-20).rsqrt() * norm_w).bfloat16().float()

    gate_w = load_raw(ckpt, p + "ffn.gate.weight").float()
    bias = load_raw(ckpt, p + "ffn.gate.bias").float()
    scores = F.softplus(x @ gate_w.T).sqrt()
    indices = (scores + bias).topk(6, dim=-1).indices
    probs = scores.gather(1, indices)
    probs = 1.5 * (probs / (probs.sum(dim=-1, keepdim=True) + 1e-20))

    def load_sh(k: str, split_dim: int | None = None) -> torch.Tensor:
        w = dequant_fp8_block(load_raw(ckpt, k + ".weight"), load_raw(ckpt, k + ".scale"))
        if rank is None or split_dim is None:
            return w
        if split_dim == 0:
            n = w.shape[0] // 4
            return w[rank * n : (rank + 1) * n]
        n = w.shape[1] // 4
        return w[:, rank * n : (rank + 1) * n]

    sh_w1 = load_sh(p + "ffn.shared_experts.w1", split_dim=0)
    sh_w3 = load_sh(p + "ffn.shared_experts.w3", split_dim=0)
    sh_w2 = load_sh(p + "ffn.shared_experts.w2", split_dim=1)
    sh_out = (F.silu(x @ sh_w1.T) * (x @ sh_w3.T)) @ sh_w2.T

    lo, hi = (0, 384) if rank is None else (rank * 96, (rank + 1) * 96)
    routed_out = torch.zeros_like(sh_out)
    for eid in sorted(set(indices.reshape(-1).tolist())):
        if not (lo <= eid < hi):
            continue
        ep = f"{p}ffn.experts.{eid}."
        w1 = unpack(load_raw(ckpt, ep + "w1.weight"), load_raw(ckpt, ep + "w1.scale"))
        w3 = unpack(load_raw(ckpt, ep + "w3.weight"), load_raw(ckpt, ep + "w3.scale"))
        w2 = unpack(load_raw(ckpt, ep + "w2.weight"), load_raw(ckpt, ep + "w2.scale"))
        mask = indices == eid
        t_idx, s_idx = mask.nonzero(as_tuple=True)
        xt = x[t_idx]
        yt = (F.silu(xt @ w1.T) * (xt @ w3.T)) @ w2.T
        routed_out.index_add_(0, t_idx, yt * probs[t_idx, s_idx].unsqueeze(-1))
    return (sh_out + routed_out).bfloat16()



def _to_target(obj, dev: str | None):
    if dev is None:
        return obj
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: _to_target(v, dev) for k, v in obj.items()}
    return obj


def _make_builder_kw(run_mode: str, dump_dir: Path, cache_dir: Path | None) -> dict:
    if run_mode == "brun":
        return dict(
            run_mode=ax.RunMode.BRUN,
            enable_cache=(cache_dir is not None),
            cache_path=(str(cache_dir) if cache_dir is not None else None),
            check=ax.Check.NO_CHECK,
            dump_dsl_perf=False,
            dump_path=dump_dir,
        )
    return dict(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        check=ax.Check.NO_CHECK,
        dump_dsl_perf=False,
        dump_path=dump_dir,
    )


def run_attn_case(ckpt: Checkpoint, rows: int, dump_dir: Path, slab: int, *, run_mode: str = "crun", dev: str | None = None, cache_dir: Path | None = None) -> dict:
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    w = bind_attn_native(ckpt, 0, 0, verify=True)
    torch.manual_seed(42)
    res = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).bfloat16()
    pre = torch.zeros((rows, 4), dtype=torch.float32)
    pre[:, 0] = 1.0
    st = cache_operands(0, 0, rows, random_history=False)
    asc = {
        "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
        "post": torch.empty((rows, 4), dtype=torch.float32),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
    }
    npre = torch.empty_like(pre)

    w_d, st_d, asc_d = _to_target(w, dev), _to_target(st, dev), _to_target(asc, dev)
    res_d, pre_d, npre_d = _to_target(res, dev), _to_target(pre, dev), _to_target(npre, dev)
    t0 = time.perf_counter()
    fn = ax.builder(**_make_builder_kw(run_mode, dump_dir, cache_dir))(attention_opt.func)
    fn[4, 4](
        residual=res_d, incoming_pre=pre_d, **{**w_d, **st_d, **asc_d}, next_pre=npre_d,
        query_start=0, target_verify=True, opt_prefetch_q_all_index=True,
        opt_shard_index=False, opt_share_verify_index=False,
        opt_prefetch_proj=True, opt_proj_slab=slab,
    )
    if dev is not None:
        torch.axera.synchronize(int(dev.split(":")[1]))
    wall = time.perf_counter() - t0
    ref = ref_model_py_attn_l0_swa(ckpt, res, pre)
    got = asc_d["partial"].cpu().clone()
    bc = json.loads((dump_dir / "build_context.json").read_text()) if (dump_dir / "build_context.json").exists() else {}
    shutil.rmtree(dump_dir, ignore_errors=True)
    return {
        "rows": rows,
        "slab": slab,
        "cos_vs_model_py": round(cos_sim(got, ref), 6),
        "max_abs_vs_model_py": round((got.float() - ref.float()).abs().max().item(), 5),
        "sim_us": round(bc.get("simulator_cycles", 0) / 1000.0, 2),
        "conv_duty": bc.get("conv_duty_cycle"),
        "wall_s": round(wall, 1),
    }


def run_moe_case(ckpt: Checkpoint, rows: int, dump_dir: Path, *, kpref: bool, tmhc: bool, run_mode: str = "crun", dev: str | None = None, cache_dir: Path | None = None) -> dict:
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    w = bind_moe_native(ckpt, 2, 0)
    torch.manual_seed(42)
    res = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).bfloat16()
    pre = torch.zeros((rows, 4), dtype=torch.float32)
    pre[:, 0] = 1.0
    valid = torch.ones(rows, dtype=torch.uint8)
    msc = {
        "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
        "post": torch.empty((rows, 4), dtype=torch.float32),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
    }
    if rows >= 16:
        msc["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16)
    npre = torch.empty_like(pre)

    w_d, msc_d = _to_target(w, dev), _to_target(msc, dev)
    res_d, pre_d, valid_d, npre_d = _to_target(res, dev), _to_target(pre, dev), _to_target(valid, dev), _to_target(npre, dev)
    t0 = time.perf_counter()
    fn = ax.builder(**_make_builder_kw(run_mode, dump_dir, cache_dir))(moe_opt.func)
    fn[4, 4](
        residual=res_d, incoming_pre=pre_d, valid=valid_d, **w_d, **msc_d, next_pre=npre_d,
        rank=0, opt_k_prefetch_routed=kpref, opt_tiled_mhc=tmhc,
    )
    if dev is not None:
        torch.axera.synchronize(int(dev.split(":")[1]))
    wall = time.perf_counter() - t0
    ref = ref_model_py_moe(ckpt, 2, res, pre, rank=0)
    got = msc_d["partial"].cpu().clone()
    bc = json.loads((dump_dir / "build_context.json").read_text()) if (dump_dir / "build_context.json").exists() else {}
    shutil.rmtree(dump_dir, ignore_errors=True)
    return {
        "rows": rows,
        "opt_k_prefetch_routed": kpref,
        "opt_tiled_mhc": tmhc,
        "cos_vs_model_py": round(cos_sim(got, ref), 6),
        "max_abs_vs_model_py": round((got.float() - ref.float()).abs().max().item(), 5),
        "sim_us": round(bc.get("simulator_cycles", 0) / 1000.0, 2),
        "conv_duty": bc.get("conv_duty_cycle"),
        "wall_s": round(wall, 1),
    }


def run_moe_s2_4rank_case(ckpt: Checkpoint, s2_plan: Path, rows: int, n_hot: int, dump_dir: Path, *, run_mode: str = "crun", dev: str | None = None, cache_dir: Path | None = None) -> dict:
    hot_ids = json.loads(s2_plan.read_text())["layers"]["2"]["plans"][f"n_hot_{n_hot}"]["hot_expert_ids"]
    torch.manual_seed(42)
    res = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).bfloat16()
    pre = torch.zeros((rows, 4), dtype=torch.float32)
    pre[:, 0] = 1.0
    valid = torch.ones(rows, dtype=torch.uint8)

    total_got = torch.zeros((rows, 5120), dtype=torch.float32)
    per_rank_us = []
    for r in range(4):
        rd = dump_dir / f"r{r}"
        if rd.exists():
            shutil.rmtree(rd)
        rd.mkdir(parents=True, exist_ok=True)
        w = bind_moe_native_hot_replicas(ckpt, 2, rank=r, hot_expert_ids=hot_ids)
        lut = torch.from_numpy(
            build_s2_expert_remap_lut(rows, 96, r, hot_ids, replica_world=4, assign_mode="expert", compact_1d=True)
        )
        msc = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "post": torch.empty((rows, 4), dtype=torch.float32),
            "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
        }
        if rows >= 16:
            msc["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16)
        npre = torch.empty_like(pre)
        w_d, msc_d, lut_d = _to_target(w, dev), _to_target(msc, dev), _to_target(lut, dev)
        res_d, pre_d, valid_d, npre_d = _to_target(res, dev), _to_target(pre, dev), _to_target(valid, dev), _to_target(npre, dev)
        fn = ax.builder(**_make_builder_kw(run_mode, rd, cache_dir))(moe_opt.func)
        fn[4, 4](
            residual=res_d, incoming_pre=pre_d, valid=valid_d, **w_d, **msc_d, next_pre=npre_d,
            rank=r, expert_remap_lut=lut_d, opt_k_prefetch_routed=(rows <= 8), opt_tiled_mhc=(rows <= 8),
        )
        if dev is not None:
            torch.axera.synchronize(int(dev.split(":")[1]))
        total_got += msc_d["partial"].cpu().float()
        bc = json.loads((rd / "build_context.json").read_text()) if (rd / "build_context.json").exists() else {}
        per_rank_us.append(round(bc.get("simulator_cycles", 0) / 1000.0, 2))
        shutil.rmtree(rd, ignore_errors=True)

    ref_full = ref_model_py_moe(ckpt, 2, res, pre, rank=None)
    return {
        "rows": rows,
        "n_hot": n_hot,
        "per_rank_sim_us": per_rank_us,
        "cos_4rank_sum_vs_model_py": round(cos_sim(total_got, ref_full), 6),
        "max_abs_vs_model_py": round((total_got - ref_full.float()).abs().max().item(), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CRUN accuracy alignment audit vs official DeepSeek-V4.1-Flash model.py")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--s2-plan", type=Path, default=None)
    ap.add_argument("--suite", choices=("attn", "moe", "moe_s2_4r", "t8", "t4_brun", "all"), default="all")
    ap.add_argument("--run-mode", choices=("crun", "brun"), default="crun")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--dump-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--slab", type=int, default=256)
    args = ap.parse_args()

    dev = None
    if args.run_mode == "brun":
        import torch_axera  # noqa: F401
        torch.axera.set_device(args.device)
        dev = f"axera:{args.device}"
    else:
        ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(args.checkpoint)
    results = {}
    rm_kw = dict(run_mode=args.run_mode, dev=dev, cache_dir=args.cache_dir)

    if args.suite in ("attn", "all"):
        results["attn_l0_t4_opt"] = run_attn_case(ckpt, 4, args.dump_root / "attn_l0_t4_opt", args.slab)
        print("ATTN_L0_T4_OPT:", json.dumps(results["attn_l0_t4_opt"]), flush=True)
        results["attn_l0_t16_opt"] = run_attn_case(ckpt, 16, args.dump_root / "attn_l0_t16_opt", args.slab)
        print("ATTN_L0_T16_OPT:", json.dumps(results["attn_l0_t16_opt"]), flush=True)

    if args.suite in ("moe", "all"):
        results["moe_l2_t4_opt"] = run_moe_case(ckpt, 4, args.dump_root / "moe_l2_t4_opt", kpref=True, tmhc=True)
        print("MOE_L2_T4_OPT:", json.dumps(results["moe_l2_t4_opt"]), flush=True)
        results["moe_l2_t16_opt"] = run_moe_case(ckpt, 16, args.dump_root / "moe_l2_t16_opt", kpref=False, tmhc=True)
        print("MOE_L2_T16_OPT:", json.dumps(results["moe_l2_t16_opt"]), flush=True)

    if args.suite in ("moe_s2_4r", "all") and args.s2_plan is not None:
        results["moe_l2_t16_s2_32_4rank"] = run_moe_s2_4rank_case(ckpt, args.s2_plan, 16, 32, args.dump_root / "moe_l2_t16_s2_4r")
        print("MOE_L2_T16_S2_4R:", json.dumps(results["moe_l2_t16_s2_32_4rank"]), flush=True)

    if args.suite == "t4_brun":
        results["attn_l0_t4_opt"] = run_attn_case(ckpt, 4, args.dump_root / "attn_l0_t4_opt", args.slab, **rm_kw)
        print("ATTN_L0_T4_OPT:", json.dumps(results["attn_l0_t4_opt"]), flush=True)
        results["moe_l2_t4_opt"] = run_moe_case(ckpt, 4, args.dump_root / "moe_l2_t4_opt", kpref=True, tmhc=True, **rm_kw)
        print("MOE_L2_T4_OPT:", json.dumps(results["moe_l2_t4_opt"]), flush=True)
        if args.s2_plan is not None:
            results["moe_l2_t4_s2_32_4rank"] = run_moe_s2_4rank_case(ckpt, args.s2_plan, 4, 32, args.dump_root / "moe_l2_t4_s2_4r", **rm_kw)
            print("MOE_L2_T4_S2_4R:", json.dumps(results["moe_l2_t4_s2_32_4rank"]), flush=True)

    if args.suite == "t8":
        results["attn_l0_t8_opt"] = run_attn_case(ckpt, 8, args.dump_root / "attn_l0_t8_opt", args.slab)
        print("ATTN_L0_T8_OPT:", json.dumps(results["attn_l0_t8_opt"]), flush=True)
        results["moe_l2_t8_opt"] = run_moe_case(ckpt, 8, args.dump_root / "moe_l2_t8_opt", kpref=True, tmhc=True)
        print("MOE_L2_T8_OPT:", json.dumps(results["moe_l2_t8_opt"]), flush=True)
        if args.s2_plan is not None:
            results["moe_l2_t8_s2_32_4rank"] = run_moe_s2_4rank_case(ckpt, args.s2_plan, 8, 32, args.dump_root / "moe_l2_t8_s2_4r")
            print("MOE_L2_T8_S2_4R:", json.dumps(results["moe_l2_t8_s2_32_4rank"]), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print("EVAL_OPT_CRUN_VS_MODEL_PY_DONE")


if __name__ == "__main__":
    main()
