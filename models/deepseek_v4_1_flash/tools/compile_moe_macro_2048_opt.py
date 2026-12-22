#!/usr/bin/env python3
"""Compile T=2048 EP4 Macro-Prefill MoE (lanes=128) for native / hybrid4 / nvfp4."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
npu_dir = os.environ.get("NPU_CODEBASE_DIR")
if npu_dir:
    for sub in ("ax-kernels", "axnn"):
        p_sub = str(Path(npu_dir) / sub)
        if p_sub not in sys.path:
            sys.path.insert(0, p_sub)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compile_rank(rank: int, prec: str, out_dir_str: str, moe_tp: int = 1, lanes: int = 64) -> tuple[str, dict]:
    import torch
    import axnn.dsl as ax
    from axnn.backend import BACKEND
    from axnn.backend.base import GenOption
    from axnn.yamain.neu_wrapper import wrap
    from ax_kernels.utils import token_slice
    import importlib
    upstream_moe = importlib.import_module("ax_kernels.deepseek_v4_1_flash_c4.moe")
    from models.deepseek_v4_1_flash.kernels import linear_opt
    from models.deepseek_v4_1_flash.kernels.moe_opt import _route_and_init_accumulator_short_prefill
    from models.deepseek_v4_1_flash.kernels.moe_macro_opt import routed_macro_prefill_compacted
    from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import neulink_all_reduce_pingpong_bf16
    from models.deepseek_v4_1_flash.kernels.supergraph_opt import install_supergraph_neulink_hook
    from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
    from models.deepseek_v4_1_flash.tools import compile_p2_layer_fused_aot as cp2
    from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_moe_weights

    # Route upstream moe.py linear calls through linear_opt so NVFP4-G16 (fp8_e4m3 scale, w_scale2=1/64) works natively.
    upstream_moe.linear = linear_opt.linear

    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = 2048
    filename = f"moe_macro_2048_{prec}_nl_r{rank}.axmodel"
    dst = out_dir / filename
    pt_path = out_dir / f"{filename}.patch_table.txt"
    key = f"k=moe_prefill_opt_r{rank}|prec={prec}|T=2048|h=0"
    if dst.exists() and dst.stat().st_size > 1000 and pt_path.exists() and pt_path.stat().st_size > 100:
        nbytes = dst.stat().st_size
        sites = sum(1 for l in pt_path.read_text().splitlines() if l.strip() and not l.startswith("#"))
        return key, {
            "filename": filename, "patch_table": pt_path.name,
            "bytes": nbytes, "sha256": _sha256(dst), "sec": 0.0,
            "neulink_fused": True, "neulink_parity": "odd", "neulink_sym_slot": "moe", "patch_sites": sites,
        }

    t0 = time.perf_counter()

    def moe_macro_2048(
        residual, incoming_pre, valid, hc, hc_scale, base, gain, norm,
        router_shared_gate_up, router_shared_scale, bias,
        shared_down, shared_down_scale,
        expert_gate_up, expert_gate_up_scale,
        expert_down, expert_down_scale,
        partial, post, comb, next_pre,
        rank=0, tmp_x=None, prev_branch=None, prev_post=None, prev_comb=None,
        residual_out=None, router_bf16=None,
        even_s1_b=None, even_s1_a=None, even_s2_b=None, even_s2_a=None,
        odd_s1_b=None, odd_s1_a=None, odd_s2_b=None, odd_s2_a=None,
        chip_id: int = 0,
    ):
        r_n, _, hidden = residual.shape
        core = ax.program_id(0)
        columns = token_slice(core, 4, hidden)
        gate_weights = (expert_gate_up, expert_gate_up_scale)
        down_weights = (expert_down, expert_down_scale)
        shared_down_weights = (shared_down[columns], shared_down_scale[columns])
        previous = prev_branch, prev_post, prev_comb, residual_out
        mhc = (residual, incoming_pre, hc, hc_scale, base, gain, norm, next_pre, post, comb, previous)
        ids, probs, accumulator = _route_and_init_accumulator_short_prefill(
            tmp_x, valid, router_shared_gate_up, router_shared_scale, bias,
            shared_down_weights, columns, mhc=mhc, router_bf16=router_bf16,
        )
        _exp_cnt = expert_gate_up.shape[0]
        _ep_rank = 0 if _exp_cnt == 384 else ((rank // 2) if _exp_cnt == 192 else rank)
        total = routed_macro_prefill_compacted(tmp_x, ids, probs, gate_weights, down_weights, accumulator, _ep_rank, lanes=lanes)
        ax.dsl.store(total[:r_n], r=partial[:, columns])
        neulink_all_reduce_pingpong_bf16(
            partial,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            rank=chip_id, parity="odd", chunk_rows=128,
        )
        return partial, next_pre, post, comb, residual_out

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix="m2048_") as td:
        ax.init(chip_num=4, chip_id=rank)
        dump = Path(td) / "dump"
        fn = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)(
            moe_macro_2048
        )
        fn[4, 4]
        mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision=prec, moe_tp=moe_tp)
        call_kw = {
            **mw,
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "post": torch.empty((rows, 4), dtype=torch.float32),
            "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
            "tmp_x": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
            "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
            "valid": torch.ones((rows,), dtype=torch.uint8),
            "next_pre": torch.empty((rows, 4), dtype=torch.float32),
            "rank": rank,
            "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
            "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
            "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
            "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
            **cfa.make_signal_descriptors(),
            "chip_id": rank,
        }
        asm_orig, backend = fn._compile_neulink_brun((), call_kw)
        metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_path)

    dt = round(time.perf_counter() - t0, 1)
    nbytes = dst.stat().st_size
    return key, {
        "filename": filename, "patch_table": pt_path.name,
        "bytes": nbytes, "sha256": _sha256(dst), "sec": dt,
        "neulink_fused": True, "neulink_parity": "odd", "neulink_sym_slot": "moe",
        "patch_sites": sites, "peak_gprs": metrics.get("peak_gprs_used"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--precision", choices=("native", "hybrid4", "nvfp4"), required=True)
    ap.add_argument("--moe-tp", type=int, choices=[1, 2, 4], default=1)
    ap.add_argument("--lanes", type=int, choices=[32, 64, 128], default=64)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(compile_rank, r, args.precision, args.out_dir, args.moe_tp, args.lanes): r for r in range(4)}
        for fut in as_completed(futs):
            k, v = fut.result()
            entries[k] = v
            print(f"[PASS] {k} -> {v['filename']} ({v['bytes'] / 1e6:.2f}MB, {v['sec']}s)", flush=True)
    out_j = Path(args.out_dir) / f"moe_macro_2048_{args.precision}.json"
    out_j.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_j}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
