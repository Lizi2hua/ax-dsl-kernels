#!/usr/bin/env python3
"""Compile official CED 20L Layer-20 KV/Index writer (`ced_l20_kv_write_opt`, T=256)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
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

import torch
import axnn.dsl as ax
from axnn.backend.base import GenOption
from axnn.yamain.neu_wrapper import wrap
from axnn.backend import BACKEND
from models.deepseek_v4_1_flash.kernels.ced_project_c4 import ced_l20_kv_write_opt
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools.compile_p4_supergraph_aot import _kv_cap_per_seq
from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_attn_weights


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--precision", choices=("native", "hybrid4", "mxfp4", "nvfp4"), required=True)
    ap.add_argument("--context-len", type=int, default=4096)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--rows", type=int, default=256)
    args = ap.parse_args()

    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = args.rows
    cap_per_seq = _kv_cap_per_seq(args.context_len, 1)
    main_cap = args.max_slots * cap_per_seq + 1

    aw = _make_attn_weights(20, "cpu", prefill_2d=True, precision=args.precision)
    kw = {
        "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
        "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "pair_a_idx": torch.arange(rows, dtype=torch.int32),
        "pair_b_idx": torch.arange(rows, dtype=torch.int32),
        "main_write_dest": torch.arange(rows, dtype=torch.int32),
        "ccos": torch.ones((rows, 32), dtype=torch.float32),
        "csin": torch.zeros((rows, 32), dtype=torch.float32),
        "hc": aw["hc"],
        "hc_scale": aw.get("hc_scale"),
        "base": aw["base"],
        "gain": aw["gain"],
        "norm": aw["norm"],
        "wc": aw["wc"],
        "sc": aw["sc"],
        "nc": aw["nc"],
        "wk": aw["wk"],
        "sk": aw["sk"],
        "nk": aw["nk"],
        "main": torch.zeros((main_cap, 256), dtype=torch.uint8),
        "main_scale": torch.full((main_cap, 32), 120, dtype=torch.uint8).view(torch.float8_e4m3fn),
        "index": torch.zeros((main_cap, 64), dtype=torch.uint8),
        "index_scale": torch.full((main_cap, 4), 120, dtype=torch.uint8),
        "next_pre": torch.empty((rows, 4), dtype=torch.float32),
        "post": torch.empty((rows, 4), dtype=torch.float32),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
        "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
        "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
    }

    fname = f"ced_l20_kv_write_{args.precision}_t{rows}_ctx{args.context_len}_s{args.max_slots}.axmodel"
    dst = out_dir / fname
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix="ced_l20_") as td:
        dump = Path(td) / "dump"
        fn = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)(
            ced_l20_kv_write_opt.func
        )
        fn[4, 4]
        asm_orig, backend = fn._compile_neulink_brun((), kw)
        for name, spec in asm_orig.io_specs.items():
            if name.endswith("_offset"):
                asm_orig.buffers[name] = bytes(spec.size)
        wrap(backend.serialize(asm_orig, GenOption()), BACKEND.AX8860, dst)

    el = round(time.perf_counter() - t0, 1)
    lkey = f"k=ced_l20_kv_write_opt|prec={args.precision}|T={rows}|ctx={args.context_len}|slots={args.max_slots}"
    entry = {"filename": fname, "bytes": dst.stat().st_size, "sha256": _sha256(dst)}
    meta_path = out_dir / f"ced_entry_{args.precision}_ctx{args.context_len}_s{args.max_slots}.json"
    meta_path.write_text(json.dumps({lkey: entry}, indent=2) + "\n")
    print(f"[PASS] {fname} ({el}s, {dst.stat().st_size/1e6:.2f}MB) -> {lkey}", flush=True)


if __name__ == "__main__":
    main()
