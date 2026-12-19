#!/usr/bin/env python3
"""Prefill Offline AOT Precompiler for DeepSeek-V4.1-Flash on AX8860.

Compiles:
  - High-throughput Prefill kernels: moe_prefill_opt (T=64/128/256) + attention_prefill_opt (T=128/256)
  - Optional full hybrid4 Decode+Prefill suite (T=8/16/32/64 attention_batched_opt + moe_opt + Prefill)
Exports a clean delta manifest JSON with SHA256 checksums for merging with Wave-3 LM-Head/MTP artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compile_one(task: dict) -> dict:
    t0 = time.perf_counter()
    import axnn.yamain.command.version as ver_mod

    ver_mod.version = lambda _v=task["board_ver"]: _v
    ver_mod.commit = lambda _c=task["board_commit"]: _c

    import torch
    import axnn.dsl as ax
    from axnn.dsl.builder_ import ctx
    from axnn.dsl.cache import resolve_external_vars
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
    from models.deepseek_v4_1_flash.kernels.attention_batched_opt import attention_batched_opt
    from models.deepseek_v4_1_flash.kernels.attention_prefill_opt import attention_prefill_opt, attention_prefill_swa256_opt
    from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
    from models.deepseek_v4_1_flash.kernels.moe_prefill_opt import moe_prefill_opt
    from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import (
        _make_attn_weights,
        _make_moe_weights,
        _patch_dynamic_ld_compat,
    )

    _patch_dynamic_ld_compat()
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = task["kind"]
    rows = task["rows"]
    prec = task["precision"]

    with tempfile.TemporaryDirectory() as dump_tmp:
        kw_b = dict(
            run_mode=ax.RunMode.BRUN,
            enable_cache=True,
            check=ax.Check.NO_CHECK,
            cache_path=str(out_dir),
            dump_path=dump_tmp,
        )
        if kind == "moe_opt":
            fn = ax.builder(**kw_b)(moe_opt.func)
            fn[4, 4]
            mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision=prec)
            call_kw = {
                **mw,
                "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
                "post": torch.empty((rows, 4), dtype=torch.float32),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "valid": torch.ones((rows,), dtype=torch.uint8),
                "next_pre": torch.empty((rows, 4), dtype=torch.float32),
                "rank": task["rank"],
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
                "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                "opt_k_prefetch_routed": False,
                "opt_tiled_mhc": False,
            }
            if rows >= 16:
                call_kw["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16)
        elif kind == "moe_prefill_opt":
            fn = ax.builder(**kw_b)(moe_prefill_opt.func)
            fn[4, 4]
            mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision=prec)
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
                "rank": task["rank"],
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
                "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                "lanes": task.get("lanes", 16 if rows <= 128 else 32),
                "opt_k_prefetch": False,
                "opt_merge_down_spans": True,
            }
        elif kind in ("attention_batched_opt", "attention_prefill_opt"):
            layer = task["layer"]
            with_carry = task.get("carry", False)
            desc = describe_layer(layer)
            mode = desc.mode
            ratio = desc.ratio
            cap_per_seq = 4096 if ratio == 2 else 8192
            max_slots = 8
            swa_cap = max_slots * 256 + 1
            main_cap = max_slots * cap_per_seq + 1
            target_fn = attention_batched_opt.func if kind == "attention_batched_opt" else (attention_prefill_swa256_opt.func if (rows >= 256 and mode == "swa") else attention_prefill_opt.func)
            fn = ax.builder(**kw_b)(target_fn)
            fn[4, 4]
            aw = _make_attn_weights(layer, "cpu", prefill_2d=False, precision=prec)
            call_kw = {
                **aw,
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "positions": torch.arange(rows, dtype=torch.int32),
                "cos": torch.ones((rows, 32), dtype=torch.float32),
                "sin": torch.zeros((rows, 32), dtype=torch.float32),
                "swa_base": torch.zeros((rows,), dtype=torch.int32),
                "swa_write_dest": torch.arange(rows, dtype=torch.int32),
                "main_base": torch.zeros((rows,), dtype=torch.int32),
                "pair_a_idx": torch.zeros((rows,), dtype=torch.int32),
                "pair_b_idx": torch.zeros((rows,), dtype=torch.int32),
                "main_write_dest": torch.zeros((rows,), dtype=torch.int32),
                "ccos": torch.ones((rows, 32), dtype=torch.float32),
                "csin": torch.zeros((rows, 32), dtype=torch.float32),
                "swa": torch.zeros((swa_cap, 512), dtype=torch.float8_e4m3fn),
                "swa_scale": torch.full((swa_cap, 16), 120, dtype=torch.uint8),
                "main": torch.zeros((main_cap, 256), dtype=torch.uint8) if mode != "swa" else None,
                "main_scale": torch.full((main_cap, 32), 120, dtype=torch.uint8).view(torch.float8_e4m3fn) if mode != "swa" else None,
                "index": torch.zeros((main_cap, 64), dtype=torch.uint8) if mode != "swa" else None,
                "index_scale": torch.full((main_cap, 4), 120, dtype=torch.uint8) if mode != "swa" else None,
                "selected": torch.zeros((rows, 512), dtype=torch.int32) if mode != "swa" else None,
                "blocks": torch.zeros((rows, 2048), dtype=torch.int32) if mode in ("publish", "reindex") else None,
                "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
                "post": torch.empty((rows, 4), dtype=torch.float32),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
                "next_pre": torch.empty((rows, 4), dtype=torch.float32),
                "mode": mode,
                "ratio": ratio,
                "cap_per_seq": cap_per_seq,
                "valid_lengths": torch.ones((rows,), dtype=torch.int32) if mode != "swa" else None,
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
                "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                "carry_pool": torch.zeros((max_slots, 2, 512), dtype=torch.float32) if (with_carry and mode == "full") else None,
                "verify_carry": torch.empty((rows, 2, 512), dtype=torch.float32) if mode == "full" else None,
                "opt_prefetch_proj": True,
                "opt_proj_slab": 256,
            }
            if kind == "attention_prefill_opt":
                call_kw["tmp_q"] = torch.empty((rows, 32768), dtype=torch.bfloat16) if mode != "swa" else None
                call_kw["opt_preselected"] = task.get("opt_preselected", False)
        else:
            raise ValueError(f"Unknown kind: {kind}")

        fn._initialize_cache_metadata()
        grid_shape, backend_name, core_num = fn._launch
        ck, _ = fn._cache_key_generator.gen_cache_key(
            (), call_kw, grid_shape, backend_name, core_num,
            ctx.configured_chip_num, 0, fn._enable_cross_block_idma_prefetch,
            fn._use_mlir,
            resolve_external_vars(fn._cache_external_refs) if fn._cache_external_refs else None,
        )
        out_p = fn._cache_file_path(ck)
        hit = out_p.is_file()
        if not hit:
            fn._prepare_context((), call_kw, chip_id=0)
            fn._compile_graph()
            fn.dump_compiled_axmodel(out_p)

    return {
        "logical_key": task["logical_key"],
        "cache_key": ck,
        "filename": out_p.name,
        "size_bytes": out_p.stat().st_size,
        "sha256": _sha256(out_p),
        "hit": hit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest-out", required=True)
    ap.add_argument("--precision", choices=("native", "hybrid4"), required=True)
    ap.add_argument("--include-decode", action="store_true")
    ap.add_argument("--prefill-rows", default="128,256")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--board-ver", default="9.0")
    ap.add_argument("--board-commit", default="rsync")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prec = args.precision
    base = dict(out_dir=str(out_dir), precision=prec, board_ver=args.board_ver, board_commit=args.board_commit)
    tasks: list[dict] = []

    mode_layers = [
        (0, "swa_L00", False),
        (2, "full_L02", False),
        (2, "full_L02", True),
        (3, "reuse_L03", False),
        (20, "publish_L20", False),
        (21, "reuse_L21", False),
        (32, "reindex_L32", False),
    ]

    if args.include_decode:
        for rows in (8, 16, 32, 64):
            for layer, mname, carry in mode_layers:
                kname = "attention_batched_opt_carry" if carry else "attention_batched_opt"
                tasks.append({
                    **base, "kind": "attention_batched_opt", "rows": rows, "layer": layer, "carry": carry,
                    "logical_key": f"k={kname}|prec={prec}|T={rows}|mode={mname}|ctx=4096|slab=256",
                })
        for rows in (8, 16, 32):
            for r in range(4):
                tasks.append({
                    **base, "kind": "moe_opt", "rows": rows, "rank": r,
                    "logical_key": f"k=moe_opt_r{r}|prec={prec}|T={rows}|h=0",
                })

    # Always include compacted moe_prefill_opt for T=64 + prefill_rows
    pref_rows = [int(x) for x in args.prefill_rows.split(",") if x.strip()]
    for rows in sorted(set([64] + pref_rows)):
        lanes = 16 if rows <= 128 else 32
        for r in range(4):
            tasks.append({
                **base, "kind": "moe_prefill_opt", "rows": rows, "rank": r, "lanes": lanes,
                "logical_key": f"k=moe_prefill_opt_r{r}|prec={prec}|T={rows}|h=0",
            })

    for rows in pref_rows:
        for layer, mname, carry in mode_layers:
            if not carry and layer == 2:
                continue  # Prefill uses zero-replay carry_pool for full layers
            kname = "attention_prefill_opt_carry" if carry else "attention_prefill_opt"
            tasks.append({
                **base, "kind": "attention_prefill_opt", "rows": rows, "layer": layer, "carry": carry,
                "logical_key": f"k={kname}|prec={prec}|T={rows}|mode={mname}|ctx=4096|slab=256",
            })

    print(f"Compiling {len(tasks)} Prefill tasks (precision={prec}, workers={args.workers}) -> {out_dir}", flush=True)
    t_all = time.perf_counter()
    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_compile_one, t) for t in tasks]
        done = 0
        for f in as_completed(futs):
            res = f.result()
            done += 1
            lk = res.pop("logical_key")
            entries[lk] = res
            print(f"[{done:02d}/{len(tasks)}] {lk} -> {res['filename']} ({res['elapsed_s']}s hit={res['hit']})", flush=True)

    manifest = {
        "schema_version": 1,
        "count": len(entries),
        "metadata": {
            "precision": prec,
            "prefill_prefill": pref_rows,
            "zero_nonzero": True,
        },
        "entries": dict(sorted(entries.items())),
    }
    Path(args.manifest_out).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE {len(entries)} kernels in {time.perf_counter() - t_all:.1f}s -> {args.manifest_out}", flush=True)


if __name__ == "__main__":
    main()
