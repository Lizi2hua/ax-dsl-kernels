#!/usr/bin/env python3
"""Offline CPU Ahead-of-Time (AOT) Precompiler for DeepSeek-V4.1-Flash on AX8860.

Compiles `.compiled.axmodel` artifacts on a multi-core CPU host with ZERO NPU dependency,
matching the target board `axnn` version/commit so every artifact is a 100% cache-key hit
when deployed onto AX8860 boards with `--strict-aot`.

Exports a deterministic `aot_manifest.json` with SHA256 checksums for fail-fast verification
and pure-C++ loading. Strictly adheres to repository hygiene (no hardcoded paths or IPs).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _compile_one_task(task: dict) -> dict:
    """Worker entrypoint: compile one `.compiled.axmodel` offline on CPU."""
    t0 = time.perf_counter()
    board_ver = task["board_axnn_version"]
    board_commit = task["board_axnn_commit"]
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pin axnn version/commit to match target AX8860 board cache keys bit-for-bit
    import axnn.yamain.command.version as ver_mod

    if board_ver:
        ver_mod.version = lambda _v=board_ver: _v
    if board_commit:
        ver_mod.commit = lambda _c=board_commit: _c

    import torch
    import axnn.dsl as ax
    from axnn.dsl.builder_ import ctx
    from axnn.dsl.cache import resolve_external_vars
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
    from models.deepseek_v4_1_flash.kernels.attention_opt import (
        attention_opt,
        dsv41_coarse_to_fine_indexer_64k_c4,
    )
    from models.deepseek_v4_1_flash.kernels.dspark_c4 import dsv41_dspark_fused_tail_c4
    from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
    from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
    from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import (
        _make_attn_weights,
        _make_moe_weights,
        _patch_dynamic_ld_compat,
    )

    _patch_dynamic_ld_compat()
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

        if kind == "moe":
            fn = ax.builder(**kw_b)(moe_opt.func)
            fn[4, 4]
            nh = task["n_hot"]
            mw, lut = _make_moe_weights("cpu", n_hot=nh, rows=rows, precision=prec)
            msc = {
                "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
                "post": torch.empty((rows, 4), dtype=torch.float32),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
            }
            if rows >= 16:
                msc["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16)
            call_kw = {
                **mw,
                **msc,
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "valid": torch.ones((rows,), dtype=torch.uint8),
                "next_pre": torch.empty((rows, 4), dtype=torch.float32),
                "rank": task.get("rank", 0),
                "expert_remap_lut": lut,
                "opt_k_prefetch_routed": task.get("opt_kp", False),
                "opt_tiled_mhc": task.get("opt_tm", False),
            }
            if task.get("with_prev", True):
                call_kw.update(
                    prev_branch=torch.zeros((rows, 5120), dtype=torch.bfloat16),
                    prev_post=torch.zeros((rows, 4), dtype=torch.float32),
                    prev_comb=torch.zeros((rows, 4, 4), dtype=torch.float32),
                    residual_out=torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                )
        elif kind == "attn":
            fn = ax.builder(**kw_b)(attention_opt.func)
            fn[4, 4]
            li = task["layer"]
            ctx_len = task["context_len"]
            verify = task.get("verify", True)
            main_rows = task.get("main_rows", rows)
            aw = _make_attn_weights(li, "cpu", prefill_2d=not verify, precision=prec)
            st = cache_operands(li, ctx_len, rows, random_history=False)
            asc = {
                "partial": torch.empty((main_rows, 5120), dtype=torch.bfloat16),
                "post": torch.empty((rows, 4), dtype=torch.float32),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
            }
            call_kw = {
                **aw,
                **st,
                **asc,
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "next_pre": torch.empty((rows, 4), dtype=torch.float32),
                "query_start": 0,
                "target_verify": verify,
                "opt_prefetch_q_all_index": True,
                "opt_shard_index": task.get("opt_shard_index", True),
                "opt_share_verify_index": task.get("opt_share_verify_index", True),
                "opt_preselected": task.get("opt_preselected", False),
                "opt_prefetch_proj": True,
                "opt_proj_slab": task.get("slab", 256),
            }
            if task.get("with_prev", True):
                call_kw.update(
                    prev_branch=torch.zeros((rows, 5120), dtype=torch.bfloat16),
                    prev_post=torch.zeros((rows, 4), dtype=torch.float32),
                    prev_comb=torch.zeros((rows, 4, 4), dtype=torch.float32),
                    residual_out=torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                )
            _ = describe_layer(li).mode
        elif kind == "c2f":
            fn = ax.builder(**kw_b)(dsv41_coarse_to_fine_indexer_64k_c4.func)
            fn[4, 4]
            n_pages = task["context_len"] // 64
            call_kw = dict(
                q_idx=torch.zeros((rows, 128), dtype=torch.bfloat16),
                coarse_k=torch.zeros((n_pages, 128), dtype=torch.bfloat16),
                fine_k=torch.zeros((n_pages, 64, 128), dtype=torch.bfloat16),
                top_pages_out=torch.empty((rows, 256), dtype=torch.int32),
                top_tokens_out=torch.empty((rows, 512), dtype=torch.int32),
            )
            if task.get("valid_pages_mask", False):
                call_kw["valid_pages"] = torch.full((rows,), n_pages, dtype=torch.int32)
        elif kind == "lm_head":
            fn = ax.builder(**kw_b)(dsv41_final_mhc_lm_head_c4.func)
            fn[4, 4]
            out_lg = (
                torch.empty((rows, 32320), dtype=torch.bfloat16)
                if task.get("with_logits", False)
                else None
            )
            call_kw = dict(
                residual=torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                incoming_pre=torch.zeros((rows, 4), dtype=torch.float32),
                norm_weight=torch.ones((5120,), dtype=torch.bfloat16),
                head_weight=torch.zeros((32320, 5120), dtype=torch.bfloat16),
                head_scale=None,
                out_logits=out_lg,
                local_max_val=torch.empty((rows, 4), dtype=torch.float32),
                local_argmax=torch.empty((rows, 4), dtype=torch.int32),
                vocab_offset=task.get("vocab_offset", 0),
            )
        elif kind == "dspark":
            fn = ax.builder(**kw_b)(dsv41_dspark_fused_tail_c4.func)
            fn[4, 4]
            call_kw = dict(
                residual_draft=torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                incoming_pre=torch.zeros((rows, 4), dtype=torch.float32),
                norm_w=torch.ones((5120,), dtype=torch.bfloat16),
                head_w=torch.zeros((32320, 5120), dtype=torch.float8_e4m3fn),
                head_scale=torch.full((32320, 160), 120, dtype=torch.uint8).view(torch.float8_e8m0fnu),
                local_top2_val=torch.empty((rows, 8), dtype=torch.float32),
                local_top2_id=torch.empty((rows, 8), dtype=torch.int32),
                vocab_offset=task.get("vocab_offset", 0),
            )
        else:
            raise ValueError(f"Unknown task kind: {kind}")

        fn._initialize_cache_metadata()
        grid_shape, backend_name, core_num = fn._launch
        ck, _ = fn._cache_key_generator.gen_cache_key(
            (),
            call_kw,
            grid_shape,
            backend_name,
            core_num,
            ctx.configured_chip_num,
            0,
            fn._enable_cross_block_idma_prefetch,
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
        "path": str(out_p),
        "filename": out_p.name,
        "size_bytes": out_p.stat().st_size,
        "hit": hit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_task_list(args: argparse.Namespace) -> list[dict]:
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
    from models.deepseek_v4_1_flash.tools.aot_runtime import AOTManifest

    tasks: list[dict] = []
    prec = args.precision
    base = dict(
        out_dir=str(args.out_dir),
        precision=prec,
        board_axnn_version=args.board_axnn_version,
        board_axnn_commit=args.board_axnn_commit,
    )
    decode_rows = tuple(int(x) for x in args.decode_rows.split(",") if x.strip())
    contexts = tuple(int(x) for x in args.contexts.split(",") if x.strip())

    for rows in decode_rows:
        # 1. E2E 4-chip Decode MoE (h0 + h32, all 4 EP ranks)
        for nh in (0, 32):
            for r in range(4):
                tasks.append({
                    **base, "kind": "moe", "rows": rows, "n_hot": nh, "rank": r, "with_prev": True,
                    "logical_key": AOTManifest.make_key(f"moe_opt_r{r}", precision=prec, rows=rows, n_hot=nh),
                })
        # 2. E2E 4-chip Decode Attention across requested contexts
        for ctx_len in contexts:
            layers = (0, 2, 3, 20, 21, 24) if ctx_len == 4096 else ((2, 3, 20) if ctx_len == 16384 else (2, 3, 20, 21, 24))
            use_c2f = ctx_len >= 65536
            for li in layers:
                presel = use_c2f and li in (2, 20, 24)
                mode = f"{describe_layer(li).mode}_L{li:02d}"
                tasks.append({
                    **base, "kind": "attn", "rows": rows, "layer": li, "context_len": ctx_len,
                    "verify": True, "opt_share_verify_index": not presel, "opt_preselected": presel,
                    "slab": args.slab, "with_prev": True,
                    "logical_key": AOTManifest.make_key(
                        "attention_opt", precision=prec, rows=rows, mode=mode,
                        context_len=ctx_len, c2f=presel, slab=args.slab,
                    ),
                })
        # 3. C2F Indexer (both legacy valid_pages=None and dynamic valid_pages mask)
        for ctx_len in (c for c in contexts if c >= 65536):
            for vpm in (False, True):
                tasks.append({
                    **base, "kind": "c2f", "rows": rows, "context_len": ctx_len, "valid_pages_mask": vpm,
                    "logical_key": AOTManifest.make_key(
                        "c2f_indexer", precision="bf16", rows=rows, context_len=ctx_len, valid_pages_mask=vpm,
                    ),
                })
        # 4. E2E Tails (LM-Head argmax + DSpark across all 4 TP4 ranks)
        for r in range(4):
            tasks.append({
                **base, "kind": "lm_head", "rows": rows, "with_logits": False, "vocab_offset": r * 32320,
                "logical_key": AOTManifest.make_key(f"lm_head_r{r}", precision="bf16", rows=rows),
            })
            tasks.append({
                **base, "kind": "dspark", "rows": rows, "vocab_offset": r * 32320,
                "logical_key": AOTManifest.make_key(f"dspark_tail_r{r}", precision="mxfp8", rows=rows),
            })

    # 5. Optional 40-Layer Accuracy Audit variants (prefix=0, prev_branch=None, full logits)
    if args.include_accuracy_audit:
        acc_rows = tuple(int(x) for x in args.accuracy_rows.split(",") if x.strip())
        for rows in acc_rows:
            for li in (0, 2, 3, 20, 21, 24):
                mode = f"{describe_layer(li).mode}_L{li:02d}"
                tasks.append({
                    **base, "kind": "attn", "rows": rows, "layer": li, "context_len": 0,
                    "verify": True, "opt_shard_index": False, "opt_share_verify_index": False,
                    "opt_preselected": False, "slab": args.slab, "with_prev": False,
                    "logical_key": AOTManifest.make_key(
                        "attention_opt_acc", precision=prec, rows=rows, mode=mode, slab=args.slab,
                    ),
                })
            for r in range(4):
                tasks.append({
                    **base, "kind": "moe", "rows": rows, "n_hot": 32, "rank": r, "with_prev": False,
                    "opt_kp": rows <= 8, "opt_tm": rows <= 8,
                    "logical_key": AOTManifest.make_key(
                        f"moe_opt_acc_r{r}", precision=prec, rows=rows, n_hot=32,
                    ),
                })
                tasks.append({
                    **base, "kind": "lm_head", "rows": rows, "with_logits": True, "vocab_offset": r * 32320,
                    "logical_key": AOTManifest.make_key(f"lm_head_logits_r{r}", precision="bf16", rows=rows),
                })

    # 6. Optional Prefill T=256 (4-chip query sharding: main_rows=64)
    if args.include_prefill:
        tasks.append({
            **base, "kind": "moe", "rows": 256, "n_hot": 0, "with_prev": True,
            "logical_key": AOTManifest.make_key("moe_opt_prefill", precision=prec, rows=256),
        })
        for ctx_len, layers in ((4096, (0, 2, 3, 20, 21, 24)), (16384, (2, 3, 20))):
            for li in layers:
                mode = f"{describe_layer(li).mode}_L{li:02d}"
                tasks.append({
                    **base, "kind": "attn", "rows": 256, "main_rows": 64, "layer": li, "context_len": ctx_len,
                    "verify": False, "opt_share_verify_index": False, "opt_preselected": False,
                    "slab": args.slab, "with_prev": True,
                    "logical_key": AOTManifest.make_key(
                        "attention_opt_prefill", precision=prec, rows=256, mode=mode,
                        context_len=ctx_len, slab=args.slab,
                    ),
                })

    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel Offline CPU AOT Precompiler for AX8860")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .compiled.axmodel files")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Output manifest.json path")
    ap.add_argument("--precision", choices=("native", "mxfp4"), default="native")
    ap.add_argument("--decode-rows", default="4,8,16,32", help="Comma-separated Decode T buckets")
    ap.add_argument("--contexts", default="4096,16384,65536,131072,262144", help="Comma-separated KV capacities")
    ap.add_argument("--slab", type=int, default=256)
    ap.add_argument("--include-accuracy-audit", action="store_true", help="Also compile 40L accuracy-audit variants")
    ap.add_argument("--accuracy-rows", default="32", help="Comma-separated T values for 40L accuracy variants")
    ap.add_argument("--include-prefill", action="store_true", help="Also compile T=256 Prefill (4K/16K) variants")
    ap.add_argument("--board-axnn-version", default="9.0", help="Target board axnn version() string")
    ap.add_argument("--board-axnn-commit", default="bcbe6d96", help="Target board axnn commit() string")
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) // 4)))
    args = ap.parse_args()

    from models.deepseek_v4_1_flash.tools.aot_runtime import AOTManifest

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_task_list(args)
    print(
        f"Offline AOT Precompile: {len(tasks)} models | prec={args.precision} | "
        f"board_axnn={args.board_axnn_version}@{args.board_axnn_commit} | workers={args.workers}",
        flush=True,
    )

    t_all = time.perf_counter()
    manifest = AOTManifest(
        metadata={
            "precision": args.precision,
            "decode_rows": [int(x) for x in args.decode_rows.split(",") if x.strip()],
            "contexts": [int(x) for x in args.contexts.split(",") if x.strip()],
            "slab": args.slab,
            "board_axnn_version": args.board_axnn_version,
            "board_axnn_commit": args.board_axnn_commit,
        }
    )

    done = 0
    failed: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_compile_one_task, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            done += 1
            try:
                res = fut.result()
                manifest.record(res["logical_key"], Path(res["path"]), cache_key=res["cache_key"])
                tag = "HIT " if res["hit"] else "COMP"
                lk, fn, sz, dt = res["logical_key"], res["filename"], res["size_bytes"] // 1024, res["elapsed_s"]
                print(f"[{done:3d}/{len(tasks)}] {tag} {lk:62s} -> {fn} ({sz:4d} KB, {dt:5.1f}s)", flush=True)
            except Exception as exc:
                lk = t["logical_key"]
                failed.append((lk, repr(exc)))
                print(f"[{done:3d}/{len(tasks)}] FAIL {lk}: {exc}", flush=True)

    manifest_path = args.manifest_out or (args.out_dir / f"aot_manifest_{args.precision}.json")
    manifest.save(manifest_path)
    missing = manifest.verify_all_present(args.out_dir, check_sha256=True)
    print(
        f"OFFLINE AOT COMPLETE: {len(manifest.entries)}/{len(tasks)} ok, {len(failed)} failed, "
        f"{len(missing)} missing/corrupt | manifest={manifest_path} | wall={time.perf_counter()-t_all:.1f}s",
        flush=True,
    )
    if failed or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
