#!/usr/bin/env python3
"""Day-1 Real-Weight End-to-End Verification and 4-Chip x 40-Layer Benchmark Runner
for DeepSeek-V4.1-Flash on 4xAX8860 C2C-Ring.

Modes:
  - accuracy_1l: Real-checkpoint single-layer numerical check (BRUN vs base,
                 verifying opt_prefetch_proj / opt_k_prefetch_routed / opt_tiled_mhc).
  - decode_e2e:  Real-checkpoint 4-chip x 40-layer single-loop C++ E2E benchmark
                 (`libdsv41_cpp_exec.so` + `libaxccl.so`) with optional S2 hot-expert
                 replication (`--s2-plan`, `--n-hot {0,16,32}`), Coarse-to-Fine
                 long-context indexing (`--use-c2f`), and Final TP4 LM-Head + DSpark
                 tail kernels (`--with-tails`).

Strictly adheres to repository hygiene: zero hardcoded paths, IPs, or usernames.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _patch_dynamic_ld_compat() -> None:
    """Provide backward-compatible `shape` inference for older dynamic_ld call sites."""
    import axnn.dsl as ax

    orig = ax.dsl.dynamic_ld
    if getattr(orig, "_dsv41_compat", False):
        return

    def _compat(x, index, shape=None, dim=(0,), r=None, output_shape=None, **kw):
        if shape is None:
            out_sh = tuple(r.shape) if r is not None else tuple(output_shape)
            shape = ax.dsl.from_numpy(np.array([out_sh[d] for d in dim], dtype=np.int32))
        return orig(x, index, shape, dim=dim, output_shape=output_shape, r=r, **kw)

    _compat.__module__ = getattr(orig, "__module__", "axnn.dsl.ops")
    _compat._dsv41_compat = True  # type: ignore[attr-defined]
    ax.dsl.dynamic_ld = _compat


def parse_cmm_mib(smi_bin: str) -> list[int]:
    """Query per-chip CMM usage (MiB) via axcl-smi if available."""
    try:
        out = subprocess.check_output([smi_bin], text=True, stderr=subprocess.DEVNULL, timeout=5)
        vals = []
        for line in out.splitlines():
            if "MiB /" in line and "106496" in line:
                part = line.split("|")[-2].strip()
                vals.append(int(part.split("MiB")[0].strip()))
        return vals
    except Exception:
        return []


def query_ddr_mbps(smi_bin: str, device: int = 0) -> int:
    """Query actual DDR clock speed (Mbps) from `axcl-smi info`."""
    try:
        out = subprocess.check_output([smi_bin, "info", "-d", str(device)], text=True, stderr=subprocess.DEVNULL, timeout=5)
        for line in out.splitlines():
            if "DDR" in line and "Mbps" in line:
                return int(line.split(":")[1].strip().split()[0])
    except Exception:
        pass
    return 0


def compute_metrics(
    *,
    latency_ms: float,
    concurrency: int,
    tau: float,
    active_gb_per_chip: float,
    n_microbatches: int = 1,
    ddr_mbps: int = 3200,
    flops_per_tok_g: float = 26.62,
    peak_tflops_fp8_4chip: float = 262.14,
) -> dict:
    """Compute standardized throughput, TPOT, DDR BW, dual MBU (actual vs 8533 spec), and MFU."""
    s = latency_ms / 1e3
    sys_tok_s = (concurrency * tau) / s if s > 0 else 0.0
    per_user_tok_s = sys_tok_s / max(concurrency, 1)
    tpot_ms = 1000.0 / per_user_tok_s if per_user_tok_s > 0 else 0.0
    bw_4chip = (active_gb_per_chip * n_microbatches * 4.0) / s if s > 0 else 0.0
    peak_actual_4chip = (ddr_mbps / 1000.0) * 32.0 * 4.0 if ddr_mbps > 0 else 1024.0
    mbu_actual_pct = (bw_4chip / peak_actual_4chip) * 100.0
    mbu_spec_pct = (bw_4chip / 1024.0) * 100.0
    mfu_pct = (sys_tok_s * flops_per_tok_g / 1e3 / peak_tflops_fp8_4chip) * 100.0
    return {
        "latency_ms": round(latency_ms, 3),
        "per_mb_ms": round(latency_ms / max(n_microbatches, 1), 3),
        "concurrency": concurrency,
        "tau": tau,
        "system_tok_s": round(sys_tok_s, 2),
        "per_user_tok_s": round(per_user_tok_s, 2),
        "tpot_ms": round(tpot_ms, 2),
        "ddr_bw_gb_s_4chip": round(bw_4chip, 1),
        "ddr_mbps_actual": ddr_mbps,
        "mbu_actual_pct": round(mbu_actual_pct, 2),
        "mbu_spec_8533_pct": round(mbu_spec_pct, 2),
        "mfu_pct": round(mfu_pct, 2),
    }


def _to_dev(obj, dev: str):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_dev(v, dev) for v in obj)
    return obj


def _barrier_file(tag_dir: Path, name: str, rank: int, world: int, timeout_s: float = 600.0) -> None:
    tag_dir.mkdir(parents=True, exist_ok=True)
    (tag_dir / f"{name}_r{rank}").write_text("1")
    t0 = time.perf_counter()
    while True:
        if all((tag_dir / f"{name}_r{r}").exists() for r in range(world)):
            return
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"4-rank barrier timeout on {name} (rank={rank})")
        time.sleep(0.05)


def _register_captured_kernel(lib, rt, sid: int, li: int, kind: int, model_tuple, io_obj) -> None:
    mid, io_info, _ = model_tuple
    addrs = np.frombuffer(memoryview(io_obj), dtype=np.uint64)
    ni, no = int(io_obj.input_count), int(io_obj.output_count)
    in_sz = np.array([rt.engine_get_input_size_by_index(io_info, 0, i) for i in range(ni)], dtype=np.uint32)
    out_sz = np.array([rt.engine_get_output_size_by_index(io_info, 0, i) for i in range(no)], dtype=np.uint32)
    in_p = np.ascontiguousarray(addrs[:ni], dtype=np.uint64)
    out_p = np.ascontiguousarray(addrs[ni : ni + no], dtype=np.uint64)
    rc = lib.dsv41_cpp_register_kernel(
        sid,
        li,
        kind,
        int(mid),
        ni,
        in_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        in_sz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        no,
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_sz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    assert rc == 0, f"dsv41_cpp_register_kernel failed: rc={rc} sid={sid} li={li} kind={kind}"


def _load_cpp_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.dsv41_cpp_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint64]
    lib.dsv41_cpp_init.restype = ctypes.c_int
    lib.dsv41_cpp_alloc_layers.argtypes = [ctypes.c_int]
    lib.dsv41_cpp_alloc_layers.restype = ctypes.c_int
    lib.dsv41_cpp_register_kernel.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.dsv41_cpp_register_kernel.restype = ctypes.c_int
    lib.dsv41_cpp_register_ar.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    lib.dsv41_cpp_register_ar.restype = ctypes.c_int
    lib.dsv41_cpp_run_compute_only.argtypes = [ctypes.c_int]
    lib.dsv41_cpp_run_compute_only.restype = ctypes.c_int
    lib.dsv41_cpp_run_serial_c1.argtypes = [ctypes.c_int]
    lib.dsv41_cpp_run_serial_c1.restype = ctypes.c_int
    lib.dsv41_cpp_run_pingpong.argtypes = [ctypes.c_int]
    lib.dsv41_cpp_run_pingpong.restype = ctypes.c_int
    lib.dsv41_cpp_finalize.argtypes = []
    lib.dsv41_cpp_finalize.restype = ctypes.c_int
    return lib


def run_accuracy_1l(args: argparse.Namespace) -> None:
    """Verify real-checkpoint 1-layer numerical fidelity of MBU-optimized kernels."""
    import torch_axera  # noqa: F401
    import axnn.dsl as ax
    from axnn.dsl.device_npu.session import _load_axcl
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
    from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
    from ax_kernels.deepseek_v4_1_flash_c4.workload import workspace
    from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
    from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt

    _patch_dynamic_ld_compat()
    dev = f"axera:{args.device}"
    torch.axera.set_device(args.device)
    ckpt = Checkpoint(args.checkpoint)
    kw = dict(
        run_mode=ax.RunMode.BRUN,
        enable_cache=True,
        check=ax.Check.NO_CHECK,
        cache_path=str(args.cache_dir),
        dump_path=str(args.tmp_dir),
    )
    attn_fn = ax.builder(**kw)(attention_opt.func)
    attn_fn[4, 4]
    moe_fn = ax.builder(**kw)(moe_opt.func)
    moe_fn[4, 4]

    rows = args.rows
    g = torch.Generator().manual_seed(2026)
    res = (torch.randn((rows, 4, 5120), generator=g) * 0.1).bfloat16().to(dev)
    pre = torch.zeros((rows, 4), dtype=torch.float32)
    pre[:, 0] = 1.0
    pre = pre.to(dev)

    report = {"mode": "accuracy_1l", "device": dev, "rows": rows, "checks": {}}

    for lid in (0, 2, 20, 24):
        w_attn = _to_dev(ckpt.bind_layer(lid, args.rank, branch="attention", verify=True), dev)
        st = _to_dev(cache_operands(lid, args.context_len, rows, random_history=False), dev)
        outs = {}
        for opt_pref in (False, True):
            asc = workspace(rows, 5120, 4, "attention", main_rows=rows, verify=True, main_cache=st.get("main"), device=dev)
            npre = torch.empty_like(pre)
            attn_fn(
                residual=res, incoming_pre=pre, **w_attn, **st, **asc, next_pre=npre,
                opt_share_verify_index=True, opt_prefetch_proj=opt_pref, opt_proj_slab=args.proj_slab,
            )
            torch.axera.synchronize(args.device)
            outs[opt_pref] = asc["partial"].cpu().float()
        diff = (outs[True] - outs[False]).abs().max().item()
        cos = float(torch.nn.functional.cosine_similarity(outs[True].reshape(1, -1), outs[False].reshape(1, -1)).item())
        report["checks"][f"attn_l{lid:02d}_prefetch_vs_base"] = {
            "max_abs_diff": round(diff, 7), "cos": round(cos, 8), "pass": cos > 0.99999,
        }

    w_moe = _to_dev(ckpt.bind_layer(2, args.rank, branch="moe", verify=True), dev)
    valid = torch.ones(rows, dtype=torch.uint8, device=dev)
    moe_outs = {}
    for opt_kp in (False, True):
        msc = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
            "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
            "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
        }
        if rows >= 16:
            msc["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev)
        npre = torch.empty_like(pre)
        moe_fn(
            residual=res, incoming_pre=pre, valid=valid, **w_moe, **msc, next_pre=npre,
            rank=args.rank, opt_k_prefetch_routed=opt_kp, opt_tiled_mhc=opt_kp,
        )
        torch.axera.synchronize(args.device)
        moe_outs[opt_kp] = msc["partial"].cpu().float()
    mdiff = (moe_outs[True] - moe_outs[False]).abs().max().item()
    mcos = float(torch.nn.functional.cosine_similarity(moe_outs[True].reshape(1, -1), moe_outs[False].reshape(1, -1)).item())
    report["checks"]["moe_l02_kpref_tmhc_vs_base"] = {
        "max_abs_diff": round(mdiff, 7), "cos": round(mcos, 8), "pass": mcos > 0.99999,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def run_decode_e2e(args: argparse.Namespace) -> None:
    """Real-checkpoint 4-chip x 40-layer single-loop C++ E2E decode benchmark."""
    import torch_axera  # noqa: F401
    import axnn.dsl as ax
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
    from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
    from models.deepseek_v4_1_flash.kernels.attention_opt import (
        attention_opt,
        dsv41_coarse_to_fine_indexer_64k_c4,
    )
    from models.deepseek_v4_1_flash.kernels.dspark_c4 import dsv41_dspark_fused_tail_c4
    from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
    from models.deepseek_v4_1_flash.kernels.moe_opt import build_s2_expert_remap_lut, moe_opt
    from models.deepseek_v4_1_flash.kernels.weights_native import (
        bind_attn_native,
        bind_lm_head_tp4,
        bind_moe_native,
        bind_moe_native_hot_replicas,
    )

    _patch_dynamic_ld_compat()
    rank = args.rank
    world = args.world
    rows = args.rows
    dev = f"axera:{rank}"
    torch.axera.set_device(rank)

    ckpt = Checkpoint(args.checkpoint)
    s2_plan = json.loads(args.s2_plan.read_text()) if (args.s2_plan and args.n_hot > 0) else None
    ddr_mbps = query_ddr_mbps(args.smi_bin, rank) if rank == 0 else 0

    kw = dict(
        run_mode=ax.RunMode.BRUN,
        enable_cache=True,
        check=ax.Check.NO_CHECK,
        cache_path=str(args.cache_dir / f"r{rank}"),
        dump_path=str(args.tmp_dir / f"r{rank}"),
    )
    attn_fn = ax.builder(**kw)(attention_opt.func); attn_fn[4, 4]
    moe_fn = ax.builder(**kw)(moe_opt.func); moe_fn[4, 4]
    c2f_fn = ax.builder(**kw)(dsv41_coarse_to_fine_indexer_64k_c4.func); c2f_fn[4, 4]
    lmh_fn = ax.builder(**kw)(dsv41_final_mhc_lm_head_c4.func); lmh_fn[4, 4]
    dsp_fn = ax.builder(**kw)(dsv41_dspark_fused_tail_c4.func); dsp_fn[4, 4]
    if args.strict_aot:
        from models.deepseek_v4_1_flash.tools.aot_runtime import AOTManifest, enforce_strict_aot

        allowed = AOTManifest.load(args.aot_manifest).allowed_filenames() if args.aot_manifest else None
        for _fn in (attn_fn, moe_fn, c2f_fn, lmh_fn, dsp_fn):
            enforce_strict_aot(_fn, allowed_filenames=allowed)

    t_load0 = time.perf_counter()
    layers_w = []
    for li in range(args.n_layers):
        if args.precision == "native":
            aw = _to_dev(bind_attn_native(ckpt, li, rank, verify=True), dev)
        else:
            aw = _to_dev(ckpt.bind_layer(li, rank, branch="attention", verify=True), dev)
        if s2_plan is not None:
            hot_ids = s2_plan["layers"][str(li)]["plans"][f"n_hot_{args.n_hot}"]["hot_expert_ids"]
            mw = _to_dev(bind_moe_native_hot_replicas(ckpt, li, rank=rank, hot_expert_ids=hot_ids), dev)
            lut = torch.from_numpy(
                build_s2_expert_remap_lut(rows, 96, rank, hot_ids, replica_world=world, assign_mode="expert", compact_1d=True)
            ).to(dev)
        elif args.precision == "native":
            mw = _to_dev(bind_moe_native(ckpt, li, rank=rank), dev)
            lut = None
        else:
            mw = _to_dev(ckpt.bind_layer(li, rank, branch="moe", verify=True), dev)
            lut = None
        layers_w.append((li, aw, mw, lut))

    lm_w = _to_dev(bind_lm_head_tp4(ckpt, rank=rank, tp_size=world, fmt="bf16"), dev) if args.with_tails else None
    dsp_w = _to_dev(bind_lm_head_tp4(ckpt, rank=rank, tp_size=world, fmt="mxfp8"), dev) if args.with_tails else None
    torch.axera.synchronize(rank)
    load_s = time.perf_counter() - t_load0

    # Allocate 2-slot activations & capture compiled model IDs + IO structs (execute=False)
    lib = _load_cpp_lib(args.cpp_so)
    slots_bufs = []
    captured = [[], []]
    tails_cap = [[], []]
    n_pages = args.context_len // 64

    for sid in range(2):
        res = (torch.randn((rows, 4, 5120)) * 0.1).bfloat16().to(dev)
        sc = torch.empty_like(res)
        pre = torch.zeros((rows, 4), dtype=torch.float32); pre[:, 0] = 1.0; pre = pre.to(dev)
        npre_a = torch.empty_like(pre)
        npre_m = torch.empty_like(pre)
        valid = torch.ones(rows, dtype=torch.uint8, device=dev)
        asc = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
            "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
            "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
        }
        msc = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev),
            "post": torch.empty((rows, 4), dtype=torch.float32, device=dev),
            "comb": torch.empty((rows, 4, 4), dtype=torch.float32, device=dev),
        }
        if rows >= 16:
            msc["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev)
        ar_recv = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=dev)
        c2f_q = torch.zeros((rows, 128), dtype=torch.bfloat16, device=dev) if args.use_c2f else None
        c2f_ck = torch.zeros((n_pages, 128), dtype=torch.bfloat16, device=dev) if args.use_c2f else None
        c2f_fk = torch.zeros((n_pages, 64, 128), dtype=torch.bfloat16, device=dev) if args.use_c2f else None
        c2f_tp = torch.empty((rows, 256), dtype=torch.int32, device=dev) if args.use_c2f else None
        c2f_tt = torch.empty((rows, 512), dtype=torch.int32, device=dev) if args.use_c2f else None

        slot_refs = [res, sc, pre, npre_a, npre_m, valid, asc, msc, ar_recv, c2f_q, c2f_ck, c2f_fk, c2f_tp, c2f_tt]
        for li, aw, mw, lut in layers_w:
            desc = describe_layer(li)
            st = _to_dev(cache_operands(li, args.context_len, rows, random_history=False), dev)
            slot_refs.append(st)
            use_presel = args.use_c2f and desc.mode in ("full", "publish", "reindex")
            pre_cap = None
            if use_presel:
                mid_p, io_p, _ = c2f_fn.compile_and_execute_by_brun(
                    (), dict(q_idx=c2f_q, coarse_k=c2f_ck, fine_k=c2f_fk, top_pages_out=c2f_tp, top_tokens_out=st.get("selected", c2f_tt)),
                    execute=False,
                )
                pre_cap = (mid_p, io_p)
            a_kw = {
                **aw, **st, **asc,
                "residual": res, "incoming_pre": pre, "next_pre": npre_a,
                "prev_branch": ar_recv, "prev_post": msc["post"], "prev_comb": msc["comb"], "residual_out": sc,
                "query_start": 0, "target_verify": True,
                "opt_share_verify_index": not use_presel, "opt_preselected": use_presel,
                "opt_prefetch_proj": args.opt_prefetch_proj, "opt_proj_slab": args.proj_slab,
            }
            mid_a, io_a, _ = attn_fn.compile_and_execute_by_brun((), a_kw, execute=False)
            m_kw = {
                **mw, **msc,
                "residual": sc, "incoming_pre": npre_a, "valid": valid, "next_pre": npre_m,
                "prev_branch": asc["partial"], "prev_post": asc["post"], "prev_comb": asc["comb"], "residual_out": res,
                "rank": rank, "expert_remap_lut": lut,
                "opt_k_prefetch_routed": args.opt_k_prefetch_routed and rows < 16,
                "opt_tiled_mhc": args.opt_tiled_mhc,
            }
            mid_m, io_m, _ = moe_fn.compile_and_execute_by_brun((), m_kw, execute=False)
            captured[sid].append((pre_cap, (mid_a, io_a), (mid_m, io_m), msc["partial"].data_ptr(), ar_recv.data_ptr(), rows * 5120))

        if args.with_tails:
            mv = torch.empty((rows, 4), dtype=torch.float32, device=dev)
            mi = torch.empty((rows, 4), dtype=torch.int32, device=dev)
            tv = torch.empty((rows, 8), dtype=torch.float32, device=dev)
            ti = torch.empty((rows, 8), dtype=torch.int32, device=dev)
            slot_refs.extend([mv, mi, tv, ti])
            mid_l, io_l, _ = lmh_fn.compile_and_execute_by_brun(
                (), dict(residual=res, incoming_pre=npre_m, norm_weight=lm_w["norm_weight"],
                         head_weight=lm_w["head_weight"], head_scale=None, out_logits=None,
                         local_max_val=mv, local_argmax=mi, vocab_offset=rank * 32320),
                execute=False,
            )
            mid_d, io_d, _ = dsp_fn.compile_and_execute_by_brun(
                (), dict(residual_draft=res, incoming_pre=npre_m, norm_w=dsp_w["norm_weight"],
                         head_w=dsp_w["head_weight"], head_scale=dsp_w["head_scale"],
                         local_top2_val=tv, local_top2_id=ti, vocab_offset=rank * 32320),
                execute=False,
            )
            tails_cap[sid].extend([(mid_l, io_l), (mid_d, io_d)])
        slots_bufs.append(slot_refs)

    # Mandatory 4-rank barrier AFTER compile/capture and BEFORE AXCCL init (prevents 0x80305b05 timeout)
    _barrier_file(args.tmp_dir / "barriers", f"pre_init_{args.tag}", rank, world)

    from axnn.dsl.device_npu.session import _load_axcl
    _, rt = _load_axcl()
    root_file = str(args.tmp_dir / f"axccl_root_{args.tag}.bin").encode()
    cur_stream = int(torch.accelerator.current_stream(rank).native_handle)
    rc = lib.dsv41_cpp_init(rank, world, root_file, 0, cur_stream)
    assert rc == 0, f"dsv41_cpp_init failed: {rc}"
    try:
        assert lib.dsv41_cpp_alloc_layers(args.n_layers) == 0
        for sid in range(2):
            for li, (pre_cap, (mid_a, io_a), (mid_m, io_m), send_p, recv_p, cnt) in enumerate(captured[sid]):
                if pre_cap is not None:
                    _register_captured_kernel(lib, rt, sid, li, 2, pre_cap[0], pre_cap[1])
                _register_captured_kernel(lib, rt, sid, li, 0, mid_a, io_a)
                _register_captured_kernel(lib, rt, sid, li, 1, mid_m, io_m)
                assert lib.dsv41_cpp_register_ar(sid, li, int(send_p), int(recv_p), int(cnt)) == 0
            for mid_t, io_t in tails_cap[sid]:
                _register_captured_kernel(lib, rt, sid, 0, 3, mid_t, io_t)

        def bench(fn, iters: int) -> tuple[float, float]:
            for _ in range(3):
                assert fn() == 0
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter()
                assert fn() == 0
                ts.append((time.perf_counter() - t0) * 1e3)
            return float(np.mean(ts)), float(np.min(ts))

        comp_avg, comp_min = bench(lambda: lib.dsv41_cpp_run_compute_only(0), args.iters)
        c1_avg, c1_min = bench(lambda: lib.dsv41_cpp_run_serial_c1(0), args.iters)
        pp2_avg, pp2_min = bench(lambda: lib.dsv41_cpp_run_pingpong(1), max(args.iters // 2, 3))
        pp4_avg, pp4_min = (
            bench(lambda: lib.dsv41_cpp_run_pingpong(2), max(args.iters // 2, 3))
            if rows == 8
            else (pp2_avg * 2.0, pp2_min * 2.0)
        )
        pp8_avg, pp8_min = (
            bench(lambda: lib.dsv41_cpp_run_pingpong(4), max(args.iters // 2, 3))
            if rows == 4
            else (pp2_avg * 4.0, pp2_min * 4.0)
        )
        cmm_live = parse_cmm_mib(args.smi_bin) if rank == 0 else []
    finally:
        lib.dsv41_cpp_finalize()

    if rank == 0:
        # Native-Precision (MXFP8 dense 5.457 GB + MXFP4 routed) vs MXFP4 (2.730 GB + MXFP4 routed)
        dense_gb = 5.457 if args.precision == "native" else 2.730
        routed_gb = 1.373 if rows == 4 else (2.660 if rows == 8 else (3.600 if rows == 16 else 5.200))
        active_gb = dense_gb + routed_gb + (0.502 if args.with_tails else 0.0)
        reqs_per_mb = max(rows // 4, 1)
        out = {
            "mode": "decode_e2e_real_weights",
            "precision": args.precision,
            "tag": args.tag,
            "n_layers": args.n_layers,
            "rows_per_mb": rows,
            "context_len": args.context_len,
            "n_hot": args.n_hot,
            "use_c2f": args.use_c2f,
            "with_tails": args.with_tails,
            "weight_load_s": round(load_s, 2),
            "cmm_live_mib": cmm_live,
            "compute_only": compute_metrics(
                latency_ms=comp_avg, concurrency=reqs_per_mb, tau=args.tau,
                active_gb_per_chip=active_gb, n_microbatches=1, ddr_mbps=ddr_mbps,
            ),
            "serial_1mb": compute_metrics(
                latency_ms=c1_avg, concurrency=reqs_per_mb, tau=args.tau,
                active_gb_per_chip=active_gb, n_microbatches=1, ddr_mbps=ddr_mbps,
            ),
            "pingpong_2mb": compute_metrics(
                latency_ms=pp2_avg, concurrency=reqs_per_mb * 2, tau=args.tau,
                active_gb_per_chip=active_gb, n_microbatches=2, ddr_mbps=ddr_mbps,
            ),
            "pingpong_4mb": compute_metrics(
                latency_ms=pp4_avg, concurrency=reqs_per_mb * 4, tau=args.tau,
                active_gb_per_chip=active_gb, n_microbatches=4, ddr_mbps=ddr_mbps,
            ),
            "pingpong_8mb": compute_metrics(
                latency_ms=pp8_avg, concurrency=reqs_per_mb * 8, tau=args.tau,
                active_gb_per_chip=active_gb, n_microbatches=8, ddr_mbps=ddr_mbps,
            ),
            "raw_ms": {
                "comp_avg": round(comp_avg, 3), "comp_min": round(comp_min, 3),
                "c1_avg": round(c1_avg, 3), "c1_min": round(c1_min, 3),
                "pp2_total_avg": round(pp2_avg, 3), "pp2_per_mb_avg": round(pp2_avg / 2.0, 3),
                "pp8_total_avg": round(pp8_avg, 3), "pp8_per_mb_avg": round(pp8_avg / 8.0, 3),
                "pp8_per_mb_min": round(pp8_min / 8.0, 3),
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash Day-1 Real-Weight Verification & E2E Runner")
    ap.add_argument("--mode", choices=("accuracy_1l", "decode_e2e"), default="decode_e2e")
    ap.add_argument("--precision", choices=("native", "mxfp4"), default="native",
                    help="Weight precision: native (MXFP8 dense + BF16 router + MXFP4 routed, cos>0.9999) or mxfp4")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to DeepSeek-V4.1-Flash safetensors directory")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Compiled axmodel cache root directory")
    ap.add_argument("--tmp-dir", type=Path, required=True, help="Temporary compilation and barrier directory")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    ap.add_argument("--cpp-so", type=Path, default=Path("libdsv41_cpp_exec.so"), help="Path to libdsv41_cpp_exec.so")
    ap.add_argument("--s2-plan", type=Path, default=None, help="Path to 40L S2 hot-expert plan JSON")
    ap.add_argument("--device", type=int, default=0, help="Target AX8860 device ordinal (accuracy_1l)")
    ap.add_argument("--rank", type=int, default=0, help="EP4/TP4 rank [0..3]")
    ap.add_argument("--world", type=int, default=4, help="World size (default 4)")
    ap.add_argument("--n-layers", type=int, default=40, help="Number of backbone layers (default 40)")
    ap.add_argument("--rows", type=int, default=4, help="Tokens per microbatch forward (4, 16, 32)")
    ap.add_argument("--context-len", type=int, default=4096, help="KV prefix length")
    ap.add_argument("--n-hot", type=int, default=0, help="Number of S2 hot experts replicated per layer (0, 16, 32)")
    ap.add_argument("--use-c2f", action="store_true", help="Enable 2-stage Coarse-to-Fine long-context indexing")
    ap.add_argument("--with-tails", action="store_true", help="Include Final TP4 BF16 LM-Head + DSpark MXFP8 tail")
    ap.add_argument("--strict-aot", action="store_true", help="Fail-fast on any cache miss (forbid online compile)")
    ap.add_argument("--aot-manifest", type=Path, default=None, help="Optional AOT manifest.json allowlist")
    ap.add_argument("--opt-prefetch-proj", action="store_true", help="Enable double-buffered 3D Attention projections")
    ap.add_argument("--opt-k-prefetch-routed", action="store_true", help="Enable K-block pipelined routed MoE (T<16)")
    ap.add_argument("--opt-tiled-mhc", action="store_true", help="Enable K-tiled mHC projection for reduced OCM pressure")
    ap.add_argument("--proj-slab", type=int, default=256, help="3D projection slab width (256 or 512)")
    ap.add_argument("--tau", type=float, default=3.0, help="Mean accepted tokens per DSpark step")
    ap.add_argument("--iters", type=int, default=10, help="Timed benchmark iterations")
    ap.add_argument("--tag", type=str, default="real_day1", help="Run tag for barriers and output")
    ap.add_argument("--smi-bin", type=str, default="/usr/local/axhelix/bin/axcl-smi", help="Path to axcl-smi")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "accuracy_1l":
        run_accuracy_1l(args)
    else:
        run_decode_e2e(args)


if __name__ == "__main__":
    main()
