#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Host precompiler for all AX8860 DSL kernels used by online Gemma-4 12B + Video Connector.

Compiles EVERY unique `.compiled.axmodel` needed by `ltx25_gemma4_encoder.py` on
an x86 host (zero board compilation!) with exact board toolchain version pinning
``("9.0", "2e92760c")`` and ``spawn`` worker parallelism:
  1. Gemma-4 QKV+Norm+RoPE (sliding H=16/KV=8/HD=256 and full H=16/KV=1/HD=512 k_eq_v)
  2. Gemma-4 GQA/MQA Causal Attention (sliding and full)
  3. Gemma-4 O-Proj+PostLN+Res (sliding 4096->3840 and full 8192->3840)
  4. Gemma-4 GeGLU MLP+PostLN+Res*Scalar (3840->15360->3840)
  5. Gemma-4 Pack+Agg+Accum (first, mid, last+final_norm+bias)
  6. Connector Q-Proj+Norm+RoPE+ModOut, KV-Proj+Norm+RoPE(hm), DenseAttn(hm), AttnOut+Gate, FFN, FinalRMSNorm

Usage:
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tools/minimax_h3/compile_ltx25_gemma4_host.py \
        --cache /path/to/brun_cache --workers 12
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

BOARD_TOOLCHAIN = ("9.0", "2e92760c")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup_worker(cache_dir: str) -> None:
    os.environ["RUN_MODE"] = "BRUN"
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["MINIMAX_H3_BRUN_CACHE"] = cache_dir
    for p in (
        str(REPO_ROOT / "axnn"),
        str(REPO_ROOT / "ax-kernels"),
        str(REPO_ROOT / "sgl-kernel-axera" / "python"),
        str(REPO_ROOT / "sglang_axera" / "python"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch

    import axnn.dsl as _ax
    import axnn.dsl.cache as _ax_cache
    from axnn.dsl.builder_ import KernelBuilder

    _ax_cache._toolchain_version_and_commit = lambda: BOARD_TOOLCHAIN
    torch.Tensor.memory_type = property(lambda self: _ax.MemoryType.DDR)

    import sgl_kernel_axera.runtime as _rt
    from ax_kernels.minimax_h3 import ltx_gemma4 as _G4
    from ax_kernels.minimax_h3 import runtime as _mh3_rt
    from ax_kernels.minimax_h3.ltx_dit import dense_attn as _LTX_DENSE
    from ax_kernels.minimax_h3.ltx_dit import ffn as _LTX_FFN

    _rt.ensure_brun_session = lambda: None
    _mh3_rt.ensure_brun_session = lambda: None
    _G4.ensure_brun_session = lambda: None
    _LTX_DENSE.ensure_brun_session = lambda: None
    _LTX_FFN.ensure_brun_session = lambda: None

    cp = Path(cache_dir)
    cp.mkdir(parents=True, exist_ok=True)
    for kb in (
        _G4.gemma4_qkv_proj_norm_rope_kernel,
        _G4.gemma4_gqa_causal_attn_kernel,
        _G4.gemma4_o_proj_post_ln_res_kernel,
        _G4.gemma4_geglu_mlp_kernel,
        _G4.gemma4_pack_agg_accum_kernel,
        _LTX_DENSE.ltx_q_proj_norm_rope_mod_kernel,
        _LTX_DENSE.ltx_kv_proj_norm_rope_kernel,
        _LTX_DENSE.ltx_dense_attention_kernel,
        _LTX_DENSE.ltx_attn_out_kernel,
        _LTX_FFN.ltx_ffn_kernel,
    ):
        kb.enable_cache = True
        kb.cache_path = cp

    def _compile_only_call(self, *args, **kwargs):
        t0 = time.perf_counter()
        self.enable_cache = True
        self.cache_path = cp
        path = self.compile(*args, **kwargs)
        p = Path(path)
        print(
            f"[COMPILED] {p.name} ({p.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        return p.name

    KernelBuilder.__call__ = _compile_only_call


def _run_task(task_name: str, cache_dir: str, max_len: int) -> tuple[str, str, float]:
    t0 = time.perf_counter()
    _setup_worker(cache_dir)
    import torch
    from ax_kernels.minimax_h3 import ltx_gemma4 as _G4
    from ax_kernels.minimax_h3.ltx_dit import dense_attn as _LTX_DENSE
    from ax_kernels.minimax_h3.ltx_dit import ffn as _LTX_FFN

    bf = torch.bfloat16
    fp8 = torch.float8_e4m3fn
    f32 = torch.float32
    T = max_len
    eps = 1e-6

    def w_fp8(oc, ic):
        return torch.zeros((oc, ic), dtype=fp8), torch.ones((oc // 128, ic // 128), dtype=bf)

    if task_name == "g4_qkv_sliding":
        qw, qs = w_fp8(4096, 3840)
        kw, ks = w_fp8(2048, 3840)
        vw, vs = w_fp8(2048, 3840)
        _G4.run_gemma4_qkv_proj_norm_rope(
            torch.zeros((T, 3840), dtype=bf),
            torch.ones((3840,), dtype=bf),
            qw,
            qs,
            kw,
            ks,
            vw,
            vs,
            torch.ones((256,), dtype=bf),
            torch.ones((256,), dtype=bf),
            torch.ones((T, 128), dtype=bf),
            torch.zeros((T, 128), dtype=bf),
            heads=16,
            kv_heads=8,
            head_dim=256,
            k_eq_v=False,
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_qkv_full":
        qw, qs = w_fp8(8192, 3840)
        kw, ks = w_fp8(512, 3840)
        _G4.run_gemma4_qkv_proj_norm_rope(
            torch.zeros((T, 3840), dtype=bf),
            torch.ones((3840,), dtype=bf),
            qw,
            qs,
            kw,
            ks,
            None,
            None,
            torch.ones((512,), dtype=bf),
            torch.ones((512,), dtype=bf),
            torch.ones((T, 256), dtype=bf),
            torch.zeros((T, 256), dtype=bf),
            heads=16,
            kv_heads=1,
            head_dim=512,
            k_eq_v=True,
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_attn_sliding":
        _G4.run_gemma4_gqa_causal_attn(
            torch.zeros((16, T, 256), dtype=bf),
            torch.zeros((8, T, 256), dtype=bf),
            torch.zeros((8, T, 256), dtype=bf),
            torch.zeros((T, T), dtype=bf),
            q_tile=128,
            core_num=4,
        )
    elif task_name == "g4_attn_full":
        _G4.run_gemma4_gqa_causal_attn(
            torch.zeros((16, T, 512), dtype=bf),
            torch.zeros((1, T, 512), dtype=bf),
            torch.zeros((1, T, 512), dtype=bf),
            torch.zeros((T, T), dtype=bf),
            q_tile=128,
            core_num=4,
        )
    elif task_name == "g4_oproj_sliding":
        ow, os_ = w_fp8(3840, 4096)
        _G4.run_gemma4_o_proj_post_ln_res(
            torch.zeros((T, 4096), dtype=bf),
            torch.zeros((T, 3840), dtype=bf),
            ow,
            os_,
            torch.ones((3840,), dtype=bf),
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_oproj_full":
        ow, os_ = w_fp8(3840, 8192)
        _G4.run_gemma4_o_proj_post_ln_res(
            torch.zeros((T, 8192), dtype=bf),
            torch.zeros((T, 3840), dtype=bf),
            ow,
            os_,
            torch.ones((3840,), dtype=bf),
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_mlp":
        gw, gs = w_fp8(15360, 3840)
        uw, us = w_fp8(15360, 3840)
        dw, ds = w_fp8(3840, 15360)
        _G4.run_gemma4_geglu_mlp(
            torch.zeros((T, 3840), dtype=bf),
            torch.ones((3840,), dtype=bf),
            gw,
            gs,
            uw,
            us,
            dw,
            ds,
            torch.ones((3840,), dtype=bf),
            torch.ones((1,), dtype=bf),
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_agg_first":
        aw, as_ = w_fp8(4096, 3840)
        _G4.run_gemma4_pack_agg_accum(
            torch.zeros((T, 3840), dtype=bf),
            torch.ones((T, 1), dtype=bf),
            aw,
            as_,
            torch.zeros((T, 4096), dtype=f32),
            is_first=True,
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_agg_mid":
        aw, as_ = w_fp8(4096, 3840)
        _G4.run_gemma4_pack_agg_accum(
            torch.zeros((T, 3840), dtype=bf),
            torch.ones((T, 1), dtype=bf),
            aw,
            as_,
            torch.zeros((T, 4096), dtype=f32),
            is_first=False,
            eps=eps,
            core_num=4,
        )
    elif task_name == "g4_agg_last":
        aw, as_ = w_fp8(4096, 3840)
        _G4.run_gemma4_pack_agg_accum(
            torch.zeros((T, 3840), dtype=bf),
            torch.ones((T, 1), dtype=bf),
            aw,
            as_,
            torch.zeros((T, 4096), dtype=f32),
            final_ln_w=torch.ones((3840,), dtype=bf),
            agg_bias=torch.zeros((4096,), dtype=bf),
            is_first=False,
            eps=eps,
            core_num=4,
        )
    elif task_name == "conn_q":
        qw, qs = w_fp8(4096, 4096)
        _LTX_DENSE.run_ltx_q_proj(
            torch.zeros((T, 4096), dtype=bf),
            qw,
            torch.zeros((4096,), dtype=bf),
            torch.ones((4096,), dtype=bf),
            heads=32,
            head_dim=128,
            q_scale=qs,
            scale=torch.zeros((1, 4096), dtype=bf),
            shift=torch.zeros((1, 4096), dtype=bf),
            affine_only_mod=False,
            cos_pe=torch.ones((T, 32, 64), dtype=bf),
            sin_pe=torch.zeros((T, 32, 64), dtype=bf),
            eps=eps,
            sq_workspace=torch.empty((4, T, 1), dtype=f32),
            q_out=torch.empty((T, 32, 128), dtype=bf),
            mod_out=torch.empty((T, 4096), dtype=bf),
            core_num=4,
        )
    elif task_name == "conn_kv":
        kw, ks = w_fp8(4096, 4096)
        vw, vs = w_fp8(4096, 4096)
        _LTX_DENSE.run_ltx_kv_proj(
            torch.zeros((T, 4096), dtype=bf),
            kw,
            torch.zeros((4096,), dtype=bf),
            torch.ones((4096,), dtype=bf),
            vw,
            torch.zeros((4096,), dtype=bf),
            heads=32,
            head_dim=128,
            k_scale=ks,
            v_scale=vs,
            cos_pe=torch.ones((T, 32, 64), dtype=bf),
            sin_pe=torch.zeros((T, 32, 64), dtype=bf),
            eps=eps,
            kv_head_major=True,
            sq_workspace=torch.empty((4, T, 1), dtype=f32),
            k_out=torch.empty((32, T, 128), dtype=bf),
            v_out=torch.empty((32, T, 128), dtype=bf),
            core_num=4,
        )
    elif task_name == "conn_attn":
        _LTX_DENSE.run_ltx_dense_attention(
            torch.zeros((T, 32, 128), dtype=bf),
            torch.zeros((32, T, 128), dtype=bf),
            torch.zeros((32, T, 128), dtype=bf),
            kv_head_major=True,
            output=torch.empty((T, 32, 128), dtype=bf),
            core_num=4,
        )
    elif task_name == "conn_out":
        ow, os_ = w_fp8(4096, 4096)
        _LTX_DENSE.run_ltx_attn_out_post(
            torch.zeros((T, 32, 128), dtype=bf),
            torch.zeros((T, 4096), dtype=bf),
            ow,
            torch.zeros((4096,), dtype=bf),
            out_scale=os_,
            gate=None,
            gate_logits_weight=torch.zeros((32, 4096), dtype=bf),
            gate_logits_bias=torch.zeros((32,), dtype=bf),
            gate_source_x=torch.zeros((T, 4096), dtype=bf),
            emit_post_sa_norm=False,
            eps=eps,
            x_out=torch.empty((T, 4096), dtype=bf),
            core_num=4,
        )
    elif task_name == "conn_ffn":
        w1, s1 = w_fp8(16384, 4096)
        w2, s2 = w_fp8(4096, 16384)
        _LTX_FFN.run_ltx_ffn(
            torch.zeros((T, 4096), dtype=bf),
            torch.zeros((1, 4096), dtype=bf),
            torch.zeros((1, 4096), dtype=bf),
            torch.ones((1, 4096), dtype=bf),
            w1,
            w2,
            fc1_bias=torch.zeros((16384,), dtype=bf),
            fc2_bias=torch.zeros((4096,), dtype=bf),
            fc1_scale=s1,
            fc2_scale=s2,
            eps=eps,
            chunk_tokens=T,
            output=torch.empty((T, 4096), dtype=bf),
            core_num=4,
        )
    elif task_name == "conn_final_rms":
        from sgl_kernel_axera.ltx25.fused_ops import _build_rms_norm_mod_kernel

        kb = _build_rms_norm_mod_kernel()
        kb.enable_cache = True
        kb.cache_path = Path(cache_dir)
        # run_ltx25_rms_norm_modulate chunks T=1024 in FUSED_ROW_CHUNK=512
        kb[(4,), 4](
            torch.zeros((512, 4096), dtype=bf),
            torch.zeros((4096,), dtype=bf),
            torch.zeros((4096,), dtype=bf),
            torch.empty((512, 4096), dtype=bf),
        )
    else:
        raise ValueError(f"Unknown task: {task_name}")

    return task_name, "OK", time.perf_counter() - t0


ALL_TASKS = [
    "g4_qkv_sliding",
    "g4_qkv_full",
    "g4_attn_sliding",
    "g4_attn_full",
    "g4_oproj_sliding",
    "g4_oproj_full",
    "g4_mlp",
    "g4_agg_first",
    "g4_agg_mid",
    "g4_agg_last",
    "conn_q",
    "conn_kv",
    "conn_attn",
    "conn_out",
    "conn_ffn",
    "conn_final_rms",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--only", type=str, nargs="*", default=None)
    args = parser.parse_args()

    tasks = args.only if args.only else ALL_TASKS
    args.cache.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    failed: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=ctx) as ex:
        futs = {ex.submit(_run_task, name, str(args.cache), args.max_len): name for name in tasks}
        done = 0
        for fut in as_completed(futs):
            name = futs[fut]
            done += 1
            try:
                _, status, dt = fut.result()
                print(f"[{done:02d}/{len(tasks):02d}] {name:18s} {status} ({dt:.1f}s)", flush=True)
            except Exception as exc:
                print(f"[{done:02d}/{len(tasks):02d}] {name:18s} FAILED: {exc}", flush=True)
                failed.append((name, repr(exc)))
    axmodels = sorted(args.cache.glob("*.axmodel"))
    print(
        f"\nFINISHED {len(tasks) - len(failed)}/{len(tasks)} tasks in {time.perf_counter() - t0:.1f}s; "
        f"cache has {len(axmodels)} .axmodel files.",
        flush=True,
    )
    if failed:
        for n, e in failed:
            print(f"  FAIL {n}: {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
