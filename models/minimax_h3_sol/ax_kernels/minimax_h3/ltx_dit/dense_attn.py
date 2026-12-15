"""LTX-2.5 22B AudioVideo Transformer QKV, Dense/Cross Attention, and Output kernels.

Provides the unified 4-core attention building blocks covering all 6 attention
sublayers in ``BasicAVTransformerBlock``:

1. ``ltx_q_proj_norm_rope_kernel``, ``ltx_kv_proj_norm_rope_kernel``, and
   ``ltx_qkv_sol_repack_kernel``:
   * optional fused AdaZero (``rms_norm(eps=1e-6)*(1+scale)+shift``) or
     affine-only modulation (``x*(1+scale)+shift`` for ``cross_attention_adaln``)
     via distributed 4-core ``SHARED_OCM`` input staging;
   * runtime-weight bias projections via ``projection.py`` + OCM-hoisted BF16 LoRA;
   * **exact full-width** ``H*D`` QK RMSNorm synchronized across 4 cores via compact
     ``SHARED_OCM`` sum-of-squares reduction (``_shocm_reduce_sq``, keeping Q/K tiles
     OCM-resident with zero DDR sync traffic);
   * optional Split RoPE (3D video / 1D audio / 1D AV cross-RoPE), plus optional
     fused Core/Head-Major Sol-Attn repack + block summaries (``ltx_qkv_sol_repack_kernel``).
2. ``ltx_dense_attention_kernel``:
   * general 4-core multi-head online-softmax attention (``ax.dsl.range`` over
     both Q and KV tiles + static tails for O(1) compiled graph size), supporting
     ``head_dim`` 128 and 64, arbitrary ``T_q`` and ``T_k``, and optional
     additive ``attn_mask`` (``[1, T_k]`` or ``[T_q, T_k]``).
3. ``ltx_attn_out_post_kernel``:
   * optional per-head gating ``2 * sigmoid(to_gate_logits(x))``;
   * ``to_out(+bias)`` projection + gated residual ``x_out = x + y * gate``;
   * optional fused Post-SA affine-free ``RMSNorm(x_out, eps=1e-6)`` via compact
     ``SHARED_OCM`` sum-of-squares reduction.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax

from ..common import _publish_for_readers
from ..common import _require_bf16
from ..lora_common import Bf16LoRAWeight
from ..lora_common import hoist_ocm_lora_bf16
from ..lora_common import LORA_RANK_TILE
from ..lora_common import ocm_add_lora_bf16
from ..lora_common import ocm_add_lora_from_h_bf16
from ..lora_common import ocm_project_lora_pair_h_bf16
from ..lora_common import validate_bf16_lora_weight
from ..norm3d_common import _check_same_device
from ..projection import project_runtime_weight as _project
from ..runtime import ensure_brun_session
from .common import _ltx_range_indices
from .common import _ltx_scalar_i32
from .common import LTX_NORM_EPS
from .common import maybe_hoist_ltx_fp8_scale
from .common import ocm_ada_zero
from .common import ocm_affine_modulate
from .common import ocm_apply_split_rope
from .common import project_ltx_runtime_weight as _project_ltx
from .common import slice_ltx_projection_weight_and_scales
from .common import validate_ltx_projection_weight
from .sol_attn import _gt_mask_u16
from .sol_attn import _validate_sol_stream_context
from .sol_attn import LtxSolAttnStreamContext

LTX_PROJ_ROW_TILE = 512
LTX_PROJ_SHOCM_MAX_BYTES = 4 * 1024 * 1024
LTX_PROJ_ADAZERO_CHANNEL_TILE = 512
LTX_ATTN_Q_TILE = 256
LTX_ATTN_KV_TILE = 512
LTX_ATTN_STREAM_KV_TILE = 512
LTX_ATTN_OCM_KV_BYTES = 2_400_000
# Soft cap (5.0 MiB out of 6.0 MiB AX8860 SHARED_OCM) for zero-sync per-core staging;
# keeping 1.0 MiB headroom avoids SHOCM bank contention.
LTX_ATTN_SHOCM_MAX_BYTES = 5 * 1024 * 1024
ONLINE_MAX_FLOOR = -1e30

MOD_NONE = 0
MOD_ADAZERO = 1
MOD_AFFINE_ONLY = 2


def _shocm_reduce_sq(part_sq, core_id: int, core_num: int, *, in_range_loop: bool, tag: str):
    """Reduce per-core FP32 partial sum-of-squares ``[rows, 1]`` via compact ``SHARED_OCM``."""
    if core_num == 1:
        return part_sq
    rows = part_sq.shape[0]
    sq_sh = ax.dsl.create_tensor((core_num, rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=tag)
    ax.dsl.move(part_sq, r=sq_sh[core_id : core_id + 1].reshape(rows, 1))
    _publish_for_readers(sq_sh, core_num)
    if core_num == 4:
        # add: pairwise FP32 reduction across 4 cores -> total_sq [rows,1] FP32.
        s01 = ax.dsl.add(sq_sh[0:1].reshape(rows, 1), sq_sh[1:2].reshape(rows, 1), output_dtype=ax.fp32)
        s23 = ax.dsl.add(sq_sh[2:3].reshape(rows, 1), sq_sh[3:4].reshape(rows, 1), output_dtype=ax.fp32)
        total_sq = ax.dsl.add(s01, s23, output_dtype=ax.fp32)
    else:
        total_sq = sq_sh[0:1].reshape(rows, 1)
        for owner in range(1, core_num):
            # add: accumulate per-core partial sum-of-squares [rows,1] FP32.
            total_sq = ax.dsl.add(total_sq, sq_sh[owner : owner + 1].reshape(rows, 1), output_dtype=ax.fp32)
    if in_range_loop:
        _publish_for_readers(sq_sh, core_num)
    return total_sq


def _shocm_prepare_proj_input(
    x_local,
    s_local,
    sh_local,
    *,
    dim: int,
    d0: int,
    core_id: int,
    core_num: int,
    mod_mode: int,
    eps: float,
    in_range_loop: bool,
    tag: str,
    clean_mask=None,
    noisy_mask=None,
    cs_local=None,
    csh_local=None,
):
    """Distributed 4-core SHOCM input staging + optional AdaZero / affine modulation.

    Matches ``dit_stream.py`` and ``ltx_dit/ffn.py``: each core loads only its ``D // core_num``
    channel slice from DDR (4x fewer input DDR reads) and runs modulation only on its slice
    (4x less TENG vector work), publishing ``x_shared [rows, dim]`` in ``SHARED_OCM``.
    When ``clean_mask`` / ``noisy_mask`` (``[rows, 1]`` FP32 0/1 masks) and ``cs_local`` /
    ``csh_local`` are provided, blends clean-prefix modulation per 512-channel tile in FP32
    with zero extra ``[rows, dim_per_core]`` OCM buffers.
    """
    rows, dim_per_core = x_local.shape
    x_shared = ax.dsl.create_tensor((rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_in")

    def _blend_mod_slice(c0: int, c1: int):
        s_f = ax.dsl.cast(s_local[:, c0:c1], dtype=ax.fp32)
        sh_f = ax.dsl.cast(sh_local[:, c0:c1], dtype=ax.fp32)
        if clean_mask is not None:
            cs_f = ax.dsl.cast(cs_local[:, c0:c1], dtype=ax.fp32)
            csh_f = ax.dsl.cast(csh_local[:, c0:c1], dtype=ax.fp32)
            s_f = ax.dsl.add(
                ax.dsl.mul(cs_f, clean_mask, output_dtype=ax.fp32),
                ax.dsl.mul(s_f, noisy_mask, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            sh_f = ax.dsl.add(
                ax.dsl.mul(csh_f, clean_mask, output_dtype=ax.fp32),
                ax.dsl.mul(sh_f, noisy_mask, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
        return s_f, sh_f

    if mod_mode == MOD_ADAZERO:
        sq_local = None
        for c0 in range(0, dim_per_core, LTX_PROJ_ADAZERO_CHANNEL_TILE):
            c1 = min(c0 + LTX_PROJ_ADAZERO_CHANNEL_TILE, dim_per_core)
            xc = x_local[:, c0:c1]
            # mul: xc [rows,C] BF16, xc [rows,C] BF16 -> sq [rows,C] FP32.
            sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
            # sum: sq [rows,C] FP32 -> part [rows,1] FP32; reduce C.
            part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
            if sq_local is None:
                sq_local = part
            else:
                # add: sq_local [rows,1] FP32, part [rows,1] FP32 -> sq_local [rows,1] FP32.
                sq_local = ax.dsl.add(sq_local, part, output_dtype=ax.fp32)
        total_sq = _shocm_reduce_sq(sq_local, core_id, core_num, in_range_loop=in_range_loop, tag=f"{tag}_asq")
        inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim))
        eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
        one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
        # mul/add/sqrt: total_sq [rows,1] FP32 -> denom [rows,1] FP32.
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(total_sq, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        for c0 in range(0, dim_per_core, LTX_PROJ_ADAZERO_CHANNEL_TILE):
            c1 = min(c0 + LTX_PROJ_ADAZERO_CHANNEL_TILE, dim_per_core)
            # div: x_local[:,c0:c1] [rows,C] BF16, denom [rows,1] FP32 -> normed [rows,C] BF16.
            normed = ax.dsl.div(x_local[:, c0:c1], denom, output_dtype=ax.bf16)
            # cast/add/mul/add: FP32 AdaZero affine modulation -> BF16 slice in x_shared.
            x_f = ax.dsl.cast(normed, dtype=ax.fp32)
            s_f, sh_f = _blend_mod_slice(c0, c1)
            factor = ax.dsl.add(one_f32, s_f, output_dtype=ax.fp32)
            scaled = ax.dsl.mul(x_f, factor, output_dtype=ax.fp32)
            ax.dsl.add(scaled, sh_f, output_dtype=ax.bf16, r=x_shared[:, d0 + c0 : d0 + c1])
    else:
        one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
        for c0 in range(0, dim_per_core, LTX_PROJ_ADAZERO_CHANNEL_TILE):
            c1 = min(c0 + LTX_PROJ_ADAZERO_CHANNEL_TILE, dim_per_core)
            # cast/add/mul/add: FP32 affine modulation -> BF16 slice in x_shared.
            x_f = ax.dsl.cast(x_local[:, c0:c1], dtype=ax.fp32)
            s_f, sh_f = _blend_mod_slice(c0, c1)
            factor = ax.dsl.add(one_f32, s_f, output_dtype=ax.fp32)
            scaled = ax.dsl.mul(x_f, factor, output_dtype=ax.fp32)
            ax.dsl.add(scaled, sh_f, output_dtype=ax.bf16, r=x_shared[:, d0 + c0 : d0 + c1])
    _publish_for_readers(x_shared, core_num)
    return x_shared


def _ltx_q_proj_norm_rope_body(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    q_scale=None,
    q_scale2=None,
    mod_out=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
):
    """Shared body for 4-core Q projection (+ optional AdaZero/affine, mod_out, RMSNorm, Split RoPE)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, query_dim = x.shape
    inner_dim = heads * head_dim
    assert x.dtype == ax.bf16 and q_out.dtype == ax.bf16 and sq_workspace.dtype == ax.fp32
    assert q_weight.shape[0] == inner_dim and q_bias.shape == (inner_dim,)
    assert q_norm_weight.shape == (inner_dim,)
    assert sq_workspace.shape == (core_num, tokens, 1)
    assert q_out.shape == (tokens, heads, head_dim)
    assert heads % core_num == 0
    use_shocm_in = bool(
        core_num > 1 and query_dim % core_num == 0 and row_tile * query_dim * 2 <= LTX_PROJ_SHOCM_MAX_BYTES
    )
    if mod_out is not None:
        assert mod_out.shape == (tokens, query_dim) and mod_out.dtype == ax.bf16
        assert query_dim % core_num == 0
    if use_shocm_in or mod_out is not None:
        d_per_core = query_dim // core_num
        d0 = core_id * d_per_core
        d1 = d0 + d_per_core
    else:
        d0 = 0
        d1 = 0

    local_heads = heads // core_num
    h0 = core_id * local_heads
    h1 = h0 + local_heads
    c0 = h0 * head_dim
    c1 = h1 * head_dim
    local_width = local_heads * head_dim

    staged_q_scale2 = None if q_scale2 is None else ax.dsl.load(q_scale2)
    q_w, q_s, q_s2 = slice_ltx_projection_weight_and_scales(q_weight, q_scale, staged_q_scale2, slice(c0, c1))
    q_lora_s = None if q_lora_scale is None else ax.dsl.load(q_lora_scale)
    q_lora_hoisted = hoist_ocm_lora_bf16(
        q_lora_a,
        q_lora_b,
        q_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="q_lora",
    )
    q_b = ax.dsl.load(q_bias[c0:c1])
    q_nw = ax.dsl.load(q_norm_weight[c0:c1]).reshape(1, local_width)

    if mod_mode == MOD_NONE or per_token_mod:
        scale_const = None
        shift_const = None
    elif use_shocm_in:
        scale_const = ax.dsl.load(scale[:, d0:d1])
        shift_const = ax.dsl.load(shift[:, d0:d1])
    else:
        scale_const = ax.dsl.load(scale)
        shift_const = ax.dsl.load(shift)

    full_tiles, tail_rows = divmod(tokens, row_tile)
    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(inner_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, rows_idx, r0_static: int, rows_count: int):
        in_loop = rows_idx is not None
        tag_sfx = "loop" if in_loop else "tail"
        if use_shocm_in:
            if mod_mode != MOD_NONE:
                x_tile = _shocm_prepare_proj_input(
                    x_tile,
                    s_tile,
                    sh_tile,
                    dim=query_dim,
                    d0=d0,
                    core_id=core_id,
                    core_num=core_num,
                    mod_mode=mod_mode,
                    eps=eps,
                    in_range_loop=in_loop,
                    tag=f"q_{tag_sfx}",
                )
        else:
            if mod_mode == MOD_ADAZERO:
                x_tile = ocm_ada_zero(x_tile, s_tile, sh_tile, eps=eps)
            elif mod_mode == MOD_AFFINE_ONLY:
                x_tile = ocm_affine_modulate(x_tile, s_tile, sh_tile)
        if mod_out is not None:
            if in_loop:
                ax.dsl.select_scatter(x_tile[:, d0:d1], rows_idx, dim=0, r=mod_out[:, d0:d1])
            else:
                ax.dsl.store(x_tile[:, d0:d1], r=mod_out[r0_static : r0_static + rows_count, d0:d1])
        # matmul (project_runtime_weight): x_tile [rows,Qdim] BF16 @ q_w^T -> q_tile [rows,W_local] BF16.
        q_tile = _project(x_tile, q_w, (rows_count, local_width), q_s, q_s2)
        if q_lora_a is not None:
            ocm_add_lora_bf16(
                x_tile,
                q_lora_a,
                q_lora_b,
                q_lora_s,
                slice(c0, c1),
                q_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_loop,
                hoisted=q_lora_hoisted,
                tag=f"q_lora_{tag_sfx}",
            )
        if use_shocm_in and in_loop:
            # Release fence prevents WAR overwrite of shared x_tile on the next loop iteration.
            _publish_for_readers(x_tile, core_num)
        # add: q_tile [rows,W_local] BF16, q_b [W_local] BF16 -> q_tile BF16.
        q_tile = ax.dsl.add(q_tile, q_b, output_dtype=ax.bf16)
        # mul/sum: partial square sum across local_width in FP32.
        q_sq = ax.dsl.mul(q_tile, q_tile, output_dtype=ax.fp32)
        part_sq = ax.dsl.sum(q_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        total_sq = _shocm_reduce_sq(part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"q_nsq_{tag_sfx}")
        mean_sq = ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
        q_normed = ax.dsl.div(q_tile, denom, output_dtype=ax.bf16)
        q_normed = ax.dsl.mul(q_normed, q_nw, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            q_normed = ocm_apply_split_rope(q_normed, cos_tile, sin_tile)
        return q_normed

    def _load_q_inputs_loop(rows):
        if use_shocm_in and mod_mode == MOD_NONE:
            x_sh = ax.dsl.create_tensor((row_tile, query_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="q_loop_in")
            ax.dsl.index_select(x[:, d0:d1], rows, dim=0, r=x_sh[:, d0:d1])
            _publish_for_readers(x_sh, core_num)
            return x_sh, None, None
        x_t = ax.dsl.index_select(x[:, d0:d1], rows, dim=0) if use_shocm_in else ax.dsl.index_select(x, rows, dim=0)
        if mod_mode != MOD_NONE and per_token_mod:
            s_t = (
                ax.dsl.index_select(scale[:, d0:d1], rows, dim=0)
                if use_shocm_in
                else ax.dsl.index_select(scale, rows, dim=0)
            )
            sh_t = (
                ax.dsl.index_select(shift[:, d0:d1], rows, dim=0)
                if use_shocm_in
                else ax.dsl.index_select(shift, rows, dim=0)
            )
        else:
            s_t, sh_t = scale_const, shift_const
        return x_t, s_t, sh_t

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "qp1_idx")
        start1 = _ltx_scalar_i32(0, "qp1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "qp1_stop")
        step1 = _ltx_scalar_i32(1, "qp1_step")

        if mod_out is not None:

            def p1_body_mod(tile_idx, q_out, mod_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="qp1")
                x_tile, s_tile, sh_tile = _load_q_inputs_loop(rows)
                cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                q_normed = _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, 0, row_tile)
                ax.dsl.select_scatter(q_normed, rows, dim=0, r=q_out[:, h0:h1, :])
                return q_out, mod_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_mod, q_out, mod_out)
        else:

            def p1_body(tile_idx, q_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="qp1")
                x_tile, s_tile, sh_tile = _load_q_inputs_loop(rows)
                cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
                q_normed = _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, 0, row_tile)
                ax.dsl.select_scatter(q_normed, rows, dim=0, r=q_out[:, h0:h1, :])
                return q_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body, q_out)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        if use_shocm_in and mod_mode == MOD_NONE:
            x_tile = ax.dsl.create_tensor((tail_rows, query_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="q_tail_in")
            ax.dsl.load(x[r0:r1, d0:d1], r=x_tile[:, d0:d1])
            _publish_for_readers(x_tile, core_num)
            s_tile, sh_tile = None, None
        else:
            x_tile = ax.dsl.load(x[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(x[r0:r1, :])
            if mod_mode != MOD_NONE and per_token_mod:
                s_tile = ax.dsl.load(scale[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(scale[r0:r1, :])
                sh_tile = ax.dsl.load(shift[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(shift[r0:r1, :])
            else:
                s_tile, sh_tile = scale_const, shift_const
        cos_tile = ax.dsl.load(cos_pe[r0:r1, h0:h1, :]) if apply_rope else None
        sin_tile = ax.dsl.load(sin_pe[r0:r1, h0:h1, :]) if apply_rope else None
        q_normed = _fused_q_tile(x_tile, s_tile, sh_tile, cos_tile, sin_tile, None, r0, tail_rows)
        ax.dsl.store(q_normed, r=q_out[r0:r1, h0:h1, :])


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QPROJ_DUMP_PATH", "/tmp/minimax_h3_ltx_qproj"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_q_proj_norm_rope_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    q_scale=None,
    q_scale2=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
):
    """4-core Q projection (+ optional AdaZero/affine) + Full-Width RMSNorm + optional Split RoPE."""
    _ltx_q_proj_norm_rope_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        cos_pe,
        sin_pe,
        sq_workspace,
        q_out,
        heads,
        head_dim,
        row_tile,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        q_scale=q_scale,
        q_scale2=q_scale2,
        mod_out=None,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
    )
    return q_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QPROJ_MOD_DUMP_PATH", "/tmp/minimax_h3_ltx_qproj_mod"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_q_proj_norm_rope_mod_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    mod_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    q_scale=None,
    q_scale2=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
):
    """4-core Q projection emitting both ``q_out`` and modulated ``mod_out`` on-device (P0-CORR-02)."""
    _ltx_q_proj_norm_rope_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        cos_pe,
        sin_pe,
        sq_workspace,
        q_out,
        heads,
        head_dim,
        row_tile,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        q_scale=q_scale,
        q_scale2=q_scale2,
        mod_out=mod_out,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
    )
    return q_out, mod_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_KVPROJ_DUMP_PATH", "/tmp/minimax_h3_ltx_kvproj"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_kv_proj_norm_rope_kernel(
    context,
    scale,
    shift,
    k_weight,
    k_bias,
    k_norm_weight,
    v_weight,
    v_bias,
    cos_pe,
    sin_pe,
    sq_workspace,
    k_out,
    v_out,
    heads,
    head_dim,
    row_tile,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    k_scale=None,
    k_scale2=None,
    v_scale=None,
    v_scale2=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
    kv_head_major=False,
):
    """4-core K/V projection (+ optional AdaZero/affine) + Full-Width K RMSNorm + optional Split RoPE."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, ctx_dim = context.shape
    inner_dim = heads * head_dim
    assert context.dtype == ax.bf16 and k_out.dtype == ax.bf16 and v_out.dtype == ax.bf16
    assert sq_workspace.dtype == ax.fp32 and sq_workspace.shape == (core_num, tokens, 1)
    assert k_weight.shape[0] == inner_dim and k_bias.shape == (inner_dim,)
    assert v_weight.shape[0] == inner_dim and v_bias.shape == (inner_dim,)
    assert k_norm_weight.shape == (inner_dim,)
    if kv_head_major:
        assert k_out.shape == (heads, tokens, head_dim) and v_out.shape == (heads, tokens, head_dim)
    else:
        assert k_out.shape == (tokens, heads, head_dim) and v_out.shape == (tokens, heads, head_dim)
    assert heads % core_num == 0

    use_shocm_in = bool(core_num > 1 and ctx_dim % core_num == 0 and row_tile * ctx_dim * 2 <= LTX_PROJ_SHOCM_MAX_BYTES)
    if use_shocm_in:
        ctx_per_core = ctx_dim // core_num
        d0 = core_id * ctx_per_core
        d1 = d0 + ctx_per_core
    else:
        d0 = 0
        d1 = 0

    local_heads = heads // core_num
    h0 = core_id * local_heads
    h1 = h0 + local_heads
    c0 = h0 * head_dim
    c1 = h1 * head_dim
    local_width = local_heads * head_dim

    staged_k_scale2 = None if k_scale2 is None else ax.dsl.load(k_scale2)
    staged_v_scale2 = None if v_scale2 is None else ax.dsl.load(v_scale2)
    k_lora_s = None if k_lora_scale is None else ax.dsl.load(k_lora_scale)
    v_lora_s = None if v_lora_scale is None else ax.dsl.load(v_lora_scale)
    k_lora_hoisted = hoist_ocm_lora_bf16(
        k_lora_a,
        k_lora_b,
        k_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="k_lora",
    )
    v_lora_hoisted = hoist_ocm_lora_bf16(
        v_lora_a,
        v_lora_b,
        v_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="v_lora",
    )
    fuse_kv_lora_pair = bool(
        k_lora_a is not None
        and v_lora_a is not None
        and core_num > 1
        and k_lora_a.shape[0] <= LORA_RANK_TILE
        and v_lora_a.shape[0] <= LORA_RANK_TILE
        and (
            (
                ctx_dim % core_num == 0
                and ctx_dim // core_num >= 64
                and (ctx_dim // core_num) % 16 == 0
                and core_num * row_tile * (k_lora_a.shape[0] + v_lora_a.shape[0]) * 2 <= 1024 * 1024
            )
            or (k_lora_a.shape[0] % core_num == 0 and v_lora_a.shape[0] % core_num == 0)
        )
    )
    kv_lora_fused_a = None
    if (
        fuse_kv_lora_pair
        and k_lora_hoisted is not None
        and v_lora_hoisted is not None
        and k_lora_hoisted.a_ocm is not None
        and v_lora_hoisted.a_ocm is not None
        and k_lora_hoisted.a_shard_mode == "ic"
        and v_lora_hoisted.a_shard_mode == "ic"
        and k_lora_hoisted.a_prescaled
        and v_lora_hoisted.a_prescaled
    ):
        kv_lora_fused_a = ax.dsl.concat(k_lora_hoisted.a_ocm, v_lora_hoisted.a_ocm, dim=0)
    k_w, k_s_ddr, k_s2 = slice_ltx_projection_weight_and_scales(k_weight, k_scale, staged_k_scale2, slice(c0, c1))
    k_s, k_s_ocm = maybe_hoist_ltx_fp8_scale(k_w, k_s_ddr, k_s2, fp8_oc_tile=128, fp8_ic_tile=2048)
    k_b = ax.dsl.load(k_bias[c0:c1])
    k_nw = ax.dsl.load(k_norm_weight[c0:c1]).reshape(1, local_width)
    v_w, v_s_ddr, v_s2 = slice_ltx_projection_weight_and_scales(v_weight, v_scale, staged_v_scale2, slice(c0, c1))
    v_s, v_s_ocm = maybe_hoist_ltx_fp8_scale(v_w, v_s_ddr, v_s2, fp8_oc_tile=128, fp8_ic_tile=2048)
    v_b = ax.dsl.load(v_bias[c0:c1])

    if mod_mode == MOD_NONE or per_token_mod:
        scale_const = None
        shift_const = None
    elif use_shocm_in:
        scale_const = ax.dsl.load(scale[:, d0:d1])
        shift_const = ax.dsl.load(shift[:, d0:d1])
    else:
        scale_const = ax.dsl.load(scale)
        shift_const = ax.dsl.load(shift)

    full_tiles, tail_rows = divmod(tokens, row_tile)
    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(inner_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, rows_idx, rows_count: int):
        in_loop = rows_idx is not None
        tag_sfx = "loop" if in_loop else "tail"
        if use_shocm_in:
            if mod_mode != MOD_NONE:
                ctx_tile = _shocm_prepare_proj_input(
                    ctx_tile,
                    s_tile,
                    sh_tile,
                    dim=ctx_dim,
                    d0=d0,
                    core_id=core_id,
                    core_num=core_num,
                    mod_mode=mod_mode,
                    eps=eps,
                    in_range_loop=in_loop,
                    tag=f"kv_{tag_sfx}",
                )
        else:
            if mod_mode == MOD_ADAZERO:
                ctx_tile = ocm_ada_zero(ctx_tile, s_tile, sh_tile, eps=eps)
            elif mod_mode == MOD_AFFINE_ONLY:
                ctx_tile = ocm_affine_modulate(ctx_tile, s_tile, sh_tile)
        # Run base K projection before LoRA pub/sub barrier so CONV never stalls behind cross-core sync.
        k_tile = _project_ltx(
            ctx_tile, k_w, (rows_count, local_width), k_s, k_s2, fp8_oc_tile=128, fp8_ic_tile=2048, scale_in_ocm=k_s_ocm
        )
        h_kv_pair = None
        if fuse_kv_lora_pair:
            h_kv_pair = ocm_project_lora_pair_h_bf16(
                ctx_tile,
                k_lora_a,
                k_lora_s,
                v_lora_a,
                v_lora_s,
                core_id=core_id,
                core_num=core_num,
                in_range_loop=in_loop,
                hoisted0=k_lora_hoisted,
                hoisted1=v_lora_hoisted,
                fused_a_ocm=kv_lora_fused_a,
                tag=f"kv_lora_{tag_sfx}",
            )
            r_k = k_lora_a.shape[0]
            ocm_add_lora_from_h_bf16(
                h_kv_pair[:, :r_k],
                k_lora_b,
                slice(c0, c1),
                k_tile,
                hoisted_b_ocm=None if k_lora_hoisted is None else k_lora_hoisted.b_ocm,
            )
        elif k_lora_a is not None:
            ocm_add_lora_bf16(
                ctx_tile,
                k_lora_a,
                k_lora_b,
                k_lora_s,
                slice(c0, c1),
                k_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_loop,
                hoisted=k_lora_hoisted,
                tag=f"k_lora_{tag_sfx}",
            )
        k_tile = ax.dsl.add(k_tile, k_b, output_dtype=ax.bf16)
        k_sq = ax.dsl.mul(k_tile, k_tile, output_dtype=ax.fp32)
        part_sq = ax.dsl.sum(k_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        total_sq = _shocm_reduce_sq(part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"k_nsq_{tag_sfx}")
        mean_sq = ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
        k_normed = ax.dsl.div(k_tile, denom, output_dtype=ax.bf16)
        k_normed = ax.dsl.mul(k_normed, k_nw, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            k_normed = ocm_apply_split_rope(k_normed, cos_tile, sin_tile)
        v_tile = _project_ltx(
            ctx_tile, v_w, (rows_count, local_width), v_s, v_s2, fp8_oc_tile=128, fp8_ic_tile=2048, scale_in_ocm=v_s_ocm
        )
        if h_kv_pair is not None:
            r_k = k_lora_a.shape[0]
            ocm_add_lora_from_h_bf16(
                h_kv_pair[:, r_k:],
                v_lora_b,
                slice(c0, c1),
                v_tile,
                hoisted_b_ocm=None if v_lora_hoisted is None else v_lora_hoisted.b_ocm,
            )
            if in_loop and h_kv_pair.memory_type == ax.MemoryType.SHARED_OCM:
                _publish_for_readers(h_kv_pair, core_num)
        elif v_lora_a is not None:
            ocm_add_lora_bf16(
                ctx_tile,
                v_lora_a,
                v_lora_b,
                v_lora_s,
                slice(c0, c1),
                v_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_loop,
                hoisted=v_lora_hoisted,
                tag=f"v_lora_{tag_sfx}",
            )
        if use_shocm_in and in_loop:
            # Release fence prevents WAR overwrite of shared ctx_tile on the next loop iteration.
            _publish_for_readers(ctx_tile, core_num)
        v_tile = ax.dsl.add(v_tile, v_b, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        return k_normed, v_tile

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "kvp1_idx")
        start1 = _ltx_scalar_i32(0, "kvp1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "kvp1_stop")
        step1 = _ltx_scalar_i32(1, "kvp1_step")

        def _load_kv_loop_inputs(rows):
            if use_shocm_in and mod_mode == MOD_NONE:
                ctx_tile = ax.dsl.create_tensor(
                    (row_tile, ctx_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="kv_loop_in"
                )
                ax.dsl.index_select(context[:, d0:d1], rows, dim=0, r=ctx_tile[:, d0:d1])
                _publish_for_readers(ctx_tile, core_num)
                s_tile, sh_tile = None, None
            else:
                ctx_tile = (
                    ax.dsl.index_select(context[:, d0:d1], rows, dim=0)
                    if use_shocm_in
                    else ax.dsl.index_select(context, rows, dim=0)
                )
                if mod_mode != MOD_NONE and per_token_mod:
                    s_tile = (
                        ax.dsl.index_select(scale[:, d0:d1], rows, dim=0)
                        if use_shocm_in
                        else ax.dsl.index_select(scale, rows, dim=0)
                    )
                    sh_tile = (
                        ax.dsl.index_select(shift[:, d0:d1], rows, dim=0)
                        if use_shocm_in
                        else ax.dsl.index_select(shift, rows, dim=0)
                    )
                else:
                    s_tile, sh_tile = scale_const, shift_const
            cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            return ctx_tile, s_tile, sh_tile, cos_tile, sin_tile

        if kv_head_major:
            zero_u32 = ax.dsl.zeros((1,), dtype=ax.uint32)
            rt_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=int(row_tile))
            rt_stride_i32 = _ltx_scalar_i32(int(row_tile), "kv_rt_str")
            k_core = k_out[h0:h1, :, :]
            v_core = v_out[h0:h1, :, :]

            def p1_body_hm(tile_idx, k_c, v_c):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="kvp1")
                ctx_tile, s_tile, sh_tile, cos_tile, sin_tile = _load_kv_loop_inputs(rows)
                k_normed, v_tile = _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, row_tile)
                r0_u32 = ax.dsl.cast(ax.dsl.mul(tile_idx, rt_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)
                ax.dsl.dynamic_st(ax.dsl.transpose(k_normed, perm=(1, 0, 2)), zero_u32, r0_u32, rt_u32, dim=(1,), r=k_c)
                ax.dsl.dynamic_st(ax.dsl.transpose(v_tile, perm=(1, 0, 2)), zero_u32, r0_u32, rt_u32, dim=(1,), r=v_c)
                return k_c, v_c

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_hm, k_core, v_core)
        else:

            def p1_body(tile_idx, k_out, v_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="kvp1")
                ctx_tile, s_tile, sh_tile, cos_tile, sin_tile = _load_kv_loop_inputs(rows)
                k_normed, v_tile = _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, rows, row_tile)
                ax.dsl.select_scatter(k_normed, rows, dim=0, r=k_out[:, h0:h1, :])
                ax.dsl.select_scatter(v_tile, rows, dim=0, r=v_out[:, h0:h1, :])
                return k_out, v_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body, k_out, v_out)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        if use_shocm_in and mod_mode == MOD_NONE:
            ctx_tile = ax.dsl.create_tensor((tail_rows, ctx_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="kv_tail_in")
            ax.dsl.load(context[r0:r1, d0:d1], r=ctx_tile[:, d0:d1])
            _publish_for_readers(ctx_tile, core_num)
            s_tile, sh_tile = None, None
        else:
            ctx_tile = ax.dsl.load(context[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(context[r0:r1, :])
            if mod_mode != MOD_NONE and per_token_mod:
                s_tile = ax.dsl.load(scale[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(scale[r0:r1, :])
                sh_tile = ax.dsl.load(shift[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(shift[r0:r1, :])
            else:
                s_tile, sh_tile = scale_const, shift_const
        cos_tile = ax.dsl.load(cos_pe[r0:r1, h0:h1, :]) if apply_rope else None
        sin_tile = ax.dsl.load(sin_pe[r0:r1, h0:h1, :]) if apply_rope else None
        k_normed, v_tile = _fused_kv_tile(ctx_tile, s_tile, sh_tile, cos_tile, sin_tile, None, tail_rows)
        if kv_head_major:
            ax.dsl.store(ax.dsl.transpose(k_normed, perm=(1, 0, 2)), r=k_out[h0:h1, r0:r1, :])
            ax.dsl.store(ax.dsl.transpose(v_tile, perm=(1, 0, 2)), r=v_out[h0:h1, r0:r1, :])
        else:
            ax.dsl.store(k_normed, r=k_out[r0:r1, h0:h1, :])
            ax.dsl.store(v_tile, r=v_out[r0:r1, h0:h1, :])
    return k_out, v_out


def _ltx_qkv_sol_repack_body(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    k_weight,
    k_bias,
    k_norm_weight,
    v_weight,
    v_bias,
    cos_pe,
    sin_pe,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    heads,
    head_dim,
    block_size,
    sub_blocks,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    scale_f,
    q_scale=None,
    q_scale2=None,
    k_scale=None,
    k_scale2=None,
    v_scale=None,
    v_scale2=None,
    mod_out=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """Shared body for 4-core fused QKV projection + QK RMSNorm + Split RoPE + Sol-Attn repack.

    Reads ``x`` and ``cos_pe/sin_pe`` once via distributed 4-core SHOCM staging, runs
    Q -> K -> V sequentially in OCM, optionally emits modulated ``mod_out`` on-device and
    blends ``clean_scale``/``clean_shift`` for ``row < clean_prefix_len``, and writes directly
    to ``LtxSolAttnStreamContext`` workspaces (``q_blks`` pre-scaled by ``scale_f``, ``k_blks``,
    ``v_blks``, ``qbar``, ``kc``, ``vc``).
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, hidden_dim = x.shape
    inner_dim = heads * head_dim
    local_heads = heads // core_num
    capacity_blocks = block_lengths.shape[0]
    assert x.dtype == ax.bf16 and block_lengths.dtype == ax.fp32
    assert q_weight.shape[0] == inner_dim and q_bias.shape == (inner_dim,) and q_norm_weight.shape == (inner_dim,)
    assert k_weight.shape[0] == inner_dim and k_bias.shape == (inner_dim,) and k_norm_weight.shape == (inner_dim,)
    assert v_weight.shape[0] == inner_dim and v_bias.shape == (inner_dim,)
    assert heads % core_num == 0
    assert q_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert k_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert v_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert qbar.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert kc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert vc.shape == (core_num, local_heads, capacity_blocks, head_dim)

    full_blocks = tokens // block_size
    full_tokens = full_blocks * block_size
    partial_tokens = tokens - full_tokens
    max_tile_rows = max(sub_blocks * block_size, partial_tokens)
    use_shocm_in = bool(
        core_num > 1 and hidden_dim % core_num == 0 and max_tile_rows * hidden_dim * 2 <= LTX_PROJ_SHOCM_MAX_BYTES
    )
    if mod_out is not None:
        assert mod_out.shape == (tokens, hidden_dim) and mod_out.dtype == ax.bf16
        assert hidden_dim % core_num == 0
    if use_shocm_in or mod_out is not None:
        d_per_core = hidden_dim // core_num
        d0 = core_id * d_per_core
        d1 = d0 + d_per_core
    else:
        d0 = 0
        d1 = 0

    h0 = core_id * local_heads
    h1 = h0 + local_heads
    c0 = h0 * head_dim
    c1 = h1 * head_dim
    local_width = local_heads * head_dim

    staged_q_scale2 = None if q_scale2 is None else ax.dsl.load(q_scale2)
    staged_k_scale2 = None if k_scale2 is None else ax.dsl.load(k_scale2)
    staged_v_scale2 = None if v_scale2 is None else ax.dsl.load(v_scale2)
    q_w, q_s, q_s2 = slice_ltx_projection_weight_and_scales(q_weight, q_scale, staged_q_scale2, slice(c0, c1))
    k_w, k_s, k_s2 = slice_ltx_projection_weight_and_scales(k_weight, k_scale, staged_k_scale2, slice(c0, c1))
    v_w, v_s, v_s2 = slice_ltx_projection_weight_and_scales(v_weight, v_scale, staged_v_scale2, slice(c0, c1))

    q_lora_s = None if q_lora_scale is None else ax.dsl.load(q_lora_scale)
    k_lora_s = None if k_lora_scale is None else ax.dsl.load(k_lora_scale)
    v_lora_s = None if v_lora_scale is None else ax.dsl.load(v_lora_scale)
    q_lora_hoisted = hoist_ocm_lora_bf16(
        q_lora_a,
        q_lora_b,
        q_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=max_tile_rows,
        use_shocm=True,
        tag="qkv_q_lora",
    )
    k_lora_hoisted = hoist_ocm_lora_bf16(
        k_lora_a,
        k_lora_b,
        k_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=max_tile_rows,
        use_shocm=True,
        tag="qkv_k_lora",
    )
    v_lora_hoisted = hoist_ocm_lora_bf16(
        v_lora_a,
        v_lora_b,
        v_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=max_tile_rows,
        use_shocm=True,
        tag="qkv_v_lora",
    )
    fuse_kv_lora_pair = bool(
        k_lora_a is not None
        and v_lora_a is not None
        and core_num > 1
        and k_lora_a.shape[0] <= LORA_RANK_TILE
        and v_lora_a.shape[0] <= LORA_RANK_TILE
        and (
            (
                hidden_dim % core_num == 0
                and hidden_dim // core_num >= 64
                and (hidden_dim // core_num) % 16 == 0
                and core_num * max_tile_rows * (k_lora_a.shape[0] + v_lora_a.shape[0]) * 2 <= 1024 * 1024
            )
            or (k_lora_a.shape[0] % core_num == 0 and v_lora_a.shape[0] % core_num == 0)
        )
    )
    kv_lora_fused_a = None
    if (
        fuse_kv_lora_pair
        and k_lora_hoisted is not None
        and v_lora_hoisted is not None
        and k_lora_hoisted.a_ocm is not None
        and v_lora_hoisted.a_ocm is not None
        and k_lora_hoisted.a_shard_mode == "ic"
        and v_lora_hoisted.a_shard_mode == "ic"
        and k_lora_hoisted.a_prescaled
        and v_lora_hoisted.a_prescaled
    ):
        kv_lora_fused_a = ax.dsl.concat(k_lora_hoisted.a_ocm, v_lora_hoisted.a_ocm, dim=0)

    q_b = ax.dsl.load(q_bias[c0:c1])
    q_nw = ax.dsl.load(q_norm_weight[c0:c1]).reshape(1, local_width)
    k_b = ax.dsl.load(k_bias[c0:c1])
    k_nw = ax.dsl.load(k_norm_weight[c0:c1]).reshape(1, local_width)
    v_b = ax.dsl.load(v_bias[c0:c1])

    if mod_mode == MOD_NONE or per_token_mod:
        scale_const = None
        shift_const = None
    elif use_shocm_in:
        scale_const = ax.dsl.load(scale[:, d0:d1])
        shift_const = ax.dsl.load(shift[:, d0:d1])
    else:
        scale_const = ax.dsl.load(scale)
        shift_const = ax.dsl.load(shift)

    has_clean_prefix = bool(
        clean_prefix_len > 0
        and mod_mode != MOD_NONE
        and not per_token_mod
        and clean_scale is not None
        and clean_shift is not None
    )
    if has_clean_prefix:
        if use_shocm_in:
            cscale_const = ax.dsl.load(clean_scale[:, d0:d1])
            cshift_const = ax.dsl.load(clean_shift[:, d0:d1])
        else:
            cscale_const = ax.dsl.load(clean_scale)
            cshift_const = ax.dsl.load(clean_shift)
    else:
        cscale_const = None
        cshift_const = None

    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(inner_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    scale_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(scale_f))
    blens = ax.dsl.load(block_lengths)
    # reciprocal: blens [capacity_blocks] FP32 -> inv_blens [capacity_blocks] FP32.
    inv_blens = ax.dsl.reciprocal(blens, output_dtype=ax.fp32)
    zero_u32 = ax.dsl.zeros((1,), dtype=ax.uint32)

    q_core = q_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    k_core = k_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    v_core = v_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    qbar_core = qbar[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    kc_core = kc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    vc_core = vc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)

    q_core_flat = q_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    k_core_flat = k_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    v_core_flat = v_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    qbar_core_flat = qbar[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)
    kc_core_flat = kc[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)
    vc_core_flat = vc[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)

    def _emit_qkv_sol_tile(
        x_tile,
        s_tile,
        sh_tile,
        cos_tile,
        sin_tile,
        inv_b,
        rows_count: int,
        nb: int,
        *,
        in_loop: bool,
        use_dynamic_st: bool,
        b0_u32,
        sub_nb_u32,
        rows_blk_u32,
        rows_idx,
        r0_static: int,
        q_dst,
        k_dst,
        v_dst,
        qb_dst,
        kc_dst,
        vc_dst,
        mod_dst,
        clean_mask,
        noisy_mask,
        pad_tail: bool,
        tag: str,
    ):
        if use_shocm_in:
            if mod_mode != MOD_NONE:
                x_tile = _shocm_prepare_proj_input(
                    x_tile,
                    s_tile,
                    sh_tile,
                    dim=hidden_dim,
                    d0=d0,
                    core_id=core_id,
                    core_num=core_num,
                    mod_mode=mod_mode,
                    eps=eps,
                    in_range_loop=in_loop,
                    tag=f"qkv_sol_{tag}",
                    clean_mask=clean_mask,
                    noisy_mask=noisy_mask,
                    cs_local=cscale_const,
                    csh_local=cshift_const,
                )
        else:
            if mod_mode != MOD_NONE and clean_mask is not None:
                s_tile = ax.dsl.add(
                    ax.dsl.mul(ax.dsl.cast(cscale_const, dtype=ax.fp32), clean_mask, output_dtype=ax.fp32),
                    ax.dsl.mul(ax.dsl.cast(s_tile, dtype=ax.fp32), noisy_mask, output_dtype=ax.fp32),
                    output_dtype=ax.bf16,
                )
                sh_tile = ax.dsl.add(
                    ax.dsl.mul(ax.dsl.cast(cshift_const, dtype=ax.fp32), clean_mask, output_dtype=ax.fp32),
                    ax.dsl.mul(ax.dsl.cast(sh_tile, dtype=ax.fp32), noisy_mask, output_dtype=ax.fp32),
                    output_dtype=ax.bf16,
                )
            if mod_mode == MOD_ADAZERO:
                x_tile = ocm_ada_zero(x_tile, s_tile, sh_tile, eps=eps)
            elif mod_mode == MOD_AFFINE_ONLY:
                x_tile = ocm_affine_modulate(x_tile, s_tile, sh_tile)

        if mod_dst is not None:
            if in_loop:
                ax.dsl.select_scatter(x_tile[:, d0:d1], rows_idx, dim=0, r=mod_dst[:, d0:d1])
            else:
                ax.dsl.store(x_tile[:, d0:d1], r=mod_dst[r0_static : r0_static + rows_count, d0:d1])

        pad_zeros = ax.dsl.zeros((block_size - rows_count, local_heads, head_dim), dtype=ax.bf16) if pad_tail else None

        # Stage 1: Q projection -> Full-Width Q RMSNorm -> Split RoPE -> Core/Head-Major q_blks + qbar.
        q_tile = _project(x_tile, q_w, (rows_count, local_width), q_s, q_s2)
        if q_lora_a is not None:
            ocm_add_lora_bf16(
                x_tile,
                q_lora_a,
                q_lora_b,
                q_lora_s,
                slice(c0, c1),
                q_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_loop,
                hoisted=q_lora_hoisted,
                tag=f"qkv_q_lora_{tag}",
            )
        # add/mul/sum/div/mul: Q bias + full-width Q RMSNorm [rows, local_width] BF16.
        q_tile = ax.dsl.add(q_tile, q_b, output_dtype=ax.bf16)
        q_sq = ax.dsl.mul(q_tile, q_tile, output_dtype=ax.fp32)
        q_part_sq = ax.dsl.sum(q_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        q_total_sq = _shocm_reduce_sq(q_part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qkv_qsq_{tag}")
        q_denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(q_total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        q_normed = ax.dsl.mul(ax.dsl.div(q_tile, q_denom, output_dtype=ax.bf16), q_nw, output_dtype=ax.bf16).reshape(
            rows_count, local_heads, head_dim
        )
        if apply_rope:
            q_normed = ocm_apply_split_rope(q_normed, cos_tile, sin_tile)
        q_blk = (
            ax.dsl.concat(q_normed, pad_zeros, dim=0).reshape(1, block_size, local_heads, head_dim)
            if pad_tail
            else q_normed.reshape(nb, block_size, local_heads, head_dim)
        )
        # mul/transpose: q_blk [nb,B,Hl,D] BF16 -> q_scaled_t [Hl,nb,B,D] BF16.
        q_scaled_t = ax.dsl.transpose(ax.dsl.mul(q_blk, scale_bf16, output_dtype=ax.bf16), perm=(2, 0, 1, 3))
        # sum/mul/transpose: q_blk [nb,B,Hl,D] BF16 -> q_bar [Hl,nb,D] FP32.
        q_bar = ax.dsl.transpose(
            ax.dsl.mul(ax.dsl.sum(q_blk, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
            perm=(1, 0, 2),
        )
        if use_dynamic_st:
            ax.dsl.dynamic_st(q_scaled_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=q_dst)
            ax.dsl.dynamic_st(q_bar, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=qb_dst)
        else:
            ax.dsl.select_scatter(
                q_scaled_t.reshape(local_heads * nb, block_size, head_dim), rows_blk_u32, dim=0, r=q_dst
            )
            ax.dsl.select_scatter(q_bar.reshape(local_heads * nb, head_dim), rows_blk_u32, dim=0, r=qb_dst)

        # Stage 2: K projection -> Full-Width K RMSNorm -> Split RoPE -> Core/Head-Major k_blks + kc.
        k_tile = _project(x_tile, k_w, (rows_count, local_width), k_s, k_s2)
        h_kv_pair = None
        if fuse_kv_lora_pair:
            h_kv_pair = ocm_project_lora_pair_h_bf16(
                x_tile,
                k_lora_a,
                k_lora_s,
                v_lora_a,
                v_lora_s,
                core_id=core_id,
                core_num=core_num,
                in_range_loop=in_loop,
                hoisted0=k_lora_hoisted,
                hoisted1=v_lora_hoisted,
                fused_a_ocm=kv_lora_fused_a,
                tag=f"qkv_kv_lora_{tag}",
            )
            r_k = k_lora_a.shape[0]
            ocm_add_lora_from_h_bf16(
                h_kv_pair[:, :r_k],
                k_lora_b,
                slice(c0, c1),
                k_tile,
                hoisted_b_ocm=None if k_lora_hoisted is None else k_lora_hoisted.b_ocm,
            )
        elif k_lora_a is not None:
            ocm_add_lora_bf16(
                x_tile,
                k_lora_a,
                k_lora_b,
                k_lora_s,
                slice(c0, c1),
                k_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_loop,
                hoisted=k_lora_hoisted,
                tag=f"qkv_k_lora_{tag}",
            )
        # add/mul/sum/div/mul: K bias + full-width K RMSNorm [rows, local_width] BF16.
        k_tile = ax.dsl.add(k_tile, k_b, output_dtype=ax.bf16)
        k_sq = ax.dsl.mul(k_tile, k_tile, output_dtype=ax.fp32)
        k_part_sq = ax.dsl.sum(k_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        k_total_sq = _shocm_reduce_sq(k_part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qkv_ksq_{tag}")
        k_denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(k_total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        k_normed = ax.dsl.mul(ax.dsl.div(k_tile, k_denom, output_dtype=ax.bf16), k_nw, output_dtype=ax.bf16).reshape(
            rows_count, local_heads, head_dim
        )
        if apply_rope:
            k_normed = ocm_apply_split_rope(k_normed, cos_tile, sin_tile)
        k_blk = (
            ax.dsl.concat(k_normed, pad_zeros, dim=0).reshape(1, block_size, local_heads, head_dim)
            if pad_tail
            else k_normed.reshape(nb, block_size, local_heads, head_dim)
        )
        # transpose: k_blk [nb,B,Hl,D] BF16 -> k_t [Hl,nb,B,D] BF16.
        k_t = ax.dsl.transpose(k_blk, perm=(2, 0, 1, 3))
        # sum/mul/cast/transpose: k_blk [nb,B,Hl,D] BF16 -> kc_bf16 [Hl,nb,D] BF16.
        kc_bf16 = ax.dsl.transpose(
            ax.dsl.cast(
                ax.dsl.mul(ax.dsl.sum(k_blk, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
                dtype=ax.bf16,
            ),
            perm=(1, 0, 2),
        )
        if use_dynamic_st:
            ax.dsl.dynamic_st(k_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=k_dst)
            ax.dsl.dynamic_st(kc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=kc_dst)
        else:
            ax.dsl.select_scatter(k_t.reshape(local_heads * nb, block_size, head_dim), rows_blk_u32, dim=0, r=k_dst)
            ax.dsl.select_scatter(kc_bf16.reshape(local_heads * nb, head_dim), rows_blk_u32, dim=0, r=kc_dst)

        # Stage 3: V projection -> Core/Head-Major v_blks + vc (sum).
        v_tile = _project(x_tile, v_w, (rows_count, local_width), v_s, v_s2)
        if h_kv_pair is not None:
            r_k = k_lora_a.shape[0]
            ocm_add_lora_from_h_bf16(
                h_kv_pair[:, r_k:],
                v_lora_b,
                slice(c0, c1),
                v_tile,
                hoisted_b_ocm=None if v_lora_hoisted is None else v_lora_hoisted.b_ocm,
            )
            if in_loop and h_kv_pair.memory_type == ax.MemoryType.SHARED_OCM:
                _publish_for_readers(h_kv_pair, core_num)
        elif v_lora_a is not None:
            ocm_add_lora_bf16(
                x_tile,
                v_lora_a,
                v_lora_b,
                v_lora_s,
                slice(c0, c1),
                v_tile,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_loop,
                hoisted=v_lora_hoisted,
                tag=f"qkv_v_lora_{tag}",
            )
        if use_shocm_in and in_loop:
            # Release fence prevents WAR overwrite of shared x_tile on the next loop iteration.
            _publish_for_readers(x_tile, core_num)
        v_tile = ax.dsl.add(v_tile, v_b, output_dtype=ax.bf16).reshape(rows_count, local_heads, head_dim)
        v_blk = (
            ax.dsl.concat(v_tile, pad_zeros, dim=0).reshape(1, block_size, local_heads, head_dim)
            if pad_tail
            else v_tile.reshape(nb, block_size, local_heads, head_dim)
        )
        # transpose: v_blk [nb,B,Hl,D] BF16 -> v_t [Hl,nb,B,D] BF16.
        v_t = ax.dsl.transpose(v_blk, perm=(2, 0, 1, 3))
        # sum/cast/transpose: v_blk [nb,B,Hl,D] BF16 -> vc_bf16 [Hl,nb,D] BF16.
        vc_bf16 = ax.dsl.transpose(
            ax.dsl.cast(ax.dsl.sum(v_blk, dim=1, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16),
            perm=(1, 0, 2),
        )
        if use_dynamic_st:
            ax.dsl.dynamic_st(v_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=v_dst)
            ax.dsl.dynamic_st(vc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=vc_dst)
        else:
            ax.dsl.select_scatter(v_t.reshape(local_heads * nb, block_size, head_dim), rows_blk_u32, dim=0, r=v_dst)
            ax.dsl.select_scatter(vc_bf16.reshape(local_heads * nb, head_dim), rows_blk_u32, dim=0, r=vc_dst)

    def _static_load_and_emit(r0: int, r1: int, b0: int, nb: int, pad_tail: bool, tag: str):
        rows_count = r1 - r0
        clean_mask = None
        noisy_mask = None
        if use_shocm_in and mod_mode == MOD_NONE:
            x_tile = ax.dsl.create_tensor(
                (rows_count, hidden_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qkv_sol_{tag}_in"
            )
            ax.dsl.load(x[r0:r1, d0:d1], r=x_tile[:, d0:d1])
            _publish_for_readers(x_tile, core_num)
            s_tile, sh_tile = None, None
        else:
            x_tile = ax.dsl.load(x[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(x[r0:r1, :])
            if mod_mode != MOD_NONE and per_token_mod:
                s_tile = ax.dsl.load(scale[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(scale[r0:r1, :])
                sh_tile = ax.dsl.load(shift[r0:r1, d0:d1]) if use_shocm_in else ax.dsl.load(shift[r0:r1, :])
            elif has_clean_prefix:
                if r1 <= clean_prefix_len:
                    s_tile, sh_tile = cscale_const, cshift_const
                elif r0 >= clean_prefix_len:
                    s_tile, sh_tile = scale_const, shift_const
                else:
                    s_tile, sh_tile = scale_const, shift_const
                    clean_mask_np = (
                        (np.arange(r0, r1, dtype=np.int64) < clean_prefix_len).astype(np.float32).reshape(rows_count, 1)
                    )
                    clean_mask = ax.dsl.from_numpy(clean_mask_np, prefix=f"qkv_sol_cm_{tag}")
                    noisy_mask = ax.dsl.from_numpy(1.0 - clean_mask_np, prefix=f"qkv_sol_nm_{tag}")
            else:
                s_tile, sh_tile = scale_const, shift_const
        cos_tile = ax.dsl.load(cos_pe[r0:r1, h0:h1, :]) if apply_rope else None
        sin_tile = ax.dsl.load(sin_pe[r0:r1, h0:h1, :]) if apply_rope else None
        inv_b = inv_blens[b0 : b0 + nb].reshape(nb, 1, 1)
        rows_blk_u32 = ax.dsl.from_numpy(
            (
                np.arange(local_heads, dtype=np.uint32)[:, None] * capacity_blocks
                + (b0 + np.arange(nb, dtype=np.uint32))[None, :]
            ).reshape(local_heads * nb),
            prefix=f"qkv_sol_sr_{tag}",
        )
        _emit_qkv_sol_tile(
            x_tile,
            s_tile,
            sh_tile,
            cos_tile,
            sin_tile,
            inv_b,
            rows_count,
            nb,
            in_loop=False,
            use_dynamic_st=False,
            b0_u32=None,
            sub_nb_u32=None,
            rows_blk_u32=rows_blk_u32,
            rows_idx=None,
            r0_static=r0,
            q_dst=q_core_flat,
            k_dst=k_core_flat,
            v_dst=v_core_flat,
            qb_dst=qbar_core_flat,
            kc_dst=kc_core_flat,
            vc_dst=vc_core_flat,
            mod_dst=mod_out,
            clean_mask=clean_mask,
            noisy_mask=noisy_mask,
            pad_tail=pad_tail,
            tag=tag,
        )

    full_tiles = (full_blocks // sub_blocks) if sub_blocks > 0 else 0
    rem_blocks = full_blocks - full_tiles * sub_blocks

    if full_tiles == 1:
        _static_load_and_emit(0, sub_blocks * block_size, 0, sub_blocks, False, "f1")
    elif full_tiles > 1:
        sub_tokens = sub_blocks * block_size
        # Avoid AxDynamicSt's copy_units=1 multi-thread SDMA split when sub_blocks == 1.
        use_dyn_st = sub_blocks >= 2
        sub_blk_lane_u32 = ax.dsl.from_numpy(np.arange(sub_blocks, dtype=np.uint32), prefix="qkv_sol_sbl")
        sub_blk_stride_i32 = _ltx_scalar_i32(sub_blocks, "qkv_sol_sbs")
        sub_nb_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=sub_blocks)
        head_base_u32 = (
            None
            if use_dyn_st
            else ax.dsl.from_numpy(np.arange(local_heads, dtype=np.uint32) * capacity_blocks, prefix="qkv_sol_hb")
        )
        clean_plen_i32 = (
            ax.dsl.full((sub_tokens,), dtype=ax.int32, fill_value=int(clean_prefix_len)) if has_clean_prefix else None
        )
        one_f32_loop = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0) if has_clean_prefix else None
        t_idx = _ltx_scalar_i32(0, "qkv_sol_ti")
        t_zero = _ltx_scalar_i32(0, "qkv_sol_tz")
        t_stop = _ltx_scalar_i32(full_tiles, "qkv_sol_ts")
        t_step = _ltx_scalar_i32(1, "qkv_sol_tst")

        def _run_loop_tile(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c, mod_c):
            rows = _ltx_range_indices(tile_i, start_offset=0, tile_size=sub_tokens, prefix="qkv_sol_r")
            b0_u32 = ax.dsl.cast(ax.dsl.mul(tile_i, sub_blk_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)
            inv_b = ax.dsl.index_select(
                inv_blens, ax.dsl.add(sub_blk_lane_u32, b0_u32, output_dtype=ax.uint32), dim=0
            ).reshape(sub_blocks, 1, 1)
            clean_mask = None
            noisy_mask = None
            if use_shocm_in and mod_mode == MOD_NONE:
                x_tile = ax.dsl.create_tensor(
                    (sub_tokens, hidden_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="qkv_sol_loop_in"
                )
                ax.dsl.index_select(x[:, d0:d1], rows, dim=0, r=x_tile[:, d0:d1])
                _publish_for_readers(x_tile, core_num)
                s_tile, sh_tile = None, None
            else:
                x_tile = (
                    ax.dsl.index_select(x[:, d0:d1], rows, dim=0)
                    if use_shocm_in
                    else ax.dsl.index_select(x, rows, dim=0)
                )
                if mod_mode != MOD_NONE and per_token_mod:
                    s_tile = (
                        ax.dsl.index_select(scale[:, d0:d1], rows, dim=0)
                        if use_shocm_in
                        else ax.dsl.index_select(scale, rows, dim=0)
                    )
                    sh_tile = (
                        ax.dsl.index_select(shift[:, d0:d1], rows, dim=0)
                        if use_shocm_in
                        else ax.dsl.index_select(shift, rows, dim=0)
                    )
                else:
                    s_tile, sh_tile = scale_const, shift_const
                    if has_clean_prefix:
                        rows_i32 = ax.dsl.cast(rows, dtype=ax.int32)
                        clean_mask = ax.dsl.cast(_gt_mask_u16(clean_plen_i32, rows_i32), dtype=ax.fp32).reshape(
                            sub_tokens, 1
                        )
                        noisy_mask = ax.dsl.sub(one_f32_loop, clean_mask, output_dtype=ax.fp32)
            cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            rows_blk_u32 = None if use_dyn_st else ax.dsl.add(head_base_u32, b0_u32, output_dtype=ax.uint32)
            _emit_qkv_sol_tile(
                x_tile,
                s_tile,
                sh_tile,
                cos_tile,
                sin_tile,
                inv_b,
                sub_tokens,
                sub_blocks,
                in_loop=True,
                use_dynamic_st=use_dyn_st,
                b0_u32=b0_u32,
                sub_nb_u32=sub_nb_u32,
                rows_blk_u32=rows_blk_u32,
                rows_idx=rows,
                r0_static=0,
                q_dst=q_c,
                k_dst=k_c,
                v_dst=v_c,
                qb_dst=qb_c,
                kc_dst=kc_c,
                vc_dst=vc_c,
                mod_dst=mod_c,
                clean_mask=clean_mask,
                noisy_mask=noisy_mask,
                pad_tail=False,
                tag="loop",
            )

        if mod_out is not None:

            def tile_body_mod(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c, mod_c):
                _run_loop_tile(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c, mod_c)
                return q_c, k_c, v_c, qb_c, kc_c, vc_c, mod_c

            if use_dyn_st:
                ax.dsl.range(
                    t_idx,
                    t_zero,
                    t_stop,
                    t_step,
                    tile_body_mod,
                    q_core,
                    k_core,
                    v_core,
                    qbar_core,
                    kc_core,
                    vc_core,
                    mod_out,
                )
            else:
                ax.dsl.range(
                    t_idx,
                    t_zero,
                    t_stop,
                    t_step,
                    tile_body_mod,
                    q_core_flat,
                    k_core_flat,
                    v_core_flat,
                    qbar_core_flat,
                    kc_core_flat,
                    vc_core_flat,
                    mod_out,
                )
        else:

            def tile_body(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c):
                _run_loop_tile(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c, None)
                return q_c, k_c, v_c, qb_c, kc_c, vc_c

            if use_dyn_st:
                ax.dsl.range(
                    t_idx, t_zero, t_stop, t_step, tile_body, q_core, k_core, v_core, qbar_core, kc_core, vc_core
                )
            else:
                ax.dsl.range(
                    t_idx,
                    t_zero,
                    t_stop,
                    t_step,
                    tile_body,
                    q_core_flat,
                    k_core_flat,
                    v_core_flat,
                    qbar_core_flat,
                    kc_core_flat,
                    vc_core_flat,
                )

    if rem_blocks > 0:
        b0 = full_tiles * sub_blocks
        _static_load_and_emit(b0 * block_size, full_tokens, b0, rem_blocks, False, "rem")

    if partial_tokens > 0:
        _static_load_and_emit(full_tokens, tokens, full_blocks, 1, True, "tail")


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QKV_SOL_REPACK_DUMP_PATH", "/tmp/minimax_h3_ltx_qkv_sol_repack"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_qkv_sol_repack_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    k_weight,
    k_bias,
    k_norm_weight,
    v_weight,
    v_bias,
    cos_pe,
    sin_pe,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    heads,
    head_dim,
    block_size,
    sub_blocks,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    scale_f,
    q_scale=None,
    q_scale2=None,
    k_scale=None,
    k_scale2=None,
    v_scale=None,
    v_scale2=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """4-core fused QKV projection + QK RMSNorm + Split RoPE + Sol-Attn Core/Head-Major repack."""
    _ltx_qkv_sol_repack_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        k_weight,
        k_bias,
        k_norm_weight,
        v_weight,
        v_bias,
        cos_pe,
        sin_pe,
        block_lengths,
        q_blks,
        k_blks,
        v_blks,
        qbar,
        kc,
        vc,
        heads,
        head_dim,
        block_size,
        sub_blocks,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        scale_f,
        q_scale=q_scale,
        q_scale2=q_scale2,
        k_scale=k_scale,
        k_scale2=k_scale2,
        v_scale=v_scale,
        v_scale2=v_scale2,
        mod_out=None,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
        k_lora_a=k_lora_a,
        k_lora_b=k_lora_b,
        k_lora_scale=k_lora_scale,
        v_lora_a=v_lora_a,
        v_lora_b=v_lora_b,
        v_lora_scale=v_lora_scale,
        clean_prefix_len=clean_prefix_len,
        clean_scale=clean_scale,
        clean_shift=clean_shift,
    )
    return q_blks, k_blks, v_blks, qbar, kc, vc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QKV_SOL_REPACK_MOD_DUMP_PATH", "/tmp/minimax_h3_ltx_qkv_sol_repack_mod"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_qkv_sol_repack_mod_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    k_weight,
    k_bias,
    k_norm_weight,
    v_weight,
    v_bias,
    cos_pe,
    sin_pe,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    mod_out,
    heads,
    head_dim,
    block_size,
    sub_blocks,
    mod_mode,
    per_token_mod,
    apply_rope,
    eps,
    scale_f,
    q_scale=None,
    q_scale2=None,
    k_scale=None,
    k_scale2=None,
    v_scale=None,
    v_scale2=None,
    q_lora_a=None,
    q_lora_b=None,
    q_lora_scale=None,
    k_lora_a=None,
    k_lora_b=None,
    k_lora_scale=None,
    v_lora_a=None,
    v_lora_b=None,
    v_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """4-core fused QKV projection + Sol-Attn repack emitting modulated ``mod_out`` on-device."""
    _ltx_qkv_sol_repack_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        k_weight,
        k_bias,
        k_norm_weight,
        v_weight,
        v_bias,
        cos_pe,
        sin_pe,
        block_lengths,
        q_blks,
        k_blks,
        v_blks,
        qbar,
        kc,
        vc,
        heads,
        head_dim,
        block_size,
        sub_blocks,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        scale_f,
        q_scale=q_scale,
        q_scale2=q_scale2,
        k_scale=k_scale,
        k_scale2=k_scale2,
        v_scale=v_scale,
        v_scale2=v_scale2,
        mod_out=mod_out,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
        k_lora_a=k_lora_a,
        k_lora_b=k_lora_b,
        k_lora_scale=k_lora_scale,
        v_lora_a=v_lora_a,
        v_lora_b=v_lora_b,
        v_lora_scale=v_lora_scale,
        clean_prefix_len=clean_prefix_len,
        clean_scale=clean_scale,
        clean_shift=clean_shift,
    )
    return q_blks, k_blks, v_blks, qbar, kc, vc, mod_out


def _online_softmax_update(q_scaled, k_hd, v_hd, mask_tile, running_max, running_sum, acc):
    """Merge one KV tile into online softmax state using BF16 dual-exp ``exp_sum`` fusion.

    Mirrors ``dense_attn_kernel.py:_online_attention_merge_head_group_wide``: BF16 scores halve
    OCM footprint and TENG work, dual ``exp(bf16)``/``exp(fp32)`` + ``sum(fp32)`` on the shared
    shifted tensor triggers AX8860 hardware ``exp_sum`` fusion, and ``output_add_assign=True``
    eliminates the separate ``pv`` buffer and ``AxAdd``.
    """
    hc, qt, _ = q_scaled.shape
    # matmul: q_scaled [hc,qt,D] BF16 @ k_hd^T [hc,kt,D] BF16 -> scores [hc,qt,kt] BF16.
    scores = ax.dsl.matmul(q_scaled, k_hd, transposed=True, output_dtype=ax.bf16)
    if mask_tile is not None:
        # add: in-place BF16 additive mask on scores [hc,qt,kt] BF16.
        ax.dsl.add(scores, mask_tile, output_dtype=ax.bf16, r=scores)
    # max/maximum: row max [hc,qt] BF16.
    tile_max = ax.dsl.max(scores, dim=-1)
    new_max = ax.dsl.maximum(running_max, tile_max, output_dtype=ax.bf16)
    # exp: rescale factor [hc,qt] FP32 for previous accumulator/normalizer.
    old_scale = ax.dsl.exp(ax.dsl.sub(running_max, new_max, output_dtype=ax.bf16), output_dtype=ax.fp32)
    ax.dsl.mul(acc, old_scale.reshape(hc, qt, 1), output_dtype=ax.fp32, r=acc)
    shifted = ax.dsl.sub(scores, new_max.reshape(hc, qt, 1), output_dtype=ax.bf16)
    # Dual exp on shared shifted BF16 triggers backend `exp_sum` fusion (bf16 probs + fp32 sum).
    probs_bf16 = ax.dsl.exp(shifted, output_dtype=ax.bf16)
    probs_fp32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
    tile_sum = ax.dsl.sum(probs_fp32, dim=-1, output_dtype=ax.fp32)
    # matmul: probs_bf16 [hc,qt,kt] BF16 @ v_hd [hc,kt,D] BF16 -> acc [hc,qt,D] FP32 (+=).
    ax.dsl.matmul(probs_bf16, v_hd, transposed=False, output_dtype=ax.fp32, output_add_assign=True, r=acc)
    ax.dsl.add(ax.dsl.mul(running_sum, old_scale, output_dtype=ax.fp32), tile_sum, output_dtype=ax.fp32, r=running_sum)
    ax.dsl.move(new_max, r=running_max)
    return running_max, running_sum, acc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_DENSE_ATTN_DUMP_PATH", "/tmp/minimax_h3_ltx_dense_attn"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_dense_attention_kernel(
    q, k, v, attn_mask, valid_row, output, q_tile, kv_tile, has_mask, mask_key_only, kv_head_major=False
):
    """General 4-core multi-head online-softmax dense/cross attention with ``ax.dsl.range``.

    ``q`` is ``[T_q, H, D]``, ``k`` and ``v`` are ``[T_k, H, D]`` (or ``[H, T_k, D]`` when
    ``kv_head_major=True``), ``output`` is ``[T_q, H, D]`` in BF16.  4 cores shard ``H``
    disjointly (zero cross-core sync) and dispatch to:
    * **Fast Path A (OCM-resident single-pass CA)**: 4-head outer chunks + inner ``hgt=2``
      single-pass softmax + ``unroll_factor=3`` (65%+ MFU on 46368x1024 Text CA).
    * **Fast Path B (Streaming large dense SA)**: all ``local_heads`` inside one KV loop +
      inner ``hgt=2`` + paired ``2x256`` Q tiles sharing each K/V load + multi-page KV
      pipeline (89% MFU on 46368x46368 L0 SA with ``kv_head_major=True``).
    * **General Path**: arbitrary ``T_q``/``T_k``/``attn_mask``/``valid_row`` fallback.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    t_q, heads, head_dim = q.shape
    if kv_head_major:
        k_heads, t_k, k_dim = k.shape
        assert k_heads == heads and k_dim == head_dim
        assert v.shape == (heads, t_k, head_dim)
    else:
        t_k, k_heads, k_dim = k.shape
        assert k_heads == heads and k_dim == head_dim
        assert v.shape == (t_k, heads, head_dim)
    assert output.shape == (t_q, heads, head_dim)
    assert q.dtype == ax.bf16 and k.dtype == ax.bf16 and v.dtype == ax.bf16 and output.dtype == ax.bf16
    assert heads % core_num == 0
    if has_mask:
        expected_m_rows = 1 if mask_key_only else t_q
        assert attn_mask.shape == (expected_m_rows, t_k)
        assert valid_row.shape == (expected_m_rows, 1)

    local_heads = heads // core_num
    core_h0 = core_id * local_heads
    # 4-head chunks saturate all 4 AX8860 CONV/TENG engines while halving K/V OCM footprint.
    h_tile = 4 if (local_heads >= 4 and local_heads % 4 == 0) else local_heads
    kv_chunks = (t_k + kv_tile - 1) // kv_tile
    ocm_resident_kv = (h_tile * t_k * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES and kv_chunks <= 8

    inv_sqrt_d = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(head_dim**-0.5))
    k_full_tiles, k_tail = divmod(t_k, kv_tile)

    # Fast Path B: Large streaming dense SA (e.g. L0 46368x46368): all local_heads in one KV loop,
    # inner hgt=2, paired 2x256 Q sharing each K/V load, multi-page KV inner loop.
    if (
        not ocm_resident_kv
        and not has_mask
        and local_heads >= 4
        and local_heads % 2 == 0
        and q_tile == 256
        and kv_tile == 512
        and t_q >= 512
        and t_k >= 512
    ):
        h0 = core_h0
        h1 = core_h0 + local_heads
        hgt = 2
        q_sub = 256
        q_step = q_sub * 2
        q_pair_tiles, q_pair_tail = divmod(t_q, q_step)
        if kv_head_major and k_full_tiles % 6 == 0:
            inner_pages, kv_unroll = 6, 1
        elif k_full_tiles % 3 == 0:
            inner_pages, kv_unroll = 3, 1
        else:
            inner_pages, kv_unroll = 1, (2 if k_full_tiles >= 2 else 1)
        k_outer = k_full_tiles // inner_pages

        def _merge_hg(q_g, k_g, v_g, m_g, s_g, a_g):
            g, qt = q_g.shape[0], q_g.shape[1]
            scores = ax.dsl.matmul(q_g, k_g, transposed=True, output_dtype=ax.bf16)
            bmax = ax.dsl.max(scores, dim=-1)
            umax = ax.dsl.maximum(m_g, bmax, output_dtype=ax.bf16)
            ratio = ax.dsl.exp(ax.dsl.sub(m_g, umax, output_dtype=ax.bf16), output_dtype=ax.fp32)
            ax.dsl.mul(ratio.reshape(g, qt, 1), a_g, output_dtype=ax.fp32, r=a_g)
            shifted = ax.dsl.sub(scores, umax.reshape(g, qt, 1), output_dtype=ax.bf16)
            p_bf = ax.dsl.exp(shifted, output_dtype=ax.bf16)
            p_f32 = ax.dsl.exp(shifted, output_dtype=ax.fp32)
            bsum = ax.dsl.sum(p_f32, dim=-1, output_dtype=ax.fp32)
            ax.dsl.matmul(p_bf, v_g, transposed=False, output_dtype=ax.fp32, output_add_assign=True, r=a_g)
            ax.dsl.add(ax.dsl.mul(ratio, s_g, output_dtype=ax.fp32), bsum, output_dtype=ax.fp32, r=s_g)
            ax.dsl.move(umax, r=m_g)

        def _load_kv_hg(hs, he, k_rows):
            if kv_head_major:
                return (
                    ax.dsl.index_select(k[h0 + hs : h0 + he, :, :], k_rows, dim=1),
                    ax.dsl.index_select(v[h0 + hs : h0 + he, :, :], k_rows, dim=1),
                )
            return (
                ax.dsl.transpose(ax.dsl.index_select(k[:, h0 + hs : h0 + he, :], k_rows, dim=0), perm=(1, 0, 2)),
                ax.dsl.transpose(ax.dsl.index_select(v[:, h0 + hs : h0 + he, :], k_rows, dim=0), perm=(1, 0, 2)),
            )

        def _load_kv_hg_tail(hs, he, k0):
            if kv_head_major:
                return (
                    ax.dsl.load(k[h0 + hs : h0 + he, k0 : k0 + k_tail, :]),
                    ax.dsl.load(v[h0 + hs : h0 + he, k0 : k0 + k_tail, :]),
                )
            return (
                ax.dsl.transpose(ax.dsl.load(k[k0 : k0 + k_tail, h0 + hs : h0 + he, :]), perm=(1, 0, 2)),
                ax.dsl.transpose(ax.dsl.load(v[k0 : k0 + k_tail, h0 + hs : h0 + he, :]), perm=(1, 0, 2)),
            )

        if q_pair_tiles > 0:

            def q_pair_body(qt_idx, out_c):
                base_u32 = ax.dsl.cast(
                    ax.dsl.mul(qt_idx, _ltx_scalar_i32(q_step, "da_qst"), output_dtype=ax.int32), dtype=ax.uint32
                )
                rows0 = ax.dsl.add(
                    ax.dsl.from_numpy(np.arange(q_sub, dtype=np.uint32), prefix="da_ql0"),
                    base_u32,
                    output_dtype=ax.uint32,
                )
                rows1 = ax.dsl.add(
                    ax.dsl.from_numpy(np.arange(q_sub, q_step, dtype=np.uint32), prefix="da_ql1"),
                    base_u32,
                    output_dtype=ax.uint32,
                )
                q0 = ax.dsl.mul(
                    ax.dsl.transpose(ax.dsl.index_select(q[:, h0:h1, :], rows0, dim=0), perm=(1, 0, 2)),
                    inv_sqrt_d,
                    output_dtype=ax.bf16,
                )
                q1 = ax.dsl.mul(
                    ax.dsl.transpose(ax.dsl.index_select(q[:, h0:h1, :], rows1, dim=0), perm=(1, 0, 2)),
                    inv_sqrt_d,
                    output_dtype=ax.bf16,
                )
                rm0 = ax.dsl.full((local_heads, q_sub), dtype=ax.bf16, fill_value=ONLINE_MAX_FLOOR)
                rs0 = ax.dsl.zeros((local_heads, q_sub), dtype=ax.fp32)
                ac0 = ax.dsl.zeros((local_heads, q_sub, head_dim), dtype=ax.fp32)
                rm1 = ax.dsl.full((local_heads, q_sub), dtype=ax.bf16, fill_value=ONLINE_MAX_FLOOR)
                rs1 = ax.dsl.zeros((local_heads, q_sub), dtype=ax.fp32)
                ac1 = ax.dsl.zeros((local_heads, q_sub, head_dim), dtype=ax.fp32)

                def kv_outer_body(ko_idx, rm0, rs0, ac0, rm1, rs1, ac1):
                    kbase = ax.dsl.mul(ko_idx, _ltx_scalar_i32(inner_pages * kv_tile, "da_kstr"), output_dtype=ax.int32)
                    for pg in range(inner_pages):
                        koff = ax.dsl.cast(
                            ax.dsl.add(kbase, _ltx_scalar_i32(pg * kv_tile, f"da_kpg_{pg}"), output_dtype=ax.int32),
                            dtype=ax.uint32,
                        )
                        k_rows = ax.dsl.add(
                            ax.dsl.from_numpy(np.arange(kv_tile, dtype=np.uint32), prefix=f"da_kln_{pg}"),
                            koff,
                            output_dtype=ax.uint32,
                        )
                        for hs in range(0, local_heads, hgt):
                            he = min(hs + hgt, local_heads)
                            kg, vg = _load_kv_hg(hs, he, k_rows)
                            _merge_hg(q0[hs:he], kg, vg, rm0[hs:he], rs0[hs:he], ac0[hs:he])
                            _merge_hg(q1[hs:he], kg, vg, rm1[hs:he], rs1[hs:he], ac1[hs:he])
                    return rm0, rs0, ac0, rm1, rs1, ac1

                ax.dsl.range(
                    _ltx_scalar_i32(0, "da_ki"),
                    _ltx_scalar_i32(0, "da_ks"),
                    _ltx_scalar_i32(k_outer, "da_ke"),
                    _ltx_scalar_i32(1, "da_kp"),
                    kv_outer_body,
                    rm0,
                    rs0,
                    ac0,
                    rm1,
                    rs1,
                    ac1,
                    unroll_factor=kv_unroll,
                )
                if k_tail > 0:
                    for hs in range(0, local_heads, hgt):
                        he = min(hs + hgt, local_heads)
                        kg, vg = _load_kv_hg_tail(hs, he, k_full_tiles * kv_tile)
                        _merge_hg(q0[hs:he], kg, vg, rm0[hs:he], rs0[hs:he], ac0[hs:he])
                        _merge_hg(q1[hs:he], kg, vg, rm1[hs:he], rs1[hs:he], ac1[hs:he])
                o0 = ax.dsl.transpose(
                    ax.dsl.div(ac0, rs0.reshape(local_heads, q_sub, 1), output_dtype=ax.bf16), perm=(1, 0, 2)
                )
                o1 = ax.dsl.transpose(
                    ax.dsl.div(ac1, rs1.reshape(local_heads, q_sub, 1), output_dtype=ax.bf16), perm=(1, 0, 2)
                )
                ax.dsl.select_scatter(o0, rows0, dim=0, r=out_c[:, h0:h1, :])
                ax.dsl.select_scatter(o1, rows1, dim=0, r=out_c[:, h0:h1, :])
                return out_c

            ax.dsl.range(
                _ltx_scalar_i32(0, "da_qi"),
                _ltx_scalar_i32(0, "da_qs"),
                _ltx_scalar_i32(q_pair_tiles, "da_qe"),
                _ltx_scalar_i32(1, "da_qp"),
                q_pair_body,
                output,
            )

        if q_pair_tail > 0:
            q0_s = q_pair_tiles * q_step
            for sub_off in range(0, q_pair_tail, q_sub):
                sub_end = min(sub_off + q_sub, q_pair_tail)
                qt = sub_end - sub_off
                qs_t = ax.dsl.mul(
                    ax.dsl.transpose(ax.dsl.load(q[q0_s + sub_off : q0_s + sub_end, h0:h1, :]), perm=(1, 0, 2)),
                    inv_sqrt_d,
                    output_dtype=ax.bf16,
                )
                rm = ax.dsl.full((local_heads, qt), dtype=ax.bf16, fill_value=ONLINE_MAX_FLOOR)
                rs = ax.dsl.zeros((local_heads, qt), dtype=ax.fp32)
                ac = ax.dsl.zeros((local_heads, qt, head_dim), dtype=ax.fp32)

                def kv_tail_body(kt_idx, rm, rs, ac):
                    k_rows = _ltx_range_indices(kt_idx, start_offset=0, tile_size=kv_tile, prefix=f"da_ktt_{sub_off}")
                    for hs in range(0, local_heads, hgt):
                        he = min(hs + hgt, local_heads)
                        kg, vg = _load_kv_hg(hs, he, k_rows)
                        _merge_hg(qs_t[hs:he], kg, vg, rm[hs:he], rs[hs:he], ac[hs:he])
                    return rm, rs, ac

                ax.dsl.range(
                    _ltx_scalar_i32(0, f"da_kti_{sub_off}"),
                    _ltx_scalar_i32(0, f"da_kts_{sub_off}"),
                    _ltx_scalar_i32(k_full_tiles, f"da_kte_{sub_off}"),
                    _ltx_scalar_i32(1, f"da_ktp_{sub_off}"),
                    kv_tail_body,
                    rm,
                    rs,
                    ac,
                    unroll_factor=kv_unroll,
                )
                if k_tail > 0:
                    for hs in range(0, local_heads, hgt):
                        he = min(hs + hgt, local_heads)
                        kg, vg = _load_kv_hg_tail(hs, he, k_full_tiles * kv_tile)
                        _merge_hg(qs_t[hs:he], kg, vg, rm[hs:he], rs[hs:he], ac[hs:he])
                o_t = ax.dsl.transpose(
                    ax.dsl.div(ac, rs.reshape(local_heads, qt, 1), output_dtype=ax.bf16), perm=(1, 0, 2)
                )
                ax.dsl.store(o_t, r=output[q0_s + sub_off : q0_s + sub_end, h0:h1, :])
        return output

    # Round-4 OCM-resident / general dense attention setup (with zero-sync SHOCM K/V staging,
    # 4-DAU reduce_max_sub fusion, in-place K scaling, pre-transposed V, and 6x Q-tile unroll).
    eff_q_tile = q_tile
    eff_kv_tile = kv_tile
    use_shocm_k = False
    use_shocm_v = False

    if ocm_resident_kv and kv_tile >= 256 and kv_tile < t_k <= 1024:
        if (h_tile * eff_q_tile * t_k * 2) <= 1024 * 1024:
            eff_kv_tile = t_k
        elif eff_q_tile >= 256 and (eff_q_tile % 2 == 0) and (h_tile * (eff_q_tile // 2) * t_k * 2) <= 1024 * 1024:
            eff_q_tile = eff_q_tile // 2
            eff_kv_tile = t_k

    # AX8860 hardware `exp_sum` requires width % 16 == 0 for the unpadded TENG path.
    pad_k = (16 - (t_k % 16)) % 16
    t_k_eff = t_k
    if (
        ocm_resident_kv
        and pad_k == 8
        and eff_kv_tile == t_k
        and (h_tile * (t_k + pad_k) * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES
        and (h_tile * eff_q_tile * (t_k + pad_k) * 2) <= 1024 * 1024
    ):
        t_k_eff = t_k + pad_k
        eff_kv_tile = t_k_eff
    else:
        pad_k = 0

    if ocm_resident_kv and core_num > 1 and t_q >= 512 and eff_kv_tile == t_k_eff:
        t_k_aligned = ((t_k_eff + 15) // 16) * 16
        shocm_k_bytes = core_num * h_tile * t_k_eff * head_dim * 2
        shocm_v_bytes = core_num * h_tile * t_k_aligned * head_dim * 2
        if shocm_k_bytes + shocm_v_bytes <= LTX_ATTN_SHOCM_MAX_BYTES:
            use_shocm_k = True
            use_shocm_v = True
        elif shocm_k_bytes <= LTX_ATTN_SHOCM_MAX_BYTES and (h_tile * t_k_eff * head_dim * 2) >= 1024 * 1024:
            use_shocm_k = True

    if ocm_resident_kv and eff_kv_tile == t_k_eff and eff_q_tile >= 128 and eff_q_tile < t_q < 2 * eff_q_tile:
        balanced_q = ((t_q + 1) // 2 + 15) // 16 * 16
        if balanced_q < eff_q_tile:
            eff_q_tile = balanced_q

    q_full_tiles, q_tail = divmod(t_q, eff_q_tile)
    k_full_tiles, k_tail = divmod(t_k_eff, eff_kv_tile)
    scale_on_k = t_k < t_q
    pretranspose_v = q_full_tiles >= 2
    v_perm_tm = (1, 2, 0) if pretranspose_v else (1, 0, 2)
    k_sh = (
        ax.dsl.create_tensor((core_num, h_tile, t_k_eff, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="da_ksh")
        if use_shocm_k
        else None
    )
    v_sh_shape = (h_tile, head_dim, t_k_eff) if pretranspose_v else (h_tile, t_k_eff, head_dim)
    v_sh = (
        ax.dsl.create_tensor((core_num, *v_sh_shape), ax.bf16, ax.MemoryType.SHARED_OCM, name="da_vsh")
        if use_shocm_v
        else None
    )
    mask_const = ax.dsl.load(attn_mask) if (has_mask and mask_key_only and ocm_resident_kv) else None
    if mask_const is not None and pad_k > 0:
        mask_pad_neg = ax.dsl.full((1, pad_k), dtype=ax.bf16, fill_value=-1e20)
        mask_const = ax.dsl.concat(mask_const, mask_pad_neg, dim=1)
    valid_row_const = ax.dsl.load(valid_row).reshape(1, 1, 1) if (has_mask and mask_key_only) else None

    def _finalize_masked_out(out_hd, q_rows_idx, q0_static: int, qt: int):
        if has_mask:
            if mask_key_only:
                vr = valid_row_const
            elif q_rows_idx is not None:
                vr = ax.dsl.index_select(valid_row, q_rows_idx, dim=0).reshape(1, qt, 1)
            else:
                vr = ax.dsl.load(valid_row[q0_static : q0_static + qt, :]).reshape(1, qt, 1)
            out_hd = ax.dsl.mul(out_hd, vr, output_dtype=ax.bf16)
        return ax.dsl.transpose(out_hd, perm=(1, 0, 2))

    for hc_idx, lh0 in enumerate(range(0, local_heads, h_tile)):
        lh1 = min(lh0 + h_tile, local_heads)
        hc = lh1 - lh0
        h0 = core_h0 + lh0
        h1 = core_h0 + lh1

        if ocm_resident_kv:
            # Load (and optionally scale/transpose) K/V ONCE per head chunk outside the Q loop.
            k_raw = ax.dsl.load(k[h0:h1, :, :]) if kv_head_major else ax.dsl.load(k[:, h0:h1, :])
            if scale_on_k:
                ax.dsl.mul(k_raw, inv_sqrt_d, output_dtype=ax.bf16, r=k_raw)
            if k_sh is not None:
                k_all = k_sh[core_id : core_id + 1].reshape(hc, t_k_eff, head_dim)
            elif pad_k > 0:
                k_all = ax.dsl.create_tensor((hc, t_k_eff, head_dim), dtype=ax.bf16)
            else:
                k_all = None

            if kv_head_major:
                if pad_k > 0:
                    ax.dsl.move(k_raw, r=k_all[:, :t_k, :])
                    ax.dsl.move(ax.dsl.zeros((hc, pad_k, head_dim), dtype=ax.bf16), r=k_all[:, t_k:t_k_eff, :])
                elif k_all is not None:
                    ax.dsl.move(k_raw, r=k_all)
                else:
                    k_all = k_raw
            else:
                if pad_k > 0:
                    ax.dsl.transpose(k_raw, perm=(1, 0, 2), r=k_all[:, :t_k, :])
                    ax.dsl.move(ax.dsl.zeros((hc, pad_k, head_dim), dtype=ax.bf16), r=k_all[:, t_k:t_k_eff, :])
                elif k_all is not None:
                    ax.dsl.transpose(k_raw, perm=(1, 0, 2), r=k_all)
                else:
                    k_all = ax.dsl.transpose(k_raw, perm=(1, 0, 2))

            v_raw = ax.dsl.load(v[h0:h1, :, :]) if kv_head_major else ax.dsl.load(v[:, h0:h1, :])
            v_local_shape = (hc, head_dim, t_k_eff) if pretranspose_v else (hc, t_k_eff, head_dim)
            if v_sh is not None:
                v_all = v_sh[core_id : core_id + 1].reshape(*v_local_shape)
            elif pad_k > 0:
                v_all = ax.dsl.create_tensor(v_local_shape, dtype=ax.bf16)
            else:
                v_all = None

            if kv_head_major:
                if pretranspose_v:
                    if pad_k > 0:
                        ax.dsl.transpose(v_raw, perm=(0, 2, 1), r=v_all[:, :, :t_k])
                        ax.dsl.move(ax.dsl.zeros((hc, head_dim, pad_k), dtype=ax.bf16), r=v_all[:, :, t_k:t_k_eff])
                    elif v_all is not None:
                        ax.dsl.transpose(v_raw, perm=(0, 2, 1), r=v_all)
                    else:
                        v_all = ax.dsl.transpose(v_raw, perm=(0, 2, 1))
                else:
                    if pad_k > 0:
                        ax.dsl.move(v_raw, r=v_all[:, :t_k, :])
                        ax.dsl.move(ax.dsl.zeros((hc, pad_k, head_dim), dtype=ax.bf16), r=v_all[:, t_k:t_k_eff, :])
                    elif v_all is not None:
                        ax.dsl.move(v_raw, r=v_all)
                    else:
                        v_all = v_raw
            else:
                if pad_k > 0:
                    if pretranspose_v:
                        ax.dsl.transpose(v_raw, perm=v_perm_tm, r=v_all[:, :, :t_k])
                        ax.dsl.move(ax.dsl.zeros((hc, head_dim, pad_k), dtype=ax.bf16), r=v_all[:, :, t_k:t_k_eff])
                    else:
                        ax.dsl.transpose(v_raw, perm=v_perm_tm, r=v_all[:, :t_k, :])
                        ax.dsl.move(ax.dsl.zeros((hc, pad_k, head_dim), dtype=ax.bf16), r=v_all[:, t_k:t_k_eff, :])
                elif v_all is not None:
                    ax.dsl.transpose(v_raw, perm=v_perm_tm, r=v_all)
                else:
                    v_all = ax.dsl.transpose(v_raw, perm=v_perm_tm)

            def _attend_q_resident(q_raw, q_rows_idx, q0_static: int, qt: int):
                q_hd = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
                q_in = q_hd if scale_on_k else ax.dsl.mul(q_hd, inv_sqrt_d, output_dtype=ax.bf16)
                mask_q_slice = None
                if has_mask and not mask_key_only:
                    if q_rows_idx is not None:
                        mask_q_slice = ax.dsl.index_select(attn_mask, q_rows_idx, dim=0)
                    else:
                        mask_q_slice = ax.dsl.load(attn_mask[q0_static : q0_static + qt, :])
                    if pad_k > 0:
                        mask_q_pad = ax.dsl.full((qt, pad_k), dtype=ax.bf16, fill_value=-1e20)
                        mask_q_slice = ax.dsl.concat(mask_q_slice, mask_q_pad, dim=1)

                running_max = None
                running_sum = None
                acc = None
                single_pass_kv = eff_kv_tile == t_k_eff
                for k0 in range(0, t_k_eff, eff_kv_tile):
                    k1 = min(k0 + eff_kv_tile, t_k_eff)
                    kt = k1 - k0
                    k_sub = k_all if (k0 == 0 and k1 == t_k_eff) else k_all[:, k0:k1, :]
                    if k0 == 0 and k1 == t_k_eff:
                        v_sub = v_all
                    else:
                        v_sub = v_all[:, :, k0:k1] if pretranspose_v else v_all[:, k0:k1, :]
                    # matmul: q_in [hc,qt,D] BF16 @ k_sub^T [hc,kt,D] BF16 -> scores [hc,qt,kt] BF16.
                    scores = ax.dsl.matmul(q_in, k_sub, transposed=True, output_dtype=ax.bf16)
                    if has_mask:
                        if mask_key_only:
                            m_sub = mask_const[:, k0:k1].reshape(1, 1, kt)
                        else:
                            m_sub = mask_q_slice[:, k0:k1].reshape(1, qt, kt)
                        ax.dsl.add(scores, m_sub, output_dtype=ax.bf16, r=scores)
                    elif pad_k > 0:
                        pad_fill = ax.dsl.full((hc, qt, pad_k), dtype=ax.bf16, fill_value=-1e20)
                        ax.dsl.move(pad_fill, r=scores[:, :, t_k:t_k_eff])
                    if single_pass_kv:
                        # keepdim=True + in-place sub fuses to 4-DAU `reduce_max_sub` via OpTiler("reduce_max_sub").
                        row_max = ax.dsl.max(scores, dim=-1, keepdim=True)
                        ax.dsl.sub(scores, row_max, output_dtype=ax.bf16, r=scores)
                        probs_bf16 = ax.dsl.exp(scores, output_dtype=ax.bf16)
                        probs_fp32 = ax.dsl.exp(scores, output_dtype=ax.fp32)
                        running_sum = ax.dsl.sum(probs_fp32, dim=-1, output_dtype=ax.fp32)
                        acc = ax.dsl.matmul(probs_bf16, v_sub, transposed=pretranspose_v, output_dtype=ax.fp32)
                    else:
                        tile_max = ax.dsl.max(scores, dim=-1)
                        if running_max is None:
                            running_max = tile_max
                            ax.dsl.sub(scores, running_max.reshape(hc, qt, 1), output_dtype=ax.bf16, r=scores)
                            probs_bf16 = ax.dsl.exp(scores, output_dtype=ax.bf16)
                            probs_fp32 = ax.dsl.exp(scores, output_dtype=ax.fp32)
                            running_sum = ax.dsl.sum(probs_fp32, dim=-1, output_dtype=ax.fp32)
                            acc = ax.dsl.matmul(probs_bf16, v_sub, transposed=pretranspose_v, output_dtype=ax.fp32)
                        else:
                            new_max = ax.dsl.maximum(running_max, tile_max, output_dtype=ax.bf16)
                            old_scale = ax.dsl.exp(
                                ax.dsl.sub(running_max, new_max, output_dtype=ax.bf16), output_dtype=ax.fp32
                            )
                            ax.dsl.mul(acc, old_scale.reshape(hc, qt, 1), output_dtype=ax.fp32, r=acc)
                            ax.dsl.sub(scores, new_max.reshape(hc, qt, 1), output_dtype=ax.bf16, r=scores)
                            probs_bf16 = ax.dsl.exp(scores, output_dtype=ax.bf16)
                            probs_fp32 = ax.dsl.exp(scores, output_dtype=ax.fp32)
                            tile_sum = ax.dsl.sum(probs_fp32, dim=-1, output_dtype=ax.fp32)
                            ax.dsl.matmul(
                                probs_bf16,
                                v_sub,
                                transposed=pretranspose_v,
                                output_dtype=ax.fp32,
                                output_add_assign=True,
                                r=acc,
                            )
                            running_sum = ax.dsl.add(
                                ax.dsl.mul(running_sum, old_scale, output_dtype=ax.fp32), tile_sum, output_dtype=ax.fp32
                            )
                            running_max = new_max

                out_hd = ax.dsl.div(acc, running_sum.reshape(hc, qt, 1), output_dtype=ax.bf16)
                return _finalize_masked_out(out_hd, q_rows_idx, q0_static, qt)

            if 0 < q_full_tiles <= 4:
                for qt_i in range(q_full_tiles):
                    q0 = qt_i * eff_q_tile
                    q1 = q0 + eff_q_tile
                    q_raw = ax.dsl.load(q[q0:q1, h0:h1, :])
                    out_tile = _attend_q_resident(q_raw, None, q0, eff_q_tile)
                    ax.dsl.store(out_tile, r=output[q0:q1, h0:h1, :])
            elif q_full_tiles > 4:
                q_idx = _ltx_scalar_i32(0, f"da_q_idx_{hc_idx}")
                q_start = _ltx_scalar_i32(0, f"da_q_start_{hc_idx}")
                q_stop = _ltx_scalar_i32(q_full_tiles, f"da_q_stop_{hc_idx}")
                q_step = _ltx_scalar_i32(1, f"da_q_step_{hc_idx}")

                def q_body_res(qt_idx, output):
                    q_rows = _ltx_range_indices(qt_idx, start_offset=0, tile_size=eff_q_tile, prefix=f"da_qr_{hc_idx}")
                    q_raw = ax.dsl.index_select(q[:, h0:h1, :], q_rows, dim=0)
                    out_tile = _attend_q_resident(q_raw, q_rows, 0, eff_q_tile)
                    ax.dsl.select_scatter(out_tile, q_rows, dim=0, r=output[:, h0:h1, :])
                    return output

                priv_kv_tensors = (0 if use_shocm_k else 1) + (0 if use_shocm_v else 1)
                _res_unroll_ocm_ok = (priv_kv_tensors * hc * t_k_eff * head_dim * 2) + 2 * (
                    hc * eff_q_tile * eff_kv_tile * 2
                ) <= 4_500_000
                if not has_mask and _res_unroll_ocm_ok and q_full_tiles >= 12:
                    q_res_unroll = 6
                elif not has_mask and _res_unroll_ocm_ok and q_full_tiles >= 8:
                    q_res_unroll = 4
                else:
                    q_res_unroll = 2
                ax.dsl.range(q_idx, q_start, q_stop, q_step, q_body_res, output, unroll_factor=q_res_unroll)

            if q_tail > 0:
                q0 = q_full_tiles * eff_q_tile
                q1 = q0 + q_tail
                q_raw = ax.dsl.load(q[q0:q1, h0:h1, :])
                out_tile = _attend_q_resident(q_raw, None, q0, q_tail)
                ax.dsl.store(out_tile, r=output[q0:q1, h0:h1, :])
            continue

        def _attend_q_stream(q_raw, q_rows_idx, q0_static: int, qt: int, prefix: str):
            q_hd = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
            q_scaled = ax.dsl.mul(q_hd, inv_sqrt_d, output_dtype=ax.bf16)
            running_max = ax.dsl.full((hc, qt), dtype=ax.bf16, fill_value=ONLINE_MAX_FLOOR)
            running_sum = ax.dsl.zeros((hc, qt), dtype=ax.fp32)
            acc = ax.dsl.zeros((hc, qt, head_dim), dtype=ax.fp32)

            mask_q_slice = None
            if has_mask and not mask_key_only:
                if q_rows_idx is not None:
                    mask_q_slice = ax.dsl.index_select(attn_mask, q_rows_idx, dim=0)
                else:
                    mask_q_slice = ax.dsl.load(attn_mask[q0_static : q0_static + qt, :])

            if k_full_tiles > 0:
                k_idx = _ltx_scalar_i32(0, f"{prefix}_k_idx")
                k_start = _ltx_scalar_i32(0, f"{prefix}_k_start")
                k_stop = _ltx_scalar_i32(k_full_tiles, f"{prefix}_k_stop")
                k_step = _ltx_scalar_i32(1, f"{prefix}_k_step")

                def kv_body(kt_idx, running_max, running_sum, acc):
                    k_rows = _ltx_range_indices(kt_idx, start_offset=0, tile_size=kv_tile, prefix=f"{prefix}_kv")
                    if kv_head_major:
                        k_hd = ax.dsl.index_select(k[h0:h1, :, :], k_rows, dim=1)
                        v_hd = ax.dsl.index_select(v[h0:h1, :, :], k_rows, dim=1)
                    else:
                        k_hd = ax.dsl.transpose(ax.dsl.index_select(k[:, h0:h1, :], k_rows, dim=0), perm=(1, 0, 2))
                        v_hd = ax.dsl.transpose(ax.dsl.index_select(v[:, h0:h1, :], k_rows, dim=0), perm=(1, 0, 2))
                    m_tile = None
                    if has_mask:
                        if mask_key_only:
                            m_tile = ax.dsl.index_select(attn_mask, k_rows, dim=1).reshape(1, 1, kv_tile)
                        else:
                            m_tile = ax.dsl.index_select(mask_q_slice, k_rows, dim=1).reshape(1, qt, kv_tile)
                    return _online_softmax_update(q_scaled, k_hd, v_hd, m_tile, running_max, running_sum, acc)

                kv_unroll = 2 if (k_full_tiles >= 2 and not has_mask) else 1
                ax.dsl.range(
                    k_idx,
                    k_start,
                    k_stop,
                    k_step,
                    kv_body,
                    running_max,
                    running_sum,
                    acc,
                    unroll_factor=kv_unroll,
                )

            if k_tail > 0:
                k0 = k_full_tiles * kv_tile
                k1 = k0 + k_tail
                if kv_head_major:
                    k_hd = ax.dsl.load(k[h0:h1, k0:k1, :])
                    v_hd = ax.dsl.load(v[h0:h1, k0:k1, :])
                else:
                    k_hd = ax.dsl.transpose(ax.dsl.load(k[k0:k1, h0:h1, :]), perm=(1, 0, 2))
                    v_hd = ax.dsl.transpose(ax.dsl.load(v[k0:k1, h0:h1, :]), perm=(1, 0, 2))
                m_tile = None
                if has_mask:
                    if mask_key_only:
                        m_tile = ax.dsl.load(attn_mask[:, k0:k1]).reshape(1, 1, k_tail)
                    else:
                        m_tile = mask_q_slice[:, k0:k1].reshape(1, qt, k_tail)
                _online_softmax_update(q_scaled, k_hd, v_hd, m_tile, running_max, running_sum, acc)

            out_hd = ax.dsl.div(acc, running_sum.reshape(hc, qt, 1), output_dtype=ax.bf16)
            return _finalize_masked_out(out_hd, q_rows_idx, q0_static, qt)

        if q_full_tiles > 0:
            q_idx = _ltx_scalar_i32(0, f"da_qs_idx_{hc_idx}")
            q_start = _ltx_scalar_i32(0, f"da_qs_start_{hc_idx}")
            q_stop = _ltx_scalar_i32(q_full_tiles, f"da_qs_stop_{hc_idx}")
            q_step = _ltx_scalar_i32(1, f"da_qs_step_{hc_idx}")

            def q_body_str(qt_idx, output):
                q_rows = _ltx_range_indices(qt_idx, start_offset=0, tile_size=q_tile, prefix=f"da_qs_{hc_idx}")
                q_raw = ax.dsl.index_select(q[:, h0:h1, :], q_rows, dim=0)
                out_tile = _attend_q_stream(q_raw, q_rows, 0, q_tile, f"da_full_{hc_idx}")
                ax.dsl.select_scatter(out_tile, q_rows, dim=0, r=output[:, h0:h1, :])
                return output

            ax.dsl.range(q_idx, q_start, q_stop, q_step, q_body_str, output)

        if q_tail > 0:
            q0 = q_full_tiles * q_tile
            q1 = q0 + q_tail
            q_raw = ax.dsl.load(q[q0:q1, h0:h1, :])
            out_tile = _attend_q_stream(q_raw, None, q0, q_tail, f"da_tail_{hc_idx}")
            ax.dsl.store(out_tile, r=output[q0:q1, h0:h1, :])
    return output


def _ltx_attn_out_post_body(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits_weight,
    gate_logits_bias,
    gate_source_x,
    sq_workspace,
    x_out,
    x_normed_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    apply_head_gate,
    emit_post_sa_norm,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
):
    """4-core Attention output projection + optional per-head gate + residual + optional Post-SA RMSNorm."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, h_in, d_in = attn_out.shape
    inner_dim = heads * head_dim
    query_dim = residual_x.shape[1]
    assert h_in == heads and d_in == head_dim
    assert out_weight.shape[0] == query_dim and out_bias.shape == (query_dim,)
    assert x_out.shape == (tokens, query_dim)
    assert query_dim % core_num == 0

    dim_per_core = query_dim // core_num
    d0 = core_id * dim_per_core
    d1 = d0 + dim_per_core
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)
    out_w, out_s, out_s2 = slice_ltx_projection_weight_and_scales(
        out_weight, out_scale, staged_out_scale2, slice(d0, d1)
    )
    out_lora_s = None if out_lora_scale is None else ax.dsl.load(out_lora_scale)
    gl_lora_s = None if gate_logits_lora_scale is None else ax.dsl.load(gate_logits_lora_scale)
    out_lora_hoisted = hoist_ocm_lora_bf16(
        out_lora_a,
        out_lora_b,
        out_lora_s,
        oc_slice=slice(d0, d1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="out_lora",
    )
    gl_lora_hoisted = (
        hoist_ocm_lora_bf16(
            gate_logits_lora_a,
            gate_logits_lora_b,
            gl_lora_s,
            oc_slice=slice(0, heads),
            core_id=core_id,
            core_num=core_num,
            rows=row_tile,
            use_shocm=True,
            tag="gl_lora",
        )
        if apply_head_gate
        else None
    )
    out_b = ax.dsl.load(out_bias[d0:d1])

    gate_const = None if (not has_residual_gate or per_token_gate) else ax.dsl.load(gate[:, d0:d1])
    gl_w = gate_logits_weight if apply_head_gate else None
    gl_b = ax.dsl.load(gate_logits_bias) if apply_head_gate else None
    two_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=2.0)

    attn_2d = attn_out.reshape(tokens, inner_dim)
    use_shocm_a = bool(
        core_num > 1
        and not apply_head_gate
        and inner_dim % core_num == 0
        and row_tile * inner_dim * 2 <= LTX_PROJ_SHOCM_MAX_BYTES
    )
    a_per_core = inner_dim // core_num if use_shocm_a else inner_dim
    a0 = core_id * a_per_core
    a1 = a0 + a_per_core
    full_tiles, tail_rows = divmod(tokens, row_tile)

    def _phase1_tile(a_tile, src_tile, g_tile, res_tile, rows_count: int, *, in_range_loop: bool):
        if apply_head_gate:
            logits = _project(src_tile, gl_w, (rows_count, heads))
            if gate_logits_lora_a is not None:
                ocm_add_lora_bf16(
                    src_tile,
                    gate_logits_lora_a,
                    gate_logits_lora_b,
                    gl_lora_s,
                    slice(0, heads),
                    logits,
                    core_id=core_id,
                    core_num=core_num,
                    use_shocm=True,
                    in_range_loop=in_range_loop,
                    hoisted=gl_lora_hoisted,
                    tag="gl_lora_loop" if in_range_loop else "gl_lora_tail",
                )
            logits = ax.dsl.add(logits, gl_b, output_dtype=ax.bf16)
            sig = ax.dsl.sigmoid(logits, output_dtype=ax.fp32)
            head_g = ax.dsl.mul(sig, two_f32, output_dtype=ax.bf16).reshape(rows_count, heads, 1)
            a_tile = ax.dsl.mul(a_tile.reshape(rows_count, heads, head_dim), head_g, output_dtype=ax.bf16).reshape(
                rows_count, inner_dim
            )
        proj = _project(a_tile, out_w, (rows_count, dim_per_core), out_s, out_s2)
        if out_lora_a is not None:
            ocm_add_lora_bf16(
                a_tile,
                out_lora_a,
                out_lora_b,
                out_lora_s,
                slice(d0, d1),
                proj,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_range_loop,
                hoisted=out_lora_hoisted,
                tag="out_lora_loop" if in_range_loop else "out_lora_tail",
            )
        if use_shocm_a and in_range_loop:
            _publish_for_readers(a_tile, core_num)
        proj = ax.dsl.add(proj, out_b, output_dtype=ax.bf16)
        delta = (
            ax.dsl.mul(proj, g_tile, output_dtype=ax.fp32) if has_residual_gate else ax.dsl.cast(proj, dtype=ax.fp32)
        )
        updated = ax.dsl.add(ax.dsl.cast(res_tile, dtype=ax.fp32), delta, output_dtype=ax.bf16)
        if emit_post_sa_norm:
            sq = ax.dsl.mul(updated, updated, output_dtype=ax.fp32)
            part_sq = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
            return updated, part_sq
        return updated, None

    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(query_dim)) if emit_post_sa_norm else None
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps)) if emit_post_sa_norm else None

    def _norm_updated_tile(updated, part_sq, *, in_range_loop: bool, tag: str):
        total_sq = _shocm_reduce_sq(part_sq, core_id, core_num, in_range_loop=in_range_loop, tag=tag)
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        return ax.dsl.div(updated, denom, output_dtype=ax.bf16)

    def _load_a_tile_loop(rows):
        if use_shocm_a:
            a_sh = ax.dsl.create_tensor((row_tile, inner_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="ao_loop_a")
            ax.dsl.index_select(attn_2d[:, a0:a1], rows, dim=0, r=a_sh[:, a0:a1])
            _publish_for_readers(a_sh, core_num)
            return a_sh
        return ax.dsl.index_select(attn_2d, rows, dim=0)

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "aop1_idx")
        start1 = _ltx_scalar_i32(0, "aop1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "aop1_stop")
        step1 = _ltx_scalar_i32(1, "aop1_step")

        if emit_post_sa_norm:

            def p1_body_norm(tile_idx, x_out, x_normed_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="aop1n")
                a_tile = _load_a_tile_loop(rows)
                src_tile = ax.dsl.index_select(gate_source_x, rows, dim=0) if apply_head_gate else None
                g_tile = (
                    ax.dsl.index_select(gate[:, d0:d1], rows, dim=0)
                    if (has_residual_gate and per_token_gate)
                    else gate_const
                )
                res_tile = ax.dsl.index_select(residual_x[:, d0:d1], rows, dim=0)
                updated, part_sq = _phase1_tile(a_tile, src_tile, g_tile, res_tile, row_tile, in_range_loop=True)
                ax.dsl.select_scatter(updated, rows, dim=0, r=x_out[:, d0:d1])
                normed = _norm_updated_tile(updated, part_sq, in_range_loop=True, tag="ao_nsq_loop")
                ax.dsl.select_scatter(normed, rows, dim=0, r=x_normed_out[:, d0:d1])
                return x_out, x_normed_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_norm, x_out, x_normed_out)
        else:

            def p1_body_plain(tile_idx, x_out):
                rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="aop1p")
                a_tile = _load_a_tile_loop(rows)
                src_tile = ax.dsl.index_select(gate_source_x, rows, dim=0) if apply_head_gate else None
                g_tile = (
                    ax.dsl.index_select(gate[:, d0:d1], rows, dim=0)
                    if (has_residual_gate and per_token_gate)
                    else gate_const
                )
                res_tile = ax.dsl.index_select(residual_x[:, d0:d1], rows, dim=0)
                updated, _ = _phase1_tile(a_tile, src_tile, g_tile, res_tile, row_tile, in_range_loop=True)
                ax.dsl.select_scatter(updated, rows, dim=0, r=x_out[:, d0:d1])
                return x_out

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_plain, x_out)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        if use_shocm_a:
            a_tile = ax.dsl.create_tensor((tail_rows, inner_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="ao_tail_a")
            ax.dsl.load(attn_2d[r0:r1, a0:a1], r=a_tile[:, a0:a1])
            _publish_for_readers(a_tile, core_num)
        else:
            a_tile = ax.dsl.load(attn_2d[r0:r1, :])
        src_tile = ax.dsl.load(gate_source_x[r0:r1, :]) if apply_head_gate else None
        g_tile = ax.dsl.load(gate[r0:r1, d0:d1]) if (has_residual_gate and per_token_gate) else gate_const
        res_tile = ax.dsl.load(residual_x[r0:r1, d0:d1])
        updated, part_sq = _phase1_tile(a_tile, src_tile, g_tile, res_tile, tail_rows, in_range_loop=False)
        ax.dsl.store(updated, r=x_out[r0:r1, d0:d1])
        if emit_post_sa_norm:
            normed = _norm_updated_tile(updated, part_sq, in_range_loop=False, tag="ao_nsq_tail")
            ax.dsl.store(normed, r=x_normed_out[r0:r1, d0:d1])
    return x_out, x_normed_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_ATTNOUT_DUMP_PATH", "/tmp/minimax_h3_ltx_attnout"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_attn_out_kernel(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits_weight,
    gate_logits_bias,
    gate_source_x,
    x_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    apply_head_gate,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
):
    """4-core Attention output projection + optional per-head gate + gated residual."""
    _ltx_attn_out_post_body(
        attn_out,
        residual_x,
        out_weight,
        out_bias,
        gate,
        gate_logits_weight,
        gate_logits_bias,
        gate_source_x,
        None,
        x_out,
        None,
        heads,
        head_dim,
        row_tile,
        has_residual_gate,
        per_token_gate,
        apply_head_gate,
        False,
        eps,
        out_scale=out_scale,
        out_scale2=out_scale2,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
        gate_logits_lora_a=gate_logits_lora_a,
        gate_logits_lora_b=gate_logits_lora_b,
        gate_logits_lora_scale=gate_logits_lora_scale,
    )
    return x_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_ATTNOUT_POST_DUMP_PATH", "/tmp/minimax_h3_ltx_attnout_post"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_attn_out_post_kernel(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits_weight,
    gate_logits_bias,
    gate_source_x,
    sq_workspace,
    x_out,
    x_normed_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    apply_head_gate,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
):
    """4-core Attention output projection + gated residual + fused Post-SA RMSNorm."""
    _ltx_attn_out_post_body(
        attn_out,
        residual_x,
        out_weight,
        out_bias,
        gate,
        gate_logits_weight,
        gate_logits_bias,
        gate_source_x,
        sq_workspace,
        x_out,
        x_normed_out,
        heads,
        head_dim,
        row_tile,
        has_residual_gate,
        per_token_gate,
        apply_head_gate,
        True,
        eps,
        out_scale=out_scale,
        out_scale2=out_scale2,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
        gate_logits_lora_a=gate_logits_lora_a,
        gate_logits_lora_b=gate_logits_lora_b,
        gate_logits_lora_scale=gate_logits_lora_scale,
    )
    return x_out, x_normed_out


def run_ltx_q_proj(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    q_scale: Optional[torch.Tensor] = None,
    q_scale2: Optional[torch.Tensor] = None,
    q_lora: Optional[Bf16LoRAWeight] = None,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    affine_only_mod: bool = False,
    cos_pe: Optional[torch.Tensor] = None,
    sin_pe: Optional[torch.Tensor] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    mod_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch LTX Q projection + Full-Width Q RMSNorm + optional Split RoPE."""
    if core_num <= 0 or eps <= 0 or row_tile <= 0:
        raise ValueError("core_num, eps, and row_tile must be positive")
    x_c = x.contiguous()
    tokens, query_dim = x_c.shape
    inner_dim = heads * head_dim
    if heads % core_num:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _require_bf16("x", x_c, (tokens, query_dim))
    qw_c, qs_c, qs2_c = validate_ltx_projection_weight(
        "q_weight",
        q_weight,
        q_scale,
        q_scale2,
        (inner_dim, query_dim),
        core_num=core_num,
        oc_shard_size=(heads // core_num) * head_dim,
    )
    qb_c, qnw_c = q_bias.contiguous(), q_norm_weight.contiguous()
    _require_bf16("q_bias", qb_c, (inner_dim,))
    _require_bf16("q_norm_weight", qnw_c, (inner_dim,))
    q_la, q_lb, q_ls = validate_bf16_lora_weight("q_lora", q_lora, (inner_dim, query_dim), device=x_c.device)

    if (scale is None) != (shift is None):
        raise ValueError("scale and shift must both be provided or both be None")
    if scale is not None:
        mod_mode = MOD_AFFINE_ONLY if affine_only_mod else MOD_ADAZERO
        s_c = scale.reshape(-1, query_dim).contiguous()
        sh_c = shift.reshape(-1, query_dim).contiguous()
        per_token_mod = s_c.shape[0] == tokens and tokens > 1
    else:
        mod_mode = MOD_NONE
        s_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        sh_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        per_token_mod = False

    apply_rope = cos_pe is not None and sin_pe is not None
    if apply_rope:
        cos_c = cos_pe.contiguous()
        sin_c = sin_pe.contiguous()
    else:
        cos_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=x_c.device)
        sin_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=x_c.device)

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=x_c.device)
        if sq_workspace is None
        else sq_workspace
    )
    out = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=x_c.device) if q_out is None else q_out
    _require_bf16("q_out", out, (tokens, heads, head_dim))
    if mod_out is not None:
        if query_dim % core_num:
            raise ValueError(f"query_dim ({query_dim}) must be divisible by core_num ({core_num}) for mod_out")
        _require_bf16("mod_out", mod_out, (tokens, query_dim))
        if not mod_out.is_contiguous():
            raise ValueError("mod_out must be contiguous")
    _check_same_device(
        x_c,
        q_weight=qw_c,
        q_scale=qs_c,
        q_scale2=qs2_c,
        q_bias=qb_c,
        q_norm_weight=qnw_c,
        q_lora_a=q_la,
        q_lora_b=q_lb,
        q_lora_scale=q_ls,
        sq_workspace=sq_ws,
        q_out=out,
        mod_out=mod_out,
    )
    ensure_brun_session()
    max_shocm_rows = max(1, LTX_PROJ_SHOCM_MAX_BYTES // max(query_dim * 2, 1))
    cap_rows = max_shocm_rows if (core_num > 1 and query_dim % core_num == 0) else min(256, max_shocm_rows)
    eff_row_tile = min(int(row_tile), int(cap_rows), int(tokens))
    if mod_out is not None:
        ltx_q_proj_norm_rope_mod_kernel[core_num](
            x_c,
            s_c,
            sh_c,
            qw_c,
            qb_c,
            qnw_c,
            cos_c,
            sin_c,
            sq_ws,
            out,
            mod_out,
            int(heads),
            int(head_dim),
            eff_row_tile,
            int(mod_mode),
            bool(per_token_mod),
            bool(apply_rope),
            float(eps),
            qs_c,
            qs2_c,
            q_la,
            q_lb,
            q_ls,
        )
    else:
        ltx_q_proj_norm_rope_kernel[core_num](
            x_c,
            s_c,
            sh_c,
            qw_c,
            qb_c,
            qnw_c,
            cos_c,
            sin_c,
            sq_ws,
            out,
            int(heads),
            int(head_dim),
            eff_row_tile,
            int(mod_mode),
            bool(per_token_mod),
            bool(apply_rope),
            float(eps),
            qs_c,
            qs2_c,
            q_la,
            q_lb,
            q_ls,
        )
    return out


def run_ltx_kv_proj(
    context: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    k_norm_weight: torch.Tensor,
    v_weight: torch.Tensor,
    v_bias: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    k_scale: Optional[torch.Tensor] = None,
    k_scale2: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    v_scale2: Optional[torch.Tensor] = None,
    k_lora: Optional[Bf16LoRAWeight] = None,
    v_lora: Optional[Bf16LoRAWeight] = None,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    affine_only_mod: bool = False,
    cos_pe: Optional[torch.Tensor] = None,
    sin_pe: Optional[torch.Tensor] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
    kv_head_major: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch LTX K/V projection + Full-Width K RMSNorm + optional Split RoPE."""
    if core_num <= 0 or eps <= 0 or row_tile <= 0:
        raise ValueError("core_num, eps, and row_tile must be positive")
    ctx_c = context.contiguous()
    tokens, ctx_dim = ctx_c.shape
    inner_dim = heads * head_dim
    if heads % core_num:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _require_bf16("context", ctx_c, (tokens, ctx_dim))
    oc_shard = (heads // core_num) * head_dim
    kw_c, ks_c, ks2_c = validate_ltx_projection_weight(
        "k_weight",
        k_weight,
        k_scale,
        k_scale2,
        (inner_dim, ctx_dim),
        core_num=core_num,
        oc_shard_size=oc_shard,
    )
    vw_c, vs_c, vs2_c = validate_ltx_projection_weight(
        "v_weight",
        v_weight,
        v_scale,
        v_scale2,
        (inner_dim, ctx_dim),
        core_num=core_num,
        oc_shard_size=oc_shard,
    )
    kb_c, knw_c, vb_c = k_bias.contiguous(), k_norm_weight.contiguous(), v_bias.contiguous()
    _require_bf16("k_bias", kb_c, (inner_dim,))
    _require_bf16("k_norm_weight", knw_c, (inner_dim,))
    _require_bf16("v_bias", vb_c, (inner_dim,))
    k_la, k_lb, k_ls = validate_bf16_lora_weight("k_lora", k_lora, (inner_dim, ctx_dim), device=ctx_c.device)
    v_la, v_lb, v_ls = validate_bf16_lora_weight("v_lora", v_lora, (inner_dim, ctx_dim), device=ctx_c.device)

    if (scale is None) != (shift is None):
        raise ValueError("scale and shift must both be provided or both be None")
    if scale is not None:
        mod_mode = MOD_AFFINE_ONLY if affine_only_mod else MOD_ADAZERO
        s_c = scale.reshape(-1, ctx_dim).contiguous()
        sh_c = shift.reshape(-1, ctx_dim).contiguous()
        per_token_mod = s_c.shape[0] == tokens and tokens > 1
    else:
        mod_mode = MOD_NONE
        s_c = torch.empty((1, 1), dtype=torch.bfloat16, device=ctx_c.device)
        sh_c = torch.empty((1, 1), dtype=torch.bfloat16, device=ctx_c.device)
        per_token_mod = False

    apply_rope = cos_pe is not None and sin_pe is not None
    if apply_rope:
        cos_c = cos_pe.contiguous()
        sin_c = sin_pe.contiguous()
    else:
        cos_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=ctx_c.device)
        sin_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=ctx_c.device)

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=ctx_c.device)
        if sq_workspace is None
        else sq_workspace
    )
    expected_kv_shape = (heads, tokens, head_dim) if kv_head_major else (tokens, heads, head_dim)
    ko = torch.empty(expected_kv_shape, dtype=torch.bfloat16, device=ctx_c.device) if k_out is None else k_out
    vo = torch.empty(expected_kv_shape, dtype=torch.bfloat16, device=ctx_c.device) if v_out is None else v_out
    _require_bf16("k_out", ko, expected_kv_shape)
    _require_bf16("v_out", vo, expected_kv_shape)
    _check_same_device(
        ctx_c,
        k_weight=kw_c,
        k_scale=ks_c,
        k_scale2=ks2_c,
        v_weight=vw_c,
        v_scale=vs_c,
        v_scale2=vs2_c,
        k_lora_a=k_la,
        k_lora_b=k_lb,
        k_lora_scale=k_ls,
        v_lora_a=v_la,
        v_lora_b=v_lb,
        v_lora_scale=v_ls,
        sq_workspace=sq_ws,
        k_out=ko,
        v_out=vo,
    )
    ensure_brun_session()
    max_shocm_rows = max(1, LTX_PROJ_SHOCM_MAX_BYTES // max(ctx_dim * 2, 1))
    cap_rows = max_shocm_rows if (core_num > 1 and ctx_dim % core_num == 0) else min(256, max_shocm_rows)
    eff_row_tile = min(int(row_tile), int(cap_rows), int(tokens))
    ltx_kv_proj_norm_rope_kernel[core_num](
        ctx_c,
        s_c,
        sh_c,
        kw_c,
        kb_c,
        knw_c,
        vw_c,
        vb_c,
        cos_c,
        sin_c,
        sq_ws,
        ko,
        vo,
        int(heads),
        int(head_dim),
        eff_row_tile,
        int(mod_mode),
        bool(per_token_mod),
        bool(apply_rope),
        float(eps),
        ks_c,
        ks2_c,
        vs_c,
        vs2_c,
        k_la,
        k_lb,
        k_ls,
        v_la,
        v_lb,
        v_ls,
        bool(kv_head_major),
    )
    return ko, vo


def run_ltx_qkv_sol_repack(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    k_norm_weight: torch.Tensor,
    v_weight: torch.Tensor,
    v_bias: torch.Tensor,
    *,
    sol_ctx: LtxSolAttnStreamContext,
    heads: int,
    head_dim: int,
    q_scale: Optional[torch.Tensor] = None,
    q_scale2: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    k_scale2: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    v_scale2: Optional[torch.Tensor] = None,
    q_lora: Optional[Bf16LoRAWeight] = None,
    k_lora: Optional[Bf16LoRAWeight] = None,
    v_lora: Optional[Bf16LoRAWeight] = None,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    clean_scale: Optional[torch.Tensor] = None,
    clean_shift: Optional[torch.Tensor] = None,
    clean_prefix_len: int = 0,
    affine_only_mod: bool = False,
    cos_pe: Optional[torch.Tensor] = None,
    sin_pe: Optional[torch.Tensor] = None,
    attn_scale: Optional[float] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    mod_out: Optional[torch.Tensor] = None,
) -> LtxSolAttnStreamContext:
    """Launch fused QKV projection + QK RMSNorm + Split RoPE + Sol-Attn Core/Head-Major repack."""
    if core_num <= 0 or eps <= 0 or row_tile <= 0:
        raise ValueError("core_num, eps, and row_tile must be positive")
    if clean_prefix_len < 0:
        raise ValueError(f"clean_prefix_len must be non-negative, got {clean_prefix_len}")
    x_c = x.contiguous()
    tokens, hidden_dim = x_c.shape
    inner_dim = heads * head_dim
    if heads % core_num:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _require_bf16("x", x_c, (tokens, hidden_dim))
    _validate_sol_stream_context(
        sol_ctx,
        tokens=tokens,
        heads=heads,
        head_dim=head_dim,
        block_size=sol_ctx.block_size,
        core_num=core_num,
        device=x_c.device,
    )
    eff_scale = float(head_dim**-0.5) if attn_scale is None else float(attn_scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"attn_scale must be finite, got {attn_scale}")

    oc_shard = (heads // core_num) * head_dim
    qw_c, qs_c, qs2_c = validate_ltx_projection_weight(
        "q_weight", q_weight, q_scale, q_scale2, (inner_dim, hidden_dim), core_num=core_num, oc_shard_size=oc_shard
    )
    kw_c, ks_c, ks2_c = validate_ltx_projection_weight(
        "k_weight", k_weight, k_scale, k_scale2, (inner_dim, hidden_dim), core_num=core_num, oc_shard_size=oc_shard
    )
    vw_c, vs_c, vs2_c = validate_ltx_projection_weight(
        "v_weight", v_weight, v_scale, v_scale2, (inner_dim, hidden_dim), core_num=core_num, oc_shard_size=oc_shard
    )
    qb_c, qnw_c = q_bias.contiguous(), q_norm_weight.contiguous()
    kb_c, knw_c = k_bias.contiguous(), k_norm_weight.contiguous()
    vb_c = v_bias.contiguous()
    _require_bf16("q_bias", qb_c, (inner_dim,))
    _require_bf16("q_norm_weight", qnw_c, (inner_dim,))
    _require_bf16("k_bias", kb_c, (inner_dim,))
    _require_bf16("k_norm_weight", knw_c, (inner_dim,))
    _require_bf16("v_bias", vb_c, (inner_dim,))
    q_la, q_lb, q_ls = validate_bf16_lora_weight("q_lora", q_lora, (inner_dim, hidden_dim), device=x_c.device)
    k_la, k_lb, k_ls = validate_bf16_lora_weight("k_lora", k_lora, (inner_dim, hidden_dim), device=x_c.device)
    v_la, v_lb, v_ls = validate_bf16_lora_weight("v_lora", v_lora, (inner_dim, hidden_dim), device=x_c.device)

    if (scale is None) != (shift is None):
        raise ValueError("scale and shift must both be provided or both be None")
    if scale is not None:
        mod_mode = MOD_AFFINE_ONLY if affine_only_mod else MOD_ADAZERO
        s_c = scale.reshape(-1, hidden_dim).contiguous()
        sh_c = shift.reshape(-1, hidden_dim).contiguous()
        per_token_mod = s_c.shape[0] == tokens and tokens > 1
    else:
        mod_mode = MOD_NONE
        s_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        sh_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        per_token_mod = False

    eff_clean_prefix_len = min(int(clean_prefix_len), int(tokens))
    if eff_clean_prefix_len > 0:
        if mod_mode == MOD_NONE or per_token_mod:
            raise ValueError("clean_prefix_len > 0 requires non-per-token scale and shift")
        if clean_scale is None or clean_shift is None:
            raise ValueError("clean_scale and clean_shift must both be provided when clean_prefix_len > 0")
        cs_c = clean_scale.reshape(-1, hidden_dim).contiguous()
        csh_c = clean_shift.reshape(-1, hidden_dim).contiguous()
        _require_bf16("clean_scale", cs_c, (1, hidden_dim))
        _require_bf16("clean_shift", csh_c, (1, hidden_dim))
    else:
        cs_c = None
        csh_c = None

    apply_rope = cos_pe is not None and sin_pe is not None
    if apply_rope:
        cos_c = cos_pe.contiguous()
        sin_c = sin_pe.contiguous()
    else:
        cos_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=x_c.device)
        sin_c = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=x_c.device)

    if mod_out is not None:
        if hidden_dim % core_num:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by core_num ({core_num}) for mod_out")
        _require_bf16("mod_out", mod_out, (tokens, hidden_dim))
        if not mod_out.is_contiguous():
            raise ValueError("mod_out must be contiguous")

    _check_same_device(
        x_c,
        q_weight=qw_c,
        q_scale=qs_c,
        q_scale2=qs2_c,
        q_bias=qb_c,
        q_norm_weight=qnw_c,
        k_weight=kw_c,
        k_scale=ks_c,
        k_scale2=ks2_c,
        k_bias=kb_c,
        k_norm_weight=knw_c,
        v_weight=vw_c,
        v_scale=vs_c,
        v_scale2=vs2_c,
        v_bias=vb_c,
        scale=scale,
        shift=shift,
        clean_scale=cs_c,
        clean_shift=csh_c,
        cos_pe=cos_pe,
        sin_pe=sin_pe,
        q_lora_a=q_la,
        q_lora_b=q_lb,
        q_lora_scale=q_ls,
        k_lora_a=k_la,
        k_lora_b=k_lb,
        k_lora_scale=k_ls,
        v_lora_a=v_la,
        v_lora_b=v_lb,
        v_lora_scale=v_ls,
        q_blks=sol_ctx.q_blks,
        mod_out=mod_out,
    )

    block_size = sol_ctx.block_size
    full_blocks = tokens // block_size
    max_shocm_rows = max(block_size, LTX_PROJ_SHOCM_MAX_BYTES // max(hidden_dim * 2, 1))
    cap_rows = max_shocm_rows if (core_num > 1 and hidden_dim % core_num == 0) else min(256, max_shocm_rows)
    max_blocks = max(1, min(int(row_tile), int(cap_rows)) // block_size)
    sub_blocks = min(full_blocks, max_blocks) if full_blocks > 0 else 0

    ensure_brun_session()
    if mod_out is not None:
        ltx_qkv_sol_repack_mod_kernel[core_num](
            x_c,
            s_c,
            sh_c,
            qw_c,
            qb_c,
            qnw_c,
            kw_c,
            kb_c,
            knw_c,
            vw_c,
            vb_c,
            cos_c,
            sin_c,
            sol_ctx.block_lengths,
            sol_ctx.q_blks,
            sol_ctx.k_blks,
            sol_ctx.v_blks,
            sol_ctx.qbar,
            sol_ctx.kc,
            sol_ctx.vc,
            mod_out,
            int(heads),
            int(head_dim),
            int(block_size),
            int(sub_blocks),
            int(mod_mode),
            bool(per_token_mod),
            bool(apply_rope),
            float(eps),
            eff_scale,
            qs_c,
            qs2_c,
            ks_c,
            ks2_c,
            vs_c,
            vs2_c,
            q_la,
            q_lb,
            q_ls,
            k_la,
            k_lb,
            k_ls,
            v_la,
            v_lb,
            v_ls,
            eff_clean_prefix_len,
            cs_c,
            csh_c,
        )
    else:
        ltx_qkv_sol_repack_kernel[core_num](
            x_c,
            s_c,
            sh_c,
            qw_c,
            qb_c,
            qnw_c,
            kw_c,
            kb_c,
            knw_c,
            vw_c,
            vb_c,
            cos_c,
            sin_c,
            sol_ctx.block_lengths,
            sol_ctx.q_blks,
            sol_ctx.k_blks,
            sol_ctx.v_blks,
            sol_ctx.qbar,
            sol_ctx.kc,
            sol_ctx.vc,
            int(heads),
            int(head_dim),
            int(block_size),
            int(sub_blocks),
            int(mod_mode),
            bool(per_token_mod),
            bool(apply_rope),
            float(eps),
            eff_scale,
            qs_c,
            qs2_c,
            ks_c,
            ks2_c,
            vs_c,
            vs2_c,
            q_la,
            q_lb,
            q_ls,
            k_la,
            k_lb,
            k_ls,
            v_la,
            v_lb,
            v_ls,
            eff_clean_prefix_len,
            cs_c,
            csh_c,
        )
    return sol_ctx


def run_ltx_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: Optional[torch.Tensor] = None,
    core_num: int = 4,
    q_tile: Optional[int] = None,
    kv_tile: Optional[int] = None,
    kv_head_major: bool = False,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch general 4-core LTX dense/cross attention ``[T_q, H, D]``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    t_q, heads, head_dim = q_c.shape
    if kv_head_major:
        t_k = k_c.shape[1]
        expected_kv = (heads, t_k, head_dim)
    else:
        t_k = k_c.shape[0]
        expected_kv = (t_k, heads, head_dim)
    _require_bf16("q", q_c, (t_q, heads, head_dim))
    _require_bf16("k", k_c, expected_kv)
    _require_bf16("v", v_c, expected_kv)

    if attn_mask is not None:
        has_mask = True
        # Preprocess mask on CPU so boolean conversion, -inf masking, and explicit
        # per-row validity tracking work cleanly on axera devices without misclassifying
        # finite extreme negative additive biases (P0-CORR-01).
        raw_m = attn_mask.detach().cpu()
        while raw_m.ndim > 2:
            if raw_m.shape[0] != 1:
                raise ValueError(f"attn_mask leading broadcast dims must be 1, got {tuple(attn_mask.shape)}")
            raw_m = raw_m.squeeze(0)
        if raw_m.ndim == 1:
            raw_m = raw_m.unsqueeze(0)
        if raw_m.shape == (1, t_k):
            mask_key_only = True
        elif raw_m.shape == (t_q, t_k):
            mask_key_only = False
        else:
            raise ValueError(f"attn_mask must be [1, {t_k}] or [{t_q}, {t_k}], got {tuple(raw_m.shape)}")

        if raw_m.dtype == torch.bool:
            # Match PyTorch SDPA boolean mask semantics: True = attend (0.0), False = mask out (-1e20).
            valid_key = raw_m
            m_f = torch.where(
                valid_key, torch.zeros((), dtype=torch.float32), torch.full((), -1e20, dtype=torch.float32)
            )
        else:
            m_raw = raw_m.float()
            if torch.isnan(m_raw).any() or torch.isposinf(m_raw).any():
                raise ValueError("attn_mask must not contain NaN or +inf")
            valid_key = ~torch.isneginf(m_raw)
            # Shift each valid row by its max finite bias (softmax-invariant) so large
            # uniform negative offsets preserve BF16 precision and stay strictly separated
            # from masked -inf keys (-1e20).
            has_any_valid = valid_key.any(dim=-1, keepdim=True)
            row_max_bias = torch.where(valid_key, m_raw, torch.full_like(m_raw, -torch.inf)).amax(dim=-1, keepdim=True)
            row_max_bias = torch.where(has_any_valid, row_max_bias, torch.zeros_like(row_max_bias))
            m_shifted = torch.clamp(m_raw - row_max_bias, min=-1e18)
            m_f = torch.where(valid_key, m_shifted, torch.full_like(m_shifted, -1e20))

        vr_f = valid_key.any(dim=-1, keepdim=True).to(dtype=torch.bfloat16)
        m_c = m_f.to(dtype=torch.bfloat16, device=q_c.device).contiguous()
        vr_c = vr_f.to(device=q_c.device).contiguous()
    else:
        has_mask = False
        mask_key_only = True
        m_c = torch.empty((1, 1), dtype=torch.bfloat16, device=q_c.device)
        vr_c = torch.empty((1, 1), dtype=torch.bfloat16, device=q_c.device)

    out = torch.empty_like(q_c) if output is None else output
    _require_bf16("output", out, (t_q, heads, head_dim))
    _check_same_device(q_c, k=k_c, v=v_c, output=out)

    local_heads = heads // core_num
    h_tile = 4 if (local_heads >= 4 and local_heads % 4 == 0) else local_heads
    if q_tile is None and kv_tile is None:
        # Auto-select single-pass OCM-resident CA tiling (q=128, kv=t_k) when K/V and scores fit in OCM.
        ca_hgt_ok = (
            not has_mask
            and h_tile >= 4
            and h_tile % 2 == 0
            and (h_tile * t_k * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES
            and (h_tile * 128 * t_k * 2) <= 1024 * 1024
            and t_q >= 256
            and t_k >= 256
        )
        if ca_hgt_ok:
            eff_q_tile = 128
            eff_kv_tile = int(t_k)
        else:
            eff_q_tile = min(LTX_ATTN_Q_TILE, int(t_q))
            if has_mask and not mask_key_only:
                max_q_for_mask = max(1, (3 * 1024 * 1024) // max(t_k * 2, 1))
                if max_q_for_mask >= 32:
                    max_q_for_mask = (max_q_for_mask // 32) * 32
                eff_q_tile = min(eff_q_tile, max_q_for_mask)
            max_kv_for_scores = max(1, (1024 * 1024) // max(h_tile * eff_q_tile * 2, 1))
            res_kv_tile = min(LTX_ATTN_KV_TILE, int(t_k), max_kv_for_scores)
            ocm_resident_kv = (h_tile * t_k * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES and (
                t_k + res_kv_tile - 1
            ) // res_kv_tile <= 8
            eff_kv_tile = (
                res_kv_tile
                if ocm_resident_kv
                else min(LTX_ATTN_KV_TILE, LTX_ATTN_STREAM_KV_TILE, int(t_k), max_kv_for_scores)
            )
    else:
        req_q = LTX_ATTN_Q_TILE if q_tile is None else int(q_tile)
        req_kv = LTX_ATTN_KV_TILE if kv_tile is None else int(kv_tile)
        eff_q_tile = min(req_q, int(t_q))
        if has_mask and not mask_key_only:
            # Bound 2D attn_mask slice [eff_q_tile, t_k] BF16 <= 3 MiB inside AX8860 OCM.
            max_q_for_mask = max(1, (3 * 1024 * 1024) // max(t_k * 2, 1))
            if max_q_for_mask >= 32:
                max_q_for_mask = (max_q_for_mask // 32) * 32
            eff_q_tile = min(eff_q_tile, max_q_for_mask)
        # Keep BF16 scores [h_tile, eff_q_tile, eff_kv_tile] <= 1 MiB.
        max_kv_for_scores = max(1, (1024 * 1024) // max(h_tile * eff_q_tile * 2, 1))
        res_kv_tile = min(req_kv, int(t_k), max_kv_for_scores)
        ocm_resident_kv = (h_tile * t_k * head_dim * 2 * 2) <= LTX_ATTN_OCM_KV_BYTES and (
            t_k + res_kv_tile - 1
        ) // res_kv_tile <= 8
        eff_kv_tile = (
            res_kv_tile if ocm_resident_kv else min(req_kv, LTX_ATTN_STREAM_KV_TILE, int(t_k), max_kv_for_scores)
        )

    ensure_brun_session()
    ltx_dense_attention_kernel[core_num](
        q_c,
        k_c,
        v_c,
        m_c,
        vr_c,
        out,
        int(eff_q_tile),
        int(eff_kv_tile),
        bool(has_mask),
        bool(mask_key_only),
        bool(kv_head_major),
    )
    return out


def run_ltx_attn_out_post(
    attn_out: torch.Tensor,
    residual_x: torch.Tensor,
    out_weight: torch.Tensor,
    out_bias: torch.Tensor,
    *,
    out_scale: Optional[torch.Tensor] = None,
    out_scale2: Optional[torch.Tensor] = None,
    out_lora: Optional[Bf16LoRAWeight] = None,
    gate: Optional[torch.Tensor] = None,
    gate_logits_weight: Optional[torch.Tensor] = None,
    gate_logits_bias: Optional[torch.Tensor] = None,
    gate_logits_lora: Optional[Bf16LoRAWeight] = None,
    gate_source_x: Optional[torch.Tensor] = None,
    emit_post_sa_norm: bool = False,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    x_out: Optional[torch.Tensor] = None,
    x_normed_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Launch LTX attention output projection + residual + optional Post-SA RMSNorm."""
    if core_num <= 0 or eps <= 0 or row_tile <= 0:
        raise ValueError("core_num, eps, and row_tile must be positive")
    a_c = attn_out.contiguous()
    res_c = residual_x.contiguous()
    ob_c = out_bias.contiguous()
    tokens, heads, head_dim = a_c.shape
    query_dim = res_c.shape[1]
    if query_dim % core_num:
        raise ValueError(f"query_dim ({query_dim}) must be divisible by core_num ({core_num})")
    _require_bf16("attn_out", a_c, (tokens, heads, head_dim))
    _require_bf16("residual_x", res_c, (tokens, query_dim))
    ow_c, os_c, os2_c = validate_ltx_projection_weight(
        "out_weight",
        out_weight,
        out_scale,
        out_scale2,
        (query_dim, heads * head_dim),
        core_num=core_num,
        oc_shard_size=query_dim // core_num,
    )
    _require_bf16("out_bias", ob_c, (query_dim,))
    out_la, out_lb, out_ls = validate_bf16_lora_weight(
        "out_lora", out_lora, (query_dim, heads * head_dim), device=a_c.device
    )

    has_residual_gate = gate is not None
    if has_residual_gate:
        g_c = gate.reshape(-1, query_dim).contiguous()
        per_token_gate = g_c.shape[0] == tokens and tokens > 1
    else:
        g_c = torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device)
        per_token_gate = False

    apply_head_gate = gate_logits_weight is not None
    if apply_head_gate:
        glw_c = gate_logits_weight.contiguous()
        glb_c = gate_logits_bias.contiguous()
        gsrc_c = gate_source_x.contiguous()
        gl_la, gl_lb, gl_ls = validate_bf16_lora_weight(
            "gate_logits_lora", gate_logits_lora, (heads, int(gsrc_c.shape[1])), device=a_c.device
        )
    else:
        if gate_logits_lora is not None:
            raise ValueError("gate_logits_lora requires gate_logits_weight to be provided")
        glw_c = torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device)
        glb_c = torch.empty((1,), dtype=torch.bfloat16, device=a_c.device)
        gsrc_c = torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device)
        gl_la, gl_lb, gl_ls = None, None, None

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=a_c.device)
        if (emit_post_sa_norm and sq_workspace is None)
        else (sq_workspace if emit_post_sa_norm else torch.empty((1, 1, 1), dtype=torch.float32, device=a_c.device))
    )
    xo = torch.empty_like(res_c) if x_out is None else x_out
    xno = (
        torch.empty_like(res_c)
        if (emit_post_sa_norm and x_normed_out is None)
        else (x_normed_out if emit_post_sa_norm else torch.empty((1, 1), dtype=torch.bfloat16, device=a_c.device))
    )
    _require_bf16("x_out", xo, (tokens, query_dim))
    if emit_post_sa_norm:
        _require_bf16("x_normed_out", xno, (tokens, query_dim))
    _check_same_device(
        a_c,
        residual_x=res_c,
        out_weight=ow_c,
        out_scale=os_c,
        out_scale2=os2_c,
        out_bias=ob_c,
        out_lora_a=out_la,
        out_lora_b=out_lb,
        out_lora_scale=out_ls,
        gate_logits_lora_a=gl_la,
        gate_logits_lora_b=gl_lb,
        gate_logits_lora_scale=gl_ls,
        x_out=xo,
    )
    ensure_brun_session()
    max_shocm_rows = max(1, LTX_PROJ_SHOCM_MAX_BYTES // max(heads * head_dim * 2, 1))
    shocm_a_ok = core_num > 1 and (heads * head_dim) % core_num == 0 and not apply_head_gate
    cap_rows = max_shocm_rows if shocm_a_ok else min(256, max_shocm_rows)
    eff_row_tile = min(int(row_tile), int(cap_rows), int(tokens))
    if emit_post_sa_norm:
        ltx_attn_out_post_kernel[core_num](
            a_c,
            res_c,
            ow_c,
            ob_c,
            g_c,
            glw_c,
            glb_c,
            gsrc_c,
            sq_ws,
            xo,
            xno,
            int(heads),
            int(head_dim),
            eff_row_tile,
            bool(has_residual_gate),
            bool(per_token_gate),
            bool(apply_head_gate),
            float(eps),
            os_c,
            os2_c,
            out_la,
            out_lb,
            out_ls,
            gl_la,
            gl_lb,
            gl_ls,
        )
        return xo, xno
    ltx_attn_out_kernel[core_num](
        a_c,
        res_c,
        ow_c,
        ob_c,
        g_c,
        glw_c,
        glb_c,
        gsrc_c,
        xo,
        int(heads),
        int(head_dim),
        eff_row_tile,
        bool(has_residual_gate),
        bool(per_token_gate),
        bool(apply_head_gate),
        float(eps),
        os_c,
        os2_c,
        out_la,
        out_lb,
        out_ls,
        gl_la,
        gl_lb,
        gl_ls,
    )
    return xo, None
