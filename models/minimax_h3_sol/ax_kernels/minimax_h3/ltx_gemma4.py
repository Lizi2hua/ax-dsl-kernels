# SPDX-License-Identifier: Apache-2.0
"""4-core AX8860 DSL kernels for online LTX-2.5 Gemma-4 12B text encoder & streaming aggregation.

Implements the exact Gemma-4 12B text backbone + ``_pack_text_embeds_v2`` +
``video_aggregate_embed`` streaming accumulation for fixed ``T = 1024`` (or any
``T`` divisible by 256):
  1. ``gemma4_qkv_proj_norm_rope_kernel``:
     - Distributed 4-core SHOCM ``input_layernorm`` (standard multiplicative RMSNorm,
       NO ``+1.0``),
     - Block-128 FP8 Q / K / (optional V) projections,
     - Per-head ``q_norm`` / ``k_norm`` (with weight) and parameterless ``v_norm``,
     - Split-half RoPE (full 256-dim on sliding layers, proportional 0.25 512-dim
       on full layers with ``k_eq_v = True``),
     - Head-major outputs ``q_out [16, T, HD]``, ``k_out [KV_H, T, HD]``, ``v_out [KV_H, T, HD]``.
  2. ``gemma4_gqa_causal_attn_kernel``:
     - 4-core GQA/MQA attention (4 Q heads/core) with ``scale = 1.0``,
     - OCM-resident K/V per KV head, exact FP32 scores + additive causal/left-pad mask +
       FP32 softmax + BF16 ``P @ V``, storing directly to ``out [T, 16 * HD]``.
  3. ``gemma4_o_proj_post_ln_res_kernel``:
     - 4-core SHOCM input staging + Block-128 FP8 ``o_proj`` (``fp8_output_shard`` on 3840),
     - Fused ``post_attention_layernorm`` via compact SHOCM sq-reduction + residual add.
  4. ``gemma4_geglu_mlp_kernel``:
     - Distributed 4-core SHOCM ``pre_feedforward_layernorm``,
     - On-chip GeGLU ``gelu_tanh(gate_proj(x)) * up_proj(x)`` in private OCM (zero DDR workspace),
     - Cyclic SHOCM ``down_proj`` reduction across 4 cores (``fp8_output_shard`` on 3840),
     - Fused ``post_feedforward_layernorm`` + residual add + ``* layer_scalar``.
  5. ``gemma4_pack_agg_accum_kernel``:
     - Optional Gemma-4 final ``norm`` (layer state 48),
     - Per-token parameterless RMSNorm (``eps=1e-6``) + ``valid_mask`` + ``sqrt(4096/3840)``,
     - Block-128 FP8 ``video_aggregate_embed`` layer-slice projection accumulated in FP32,
     - Optional final ``+ agg_bias`` cast to BF16 ``vid_in_out [T, 4096]``.

The 8-layer ``video_embeddings_connector`` directly reuses the proven 80% MFU
``ltx_dit`` kernels (``run_ltx_q_proj_norm_rope``, ``run_ltx_kv_proj_norm_rope``,
``run_ltx_dense_attention``, ``run_ltx_attn_out_post``, ``run_ltx_ffn``).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
from ax_kernels.utils.activation import gelu_tanh_mul

import axnn.dsl as ax

from .common import _publish_for_readers, _require_bf16
from .ltx_dit.common import (
    _ltx_range_indices,
    _ltx_scalar_i32,
    maybe_hoist_ltx_fp8_scale,
    ocm_rms_norm_no_affine,
)
from .ltx_dit.common import project_ltx_runtime_weight as _project_ltx
from .ltx_dit.common import (
    slice_ltx_projection_weight_and_scales,
)
from .norm3d_common import _check_same_device
from .projection import fp8_output_shard
from .runtime import ensure_brun_session

GEMMA4_NORM_EPS = 1e-6
GEMMA4_FP8_OC_TILE = 128
GEMMA4_FP8_IC_TILE = 512
GEMMA4_NORM_CH_TILE = 480  # divides 960 = 3840 // 4 cleanly
GEMMA4_AGG_SCALE = math.sqrt(4096.0 / 3840.0)


def _shocm_reduce_sq(part_sq, core_id: int, core_num: int, *, in_range_loop: bool, tag: str):
    """Reduce per-core FP32 partial sum-of-squares ``[rows, 1]`` via compact ``SHARED_OCM``."""
    if core_num == 1:
        return part_sq
    rows = part_sq.shape[0]
    sq_sh = ax.dsl.create_tensor((core_num, rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=tag)
    ax.dsl.move(part_sq, r=sq_sh[core_id : core_id + 1].reshape(rows, 1))
    _publish_for_readers(sq_sh, core_num)
    if core_num == 4:
        s01 = ax.dsl.add(sq_sh[0:1].reshape(rows, 1), sq_sh[1:2].reshape(rows, 1), output_dtype=ax.fp32)
        s23 = ax.dsl.add(sq_sh[2:3].reshape(rows, 1), sq_sh[3:4].reshape(rows, 1), output_dtype=ax.fp32)
        total_sq = ax.dsl.add(s01, s23, output_dtype=ax.fp32)
    else:
        total_sq = sq_sh[0:1].reshape(rows, 1)
        for owner in range(1, core_num):
            total_sq = ax.dsl.add(total_sq, sq_sh[owner : owner + 1].reshape(rows, 1), output_dtype=ax.fp32)
    if in_range_loop:
        _publish_for_readers(sq_sh, core_num)
    return total_sq


def _ocm_partial_sq_sum(x_local, ch_tile: int = 512):
    """Compute row-wise FP32 sum-of-squares over ``x_local [rows, C]`` in bounded channel tiles."""
    cols = x_local.shape[1]
    sq_local = None
    for c0 in range(0, cols, ch_tile):
        c1 = min(c0 + ch_tile, cols)
        xc = x_local[:, c0:c1]
        sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
        part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        sq_local = part if sq_local is None else ax.dsl.add(sq_local, part, output_dtype=ax.fp32)
    return sq_local


def _shocm_rmsnorm_to_shared(
    x_local,
    w_local,
    out_shared,
    d0: int,
    dim: int,
    core_id: int,
    core_num: int,
    eps: float,
    tag: str,
    *,
    in_range_loop: bool = True,
):
    """Distributed 4-core Gemma-4 RMSNorm (``rms(x) * weight``) into ``out_shared [rows, dim]``."""
    cols = x_local.shape[1]
    sq_local = _ocm_partial_sq_sum(x_local, GEMMA4_NORM_CH_TILE)
    total_sq = _shocm_reduce_sq(sq_local, core_id, core_num, in_range_loop=in_range_loop, tag=f"{tag}_sq")
    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    denom = ax.dsl.sqrt(
        ax.dsl.add(ax.dsl.mul(total_sq, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    for c0 in range(0, cols, GEMMA4_NORM_CH_TILE):
        c1 = min(c0 + GEMMA4_NORM_CH_TILE, cols)
        normed = ax.dsl.div(x_local[:, c0:c1], denom, output_dtype=ax.fp32)
        if w_local is not None:
            w_f = ax.dsl.cast(w_local[c0:c1].reshape(1, c1 - c0), dtype=ax.fp32)
            ax.dsl.mul(normed, w_f, output_dtype=ax.bf16, r=out_shared[:, d0 + c0 : d0 + c1])
        else:
            ax.dsl.cast(normed, dtype=ax.bf16, r=out_shared[:, d0 + c0 : d0 + c1])
    _publish_for_readers(out_shared, core_num)


def _ocm_rms_norm_weight_2d(x, weight_1d, *, eps: float = GEMMA4_NORM_EPS):
    """Per-row Gemma-4 RMSNorm ``rms(x) * weight`` on 2D OCM tensor ``[rows, HD]``."""
    hd = x.shape[1]
    sq = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    sq_sum = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(hd))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    denom = ax.dsl.sqrt(
        ax.dsl.add(ax.dsl.mul(sq_sum, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    normed = ax.dsl.div(x, denom, output_dtype=ax.fp32)
    w_f = ax.dsl.cast(weight_1d.reshape(1, hd), dtype=ax.fp32)
    return ax.dsl.mul(normed, w_f, output_dtype=x.dtype)


def _ocm_apply_gemma4_rope_2d(x, cos, sin):
    """Apply Gemma-4 split-half RoPE to 2D OCM tensor ``[rows, HD]`` with ``cos/sin [rows, HD//2]``."""
    half = x.shape[1] // 2
    x1 = x[:, :half]
    x2 = x[:, half:]
    out1 = ax.dsl.sub(
        ax.dsl.mul(x1, cos, output_dtype=ax.fp32),
        ax.dsl.mul(x2, sin, output_dtype=ax.fp32),
        output_dtype=x.dtype,
    )
    out2 = ax.dsl.add(
        ax.dsl.mul(x2, cos, output_dtype=ax.fp32),
        ax.dsl.mul(x1, sin, output_dtype=ax.fp32),
        output_dtype=x.dtype,
    )
    return ax.dsl.concat(out1, out2, dim=-1)


def _hoist_fp8_scale_slice(weight, scale, row_slice: slice, col_slice: Optional[slice] = None):
    w_sh, s_sh, _ = slice_ltx_projection_weight_and_scales(weight, scale, None, row_slice, col_slice)
    s_hoisted, s_in_ocm = maybe_hoist_ltx_fp8_scale(
        w_sh, s_sh, None, fp8_oc_tile=GEMMA4_FP8_OC_TILE, fp8_ic_tile=GEMMA4_FP8_IC_TILE
    )
    out_blk = ((row_slice.stop - row_slice.start) // s_hoisted.shape[0]) if s_in_ocm else 1
    return s_hoisted, s_in_ocm, out_blk


# ===========================================================================
# Kernel 1: Fused input_layernorm + QKV proj + Q/K/V RMSNorm + RoPE (Head-Major)
# ===========================================================================
@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GEMMA4_DUMP_PATH", "/tmp/minimax_h3_gemma4_qkv"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def gemma4_qkv_proj_norm_rope_kernel(
    x,
    input_ln_w,
    q_weight,
    q_scale,
    k_weight,
    k_scale,
    v_weight,
    v_scale,
    q_norm_w,
    k_norm_w,
    cos_pe,
    sin_pe,
    q_out,
    k_out,
    v_out,
    heads,
    kv_heads,
    head_dim,
    k_eq_v,
    row_tile,
    eps,
):
    """4-core fused input_layernorm + QKV FP8 proj + Q/K/V RMSNorm + RoPE -> head-major Q/K/V."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, dim = x.shape
    assert tokens % row_tile == 0 and dim % core_num == 0
    assert heads % core_num == 0
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM

    d_per_core = dim // core_num
    d0 = core_id * d_per_core
    d1 = d0 + d_per_core
    local_heads = heads // core_num
    h0 = core_id * local_heads
    h1 = h0 + local_heads

    ln_w_local = ax.dsl.load(input_ln_w[d0:d1])
    qnw_ocm = ax.dsl.load(q_norm_w)
    knw_ocm = ax.dsl.load(k_norm_w)

    q_row_slice = slice(h0 * head_dim, h1 * head_dim)
    q_s_hoisted, q_s_ocm, q_s_blk = _hoist_fp8_scale_slice(q_weight, q_scale, q_row_slice)

    if not k_eq_v:
        local_kv = kv_heads // core_num
        kvh0 = core_id * local_kv
        kvh1 = kvh0 + local_kv
        kv_row_slice = slice(kvh0 * head_dim, kvh1 * head_dim)
        k_s_hoisted, k_s_ocm, k_s_blk = _hoist_fp8_scale_slice(k_weight, k_scale, kv_row_slice)
        v_s_hoisted, v_s_ocm, v_s_blk = _hoist_fp8_scale_slice(v_weight, v_scale, kv_row_slice)
    else:
        assert kv_heads == 1 and head_dim % core_num == 0 and row_tile % core_num == 0
        k_oc_c = head_dim // core_num
        k_oc0 = core_id * k_oc_c
        k_oc1 = k_oc0 + k_oc_c
        k_s_hoisted, k_s_ocm, _ = _hoist_fp8_scale_slice(k_weight, k_scale, slice(k_oc0, k_oc1))
        k_w_local = k_weight[k_oc0:k_oc1, :]

    full_tiles = tokens // row_tile
    zero_u32 = ax.dsl.zeros((1,), dtype=ax.uint32)
    rt_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=int(row_tile))
    rt_stride_i32 = _ltx_scalar_i32(int(row_tile), "g4qkv_rt")

    idx = _ltx_scalar_i32(0, "g4qkv_idx")
    start = _ltx_scalar_i32(0, "g4qkv_start")
    stop = _ltx_scalar_i32(full_tiles, "g4qkv_stop")
    step = _ltx_scalar_i32(1, "g4qkv_step")

    q_core = q_out[h0:h1, :, :]
    if not k_eq_v:
        k_core = k_out[kvh0:kvh1, :, :]
        v_core = v_out[kvh0:kvh1, :, :]
    else:
        k_core = k_out
        v_core = v_out
        sub_r = row_tile // core_num
        sub_r0 = core_id * sub_r
        sub_r1 = sub_r0 + sub_r
        sub_r_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=int(sub_r))
        sub_off_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=int(sub_r0))

    def body(tile_idx, q_c, k_c, v_c):
        rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="g4qkv")
        r0_u32 = ax.dsl.cast(ax.dsl.mul(tile_idx, rt_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)

        x_local = ax.dsl.index_select(x[:, d0:d1], rows, dim=0)
        x_sh = ax.dsl.create_tensor((row_tile, dim), ax.bf16, shared_mem, name="g4qkv_xsh")
        _shocm_rmsnorm_to_shared(
            x_local, ln_w_local, x_sh, d0, dim, core_id, core_num, eps, "g4qkv_ln", in_range_loop=True
        )

        cos_t = ax.dsl.index_select(cos_pe, rows, dim=0)
        sin_t = ax.dsl.index_select(sin_pe, rows, dim=0)

        # Q projection: per-head norm + RoPE -> head-major [local_heads, row_tile, head_dim]
        q_hm = ax.dsl.create_tensor((local_heads, row_tile, head_dim), ax.bf16, ax.MemoryType.OCM, name="g4qkv_qhm")
        for lh in range(local_heads):
            oc0 = (h0 + lh) * head_dim
            oc1 = oc0 + head_dim
            qw_h = q_weight[oc0:oc1, :]
            qs_h = (
                q_s_hoisted[(lh * head_dim) // q_s_blk : ((lh + 1) * head_dim) // q_s_blk, :]
                if q_s_ocm
                else slice_ltx_projection_weight_and_scales(q_weight, q_scale, None, slice(oc0, oc1))[1]
            )
            qh = _project_ltx(
                x_sh,
                qw_h,
                (row_tile, head_dim),
                qs_h,
                None,
                fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                scale_in_ocm=q_s_ocm,
            )
            qh = _ocm_rms_norm_weight_2d(qh, qnw_ocm, eps=eps)
            qh = _ocm_apply_gemma4_rope_2d(qh, cos_t, sin_t)
            ax.dsl.move(qh.reshape(1, row_tile, head_dim), r=q_hm[lh : lh + 1, :, :])
        ax.dsl.dynamic_st(q_hm, zero_u32, r0_u32, rt_u32, dim=(1,), r=q_c)

        if not k_eq_v:
            k_hm = ax.dsl.create_tensor((local_kv, row_tile, head_dim), ax.bf16, ax.MemoryType.OCM, name="g4qkv_khm")
            v_hm = ax.dsl.create_tensor((local_kv, row_tile, head_dim), ax.bf16, ax.MemoryType.OCM, name="g4qkv_vhm")
            for lkv in range(local_kv):
                oc0 = (kvh0 + lkv) * head_dim
                oc1 = oc0 + head_dim
                ks_h = (
                    k_s_hoisted[(lkv * head_dim) // k_s_blk : ((lkv + 1) * head_dim) // k_s_blk, :]
                    if k_s_ocm
                    else slice_ltx_projection_weight_and_scales(k_weight, k_scale, None, slice(oc0, oc1))[1]
                )
                kh = _project_ltx(
                    x_sh,
                    k_weight[oc0:oc1, :],
                    (row_tile, head_dim),
                    ks_h,
                    None,
                    fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                    fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                    scale_in_ocm=k_s_ocm,
                )
                kh = _ocm_rms_norm_weight_2d(kh, knw_ocm, eps=eps)
                kh = _ocm_apply_gemma4_rope_2d(kh, cos_t, sin_t)
                ax.dsl.move(kh.reshape(1, row_tile, head_dim), r=k_hm[lkv : lkv + 1, :, :])

                vs_h = (
                    v_s_hoisted[(lkv * head_dim) // v_s_blk : ((lkv + 1) * head_dim) // v_s_blk, :]
                    if v_s_ocm
                    else slice_ltx_projection_weight_and_scales(v_weight, v_scale, None, slice(oc0, oc1))[1]
                )
                vh = _project_ltx(
                    x_sh,
                    v_weight[oc0:oc1, :],
                    (row_tile, head_dim),
                    vs_h,
                    None,
                    fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                    fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                    scale_in_ocm=v_s_ocm,
                )
                vh = ocm_rms_norm_no_affine(vh, eps=eps)
                ax.dsl.move(vh.reshape(1, row_tile, head_dim), r=v_hm[lkv : lkv + 1, :, :])
            ax.dsl.dynamic_st(k_hm, zero_u32, r0_u32, rt_u32, dim=(1,), r=k_c)
            ax.dsl.dynamic_st(v_hm, zero_u32, r0_u32, rt_u32, dim=(1,), r=v_c)
        else:
            # k_eq_v=True (KV_H=1, HD=512): each core projects 128 OC into SHOCM [row_tile, 512],
            # then each core normalizes/rotates 64 rows and writes disjoint slices to k_out/v_out.
            k_sh = ax.dsl.create_tensor((row_tile, head_dim), ax.bf16, shared_mem, name="g4qkv_ksh")
            _project_ltx(
                x_sh,
                k_w_local,
                (row_tile, k_oc_c),
                k_s_hoisted,
                None,
                result=k_sh[:, k_oc0:k_oc1],
                fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                scale_in_ocm=k_s_ocm,
            )
            _publish_for_readers(k_sh, core_num)
            k_sub = k_sh[sub_r0:sub_r1, :]
            k_normed = _ocm_rms_norm_weight_2d(k_sub, knw_ocm, eps=eps)
            k_rot = _ocm_apply_gemma4_rope_2d(k_normed, cos_t[sub_r0:sub_r1, :], sin_t[sub_r0:sub_r1, :])
            v_normed = ocm_rms_norm_no_affine(k_sub, eps=eps)
            dst_r0 = ax.dsl.add(r0_u32, sub_off_u32, output_dtype=ax.uint32)
            ax.dsl.dynamic_st(k_rot.reshape(1, sub_r, head_dim), zero_u32, dst_r0, sub_r_u32, dim=(1,), r=k_c)
            ax.dsl.dynamic_st(v_normed.reshape(1, sub_r, head_dim), zero_u32, dst_r0, sub_r_u32, dim=(1,), r=v_c)
            _publish_for_readers(k_sh, core_num)

        if core_num > 1:
            _publish_for_readers(x_sh, core_num)
        return q_c, k_c, v_c

    ax.dsl.range(idx, start, stop, step, body, q_core, k_core, v_core)
    return q_out, k_out, v_out


# ===========================================================================
# Kernel 2: 4-core GQA/MQA Causal Attention (scale = 1.0, exact FP32 softmax)
# ===========================================================================
@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GEMMA4_DUMP_PATH", "/tmp/minimax_h3_gemma4_attn"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def gemma4_gqa_causal_attn_kernel(q, k, v, attn_mask, out, q_tile):
    """4-core GQA/MQA attention (scale=1.0, OCM-resident K/V, FP32 softmax) -> out [T, H*HD]."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    heads, tokens, head_dim = q.shape
    kv_heads = k.shape[0]
    assert heads % core_num == 0 and heads % kv_heads == 0 and tokens % q_tile == 0
    local_heads = heads // core_num
    h0 = core_id * local_heads
    n_rep = heads // kv_heads
    assert out.shape == (tokens, heads * head_dim)

    full_q_tiles = tokens // q_tile

    # Group this core's Q heads by their owning KV head so K/V are loaded once per KV head.
    owned_kv_start = h0 // n_rep
    owned_kv_end = (h0 + local_heads - 1) // n_rep + 1

    for kv_idx in range(owned_kv_start, owned_kv_end):
        k_ocm = ax.dsl.load(k[kv_idx : kv_idx + 1, :, :]).reshape(tokens, head_dim)
        v_ocm = ax.dsl.load(v[kv_idx : kv_idx + 1, :, :]).reshape(tokens, head_dim)

        qh_start = max(h0, kv_idx * n_rep)
        qh_end = min(h0 + local_heads, (kv_idx + 1) * n_rep)

        for h in range(qh_start, qh_end):
            col0 = h * head_dim
            col1 = col0 + head_dim
            out_h = out[:, col0:col1]
            q_h = q[h : h + 1, :, :]

            idx = _ltx_scalar_i32(0, f"g4att_idx_{h}")
            start = _ltx_scalar_i32(0, f"g4att_st_{h}")
            stop = _ltx_scalar_i32(full_q_tiles, f"g4att_sp_{h}")
            step = _ltx_scalar_i32(1, f"g4att_sd_{h}")

            def q_body(qt_idx, out_col):
                q_rows = _ltx_range_indices(qt_idx, start_offset=0, tile_size=q_tile, prefix=f"g4att_r_{h}")
                q_t = ax.dsl.index_select(q_h, q_rows, dim=1).reshape(q_tile, head_dim)
                m_t = ax.dsl.index_select(attn_mask, q_rows, dim=0)  # [q_tile, tokens] BF16
                # Gemma-4 attention scale is 1.0!
                scores = ax.dsl.matmul(q_t, k_ocm, transposed=True, output_dtype=ax.fp32)
                scores = ax.dsl.add(scores, ax.dsl.cast(m_t, dtype=ax.fp32), output_dtype=ax.fp32)
                row_max = ax.dsl.max(scores, dim=-1, keepdim=True)
                shifted = ax.dsl.sub(scores, row_max, output_dtype=ax.fp32)
                exp_s = ax.dsl.exp(shifted, output_dtype=ax.fp32)
                denom = ax.dsl.sum(exp_s, dim=-1, keepdim=True, output_dtype=ax.fp32)
                probs = ax.dsl.div(exp_s, denom, output_dtype=ax.bf16)
                o_t = ax.dsl.matmul(probs, v_ocm, transposed=False, output_dtype=ax.bf16)
                ax.dsl.select_scatter(o_t, q_rows, dim=0, r=out_col)
                return out_col

            ax.dsl.range(idx, start, stop, step, q_body, out_h)
    return out


# ===========================================================================
# Kernel 3: Fused o_proj + post_attention_layernorm + residual add
# ===========================================================================
@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GEMMA4_DUMP_PATH", "/tmp/minimax_h3_gemma4_oproj"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def gemma4_o_proj_post_ln_res_kernel(
    attn_out,
    residual,
    o_weight,
    o_scale,
    post_attn_ln_w,
    out,
    row_tile,
    eps,
):
    """4-core SHOCM o_proj + post_attention_layernorm + residual add."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, in_dim = attn_out.shape
    hidden_dim = residual.shape[1]
    assert tokens % row_tile == 0 and in_dim % core_num == 0
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM

    in_per_core = in_dim // core_num
    i0 = core_id * in_per_core
    i1 = i0 + in_per_core

    oc_slice, oc_len = fp8_output_shard(hidden_dim, core_id, core_num)
    ow_local = o_weight[oc_slice, :]
    os_hoisted, os_ocm, _ = _hoist_fp8_scale_slice(o_weight, o_scale, oc_slice)
    ln_w_local = ax.dsl.load(post_attn_ln_w[oc_slice])

    full_tiles = tokens // row_tile
    idx = _ltx_scalar_i32(0, "g4op_idx")
    start = _ltx_scalar_i32(0, "g4op_st")
    stop = _ltx_scalar_i32(full_tiles, "g4op_sp")
    step = _ltx_scalar_i32(1, "g4op_sd")
    out_c = out[:, oc_slice]

    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(hidden_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def body(tile_idx, out_shard):
        rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="g4op")
        x_sh = ax.dsl.create_tensor((row_tile, in_dim), ax.bf16, shared_mem, name="g4op_xsh")
        ax.dsl.index_select(attn_out[:, i0:i1], rows, dim=0, r=x_sh[:, i0:i1])
        _publish_for_readers(x_sh, core_num)

        y = _project_ltx(
            x_sh,
            ow_local,
            (row_tile, oc_len),
            os_hoisted,
            None,
            fp8_oc_tile=GEMMA4_FP8_OC_TILE,
            fp8_ic_tile=GEMMA4_FP8_IC_TILE,
            scale_in_ocm=os_ocm,
        )
        if core_num > 1:
            _publish_for_readers(x_sh, core_num)

        sq_local = _ocm_partial_sq_sum(y, 512)
        total_sq = _shocm_reduce_sq(sq_local, core_id, core_num, in_range_loop=True, tag="g4op_sq")
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(total_sq, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        res_local = ax.dsl.index_select(residual[:, oc_slice], rows, dim=0)
        y_out = ax.dsl.create_tensor((row_tile, oc_len), ax.bf16, ax.MemoryType.OCM, name="g4op_y")
        for c0 in range(0, oc_len, 512):
            c1 = min(c0 + 512, oc_len)
            yn = ax.dsl.div(y[:, c0:c1], denom, output_dtype=ax.fp32)
            wf = ax.dsl.cast(ln_w_local[c0:c1].reshape(1, c1 - c0), dtype=ax.fp32)
            ys = ax.dsl.mul(yn, wf, output_dtype=ax.fp32)
            rf = ax.dsl.cast(res_local[:, c0:c1], dtype=ax.fp32)
            ax.dsl.add(rf, ys, output_dtype=ax.bf16, r=y_out[:, c0:c1])
        ax.dsl.select_scatter(y_out, rows, dim=0, r=out_shard)
        return out_shard

    ax.dsl.range(idx, start, stop, step, body, out_c)
    return out


# ===========================================================================
# Kernel 4: Fused pre_ff_ln + GeGLU MLP + post_ff_ln + residual + layer_scalar
# ===========================================================================
@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GEMMA4_DUMP_PATH", "/tmp/minimax_h3_gemma4_mlp"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def gemma4_geglu_mlp_kernel(
    x,
    pre_ff_ln_w,
    gate_weight,
    gate_scale,
    up_weight,
    up_scale,
    down_weight,
    down_scale,
    post_ff_ln_w,
    layer_scalar,
    out,
    row_tile,
    eps,
):
    """4-core on-chip pre_ff_ln + GeGLU + cyclic SHOCM down_proj + post_ff_ln + residual * layer_scalar."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, dim = x.shape
    inner_dim = gate_weight.shape[0]
    assert tokens % row_tile == 0 and dim % core_num == 0 and inner_dim % core_num == 0
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM

    d_per_core = dim // core_num
    d0 = core_id * d_per_core
    d1 = d0 + d_per_core
    inner_per_core = inner_dim // core_num
    i0 = core_id * inner_per_core
    i1 = i0 + inner_per_core
    ic_slice = slice(i0, i1)

    my_oc_slice, my_oc_len = fp8_output_shard(dim, core_id, core_num)
    pre_w_local = ax.dsl.load(pre_ff_ln_w[d0:d1])
    post_w_local = ax.dsl.load(post_ff_ln_w[my_oc_slice])
    lscalar_f32 = ax.dsl.cast(ax.dsl.load(layer_scalar).reshape(1, 1), dtype=ax.fp32)

    gate_s_h, gate_s_ocm, gate_s_blk = _hoist_fp8_scale_slice(gate_weight, gate_scale, ic_slice)
    up_s_h, up_s_ocm, up_s_blk = _hoist_fp8_scale_slice(up_weight, up_scale, ic_slice)
    down_s_h, down_s_ocm, down_s_blk = _hoist_fp8_scale_slice(down_weight, down_scale, slice(0, dim), ic_slice)

    fc1_oc_tile = 256
    full_tiles = tokens // row_tile
    idx = _ltx_scalar_i32(0, "g4mlp_idx")
    start = _ltx_scalar_i32(0, "g4mlp_st")
    stop = _ltx_scalar_i32(full_tiles, "g4mlp_sp")
    step = _ltx_scalar_i32(1, "g4mlp_sd")
    out_c = out[:, my_oc_slice]

    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def body(tile_idx, out_shard):
        rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="g4mlp")
        x_in_local = ax.dsl.index_select(x[:, d0:d1], rows, dim=0)
        normed_sh = ax.dsl.create_tensor((row_tile, dim), ax.bf16, shared_mem, name="g4mlp_norm")
        _shocm_rmsnorm_to_shared(
            x_in_local, pre_w_local, normed_sh, d0, dim, core_id, core_num, eps, "g4mlp_preln", in_range_loop=True
        )

        # On-chip GeGLU: act_local [row_tile, 3840] BF16 in private OCM (1.92 MiB)
        act_local = ax.dsl.create_tensor((row_tile, inner_per_core), ax.bf16, ax.MemoryType.OCM, name="g4mlp_act")
        for oc0 in range(0, inner_per_core, fc1_oc_tile):
            oc1 = min(oc0 + fc1_oc_tile, inner_per_core)
            oc_len = oc1 - oc0
            ws = slice(i0 + oc0, i0 + oc1)
            gs_w = (
                gate_s_h[oc0 // gate_s_blk : oc1 // gate_s_blk, :]
                if gate_s_ocm
                else slice_ltx_projection_weight_and_scales(gate_weight, gate_scale, None, ws)[1]
            )
            us_w = (
                up_s_h[oc0 // up_s_blk : oc1 // up_s_blk, :]
                if up_s_ocm
                else slice_ltx_projection_weight_and_scales(up_weight, up_scale, None, ws)[1]
            )
            g = _project_ltx(
                normed_sh,
                gate_weight[ws, :],
                (row_tile, oc_len),
                gs_w,
                None,
                fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                scale_in_ocm=gate_s_ocm,
            )
            u = _project_ltx(
                normed_sh,
                up_weight[ws, :],
                (row_tile, oc_len),
                us_w,
                None,
                fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                scale_in_ocm=up_s_ocm,
            )
            gelu_tanh_mul(g, u, r=act_local[:, oc0:oc1])
        if core_num > 1:
            _publish_for_readers(normed_sh, core_num)

        # Cyclic SHOCM down_proj reduction across unequal (1024, 1024, 896, 896) shards
        down_sum = ax.dsl.create_tensor((row_tile, my_oc_len), ax.bf16, ax.MemoryType.OCM, name="g4mlp_dsum")
        for st_idx in range(core_num):
            owner = (core_id + st_idx) % core_num
            o_slice, o_len = fp8_output_shard(dim, owner, core_num)
            down_sh = ax.dsl.create_tensor((row_tile, dim), ax.bf16, shared_mem, name=f"g4mlp_dsh_{st_idx}")
            ds_w = (
                down_s_h[o_slice.start // down_s_blk : o_slice.stop // down_s_blk, :]
                if down_s_ocm
                else slice_ltx_projection_weight_and_scales(down_weight, down_scale, None, o_slice, ic_slice)[1]
            )
            _project_ltx(
                act_local,
                down_weight[o_slice, ic_slice],
                (row_tile, o_len),
                ds_w,
                None,
                result=down_sh[:, o_slice],
                fp8_oc_tile=GEMMA4_FP8_OC_TILE,
                fp8_ic_tile=GEMMA4_FP8_IC_TILE,
                scale_in_ocm=down_s_ocm,
            )
            _publish_for_readers(down_sh, core_num)
            my_part = down_sh[:, my_oc_slice]
            if st_idx == 0:
                ax.dsl.move(my_part, r=down_sum)
            else:
                ax.dsl.add(down_sum, my_part, output_dtype=ax.bf16, r=down_sum)
            _publish_for_readers(down_sh, core_num)

        # post_feedforward_layernorm + residual + * layer_scalar
        sq_local = _ocm_partial_sq_sum(down_sum, 512)
        total_sq = _shocm_reduce_sq(sq_local, core_id, core_num, in_range_loop=True, tag="g4mlp_psq")
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(total_sq, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        res_local = ax.dsl.index_select(x[:, my_oc_slice], rows, dim=0)
        y_out = ax.dsl.create_tensor((row_tile, my_oc_len), ax.bf16, ax.MemoryType.OCM, name="g4mlp_y")
        for c0 in range(0, my_oc_len, 512):
            c1 = min(c0 + 512, my_oc_len)
            yn = ax.dsl.div(down_sum[:, c0:c1], denom, output_dtype=ax.fp32)
            wf = ax.dsl.cast(post_w_local[c0:c1].reshape(1, c1 - c0), dtype=ax.fp32)
            ys = ax.dsl.mul(yn, wf, output_dtype=ax.fp32)
            rf = ax.dsl.cast(res_local[:, c0:c1], dtype=ax.fp32)
            added = ax.dsl.add(rf, ys, output_dtype=ax.fp32)
            ax.dsl.mul(added, lscalar_f32, output_dtype=ax.bf16, r=y_out[:, c0:c1])
        ax.dsl.select_scatter(y_out, rows, dim=0, r=out_shard)
        return out_shard

    ax.dsl.range(idx, start, stop, step, body, out_c)
    return out


# ===========================================================================
# Kernel 5: Streaming _pack_text_embeds_v2 + video_aggregate_embed FP32 accum
# ===========================================================================
@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GEMMA4_DUMP_PATH", "/tmp/minimax_h3_gemma4_agg"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def gemma4_pack_agg_accum_kernel(
    x,
    final_ln_w,
    valid_mask,
    agg_weight,
    agg_scale,
    agg_bias,
    accum_f32,
    vid_in_out,
    apply_final_norm,
    is_first,
    add_bias_out,
    row_tile,
    eps,
):
    """4-core streaming RMSNorm + mask + scale_agg + FP8 video_aggregate_embed FP32 accum."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, dim = x.shape
    out_dim = agg_weight.shape[0]
    assert tokens % row_tile == 0 and dim % core_num == 0 and out_dim % core_num == 0
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM

    d_per_core = dim // core_num
    d0 = core_id * d_per_core
    d1 = d0 + d_per_core
    oc_per_core = out_dim // core_num
    oc0 = core_id * oc_per_core
    oc1 = oc0 + oc_per_core
    oc_slice = slice(oc0, oc1)

    fn_w_local = ax.dsl.load(final_ln_w[d0:d1]) if apply_final_norm else None
    bias_local = (
        ax.dsl.cast(ax.dsl.load(agg_bias[oc_slice]).reshape(1, oc_per_core), dtype=ax.fp32) if add_bias_out else None
    )
    agg_w_local = agg_weight[oc_slice, :]
    agg_s_h, agg_s_ocm, _ = _hoist_fp8_scale_slice(agg_weight, agg_scale, oc_slice)

    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    scale_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(GEMMA4_AGG_SCALE))

    full_tiles = tokens // row_tile
    idx = _ltx_scalar_i32(0, "g4agg_idx")
    start = _ltx_scalar_i32(0, "g4agg_st")
    stop = _ltx_scalar_i32(full_tiles, "g4agg_sp")
    step = _ltx_scalar_i32(1, "g4agg_sd")
    acc_c = accum_f32[:, oc_slice]
    vid_c = vid_in_out[:, oc_slice]

    def body(tile_idx, acc_sh, vid_sh):
        rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="g4agg")
        x_local = ax.dsl.index_select(x[:, d0:d1], rows, dim=0)

        if apply_final_norm:
            sq0 = _ocm_partial_sq_sum(x_local, GEMMA4_NORM_CH_TILE)
            tsq0 = _shocm_reduce_sq(sq0, core_id, core_num, in_range_loop=True, tag="g4agg_fn0")
            den0 = ax.dsl.sqrt(
                ax.dsl.add(ax.dsl.mul(tsq0, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            x_fn = ax.dsl.create_tensor((row_tile, d_per_core), ax.bf16, ax.MemoryType.OCM, name="g4agg_xfn")
            for c0 in range(0, d_per_core, GEMMA4_NORM_CH_TILE):
                c1 = min(c0 + GEMMA4_NORM_CH_TILE, d_per_core)
                n0 = ax.dsl.div(x_local[:, c0:c1], den0, output_dtype=ax.fp32)
                wf = ax.dsl.cast(fn_w_local[c0:c1].reshape(1, c1 - c0), dtype=ax.fp32)
                ax.dsl.mul(n0, wf, output_dtype=ax.bf16, r=x_fn[:, c0:c1])
            x_cur = x_fn
        else:
            x_cur = x_local

        # Per-token _pack_text_embeds_v2 RMSNorm + valid_mask + * sqrt(4096/3840) -> BF16 SHOCM
        sq1 = _ocm_partial_sq_sum(x_cur, GEMMA4_NORM_CH_TILE)
        tsq1 = _shocm_reduce_sq(sq1, core_id, core_num, in_range_loop=True, tag="g4agg_pk1")
        den1 = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(tsq1, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        vm_f = ax.dsl.cast(ax.dsl.index_select(valid_mask, rows, dim=0), dtype=ax.fp32)  # [row_tile, 1]
        vm_scale = ax.dsl.mul(vm_f, scale_t, output_dtype=ax.fp32)

        x_sh = ax.dsl.create_tensor((row_tile, dim), ax.bf16, shared_mem, name="g4agg_xsh")
        for c0 in range(0, d_per_core, GEMMA4_NORM_CH_TILE):
            c1 = min(c0 + GEMMA4_NORM_CH_TILE, d_per_core)
            # Match build_ltx25_prompt_cache: (normed.bf16 * mask * scale_agg).bf16
            n1_bf = ax.dsl.div(x_cur[:, c0:c1], den1, output_dtype=ax.bf16)
            ax.dsl.mul(ax.dsl.cast(n1_bf, dtype=ax.fp32), vm_scale, output_dtype=ax.bf16, r=x_sh[:, d0 + c0 : d0 + c1])
        _publish_for_readers(x_sh, core_num)

        y_bf = _project_ltx(
            x_sh,
            agg_w_local,
            (row_tile, oc_per_core),
            agg_s_h,
            None,
            fp8_oc_tile=GEMMA4_FP8_OC_TILE,
            fp8_ic_tile=GEMMA4_FP8_IC_TILE,
            scale_in_ocm=agg_s_ocm,
        )
        if core_num > 1:
            _publish_for_readers(x_sh, core_num)

        y_f32 = ax.dsl.cast(y_bf, dtype=ax.fp32)
        if is_first:
            nxt = y_f32
        else:
            prev = ax.dsl.index_select(acc_sh, rows, dim=0)
            nxt = ax.dsl.add(prev, y_f32, output_dtype=ax.fp32)
        if add_bias_out:
            final_bf = ax.dsl.add(nxt, bias_local, output_dtype=ax.bf16)
            ax.dsl.select_scatter(final_bf, rows, dim=0, r=vid_sh)
        else:
            ax.dsl.select_scatter(nxt, rows, dim=0, r=acc_sh)
        return acc_sh, vid_sh

    ax.dsl.range(idx, start, stop, step, body, acc_c, vid_c)
    return accum_f32, vid_in_out


# ===========================================================================
# Python Launch Wrappers
# ===========================================================================
def run_gemma4_qkv_proj_norm_rope(
    x: torch.Tensor,
    input_ln_w: torch.Tensor,
    q_weight: torch.Tensor,
    q_scale: torch.Tensor,
    k_weight: torch.Tensor,
    k_scale: torch.Tensor,
    v_weight: Optional[torch.Tensor],
    v_scale: Optional[torch.Tensor],
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_pe: torch.Tensor,
    sin_pe: torch.Tensor,
    *,
    heads: int,
    kv_heads: int,
    head_dim: int,
    k_eq_v: bool,
    q_out: Optional[torch.Tensor] = None,
    k_out: Optional[torch.Tensor] = None,
    v_out: Optional[torch.Tensor] = None,
    row_tile: int = 256,
    eps: float = GEMMA4_NORM_EPS,
    core_num: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    tokens, dim = x_c.shape
    _require_bf16("x", x_c, (tokens, dim))
    dev = x_c.device
    qo = torch.empty((heads, tokens, head_dim), dtype=torch.bfloat16, device=dev) if q_out is None else q_out
    ko = torch.empty((kv_heads, tokens, head_dim), dtype=torch.bfloat16, device=dev) if k_out is None else k_out
    vo = torch.empty((kv_heads, tokens, head_dim), dtype=torch.bfloat16, device=dev) if v_out is None else v_out
    vw = torch.empty((1, 1), dtype=torch.float8_e4m3fn, device=dev) if v_weight is None else v_weight.contiguous()
    vs = torch.empty((1, 1), dtype=torch.bfloat16, device=dev) if v_scale is None else v_scale.contiguous()
    _check_same_device(x_c, input_ln_w=input_ln_w, q_weight=q_weight, k_weight=k_weight, q_out=qo, k_out=ko, v_out=vo)
    ensure_brun_session()
    gemma4_qkv_proj_norm_rope_kernel[core_num](
        x_c,
        input_ln_w.contiguous(),
        q_weight.contiguous(),
        q_scale.contiguous(),
        k_weight.contiguous(),
        k_scale.contiguous(),
        vw,
        vs,
        q_norm_w.contiguous(),
        k_norm_w.contiguous(),
        cos_pe.contiguous(),
        sin_pe.contiguous(),
        qo,
        ko,
        vo,
        int(heads),
        int(kv_heads),
        int(head_dim),
        bool(k_eq_v),
        int(row_tile),
        float(eps),
    )
    return qo, ko, vo


def run_gemma4_gqa_causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    q_tile: int = 128,
    core_num: int = 4,
) -> torch.Tensor:
    q_c, k_c, v_c, m_c = q.contiguous(), k.contiguous(), v.contiguous(), attn_mask.contiguous()
    heads, tokens, head_dim = q_c.shape
    o = torch.empty((tokens, heads * head_dim), dtype=torch.bfloat16, device=q_c.device) if out is None else out
    _check_same_device(q_c, k=k_c, v=v_c, attn_mask=m_c, out=o)
    ensure_brun_session()
    gemma4_gqa_causal_attn_kernel[core_num](q_c, k_c, v_c, m_c, o, int(q_tile))
    return o


def run_gemma4_o_proj_post_ln_res(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    o_weight: torch.Tensor,
    o_scale: torch.Tensor,
    post_attn_ln_w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    row_tile: Optional[int] = None,
    eps: float = GEMMA4_NORM_EPS,
    core_num: int = 4,
) -> torch.Tensor:
    a_c, r_c = attn_out.contiguous(), residual.contiguous()
    o = torch.empty_like(r_c) if out is None else out
    eff_rt = (128 if int(a_c.shape[1]) > 4096 else 256) if row_tile is None else int(row_tile)
    _check_same_device(a_c, residual=r_c, o_weight=o_weight, o_scale=o_scale, post_attn_ln_w=post_attn_ln_w, out=o)
    ensure_brun_session()
    gemma4_o_proj_post_ln_res_kernel[core_num](
        a_c,
        r_c,
        o_weight.contiguous(),
        o_scale.contiguous(),
        post_attn_ln_w.contiguous(),
        o,
        eff_rt,
        float(eps),
    )
    return o


def run_gemma4_geglu_mlp(
    x: torch.Tensor,
    pre_ff_ln_w: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_scale: torch.Tensor,
    up_weight: torch.Tensor,
    up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    post_ff_ln_w: torch.Tensor,
    layer_scalar: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    row_tile: int = 256,
    eps: float = GEMMA4_NORM_EPS,
    core_num: int = 4,
) -> torch.Tensor:
    x_c = x.contiguous()
    o = torch.empty_like(x_c) if out is None else out
    _check_same_device(
        x_c,
        pre_ff_ln_w=pre_ff_ln_w,
        gate_weight=gate_weight,
        up_weight=up_weight,
        down_weight=down_weight,
        post_ff_ln_w=post_ff_ln_w,
        layer_scalar=layer_scalar,
        out=o,
    )
    ensure_brun_session()
    gemma4_geglu_mlp_kernel[core_num](
        x_c,
        pre_ff_ln_w.contiguous(),
        gate_weight.contiguous(),
        gate_scale.contiguous(),
        up_weight.contiguous(),
        up_scale.contiguous(),
        down_weight.contiguous(),
        down_scale.contiguous(),
        post_ff_ln_w.contiguous(),
        layer_scalar.contiguous(),
        o,
        int(row_tile),
        float(eps),
    )
    return o


def run_gemma4_pack_agg_accum(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    agg_weight: torch.Tensor,
    agg_scale: torch.Tensor,
    accum_f32: torch.Tensor,
    *,
    final_ln_w: Optional[torch.Tensor] = None,
    agg_bias: Optional[torch.Tensor] = None,
    vid_in_out: Optional[torch.Tensor] = None,
    is_first: bool = False,
    row_tile: int = 256,
    eps: float = GEMMA4_NORM_EPS,
    core_num: int = 4,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    x_c = x.contiguous()
    tokens, dim = x_c.shape
    out_dim = agg_weight.shape[0]
    dev = x_c.device
    apply_fn = final_ln_w is not None
    add_bias = agg_bias is not None
    fnw = final_ln_w.contiguous() if apply_fn else torch.empty((dim,), dtype=torch.bfloat16, device=dev)
    ab = agg_bias.contiguous() if add_bias else torch.empty((out_dim,), dtype=torch.bfloat16, device=dev)
    vo = vid_in_out if vid_in_out is not None else torch.empty((tokens, out_dim), dtype=torch.bfloat16, device=dev)
    _check_same_device(
        x_c, valid_mask=valid_mask, agg_weight=agg_weight, agg_scale=agg_scale, accum_f32=accum_f32, vo=vo
    )
    ensure_brun_session()
    gemma4_pack_agg_accum_kernel[core_num](
        x_c,
        fnw,
        valid_mask.contiguous(),
        agg_weight.contiguous(),
        agg_scale.contiguous(),
        ab,
        accum_f32,
        vo,
        bool(apply_fn),
        bool(is_first),
        bool(add_bias),
        int(row_tile),
        float(eps),
    )
    return accum_f32, (vo if add_bias else None)
