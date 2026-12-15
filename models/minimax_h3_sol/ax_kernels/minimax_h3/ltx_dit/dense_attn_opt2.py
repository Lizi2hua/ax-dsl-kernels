"""LTX-2.5 22B Stage 2 Opt 2: Forward-projected ``gate_logits`` kernels.

Eliminates the 362 MB ``mod_out`` / ``gate_source_x`` DDR round-trip per attention
sublayer by projecting ``gate_logits = x_mod @ gate_logits_weight.T + gate_logits_bias``
(``[T, H]`` BF16, 2.8 MB vs 362 MB — 128x smaller) directly while ``x_tile`` is hot
in ``SHARED_OCM`` during QKV / Q projection, and consuming precomputed ``gate_logits``
in ``ltx_attn_out_post_pregate_kernel`` with distributed 4-core ``use_shocm_a=True``.

Kernels:
1. ``ltx_qkv_sol_repack_gate_kernel`` + ``run_ltx_qkv_sol_repack_gate(...)``
2. ``ltx_q_proj_norm_rope_gate_kernel`` + ``run_ltx_q_proj_gate(...)``
3. ``ltx_attn_out_pregate_kernel`` / ``ltx_attn_out_post_pregate_kernel``
   + ``run_ltx_attn_out_post_pregate(...)``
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
from .dense_attn import _shocm_prepare_proj_input
from .dense_attn import _shocm_reduce_sq
from .dense_attn import LTX_PROJ_ROW_TILE
from .dense_attn import LTX_PROJ_SHOCM_MAX_BYTES
from .dense_attn import MOD_ADAZERO
from .dense_attn import MOD_AFFINE_ONLY
from .dense_attn import MOD_NONE
from .sol_attn import _gt_mask_u16
from .sol_attn import _validate_sol_stream_context
from .sol_attn import LtxSolAttnStreamContext

LTX_GATE_WEIGHT_HOIST_MAX_BYTES = 512 * 1024
LTX_QPROJ_SHOCM_MAX_BYTES = 6 * 1024 * 1024
LTX_QPROJ_ROW_TILE = 768
LTX_OPT2_CH_TILE = 512
LTX_OPT2_OC_WAVE = 256
# Silicon-verified optimal FP8 IC tile sizes on AX8860:
# - qkv_sol_repack_gate: 640 overlaps CONV/DMA across OC=256 Q/K/V waves (-0.87s / 15s)
# - attn_out_pregate: 2048 avoids extra K-loop overhead under OC=256 + u=2 (-1.19s / 15s)
LTX_OPT2_QKV_FP8_IC_TILE = 640
LTX_OPT2_OUT_FP8_IC_TILE = 2048
LTX_OPT2_OUT_UNROLL = 2


def _can_use_opt2_oc_wave(weight, scale, scale2, oc_len: int, oc_wave: int) -> bool:
    if oc_wave <= 0 or oc_len <= oc_wave or oc_len % oc_wave != 0:
        return False
    if scale2 is not None and oc_wave % 256 != 0:
        return False
    if scale is not None and oc_wave % 128 != 0:
        return False
    return True


def _emit_gate_logits_tile(
    x_tile,
    gl_w_ocm,
    gl_w_ddr,
    gl_b,
    gate_dst,
    *,
    rows_count: int,
    local_heads: int,
    h0: int,
    h1: int,
    core_id: int,
    core_num: int,
    in_loop: bool,
    rows_idx,
    r0_static: int,
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gl_lora_s=None,
    gl_lora_hoisted=None,
    tag: str,
):
    """Project ``x_tile [rows, D]`` -> ``gate_tile [rows, local_heads]`` and store to ``gate_dst[:, h0:h1]``."""
    if gl_w_ocm is not None:
        # matmul: x_tile [rows, D] BF16 @ gl_w_ocm^T [local_heads, D] BF16 -> gate_tile [rows, local_heads] BF16.
        gate_tile = ax.dsl.matmul(x_tile, gl_w_ocm, transposed=True, output_dtype=ax.bf16)
    else:
        gate_tile = _project(x_tile, gl_w_ddr, (rows_count, local_heads))
    if gate_logits_lora_a is not None:
        ocm_add_lora_bf16(
            x_tile,
            gate_logits_lora_a,
            gate_logits_lora_b,
            gl_lora_s,
            slice(h0, h1),
            gate_tile,
            core_id=core_id,
            core_num=core_num,
            use_shocm=True,
            in_range_loop=in_loop,
            hoisted=gl_lora_hoisted,
            tag=f"gl_lora_{tag}",
        )
    # add: gate_tile [rows, local_heads] BF16 + gl_b [local_heads] BF16 -> gate_tile BF16.
    gate_tile = ax.dsl.add(gate_tile, gl_b, output_dtype=ax.bf16)
    if in_loop:
        ax.dsl.select_scatter(gate_tile, rows_idx, dim=0, r=gate_dst[:, h0:h1])
    else:
        ax.dsl.store(gate_tile, r=gate_dst[r0_static : r0_static + rows_count, h0:h1])


# ---------------------------------------------------------------------------
# 1. ltx_qkv_sol_repack_gate_kernel + run_ltx_qkv_sol_repack_gate
# ---------------------------------------------------------------------------


def _ltx_qkv_sol_repack_gate_body(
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
    gate_logits_weight,
    gate_logits_bias,
    cos_pe,
    sin_pe,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    gate_logits_out,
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
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """4-core fused QKV projection + QK RMSNorm + Split RoPE + Sol-Attn repack + forward gate_logits."""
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
    assert gate_logits_weight.shape == (heads, hidden_dim) and gate_logits_weight.dtype == ax.bf16
    assert gate_logits_bias.shape == (heads,) and gate_logits_bias.dtype == ax.bf16
    assert gate_logits_out.shape == (tokens, heads) and gate_logits_out.dtype == ax.bf16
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
    if use_shocm_in:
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
    q_w, q_s_ddr, q_s2 = slice_ltx_projection_weight_and_scales(q_weight, q_scale, staged_q_scale2, slice(c0, c1))
    k_w, k_s_ddr, k_s2 = slice_ltx_projection_weight_and_scales(k_weight, k_scale, staged_k_scale2, slice(c0, c1))
    v_w, v_s_ddr, v_s2 = slice_ltx_projection_weight_and_scales(v_weight, v_scale, staged_v_scale2, slice(c0, c1))
    q_s, q_s_ocm = maybe_hoist_ltx_fp8_scale(q_w, q_s_ddr, q_s2)
    k_s, k_s_ocm = maybe_hoist_ltx_fp8_scale(k_w, k_s_ddr, k_s2)
    v_s, v_s_ocm = maybe_hoist_ltx_fp8_scale(v_w, v_s_ddr, v_s2)

    gl_w_ddr = gate_logits_weight[h0:h1, :]
    gl_w_ocm = ax.dsl.load(gl_w_ddr) if (local_heads * hidden_dim * 2 <= LTX_GATE_WEIGHT_HOIST_MAX_BYTES) else None
    gl_b = ax.dsl.load(gate_logits_bias[h0:h1])

    q_lora_s = None if q_lora_scale is None else ax.dsl.load(q_lora_scale)
    k_lora_s = None if k_lora_scale is None else ax.dsl.load(k_lora_scale)
    v_lora_s = None if v_lora_scale is None else ax.dsl.load(v_lora_scale)
    gl_lora_s = None if gate_logits_lora_scale is None else ax.dsl.load(gate_logits_lora_scale)
    q_lora_hoisted = hoist_ocm_lora_bf16(
        q_lora_a,
        q_lora_b,
        q_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=max_tile_rows,
        use_shocm=True,
        tag="qkvg_q_lora",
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
        tag="qkvg_k_lora",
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
        tag="qkvg_v_lora",
    )
    gl_lora_hoisted = hoist_ocm_lora_bf16(
        gate_logits_lora_a,
        gate_logits_lora_b,
        gl_lora_s,
        oc_slice=slice(h0, h1),
        core_id=core_id,
        core_num=core_num,
        rows=max_tile_rows,
        use_shocm=True,
        tag="qkvg_gl_lora",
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
        gate_dst,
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
                    tag=f"qkvg_{tag}",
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

        # Forward-project gate_logits directly from SHOCM x_tile (128x smaller than mod_out).
        _emit_gate_logits_tile(
            x_tile,
            gl_w_ocm,
            gl_w_ddr,
            gl_b,
            gate_dst,
            rows_count=rows_count,
            local_heads=local_heads,
            h0=h0,
            h1=h1,
            core_id=core_id,
            core_num=core_num,
            in_loop=in_loop,
            rows_idx=rows_idx,
            r0_static=r0_static,
            gate_logits_lora_a=gate_logits_lora_a,
            gate_logits_lora_b=gate_logits_lora_b,
            gl_lora_s=gl_lora_s,
            gl_lora_hoisted=gl_lora_hoisted,
            tag=f"qkvg_{tag}",
        )

        pad_zeros = ax.dsl.zeros((block_size - rows_count, local_heads, head_dim), dtype=ax.bf16) if pad_tail else None

        use_qkv_pipe = bool(
            not pad_tail
            and q_lora_a is None
            and k_lora_a is None
            and v_lora_a is None
            and _can_use_opt2_oc_wave(q_weight, q_scale, staged_q_scale2, local_width, LTX_OPT2_OC_WAVE)
            and _can_use_opt2_oc_wave(k_weight, k_scale, staged_k_scale2, local_width, LTX_OPT2_OC_WAVE)
            and _can_use_opt2_oc_wave(v_weight, v_scale, staged_v_scale2, local_width, LTX_OPT2_OC_WAVE)
        )
        if use_qkv_pipe:
            inv_b_hl = inv_b.reshape(1, nb, 1)

            def _proj_bias_sq_wave(wt, sc_w, s2_w, bi):
                out_t = ax.dsl.create_tensor((rows_count, local_width), dtype=ax.bf16)
                part_sq = None
                for oc0 in range(0, local_width, LTX_OPT2_OC_WAVE):
                    oc1 = min(oc0 + LTX_OPT2_OC_WAVE, local_width)
                    oc_len = oc1 - oc0
                    w_sl, s_sl, s2_sl = slice_ltx_projection_weight_and_scales(
                        wt, sc_w, s2_w, slice(c0 + oc0, c0 + oc1)
                    )
                    p_oc = _project_ltx(
                        x_tile,
                        w_sl,
                        (rows_count, oc_len),
                        s_sl,
                        s2_sl,
                        fp8_oc_tile=128,
                        fp8_ic_tile=LTX_OPT2_QKV_FP8_IC_TILE,
                        scale_in_ocm=False,
                    )
                    p_b = ax.dsl.add(p_oc, bi[oc0:oc1], output_dtype=ax.bf16)
                    ax.dsl.move(p_b, r=out_t[:, oc0:oc1])
                    p_sq = ax.dsl.sum(
                        ax.dsl.mul(p_b, p_b, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32
                    )
                    part_sq = p_sq if part_sq is None else ax.dsl.add(part_sq, p_sq, output_dtype=ax.fp32)
                return out_t, part_sq

            def _finish_q_stage(q_t_raw, q_den):
                q_normed = ax.dsl.mul(
                    ax.dsl.div(q_t_raw, q_den, output_dtype=ax.bf16), q_nw, output_dtype=ax.bf16
                ).reshape(rows_count, local_heads, head_dim)
                if apply_rope:
                    q_normed = ocm_apply_split_rope(q_normed, cos_tile, sin_tile)
                q_t = ax.dsl.transpose(q_normed.reshape(nb, block_size, local_heads, head_dim), perm=(2, 0, 1, 3))
                q_scaled_t = ax.dsl.mul(q_t, scale_bf16, output_dtype=ax.bf16)
                q_bar = ax.dsl.mul(
                    ax.dsl.sum(q_t, dim=2, keepdim=False, output_dtype=ax.fp32), inv_b_hl, output_dtype=ax.fp32
                )
                if use_dynamic_st:
                    ax.dsl.dynamic_st(q_scaled_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=q_dst)
                    ax.dsl.dynamic_st(q_bar, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=qb_dst)
                else:
                    ax.dsl.select_scatter(
                        q_scaled_t.reshape(local_heads * nb, block_size, head_dim), rows_blk_u32, dim=0, r=q_dst
                    )
                    ax.dsl.select_scatter(q_bar.reshape(local_heads * nb, head_dim), rows_blk_u32, dim=0, r=qb_dst)

            def _finish_k_stage(k_t_raw, k_den):
                k_normed = ax.dsl.mul(
                    ax.dsl.div(k_t_raw, k_den, output_dtype=ax.bf16), k_nw, output_dtype=ax.bf16
                ).reshape(rows_count, local_heads, head_dim)
                if apply_rope:
                    k_normed = ocm_apply_split_rope(k_normed, cos_tile, sin_tile)
                k_t = ax.dsl.transpose(k_normed.reshape(nb, block_size, local_heads, head_dim), perm=(2, 0, 1, 3))
                kc_bf16 = ax.dsl.cast(
                    ax.dsl.mul(
                        ax.dsl.sum(k_t, dim=2, keepdim=False, output_dtype=ax.fp32), inv_b_hl, output_dtype=ax.fp32
                    ),
                    dtype=ax.bf16,
                )
                if use_dynamic_st:
                    ax.dsl.dynamic_st(k_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=k_dst)
                    ax.dsl.dynamic_st(kc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=kc_dst)
                else:
                    ax.dsl.select_scatter(
                        k_t.reshape(local_heads * nb, block_size, head_dim), rows_blk_u32, dim=0, r=k_dst
                    )
                    ax.dsl.select_scatter(kc_bf16.reshape(local_heads * nb, head_dim), rows_blk_u32, dim=0, r=kc_dst)

            # Stage 1: Q proj + sq_reduce -> issue K proj before Q RoPE/repack to overlap CONV & TENG.
            q_tile, q_part_sq = _proj_bias_sq_wave(q_weight, q_scale, staged_q_scale2, q_b)
            q_total_sq = _shocm_reduce_sq(q_part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qkvg_qsq_{tag}")
            q_denom = ax.dsl.sqrt(
                ax.dsl.add(ax.dsl.mul(q_total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            k_tile, k_part_sq = _proj_bias_sq_wave(k_weight, k_scale, staged_k_scale2, k_b)
            _finish_q_stage(q_tile, q_denom)

            # Stage 2: K sq_reduce -> issue V proj before K RoPE/repack.
            k_total_sq = _shocm_reduce_sq(k_part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qkvg_ksq_{tag}")
            k_denom = ax.dsl.sqrt(
                ax.dsl.add(ax.dsl.mul(k_total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            v_tile = ax.dsl.create_tensor((rows_count, local_width), dtype=ax.bf16)
            for oc0 in range(0, local_width, LTX_OPT2_OC_WAVE):
                oc1 = min(oc0 + LTX_OPT2_OC_WAVE, local_width)
                oc_len = oc1 - oc0
                w_sl, s_sl, s2_sl = slice_ltx_projection_weight_and_scales(
                    v_weight, v_scale, staged_v_scale2, slice(c0 + oc0, c0 + oc1)
                )
                p_oc = _project_ltx(
                    x_tile,
                    w_sl,
                    (rows_count, oc_len),
                    s_sl,
                    s2_sl,
                    fp8_oc_tile=128,
                    fp8_ic_tile=LTX_OPT2_QKV_FP8_IC_TILE,
                    scale_in_ocm=False,
                )
                ax.dsl.add(p_oc, v_b[oc0:oc1], output_dtype=ax.bf16, r=v_tile[:, oc0:oc1])
            if use_shocm_in and in_loop:
                _publish_for_readers(x_tile, core_num)
            _finish_k_stage(k_tile, k_denom)

            # Stage 3: V transpose + dim=2 sum + store.
            v_t = ax.dsl.transpose(v_tile.reshape(nb, block_size, local_heads, head_dim), perm=(2, 0, 1, 3))
            vc_bf16 = ax.dsl.cast(ax.dsl.sum(v_t, dim=2, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)
            if use_dynamic_st:
                ax.dsl.dynamic_st(v_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=v_dst)
                ax.dsl.dynamic_st(vc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=vc_dst)
            else:
                ax.dsl.select_scatter(v_t.reshape(local_heads * nb, block_size, head_dim), rows_blk_u32, dim=0, r=v_dst)
                ax.dsl.select_scatter(vc_bf16.reshape(local_heads * nb, head_dim), rows_blk_u32, dim=0, r=vc_dst)
            return

        # Stage 1: Q projection -> Full-Width Q RMSNorm -> Split RoPE -> Core/Head-Major q_blks + qbar.
        q_tile = _project_ltx(
            x_tile, q_w, (rows_count, local_width), q_s, q_s2, fp8_oc_tile=128, fp8_ic_tile=2048, scale_in_ocm=q_s_ocm
        )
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
                tag=f"qkvg_q_lora_{tag}",
            )
        q_tile = ax.dsl.add(q_tile, q_b, output_dtype=ax.bf16)
        q_part_sq = None
        for ct0 in range(0, local_width, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, local_width)
            q_sub = q_tile[:, ct0:ct1]
            p_sq = ax.dsl.sum(
                ax.dsl.mul(q_sub, q_sub, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32
            )
            q_part_sq = p_sq if q_part_sq is None else ax.dsl.add(q_part_sq, p_sq, output_dtype=ax.fp32)
        q_total_sq = _shocm_reduce_sq(q_part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qkvg_qsq_{tag}")
        q_denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(q_total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        q_normed_2d = ax.dsl.create_tensor((rows_count, local_width), ax.bf16, ax.MemoryType.OCM, name=f"qkvg_qn_{tag}")
        for ct0 in range(0, local_width, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, local_width)
            ax.dsl.mul(
                ax.dsl.div(q_tile[:, ct0:ct1], q_denom, output_dtype=ax.bf16),
                q_nw[:, ct0:ct1],
                output_dtype=ax.bf16,
                r=q_normed_2d[:, ct0:ct1],
            )
        q_normed = q_normed_2d.reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            q_normed = ocm_apply_split_rope(q_normed, cos_tile, sin_tile)
        q_blk = (
            ax.dsl.concat(q_normed, pad_zeros, dim=0).reshape(1, block_size, local_heads, head_dim)
            if pad_tail
            else q_normed.reshape(nb, block_size, local_heads, head_dim)
        )
        q_scaled_t = ax.dsl.transpose(ax.dsl.mul(q_blk, scale_bf16, output_dtype=ax.bf16), perm=(2, 0, 1, 3))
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
        k_tile = _project_ltx(
            x_tile, k_w, (rows_count, local_width), k_s, k_s2, fp8_oc_tile=128, fp8_ic_tile=2048, scale_in_ocm=k_s_ocm
        )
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
                tag=f"qkvg_kv_lora_{tag}",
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
                tag=f"qkvg_k_lora_{tag}",
            )
        k_tile = ax.dsl.add(k_tile, k_b, output_dtype=ax.bf16)
        k_part_sq = None
        for ct0 in range(0, local_width, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, local_width)
            k_sub = k_tile[:, ct0:ct1]
            p_sq = ax.dsl.sum(
                ax.dsl.mul(k_sub, k_sub, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32
            )
            k_part_sq = p_sq if k_part_sq is None else ax.dsl.add(k_part_sq, p_sq, output_dtype=ax.fp32)
        k_total_sq = _shocm_reduce_sq(k_part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qkvg_ksq_{tag}")
        k_denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(k_total_sq, inv_w, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        k_normed_2d = ax.dsl.create_tensor((rows_count, local_width), ax.bf16, ax.MemoryType.OCM, name=f"qkvg_kn_{tag}")
        for ct0 in range(0, local_width, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, local_width)
            ax.dsl.mul(
                ax.dsl.div(k_tile[:, ct0:ct1], k_denom, output_dtype=ax.bf16),
                k_nw[:, ct0:ct1],
                output_dtype=ax.bf16,
                r=k_normed_2d[:, ct0:ct1],
            )
        k_normed = k_normed_2d.reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            k_normed = ocm_apply_split_rope(k_normed, cos_tile, sin_tile)
        k_blk = (
            ax.dsl.concat(k_normed, pad_zeros, dim=0).reshape(1, block_size, local_heads, head_dim)
            if pad_tail
            else k_normed.reshape(nb, block_size, local_heads, head_dim)
        )
        k_t = ax.dsl.transpose(k_blk, perm=(2, 0, 1, 3))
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
        v_tile = _project_ltx(
            x_tile, v_w, (rows_count, local_width), v_s, v_s2, fp8_oc_tile=128, fp8_ic_tile=2048, scale_in_ocm=v_s_ocm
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
                tag=f"qkvg_v_lora_{tag}",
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
        v_t = ax.dsl.transpose(v_blk, perm=(2, 0, 1, 3))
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
                (rows_count, hidden_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qkvg_{tag}_in"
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
                    clean_mask = ax.dsl.from_numpy(clean_mask_np, prefix=f"qkvg_cm_{tag}")
                    noisy_mask = ax.dsl.from_numpy(1.0 - clean_mask_np, prefix=f"qkvg_nm_{tag}")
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
            prefix=f"qkvg_sr_{tag}",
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
            gate_dst=gate_logits_out,
            clean_mask=clean_mask,
            noisy_mask=noisy_mask,
            pad_tail=pad_tail,
            tag=tag,
        )

    # Static clean-prefix block split: emit the small clean prefix [0..clean_blocks) statically so
    # the main ax.dsl.range loop over noisy blocks executes with ZERO dynamic clean_mask / FP32 blend!
    if has_clean_prefix and sub_blocks > 0:
        clean_blocks = min(full_blocks, (int(clean_prefix_len) + block_size - 1) // block_size)
        for cb0 in range(0, clean_blocks, sub_blocks):
            cb1 = min(cb0 + sub_blocks, clean_blocks)
            _static_load_and_emit(cb0 * block_size, cb1 * block_size, cb0, cb1 - cb0, False, f"cl_{cb0}")
        start_blk = clean_blocks
    else:
        start_blk = 0

    rem_full_blocks = full_blocks - start_blk
    full_tiles = (rem_full_blocks // sub_blocks) if sub_blocks > 0 else 0
    rem_blocks = rem_full_blocks - full_tiles * sub_blocks

    if full_tiles == 1:
        b0 = start_blk
        _static_load_and_emit(b0 * block_size, (b0 + sub_blocks) * block_size, b0, sub_blocks, False, "f1")
    elif full_tiles > 1:
        sub_tokens = sub_blocks * block_size
        use_dyn_st = sub_blocks >= 2
        sub_blk_lane_u32 = ax.dsl.from_numpy(np.arange(sub_blocks, dtype=np.uint32), prefix="qkvg_sbl")
        sub_blk_stride_i32 = _ltx_scalar_i32(sub_blocks, "qkvg_sbs")
        sub_blk_off_i32 = _ltx_scalar_i32(start_blk, "qkvg_sbo")
        sub_nb_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=sub_blocks)
        head_base_u32 = (
            None
            if use_dyn_st
            else ax.dsl.from_numpy(np.arange(local_heads, dtype=np.uint32) * capacity_blocks, prefix="qkvg_hb")
        )
        t_idx = _ltx_scalar_i32(0, "qkvg_ti")
        t_zero = _ltx_scalar_i32(0, "qkvg_tz")
        t_stop = _ltx_scalar_i32(full_tiles, "qkvg_ts")
        t_step = _ltx_scalar_i32(1, "qkvg_tst")

        def tile_body_gate(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c, gate_c):
            rows = _ltx_range_indices(
                tile_i, start_offset=start_blk * block_size, tile_size=sub_tokens, prefix="qkvg_r"
            )
            b0_u32 = ax.dsl.cast(
                ax.dsl.add(
                    ax.dsl.mul(tile_i, sub_blk_stride_i32, output_dtype=ax.int32),
                    sub_blk_off_i32,
                    output_dtype=ax.int32,
                ),
                dtype=ax.uint32,
            )
            inv_b = ax.dsl.index_select(
                inv_blens, ax.dsl.add(sub_blk_lane_u32, b0_u32, output_dtype=ax.uint32), dim=0
            ).reshape(sub_blocks, 1, 1)
            if use_shocm_in and mod_mode == MOD_NONE:
                x_tile = ax.dsl.create_tensor(
                    (sub_tokens, hidden_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="qkvg_loop_in"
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
                gate_dst=gate_c,
                clean_mask=None,
                noisy_mask=None,
                pad_tail=False,
                tag="loop",
            )
            return q_c, k_c, v_c, qb_c, kc_c, vc_c, gate_c

        if use_dyn_st:
            ax.dsl.range(
                t_idx,
                t_zero,
                t_stop,
                t_step,
                tile_body_gate,
                q_core,
                k_core,
                v_core,
                qbar_core,
                kc_core,
                vc_core,
                gate_logits_out,
            )
        else:
            ax.dsl.range(
                t_idx,
                t_zero,
                t_stop,
                t_step,
                tile_body_gate,
                q_core_flat,
                k_core_flat,
                v_core_flat,
                qbar_core_flat,
                kc_core_flat,
                vc_core_flat,
                gate_logits_out,
            )

    if rem_blocks > 0:
        b0 = start_blk + full_tiles * sub_blocks
        _static_load_and_emit(b0 * block_size, full_tokens, b0, rem_blocks, False, "rem")

    if partial_tokens > 0:
        _static_load_and_emit(full_tokens, tokens, full_blocks, 1, True, "tail")


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QKV_SOL_REPACK_GATE_DUMP_PATH", "/tmp/minimax_h3_ltx_qkv_sol_repack_gate"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_qkv_sol_repack_gate_kernel(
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
    gate_logits_weight,
    gate_logits_bias,
    cos_pe,
    sin_pe,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    gate_logits_out,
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
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """4-core fused QKV projection + Sol-Attn repack + forward-projected ``gate_logits_out``."""
    _ltx_qkv_sol_repack_gate_body(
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
        gate_logits_weight,
        gate_logits_bias,
        cos_pe,
        sin_pe,
        block_lengths,
        q_blks,
        k_blks,
        v_blks,
        qbar,
        kc,
        vc,
        gate_logits_out,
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
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
        k_lora_a=k_lora_a,
        k_lora_b=k_lora_b,
        k_lora_scale=k_lora_scale,
        v_lora_a=v_lora_a,
        v_lora_b=v_lora_b,
        v_lora_scale=v_lora_scale,
        gate_logits_lora_a=gate_logits_lora_a,
        gate_logits_lora_b=gate_logits_lora_b,
        gate_logits_lora_scale=gate_logits_lora_scale,
        clean_prefix_len=clean_prefix_len,
        clean_scale=clean_scale,
        clean_shift=clean_shift,
    )
    return q_blks, k_blks, v_blks, qbar, kc, vc, gate_logits_out


def run_ltx_qkv_sol_repack_gate(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor,
    k_norm_weight: torch.Tensor,
    v_weight: torch.Tensor,
    v_bias: torch.Tensor,
    gate_logits_weight: torch.Tensor,
    gate_logits_bias: torch.Tensor,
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
    gate_logits_lora: Optional[Bf16LoRAWeight] = None,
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
    gate_logits_out: Optional[torch.Tensor] = None,
) -> tuple[LtxSolAttnStreamContext, torch.Tensor]:
    """Launch fused QKV projection + Sol-Attn repack + forward-projected ``gate_logits_out``."""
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
    glw_c, glb_c = gate_logits_weight.contiguous(), gate_logits_bias.contiguous()
    _require_bf16("q_bias", qb_c, (inner_dim,))
    _require_bf16("q_norm_weight", qnw_c, (inner_dim,))
    _require_bf16("k_bias", kb_c, (inner_dim,))
    _require_bf16("k_norm_weight", knw_c, (inner_dim,))
    _require_bf16("v_bias", vb_c, (inner_dim,))
    _require_bf16("gate_logits_weight", glw_c, (heads, hidden_dim))
    _require_bf16("gate_logits_bias", glb_c, (heads,))
    q_la, q_lb, q_ls = validate_bf16_lora_weight("q_lora", q_lora, (inner_dim, hidden_dim), device=x_c.device)
    k_la, k_lb, k_ls = validate_bf16_lora_weight("k_lora", k_lora, (inner_dim, hidden_dim), device=x_c.device)
    v_la, v_lb, v_ls = validate_bf16_lora_weight("v_lora", v_lora, (inner_dim, hidden_dim), device=x_c.device)
    gl_la, gl_lb, gl_ls = validate_bf16_lora_weight(
        "gate_logits_lora", gate_logits_lora, (heads, hidden_dim), device=x_c.device
    )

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

    gl_out = (
        torch.empty((tokens, heads), dtype=torch.bfloat16, device=x_c.device)
        if gate_logits_out is None
        else gate_logits_out
    )
    _require_bf16("gate_logits_out", gl_out, (tokens, heads))
    if not gl_out.is_contiguous():
        raise ValueError("gate_logits_out must be contiguous")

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
        gate_logits_weight=glw_c,
        gate_logits_bias=glb_c,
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
        gate_logits_lora_a=gl_la,
        gate_logits_lora_b=gl_lb,
        gate_logits_lora_scale=gl_ls,
        q_blks=sol_ctx.q_blks,
        gate_logits_out=gl_out,
    )

    block_size = sol_ctx.block_size
    full_blocks = tokens // block_size
    max_shocm_rows = max(block_size, LTX_PROJ_SHOCM_MAX_BYTES // max(hidden_dim * 2, 1))
    cap_rows = max_shocm_rows if (core_num > 1 and hidden_dim % core_num == 0) else min(256, max_shocm_rows)
    max_blocks = max(1, min(int(row_tile), int(cap_rows)) // block_size)
    sub_blocks = min(full_blocks, max_blocks) if full_blocks > 0 else 0

    ensure_brun_session()
    ltx_qkv_sol_repack_gate_kernel[core_num](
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
        glw_c,
        glb_c,
        cos_c,
        sin_c,
        sol_ctx.block_lengths,
        sol_ctx.q_blks,
        sol_ctx.k_blks,
        sol_ctx.v_blks,
        sol_ctx.qbar,
        sol_ctx.kc,
        sol_ctx.vc,
        gl_out,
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
        gl_la,
        gl_lb,
        gl_ls,
        eff_clean_prefix_len,
        cs_c,
        csh_c,
    )
    return sol_ctx, gl_out


# ---------------------------------------------------------------------------
# 2. ltx_q_proj_norm_rope_gate_kernel + run_ltx_q_proj_gate
# ---------------------------------------------------------------------------


def _ltx_q_proj_norm_rope_gate_body(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    gate_logits_weight,
    gate_logits_bias,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    gate_logits_out,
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
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """4-core Q projection (+ optional AdaZero/affine, clean_prefix_len, RMSNorm, Split RoPE) + forward gate_logits."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, query_dim = x.shape
    inner_dim = heads * head_dim
    assert x.dtype == ax.bf16 and q_out.dtype == ax.bf16 and sq_workspace.dtype == ax.fp32
    assert q_weight.shape[0] == inner_dim and q_bias.shape == (inner_dim,)
    assert q_norm_weight.shape == (inner_dim,)
    assert gate_logits_weight.shape == (heads, query_dim) and gate_logits_weight.dtype == ax.bf16
    assert gate_logits_bias.shape == (heads,) and gate_logits_bias.dtype == ax.bf16
    assert gate_logits_out.shape == (tokens, heads) and gate_logits_out.dtype == ax.bf16
    assert sq_workspace.shape == (core_num, tokens, 1)
    assert q_out.shape == (tokens, heads, head_dim)
    assert heads % core_num == 0

    shocm_cap_bytes = (
        LTX_QPROJ_SHOCM_MAX_BYTES if (q_lora_a is None and gate_logits_lora_a is None) else LTX_PROJ_SHOCM_MAX_BYTES
    )
    use_shocm_in = bool(core_num > 1 and query_dim % core_num == 0 and row_tile * query_dim * 2 <= shocm_cap_bytes)
    if use_shocm_in:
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
    q_w, q_s_ddr, q_s2 = slice_ltx_projection_weight_and_scales(q_weight, q_scale, staged_q_scale2, slice(c0, c1))
    q_s, q_s_ocm = maybe_hoist_ltx_fp8_scale(q_w, q_s_ddr, q_s2)
    gl_w_ddr = gate_logits_weight[h0:h1, :]
    gl_w_ocm = ax.dsl.load(gl_w_ddr) if (local_heads * query_dim * 2 <= LTX_GATE_WEIGHT_HOIST_MAX_BYTES) else None
    gl_b = ax.dsl.load(gate_logits_bias[h0:h1])

    q_lora_s = None if q_lora_scale is None else ax.dsl.load(q_lora_scale)
    gl_lora_s = None if gate_logits_lora_scale is None else ax.dsl.load(gate_logits_lora_scale)
    q_lora_hoisted = hoist_ocm_lora_bf16(
        q_lora_a,
        q_lora_b,
        q_lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="qg_lora",
    )
    gl_lora_hoisted = hoist_ocm_lora_bf16(
        gate_logits_lora_a,
        gate_logits_lora_b,
        gl_lora_s,
        oc_slice=slice(h0, h1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="qg_gl_lora",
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

    full_tiles, tail_rows = divmod(tokens, row_tile)
    inv_w = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(inner_dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))

    def _fused_q_gate_tile(
        x_tile,
        s_tile,
        sh_tile,
        cos_tile,
        sin_tile,
        rows_idx,
        r0_static: int,
        rows_count: int,
        gate_dst,
        clean_mask=None,
        noisy_mask=None,
    ):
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
                    tag=f"qg_{tag_sfx}",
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

        # Forward-project gate_logits directly from SHOCM x_tile.
        _emit_gate_logits_tile(
            x_tile,
            gl_w_ocm,
            gl_w_ddr,
            gl_b,
            gate_dst,
            rows_count=rows_count,
            local_heads=local_heads,
            h0=h0,
            h1=h1,
            core_id=core_id,
            core_num=core_num,
            in_loop=in_loop,
            rows_idx=rows_idx,
            r0_static=r0_static,
            gate_logits_lora_a=gate_logits_lora_a,
            gate_logits_lora_b=gate_logits_lora_b,
            gl_lora_s=gl_lora_s,
            gl_lora_hoisted=gl_lora_hoisted,
            tag=f"qg_{tag_sfx}",
        )

        q_tile = _project_ltx(
            x_tile, q_w, (rows_count, local_width), q_s, q_s2, fp8_oc_tile=128, fp8_ic_tile=4096, scale_in_ocm=q_s_ocm
        )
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
                tag=f"qg_lora_{tag_sfx}",
            )
        if use_shocm_in and in_loop:
            # Release fence prevents WAR overwrite of shared x_tile on the next loop iteration.
            _publish_for_readers(x_tile, core_num)
        q_tile = ax.dsl.add(q_tile, q_b, output_dtype=ax.bf16)
        # Channel-tiled sum-of-squares and normalization keep peak OCM safe at row_tile=768.
        part_sq = None
        for ct0 in range(0, local_width, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, local_width)
            q_sub = q_tile[:, ct0:ct1]
            p_sq = ax.dsl.sum(
                ax.dsl.mul(q_sub, q_sub, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32
            )
            part_sq = p_sq if part_sq is None else ax.dsl.add(part_sq, p_sq, output_dtype=ax.fp32)
        total_sq = _shocm_reduce_sq(part_sq, core_id, core_num, in_range_loop=in_loop, tag=f"qg_nsq_{tag_sfx}")
        mean_sq = ax.dsl.mul(total_sq, inv_w, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
        q_normed_2d = ax.dsl.create_tensor(
            (rows_count, local_width), ax.bf16, ax.MemoryType.OCM, name=f"qg_out_{tag_sfx}"
        )
        for ct0 in range(0, local_width, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, local_width)
            qn_sub = ax.dsl.div(q_tile[:, ct0:ct1], denom, output_dtype=ax.bf16)
            ax.dsl.mul(qn_sub, q_nw[:, ct0:ct1], output_dtype=ax.bf16, r=q_normed_2d[:, ct0:ct1])
        q_normed = q_normed_2d.reshape(rows_count, local_heads, head_dim)
        if apply_rope:
            q_normed = ocm_apply_split_rope(q_normed, cos_tile, sin_tile)
        return q_normed

    # Static clean-prefix tiles [0 : clean_prefix_len] -> zero dynamic mask inside noisy ax.dsl.range!
    noisy_start = 0
    if has_clean_prefix:
        eff_clean = min(int(clean_prefix_len), int(tokens))
        for c_off in range(0, eff_clean, row_tile):
            c_end = min(c_off + row_tile, eff_clean)
            rc = c_end - c_off
            x_tile = ax.dsl.load(x[c_off:c_end, d0:d1]) if use_shocm_in else ax.dsl.load(x[c_off:c_end, :])
            cos_tile = ax.dsl.load(cos_pe[c_off:c_end, h0:h1, :]) if apply_rope else None
            sin_tile = ax.dsl.load(sin_pe[c_off:c_end, h0:h1, :]) if apply_rope else None
            q_normed = _fused_q_gate_tile(
                x_tile,
                cscale_const,
                cshift_const,
                cos_tile,
                sin_tile,
                None,
                c_off,
                rc,
                gate_logits_out,
            )
            ax.dsl.store(q_normed, r=q_out[c_off:c_end, h0:h1, :])
        noisy_start = eff_clean

    noisy_tokens = tokens - noisy_start
    full_tiles, tail_rows = divmod(noisy_tokens, row_tile)

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "qgp1_idx")
        start1 = _ltx_scalar_i32(0, "qgp1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "qgp1_stop")
        step1 = _ltx_scalar_i32(1, "qgp1_step")

        def p1_body_gate(tile_idx, q_out_c, gate_c):
            rows = _ltx_range_indices(tile_idx, start_offset=noisy_start, tile_size=row_tile, prefix="qgp1")
            if use_shocm_in and mod_mode == MOD_NONE:
                x_tile = ax.dsl.create_tensor(
                    (row_tile, query_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="qg_loop_in"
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
            cos_tile = ax.dsl.index_select(cos_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            sin_tile = ax.dsl.index_select(sin_pe[:, h0:h1, :], rows, dim=0) if apply_rope else None
            q_normed = _fused_q_gate_tile(
                x_tile,
                s_tile,
                sh_tile,
                cos_tile,
                sin_tile,
                rows,
                0,
                row_tile,
                gate_c,
            )
            ax.dsl.select_scatter(q_normed, rows, dim=0, r=q_out_c[:, h0:h1, :])
            return q_out_c, gate_c

        ax.dsl.range(idx1, start1, stop1, step1, p1_body_gate, q_out, gate_logits_out)

    if tail_rows > 0:
        r0 = noisy_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        if use_shocm_in and mod_mode == MOD_NONE:
            x_tile = ax.dsl.create_tensor((tail_rows, query_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="qg_tail_in")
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
        q_normed = _fused_q_gate_tile(
            x_tile,
            s_tile,
            sh_tile,
            cos_tile,
            sin_tile,
            None,
            r0,
            tail_rows,
            gate_logits_out,
        )
        ax.dsl.store(q_normed, r=q_out[r0:r1, h0:h1, :])


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_QPROJ_GATE_DUMP_PATH", "/tmp/minimax_h3_ltx_qproj_gate"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_q_proj_norm_rope_gate_kernel(
    x,
    scale,
    shift,
    q_weight,
    q_bias,
    q_norm_weight,
    gate_logits_weight,
    gate_logits_bias,
    cos_pe,
    sin_pe,
    sq_workspace,
    q_out,
    gate_logits_out,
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
    gate_logits_lora_a=None,
    gate_logits_lora_b=None,
    gate_logits_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
):
    """4-core Q projection + RMSNorm + optional Split RoPE + forward-projected ``gate_logits_out``."""
    _ltx_q_proj_norm_rope_gate_body(
        x,
        scale,
        shift,
        q_weight,
        q_bias,
        q_norm_weight,
        gate_logits_weight,
        gate_logits_bias,
        cos_pe,
        sin_pe,
        sq_workspace,
        q_out,
        gate_logits_out,
        heads,
        head_dim,
        row_tile,
        mod_mode,
        per_token_mod,
        apply_rope,
        eps,
        q_scale=q_scale,
        q_scale2=q_scale2,
        q_lora_a=q_lora_a,
        q_lora_b=q_lora_b,
        q_lora_scale=q_lora_scale,
        gate_logits_lora_a=gate_logits_lora_a,
        gate_logits_lora_b=gate_logits_lora_b,
        gate_logits_lora_scale=gate_logits_lora_scale,
        clean_prefix_len=clean_prefix_len,
        clean_scale=clean_scale,
        clean_shift=clean_shift,
    )
    return q_out, gate_logits_out


def run_ltx_q_proj_gate(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor,
    q_norm_weight: torch.Tensor,
    gate_logits_weight: torch.Tensor,
    gate_logits_bias: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    q_scale: Optional[torch.Tensor] = None,
    q_scale2: Optional[torch.Tensor] = None,
    q_lora: Optional[Bf16LoRAWeight] = None,
    gate_logits_lora: Optional[Bf16LoRAWeight] = None,
    scale: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    clean_scale: Optional[torch.Tensor] = None,
    clean_shift: Optional[torch.Tensor] = None,
    clean_prefix_len: int = 0,
    affine_only_mod: bool = False,
    cos_pe: Optional[torch.Tensor] = None,
    sin_pe: Optional[torch.Tensor] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: Optional[int] = None,
    sq_workspace: Optional[torch.Tensor] = None,
    q_out: Optional[torch.Tensor] = None,
    gate_logits_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch LTX Q projection + Full-Width Q RMSNorm + optional Split RoPE + forward ``gate_logits_out``."""
    if core_num <= 0 or eps <= 0 or (row_tile is not None and row_tile <= 0):
        raise ValueError("core_num, eps, and row_tile must be positive")
    if clean_prefix_len < 0:
        raise ValueError(f"clean_prefix_len must be non-negative, got {clean_prefix_len}")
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
    glw_c, glb_c = gate_logits_weight.contiguous(), gate_logits_bias.contiguous()
    _require_bf16("q_bias", qb_c, (inner_dim,))
    _require_bf16("q_norm_weight", qnw_c, (inner_dim,))
    _require_bf16("gate_logits_weight", glw_c, (heads, query_dim))
    _require_bf16("gate_logits_bias", glb_c, (heads,))
    q_la, q_lb, q_ls = validate_bf16_lora_weight("q_lora", q_lora, (inner_dim, query_dim), device=x_c.device)
    gl_la, gl_lb, gl_ls = validate_bf16_lora_weight(
        "gate_logits_lora", gate_logits_lora, (heads, query_dim), device=x_c.device
    )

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

    eff_clean_prefix_len = min(int(clean_prefix_len), int(tokens))
    if eff_clean_prefix_len > 0:
        if mod_mode == MOD_NONE or per_token_mod:
            raise ValueError("clean_prefix_len > 0 requires non-per-token scale and shift")
        if clean_scale is None or clean_shift is None:
            raise ValueError("clean_scale and clean_shift must both be provided when clean_prefix_len > 0")
        cs_c = clean_scale.reshape(-1, query_dim).contiguous()
        csh_c = clean_shift.reshape(-1, query_dim).contiguous()
        _require_bf16("clean_scale", cs_c, (1, query_dim))
        _require_bf16("clean_shift", csh_c, (1, query_dim))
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

    sq_ws = (
        torch.empty((core_num, tokens, 1), dtype=torch.float32, device=x_c.device)
        if sq_workspace is None
        else sq_workspace
    )
    out = torch.empty((tokens, heads, head_dim), dtype=torch.bfloat16, device=x_c.device) if q_out is None else q_out
    _require_bf16("q_out", out, (tokens, heads, head_dim))
    gl_out = (
        torch.empty((tokens, heads), dtype=torch.bfloat16, device=x_c.device)
        if gate_logits_out is None
        else gate_logits_out
    )
    _require_bf16("gate_logits_out", gl_out, (tokens, heads))
    if not gl_out.is_contiguous():
        raise ValueError("gate_logits_out must be contiguous")

    _check_same_device(
        x_c,
        q_weight=qw_c,
        q_scale=qs_c,
        q_scale2=qs2_c,
        q_bias=qb_c,
        q_norm_weight=qnw_c,
        gate_logits_weight=glw_c,
        gate_logits_bias=glb_c,
        q_lora_a=q_la,
        q_lora_b=q_lb,
        q_lora_scale=q_ls,
        gate_logits_lora_a=gl_la,
        gate_logits_lora_b=gl_lb,
        gate_logits_lora_scale=gl_ls,
        clean_scale=cs_c,
        clean_shift=csh_c,
        sq_workspace=sq_ws,
        q_out=out,
        gate_logits_out=gl_out,
    )
    ensure_brun_session()
    shocm_cap_bytes = LTX_QPROJ_SHOCM_MAX_BYTES if (q_la is None and gl_la is None) else LTX_PROJ_SHOCM_MAX_BYTES
    max_shocm_rows = max(1, shocm_cap_bytes // max(query_dim * 2, 1))
    cap_rows = max_shocm_rows if (core_num > 1 and query_dim % core_num == 0) else min(256, max_shocm_rows)
    if row_tile is None:
        req_rt = (
            LTX_QPROJ_ROW_TILE
            if (q_la is None and gl_la is None and qs_c is not None and tokens >= LTX_QPROJ_ROW_TILE)
            else LTX_PROJ_ROW_TILE
        )
    else:
        req_rt = int(row_tile)
    eff_row_tile = min(req_rt, int(cap_rows), int(tokens))
    ltx_q_proj_norm_rope_gate_kernel[core_num](
        x_c,
        s_c,
        sh_c,
        qw_c,
        qb_c,
        qnw_c,
        glw_c,
        glb_c,
        cos_c,
        sin_c,
        sq_ws,
        out,
        gl_out,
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
        gl_la,
        gl_lb,
        gl_ls,
        eff_clean_prefix_len,
        cs_c,
        csh_c,
    )
    return out, gl_out


# ---------------------------------------------------------------------------
# 3. ltx_attn_out_pregate_kernel / ltx_attn_out_post_pregate_kernel
#    + run_ltx_attn_out_post_pregate
# ---------------------------------------------------------------------------


def _ltx_attn_out_post_pregate_body(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits,
    sq_workspace,
    x_out,
    x_normed_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    emit_post_sa_norm,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    clean_prefix_len=0,
    clean_gate=None,
):
    """4-core Attention output projection with precomputed ``gate_logits [T, H]`` + ``use_shocm_a=True``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tokens, h_in, d_in = attn_out.shape
    inner_dim = heads * head_dim
    query_dim = residual_x.shape[1]
    assert h_in == heads and d_in == head_dim
    assert gate_logits.shape == (tokens, heads) and gate_logits.dtype == ax.bf16
    assert out_weight.shape[0] == query_dim and out_bias.shape == (query_dim,)
    assert x_out.shape == (tokens, query_dim)
    assert query_dim % core_num == 0

    dim_per_core = query_dim // core_num
    d0 = core_id * dim_per_core
    d1 = d0 + dim_per_core
    staged_out_scale2 = None if out_scale2 is None else ax.dsl.load(out_scale2)
    out_w, out_s_ddr, out_s2 = slice_ltx_projection_weight_and_scales(
        out_weight, out_scale, staged_out_scale2, slice(d0, d1)
    )
    out_s, out_s_ocm = maybe_hoist_ltx_fp8_scale(out_w, out_s_ddr, out_s2)
    out_lora_s = None if out_lora_scale is None else ax.dsl.load(out_lora_scale)
    out_lora_hoisted = hoist_ocm_lora_bf16(
        out_lora_a,
        out_lora_b,
        out_lora_s,
        oc_slice=slice(d0, d1),
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        use_shocm=True,
        tag="aopg_out_lora",
    )
    out_b = ax.dsl.load(out_bias[d0:d1])
    gate_const = None if (not has_residual_gate or per_token_gate) else ax.dsl.load(gate[:, d0:d1])
    has_clean_prefix = bool(
        clean_prefix_len > 0 and has_residual_gate and not per_token_gate and clean_gate is not None
    )
    cgate_const = ax.dsl.load(clean_gate[:, d0:d1]) if has_clean_prefix else None
    two_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=2.0)

    attn_2d = attn_out.reshape(tokens, inner_dim)
    # Distributed 4-core SHOCM staging + per-head gating is now enabled with precomputed gate_logits!
    use_shocm_a = bool(core_num > 1 and heads % core_num == 0 and row_tile * inner_dim * 2 <= LTX_PROJ_SHOCM_MAX_BYTES)
    local_heads = heads // core_num if use_shocm_a else heads
    h0 = core_id * local_heads if use_shocm_a else 0
    h1 = h0 + local_heads
    a_per_core = local_heads * head_dim
    a0 = h0 * head_dim
    a1 = h1 * head_dim

    def _prepare_gated_a_tile(a_local, gl_local, rows_count: int, *, tag: str):
        # sigmoid/mul: gl_local [rows, H_loc] BF16 -> head_g [rows, H_loc, 1] BF16.
        sig = ax.dsl.sigmoid(gl_local, output_dtype=ax.fp32)
        head_g = ax.dsl.mul(sig, two_f32, output_dtype=ax.bf16).reshape(rows_count, local_heads, 1)
        a_gated = ax.dsl.mul(a_local.reshape(rows_count, local_heads, head_dim), head_g, output_dtype=ax.bf16).reshape(
            rows_count, a_per_core
        )
        if use_shocm_a:
            a_sh = ax.dsl.create_tensor((rows_count, inner_dim), ax.bf16, ax.MemoryType.SHARED_OCM, name=tag)
            ax.dsl.move(a_gated, r=a_sh[:, a0:a1])
            _publish_for_readers(a_sh, core_num)
            return a_sh
        return a_gated

    def _phase1_tile(a_tile, g_tile, res_tile, rows_count: int, *, in_range_loop: bool, tag: str):
        proj = _project_ltx(
            a_tile,
            out_w,
            (rows_count, dim_per_core),
            out_s,
            out_s2,
            fp8_oc_tile=128,
            fp8_ic_tile=2048,
            scale_in_ocm=out_s_ocm,
        )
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
                tag=f"aopg_out_lora_{tag}",
            )
        if use_shocm_a and in_range_loop:
            _publish_for_readers(a_tile, core_num)
        proj = ax.dsl.add(proj, out_b, output_dtype=ax.bf16)
        updated = ax.dsl.create_tensor((rows_count, dim_per_core), ax.bf16, ax.MemoryType.OCM, name=f"aopg_u_{tag}")
        for ct0 in range(0, dim_per_core, LTX_OPT2_CH_TILE):
            ct1 = min(ct0 + LTX_OPT2_CH_TILE, dim_per_core)
            delta = (
                ax.dsl.mul(proj[:, ct0:ct1], g_tile[:, ct0:ct1], output_dtype=ax.fp32)
                if has_residual_gate
                else ax.dsl.cast(proj[:, ct0:ct1], dtype=ax.fp32)
            )
            ax.dsl.add(res_tile[:, ct0:ct1], delta, output_dtype=ax.bf16, r=updated[:, ct0:ct1])
        if emit_post_sa_norm:
            part_sq = None
            for ct0 in range(0, dim_per_core, LTX_OPT2_CH_TILE):
                ct1 = min(ct0 + LTX_OPT2_CH_TILE, dim_per_core)
                u_sub = updated[:, ct0:ct1]
                p_sq = ax.dsl.sum(
                    ax.dsl.mul(u_sub, u_sub, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32
                )
                part_sq = p_sq if part_sq is None else ax.dsl.add(part_sq, p_sq, output_dtype=ax.fp32)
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

    def _load_gated_a_loop(rows):
        a_local = (
            ax.dsl.index_select(attn_2d[:, a0:a1], rows, dim=0)
            if use_shocm_a
            else ax.dsl.index_select(attn_2d, rows, dim=0)
        )
        gl_local = (
            ax.dsl.index_select(gate_logits[:, h0:h1], rows, dim=0)
            if use_shocm_a
            else ax.dsl.index_select(gate_logits, rows, dim=0)
        )
        return _prepare_gated_a_tile(a_local, gl_local, row_tile, tag="aopg_loop_a")

    # 1. Static clean-prefix tiles [0 : clean_prefix_len] using cgate_const.
    noisy_start = 0
    if has_clean_prefix:
        eff_clean = min(int(clean_prefix_len), int(tokens))
        for c_off in range(0, eff_clean, row_tile):
            c_end = min(c_off + row_tile, eff_clean)
            rc = c_end - c_off
            a_local = ax.dsl.load(attn_2d[c_off:c_end, a0:a1]) if use_shocm_a else ax.dsl.load(attn_2d[c_off:c_end, :])
            gl_local = (
                ax.dsl.load(gate_logits[c_off:c_end, h0:h1])
                if use_shocm_a
                else ax.dsl.load(gate_logits[c_off:c_end, :])
            )
            a_tile = _prepare_gated_a_tile(a_local, gl_local, rc, tag=f"aopg_c{c_off}_a")
            res_tile = ax.dsl.load(residual_x[c_off:c_end, d0:d1])
            updated, part_sq = _phase1_tile(a_tile, cgate_const, res_tile, rc, in_range_loop=False, tag=f"c{c_off}")
            ax.dsl.store(updated, r=x_out[c_off:c_end, d0:d1])
            if emit_post_sa_norm:
                normed = _norm_updated_tile(updated, part_sq, in_range_loop=False, tag=f"aopg_nsq_c{c_off}")
                ax.dsl.store(normed, r=x_normed_out[c_off:c_end, d0:d1])
        noisy_start = eff_clean

    noisy_tokens = tokens - noisy_start
    full_tiles, tail_rows = divmod(noisy_tokens, row_tile)

    if full_tiles > 0:
        idx1 = _ltx_scalar_i32(0, "aopg_idx")
        start1 = _ltx_scalar_i32(0, "aopg_start")
        stop1 = _ltx_scalar_i32(full_tiles, "aopg_stop")
        step1 = _ltx_scalar_i32(1, "aopg_step")

        if emit_post_sa_norm:

            def p1_body_norm(tile_idx, x_out_c, x_normed_out_c):
                rows = _ltx_range_indices(tile_idx, start_offset=noisy_start, tile_size=row_tile, prefix="aopgn")
                a_tile = _load_gated_a_loop(rows)
                g_tile = (
                    ax.dsl.index_select(gate[:, d0:d1], rows, dim=0)
                    if (has_residual_gate and per_token_gate)
                    else gate_const
                )
                res_tile = ax.dsl.index_select(residual_x[:, d0:d1], rows, dim=0)
                updated, part_sq = _phase1_tile(a_tile, g_tile, res_tile, row_tile, in_range_loop=True, tag="loop")
                ax.dsl.select_scatter(updated, rows, dim=0, r=x_out_c[:, d0:d1])
                normed = _norm_updated_tile(updated, part_sq, in_range_loop=True, tag="aopg_nsq_loop")
                ax.dsl.select_scatter(normed, rows, dim=0, r=x_normed_out_c[:, d0:d1])
                return x_out_c, x_normed_out_c

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_norm, x_out, x_normed_out)
        else:
            use_ao_wave = bool(
                out_lora_a is None
                and _can_use_opt2_oc_wave(out_weight, out_scale, staged_out_scale2, dim_per_core, LTX_OPT2_OC_WAVE)
            )
            ao_unroll = LTX_OPT2_OUT_UNROLL if (full_tiles >= 2 and use_ao_wave) else 1

            def p1_body_plain(tile_idx, x_out_c):
                rows = _ltx_range_indices(tile_idx, start_offset=noisy_start, tile_size=row_tile, prefix="aopgp")
                a_tile = _load_gated_a_loop(rows)
                g_tile = (
                    ax.dsl.index_select(gate[:, d0:d1], rows, dim=0)
                    if (has_residual_gate and per_token_gate)
                    else gate_const
                )
                if use_ao_wave:
                    for oc0 in range(0, dim_per_core, LTX_OPT2_OC_WAVE):
                        oc1 = min(oc0 + LTX_OPT2_OC_WAVE, dim_per_core)
                        oc_len = oc1 - oc0
                        w_sl, s_sl, s2_sl = slice_ltx_projection_weight_and_scales(
                            out_weight, out_scale, staged_out_scale2, slice(d0 + oc0, d0 + oc1)
                        )
                        proj_oc = _project_ltx(
                            a_tile,
                            w_sl,
                            (row_tile, oc_len),
                            s_sl,
                            s2_sl,
                            fp8_oc_tile=128,
                            fp8_ic_tile=LTX_OPT2_OUT_FP8_IC_TILE,
                            scale_in_ocm=False,
                        )
                        proj_oc = ax.dsl.add(proj_oc, out_b[oc0:oc1], output_dtype=ax.bf16)
                        delta_oc = (
                            ax.dsl.mul(proj_oc, g_tile[:, oc0:oc1], output_dtype=ax.fp32)
                            if has_residual_gate
                            else ax.dsl.cast(proj_oc, dtype=ax.fp32)
                        )
                        res_oc = ax.dsl.index_select(residual_x[:, d0 + oc0 : d0 + oc1], rows, dim=0)
                        upd_oc = ax.dsl.add(res_oc, delta_oc, output_dtype=ax.bf16)
                        ax.dsl.select_scatter(upd_oc, rows, dim=0, r=x_out_c[:, d0 + oc0 : d0 + oc1])
                    if use_shocm_a:
                        _publish_for_readers(a_tile, core_num)
                    return x_out_c
                res_tile = ax.dsl.index_select(residual_x[:, d0:d1], rows, dim=0)
                updated, _ = _phase1_tile(a_tile, g_tile, res_tile, row_tile, in_range_loop=True, tag="loop")
                ax.dsl.select_scatter(updated, rows, dim=0, r=x_out_c[:, d0:d1])
                return x_out_c

            ax.dsl.range(idx1, start1, stop1, step1, p1_body_plain, x_out, unroll_factor=ao_unroll)

    if tail_rows > 0:
        r0 = noisy_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        a_local = ax.dsl.load(attn_2d[r0:r1, a0:a1]) if use_shocm_a else ax.dsl.load(attn_2d[r0:r1, :])
        gl_local = ax.dsl.load(gate_logits[r0:r1, h0:h1]) if use_shocm_a else ax.dsl.load(gate_logits[r0:r1, :])
        a_tile = _prepare_gated_a_tile(a_local, gl_local, tail_rows, tag="aopg_tail_a")
        g_tile = ax.dsl.load(gate[r0:r1, d0:d1]) if (has_residual_gate and per_token_gate) else gate_const
        res_tile = ax.dsl.load(residual_x[r0:r1, d0:d1])
        updated, part_sq = _phase1_tile(a_tile, g_tile, res_tile, tail_rows, in_range_loop=False, tag="tail")
        ax.dsl.store(updated, r=x_out[r0:r1, d0:d1])
        if emit_post_sa_norm:
            normed = _norm_updated_tile(updated, part_sq, in_range_loop=False, tag="aopg_nsq_tail")
            ax.dsl.store(normed, r=x_normed_out[r0:r1, d0:d1])
    return x_out, x_normed_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_ATTNOUT_PREGATE_DUMP_PATH", "/tmp/minimax_h3_ltx_attnout_pregate"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_attn_out_pregate_kernel(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits,
    x_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    clean_prefix_len=0,
    clean_gate=None,
):
    """4-core Attention output projection + precomputed per-head gate + gated residual."""
    _ltx_attn_out_post_pregate_body(
        attn_out,
        residual_x,
        out_weight,
        out_bias,
        gate,
        gate_logits,
        None,
        x_out,
        None,
        heads,
        head_dim,
        row_tile,
        has_residual_gate,
        per_token_gate,
        False,
        eps,
        out_scale=out_scale,
        out_scale2=out_scale2,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
        clean_prefix_len=clean_prefix_len,
        clean_gate=clean_gate,
    )
    return x_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get(
        "MINIMAX_H3_LTX_ATTNOUT_POST_PREGATE_DUMP_PATH", "/tmp/minimax_h3_ltx_attnout_post_pregate"
    ),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_attn_out_post_pregate_kernel(
    attn_out,
    residual_x,
    out_weight,
    out_bias,
    gate,
    gate_logits,
    sq_workspace,
    x_out,
    x_normed_out,
    heads,
    head_dim,
    row_tile,
    has_residual_gate,
    per_token_gate,
    eps,
    out_scale=None,
    out_scale2=None,
    out_lora_a=None,
    out_lora_b=None,
    out_lora_scale=None,
    clean_prefix_len=0,
    clean_gate=None,
):
    """4-core Attention output projection + precomputed per-head gate + gated residual + Post-SA RMSNorm."""
    _ltx_attn_out_post_pregate_body(
        attn_out,
        residual_x,
        out_weight,
        out_bias,
        gate,
        gate_logits,
        sq_workspace,
        x_out,
        x_normed_out,
        heads,
        head_dim,
        row_tile,
        has_residual_gate,
        per_token_gate,
        True,
        eps,
        out_scale=out_scale,
        out_scale2=out_scale2,
        out_lora_a=out_lora_a,
        out_lora_b=out_lora_b,
        out_lora_scale=out_lora_scale,
        clean_prefix_len=clean_prefix_len,
        clean_gate=clean_gate,
    )
    return x_out, x_normed_out


def run_ltx_attn_out_post_pregate(
    attn_out: torch.Tensor,
    residual_x: torch.Tensor,
    out_weight: torch.Tensor,
    out_bias: torch.Tensor,
    gate_logits: torch.Tensor,
    *,
    out_scale: Optional[torch.Tensor] = None,
    out_scale2: Optional[torch.Tensor] = None,
    out_lora: Optional[Bf16LoRAWeight] = None,
    gate: Optional[torch.Tensor] = None,
    clean_gate: Optional[torch.Tensor] = None,
    clean_prefix_len: int = 0,
    emit_post_sa_norm: bool = False,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_PROJ_ROW_TILE,
    sq_workspace: Optional[torch.Tensor] = None,
    x_out: Optional[torch.Tensor] = None,
    x_normed_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Launch LTX attention output projection using precomputed ``gate_logits [T, H]`` BF16."""
    if core_num <= 0 or eps <= 0 or row_tile <= 0:
        raise ValueError("core_num, eps, and row_tile must be positive")
    if clean_prefix_len < 0:
        raise ValueError(f"clean_prefix_len must be non-negative, got {clean_prefix_len}")
    a_c = attn_out.contiguous()
    res_c = residual_x.contiguous()
    ob_c = out_bias.contiguous()
    gl_c = gate_logits.contiguous()
    tokens, heads, head_dim = a_c.shape
    query_dim = res_c.shape[1]
    if query_dim % core_num:
        raise ValueError(f"query_dim ({query_dim}) must be divisible by core_num ({core_num})")
    _require_bf16("attn_out", a_c, (tokens, heads, head_dim))
    _require_bf16("residual_x", res_c, (tokens, query_dim))
    _require_bf16("gate_logits", gl_c, (tokens, heads))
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

    eff_clean_prefix_len = min(int(clean_prefix_len), int(tokens))
    if eff_clean_prefix_len > 0:
        if not has_residual_gate or per_token_gate:
            raise ValueError("clean_prefix_len > 0 requires non-per-token residual gate")
        if clean_gate is None:
            raise ValueError("clean_gate must be provided when clean_prefix_len > 0")
        cg_c = clean_gate.reshape(-1, query_dim).contiguous()
        _require_bf16("clean_gate", cg_c, (1, query_dim))
    else:
        cg_c = None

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
        gate_logits=gl_c,
        clean_gate=cg_c,
        out_lora_a=out_la,
        out_lora_b=out_lb,
        out_lora_scale=out_ls,
        x_out=xo,
    )
    ensure_brun_session()
    max_shocm_rows = max(1, LTX_PROJ_SHOCM_MAX_BYTES // max(heads * head_dim * 2, 1))
    shocm_a_ok = core_num > 1 and heads % core_num == 0
    cap_rows = max_shocm_rows if shocm_a_ok else min(256, max_shocm_rows)
    eff_row_tile = min(int(row_tile), int(cap_rows), int(tokens))
    if emit_post_sa_norm:
        ltx_attn_out_post_pregate_kernel[core_num](
            a_c,
            res_c,
            ow_c,
            ob_c,
            g_c,
            gl_c,
            sq_ws,
            xo,
            xno,
            int(heads),
            int(head_dim),
            eff_row_tile,
            bool(has_residual_gate),
            bool(per_token_gate),
            float(eps),
            os_c,
            os2_c,
            out_la,
            out_lb,
            out_ls,
            eff_clean_prefix_len,
            cg_c,
        )
        return xo, xno
    ltx_attn_out_pregate_kernel[core_num](
        a_c,
        res_c,
        ow_c,
        ob_c,
        g_c,
        gl_c,
        xo,
        int(heads),
        int(head_dim),
        eff_row_tile,
        bool(has_residual_gate),
        bool(per_token_gate),
        float(eps),
        os_c,
        os2_c,
        out_la,
        out_lb,
        out_ls,
        eff_clean_prefix_len,
        cg_c,
    )
    return xo, None
