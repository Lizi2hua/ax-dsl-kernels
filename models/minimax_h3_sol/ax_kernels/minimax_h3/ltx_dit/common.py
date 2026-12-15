"""Shared OCM graph helpers for LTX-2.5 22B AudioVideo Transformer kernels.

Encapsulates the LTX-specific numerical contracts that differ from MiniMax-H3:

* ``ocm_rms_norm_no_affine`` & ``ocm_ada_zero``: affine-free
  ``rms_norm(x, eps=1e-6) * (1 + scale) + shift``;
* ``ocm_apply_split_rope``: LTX ``LTXRopeType.SPLIT`` rotary embeddings
  (first half / second half pairing per head in FP32);
* ``_range_indices``: O(1)-graph ``ax.dsl.range`` row/token index helper.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax

from ..common import _is_fp8_scale
from ..projection import FP8_BLOCK_SIZE
from ..projection import FP8_MIN_SCALE_GROUPS
from ..projection import MXFP8_BLOCK_SIZE
from ..projection import NVFP4_BLOCK_SIZE
from ..projection import NVFP4_SCALE2_OC_TILE
from ..projection import is_nvfp4_weight as _is_nvfp4_weight
from ..projection import nvfp4_storage_factor as _nvfp4_storage_factor
from ..projection import project_runtime_weight as _base_project_runtime_weight
from ..projection import projection_scale2_rows as _projection_scale2_rows
from ..projection import projection_scale_rows as _projection_scale_rows
from ..projection import validate_runtime_projection_weight as _validate_runtime_projection_weight

LTX_NORM_EPS = 1e-6
LTX_NORM_CHANNEL_TILE = 512


def is_ltx_block_fp8(weight, scale, scale2) -> bool:
    """Return True when ``(weight, scale, scale2)`` is compressed/per-row Block FP8 with BF16 scales."""
    return bool(scale2 is None and scale is not None and weight.dtype == ax.fp8_e4m3 and scale.dtype == ax.bf16)


def maybe_hoist_ltx_fp8_scale(weight, scale, scale2, *, fp8_oc_tile: int = 128, fp8_ic_tile: int = 2048):
    """Hoist tiny BF16 Block-FP8 scale tables (<= 8 KiB) into private OCM once per kernel launch."""
    if (
        is_ltx_block_fp8(weight, scale, scale2)
        and fp8_oc_tile > 0
        and fp8_ic_tile >= FP8_BLOCK_SIZE * FP8_MIN_SCALE_GROUPS
        and fp8_ic_tile % FP8_BLOCK_SIZE == 0
    ):
        oc, ic = weight.shape
        sr, sc = scale.shape
        if oc % sr == 0 and ic == sc * FP8_BLOCK_SIZE and oc % fp8_oc_tile == 0:
            scale_out_block = oc // sr
            eff_ic = min(fp8_ic_tile, ic)
            rem_ic = ic % eff_ic
            if fp8_oc_tile % scale_out_block == 0 and (rem_ic == 0 or rem_ic >= FP8_BLOCK_SIZE * FP8_MIN_SCALE_GROUPS):
                return ax.dsl.load(scale), True
    return scale, False


def project_ltx_runtime_weight(
    x,
    weight,
    output_shape,
    weight_scale=None,
    weight_scale2=None,
    *,
    result=None,
    add_assign: bool = False,
    fp8_oc_tile: int = 128,
    fp8_ic_tile: int = 2048,
    scale_in_ocm: bool = False,
):
    """Tuned LTX-2.5 runtime projection helper (OC=128 + OCM-hoisted scales for Block FP8).

    Isolated under ``ltx_dit/common.py`` so Stage 1 H3 DiT ``projection.py`` cache keys stay
    bit-for-bit unchanged. Falls back cleanly to ``projection.project_runtime_weight`` for
    BF16, MXFP8, NVFP4, or non-aligned dimensions.
    """
    if (
        is_ltx_block_fp8(weight, weight_scale, weight_scale2)
        and fp8_oc_tile > 0
        and fp8_ic_tile >= FP8_BLOCK_SIZE * FP8_MIN_SCALE_GROUPS
        and fp8_ic_tile % FP8_BLOCK_SIZE == 0
    ):
        output_channels, input_channels = weight.shape
        scale_rows, scale_cols = weight_scale.shape
        if (
            output_channels % scale_rows == 0
            and input_channels == scale_cols * FP8_BLOCK_SIZE
            and output_channels % fp8_oc_tile == 0
        ):
            scale_out_block = output_channels // scale_rows
            if fp8_oc_tile % scale_out_block == 0:
                eff_ic = min(fp8_ic_tile, input_channels)
                # Ensure tail IC slice also has >= FP8_MIN_SCALE_GROUPS blocks.
                rem_ic = input_channels % eff_ic
                if rem_ic == 0 or rem_ic >= FP8_BLOCK_SIZE * FP8_MIN_SCALE_GROUPS:
                    if result is None:
                        result = ax.dsl.create_tensor(output_shape, dtype=x.dtype)
                    for oc0 in range(0, output_channels, fp8_oc_tile):
                        oc1 = oc0 + fp8_oc_tile
                        s_r0 = oc0 // scale_out_block
                        s_r1 = oc1 // scale_out_block
                        for ic0 in range(0, input_channels, eff_ic):
                            ic1 = min(ic0 + eff_ic, input_channels)
                            tile = ax.dsl.create_tensor(
                                (oc1 - oc0, ic1 - ic0), dtype=weight.dtype, name=f"ltxp_o{oc0}_i{ic0}"
                            )
                            ax.dsl.load(weight[oc0:oc1, ic0:ic1], r=tile)
                            s_slice = weight_scale[s_r0:s_r1, ic0 // FP8_BLOCK_SIZE : ic1 // FP8_BLOCK_SIZE]
                            s_tile = s_slice if scale_in_ocm else ax.dsl.load(s_slice)
                            ax.dsl.matmul(
                                x[:, ic0:ic1],
                                tile,
                                transposed=True,
                                output_dtype=x.dtype,
                                output_add_assign=add_assign or (ic0 > 0),
                                w_scale=s_tile,
                                w_scale2=1.0,
                                r=result[..., oc0:oc1],
                            )
                    return result
    if scale_in_ocm:
        raise ValueError("scale_in_ocm=True requires aligned Block FP8 weights")
    return _base_project_runtime_weight(
        x,
        weight,
        output_shape,
        weight_scale,
        weight_scale2,
        result=result,
        add_assign=add_assign,
    )


def _ltx_nvfp4_scale2_waves_valid(oc: int, core_num: int, oc_shard_size: int) -> bool:
    """Return whether every equal-core OC wave obeys NVFP4 256-OC scale2 alignment."""
    if core_num <= 0 or oc <= 0 or oc % core_num or oc_shard_size <= 0:
        return False
    oc_per_core = oc // core_num
    tile = NVFP4_SCALE2_OC_TILE
    for core_id in range(core_num):
        c0 = core_id * oc_per_core
        for w0 in range(0, oc_per_core, oc_shard_size):
            start = c0 + w0
            stop = c0 + min(w0 + oc_shard_size, oc_per_core)
            if start % tile == 0:
                continue
            if start // tile != (stop - 1) // tile:
                return False
    return True


def _ltx_fp8_compressed_waves_valid(oc: int, core_num: int, oc_shard_size: int) -> bool:
    """Return whether every equal-core OC wave starts/ends on 128-OC boundaries."""
    if core_num <= 0 or oc <= 0 or oc % core_num or oc_shard_size <= 0:
        return False
    oc_per_core = oc // core_num
    for core_id in range(core_num):
        c0 = core_id * oc_per_core
        for w0 in range(0, oc_per_core, oc_shard_size):
            start = c0 + w0
            stop = c0 + min(w0 + oc_shard_size, oc_per_core)
            if start % FP8_BLOCK_SIZE or stop % FP8_BLOCK_SIZE:
                return False
    return True


def validate_ltx_projection_weight(
    name: str,
    weight: torch.Tensor,
    scale: Optional[torch.Tensor],
    scale2: Optional[torch.Tensor],
    logical_shape: tuple[int, int],
    *,
    core_num: int,
    oc_shard_size: int,
    ic_shard_size: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Validate an LTX runtime projection weight (BF16, Block FP8, MXFP8, or NVFP4).

    Returns contiguous ``(weight, scale, scale2)`` tensors ready for AX8860 DSL
    binding and enforces per-core output/input shard alignment with scale blocks.
    """
    oc, logical_ic = logical_shape
    w_c = weight.contiguous()
    s_c = None if scale is None else scale.contiguous()
    s2_c = None if scale2 is None else scale2.contiguous()
    eff_ic_shard = logical_ic if ic_shard_size is None else ic_shard_size

    if _is_nvfp4_weight(w_c):
        storage_factor = _nvfp4_storage_factor(w_c)
        if logical_ic % NVFP4_BLOCK_SIZE or eff_ic_shard % NVFP4_BLOCK_SIZE:
            raise ValueError(
                f"NVFP4 {name} input width ({logical_ic}) and IC shard ({eff_ic_shard}) "
                f"must be divisible by {NVFP4_BLOCK_SIZE}"
            )
        if tuple(w_c.shape) != (oc, logical_ic // storage_factor):
            raise ValueError(
                f"NVFP4 {name} must have packed shape {(oc, logical_ic // storage_factor)}, got {tuple(w_c.shape)}"
            )
        expected_scale = (oc, logical_ic // NVFP4_BLOCK_SIZE)
        expected_scale2 = (oc + NVFP4_SCALE2_OC_TILE - 1) // NVFP4_SCALE2_OC_TILE
        if (
            s_c is None
            or not _is_fp8_scale(s_c)
            or tuple(s_c.shape) != expected_scale
            or s2_c is None
            or s2_c.dtype != torch.float32
            or not (s2_c.numel() == 1 or (s2_c.ndim == 1 and s2_c.numel() == expected_scale2))
        ):
            raise ValueError(
                f"NVFP4 {name} requires FP8 scale {expected_scale} and FP32 scale2 with 1 "
                f"(per-tensor) or {expected_scale2} ({NVFP4_SCALE2_OC_TILE}-OC) entries"
            )
        if s2_c.numel() > 1 and not _ltx_nvfp4_scale2_waves_valid(oc, core_num, oc_shard_size):
            raise ValueError(
                f"NVFP4 {name} per-{NVFP4_SCALE2_OC_TILE}-OC scale2 requires compatible equal-core "
                f"OC waves (oc={oc}, oc_shard={oc_shard_size}, core_num={core_num})"
            )
        return w_c, s_c, s2_c

    if s2_c is not None:
        raise ValueError(f"{name}_scale2 is only valid for NVFP4 weights")

    _validate_runtime_projection_weight(name, w_c, s_c, (oc, logical_ic))
    if s_c is not None:
        if s_c.dtype == torch.float8_e8m0fnu:
            if eff_ic_shard % MXFP8_BLOCK_SIZE:
                raise ValueError(f"MXFP8 {name} IC shard ({eff_ic_shard}) must be divisible by {MXFP8_BLOCK_SIZE}")
        elif s_c.dtype == torch.bfloat16:
            if eff_ic_shard % FP8_BLOCK_SIZE or eff_ic_shard // FP8_BLOCK_SIZE < FP8_MIN_SCALE_GROUPS:
                raise ValueError(
                    f"Block FP8 {name} IC shard ({eff_ic_shard}) must be a multiple of {FP8_BLOCK_SIZE} "
                    f"with at least {FP8_MIN_SCALE_GROUPS} scale groups"
                )
            if s_c.shape[0] * FP8_BLOCK_SIZE == oc and not _ltx_fp8_compressed_waves_valid(oc, core_num, oc_shard_size):
                raise ValueError(
                    f"Block FP8 {name} compressed scale requires equal-core OC waves aligned to "
                    f"{FP8_BLOCK_SIZE} (oc={oc}, oc_shard={oc_shard_size}, core_num={core_num})"
                )
    return w_c, s_c, None


def slice_ltx_projection_weight_and_scales(
    weight,
    scale,
    staged_scale2,
    row_slice: slice,
    col_slice: Optional[slice] = None,
):
    """Slice runtime weight and optional FP8/MXFP8/NVFP4 scales in DSL trace space."""
    packed_fp4 = _is_nvfp4_weight(weight)
    storage_factor = _nvfp4_storage_factor(weight) if packed_fp4 else 1
    if col_slice is None:
        w_slice = weight[row_slice, :]
    else:
        w_slice = weight[row_slice, slice(col_slice.start // storage_factor, col_slice.stop // storage_factor)]

    s_slice = None
    if scale is not None:
        row_scale = _projection_scale_rows(weight, scale, row_slice)
        if col_slice is None:
            s_slice = row_scale
        else:
            logical_ic = weight.shape[-1] * storage_factor
            scale_group_size = logical_ic // scale.shape[-1]
            s_slice = row_scale[:, slice(col_slice.start // scale_group_size, col_slice.stop // scale_group_size)]

    s2_slice = _projection_scale2_rows(weight, staged_scale2, row_slice)
    return w_slice, s_slice, s2_slice


def _ltx_scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _ltx_range_indices(tile_idx, *, start_offset: int, tile_size: int, prefix: str):
    """Build ``[tile_size]`` UINT32 indices ``start_offset + tile_idx * tile_size + arange(tile_size)``."""
    stride = _ltx_scalar_i32(tile_size, f"{prefix}_stride")
    base_off = _ltx_scalar_i32(start_offset, f"{prefix}_start_off")
    lane = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.uint32), prefix=f"{prefix}_lane")
    off_i32 = ax.dsl.add(ax.dsl.mul(tile_idx, stride, output_dtype=ax.int32), base_off, output_dtype=ax.int32)
    off_u32 = ax.dsl.cast(off_i32, dtype=ax.uint32)
    return ax.dsl.add(lane, off_u32, output_dtype=ax.uint32)


def ocm_rms_norm_no_affine(x, *, eps: float = LTX_NORM_EPS):
    """Affine-free RMSNorm over the last dimension in OCM (FP32 reduction -> BF16)."""
    hidden = x.shape[-1]
    if len(x.shape) == 2 and hidden > LTX_NORM_CHANNEL_TILE and x.shape[0] * hidden >= 256 * 1024:
        # Channel-chunked reduction avoids materializing a full-width FP32 squared buffer in OCM.
        sq_sum = None
        for c0 in range(0, hidden, LTX_NORM_CHANNEL_TILE):
            c1 = min(c0 + LTX_NORM_CHANNEL_TILE, hidden)
            xc = x[:, c0:c1]
            # mul: xc [M,C_tile] BF16, xc [M,C_tile] BF16 -> sq [M,C_tile] FP32.
            sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
            # sum: sq [M,C_tile] FP32 -> part [M,1] FP32; reduce C_tile.
            part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
            if sq_sum is None:
                sq_sum = part
            else:
                # add: sq_sum [M,1] FP32, part [M,1] FP32 -> sq_sum [M,1] FP32.
                sq_sum = ax.dsl.add(sq_sum, part, output_dtype=ax.fp32)
    else:
        # mul: x [...,D] BF16, x [...,D] BF16 -> sq [...,D] FP32.
        sq = ax.dsl.mul(x, x, output_dtype=ax.fp32)
        # sum: sq [...,D] FP32 -> sq_sum [...,1] FP32; reduce D.
        sq_sum = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(hidden))
    # mul: sq_sum [...,1] FP32, inv_d [1] FP32 -> mean_sq [...,1] FP32.
    mean_sq = ax.dsl.mul(sq_sum, inv_d, output_dtype=ax.fp32)
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    # add: mean_sq [...,1] FP32, eps_t [1] FP32 -> var_eps [...,1] FP32.
    var_eps = ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32)
    # sqrt: var_eps [...,1] FP32 -> denom [...,1] FP32.
    denom = ax.dsl.sqrt(var_eps, output_dtype=ax.fp32)
    # div: x [...,D] BF16, denom [...,1] FP32 -> normed [...,D] BF16.
    return ax.dsl.div(x, denom, output_dtype=x.dtype)


def ocm_ada_zero(x, scale, shift, *, eps: float = LTX_NORM_EPS):
    """Apply LTX AdaZero: ``rms_norm(x, eps) * (1 + scale) + shift`` in OCM."""
    hidden = x.shape[-1]
    if len(x.shape) == 2 and hidden > LTX_NORM_CHANNEL_TILE and x.shape[0] * hidden >= 256 * 1024:
        # Channel-chunked AdaZero keeps FP32 intermediates bounded to [M, 512]
        # so 256-row x 4096-col tiles stay comfortably inside AX8860 OCM.
        sq_sum = None
        for c0 in range(0, hidden, LTX_NORM_CHANNEL_TILE):
            c1 = min(c0 + LTX_NORM_CHANNEL_TILE, hidden)
            xc = x[:, c0:c1]
            # mul: xc [M,C_tile] BF16, xc [M,C_tile] BF16 -> sq [M,C_tile] FP32.
            sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
            # sum: sq [M,C_tile] FP32 -> part [M,1] FP32; reduce C_tile.
            part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
            sq_sum = part if sq_sum is None else ax.dsl.add(sq_sum, part, output_dtype=ax.fp32)
        inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(hidden))
        eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
        one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
        # mul/add/sqrt: sq_sum [M,1] FP32 -> denom [M,1] FP32.
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(sq_sum, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        out = ax.dsl.create_tensor(x.shape, dtype=x.dtype)
        for c0 in range(0, hidden, LTX_NORM_CHANNEL_TILE):
            c1 = min(c0 + LTX_NORM_CHANNEL_TILE, hidden)
            # div: x[:,c0:c1] [M,C_tile] BF16, denom [M,1] FP32 -> normed [M,C_tile] BF16.
            normed = ax.dsl.div(x[:, c0:c1], denom, output_dtype=x.dtype)
            # cast/add/mul/add: FP32 affine modulation -> BF16 slice in out.
            x_f = ax.dsl.cast(normed, dtype=ax.fp32)
            scale_f = ax.dsl.cast(scale[:, c0:c1], dtype=ax.fp32)
            shift_f = ax.dsl.cast(shift[:, c0:c1], dtype=ax.fp32)
            factor = ax.dsl.add(one_f32, scale_f, output_dtype=ax.fp32)
            scaled = ax.dsl.mul(x_f, factor, output_dtype=ax.fp32)
            ax.dsl.add(scaled, shift_f, output_dtype=x.dtype, r=out[:, c0:c1])
        return out
    normed = ocm_rms_norm_no_affine(x, eps=eps)
    return ocm_affine_modulate(normed, scale, shift)


def ocm_affine_modulate(x, scale, shift):
    """Apply ``x * (1 + scale) + shift`` in FP32 and return ``x.dtype``."""
    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    x_f = ax.dsl.cast(x, dtype=ax.fp32)
    scale_f = ax.dsl.cast(scale, dtype=ax.fp32)
    shift_f = ax.dsl.cast(shift, dtype=ax.fp32)
    factor = ax.dsl.add(one_f32, scale_f, output_dtype=ax.fp32)
    scaled = ax.dsl.mul(x_f, factor, output_dtype=ax.fp32)
    return ax.dsl.add(scaled, shift_f, output_dtype=x.dtype)


def ocm_apply_split_rope(x_heads, cos, sin):
    """Apply LTX Split RoPE to ``x_heads [rows, local_heads, head_dim]`` in OCM.

    ``cos`` and ``sin`` have shape ``[rows, local_heads, head_dim // 2]`` in
    BF16 or FP32.  Rotation math runs in FP32 and returns ``x_heads.dtype``.
    """
    head_dim = x_heads.shape[-1]
    half = head_dim // 2
    assert head_dim % 2 == 0
    assert cos.shape == (x_heads.shape[0], x_heads.shape[1], half)
    assert sin.shape == cos.shape

    x1 = x_heads[:, :, :half]
    x2 = x_heads[:, :, half:]

    # mul/sub/add: Split RoPE rotation in FP32 -> BF16.
    x1_cos = ax.dsl.mul(x1, cos, output_dtype=ax.fp32)
    x2_sin = ax.dsl.mul(x2, sin, output_dtype=ax.fp32)
    out1 = ax.dsl.sub(x1_cos, x2_sin, output_dtype=x_heads.dtype)

    x2_cos = ax.dsl.mul(x2, cos, output_dtype=ax.fp32)
    x1_sin = ax.dsl.mul(x1, sin, output_dtype=ax.fp32)
    out2 = ax.dsl.add(x2_cos, x1_sin, output_dtype=x_heads.dtype)

    return ax.dsl.concat(out1, out2, dim=-1)
