"""LTX-2.5 ConvVideoDecoder AX8860 DSL kernels and tiled decoding orchestration.

Implements Model 4 of the Sol-H3-Spark Stage 2 delta stack matching
``ltx_core.model.video_vae.conv_video_decoder.ConvVideoDecoder``:

* ``ltx_vae_unpatchify_ndhwc_kernel``: exact Direct-NDHWC ``unpatchify``
  (``(C, r_w, q_h) -> (H*p, W*p, C)`` matching ``ops.py``);
* ``ltx_vae_pixelnorm_mod_silu_kernel``: 4-core ``ax.dsl.range`` fused
  ``PixelNorm(eps=1e-6) + optional *(1 + scale) + shift + SiLU``;
* ``ltx_vae_repeat_d2s_residual_kernel``: 4-core channel-repeat + residual add
  for ``DepthToSpaceUpsample(residual=True)``;
* ``run_ltx_vae_resnet_block3d``, ``run_ltx_vae_depth_to_space_upsample``,
  ``run_ltx_conv_video_decoder``, and ``run_ltx_conv_video_decoder_tiled``:
  ``ConvVideoDecoder`` pipeline with ``PerChannelStatistics.un_normalize``,
  symmetric/causal temporal replicate padding, spatial reflect/zero padding,
  optional pre-resolved timestep modulation vectors, and trapezoidal tiled
  overlap blending.

All learned weights, biases, and per-channel statistics are runtime ABI inputs.
The DSL builders use ``assert`` for shape invariants, so tracing must run with
assertions enabled (never ``python -O``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional, Sequence

import torch

import axnn.dsl as ax

from .common import _require_bf16
from .conv3d_common import run_conv3d_ndhwc
from .conv3d_common import run_depth_to_space_3d_ndhwc
from .conv3d_common import run_pointwise_conv3d_ndhwc
from .h3_upscaler import run_h3_upscaler_norm_denorm
from .h3_upscaler import run_h3_upscaler_residual_add
from .norm3d_common import _check_same_device
from .norm3d_common import _range_row_indices
from .norm3d_common import _row_shard
from .norm3d_common import _scalar_i32
from .norm3d_common import _select_row_tile
from .norm3d_common import _uniform_range_split
from .norm3d_common import _uniform_range_unroll
from .norm3d_common import ocm_pixelnorm
from .norm3d_common import run_groupnorm_ndhwc
from .norm3d_common import run_pixelnorm_ndhwc
from .runtime import ensure_brun_session

LTX_VAE_NORM_EPS = 1e-6
LTX_VAE_PIXEL_NORM_EPS = 1e-8


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_UNPATCH_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_unpatch"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_unpatchify_ndhwc_kernel(x, output, patch_size_hw, h_tile):
    """Exact Direct-NDHWC ``unpatchify`` matching ``ltx_core.model.video_vae.ops.unpatchify``.

    Maps ``[1, F, H, W, C * p * p]`` with channel packing ``(C, r_w, q_h)``
    directly to ``[1, F, H * p, W * p, C]`` via a single rank-5 OCM transpose.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    n, f, h, w, ic = x.shape
    p = patch_size_hw
    assert n == 1 and p >= 1 and ic % (p * p) == 0
    oc = ic // (p * p)
    assert output.shape == (1, f, h * p, w * p, oc)

    f_start, f_count = _row_shard(f, core_id, core_num)
    for f_idx in range(f_start, f_start + f_count):
        for h0 in range(0, h, h_tile):
            h1 = min(h0 + h_tile, h)
            ht = h1 - h0
            tile = ax.dsl.load(x[0:1, f_idx : f_idx + 1, h0:h1, :, :])
            # Channel layout is (C, r_w, q_h); transpose [ht, w, C, r_w, q_h] -> [ht, q_h, w, r_w, C].
            t = ax.dsl.transpose(tile.reshape(ht, w, oc, p, p), perm=(0, 4, 1, 3, 2))
            ax.dsl.store(
                t.reshape(1, 1, ht * p, w * p, oc),
                r=output[0:1, f_idx : f_idx + 1, h0 * p : h1 * p, :, :],
            )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_PNMOD_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_pnmod"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_pixelnorm_mod_silu_kernel(x, scale, shift, output, eps, apply_silu, row_tile):
    """4-core ``ax.dsl.range`` fused ``PixelNorm(x, eps) * (1 + scale) + shift`` (+ optional SiLU)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and x.shape == output.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, channels = x.shape
    assert scale.shape == (channels,) and shift.shape == (channels,)

    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output

    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    factor = ax.dsl.add(one_f32, ax.dsl.cast(ax.dsl.load(scale), dtype=ax.fp32), output_dtype=ax.fp32).reshape(
        1, channels
    )
    shift_f = ax.dsl.cast(ax.dsl.load(shift), dtype=ax.fp32).reshape(1, channels)

    def _apply_tile(tile):
        normed = ocm_pixelnorm(tile, eps=eps)
        mod = ax.dsl.add(
            ax.dsl.mul(ax.dsl.cast(normed, dtype=ax.fp32), factor, output_dtype=ax.fp32), shift_f, output_dtype=ax.bf16
        )
        if apply_silu:
            mod = ax.dsl.silu(mod, output_dtype=ax.bf16)
        return mod

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "pnm_idx")
        start = _scalar_i32(0, "pnm_start")
        stop = _scalar_i32(full_tiles, "pnm_stop")
        step = _scalar_i32(1, "pnm_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="pnm")
            out_tile = _apply_tile(ax.dsl.index_select(x, rows, dim=0))
            ax.dsl.select_scatter(out_tile, rows, dim=0, r=output)
            return output

        ax.dsl.range(
            idx, start, stop, step, body, output, unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num)
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        out_tile = _apply_tile(ax.dsl.load(x[r0:r1, :]))
        ax.dsl.store(out_tile, r=output[r0:r1, :])
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_REPADD_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_repadd"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_repeat_residual_add_kernel(main, skip_base, output, num_repeat, row_tile):
    """4-core ``output = main + repeat(skip_base, num_repeat, dim=-1)`` on flattened ``[N, C]``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(main.shape) == 2 and len(skip_base.shape) == 2 and main.shape == output.shape
    total_rows, out_c = main.shape
    base_rows, base_c = skip_base.shape
    assert base_rows == total_rows and out_c == base_c * num_repeat

    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output

    def _apply_tile(m_tile, s_tile):
        if num_repeat == 1:
            rep = s_tile
        else:
            rep = ax.dsl.concat(*([s_tile] * num_repeat), dim=-1)
        return ax.dsl.add(m_tile, rep, output_dtype=ax.bf16)

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "rra_idx")
        start = _scalar_i32(0, "rra_start")
        stop = _scalar_i32(full_tiles, "rra_stop")
        step = _scalar_i32(1, "rra_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="rra")
            m_tile = ax.dsl.index_select(main, rows, dim=0)
            s_tile = ax.dsl.index_select(skip_base, rows, dim=0)
            out_tile = _apply_tile(m_tile, s_tile)
            ax.dsl.select_scatter(out_tile, rows, dim=0, r=output)
            return output

        ax.dsl.range(
            idx, start, stop, step, body, output, unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num)
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        out_tile = _apply_tile(ax.dsl.load(main[r0:r1, :]), ax.dsl.load(skip_base[r0:r1, :]))
        ax.dsl.store(out_tile, r=output[r0:r1, :])
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_BLEND_RGB24_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_blend_rgb24"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_blend_to_rgb24_kernel(prev_tail, cur_head, weights_f32, out_u8, row_tile):
    """4-core temporal overlap blend + ``[-1, 1] -> [0, 255]`` UINT8 RGB24 conversion.

    Inputs:
    * ``prev_tail``: ``[O, H, W3]`` BF16
    * ``cur_head``: ``[O, H, W3]`` BF16
    * ``weights_f32``: ``[O]`` FP32
    Output:
    * ``out_u8``: ``[O, H, W3]`` UINT8
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(prev_tail.shape) == 3 and prev_tail.shape == cur_head.shape and prev_tail.shape == out_u8.shape
    assert prev_tail.dtype == ax.bf16 and cur_head.dtype == ax.bf16
    assert weights_f32.dtype == ax.fp32 and out_u8.dtype == ax.uint8
    o, h, w3 = prev_tail.shape
    assert weights_f32.shape == (o,)

    h_start, local_h = _row_shard(h, core_id, core_num)
    if local_h == 0:
        return out_u8

    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    scale_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=127.5)
    w_all = [ax.dsl.load(weights_f32[i : i + 1]) for i in range(o)]
    omw_all = [ax.dsl.sub(one_f32, w_all[i], output_dtype=ax.fp32) for i in range(o)]

    def _blend_tile(prev_tile, cur_tile, o_idx):
        prev_f32 = ax.dsl.cast(prev_tile, dtype=ax.fp32)
        cur_f32 = ax.dsl.cast(cur_tile, dtype=ax.fp32)
        p_term = ax.dsl.mul(prev_f32, omw_all[o_idx], output_dtype=ax.fp32)
        c_term = ax.dsl.mul(cur_f32, w_all[o_idx], output_dtype=ax.fp32)
        val = ax.dsl.add(p_term, c_term, output_dtype=ax.fp32)
        shifted = ax.dsl.add(val, one_f32, output_dtype=ax.fp32)
        scaled = ax.dsl.mul(shifted, scale_f32, output_dtype=ax.fp32)
        clipped = ax.dsl.clip(scaled, min=0.0, max=255.0)
        return ax.dsl.cast(clipped, dtype=ax.uint8, output_rounding=1)

    prev_2d = prev_tail.reshape(o * h, w3)
    cur_2d = cur_head.reshape(o * h, w3)
    out_2d = out_u8.reshape(o * h, w3)

    emit_range, full_tiles, tail_rows = _uniform_range_split(h, local_h, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "bl_idx")
        start = _scalar_i32(0, "bl_start")
        stop = _scalar_i32(full_tiles, "bl_stop")
        step = _scalar_i32(1, "bl_step")

        def body(tile_idx, out_2d):
            for o_idx in range(o):
                rows = _range_row_indices(
                    tile_idx, row_start=o_idx * h + h_start, row_tile=row_tile, prefix=f"bl_{o_idx}"
                )
                p_tile = ax.dsl.index_select(prev_2d, rows, dim=0)
                c_tile = ax.dsl.index_select(cur_2d, rows, dim=0)
                u8 = _blend_tile(p_tile, c_tile, o_idx)
                ax.dsl.select_scatter(u8, rows, dim=0, r=out_2d)
            return out_2d

        ax.dsl.range(idx, start, stop, step, body, out_2d)

    if tail_rows > 0:
        h0 = h_start + full_tiles * row_tile
        h1 = h0 + tail_rows
        for o_idx in range(o):
            p_tile = ax.dsl.load(prev_tail[o_idx : o_idx + 1, h0:h1, :])
            c_tile = ax.dsl.load(cur_head[o_idx : o_idx + 1, h0:h1, :])
            u8 = _blend_tile(p_tile, c_tile, o_idx)
            ax.dsl.store(u8, r=out_u8[o_idx : o_idx + 1, h0:h1, :])
    return out_u8


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_BF16_RGB24_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_bf16_rgb24"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_bf16_to_rgb24_kernel(x_bf16, out_u8, row_tile):
    """4-core ``ax.dsl.range`` BF16 ``[-1, 1] -> [0, 255]`` UINT8 RGB24 conversion.

    Inputs:
    * ``x_bf16``: ``[rows, W3]`` BF16 (``rows = T * H``, ``W3 = W * 3``)
    Output:
    * ``out_u8``: ``[rows, W3]`` UINT8
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x_bf16.shape) == 2 and x_bf16.shape == out_u8.shape
    assert x_bf16.dtype == ax.bf16 and out_u8.dtype == ax.uint8
    total_rows, _ = x_bf16.shape

    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return out_u8

    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    scale_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=127.5)

    def _apply_tile(tile_bf16):
        x_f32 = ax.dsl.cast(tile_bf16, dtype=ax.fp32)
        shifted = ax.dsl.add(x_f32, one_f32, output_dtype=ax.fp32)
        scaled = ax.dsl.mul(shifted, scale_f32, output_dtype=ax.fp32)
        clipped = ax.dsl.clip(scaled, min=0.0, max=255.0)
        return ax.dsl.cast(clipped, dtype=ax.uint8, output_rounding=1)

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "rgb_idx")
        start = _scalar_i32(0, "rgb_start")
        stop = _scalar_i32(full_tiles, "rgb_stop")
        step = _scalar_i32(1, "rgb_step")

        def body(tile_idx, out_u8):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="rgb")
            tile = ax.dsl.index_select(x_bf16, rows, dim=0)
            u8 = _apply_tile(tile)
            ax.dsl.select_scatter(u8, rows, dim=0, r=out_u8)
            return out_u8

        ax.dsl.range(idx, start, stop, step, body, out_u8)

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        u8 = _apply_tile(ax.dsl.load(x_bf16[r0:r1, :]))
        ax.dsl.store(u8, r=out_u8[r0:r1, :])
    return out_u8


@dataclass
class LtxVaeResnetBlockWeights:
    """Runtime BF16 weights for one ``ResnetBlock3D`` in ``ConvVideoDecoder``."""

    conv1_weight: torch.Tensor
    conv1_bias: torch.Tensor
    conv2_weight: torch.Tensor
    conv2_bias: torch.Tensor
    # Optional GroupNorm parameters (None when norm_layer == "pixel_norm").
    norm1_weight: Optional[torch.Tensor] = None
    norm1_bias: Optional[torch.Tensor] = None
    norm2_weight: Optional[torch.Tensor] = None
    norm2_bias: Optional[torch.Tensor] = None
    # Optional channel-changing shortcut (norm3 = GroupNorm(1) + 1x1x1 conv_shortcut).
    norm3_weight: Optional[torch.Tensor] = None
    norm3_bias: Optional[torch.Tensor] = None
    shortcut_weight: Optional[torch.Tensor] = None
    shortcut_bias: Optional[torch.Tensor] = None
    # Optional pre-resolved timestep conditioning vectors [C].
    scale1: Optional[torch.Tensor] = None
    shift1: Optional[torch.Tensor] = None
    scale2: Optional[torch.Tensor] = None
    shift2: Optional[torch.Tensor] = None


@dataclass
class LtxVaeDepthToSpaceWeights:
    """Runtime BF16 weights for one ``DepthToSpaceUpsample`` block."""

    conv_weight: torch.Tensor
    conv_bias: torch.Tensor
    stride: tuple[int, int, int]
    residual: bool = False
    out_channels_reduction_factor: int = 1


def run_ltx_vae_unpatchify_ndhwc(
    x_ndhwc: torch.Tensor,
    *,
    patch_size_hw: int = 4,
    core_num: int = 4,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch Direct-NDHWC ``unpatchify`` matching ``ltx_core.model.video_vae.ops.unpatchify``."""
    if core_num <= 0 or patch_size_hw <= 0:
        raise ValueError("core_num and patch_size_hw must be positive")
    if x_ndhwc.ndim != 5 or x_ndhwc.shape[0] != 1 or x_ndhwc.dtype != torch.bfloat16:
        raise ValueError(f"x_ndhwc must be BF16 [1,F,H,W,C], got {tuple(x_ndhwc.shape)} {x_ndhwc.dtype}")
    x_c = x_ndhwc.contiguous()
    _, f, h, w, ic = x_c.shape
    if patch_size_hw == 1:
        if output is not None:
            output.copy_(x_c)
            return output
        return x_c
    if ic % (patch_size_hw * patch_size_hw) != 0:
        raise ValueError(f"channels {ic} not divisible by patch_size_hw^2 {patch_size_hw**2}")
    oc = ic // (patch_size_hw * patch_size_hw)
    out = (
        torch.empty((1, f, h * patch_size_hw, w * patch_size_hw, oc), dtype=torch.bfloat16, device=x_c.device)
        if output is None
        else output
    )
    _require_bf16("output", out, (1, f, h * patch_size_hw, w * patch_size_hw, oc))
    _check_same_device(x_c, output=out)
    bytes_per_h = max(w * ic * 4, 1)
    ht = min(h, max(1, (1024 * 1024) // bytes_per_h)) if h_tile is None else max(1, min(h_tile, h))
    ensure_brun_session()
    ltx_vae_unpatchify_ndhwc_kernel[core_num](x_c, out, int(patch_size_hw), int(ht))
    return out


def run_ltx_vae_pixelnorm_mod_silu(
    x_ndhwc: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    eps: float = LTX_VAE_NORM_EPS,
    apply_silu: bool = True,
    core_num: int = 4,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch fused ``PixelNorm(eps) * (1 + scale) + shift`` (+ optional SiLU)."""
    x_c = x_ndhwc.contiguous()
    channels = x_c.shape[-1]
    total_rows = x_c.numel() // channels
    s_c = scale.reshape(channels).contiguous()
    sh_c = shift.reshape(channels).contiguous()
    _require_bf16("scale", s_c, (channels,))
    _require_bf16("shift", sh_c, (channels,))
    out = torch.empty_like(x_c) if output is None else output
    _require_bf16("output", out, x_c.shape)
    _check_same_device(x_c, scale=s_c, shift=sh_c, output=out)
    row_tile = _select_row_tile(total_rows, channels, core_num, None)
    ensure_brun_session()
    ltx_vae_pixelnorm_mod_silu_kernel[core_num](
        x_c.reshape(total_rows, channels),
        s_c,
        sh_c,
        out.reshape(total_rows, channels),
        float(eps),
        bool(apply_silu),
        int(row_tile),
    )
    return out


def _select_rgb24_row_tile(
    total_rows: int, w3: int, core_num: int, bytes_per_elem: int, requested: Optional[int]
) -> int:
    if requested is not None:
        if requested <= 0:
            raise ValueError(f"row_tile must be positive, got {requested}")
        return int(requested)
    max_rows_by_ocm = max(1, (1024 * 1024) // max(w3 * bytes_per_elem, 1))
    local_max = max(1, (total_rows + core_num - 1) // core_num)
    return max(1, min(64, max_rows_by_ocm, local_max))


def run_ltx_vae_blend_to_rgb24(
    prev_tail: torch.Tensor,
    cur_head: torch.Tensor,
    weights_f32: torch.Tensor,
    *,
    core_num: int = 4,
    row_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core NPU overlap blend + BF16 ``[-1, 1] -> [0, 255]`` UINT8 RGB24 conversion.

    Accepts ``[O, H, W, 3]`` or ``[1, O, H, W, 3]`` BF16 tensors and ``[O]`` FP32 weights,
    and returns ``[O, H, W, 3]`` ``torch.uint8`` on the same device.
    """
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    p = prev_tail[0] if prev_tail.ndim == 5 and prev_tail.shape[0] == 1 else prev_tail
    c = cur_head[0] if cur_head.ndim == 5 and cur_head.shape[0] == 1 else cur_head
    if p.ndim != 4 or p.shape[-1] != 3 or p.dtype != torch.bfloat16:
        raise ValueError(
            f"prev_tail must be BF16 [O,H,W,3] or [1,O,H,W,3], got {tuple(prev_tail.shape)} {prev_tail.dtype}"
        )
    if c.ndim != 4 or c.shape != p.shape or c.dtype != torch.bfloat16:
        raise ValueError(
            f"cur_head must match prev_tail BF16 {tuple(p.shape)}, got {tuple(cur_head.shape)} {cur_head.dtype}"
        )
    o, h, w, _ = p.shape
    if weights_f32.ndim != 1 or weights_f32.shape[0] != o:
        raise ValueError(f"weights_f32 must have shape ({o},), got {tuple(weights_f32.shape)}")
    p_c = p.contiguous()
    c_c = c.contiguous()
    w_c = weights_f32.to(device=p_c.device, dtype=torch.float32).contiguous()
    out = torch.empty((o, h, w, 3), dtype=torch.uint8, device=p_c.device) if output is None else output
    if out.shape != (o, h, w, 3) or out.dtype != torch.uint8 or not out.is_contiguous():
        raise ValueError(f"output must be contiguous uint8 {(o, h, w, 3)}, got {tuple(out.shape)} {out.dtype}")
    _check_same_device(p_c, cur_head=c_c, weights_f32=w_c, output=out)
    w3 = w * 3
    tile = _select_rgb24_row_tile(h, w3, core_num, 16, row_tile)
    ensure_brun_session()
    ltx_vae_blend_to_rgb24_kernel[core_num](
        p_c.reshape(o, h, w3),
        c_c.reshape(o, h, w3),
        w_c,
        out.reshape(o, h, w3),
        int(tile),
    )
    return out


def run_ltx_vae_bf16_to_rgb24(
    x_bf16: torch.Tensor,
    *,
    core_num: int = 4,
    row_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core NPU BF16 ``[-1, 1] -> [0, 255]`` UINT8 RGB24 conversion.

    Accepts ``[T, H, W, 3]`` or ``[1, T, H, W, 3]`` BF16 and returns ``[T, H, W, 3]``
    ``torch.uint8`` on the same device.
    """
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    x = x_bf16[0] if x_bf16.ndim == 5 and x_bf16.shape[0] == 1 else x_bf16
    if x.ndim != 4 or x.shape[-1] != 3 or x.dtype != torch.bfloat16:
        raise ValueError(f"x_bf16 must be BF16 [T,H,W,3] or [1,T,H,W,3], got {tuple(x_bf16.shape)} {x_bf16.dtype}")
    t, h, w, _ = x.shape
    x_c = x.contiguous()
    out = torch.empty((t, h, w, 3), dtype=torch.uint8, device=x_c.device) if output is None else output
    if out.shape != (t, h, w, 3) or out.dtype != torch.uint8 or not out.is_contiguous():
        raise ValueError(f"output must be contiguous uint8 {(t, h, w, 3)}, got {tuple(out.shape)} {out.dtype}")
    _check_same_device(x_c, output=out)
    rows = t * h
    w3 = w * 3
    tile = _select_rgb24_row_tile(rows, w3, core_num, 12, row_tile)
    ensure_brun_session()
    ltx_vae_bf16_to_rgb24_kernel[core_num](
        x_c.reshape(rows, w3),
        out.reshape(rows, w3),
        int(tile),
    )
    return out


def _vae_conv_pad_spec(causal: bool) -> tuple[tuple[int, int, int, int, int, int], str]:
    if causal:
        return (2, 0, 1, 1, 1, 1), "replicate_causal"
    return (1, 1, 1, 1, 1, 1), "replicate_symmetric"


def _apply_vae_norm_act(
    x_ndhwc: torch.Tensor,
    *,
    norm_layer: str,
    num_groups: int,
    norm_weight: Optional[torch.Tensor],
    norm_bias: Optional[torch.Tensor],
    mod_scale: Optional[torch.Tensor],
    mod_shift: Optional[torch.Tensor],
    eps: float,
    pixel_eps: float = LTX_VAE_PIXEL_NORM_EPS,
    core_num: int,
) -> torch.Tensor:
    if norm_layer == "pixel_norm":
        if mod_scale is not None and mod_shift is not None:
            return run_ltx_vae_pixelnorm_mod_silu(
                x_ndhwc,
                mod_scale,
                mod_shift,
                eps=pixel_eps,
                apply_silu=True,
                core_num=core_num,
            )
        return run_pixelnorm_ndhwc(x_ndhwc, eps=pixel_eps, apply_silu=True, core_num=core_num)
    if norm_layer == "group_norm":
        if norm_weight is None or norm_bias is None:
            raise ValueError("group_norm requires norm_weight and norm_bias")
        return run_groupnorm_ndhwc(
            x_ndhwc,
            norm_weight,
            norm_bias,
            num_groups=num_groups,
            eps=eps,
            apply_silu=True,
            mod_scale=mod_scale,
            mod_shift=mod_shift,
            core_num=core_num,
        )
    raise ValueError(f"unsupported norm_layer: {norm_layer!r}")


def run_ltx_vae_resnet_block3d(
    x_ndhwc: torch.Tensor,
    weights: LtxVaeResnetBlockWeights,
    *,
    causal: bool = False,
    norm_layer: str = "pixel_norm",
    num_groups: int = 32,
    spatial_pad_mode: str = "reflect",
    eps: float = LTX_VAE_NORM_EPS,
    core_num: int = 4,
) -> torch.Tensor:
    """Execute one LTX ``ResnetBlock3D`` in ``NDHWC`` on 4 AX8860 cores."""
    x_c = x_ndhwc.contiguous()
    pad, t_mode = _vae_conv_pad_spec(causal)
    in_ch = x_c.shape[-1]
    out_ch = weights.conv1_weight.shape[0]

    h = _apply_vae_norm_act(
        x_c,
        norm_layer=norm_layer,
        num_groups=num_groups,
        norm_weight=weights.norm1_weight,
        norm_bias=weights.norm1_bias,
        mod_scale=weights.scale1,
        mod_shift=weights.shift1,
        eps=eps,
        core_num=core_num,
    )
    h = run_conv3d_ndhwc(
        h,
        weights.conv1_weight,
        weights.conv1_bias,
        stride=(1, 1, 1),
        padding=pad,
        temporal_pad_mode=t_mode,
        spatial_pad_mode=spatial_pad_mode,
        core_num=core_num,
    )
    h = _apply_vae_norm_act(
        h,
        norm_layer=norm_layer,
        num_groups=num_groups,
        norm_weight=weights.norm2_weight,
        norm_bias=weights.norm2_bias,
        mod_scale=weights.scale2,
        mod_shift=weights.shift2,
        eps=eps,
        core_num=core_num,
    )
    h = run_conv3d_ndhwc(
        h,
        weights.conv2_weight,
        weights.conv2_bias,
        stride=(1, 1, 1),
        padding=pad,
        temporal_pad_mode=t_mode,
        spatial_pad_mode=spatial_pad_mode,
        core_num=core_num,
    )

    if in_ch != out_ch:
        if weights.norm3_weight is None or weights.norm3_bias is None or weights.shortcut_weight is None:
            raise ValueError("channel-changing ResnetBlock3D requires norm3 and shortcut weights")
        # Upstream ResnetBlock3D uses GroupNorm(num_groups=1, eps=1e-6) before 1x1x1 conv_shortcut.
        skip = run_groupnorm_ndhwc(
            x_c,
            weights.norm3_weight,
            weights.norm3_bias,
            num_groups=1,
            eps=eps,
            apply_silu=False,
            core_num=core_num,
        )
        return run_pointwise_conv3d_ndhwc(
            skip,
            weights.shortcut_weight,
            weights.shortcut_bias,
            residual=h,
            core_num=core_num,
        )
    return run_h3_upscaler_residual_add(x_c, h, core_num=core_num)


def run_ltx_vae_depth_to_space_upsample(
    x_ndhwc: torch.Tensor,
    weights: LtxVaeDepthToSpaceWeights,
    *,
    causal: bool = False,
    spatial_pad_mode: str = "reflect",
    core_num: int = 4,
) -> torch.Tensor:
    """Execute one LTX ``DepthToSpaceUpsample`` block in ``NDHWC`` on 4 AX8860 cores."""
    x_c = x_ndhwc.contiguous()
    pad, t_mode = _vae_conv_pad_spec(causal)
    p1, p2, p3 = weights.stride
    drop_first = p1 == 2

    h = run_conv3d_ndhwc(
        x_c,
        weights.conv_weight,
        weights.conv_bias,
        stride=(1, 1, 1),
        padding=pad,
        temporal_pad_mode=t_mode,
        spatial_pad_mode=spatial_pad_mode,
        core_num=core_num,
    )
    h = run_depth_to_space_3d_ndhwc(h, stride=(p1, p2, p3), drop_first_frame=drop_first, core_num=core_num)
    if not weights.residual:
        return h

    skip_base = run_depth_to_space_3d_ndhwc(x_c, stride=(p1, p2, p3), drop_first_frame=drop_first, core_num=core_num)
    num_repeat = (p1 * p2 * p3) // weights.out_channels_reduction_factor
    total_rows = h.numel() // h.shape[-1]
    out = torch.empty_like(h)
    row_tile = _select_row_tile(total_rows, h.shape[-1], core_num, None)
    ensure_brun_session()
    ltx_vae_repeat_residual_add_kernel[core_num](
        h.reshape(total_rows, h.shape[-1]),
        skip_base.reshape(total_rows, skip_base.shape[-1]),
        out.reshape(total_rows, h.shape[-1]),
        int(num_repeat),
        int(row_tile),
    )
    return out


def run_ltx_conv_video_decoder(
    latent_ndhwc: torch.Tensor,
    *,
    std_of_means: Optional[torch.Tensor] = None,
    mean_of_means: Optional[torch.Tensor] = None,
    conv_in_weight: torch.Tensor,
    conv_in_bias: torch.Tensor,
    up_blocks: Sequence[LtxVaeResnetBlockWeights | LtxVaeDepthToSpaceWeights],
    conv_out_weight: torch.Tensor,
    conv_out_bias: torch.Tensor,
    conv_norm_out_weight: Optional[torch.Tensor] = None,
    conv_norm_out_bias: Optional[torch.Tensor] = None,
    last_scale: Optional[torch.Tensor] = None,
    last_shift: Optional[torch.Tensor] = None,
    patch_size_hw: int = 4,
    causal: bool = False,
    norm_layer: str = "pixel_norm",
    num_groups: int = 32,
    spatial_pad_mode: str = "reflect",
    core_num: int = 4,
    skip_unpatchify: bool = False,
) -> torch.Tensor:
    """Execute one tile/full pass of LTX ``ConvVideoDecoder`` in ``NDHWC``."""
    pad, t_mode = _vae_conv_pad_spec(causal)
    # 1. PerChannelStatistics.un_normalize: x * std_of_means + mean_of_means
    if std_of_means is not None and mean_of_means is not None:
        h = run_h3_upscaler_norm_denorm(
            latent_ndhwc,
            mean_of_means.to(dtype=torch.bfloat16, device=latent_ndhwc.device),
            std_of_means.to(dtype=torch.bfloat16, device=latent_ndhwc.device),
            denormalize=True,
            core_num=core_num,
        )
    else:
        h = latent_ndhwc
    # 2. conv_in
    h = run_conv3d_ndhwc(
        h,
        conv_in_weight,
        conv_in_bias,
        stride=(1, 1, 1),
        padding=pad,
        temporal_pad_mode=t_mode,
        spatial_pad_mode=spatial_pad_mode,
        core_num=core_num,
    )
    # 3. up_blocks
    for blk in up_blocks:
        if isinstance(blk, LtxVaeResnetBlockWeights):
            h = run_ltx_vae_resnet_block3d(
                h,
                blk,
                causal=causal,
                norm_layer=norm_layer,
                num_groups=num_groups,
                spatial_pad_mode=spatial_pad_mode,
                eps=LTX_VAE_NORM_EPS,
                core_num=core_num,
            )
        else:
            h = run_ltx_vae_depth_to_space_upsample(
                h,
                blk,
                causal=causal,
                spatial_pad_mode=spatial_pad_mode,
                core_num=core_num,
            )
    # 4. conv_norm_out (+ optional last_scale/shift) + SiLU + conv_out
    h = _apply_vae_norm_act(
        h,
        norm_layer=norm_layer,
        num_groups=num_groups,
        norm_weight=conv_norm_out_weight,
        norm_bias=conv_norm_out_bias,
        mod_scale=last_scale,
        mod_shift=last_shift,
        eps=LTX_VAE_NORM_EPS,
        core_num=core_num,
    )
    h = run_conv3d_ndhwc(
        h,
        conv_out_weight,
        conv_out_bias,
        stride=(1, 1, 1),
        padding=pad,
        temporal_pad_mode=t_mode,
        spatial_pad_mode=spatial_pad_mode,
        core_num=core_num,
    )
    # 5. Direct-NDHWC unpatchify -> [1, F, H, W, 3]
    if skip_unpatchify:
        return h
    return run_ltx_vae_unpatchify_ndhwc(h, patch_size_hw=patch_size_hw, core_num=core_num)


def _trapezoidal_mask_1d(
    length: int, ramp_left: int, ramp_right: int, *, left_starts_from_0: bool = False
) -> torch.Tensor:
    """Match ``ltx_core.tiling.compute_trapezoidal_mask_1d``."""
    ramp_left = max(0, min(ramp_left, length))
    ramp_right = max(0, min(ramp_right, length))
    mask = torch.ones(length, dtype=torch.float32)
    if ramp_left > 0:
        interval = ramp_left + 1 if left_starts_from_0 else ramp_left + 2
        fade_in = torch.linspace(0.0, 1.0, interval, dtype=torch.float32)[:-1]
        if not left_starts_from_0:
            fade_in = fade_in[1:]
        mask[:ramp_left] *= fade_in
    if ramp_right > 0:
        fade_out = torch.linspace(1.0, 0.0, steps=ramp_right + 2, dtype=torch.float32)[1:-1]
        mask[-ramp_right:] *= fade_out
    return mask.clamp_(0.0, 1.0)


def _split_intervals(dim_size: int, tile_size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Split ``dim_size`` into ``(start, end, left_ramp, right_ramp)`` intervals."""
    if tile_size <= 0 or dim_size <= tile_size:
        return [(0, dim_size, 0, 0)]
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= overlap < tile_size ({tile_size})")
    step = tile_size - overlap
    amount = (dim_size + tile_size - 2 * overlap - 1) // step
    out: list[tuple[int, int, int, int]] = [(0, tile_size, 0, overlap)]
    for i in range(1, amount - 1):
        s = i * step
        out.append((s, s + tile_size, overlap, overlap))
    out.append(((amount - 1) * step, dim_size, overlap, 0))
    return out


def _split_temporal_causal_intervals(dim_size: int, tile_size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Match ``ltx_core.tiling.split_temporal_causal`` for causal temporal VAE decoding.

    When more than one temporal tile is produced, each tile after the first shifts
    ``start`` back by 1 latent frame and widens ``left_ramp`` by 1 so the dropped
    causal first frame of tile ``i > 0`` falls at weight 0 of its trapezoidal fade-in.
    """
    base = _split_intervals(dim_size, tile_size, overlap)
    if len(base) <= 1:
        return base
    return [base[0]] + [(s - 1, e, lr + 1, rr) for (s, e, lr, rr) in base[1:]]


def _map_temporal_slice(
    begin: int,
    end: int,
    left_ramp: int,
    right_ramp: int,
    t_scale: int,
) -> tuple[int, int, torch.Tensor]:
    """Match ``ltx_core.model.video_vae.video_vae.map_temporal_slice``."""
    if t_scale == 1:
        return begin, end, _trapezoidal_mask_1d(end - begin, left_ramp, right_ramp, left_starts_from_0=True)
    start = begin * t_scale
    stop = 1 + (end - 1) * t_scale
    out_lr = 0 if left_ramp == 0 else 1 + (left_ramp - 1) * t_scale
    out_rr = right_ramp * t_scale
    return start, stop, _trapezoidal_mask_1d(stop - start, out_lr, out_rr, left_starts_from_0=True)


def run_ltx_conv_video_decoder_tiled(
    latent_ndhwc: torch.Tensor,
    *,
    std_of_means: torch.Tensor,
    mean_of_means: torch.Tensor,
    conv_in_weight: torch.Tensor,
    conv_in_bias: torch.Tensor,
    up_blocks: Sequence[LtxVaeResnetBlockWeights | LtxVaeDepthToSpaceWeights],
    conv_out_weight: torch.Tensor,
    conv_out_bias: torch.Tensor,
    conv_norm_out_weight: Optional[torch.Tensor] = None,
    conv_norm_out_bias: Optional[torch.Tensor] = None,
    last_scale: Optional[torch.Tensor] = None,
    last_shift: Optional[torch.Tensor] = None,
    patch_size_hw: int = 4,
    causal: bool = False,
    norm_layer: str = "pixel_norm",
    num_groups: int = 32,
    spatial_pad_mode: str = "reflect",
    tile_t_latent: Optional[int] = None,
    overlap_t_latent: int = 0,
    causal_temporal: bool = True,
    tile_h_latent: Optional[int] = None,
    overlap_h_latent: int = 0,
    tile_w_latent: Optional[int] = None,
    overlap_w_latent: int = 0,
    core_num: int = 4,
) -> torch.Tensor:
    """Spatio-temporally tiled ``ConvVideoDecoder`` with trapezoidal overlap blending in ``NDHWC``.

    Decodes each ``(T, H, W)`` tile through ``run_ltx_conv_video_decoder`` on AX8860
    and blends temporal + spatial overlaps in FP32 matching ``ltx_core.tiling`` and
    ``ConvVideoDecoder.tiled_decode`` (including causal temporal tile shifting and
    ``left_starts_from_0=True`` temporal ramps for ``P0-CORR-04``).
    """
    if latent_ndhwc.ndim != 5 or latent_ndhwc.shape[0] != 1:
        raise ValueError(f"latent_ndhwc must be [1,F,H,W,C], got {tuple(latent_ndhwc.shape)}")
    _, f_lat, h_lat, w_lat, _ = latent_ndhwc.shape
    t_scale = 1
    h_scale = patch_size_hw
    w_scale = patch_size_hw
    for blk in up_blocks:
        if isinstance(blk, LtxVaeDepthToSpaceWeights):
            t_scale *= blk.stride[0]
            h_scale *= blk.stride[1]
            w_scale *= blk.stride[2]

    t_tile = tile_t_latent or f_lat
    t_ivs = (
        _split_temporal_causal_intervals(f_lat, t_tile, overlap_t_latent)
        if causal_temporal
        else _split_intervals(f_lat, t_tile, overlap_t_latent)
    )
    h_ivs = _split_intervals(h_lat, tile_h_latent or h_lat, overlap_h_latent)
    w_ivs = _split_intervals(w_lat, tile_w_latent or w_lat, overlap_w_latent)
    if len(t_ivs) == 1 and len(h_ivs) == 1 and len(w_ivs) == 1:
        return run_ltx_conv_video_decoder(
            latent_ndhwc,
            std_of_means=std_of_means,
            mean_of_means=mean_of_means,
            conv_in_weight=conv_in_weight,
            conv_in_bias=conv_in_bias,
            up_blocks=up_blocks,
            conv_out_weight=conv_out_weight,
            conv_out_bias=conv_out_bias,
            conv_norm_out_weight=conv_norm_out_weight,
            conv_norm_out_bias=conv_norm_out_bias,
            last_scale=last_scale,
            last_shift=last_shift,
            patch_size_hw=patch_size_hw,
            causal=causal,
            norm_layer=norm_layer,
            num_groups=num_groups,
            spatial_pad_mode=spatial_pad_mode,
            core_num=core_num,
        )

    out_f = (f_lat - 1) * t_scale + 1 if t_scale > 1 else f_lat
    out_h = h_lat * h_scale
    out_w = w_lat * w_scale
    out_c = conv_out_weight.shape[0] // (patch_size_hw * patch_size_hw)
    dev = latent_ndhwc.device
    lat_host = latent_ndhwc.cpu() if dev.type != "cpu" else latent_ndhwc
    accum = torch.zeros((1, out_f, out_h, out_w, out_c), dtype=torch.float32)
    weights = torch.zeros((1, out_f, out_h, out_w, 1), dtype=torch.float32)

    for ts, te, t_lr, t_rr in t_ivs:
        out_ts, out_te, tm_1d = _map_temporal_slice(ts, te, t_lr, t_rr, t_scale)
        tm = tm_1d.view(1, -1, 1, 1, 1)
        for hs, he, h_lr, h_rr in h_ivs:
            hm = _trapezoidal_mask_1d((he - hs) * h_scale, h_lr * h_scale, h_rr * h_scale).view(1, 1, -1, 1, 1)
            for ws, we, w_lr, w_rr in w_ivs:
                wm = _trapezoidal_mask_1d((we - ws) * w_scale, w_lr * w_scale, w_rr * w_scale).view(1, 1, 1, -1, 1)
                tile_in = lat_host[:, ts:te, hs:he, ws:we, :].contiguous().to(dev)
                tile_out = run_ltx_conv_video_decoder(
                    tile_in,
                    std_of_means=std_of_means,
                    mean_of_means=mean_of_means,
                    conv_in_weight=conv_in_weight,
                    conv_in_bias=conv_in_bias,
                    up_blocks=up_blocks,
                    conv_out_weight=conv_out_weight,
                    conv_out_bias=conv_out_bias,
                    conv_norm_out_weight=conv_norm_out_weight,
                    conv_norm_out_bias=conv_norm_out_bias,
                    last_scale=last_scale,
                    last_shift=last_shift,
                    patch_size_hw=patch_size_hw,
                    causal=causal,
                    norm_layer=norm_layer,
                    num_groups=num_groups,
                    spatial_pad_mode=spatial_pad_mode,
                    core_num=core_num,
                )
                tile_host = tile_out.cpu() if dev.type != "cpu" else tile_out
                actual_t = min(out_te - out_ts, tile_host.shape[1], out_f - out_ts)
                mask3d = tm[:, :actual_t, :, :, :] * hm * wm
                accum[:, out_ts : out_ts + actual_t, hs * h_scale : he * h_scale, ws * w_scale : we * w_scale, :] += (
                    tile_host[:, :actual_t, :, :, :].float() * mask3d
                )
                weights[
                    :, out_ts : out_ts + actual_t, hs * h_scale : he * h_scale, ws * w_scale : we * w_scale, :
                ] += mask3d

    return (accum / weights.clamp(min=1e-8)).to(dtype=torch.bfloat16).contiguous().to(dev)
