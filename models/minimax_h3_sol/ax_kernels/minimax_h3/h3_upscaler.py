"""H3 x2 LatentResizer3D AX8860 DSL kernels and streaming orchestration.

Implements Model 1 of the Sol-H3-Spark Stage 2 delta stack
(``LBH-123-AI/Minimax_h3_latent_Upscaler`` pure-3D conv backbone):

* ``h3_upscaler_norm_denorm_kernel``: author node ``N(x) = (x - mean) / std``
  and ``D(y) = y * std + mean`` channel normalization roundtrip;
* ``h3_upscaler_residual_add_kernel``: 4-core elementwise residual addition;
* ``run_h3_upscaler_resblock3d`` & ``run_h3_upscaler_temporal_conv``: building
  blocks composed from M0 ``norm3d_common`` and ``conv3d_common``;
* ``run_h3_upscaler_segment`` & ``run_h3_upscaler``: full ``LatentResizer3D``
  pipeline with precomputed ``scale_embed`` AdaLN modulations and exact
  temporal chunking (``chunk=32, overlap=5`` with replicate boundary padding
  and linear ramp overlap blending).

All learned weights, biases, and normalization statistics are runtime ABI
inputs.  The DSL builders use ``assert`` for shape invariants, so tracing must
run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Sequence

import torch
import torch.nn.functional as F

import axnn.dsl as ax

from .common import _require_bf16
from .conv3d_common import run_bilinear_upsample2x_ndhwc
from .conv3d_common import run_conv3d_ndhwc
from .conv3d_common import run_depthwise_temporal_conv3d_ndhwc
from .conv3d_common import run_pointwise_conv3d_ndhwc
from .conv3d_fused import run_conv3d_ndhwc_prepacked
from .norm3d_common import _check_same_device
from .norm3d_common import _range_row_indices
from .norm3d_common import _row_shard
from .norm3d_common import _scalar_i32
from .norm3d_common import _select_row_tile
from .norm3d_common import _uniform_range_split
from .norm3d_common import _uniform_range_unroll
from .norm3d_common import run_groupnorm_ndhwc
from .runtime import ensure_brun_session
from .spark_stage2_ref import H3_LATENTS_MEAN
from .spark_stage2_ref import H3_LATENTS_STD
from .spark_stage2_ref import h3_upscaler_temporal_chunk_plan

UPSCALER_NORM_EPS = 1e-5


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_UPSCALER_NORM_DUMP_PATH", "/tmp/minimax_h3_upscaler_norm"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def h3_upscaler_norm_denorm_kernel(x, mean, std, output, denormalize, row_tile):
    """Apply author-node per-channel ``N(x) = (x - mean)/std`` or ``D(x) = x*std + mean``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and x.shape == output.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, channels = x.shape
    assert mean.shape == (channels,) and std.shape == (channels,)

    # cast: mean/std [C] BF16 -> mean_f/std_f [1,C] FP32.
    mean_f = ax.dsl.cast(ax.dsl.load(mean), dtype=ax.fp32).reshape(1, channels)
    std_f = ax.dsl.cast(ax.dsl.load(std), dtype=ax.fp32).reshape(1, channels)
    if not denormalize:
        # reciprocal: std_f [1,C] FP32 -> inv_std [1,C] FP32.
        inv_std = ax.dsl.reciprocal(std_f, output_dtype=ax.fp32)

    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output

    def _apply_tile(x_tile):
        # cast: x_tile [rows,C] BF16 -> x_f [rows,C] FP32.
        x_f = ax.dsl.cast(x_tile, dtype=ax.fp32)
        if denormalize:
            scaled = ax.dsl.mul(x_f, std_f, output_dtype=ax.fp32)
            return ax.dsl.add(scaled, mean_f, output_dtype=ax.bf16)
        centered = ax.dsl.sub(x_f, mean_f, output_dtype=ax.fp32)
        return ax.dsl.mul(centered, inv_std, output_dtype=ax.bf16)

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "up_nd_idx")
        start = _scalar_i32(0, "up_nd_start")
        stop = _scalar_i32(full_tiles, "up_nd_stop")
        step = _scalar_i32(1, "up_nd_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="up_nd")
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
    dump_path=os.environ.get("MINIMAX_H3_UPSCALER_ADD_DUMP_PATH", "/tmp/minimax_h3_upscaler_add"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def h3_upscaler_residual_add_kernel(a, b, output, row_tile):
    """4-core tiled BF16 residual add ``output = a + b`` on flattened ``[N, C]``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(a.shape) == 2 and a.shape == b.shape and a.shape == output.shape
    assert a.dtype == ax.bf16 and b.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, _ = a.shape
    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "up_add_idx")
        start = _scalar_i32(0, "up_add_start")
        stop = _scalar_i32(full_tiles, "up_add_stop")
        step = _scalar_i32(1, "up_add_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="up_add")
            a_tile = ax.dsl.index_select(a, rows, dim=0)
            b_tile = ax.dsl.index_select(b, rows, dim=0)
            sum_tile = ax.dsl.add(a_tile, b_tile, output_dtype=ax.bf16)
            ax.dsl.select_scatter(sum_tile, rows, dim=0, r=output)
            return output

        ax.dsl.range(
            idx, start, stop, step, body, output, unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num)
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        a_tile = ax.dsl.load(a[r0:r1, :])
        b_tile = ax.dsl.load(b[r0:r1, :])
        sum_tile = ax.dsl.add(a_tile, b_tile, output_dtype=ax.bf16)
        ax.dsl.store(sum_tile, r=output[r0:r1, :])
    return output


@dataclass
class H3UpscalerResBlockWeights:
    """Runtime BF16 weight tensors and precomputed modulation for ``ResBlockEmb3D``."""

    in_norm_weight: torch.Tensor
    in_norm_bias: torch.Tensor
    in_conv_weight: torch.Tensor
    in_conv_bias: torch.Tensor
    out_norm_weight: torch.Tensor
    out_norm_bias: torch.Tensor
    mod_scale: torch.Tensor
    mod_shift: torch.Tensor
    out_conv_weight: torch.Tensor
    out_conv_bias: torch.Tensor


@dataclass
class H3UpscalerTemporalConvWeights:
    """Runtime BF16 weight tensors for ``TemporalConv``."""

    norm_weight: torch.Tensor
    norm_bias: torch.Tensor
    dw_weight: torch.Tensor
    dw_bias: torch.Tensor
    pw_weight: torch.Tensor
    pw_bias: torch.Tensor


def precompute_resblock_modulation(
    embed_fc1_weight: torch.Tensor,
    embed_fc1_bias: torch.Tensor,
    embed_fc2_weight: torch.Tensor,
    embed_fc2_bias: torch.Tensor,
    block_emb_weights: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    scale: float = 2.0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Precompute per-ResBlock ``(mod_scale, mod_shift)`` BF16 vectors for fixed ``scale``."""
    device = embed_fc1_weight.device
    s_in = torch.tensor([[scale - 1.0]], dtype=torch.float32, device=device)
    emb = F.linear(s_in, embed_fc1_weight.float(), embed_fc1_bias.float())
    emb = F.silu(emb)
    emb = F.linear(emb, embed_fc2_weight.float(), embed_fc2_bias.float())
    emb_act = F.silu(emb)
    modulations: list[tuple[torch.Tensor, torch.Tensor]] = []
    for w, b in block_emb_weights:
        out = F.linear(emb_act, w.float(), b.float()).squeeze(0)
        mod_scale, mod_shift = out.chunk(2, dim=0)
        modulations.append((mod_scale.to(torch.bfloat16).contiguous(), mod_shift.to(torch.bfloat16).contiguous()))
    return modulations


def run_h3_upscaler_norm_denorm(
    x_ndhwc: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    denormalize: bool = False,
    core_num: int = 4,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch author-node ``N(x)`` or ``D(y)`` per-channel normalization in ``NDHWC``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x_ndhwc.ndim != 5 or x_ndhwc.shape[0] != 1 or x_ndhwc.dtype != torch.bfloat16:
        raise ValueError(f"x_ndhwc must be BF16 [1,D,H,W,C], got {tuple(x_ndhwc.shape)} {x_ndhwc.dtype}")
    x_c = x_ndhwc.contiguous()
    channels = x_c.shape[-1]
    total_rows = x_c.numel() // channels
    mean_c = mean.contiguous()
    std_c = std.contiguous()
    _require_bf16("mean", mean_c, (channels,))
    _require_bf16("std", std_c, (channels,))
    out = torch.empty_like(x_c) if output is None else output
    _require_bf16("output", out, x_c.shape)
    row_tile = _select_row_tile(total_rows, channels, core_num, None)
    ensure_brun_session()
    h3_upscaler_norm_denorm_kernel[core_num](
        x_c.reshape(total_rows, channels),
        mean_c,
        std_c,
        out.reshape(total_rows, channels),
        bool(denormalize),
        int(row_tile),
    )
    return out


def run_h3_upscaler_residual_add(
    a_ndhwc: torch.Tensor,
    b_ndhwc: torch.Tensor,
    *,
    core_num: int = 4,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch 4-core BF16 residual add on ``NDHWC`` tensors."""
    a_c = a_ndhwc.contiguous()
    b_c = b_ndhwc.contiguous()
    if a_c.shape != b_c.shape or a_c.dtype != torch.bfloat16 or b_c.dtype != torch.bfloat16:
        raise ValueError(f"residual inputs must match in BF16, got {a_c.shape} and {b_c.shape}")
    channels = a_c.shape[-1]
    total_rows = a_c.numel() // channels
    out = torch.empty_like(a_c) if output is None else output
    _require_bf16("output", out, a_c.shape)
    row_tile = _select_row_tile(total_rows, channels, core_num, None)
    ensure_brun_session()
    h3_upscaler_residual_add_kernel[core_num](
        a_c.reshape(total_rows, channels),
        b_c.reshape(total_rows, channels),
        out.reshape(total_rows, channels),
        int(row_tile),
    )
    return out


def run_h3_upscaler_resblock3d(
    x_ndhwc: torch.Tensor,
    weights: H3UpscalerResBlockWeights,
    *,
    num_groups: int = 32,
    eps: float = UPSCALER_NORM_EPS,
    core_num: int = 4,
    prepacked_weights: bool = False,
    scratch_a: torch.Tensor | None = None,
    scratch_b: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one ``ResBlockEmb3D`` in ``NDHWC`` on 4 AX8860 cores."""
    x_c = x_ndhwc.contiguous()
    buf_a = torch.empty_like(x_c) if scratch_a is None else scratch_a
    buf_b = torch.empty_like(x_c) if scratch_b is None else scratch_b
    out = torch.empty_like(x_c) if output is None else output

    run_groupnorm_ndhwc(
        x_c,
        weights.in_norm_weight,
        weights.in_norm_bias,
        num_groups=num_groups,
        eps=eps,
        apply_silu=True,
        core_num=core_num,
        output=buf_a,
    )
    if prepacked_weights:
        run_conv3d_ndhwc_prepacked(
            buf_a,
            weights.in_conv_weight,
            weights.in_conv_bias,
            padding=(1, 1, 1, 1, 1, 1),
            temporal_pad_mode="zeros",
            spatial_pad_mode="zeros",
            core_num=core_num,
            output=buf_b,
        )
    else:
        run_conv3d_ndhwc(
            buf_a,
            weights.in_conv_weight,
            weights.in_conv_bias,
            stride=(1, 1, 1),
            padding=(1, 1, 1, 1, 1, 1),
            core_num=core_num,
            output=buf_b,
        )
    run_groupnorm_ndhwc(
        buf_b,
        weights.out_norm_weight,
        weights.out_norm_bias,
        num_groups=num_groups,
        eps=eps,
        apply_silu=True,
        mod_scale=weights.mod_scale,
        mod_shift=weights.mod_shift,
        core_num=core_num,
        output=buf_a,
    )
    if prepacked_weights:
        return run_conv3d_ndhwc_prepacked(
            buf_a,
            weights.out_conv_weight,
            weights.out_conv_bias,
            residual=x_c,
            padding=(1, 1, 1, 1, 1, 1),
            temporal_pad_mode="zeros",
            spatial_pad_mode="zeros",
            core_num=core_num,
            output=out,
        )
    run_conv3d_ndhwc(
        buf_a,
        weights.out_conv_weight,
        weights.out_conv_bias,
        stride=(1, 1, 1),
        padding=(1, 1, 1, 1, 1, 1),
        core_num=core_num,
        output=buf_b,
    )
    return run_h3_upscaler_residual_add(x_c, buf_b, core_num=core_num, output=out)


def run_h3_upscaler_temporal_conv(
    x_ndhwc: torch.Tensor,
    weights: H3UpscalerTemporalConvWeights,
    *,
    num_groups: int = 32,
    eps: float = UPSCALER_NORM_EPS,
    core_num: int = 4,
    scratch_a: torch.Tensor | None = None,
    scratch_b: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one ``TemporalConv`` block in ``NDHWC`` on 4 AX8860 cores."""
    x_c = x_ndhwc.contiguous()
    buf_a = torch.empty_like(x_c) if scratch_a is None else scratch_a
    buf_b = torch.empty_like(x_c) if scratch_b is None else scratch_b
    out = torch.empty_like(x_c) if output is None else output
    pad_t = weights.dw_weight.shape[2] // 2

    run_groupnorm_ndhwc(
        x_c,
        weights.norm_weight,
        weights.norm_bias,
        num_groups=num_groups,
        eps=eps,
        apply_silu=True,
        core_num=core_num,
        output=buf_a,
    )
    run_depthwise_temporal_conv3d_ndhwc(
        buf_a,
        weights.dw_weight,
        weights.dw_bias,
        stride_d=1,
        pad_front=pad_t,
        pad_behind=pad_t,
        apply_silu=False,
        core_num=core_num,
        output=buf_b,
    )
    return run_pointwise_conv3d_ndhwc(
        buf_b,
        weights.pw_weight,
        weights.pw_bias,
        residual=x_c,
        core_num=core_num,
        output=out,
    )


def run_h3_upscaler_segment(
    seg_ndhwc: torch.Tensor,
    *,
    conv_in_weight: torch.Tensor,
    conv_in_bias: torch.Tensor,
    in_blocks: Sequence[H3UpscalerResBlockWeights | H3UpscalerTemporalConvWeights],
    out_blocks: Sequence[H3UpscalerResBlockWeights | H3UpscalerTemporalConvWeights],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    conv_out_weight: torch.Tensor,
    conv_out_bias: torch.Tensor,
    num_groups: int = 32,
    core_num: int = 4,
    prepacked_weights: bool = False,
) -> torch.Tensor:
    """Run one temporal segment through ``LatentResizer3D._forward_seg`` in ``NDHWC``."""
    seg_c = seg_ndhwc.contiguous()
    _, t_seg, ih, iw, _ = seg_c.shape
    channels = conv_in_weight.shape[3] if prepacked_weights else conv_in_weight.shape[0]
    dev = seg_c.device

    lo_a = torch.empty((1, t_seg, ih, iw, channels), dtype=torch.bfloat16, device=dev)
    lo_b = torch.empty_like(lo_a)
    lo_s1 = torch.empty_like(lo_a)
    lo_s2 = torch.empty_like(lo_a)

    if prepacked_weights:
        run_conv3d_ndhwc_prepacked(
            seg_c,
            conv_in_weight,
            conv_in_bias,
            padding=(1, 1, 1, 1, 1, 1),
            temporal_pad_mode="zeros",
            spatial_pad_mode="zeros",
            core_num=core_num,
            output=lo_a,
        )
    else:
        run_conv3d_ndhwc(
            seg_c,
            conv_in_weight,
            conv_in_bias,
            stride=(1, 1, 1),
            padding=(1, 1, 1, 1, 1, 1),
            core_num=core_num,
            output=lo_a,
        )
    src, dst = lo_a, lo_b
    for block in in_blocks:
        if isinstance(block, H3UpscalerResBlockWeights):
            run_h3_upscaler_resblock3d(
                src,
                block,
                num_groups=num_groups,
                core_num=core_num,
                prepacked_weights=prepacked_weights,
                scratch_a=lo_s1,
                scratch_b=lo_s2,
                output=dst,
            )
        else:
            run_h3_upscaler_temporal_conv(
                src,
                block,
                num_groups=num_groups,
                core_num=core_num,
                scratch_a=lo_s1,
                scratch_b=lo_s2,
                output=dst,
            )
        src, dst = dst, src

    hi_a = torch.empty((1, t_seg, 2 * ih, 2 * iw, channels), dtype=torch.bfloat16, device=dev)
    run_bilinear_upsample2x_ndhwc(src, core_num=core_num, output=hi_a)
    del lo_a, lo_b, lo_s1, lo_s2

    hi_b = torch.empty_like(hi_a)
    hi_s1 = torch.empty_like(hi_a)
    hi_s2 = torch.empty_like(hi_a)
    src, dst = hi_a, hi_b
    for block in out_blocks:
        if isinstance(block, H3UpscalerResBlockWeights):
            run_h3_upscaler_resblock3d(
                src,
                block,
                num_groups=num_groups,
                core_num=core_num,
                prepacked_weights=prepacked_weights,
                scratch_a=hi_s1,
                scratch_b=hi_s2,
                output=dst,
            )
        else:
            run_h3_upscaler_temporal_conv(
                src,
                block,
                num_groups=num_groups,
                core_num=core_num,
                scratch_a=hi_s1,
                scratch_b=hi_s2,
                output=dst,
            )
        src, dst = dst, src

    run_groupnorm_ndhwc(
        src,
        norm_out_weight,
        norm_out_bias,
        num_groups=num_groups,
        eps=UPSCALER_NORM_EPS,
        apply_silu=True,
        core_num=core_num,
        output=hi_s1,
    )
    if prepacked_weights:
        return run_conv3d_ndhwc_prepacked(
            hi_s1,
            conv_out_weight,
            conv_out_bias,
            padding=(1, 1, 1, 1, 1, 1),
            temporal_pad_mode="zeros",
            spatial_pad_mode="zeros",
            core_num=core_num,
        )
    return run_conv3d_ndhwc(
        hi_s1,
        conv_out_weight,
        conv_out_bias,
        stride=(1, 1, 1),
        padding=(1, 1, 1, 1, 1, 1),
        core_num=core_num,
    )


def run_h3_upscaler(
    normalized_h3_ndhwc: torch.Tensor,
    *,
    conv_in_weight: torch.Tensor,
    conv_in_bias: torch.Tensor,
    in_blocks: Sequence[H3UpscalerResBlockWeights | H3UpscalerTemporalConvWeights],
    out_blocks: Sequence[H3UpscalerResBlockWeights | H3UpscalerTemporalConvWeights],
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    conv_out_weight: torch.Tensor,
    conv_out_bias: torch.Tensor,
    latents_mean: torch.Tensor | None = None,
    latents_std: torch.Tensor | None = None,
    num_groups: int = 32,
    enable_chunking: bool = True,
    chunk_size: int = 32,
    core_num: int = 4,
    prepacked_weights: bool = False,
) -> torch.Tensor:
    """Execute ``upscale_comfy_normalized_h3`` (``D(model(N(x)))`` + temporal chunking)."""
    x_c = normalized_h3_ndhwc.contiguous()
    _, t_total, ih, iw, in_ch = x_c.shape
    dev = x_c.device

    mean = (
        torch.tensor(H3_LATENTS_MEAN[:in_ch], dtype=torch.bfloat16, device=dev)
        if latents_mean is None
        else latents_mean.to(dtype=torch.bfloat16, device=dev).contiguous()
    )
    std = (
        torch.tensor(H3_LATENTS_STD[:in_ch], dtype=torch.bfloat16, device=dev)
        if latents_std is None
        else latents_std.to(dtype=torch.bfloat16, device=dev).contiguous()
    )

    net_in = run_h3_upscaler_norm_denorm(x_c, mean, std, denormalize=False, core_num=core_num)

    overlap = 0
    for block in in_blocks:
        if isinstance(block, H3UpscalerTemporalConvWeights):
            overlap = int(block.dw_weight.shape[2])
            break

    if not enable_chunking or t_total <= chunk_size:
        raw_out = run_h3_upscaler_segment(
            net_in,
            conv_in_weight=conv_in_weight,
            conv_in_bias=conv_in_bias,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            conv_out_weight=conv_out_weight,
            conv_out_bias=conv_out_bias,
            num_groups=num_groups,
            core_num=core_num,
            prepacked_weights=prepacked_weights,
        )
    else:
        # Replicate-pad temporal ends and blend chunk overlaps on CPU when inputs live
        # on an AXERA device (torch_axera is a DSL runtime, not a full host-op backend).
        net_in_host = net_in.cpu() if dev.type != "cpu" else net_in
        if overlap > 0:
            head_pad = net_in_host[:, :1, :, :, :].repeat(1, overlap, 1, 1, 1)
            tail_pad = net_in_host[:, -1:, :, :, :].repeat(1, overlap, 1, 1, 1)
            padded = torch.cat((head_pad, net_in_host, tail_pad), dim=1).contiguous()
        else:
            padded = net_in_host
        out_accum = torch.zeros((1, t_total, 2 * ih, 2 * iw, in_ch), dtype=torch.float32)
        weight_accum = torch.zeros((1, t_total, 1, 1, 1), dtype=torch.float32)
        for seg in h3_upscaler_temporal_chunk_plan(t_total, chunk_size=chunk_size, overlap=overlap):
            seg_in = padded[:, seg["lo"] : seg["hi"], :, :, :].contiguous().to(dev)
            seg_out = run_h3_upscaler_segment(
                seg_in,
                conv_in_weight=conv_in_weight,
                conv_in_bias=conv_in_bias,
                in_blocks=in_blocks,
                out_blocks=out_blocks,
                norm_out_weight=norm_out_weight,
                norm_out_bias=norm_out_bias,
                conv_out_weight=conv_out_weight,
                conv_out_bias=conv_out_bias,
                num_groups=num_groups,
                core_num=core_num,
                prepacked_weights=prepacked_weights,
            )
            seg_host = seg_out.cpu() if dev.type != "cpu" else seg_out
            valid = seg_host[:, seg["s0"] : seg["s1"], :, :, :].float()
            w_t = seg["weights"].to(dtype=torch.float32).view(1, -1, 1, 1, 1)
            out_accum[:, seg["out_start"] : seg["out_end"]] += valid * w_t
            weight_accum[:, seg["out_start"] : seg["out_end"]] += w_t
        raw_out = (out_accum / weight_accum.clamp(min=1e-8)).to(torch.bfloat16).contiguous().to(dev)

    return run_h3_upscaler_norm_denorm(raw_out, mean, std, denormalize=True, core_num=core_num)
