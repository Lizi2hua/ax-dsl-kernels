"""Shared 3D/2D normalization DSL kernels and OCM helpers for Sol-H3-Spark Stage 2.

This module owns the normalization primitives required across the newly added
Sol-H3-Spark models:

* ``PixelNorm`` (per-location RMS normalization over channels) for LTX
  ``ConvVideoDecoder`` and ``AudioEncoder``;
* exact global two-pass ``GroupNorm`` (with per-group anchor shifting to avoid
  catastrophic cancellation, optional AdaLN modulation, and optional SiLU) for
  ``H3 x2 LatentResizer3D``, ``H3-to-LTX Conv3D Adapter``, and
  ``ConvVideoDecoder`` shortcut norms;
* affine-free ``LayerNorm`` for LTX-2.5 Transformer output heads.

All learned parameters (gamma, beta, modulation scale/shift) are runtime ABI
inputs.  Row sweeps use ``ax.dsl.range`` over full tiles plus a single bounded
static tail so compiled graph size stays O(1) at production video shapes.
Cross-core reductions use collective ``SHARED_OCM`` buffers with tensor-scoped
``pub``/``sub``.  The DSL builders use ``assert`` for shape invariants, so
tracing must run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os

import numpy as np
import torch

from axnn.dsl import parallel as axd
import axnn.dsl as ax

from .common import _require_bf16
from .runtime import ensure_brun_session

NORM_ROW_TILE = 256


def _row_shard(total_rows: int, core_id: int, core_num: int) -> tuple[int, int]:
    """Partition ``total_rows`` into contiguous disjoint slices across cores."""
    base, extra = divmod(total_rows, core_num)
    start = core_id * base + min(core_id, extra)
    count = base + (1 if core_id < extra else 0)
    return start, count


def _scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _range_row_indices(tile_idx, *, row_start: int, row_tile: int, prefix: str):
    """Build ``[row_tile]`` UINT32 row indices ``row_start + tile_idx * row_tile + arange(row_tile)``."""
    stride = _scalar_i32(row_tile, f"{prefix}_stride")
    base_off = _scalar_i32(row_start, f"{prefix}_row_start")
    lane = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.uint32), prefix=f"{prefix}_lane")
    off_i32 = ax.dsl.add(ax.dsl.mul(tile_idx, stride, output_dtype=ax.int32), base_off, output_dtype=ax.int32)
    off_u32 = ax.dsl.cast(off_i32, dtype=ax.uint32)
    return ax.dsl.add(lane, off_u32, output_dtype=ax.uint32)


def _check_same_device(reference: torch.Tensor, **tensors: torch.Tensor | None) -> None:
    for name, tensor in tensors.items():
        if tensor is not None and tensor.device != reference.device:
            raise ValueError(f"{name} device {tensor.device} does not match input device {reference.device}")


def ocm_pixelnorm(x, *, eps: float = 1e-6):
    """Apply per-location RMS normalization over the last dimension in OCM.

    ``x`` has shape ``[..., C]`` in BF16.  Reduction and reciprocal-sqrt stay
    in FP32 while the output returns to ``x.dtype``.
    """
    channels = x.shape[-1]
    # mul: x [...,C] BF16, x [...,C] BF16 -> squared [...,C] FP32.
    squared = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    # sum: squared [...,C] FP32 -> sq_sum [...,1] FP32; reduce C.
    sq_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv_channels = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(channels))
    # mul: sq_sum [...,1] FP32, inv_channels [1] FP32 -> mean_sq [...,1] FP32.
    mean_sq = ax.dsl.mul(sq_sum, inv_channels, output_dtype=ax.fp32)
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    # add: mean_sq [...,1] FP32, eps_t [1] FP32 -> var_eps [...,1] FP32.
    var_eps = ax.dsl.add(mean_sq, eps_t, output_dtype=ax.fp32)
    # sqrt: var_eps [...,1] FP32 -> denom [...,1] FP32.
    denom = ax.dsl.sqrt(var_eps, output_dtype=ax.fp32)
    # div: x [...,C] BF16, denom [...,1] FP32 -> normalized [...,C] BF16.
    return ax.dsl.div(x, denom, output_dtype=x.dtype)


def ocm_layernorm_no_affine(x, *, eps: float = 1e-6):
    """Apply affine-free LayerNorm over the last dimension in OCM.

    ``x`` has shape ``[..., C]`` in BF16.  Mean and centered variance stay in
    FP32 and the normalized output returns to ``x.dtype``.
    """
    channels = x.shape[-1]
    inv_channels = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(channels))
    # sum: x [...,C] BF16 -> row_sum [...,1] FP32; reduce C.
    row_sum = ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32)
    # mul: row_sum [...,1] FP32, inv_channels [1] FP32 -> mean [...,1] FP32.
    mean = ax.dsl.mul(row_sum, inv_channels, output_dtype=ax.fp32)
    # cast: x [...,C] BF16 -> x_fp32 [...,C] FP32.
    x_fp32 = ax.dsl.cast(x, dtype=ax.fp32)
    # sub: x_fp32 [...,C] FP32, mean [...,1] FP32 -> centered [...,C] FP32.
    centered = ax.dsl.sub(x_fp32, mean, output_dtype=ax.fp32)
    # mul: centered [...,C] FP32, centered [...,C] FP32 -> centered_sq [...,C] FP32.
    centered_sq = ax.dsl.mul(centered, centered, output_dtype=ax.fp32)
    # sum: centered_sq [...,C] FP32 -> var_sum [...,1] FP32; reduce C.
    var_sum = ax.dsl.sum(centered_sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
    # mul: var_sum [...,1] FP32, inv_channels [1] FP32 -> var [...,1] FP32.
    var = ax.dsl.mul(var_sum, inv_channels, output_dtype=ax.fp32)
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    # add: var [...,1] FP32, eps_t [1] FP32 -> var_eps [...,1] FP32.
    var_eps = ax.dsl.add(var, eps_t, output_dtype=ax.fp32)
    # sqrt: var_eps [...,1] FP32 -> denom [...,1] FP32.
    denom = ax.dsl.sqrt(var_eps, output_dtype=ax.fp32)
    # div: centered [...,C] FP32, denom [...,1] FP32 -> out [...,C] BF16.
    return ax.dsl.div(centered, denom, output_dtype=x.dtype)


def _uniform_range_split(total_rows: int, local_rows: int, row_tile: int, core_num: int) -> tuple[bool, int, int]:
    """Return ``(emit_range, full_tiles, tail_rows)`` with uniform BlockGraph topology across cores."""
    min_local = total_rows // core_num
    max_local = (total_rows + core_num - 1) // core_num
    # When some cores are idle (total_rows < core_num), every core has at most 1 row;
    # keep all cores on the single-block static path so BlockGraph topology matches.
    if min_local == 0 or max_local < row_tile:
        return False, 0, local_rows
    full_tiles, tail_rows = divmod(local_rows, row_tile)
    any_tail = any((_row_shard(total_rows, c, core_num)[1] % row_tile) > 0 for c in range(core_num))
    if any_tail and tail_rows == 0 and full_tiles > 0:
        full_tiles -= 1
        tail_rows = row_tile
    # If peeling a tail leaves every core with zero full tiles, skip the empty range loop.
    max_full = max(
        (
            (_row_shard(total_rows, c, core_num)[1] // row_tile)
            - (
                1
                if any_tail
                and (_row_shard(total_rows, c, core_num)[1] % row_tile) == 0
                and (_row_shard(total_rows, c, core_num)[1] // row_tile) > 0
                else 0
            )
        )
        for c in range(core_num)
    )
    if max_full <= 0:
        return False, 0, local_rows
    return True, full_tiles, tail_rows


def _uniform_range_unroll(total_rows: int, row_tile: int, core_num: int, max_unroll: int = 2) -> int:
    """Return a core-uniform ``ax.dsl.range`` unroll factor so all cores share BlockGraph topology."""
    if max_unroll <= 1:
        return 1
    any_tail = any((_row_shard(total_rows, c, core_num)[1] % row_tile) > 0 for c in range(core_num))
    min_full = min(
        (
            (_row_shard(total_rows, c, core_num)[1] // row_tile)
            - (
                1
                if any_tail
                and (_row_shard(total_rows, c, core_num)[1] % row_tile) == 0
                and (_row_shard(total_rows, c, core_num)[1] // row_tile) > 0
                else 0
            )
        )
        for c in range(core_num)
    )
    return max_unroll if min_full >= max_unroll else 1


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_PIXELNORM_DUMP_PATH", "/tmp/minimax_h3_pixelnorm"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def pixelnorm_2d_kernel(x, output, eps, apply_silu, row_tile):
    """Apply tiled PixelNorm (and optional SiLU) to flattened ``[N, C]`` BF16."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert x.shape == output.shape
    assert len(x.shape) == 2
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, _ = x.shape
    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output

    any_full_tiles, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if any_full_tiles:
        idx = _scalar_i32(0, "pn_idx")
        start = _scalar_i32(0, "pn_start")
        stop = _scalar_i32(full_tiles, "pn_stop")
        step = _scalar_i32(1, "pn_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="pn")
            tile = ax.dsl.index_select(x, rows, dim=0)
            normalized = ocm_pixelnorm(tile, eps=eps)
            if apply_silu:
                # silu: normalized [row_tile,C] BF16 -> normalized [row_tile,C] BF16.
                normalized = ax.dsl.silu(normalized, output_dtype=ax.bf16)
            ax.dsl.select_scatter(normalized, rows, dim=0, r=output)
            return output

        ax.dsl.range(
            idx, start, stop, step, body, output, unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num)
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        tile = ax.dsl.load(x[r0:r1, :])
        normalized = ocm_pixelnorm(tile, eps=eps)
        if apply_silu:
            # silu: normalized [tail_rows,C] BF16 -> normalized [tail_rows,C] BF16.
            normalized = ax.dsl.silu(normalized, output_dtype=ax.bf16)
        ax.dsl.store(r=output[r0:r1, :], x=normalized)
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LAYERNORM_DUMP_PATH", "/tmp/minimax_h3_layernorm"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def layernorm_no_affine_2d_kernel(x, output, eps, row_tile):
    """Apply tiled affine-free LayerNorm to ``[N, C]`` BF16."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert x.shape == output.shape
    assert len(x.shape) == 2
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, _ = x.shape
    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output

    any_full_tiles, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if any_full_tiles:
        idx = _scalar_i32(0, "ln_idx")
        start = _scalar_i32(0, "ln_start")
        stop = _scalar_i32(full_tiles, "ln_stop")
        step = _scalar_i32(1, "ln_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="ln")
            tile = ax.dsl.index_select(x, rows, dim=0)
            normalized = ocm_layernorm_no_affine(tile, eps=eps)
            ax.dsl.select_scatter(normalized, rows, dim=0, r=output)
            return output

        ax.dsl.range(
            idx, start, stop, step, body, output, unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num)
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        tile = ax.dsl.load(x[r0:r1, :])
        normalized = ocm_layernorm_no_affine(tile, eps=eps)
        ax.dsl.store(r=output[r0:r1, :], x=normalized)
    return output


def _groupnorm_two_pass_body(
    x,
    weight,
    bias,
    mod_scale,
    mod_shift,
    output,
    *,
    num_groups: int,
    eps: float,
    apply_silu: bool,
    row_tile: int,
):
    """Exact global two-pass GroupNorm over ``[N, C]`` flattened NDHWC tensor.

    Uses a per-group FP32 anchor computed from ``x[0:1, :]`` so Pass 1
    accumulates shifted ``sum(x - anchor)`` and ``sum((x - anchor)^2)`` across
    all cores without catastrophic cancellation on large-offset inputs.  Pass 2
    subtracts the global FP32 group mean explicitly before scaling and applies
    optional AdaLN ``*(1 + mod_scale) + mod_shift`` and ``SiLU``.  Both passes
    use ``ax.dsl.range`` plus a bounded static tail for O(1) graph size.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert x.shape == output.shape
    assert len(x.shape) == 2
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, channels = x.shape
    assert total_rows > 0 and channels % num_groups == 0
    group_channels = channels // num_groups
    assert weight.shape == (channels,) and bias.shape == (channels,)
    if mod_scale is not None:
        assert mod_shift is not None
        assert mod_scale.shape == (channels,) and mod_shift.shape == (channels,)

    # Collective SHARED_OCM stats buffer: [core_num, 2, G] FP32 (sum_dx, sum_dx2).
    shared_stats = ax.dsl.create_tensor(
        (core_num, 2, num_groups),
        dtype=ax.fp32,
        memory_type=ax.MemoryType.SHARED_OCM,
        name="gn_shared_stats",
    )

    # Identical per-group anchor on all cores from row 0 eliminates catastrophic
    # cancellation in E[(x - anchor)^2] - E[x - anchor]^2 with zero extra pass.
    first_row = ax.dsl.reshape(
        ax.dsl.cast(ax.dsl.load(x[0:1, :]), dtype=ax.fp32), shape=(1, num_groups, group_channels)
    )
    inv_gc = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(group_channels))
    # sum/mul: first_row [1,G,Cg] FP32 -> anchor [1,G,1] FP32; reduce Cg.
    anchor = ax.dsl.mul(
        ax.dsl.sum(first_row, dim=-1, keepdim=True, output_dtype=ax.fp32),
        inv_gc,
        output_dtype=ax.fp32,
    )

    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    local_sum = ax.dsl.zeros((1, num_groups), dtype=ax.fp32)
    local_sq = ax.dsl.zeros((1, num_groups), dtype=ax.fp32)

    any_full_tiles, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if any_full_tiles:
        idx1 = _scalar_i32(0, "gn_p1_idx")
        start1 = _scalar_i32(0, "gn_p1_start")
        stop1 = _scalar_i32(full_tiles, "gn_p1_stop")
        step1 = _scalar_i32(1, "gn_p1_step")

        def pass1_body(tile_idx, local_sum, local_sq):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="gn_p1")
            tile = ax.dsl.index_select(x, rows, dim=0)
            grouped = ax.dsl.reshape(ax.dsl.cast(tile, dtype=ax.fp32), shape=(row_tile, num_groups, group_channels))
            # sub: grouped [row_tile,G,Cg] FP32, anchor [1,G,1] FP32 -> dx [row_tile,G,Cg] FP32.
            dx = ax.dsl.sub(grouped, anchor, output_dtype=ax.fp32)
            # sum: dx [row_tile,G,Cg] FP32 -> tile_sum [1,G] FP32; reduce rows & Cg.
            tile_sum = ax.dsl.sum(dx, dim=[0, 2], keepdim=False, output_dtype=ax.fp32).reshape(1, num_groups)
            ax.dsl.add(local_sum, tile_sum, output_dtype=ax.fp32, r=local_sum)
            # mul/sum: dx^2 -> tile_sq [1,G] FP32; reduce rows & Cg.
            dx_sq = ax.dsl.mul(dx, dx, output_dtype=ax.fp32)
            tile_sq = ax.dsl.sum(dx_sq, dim=[0, 2], keepdim=False, output_dtype=ax.fp32).reshape(1, num_groups)
            ax.dsl.add(local_sq, tile_sq, output_dtype=ax.fp32, r=local_sq)
            return local_sum, local_sq

        ax.dsl.range(
            idx1,
            start1,
            stop1,
            step1,
            pass1_body,
            local_sum,
            local_sq,
            unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num),
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        tile = ax.dsl.load(x[r0:r1, :])
        grouped = ax.dsl.reshape(ax.dsl.cast(tile, dtype=ax.fp32), shape=(tail_rows, num_groups, group_channels))
        dx = ax.dsl.sub(grouped, anchor, output_dtype=ax.fp32)
        tile_sum = ax.dsl.sum(dx, dim=[0, 2], keepdim=False, output_dtype=ax.fp32).reshape(1, num_groups)
        ax.dsl.add(local_sum, tile_sum, output_dtype=ax.fp32, r=local_sum)
        dx_sq = ax.dsl.mul(dx, dx, output_dtype=ax.fp32)
        tile_sq = ax.dsl.sum(dx_sq, dim=[0, 2], keepdim=False, output_dtype=ax.fp32).reshape(1, num_groups)
        ax.dsl.add(local_sq, tile_sq, output_dtype=ax.fp32, r=local_sq)

    ax.dsl.move(local_sum.reshape(1, 1, num_groups), r=shared_stats[core_id : core_id + 1, 0:1, :])
    ax.dsl.move(local_sq.reshape(1, 1, num_groups), r=shared_stats[core_id : core_id + 1, 1:2, :])

    if core_num > 1:
        axd.pub(shared_stats)
        axd.sub(shared_stats)

    if local_rows == 0:
        return output

    # sum: shared_stats [core_num,2,G] FP32 -> total_stats [2,G] FP32; reduce core_num.
    total_stats = ax.dsl.sum(shared_stats, dim=0, keepdim=False, output_dtype=ax.fp32)
    inv_count = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(total_rows * group_channels))
    # mul: total_stats[0:1] [1,G] FP32, inv_count [1] FP32 -> mean_dx [1,G,1] FP32.
    mean_dx = ax.dsl.mul(total_stats[0:1, :], inv_count, output_dtype=ax.fp32).reshape(1, num_groups, 1)
    # mul: total_stats[1:2] [1,G] FP32, inv_count [1] FP32 -> mean_dx2 [1,G,1] FP32.
    mean_dx2 = ax.dsl.mul(total_stats[1:2, :], inv_count, output_dtype=ax.fp32).reshape(1, num_groups, 1)
    # add: anchor [1,G,1] FP32, mean_dx [1,G,1] FP32 -> mean [1,G,1] FP32.
    mean = ax.dsl.add(anchor, mean_dx, output_dtype=ax.fp32)
    # sub/maximum: var = max(mean_dx2 - mean_dx^2, 0) [1,G,1] FP32.
    raw_var = ax.dsl.sub(mean_dx2, ax.dsl.mul(mean_dx, mean_dx, output_dtype=ax.fp32), output_dtype=ax.fp32)
    zero_f32 = ax.dsl.zeros((1,), dtype=ax.fp32)
    var = ax.dsl.maximum(raw_var, zero_f32, output_dtype=ax.fp32)
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    # add/sqrt/reciprocal: inv_std = 1 / sqrt(var + eps) [1,G,1] FP32.
    inv_std = ax.dsl.reciprocal(
        ax.dsl.sqrt(ax.dsl.add(var, eps_t, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32
    )

    # Fold per-channel gamma/beta and optional AdaLN scale/shift in FP32 while
    # keeping mean subtraction explicit in Pass 2 for numerical stability.
    gamma = ax.dsl.reshape(ax.dsl.cast(ax.dsl.load(weight), dtype=ax.fp32), shape=(1, num_groups, group_channels))
    beta = ax.dsl.reshape(ax.dsl.cast(ax.dsl.load(bias), dtype=ax.fp32), shape=(1, num_groups, group_channels))
    eff_scale = ax.dsl.mul(inv_std, gamma, output_dtype=ax.fp32)
    eff_bias = beta
    if mod_scale is not None:
        one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
        m_scale = ax.dsl.reshape(
            ax.dsl.cast(ax.dsl.load(mod_scale), dtype=ax.fp32), shape=(1, num_groups, group_channels)
        )
        m_shift = ax.dsl.reshape(
            ax.dsl.cast(ax.dsl.load(mod_shift), dtype=ax.fp32), shape=(1, num_groups, group_channels)
        )
        factor = ax.dsl.add(one_f32, m_scale, output_dtype=ax.fp32)
        eff_scale = ax.dsl.mul(eff_scale, factor, output_dtype=ax.fp32)
        eff_bias = ax.dsl.add(ax.dsl.mul(eff_bias, factor, output_dtype=ax.fp32), m_shift, output_dtype=ax.fp32)

    def _apply_pass2_tile(tile, rows_count: int):
        grouped_f = ax.dsl.reshape(ax.dsl.cast(tile, dtype=ax.fp32), shape=(rows_count, num_groups, group_channels))
        # sub: grouped_f [rows,G,Cg] FP32, mean [1,G,1] FP32 -> centered [rows,G,Cg] FP32.
        centered = ax.dsl.sub(grouped_f, mean, output_dtype=ax.fp32)
        # mul/add: centered * eff_scale + eff_bias -> out_tile [rows,C] BF16.
        scaled = ax.dsl.mul(centered, eff_scale, output_dtype=ax.fp32)
        # Use ax.dsl.reshape so non-16-aligned group_channels (e.g. 752/16=47) repack cleanly.
        out_tile = ax.dsl.reshape(ax.dsl.add(scaled, eff_bias, output_dtype=ax.bf16), shape=(rows_count, channels))
        if apply_silu:
            # silu: out_tile [rows,C] BF16 -> out_tile [rows,C] BF16.
            out_tile = ax.dsl.silu(out_tile, output_dtype=ax.bf16)
        return out_tile

    if any_full_tiles:
        idx2 = _scalar_i32(0, "gn_p2_idx")
        start2 = _scalar_i32(0, "gn_p2_start")
        stop2 = _scalar_i32(full_tiles, "gn_p2_stop")
        step2 = _scalar_i32(1, "gn_p2_step")

        def pass2_body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="gn_p2")
            tile = ax.dsl.index_select(x, rows, dim=0)
            out_tile = _apply_pass2_tile(tile, row_tile)
            ax.dsl.select_scatter(out_tile, rows, dim=0, r=output)
            return output

        ax.dsl.range(
            idx2,
            start2,
            stop2,
            step2,
            pass2_body,
            output,
            unroll_factor=_uniform_range_unroll(total_rows, row_tile, core_num),
        )

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        tile = ax.dsl.load(x[r0:r1, :])
        out_tile = _apply_pass2_tile(tile, tail_rows)
        ax.dsl.store(r=output[r0:r1, :], x=out_tile)
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GROUPNORM_DUMP_PATH", "/tmp/minimax_h3_groupnorm"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def groupnorm_2d_kernel(x, weight, bias, output, num_groups, eps, apply_silu, row_tile):
    """Exact global two-pass GroupNorm (+ optional SiLU) on ``[N, C]`` BF16."""
    _groupnorm_two_pass_body(
        x,
        weight,
        bias,
        None,
        None,
        output,
        num_groups=num_groups,
        eps=eps,
        apply_silu=apply_silu,
        row_tile=row_tile,
    )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_GROUPNORM_MOD_DUMP_PATH", "/tmp/minimax_h3_groupnorm_mod"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def groupnorm_modulated_2d_kernel(
    x,
    weight,
    bias,
    mod_scale,
    mod_shift,
    output,
    num_groups,
    eps,
    apply_silu,
    row_tile,
):
    """Exact global two-pass GroupNorm + AdaLN ``*(1+scale)+shift`` (+ optional SiLU)."""
    _groupnorm_two_pass_body(
        x,
        weight,
        bias,
        mod_scale,
        mod_shift,
        output,
        num_groups=num_groups,
        eps=eps,
        apply_silu=apply_silu,
        row_tile=row_tile,
    )
    return output


def _select_row_tile(total_rows: int, channels: int, core_num: int, requested: int | None) -> int:
    """Choose a row tile that keeps OCM activation buffers bounded (~1.5 MiB)."""
    if requested is not None:
        if requested <= 0:
            raise ValueError(f"row_tile must be positive, got {requested}")
        return requested
    # Each row holds BF16 input + FP32 working copy + BF16 output (~8 B/elem).
    max_rows_by_ocm = max(1, (1536 * 1024) // max(channels * 8, 1))
    local_max = max(1, (total_rows + core_num - 1) // core_num)
    return max(1, min(NORM_ROW_TILE, max_rows_by_ocm, local_max))


def run_pixelnorm_ndhwc(
    x: torch.Tensor,
    *,
    eps: float = 1e-6,
    apply_silu: bool = False,
    core_num: int = 4,
    row_tile: int | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch PixelNorm (+ optional SiLU) on an ``NDHWC`` or ``[N, C]`` BF16 tensor."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim not in (2, 5) or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 rank-2 or rank-5 NDHWC, got shape={tuple(x.shape)} dtype={x.dtype}")
    if x.ndim == 5 and x.shape[0] != 1:
        raise ValueError(f"expected batch size 1 for 5D NDHWC, got {x.shape[0]}")
    if x.numel() == 0:
        raise ValueError("x must be non-empty")
    x_contig = x.contiguous()
    channels = x_contig.shape[-1]
    total_rows = x_contig.numel() // channels
    out = torch.empty_like(x_contig) if output is None else output
    _require_bf16("output", out, x_contig.shape)
    _check_same_device(x_contig, output=out)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    tile = _select_row_tile(total_rows, channels, core_num, row_tile)
    ensure_brun_session()
    pixelnorm_2d_kernel[core_num](
        x_contig.reshape(total_rows, channels),
        out.reshape(total_rows, channels),
        float(eps),
        bool(apply_silu),
        int(tile),
    )
    return out


def run_layernorm_no_affine(
    x: torch.Tensor,
    *,
    eps: float = 1e-6,
    core_num: int = 4,
    row_tile: int | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch affine-free LayerNorm on a ``[N, C]`` or ``[1, N, C]`` BF16 tensor."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim not in (2, 3) or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 rank-2 or rank-3, got shape={tuple(x.shape)} dtype={x.dtype}")
    if x.ndim == 3 and x.shape[0] != 1:
        raise ValueError(f"expected batch size 1 for rank-3 input, got {x.shape[0]}")
    if x.numel() == 0:
        raise ValueError("x must be non-empty")
    x_contig = x.contiguous()
    channels = x_contig.shape[-1]
    total_rows = x_contig.numel() // channels
    out = torch.empty_like(x_contig) if output is None else output
    _require_bf16("output", out, x_contig.shape)
    _check_same_device(x_contig, output=out)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    tile = _select_row_tile(total_rows, channels, core_num, row_tile)
    ensure_brun_session()
    layernorm_no_affine_2d_kernel[core_num](
        x_contig.reshape(total_rows, channels),
        out.reshape(total_rows, channels),
        float(eps),
        int(tile),
    )
    return out


def run_groupnorm_ndhwc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    num_groups: int,
    eps: float = 1e-5,
    apply_silu: bool = False,
    mod_scale: torch.Tensor | None = None,
    mod_shift: torch.Tensor | None = None,
    core_num: int = 4,
    row_tile: int | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch exact global two-pass GroupNorm on an ``NDHWC`` or ``[N, C]`` BF16 tensor."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if num_groups <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim not in (2, 5) or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 rank-2 or rank-5 NDHWC, got shape={tuple(x.shape)} dtype={x.dtype}")
    if x.ndim == 5 and x.shape[0] != 1:
        raise ValueError(f"expected batch size 1 for 5D NDHWC, got {x.shape[0]}")
    if x.numel() == 0:
        raise ValueError("x must be non-empty")
    x_contig = x.contiguous()
    channels = x_contig.shape[-1]
    if channels % num_groups != 0:
        raise ValueError(f"channels {channels} must be divisible by num_groups {num_groups}")
    total_rows = x_contig.numel() // channels
    w_contig = weight.contiguous()
    b_contig = bias.contiguous()
    _require_bf16("weight", w_contig, (channels,))
    _require_bf16("bias", b_contig, (channels,))
    if (mod_scale is None) != (mod_shift is None):
        raise ValueError("mod_scale and mod_shift must both be provided or both be None")
    out = torch.empty_like(x_contig) if output is None else output
    _require_bf16("output", out, x_contig.shape)
    if out.data_ptr() == x_contig.data_ptr():
        raise ValueError("GroupNorm output buffer must not alias input x")
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    _check_same_device(x_contig, weight=w_contig, bias=b_contig, mod_scale=mod_scale, mod_shift=mod_shift, output=out)
    tile = _select_row_tile(total_rows, channels, core_num, row_tile)
    ensure_brun_session()
    x_2d = x_contig.reshape(total_rows, channels)
    out_2d = out.reshape(total_rows, channels)
    if mod_scale is None:
        groupnorm_2d_kernel[core_num](
            x_2d,
            w_contig,
            b_contig,
            out_2d,
            int(num_groups),
            float(eps),
            bool(apply_silu),
            int(tile),
        )
    else:
        ms_contig = mod_scale.contiguous()
        msh_contig = mod_shift.contiguous()
        _require_bf16("mod_scale", ms_contig, (channels,))
        _require_bf16("mod_shift", msh_contig, (channels,))
        groupnorm_modulated_2d_kernel[core_num](
            x_2d,
            w_contig,
            b_contig,
            ms_contig,
            msh_contig,
            out_2d,
            int(num_groups),
            float(eps),
            bool(apply_silu),
            int(tile),
        )
    return out
