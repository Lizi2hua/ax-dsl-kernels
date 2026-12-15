"""H3-to-LTX Conv3D Adapter AX8860 DSL kernels and streaming orchestration.

Implements Model 2 of the Sol-H3-Spark Stage 2 delta stack:

* ``h3_ltx_align_ndhwc_kernel``: fused temporal linear resampling + 3-slot
  nearest temporal packing + Direct-NDHWC 2x2 pixel-unshuffle
  (``[1, 37, 48, 84, 24] -> [1, 17, 24, 42, 384]``);
* ``h3_ltx_adapter_gated_mlp_kernel``: fused 4-core ``in_proj(C -> 2*H)`` +
  ``value * SiLU(gate)`` + ``out_proj(H -> C)`` + residual add using
  ``projection.py`` and ``ax_kernels.utils.activation.silu_gate``;
* ``run_h3_ltx_adapter_block`` & ``run_h3_ltx_adapter``: end-to-end 22-block
  ``H3ToLTXConvAdapter`` orchestrator backed by a reusable ping-pong
  ``H3LtxAdapterStreamContext``.

All learned weights, biases, and normalization parameters are runtime ABI
inputs.  The DSL builders use ``assert`` for shape invariants, so tracing must
run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Sequence

from ax_kernels.utils.activation import silu_gate
import torch

import axnn.dsl as ax

from .common import _publish_for_readers
from .common import _require_bf16
from .conv3d_common import POINTWISE_ROW_TILE
from .conv3d_common import run_conv3d_ndhwc
from .conv3d_common import run_depthwise_temporal_conv3d_ndhwc
from .conv3d_common import run_pointwise_conv3d_ndhwc
from .norm3d_common import _check_same_device
from .norm3d_common import _range_row_indices
from .norm3d_common import _row_shard
from .norm3d_common import _scalar_i32
from .norm3d_common import run_groupnorm_ndhwc
from .projection import project_runtime_weight as _project
from .runtime import ensure_brun_session
from .spark_stage2_ref import build_h3_to_ltx_temporal_plan

ADAPTER_NORM_EPS = 1e-6


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_ADAPTER_ALIGN_DUMP_PATH", "/tmp/minimax_h3_adapter_align"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def h3_ltx_align_ndhwc_kernel(
    x_frames,
    left_indices,
    right_indices,
    lerp_weights,
    slot_indices,
    slot_masks,
    output,
    ih,
    iw,
    channels,
    slots,
):
    """Fused temporal linear resample + nearest-slot pack + 2x2 pixel-unshuffle.

    ``x_frames`` is flattened ``[T_in, H*W*C]`` BF16, ``output`` is
    ``[1, T_out, H//2, W//2, 4*(1+slots)*C]`` BF16.  4 cores shard ``T_out``
    disjointly with zero cross-core synchronization.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert x_frames.dtype == ax.bf16 and output.dtype == ax.bf16
    assert len(x_frames.shape) == 2 and len(output.shape) == 5
    t_in, frame_elems = x_frames.shape
    assert frame_elems == ih * iw * channels
    assert ih % 2 == 0 and iw % 2 == 0
    oh, ow = ih // 2, iw // 2
    t_out = left_indices.shape[0]
    aligned_c = (1 + slots) * channels
    assert output.shape == (1, t_out, oh, ow, aligned_c * 4)
    assert right_indices.shape == (t_out,)
    assert lerp_weights.shape == (t_out,)
    assert slot_indices.shape == (t_out, slots)
    assert slot_masks.shape == (t_out, slots)

    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    t_start, t_count = _row_shard(t_out, core_id, core_num)
    for t_idx in range(t_start, t_start + t_count):
        # Gather left and right frames for linear temporal interpolation.
        l_idx = ax.dsl.load(left_indices[t_idx : t_idx + 1])
        r_idx = ax.dsl.load(right_indices[t_idx : t_idx + 1])
        w_t = ax.dsl.cast(ax.dsl.load(lerp_weights[t_idx : t_idx + 1]), dtype=ax.fp32)
        # sub: one_f32 [1] FP32, w_t [1] FP32 -> one_minus_w [1] FP32.
        one_minus_w = ax.dsl.sub(one_f32, w_t, output_dtype=ax.fp32)

        left_frame = ax.dsl.index_select(x_frames, l_idx, dim=0)
        right_frame = ax.dsl.index_select(x_frames, r_idx, dim=0)
        # mul: left_frame [1,F] BF16, one_minus_w [1] FP32 -> left_part [1,F] FP32.
        left_part = ax.dsl.mul(left_frame, one_minus_w, output_dtype=ax.fp32)
        # mul: right_frame [1,F] BF16, w_t [1] FP32 -> right_part [1,F] FP32.
        right_part = ax.dsl.mul(right_frame, w_t, output_dtype=ax.fp32)
        # add: left_part [1,F] FP32, right_part [1,F] FP32 -> linear [ih,iw,C] BF16.
        linear = ax.dsl.add(left_part, right_part, output_dtype=ax.bf16).reshape(ih, iw, channels)

        parts = [linear]
        for s_idx in range(slots):
            s_frame_idx = ax.dsl.load(slot_indices[t_idx : t_idx + 1, s_idx : s_idx + 1]).reshape(1)
            s_mask = ax.dsl.load(slot_masks[t_idx : t_idx + 1, s_idx : s_idx + 1]).reshape(1)
            slot_frame = ax.dsl.index_select(x_frames, s_frame_idx, dim=0)
            # mul: slot_frame [1,F] BF16, s_mask [1] BF16 -> masked_slot [ih,iw,C] BF16.
            masked_slot = ax.dsl.mul(slot_frame, s_mask, output_dtype=ax.bf16).reshape(ih, iw, channels)
            parts.append(masked_slot)

        # Concatenate [linear, slot_0, ..., slot_{S-1}] -> [ih, iw, aligned_c].
        packed = ax.dsl.concat(*parts, dim=2)
        # Direct-NDHWC 2x2 pixel-unshuffle matching F.pixel_unshuffle channel order (C, r_h, r_w).
        t1 = ax.dsl.transpose(packed.reshape(oh, 2, ow, 2, aligned_c), perm=(0, 2, 1, 3, 4))
        t2 = ax.dsl.transpose(t1.reshape(oh, ow, 4, aligned_c), perm=(0, 1, 3, 2))
        ax.dsl.store(
            t2.reshape(1, 1, oh, ow, aligned_c * 4),
            r=output[0:1, t_idx : t_idx + 1, :, :, :],
        )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_ADAPTER_MLP_DUMP_PATH", "/tmp/minimax_h3_adapter_mlp"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def h3_ltx_adapter_gated_mlp_kernel(
    x_in,
    residual,
    in_proj_weight,
    in_proj_bias,
    out_proj_weight,
    out_proj_bias,
    gated_workspace,
    output,
    row_tile,
):
    """Fused 4-core Adapter gated MLP: ``residual + out_proj(value * SiLU(gate))``.

    Phase 1 shards ``hidden`` across 4 cores, projects ``value`` and ``gate``
    tiles via ``projection.py``, applies ``silu_gate``, and stores the half-width
    activated tensor to ``gated_workspace``.  After tensor-scoped ``pub``/``sub``,
    Phase 2 shards ``channels`` across 4 cores and fuses ``out_proj + residual``.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x_in.shape) == 2 and x_in.shape == residual.shape and x_in.shape == output.shape
    assert x_in.dtype == ax.bf16 and residual.dtype == ax.bf16 and output.dtype == ax.bf16
    assert gated_workspace.dtype == ax.bf16
    total_rows, channels = x_in.shape
    hidden = out_proj_weight.shape[1]
    assert in_proj_weight.shape == (2 * hidden, channels)
    assert in_proj_bias.shape == (2 * hidden,)
    assert out_proj_weight.shape == (channels, hidden)
    assert out_proj_bias.shape == (channels,)
    assert gated_workspace.shape == (total_rows, hidden)
    assert hidden % core_num == 0 and channels % core_num == 0

    hidden_per_core = hidden // core_num
    h0 = core_id * hidden_per_core
    h1 = h0 + hidden_per_core
    val_w = in_proj_weight[h0:h1, :]
    val_b = ax.dsl.load(in_proj_bias[h0:h1])
    gate_w = in_proj_weight[hidden + h0 : hidden + h1, :]
    gate_b = ax.dsl.load(in_proj_bias[hidden + h0 : hidden + h1])

    c_per_core = channels // core_num
    c0 = core_id * c_per_core
    c1 = c0 + c_per_core
    out_w = out_proj_weight[c0:c1, :]
    out_b = ax.dsl.load(out_proj_bias[c0:c1])

    full_tiles, tail_rows = divmod(total_rows, row_tile)
    use_shocm_gated = bool(core_num > 1 and row_tile * hidden * 2 <= 4 * 1024 * 1024)

    # Hoist compact per-core BF16 weights into OCM once when there are enough tiles (>= 8)
    # to amortize the one-time prologue load + barrier, eliminating per-tile DDR weight reloads
    # across all 181 tiles of 15s Adapter (total_rows=46,368) without regressing short calls.
    hoist_w_bytes = (2 * hidden_per_core * channels + c_per_core * hidden) * 2
    hoist_in_out_w = bool(
        full_tiles >= 8
        and hoist_w_bytes <= 2 * 1024 * 1024
        and hidden_per_core % 8 == 0
        and hidden % 16 == 0
        and channels % 16 == 0
    )
    if hoist_in_out_w:
        vg_w_ocm = ax.dsl.create_tensor((2 * hidden_per_core, channels), dtype=ax.bf16, name="adp_vgw")
        ax.dsl.load(in_proj_weight[h0:h1, :], r=vg_w_ocm[:hidden_per_core, :])
        ax.dsl.load(in_proj_weight[hidden + h0 : hidden + h1, :], r=vg_w_ocm[hidden_per_core:, :])
        vg_b_ocm = ax.dsl.concat(val_b, gate_b, dim=0)
        out_w_ocm = ax.dsl.load(out_w)
    else:
        vg_w_ocm = None
        vg_b_ocm = None
        out_w_ocm = None

    def _run_fused_tile(x_tile, res_tile, rows_idx, r0_static: int, rows_count: int, *, in_range_loop: bool, tag: str):
        if hoist_in_out_w:
            # matmul: x_tile [rows,C] BF16 @ vg_w_ocm^T [2*H/4,C] BF16 -> vg [rows,2*H/4] BF16.
            vg = ax.dsl.matmul(x_tile, vg_w_ocm, transposed=True, output_dtype=ax.bf16)
            vg = ax.dsl.add(vg, vg_b_ocm, output_dtype=ax.bf16)
            val = vg[:, :hidden_per_core]
            gate = vg[:, hidden_per_core:]
        else:
            # matmul (project_runtime_weight): x_tile [rows,C] BF16 @ val_w^T -> val [rows,H/4] BF16.
            val = _project(x_tile, val_w, (rows_count, hidden_per_core))
            val = ax.dsl.add(val, val_b, output_dtype=ax.bf16)
            # matmul (project_runtime_weight): x_tile [rows,C] BF16 @ gate_w^T -> gate [rows,H/4] BF16.
            gate = _project(x_tile, gate_w, (rows_count, hidden_per_core))
            gate = ax.dsl.add(gate, gate_b, output_dtype=ax.bf16)
        # silu_gate: val [rows,H/4] BF16 * SiLU(gate [rows,H/4] BF16) -> gated [rows,H/4] BF16.
        gated = silu_gate(val, gate, activation_output_dtype=ax.bf16, output_dtype=ax.bf16)
        if use_shocm_gated:
            # Stage activated hidden states in SHARED_OCM to eliminate DDR gated_workspace round-trips.
            g_tile = ax.dsl.create_tensor((rows_count, hidden), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_gsh")
            ax.dsl.move(gated, r=g_tile[:, h0:h1])
            _publish_for_readers(g_tile, core_num)
        elif rows_idx is not None:
            ax.dsl.select_scatter(gated, rows_idx, dim=0, r=gated_workspace[:, h0:h1])
            _publish_for_readers(gated_workspace, core_num)
            g_tile = ax.dsl.index_select(gated_workspace, rows_idx, dim=0)
        else:
            ax.dsl.store(gated, r=gated_workspace[r0_static : r0_static + rows_count, h0:h1])
            _publish_for_readers(gated_workspace, core_num)
            g_tile = ax.dsl.load(gated_workspace[r0_static : r0_static + rows_count, :])
        if hoist_in_out_w:
            # matmul: g_tile [rows,H] BF16 @ out_w_ocm^T [C/4,H] BF16 -> proj [rows,C/4] BF16.
            proj = ax.dsl.matmul(g_tile, out_w_ocm, transposed=True, output_dtype=ax.bf16)
        else:
            # matmul (project_runtime_weight): g_tile [rows,H] BF16 @ out_w^T -> proj [rows,C/4] BF16.
            proj = _project(g_tile, out_w, (rows_count, c_per_core))
        if use_shocm_gated and in_range_loop:
            _publish_for_readers(g_tile, core_num)
        proj = ax.dsl.add(proj, out_b, output_dtype=ax.bf16)
        return ax.dsl.add(proj, res_tile, output_dtype=ax.bf16)

    if full_tiles > 0:
        idx = _scalar_i32(0, "adp_mlp_idx")
        start = _scalar_i32(0, "adp_mlp_start")
        stop = _scalar_i32(full_tiles, "adp_mlp_stop")
        step = _scalar_i32(1, "adp_mlp_step")

        def tile_body(tile_idx, output, gated_workspace):
            rows = _range_row_indices(tile_idx, row_start=0, row_tile=row_tile, prefix="adp_mlp")
            x_tile = ax.dsl.index_select(x_in, rows, dim=0)
            res_tile = ax.dsl.index_select(residual[:, c0:c1], rows, dim=0)
            out_tile = _run_fused_tile(x_tile, res_tile, rows, 0, row_tile, in_range_loop=True, tag="adp_lp")
            ax.dsl.select_scatter(out_tile, rows, dim=0, r=output[:, c0:c1])
            return output, gated_workspace

        # Keep doubled SHARED_OCM g_tile footprint within 4 MiB headroom when unrolling.
        mlp_unroll = (
            2 if (full_tiles >= 2 and (not use_shocm_gated or 2 * row_tile * hidden * 2 <= 4 * 1024 * 1024)) else 1
        )
        ax.dsl.range(
            idx,
            start,
            stop,
            step,
            tile_body,
            output,
            gated_workspace,
            unroll_factor=mlp_unroll,
        )

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x_in[r0:r1, :])
        res_tile = ax.dsl.load(residual[r0:r1, c0:c1])
        out_tile = _run_fused_tile(x_tile, res_tile, None, r0, tail_rows, in_range_loop=False, tag="adp_tl")
        ax.dsl.store(out_tile, r=output[r0:r1, c0:c1])
    return output


@dataclass
class H3LtxAdapterBlockWeights:
    """Runtime BF16 weight tensors for one ``FactorizedResidualBlock``."""

    norm_weight: torch.Tensor
    norm_bias: torch.Tensor
    spatial_weight: torch.Tensor
    spatial_bias: torch.Tensor
    temporal_weight: torch.Tensor
    temporal_bias: torch.Tensor
    in_proj_weight: torch.Tensor
    in_proj_bias: torch.Tensor
    out_proj_weight: torch.Tensor
    out_proj_bias: torch.Tensor


@dataclass
class H3LtxAdapterStreamContext:
    """Reusable DDR workspaces and precomputed temporal plan for ``H3ToLTXConvAdapter``."""

    aligned_buf: torch.Tensor
    skip_buf: torch.Tensor
    feat_a: torch.Tensor
    feat_b: torch.Tensor
    scratch_a: torch.Tensor
    scratch_b: torch.Tensor
    gated_workspace: torch.Tensor
    output_buf: torch.Tensor
    left_indices: torch.Tensor
    right_indices: torch.Tensor
    lerp_weights: torch.Tensor
    slot_indices: torch.Tensor
    slot_masks: torch.Tensor
    t_out: int
    oh: int
    ow: int
    width: int
    hidden: int
    out_channels: int
    slots: int


def init_h3_ltx_adapter_stream(
    *,
    pixel_frames: int,
    h3_height: int,
    h3_width: int,
    in_latent_channels: int = 24,
    width: int = 752,
    expansion: int = 2,
    out_channels: int = 128,
    slots: int = 3,
    device: torch.device | str = "cpu",
) -> H3LtxAdapterStreamContext:
    """Allocate reusable workspaces and precompute the temporal alignment plan."""
    if h3_height % 2 != 0 or h3_width % 2 != 0:
        raise ValueError(f"h3 spatial dims must be even for 2x unshuffle, got {(h3_height, h3_width)}")
    left, right, lerp_w, slot_idx, slot_mask = build_h3_to_ltx_temporal_plan(pixel_frames, slots=slots)
    t_out = int(left.numel())
    oh, ow = h3_height // 2, h3_width // 2
    aligned_c = in_latent_channels * (1 + slots) * 4
    hidden = width * expansion
    dev = torch.device(device)
    ensure_brun_session()
    return H3LtxAdapterStreamContext(
        aligned_buf=torch.empty((1, t_out, oh, ow, aligned_c), dtype=torch.bfloat16, device=dev),
        skip_buf=torch.empty((1, t_out, oh, ow, out_channels), dtype=torch.bfloat16, device=dev),
        feat_a=torch.empty((1, t_out, oh, ow, width), dtype=torch.bfloat16, device=dev),
        feat_b=torch.empty((1, t_out, oh, ow, width), dtype=torch.bfloat16, device=dev),
        scratch_a=torch.empty((1, t_out, oh, ow, width), dtype=torch.bfloat16, device=dev),
        scratch_b=torch.empty((1, t_out, oh, ow, width), dtype=torch.bfloat16, device=dev),
        gated_workspace=torch.empty((t_out * oh * ow, hidden), dtype=torch.bfloat16, device=dev),
        output_buf=torch.empty((1, t_out, oh, ow, out_channels), dtype=torch.bfloat16, device=dev),
        left_indices=left.to(dtype=torch.int32, device=dev).contiguous(),
        right_indices=right.to(dtype=torch.int32, device=dev).contiguous(),
        lerp_weights=lerp_w.to(dtype=torch.bfloat16, device=dev).contiguous(),
        slot_indices=slot_idx.to(dtype=torch.int32, device=dev).contiguous(),
        slot_masks=slot_mask.to(dtype=torch.bfloat16, device=dev).contiguous(),
        t_out=t_out,
        oh=oh,
        ow=ow,
        width=width,
        hidden=hidden,
        out_channels=out_channels,
        slots=slots,
    )


def run_h3_ltx_align_ndhwc(
    h3_ndhwc: torch.Tensor,
    *,
    pixel_frames: int,
    slots: int = 3,
    core_num: int = 4,
    stream_ctx: H3LtxAdapterStreamContext | None = None,
) -> torch.Tensor:
    """Run fused H3-to-LTX temporal alignment + 2x2 pixel-unshuffle in ``NDHWC``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if h3_ndhwc.ndim != 5 or h3_ndhwc.shape[0] != 1 or h3_ndhwc.dtype != torch.bfloat16:
        raise ValueError(f"h3_ndhwc must be BF16 [1,T,H,W,C], got {tuple(h3_ndhwc.shape)} {h3_ndhwc.dtype}")
    x_c = h3_ndhwc.contiguous()
    _, t_in, ih, iw, channels = x_c.shape
    if stream_ctx is None:
        left, right, lerp_w, slot_idx, slot_mask = build_h3_to_ltx_temporal_plan(pixel_frames, slots=slots)
        dev = x_c.device
        t_out = int(left.numel())
        left_i32 = left.to(dtype=torch.int32, device=dev).contiguous()
        right_i32 = right.to(dtype=torch.int32, device=dev).contiguous()
        lerp_bf16 = lerp_w.to(dtype=torch.bfloat16, device=dev).contiguous()
        slot_i32 = slot_idx.to(dtype=torch.int32, device=dev).contiguous()
        slot_bf16 = slot_mask.to(dtype=torch.bfloat16, device=dev).contiguous()
        output = torch.empty((1, t_out, ih // 2, iw // 2, channels * (1 + slots) * 4), dtype=torch.bfloat16, device=dev)
    else:
        left_i32 = stream_ctx.left_indices
        right_i32 = stream_ctx.right_indices
        lerp_bf16 = stream_ctx.lerp_weights
        slot_i32 = stream_ctx.slot_indices
        slot_bf16 = stream_ctx.slot_masks
        output = stream_ctx.aligned_buf
        slots = stream_ctx.slots

    ensure_brun_session()
    h3_ltx_align_ndhwc_kernel[core_num](
        x_c.reshape(t_in, ih * iw * channels),
        left_i32,
        right_i32,
        lerp_bf16,
        slot_i32,
        slot_bf16,
        output,
        int(ih),
        int(iw),
        int(channels),
        int(slots),
    )
    return output


def run_h3_ltx_adapter_block(
    x_ndhwc: torch.Tensor,
    weights: H3LtxAdapterBlockWeights,
    *,
    num_groups: int,
    eps: float = ADAPTER_NORM_EPS,
    core_num: int = 4,
    row_tile: int = POINTWISE_ROW_TILE,
    scratch_a: torch.Tensor | None = None,
    scratch_b: torch.Tensor | None = None,
    gated_workspace: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one ``FactorizedResidualBlock`` in ``NDHWC`` on 4 AX8860 cores."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x_ndhwc.ndim != 5 or x_ndhwc.shape[0] != 1 or x_ndhwc.dtype != torch.bfloat16:
        raise ValueError(f"x_ndhwc must be BF16 [1,D,H,W,C], got {tuple(x_ndhwc.shape)} {x_ndhwc.dtype}")
    x_c = x_ndhwc.contiguous()
    _, d, h, w, channels = x_c.shape
    total_rows = d * h * w
    in_w_2d = weights.in_proj_weight.reshape(weights.in_proj_weight.shape[0], channels).contiguous()
    out_w_2d = weights.out_proj_weight.reshape(channels, -1).contiguous()
    hidden = out_w_2d.shape[1]
    _require_bf16("in_proj_weight", in_w_2d, (2 * hidden, channels))
    _require_bf16("in_proj_bias", weights.in_proj_bias.contiguous(), (2 * hidden,))
    _require_bf16("out_proj_weight", out_w_2d, (channels, hidden))
    _require_bf16("out_proj_bias", weights.out_proj_bias.contiguous(), (channels,))

    buf_a = torch.empty_like(x_c) if scratch_a is None else scratch_a
    buf_b = torch.empty_like(x_c) if scratch_b is None else scratch_b
    g_ws = (
        torch.empty((total_rows, hidden), dtype=torch.bfloat16, device=x_c.device)
        if gated_workspace is None
        else gated_workspace
    )
    out = torch.empty_like(x_c) if output is None else output

    # 1. GroupNorm + SiLU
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
    # 2. Spatial Conv3d (1, 3, 3)
    run_conv3d_ndhwc(
        buf_a,
        weights.spatial_weight,
        weights.spatial_bias,
        stride=(1, 1, 1),
        padding=(0, 0, 1, 1, 1, 1),
        core_num=core_num,
        output=buf_b,
    )
    # 3. Depthwise temporal Conv3d (3, 1, 1) + fused SiLU
    run_depthwise_temporal_conv3d_ndhwc(
        buf_b,
        weights.temporal_weight,
        weights.temporal_bias,
        stride_d=1,
        pad_front=1,
        pad_behind=1,
        apply_silu=True,
        core_num=core_num,
        output=buf_a,
    )
    # 4. Fused gated MLP (in_proj + silu_gate + out_proj + residual)
    ensure_brun_session()
    h3_ltx_adapter_gated_mlp_kernel[core_num](
        buf_a.reshape(total_rows, channels),
        x_c.reshape(total_rows, channels),
        in_w_2d,
        weights.in_proj_bias.contiguous(),
        out_w_2d,
        weights.out_proj_bias.contiguous(),
        g_ws,
        out.reshape(total_rows, channels),
        int(min(row_tile, total_rows)),
    )
    return out


def run_h3_ltx_adapter(
    h3_ndhwc: torch.Tensor,
    *,
    skip_weight: torch.Tensor,
    skip_bias: torch.Tensor,
    stem_weight: torch.Tensor,
    stem_bias: torch.Tensor,
    blocks: Sequence[H3LtxAdapterBlockWeights],
    final_norm_weight: torch.Tensor,
    final_norm_bias: torch.Tensor,
    head_weight: torch.Tensor,
    head_bias: torch.Tensor,
    pixel_frames: int,
    num_groups: int = 16,
    slots: int = 3,
    core_num: int = 4,
    stream_ctx: H3LtxAdapterStreamContext | None = None,
) -> torch.Tensor:
    """Execute the full ``H3ToLTXConvAdapter`` pipeline in ``NDHWC``."""
    x_c = h3_ndhwc.contiguous()
    _, _, ih, iw, in_ch = x_c.shape
    width = stem_weight.shape[0]
    out_ch = head_weight.shape[0]
    expansion = blocks[0].out_proj_weight.shape[1] // width if blocks else 2
    ctx = (
        init_h3_ltx_adapter_stream(
            pixel_frames=pixel_frames,
            h3_height=ih,
            h3_width=iw,
            in_latent_channels=in_ch,
            width=width,
            expansion=expansion,
            out_channels=out_ch,
            slots=slots,
            device=x_c.device,
        )
        if stream_ctx is None
        else stream_ctx
    )

    aligned = run_h3_ltx_align_ndhwc(x_c, pixel_frames=pixel_frames, slots=slots, core_num=core_num, stream_ctx=ctx)
    run_pointwise_conv3d_ndhwc(aligned, skip_weight, skip_bias, core_num=core_num, output=ctx.skip_buf)
    run_conv3d_ndhwc(
        aligned,
        stem_weight,
        stem_bias,
        stride=(1, 1, 1),
        padding=(1, 1, 1, 1, 1, 1),
        core_num=core_num,
        output=ctx.feat_a,
    )

    src, dst = ctx.feat_a, ctx.feat_b
    for block_weights in blocks:
        run_h3_ltx_adapter_block(
            src,
            block_weights,
            num_groups=num_groups,
            eps=ADAPTER_NORM_EPS,
            core_num=core_num,
            scratch_a=ctx.scratch_a,
            scratch_b=ctx.scratch_b,
            gated_workspace=ctx.gated_workspace,
            output=dst,
        )
        src, dst = dst, src

    run_groupnorm_ndhwc(
        src,
        final_norm_weight,
        final_norm_bias,
        num_groups=num_groups,
        eps=ADAPTER_NORM_EPS,
        apply_silu=True,
        core_num=core_num,
        output=ctx.scratch_a,
    )
    return run_pointwise_conv3d_ndhwc(
        ctx.scratch_a,
        head_weight,
        head_bias,
        residual=ctx.skip_buf,
        core_num=core_num,
        output=ctx.output_buf,
    )
