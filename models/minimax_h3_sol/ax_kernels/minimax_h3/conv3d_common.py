"""Shared 3D convolution, boundary padding, and layout DSL kernels for Sol-H3-Spark.

All kernels operate natively on ``NDHWC`` (``[1, D, H, W, C]``) BF16 tensors so
channel-wise operations (``PixelNorm``, ``1x1x1`` projections, Direct-NDHWC 3D
pixel-shuffle, and ``AxConvV2``) compose without layout thrashing.

Scope owned by this module:

* 4-core OCM-tiled runtime-weight 3D convolution (``AxConvV2``) with explicit
  temporal replicate and spatial reflect boundary materialization;
* 4-core depthwise temporal Conv3D (``group == C``, kernel ``(kD, 1, 1)``);
* 4-core ``1x1x1`` pointwise Conv3D lowered onto ``projection.py`` TENG MatMul;
* exact separable 2D bilinear / trilinear ``x2`` spatial upsampling
  (``align_corners=False``);
* Direct-NDHWC ``2x2`` pixel-unshuffle and 3D ``DepthToSpace`` pixel-shuffle.

All learned weights and biases are runtime ABI inputs (no constant weights).
The DSL builders use ``assert`` for shape invariants, so tracing must run with
assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax

from axnn.opset import tensor as _opset_tensor
from axnn.opset import utils as _opset_utils

from .common import _publish_for_readers
from .common import _require_bf16
from .norm3d_common import _check_same_device
from .norm3d_common import _range_row_indices
from .norm3d_common import _row_shard
from .norm3d_common import _scalar_i32
from .projection import project_runtime_weight as _project
from .runtime import ensure_brun_session

# Per-core OCM on AX8860 is ~6.6 MiB (6,923,264 B). Keep the pinned OCM-aligned
# weight tile <= 1.8 MiB for AxConvV2; for the MatMul Conv3D path, chunked weight
# load+transpose avoids doubling weight OCM so w_taps fits up to 3.6 MB (unlocking
# N=128/256 across all 4 CONV processors) while keeping total private OCM <= 5.4 MB
# and cooperatively staging shared input tiles in 8 MiB SHARED_OCM when OC-sharded.
CONV3D_WEIGHT_TILE_BYTES = 1_800_000
CONV3D_ACT_TILE_BYTES = 2_000_000
CONV3D_MATMUL_WEIGHT_BYTES = 3_600_000
CONV3D_MATMUL_TOTAL_OCM_BYTES = 5_400_000
CONV3D_MATMUL_SHOCM_X_BYTES = 4_500_000
CONV3D_MATMUL_ACT_BYTES = 2_200_000
CONV3D_MATMUL_W_CHUNK_BYTES = 512_000
POINTWISE_ROW_TILE = 256


def _use_conv3d_matmul_path(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    stride: tuple[int, int, int],
) -> bool:
    """Return whether stride-1 Conv3D should lower to zero-copy shifted 2D MatMul.

    AX8860 runtime-weight 3D ``AxConvV2`` re-encodes the 5D weight tensor inside
    every tile call and fragments into many small CONV jobs; lowering stride-1
    convolutions with ``ic >= 64`` and ``kd*kh*kw > 1`` onto once-per-OC-tile
    weight unpack plus shifted contiguous 2D ``ax.dsl.matmul`` eliminates both
    overheads while keeping small-IC stem convolutions on ``AxConvV2``.
    """
    sd, sh, sw = stride
    ic = x_shape[4]
    _, _, kd, kh, kw = w_shape
    return sd == 1 and sh == 1 and sw == 1 and ic >= 64 and (kd * kh * kw) > 1


def _pad_ocm_axis_zero(tensor, *, dim: int, pad_before: int, pad_after: int):
    """Materialize zero padding along ``dim`` inside OCM using zeros+concat."""
    if pad_before == 0 and pad_after == 0:
        return tensor
    parts = []
    if pad_before > 0:
        z_shape = list(tensor.shape)
        z_shape[dim] = pad_before
        parts.append(ax.dsl.zeros(tuple(z_shape), dtype=tensor.dtype))
    parts.append(tensor)
    if pad_after > 0:
        z_shape = list(tensor.shape)
        z_shape[dim] = pad_after
        parts.append(ax.dsl.zeros(tuple(z_shape), dtype=tensor.dtype))
    return ax.dsl.concat(*parts, dim=dim)


def _ocm_bf16_aligned_bytes(shape: tuple[int, ...]) -> int:
    """Return exact AX8860 OCM aligned byte footprint for a BF16 tensor shape."""
    t = _opset_tensor.Tensor(name="tmp", dtype="BF16", shape=shape)
    aligned, _ = _opset_utils.align_tensor(t)
    return int(aligned.size)


def _conv3d_output_dim(input_size: int, pad_before: int, pad_after: int, kernel: int, stride: int) -> int:
    return (input_size + pad_before + pad_after - kernel) // stride + 1


def _pad_ocm_axis_replicate(tensor, *, dim: int, pad_before: int, pad_after: int):
    """Materialize replicate padding along ``dim`` inside OCM using slice+concat."""
    if pad_before == 0 and pad_after == 0:
        return tensor
    size = tensor.shape[dim]
    assert size >= 1
    parts = []
    if pad_before > 0:
        first = _slice_axis(tensor, dim, 0, 1)
        for _ in range(pad_before):
            parts.append(first)
    parts.append(tensor)
    if pad_after > 0:
        last = _slice_axis(tensor, dim, size - 1, size)
        for _ in range(pad_after):
            parts.append(last)
    return ax.dsl.concat(*parts, dim=dim)


def _pad_ocm_axis_reflect(tensor, *, dim: int, pad_before: int, pad_after: int):
    """Materialize reflect padding along ``dim`` inside OCM using slice+concat.

    Matches ``torch.nn.functional.pad(..., mode="reflect")``: for ``pad=1``,
    prepends index ``1`` and appends index ``size - 2``.
    """
    if pad_before == 0 and pad_after == 0:
        return tensor
    size = tensor.shape[dim]
    assert (
        size > pad_before and size > pad_after
    ), f"reflect pad ({pad_before}, {pad_after}) requires axis size > pad, got {size}"
    parts = []
    for idx in range(pad_before, 0, -1):
        parts.append(_slice_axis(tensor, dim, idx, idx + 1))
    parts.append(tensor)
    for offset in range(1, pad_after + 1):
        idx = size - 1 - offset
        parts.append(_slice_axis(tensor, dim, idx, idx + 1))
    return ax.dsl.concat(*parts, dim=dim)


def _slice_axis(tensor, dim: int, start: int, stop: int):
    slices = [slice(None)] * len(tensor.shape)
    slices[dim] = slice(start, stop)
    return tensor[tuple(slices)]


def _load_ndhwc_input_tile(
    x_ddr,
    *,
    od0: int,
    od1: int,
    oh0: int,
    oh1: int,
    kd: int,
    kh: int,
    kw: int,
    sd: int,
    sh: int,
    pf: int,
    pb: int,
    pt: int,
    pbot: int,
    pl: int,
    pr: int,
    temporal_pad_mode: str,
    spatial_pad_mode: str,
):
    """Load an input tile from DDR and materialize any non-zero boundary padding.

    Returns ``(x_ocm, local_zero_padding)`` where ``local_zero_padding`` is a
    6-element list ready for ``ax.dsl.conv(..., layout="NDHWC")``.
    """
    _, iD, iH, iW, _ = x_ddr.shape

    raw_d0 = od0 * sd - pf
    raw_d1 = (od1 - 1) * sd + kd - pf
    load_d0 = max(0, raw_d0)
    load_d1 = min(iD, raw_d1)
    need_pf = load_d0 - raw_d0
    need_pb = raw_d1 - load_d1

    raw_h0 = oh0 * sh - pt
    raw_h1 = (oh1 - 1) * sh + kh - pt
    load_h0 = max(0, raw_h0)
    load_h1 = min(iH, raw_h1)
    need_pt = load_h0 - raw_h0
    need_pbot = raw_h1 - load_h1

    # Reflect padding along H needs rows up to `need_pt` at top and down to
    # `iH - 1 - need_pbot` at bottom inside the loaded OCM slice.
    extra_h_top = 0
    extra_h_bot = 0
    if spatial_pad_mode == "reflect":
        if need_pt > 0:
            min_top_end = need_pt + 1
            if load_h1 < min_top_end:
                extra_h_bot = min_top_end - load_h1
                load_h1 = min_top_end
        if need_pbot > 0:
            max_bot_start = iH - 1 - need_pbot
            if load_h0 > max_bot_start:
                extra_h_top = load_h0 - max_bot_start
                load_h0 = max_bot_start

    x_ocm = ax.dsl.load(x_ddr[:, load_d0:load_d1, load_h0:load_h1, :, :])

    if temporal_pad_mode in ("replicate_symmetric", "replicate_causal"):
        x_ocm = _pad_ocm_axis_replicate(x_ocm, dim=1, pad_before=need_pf, pad_after=need_pb)
        conv_pf, conv_pb = 0, 0
    elif temporal_pad_mode == "zeros":
        conv_pf, conv_pb = need_pf, need_pb
    else:
        raise ValueError(f"unsupported temporal_pad_mode: {temporal_pad_mode}")

    if spatial_pad_mode == "reflect":
        # Materialize reflect boundaries on H while keeping only the exact rows
        # required by the output tile.
        if need_pt > 0 or need_pbot > 0:
            h_parts = []
            for idx in range(need_pt, 0, -1):
                h_parts.append(x_ocm[:, :, idx : idx + 1, :, :])
            core_h0 = extra_h_top
            core_h1 = x_ocm.shape[2] - extra_h_bot
            h_parts.append(x_ocm[:, :, core_h0:core_h1, :, :])
            for offset in range(1, need_pbot + 1):
                idx = x_ocm.shape[2] - 1 - offset
                h_parts.append(x_ocm[:, :, idx : idx + 1, :, :])
            x_ocm = ax.dsl.concat(*h_parts, dim=2)
        if pl > 0 or pr > 0:
            x_ocm = _pad_ocm_axis_reflect(x_ocm, dim=3, pad_before=pl, pad_after=pr)
        conv_pt, conv_pbot, conv_pl, conv_pr = 0, 0, 0, 0
    elif spatial_pad_mode == "zeros":
        conv_pt, conv_pbot, conv_pl, conv_pr = need_pt, need_pbot, pl, pr
    else:
        raise ValueError(f"unsupported spatial_pad_mode: {spatial_pad_mode}")

    return x_ocm, [conv_pf, conv_pb, conv_pt, conv_pbot, conv_pl, conv_pr]


def _conv3d_matmul_is_d_sharded(
    oD: int,
    oc: int,
    ic: int,
    k_vol: int,
    core_num: int,
) -> bool:
    """Choose D-sharding when OC is small enough to keep all output channels on every core."""
    return (
        core_num > 1
        and oD >= core_num
        and (oc % core_num != 0 or (oc <= 256 and oc * ic * k_vol * 2 <= CONV3D_MATMUL_WEIGHT_BYTES))
    )


def _auto_conv3d_ic_tile(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int, int, int, int],
    core_num: int,
    oc_tile: Optional[int] = None,
) -> int:
    """Select IC wave size for MatMul-lowered Conv3D so large-IC layers saturate N=128 CONV procs."""
    _, iD, _, _, ic = x_shape
    oc, _, kd, kh, kw = w_shape
    if not _use_conv3d_matmul_path(x_shape, w_shape, stride):
        return ic
    sd, _, _ = stride
    pf, pb, _, _, _, _ = padding
    oD = _conv3d_output_dim(iD, pf, pb, kd, sd)
    k_vol = kd * kh * kw
    d_sharded = _conv3d_matmul_is_d_sharded(oD, oc, ic, k_vol, core_num)
    if d_sharded or not (oc >= core_num and oc % core_num == 0):
        return ic
    oc_per_core = oc // core_num
    # Only split IC into 512-channel waves when full-IC cannot fit N=128 (e.g. ic=1024, k_vol=27).
    # Require oc_per_core % eff_oc == 0 and eff_oc % 8 == 0 so acc_workspace has exact tail-free width
    # and 32B FP32 alignment across all OC tiles.
    eff_oc = 128 if oc_tile is None else int(oc_tile)
    if (
        ic >= 1024
        and ic % 512 == 0
        and oc_per_core >= 128
        and oc_per_core % 128 == 0
        and eff_oc >= 128
        and eff_oc % 8 == 0
        and oc_per_core % eff_oc == 0
        and eff_oc * ic * k_vol * 2 > CONV3D_MATMUL_WEIGHT_BYTES
        and eff_oc * 512 * k_vol * 2 <= CONV3D_MATMUL_WEIGHT_BYTES
    ):
        return 512
    return ic


def _conv3d_matmul_body(
    x,
    weight,
    bias,
    output,
    padding,
    temporal_pad_mode: str,
    spatial_pad_mode: str,
    oc_tile: int,
    h_tile: int,
    has_bias: bool,
    core_id: int,
    core_num: int,
    ic_tile: int = 0,
    acc_workspace=None,
):
    """4-core stride-1 Conv3D lowered to chunked weight unpack + shifted 2D MatMul.

    Uses chunked weight load/transpose (avoiding 2x weight OCM residency so ``oc_tile=128/256``
    saturates all 4 AX8860 CONV processors), cooperative 4-core ``SHARED_OCM`` staging of
    padded input tiles when OC-sharded (4x fewer input DDR reads and padding work), and
    optional IC-wave FP32 accumulation for wide ``ic >= 1024`` layers (e.g. VAE stage 0).
    """
    _, iD, iH, iW, ic = x.shape
    oc, _, kd, kh, kw = weight.shape
    _, oD, oH, oW, _ = output.shape
    pf, pb, pt, pbot, pl, pr = padding
    k_vol = kd * kh * kw
    w_in = oW + kw - 1

    eff_ic_tile = ic if (ic_tile <= 0 or ic_tile >= ic) else ic_tile
    assert ic % eff_ic_tile == 0, f"ic ({ic}) must be divisible by ic_tile ({eff_ic_tile})"
    n_ic_waves = ic // eff_ic_tile
    if n_ic_waves > 1:
        assert acc_workspace is not None and acc_workspace.dtype == ax.fp32
        assert acc_workspace.shape == (core_num, oD * oH, oW, oc_tile)

    d_sharded = _conv3d_matmul_is_d_sharded(oD, oc, ic, k_vol, core_num)
    oc_sharded = (not d_sharded) and (oc >= core_num and oc % core_num == 0)
    if oc_sharded:
        oc_per_core = oc // core_num
        core_oc_start = core_id * oc_per_core
        core_oc_end = core_oc_start + oc_per_core
        core_d_start, core_d_count = 0, oD
        min_core_d = oD
    else:
        oc_per_core = oc
        core_oc_start, core_oc_end = 0, oc
        core_d_start, core_d_count = _row_shard(oD, core_id, core_num)
        min_core_d = oD // core_num

    core_d_end = core_d_start + core_d_count
    if n_ic_waves > 1:
        assert (
            oc_per_core % oc_tile == 0 and oc_tile % 8 == 0
        ), f"IC-wave accumulation requires oc_per_core ({oc_per_core}) divisible by 8-aligned oc_tile ({oc_tile})"
    if core_d_count == 0:
        return output

    # Compute uniform dynamic D range bounds so all cores share identical BlockGraph topology.
    d_front_cnt = min(pf, min_core_d)
    d_back_need = max(0, oD - (iD + pf - kd + 1))
    d_back_cnt = min(d_back_need, max(0, min_core_d - d_front_cnt))
    emit_d_range = min_core_d >= d_front_cnt + d_back_cnt + 2
    if emit_d_range:
        d_int_start = core_d_start + d_front_cnt
        d_int_end = core_d_end - d_back_cnt
        n_int_d = d_int_end - d_int_start
    else:
        d_int_start = core_d_end
        d_int_end = core_d_end
        n_int_d = 0

    d_bound_frames = list(range(core_d_start, d_int_start)) + list(range(d_int_end, core_d_end))

    # Only emit dynamic H ranges when all cores have the same count of boundary D
    # frames so every core produces an identical BlockGraph topology.
    uniform_d_bound = oc_sharded or emit_d_range or (oD % core_num == 0)
    h_int_start = pt
    h_int_max = min(oH, iH + pt - kh + 1)
    n_int_h = max(0, (h_int_max - h_int_start) // h_tile) if uniform_d_bound else 0
    if n_int_h < 2:
        n_int_h = 0
        h_int_start = oH
    h_int_end = h_int_start + n_int_h * h_tile

    h_bound_ranges = []
    for oh0 in range(0, h_int_start, h_tile):
        h_bound_ranges.append((oh0, min(oh0 + h_tile, h_int_start)))
    for oh0 in range(h_int_end, oH, h_tile):
        h_bound_ranges.append((oh0, min(oh0 + h_tile, oH)))

    weight_flat = weight.reshape(oc, ic * k_vol)
    weight_ic_flat = weight.reshape(oc * n_ic_waves, eff_ic_tile * k_vol) if n_ic_waves > 1 else None
    x_dh = x.reshape(iD * iH, iW, ic)
    dyn_oc = oc_sharded and (oc_per_core % oc_tile == 0) and (oc_per_core // oc_tile >= 2)
    total_oc_tiles = (oc // oc_tile) if dyn_oc else 1
    # AX8860 SDMA N-D select_scatter requires 32B-aligned trailing dims (oc % 16 == 0
    # for BF16); non-16-aligned oc (e.g. 24) carries per-pixel OCM alignment padding
    # between pixels along oW and must repack to 2D [ht*oW, oc] before scattering.
    full_oc_row_scatter = (not oc_sharded) and (not dyn_oc) and (oc_tile == oc) and (oc % 16 == 0)
    use_shocm_x = bool(
        oc_sharded and core_num > 1 and kd * (h_tile + kh - 1) * w_in * eff_ic_tile * 2 <= CONV3D_MATMUL_SHOCM_X_BYTES
    )
    acc_core_base = None if n_ic_waves == 1 else acc_workspace[core_id : core_id + 1].reshape(oD * oH, oW, oc_tile)

    def _pad_w(x_ocm):
        if pl == 0 and pr == 0:
            return x_ocm
        if spatial_pad_mode == "reflect":
            return _pad_ocm_axis_reflect(x_ocm, dim=3, pad_before=pl, pad_after=pr)
        return _pad_ocm_axis_zero(x_ocm, dim=3, pad_before=pl, pad_after=pr)

    def _pad_w_3d(x_3d):
        if pl == 0 and pr == 0:
            return x_3d
        if spatial_pad_mode == "reflect":
            return _pad_ocm_axis_reflect(x_3d, dim=1, pad_before=pl, pad_after=pr)
        return _pad_ocm_axis_zero(x_3d, dim=1, pad_before=pl, pad_after=pr)

    def _resolve_d_src(raw_d: int) -> Optional[int]:
        if 0 <= raw_d < iD:
            return raw_d
        if temporal_pad_mode in ("replicate_symmetric", "replicate_causal"):
            return 0 if raw_d < 0 else iD - 1
        return None

    def _resolve_h_src(raw_h: int) -> Optional[int]:
        if 0 <= raw_h < iH:
            return raw_h
        if spatial_pad_mode == "reflect":
            return -raw_h if raw_h < 0 else 2 * (iH - 1) - raw_h
        return None

    def _load_w_taps_chunked(oc_start: int, oc_len: int, oc_rows, ic_w: int, tag: str):
        """Load and transpose ``[oc_len, eff_ic_tile, k_vol] -> [k_vol, oc_len, eff_ic_tile]`` in bounded chunks."""
        bytes_per_oc_w = max(eff_ic_tile * k_vol * 2, 1)
        if oc_len * bytes_per_oc_w <= CONV3D_MATMUL_W_CHUNK_BYTES and n_ic_waves == 1:
            if oc_rows is None:
                w_raw = ax.dsl.load(weight_flat[oc_start : oc_start + oc_len, :]).reshape(oc_len, eff_ic_tile, k_vol)
            else:
                w_raw = ax.dsl.index_select(weight_flat, oc_rows, dim=0).reshape(oc_len, eff_ic_tile, k_vol)
            # transpose: w_raw [oc_len, eff_ic_tile, k_vol] BF16 -> w_taps [k_vol, oc_len, eff_ic_tile] BF16.
            return ax.dsl.transpose(w_raw, perm=(2, 0, 1))

        w_taps = ax.dsl.create_tensor((k_vol, oc_len, eff_ic_tile), dtype=ax.bf16, name=f"{tag}_wt")
        raw_chunk = min(oc_len, max(1, CONV3D_MATMUL_W_CHUNK_BYTES // bytes_per_oc_w))
        w_chunk = raw_chunk
        for cand in (32, 16, 8, 4, 2, 1):
            if cand <= raw_chunk and oc_len % cand == 0:
                w_chunk = cand
                break
        n_ic_u32 = (
            ax.dsl.full((1,), dtype=ax.uint32, fill_value=n_ic_waves)
            if (oc_rows is not None and n_ic_waves > 1)
            else None
        )
        ic_w_u32 = (
            ax.dsl.full((1,), dtype=ax.uint32, fill_value=ic_w) if (oc_rows is not None and n_ic_waves > 1) else None
        )
        for c0 in range(0, oc_len, w_chunk):
            c1 = min(c0 + w_chunk, oc_len)
            cl = c1 - c0
            if oc_rows is None:
                if n_ic_waves == 1:
                    w_raw = ax.dsl.load(weight_flat[oc_start + c0 : oc_start + c1, :]).reshape(cl, eff_ic_tile, k_vol)
                else:
                    w_idx = ax.dsl.from_numpy(
                        np.asarray([(oc_start + oc_i) * n_ic_waves + ic_w for oc_i in range(c0, c1)], dtype=np.uint32),
                        prefix=f"{tag}_wi{c0}",
                    )
                    w_raw = ax.dsl.index_select(weight_ic_flat, w_idx, dim=0).reshape(cl, eff_ic_tile, k_vol)
            else:
                oc_sub = oc_rows[c0:c1]
                if n_ic_waves == 1:
                    w_raw = ax.dsl.index_select(weight_flat, oc_sub, dim=0).reshape(cl, eff_ic_tile, k_vol)
                else:
                    w_idx = ax.dsl.add(
                        ax.dsl.mul(oc_sub, n_ic_u32, output_dtype=ax.uint32),
                        ic_w_u32,
                        output_dtype=ax.uint32,
                    )
                    w_raw = ax.dsl.index_select(weight_ic_flat, w_idx, dim=0).reshape(cl, eff_ic_tile, k_vol)
            # transpose: w_raw [cl, eff_ic_tile, k_vol] BF16 -> w_taps[:, c0:c1, :] [k_vol, cl, eff_ic_tile] BF16.
            ax.dsl.transpose(w_raw, perm=(2, 0, 1), r=w_taps[:, c0:c1, :])
        return w_taps

    def _stage_x_pad_shocm(
        row_specs: list[Optional[int]],
        dyn_off_u32,
        ic0: int,
        h_in: int,
        tag: str,
    ):
        """Cooperatively stage padded ``[kd * h_in, w_in, eff_ic_tile]`` in ``SHARED_OCM`` across cores."""
        total_rows = kd * h_in
        assert len(row_specs) == total_rows
        x_pad_sh = ax.dsl.create_tensor(
            (total_rows, w_in, eff_ic_tile), dtype=ax.bf16, memory_type=ax.MemoryType.SHARED_OCM, name=f"{tag}_xsh"
        )
        r0, r_cnt = _row_shard(total_rows, core_id, core_num)
        if r_cnt > 0:
            # Group owned rows into maximal contiguous runs of valid vs zero rows.
            pos = r0
            end = r0 + r_cnt
            run_id = 0
            while pos < end:
                if row_specs[pos] is None:
                    nxt = pos + 1
                    while nxt < end and row_specs[nxt] is None:
                        nxt += 1
                    ax.dsl.move(
                        ax.dsl.zeros((nxt - pos, w_in, eff_ic_tile), dtype=ax.bf16),
                        r=x_pad_sh[pos:nxt, :, :],
                    )
                    pos = nxt
                else:
                    idxs = []
                    nxt = pos
                    while nxt < end and row_specs[nxt] is not None:
                        idxs.append(int(row_specs[nxt]))
                        nxt += 1
                    lane_u32 = ax.dsl.from_numpy(np.asarray(idxs, dtype=np.uint32), prefix=f"{tag}_sl{run_id}")
                    sel_u32 = (
                        lane_u32 if dyn_off_u32 is None else ax.dsl.add(lane_u32, dyn_off_u32, output_dtype=ax.uint32)
                    )
                    x_loc = ax.dsl.index_select(x_dh, sel_u32, dim=0)
                    if n_ic_waves > 1:
                        x_loc = x_loc[:, :, ic0 : ic0 + eff_ic_tile]
                    x_loc = _pad_w_3d(x_loc)
                    ax.dsl.move(x_loc, r=x_pad_sh[pos:nxt, :, :])
                    pos = nxt
                run_id += 1
        _publish_for_readers(x_pad_sh, core_num)
        return x_pad_sh

    def _run_matmul_taps(x_pad, w_taps, b_ocm, ht: int, oc_len: int, *, emit_bf16: bool = True):
        h_in = ht + kh - 1
        m_span = (ht - 1) * w_in + oW
        y_acc = ax.dsl.create_tensor((m_span, oc_len), dtype=ax.fp32)
        for kd_i in range(kd):
            x_frame = x_pad[0:1, kd_i : kd_i + 1, :, :, :].reshape(h_in * w_in, eff_ic_tile)
            for kh_i in range(kh):
                for kw_i in range(kw):
                    tap = (kd_i * kh + kh_i) * kw + kw_i
                    off = kh_i * w_in + kw_i
                    x_2d = x_frame[off : off + m_span, :]
                    w_2d = w_taps[tap : tap + 1, :, :].reshape(oc_len, eff_ic_tile)
                    # matmul: x_2d [m_span,eff_ic_tile] BF16 @ w_2d^T [oc_len,eff_ic_tile] BF16 -> y_acc [m_span,oc_len] FP32.
                    ax.dsl.matmul(
                        x_2d,
                        w_2d,
                        transposed=True,
                        output_dtype=ax.fp32,
                        output_add_assign=(tap > 0),
                        r=y_acc,
                    )
        if not emit_bf16:
            return y_acc
        if has_bias:
            # add: y_acc [m_span,oc_len] FP32, b_ocm [1,oc_len] FP32 -> y_bf16 [m_span,oc_len] BF16.
            return ax.dsl.add(y_acc, b_ocm, output_dtype=ax.bf16)
        # cast: y_acc [m_span,oc_len] FP32 -> y_bf16 [m_span,oc_len] BF16.
        return ax.dsl.cast(y_acc, dtype=ax.bf16)

    def _extract_y_rows(y_mat, ht: int, oc_len: int):
        if ht == 1 or w_in == oW:
            return y_mat.reshape(ht, oW, oc_len)
        y_head = ax.dsl.reshape(
            y_mat[: (ht - 1) * w_in, :].reshape(ht - 1, w_in, oc_len)[:, :oW, :],
            shape=(ht - 1, oW, oc_len),
        )
        y_last = y_mat[(ht - 1) * w_in :, :].reshape(1, oW, oc_len)
        return ax.dsl.concat(y_head, y_last, dim=0)

    def _scatter_y_rows_bf16(y_rows, rows_idx, out_t, oc_start: int, oc_end: int, oc_blk_u32, ht: int, oc_len: int):
        if full_oc_row_scatter:
            # Contiguous full-channel row scatter: [ht, oW, oc] -> output[oD*oH, oW, oc].
            ax.dsl.select_scatter(y_rows, rows_idx, dim=0, r=out_t.reshape(oD * oH, oW, oc))
            return
        y_2d = ax.dsl.reshape(y_rows, shape=(ht * oW, oc_len))
        if oc_blk_u32 is not None:
            ax.dsl.select_scatter(
                y_2d,
                ax.dsl.add(rows_idx, oc_blk_u32, output_dtype=ax.uint32),
                dim=0,
                r=out_t.reshape(oD * oH * oW * total_oc_tiles, oc_len),
            )
        else:
            ax.dsl.select_scatter(
                y_2d,
                rows_idx,
                dim=0,
                r=out_t.reshape(oD * oH * oW, oc)[:, oc_start:oc_end],
            )

    def _finalize_and_emit_tile(
        y_mat,
        rows_idx,
        acc_rows_idx,
        out_t,
        acc_t,
        b_ocm,
        oc_start: int,
        oc_end: int,
        oc_blk_u32,
        ht: int,
        oc_len: int,
        ic_w: int,
        *,
        static_od: Optional[int] = None,
        static_oh0: int = 0,
    ):
        """Emit final BF16 output (single-wave or final IC wave) or accumulate FP32 partial into ``acc_t``."""
        is_first_ic = ic_w == 0
        is_last_ic = ic_w == n_ic_waves - 1
        if n_ic_waves == 1:
            if static_od is not None and oc_blk_u32 is None:
                if ht == 1 or w_in == oW:
                    ax.dsl.store(
                        y_mat.reshape(1, 1, ht, oW, oc_len),
                        r=out_t[:, static_od : static_od + 1, static_oh0 : static_oh0 + ht, :, oc_start:oc_end],
                    )
                else:
                    y_head = y_mat[: (ht - 1) * w_in, :].reshape(1, 1, ht - 1, w_in, oc_len)[:, :, :, :oW, :]
                    ax.dsl.store(
                        y_head,
                        r=out_t[:, static_od : static_od + 1, static_oh0 : static_oh0 + ht - 1, :, oc_start:oc_end],
                    )
                    y_last = y_mat[(ht - 1) * w_in :, :].reshape(1, 1, 1, oW, oc_len)
                    ax.dsl.store(
                        y_last,
                        r=out_t[
                            :, static_od : static_od + 1, static_oh0 + ht - 1 : static_oh0 + ht, :, oc_start:oc_end
                        ],
                    )
            else:
                y_rows = _extract_y_rows(y_mat, ht, oc_len)
                _scatter_y_rows_bf16(y_rows, rows_idx, out_t, oc_start, oc_end, oc_blk_u32, ht, oc_len)
            return

        y_cur = _extract_y_rows(y_mat, ht, oc_len)
        if not is_first_ic:
            if static_od is not None:
                r_s = static_od * oH + static_oh0
                y_prev = ax.dsl.load(acc_t[r_s : r_s + ht, :, :])
            else:
                y_prev = ax.dsl.index_select(acc_t, acc_rows_idx, dim=0)
            # add: y_prev [ht,oW,oc_len] FP32, y_cur [ht,oW,oc_len] FP32 -> y_cur [ht,oW,oc_len] FP32.
            y_cur = ax.dsl.add(y_prev, y_cur, output_dtype=ax.fp32)

        if not is_last_ic:
            if static_od is not None:
                r_s = static_od * oH + static_oh0
                ax.dsl.store(y_cur, r=acc_t[r_s : r_s + ht, :, :])
            else:
                ax.dsl.select_scatter(y_cur, acc_rows_idx, dim=0, r=acc_t)
            return

        if has_bias:
            # add: y_cur [ht,oW,oc_len] FP32, b_ocm [1,1,oc_len] FP32 -> y_bf16_rows [ht,oW,oc_len] BF16.
            y_bf16_rows = ax.dsl.add(y_cur, b_ocm.reshape(1, 1, oc_len), output_dtype=ax.bf16)
        else:
            # cast: y_cur [ht,oW,oc_len] FP32 -> y_bf16_rows [ht,oW,oc_len] BF16.
            y_bf16_rows = ax.dsl.cast(y_cur, dtype=ax.bf16)

        if static_od is not None and oc_blk_u32 is None:
            ax.dsl.store(
                y_bf16_rows.reshape(1, 1, ht, oW, oc_len),
                r=out_t[:, static_od : static_od + 1, static_oh0 : static_oh0 + ht, :, oc_start:oc_end],
            )
        else:
            _scatter_y_rows_bf16(y_bf16_rows, rows_idx, out_t, oc_start, oc_end, oc_blk_u32, ht, oc_len)

    def _emit_static_tile_mm(
        w_taps,
        b_ocm,
        out_t,
        acc_t,
        oc_start: int,
        oc_end: int,
        oc_blk_u32,
        od: int,
        oh0: int,
        oh1: int,
        ic_w: int,
        in_loop: bool,
        tag: str,
    ):
        ht = oh1 - oh0
        oc_len = oc_end - oc_start
        h_in = ht + kh - 1
        ic0 = ic_w * eff_ic_tile
        if use_shocm_x:
            row_specs = []
            for d_i in range(kd):
                d_src = _resolve_d_src(od - pf + d_i)
                for h_i in range(h_in):
                    h_src = _resolve_h_src(oh0 - pt + h_i)
                    row_specs.append(None if (d_src is None or h_src is None) else d_src * iH + h_src)
            x_pad_sh = _stage_x_pad_shocm(row_specs, None, ic0, h_in, tag)
            y_mat = _run_matmul_taps(
                x_pad_sh.reshape(1, kd, h_in, w_in, eff_ic_tile),
                w_taps,
                b_ocm,
                ht,
                oc_len,
                emit_bf16=(n_ic_waves == 1),
            )
            if in_loop:
                _publish_for_readers(x_pad_sh, core_num)
        else:
            x_ocm, rem_pad = _load_ndhwc_input_tile(
                x,
                od0=od,
                od1=od + 1,
                oh0=oh0,
                oh1=oh1,
                kd=kd,
                kh=kh,
                kw=kw,
                sd=1,
                sh=1,
                pf=pf,
                pb=pb,
                pt=pt,
                pbot=pbot,
                pl=pl,
                pr=pr,
                temporal_pad_mode=temporal_pad_mode,
                spatial_pad_mode=spatial_pad_mode,
            )
            if n_ic_waves > 1:
                x_ocm = x_ocm[:, :, :, :, ic0 : ic0 + eff_ic_tile]
            r_pf, r_pb, r_pt, r_pbot, r_pl, r_pr = rem_pad
            x_ocm = _pad_ocm_axis_zero(x_ocm, dim=1, pad_before=r_pf, pad_after=r_pb)
            x_ocm = _pad_ocm_axis_zero(x_ocm, dim=2, pad_before=r_pt, pad_after=r_pbot)
            x_ocm = _pad_ocm_axis_zero(x_ocm, dim=3, pad_before=r_pl, pad_after=r_pr)
            y_mat = _run_matmul_taps(x_ocm, w_taps, b_ocm, ht, oc_len, emit_bf16=(n_ic_waves == 1))

        c_lane = None
        if oc_blk_u32 is not None and ic_w == n_ic_waves - 1:
            c_lane = ax.dsl.from_numpy(
                np.asarray(
                    [((od * oH + oh) * oW + ow) * total_oc_tiles for oh in range(oh0, oh1) for ow in range(oW)],
                    dtype=np.uint32,
                ),
                prefix=f"{tag}_cl",
            )
        _finalize_and_emit_tile(
            y_mat,
            c_lane,
            None,
            out_t,
            acc_t,
            b_ocm,
            oc_start,
            oc_end,
            oc_blk_u32,
            ht,
            oc_len,
            ic_w,
            static_od=od,
            static_oh0=oh0,
        )

    def _emit_d_range_mm(
        w_taps,
        b_ocm,
        out_t,
        acc_t,
        oc_start: int,
        oc_end: int,
        oc_blk_u32,
        oh0: int,
        oh1: int,
        ic_w: int,
        tag: str,
    ):
        oc_len = oc_end - oc_start
        oh_len = oh1 - oh0
        h_in = oh_len + kh - 1
        ic0 = ic_w * eff_ic_tile
        is_last_ic = ic_w == n_ic_waves - 1

        if use_shocm_x:
            row_specs = []
            for d_i in range(kd):
                for h_i in range(h_in):
                    h_src = _resolve_h_src(oh0 - pt + h_i)
                    row_specs.append(None if h_src is None else d_i * iH + h_src)
        else:
            raw_h0 = oh0 - pt
            raw_h1 = oh1 - 1 + kh - pt
            load_h0 = max(0, raw_h0)
            load_h1 = min(iH, raw_h1)
            need_pt = load_h0 - raw_h0
            need_pbot = raw_h1 - load_h1
            extra_h_top = 0
            extra_h_bot = 0
            if spatial_pad_mode == "reflect":
                if need_pt > 0 and load_h1 < need_pt + 1:
                    extra_h_bot = (need_pt + 1) - load_h1
                    load_h1 = need_pt + 1
                if need_pbot > 0 and load_h0 > iH - 1 - need_pbot:
                    extra_h_top = load_h0 - (iH - 1 - need_pbot)
                    load_h0 = iH - 1 - need_pbot
            lh_len = load_h1 - load_h0
            in_lane = ax.dsl.from_numpy(
                np.asarray([dd * iH + (load_h0 + hh) for dd in range(kd) for hh in range(lh_len)], dtype=np.uint32),
                prefix=f"{tag}_inl",
            )

        if not is_last_ic:
            out_lane, out_base_t, out_step_t = None, None, None
        elif full_oc_row_scatter:
            out_lane = ax.dsl.from_numpy(
                np.asarray([oh0 + hh for hh in range(oh_len)], dtype=np.uint32), prefix=f"{tag}_orl"
            )
            out_base_t = _scalar_i32(d_int_start * oH, f"{tag}_outb")
            out_step_t = _scalar_i32(oH, f"{tag}_outs")
        else:
            out_lane = ax.dsl.from_numpy(
                np.asarray(
                    [((oh0 + hh) * oW + ww) * total_oc_tiles for hh in range(oh_len) for ww in range(oW)],
                    dtype=np.uint32,
                ),
                prefix=f"{tag}_outl",
            )
            out_base_t = _scalar_i32(d_int_start * oH * oW * total_oc_tiles, f"{tag}_outb")
            out_step_t = _scalar_i32(oH * oW * total_oc_tiles, f"{tag}_outs")

        if n_ic_waves > 1:
            acc_lane = ax.dsl.from_numpy(
                np.asarray([oh0 + hh for hh in range(oh_len)], dtype=np.uint32), prefix=f"{tag}_arl"
            )
            acc_base_t = _scalar_i32(d_int_start * oH, f"{tag}_ab")
            acc_step_t = _scalar_i32(oH, f"{tag}_as")
        else:
            acc_lane, acc_base_t, acc_step_t = None, None, None

        in_base_t = _scalar_i32((d_int_start - pf) * iH, f"{tag}_inb")
        in_step_t = _scalar_i32(iH, f"{tag}_ins")
        d_idx = _scalar_i32(0, f"{tag}_di")
        d_s = _scalar_i32(0, f"{tag}_ds")
        d_e = _scalar_i32(n_int_d, f"{tag}_de")
        step_1 = _scalar_i32(1, f"{tag}_st")

        def d_body(di, target_buf):
            in_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(di, in_step_t, output_dtype=ax.int32), in_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            out_rows = (
                ax.dsl.add(
                    out_lane,
                    ax.dsl.cast(
                        ax.dsl.add(
                            ax.dsl.mul(di, out_step_t, output_dtype=ax.int32), out_base_t, output_dtype=ax.int32
                        ),
                        dtype=ax.uint32,
                    ),
                    output_dtype=ax.uint32,
                )
                if is_last_ic
                else None
            )
            acc_rows = (
                ax.dsl.add(
                    acc_lane,
                    ax.dsl.cast(
                        ax.dsl.add(
                            ax.dsl.mul(di, acc_step_t, output_dtype=ax.int32), acc_base_t, output_dtype=ax.int32
                        ),
                        dtype=ax.uint32,
                    ),
                    output_dtype=ax.uint32,
                )
                if n_ic_waves > 1
                else None
            )
            if use_shocm_x:
                x_pad_sh = _stage_x_pad_shocm(row_specs, in_off, ic0, h_in, f"{tag}_d")
                y_mat = _run_matmul_taps(
                    x_pad_sh.reshape(1, kd, h_in, w_in, eff_ic_tile),
                    w_taps,
                    b_ocm,
                    oh_len,
                    oc_len,
                    emit_bf16=(n_ic_waves == 1),
                )
                _publish_for_readers(x_pad_sh, core_num)
            else:
                x_ocm = ax.dsl.index_select(x_dh, ax.dsl.add(in_lane, in_off, output_dtype=ax.uint32), dim=0).reshape(
                    1, kd, lh_len, iW, ic
                )
                if n_ic_waves > 1:
                    x_ocm = x_ocm[:, :, :, :, ic0 : ic0 + eff_ic_tile]
                if need_pt > 0 or need_pbot > 0:
                    if spatial_pad_mode == "reflect":
                        h_parts = []
                        for idx_r in range(need_pt, 0, -1):
                            h_parts.append(x_ocm[:, :, idx_r : idx_r + 1, :, :])
                        h_parts.append(x_ocm[:, :, extra_h_top : lh_len - extra_h_bot, :, :])
                        for offset_r in range(1, need_pbot + 1):
                            idx_r = lh_len - 1 - offset_r
                            h_parts.append(x_ocm[:, :, idx_r : idx_r + 1, :, :])
                        x_ocm = ax.dsl.concat(*h_parts, dim=2)
                    else:
                        x_ocm = _pad_ocm_axis_zero(x_ocm, dim=2, pad_before=need_pt, pad_after=need_pbot)
                x_ocm = _pad_w(x_ocm)
                y_mat = _run_matmul_taps(x_ocm, w_taps, b_ocm, oh_len, oc_len, emit_bf16=(n_ic_waves == 1))
            _finalize_and_emit_tile(
                y_mat,
                out_rows,
                acc_rows,
                target_buf if is_last_ic else out_t,
                acc_t if is_last_ic else target_buf,
                b_ocm,
                oc_start,
                oc_end,
                oc_blk_u32,
                oh_len,
                oc_len,
                ic_w,
            )
            return target_buf

        ax.dsl.range(d_idx, d_s, d_e, step_1, d_body, out_t if is_last_ic else acc_t)

    def _emit_h_range_mm(
        w_taps,
        b_ocm,
        out_t,
        acc_t,
        oc_start: int,
        oc_end: int,
        oc_blk_u32,
        od: int,
        ic_w: int,
        tag: str,
    ):
        oc_len = oc_end - oc_start
        h_in_span = h_tile + kh - 1
        ic0 = ic_w * eff_ic_tile
        is_last_ic = ic_w == n_ic_waves - 1

        if use_shocm_x:
            row_specs = []
            for d_i in range(kd):
                d_src = _resolve_d_src(od - pf + d_i)
                for h_i in range(h_in_span):
                    row_specs.append(None if d_src is None else d_src * iH + h_i)
        else:
            raw_d0 = od - pf
            raw_d1 = od + kd - pf
            load_d0 = max(0, raw_d0)
            load_d1 = min(iD, raw_d1)
            need_pf = load_d0 - raw_d0
            need_pb = raw_d1 - load_d1
            ld_len = load_d1 - load_d0
            in_lane = ax.dsl.from_numpy(
                np.asarray(
                    [(load_d0 + dd) * iH + hh for dd in range(ld_len) for hh in range(h_in_span)], dtype=np.uint32
                ),
                prefix=f"{tag}_inl",
            )

        if not is_last_ic:
            out_lane, out_base_t, out_step_t = None, None, None
        elif full_oc_row_scatter:
            out_lane = ax.dsl.from_numpy(
                np.asarray([od * oH + hh for hh in range(h_tile)], dtype=np.uint32), prefix=f"{tag}_orl"
            )
            out_base_t = _scalar_i32(h_int_start, f"{tag}_outb")
            out_step_t = _scalar_i32(h_tile, f"{tag}_outs")
        else:
            out_lane = ax.dsl.from_numpy(
                np.asarray(
                    [((od * oH + hh) * oW + ww) * total_oc_tiles for hh in range(h_tile) for ww in range(oW)],
                    dtype=np.uint32,
                ),
                prefix=f"{tag}_outl",
            )
            out_base_t = _scalar_i32(h_int_start * oW * total_oc_tiles, f"{tag}_outb")
            out_step_t = _scalar_i32(h_tile * oW * total_oc_tiles, f"{tag}_outs")

        if n_ic_waves > 1:
            acc_lane = ax.dsl.from_numpy(
                np.asarray([od * oH + hh for hh in range(h_tile)], dtype=np.uint32), prefix=f"{tag}_arl"
            )
            acc_base_t = _scalar_i32(h_int_start, f"{tag}_ab")
            acc_step_t = _scalar_i32(h_tile, f"{tag}_as")
        else:
            acc_lane, acc_base_t, acc_step_t = None, None, None

        in_base_t = _scalar_i32(h_int_start - pt, f"{tag}_inb")
        in_step_t = _scalar_i32(h_tile, f"{tag}_ins")
        h_idx = _scalar_i32(0, f"{tag}_hi")
        h_s = _scalar_i32(0, f"{tag}_hs")
        h_e = _scalar_i32(n_int_h, f"{tag}_he")
        step_1 = _scalar_i32(1, f"{tag}_st")

        def h_body(hi, target_buf):
            in_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(hi, in_step_t, output_dtype=ax.int32), in_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            out_rows = (
                ax.dsl.add(
                    out_lane,
                    ax.dsl.cast(
                        ax.dsl.add(
                            ax.dsl.mul(hi, out_step_t, output_dtype=ax.int32), out_base_t, output_dtype=ax.int32
                        ),
                        dtype=ax.uint32,
                    ),
                    output_dtype=ax.uint32,
                )
                if is_last_ic
                else None
            )
            acc_rows = (
                ax.dsl.add(
                    acc_lane,
                    ax.dsl.cast(
                        ax.dsl.add(
                            ax.dsl.mul(hi, acc_step_t, output_dtype=ax.int32), acc_base_t, output_dtype=ax.int32
                        ),
                        dtype=ax.uint32,
                    ),
                    output_dtype=ax.uint32,
                )
                if n_ic_waves > 1
                else None
            )
            if use_shocm_x:
                x_pad_sh = _stage_x_pad_shocm(row_specs, in_off, ic0, h_in_span, f"{tag}_h")
                y_mat = _run_matmul_taps(
                    x_pad_sh.reshape(1, kd, h_in_span, w_in, eff_ic_tile),
                    w_taps,
                    b_ocm,
                    h_tile,
                    oc_len,
                    emit_bf16=(n_ic_waves == 1),
                )
                _publish_for_readers(x_pad_sh, core_num)
            else:
                x_ocm = ax.dsl.index_select(x_dh, ax.dsl.add(in_lane, in_off, output_dtype=ax.uint32), dim=0).reshape(
                    1, ld_len, h_in_span, iW, ic
                )
                if n_ic_waves > 1:
                    x_ocm = x_ocm[:, :, :, :, ic0 : ic0 + eff_ic_tile]
                if need_pf > 0 or need_pb > 0:
                    if temporal_pad_mode in ("replicate_symmetric", "replicate_causal"):
                        x_ocm = _pad_ocm_axis_replicate(x_ocm, dim=1, pad_before=need_pf, pad_after=need_pb)
                    else:
                        x_ocm = _pad_ocm_axis_zero(x_ocm, dim=1, pad_before=need_pf, pad_after=need_pb)
                x_ocm = _pad_w(x_ocm)
                y_mat = _run_matmul_taps(x_ocm, w_taps, b_ocm, h_tile, oc_len, emit_bf16=(n_ic_waves == 1))
            _finalize_and_emit_tile(
                y_mat,
                out_rows,
                acc_rows,
                target_buf if is_last_ic else out_t,
                acc_t if is_last_ic else target_buf,
                b_ocm,
                oc_start,
                oc_end,
                oc_blk_u32,
                h_tile,
                oc_len,
                ic_w,
            )
            return target_buf

        ax.dsl.range(h_idx, h_s, h_e, step_1, h_body, out_t if is_last_ic else acc_t)

    def _emit_dh_interior_mm(
        w_taps,
        b_ocm,
        out_t,
        acc_t,
        oc_start: int,
        oc_end: int,
        oc_blk_u32,
        ic_w: int,
        tag: str,
    ):
        oc_len = oc_end - oc_start
        h_in_span = h_tile + kh - 1
        ic0 = ic_w * eff_ic_tile
        is_last_ic = ic_w == n_ic_waves - 1
        if use_shocm_x:
            row_specs = [dd * iH + hh for dd in range(kd) for hh in range(h_in_span)]
        else:
            in_lane = ax.dsl.from_numpy(
                np.asarray([dd * iH + hh for dd in range(kd) for hh in range(h_in_span)], dtype=np.uint32),
                prefix=f"{tag}_inl",
            )
        if not is_last_ic:
            out_lane, out_base_d, out_step_d, out_step_h = None, None, None, None
        elif full_oc_row_scatter:
            out_lane = ax.dsl.from_numpy(np.asarray([hh for hh in range(h_tile)], dtype=np.uint32), prefix=f"{tag}_orl")
            out_base_d = _scalar_i32(d_int_start * oH + h_int_start, f"{tag}_obd")
            out_step_d = _scalar_i32(oH, f"{tag}_osd")
            out_step_h = _scalar_i32(h_tile, f"{tag}_osh")
        else:
            out_lane = ax.dsl.from_numpy(
                np.asarray(
                    [(hh * oW + ww) * total_oc_tiles for hh in range(h_tile) for ww in range(oW)], dtype=np.uint32
                ),
                prefix=f"{tag}_outl",
            )
            out_base_d = _scalar_i32((d_int_start * oH + h_int_start) * oW * total_oc_tiles, f"{tag}_obd")
            out_step_d = _scalar_i32(oH * oW * total_oc_tiles, f"{tag}_osd")
            out_step_h = _scalar_i32(h_tile * oW * total_oc_tiles, f"{tag}_osh")

        if n_ic_waves > 1:
            acc_lane = ax.dsl.from_numpy(np.asarray([hh for hh in range(h_tile)], dtype=np.uint32), prefix=f"{tag}_arl")
            acc_base_d = _scalar_i32(d_int_start * oH + h_int_start, f"{tag}_abd")
            acc_step_d = _scalar_i32(oH, f"{tag}_asd")
            acc_step_h = _scalar_i32(h_tile, f"{tag}_ash")
        else:
            acc_lane, acc_base_d, acc_step_d, acc_step_h = None, None, None, None

        in_base_d = _scalar_i32((d_int_start - pf) * iH + (h_int_start - pt), f"{tag}_ibd")
        in_step_d = _scalar_i32(iH, f"{tag}_isd")
        in_step_h = _scalar_i32(h_tile, f"{tag}_ish")

        d_idx = _scalar_i32(0, f"{tag}_di")
        h_idx = _scalar_i32(0, f"{tag}_hi")
        zero_i = _scalar_i32(0, f"{tag}_z")
        d_e = _scalar_i32(n_int_d, f"{tag}_de")
        h_e = _scalar_i32(n_int_h, f"{tag}_he")
        step_1 = _scalar_i32(1, f"{tag}_st")

        def d_body(di, target_buf):
            in_d_off = ax.dsl.add(ax.dsl.mul(di, in_step_d, output_dtype=ax.int32), in_base_d, output_dtype=ax.int32)
            out_d_off = (
                ax.dsl.add(ax.dsl.mul(di, out_step_d, output_dtype=ax.int32), out_base_d, output_dtype=ax.int32)
                if is_last_ic
                else None
            )
            acc_d_off = (
                ax.dsl.add(ax.dsl.mul(di, acc_step_d, output_dtype=ax.int32), acc_base_d, output_dtype=ax.int32)
                if n_ic_waves > 1
                else None
            )

            def h_body(hi, target_inner):
                in_off = ax.dsl.cast(
                    ax.dsl.add(in_d_off, ax.dsl.mul(hi, in_step_h, output_dtype=ax.int32), output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                out_rows = (
                    ax.dsl.add(
                        out_lane,
                        ax.dsl.cast(
                            ax.dsl.add(
                                out_d_off, ax.dsl.mul(hi, out_step_h, output_dtype=ax.int32), output_dtype=ax.int32
                            ),
                            dtype=ax.uint32,
                        ),
                        output_dtype=ax.uint32,
                    )
                    if is_last_ic
                    else None
                )
                acc_rows = (
                    ax.dsl.add(
                        acc_lane,
                        ax.dsl.cast(
                            ax.dsl.add(
                                acc_d_off, ax.dsl.mul(hi, acc_step_h, output_dtype=ax.int32), output_dtype=ax.int32
                            ),
                            dtype=ax.uint32,
                        ),
                        output_dtype=ax.uint32,
                    )
                    if n_ic_waves > 1
                    else None
                )
                if use_shocm_x:
                    x_pad_sh = _stage_x_pad_shocm(row_specs, in_off, ic0, h_in_span, f"{tag}_dh")
                    y_mat = _run_matmul_taps(
                        x_pad_sh.reshape(1, kd, h_in_span, w_in, eff_ic_tile),
                        w_taps,
                        b_ocm,
                        h_tile,
                        oc_len,
                        emit_bf16=(n_ic_waves == 1),
                    )
                    _publish_for_readers(x_pad_sh, core_num)
                else:
                    x_ocm = ax.dsl.index_select(
                        x_dh, ax.dsl.add(in_lane, in_off, output_dtype=ax.uint32), dim=0
                    ).reshape(1, kd, h_in_span, iW, ic)
                    if n_ic_waves > 1:
                        x_ocm = x_ocm[:, :, :, :, ic0 : ic0 + eff_ic_tile]
                    x_ocm = _pad_w(x_ocm)
                    y_mat = _run_matmul_taps(x_ocm, w_taps, b_ocm, h_tile, oc_len, emit_bf16=(n_ic_waves == 1))
                _finalize_and_emit_tile(
                    y_mat,
                    out_rows,
                    acc_rows,
                    target_inner if is_last_ic else out_t,
                    acc_t if is_last_ic else target_inner,
                    b_ocm,
                    oc_start,
                    oc_end,
                    oc_blk_u32,
                    h_tile,
                    oc_len,
                    ic_w,
                )
                return target_inner

            ax.dsl.range(h_idx, zero_i, h_e, step_1, h_body, target_buf)
            return target_buf

        ax.dsl.range(d_idx, zero_i, d_e, step_1, d_body, out_t if is_last_ic else acc_t)

    def _emit_all_dh_mm(
        w_taps,
        b_ocm,
        out_t,
        acc_t,
        oc_start: int,
        oc_end: int,
        oc_blk_u32,
        ic_w: int,
        in_oc_loop: bool,
        oc_tag: str,
    ):
        for ci_d, od in enumerate(d_bound_frames):
            for ci_h, (oh0, oh1) in enumerate(h_bound_ranges):
                _emit_static_tile_mm(
                    w_taps,
                    b_ocm,
                    out_t,
                    acc_t,
                    oc_start,
                    oc_end,
                    oc_blk_u32,
                    od,
                    oh0,
                    oh1,
                    ic_w,
                    in_oc_loop,
                    f"{oc_tag}_c{ci_d}_{ci_h}",
                )
        if n_int_h > 0:
            for bi, od in enumerate(d_bound_frames):
                _emit_h_range_mm(
                    w_taps, b_ocm, out_t, acc_t, oc_start, oc_end, oc_blk_u32, od, ic_w, f"{oc_tag}_db{bi}"
                )
        if n_int_d > 0:
            for bi, (oh0, oh1) in enumerate(h_bound_ranges):
                _emit_d_range_mm(
                    w_taps, b_ocm, out_t, acc_t, oc_start, oc_end, oc_blk_u32, oh0, oh1, ic_w, f"{oc_tag}_hb{bi}"
                )
        if n_int_d > 0 and n_int_h > 0:
            _emit_dh_interior_mm(w_taps, b_ocm, out_t, acc_t, oc_start, oc_end, oc_blk_u32, ic_w, f"{oc_tag}_in")

    if dyn_oc:
        num_oc_tiles_core = oc_per_core // oc_tile
        core_oc_blk_start = core_id * num_oc_tiles_core
        oc_lane = ax.dsl.from_numpy(np.arange(oc_tile, dtype=np.uint32), prefix="c3m_ocl")
        oc_base_t = _scalar_i32(core_oc_start, "c3m_ocb")
        oc_step_t = _scalar_i32(oc_tile, "c3m_ocs")
        oc_blk_base_t = _scalar_i32(core_oc_blk_start, "c3m_ocbb")
        oc_idx_t = _scalar_i32(0, "c3m_oci")
        oc_zero_t = _scalar_i32(0, "c3m_ocz")
        oc_end_t = _scalar_i32(num_oc_tiles_core, "c3m_oce")
        oc_one_t = _scalar_i32(1, "c3m_oc1")

        if n_ic_waves == 1:

            def oc_body(oi, output):
                oc_off = ax.dsl.cast(
                    ax.dsl.add(ax.dsl.mul(oi, oc_step_t, output_dtype=ax.int32), oc_base_t, output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                oc_rows = ax.dsl.add(oc_lane, oc_off, output_dtype=ax.uint32)
                oc_blk_u32 = ax.dsl.cast(ax.dsl.add(oi, oc_blk_base_t, output_dtype=ax.int32), dtype=ax.uint32)
                w_taps = _load_w_taps_chunked(0, oc_tile, oc_rows, 0, "c3m_doc")
                b_ocm = (
                    ax.dsl.cast(ax.dsl.index_select(bias, oc_rows, dim=0), dtype=ax.fp32).reshape(1, oc_tile)
                    if has_bias
                    else None
                )
                _emit_all_dh_mm(w_taps, b_ocm, output, None, 0, oc_tile, oc_blk_u32, 0, True, "c3m_doc")
                return output

            ax.dsl.range(oc_idx_t, oc_zero_t, oc_end_t, oc_one_t, oc_body, output)
        else:

            def oc_body_ic(oi, output, acc_c):
                oc_off = ax.dsl.cast(
                    ax.dsl.add(ax.dsl.mul(oi, oc_step_t, output_dtype=ax.int32), oc_base_t, output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                oc_rows = ax.dsl.add(oc_lane, oc_off, output_dtype=ax.uint32)
                oc_blk_u32 = ax.dsl.cast(ax.dsl.add(oi, oc_blk_base_t, output_dtype=ax.int32), dtype=ax.uint32)
                b_ocm = (
                    ax.dsl.cast(ax.dsl.index_select(bias, oc_rows, dim=0), dtype=ax.fp32).reshape(1, oc_tile)
                    if has_bias
                    else None
                )
                for ic_w in range(n_ic_waves):
                    w_taps = _load_w_taps_chunked(0, oc_tile, oc_rows, ic_w, f"c3m_doc_ic{ic_w}")
                    _emit_all_dh_mm(
                        w_taps, b_ocm, output, acc_c, 0, oc_tile, oc_blk_u32, ic_w, True, f"c3m_doc_ic{ic_w}"
                    )
                return output, acc_c

            ax.dsl.range(oc_idx_t, oc_zero_t, oc_end_t, oc_one_t, oc_body_ic, output, acc_core_base)
    else:
        for oc_idx, oc_start in enumerate(range(core_oc_start, core_oc_end, oc_tile)):
            oc_end = min(oc_start + oc_tile, core_oc_end)
            oc_len = oc_end - oc_start
            b_ocm = (
                ax.dsl.cast(ax.dsl.load(bias[oc_start:oc_end]), dtype=ax.fp32).reshape(1, oc_len) if has_bias else None
            )
            for ic_w in range(n_ic_waves):
                w_taps = _load_w_taps_chunked(oc_start, oc_len, None, ic_w, f"c3m_oc{oc_idx}_ic{ic_w}")
                _emit_all_dh_mm(
                    w_taps,
                    b_ocm,
                    output,
                    acc_core_base,
                    oc_start,
                    oc_end,
                    None,
                    ic_w,
                    False,
                    f"c3m_oc{oc_idx}_ic{ic_w}",
                )

    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_CONV3D_DUMP_PATH", "/tmp/minimax_h3_conv3d"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def conv3d_ndhwc_kernel(
    x,
    weight,
    bias,
    output,
    stride,
    padding,
    temporal_pad_mode,
    spatial_pad_mode,
    oc_tile,
    d_tile,
    h_tile,
    has_bias,
    ic_tile=0,
    acc_workspace=None,
):
    """4-core OCM-tiled BF16 Conv3D (``group=1``) in ``NDHWC`` layout."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(weight.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and output.dtype == ax.bf16
    n, iD, iH, iW, ic = x.shape
    oc, w_ic, kd, kh, kw = weight.shape
    _, oD, oH, oW, out_c = output.shape
    assert n == 1 and w_ic == ic and out_c == oc
    sd, sh, sw = stride
    pf, pb, pt, pbot, pl, pr = padding
    assert oD == _conv3d_output_dim(iD, pf, pb, kd, sd)
    assert oH == _conv3d_output_dim(iH, pt, pbot, kh, sh)
    assert oW == _conv3d_output_dim(iW, pl, pr, kw, sw)

    if _use_conv3d_matmul_path(x.shape, weight.shape, stride):
        return _conv3d_matmul_body(
            x,
            weight,
            bias,
            output,
            padding,
            temporal_pad_mode,
            spatial_pad_mode,
            oc_tile,
            h_tile,
            has_bias,
            core_id,
            core_num,
            ic_tile=ic_tile,
            acc_workspace=acc_workspace,
        )

    # Prefer sharding OC across cores for disjoint channel writes with zero
    # cross-core sync; fall back to sharding oD when OC cannot be split.
    oc_sharded = oc >= core_num and oc % core_num == 0
    if oc_sharded:
        oc_per_core = oc // core_num
        core_oc_start = core_id * oc_per_core
        core_oc_end = core_oc_start + oc_per_core
        core_d_start, core_d_count = 0, oD
    else:
        core_oc_start, core_oc_end = 0, oc
        core_d_start, core_d_count = _row_shard(oD, core_id, core_num)

    core_d_end = core_d_start + core_d_count
    if core_d_count == 0:
        return output

    # Partition [core_d_start, core_d_end) and [0, oH) into boundary strips (which
    # require temporal/spatial padding) and uniform interior tiles (zero pad along
    # that axis) so interior loops lower to O(1)-graph ``ax.dsl.range`` loops.
    # Only emit dynamic D ranges when OC-sharded so all cores share identical BlockGraph topology.
    d_int_start = max(core_d_start, (pf + sd - 1) // sd)
    d_int_max = min(core_d_end, (iD + pf - kd) // sd + 1)
    n_int_d = max(0, (d_int_max - d_int_start) // d_tile) if oc_sharded else 0
    if n_int_d < 2:
        # Keep small temporal extents on the static path to avoid loop overhead.
        n_int_d = 0
        d_int_start = core_d_end
    d_int_end = d_int_start + n_int_d * d_tile

    h_int_start = (pt + sh - 1) // sh
    h_int_max = min(oH, (iH + pt - kh) // sh + 1)
    n_int_h = max(0, (h_int_max - h_int_start) // h_tile) if oc_sharded else 0
    if n_int_h < 2:
        n_int_h = 0
        h_int_start = oH
    h_int_end = h_int_start + n_int_h * h_tile

    # Precompute static boundary tile lists along D and H.
    d_bound_ranges = []
    for od0 in range(core_d_start, d_int_start, d_tile):
        d_bound_ranges.append((od0, min(od0 + d_tile, d_int_start)))
    for od0 in range(d_int_end, core_d_end, d_tile):
        d_bound_ranges.append((od0, min(od0 + d_tile, core_d_end)))

    h_bound_ranges = []
    for oh0 in range(0, h_int_start, h_tile):
        h_bound_ranges.append((oh0, min(oh0 + h_tile, h_int_start)))
    for oh0 in range(h_int_end, oH, h_tile):
        h_bound_ranges.append((oh0, min(oh0 + h_tile, oH)))

    x_dh = x.reshape(iD * iH, iW, ic)
    w_pad_pl = 0 if spatial_pad_mode == "reflect" else pl
    w_pad_pr = 0 if spatial_pad_mode == "reflect" else pr

    dyn_oc = oc_sharded and (oc_per_core % oc_tile == 0) and (oc_per_core // oc_tile >= 2)
    total_oc_tiles = (oc // oc_tile) if dyn_oc else 1

    def _scatter_y(y_ocm, rows_idx, out_t, oc_start: int, oc_end: int, oc_blk_u32, num_pixels: int, oc_len: int):
        # Use ax.dsl.reshape so OCM alignment padding (when oc_len < 16) is repacked cleanly.
        y_2d = ax.dsl.reshape(y_ocm, shape=(num_pixels, oc_len))
        if oc_blk_u32 is not None:
            ax.dsl.select_scatter(
                y_2d,
                ax.dsl.add(rows_idx, oc_blk_u32, output_dtype=ax.uint32),
                dim=0,
                r=out_t.reshape(oD * oH * oW * total_oc_tiles, oc_len),
            )
        else:
            ax.dsl.select_scatter(
                y_2d,
                rows_idx,
                dim=0,
                r=out_t.reshape(oD * oH * oW, oc)[:, oc_start:oc_end],
            )

    def _emit_static_tile(
        w_ocm, b_ocm, out_t, oc_start: int, oc_end: int, oc_blk_u32, od0: int, od1: int, oh0: int, oh1: int, tag: str
    ):
        x_ocm, local_pad = _load_ndhwc_input_tile(
            x,
            od0=od0,
            od1=od1,
            oh0=oh0,
            oh1=oh1,
            kd=kd,
            kh=kh,
            kw=kw,
            sd=sd,
            sh=sh,
            pf=pf,
            pb=pb,
            pt=pt,
            pbot=pbot,
            pl=pl,
            pr=pr,
            temporal_pad_mode=temporal_pad_mode,
            spatial_pad_mode=spatial_pad_mode,
        )
        y_ocm = ax.dsl.conv(
            x_ocm,
            w_ocm,
            b_ocm,
            stride=[sd, sh, sw],
            padding=local_pad,
            dilation=[1, 1, 1],
            group=1,
            layout="NDHWC",
            output_dtype=ax.bf16,
        )
        if oc_blk_u32 is not None:
            oc_len = oc_end - oc_start
            num_pixels = (od1 - od0) * (oh1 - oh0) * oW
            c_lane = ax.dsl.from_numpy(
                np.asarray(
                    [
                        ((od * oH + oh) * oW + ow) * total_oc_tiles
                        for od in range(od0, od1)
                        for oh in range(oh0, oh1)
                        for ow in range(oW)
                    ],
                    dtype=np.uint32,
                ),
                prefix=f"{tag}_cl",
            )
            _scatter_y(y_ocm, c_lane, out_t, oc_start, oc_end, oc_blk_u32, num_pixels, oc_len)
        else:
            ax.dsl.store(y_ocm, r=out_t[:, od0:od1, oh0:oh1, :, oc_start:oc_end])

    def _apply_ocm_w_pad(x_ocm):
        if spatial_pad_mode == "reflect" and (pl > 0 or pr > 0):
            return _pad_ocm_axis_reflect(x_ocm, dim=3, pad_before=pl, pad_after=pr)
        return x_ocm

    def _emit_d_range_for_h_strip(
        w_ocm, b_ocm, out_t, oc_start: int, oc_end: int, oc_blk_u32, oh0: int, oh1: int, tag: str
    ):
        """Dynamic ``ax.dsl.range`` across all ``n_int_d`` interior D tiles for one fixed H strip."""
        oc_len = oc_end - oc_start
        oh_len = oh1 - oh0
        d_in_span = (d_tile - 1) * sd + kd
        raw_h0 = oh0 * sh - pt
        raw_h1 = (oh1 - 1) * sh + kh - pt
        load_h0 = max(0, raw_h0)
        load_h1 = min(iH, raw_h1)
        need_pt = load_h0 - raw_h0
        need_pbot = raw_h1 - load_h1
        extra_h_top = 0
        extra_h_bot = 0
        if spatial_pad_mode == "reflect":
            if need_pt > 0 and load_h1 < need_pt + 1:
                extra_h_bot = (need_pt + 1) - load_h1
                load_h1 = need_pt + 1
            if need_pbot > 0 and load_h0 > iH - 1 - need_pbot:
                extra_h_top = load_h0 - (iH - 1 - need_pbot)
                load_h0 = iH - 1 - need_pbot
        lh_len = load_h1 - load_h0
        conv_pt = 0 if spatial_pad_mode == "reflect" else need_pt
        conv_pbot = 0 if spatial_pad_mode == "reflect" else need_pbot

        in_lane = ax.dsl.from_numpy(
            np.asarray([dd * iH + (load_h0 + hh) for dd in range(d_in_span) for hh in range(lh_len)], dtype=np.uint32),
            prefix=f"{tag}_inl",
        )
        # Flatten output to 2D so each scattered row [oc_len] is contiguous and SDMA
        # scatters directly to DDR without loading full output to OCM.
        out_lane = ax.dsl.from_numpy(
            np.asarray(
                [
                    ((dd * oH + (oh0 + hh)) * oW + ww) * total_oc_tiles
                    for dd in range(d_tile)
                    for hh in range(oh_len)
                    for ww in range(oW)
                ],
                dtype=np.uint32,
            ),
            prefix=f"{tag}_outl",
        )
        in_base_t = _scalar_i32((d_int_start * sd - pf) * iH, f"{tag}_inb")
        in_step_t = _scalar_i32(d_tile * sd * iH, f"{tag}_ins")
        out_base_t = _scalar_i32(d_int_start * oH * oW * total_oc_tiles, f"{tag}_outb")
        out_step_t = _scalar_i32(d_tile * oH * oW * total_oc_tiles, f"{tag}_outs")

        d_idx = _scalar_i32(0, f"{tag}_di")
        d_s = _scalar_i32(0, f"{tag}_ds")
        d_e = _scalar_i32(n_int_d, f"{tag}_de")
        step_1 = _scalar_i32(1, f"{tag}_st")

        def d_body(di, output):
            in_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(di, in_step_t, output_dtype=ax.int32), in_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            out_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(di, out_step_t, output_dtype=ax.int32), out_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            x_ocm = ax.dsl.index_select(x_dh, ax.dsl.add(in_lane, in_off, output_dtype=ax.uint32), dim=0).reshape(
                1, d_in_span, lh_len, iW, ic
            )
            if spatial_pad_mode == "reflect" and (need_pt > 0 or need_pbot > 0):
                h_parts = []
                for idx_r in range(need_pt, 0, -1):
                    h_parts.append(x_ocm[:, :, idx_r : idx_r + 1, :, :])
                h_parts.append(x_ocm[:, :, extra_h_top : lh_len - extra_h_bot, :, :])
                for offset_r in range(1, need_pbot + 1):
                    idx_r = lh_len - 1 - offset_r
                    h_parts.append(x_ocm[:, :, idx_r : idx_r + 1, :, :])
                x_ocm = ax.dsl.concat(*h_parts, dim=2)
            x_ocm = _apply_ocm_w_pad(x_ocm)
            y_ocm = ax.dsl.conv(
                x_ocm,
                w_ocm,
                b_ocm,
                stride=[sd, sh, sw],
                padding=[0, 0, conv_pt, conv_pbot, w_pad_pl, w_pad_pr],
                dilation=[1, 1, 1],
                group=1,
                layout="NDHWC",
                output_dtype=ax.bf16,
            )
            _scatter_y(
                y_ocm,
                ax.dsl.add(out_lane, out_off, output_dtype=ax.uint32),
                output,
                oc_start,
                oc_end,
                oc_blk_u32,
                d_tile * oh_len * oW,
                oc_len,
            )
            return output

        ax.dsl.range(d_idx, d_s, d_e, step_1, d_body, out_t)

    def _emit_h_range_for_d_strip(
        w_ocm, b_ocm, out_t, oc_start: int, oc_end: int, oc_blk_u32, od0: int, od1: int, tag: str
    ):
        """Dynamic ``ax.dsl.range`` across all ``n_int_h`` interior H tiles for one fixed D strip."""
        oc_len = oc_end - oc_start
        od_len = od1 - od0
        h_in_span = (h_tile - 1) * sh + kh
        raw_d0 = od0 * sd - pf
        raw_d1 = (od1 - 1) * sd + kd - pf
        load_d0 = max(0, raw_d0)
        load_d1 = min(iD, raw_d1)
        need_pf = load_d0 - raw_d0
        need_pb = raw_d1 - load_d1
        ld_len = load_d1 - load_d0
        conv_pf = 0 if temporal_pad_mode in ("replicate_symmetric", "replicate_causal") else need_pf
        conv_pb = 0 if temporal_pad_mode in ("replicate_symmetric", "replicate_causal") else need_pb

        in_lane = ax.dsl.from_numpy(
            np.asarray([(load_d0 + dd) * iH + hh for dd in range(ld_len) for hh in range(h_in_span)], dtype=np.uint32),
            prefix=f"{tag}_inl",
        )
        out_lane = ax.dsl.from_numpy(
            np.asarray(
                [
                    (((od0 + dd) * oH + hh) * oW + ww) * total_oc_tiles
                    for dd in range(od_len)
                    for hh in range(h_tile)
                    for ww in range(oW)
                ],
                dtype=np.uint32,
            ),
            prefix=f"{tag}_outl",
        )
        in_base_t = _scalar_i32(h_int_start * sh - pt, f"{tag}_inb")
        in_step_t = _scalar_i32(h_tile * sh, f"{tag}_ins")
        out_base_t = _scalar_i32(h_int_start * oW * total_oc_tiles, f"{tag}_outb")
        out_step_t = _scalar_i32(h_tile * oW * total_oc_tiles, f"{tag}_outs")

        h_idx = _scalar_i32(0, f"{tag}_hi")
        h_s = _scalar_i32(0, f"{tag}_hs")
        h_e = _scalar_i32(n_int_h, f"{tag}_he")
        step_1 = _scalar_i32(1, f"{tag}_st")

        def h_body(hi, output):
            in_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(hi, in_step_t, output_dtype=ax.int32), in_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            out_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(hi, out_step_t, output_dtype=ax.int32), out_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            x_ocm = ax.dsl.index_select(x_dh, ax.dsl.add(in_lane, in_off, output_dtype=ax.uint32), dim=0).reshape(
                1, ld_len, h_in_span, iW, ic
            )
            if temporal_pad_mode in ("replicate_symmetric", "replicate_causal"):
                x_ocm = _pad_ocm_axis_replicate(x_ocm, dim=1, pad_before=need_pf, pad_after=need_pb)
            x_ocm = _apply_ocm_w_pad(x_ocm)
            y_ocm = ax.dsl.conv(
                x_ocm,
                w_ocm,
                b_ocm,
                stride=[sd, sh, sw],
                padding=[conv_pf, conv_pb, 0, 0, w_pad_pl, w_pad_pr],
                dilation=[1, 1, 1],
                group=1,
                layout="NDHWC",
                output_dtype=ax.bf16,
            )
            _scatter_y(
                y_ocm,
                ax.dsl.add(out_lane, out_off, output_dtype=ax.uint32),
                output,
                oc_start,
                oc_end,
                oc_blk_u32,
                od_len * h_tile * oW,
                oc_len,
            )
            return output

        ax.dsl.range(h_idx, h_s, h_e, step_1, h_body, out_t)

    def _emit_dh_nested_interior(w_ocm, b_ocm, out_t, oc_start: int, oc_end: int, oc_blk_u32, tag: str):
        """2D nested ``ax.dsl.range`` over all ``n_int_d x n_int_h`` interior tiles (1 Conv op!)."""
        oc_len = oc_end - oc_start
        d_in_span = (d_tile - 1) * sd + kd
        h_in_span = (h_tile - 1) * sh + kh
        in_lane = ax.dsl.from_numpy(
            np.asarray([dd * iH + hh for dd in range(d_in_span) for hh in range(h_in_span)], dtype=np.uint32),
            prefix=f"{tag}_inl",
        )
        out_lane = ax.dsl.from_numpy(
            np.asarray(
                [
                    ((dd * oH + hh) * oW + ww) * total_oc_tiles
                    for dd in range(d_tile)
                    for hh in range(h_tile)
                    for ww in range(oW)
                ],
                dtype=np.uint32,
            ),
            prefix=f"{tag}_outl",
        )
        in_base_d = _scalar_i32((d_int_start * sd - pf) * iH + (h_int_start * sh - pt), f"{tag}_ibd")
        in_step_d = _scalar_i32(d_tile * sd * iH, f"{tag}_isd")
        in_step_h = _scalar_i32(h_tile * sh, f"{tag}_ish")
        out_base_d = _scalar_i32((d_int_start * oH + h_int_start) * oW * total_oc_tiles, f"{tag}_obd")
        out_step_d = _scalar_i32(d_tile * oH * oW * total_oc_tiles, f"{tag}_osd")
        out_step_h = _scalar_i32(h_tile * oW * total_oc_tiles, f"{tag}_osh")

        d_idx = _scalar_i32(0, f"{tag}_di")
        h_idx = _scalar_i32(0, f"{tag}_hi")
        zero_i = _scalar_i32(0, f"{tag}_z")
        d_e = _scalar_i32(n_int_d, f"{tag}_de")
        h_e = _scalar_i32(n_int_h, f"{tag}_he")
        step_1 = _scalar_i32(1, f"{tag}_st")

        def d_body(di, output):
            in_d_off = ax.dsl.add(ax.dsl.mul(di, in_step_d, output_dtype=ax.int32), in_base_d, output_dtype=ax.int32)
            out_d_off = ax.dsl.add(ax.dsl.mul(di, out_step_d, output_dtype=ax.int32), out_base_d, output_dtype=ax.int32)

            def h_body(hi, output):
                in_off = ax.dsl.cast(
                    ax.dsl.add(in_d_off, ax.dsl.mul(hi, in_step_h, output_dtype=ax.int32), output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                out_off = ax.dsl.cast(
                    ax.dsl.add(out_d_off, ax.dsl.mul(hi, out_step_h, output_dtype=ax.int32), output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                x_ocm = ax.dsl.index_select(x_dh, ax.dsl.add(in_lane, in_off, output_dtype=ax.uint32), dim=0).reshape(
                    1, d_in_span, h_in_span, iW, ic
                )
                x_ocm = _apply_ocm_w_pad(x_ocm)
                y_ocm = ax.dsl.conv(
                    x_ocm,
                    w_ocm,
                    b_ocm,
                    stride=[sd, sh, sw],
                    padding=[0, 0, 0, 0, w_pad_pl, w_pad_pr],
                    dilation=[1, 1, 1],
                    group=1,
                    layout="NDHWC",
                    output_dtype=ax.bf16,
                )
                _scatter_y(
                    y_ocm,
                    ax.dsl.add(out_lane, out_off, output_dtype=ax.uint32),
                    output,
                    oc_start,
                    oc_end,
                    oc_blk_u32,
                    d_tile * h_tile * oW,
                    oc_len,
                )
                return output

            ax.dsl.range(h_idx, zero_i, h_e, step_1, h_body, output)
            return output

        ax.dsl.range(d_idx, zero_i, d_e, step_1, d_body, out_t)

    def _emit_all_dh_regions(w_ocm, b_ocm, out_t, oc_start: int, oc_end: int, oc_blk_u32, oc_tag: str):
        # 1. Corner tiles: (boundary D) x (boundary H)
        for ci_d, (od0, od1) in enumerate(d_bound_ranges):
            for ci_h, (oh0, oh1) in enumerate(h_bound_ranges):
                _emit_static_tile(
                    w_ocm, b_ocm, out_t, oc_start, oc_end, oc_blk_u32, od0, od1, oh0, oh1, f"{oc_tag}_c{ci_d}_{ci_h}"
                )

        # 2. Boundary D strips across interior H (dynamic H range)
        if n_int_h > 0:
            for bi, (od0, od1) in enumerate(d_bound_ranges):
                _emit_h_range_for_d_strip(
                    w_ocm, b_ocm, out_t, oc_start, oc_end, oc_blk_u32, od0, od1, f"{oc_tag}_db{bi}"
                )

        # 3. Interior D across boundary H strips (dynamic D range)
        if n_int_d > 0:
            for bi, (oh0, oh1) in enumerate(h_bound_ranges):
                _emit_d_range_for_h_strip(
                    w_ocm, b_ocm, out_t, oc_start, oc_end, oc_blk_u32, oh0, oh1, f"{oc_tag}_hb{bi}"
                )

        # 4. 2D interior: (interior D) x (interior H) (nested dynamic range)
        if n_int_d > 0 and n_int_h > 0:
            _emit_dh_nested_interior(w_ocm, b_ocm, out_t, oc_start, oc_end, oc_blk_u32, f"{oc_tag}_in")

    if dyn_oc:
        # Loop OC tiles dynamically via ax.dsl.range so even wide 1024->4096 Conv3D
        # layers compile with O(1) graph size (~9 Conv ops total instead of 64x9).
        num_oc_tiles_core = oc_per_core // oc_tile
        core_oc_blk_start = core_id * num_oc_tiles_core
        oc_lane = ax.dsl.from_numpy(np.arange(oc_tile, dtype=np.uint32), prefix="c3d_ocl")
        oc_base_t = _scalar_i32(core_oc_start, "c3d_ocb")
        oc_step_t = _scalar_i32(oc_tile, "c3d_ocs")
        oc_blk_base_t = _scalar_i32(core_oc_blk_start, "c3d_ocbb")
        oc_idx_t = _scalar_i32(0, "c3d_oci")
        oc_zero_t = _scalar_i32(0, "c3d_ocz")
        oc_end_t = _scalar_i32(num_oc_tiles_core, "c3d_oce")
        oc_one_t = _scalar_i32(1, "c3d_oc1")

        def oc_body(oi, output):
            oc_off = ax.dsl.cast(
                ax.dsl.add(ax.dsl.mul(oi, oc_step_t, output_dtype=ax.int32), oc_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            oc_rows = ax.dsl.add(oc_lane, oc_off, output_dtype=ax.uint32)
            oc_blk_u32 = ax.dsl.cast(
                ax.dsl.add(oi, oc_blk_base_t, output_dtype=ax.int32),
                dtype=ax.uint32,
            )
            w_ocm = ax.dsl.index_select(weight, oc_rows, dim=0)
            b_ocm = ax.dsl.index_select(bias, oc_rows, dim=0) if has_bias else None
            _emit_all_dh_regions(w_ocm, b_ocm, output, 0, oc_tile, oc_blk_u32, "c3d_doc")
            return output

        ax.dsl.range(oc_idx_t, oc_zero_t, oc_end_t, oc_one_t, oc_body, output)
    else:
        # Single OC tile per core or unsharded OC: static load + zero overhead.
        for oc_idx, oc_start in enumerate(range(core_oc_start, core_oc_end, oc_tile)):
            oc_end = min(oc_start + oc_tile, core_oc_end)
            w_ocm = ax.dsl.load(weight[oc_start:oc_end, :, :, :, :])
            b_ocm = ax.dsl.load(bias[oc_start:oc_end]) if has_bias else None
            _emit_all_dh_regions(w_ocm, b_ocm, output, oc_start, oc_end, None, f"c3d_oc{oc_idx}")

    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DWCONV3D_DUMP_PATH", "/tmp/minimax_h3_dwconv3d"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def depthwise_temporal_conv3d_ndhwc_kernel(
    x,
    weight,
    bias,
    output,
    stride_d,
    pad_front,
    pad_behind,
    h_tile,
    has_bias,
    apply_silu,
):
    """4-core depthwise temporal Conv3D (``group=C``, kernel ``(kD, 1, 1)``) in ``NDHWC``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(weight.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and output.dtype == ax.bf16
    n, iD, iH, iW, channels = x.shape
    w_oc, w_ic, kd, kh, kw = weight.shape
    _, oD, oH, oW, out_c = output.shape
    assert n == 1 and w_oc == channels and w_ic == 1 and kh == 1 and kw == 1
    assert out_c == channels and oH == iH and oW == iW
    assert oD == _conv3d_output_dim(iD, pad_front, pad_behind, kd, stride_d)
    assert channels % core_num == 0

    c_per_core = channels // core_num
    c0 = core_id * c_per_core
    c1 = c0 + c_per_core

    w_ocm = ax.dsl.load(weight[c0:c1, :, :, :, :])
    b_ocm = ax.dsl.load(bias[c0:c1]) if has_bias else None

    for h0 in range(0, iH, h_tile):
        h1 = min(h0 + h_tile, iH)
        x_ocm = ax.dsl.load(x[:, :, h0:h1, :, c0:c1])
        # conv: x_ocm [1,iD,h_t,iW,c_core] BF16, w_ocm [c_core,1,kD,1,1] BF16 -> y_ocm [1,oD,h_t,iW,c_core] BF16.
        y_ocm = ax.dsl.conv(
            x_ocm,
            w_ocm,
            b_ocm,
            stride=[stride_d, 1, 1],
            padding=[pad_front, pad_behind, 0, 0, 0, 0],
            dilation=[1, 1, 1],
            group=c_per_core,
            layout="NDHWC",
            output_dtype=ax.bf16,
        )
        if apply_silu:
            # silu: y_ocm [1,oD,h_t,iW,c_core] BF16 -> y_ocm [1,oD,h_t,iW,c_core] BF16.
            y_ocm = ax.dsl.silu(y_ocm, output_dtype=ax.bf16)
        ax.dsl.store(y_ocm, r=output[:, :, h0:h1, :, c0:c1])
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_PWCONV3D_DUMP_PATH", "/tmp/minimax_h3_pwconv3d"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def pointwise_conv3d_2d_kernel(x, weight, bias, residual, output, row_tile, has_bias, has_residual):
    """4-core ``1x1x1`` pointwise Conv3D lowered onto ``projection.py`` TENG MatMul.

    ``x`` is flattened NDHWC ``[N, IC]``, ``weight`` is ``[OC, IC]``, and
    ``output`` is ``[N, OC]``.  Each core owns a disjoint ``OC`` shard.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(weight.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and output.dtype == ax.bf16
    total_rows, ic = x.shape
    oc, w_ic = weight.shape
    assert w_ic == ic and output.shape == (total_rows, oc)
    assert oc % core_num == 0

    oc_per_core = oc // core_num
    oc0 = core_id * oc_per_core
    oc1 = oc0 + oc_per_core
    w_shard = weight[oc0:oc1, :]
    b_ocm = ax.dsl.load(bias[oc0:oc1]) if has_bias else None

    full_tiles, tail_rows = divmod(total_rows, row_tile)
    if full_tiles > 0:
        idx = _scalar_i32(0, "pw_idx")
        start = _scalar_i32(0, "pw_start")
        stop = _scalar_i32(full_tiles, "pw_stop")
        step = _scalar_i32(1, "pw_step")

        def body(tile_idx, output):
            rows = _range_row_indices(tile_idx, row_start=0, row_tile=row_tile, prefix="pw")
            x_tile = ax.dsl.index_select(x, rows, dim=0)
            # matmul (project_runtime_weight): x_tile [row_tile,IC] BF16 @ w_shard^T -> y_tile [row_tile,oc_core] BF16.
            y_tile = _project(x_tile, w_shard, (row_tile, oc_per_core))
            if has_bias:
                y_tile = ax.dsl.add(y_tile, b_ocm, output_dtype=ax.bf16)
            if has_residual:
                res_tile = ax.dsl.index_select(residual[:, oc0:oc1], rows, dim=0)
                y_tile = ax.dsl.add(y_tile, res_tile, output_dtype=ax.bf16)
            ax.dsl.select_scatter(y_tile, rows, dim=0, r=output[:, oc0:oc1])
            return output

        ax.dsl.range(idx, start, stop, step, body, output)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x[r0:r1, :])
        y_tile = _project(x_tile, w_shard, (tail_rows, oc_per_core))
        if has_bias:
            y_tile = ax.dsl.add(y_tile, b_ocm, output_dtype=ax.bf16)
        if has_residual:
            res_tile = ax.dsl.load(residual[r0:r1, oc0:oc1])
            y_tile = ax.dsl.add(y_tile, res_tile, output_dtype=ax.bf16)
        ax.dsl.store(y_tile, r=output[r0:r1, oc0:oc1])
    return output


def _upsample_1d_x2_ocm(tensor, *, axis: int, output_dtype=None):
    """Exact 1D linear x2 upsampling (``align_corners=False``) along ``axis``.

    For an axis of length ``L >= 2``, PyTorch's ``align_corners=False`` x2
    interpolation maps:
      * ``out[0]     = in[0]``
      * ``out[2i+1]  = 0.75 * in[i] + 0.25 * in[i+1]``  (``0 <= i < L-1``)
      * ``out[2i+2]  = 0.25 * in[i] + 0.75 * in[i+1]``  (``0 <= i < L-1``)
      * ``out[2L-1]  = in[L-1]``

    Passing ``output_dtype=ax.fp32`` for the first separable axis avoids double
    BF16 rounding between W and H interpolation.
    """
    out_dt = tensor.dtype if output_dtype is None else output_dtype
    length = tensor.shape[axis]
    assert length >= 1
    if length == 1:
        t_out = tensor if tensor.dtype == out_dt else ax.dsl.cast(tensor, dtype=out_dt)
        return ax.dsl.concat(t_out, t_out, dim=axis)

    w75 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=0.75)
    w25 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=0.25)

    first = _slice_axis(tensor, axis, 0, 1)
    last = _slice_axis(tensor, axis, length - 1, length)
    if first.dtype != out_dt:
        first = ax.dsl.cast(first, dtype=out_dt)
        last = ax.dsl.cast(last, dtype=out_dt)
    left = _slice_axis(tensor, axis, 0, length - 1)
    right = _slice_axis(tensor, axis, 1, length)

    # mul/add: left/right [...,L-1,...] * 0.75/0.25 FP32 -> odd/even [...,L-1,...] out_dt.
    l75 = ax.dsl.mul(left, w75, output_dtype=ax.fp32)
    r25 = ax.dsl.mul(right, w25, output_dtype=ax.fp32)
    odd = ax.dsl.add(l75, r25, output_dtype=out_dt)

    l25 = ax.dsl.mul(left, w25, output_dtype=ax.fp32)
    r75 = ax.dsl.mul(right, w75, output_dtype=ax.fp32)
    even = ax.dsl.add(l25, r75, output_dtype=out_dt)

    # Interleave odd and even pairs along `axis` via concat on an inserted size-2 dim.
    shape_before = list(odd.shape)
    expanded_shape = tuple(shape_before[: axis + 1] + [1] + shape_before[axis + 1 :])
    interleaved_shape = tuple(shape_before[:axis] + [2 * (length - 1)] + shape_before[axis + 1 :])
    pairs = ax.dsl.concat(
        odd.reshape(*expanded_shape),
        even.reshape(*expanded_shape),
        dim=axis + 1,
    ).reshape(*interleaved_shape)
    return ax.dsl.concat(first, pairs, last, dim=axis)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_UPSAMPLE2X_DUMP_PATH", "/tmp/minimax_h3_upsample2x"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def bilinear_upsample2x_ndhwc_kernel(x, output, c_tile):
    """Exact separable spatial x2 trilinear/bilinear upsampling (``align_corners=False``).

    Matches ``F.interpolate(x, size=(D, 2*H, 2*W), mode="trilinear", align_corners=False)``
    with FP32 intermediate precision between W and H passes.
    4 cores shard ``D``; each frame is tiled across channels ``c_tile`` so W and
    H interpolation stages stay well inside OCM.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    n, d, h, w, channels = x.shape
    assert n == 1 and output.shape == (1, d, 2 * h, 2 * w, channels)

    d_start, d_count = _row_shard(d, core_id, core_num)
    for d_idx in range(d_start, d_start + d_count):
        for c0 in range(0, channels, c_tile):
            c1 = min(c0 + c_tile, channels)
            # Load one frame [H, W, c_t] into OCM.
            frame = ax.dsl.load(x[0:1, d_idx : d_idx + 1, :, :, c0:c1]).reshape(h, w, c1 - c0)
            up_w = _upsample_1d_x2_ocm(frame, axis=1, output_dtype=ax.fp32)
            up_hw = _upsample_1d_x2_ocm(up_w, axis=0, output_dtype=ax.bf16)
            ax.dsl.store(
                up_hw.reshape(1, 1, 2 * h, 2 * w, c1 - c0),
                r=output[0:1, d_idx : d_idx + 1, :, :, c0:c1],
            )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_UNSHUFFLE2X_DUMP_PATH", "/tmp/minimax_h3_unshuffle2x"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def pixel_unshuffle_2x_ndhwc_kernel(x, output, h_tile):
    """Direct-NDHWC 2x2 pixel-unshuffle matching ``F.pixel_unshuffle(..., 2)``.

    Maps ``[1, D, 2*H, 2*W, C]`` -> ``[1, D, H, W, 4*C]`` with output channel
    order ``(c, r_h, r_w)`` identical to PyTorch's NCHW ``pixel_unshuffle``.
    All intermediate transposes stay at rank <= 5.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    n, d, ih, iw, channels = x.shape
    assert n == 1 and ih % 2 == 0 and iw % 2 == 0
    oh, ow = ih // 2, iw // 2
    assert output.shape == (1, d, oh, ow, channels * 4)

    d_start, d_count = _row_shard(d, core_id, core_num)
    for d_idx in range(d_start, d_start + d_count):
        for oh0 in range(0, oh, h_tile):
            oh1 = min(oh0 + h_tile, oh)
            ht = oh1 - oh0
            tile = ax.dsl.load(x[0:1, d_idx : d_idx + 1, 2 * oh0 : 2 * oh1, :, :])
            # Step 1 (rank 5): [ht, 2, ow, 2, C] -> [ht, ow, 2, 2, C] -> [ht, ow, 4, C]
            t1 = ax.dsl.transpose(tile.reshape(ht, 2, ow, 2, channels), perm=(0, 2, 1, 3, 4))
            # Step 2 (rank 4): [ht, ow, 4, C] -> [ht, ow, C, 4] -> [1, 1, ht, ow, 4*C]
            t2 = ax.dsl.transpose(t1.reshape(ht, ow, 4, channels), perm=(0, 1, 3, 2))
            ax.dsl.store(
                t2.reshape(1, 1, ht, ow, channels * 4),
                r=output[0:1, d_idx : d_idx + 1, oh0:oh1, :, :],
            )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_D2S3D_DUMP_PATH", "/tmp/minimax_h3_d2s3d"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def depth_to_space_3d_ndhwc_kernel(x, output, stride, drop_first_frame, h_tile):
    """Direct-NDHWC 3D DepthToSpace matching LTX ``DepthToSpaceUpsample``.

    Maps ``[1, D, H, W, C*p1*p2*p3]`` with packed channel order
    ``(C, p1, p2, p3)`` directly to ``[1, D*p1 - drop, H*p2, W*p3, C]`` using
    rank <= 5 transposes.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    p1, p2, p3 = stride
    n, d, h, w, ic = x.shape
    factor = p1 * p2 * p3
    assert n == 1 and ic % factor == 0
    oc = ic // factor
    drop = 1 if drop_first_frame else 0
    assert output.shape == (1, d * p1 - drop, h * p2, w * p3, oc)

    d_start, d_count = _row_shard(d, core_id, core_num)
    for d_idx in range(d_start, d_start + d_count):
        for h0 in range(0, h, h_tile):
            h1 = min(h0 + h_tile, h)
            ht = h1 - h0
            tile = ax.dsl.load(x[0:1, d_idx : d_idx + 1, h0:h1, :, :])
            # Step 1 (rank 4): [ht*w, oc, p1, p2*p3] -> [p1, ht*w, oc, p2*p3]
            s1 = ax.dsl.transpose(tile.reshape(ht * w, oc, p1, p2 * p3), perm=(2, 0, 1, 3))
            # Step 2 (rank 5): [p1, ht, w, oc, p2*p3] -> [p1, ht, w, p2*p3, oc]
            s2 = ax.dsl.transpose(s1.reshape(p1, ht, w, oc, p2 * p3), perm=(0, 1, 2, 4, 3))
            # Step 3 (rank 5): [p1*ht, w, p2, p3, oc] -> [p1*ht, p2, w, p3, oc]
            s3 = ax.dsl.transpose(s2.reshape(p1 * ht, w, p2, p3, oc), perm=(0, 2, 1, 3, 4))
            # Reshape to [1, p1, ht*p2, w*p3, oc].
            unpacked = s3.reshape(1, p1, ht * p2, w * p3, oc)
            if drop_first_frame and d_idx == 0:
                if p1 > 1:
                    ax.dsl.store(
                        unpacked[:, 1:p1, :, :, :],
                        r=output[0:1, 0 : p1 - 1, h0 * p2 : h1 * p2, :, :],
                    )
            else:
                od0 = d_idx * p1 - drop
                ax.dsl.store(
                    unpacked,
                    r=output[0:1, od0 : od0 + p1, h0 * p2 : h1 * p2, :, :],
                )
    return output


def _auto_conv3d_tiles(
    x_shape: tuple[int, int, int, int, int],
    w_shape: tuple[int, int, int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int, int, int, int],
    core_num: int,
    oc_tile: Optional[int],
    d_tile: Optional[int],
    h_tile: Optional[int],
) -> tuple[int, int, int]:
    """Select OCM-safe ``(oc_tile, d_tile, h_tile)`` for BF16 ``AxConvV2``."""
    _, iD, iH, iW, ic = x_shape
    oc, _, kd, kh, kw = w_shape
    sd, sh, sw = stride
    pf, pb, pt, pbot, pl, pr = padding
    oD = _conv3d_output_dim(iD, pf, pb, kd, sd)
    oH = _conv3d_output_dim(iH, pt, pbot, kh, sh)
    oW = _conv3d_output_dim(iW, pl, pr, kw, sw)

    if _use_conv3d_matmul_path(x_shape, w_shape, stride):
        k_vol = kd * kh * kw
        d_sharded = _conv3d_matmul_is_d_sharded(oD, oc, ic, k_vol, core_num)
        oc_sharded = (not d_sharded) and (oc >= core_num and oc % core_num == 0)
        oc_per_core = oc if d_sharded else (oc // core_num if oc_sharded else oc)
        ic_len = _auto_conv3d_ic_tile(x_shape, w_shape, stride, padding, core_num, oc_tile)
        # Flattened [oc_tile, ic_len * k_vol] has contiguous BF16 layout with zero 5D alignment bloat.
        bytes_per_oc_mm = max(ic_len * k_vol * 2, 1)
        max_oc_cap = 256 if d_sharded else 128
        if oc_tile is None:
            max_oc = min(oc_per_core, max(1, CONV3D_MATMUL_WEIGHT_BYTES // bytes_per_oc_mm), max_oc_cap)
            chosen = None
            for cand in (256, 128, 64, 32, 16, 8, 4, 2, 1):
                if cand <= max_oc and oc_per_core % cand == 0:
                    chosen = cand
                    break
            if chosen is None or (chosen < max_oc // 2):
                for cand in range(max_oc, 0, -1):
                    if oc_per_core % cand == 0:
                        chosen = cand
                        break
            oc_tile = chosen if chosen is not None else max_oc
        oc_tile = max(1, min(oc_tile, oc_per_core))
        ic_len = _auto_conv3d_ic_tile(x_shape, w_shape, stride, padding, core_num, oc_tile)
        w_in = oW + kw - 1
        w_taps_b = oc_tile * ic_len * k_vol * 2
        priv_act_budget = min(CONV3D_MATMUL_ACT_BYTES, max(900_000, CONV3D_MATMUL_TOTAL_OCM_BYTES - w_taps_b))
        n_ic_waves = ic // ic_len

        def _mm_fits(ht: int) -> bool:
            h_in = ht + kh - 1
            x_pad_b = kd * h_in * w_in * ic_len * 2
            m_span = (ht - 1) * w_in + oW
            y_acc_b = m_span * oc_tile * 4
            if oc_sharded and core_num > 1 and x_pad_b <= CONV3D_MATMUL_SHOCM_X_BYTES:
                max_rows_core = (kd * h_in + core_num - 1) // core_num
                x_loc_pad_b = max_rows_core * w_in * ic_len * 2
                x_loc_raw_b = max_rows_core * iW * ic * 2
                load_peak = x_loc_raw_b + x_loc_pad_b
                y_peak = y_acc_b + (ht * oW * oc_tile * 4 if n_ic_waves > 1 else 0)
                return max(load_peak, y_peak) <= priv_act_budget
            x_raw_b = kd * h_in * iW * ic * 2
            y_peak = y_acc_b + (ht * oW * oc_tile * 4 if n_ic_waves > 1 else 0)
            return max(x_raw_b + x_pad_b, x_pad_b + y_peak) <= priv_act_budget

        if h_tile is None:
            h_tile = 1
            lo, hi = 1, oH
            while lo <= hi:
                mid = (lo + hi) // 2
                if _mm_fits(mid):
                    h_tile = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
        h_tile = max(1, min(h_tile, oH))
        return int(oc_tile), 1, int(h_tile)

    oc_per_core = oc // core_num if (oc >= core_num and oc % core_num == 0) else oc
    # Use the actual AX8860 OCM aligned weight size (5D (oc, ic, kd, kh, kw) aligns
    # trailing spatial dims to 32B boundaries, e.g. 3x3 -> 4x4 = 16/9x raw bytes).
    bytes_per_oc = max(_ocm_bf16_aligned_bytes((1, ic, kd, kh, kw)), 1)
    if oc_tile is None:
        max_oc = min(oc_per_core, max(1, CONV3D_WEIGHT_TILE_BYTES // bytes_per_oc), 128)
        # Prefer the largest clean divisor of oc_per_core <= max_oc so there is no
        # uneven tail OC tile; prefer power-of-2 divisors when available.
        chosen = None
        for cand in (128, 64, 32, 16, 8, 4, 2, 1):
            if cand <= max_oc and oc_per_core % cand == 0:
                chosen = cand
                break
        if chosen is None or (chosen < max_oc // 2):
            for cand in range(max_oc, 0, -1):
                if oc_per_core % cand == 0:
                    chosen = cand
                    break
        oc_tile = chosen if chosen is not None else max_oc
    oc_tile = max(1, min(oc_tile, oc_per_core))

    padded_w = iW + pl + pr

    def _tile_act_peak_bytes(dt: int, ht: int) -> int:
        d_in = (dt - 1) * sd + kd
        h_in = (ht - 1) * sh + kh
        # During AxPad or reflect/replicate AxConcat, the unpadded input tile and
        # the padded copy coexist in OCM alongside the conv output tile.
        x_pad_bytes = _ocm_bf16_aligned_bytes((1, d_in, h_in, padded_w, ic))
        y_out_bytes = _ocm_bf16_aligned_bytes((1, dt, ht, oW, oc_tile))
        return 2 * x_pad_bytes + y_out_bytes

    if d_tile is None:
        d_tile = 1
        while d_tile < oD and _tile_act_peak_bytes(d_tile + 1, oH) <= CONV3D_ACT_TILE_BYTES:
            d_tile += 1
    d_tile = max(1, min(d_tile, oD))

    if h_tile is None:
        # Pick the largest h_tile <= oH whose simultaneous OCM peak fits the budget.
        h_tile = 1
        lo, hi = 1, oH
        while lo <= hi:
            mid = (lo + hi) // 2
            if _tile_act_peak_bytes(d_tile, mid) <= CONV3D_ACT_TILE_BYTES:
                h_tile = mid
                lo = mid + 1
            else:
                hi = mid - 1
    h_tile = max(1, min(h_tile, oH))
    return int(oc_tile), int(d_tile), int(h_tile)


def run_conv3d_ndhwc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0),
    temporal_pad_mode: str = "zeros",
    spatial_pad_mode: str = "zeros",
    core_num: int = 4,
    oc_tile: Optional[int] = None,
    d_tile: Optional[int] = None,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core OCM-tiled BF16 ``AxConvV2`` (``group=1``) in ``NDHWC``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,H,W,IC], got shape={tuple(x.shape)} dtype={x.dtype}")
    if weight.ndim != 5 or weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must be BF16 [OC,IC,kD,kH,kW], got shape={tuple(weight.shape)} dtype={weight.dtype}")
    x_c = x.contiguous()
    w_c = weight.contiguous()
    oc, w_ic, kd, kh, kw = w_c.shape
    _, iD, iH, iW, ic = x_c.shape
    if w_ic != ic:
        raise ValueError(f"weight IC {w_ic} does not match input IC {ic}")
    sd, sh, sw = stride
    pf, pb, pt, pbot, pl, pr = padding
    if sd <= 0 or sh <= 0 or sw <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if any(p < 0 for p in padding):
        raise ValueError(f"padding must be non-negative, got {padding}")
    if spatial_pad_mode == "reflect" and (iH <= pt or iH <= pbot or iW <= pl or iW <= pr):
        raise ValueError(f"reflect padding {(pt, pbot, pl, pr)} requires H > pad_h and W > pad_w, got {(iH, iW)}")
    oD = _conv3d_output_dim(iD, pf, pb, kd, sd)
    oH = _conv3d_output_dim(iH, pt, pbot, kh, sh)
    oW = _conv3d_output_dim(iW, pl, pr, kw, sw)
    if oD <= 0 or oH <= 0 or oW <= 0:
        raise ValueError(f"non-positive output spatial/temporal dims: {(oD, oH, oW)}")
    if bias is not None:
        b_c = bias.contiguous()
        _require_bf16("bias", b_c, (oc,))
        has_bias = True
    else:
        b_c = torch.empty((1,), dtype=torch.bfloat16, device=x_c.device)
        has_bias = False
    out = torch.empty((1, oD, oH, oW, oc), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (1, oD, oH, oW, oc))
    _check_same_device(x_c, weight=w_c, bias=b_c, output=out)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    ot, dt, ht = _auto_conv3d_tiles(
        tuple(x_c.shape), tuple(w_c.shape), stride, padding, core_num, oc_tile, d_tile, h_tile
    )
    ic_t = _auto_conv3d_ic_tile(tuple(x_c.shape), tuple(w_c.shape), stride, padding, core_num, ot)
    acc_ws = torch.empty((core_num, oD * oH, oW, ot), dtype=torch.float32, device=x_c.device) if ic_t < ic else None
    ensure_brun_session()
    conv3d_ndhwc_kernel[core_num](
        x_c,
        w_c,
        b_c,
        out,
        tuple(int(v) for v in stride),
        tuple(int(v) for v in padding),
        str(temporal_pad_mode),
        str(spatial_pad_mode),
        ot,
        dt,
        ht,
        bool(has_bias),
        int(ic_t),
        acc_ws,
    )
    return out


def run_depthwise_temporal_conv3d_ndhwc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stride_d: int = 1,
    pad_front: int = 0,
    pad_behind: int = 0,
    apply_silu: bool = False,
    core_num: int = 4,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core depthwise temporal Conv3D (kernel ``(kD, 1, 1)``) in ``NDHWC``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,H,W,C], got shape={tuple(x.shape)} dtype={x.dtype}")
    if weight.ndim != 5 or weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must be BF16 [C,1,kD,1,1], got shape={tuple(weight.shape)} dtype={weight.dtype}")
    x_c = x.contiguous()
    w_c = weight.contiguous()
    _, iD, iH, iW, channels = x_c.shape
    if w_c.shape[0] != channels or w_c.shape[1] != 1 or w_c.shape[3:] != (1, 1):
        raise ValueError(f"depthwise temporal weight must be [{channels},1,kD,1,1], got {tuple(w_c.shape)}")
    if channels % core_num != 0:
        raise ValueError(f"channels {channels} must be divisible by core_num {core_num}")
    kd = w_c.shape[2]
    oD = _conv3d_output_dim(iD, pad_front, pad_behind, kd, stride_d)
    if bias is not None:
        b_c = bias.contiguous()
        _require_bf16("bias", b_c, (channels,))
        has_bias = True
    else:
        b_c = torch.empty((1,), dtype=torch.bfloat16, device=x_c.device)
        has_bias = False
    out = torch.empty((1, oD, iH, iW, channels), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (1, oD, iH, iW, channels))
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    c_per_core = channels // core_num
    bytes_per_h = max((iD + oD) * iW * c_per_core * 2, 1)
    ht = min(iH, max(1, CONV3D_ACT_TILE_BYTES // bytes_per_h)) if h_tile is None else max(1, min(h_tile, iH))
    ensure_brun_session()
    depthwise_temporal_conv3d_ndhwc_kernel[core_num](
        x_c,
        w_c,
        b_c,
        out,
        int(stride_d),
        int(pad_front),
        int(pad_behind),
        int(ht),
        bool(has_bias),
        bool(apply_silu),
    )
    return out


def run_pointwise_conv3d_ndhwc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    residual: Optional[torch.Tensor] = None,
    core_num: int = 4,
    row_tile: int = POINTWISE_ROW_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core ``1x1x1`` pointwise Conv3D via ``projection.py`` TENG MatMul."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,H,W,IC], got shape={tuple(x.shape)} dtype={x.dtype}")
    if weight.ndim == 5:
        if weight.shape[2:] != (1, 1, 1):
            raise ValueError(f"pointwise weight must have kernel (1,1,1), got {tuple(weight.shape)}")
        w_2d = weight.reshape(weight.shape[0], weight.shape[1]).contiguous()
    elif weight.ndim == 2:
        w_2d = weight.contiguous()
    else:
        raise ValueError(f"weight must be rank-2 or rank-5, got {weight.ndim}")
    x_c = x.contiguous()
    _, d, h, w, ic = x_c.shape
    oc = w_2d.shape[0]
    _require_bf16("weight", w_2d, (oc, ic))
    if oc % core_num != 0:
        raise ValueError(f"OC {oc} must be divisible by core_num {core_num}")
    total_rows = d * h * w
    if bias is not None:
        b_c = bias.contiguous()
        _require_bf16("bias", b_c, (oc,))
        has_bias = True
    else:
        b_c = torch.empty((1,), dtype=torch.bfloat16, device=x_c.device)
        has_bias = False
    if residual is not None:
        res_c = residual.contiguous()
        _require_bf16("residual", res_c, (1, d, h, w, oc))
        res_2d = res_c.reshape(total_rows, oc)
        has_residual = True
    else:
        res_2d = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        has_residual = False
    out = torch.empty((1, d, h, w, oc), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (1, d, h, w, oc))
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    ensure_brun_session()
    pointwise_conv3d_2d_kernel[core_num](
        x_c.reshape(total_rows, ic),
        w_2d,
        b_c,
        res_2d,
        out.reshape(total_rows, oc),
        int(min(row_tile, total_rows)),
        bool(has_bias),
        bool(has_residual),
    )
    return out


def run_bilinear_upsample2x_ndhwc(
    x: torch.Tensor,
    *,
    core_num: int = 4,
    c_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch exact spatial x2 trilinear/bilinear upsampling in ``NDHWC``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,H,W,C], got shape={tuple(x.shape)} dtype={x.dtype}")
    x_c = x.contiguous()
    _, d, h, w, channels = x_c.shape
    out = (
        torch.empty((1, d, 2 * h, 2 * w, channels), dtype=torch.bfloat16, device=x_c.device)
        if output is None
        else output
    )
    _require_bf16("output", out, (1, d, 2 * h, 2 * w, channels))
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    # Peak OCM per frame holds up_w + up_hw + FP32 intermediates (~12 B * 4*h*w*c_tile).
    bytes_per_c = max(4 * h * w * 12, 1)
    ct = (
        min(channels, max(1, CONV3D_ACT_TILE_BYTES // bytes_per_c)) if c_tile is None else max(1, min(c_tile, channels))
    )
    ensure_brun_session()
    bilinear_upsample2x_ndhwc_kernel[core_num](x_c, out, int(ct))
    return out


def run_pixel_unshuffle_2x_ndhwc(
    x: torch.Tensor,
    *,
    core_num: int = 4,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch Direct-NDHWC 2x2 pixel-unshuffle."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,2H,2W,C], got shape={tuple(x.shape)} dtype={x.dtype}")
    x_c = x.contiguous()
    _, d, ih, iw, channels = x_c.shape
    if ih % 2 != 0 or iw % 2 != 0:
        raise ValueError(f"spatial dims must be even for 2x unshuffle, got {(ih, iw)}")
    oh, ow = ih // 2, iw // 2
    out = (
        torch.empty((1, d, oh, ow, channels * 4), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    )
    _require_bf16("output", out, (1, d, oh, ow, channels * 4))
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    bytes_per_oh = max(4 * ow * channels * 2 * 3, 1)
    ht = min(oh, max(1, CONV3D_ACT_TILE_BYTES // bytes_per_oh)) if h_tile is None else max(1, min(h_tile, oh))
    ensure_brun_session()
    pixel_unshuffle_2x_ndhwc_kernel[core_num](x_c, out, int(ht))
    return out


def run_depth_to_space_3d_ndhwc(
    x: torch.Tensor,
    *,
    stride: tuple[int, int, int],
    drop_first_frame: bool = False,
    core_num: int = 4,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch Direct-NDHWC 3D DepthToSpace pixel-shuffle."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,H,W,C*p1*p2*p3], got shape={tuple(x.shape)} dtype={x.dtype}")
    p1, p2, p3 = stride
    if p1 <= 0 or p2 <= 0 or p3 <= 0:
        raise ValueError(f"stride factors must be positive, got {stride}")
    x_c = x.contiguous()
    _, d, h, w, ic = x_c.shape
    factor = p1 * p2 * p3
    if ic % factor != 0:
        raise ValueError(f"channels {ic} must be divisible by stride product {factor}")
    oc = ic // factor
    drop = 1 if drop_first_frame else 0
    out_shape = (1, d * p1 - drop, h * p2, w * p3, oc)
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, out_shape)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    bytes_per_h = max(w * ic * 2 * 4, 1)
    ht = min(h, max(1, CONV3D_ACT_TILE_BYTES // bytes_per_h)) if h_tile is None else max(1, min(h_tile, h))
    ensure_brun_session()
    depth_to_space_3d_ndhwc_kernel[core_num](
        x_c,
        out,
        (int(p1), int(p2), int(p3)),
        bool(drop_first_frame),
        int(ht),
    )
    return out
