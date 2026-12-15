"""MXFP8 weight-quantized stride-1 Conv3D DSL kernel for MiniMax-H3 / LTX-2.5 Video VAE.

Lowers stride-1 3D convolutions with ``IC >= 64`` (``IC % 32 == 0``) to shifted
contiguous 2D ``ax.dsl.matmul`` using pre-transposed MXFP8 weights
(``float8_e4m3fn`` payload + ``float8_e8m0fnu`` per-32-IC E8M0 scales) with
BF16 activations and FP32 tap accumulation.

Weight layout:
    Offline ``quantize_conv3d_weight_mxfp8`` converts standard
    ``[OC, IC, kD, kH, kW]`` BF16 weights into:

    * ``w_fp8``: ``[kD, kH, kW, OC, IC]`` contiguous ``torch.float8_e4m3fn``
    * ``w_scale``: ``[kD, kH, kW, OC, IC // 32]`` contiguous ``torch.float8_e8m0fnu``

    Keeping ``(kD, kH, kW)`` as the outer dimensions preserves kernel dimensions
    in the tensor shape and eliminates runtime weight transposes completely:
    every tap slice ``[oc_len, ic_tile]`` is already in the exact transposed
    ``(N, K)`` layout consumed by ``ax.dsl.matmul(..., transposed=True)``.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax

from .common import _publish_for_readers
from .common import _require_bf16
from .conv3d_common import CONV3D_MATMUL_ACT_BYTES
from .conv3d_common import CONV3D_MATMUL_SHOCM_X_BYTES
from .conv3d_common import CONV3D_MATMUL_TOTAL_OCM_BYTES
from .conv3d_common import _conv3d_output_dim
from .conv3d_common import _load_ndhwc_input_tile
from .conv3d_common import _pad_ocm_axis_reflect
from .conv3d_common import _pad_ocm_axis_replicate
from .conv3d_common import _pad_ocm_axis_zero
from .norm3d_common import _check_same_device
from .norm3d_common import _row_shard
from .norm3d_common import _scalar_i32
from .projection import MXFP8_BLOCK_SIZE
from .projection import MXFP8_SCALE_DTYPE
from .runtime import ensure_brun_session

# FP8_E4M3 maximum representable value (1.75 * 2**8 = 448.0) and exponent bias.
_MXFP8_EMAX = 8.0
_MXFP8_LIMIT = 448.0
_E8M0_BIAS = 127.0

# MXFP8 weights are 1 byte/element (+ 1/32 byte scale), ~2x smaller than BF16.
# Allowing 3.70 MB lets IC=1024, k_vol=27, OC_tile=128 (3.54 MB + 0.11 MB = 3.65 MB)
# stay in a single IC wave with zero FP32 DDR accumulation traffic.
CONV3D_MXFP8_WEIGHT_BYTES = 3_700_000


def can_use_conv3d_mxfp8(
    x_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    stride: tuple[int, int, int] = (1, 1, 1),
) -> bool:
    """Return whether a Conv3D layer is eligible for MXFP8 MatMul execution.

    ``weight_shape`` may be either standard ``(OC, IC, kD, kH, kW)`` or
    pre-transposed ``(kD, kH, kW, OC, IC)``; ``x_shape`` is ``(1, D, H, W, IC)``.
    """
    if len(x_shape) != 5 or len(weight_shape) != 5 or x_shape[0] != 1:
        return False
    sd, sh, sw = stride
    if sd != 1 or sh != 1 or sw != 1:
        return False
    ic = x_shape[4]
    if ic < 64 or ic % MXFP8_BLOCK_SIZE != 0:
        return False
    if weight_shape[1] == ic:
        oc, _, kd, kh, kw = weight_shape
    elif weight_shape[4] == ic:
        kd, kh, kw, oc, _ = weight_shape
    else:
        return False
    return oc >= 4 and oc % 4 == 0 and (kd * kh * kw) > 1


def quantize_conv3d_weight_mxfp8(
    weight_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline-transpose and MXFP8-quantize a Conv3D weight tensor.

    Args:
        weight_bf16: Standard Conv3D weight ``[OC, IC, kD, kH, kW]`` (BF16/FP32/FP16)
            with ``IC >= 64``, ``IC % 32 == 0``, and ``OC % 4 == 0``.

    Returns:
        ``(w_fp8, w_scale)`` where:
            * ``w_fp8`` is contiguous ``torch.float8_e4m3fn`` with shape
              ``(kD, kH, kW, OC, IC)``.
            * ``w_scale`` is contiguous ``torch.float8_e8m0fnu`` with shape
              ``(kD, kH, kW, OC, IC // 32)``.
    """
    if weight_bf16.ndim != 5:
        raise ValueError(f"weight_bf16 must be 5D [OC,IC,kD,kH,kW], got shape={tuple(weight_bf16.shape)}")
    oc, ic, kd, kh, kw = weight_bf16.shape
    if ic < 64 or ic % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 Conv3D requires IC >= 64 and IC % {MXFP8_BLOCK_SIZE} == 0, got IC={ic}")
    if oc < 4 or oc % 4 != 0:
        raise ValueError(f"MXFP8 Conv3D requires OC >= 4 and OC % 4 == 0, got OC={oc}")

    # Pre-transpose [OC, IC, kD, kH, kW] -> [kD, kH, kW, OC, IC] for zero runtime transpose.
    w_t = weight_bf16.detach().permute(2, 3, 4, 0, 1).contiguous().float()
    n_groups = ic // MXFP8_BLOCK_SIZE
    groups = w_t.reshape(kd, kh, kw, oc, n_groups, MXFP8_BLOCK_SIZE)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    exponent = torch.clamp(torch.floor(torch.log2(amax + 1e-30)) - _MXFP8_EMAX, -127.0, 127.0)
    scale_val = torch.exp2(exponent)
    w_fp8 = (
        torch.clamp(groups / scale_val, -_MXFP8_LIMIT, _MXFP8_LIMIT)
        .to(torch.float8_e4m3fn)
        .reshape(kd, kh, kw, oc, ic)
        .contiguous()
    )
    scale_u8 = torch.clamp(exponent + _E8M0_BIAS, 0.0, 255.0).to(torch.uint8).squeeze(-1).contiguous()
    w_scale = scale_u8.view(MXFP8_SCALE_DTYPE)
    return w_fp8, w_scale


def _mxfp8_weight_bytes(oc_len: int, ic_len: int, k_vol: int) -> int:
    """Return approximate OCM bytes for MXFP8 weight + E8M0 scale tiles."""
    w_bytes = oc_len * ic_len * k_vol
    # E8M0 scale has trailing dim ic_len // 32; AX8860 aligns trailing dim to 32B.
    s_row_bytes = max(32, ((ic_len // MXFP8_BLOCK_SIZE + 31) // 32) * 32)
    s_bytes = oc_len * k_vol * s_row_bytes
    return w_bytes + s_bytes


def _conv3d_mxfp8_is_d_sharded(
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
        and (oc % core_num != 0 or (oc <= 256 and _mxfp8_weight_bytes(oc, ic, k_vol) <= CONV3D_MXFP8_WEIGHT_BYTES))
    )


def _auto_conv3d_mxfp8_ic_tile(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    padding: tuple[int, int, int, int, int, int],
    core_num: int,
    oc_tile: Optional[int] = None,
) -> int:
    """Select IC wave size for MXFP8 MatMul Conv3D (multiple of 32)."""
    _, iD, _, _, ic = x_shape
    kd, kh, kw, oc, _ = w_shape
    pf, pb, _, _, _, _ = padding
    oD = _conv3d_output_dim(iD, pf, pb, kd, 1)
    k_vol = kd * kh * kw
    d_sharded = _conv3d_mxfp8_is_d_sharded(oD, oc, ic, k_vol, core_num)
    if d_sharded or not (oc >= core_num and oc % core_num == 0):
        return ic
    oc_per_core = oc // core_num
    eff_oc = 128 if oc_tile is None else int(oc_tile)
    if (
        ic >= 1024
        and ic % 512 == 0
        and oc_per_core >= 128
        and oc_per_core % 128 == 0
        and eff_oc >= 128
        and eff_oc % 8 == 0
        and oc_per_core % eff_oc == 0
        and _mxfp8_weight_bytes(eff_oc, ic, k_vol) > CONV3D_MXFP8_WEIGHT_BYTES
        and _mxfp8_weight_bytes(eff_oc, 512, k_vol) <= CONV3D_MXFP8_WEIGHT_BYTES
    ):
        return 512
    return ic


def _auto_conv3d_mxfp8_tiles(
    x_shape: tuple[int, int, int, int, int],
    w_shape: tuple[int, int, int, int, int],
    padding: tuple[int, int, int, int, int, int],
    core_num: int,
    oc_tile: Optional[int],
    h_tile: Optional[int],
) -> tuple[int, int, int]:
    """Select OCM-safe ``(oc_tile, h_tile, ic_tile)`` for MXFP8 Conv3D."""
    _, iD, iH, iW, ic = x_shape
    kd, kh, kw, oc, _ = w_shape
    pf, pb, pt, pbot, pl, pr = padding
    oD = _conv3d_output_dim(iD, pf, pb, kd, 1)
    oH = _conv3d_output_dim(iH, pt, pbot, kh, 1)
    oW = _conv3d_output_dim(iW, pl, pr, kw, 1)
    k_vol = kd * kh * kw

    d_sharded = _conv3d_mxfp8_is_d_sharded(oD, oc, ic, k_vol, core_num)
    oc_sharded = (not d_sharded) and (oc >= core_num and oc % core_num == 0)
    oc_per_core = oc if d_sharded else (oc // core_num if oc_sharded else oc)
    ic_len = _auto_conv3d_mxfp8_ic_tile(x_shape, w_shape, padding, core_num, oc_tile)

    bytes_per_oc = max(_mxfp8_weight_bytes(1, ic_len, k_vol), 1)
    max_oc_cap = 256 if d_sharded else 128
    if oc_tile is None:
        max_oc = min(oc_per_core, max(1, CONV3D_MXFP8_WEIGHT_BYTES // bytes_per_oc), max_oc_cap)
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
    ic_len = _auto_conv3d_mxfp8_ic_tile(x_shape, w_shape, padding, core_num, oc_tile)

    w_in = oW + kw - 1
    w_taps_b = _mxfp8_weight_bytes(oc_tile, ic_len, k_vol)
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
    return int(oc_tile), int(h_tile), int(ic_len)


def _conv3d_mxfp8_matmul_body(
    x,
    w_fp8,
    w_scale,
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
    """4-core stride-1 MXFP8 Conv3D lowered to zero-transpose shifted 2D MatMul."""
    _, iD, iH, iW, ic = x.shape
    kd, kh, kw, oc, _ = w_fp8.shape
    _, oD, oH, oW, _ = output.shape
    pf, pb, pt, pbot, pl, pr = padding
    k_vol = kd * kh * kw
    w_in = oW + kw - 1
    n_scale_groups = ic // MXFP8_BLOCK_SIZE

    eff_ic_tile = ic if (ic_tile <= 0 or ic_tile >= ic) else ic_tile
    assert ic % eff_ic_tile == 0, f"ic ({ic}) must be divisible by ic_tile ({eff_ic_tile})"
    assert eff_ic_tile % MXFP8_BLOCK_SIZE == 0, f"ic_tile ({eff_ic_tile}) must be divisible by {MXFP8_BLOCK_SIZE}"
    eff_s_tile = eff_ic_tile // MXFP8_BLOCK_SIZE
    n_ic_waves = ic // eff_ic_tile
    if n_ic_waves > 1:
        assert acc_workspace is not None and acc_workspace.dtype == ax.fp32
        assert acc_workspace.shape == (core_num, oD * oH, oW, oc_tile)

    d_sharded = _conv3d_mxfp8_is_d_sharded(oD, oc, ic, k_vol, core_num)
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

    # Uniform dynamic D range bounds so all cores share identical BlockGraph topology.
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

    w_3d = w_fp8.reshape(k_vol, oc, ic)
    s_3d = w_scale.reshape(k_vol, oc, n_scale_groups)
    w_flat_2d = w_fp8.reshape(k_vol * oc, ic)
    s_flat_2d = w_scale.reshape(k_vol * oc, n_scale_groups)
    x_dh = x.reshape(iD * iH, iW, ic)

    # AX8860 SDMA index_select on dim=0 requires 32B-aligned trailing dim for w_scale
    # (n_scale_groups >= 32, i.e., ic >= 1024). When n_scale_groups % 32 != 0, keep
    # static OC unrolling (at most 8 tiles/core for OC=4096) so ax.dsl.load is used.
    scale_row_32b_aligned = (n_scale_groups % 32 == 0) and (ic % 32 == 0)
    dyn_oc = oc_sharded and scale_row_32b_aligned and (oc_per_core % oc_tile == 0) and (oc_per_core // oc_tile >= 2)
    total_oc_tiles = (oc // oc_tile) if dyn_oc else 1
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

    def _load_w_and_s_taps(oc_start: int, oc_len: int, w_rows, ic_w: int, tag: str):
        """Load pre-transposed ``[k_vol, oc_len, eff_ic_tile]`` FP8 weights and E8M0 scales with zero transpose."""
        ic0 = ic_w * eff_ic_tile
        ic1 = ic0 + eff_ic_tile
        s0 = ic_w * eff_s_tile
        s1 = s0 + eff_s_tile
        if w_rows is None:
            w_taps = ax.dsl.load(w_3d[:, oc_start : oc_start + oc_len, ic0:ic1])
            s_taps = ax.dsl.load(s_3d[:, oc_start : oc_start + oc_len, s0:s1])
            return w_taps, s_taps

        w_sel = ax.dsl.index_select(w_flat_2d, w_rows, dim=0).reshape(k_vol, oc_len, ic)
        s_sel = ax.dsl.index_select(s_flat_2d, w_rows, dim=0).reshape(k_vol, oc_len, n_scale_groups)
        if n_ic_waves > 1:
            w_sel = w_sel[:, :, ic0:ic1]
            s_sel = s_sel[:, :, s0:s1]
        return w_sel, s_sel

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

    def _run_matmul_taps(x_pad, w_taps, s_taps, b_ocm, ht: int, oc_len: int, *, emit_bf16: bool = True):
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
                    s_2d = s_taps[tap : tap + 1, :, :].reshape(oc_len, eff_s_tile)
                    # matmul: x_2d [m_span,eff_ic_tile] BF16 @ w_2d^T [oc_len,eff_ic_tile] MXFP8 -> y_acc FP32.
                    ax.dsl.matmul(
                        x_2d,
                        w_2d,
                        transposed=True,
                        output_dtype=ax.fp32,
                        output_add_assign=(tap > 0),
                        w_scale=s_2d,
                        r=y_acc,
                    )
        if not emit_bf16:
            return y_acc
        if has_bias:
            return ax.dsl.add(y_acc, b_ocm, output_dtype=ax.bf16)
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
            y_cur = ax.dsl.add(y_prev, y_cur, output_dtype=ax.fp32)

        if not is_last_ic:
            if static_od is not None:
                r_s = static_od * oH + static_oh0
                ax.dsl.store(y_cur, r=acc_t[r_s : r_s + ht, :, :])
            else:
                ax.dsl.select_scatter(y_cur, acc_rows_idx, dim=0, r=acc_t)
            return

        if has_bias:
            y_bf16_rows = ax.dsl.add(y_cur, b_ocm.reshape(1, 1, oc_len), output_dtype=ax.bf16)
        else:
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
        s_taps,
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
                s_taps,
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
            y_mat = _run_matmul_taps(x_ocm, w_taps, s_taps, b_ocm, ht, oc_len, emit_bf16=(n_ic_waves == 1))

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
        s_taps,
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
                    s_taps,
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
                y_mat = _run_matmul_taps(x_ocm, w_taps, s_taps, b_ocm, oh_len, oc_len, emit_bf16=(n_ic_waves == 1))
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
        s_taps,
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
                    s_taps,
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
                y_mat = _run_matmul_taps(x_ocm, w_taps, s_taps, b_ocm, h_tile, oc_len, emit_bf16=(n_ic_waves == 1))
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
        s_taps,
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
                        s_taps,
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
                    y_mat = _run_matmul_taps(x_ocm, w_taps, s_taps, b_ocm, h_tile, oc_len, emit_bf16=(n_ic_waves == 1))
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
        s_taps,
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
                    s_taps,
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
                    w_taps, s_taps, b_ocm, out_t, acc_t, oc_start, oc_end, oc_blk_u32, od, ic_w, f"{oc_tag}_db{bi}"
                )
        if n_int_d > 0:
            for bi, (oh0, oh1) in enumerate(h_bound_ranges):
                _emit_d_range_mm(
                    w_taps,
                    s_taps,
                    b_ocm,
                    out_t,
                    acc_t,
                    oc_start,
                    oc_end,
                    oc_blk_u32,
                    oh0,
                    oh1,
                    ic_w,
                    f"{oc_tag}_hb{bi}",
                )
        if n_int_d > 0 and n_int_h > 0:
            _emit_dh_interior_mm(
                w_taps, s_taps, b_ocm, out_t, acc_t, oc_start, oc_end, oc_blk_u32, ic_w, f"{oc_tag}_in"
            )

    if dyn_oc:
        num_oc_tiles_core = oc_per_core // oc_tile
        core_oc_blk_start = core_id * num_oc_tiles_core
        oc_lane = ax.dsl.from_numpy(np.arange(oc_tile, dtype=np.uint32), prefix="c3mx_ocl")
        w_row_lane = ax.dsl.from_numpy(
            np.asarray([t * oc + c for t in range(k_vol) for c in range(oc_tile)], dtype=np.uint32),
            prefix="c3mx_wrl",
        )
        oc_base_t = _scalar_i32(core_oc_start, "c3mx_ocb")
        oc_step_t = _scalar_i32(oc_tile, "c3mx_ocs")
        oc_blk_base_t = _scalar_i32(core_oc_blk_start, "c3mx_ocbb")
        oc_idx_t = _scalar_i32(0, "c3mx_oci")
        oc_zero_t = _scalar_i32(0, "c3mx_ocz")
        oc_end_t = _scalar_i32(num_oc_tiles_core, "c3mx_oce")
        oc_one_t = _scalar_i32(1, "c3mx_oc1")

        if n_ic_waves == 1:

            def oc_body(oi, output):
                oc_off = ax.dsl.cast(
                    ax.dsl.add(ax.dsl.mul(oi, oc_step_t, output_dtype=ax.int32), oc_base_t, output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                oc_rows = ax.dsl.add(oc_lane, oc_off, output_dtype=ax.uint32)
                w_rows = ax.dsl.add(w_row_lane, oc_off, output_dtype=ax.uint32)
                oc_blk_u32 = ax.dsl.cast(ax.dsl.add(oi, oc_blk_base_t, output_dtype=ax.int32), dtype=ax.uint32)
                w_taps, s_taps = _load_w_and_s_taps(0, oc_tile, w_rows, 0, "c3mx_doc")
                b_ocm = (
                    ax.dsl.cast(ax.dsl.index_select(bias, oc_rows, dim=0), dtype=ax.fp32).reshape(1, oc_tile)
                    if has_bias
                    else None
                )
                _emit_all_dh_mm(w_taps, s_taps, b_ocm, output, None, 0, oc_tile, oc_blk_u32, 0, True, "c3mx_doc")
                return output

            ax.dsl.range(oc_idx_t, oc_zero_t, oc_end_t, oc_one_t, oc_body, output)
        else:

            def oc_body_ic(oi, output, acc_c):
                oc_off = ax.dsl.cast(
                    ax.dsl.add(ax.dsl.mul(oi, oc_step_t, output_dtype=ax.int32), oc_base_t, output_dtype=ax.int32),
                    dtype=ax.uint32,
                )
                oc_rows = ax.dsl.add(oc_lane, oc_off, output_dtype=ax.uint32)
                w_rows = ax.dsl.add(w_row_lane, oc_off, output_dtype=ax.uint32)
                oc_blk_u32 = ax.dsl.cast(ax.dsl.add(oi, oc_blk_base_t, output_dtype=ax.int32), dtype=ax.uint32)
                b_ocm = (
                    ax.dsl.cast(ax.dsl.index_select(bias, oc_rows, dim=0), dtype=ax.fp32).reshape(1, oc_tile)
                    if has_bias
                    else None
                )
                for ic_w in range(n_ic_waves):
                    w_taps, s_taps = _load_w_and_s_taps(0, oc_tile, w_rows, ic_w, f"c3mx_doc_ic{ic_w}")
                    _emit_all_dh_mm(
                        w_taps, s_taps, b_ocm, output, acc_c, 0, oc_tile, oc_blk_u32, ic_w, True, f"c3mx_doc_ic{ic_w}"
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
                w_taps, s_taps = _load_w_and_s_taps(oc_start, oc_len, None, ic_w, f"c3mx_oc{oc_idx}_ic{ic_w}")
                _emit_all_dh_mm(
                    w_taps,
                    s_taps,
                    b_ocm,
                    output,
                    acc_core_base,
                    oc_start,
                    oc_end,
                    None,
                    ic_w,
                    False,
                    f"c3mx_oc{oc_idx}_ic{ic_w}",
                )

    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_CONV3D_MXFP8_DUMP_PATH", "/tmp/minimax_h3_conv3d_mxfp8"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def conv3d_ndhwc_mxfp8_kernel(
    x,
    w_fp8,
    w_scale,
    bias,
    output,
    stride,
    padding,
    temporal_pad_mode,
    spatial_pad_mode,
    oc_tile,
    h_tile,
    has_bias,
    ic_tile=0,
    acc_workspace=None,
):
    """4-core OCM-tiled MXFP8 weight-quantized stride-1 Conv3D in ``NDHWC`` layout."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(w_fp8.shape) == 5 and len(w_scale.shape) == 5 and len(output.shape) == 5
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    n, iD, iH, iW, ic = x.shape
    kd, kh, kw, oc, w_ic = w_fp8.shape
    s_kd, s_kh, s_kw, s_oc, s_g = w_scale.shape
    _, oD, oH, oW, out_c = output.shape
    assert n == 1 and w_ic == ic and out_c == oc
    assert ic >= 64 and ic % MXFP8_BLOCK_SIZE == 0
    assert (s_kd, s_kh, s_kw, s_oc, s_g) == (kd, kh, kw, oc, ic // MXFP8_BLOCK_SIZE)
    sd, sh, sw = stride
    assert sd == 1 and sh == 1 and sw == 1, f"MXFP8 Conv3D requires stride=(1,1,1), got {stride}"
    pf, pb, pt, pbot, pl, pr = padding
    assert oD == _conv3d_output_dim(iD, pf, pb, kd, 1)
    assert oH == _conv3d_output_dim(iH, pt, pbot, kh, 1)
    assert oW == _conv3d_output_dim(iW, pl, pr, kw, 1)

    _conv3d_mxfp8_matmul_body(
        x,
        w_fp8,
        w_scale,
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
    return output


def run_conv3d_ndhwc_mxfp8(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stride: tuple[int, int, int] = (1, 1, 1),
    padding: tuple[int, int, int, int, int, int] = (1, 1, 1, 1, 1, 1),
    temporal_pad_mode: str = "replicate_symmetric",
    spatial_pad_mode: str = "zeros",
    core_num: int = 4,
    oc_tile: Optional[int] = None,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core OCM-tiled MXFP8 weight-quantized stride-1 Conv3D in ``NDHWC``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,D,H,W,IC], got shape={tuple(x.shape)} dtype={x.dtype}")
    if w_fp8.ndim != 5 or w_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"w_fp8 must be float8_e4m3fn [kD,kH,kW,OC,IC], got shape={tuple(w_fp8.shape)} dtype={w_fp8.dtype}"
        )
    if w_scale.ndim != 5 or w_scale.dtype != MXFP8_SCALE_DTYPE:
        raise ValueError(
            f"w_scale must be float8_e8m0fnu [kD,kH,kW,OC,IC//32], got shape={tuple(w_scale.shape)} dtype={w_scale.dtype}"
        )

    x_c = x.contiguous()
    w_c = w_fp8.contiguous()
    s_c = w_scale.contiguous()
    _, iD, iH, iW, ic = x_c.shape
    kd, kh, kw, oc, w_ic = w_c.shape
    if w_ic != ic:
        raise ValueError(f"w_fp8 IC {w_ic} does not match input IC {ic}")
    if ic < 64 or ic % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MXFP8 Conv3D requires IC >= 64 and IC % {MXFP8_BLOCK_SIZE} == 0, got IC={ic}")
    if tuple(s_c.shape) != (kd, kh, kw, oc, ic // MXFP8_BLOCK_SIZE):
        raise ValueError(f"w_scale shape must be {(kd, kh, kw, oc, ic // MXFP8_BLOCK_SIZE)}, got {tuple(s_c.shape)}")

    sd, sh, sw = stride
    if (sd, sh, sw) != (1, 1, 1):
        raise ValueError(f"MXFP8 Conv3D requires stride=(1,1,1), got {stride}")
    pf, pb, pt, pbot, pl, pr = padding
    if any(p < 0 for p in padding):
        raise ValueError(f"padding must be non-negative, got {padding}")
    if spatial_pad_mode == "reflect" and (iH <= pt or iH <= pbot or iW <= pl or iW <= pr):
        raise ValueError(f"reflect padding {(pt, pbot, pl, pr)} requires H > pad_h and W > pad_w, got {(iH, iW)}")

    oD = _conv3d_output_dim(iD, pf, pb, kd, 1)
    oH = _conv3d_output_dim(iH, pt, pbot, kh, 1)
    oW = _conv3d_output_dim(iW, pl, pr, kw, 1)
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
    _check_same_device(x_c, w_fp8=w_c, w_scale=s_c, bias=b_c, output=out)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")

    ot, ht, ic_t = _auto_conv3d_mxfp8_tiles(tuple(x_c.shape), tuple(w_c.shape), padding, core_num, oc_tile, h_tile)
    acc_ws = torch.empty((core_num, oD * oH, oW, ot), dtype=torch.float32, device=x_c.device) if ic_t < ic else None
    ensure_brun_session()
    conv3d_ndhwc_mxfp8_kernel[core_num](
        x_c,
        w_c,
        s_c,
        b_c,
        out,
        (1, 1, 1),
        tuple(int(v) for v in padding),
        str(temporal_pad_mode),
        str(spatial_pad_mode),
        ot,
        ht,
        bool(has_bias),
        int(ic_t),
        acc_ws,
    )
    return out
