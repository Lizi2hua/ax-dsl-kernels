"""Stage 3 fused AX8860 DSL kernels for LTX-2.5 ConvVideoDecoder.

Implements three DDR-bandwidth-saving fused kernels without modifying
``ltx_video_vae_decoder.py`` or ``conv3d_common.py``:

* **Opt 3** (``ltx_vae_add_pixelnorm_silu_kernel`` /
  ``run_ltx_vae_add_pixelnorm_silu``): 4-core ``ax.dsl.range`` fused
  ``out_res = x + h`` and ``out_act = SiLU(PixelNorm(out_res, eps))`` in a
  single pass, eliminating one full DDR read and kernel launch at every
  back-to-back ``ResnetBlock3D`` transition and before ``conv_norm_out``.
* **Opt 5** (``ltx_vae_d2s_repeat_add_kernel`` /
  ``run_ltx_vae_d2s_repeat_add``): 4-core fused 3D ``DepthToSpace`` +
  ``drop_first_frame`` + channel ``repeat`` + residual add against ``h_d2s``
  in OCM, eliminating the intermediate ``skip_base`` DDR write and read.
* **Opt 6** (``ltx_vae_unpatchify_to_rgb24_kernel`` /
  ``run_ltx_vae_unpatchify_to_rgb24``): 4-core fused Direct-NDHWC
  ``unpatchify`` + BF16 ``[-1, 1] -> [0, 255]`` UINT8 RGB24 conversion in
  OCM, eliminating the intermediate BF16 RGB tensor DDR write and read.

All ``@ax.builder`` kernel names end with ``_kernel`` so BRUN caching attaches
automatically.  The DSL builders use ``assert`` for shape invariants, so
tracing must run with assertions enabled (never ``python -O``).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch

import axnn.dsl as ax

from .common import _require_bf16
from .norm3d_common import NORM_ROW_TILE
from .norm3d_common import _check_same_device
from .norm3d_common import _range_row_indices
from .norm3d_common import _row_shard
from .norm3d_common import _scalar_i32
from .norm3d_common import _uniform_range_split
from .norm3d_common import ocm_pixelnorm
from .runtime import ensure_brun_session

LTX_VAE_FUSED_DEFAULT_EPS = 1e-6


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_ADD_PN_SILU_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_add_pn_silu"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_add_pixelnorm_silu_kernel(x, h, out_res, out_act, eps, row_tile):
    """4-core ``ax.dsl.range`` fused ``out_res = x + h`` and ``out_act = SiLU(PixelNorm(out_res, eps))``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and x.shape == h.shape
    assert x.shape == out_res.shape and x.shape == out_act.shape
    assert x.dtype == ax.bf16 and h.dtype == ax.bf16
    assert out_res.dtype == ax.bf16 and out_act.dtype == ax.bf16
    total_rows, _ = x.shape

    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return out_res, out_act

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, row_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "apns_idx")
        start = _scalar_i32(0, "apns_start")
        stop = _scalar_i32(full_tiles, "apns_stop")
        step = _scalar_i32(1, "apns_step")

        def body(tile_idx, out_res, out_act):
            rows = _range_row_indices(tile_idx, row_start=row_start, row_tile=row_tile, prefix="apns")
            x_tile = ax.dsl.index_select(x, rows, dim=0)
            h_tile = ax.dsl.index_select(h, rows, dim=0)
            s_tile = ax.dsl.add(x_tile, h_tile, output_dtype=ax.bf16)
            ax.dsl.select_scatter(s_tile, rows, dim=0, r=out_res)
            act_tile = ax.dsl.silu(ocm_pixelnorm(s_tile, eps=eps), output_dtype=ax.bf16)
            ax.dsl.select_scatter(act_tile, rows, dim=0, r=out_act)
            return out_res, out_act

        ax.dsl.range(idx, start, stop, step, body, out_res, out_act)

    if tail_rows > 0:
        r0 = row_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x[r0:r1, :])
        h_tile = ax.dsl.load(h[r0:r1, :])
        s_tile = ax.dsl.add(x_tile, h_tile, output_dtype=ax.bf16)
        ax.dsl.store(s_tile, r=out_res[r0:r1, :])
        act_tile = ax.dsl.silu(ocm_pixelnorm(s_tile, eps=eps), output_dtype=ax.bf16)
        ax.dsl.store(act_tile, r=out_act[r0:r1, :])
    return out_res, out_act


def _indices_from_i32_base(base_i32, count: int, prefix: str):
    """Build ``[count]`` UINT32 indices ``base_i32 + arange(count)``."""
    lane = ax.dsl.from_numpy(np.arange(count, dtype=np.uint32), prefix=f"{prefix}_lane")
    base_u32 = ax.dsl.cast(base_i32, dtype=ax.uint32)
    return ax.dsl.add(lane, base_u32, output_dtype=ax.uint32)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_D2S_REP_ADD_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_d2s_rep_add"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_d2s_repeat_add_kernel(h_d2s, x_in, output, stride, drop_first_frame, num_repeat, h_tile):
    """4-core ``ax.dsl.range`` fused ``DepthToSpace3D(x_in)`` + ``repeat(num_repeat)`` + add ``h_d2s``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x_in.shape) == 5 and len(h_d2s.shape) == 5 and len(output.shape) == 5
    assert x_in.dtype == ax.bf16 and h_d2s.dtype == ax.bf16 and output.dtype == ax.bf16
    p1, p2, p3 = stride
    n, d, h, w, ic = x_in.shape
    factor = p1 * p2 * p3
    assert n == 1 and p1 >= 1 and p2 >= 1 and p3 >= 1
    assert num_repeat >= 1 and ic % factor == 0
    base_c = ic // factor
    out_c = base_c * num_repeat
    drop = 1 if drop_first_frame else 0
    d_out = d * p1 - drop
    h_out = h * p2
    w_out = w * p3
    expected_out = (1, d_out, h_out, w_out, out_c)
    assert h_d2s.shape == expected_out and output.shape == expected_out

    x_2d = x_in.reshape(d * h, w * ic)
    h_2d = h_d2s.reshape(d_out * h_out, w_out * out_c)
    out_2d = output.reshape(d_out * h_out, w_out * out_c)

    def _d2s_tile(tile_2d, ht: int):
        # Exact DepthToSpace3D channel order (base_c, p1, p2, p3) -> [p1, ht*p2, w_out, base_c].
        s1 = ax.dsl.transpose(tile_2d.reshape(ht * w, base_c, p1, p2 * p3), perm=(2, 0, 1, 3))
        s2 = ax.dsl.transpose(s1.reshape(p1, ht, w, base_c, p2 * p3), perm=(0, 1, 2, 4, 3))
        s3 = ax.dsl.transpose(s2.reshape(p1 * ht, w, p2, p3, base_c), perm=(0, 2, 1, 3, 4))
        return s3.reshape(p1, ht * p2, w_out, base_c)

    def _repeat_add_frame(skip_frame, h_frame_2d, ht: int):
        if num_repeat == 1:
            skip_rep = skip_frame
        else:
            skip_rep = ax.dsl.concat(*([skip_frame] * num_repeat), dim=-1)
        return ax.dsl.add(h_frame_2d, skip_rep.reshape(ht * p2, w_out * out_c), output_dtype=ax.bf16)

    # Fast flat O(1) range path when p1 == 1 and not drop_first_frame (e.g. Stage 3):
    # (d, h) flattens linearly to (d, h*p2) with perfect 4-core load balancing.
    if p1 == 1 and not drop_first_frame:
        total_rows = d * h
        row_start, local_rows = _row_shard(total_rows, core_id, core_num)
        if local_rows == 0:
            return output
        emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, h_tile, core_num)
        if emit_range:
            idx = _scalar_i32(0, "d2s_f_idx")
            start = _scalar_i32(0, "d2s_f_start")
            stop = _scalar_i32(full_tiles, "d2s_f_stop")
            step = _scalar_i32(1, "d2s_f_step")
            p2_s = _scalar_i32(p2, "d2s_f_p2")
            stride_x = _scalar_i32(h_tile, "d2s_f_sx")
            base_x = _scalar_i32(row_start, "d2s_f_bx")

            def flat_body(tile_idx, out_2d):
                r_base = ax.dsl.add(
                    ax.dsl.mul(tile_idx, stride_x, output_dtype=ax.int32), base_x, output_dtype=ax.int32
                )
                x_rows = _indices_from_i32_base(r_base, h_tile, "d2s_fx")
                o_base = ax.dsl.mul(r_base, p2_s, output_dtype=ax.int32)
                o_rows = _indices_from_i32_base(o_base, h_tile * p2, "d2s_fo")
                tile = ax.dsl.index_select(x_2d, x_rows, dim=0)
                unpacked = _d2s_tile(tile, h_tile)
                h_frame = ax.dsl.index_select(h_2d, o_rows, dim=0)
                out_frame = _repeat_add_frame(unpacked[0:1, :, :, :], h_frame, h_tile)
                ax.dsl.select_scatter(out_frame, o_rows, dim=0, r=out_2d)
                return out_2d

            ax.dsl.range(idx, start, stop, step, flat_body, out_2d)

        if tail_rows > 0:
            r0 = row_start + full_tiles * h_tile
            r1 = r0 + tail_rows
            tile = ax.dsl.load(x_2d[r0:r1, :])
            unpacked = _d2s_tile(tile, tail_rows)
            h_frame = ax.dsl.load(h_2d[r0 * p2 : r1 * p2, :])
            out_frame = _repeat_add_frame(unpacked[0:1, :, :, :], h_frame, tail_rows)
            ax.dsl.store(out_frame, r=out_2d[r0 * p2 : r1 * p2, :])
        return output

    # General temporal-upsampling path (p1 > 1 or drop_first_frame):
    # 1) If drop_first_frame and p1 > 1, shard d_idx=0 across all cores over h.
    if drop_first_frame and p1 > 1:
        h_start0, local_h0 = _row_shard(h, core_id, core_num)
        if local_h0 > 0:
            emit_r0, full_t0, tail_h0 = _uniform_range_split(h, local_h0, h_tile, core_num)
            if emit_r0:
                idx0 = _scalar_i32(0, "d2s_d0_idx")
                start0 = _scalar_i32(0, "d2s_d0_start")
                stop0 = _scalar_i32(full_t0, "d2s_d0_stop")
                step0 = _scalar_i32(1, "d2s_d0_step")
                sx0 = _scalar_i32(h_tile, "d2s_d0_sx")
                bx0 = _scalar_i32(h_start0, "d2s_d0_bx")
                p2_s0 = _scalar_i32(p2, "d2s_d0_p2")

                def d0_body(tile_idx, out_2d):
                    h_base = ax.dsl.add(ax.dsl.mul(tile_idx, sx0, output_dtype=ax.int32), bx0, output_dtype=ax.int32)
                    x_rows = _indices_from_i32_base(h_base, h_tile, "d2s_d0x")
                    tile = ax.dsl.index_select(x_2d, x_rows, dim=0)
                    unpacked = _d2s_tile(tile, h_tile)
                    oh_base = ax.dsl.mul(h_base, p2_s0, output_dtype=ax.int32)
                    for t_sub in range(1, p1):
                        od_off = _scalar_i32((t_sub - 1) * h_out, f"d2s_d0_od{t_sub}")
                        o_base = ax.dsl.add(oh_base, od_off, output_dtype=ax.int32)
                        o_rows = _indices_from_i32_base(o_base, h_tile * p2, f"d2s_d0o{t_sub}")
                        h_frame = ax.dsl.index_select(h_2d, o_rows, dim=0)
                        out_frame = _repeat_add_frame(unpacked[t_sub : t_sub + 1, :, :, :], h_frame, h_tile)
                        ax.dsl.select_scatter(out_frame, o_rows, dim=0, r=out_2d)
                    return out_2d

                ax.dsl.range(idx0, start0, stop0, step0, d0_body, out_2d)

            if tail_h0 > 0:
                h0 = h_start0 + full_t0 * h_tile
                h1 = h0 + tail_h0
                tile = ax.dsl.load(x_2d[h0:h1, :])
                unpacked = _d2s_tile(tile, tail_h0)
                for t_sub in range(1, p1):
                    od_base = (t_sub - 1) * h_out
                    h_frame = ax.dsl.load(h_2d[od_base + h0 * p2 : od_base + h1 * p2, :])
                    out_frame = _repeat_add_frame(unpacked[t_sub : t_sub + 1, :, :, :], h_frame, tail_h0)
                    ax.dsl.store(out_frame, r=out_2d[od_base + h0 * p2 : od_base + h1 * p2, :])

    # 2) Remaining input frames d_begin .. d-1: shard across cores with nested O(1) ax.dsl.range.
    d_begin = 1 if drop_first_frame else 0
    d_rem = d - d_begin
    if d_rem <= 0:
        return output

    d_off, d_count = _row_shard(d_rem, core_id, core_num)
    d_start = d_begin + d_off
    full_h_tiles, tail_h = divmod(h, h_tile)

    if d_rem >= core_num:
        d_idx_var = _scalar_i32(d_start, "d2s_d_idx")
        d_start_s = _scalar_i32(d_start, "d2s_d_start")
        d_stop_s = _scalar_i32(d_start + d_count, "d2s_d_stop")
        d_step_s = _scalar_i32(1, "d2s_d_step")
        h_s = _scalar_i32(h, "d2s_h")
        p1_s = _scalar_i32(p1, "d2s_p1")
        drop_s = _scalar_i32(drop, "d2s_drop")
        hout_s = _scalar_i32(h_out, "d2s_hout")
        ht_s = _scalar_i32(h_tile, "d2s_ht")
        htp2_s = _scalar_i32(h_tile * p2, "d2s_htp2")

        def outer_d_body(d_idx, out_2d):
            if full_h_tiles > 0:
                h_idx_var = _scalar_i32(0, "d2s_h_idx")
                h_start_s = _scalar_i32(0, "d2s_h_start")
                h_stop_s = _scalar_i32(full_h_tiles, "d2s_h_stop")
                h_step_s = _scalar_i32(1, "d2s_h_step")

                def inner_h_body(ht_idx, out_2d):
                    x_d_base = ax.dsl.mul(d_idx, h_s, output_dtype=ax.int32)
                    od_base_frame = ax.dsl.sub(
                        ax.dsl.mul(d_idx, p1_s, output_dtype=ax.int32), drop_s, output_dtype=ax.int32
                    )
                    o_d_base = ax.dsl.mul(od_base_frame, hout_s, output_dtype=ax.int32)
                    x_base = ax.dsl.add(
                        x_d_base, ax.dsl.mul(ht_idx, ht_s, output_dtype=ax.int32), output_dtype=ax.int32
                    )
                    x_rows = _indices_from_i32_base(x_base, h_tile, "d2s_x")
                    tile = ax.dsl.index_select(x_2d, x_rows, dim=0)
                    unpacked = _d2s_tile(tile, h_tile)
                    oh_off = ax.dsl.mul(ht_idx, htp2_s, output_dtype=ax.int32)
                    for t_sub in range(p1):
                        t_off = _scalar_i32(t_sub * h_out, f"d2s_t{t_sub}")
                        o_base = ax.dsl.add(
                            ax.dsl.add(o_d_base, t_off, output_dtype=ax.int32),
                            oh_off,
                            output_dtype=ax.int32,
                        )
                        o_rows = _indices_from_i32_base(o_base, h_tile * p2, f"d2s_o{t_sub}")
                        h_frame = ax.dsl.index_select(h_2d, o_rows, dim=0)
                        out_frame = _repeat_add_frame(unpacked[t_sub : t_sub + 1, :, :, :], h_frame, h_tile)
                        ax.dsl.select_scatter(out_frame, o_rows, dim=0, r=out_2d)
                    return out_2d

                ax.dsl.range(h_idx_var, h_start_s, h_stop_s, h_step_s, inner_h_body, out_2d)

            if tail_h > 0:
                x_d_base_t = ax.dsl.mul(d_idx, h_s, output_dtype=ax.int32)
                od_base_frame_t = ax.dsl.sub(
                    ax.dsl.mul(d_idx, p1_s, output_dtype=ax.int32), drop_s, output_dtype=ax.int32
                )
                o_d_base_t = ax.dsl.mul(od_base_frame_t, hout_s, output_dtype=ax.int32)
                h_tail_off = _scalar_i32(full_h_tiles * h_tile, "d2s_htail")
                oh_tail_off = _scalar_i32(full_h_tiles * h_tile * p2, "d2s_ohtail")
                x_base = ax.dsl.add(x_d_base_t, h_tail_off, output_dtype=ax.int32)
                x_rows = _indices_from_i32_base(x_base, tail_h, "d2s_xt")
                tile = ax.dsl.index_select(x_2d, x_rows, dim=0)
                unpacked = _d2s_tile(tile, tail_h)
                for t_sub in range(p1):
                    t_off = _scalar_i32(t_sub * h_out, f"d2s_tt{t_sub}")
                    o_base = ax.dsl.add(
                        ax.dsl.add(o_d_base_t, t_off, output_dtype=ax.int32),
                        oh_tail_off,
                        output_dtype=ax.int32,
                    )
                    o_rows = _indices_from_i32_base(o_base, tail_h * p2, f"d2s_ot{t_sub}")
                    h_frame = ax.dsl.index_select(h_2d, o_rows, dim=0)
                    out_frame = _repeat_add_frame(unpacked[t_sub : t_sub + 1, :, :, :], h_frame, tail_h)
                    ax.dsl.select_scatter(out_frame, o_rows, dim=0, r=out_2d)
            return out_2d

        ax.dsl.range(d_idx_var, d_start_s, d_stop_s, d_step_s, outer_d_body, out_2d)
    else:
        # Tiny d_rem < core_num fallback (at most 1 frame per core).
        for d_idx in range(d_start, d_start + d_count):
            for h0 in range(0, h, h_tile):
                h1 = min(h0 + h_tile, h)
                ht = h1 - h0
                tile = ax.dsl.load(x_2d[d_idx * h + h0 : d_idx * h + h1, :])
                unpacked = _d2s_tile(tile, ht)
                for t_sub in range(p1):
                    od_idx = d_idx * p1 + t_sub - drop
                    o0 = od_idx * h_out + h0 * p2
                    o1 = od_idx * h_out + h1 * p2
                    h_frame = ax.dsl.load(h_2d[o0:o1, :])
                    out_frame = _repeat_add_frame(unpacked[t_sub : t_sub + 1, :, :, :], h_frame, ht)
                    ax.dsl.store(out_frame, r=out_2d[o0:o1, :])
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_VAE_UNPATCH_RGB24_DUMP_PATH", "/tmp/minimax_h3_ltx_vae_unpatch_rgb24"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_vae_unpatchify_to_rgb24_kernel(x, output_u8, patch_size_hw, h_tile):
    """4-core ``ax.dsl.range`` fused Direct-NDHWC ``unpatchify`` + BF16 ``[-1, 1] -> [0, 255]`` UINT8 RGB24."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 5 and len(output_u8.shape) == 5
    assert x.dtype == ax.bf16 and output_u8.dtype == ax.uint8
    n, f, h, w, ic = x.shape
    p = patch_size_hw
    assert n == 1 and p >= 1 and ic % (p * p) == 0
    oc = ic // (p * p)
    assert output_u8.shape == (1, f, h * p, w * p, oc)

    # Flatten (F, H) -> F*H rows so (f, h) maps linearly to [f*H*p + h*p : f*H*p + (h+1)*p]
    # with O(1) graph size and balanced 4-core sharding even when F is not divisible by 4.
    total_rows = f * h
    row_start, local_rows = _row_shard(total_rows, core_id, core_num)
    if local_rows == 0:
        return output_u8

    x_2d = x.reshape(total_rows, w * ic)
    out_2d = output_u8.reshape(total_rows * p, w * p * oc)

    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    scale_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=127.5)

    def _apply_tile(tile_2d, ht: int):
        # Elementwise BF16 [-1, 1] -> FP32 -> [0, 255] -> UINT8 on contiguous [ht, w * ic]
        # before the unpatchify permutation avoids any non-16-aligned oc=3 OCM padding.
        t_f32 = ax.dsl.cast(tile_2d, dtype=ax.fp32)
        shifted = ax.dsl.add(t_f32, one_f32, output_dtype=ax.fp32)
        scaled = ax.dsl.mul(shifted, scale_f32, output_dtype=ax.fp32)
        clipped = ax.dsl.clip(scaled, min=0.0, max=255.0)
        u8 = ax.dsl.cast(clipped, dtype=ax.uint8, output_rounding=1)
        if p == 1:
            return u8
        # Channel layout is (C, r_w, q_h); transpose [ht, w, C, r_w, q_h] -> [ht, q_h, w, r_w, C].
        u8_t = ax.dsl.transpose(u8.reshape(ht, w, oc, p, p), perm=(0, 4, 1, 3, 2))
        # Use ax.dsl.reshape to repack non-16-aligned trailing oc=3 into dense [ht*p, w*p*oc].
        return ax.dsl.reshape(u8_t, shape=(ht * p, w * p * oc))

    emit_range, full_tiles, tail_rows = _uniform_range_split(total_rows, local_rows, h_tile, core_num)
    if emit_range:
        idx = _scalar_i32(0, "urgb_idx")
        start = _scalar_i32(0, "urgb_start")
        stop = _scalar_i32(full_tiles, "urgb_stop")
        step = _scalar_i32(1, "urgb_step")
        sx = _scalar_i32(h_tile, "urgb_sx")
        bx = _scalar_i32(row_start, "urgb_bx")
        p_s = _scalar_i32(p, "urgb_p")

        def body(tile_idx, out_2d):
            r_base = ax.dsl.add(ax.dsl.mul(tile_idx, sx, output_dtype=ax.int32), bx, output_dtype=ax.int32)
            x_rows = _indices_from_i32_base(r_base, h_tile, "urgb_x")
            o_base = ax.dsl.mul(r_base, p_s, output_dtype=ax.int32)
            o_rows = _indices_from_i32_base(o_base, h_tile * p, "urgb_o")
            tile = ax.dsl.index_select(x_2d, x_rows, dim=0)
            u8_out = _apply_tile(tile, h_tile)
            ax.dsl.select_scatter(u8_out, o_rows, dim=0, r=out_2d)
            return out_2d

        ax.dsl.range(idx, start, stop, step, body, out_2d)

    if tail_rows > 0:
        r0 = row_start + full_tiles * h_tile
        r1 = r0 + tail_rows
        tile = ax.dsl.load(x_2d[r0:r1, :])
        u8_out = _apply_tile(tile, tail_rows)
        ax.dsl.store(u8_out, r=out_2d[r0 * p : r1 * p, :])
    return output_u8


def _select_add_pn_silu_row_tile(total_rows: int, channels: int, core_num: int, requested: Optional[int]) -> int:
    if requested is not None:
        if requested <= 0:
            raise ValueError(f"row_tile must be positive, got {requested}")
        return int(requested)
    # Peak OCM holds x_tile + h_tile + s_tile + FP32 squared + normed/act (~12 B/elem).
    max_rows_by_ocm = max(1, (1536 * 1024) // max(channels * 12, 1))
    local_max = max(1, (total_rows + core_num - 1) // core_num)
    return max(1, min(NORM_ROW_TILE, max_rows_by_ocm, local_max))


def run_ltx_vae_add_pixelnorm_silu(
    x: torch.Tensor,
    h: torch.Tensor,
    *,
    eps: float = LTX_VAE_FUSED_DEFAULT_EPS,
    core_num: int = 4,
    row_tile: Optional[int] = None,
    out_res: Optional[torch.Tensor] = None,
    out_act: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused ``out_res = x + h`` and ``out_act = SiLU(PixelNorm(out_res, eps))``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if x.ndim not in (2, 5) or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 rank-2 or rank-5 NDHWC, got {tuple(x.shape)} {x.dtype}")
    if x.ndim == 5 and x.shape[0] != 1:
        raise ValueError(f"expected batch size 1 for 5D NDHWC, got {x.shape[0]}")
    if h.shape != x.shape or h.dtype != torch.bfloat16:
        raise ValueError(f"h must match x BF16 {tuple(x.shape)}, got {tuple(h.shape)} {h.dtype}")
    if x.numel() == 0:
        raise ValueError("x must be non-empty")

    x_c = x.contiguous()
    h_c = h.contiguous()
    channels = x_c.shape[-1]
    total_rows = x_c.numel() // channels
    res = torch.empty_like(x_c) if out_res is None else out_res
    act = torch.empty_like(x_c) if out_act is None else out_act
    _require_bf16("out_res", res, x_c.shape)
    _require_bf16("out_act", act, x_c.shape)
    if not res.is_contiguous() or not act.is_contiguous():
        raise ValueError("out_res and out_act must be contiguous")
    _check_same_device(x_c, h=h_c, out_res=res, out_act=act)

    tile = _select_add_pn_silu_row_tile(total_rows, channels, core_num, row_tile)
    ensure_brun_session()
    ltx_vae_add_pixelnorm_silu_kernel[core_num](
        x_c.reshape(total_rows, channels),
        h_c.reshape(total_rows, channels),
        res.reshape(total_rows, channels),
        act.reshape(total_rows, channels),
        float(eps),
        int(tile),
    )
    return res, act


def run_ltx_vae_d2s_repeat_add(
    h_d2s: torch.Tensor,
    x_in: torch.Tensor,
    *,
    stride: tuple[int, int, int],
    drop_first_frame: bool,
    num_repeat: int,
    core_num: int = 4,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch fused 3D ``DepthToSpace(x_in)`` + channel ``repeat`` + residual add with ``h_d2s``."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if num_repeat <= 0:
        raise ValueError(f"num_repeat must be positive, got {num_repeat}")
    p1, p2, p3 = stride
    if p1 <= 0 or p2 <= 0 or p3 <= 0:
        raise ValueError(f"stride factors must be positive, got {stride}")
    if x_in.ndim != 5 or x_in.shape[0] != 1 or x_in.dtype != torch.bfloat16:
        raise ValueError(f"x_in must be BF16 [1,D,H,W,C], got {tuple(x_in.shape)} {x_in.dtype}")

    x_c = x_in.contiguous()
    _, d, h, w, ic = x_c.shape
    factor = p1 * p2 * p3
    if ic % factor != 0:
        raise ValueError(f"x_in channels {ic} must be divisible by stride product {factor}")
    base_c = ic // factor
    out_c = base_c * num_repeat
    drop = 1 if drop_first_frame else 0
    out_shape = (1, d * p1 - drop, h * p2, w * p3, out_c)
    if out_shape[1] <= 0:
        raise ValueError(f"output temporal length must be positive, got {out_shape[1]}")

    h_c = h_d2s.contiguous()
    _require_bf16("h_d2s", h_c, out_shape)
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, out_shape)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    _check_same_device(x_c, h_d2s=h_c, output=out)

    # Peak OCM per input h row:
    # - D2S transpose phase: ~3x x_in tile bytes = w * ic * 6
    # - Per-frame repeat + add phase: unpacked (w * ic * 2) + 3x single-frame output (w * p2 * p3 * out_c * 6)
    bytes_per_h = max(w * ic * 6, w * ic * 2 + w * p2 * p3 * out_c * 6, 1)
    ht = min(h, max(1, (1536 * 1024) // bytes_per_h)) if h_tile is None else max(1, min(int(h_tile), h))
    ensure_brun_session()
    ltx_vae_d2s_repeat_add_kernel[core_num](
        h_c,
        x_c,
        out,
        (int(p1), int(p2), int(p3)),
        bool(drop_first_frame),
        int(num_repeat),
        int(ht),
    )
    return out


def run_ltx_vae_unpatchify_to_rgb24(
    x: torch.Tensor,
    *,
    patch_size_hw: int = 4,
    core_num: int = 4,
    h_tile: Optional[int] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch fused Direct-NDHWC ``unpatchify`` + BF16 ``[-1, 1] -> [0, 255]`` UINT8 RGB24."""
    if core_num <= 0 or patch_size_hw <= 0:
        raise ValueError("core_num and patch_size_hw must be positive")
    if x.ndim != 5 or x.shape[0] != 1 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [1,F,H,W,C], got {tuple(x.shape)} {x.dtype}")

    x_c = x.contiguous()
    _, f, h, w, ic = x_c.shape
    if ic % (patch_size_hw * patch_size_hw) != 0:
        raise ValueError(f"channels {ic} not divisible by patch_size_hw^2 {patch_size_hw**2}")
    oc = ic // (patch_size_hw * patch_size_hw)
    out_shape = (1, f, h * patch_size_hw, w * patch_size_hw, oc)
    out = torch.empty(out_shape, dtype=torch.uint8, device=x_c.device) if output is None else output
    if out.shape != out_shape or out.dtype != torch.uint8 or not out.is_contiguous():
        raise ValueError(f"output must be contiguous uint8 {out_shape}, got {tuple(out.shape)} {out.dtype}")
    _check_same_device(x_c, output=out)

    # Peak OCM per input h row: BF16 tile + transposed BF16 + FP32 intermediates (~16 B/elem).
    bytes_per_h = max(w * ic * 16, 1)
    ht = min(h, max(1, (1024 * 1024) // bytes_per_h)) if h_tile is None else max(1, min(int(h_tile), h))
    ensure_brun_session()
    ltx_vae_unpatchify_to_rgb24_kernel[core_num](x_c, out, int(patch_size_hw), int(ht))
    return out
