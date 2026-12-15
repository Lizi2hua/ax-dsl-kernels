"""LTX-2.5 22B Stage 2 Step-Start (patchify_proj) and Step-End (norm_out + mod + proj_out) DSL kernels.

Replaces the 91-chunk BF16 GEMM on ``patchify_proj (128->4096)`` (~350 ms/step) and the
CPU fallback ``norm_out`` + ``_ltx2_modulate`` + 91-chunk ``proj_out (4096->128)`` (~1,353 ms/step)
with single-launch 4-core token-sharded NPU kernels (~6-10 ms/step each, zero cross-core sync).
"""

from __future__ import annotations

import os
from typing import Optional

import torch

import axnn.dsl as ax

from ..common import _require_bf16
from ..norm3d_common import _check_same_device
from ..norm3d_common import _row_shard
from ..runtime import ensure_brun_session
from .common import LTX_NORM_EPS
from .common import _ltx_range_indices
from .common import _ltx_scalar_i32

LTX_IO_PROJ_ROW_TILE = 256
LTX_IO_NORM_CHANNEL_TILE = 512


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_PATCHIFY_V2_DUMP_PATH", "/tmp/minimax_h3_ltx_patchify_proj_v2"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_patchify_proj_v2_kernel(x, weight, bias, output, row_tile):
    """4-core token-sharded BF16 linear ``[T, C_in] @ [C_out, C_in]^T + bias`` (zero cross-core sync)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(weight.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and bias.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, c_in = x.shape
    c_out, w_in = weight.shape
    assert w_in == c_in and bias.shape == (c_out,) and output.shape == (tokens, c_out)

    # Hoist [c_out, c_in] BF16 weight (4096x128x2 = 1.0 MiB) and bias into private OCM once.
    w_ocm = ax.dsl.load(weight)
    b_ocm = ax.dsl.load(bias)

    r_start, r_count = _row_shard(tokens, core_id, core_num)
    min_rows = tokens // core_num
    min_full_tiles = min_rows // row_tile
    tail_start = r_start + min_full_tiles * row_tile
    tail_rows = r_count - min_full_tiles * row_tile

    def _run_tile(x_tile):
        # matmul: x_tile [rows, C_in] BF16 @ w_ocm^T [C_out, C_in] BF16 -> y [rows, C_out] BF16.
        y = ax.dsl.matmul(x_tile, w_ocm, transposed=True, output_dtype=ax.bf16)
        return ax.dsl.add(y, b_ocm, output_dtype=ax.bf16)

    if min_full_tiles > 0:

        def body(tile_idx, out_buf):
            rows = _ltx_range_indices(tile_idx, start_offset=r_start, tile_size=row_tile, prefix="pproj")
            x_tile = ax.dsl.index_select(x, rows, dim=0)
            y_tile = _run_tile(x_tile)
            ax.dsl.select_scatter(y_tile, rows, dim=0, r=out_buf)
            return out_buf

        ax.dsl.range(
            _ltx_scalar_i32(0, "pp_idx"),
            _ltx_scalar_i32(0, "pp_start"),
            _ltx_scalar_i32(min_full_tiles, "pp_stop"),
            _ltx_scalar_i32(1, "pp_step"),
            body,
            output,
        )

    for off in range(0, tail_rows, row_tile):
        sub_r0 = tail_start + off
        sub_r1 = min(sub_r0 + row_tile, tail_start + tail_rows)
        x_tile = ax.dsl.load(x[sub_r0:sub_r1, :])
        ax.dsl.store(_run_tile(x_tile), r=output[sub_r0:sub_r1, :])
    return output


def run_ltx_patchify_proj(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    core_num: int = 4,
    row_tile: int = LTX_IO_PROJ_ROW_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core BF16 ``patchify_proj`` on ``[T, C_in]``."""
    if core_num <= 0 or row_tile <= 0:
        raise ValueError("core_num and row_tile must be positive")
    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    if x_c.ndim != 2 or x_c.dtype != torch.bfloat16 or x_c.numel() == 0:
        raise ValueError(f"x must be non-empty BF16 [T, C_in], got {tuple(x_c.shape)} {x_c.dtype}")
    tokens, c_in = x_c.shape
    c_out = w_c.shape[0]
    _require_bf16("weight", w_c, (c_out, c_in))
    _require_bf16("bias", b_c, (c_out,))
    out = torch.empty((tokens, c_out), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (tokens, c_out))
    _check_same_device(x_c, weight=w_c, bias=b_c, output=out)
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    ensure_brun_session()
    ltx_patchify_proj_v2_kernel[core_num](x_c, w_c, b_c, out, int(row_tile))
    return out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_FINAL_PROJ_DUMP_PATH", "/tmp/minimax_h3_ltx_final_norm_mod_proj"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_final_norm_mod_proj_kernel(
    x,
    scale,
    shift,
    clean_scale,
    clean_shift,
    weight,
    bias,
    output,
    clean_prefix_len,
    row_tile,
    eps,
):
    """4-core fused ``LayerNorm(no_affine) -> clean/noisy affine modulate -> proj_out``."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(weight.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and bias.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, dim = x.shape
    c_out, w_in = weight.shape
    assert w_in == dim and bias.shape == (c_out,) and output.shape == (tokens, c_out)
    assert scale.shape == (1, dim) and shift.shape == (1, dim)
    assert clean_scale.shape == (1, dim) and clean_shift.shape == (1, dim)
    assert 0 <= clean_prefix_len <= tokens

    # Hoist [128, 4096] BF16 weight (1.0 MiB), bias, and modulation vectors into private OCM once.
    w_ocm = ax.dsl.load(weight)
    b_ocm = ax.dsl.load(bias)
    sc_ocm = ax.dsl.load(scale)
    sh_ocm = ax.dsl.load(shift)
    has_clean = clean_prefix_len > 0
    csc_ocm = ax.dsl.load(clean_scale) if has_clean else None
    csh_ocm = ax.dsl.load(clean_shift) if has_clean else None

    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)

    def _run_tile(x_tile, s_use, sh_use):
        # Pass 1: channel-chunked FP32 mean over dim.
        sum_x = None
        for c0 in range(0, dim, LTX_IO_NORM_CHANNEL_TILE):
            c1 = min(c0 + LTX_IO_NORM_CHANNEL_TILE, dim)
            xf = ax.dsl.cast(x_tile[:, c0:c1], dtype=ax.fp32)
            part = ax.dsl.sum(xf, dim=-1, keepdim=True, output_dtype=ax.fp32)
            sum_x = part if sum_x is None else ax.dsl.add(sum_x, part, output_dtype=ax.fp32)
        mean = ax.dsl.mul(sum_x, inv_d, output_dtype=ax.fp32)

        # Pass 2: channel-chunked FP32 variance over dim.
        sq_sum = None
        for c0 in range(0, dim, LTX_IO_NORM_CHANNEL_TILE):
            c1 = min(c0 + LTX_IO_NORM_CHANNEL_TILE, dim)
            dx = ax.dsl.sub(ax.dsl.cast(x_tile[:, c0:c1], dtype=ax.fp32), mean, output_dtype=ax.fp32)
            part = ax.dsl.sum(ax.dsl.mul(dx, dx, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
            sq_sum = part if sq_sum is None else ax.dsl.add(sq_sum, part, output_dtype=ax.fp32)
        denom = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.mul(sq_sum, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )

        # Pass 3: in-place normalize (match BF16 norm_out output) + FP32 affine modulate -> BF16.
        for c0 in range(0, dim, LTX_IO_NORM_CHANNEL_TILE):
            c1 = min(c0 + LTX_IO_NORM_CHANNEL_TILE, dim)
            dx = ax.dsl.sub(ax.dsl.cast(x_tile[:, c0:c1], dtype=ax.fp32), mean, output_dtype=ax.fp32)
            xn = ax.dsl.div(dx, denom, output_dtype=ax.bf16)
            factor = ax.dsl.add(one_f32, ax.dsl.cast(s_use[:, c0:c1], dtype=ax.fp32), output_dtype=ax.fp32)
            scaled = ax.dsl.mul(ax.dsl.cast(xn, dtype=ax.fp32), factor, output_dtype=ax.fp32)
            ax.dsl.add(scaled, ax.dsl.cast(sh_use[:, c0:c1], dtype=ax.fp32), output_dtype=ax.bf16, r=x_tile[:, c0:c1])

        # Project [rows, dim] @ [c_out, dim]^T + bias -> [rows, c_out] BF16.
        y = ax.dsl.matmul(x_tile, w_ocm, transposed=True, output_dtype=ax.bf16)
        return ax.dsl.add(y, b_ocm, output_dtype=ax.bf16)

    # 1. Clean prefix rows [0 : clean_prefix_len] sharded statically across 4 cores.
    if has_clean:
        c_start, c_count = _row_shard(clean_prefix_len, core_id, core_num)
        for off in range(0, c_count, row_tile):
            r0 = c_start + off
            r1 = min(r0 + row_tile, c_start + c_count)
            x_tile = ax.dsl.load(x[r0:r1, :])
            ax.dsl.store(_run_tile(x_tile, csc_ocm, csh_ocm), r=output[r0:r1, :])

    # 2. Noisy rows [clean_prefix_len : tokens] sharded across 4 cores with uniform ax.dsl.range.
    noisy_tokens = tokens - clean_prefix_len
    if noisy_tokens > 0:
        n_off, n_count = _row_shard(noisy_tokens, core_id, core_num)
        n_start = clean_prefix_len + n_off
        min_noisy = noisy_tokens // core_num
        min_full_tiles = min_noisy // row_tile
        tail_start = n_start + min_full_tiles * row_tile
        tail_rows = n_count - min_full_tiles * row_tile

        if min_full_tiles > 0:

            def noisy_body(tile_idx, out_buf):
                rows = _ltx_range_indices(tile_idx, start_offset=n_start, tile_size=row_tile, prefix="fproj")
                x_tile = ax.dsl.index_select(x, rows, dim=0)
                y_tile = _run_tile(x_tile, sc_ocm, sh_ocm)
                ax.dsl.select_scatter(y_tile, rows, dim=0, r=out_buf)
                return out_buf

            ax.dsl.range(
                _ltx_scalar_i32(0, "fp_idx"),
                _ltx_scalar_i32(0, "fp_start"),
                _ltx_scalar_i32(min_full_tiles, "fp_stop"),
                _ltx_scalar_i32(1, "fp_step"),
                noisy_body,
                output,
            )

        for off in range(0, tail_rows, row_tile):
            r0 = tail_start + off
            r1 = min(r0 + row_tile, tail_start + tail_rows)
            x_tile = ax.dsl.load(x[r0:r1, :])
            ax.dsl.store(_run_tile(x_tile, sc_ocm, sh_ocm), r=output[r0:r1, :])
    return output


def run_ltx_final_norm_mod_proj(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    clean_scale: Optional[torch.Tensor] = None,
    clean_shift: Optional[torch.Tensor] = None,
    clean_prefix_len: int = 0,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_IO_PROJ_ROW_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch 4-core fused ``LayerNorm(no_affine) + clean/noisy modulate + proj_out``."""
    if core_num <= 0 or row_tile <= 0 or eps <= 0:
        raise ValueError("core_num, row_tile, and eps must be positive")
    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    if x_c.ndim != 2 or x_c.dtype != torch.bfloat16 or x_c.numel() == 0:
        raise ValueError(f"x must be non-empty BF16 [T, D], got {tuple(x_c.shape)} {x_c.dtype}")
    tokens, dim = x_c.shape
    c_out = w_c.shape[0]
    _require_bf16("weight", w_c, (c_out, dim))
    _require_bf16("bias", b_c, (c_out,))
    s_c = scale.reshape(1, dim).contiguous()
    sh_c = shift.reshape(1, dim).contiguous()
    _require_bf16("scale", s_c, (1, dim))
    _require_bf16("shift", sh_c, (1, dim))
    plen = int(clean_prefix_len)
    if plen < 0 or plen > tokens:
        raise ValueError(f"clean_prefix_len ({plen}) must be in [0, {tokens}]")
    if plen > 0:
        if clean_scale is None or clean_shift is None:
            raise ValueError("clean_scale and clean_shift are required when clean_prefix_len > 0")
        cs_c = clean_scale.reshape(1, dim).contiguous()
        csh_c = clean_shift.reshape(1, dim).contiguous()
        _require_bf16("clean_scale", cs_c, (1, dim))
        _require_bf16("clean_shift", csh_c, (1, dim))
    else:
        cs_c = s_c
        csh_c = sh_c
    out = torch.empty((tokens, c_out), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (tokens, c_out))
    _check_same_device(
        x_c, scale=s_c, shift=sh_c, clean_scale=cs_c, clean_shift=csh_c, weight=w_c, bias=b_c, output=out
    )
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    ensure_brun_session()
    ltx_final_norm_mod_proj_kernel[core_num](
        x_c, s_c, sh_c, cs_c, csh_c, w_c, b_c, out, int(plen), int(row_tile), float(eps)
    )
    return out
