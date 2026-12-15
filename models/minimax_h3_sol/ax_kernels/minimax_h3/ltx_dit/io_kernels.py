"""LTX-2.5 22B AudioVideo Transformer I/O and final-layer AX8860 DSL kernels.

Covers the boundary modules outside ``BasicAVTransformerBlock``:

* ``ltx_patchify_proj_kernel``: ``Linear(in_channels -> inner_dim, bias=True)``
  for video (``128 -> 4096``) and audio (``128 -> 2048``);
* ``ltx_final_layer_kernel``: affine-free ``LayerNorm(eps=1e-6)`` +
  ``*(1 + scale) + shift`` + ``proj_out(inner_dim -> out_channels, bias=True)``
  + optional Euler ``to_denoised(latent, velocity, sigma)``.

Both kernels use ``ax.dsl.range`` plus a single static tail for O(1) compiled
graph size at production sequence lengths.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

import axnn.dsl as ax

from ..common import _require_bf16
from ..lora_common import Bf16LoRAWeight
from ..lora_common import hoist_ocm_lora_bf16
from ..lora_common import ocm_add_lora_bf16
from ..lora_common import validate_bf16_lora_weight
from ..norm3d_common import _check_same_device
from ..norm3d_common import ocm_layernorm_no_affine
from ..projection import project_runtime_weight as _project
from ..runtime import ensure_brun_session
from .common import LTX_NORM_EPS
from .common import _ltx_range_indices
from .common import _ltx_scalar_i32
from .common import ocm_affine_modulate

LTX_IO_ROW_TILE = 256


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_PATCHIFY_DUMP_PATH", "/tmp/minimax_h3_ltx_patchify"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_patchify_proj_kernel(x, weight, bias, output, row_tile, lora_a=None, lora_b=None, lora_scale=None):
    """4-core ``Linear(in_channels -> inner_dim, bias=True)`` (+ optional BF16 LoRA) for LTX video/audio input."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and weight.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, in_ch = x.shape
    out_dim, w_in = weight.shape
    assert w_in == in_ch and output.shape == (tokens, out_dim) and bias.shape == (out_dim,)
    assert out_dim % core_num == 0

    dim_per_core = out_dim // core_num
    d0 = core_id * dim_per_core
    d1 = d0 + dim_per_core
    w_shard = weight[d0:d1, :]
    b_ocm = ax.dsl.load(bias[d0:d1])
    lora_s = None if lora_scale is None else ax.dsl.load(lora_scale)
    lora_hoisted = hoist_ocm_lora_bf16(
        lora_a,
        lora_b,
        lora_s,
        oc_slice=slice(d0, d1),
        core_id=core_id,
        core_num=core_num,
        use_shocm=True,
        tag="pat_lora",
    )
    full_tiles, tail_rows = divmod(tokens, row_tile)

    if full_tiles > 0:
        idx = _ltx_scalar_i32(0, "pat_idx")
        start = _ltx_scalar_i32(0, "pat_start")
        stop = _ltx_scalar_i32(full_tiles, "pat_stop")
        step = _ltx_scalar_i32(1, "pat_step")

        def body(tile_idx, output):
            rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="pat")
            x_tile = ax.dsl.index_select(x, rows, dim=0)
            y = _project(x_tile, w_shard, (row_tile, dim_per_core))
            if lora_a is not None:
                ocm_add_lora_bf16(
                    x_tile,
                    lora_a,
                    lora_b,
                    lora_s,
                    slice(d0, d1),
                    y,
                    core_id=core_id,
                    core_num=core_num,
                    use_shocm=True,
                    in_range_loop=True,
                    hoisted=lora_hoisted,
                    tag="pat_lora_loop",
                )
            y = ax.dsl.add(y, b_ocm, output_dtype=ax.bf16)
            ax.dsl.select_scatter(y, rows, dim=0, r=output[:, d0:d1])
            return output

        ax.dsl.range(idx, start, stop, step, body, output)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x[r0:r1, :])
        y = _project(x_tile, w_shard, (tail_rows, dim_per_core))
        if lora_a is not None:
            ocm_add_lora_bf16(
                x_tile,
                lora_a,
                lora_b,
                lora_s,
                slice(d0, d1),
                y,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=False,
                hoisted=lora_hoisted,
                tag="pat_lora_tail",
            )
        y = ax.dsl.add(y, b_ocm, output_dtype=ax.bf16)
        ax.dsl.store(y, r=output[r0:r1, d0:d1])
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_FINAL_DUMP_PATH", "/tmp/minimax_h3_ltx_final"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_final_layer_kernel(
    x,
    scale,
    shift,
    proj_weight,
    proj_bias,
    noisy_latent,
    sigma,
    output,
    row_tile,
    per_token_mod,
    apply_euler_x0,
    eps,
    lora_a=None,
    lora_b=None,
    lora_scale=None,
):
    """4-core LTX final LayerNorm + scale/shift + proj_out (+ optional Euler X0).

    ``output`` is velocity ``v`` when ``apply_euler_x0=False``, or denoised
    ``x0 = noisy_latent - v * sigma`` when ``apply_euler_x0=True``.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and proj_weight.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, hidden = x.shape
    out_ch, w_in = proj_weight.shape
    assert w_in == hidden and proj_bias.shape == (out_ch,) and output.shape == (tokens, out_ch)
    assert out_ch % core_num == 0

    mod_rows = tokens if per_token_mod else 1
    assert scale.shape == (mod_rows, hidden) and shift.shape == (mod_rows, hidden)

    ch_per_core = out_ch // core_num
    c0 = core_id * ch_per_core
    c1 = c0 + ch_per_core
    w_shard = proj_weight[c0:c1, :]
    b_ocm = ax.dsl.load(proj_bias[c0:c1])
    lora_s = None if lora_scale is None else ax.dsl.load(lora_scale)
    lora_hoisted = hoist_ocm_lora_bf16(
        lora_a,
        lora_b,
        lora_s,
        oc_slice=slice(c0, c1),
        core_id=core_id,
        core_num=core_num,
        use_shocm=True,
        tag="fin_lora",
    )

    scale_const = None if per_token_mod else ax.dsl.load(scale)
    shift_const = None if per_token_mod else ax.dsl.load(shift)
    sigma_ocm = ax.dsl.load(sigma) if apply_euler_x0 else None
    full_tiles, tail_rows = divmod(tokens, row_tile)

    def _run_tile(x_tile, s_tile, sh_tile, lat_tile, rows_count: int, *, in_range_loop: bool):
        normed = ocm_layernorm_no_affine(x_tile, eps=eps)
        mod = ocm_affine_modulate(normed, s_tile, sh_tile)
        vel = _project(mod, w_shard, (rows_count, ch_per_core))
        if lora_a is not None:
            ocm_add_lora_bf16(
                mod,
                lora_a,
                lora_b,
                lora_s,
                slice(c0, c1),
                vel,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_range_loop,
                hoisted=lora_hoisted,
                tag="fin_lora_loop" if in_range_loop else "fin_lora_tail",
            )
        vel = ax.dsl.add(vel, b_ocm, output_dtype=ax.bf16)
        if apply_euler_x0:
            lat_f = ax.dsl.cast(lat_tile, dtype=ax.fp32)
            step = ax.dsl.mul(vel, sigma_ocm, output_dtype=ax.fp32)
            return ax.dsl.sub(lat_f, step, output_dtype=ax.bf16)
        return vel

    if full_tiles > 0:
        idx = _ltx_scalar_i32(0, "fin_idx")
        start = _ltx_scalar_i32(0, "fin_start")
        stop = _ltx_scalar_i32(full_tiles, "fin_stop")
        step = _ltx_scalar_i32(1, "fin_step")

        def body(tile_idx, output):
            rows = _ltx_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="fin")
            x_tile = ax.dsl.index_select(x, rows, dim=0)
            s_tile = ax.dsl.index_select(scale, rows, dim=0) if per_token_mod else scale_const
            sh_tile = ax.dsl.index_select(shift, rows, dim=0) if per_token_mod else shift_const
            lat_tile = ax.dsl.index_select(noisy_latent[:, c0:c1], rows, dim=0) if apply_euler_x0 else None
            out_tile = _run_tile(x_tile, s_tile, sh_tile, lat_tile, row_tile, in_range_loop=True)
            ax.dsl.select_scatter(out_tile, rows, dim=0, r=output[:, c0:c1])
            return output

        ax.dsl.range(idx, start, stop, step, body, output)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        x_tile = ax.dsl.load(x[r0:r1, :])
        s_tile = ax.dsl.load(scale[r0:r1, :]) if per_token_mod else scale_const
        sh_tile = ax.dsl.load(shift[r0:r1, :]) if per_token_mod else shift_const
        lat_tile = ax.dsl.load(noisy_latent[r0:r1, c0:c1]) if apply_euler_x0 else None
        out_tile = _run_tile(x_tile, s_tile, sh_tile, lat_tile, tail_rows, in_range_loop=False)
        ax.dsl.store(out_tile, r=output[r0:r1, c0:c1])
    return output


def run_ltx_patchify_proj(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    lora: Optional[Bf16LoRAWeight] = None,
    core_num: int = 4,
    row_tile: int = LTX_IO_ROW_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch LTX patchify input projection ``[T, in_ch] -> [T, inner_dim]`` (+ optional BF16 LoRA)."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    tokens, in_ch = x_c.shape
    out_dim = w_c.shape[0]
    _require_bf16("x", x_c, (tokens, in_ch))
    _require_bf16("weight", w_c, (out_dim, in_ch))
    _require_bf16("bias", b_c, (out_dim,))
    la, lb, ls = validate_bf16_lora_weight("lora", lora, (out_dim, in_ch), device=x_c.device)
    out = torch.empty((tokens, out_dim), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (tokens, out_dim))
    _check_same_device(x_c, weight=w_c, bias=b_c, lora_a=la, lora_b=lb, lora_scale=ls, output=out)
    ensure_brun_session()
    ltx_patchify_proj_kernel[core_num](x_c, w_c, b_c, out, int(min(row_tile, tokens)), la, lb, ls)
    return out


def run_ltx_final_layer(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor,
    *,
    proj_lora: Optional[Bf16LoRAWeight] = None,
    noisy_latent: Optional[torch.Tensor] = None,
    sigma: Optional[float] = None,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_IO_ROW_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch LTX final LayerNorm + modulation + proj_out (+ optional BF16 LoRA and Euler X0)."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    x_c = x.contiguous()
    w_c = proj_weight.contiguous()
    b_c = proj_bias.contiguous()
    tokens, hidden = x_c.shape
    out_ch = w_c.shape[0]
    _require_bf16("x", x_c, (tokens, hidden))
    _require_bf16("proj_weight", w_c, (out_ch, hidden))
    _require_bf16("proj_bias", b_c, (out_ch,))
    la, lb, ls = validate_bf16_lora_weight("proj_lora", proj_lora, (out_ch, hidden), device=x_c.device)

    s_c = scale.reshape(-1, hidden).contiguous()
    sh_c = shift.reshape(-1, hidden).contiguous()
    per_token_mod = s_c.shape[0] == tokens and tokens > 1
    mod_rows = tokens if per_token_mod else 1
    _require_bf16("scale", s_c, (mod_rows, hidden))
    _require_bf16("shift", sh_c, (mod_rows, hidden))

    apply_euler_x0 = noisy_latent is not None and sigma is not None
    if apply_euler_x0:
        lat_c = noisy_latent.contiguous()
        _require_bf16("noisy_latent", lat_c, (tokens, out_ch))
        sigma_t = torch.tensor([float(sigma)], dtype=torch.float32, device=x_c.device)
    else:
        lat_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)
        sigma_t = torch.zeros((1,), dtype=torch.float32, device=x_c.device)

    out = torch.empty((tokens, out_ch), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (tokens, out_ch))
    _check_same_device(
        x_c, proj_weight=w_c, proj_bias=b_c, lora_a=la, lora_b=lb, lora_scale=ls, scale=s_c, shift=sh_c, output=out
    )
    # ocm_layernorm_no_affine keeps x_fp32 and centered (2 * row_tile * hidden * 4 B)
    # simultaneously live in OCM; cap row_tile so that pair stays <= 2.5 MiB.
    max_rows_by_ocm = max(1, 2_500_000 // max(hidden * 8, 1))
    if max_rows_by_ocm >= 16:
        max_rows_by_ocm = (max_rows_by_ocm // 16) * 16
    effective_row_tile = max(1, min(int(row_tile), max_rows_by_ocm, tokens))
    ensure_brun_session()
    ltx_final_layer_kernel[core_num](
        x_c,
        s_c,
        sh_c,
        w_c,
        b_c,
        lat_c,
        sigma_t,
        out,
        int(effective_row_tile),
        bool(per_token_mod),
        bool(apply_euler_x0),
        float(eps),
        la,
        lb,
        ls,
    )
    return out
