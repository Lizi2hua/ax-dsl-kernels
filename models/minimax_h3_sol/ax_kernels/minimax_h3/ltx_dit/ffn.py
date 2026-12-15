"""LTX-2.5 22B AudioVideo Transformer FeedForward (GELU-tanh) AX8860 DSL kernel.

Implements ``x + ff(AdaZero(x, scale_mlp, shift_mlp)) * gate_mlp`` for both
the video branch (``4096 -> 16384 -> 4096``) and audio branch
(``2048 -> 8192 -> 2048``).  Streams tokens in fixed 512-token chunks
(``LTX_FFN_CHUNK_TOKENS``) so every full chunk shares one length-independent
compiled binary, and keeps intermediate FC1 activations completely on chip via
distributed SHOCM AdaZero, private-OCM ``act_local``, and cyclic SHOCM FC2
reduction—eliminating the ``[T, inner_dim]`` DDR ``ffn_workspace`` allocation
and round-trip DDR traffic.  Reuses ``projection.py`` for runtime BF16 / Block
FP8 / MXFP8 / NVFP4 weights and ``ax_kernels.utils.activation.gelu_tanh`` for
exact ``F.gelu(..., approximate="tanh")`` semantics, with optional ``ff_bias``.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

import axnn.dsl as ax
from ax_kernels.utils.activation import gelu_tanh

from ..common import _publish_for_readers
from ..common import _require_bf16
from ..lora_common import Bf16LoRAWeight
from ..lora_common import hoist_ocm_lora_bf16
from ..lora_common import ocm_add_lora_from_h_bf16
from ..lora_common import ocm_project_lora_h_bf16
from ..lora_common import shocm_ic_sharded_add_lora_bf16
from ..lora_common import validate_bf16_lora_weight
from ..norm3d_common import _check_same_device
from ..runtime import ensure_brun_session
from .common import LTX_NORM_EPS
from .common import _ltx_range_indices
from .common import _ltx_scalar_i32
from .common import maybe_hoist_ltx_fp8_scale
from .common import project_ltx_runtime_weight as _project_ltx
from .common import slice_ltx_projection_weight_and_scales
from .common import validate_ltx_projection_weight

LTX_FFN_CHUNK_TOKENS = 512
LTX_FFN_ROW_TILE = 256
LTX_FFN_FC1_OC_TILE = 256
LTX_FFN_ADAZERO_CHANNEL_TILE = 512
LTX_FFN_FP8_OC_TILE = 128
LTX_FFN_FP8_IC_TILE = 512


def _shocm_ada_zero_shard(
    x_local,
    scale_local,
    shift_local,
    normed_shared,
    d0: int,
    core_id: int,
    core_num: int,
    eps: float,
    tag: str,
    *,
    in_range_loop: bool = False,
):
    """Apply distributed 4-core RMSNorm + AdaZero directly into ``normed_shared``."""
    rows, dim_per_core = x_local.shape
    dim = dim_per_core * core_num
    mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM
    sq_shared = ax.dsl.create_tensor((core_num, rows, 1), ax.fp32, mem, name=f"{tag}_sq")

    sq_local = None
    for c0 in range(0, dim_per_core, LTX_FFN_ADAZERO_CHANNEL_TILE):
        c1 = min(c0 + LTX_FFN_ADAZERO_CHANNEL_TILE, dim_per_core)
        xc = x_local[:, c0:c1]
        # mul: xc [rows,C] BF16, xc [rows,C] BF16 -> sq [rows,C] FP32.
        sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
        # sum: sq [rows,C] FP32 -> part [rows,1] FP32; reduce C.
        part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        if sq_local is None:
            sq_local = part
        else:
            # add: sq_local [rows,1] FP32, part [rows,1] FP32 -> sq_local [rows,1] FP32.
            sq_local = ax.dsl.add(sq_local, part, output_dtype=ax.fp32)

    ax.dsl.move(sq_local, r=sq_shared[core_id : core_id + 1].reshape(rows, 1))
    _publish_for_readers(sq_shared, core_num)

    if core_num == 4:
        s01 = ax.dsl.add(sq_shared[0:1].reshape(rows, 1), sq_shared[1:2].reshape(rows, 1), output_dtype=ax.fp32)
        s23 = ax.dsl.add(sq_shared[2:3].reshape(rows, 1), sq_shared[3:4].reshape(rows, 1), output_dtype=ax.fp32)
        sq_sum = ax.dsl.add(s01, s23, output_dtype=ax.fp32)
    else:
        sq_sum = sq_shared[0:1].reshape(rows, 1)
        for owner in range(1, core_num):
            # add: sq_sum [rows,1] FP32, sq_shared[owner] [rows,1] FP32 -> sq_sum [rows,1] FP32.
            sq_sum = ax.dsl.add(sq_sum, sq_shared[owner : owner + 1].reshape(rows, 1), output_dtype=ax.fp32)
    if in_range_loop and core_num > 1:
        _publish_for_readers(sq_shared, core_num)

    inv_d = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(dim))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(eps))
    one_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0)
    # mul/add/sqrt: sq_sum [rows,1] FP32 -> denom [rows,1] FP32.
    denom = ax.dsl.sqrt(
        ax.dsl.add(ax.dsl.mul(sq_sum, inv_d, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )

    for c0 in range(0, dim_per_core, LTX_FFN_ADAZERO_CHANNEL_TILE):
        c1 = min(c0 + LTX_FFN_ADAZERO_CHANNEL_TILE, dim_per_core)
        # div: x_local[:,c0:c1] [rows,C] BF16, denom [rows,1] FP32 -> normed [rows,C] BF16.
        normed = ax.dsl.div(x_local[:, c0:c1], denom, output_dtype=ax.bf16)
        # cast/add/mul/add: FP32 AdaZero affine modulation -> BF16 slice in normed_shared.
        x_f = ax.dsl.cast(normed, dtype=ax.fp32)
        s_f = ax.dsl.cast(scale_local[:, c0:c1], dtype=ax.fp32)
        sh_f = ax.dsl.cast(shift_local[:, c0:c1], dtype=ax.fp32)
        factor = ax.dsl.add(one_f32, s_f, output_dtype=ax.fp32)
        scaled = ax.dsl.mul(x_f, factor, output_dtype=ax.fp32)
        ax.dsl.add(scaled, sh_f, output_dtype=ax.bf16, r=normed_shared[:, d0 + c0 : d0 + c1])

    _publish_for_readers(normed_shared, core_num)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_FFN_DUMP_PATH", "/tmp/minimax_h3_ltx_ffn"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_ffn_kernel(
    x,
    scale_mlp,
    shift_mlp,
    gate_mlp,
    fc1_weight,
    fc1_bias,
    fc2_weight,
    fc2_bias,
    output,
    row_tile,
    has_bias,
    per_token_mod,
    eps,
    fc1_scale=None,
    fc1_scale2=None,
    fc2_scale=None,
    fc2_scale2=None,
    fc1_lora_a=None,
    fc1_lora_b=None,
    fc1_lora_scale=None,
    fc2_lora_a=None,
    fc2_lora_b=None,
    fc2_lora_scale=None,
    clean_prefix_len=0,
    clean_scale=None,
    clean_shift=None,
    clean_gate=None,
):
    """4-core on-chip fused AdaZero + FC1 + GELU-tanh + cyclic SHOCM FC2 + gated residual."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and x.shape == output.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, dim = x.shape
    inner_dim = fc1_weight.shape[0]
    assert fc2_weight.shape[0] == dim
    assert inner_dim % core_num == 0 and dim % core_num == 0

    mod_rows = tokens if per_token_mod else 1
    assert scale_mlp.shape == (mod_rows, dim)
    assert shift_mlp.shape == (mod_rows, dim)
    assert gate_mlp.shape == (mod_rows, dim)

    inner_per_core = inner_dim // core_num
    dim_per_core = dim // core_num
    i0 = core_id * inner_per_core
    i1 = i0 + inner_per_core
    d0 = core_id * dim_per_core
    d1 = d0 + dim_per_core
    ic_slice = slice(i0, i1)
    shared_mem = ax.MemoryType.SHARED_OCM if core_num > 1 else ax.MemoryType.OCM

    staged_fc1_scale2 = None if fc1_scale2 is None else ax.dsl.load(fc1_scale2)
    staged_fc2_scale2 = None if fc2_scale2 is None else ax.dsl.load(fc2_scale2)
    fc1_lora_s = None if fc1_lora_scale is None else ax.dsl.load(fc1_lora_scale)
    fc2_lora_s = None if fc2_lora_scale is None else ax.dsl.load(fc2_lora_scale)
    # Full-precision BF16 FFN weights saturate private OCM across a 2-tile chunk; pinning
    # hoisted LoRA weights or wide 512 KiB LoRA tiles starves base-weight double-buffering
    # (+18-20 ms on 15s BF16 +LoRA). Quantized weights (FP8/MXFP8/NVFP4) leave ample OCM
    # headroom and gain 7-22 ms from hoisting + IC-sharded wide LoRA MatMuls.
    low_ocm_lora = fc1_scale is None and fc2_scale is None
    fc1_lora_hoisted = (
        None
        if low_ocm_lora
        else hoist_ocm_lora_bf16(
            fc1_lora_a,
            None,
            fc1_lora_s,
            core_id=core_id,
            core_num=core_num,
            use_shocm=True,
            hoist_a=True,
            hoist_b=False,
            tag="fc1_lora",
        )
    )
    fc2_lora_hoisted = (
        None
        if low_ocm_lora
        else hoist_ocm_lora_bf16(
            fc2_lora_a,
            fc2_lora_b,
            None,
            oc_slice=slice(d0, d1),
            core_id=core_id,
            core_num=core_num,
            use_shocm=False,
            hoist_a=False,
            hoist_b=True,
            prescale_a=False,
            tag="fc2_lora",
        )
    )
    fc1_b = ax.dsl.load(fc1_bias[i0:i1]) if has_bias else None
    fc2_b = ax.dsl.load(fc2_bias[d0:d1]) if has_bias else None

    scale_const = None if per_token_mod else ax.dsl.load(scale_mlp[:, d0:d1])
    shift_const = None if per_token_mod else ax.dsl.load(shift_mlp[:, d0:d1])
    gate_const = None if per_token_mod else ax.dsl.load(gate_mlp[:, d0:d1])

    has_clean_prefix = bool(
        clean_prefix_len > 0
        and not per_token_mod
        and clean_scale is not None
        and clean_shift is not None
        and clean_gate is not None
    )
    if has_clean_prefix:
        cscale_const = ax.dsl.load(clean_scale[:, d0:d1])
        cshift_const = ax.dsl.load(clean_shift[:, d0:d1])
        cgate_const = ax.dsl.load(clean_gate[:, d0:d1])
    else:
        cscale_const = None
        cshift_const = None
        cgate_const = None

    # Hoist tiny Block-FP8 scale shards (<= 2 KiB each) into OCM once per launch.
    fc1_w_shard_ocm, fc1_s_shard_ddr, _ = slice_ltx_projection_weight_and_scales(
        fc1_weight, fc1_scale, staged_fc1_scale2, slice(i0, i1)
    )
    fc1_s_hoisted, fc1_s_in_ocm = maybe_hoist_ltx_fp8_scale(
        fc1_w_shard_ocm,
        fc1_s_shard_ddr,
        staged_fc1_scale2,
        fp8_oc_tile=LTX_FFN_FP8_OC_TILE,
        fp8_ic_tile=LTX_FFN_FP8_IC_TILE,
    )
    fc2_w_shard_ocm, fc2_s_shard_ddr, _ = slice_ltx_projection_weight_and_scales(
        fc2_weight, fc2_scale, staged_fc2_scale2, slice(0, dim), ic_slice
    )
    fc2_s_hoisted, fc2_s_in_ocm = maybe_hoist_ltx_fp8_scale(
        fc2_w_shard_ocm,
        fc2_s_shard_ddr,
        staged_fc2_scale2,
        fp8_oc_tile=LTX_FFN_FP8_OC_TILE,
        fp8_ic_tile=LTX_FFN_FP8_IC_TILE,
    )
    fc1_s_out_blk = (inner_per_core // fc1_s_hoisted.shape[0]) if fc1_s_in_ocm else 1
    fc2_s_out_blk = (dim // fc2_s_hoisted.shape[0]) if fc2_s_in_ocm else 1

    fc1_oc_tile = min(LTX_FFN_FC1_OC_TILE, inner_per_core)

    def _run_onchip_tile(x_local, s_local, sh_local, g_local, rows_count: int, tag: str, *, in_range_loop: bool):
        # 1. Distributed SHOCM AdaZero: each core reads only its [rows, D/4] shard of x once
        # and keeps x_local resident in OCM for the final residual add (5x less x DDR traffic).
        normed_shared = ax.dsl.create_tensor((rows_count, dim), ax.bf16, shared_mem, name=f"{tag}_normed")
        _shocm_ada_zero_shard(
            x_local,
            s_local,
            sh_local,
            normed_shared,
            d0,
            core_id,
            core_num,
            eps,
            tag,
            in_range_loop=in_range_loop,
        )

        # 2. FC1 + optional BF16 LoRA + bias + GELU-tanh into private OCM act_local [rows, I/4] (zero DDR workspace!).
        # Precompute h_fc1 = scale * (normed_shared @ A_fc1^T) ONCE per tile so every oc0 wave reuses it.
        h_fc1 = None
        if fc1_lora_a is not None:
            h_fc1 = ocm_project_lora_h_bf16(
                normed_shared,
                fc1_lora_a,
                fc1_lora_s,
                core_id=core_id,
                core_num=core_num,
                use_shocm=True,
                in_range_loop=in_range_loop,
                hoisted=fc1_lora_hoisted,
                low_ocm=low_ocm_lora,
                tag=f"{tag}_fc1lora_h",
            )
        # Bounded OC waves (<= 256) allow CONV MatMul and TENG GELU to overlap cleanly in OCM.
        act_local = ax.dsl.create_tensor((rows_count, inner_per_core), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_act")
        for oc0 in range(0, inner_per_core, fc1_oc_tile):
            oc1 = min(oc0 + fc1_oc_tile, inner_per_core)
            oc_len = oc1 - oc0
            ws_slice = slice(i0 + oc0, i0 + oc1)
            fc1_w_wave, fc1_s_wave, fc1_s2_wave = slice_ltx_projection_weight_and_scales(
                fc1_weight, fc1_scale, staged_fc1_scale2, ws_slice
            )
            if fc1_s_in_ocm:
                fc1_s_wave = fc1_s_hoisted[oc0 // fc1_s_out_blk : oc1 // fc1_s_out_blk, :]
            # matmul: normed_shared [rows,D] BF16 @ fc1_w_wave^T -> h [rows,oc_len] BF16.
            h = _project_ltx(
                normed_shared,
                fc1_w_wave,
                (rows_count, oc_len),
                fc1_s_wave,
                fc1_s2_wave,
                fp8_oc_tile=LTX_FFN_FP8_OC_TILE,
                fp8_ic_tile=LTX_FFN_FP8_IC_TILE,
                scale_in_ocm=fc1_s_in_ocm,
            )
            if fc1_lora_a is not None:
                ocm_add_lora_from_h_bf16(h_fc1, fc1_lora_b, ws_slice, h, low_ocm=low_ocm_lora)
            if has_bias:
                # add: h [rows,oc_len] BF16, fc1_b[oc0:oc1] [oc_len] BF16 -> h [rows,oc_len] BF16.
                h = ax.dsl.add(h, fc1_b[oc0:oc1], output_dtype=ax.bf16)
            # gelu_tanh: h [rows,oc_len] BF16 -> act_local[:,oc0:oc1] [rows,oc_len] BF16 (FP32 tanh approx).
            gelu_tanh(h, r=act_local[:, oc0:oc1])
        if in_range_loop and core_num > 1:
            _publish_for_readers(normed_shared, core_num)
        if in_range_loop and h_fc1 is not None and h_fc1.memory_type == ax.MemoryType.SHARED_OCM:
            # Release fence prevents WAR overwrite of h_fc1 on the next ax.dsl.range iteration.
            _publish_for_readers(h_fc1, core_num)

        # 3. FC2 cyclic partial-sum reduction in SHOCM (zero DDR ffn_workspace reads/writes!).
        if core_num == 1:
            fc2_w_shard, fc2_s_shard, fc2_s2_shard = slice_ltx_projection_weight_and_scales(
                fc2_weight, fc2_scale, staged_fc2_scale2, slice(0, dim), ic_slice
            )
            if fc2_s_in_ocm:
                fc2_s_shard = fc2_s_hoisted
            down_sum = _project_ltx(
                act_local,
                fc2_w_shard,
                (rows_count, dim),
                fc2_s_shard,
                fc2_s2_shard,
                fp8_oc_tile=LTX_FFN_FP8_OC_TILE,
                fp8_ic_tile=LTX_FFN_FP8_IC_TILE,
                scale_in_ocm=fc2_s_in_ocm,
            )
        else:
            down_sum = ax.dsl.create_tensor((rows_count, dim_per_core), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_dsum")
            for step in range(core_num):
                output_owner = (core_id + step) % core_num
                o_start = output_owner * dim_per_core
                o_end = o_start + dim_per_core
                owner_slice = slice(o_start, o_end)
                down_shared = ax.dsl.create_tensor((rows_count, dim), ax.bf16, shared_mem, name=f"{tag}_dsh_s{step}")
                fc2_w_shard, fc2_s_shard, fc2_s2_shard = slice_ltx_projection_weight_and_scales(
                    fc2_weight, fc2_scale, staged_fc2_scale2, owner_slice, ic_slice
                )
                if fc2_s_in_ocm:
                    fc2_s_shard = fc2_s_hoisted[o_start // fc2_s_out_blk : o_end // fc2_s_out_blk, :]
                _project_ltx(
                    act_local,
                    fc2_w_shard,
                    (rows_count, dim_per_core),
                    fc2_s_shard,
                    fc2_s2_shard,
                    result=down_shared[:, owner_slice],
                    fp8_oc_tile=LTX_FFN_FP8_OC_TILE,
                    fp8_ic_tile=LTX_FFN_FP8_IC_TILE,
                    scale_in_ocm=fc2_s_in_ocm,
                )
                _publish_for_readers(down_shared, core_num)
                my_partial = down_shared[:, d0:d1]
                if step == 0:
                    ax.dsl.move(my_partial, r=down_sum)
                else:
                    # add: down_sum [rows,D/4] BF16, my_partial [rows,D/4] BF16 -> down_sum [rows,D/4] BF16.
                    ax.dsl.add(down_sum, my_partial, output_dtype=ax.bf16, r=down_sum)
                if in_range_loop:
                    _publish_for_readers(down_shared, core_num)

        if fc2_lora_a is not None:
            shocm_ic_sharded_add_lora_bf16(
                act_local,
                fc2_lora_a,
                fc2_lora_b,
                fc2_lora_s,
                down_sum,
                ic_slice=ic_slice,
                oc_slice=slice(d0, d1),
                core_id=core_id,
                core_num=core_num,
                in_range_loop=in_range_loop,
                hoisted_b_ocm=None if fc2_lora_hoisted is None else fc2_lora_hoisted.b_ocm,
                low_ocm=low_ocm_lora,
                tag=f"{tag}_fc2lora",
            )

        if has_bias:
            # add: down_sum [rows,D/4] BF16, fc2_b [D/4] BF16 -> proj [rows,D/4] BF16.
            proj = ax.dsl.add(down_sum, fc2_b, output_dtype=ax.bf16)
        else:
            proj = down_sum
        # Direct FP32 gated residual -> BF16 (matches 234ms 81% MFU champion).
        gated = ax.dsl.mul(proj, g_local, output_dtype=ax.fp32)
        return ax.dsl.add(ax.dsl.cast(x_local, dtype=ax.fp32), gated, output_dtype=ax.bf16)

    # 1. Static clean-prefix tiles [0 : clean_prefix_len] (zero dynamic mask inside the noisy loop).
    noisy_start = 0
    if has_clean_prefix:
        eff_clean = min(int(clean_prefix_len), int(tokens))
        for c_off in range(0, eff_clean, row_tile):
            c_end = min(c_off + row_tile, eff_clean)
            x_local = ax.dsl.load(x[c_off:c_end, d0:d1])
            out_tile = _run_onchip_tile(
                x_local, cscale_const, cshift_const, cgate_const, c_end - c_off, f"ffn_c{c_off}", in_range_loop=False
            )
            ax.dsl.store(out_tile, r=output[c_off:c_end, d0:d1])
        noisy_start = eff_clean

    noisy_tokens = tokens - noisy_start
    full_tiles, tail_rows = divmod(noisy_tokens, row_tile)

    # For standard 512-token chunks (<= 2 tiles of 256 rows), unroll directly so DMA uses
    # contiguous load/store without index_select/select_scatter or loop-backedge overhead.
    if 0 < full_tiles <= 2:
        for t_idx in range(full_tiles):
            r0 = noisy_start + t_idx * row_tile
            r1 = r0 + row_tile
            x_local = ax.dsl.load(x[r0:r1, d0:d1])
            s_local = ax.dsl.load(scale_mlp[r0:r1, d0:d1]) if per_token_mod else scale_const
            sh_local = ax.dsl.load(shift_mlp[r0:r1, d0:d1]) if per_token_mod else shift_const
            g_local = ax.dsl.load(gate_mlp[r0:r1, d0:d1]) if per_token_mod else gate_const
            out_tile = _run_onchip_tile(
                x_local, s_local, sh_local, g_local, row_tile, f"ffn_t{t_idx}", in_range_loop=False
            )
            ax.dsl.store(out_tile, r=output[r0:r1, d0:d1])
    elif full_tiles > 2:
        idx1 = _ltx_scalar_i32(0, "ffn_p1_idx")
        start1 = _ltx_scalar_i32(0, "ffn_p1_start")
        stop1 = _ltx_scalar_i32(full_tiles, "ffn_p1_stop")
        step1 = _ltx_scalar_i32(1, "ffn_p1_step")

        def fused_body(tile_idx, output):
            rows = _ltx_range_indices(tile_idx, start_offset=noisy_start, tile_size=row_tile, prefix="ffn_p1")
            x_local = ax.dsl.index_select(x[:, d0:d1], rows, dim=0)
            s_local = ax.dsl.index_select(scale_mlp[:, d0:d1], rows, dim=0) if per_token_mod else scale_const
            sh_local = ax.dsl.index_select(shift_mlp[:, d0:d1], rows, dim=0) if per_token_mod else shift_const
            g_local = ax.dsl.index_select(gate_mlp[:, d0:d1], rows, dim=0) if per_token_mod else gate_const
            out_tile = _run_onchip_tile(x_local, s_local, sh_local, g_local, row_tile, "ffn_loop", in_range_loop=True)
            ax.dsl.select_scatter(out_tile, rows, dim=0, r=output[:, d0:d1])
            return output

        ax.dsl.range(idx1, start1, stop1, step1, fused_body, output)

    if tail_rows > 0:
        r0 = noisy_start + full_tiles * row_tile
        r1 = r0 + tail_rows
        x_local = ax.dsl.load(x[r0:r1, d0:d1])
        s_local = ax.dsl.load(scale_mlp[r0:r1, d0:d1]) if per_token_mod else scale_const
        sh_local = ax.dsl.load(shift_mlp[r0:r1, d0:d1]) if per_token_mod else shift_const
        g_local = ax.dsl.load(gate_mlp[r0:r1, d0:d1]) if per_token_mod else gate_const
        out_tile = _run_onchip_tile(x_local, s_local, sh_local, g_local, tail_rows, "ffn_tail", in_range_loop=False)
        ax.dsl.store(out_tile, r=output[r0:r1, d0:d1])
    return output


def run_ltx_ffn(
    x: torch.Tensor,
    scale_mlp: torch.Tensor,
    shift_mlp: torch.Tensor,
    gate_mlp: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    fc1_bias: Optional[torch.Tensor] = None,
    fc2_bias: Optional[torch.Tensor] = None,
    fc1_scale: Optional[torch.Tensor] = None,
    fc1_scale2: Optional[torch.Tensor] = None,
    fc2_scale: Optional[torch.Tensor] = None,
    fc2_scale2: Optional[torch.Tensor] = None,
    fc1_lora: Optional[Bf16LoRAWeight] = None,
    fc2_lora: Optional[Bf16LoRAWeight] = None,
    clean_scale: Optional[torch.Tensor] = None,
    clean_shift: Optional[torch.Tensor] = None,
    clean_gate: Optional[torch.Tensor] = None,
    clean_prefix_len: int = 0,
    eps: float = LTX_NORM_EPS,
    core_num: int = 4,
    row_tile: int = LTX_FFN_ROW_TILE,
    chunk_tokens: Optional[int] = None,
    ffn_workspace: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch LTX-2.5 fused AdaZero + GELU-tanh FFN + gated residual on 4 cores."""
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    if row_tile <= 0:
        raise ValueError(f"row_tile must be positive, got {row_tile}")
    if chunk_tokens is not None and chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if clean_prefix_len < 0:
        raise ValueError(f"clean_prefix_len must be non-negative, got {clean_prefix_len}")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.numel() == 0:
        raise ValueError(f"x must be non-empty BF16 [T, D], got shape={tuple(x.shape)} dtype={x.dtype}")
    x_c = x.contiguous()
    tokens, dim = x_c.shape
    inner_dim = fc1_weight.shape[0]
    if inner_dim % core_num or dim % core_num:
        raise ValueError(f"inner_dim ({inner_dim}) and dim ({dim}) must be divisible by core_num {core_num}")
    inner_per_core = inner_dim // core_num
    dim_per_core = dim // core_num
    w1_c, s1_c, s1_2_c = validate_ltx_projection_weight(
        "fc1_weight",
        fc1_weight,
        fc1_scale,
        fc1_scale2,
        (inner_dim, dim),
        core_num=core_num,
        oc_shard_size=min(LTX_FFN_FC1_OC_TILE, inner_per_core),
    )
    w2_c, s2_c, s2_2_c = validate_ltx_projection_weight(
        "fc2_weight",
        fc2_weight,
        fc2_scale,
        fc2_scale2,
        (dim, inner_dim),
        core_num=core_num,
        oc_shard_size=dim_per_core,
        ic_shard_size=inner_per_core,
    )
    fc1_la, fc1_lb, fc1_ls = validate_bf16_lora_weight("fc1_lora", fc1_lora, (inner_dim, dim), device=x_c.device)
    fc2_la, fc2_lb, fc2_ls = validate_bf16_lora_weight("fc2_lora", fc2_lora, (dim, inner_dim), device=x_c.device)
    if (fc1_bias is None) != (fc2_bias is None):
        raise ValueError("fc1_bias and fc2_bias must both be provided or both be None")
    has_bias = fc1_bias is not None
    if has_bias:
        b1_c = fc1_bias.contiguous()
        b2_c = fc2_bias.contiguous()
        _require_bf16("fc1_bias", b1_c, (inner_dim,))
        _require_bf16("fc2_bias", b2_c, (dim,))
    else:
        b1_c = torch.empty((1,), dtype=torch.bfloat16, device=x_c.device)
        b2_c = torch.empty((1,), dtype=torch.bfloat16, device=x_c.device)

    s_c = scale_mlp.reshape(-1, dim).contiguous()
    sh_c = shift_mlp.reshape(-1, dim).contiguous()
    g_c = gate_mlp.reshape(-1, dim).contiguous()
    per_token_mod = s_c.shape[0] == tokens and tokens > 1
    expected_mod_rows = tokens if per_token_mod else 1
    _require_bf16("scale_mlp", s_c, (expected_mod_rows, dim))
    _require_bf16("shift_mlp", sh_c, (expected_mod_rows, dim))
    _require_bf16("gate_mlp", g_c, (expected_mod_rows, dim))

    eff_clean_prefix_len = min(int(clean_prefix_len), int(tokens))
    if eff_clean_prefix_len > 0:
        if per_token_mod:
            raise ValueError("clean_prefix_len > 0 requires non-per-token modulation")
        if clean_scale is None or clean_shift is None or clean_gate is None:
            raise ValueError("clean_scale, clean_shift, and clean_gate are required when clean_prefix_len > 0")
        cs_c = clean_scale.reshape(-1, dim).contiguous()
        csh_c = clean_shift.reshape(-1, dim).contiguous()
        cg_c = clean_gate.reshape(-1, dim).contiguous()
        _require_bf16("clean_scale", cs_c, (1, dim))
        _require_bf16("clean_shift", csh_c, (1, dim))
        _require_bf16("clean_gate", cg_c, (1, dim))
    else:
        cs_c = None
        csh_c = None
        cg_c = None

    if chunk_tokens is None:
        # Single full-sequence launch for FP8 FFN / clean-prefix fusion (eliminates 90+ launches -> 81% MFU).
        if eff_clean_prefix_len > 0 or (s1_c is not None and fc1_la is None and fc2_la is None and not has_bias):
            eff_chunk_tokens = int(tokens)
        else:
            eff_chunk_tokens = min(LTX_FFN_CHUNK_TOKENS, int(tokens))
    else:
        eff_chunk_tokens = min(int(chunk_tokens), int(tokens))
        if eff_clean_prefix_len > 0 and eff_chunk_tokens < int(tokens):
            eff_chunk_tokens = int(tokens)
    if ffn_workspace is not None:
        _require_bf16("ffn_workspace", ffn_workspace)
        if ffn_workspace.ndim != 2 or ffn_workspace.shape[1] != inner_dim or ffn_workspace.shape[0] < eff_chunk_tokens:
            raise ValueError(
                f"ffn_workspace must have shape (>={eff_chunk_tokens}, {inner_dim}), got {tuple(ffn_workspace.shape)}"
            )

    out = torch.empty_like(x_c) if output is None else output
    _require_bf16("output", out, (tokens, dim))
    if not out.is_contiguous():
        raise ValueError("output tensor must be contiguous")
    if out.data_ptr() == x_c.data_ptr():
        raise ValueError("FFN output buffer must not alias input x")
    _check_same_device(
        x_c,
        fc1_weight=w1_c,
        fc1_scale=s1_c,
        fc1_scale2=s1_2_c,
        fc2_weight=w2_c,
        fc2_scale=s2_c,
        fc2_scale2=s2_2_c,
        fc1_lora_a=fc1_la,
        fc1_lora_b=fc1_lb,
        fc1_lora_scale=fc1_ls,
        fc2_lora_a=fc2_la,
        fc2_lora_b=fc2_lb,
        fc2_lora_scale=fc2_ls,
        scale_mlp=s_c,
        shift_mlp=sh_c,
        gate_mlp=g_c,
        clean_scale=cs_c,
        clean_shift=csh_c,
        clean_gate=cg_c,
        ffn_workspace=ffn_workspace,
        output=out,
    )

    # Cap row_tile so both SHOCM tensors ([row_tile, dim]) and private-OCM act_local
    # ([row_tile, inner_dim // core_num]) stay <= 2 MiB each, preserving ~4.6 MiB OCM
    # headroom for full FC1 CONV+TENG overlap with zero DDR swap (e.g. D=4096, I=16384 -> 256).
    tile_width = max(dim, inner_per_core)
    max_rows_for_onchip = max(1, (2 * 1024 * 1024) // max(tile_width * 2, 1))
    capped_row_tile = min(int(row_tile), int(max_rows_for_onchip))

    ensure_brun_session()
    for c0 in range(0, tokens, eff_chunk_tokens):
        c1 = min(c0 + eff_chunk_tokens, tokens)
        c_len = c1 - c0
        x_chunk = x_c if c_len == tokens else x_c[c0:c1]
        out_chunk = out if c_len == tokens else out[c0:c1]
        if per_token_mod:
            s_chunk = s_c[c0:c1]
            sh_chunk = sh_c[c0:c1]
            g_chunk = g_c[c0:c1]
        else:
            s_chunk = s_c
            sh_chunk = sh_c
            g_chunk = g_c
        chunk_per_token = bool(per_token_mod and c_len > 1)
        eff_row_tile = min(capped_row_tile, int(c_len))

        ltx_ffn_kernel[core_num](
            x_chunk,
            s_chunk,
            sh_chunk,
            g_chunk,
            w1_c,
            b1_c,
            w2_c,
            b2_c,
            out_chunk,
            int(eff_row_tile),
            bool(has_bias),
            chunk_per_token,
            float(eps),
            s1_c,
            s1_2_c,
            s2_c,
            s2_2_c,
            fc1_la,
            fc1_lb,
            fc1_ls,
            fc2_la,
            fc2_lb,
            fc2_ls,
            int(eff_clean_prefix_len) if c_len == tokens else 0,
            cs_c if c_len == tokens else None,
            csh_c if c_len == tokens else None,
            cg_c if c_len == tokens else None,
        )
    return out
