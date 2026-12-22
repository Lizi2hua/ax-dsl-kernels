"""Wave-8 P0: SP4 (2x256 tokens/chip) Replicated 64-Head Prefill Helper Kernels.

Provides the minimal, flat building blocks for Sequence-Parallel 4 (SP4) Macro-Prefill:
  1. `sp4_kv_append_c4`: runs `begin_branch` (read-only on `residual` when writing halo/main) +
     SWA KV projection (`swa_kv`) + optional source-layer compressed KV/Index write (`mode` in
     {"full", "publish"}). Only 3 tiny shared `.axmodel` files across all 40 layers!
  2. `sp4_mhc_ffn_prep_c4`: runs mHC FFN pre-mix + RMSNorm on each rank's 512 tokens (2x256),
     producing `mid_x_local[512, 5120]` BF16 (5.24 MB) for a single 4-rank AllGather before
     P1 `moe_macro_2048_xexp_nl`.

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 modifications to upstream ax-kernels).
"""
from __future__ import annotations

import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import begin_branch, publish, value
from models.deepseek_v4_1_flash.kernels.attention_batched_opt import (
    _append_source_batched,
    _update_window_batched,
)
from models.deepseek_v4_1_flash.kernels.attention_opt import _distributed_projection_pipelined


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def sp4_kv_append_c4(
    residual,
    incoming_pre,
    cos,
    sin,
    swa_write_dest,
    pair_a_idx,
    pair_b_idx,
    main_write_dest,
    ccos,
    csin,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wkv,
    skv,
    nkv,
    wc,
    sc,
    wg,
    sg,
    nc,
    wk,
    sk,
    nk,
    swa,
    swa_scale,
    main,
    main_scale,
    index,
    index_scale,
    next_pre,
    post,
    comb,
    prev_branch,
    prev_post,
    prev_comb,
    residual_out,
    *,
    mode: str = "swa",
    ratio: int = 0,
    carry_pool=None,
    verify_carry=None,
):
    """Lightweight SP4 KV pre-pass (`T=256`): writes SWA (all modes) + main/index (full/publish)."""
    rows, _, hidden = residual.shape
    dim = wkv.shape[0]
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual, incoming_pre, hc, hc_scale, base, gain, norm,
        layer_input, next_pre, post, comb, previous=previous,
    )
    publish(layer_input)

    if mode in ("full", "publish"):
        _append_source_batched(
            layer_input, pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
            wc, sc, wg, sg, nc, wk, sk, nk,
            main, main_scale, index, index_scale, ratio,
            carry_pool=carry_pool, verify_carry=verify_carry, shard_projection=True,
        )

    if swa is not None:
        raw_window = ax.dsl.create_tensor((rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        _distributed_projection_pipelined(layer_input, wkv, skv, raw_window, "sp4_swa_kv", slab=256)
        publish(raw_window)
        _update_window_batched(
            raw_window, nkv, value(cos[owner]), value(sin[owner]),
            swa_write_dest, owner, swa, swa_scale,
        )
    return residual_out, next_pre, post, comb


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def sp4_mhc_ffn_prep_c4(
    residual,
    incoming_pre,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    prev_branch,
    prev_post,
    prev_comb,
    residual_out,
    mid_x_out,
    next_pre,
    post,
    comb,
):
    """Compute FFN mHC pre-mix + RMSNorm on rank's local 512 tokens -> mid_x_out[512, 5120] BF16."""
    rows, _, hidden = residual.shape
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual, incoming_pre, hc, hc_scale, base, gain, norm,
        layer_input, next_pre, post, comb, previous=previous,
    )
    publish(layer_input)
    ax.dsl.store(layer_input[owner], r=mid_x_out[owner])
    return residual_out, mid_x_out, next_pre, post, comb
