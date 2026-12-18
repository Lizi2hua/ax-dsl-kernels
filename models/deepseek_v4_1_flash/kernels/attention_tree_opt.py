"""4-core Tree-Speculative Attention kernel for DeepSeek-V4.1-Flash (T=16 Tree Verify).

Kept in a dedicated module so `attention_opt.py` source AST and all 54 existing linear
Strict-AOT `.axmodel` cache keys remain 100% untouched.

Design invariants:
  - Accepts `tree_mask` (uint8[T, T]): row `r` attends to committed SWA history
    `[prefix - 127 .. prefix - 1]` (filtered by `0 <= past_pos` and `pos[r] - past_pos <= 127`)
    AND strictly to its tree ancestors in `[0..T-1]` where `tree_mask[r, c] != 0`.
  - Uses each node's logical depth position `positions[r]` (`cos[r]`, `sin[r]`) for RoPE,
    while writing SWA ring slots at non-colliding linear positions `(prefix + r) % capacity`
    so linear prefix + main-chain rows (`0..main_end-1`) commit in-place and secondary tree
    branch rows (`main_end..T-1`) land safely in strict future scratch slots.
  - Zero `ax.dsl.nonzero` usage; reuses upstream `ax_kernels` helpers read-only.
"""

from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, token_slice

from ax_kernels.deepseek_v4_1_flash_c4.attention import (
    append_source,
    distributed_projection,
    project_context,
)
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import (
    ring_slots,
    rotate,
    select_query_rows,
    sparse_context,
    valid_ids,
    window_mask,
)
from ax_kernels.deepseek_v4_1_flash_c4.cache import (
    decode_swa,
    encode_swa,
    gather_main,
    rounded_index_query,
)
from ax_kernels.deepseek_v4_1_flash_c4.common import (
    begin_branch,
    hidden_projection_tiles,
    index_quotient,
    publish,
    scalar,
    value,
)
from ax_kernels.deepseek_v4_1_flash_c4.linear import linear

from .attention_opt import (
    _distributed_projection_pipelined,
    _project_context_pipelined,
    _sparse_context_bf16_single_exp,
    _sparse_context_fp32,
)
from .mhc_opt import mhc_ksplit_begin


def _update_window_tree(raw, norm, positions, cosine, sine, owner, swa, swa_scale):
    """Snapshot 127 past SWA slots + write current tree rows to non-colliding ring slots."""
    rows, width = raw.shape
    capacity = swa.shape[0]
    core = ax.program_id(0)

    # 1. Capture 127 committed past tokens [prefix - 127 .. prefix - 1] before any write.
    window = ax.dsl.create_tensor((127 + rows, width), ax.bf16, ax.MemoryType.SHARED_OCM)
    history = token_slice(core, 4, 127)
    offsets = ax.dsl.from_numpy(np.arange(history.start - 127, history.stop - 127, dtype=np.int32))
    prefix_base = value(positions[:1])
    past = ax.dsl.maximum(prefix_base + offsets, scalar(0, ax.int32))
    ring = ring_slots(past, capacity)
    decode_swa(
        ax.dsl.index_select(swa, ring, dim=0),
        ax.dsl.index_select(swa_scale, ring, dim=0),
        r=window[history],
    )

    # 2. Rotate each tree node using its logical depth RoPE, decode into SHOCM window[127:],
    #    and persist to non-colliding linear slots (prefix + row_idx) % capacity.
    if owner.start < owner.stop:
        kv = rmsnorm(raw[owner], value(norm), eps=1e-20)
        rotate(kv, cosine, sine, r=kv)
        current = slice(127 + owner.start, 127 + owner.stop)
        payload, scale = encode_swa(kv, decoded_out=window[current])
        row_offsets = ax.dsl.from_numpy(np.arange(owner.start, owner.stop, dtype=np.int32))
        dest = ring_slots(prefix_base + row_offsets, capacity)
        ax.dsl.select_scatter(payload, dest, dim=0, r=swa)
        ax.dsl.select_scatter(scale, dest, dim=0, r=swa_scale)

    publish(window)
    return window


def _attend_window_rows_tree(
    q,
    pos,
    prefix_base,
    tree_mask_owner,
    sink,
    out,
    window,
    picks,
    lengths,
    slots,
    main,
    main_scale,
    *,
    fp32_sink: bool = True,
    single_exp_bf16: bool = True,
):
    """Exact tree-masked sparse attention over SHOCM window [127 + T] + K compressed main slots."""
    loc_rows, heads, width = q.shape
    win_total = window.shape[0]
    k = picks.shape[-1] if picks is not None else 0
    ctx_fn = (
        _sparse_context_fp32
        if fp32_sink
        else (_sparse_context_bf16_single_exp if single_exp_bf16 else sparse_context)
    )

    past_offsets = ax.dsl.from_numpy(np.arange(-127, 0, dtype=np.int32)).reshape(1, 127)
    past_pos = prefix_base.reshape(1, 1) + past_offsets
    valid_nonneg = window_mask(past_pos)
    valid_dist = window_mask(scalar(127, ax.int32) + past_pos - pos.reshape(loc_rows, 1))
    valid_past = ax.dsl.mul(valid_nonneg, valid_dist, output_dtype=ax.uint8)
    valid_win = ax.dsl.concat(valid_past, tree_mask_owner, dim=-1)

    if k == 0:
        ctx_fn(q, window, valid_win, sink, r=out)
        return

    for row in range(loc_rows):
        keys = ax.dsl.create_tensor((win_total + k, width), ax.bf16)
        ax.dsl.move(window, r=keys[:win_total])
        ids = picks[row : row + 1].reshape(-1)
        mask_main = valid_ids(ids, lengths[row : row + 1])
        phys = ax.dsl.index_select(slots, ax.dsl.mul(ids, mask_main, output_dtype=ax.int32), dim=0)
        gather_main(main, main_scale, phys, None, r=keys[win_total:])
        valid_row = ax.dsl.concat(valid_win[row : row + 1].reshape(win_total), mask_main, dim=0)
        ctx_fn(
            q[row : row + 1].reshape(heads, width),
            keys,
            valid_row,
            sink,
            r=out[row : row + 1].reshape(heads, width),
        )


@ax.builder(run_mode=ax.RunMode.CRUN)
def attention_tree_opt(
    residual,
    incoming_pre,
    positions,
    cos,
    sin,
    tree_mask,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wqa,
    sqa,
    nq,
    wqb,
    sqb,
    wkv,
    skv,
    nkv,
    woa,
    soa,
    wob,
    sob,
    sink,
    swa,
    swa_scale,
    slots,
    ends,
    ccos,
    csin,
    carry,
    wc,
    sc,
    wg,
    sg,
    nc,
    wk,
    sk,
    nk,
    wi,
    si,
    wh,
    sh,
    main,
    main_scale,
    index,
    index_scale,
    selected,
    blocks,
    partial,
    post,
    comb,
    next_pre,
    *,
    mode: str,
    ratio: int = 0,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
    valid_lengths=None,
    block_counts=None,
    opt_prefetch_proj: bool = True,
    opt_proj_slab: int = 512,
):
    """4-core Tree-Speculative Attention (T=16) matching DeepSeek-V4.1-Flash native precision."""
    assert ax.num_programs(0) == 4
    rows, _streams, hidden = residual.shape
    dim = wkv.shape[0]
    heads = wqb.shape[-2] // dim
    computes_index = mode in ("full", "publish", "reindex")
    is_native_attn = wqb.dtype == ax.fp8_e4m3
    w2_auto = ((not is_native_attn) and rows >= 16) or (is_native_attn and mode in ("swa", "reuse"))
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    if w2_auto and rows <= 32:
        mhc_ksplit_begin(
            residual, incoming_pre, hc, hc_scale, base, gain, norm,
            layer_input, next_pre, post, comb, previous=previous, store_post_comb=True,
        )
    else:
        finish_post = begin_branch(
            residual, incoming_pre, hc, hc_scale, base, gain, norm,
            layer_input, next_pre, post, comb, previous=previous, defer_post=False,
        )
        finish_post()

    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    start, end = owner.start, owner.stop

    if mode in ("full", "publish"):
        # Use strictly monotonic linear positions (prefix + 0..rows-1) for append_source so
        # main-chain rows (0..main_end-1) commit to exact logical slots while secondary tree
        # branch rows land harmlessly in strict future scratch slots without colliding.
        linear_positions = value(positions[:1]) + ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
        append_source(
            layer_input, linear_positions, slots, ends, ccos, csin, carry,
            wc, sc, wg, sg, nc, wk, sk, nk, main, main_scale, index, index_scale,
            ratio, None, shard_projection=w2_auto,
        )

    pos = cosine = sine = None
    if start < end:
        pos = value(positions[owner])
        cosine = value(cos[owner])
        sine = value(sin[owner])

    raw_window = ax.dsl.create_tensor((rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj = (
        (lambda *a, **k: _distributed_projection_pipelined(*a, slab=opt_proj_slab, **k))
        if opt_prefetch_proj
        else distributed_projection
    )
    _proj(layer_input, wkv, skv, raw_window, "swa_kv")
    publish(raw_window)
    window = _update_window_tree(raw_window, nkv, positions, cosine, sine, owner, swa, swa_scale)

    raw_latent = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(layer_input, wqa, sqa, raw_latent, "q_latent")
    publish(raw_latent)
    normalized_q = rmsnorm(raw_latent, value(nq), eps=1e-20)

    if computes_index:
        index_query = ax.dsl.create_tensor((rows, wi.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
        _proj(normalized_q, wi, si, index_query, "index_q")
        publish(index_query)

    def visible_lengths(span, absolute):
        causal = index_quotient(absolute + scalar(1, ax.int32), ratio)
        if valid_lengths is None:
            return causal
        return ax.dsl.minimum(value(valid_lengths[span]), causal)

    lengths = visible_lengths(owner, pos) if (start < end and mode != "swa") else None

    picks = None
    if computes_index:
        lanes = (rows + 3) // 4
        first = end - lanes
        scan = slice(first, end)
        pad_lanes = start - first
        if start < end:
            cos_i, sin_i = (cosine, sine) if scan == owner else (value(cos[scan]), value(sin[scan]))
            ih = wh.shape[0]
            queries = index_query[scan].reshape(lanes, ih, -1)
            iq = rounded_index_query(rotate(queries, cos_i, sin_i, r=queries if rows % 4 == 0 else None))
            iw = linear(
                layer_input[scan], wh, sh, "head_weight",
                output_dtype=ax.fp32, oc_tile_size=256,
                **hidden_projection_tiles(layer_input.shape[-1]),
            ) * scalar((iq.shape[-1] * ih) ** -0.5)
            raw_picks = ax.dsl.create_tensor((lanes, selected.shape[-1]), ax.int32)
            counts = value(block_counts[scan]) if (mode == "reindex" and block_counts is not None) else None
            block_rows = blocks[scan] if mode in ("reindex", "publish") else None
            select_query_rows(
                iq, iw, slots, index, index_scale, lengths, block_rows, counts, raw_picks, mode,
                padding=pad_lanes, tile=None, verify=True, prefill=False,
            )
            picks = raw_picks[start - first :]
            ax.dsl.store(picks, r=selected[owner])

    raw_query = ax.dsl.create_tensor((rows, wqb.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(normalized_q, wqb, sqb, raw_query, "q")
    publish(raw_query)

    context_heads = raw_query.reshape(rows, heads, dim)
    if start < end:
        head_rows = context_heads[owner]
        q = ax.dsl.mul(head_rows, scalar(dim**-0.5), output_dtype=ax.bf16, r=head_rows)
        rotate(q, cosine, sine, r=q)
        head_sink = value(sink)
        fp32_sink = head_sink.dtype == ax.fp32
        head_sink_bf16 = ax.dsl.cast(head_sink, dtype=ax.bf16) if not fp32_sink else head_sink
        if mode == "swa":
            picks_use = None
            lengths_use = None
        elif mode == "reuse":
            picks_use = value(selected[owner])
            lengths_use = lengths
        else:
            picks_use = picks
            lengths_use = lengths
        _attend_window_rows_tree(
            q,
            pos,
            value(positions[:1]),
            value(tree_mask[owner]),
            head_sink if fp32_sink else head_sink_bf16,
            head_rows,
            window,
            picks_use,
            lengths_use,
            slots,
            main,
            main_scale,
            fp32_sink=fp32_sink,
            single_exp_bf16=w2_auto,
        )
        rotate(head_rows, cosine, sine, inverse=True, r=head_rows)

    publish(context_heads)
    if opt_prefetch_proj:
        _project_context_pipelined(context_heads, woa, soa, wob, sob, partial, False, None, slab=opt_proj_slab)
    else:
        project_context(context_heads, woa, soa, wob, sob, partial, False, None)
    return partial, next_pre, post, comb, residual_out
