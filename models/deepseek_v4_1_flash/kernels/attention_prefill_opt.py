"""4-core High-Throughput Contiguous Prefill Attention (T=64/128/256) for DeepSeek-V4.1-Flash.

Compatible with the exact same 8-slot KV pool (`swa`, `main`, `index`, `carry_pool`) and 3D tiled
weights as `attention_batched_opt_carry` (0 B extra weight CMM).

Key Prefill optimizations over `attention_batched_opt`:
  1. Contiguous-SWA Single-Decode + Tiled Causal QK/PV: decodes the shared [p0-127 .. p0+loc_rows)
     SWA window ONCE per core (32x-64x fewer SWA decodes) and computes batched Tensor-Core QK/PV
     for SWA layers (18/40 layers).
  2. Zero SHARED_OCM overflow at T=128/T=256 with 1.0x weight reads:
     - SWA layers: 8-group head-streaming (8 heads = 4096 ch/group -> 2 MiB q_grp OCM, 0 tmp_q DDR).
     - Full/Publish/Reindex/Reuse layers: reusable DDR `tmp_q` [rows, 32768] BF16 -> 1.0x WqB,
       1.0x SWA decode, 1.0x gather_main, 1.0x WoA (ic_tile=512 OCM streaming), 1.0x WoB!
  3. Optional `opt_preselected=True` for 2-stage C2F sparse indexing at 32K/64K/128K/256K context.

Kept in a dedicated module so `attention_batched_opt.py` AST and Wave-3 T=8/16/32 keys stay untouched.
"""

from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, token_slice

from .linear_opt import distributed_projection, scale2_of, scale_group_of
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import (
    ring_slots,
    rotate,
    valid_ids,
    window_mask,
)
from ax_kernels.deepseek_v4_1_flash_c4.cache import (
    decode_swa,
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
from .linear_opt import linear

from .attention_batched_opt import (
    SWA_RING_CAP,
    _append_source_batched,
    _select_positions_batched,
    _update_window_batched,
)
from .attention_opt import (
    _distributed_projection_pipelined,
    _sparse_context_bf16_single_exp,
    _sparse_context_fp32,
)


def _decode_contiguous_swa_window(pos_start, swa_base_0, loc_rows: int, swa, swa_scale, dim: int):
    """Decode [pos_start - 127 .. pos_start + loc_rows - 1] ONCE into private OCM [127+loc_rows, dim]."""
    win_len = 127 + loc_rows
    offsets = ax.dsl.from_numpy(np.arange(-127, loc_rows, dtype=np.int32))
    hist_pos = ax.dsl.add(pos_start, offsets, output_dtype=ax.int32)
    valid_hist = window_mask(hist_pos)  # [win_len] uint8/i32 (1 if >= 0 else 0)
    ring = ax.dsl.add(
        swa_base_0,
        ring_slots(ax.dsl.maximum(hist_pos, scalar(0, ax.int32)), SWA_RING_CAP),
        output_dtype=ax.int32,
    )
    keys = ax.dsl.create_tensor((win_len, dim), ax.bf16)
    decode_swa(
        ax.dsl.index_select(swa, ring, dim=0),
        ax.dsl.index_select(swa_scale, ring, dim=0),
        r=keys,
    )
    return keys, valid_hist


def _tiled_swa_causal_context(q_loc, swa_keys, valid_hist, sink_grp, out_loc, *, m_tile: int = 16):
    """Batched Tensor-Core causal SWA attention for contiguous prefill rows [loc_rows, H, D]."""
    loc_rows, heads, dim = q_loc.shape
    neg_inf = scalar(-3.0e38, ax.fp32)
    # Build static causal band mask for [m_tile, 127 + m_tile]: 0 <= j - i <= 127
    tile_k = 127 + m_tile
    band_np = np.zeros((m_tile, 1, tile_k), dtype=np.uint8)
    for i in range(m_tile):
        band_np[i, 0, i : i + 128] = 1
    band_mask = ax.dsl.from_numpy(band_np)
    sink_fp32 = ax.dsl.cast(sink_grp, dtype=ax.fp32).reshape(1, heads, 1)

    for r0 in range(0, loc_rows, m_tile):
        m = min(m_tile, loc_rows - r0)
        k_len = 127 + m
        q_t = q_loc[r0 : r0 + m].reshape(m * heads, dim)
        k_t = swa_keys[r0 : r0 + k_len]
        # [m*H, k_len] FP32 scores via single Tensor-Core MatMul
        scores = ax.dsl.matmul(q_t, k_t, transposed=True, output_dtype=ax.fp32).reshape(m, heads, k_len)
        vh = ax.dsl.cast(valid_hist[r0 : r0 + k_len], dtype=ax.uint8).reshape(1, 1, k_len)
        if m == m_tile:
            bm = band_mask
        else:
            b_np = np.zeros((m, 1, k_len), dtype=np.uint8)
            for i in range(m):
                b_np[i, 0, i : i + 128] = 1
            bm = ax.dsl.from_numpy(b_np)
        valid_m = ax.dsl.minimum(bm, vh)
        masked = ax.dsl.where(valid_m, scores, neg_inf)
        row_max = ax.dsl.maximum(ax.dsl.max(masked, dim=-1, keepdim=True), sink_fp32, output_dtype=ax.fp32)
        weights = ax.dsl.exp(ax.dsl.sub(masked, row_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
        sink_exp = ax.dsl.exp(ax.dsl.sub(sink_fp32, row_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
        denom = ax.dsl.add(ax.dsl.sum(weights, dim=-1, keepdim=True, output_dtype=ax.fp32), sink_exp, output_dtype=ax.fp32)
        probs = ax.dsl.cast(ax.dsl.div(weights, denom, output_dtype=ax.fp32), dtype=ax.bf16).reshape(m * heads, k_len)
        ctx = ax.dsl.matmul(probs, k_t, output_dtype=ax.bf16).reshape(m, heads, dim)
        ax.dsl.move(ctx, r=out_loc[r0 : r0 + m])


def _project_wqb_slice(x, wqb, sqb, out_grp, ch_start: int, ch_stop: int, slab: int = 256):
    """Project a contiguous output-channel slice [ch_start:ch_stop] of 2D or 3D tiled WqB."""
    w_len = ch_stop - ch_start
    core = ax.program_id(0)
    local = token_slice(core, 4, w_len)
    if len(wqb.shape) == 2:
        for left in range(local.start, local.stop, 256):
            right = min(left + 256, local.stop)
            oc_g = slice(ch_start + left, ch_start + right)
            linear(
                x,
                wqb[oc_g],
                sqb[oc_g],
                "q_grp",
                **hidden_projection_tiles(x.shape[-1]),
                output_dtype=out_grp.dtype,
                accumulation_dtype=ax.fp32,
                r=out_grp[:, left:right],
            )
        return
    # 3D tiled WqB [blocks, 32768, k_step]
    blocks, _, width = wqb.shape
    for left in range(local.start, local.stop, slab):
        right = min(left + slab, local.stop)
        oc_g = slice(ch_start + left, ch_start + right)
        acc = ax.dsl.create_tensor((x.shape[0], right - left), ax.fp32)
        for k in range(blocks):
            wk = wqb[k : k + 1, oc_g].reshape(right - left, width)
            sk = sqb[k : k + 1, oc_g].reshape(right - left, width // scale_group_of(sqb))
            linear(
                x[:, k * width : (k + 1) * width],
                wk,
                sk,
                "q_grp",
                output_dtype=ax.fp32,
                output_add_assign=k > 0,
                r=acc,
            )
        ax.dsl.cast(acc, dtype=out_grp.dtype, r=out_grp[:, left:right])


def _project_woa_from_ddr(tmp_q, woa, soa, latent, core: int):
    """Project DDR tmp_q [rows, 32768] -> SHARED_OCM latent [rows, 8192] with 1.0x WoA weight reads."""
    rows = tmp_q.shape[0]
    group_in = woa.shape[1]  # 4096 (8 heads * 512)
    n_groups = tmp_q.shape[1] // group_in  # 8 (replicated 64h) or 2 (TP=4 16h)
    low_rank = woa.shape[0] // n_groups  # 1024
    own_cols = token_slice(core, 4, woa.shape[0])  # 2048 cols = 2 groups per core
    ic_step = 512
    for group in range(own_cols.start // low_rank, (own_cols.stop + low_rank - 1) // low_rank):
        g_cols = slice(max(own_cols.start, group * low_rank), min(own_cols.stop, (group + 1) * low_rank))
        q_off = group * group_in
        for oc_l in range(g_cols.start, g_cols.stop, 256):
            oc_r = min(oc_l + 256, g_cols.stop)
            acc = ax.dsl.create_tensor((rows, oc_r - oc_l), ax.fp32)
            for k in range(0, group_in, ic_step):
                xk = ax.dsl.load(tmp_q[:, q_off + k : q_off + k + ic_step])
                wk = ax.dsl.load(woa[oc_l:oc_r, k : k + ic_step])
                grp = scale_group_of(soa)
                s2 = scale2_of(soa)
                sk = ax.dsl.load(soa[oc_l:oc_r, k // grp : (k + ic_step) // grp])
                mm_kw = dict(transposed=True, w_scale=sk, output_dtype=ax.fp32, output_add_assign=k > 0, r=acc)
                if s2 is not None:
                    mm_kw["w_scale2"] = s2
                ax.dsl.matmul(xk, wk, **mm_kw)
            ax.dsl.cast(acc, dtype=ax.bf16, r=latent[:, oc_l:oc_r])


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def attention_prefill_opt(
    residual,
    incoming_pre,
    positions,
    cos,
    sin,
    swa_base,
    swa_write_dest,
    main_base,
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
    swa,
    swa_scale,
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
    mode,
    ratio,
    cap_per_seq=4096,
    valid_lengths=None,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
    carry_pool=None,
    verify_carry=None,
    tmp_q=None,
    opt_prefetch_proj=True,
    opt_proj_slab=256,
    opt_preselected=False,
):
    """4-core High-Throughput Contiguous Prefill Attention (T=64/128/256)."""
    rows, _, hidden = residual.shape
    heads, dim = sink.shape[0], wkv.shape[0]
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    start, end = owner.start, owner.stop
    loc_rows = end - start
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual, incoming_pre, hc, hc_scale, base, gain, norm,
        layer_input, next_pre, post, comb, previous=previous,
    )
    publish(layer_input)

    computes_index = mode in ("full", "publish", "reindex") and not opt_preselected
    if mode in ("full", "publish"):
        _append_source_batched(
            layer_input,
            pair_a_idx,
            pair_b_idx,
            main_write_dest,
            ccos,
            csin,
            wc,
            sc,
            wg,
            sg,
            nc,
            wk,
            sk,
            nk,
            main,
            main_scale,
            index,
            index_scale,
            ratio,
            carry_pool=carry_pool,
            verify_carry=verify_carry,
            shard_projection=True,
        )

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
    _update_window_batched(raw_window, nkv, cosine, sine, swa_write_dest, owner, swa, swa_scale)

    raw_latent = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(layer_input, wqa, sqa, raw_latent, "q_latent")
    publish(raw_latent)
    # 4-core sharded RMSNorm on raw_latent (saves 4x redundant norm compute at T=128/256)
    rmsnorm(raw_latent[owner], value(nq), eps=1e-20, r=raw_latent[owner])
    publish(raw_latent)
    normalized_q = raw_latent

    if computes_index:
        index_query = ax.dsl.create_tensor((rows, wi.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
        _proj(normalized_q, wi, si, index_query, "index_q")
        publish(index_query)

    lengths = None
    if mode != "swa":
        causal = index_quotient(pos + scalar(1, ax.int32), ratio)
        lengths = causal if valid_lengths is None else ax.dsl.minimum(value(valid_lengths[owner]), causal)

    picks = None
    if computes_index:
        ih = wh.shape[0]
        queries = index_query[owner].reshape(loc_rows, ih, -1)
        iq = rounded_index_query(rotate(queries, cosine, sine, r=queries))
        iw = linear(
            layer_input[owner], wh, sh, "head_weight",
            output_dtype=ax.fp32, oc_tile_size=256,
            **hidden_projection_tiles(layer_input.shape[-1]),
        ) * scalar((iq.shape[-1] * ih) ** -0.5)
        mb_loc = value(main_base[owner])
        picks = ax.dsl.create_tensor((loc_rows, selected.shape[-1]), ax.int32)
        for lane in range(loc_rows):
            block_row = blocks[start + lane : start + lane + 1] if (mode in ("reindex", "publish") and blocks is not None) else None
            _select_positions_batched(
                iq[lane : lane + 1].reshape(*iq.shape[1:]),
                iw[lane : lane + 1],
                mb_loc[lane : lane + 1],
                int(cap_per_seq),
                index,
                index_scale,
                lengths[lane : lane + 1],
                block_row,
                picks[lane : lane + 1],
                mode,
            )
        ax.dsl.store(picks, r=selected[owner])

    # Decode contiguous SWA window [pos_start - 127 .. pos_start + loc_rows - 1] ONCE per core!
    pos_start = pos[0:1]
    swa_base_0 = value(swa_base[start : start + 1])
    swa_keys, valid_hist = _decode_contiguous_swa_window(pos_start, swa_base_0, loc_rows, swa, swa_scale, dim)

    head_sink = value(sink)
    fp32_sink = head_sink.dtype == ax.fp32
    head_sink_bf16 = ax.dsl.cast(head_sink, dtype=ax.bf16) if not fp32_sink else head_sink

    latent = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)

    if mode == "swa":
        # Head-group streaming (8 heads = 4096 ch/group -> 2 MiB q_grp OCM even at T=256, 0 tmp_q DDR!)
        group_heads = woa.shape[1] // dim  # 8
        n_groups = heads // group_heads    # 8 (replicated 64h) or 2 (TP=4 16h)
        low_rank = woa.shape[0] // n_groups  # 1024
        q_grp = ax.dsl.create_tensor((rows, group_heads * dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        for g in range(n_groups):
            h_sl = slice(g * group_heads, (g + 1) * group_heads)
            _project_wqb_slice(normalized_q, wqb, sqb, q_grp, g * group_heads * dim, (g + 1) * group_heads * dim, slab=opt_proj_slab)
            publish(q_grp)
            q_view = q_grp.reshape(rows, group_heads, dim)
            q_loc = q_view[owner]
            ax.dsl.mul(q_loc, scalar(dim**-0.5), output_dtype=ax.bf16, r=q_loc)
            rotate(q_loc, cosine, sine, r=q_loc)
            _tiled_swa_causal_context(q_loc, swa_keys, valid_hist, head_sink[h_sl], q_loc, m_tile=16)
            rotate(q_loc, cosine, sine, inverse=True, r=q_loc)
            publish(q_grp)
            # Project this 8-head group through its WoA slice [g*1024 : (g+1)*1024] across 4 cores!
            g_oc = token_slice(core, 4, low_rank)
            oc_global = slice(g * low_rank + g_oc.start, g * low_rank + g_oc.stop)
            linear(
                q_grp,
                woa[oc_global],
                soa[oc_global],
                "wo_a_grp",
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                oc_tile_size=256,
                **hidden_projection_tiles(q_grp.shape[-1]),
                r=latent[:, oc_global],
            )
        publish(latent)
    else:
        assert tmp_q is not None, "non-SWA attention_prefill_opt requires DDR tmp_q [rows, 32768]"
        _proj(normalized_q, wqb, sqb, tmp_q, "q")
        publish(tmp_q)
        picks_use = value(selected[owner]) if (mode == "reuse" or opt_preselected) else picks
        mb_use = value(main_base[owner])
        k = picks_use.shape[-1]
        ctx_fn = _sparse_context_fp32 if fp32_sink else _sparse_context_bf16_single_exp
        sink_use = head_sink if fp32_sink else head_sink_bf16
        keys_buf = ax.dsl.create_tensor((128 + k, dim), ax.bf16)
        for r in range(loc_rows):
            q_r = ax.dsl.load(tmp_q[start + r : start + r + 1]).reshape(1, heads, dim)
            ax.dsl.mul(q_r, scalar(dim**-0.5), output_dtype=ax.bf16, r=q_r)
            rotate(q_r, cosine[r : r + 1], sine[r : r + 1], r=q_r)
            # Reuse pre-decoded contiguous SWA keys (0 redundant decode_swa calls!)
            ax.dsl.move(swa_keys[r : r + 128], r=keys_buf[:128])
            v_swa = valid_hist[r : r + 128].reshape(1, 128)
            ids_r = picks_use[r : r + 1].reshape(-1)
            safe_mask = valid_ids(ids_r, lengths[r : r + 1])
            phys = ax.dsl.add(ax.dsl.mul(ids_r, safe_mask, output_dtype=ax.int32), mb_use[r : r + 1], output_dtype=ax.int32)
            gather_main(main, main_scale, phys, None, r=keys_buf[128:])
            valid_all = ax.dsl.concat(v_swa, safe_mask.reshape(1, k), dim=1)
            ctx_fn(q_r, keys_buf, valid_all, sink_use, r=q_r)
            rotate(q_r, cosine[r : r + 1], sine[r : r + 1], inverse=True, r=q_r)
            ax.dsl.store(q_r.reshape(1, heads * dim), r=tmp_q[start + r : start + r + 1])
        publish(tmp_q)
        _project_woa_from_ddr(tmp_q, woa, soa, latent, core)
        publish(latent)

    _proj(latent, wob, sob, partial, "wo_b")
    return partial, next_pre, post, comb, residual_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def attention_prefill_swa256_opt(
    residual,
    incoming_pre,
    positions,
    cos,
    sin,
    swa_base,
    swa_write_dest,
    main_base,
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
    swa,
    swa_scale,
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
    mode,
    ratio,
    cap_per_seq=4096,
    valid_lengths=None,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
    carry_pool=None,
    verify_carry=None,
    tmp_q=None,
    opt_prefetch_proj=True,
    opt_proj_slab=256,
    opt_preselected=False,
    m_hc=None,
    m_base=None,
    m_gain=None,
    m_norm=None,
    mid_x_out=None,
    ffn_residual_out=None,
    ffn_next_pre=None,
    ffn_post=None,
    ffn_comb=None,
):
    """4-core T=256 SWA Prefill Attention with streaming 0.5 MiB latent_g (Peak SHARED_OCM <= 3.1 MiB)."""
    rows, _, hidden = residual.shape
    heads, dim = sink.shape[0], wkv.shape[0]
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    start, end = owner.start, owner.stop
    loc_rows = end - start
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual, incoming_pre, hc, hc_scale, base, gain, norm,
        layer_input, next_pre, post, comb, previous=previous,
    )
    publish(layer_input)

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
    _update_window_batched(raw_window, nkv, cosine, sine, swa_write_dest, owner, swa, swa_scale)
    # SSA-enforced NaN-immune DDR barrier (bar_kv) for cross-core SWA visibility
    bar_kv = ax.dsl.create_tensor((4, 16), ax.bf16, ax.MemoryType.SHARED_OCM)
    d_swa_last = value(swa_write_dest[end - 1 : end])
    kv_probe = decode_swa(
        ax.dsl.index_select(swa, d_swa_last, dim=0),
        ax.dsl.index_select(swa_scale, d_swa_last, dim=0),
    )[:, :16]
    ax.dsl.move(kv_probe, r=bar_kv[core : core + 1])
    publish(bar_kv)
    bar_kv_i32 = ax.dsl.cast(ax.dsl.cast(bar_kv, dtype=ax.fp32).reshape(1, 64), dtype=ax.int32)
    bar_kv_z = ax.dsl.mul(
        ax.dsl.sum(bar_kv_i32, dim=-1, output_dtype=ax.int32),
        scalar(0, ax.int32),
        output_dtype=ax.int32,
    ).reshape(1)

    raw_latent = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(layer_input, wqa, sqa, raw_latent, "q_latent")
    publish(raw_latent)
    rmsnorm(raw_latent[owner], value(nq), eps=1e-20, r=raw_latent[owner])
    publish(raw_latent)
    normalized_q = raw_latent

    pos_start = pos[0:1]
    swa_base_0 = ax.dsl.add(value(swa_base[0:1]), bar_kv_z, output_dtype=ax.int32)
    swa_keys, valid_hist = _decode_contiguous_swa_window(pos_start, swa_base_0, loc_rows, swa, swa_scale, dim)
    head_sink = value(sink)

    # Stream head-groups through 2 MiB q_grp + 0.5 MiB latent_g + direct WoB accumulation into partial_acc!
    group_heads = woa.shape[1] // dim  # 8
    n_groups = heads // group_heads    # 8 (replicated 64h) or 2 (TP=4 16h)
    low_rank = woa.shape[0] // n_groups  # 1024
    out_cols = token_slice(core, 4, wob.shape[0])  # 1280 cols/core
    out_w = out_cols.stop - out_cols.start
    partial_acc = ax.dsl.create_tensor((rows, out_w), ax.fp32)
    q_grp = ax.dsl.create_tensor((rows, group_heads * dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    latent_g = ax.dsl.create_tensor((rows, low_rank), ax.bf16, ax.MemoryType.SHARED_OCM)

    for g in range(n_groups):
        h_sl = slice(g * group_heads, (g + 1) * group_heads)
        _project_wqb_slice(normalized_q, wqb, sqb, q_grp, g * group_heads * dim, (g + 1) * group_heads * dim, slab=opt_proj_slab)
        publish(q_grp)
        q_view = q_grp.reshape(rows, group_heads, dim)
        q_loc = q_view[owner]
        ax.dsl.mul(q_loc, scalar(dim**-0.5), output_dtype=ax.bf16, r=q_loc)
        rotate(q_loc, cosine, sine, r=q_loc)
        _tiled_swa_causal_context(q_loc, swa_keys, valid_hist, head_sink[h_sl], q_loc, m_tile=16)
        rotate(q_loc, cosine, sine, inverse=True, r=q_loc)
        publish(q_grp)

        g_oc = token_slice(core, 4, low_rank)
        oc_global = slice(g * low_rank + g_oc.start, g * low_rank + g_oc.stop)
        linear(
            q_grp,
            woa[oc_global],
            soa[oc_global],
            "wo_a_grp",
            output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
            oc_tile_size=256,
            **hidden_projection_tiles(q_grp.shape[-1]),
            r=latent_g[:, g_oc],
        )
        publish(latent_g)

        # Accumulate this group's 1024-ch slice of 2D wob directly into partial_acc (1.0x WoB reads, 0 4MB latent!)
        k_sl = slice(g * low_rank, (g + 1) * low_rank)
        sc_sl = slice(k_sl.start // scale_group_of(sob), k_sl.stop // scale_group_of(sob))
        linear(
            latent_g,
            wob[out_cols, k_sl],
            sob[out_cols, sc_sl],
            "wo_b_grp",
            output_dtype=ax.fp32,
            oc_tile_size=256,
            ic_tile_size=512,
            output_add_assign=(g > 0),
            r=partial_acc,
        )

    if mid_x_out is not None:
        partial_ocm = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        ax.dsl.cast(partial_acc, dtype=ax.bf16, r=partial_ocm[:, out_cols])
        publish(partial_ocm)
        ffn_x = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        begin_branch(
            residual_out, next_pre, m_hc, None, m_base, m_gain, m_norm,
            ffn_x, ffn_next_pre, ffn_post, ffn_comb,
            previous=(partial_ocm, post, comb, ffn_residual_out),
        )
        publish(ffn_x)
        ax.dsl.store(ffn_x[owner], r=mid_x_out[owner])
        return mid_x_out, ffn_next_pre, ffn_post, ffn_comb, ffn_residual_out
    ax.dsl.store(ax.dsl.cast(partial_acc, dtype=ax.bf16), r=partial[:, out_cols])
    return partial, next_pre, post, comb, residual_out
