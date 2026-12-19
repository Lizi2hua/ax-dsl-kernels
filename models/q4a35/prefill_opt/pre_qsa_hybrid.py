"""Lossless N0/N1 hybrid pre_qsa_256k kernel (100% drop-in manifest.json ABI).

Combines verified pure-lossless QSA prefill wins across ALL context lengths 256..256K:
  1. Exact shipped v32 K/V/IndexK core layout (OPT_BAL_KV_IDX=0) + exact FP32 presum NMC
     (DISABLE_BF16_NMC=1) + standard OCM allocator (OPT_PREFER_OLDER_OCM=0).
  2. OPT_DEFER_IQ=1: Dense causal prefix (KV <= 2048) skips Indexer Q projection + norm + RoPE.
  3. Hybrid Indexer switched dynamically at KV > OPT_KS_THRESH (default 16384):
     - 2K < KV <= 16K: zero-barrier private query-sharded selector (`qsa_select_blocks_short_lut`)
       using hardware `ax.dsl.lut_relu_sum(shift=11)` + [65, 64] causal mask LUT.
     - KV > 16K (32K..256K): 4-core Key-Sharded Indexer (`qsa_select_blocks_key_sharded`, adapted
       from `feat/qwen38-qsa-phase1`): 4x less index-K DDR bandwidth, zero `cand_ddr` spills,
       hardware `ax.dsl.lut_relu_sum(shift=11)`, hardware `ax.dsl.topk(..., indices_only=True)`,
       and 2x128 hardware-native DAU TopK per 8K partition.
  4. Hardened compacted sparse attention (`OPT_COMPACT_PAGES=64`, `OPT_SUB_ROWS=32`,
     `OPT_COMPACT_FAST=1`, `OPT_COMPACT_UNROLL=2`) — ZERO `Possible delayed EUChunk` warnings.

Requires `axnn` with `feat/qwen38-qsa-phase1` (`ax.dsl.lut_relu_sum`, `topk(indices_only=True)`,
loop OCM spill hoisting, tiled OCM scatter; see `axnn_qsa_phase1.patch`).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("Q4_CONFIG", "35b_a3b")
os.environ.setdefault("Q38_DENSE_NVFP4_GROUPS", "")
os.environ.setdefault("Q38_DENSE_FP8_GROUPS", "gdn,qsa,hc,ple,shared,lm_head")
os.environ.setdefault("Q4_QSA_MAX_PAGES", "1024")
os.environ.setdefault("Q4_QSA_MASK_PAGES", "128")
os.environ.setdefault("DISABLE_BF16_NMC", "1")
os.environ.setdefault("OPT_COMPACT_FAST", "1")
os.environ.setdefault("OPT_COMPACT_UNROLL", "2")

NPU_DIR = Path(os.environ.get("Q4_NPU_DIR", "/data/qtang/qwen4-work/prefill_opt/npu_work"))
HERE = Path(__file__).resolve().parent
TOOLS_DIR = HERE.parent / "tools"
for _p in (
    str(HERE),
    str(TOOLS_DIR),
    str(NPU_DIR / "r31_variants"),
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
    str(NPU_DIR / "sgl-kernel-axera/python"),
    str(NPU_DIR / "ax-kernels"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault(
    "Q38_V8G_DIR",
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
)

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from pre_qsa_opt import (
    BLOCKS_PER_PAGE,
    BLOCK_TOPK,
    BRANCHES,
    HEADS_PER_CORE,
    HEAD_DIM,
    HIDDEN,
    INDEX_DIM,
    INDEX_HEADS,
    NUM_QSA_LAYERS,
    Q_HEADS,
    ROTARY_DIM,
    _active_page_count,
    _block_count,
    _gain,
    _hc_attn_ffn_fp8,
    _paged_prefill_core,
    _project_index_k_raw,
    _project_index_q,
    _qsa_weights_fp8,
    _row_shard,
    _stage,
    _stage_scalar,
    _sync_before_cf,
    _weight_names,
    bank_linear,
    hc_read_from_normed,
    hc_read_sharded_fast,
    hc_write_norm,
    qsa_paged_prefill_compacted_subgrouped,
    qsa_update_index_cache_longctx,
    rmsnorm,
    rope_impl,
    store_paged_kv,
)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def qsa_select_blocks_short_lut(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions_loc,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    window_pages=32,
    query_tile=16,
    use_lut_relu=True,
    dot_fp32=True,
):
    """Zero-barrier private query-sharded selector for short KV (2K < KV <= 16K)."""
    rows, heads, dim = index_q.shape
    assert rows == 64 and heads == INDEX_HEADS and dim == INDEX_DIM
    page_blocks = BLOCKS_PER_PAGE  # 64
    win_blocks = window_pages * page_blocks  # 2048
    d_dtype = ax.fp32 if dot_fp32 else ax.bf16

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    page_size = ax.dsl.full((1,), ax.int32, page_blocks)
    wp_s = ax.dsl.full((1,), ax.int32, window_pages)
    bk_s = ax.dsl.full((1,), ax.int32, block_topk)
    bk_m1 = ax.dsl.full((1,), ax.int32, block_topk - 1)
    relu_zero = ax.dsl.zeros((1,), d_dtype)

    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    max_page = ax.dsl.maximum(active_pages - one, zero)
    num_windows = ax.dsl.maximum(
        ax.dsl.floor(
            ax.dsl.mul(
                total_blocks + ax.dsl.full((1,), ax.int32, win_blocks - 1),
                ax.dsl.full((1,), ax.fp32, 1.0 / win_blocks),
                output_dtype=ax.fp32,
            )
        ),
        one,
    )

    visible_all = ax.dsl.minimum(positions_loc.reshape(rows, 1) + one, kv_length)
    complete_all = _block_count(visible_all, four)

    lanes = ax.dsl.from_numpy(np.arange(window_pages, dtype=np.int32))
    page_offsets = ax.dsl.from_numpy(
        (np.arange(window_pages, dtype=np.int32) * page_blocks).reshape(1, window_pages)
    )
    prefix = np.arange(page_blocks + 1)[:, None]
    col = np.arange(page_blocks)[None, :]
    masks = ax.dsl.from_numpy(np.where(col < prefix, 0.0, -1e30).astype(np.float32))
    q_lanes = ax.dsl.from_numpy(np.arange(query_tile, dtype=np.int32))
    query_rows = index_q.reshape(rows, heads * dim)
    flat_pages_cache = qsa_index_cache.reshape(-1, page_blocks * dim)

    best_scores = ax.dsl.full((rows, block_topk), ax.fp32, -1e30)
    best_ids = ax.dsl.full((rows, block_topk), ax.int32, 1 << 28)

    def win_body(win_idx, top_s, top_id):
        page0 = win_idx * wp_s
        lp = ax.dsl.minimum(page0 + lanes, max_page)
        ps = ax.dsl.index_select(layer_pages, lp, dim=0)
        keys = ax.dsl.index_select(flat_pages_cache, ps, dim=0).reshape(win_blocks, dim)
        origin = page0 * page_size
        logical = origin + page_offsets

        def tile_body(start, s_b, id_b):
            qs = start + q_lanes
            q = ax.dsl.index_select(query_rows, qs, dim=0).reshape(query_tile * heads, dim)
            comp = ax.dsl.index_select(complete_all, qs, dim=0)
            dots = ax.dsl.matmul(q, keys, transposed=True, output_dtype=d_dtype)
            if use_lut_relu:
                summed = ax.dsl.lut_relu_sum(dots.reshape(query_tile, heads, win_blocks), shift=11)
            else:
                summed = ax.dsl.sum(
                    ax.dsl.maximum(dots.reshape(query_tile, heads, win_blocks), relu_zero),
                    dim=1,
                    output_dtype=ax.fp32,
                )
            keep = ax.dsl.minimum(ax.dsl.maximum(comp - logical, zero), page_size)
            bias = ax.dsl.index_select(masks, keep.reshape(-1), dim=0).reshape(query_tile, win_blocks)
            masked = ax.dsl.add(summed, bias, output_dtype=ax.fp32)

            prev_s = ax.dsl.index_select(s_b, qs, dim=0)
            prev_i = ax.dsl.index_select(id_b, qs, dim=0)
            merged_s = ax.dsl.concat(prev_s, masked, dim=1)
            vals, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)
            is_new = ax.dsl.minimum(
                ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8
            )
            old_id = ax.dsl.gather(prev_i, ax.dsl.minimum(order, bk_m1), dim=-1)
            new_id = origin + (order - bk_s)
            chosen = ax.dsl.where(is_new, new_id, old_id)
            ax.dsl.select_scatter(vals, qs, dim=0, r=s_b)
            ax.dsl.select_scatter(chosen, qs, dim=0, r=id_b)
            return s_b, id_b

        q_var = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            q_var,
            zero,
            ax.dsl.full((1,), ax.int32, rows),
            ax.dsl.full((1,), ax.int32, query_tile),
            tile_body,
            top_s,
            top_id,
            unroll_factor=1,
        )

    w_var = ax.dsl.zeros((1,), ax.int32)
    _, best_ids = ax.dsl.range(
        w_var, zero, num_windows, one, win_body, best_scores, best_ids, unroll_factor=1
    )
    return best_ids


def qsa_select_blocks_key_sharded(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions_all,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    sub2_mode=True,
    part_topk=256,
    use_lut_relu=True,
    dot_fp32=True,
    group=16,
    batch=4,
):
    """4-core Key-Sharded QSA block selector -> returns [64, 512] S32 global block IDs.

    Each core owns 1/4 of logical KV pages (4x less index-K DDR traffic), scans 32 pages
    (2048 blocks) per trip in 8-row query tiles, keeps per-partition winners in OCM (zero
    cand_ddr spills), exchanges via SHARED_OCM 4 rows at a time, and merges with hardware
    `topk(..., indices_only=True)`.
    """
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4
    rows, heads, dim = index_q.shape
    assert rows == 64 and heads == INDEX_HEADS and dim == INDEX_DIM
    page_blocks = BLOCKS_PER_PAGE  # 64
    step = 32  # pages per partition
    width = step * page_blocks  # 2048 blocks (8K tokens)
    tile = 8
    count = group * cores  # 64 queries per outer batch (16 per core)
    own = slice(core * rows, (core + 1) * rows)

    shared_q = ax.dsl.create_tensor(
        (cores * rows, heads, dim), ax.bf16, ax.MemoryType.SHARED_OCM, name="v34_ks_iq"
    )
    ax.dsl.move(index_q, r=shared_q[own])
    axd.pub(shared_q)
    shared_q = axd.sub(shared_q)
    query = ax.dsl.create_tensor(shared_q.shape, ax.bf16, name="v34_ks_q_priv")
    ax.dsl.move(shared_q, r=query)

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    page_size = ax.dsl.full((1,), ax.int32, page_blocks)
    page_step = ax.dsl.full((1,), ax.int32, step)
    d_dtype = ax.fp32 if dot_fp32 else ax.bf16
    relu_zero = ax.dsl.zeros((1,), d_dtype)

    def ceil_div(val, divisor):
        rounded = val + ax.dsl.full((1,), ax.int32, divisor - 1)
        return ax.dsl.floor(
            ax.dsl.mul(rounded, ax.dsl.full((1,), ax.fp32, 1.0 / divisor), output_dtype=ax.fp32)
        )

    visible = ax.dsl.minimum(positions_all.reshape(cores * rows, 1) + one, kv_length)
    complete = _block_count(visible, four)
    pages = _active_page_count(kv_length)
    if sub2_mode:
        trips = ceil_div(pages, cores * step)
        span = trips * page_step
        per_part_cands = 256
    elif part_topk < block_topk:
        trips = ceil_div(pages, cores * step)
        span = trips * page_step
        per_part_cands = part_topk
    else:
        span = ceil_div(pages, cores)
        trips = ceil_div(span, step)
        per_part_cands = block_topk

    first = span * ax.dsl.full((1,), ax.int32, core)
    end = ax.dsl.minimum(first + span, pages)
    limit = ax.dsl.minimum(complete, end * page_size)
    last = ax.dsl.maximum(end - one, zero)

    lanes = ax.dsl.from_numpy(np.arange(step, dtype=np.int32))
    prefix = np.arange(page_blocks + 1)[:, None]
    col = np.arange(page_blocks)[None, :]
    masks = ax.dsl.from_numpy(np.where(col < prefix, 0.0, -1e30).astype(np.float32))
    page_offsets = ax.dsl.from_numpy(
        (np.arange(step, dtype=np.int32) * page_blocks).reshape(1, step)
    )
    sub_offsets = (
        ax.dsl.from_numpy((np.arange(2, dtype=np.int32) * 1024).reshape(1, 2, 1))
        if sub2_mode
        else None
    )

    capacity = layer_pages.shape[0]
    parts = (capacity + cores * step - 1) // (cores * step)
    offsets = ax.dsl.from_numpy(np.arange(count, dtype=np.int32) * parts)
    ranks = ax.dsl.from_numpy(np.arange(block_topk, dtype=np.int32).reshape(1, block_topk))
    flat_pages_cache = qsa_index_cache.reshape(-1, page_blocks * dim)
    sentinel_id = 1 << 28

    columns = parts * per_part_cands
    shape = (count * parts, per_part_cands)

    out_ids = ax.dsl.create_tensor((rows, block_topk), ax.int32, name="v34_ks_best_ids")

    for base in range(0, rows, group):
        def scan(part, values, ids):
            page = first + part * page_step
            physical = ax.dsl.index_select(layer_pages, ax.dsl.minimum(page + lanes, last), dim=0)
            keys = ax.dsl.index_select(flat_pages_cache, physical, dim=0).reshape(width, dim)
            origin = page * page_size
            logical = origin + page_offsets
            slots = offsets + part
            for st in range(0, count, tile):
                row0 = (st // group) * rows + base + (st % group)
                src = slice(row0, row0 + tile)
                q = query[src].reshape(tile * heads, dim)
                dots = ax.dsl.matmul(q, keys, transposed=True, output_dtype=d_dtype)
                if use_lut_relu:
                    summed = ax.dsl.lut_relu_sum(dots.reshape(tile, heads, width), shift=11)
                else:
                    summed = ax.dsl.sum(
                        ax.dsl.maximum(dots.reshape(tile, heads, width), relu_zero),
                        dim=1,
                        output_dtype=ax.fp32,
                    )
                keep = ax.dsl.minimum(ax.dsl.maximum(limit[src] - logical, zero), page_size)
                bias = ax.dsl.index_select(masks, keep.reshape(-1), dim=0).reshape(tile, width)
                masked = ax.dsl.add(summed, bias, output_dtype=ax.fp32)
                if sub2_mode:
                    sub_v, sub_ord = ax.dsl.topk(masked.reshape(tile * 2, 1024), k=128, dim=-1)
                    sc = sub_v.reshape(tile, 256)
                    chosen = (
                        origin + sub_ord.reshape(tile, 2, 128) + sub_offsets
                    ).reshape(tile, 256)
                else:
                    sc, local = ax.dsl.topk(masked, k=per_part_cands, dim=-1)
                    chosen = local + origin
                chunk = slice(st, st + tile)
                ax.dsl.select_scatter(sc, slots[chunk], dim=0, r=values)
                ax.dsl.select_scatter(chosen, slots[chunk], dim=0, r=ids)
            return values, ids

        scores, ids = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero,
            trips,
            one,
            scan,
            ax.dsl.full(shape, ax.fp32, -1e30, prefix=f"v34_ps_{base}"),
            ax.dsl.full(shape, ax.int32, sentinel_id, prefix=f"v34_pi_{base}"),
            unroll_factor=1,
        )
        scores = scores.reshape(count, columns)
        ids = ids.reshape(count, columns)

        def exchange(val, st, tag):
            packed = ax.dsl.concat(
                *(val[i * group + st : i * group + st + batch] for i in range(cores)), dim=0
            )
            shared = ax.dsl.create_tensor(
                (cores, cores, batch, columns), val.dtype, ax.MemoryType.SHARED_OCM, name=tag
            )
            ax.dsl.move(packed, r=shared[core : core + 1].reshape(cores * batch, columns))
            axd.pub(shared)
            shared = axd.sub(shared)
            return ax.dsl.concat(
                *(
                    shared[i : i + 1, core : core + 1].reshape(batch, columns)
                    for i in range(cores)
                ),
                dim=1,
            )

        for st in range(0, group, batch):
            vals = exchange(scores, st, f"v34_ex_s_{base}_{st}")
            cids = exchange(ids, st, f"v34_ex_i_{base}_{st}")
            order = ax.dsl.topk(vals, k=block_topk, dim=-1, indices_only=True)
            chosen = ax.dsl.gather(cids, order, dim=-1)
            dest = slice(base + st, base + st + batch)
            loc = slice(own.start + dest.start, own.start + dest.stop)
            valid = ax.dsl.minimum(
                ax.dsl.maximum(complete[loc] - ranks, zero), one, output_dtype=ax.uint8
            )
            chosen = ax.dsl.where(valid, chosen, ax.dsl.full((1,), ax.int32, sentinel_id))
            ax.dsl.move(chosen, r=out_ids[dest])

    return out_ids


def pre_qsa_v35_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, q_scratch, gate_scratch, **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)

    bal_kv_idx = _env_int("OPT_BAL_KV_IDX", 0)
    ks_thresh = _env_int("OPT_KS_THRESH", 16384)
    ks_sub2 = _env_int("OPT_KEY_SHARD_SUB2", 1)
    ks_lut_relu = _env_int("OPT_LUT_RELU", 1)
    idx_dot_fp32 = _env_int("OPT_IDX_DOT_FP32", 1)
    compact_pages = _env_int("OPT_COMPACT_PAGES", 64)
    sub_rows = _env_int("OPT_SUB_ROWS", 32)

    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_fp8(weights, banks, layer_index)
    qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
    start, stop = _row_shard(rows)
    per_core = stop - start  # 64

    # 1) Fast sharded HC attn read
    mixed_shared = hc_read_sharded_fast(
        res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop, tag="qsa_attn",
    )
    axd.pub(injection_attn)
    injection_attn = axd.sub(injection_attn)
    x = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(mixed_shared, r=x)

    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    q_row_start = head_start * 2 * HEAD_DIM
    q_row_stop = head_stop * 2 * HEAD_DIM
    kv_row_start = kv_head * HEAD_DIM
    kv_row_stop = kv_row_start + HEAD_DIM

    q_cos_s = _stage(q_cos)
    q_sin_s = _stage(q_sin)
    index_cos_s = _stage(index_cos)
    index_sin_s = _stage(index_sin)
    pos_s = _stage(positions)
    pages_s = _stage(pages)
    kvl_s = _stage(kv_length)
    cloc_s = _stage(cache_location)
    cbb_s = _stage(cos_block_base)
    vt_s = _stage(valid_tokens)

    ten = ax.dsl.full((1,), ax.int32, NUM_QSA_LAYERS)
    layer_pages = pages_s * ten + qsa_index
    write_slot = ax.dsl.index_select(layer_pages, cloc_s[:1], dim=0)
    write_location = ax.dsl.concat(write_slot, cloc_s[1:2], dim=0)

    # 2) Q + Gate projection (4 Q heads/core)
    q_local = bank_linear(
        x, qsa_w["w_q"][q_row_start:q_row_stop], "q38fn_qsa_q", banks=banks, oc_tile=1024,
        weight_scale=None if qsa_w.get("w_q_scale") is None else qsa_w["w_q_scale"][q_row_start:q_row_stop],
        weight_scale2=qsa_w.get("w_q_scale2"),
    ).reshape(rows, HEADS_PER_CORE, 2, HEAD_DIM)
    ax.dsl.store(
        q_local[:, :, 1:2, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        r=gate_scratch[:, head_start:head_stop, :],
    )
    q_rot = rmsnorm(
        q_local[:, :, 0:1, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        _gain(qsa_w["q_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16,
    )
    q_rot = rope_impl(q_rot, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
    ax.dsl.store(q_rot, r=q_scratch[:, head_start:head_stop, :])

    # 3) K / V / Index K cache update (default OPT_BAL_KV_IDX=0 matches shipped v32 core layout)
    qsa_cache = weights["qsa_cache"]
    qsa_index_cache = weights["qsa_index_cache"]
    qsa_raw_tail = weights["qsa_raw_tail"]
    if bal_kv_idx:
        if core in (0, 2):
            keys = bank_linear(
                x, qsa_w["w_k"][kv_row_start:kv_row_stop], "q38fn_qsa_k", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
                weight_scale2=qsa_w.get("w_k_scale2"),
            ).reshape(rows, 1, HEAD_DIM)
            keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
            keys = rope_impl(keys, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
            store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=vt_s)
        else:
            values = bank_linear(
                x, qsa_w["w_v"][kv_row_start:kv_row_stop], "q38fn_qsa_v", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
                weight_scale2=qsa_w.get("w_v_scale2"),
            ).reshape(rows, 1, HEAD_DIM)
            store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=vt_s)
            if core == 1:
                index_k_raw = _project_index_k_raw(
                    x, qsa_w["w_index_qk"], rows, banks=banks,
                    w_qk_scale=qsa_w.get("w_index_qk_scale"),
                    k_scale2=qsa_w.get("w_index_k_scale2"),
                )
                qsa_update_index_cache_longctx(
                    index_k_raw, qsa_index_cache, qsa_raw_tail, qsa_w["index_k_norm"],
                    index_cos_s, index_sin_s, cbb_s, kvl_s, vt_s, write_slot, banks=banks,
                )
    else:
        if core in (0, 2):
            keys = bank_linear(
                x, qsa_w["w_k"][kv_row_start:kv_row_stop], "q38fn_qsa_k", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
                weight_scale2=qsa_w.get("w_k_scale2"),
            ).reshape(rows, 1, HEAD_DIM)
            keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
            keys = rope_impl(keys, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
            values = bank_linear(
                x, qsa_w["w_v"][kv_row_start:kv_row_stop], "q38fn_qsa_v", banks=banks, oc_tile=256,
                weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
                weight_scale2=qsa_w.get("w_v_scale2"),
            ).reshape(rows, 1, HEAD_DIM)
            store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=vt_s)
            store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=vt_s)
        if core == 0:
            index_k_raw = _project_index_k_raw(
                x, qsa_w["w_index_qk"], rows, banks=banks,
                w_qk_scale=qsa_w.get("w_index_qk_scale"),
                k_scale2=qsa_w.get("w_index_k_scale2"),
            )
            qsa_update_index_cache_longctx(
                index_k_raw, qsa_index_cache, qsa_raw_tail, qsa_w["index_k_norm"],
                index_cos_s, index_sin_s, cbb_s, kvl_s, vt_s, write_slot, banks=banks,
            )

    x_loc = ax.dsl.create_tensor((per_core, HIDDEN), ax.bf16, name="v35_x_loc")
    ax.dsl.move(x[start:stop], r=x_loc)

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)

    sync_list = (q_scratch, gate_scratch, qsa_cache, qsa_index_cache, qsa_raw_tail)
    kvl_s = _sync_before_cf(sync_list, kvl_s)

    total_blocks = _block_count(kvl_s, four)
    active_pages = _active_page_count(kvl_s)
    sparse_sel = ax.dsl.minimum(
        ax.dsl.maximum(total_blocks - ax.dsl.full((1,), ax.int32, BLOCK_TOPK), zero), one
    )

    local_q = q_scratch[start:stop]
    local_attn = ax.dsl.create_tensor((per_core, Q_HEADS, HEAD_DIM), ax.bf16, name="v35_attn_loc_ocm")

    def rs_causal(q_in, cache_in, lp_in, pos_all_in, kvl_in, ap_in, xl_in, idx_in, out_in):
        _paged_prefill_core(
            q_in, cache_in, lp_in, pos_all_in[start:stop], kvl_in, out_in, ap_in, page_bitmap=None
        )
        return (out_in,)

    def rs_sparse(q_in, cache_in, lp_in, pos_all_in, kvl_in, ap_in, xl_in, idx_in, out_in):
        iq_in = _project_index_q(
            xl_in, qsa_w["w_index_qk"], qsa_w["index_q_norm"],
            q_cos_s[start:stop], q_sin_s[start:stop], per_core, banks=banks,
            w_qk_scale=qsa_w.get("w_index_qk_scale"),
            q_scale2=qsa_w.get("w_index_q_scale2"),
        )
        pos_loc_in = pos_all_in[start:stop]
        long_sel = ax.dsl.minimum(
            ax.dsl.maximum(kvl_in - ax.dsl.full((1,), ax.int32, ks_thresh), zero), one
        )
        bi_buf = ax.dsl.create_tensor((per_core, BLOCK_TOPK), ax.int32, name="v35_bi_buf")

        def idx_short(iq_s, idx_s, lp_s, pos_all_s, kvl_s2, b_out):
            b = qsa_select_blocks_short_lut(
                iq_s, idx_s, lp_s, pos_all_s[start:stop], kvl_s2,
                block_topk=BLOCK_TOPK, window_pages=32, query_tile=16,
                use_lut_relu=bool(ks_lut_relu), dot_fp32=bool(idx_dot_fp32),
            )
            ax.dsl.move(b, r=b_out)
            return (b_out,)

        def idx_long(iq_s, idx_s, lp_s, pos_all_s, kvl_s2, b_out):
            b = qsa_select_blocks_key_sharded(
                iq_s, idx_s, lp_s, pos_all_s, kvl_s2,
                block_topk=BLOCK_TOPK, sub2_mode=bool(ks_sub2),
                part_topk=256, use_lut_relu=bool(ks_lut_relu),
                dot_fp32=bool(idx_dot_fp32), group=16, batch=4,
            )
            ax.dsl.move(b, r=b_out)
            return (b_out,)

        (best_ids,) = ax.dsl.switch(
            long_sel, {0: idx_short, 1: idx_long}, iq_in, idx_in, lp_in, pos_all_in, kvl_in, bi_buf
        )
        qsa_paged_prefill_compacted_subgrouped(
            q_in, cache_in, lp_in, best_ids, pos_loc_in, kvl_in, out_in, ap_in,
            chunk_pages=compact_pages, sub_rows=sub_rows,
        )
        return (out_in,)

    (local_attn,) = ax.dsl.switch(
        sparse_sel, {0: rs_causal, 1: rs_sparse},
        local_q, qsa_cache, layer_pages, pos_s, kvl_s, active_pages, x_loc, qsa_index_cache, local_attn,
    )

    # 6) Gate + OC-sharded W_o (hardened with consumer-done barriers)
    local_gate = ax.dsl.sigmoid(ax.dsl.load(gate_scratch[start:stop]), output_dtype=ax.bf16)
    gated = ax.dsl.mul(
        local_attn.reshape(per_core, Q_HEADS * HEAD_DIM),
        local_gate.reshape(per_core, Q_HEADS * HEAD_DIM),
        output_dtype=ax.bf16,
    )
    oc_per_c = HIDDEN // 4
    oc_sl = slice(core * oc_per_c, (core + 1) * oc_per_c)
    wo_slice = qsa_w["w_o"][oc_sl, :]
    wos_slice = None if qsa_w.get("w_o_scale") is None else qsa_w["w_o_scale"][oc_sl, :]
    branch_shared = ax.dsl.create_tensor(
        (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v35_branch_wos"
    )
    g_sh = ax.dsl.create_tensor(
        (rows // 2, Q_HEADS * HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="v35_gsh"
    )
    gated_cur = gated
    for t_half in range(2):
        r_loc_sl = slice(t_half * (per_core // 2), (t_half + 1) * (per_core // 2))
        r_sh_sl = slice(core * (per_core // 2), (core + 1) * (per_core // 2))
        ax.dsl.move(gated_cur[r_loc_sl, :], r=g_sh[r_sh_sl, :])
        axd.pub(g_sh)
        g_sh = axd.sub(g_sh)
        g_loc = ax.dsl.create_tensor((rows // 2, Q_HEADS * HEAD_DIM), ax.bf16)
        ax.dsl.move(g_sh, r=g_loc)
        if t_half == 0:
            sync_g0 = ax.dsl.create_tensor(
                (4, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name="v35_gsh_done0"
            )
            ax.dsl.move(g_loc[0:1, 0:1], r=sync_g0[core : core + 1, :])
            axd.pub(sync_g0)
            sync_g0 = axd.sub(sync_g0)
            z_g0 = ax.dsl.clip(
                ax.dsl.sub(sync_g0[0:1, :], sync_g0[0:1, :], output_dtype=ax.bf16),
                min=0.0, max=0.0,
            )
            gated_cur = ax.dsl.add(gated, z_g0, output_dtype=ax.bf16)
        bo_t = bank_linear(
            g_loc, wo_slice, f"q38fn_qsa_o_sh{t_half}", banks=banks,
            ic_tile=512, oc_tile=512, weight_scale=wos_slice, weight_scale2=qsa_w.get("w_o_scale2"),
        )
        for c_src in range(4):
            src_sl = slice(c_src * (per_core // 2), (c_src + 1) * (per_core // 2))
            dst_r0 = c_src * per_core + t_half * (per_core // 2)
            ax.dsl.move(bo_t[src_sl, :], r=branch_shared[dst_r0 : dst_r0 + (per_core // 2), oc_sl])
    axd.pub(branch_shared)
    branch_shared = axd.sub(branch_shared)
    branch_loc = ax.dsl.create_tensor((per_core, HIDDEN), ax.bf16, name="v35_branch_loc")
    ax.dsl.move(branch_shared[start:stop], r=branch_loc)
    sync_br = ax.dsl.create_tensor((4, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name="v35_br_done")
    ax.dsl.move(branch_loc[0:1, 0:1], r=sync_br[core : core + 1, :])
    axd.pub(sync_br)
    sync_br = axd.sub(sync_br)
    z_br = ax.dsl.clip(
        ax.dsl.sub(sync_br[0:1, :], sync_br[0:1, :], output_dtype=ax.bf16), min=0.0, max=0.0
    )
    branch_for_hc = ax.dsl.add(branch_loc, z_br, output_dtype=ax.bf16)

    # 7) Fused HC attn write + FFN HC read
    normed_local = ax.dsl.create_tensor((per_core, BRANCHES, HIDDEN), ax.bf16, name="v35_ffn_norm_loc")
    normed_all = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="v35_ffn_norm_all"
    )
    hc_write_norm(
        res_in, branch_for_hc, injection_attn, hc_ffn[0], banks, res_mid,
        normed_local, normed_all, start, stop, tile=16, write_all=True,
    )
    hc_read_from_normed(
        normed_local, normed_all, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop, tag="qsa_ffn",
    )
    axd.pub(mixed_ffn)
    mixed_ffn = axd.sub(mixed_ffn)
    axd.pub(injection_ffn)
    injection_ffn = axd.sub(injection_ffn)
    return res_mid


def make_pre_qsa_hybrid_kernel(run_mode="CRUN"):
    from sgl_kernel_axera.models.kernel import create_kernel
    return create_kernel(pre_qsa_v35_value, _weight_names(), run_mode=run_mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/manifest.json"),
    )
    args = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    from build_q4a35 import make_tensor

    ax.init(chip_num=1)
    prefer_older = bool(_env_int("OPT_PREFER_OLDER_OCM", 0))
    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_qsa"]
    kernel = make_pre_qsa_hybrid_kernel(run_mode="CRUN")[4, 4]
    if hasattr(kernel, "_prefer_older_ocm"):
        kernel._prefer_older_ocm = prefer_older
        print(f"prefer_older_ocm={prefer_older}", flush=True)

    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if (
            param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and param.default is inspect.Parameter.empty
        ):
            pos_args.append(t)
        else:
            kw_args[pname] = t

    t0 = time.monotonic()
    kernel._prepare_context(pos_args, kw_args)
    kernel._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kernel.dump_compiled_axmodel(args.out)
    md5 = hashlib.md5(args.out.read_bytes()).hexdigest()
    print(f"COMPILED {args.out} ({args.out.stat().st_size} B, md5={md5}) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
