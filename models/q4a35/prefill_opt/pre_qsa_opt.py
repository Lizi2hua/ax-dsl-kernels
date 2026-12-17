"""Optimized unified long-context pre_qsa_256k kernel (exact published manifest.json ABI).

Key optimizations over shipped pre_qsa_longctx.py / qsa_longctx.py:
1. Fast sharded HC attn read (hc_read_sharded_fast: 1x w_up load + native ax.dsl.sigmoid)
   and fused HC write + FFN read (hc_write_norm + hc_read_from_normed: zero res_mid DDR reload,
   1x w_up load, native ax.dsl.sigmoid).
2. 4-core window-sharded parallel Indexer (window_start=core, window_step=4):
   - 4x less qsa_index_cache DDR traffic (16.8 MB vs 67.1 MB per call at 256K).
   - Configurable wider window_pages (default 64 = 4096 blocks -> only 2 windows/core at 128K,
     4 windows/core at 256K!) and query_tile (default 16 or 32).
   - Top-level DDR/SHOCM score/id exchange outside ax.dsl.switch (board-proven pattern from dec_loop40_256k).
3. Configurable compacted sparse attention (SUB_ROWS=64/32/16, COMPACT_PAGES=64/128) and
   optional head-parallel O_proj (4x less w_o DDR, zero q_all/local_attn DDR).
4. Native ax.dsl.sigmoid on attention output gate (replaces 4-op sigmoid_exp).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np

NPU_DIR = Path("/data/qtang/qwen4-work/prefill_opt/npu_work")
TOOLS_DIR = Path("/data/qtang/qwen4-work/ax-dsl-kernels/models/q4a35/tools")
for p in (
    str(TOOLS_DIR),
    str(NPU_DIR / "r31_variants"),
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
    str(NPU_DIR / "sgl-kernel-axera/python"),
    str(NPU_DIR / "ax-kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.config import RUN_MODE
from sgl_kernel_axera.models.kernel import create_kernel
from sgl_kernel_axera.models.qwen38_fn.layered_split import _stage_scalar
from sgl_kernel_axera.models.qwen38_fn.model import BRANCHES, HIDDEN
from sgl_kernel_axera.models.qwen38_fn.pre_qsa_longctx import (
    _hc_attn_ffn_fp8,
    _qsa_weights_fp8,
    _weight_names,
)
from sgl_kernel_axera.models.qwen38_fn.pre_qsa_v2 import _row_shard
from sgl_kernel_axera.models.qwen38_fn.qsa_longctx import (
    BLOCKS_PER_PAGE,
    BLOCK_TOPK,
    COMPRESS,
    HEADS_PER_CORE,
    HEAD_DIM,
    INDEX_DIM,
    INDEX_HEADS,
    KV_HEADS,
    NUM_QSA_LAYERS,
    PAGE_SIZE,
    Q_HEADS,
    ROTARY_DIM,
    _active_page_count,
    _block_count,
    _gain,
    _paged_prefill_core,
    _project_index_k_raw,
    _project_index_q,
    _stage,
    _sync_before_cf,
    qsa_paged_prefill_compacted,
    qsa_select_blocks_dynamic,
    qsa_update_index_cache_longctx,
)
from sgl_kernel_axera.attention.attn_utils.common import rmsnorm, rope_impl
from sgl_kernel_axera.attention.flash_attn import paged_attn_update, store_paged_kv
from sgl_kernel_axera.attention.gdn import store_row_parallel_o_proj_residual_nmc
from sgl_kernel_axera.models.qwen38_fn.ops import bank_linear

from hc_sharded import hc_read_sharded_fast
from hc_fused import hc_read_from_normed, hc_read_from_normed_private, hc_write_norm


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def qsa_select_blocks_fast(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    window_pages=32,
    query_tile=16,
    window_start=0,
    window_step=1,
    use_bf16=True,
    dot_fp32=False,
    return_scores=True,
    skip_topk=False,
):
    """Optimized multi-core windowed indexer:
    - BF16 scoring & topk (2x less OCM & TENG bandwidth; optional FP32 dot accumulation)
    - Drops positive constant scale (exact order preservation)
    - Eliminates cand_ids [qtile, W] & merged_ids [qtile, 512+W] via implicit new_id arithmetic
      + 9x smaller gather on prev_ids [qtile, 512]
    """
    rows = index_q.shape[0]
    dim = index_q.shape[-1]
    assert index_q.shape == (rows, INDEX_HEADS, dim) and dim == INDEX_DIM
    assert rows % query_tile == 0

    s_dtype = ax.bf16 if use_bf16 else ax.fp32
    d_dtype = ax.fp32 if dot_fp32 else ax.bf16
    neg_val = -60000.0 if use_bf16 else -1e30

    win_blocks = window_pages * BLOCKS_PER_PAGE
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    bk_s = ax.dsl.full((1,), ax.int32, block_topk)
    bk_m1 = ax.dsl.full((1,), ax.int32, block_topk - 1)
    wp_scalar = ax.dsl.full((1,), ax.int32, window_pages)
    wb_scalar = ax.dsl.full((1,), ax.int32, win_blocks)
    negative = ax.dsl.full((1,), s_dtype, neg_val)
    relu_zero = ax.dsl.zeros((1,), d_dtype)

    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    max_page = ax.dsl.maximum(active_pages - one, zero)
    num_windows = ax.dsl.floor(
        ax.dsl.div(
            total_blocks + ax.dsl.full((1,), ax.int32, win_blocks - 1),
            wb_scalar,
            output_dtype=ax.fp32,
            high_precision=True,
        )
    )
    num_windows = ax.dsl.maximum(num_windows, one)

    visible_all = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete_all = _block_count(visible_all, four)

    page_offsets = ax.dsl.from_numpy(np.arange(window_pages, dtype=np.int32))
    block_offsets = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32).reshape(1, win_blocks))
    q_lanes = ax.dsl.from_numpy(np.arange(query_tile, dtype=np.int32))
    query_rows = index_q.reshape(rows, INDEX_HEADS * dim)
    flat_pages_cache = qsa_index_cache.reshape(-1, BLOCKS_PER_PAGE * dim)

    sentinel_id = ax.dsl.full((rows, block_topk), ax.int32, 1 << 28)
    best_scores = ax.dsl.full((rows, block_topk), s_dtype, neg_val)

    def window_body(win_idx, top_scores, top_ids):
        logical_pages = ax.dsl.minimum(win_idx * wp_scalar + page_offsets, max_page)
        phys_slots = ax.dsl.index_select(layer_pages, logical_pages, dim=0)
        keys = ax.dsl.index_select(flat_pages_cache, phys_slots, dim=0).reshape(win_blocks, dim)
        win_base = win_idx * wb_scalar
        ids = win_base + block_offsets  # [1, win_blocks]

        def scan_tile(start, s_buf, id_buf):
            if rows == query_tile:
                query = query_rows.reshape(query_tile * INDEX_HEADS, dim)
                complete = complete_all
                prev_scores = s_buf
                prev_ids = id_buf
            else:
                queries = start + q_lanes
                query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
                complete = ax.dsl.index_select(complete_all, queries, dim=0)
                prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
                prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)

            dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=d_dtype)
            scores = ax.dsl.sum(
                ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                dim=1,
                output_dtype=s_dtype,
            )
            valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
            scores = ax.dsl.where(valid, scores, negative)

            if skip_topk:
                values = scores[:, :block_topk]
                chosen = prev_ids
            else:
                merged_scores = ax.dsl.concat(prev_scores, scores, dim=1)
                values, order = ax.dsl.topk(merged_scores, k=block_topk, dim=-1)

                # Implicit ID decode: order < 512 -> gather from prev_ids; order >= 512 -> win_base + order - 512
                is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                prev_idx = ax.dsl.minimum(order, bk_m1)
                old_id = ax.dsl.gather(prev_ids, prev_idx, dim=-1)
                new_id = win_base + (order - bk_s)
                chosen = ax.dsl.where(is_new, new_id, old_id)

            if rows == query_tile:
                return values, chosen
            ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
            ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
            return s_buf, id_buf

        if rows == query_tile:
            return scan_tile(zero, top_scores, top_ids)

        q_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            q_idx,
            zero,
            ax.dsl.full((1,), ax.int32, rows),
            ax.dsl.full((1,), ax.int32, query_tile),
            scan_tile,
            top_scores,
            top_ids,
            unroll_factor=1,
        )

    w_idx = ax.dsl.zeros((1,), ax.int32)
    w_start = zero if window_start == 0 else ax.dsl.minimum(
        ax.dsl.full((1,), ax.int32, window_start), num_windows
    )
    w_step = one if window_step == 1 else ax.dsl.full((1,), ax.int32, window_step)
    final_scores, best_ids = ax.dsl.range(
        w_idx,
        w_start,
        num_windows,
        w_step,
        window_body,
        best_scores,
        sentinel_id,
        unroll_factor=1,
    )
    if return_scores:
        return final_scores, best_ids
    return best_ids


def qsa_select_blocks_collect(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    window_pages=32,
    sub_windows=2,
    group_windows=8,
    query_tile=16,
    window_start=0,
    window_step=1,
    cand_ddr=False,
    no_transpose=False,
    dot_fp32=False,
    return_scores=False,
):
    """Super-window batched DAU MAX_K=128 collector indexer (for KV > 16K).

    Collects sub_windows * sub_k (=256) winners per 8K-token window via a SINGLE
    hardware-native DAU TopK(k=128, ZERO _mask_topk copies!), buffers across
    `group_windows` (4 or 8) windows (= 32K or 64K tokens), and runs k=512 merge
    ONLY ONCE per super-window (only 2 merges at 128K, 4 merges at 256K vs 29 in shipped!).
    """
    rows = index_q.shape[0]
    dim = index_q.shape[-1]
    assert index_q.shape == (rows, INDEX_HEADS, dim) and dim == INDEX_DIM
    assert rows % query_tile == 0
    win_blocks = window_pages * BLOCKS_PER_PAGE      # 2048
    assert win_blocks % sub_windows == 0
    sub_blocks = win_blocks // sub_windows           # 1024 (4K tokens)
    sub_k = 128                                      # DAU MAX_K = 128 -> 512 tokens per 4K chunk!
    win_cands = sub_windows * sub_k                  # 256 candidates per 8K window
    grp_cands = group_windows * win_cands            # 1024 (g=4) or 2048 (g=8)

    d_dtype = ax.fp32 if dot_fp32 else ax.bf16
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    gw_s = ax.dsl.full((1,), ax.int32, group_windows)
    rows_s = ax.dsl.full((1,), ax.int32, rows)
    bk_s = ax.dsl.full((1,), ax.int32, block_topk)
    bk_m1 = ax.dsl.full((1,), ax.int32, block_topk - 1)
    gc_m1 = ax.dsl.full((1,), ax.int32, grp_cands - 1)
    wp_scalar = ax.dsl.full((1,), ax.int32, window_pages)
    wb_scalar = ax.dsl.full((1,), ax.int32, win_blocks)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    sentinel_s = ax.dsl.full((1,), ax.int32, 1 << 28)
    relu_zero = ax.dsl.zeros((1,), d_dtype)

    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    max_page = ax.dsl.maximum(active_pages - one, zero)
    num_windows = ax.dsl.floor(
        ax.dsl.div(
            total_blocks + ax.dsl.full((1,), ax.int32, win_blocks - 1),
            wb_scalar,
            output_dtype=ax.fp32,
            high_precision=True,
        )
    )
    num_windows = ax.dsl.maximum(num_windows, one)

    if window_step == 1:
        my_windows = num_windows
        w_start_s = zero
        w_step_s = one
    else:
        w_start_s = ax.dsl.full((1,), ax.int32, window_start)
        w_step_s = ax.dsl.full((1,), ax.int32, window_step)
        num_adj = ax.dsl.maximum(
            num_windows + ax.dsl.full((1,), ax.int32, window_step - 1 - window_start), zero
        )
        my_windows = ax.dsl.floor(
            ax.dsl.div(num_adj, w_step_s, output_dtype=ax.fp32, high_precision=True)
        )

    visible_all = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete_all = _block_count(visible_all, four)

    page_offsets = ax.dsl.from_numpy(np.arange(window_pages, dtype=np.int32))
    block_offsets = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32).reshape(1, win_blocks))
    sub_offsets = ax.dsl.from_numpy(
        (np.arange(sub_windows, dtype=np.int32) * sub_blocks).reshape(1, sub_windows, 1)
    )
    q_lanes = ax.dsl.from_numpy(np.arange(query_tile, dtype=np.int32))
    query_rows = index_q.reshape(rows, INDEX_HEADS * dim)
    flat_pages_cache = qsa_index_cache.reshape(-1, BLOCKS_PER_PAGE * dim)

    best_scores = ax.dsl.full((rows, block_topk), ax.fp32, -1e30)
    best_ids = ax.dsl.full((rows, block_topk), ax.int32, 1 << 28)

    if cand_ddr:
        cand_s_ddr = ax.dsl.create_tensor(
            (group_windows * rows, win_cands), ax.fp32, ax.MemoryType.DDR, name="opt_collect_cs_ddr"
        )
        cand_id_ddr = ax.dsl.create_tensor(
            (group_windows * rows, win_cands), ax.int32, ax.MemoryType.DDR, name="opt_collect_cid_ddr"
        )

    def super_window_body(sw_base, top_scores, top_ids):
        if cand_ddr:
            cand_s_buf, cand_id_buf = cand_s_ddr, cand_id_ddr
        else:
            cand_s_buf = ax.dsl.full((group_windows * rows, win_cands), ax.fp32, -1e30)
            cand_id_buf = ax.dsl.full((group_windows * rows, win_cands), ax.int32, 1 << 28)

        def collect_win(k_off, cs_b, cid_b):
            win_idx = sw_base + k_off if window_step == 1 else (sw_base + k_off) * w_step_s + w_start_s
            lp = ax.dsl.minimum(win_idx * wp_scalar + page_offsets, max_page)
            ps = ax.dsl.index_select(layer_pages, lp, dim=0)
            keys = ax.dsl.index_select(flat_pages_cache, ps, dim=0).reshape(win_blocks, dim)
            win_base = win_idx * wb_scalar
            ids = win_base + block_offsets

            def collect_tile(start, cs_t, cid_t):
                queries = start + q_lanes
                query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
                complete = ax.dsl.index_select(complete_all, queries, dim=0)
                dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=d_dtype)
                scores = ax.dsl.sum(
                    ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                    dim=1,
                    output_dtype=ax.fp32,
                )
                valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
                scores = ax.dsl.where(valid, scores, negative)

                # Single-pass hardware DAU TopK(k=128, ZERO _mask_topk copies!)
                sub_v, sub_ord = ax.dsl.topk(
                    scores.reshape(query_tile * sub_windows, sub_blocks), k=sub_k, dim=-1
                )
                w_sc = sub_v.reshape(query_tile, win_cands)
                w_id = (
                    win_base + sub_ord.reshape(query_tile, sub_windows, sub_k) + sub_offsets
                ).reshape(query_tile, win_cands)

                dst_rows = k_off * rows_s + queries
                ax.dsl.select_scatter(w_sc, dst_rows, dim=0, r=cs_t)
                ax.dsl.select_scatter(w_id, dst_rows, dim=0, r=cid_t)
                return cs_t, cid_t

            qc_idx = ax.dsl.zeros((1,), ax.int32)
            return ax.dsl.range(
                qc_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
                collect_tile, cs_b, cid_b, unroll_factor=1,
            )

        k_lim = ax.dsl.minimum(gw_s, my_windows - sw_base)
        k_idx = ax.dsl.zeros((1,), ax.int32)
        cand_s_buf, cand_id_buf = ax.dsl.range(
            k_idx, zero, k_lim, one, collect_win, cand_s_buf, cand_id_buf,
            unroll_factor=_env_int("OPT_COLLECT_UNROLL", 1),
        )

        if cand_ddr or no_transpose:
            # Zero-transpose per-tile gather (eliminates 1-2 MB OCM transpose buffers!)
            k_valids = [
                ax.dsl.minimum(ax.dsl.maximum(k_lim - ax.dsl.full((1,), ax.int32, kg), zero), one, output_dtype=ax.uint8)
                for kg in range(group_windows)
            ] if cand_ddr else None

            def merge_tile(start, s_buf, id_buf):
                queries = start + q_lanes
                prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
                prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)
                sc_parts = [prev_scores]
                id_parts = []
                for kg in range(group_windows):
                    k_rows = queries if kg == 0 else queries + ax.dsl.full((1,), ax.int32, kg * rows)
                    sc_k = ax.dsl.index_select(cand_s_buf, k_rows, dim=0)
                    id_k = ax.dsl.index_select(cand_id_buf, k_rows, dim=0)
                    if cand_ddr:
                        sc_k = ax.dsl.where(k_valids[kg], sc_k, negative)
                        id_k = ax.dsl.where(k_valids[kg], id_k, sentinel_s)
                    sc_parts.append(sc_k)
                    id_parts.append(id_k)

                merged_s = ax.dsl.concat(*sc_parts, dim=1)
                new_ids = ax.dsl.concat(*id_parts, dim=1)
                values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)

                is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                prev_idx = ax.dsl.minimum(order, bk_m1)
                new_idx = ax.dsl.minimum(ax.dsl.maximum(order - bk_s, zero), gc_m1)
                old_id = ax.dsl.gather(prev_ids, prev_idx, dim=-1)
                new_id = ax.dsl.gather(new_ids, new_idx, dim=-1)
                chosen = ax.dsl.where(is_new, new_id, old_id)

                ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
                ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
                return s_buf, id_buf
        else:
            # Transpose [group_windows, rows, win_cands] -> [rows, group_windows * win_cands]
            grp_s = ax.dsl.transpose(
                cand_s_buf.reshape(group_windows, rows, win_cands), perm=(1, 0, 2)
            ).reshape(rows, grp_cands)
            grp_id = ax.dsl.transpose(
                cand_id_buf.reshape(group_windows, rows, win_cands), perm=(1, 0, 2)
            ).reshape(rows, grp_cands)

            # Merge ONCE per super-window!
            def merge_tile(start, s_buf, id_buf):
                queries = start + q_lanes
                prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
                prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)
                new_scores = ax.dsl.index_select(grp_s, queries, dim=0)
                new_ids = ax.dsl.index_select(grp_id, queries, dim=0)

                merged_s = ax.dsl.concat(prev_scores, new_scores, dim=1)
                values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)

                is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                prev_idx = ax.dsl.minimum(order, bk_m1)
                new_idx = ax.dsl.minimum(ax.dsl.maximum(order - bk_s, zero), gc_m1)
                old_id = ax.dsl.gather(prev_ids, prev_idx, dim=-1)
                new_id = ax.dsl.gather(new_ids, new_idx, dim=-1)
                chosen = ax.dsl.where(is_new, new_id, old_id)

                ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
                ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
                return s_buf, id_buf

        qm_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            qm_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
            merge_tile, top_scores, top_ids, unroll_factor=1,
        )

    sw_idx = ax.dsl.zeros((1,), ax.int32)
    final_scores, best_ids = ax.dsl.range(
        sw_idx, zero, my_windows, gw_s, super_window_body, best_scores, best_ids, unroll_factor=1,
    )
    if return_scores:
        return final_scores, best_ids
    return best_ids


def qsa_select_blocks_hier128(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    window_pages=64,
    sub_windows=4,
    query_tile=16,
    dot_fp32=False,
    single_loop=False,
):
    """Hardware-native DAU MAX_K=128 hierarchical windowed indexer.

    AX8860 DAU TopK supports k <= 128 natively in a single pass with zero _mask_topk
    copies, whereas k=512 requires 4 sequential passes + 3 full-matrix mask copies.
    For win_pages=64 (4096 blocks = 16K tokens, 4 sub-windows of 1024 blocks = 4K tokens):
      - Window 0 (first 16K tokens / sinks) & last window (most recent 16K tokens):
        100% exact k=512 (zero approximation for all KV <= 32K, sinks, and recent context!).
      - Middle windows (1 .. num_windows-2):
        1) Single-pass native DAU topk([qtile * sub_windows, win_blocks // sub_windows], k=512//sub_windows)
           (k=128 for sub_windows=4 -> preserves up to 512 tokens per 4K chunk with ZERO _mask_topk!).
        2) Compact merge topk([qtile, 512 + 512 = 1024], k=512) (4.5x smaller than 4608!).
    """
    rows = index_q.shape[0]
    dim = index_q.shape[-1]
    assert index_q.shape == (rows, INDEX_HEADS, dim) and dim == INDEX_DIM
    assert rows % query_tile == 0
    win_blocks = window_pages * BLOCKS_PER_PAGE
    assert win_blocks % sub_windows == 0 and block_topk % sub_windows == 0
    sub_blocks = win_blocks // sub_windows       # e.g. 1024 (4K tokens)
    sub_k = block_topk // sub_windows            # e.g. 128 (<= DAU MAX_K=128!)
    assert sub_k <= 128

    d_dtype = ax.fp32 if dot_fp32 else ax.bf16
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    bk_s = ax.dsl.full((1,), ax.int32, block_topk)
    bk_m1 = ax.dsl.full((1,), ax.int32, block_topk - 1)
    wp_scalar = ax.dsl.full((1,), ax.int32, window_pages)
    wb_scalar = ax.dsl.full((1,), ax.int32, win_blocks)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    relu_zero = ax.dsl.zeros((1,), d_dtype)

    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    max_page = ax.dsl.maximum(active_pages - one, zero)
    num_windows = ax.dsl.floor(
        ax.dsl.div(
            total_blocks + ax.dsl.full((1,), ax.int32, win_blocks - 1),
            wb_scalar,
            output_dtype=ax.fp32,
            high_precision=True,
        )
    )
    num_windows = ax.dsl.maximum(num_windows, one)

    visible_all = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete_all = _block_count(visible_all, four)

    page_offsets = ax.dsl.from_numpy(np.arange(window_pages, dtype=np.int32))
    block_offsets = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32).reshape(1, win_blocks))
    sub_offsets = ax.dsl.from_numpy(
        (np.arange(sub_windows, dtype=np.int32) * sub_blocks).reshape(1, sub_windows, 1)
    )
    q_lanes = ax.dsl.from_numpy(np.arange(query_tile, dtype=np.int32))
    query_rows = index_q.reshape(rows, INDEX_HEADS * dim)
    flat_pages_cache = qsa_index_cache.reshape(-1, BLOCKS_PER_PAGE * dim)

    best_scores = ax.dsl.full((rows, block_topk), ax.fp32, -1e30)
    best_ids = ax.dsl.full((rows, block_topk), ax.int32, 1 << 28)

    # Helper to load window keys
    def load_win_keys(win_idx):
        lp = ax.dsl.minimum(win_idx * wp_scalar + page_offsets, max_page)
        ps = ax.dsl.index_select(layer_pages, lp, dim=0)
        return ax.dsl.index_select(flat_pages_cache, ps, dim=0).reshape(win_blocks, dim)

    if single_loop:
        # Lean single-loop hier128: ONE window_body across all windows 0..num_windows-1 (ZERO OCM spill!).
        # Note: for kv <= win_blocks*4, exact topk runs only when kv <= 16384; caller switches or
        # when single_loop=True we still run sub_windows topk (exact for >= 4 sub-windows).
        def all_window_body(win_idx, top_scores, top_ids):
            keys = load_win_keys(win_idx)
            win_base = win_idx * wb_scalar
            ids = win_base + block_offsets

            def all_tile(start, s_buf, id_buf):
                queries = start + q_lanes
                query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
                complete = ax.dsl.index_select(complete_all, queries, dim=0)
                prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
                prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)

                dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=d_dtype)
                scores = ax.dsl.sum(
                    ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                    dim=1,
                    output_dtype=ax.fp32,
                )
                valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
                scores = ax.dsl.where(valid, scores, negative)

                sub_v, sub_ord = ax.dsl.topk(
                    scores.reshape(query_tile * sub_windows, sub_blocks), k=sub_k, dim=-1
                )
                cand_s = sub_v.reshape(query_tile, block_topk)
                cand_ids = (
                    win_base + sub_ord.reshape(query_tile, sub_windows, sub_k) + sub_offsets
                ).reshape(query_tile, block_topk)

                merged_s = ax.dsl.concat(prev_scores, cand_s, dim=1)
                values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)

                is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                prev_idx = ax.dsl.minimum(order, bk_m1)
                new_idx = ax.dsl.minimum(ax.dsl.maximum(order - bk_s, zero), bk_m1)
                old_id = ax.dsl.gather(prev_ids, prev_idx, dim=-1)
                new_id = ax.dsl.gather(cand_ids, new_idx, dim=-1)
                chosen = ax.dsl.where(is_new, new_id, old_id)

                ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
                ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
                return s_buf, id_buf

            qa_idx = ax.dsl.zeros((1,), ax.int32)
            return ax.dsl.range(
                qa_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
                all_tile, top_scores, top_ids, unroll_factor=1,
            )

        wa_idx = ax.dsl.zeros((1,), ax.int32)
        _, best_ids = ax.dsl.range(
            wa_idx, zero, num_windows, one, all_window_body, best_scores, best_ids, unroll_factor=1,
        )
        return best_ids

    # --- Pass 0: Window 0 (first 16K tokens / sinks) — 100% EXACT direct topk(win_blocks, 512) ---
    keys0 = load_win_keys(zero)

    def init_tile(start, s_buf, id_buf):
        queries = start + q_lanes
        query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
        complete = ax.dsl.index_select(complete_all, queries, dim=0)
        dots = ax.dsl.matmul(query, keys0, transposed=True, output_dtype=d_dtype)
        scores = ax.dsl.sum(
            ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
            dim=1,
            output_dtype=ax.fp32,
        )
        valid = ax.dsl.minimum(ax.dsl.maximum(complete - block_offsets, zero), one, output_dtype=ax.uint8)
        scores = ax.dsl.where(valid, scores, negative)
        values, order = ax.dsl.topk(scores, k=block_topk, dim=-1)
        ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
        ax.dsl.select_scatter(order, queries, dim=0, r=id_buf)
        return s_buf, id_buf

    q0_idx = ax.dsl.zeros((1,), ax.int32)
    best_scores, best_ids = ax.dsl.range(
        q0_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
        init_tile, best_scores, best_ids, unroll_factor=1,
    )

    # --- Pass 1: Middle windows [1 .. num_windows - 2] — fast native DAU k=128 + compact merge ---
    last_win = ax.dsl.maximum(num_windows - one, one)  # if num_windows <= 2, range(1, 1) runs 0 times!

    def mid_window_body(win_idx, top_scores, top_ids):
        keys = load_win_keys(win_idx)
        win_base = win_idx * wb_scalar
        ids = win_base + block_offsets

        def mid_tile(start, s_buf, id_buf):
            queries = start + q_lanes
            query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
            complete = ax.dsl.index_select(complete_all, queries, dim=0)
            prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
            prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)

            dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=d_dtype)
            scores = ax.dsl.sum(
                ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                dim=1,
                output_dtype=ax.fp32,
            )
            valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
            scores = ax.dsl.where(valid, scores, negative)

            # Single-pass hardware DAU TopK(k=sub_k <= 128, ZERO _mask_topk copies!)
            sub_v, sub_ord = ax.dsl.topk(
                scores.reshape(query_tile * sub_windows, sub_blocks), k=sub_k, dim=-1
            )
            cand_s = sub_v.reshape(query_tile, block_topk)
            cand_ids = (
                win_base + sub_ord.reshape(query_tile, sub_windows, sub_k) + sub_offsets
            ).reshape(query_tile, block_topk)

            # Compact merge topk([qtile, 1024], k=512) (4.5x smaller than 4608!)
            merged_s = ax.dsl.concat(prev_scores, cand_s, dim=1)
            values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)

            is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
            prev_idx = ax.dsl.minimum(order, bk_m1)
            new_idx = ax.dsl.minimum(ax.dsl.maximum(order - bk_s, zero), bk_m1)
            old_id = ax.dsl.gather(prev_ids, prev_idx, dim=-1)
            new_id = ax.dsl.gather(cand_ids, new_idx, dim=-1)
            chosen = ax.dsl.where(is_new, new_id, old_id)

            ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
            ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
            return s_buf, id_buf

        qm_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            qm_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
            mid_tile, top_scores, top_ids, unroll_factor=1,
        )

    w_idx = ax.dsl.zeros((1,), ax.int32)
    best_scores, best_ids = ax.dsl.range(
        w_idx, one, last_win, one, mid_window_body, best_scores, best_ids, unroll_factor=1,
    )

    # --- Pass 2: Last window (most recent 16K tokens, only when num_windows >= 2) — 100% EXACT k=512 ---
    def last_window_body(win_idx, top_scores, top_ids):
        keys = load_win_keys(win_idx)
        win_base = win_idx * wb_scalar
        ids = win_base + block_offsets

        def last_tile(start, s_buf, id_buf):
            queries = start + q_lanes
            query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
            complete = ax.dsl.index_select(complete_all, queries, dim=0)
            prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
            prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)

            dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=d_dtype)
            scores = ax.dsl.sum(
                ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                dim=1,
                output_dtype=ax.fp32,
            )
            valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
            scores = ax.dsl.where(valid, scores, negative)

            merged_s = ax.dsl.concat(prev_scores, scores, dim=1)
            values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)
            is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
            prev_idx = ax.dsl.minimum(order, bk_m1)
            old_id = ax.dsl.gather(prev_ids, prev_idx, dim=-1)
            chosen = ax.dsl.where(is_new, win_base + (order - bk_s), old_id)

            ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
            ax.dsl.select_scatter(chosen, queries, dim=0, r=id_buf)
            return s_buf, id_buf

        ql_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            ql_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
            last_tile, top_scores, top_ids, unroll_factor=1,
        )

    wl_idx = ax.dsl.zeros((1,), ax.int32)
    _, best_ids = ax.dsl.range(
        wl_idx, last_win, num_windows, one, last_window_body, best_scores, best_ids, unroll_factor=1,
    )
    return best_ids


def qsa_select_blocks_pruned(
    index_q,
    qsa_index_cache,
    layer_pages,
    positions,
    kv_length,
    *,
    block_topk=BLOCK_TOPK,
    window_pages=32,
    query_tile=16,
    prune_tile=256,
    dot_fp32=False,
    hybrid_switch=True,
):
    """Exact running-threshold pruned windowed indexer (100% mathematically exact!).

    1. Keeps scores/prev_scores in FP32 so AX8860 DAU TopK runs natively without AxCast.
    2. Scans Window 0 first (sinks, direct topk(W, 512) without prev_scores concat),
       then remaining windows in REVERSE order (most recent first!) so tau = min(prev_scores)
       immediately reaches near-final threshold.
    3. For every subsequent window, filters columns with exact (scores > tau) -> nonzero ->
       dynamic range(0, n_act, prune_tile) merging into topk(512 + prune_tile, 512).
       When n_act == 0, skips DAU TopK completely (0.00 ms!).
    """
    rows = index_q.shape[0]
    dim = index_q.shape[-1]
    assert index_q.shape == (rows, INDEX_HEADS, dim) and dim == INDEX_DIM
    assert rows % query_tile == 0

    d_dtype = ax.fp32 if dot_fp32 else ax.bf16
    win_blocks = window_pages * BLOCKS_PER_PAGE
    assert win_blocks >= block_topk

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    bk_s = ax.dsl.full((1,), ax.int32, block_topk)
    bk_m1 = ax.dsl.full((1,), ax.int32, block_topk - 1)
    pt_s = ax.dsl.full((1,), ax.int32, prune_tile)
    pt_m1 = ax.dsl.full((1,), ax.int32, prune_tile - 1)
    wp_scalar = ax.dsl.full((1,), ax.int32, window_pages)
    wb_scalar = ax.dsl.full((1,), ax.int32, win_blocks)
    negative = ax.dsl.full((1,), ax.fp32, -1e30)
    zero_fp32 = ax.dsl.zeros((1,), ax.fp32)
    one_fp32 = ax.dsl.full((1,), ax.fp32, 1.0)
    relu_zero = ax.dsl.zeros((1,), d_dtype)
    nz_pad = ax.dsl.zeros((32,), ax.int32)

    total_blocks = _block_count(kv_length, four)
    active_pages = _active_page_count(kv_length)
    max_page = ax.dsl.maximum(active_pages - one, zero)
    num_windows = ax.dsl.floor(
        ax.dsl.div(
            total_blocks + ax.dsl.full((1,), ax.int32, win_blocks - 1),
            wb_scalar,
            output_dtype=ax.fp32,
            high_precision=True,
        )
    )
    num_windows = ax.dsl.maximum(num_windows, one)

    visible_all = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete_all = _block_count(visible_all, four)

    page_offsets = ax.dsl.from_numpy(np.arange(window_pages, dtype=np.int32))
    block_offsets = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32).reshape(1, win_blocks))
    q_lanes = ax.dsl.from_numpy(np.arange(query_tile, dtype=np.int32))
    pt_lanes = ax.dsl.from_numpy(np.arange(prune_tile, dtype=np.int32))
    query_rows = index_q.reshape(rows, INDEX_HEADS * dim)
    flat_pages_cache = qsa_index_cache.reshape(-1, BLOCKS_PER_PAGE * dim)

    best_scores = ax.dsl.full((rows, block_topk), ax.fp32, -1e30)
    best_ids = ax.dsl.full((rows, block_topk), ax.int32, 1 << 28)

    # --- Pass 0: Window 0 (attention sinks, direct topk(win_blocks, 512) without prev_scores) ---
    lp0 = ax.dsl.minimum(page_offsets, max_page)
    ps0 = ax.dsl.index_select(layer_pages, lp0, dim=0)
    keys0 = ax.dsl.index_select(flat_pages_cache, ps0, dim=0).reshape(win_blocks, dim)

    def init_tile(start, s_buf, id_buf):
        queries = start + q_lanes
        query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
        complete = ax.dsl.index_select(complete_all, queries, dim=0)
        dots = ax.dsl.matmul(query, keys0, transposed=True, output_dtype=d_dtype)
        scores = ax.dsl.sum(
            ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
            dim=1,
            output_dtype=ax.fp32,
        )
        valid = ax.dsl.minimum(ax.dsl.maximum(complete - block_offsets, zero), one, output_dtype=ax.uint8)
        scores = ax.dsl.where(valid, scores, negative)
        values, order = ax.dsl.topk(scores, k=block_topk, dim=-1)
        ax.dsl.select_scatter(values, queries, dim=0, r=s_buf)
        ax.dsl.select_scatter(order, queries, dim=0, r=id_buf)
        return s_buf, id_buf

    q0_idx = ax.dsl.zeros((1,), ax.int32)
    best_scores, best_ids = ax.dsl.range(
        q0_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
        init_tile, best_scores, best_ids, unroll_factor=1,
    )

    # --- Pass 1..num_windows-1: REVERSE order (most recent first!) with exact threshold pruning ---
    def window_body(step_idx, top_scores, top_ids):
        win_idx = num_windows - step_idx
        logical_pages = ax.dsl.minimum(win_idx * wp_scalar + page_offsets, max_page)
        phys_slots = ax.dsl.index_select(layer_pages, logical_pages, dim=0)
        keys = ax.dsl.index_select(flat_pages_cache, phys_slots, dim=0).reshape(win_blocks, dim)
        win_base = win_idx * wb_scalar
        ids = win_base + block_offsets

        def scan_tile(start, s_buf, id_buf):
            queries = start + q_lanes
            query = ax.dsl.index_select(query_rows, queries, dim=0).reshape(query_tile * INDEX_HEADS, dim)
            complete = ax.dsl.index_select(complete_all, queries, dim=0)
            prev_scores = ax.dsl.index_select(s_buf, queries, dim=0)
            prev_ids = ax.dsl.index_select(id_buf, queries, dim=0)

            dots = ax.dsl.matmul(query, keys, transposed=True, output_dtype=d_dtype)
            scores = ax.dsl.sum(
                ax.dsl.maximum(dots.reshape(query_tile, INDEX_HEADS, win_blocks), relu_zero),
                dim=1,
                output_dtype=ax.fp32,
            )
            valid = ax.dsl.minimum(ax.dsl.maximum(complete - ids, zero), one, output_dtype=ax.uint8)
            scores = ax.dsl.where(valid, scores, negative)

            # Exact running 512-th score threshold per row: only columns with scores > tau can enter top-512!
            tau = ax.dsl.min(prev_scores, dim=-1, keepdim=True)
            diff_pos = ax.dsl.minimum(
                ax.dsl.maximum(ax.dsl.sub(scores, tau, output_dtype=ax.fp32), zero_fp32),
                one_fp32,
            )
            above = ax.dsl.ceil(diff_pos)  # [qtile, win_blocks] INT32 in {0, 1}
            col_hits = ax.dsl.sum(above, dim=0, output_dtype=ax.int32)
            active_cols, n_act_u = ax.dsl.nonzero(ax.dsl.concat(col_hits, nz_pad, dim=0))
            n_act = ax.dsl.cast(n_act_u.reshape(1), dtype=ax.int32)
            max_act = ax.dsl.maximum(n_act - one, zero)

            if hybrid_switch:
                # 3-way exact dispatch:
                #   sel=0 (n_act == 0):           skip topk completely (0.00 ms!)
                #   sel=1 (1 <= n_act <= pt):     1 fast topk(512 + pt, 512) (3.3x smaller!)
                #   sel=2 (n_act > pt):           1 full topk(512 + W, 512) (zero worst-case regression!)
                has_any = ax.dsl.minimum(ax.dsl.maximum(n_act, zero), one)
                is_dense = ax.dsl.minimum(ax.dsl.maximum(n_act - pt_s, zero), one)
                mode_sel = has_any + is_dense  # 0, 1, or 2

                def mode_skip(sc_m, ac_m, na_m, ma_m, wb_m, p_sc, p_id):
                    ax.dsl.add(p_sc, zero_fp32, r=p_sc)
                    ax.dsl.add(p_id, zero, r=p_id)
                    return p_sc, p_id

                def mode_sparse(sc_m, ac_m, na_m, ma_m, wb_m, p_sc, p_id):
                    t_valid = ax.dsl.minimum(ax.dsl.maximum(na_m - pt_lanes, zero), one, output_dtype=ax.uint8)
                    safe_t = ax.dsl.minimum(pt_lanes, ma_m)
                    cols = ax.dsl.index_select(ac_m, safe_t, dim=0)
                    cols_2d = ax.dsl.expand(cols.reshape(1, prune_tile), shape=(query_tile, prune_tile))
                    cand_s = ax.dsl.gather(sc_m, cols_2d, dim=-1)
                    cand_s = ax.dsl.where(t_valid.reshape(1, prune_tile), cand_s, negative)
                    merged_s = ax.dsl.concat(p_sc, cand_s, dim=1)
                    values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)
                    is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                    prev_idx = ax.dsl.minimum(order, bk_m1)
                    old_id = ax.dsl.gather(p_id, prev_idx, dim=-1)
                    new_slot = ax.dsl.minimum(ax.dsl.maximum(order - bk_s, zero), pt_m1)
                    new_col = ax.dsl.gather(cols_2d, new_slot, dim=-1)
                    chosen = ax.dsl.where(is_new, wb_m + new_col, old_id)
                    ax.dsl.move(values, r=p_sc)
                    ax.dsl.move(chosen, r=p_id)
                    return p_sc, p_id

                def mode_full(sc_m, ac_m, na_m, ma_m, wb_m, p_sc, p_id):
                    merged_s = ax.dsl.concat(p_sc, sc_m, dim=1)
                    values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)
                    is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                    prev_idx = ax.dsl.minimum(order, bk_m1)
                    old_id = ax.dsl.gather(p_id, prev_idx, dim=-1)
                    chosen = ax.dsl.where(is_new, wb_m + (order - bk_s), old_id)
                    ax.dsl.move(values, r=p_sc)
                    ax.dsl.move(chosen, r=p_id)
                    return p_sc, p_id

                final_v, final_id = ax.dsl.switch(
                    mode_sel,
                    {0: mode_skip, 1: mode_sparse, 2: mode_full},
                    scores, active_cols, n_act, max_act, win_base, prev_scores, prev_ids,
                )
            else:
                def prune_body(p_pos0, p_sc, p_id):
                    t_pos = p_pos0 + pt_lanes
                    t_valid = ax.dsl.minimum(ax.dsl.maximum(n_act - t_pos, zero), one, output_dtype=ax.uint8)
                    safe_t = ax.dsl.minimum(t_pos, max_act)
                    cols = ax.dsl.index_select(active_cols, safe_t, dim=0)  # [prune_tile]
                    cols_2d = ax.dsl.expand(cols.reshape(1, prune_tile), shape=(query_tile, prune_tile))
                    cand_s = ax.dsl.gather(scores, cols_2d, dim=-1)
                    cand_s = ax.dsl.where(t_valid.reshape(1, prune_tile), cand_s, negative)

                    merged_s = ax.dsl.concat(p_sc, cand_s, dim=1)  # [qtile, 512 + prune_tile] FP32
                    values, order = ax.dsl.topk(merged_s, k=block_topk, dim=-1)

                    is_new = ax.dsl.minimum(ax.dsl.maximum(order - bk_s + one, zero), one, output_dtype=ax.uint8)
                    prev_idx = ax.dsl.minimum(order, bk_m1)
                    old_id = ax.dsl.gather(p_id, prev_idx, dim=-1)
                    new_slot = ax.dsl.minimum(ax.dsl.maximum(order - bk_s, zero), pt_m1)
                    new_col = ax.dsl.gather(cols_2d, new_slot, dim=-1)
                    new_id = win_base + new_col
                    chosen = ax.dsl.where(is_new, new_id, old_id)
                    return values, chosen

                p_idx = ax.dsl.zeros((1,), ax.int32)
                final_v, final_id = ax.dsl.range(
                    p_idx, zero, n_act, pt_s, prune_body, prev_scores, prev_ids, unroll_factor=1,
                )
            ax.dsl.select_scatter(final_v, queries, dim=0, r=s_buf)
            ax.dsl.select_scatter(final_id, queries, dim=0, r=id_buf)
            return s_buf, id_buf

        q_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            q_idx, zero, ax.dsl.full((1,), ax.int32, rows), ax.dsl.full((1,), ax.int32, query_tile),
            scan_tile, top_scores, top_ids, unroll_factor=1,
        )

    step_idx = ax.dsl.zeros((1,), ax.int32)
    _, best_ids = ax.dsl.range(
        step_idx, one, num_windows, one, window_body, best_scores, best_ids, unroll_factor=1,
    )
    return best_ids


def qsa_paged_prefill_compacted_fast(
    q,
    qsa_cache,
    layer_pages,
    best_ids,
    positions,
    kv_length,
    output,
    active_pages,
    *,
    chunk_pages: int = 64,
    tile_unroll: int = 2,
):
    """Compacted sparse prefill with early KV DMA (overlapped with mask build) + configurable tile unroll."""
    rows, heads, dim = q.shape
    kv_heads = qsa_cache.shape[3]
    group = heads // kv_heads
    assert group % 4 == 0
    tile = 4
    tiles_per_kv = group // tile
    query_rows = rows * tile
    budget = best_ids.shape[1]
    chunk_blocks = chunk_pages * BLOCKS_PER_PAGE
    tile_blocks = BLOCKS_PER_PAGE
    slots = chunk_blocks * rows

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    bpp_s = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
    two_bpp_s = ax.dsl.full((1,), ax.int32, 2 * BLOCKS_PER_PAGE)
    chunk_p_s = ax.dsl.full((1,), ax.int32, chunk_pages)
    chunk_b_s = ax.dsl.full((1,), ax.int32, chunk_blocks)
    max_rel_b = ax.dsl.full((1,), ax.int32, chunk_blocks - 1)
    tile_b_s = ax.dsl.full((1,), ax.int32, tile_blocks)
    rows_s = ax.dsl.full((1,), ax.int32, rows)
    slots_s = ax.dsl.full((1,), ax.int32, slots)
    inv_bpp = ax.dsl.full((1,), ax.fp32, 1.0 / BLOCKS_PER_PAGE)
    page_width = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    reciprocal = ax.dsl.full((1,), ax.fp32, 0.25)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)
    negative = ax.dsl.full((1,), ax.bf16, -1e30)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    ones_scatter = ax.dsl.full((rows * budget,), ax.uint8, 1)
    nz_pad = ax.dsl.zeros((32,), ax.int32)

    row_col = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32).reshape(rows, 1))
    tile_lanes = ax.dsl.from_numpy(np.arange(tile_blocks, dtype=np.int32))
    token_lanes = ax.dsl.from_numpy(np.arange(PAGE_SIZE, dtype=np.int32).reshape(1, PAGE_SIZE))

    visible = ax.dsl.minimum(positions.reshape(rows, 1) + one, kv_length)
    complete = _block_count(visible, four)
    valid_all = ax.dsl.mul(
        ax.dsl.minimum(ax.dsl.maximum(complete - best_ids, zero), one, output_dtype=ax.uint8),
        ax.dsl.minimum(ax.dsl.maximum(best_ids + one, zero), one, output_dtype=ax.uint8),
        output_dtype=ax.uint8,
    )

    last_page = ax.dsl.maximum(active_pages - one, zero)
    history_blocks = last_page * bpp_s
    flat_kv_blks = qsa_cache.reshape(-1, COMPRESS * kv_heads * dim)

    queries, workspaces, states = [], [], []
    for head in range(0, heads, tile):
        query = _stage(q[:, head : head + tile])
        queries.append(ax.dsl.mul(query, scale, output_dtype=ax.bf16).reshape(query_rows, dim))
        workspaces.append(ax.dsl.create_tensor((query_rows, PAGE_SIZE + 16), ax.bf16))
        states.extend((
            ax.dsl.full((query_rows, 1), ax.bf16, -1e15),
            ax.dsl.zeros((1, query_rows), ax.fp32),
            ax.dsl.zeros((1, query_rows, dim), ax.bf16),
        ))

    def chunk_body(chunk_start, *chunk_state):
        b0 = chunk_start * bpp_s
        b1 = ax.dsl.minimum(b0 + chunk_b_s, history_blocks)
        in_lo = ax.dsl.minimum(ax.dsl.maximum(best_ids - b0 + one, zero), one, output_dtype=ax.uint8)
        in_hi = ax.dsl.minimum(ax.dsl.maximum(b1 - best_ids, zero), one, output_dtype=ax.uint8)
        in_chunk = ax.dsl.mul(ax.dsl.mul(valid_all, in_lo, output_dtype=ax.uint8), in_hi, output_dtype=ax.uint8)
        rel_b = ax.dsl.minimum(ax.dsl.maximum(best_ids - b0, zero), max_rel_b)
        flat_ids = ax.dsl.where(in_chunk, rel_b * rows_s + row_col, slots_s).reshape(-1)

        bitmap = ax.dsl.create_tensor((slots + 16,), ax.uint8)
        ax.dsl.expand(zero_u8, shape=(slots + 16,), r=bitmap)
        ax.dsl.scatter(ones_scatter, flat_ids, dim=0, r=bitmap)
        chunk_bm = bitmap[:slots].reshape(chunk_blocks, rows)

        blk_counts = ax.dsl.sum(chunk_bm, dim=1, output_dtype=ax.int32)
        active_rel, n_active_u = ax.dsl.nonzero(ax.dsl.concat(blk_counts, nz_pad, dim=0))
        n_active = ax.dsl.cast(n_active_u.reshape(1), dtype=ax.int32)
        max_act = ax.dsl.maximum(n_active - one, zero)

        n_tiles = ax.dsl.floor(
            ax.dsl.mul(
                n_active + ax.dsl.full((1,), ax.int32, tile_blocks - 1),
                inv_bpp,
                output_dtype=ax.fp32,
            )
        )

        def tile_body(t_it, *st):
            t_pos0 = t_it * tile_b_s
            t_pos = t_pos0 + tile_lanes
            t_valid = ax.dsl.minimum(ax.dsl.maximum(n_active - t_pos, zero), one, output_dtype=ax.uint8)
            safe_t = ax.dsl.minimum(t_pos, max_act)
            rel_blks = ax.dsl.index_select(active_rel, safe_t, dim=0)

            # Issue KV DDR gathers FIRST so DMA overlaps with mask/bias construction!
            abs_blks = b0 + rel_blks
            lp = ax.dsl.floor(ax.dsl.mul(abs_blks, inv_bpp, output_dtype=ax.fp32))
            bo = abs_blks - lp * bpp_s
            ps = ax.dsl.index_select(layer_pages, lp, dim=0)
            k_idx = ps * two_bpp_s + bo
            v_idx = k_idx + bpp_s
            k_both = ax.dsl.index_select(flat_kv_blks, k_idx, dim=0).reshape(PAGE_SIZE, kv_heads, dim)
            v_both = ax.dsl.index_select(flat_kv_blks, v_idx, dim=0).reshape(PAGE_SIZE, kv_heads, dim)

            m_bq = ax.dsl.index_select(chunk_bm, rel_blks, dim=0)
            m_bq = ax.dsl.mul(m_bq, t_valid.reshape(tile_blocks, 1), output_dtype=ax.uint8)
            m_qb = ax.dsl.transpose(m_bq, perm=(1, 0))
            keep = ax.dsl.expand(m_qb.reshape(rows, tile_blocks, 1), shape=(rows, tile_blocks, COMPRESS)).reshape(rows, PAGE_SIZE)
            bias = ax.dsl.where(keep, zero_bf16, negative)
            bias = ax.dsl.expand(bias.reshape(rows, 1, PAGE_SIZE), shape=(rows, tile, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)

            k_t = ax.dsl.transpose(k_both, perm=(1, 0, 2))
            v_t = ax.dsl.transpose(v_both, perm=(1, 0, 2))
            for kv_head in range(kv_heads):
                k_page = k_t[kv_head : kv_head + 1].reshape(PAGE_SIZE, dim)
                v_page = v_t[kv_head : kv_head + 1].reshape(PAGE_SIZE, dim)
                for tile_id in range(kv_head * tiles_per_kv, (kv_head + 1) * tiles_per_kv):
                    maximum, normalizer, accumulator = st[3 * tile_id : 3 * tile_id + 3]
                    paged_attn_update(
                        queries[tile_id], (k_page,), (v_page,),
                        maximum, normalizer, accumulator, workspaces[tile_id],
                        tail_mask=bias,
                    )
            return st

        t_idx = ax.dsl.zeros((1,), ax.int32)
        return ax.dsl.range(
            t_idx, zero, n_tiles, one, tile_body, *chunk_state, unroll_factor=tile_unroll
        )

    c_idx = ax.dsl.zeros((1,), ax.int32)
    states = ax.dsl.range(c_idx, zero, last_page, chunk_p_s, chunk_body, *states, unroll_factor=1)

    lb0 = last_page * bpp_s
    in_last = ax.dsl.mul(
        valid_all,
        ax.dsl.minimum(ax.dsl.maximum(best_ids - lb0 + one, zero), one, output_dtype=ax.uint8),
        output_dtype=ax.uint8,
    )
    l_rel = ax.dsl.minimum(ax.dsl.maximum(best_ids - lb0, zero), ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE - 1))
    last_slots = rows * BLOCKS_PER_PAGE
    flat_last = ax.dsl.where(in_last, row_col * bpp_s + l_rel, ax.dsl.full((1,), ax.int32, last_slots)).reshape(-1)
    lbm = ax.dsl.create_tensor((last_slots + 16,), ax.uint8)
    ax.dsl.expand(zero_u8, shape=(last_slots + 16,), r=lbm)
    ax.dsl.scatter(ones_scatter, flat_last, dim=0, r=lbm)
    last_block_mask = lbm[:last_slots].reshape(rows, BLOCKS_PER_PAGE, 1)
    last_token_mask = ax.dsl.expand(last_block_mask, shape=(rows, BLOCKS_PER_PAGE, COMPRESS)).reshape(rows, PAGE_SIZE)

    rel_visible = visible - last_page * page_width
    tail_begin = ax.dsl.floor(ax.dsl.mul(rel_visible, reciprocal, output_dtype=ax.fp32)) * four
    current_tail = ax.dsl.minimum(
        ax.dsl.minimum(
            ax.dsl.maximum(rel_visible - token_lanes, zero),
            ax.dsl.maximum(token_lanes - tail_begin + one, zero),
        ),
        one,
        output_dtype=ax.uint8,
    )
    last_keep = ax.dsl.maximum(last_token_mask, current_tail, output_dtype=ax.uint8)
    last_bias = ax.dsl.where(last_keep, zero_bf16, negative)
    last_bias = ax.dsl.expand(last_bias.reshape(rows, 1, PAGE_SIZE), shape=(rows, tile, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)

    last_phys = ax.dsl.index_select(layer_pages, last_page, dim=0)
    for kv_head in range(kv_heads):
        kv = ax.dsl.index_select(qsa_cache[:, :, :, kv_head : kv_head + 1, :], last_phys, dim=0).reshape(2, PAGE_SIZE, dim)
        k_page = kv[0:1].reshape(PAGE_SIZE, dim)
        v_page = kv[1:2].reshape(PAGE_SIZE, dim)
        for tile_id in range(kv_head * tiles_per_kv, (kv_head + 1) * tiles_per_kv):
            maximum, normalizer, accumulator = states[3 * tile_id : 3 * tile_id + 3]
            paged_attn_update(
                queries[tile_id], (k_page,), (v_page,),
                maximum, normalizer, accumulator, workspaces[tile_id],
                active_mask=last_bias,
            )

    for head in range(0, heads, tile):
        tile_id = head // tile
        _, normalizer, accumulator = states[3 * tile_id : 3 * tile_id + 3]
        result = ax.dsl.div(accumulator, normalizer.reshape(1, query_rows, 1), output_dtype=ax.bf16)
        dst = output[:, head : head + tile]
        if dst.memory_type == ax.MemoryType.DDR:
            ax.dsl.store(result.reshape(rows, tile, dim), r=dst)
        else:
            ax.dsl.move(result.reshape(rows, tile, dim), r=dst)


def qsa_paged_prefill_compacted_subgrouped(
    q,
    qsa_cache,
    layer_pages,
    best_ids,
    positions,
    kv_length,
    output,
    active_pages,
    *,
    chunk_pages: int = 64,
    sub_rows: int = 64,
):
    """Compacted sparse prefill supporting smaller query union subgroups (sub_rows in {16, 32, 64})."""
    rows = q.shape[0]
    assert rows % sub_rows == 0
    compact_fast = _env_int("OPT_COMPACT_FAST", 0)
    compact_unroll = _env_int("OPT_COMPACT_UNROLL", 1)
    fn = qsa_paged_prefill_compacted_fast if (compact_fast or compact_unroll > 1) else qsa_paged_prefill_compacted
    kw = {"chunk_pages": chunk_pages, "tile_unroll": compact_unroll} if fn is qsa_paged_prefill_compacted_fast else {"chunk_pages": chunk_pages}
    if sub_rows == rows:
        fn(q, qsa_cache, layer_pages, best_ids, positions, kv_length, output, active_pages, **kw)
        return
    for s0 in range(0, rows, sub_rows):
        s1 = s0 + sub_rows
        fn(
            q[s0:s1], qsa_cache, layer_pages, best_ids[s0:s1], positions[s0:s1],
            kv_length, output[s0:s1], active_pages, **kw,
        )


def _paged_prefill_core_headpar(
    q_local,        # [rows, 4, 256] BF16 OCM (4 Q heads belonging to 1 kv_head)
    qsa_cache,      # [P_max, 2, 256, 2, 256] BF16 DDR
    layer_pages,    # [MAX_PAGES] INT32 OCM
    positions,      # [rows] INT32 OCM
    kv_length,      # [1] INT32 OCM
    kv_head: int,   # 0 or 1
    active_pages,   # [1] INT32 OCM
):
    """Full causal attention for kv_length <= 2048 on 1 core's 4 Q heads (all 256 rows in 64-row chunks)."""
    total_rows, heads, dim = q_local.shape
    assert heads == 4 and total_rows == PAGE_SIZE
    sub_rows = 64  # 64 * 4 = 256 query_rows per paged_attn_update
    query_rows = sub_rows * heads

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    page_width = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)
    negative = ax.dsl.full((1,), ax.bf16, -1e30)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    token_lanes = ax.dsl.from_numpy(np.arange(PAGE_SIZE, dtype=np.int32).reshape(1, PAGE_SIZE))

    # Pre-scale all 4 query chunks [4][256, 256] BF16
    queries, workspaces, states = [], [], []
    visibles = []
    for g in range(0, total_rows, sub_rows):
        q_g = ax.dsl.mul(q_local[g : g + sub_rows], scale, output_dtype=ax.bf16).reshape(query_rows, dim)
        queries.append(q_g)
        workspaces.append(ax.dsl.create_tensor((query_rows, PAGE_SIZE + 16), ax.bf16))
        visibles.append(ax.dsl.minimum(positions[g : g + sub_rows].reshape(sub_rows, 1) + one, kv_length))
        states.extend((
            ax.dsl.full((query_rows, 1), ax.bf16, -1e15),
            ax.dsl.zeros((1, query_rows), ax.fp32),
            ax.dsl.zeros((1, query_rows, dim), ax.bf16),
        ))

    def visit(page, *st):
        physical = ax.dsl.index_select(layer_pages, page, dim=0)
        kv = ax.dsl.index_select(qsa_cache[:, :, :, kv_head : kv_head + 1, :], physical, dim=0).reshape(2, PAGE_SIZE, dim)
        k_page = kv[0:1].reshape(PAGE_SIZE, dim)
        v_page = kv[1:2].reshape(PAGE_SIZE, dim)
        token_ids = page * page_width + token_lanes
        for gi in range(4):
            keep = ax.dsl.minimum(ax.dsl.maximum(visibles[gi] - token_ids, zero), one, output_dtype=ax.uint8)
            bias = ax.dsl.where(keep, zero_bf16, negative)
            bias = ax.dsl.expand(bias.reshape(sub_rows, 1, PAGE_SIZE), shape=(sub_rows, heads, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)
            m, d, a = st[3 * gi : 3 * gi + 3]
            paged_attn_update(queries[gi], (k_page,), (v_page,), m, d, a, workspaces[gi], tail_mask=bias)
        return st

    page_index = ax.dsl.zeros((1,), ax.int32)
    states = ax.dsl.range(page_index, zero, active_pages, one, visit, *states, unroll_factor=1)
    parts = []
    for gi in range(4):
        _, d, a = states[3 * gi : 3 * gi + 3]
        parts.append(ax.dsl.div(a, d.reshape(1, query_rows, 1), output_dtype=ax.bf16).reshape(sub_rows, heads, dim))
    return ax.dsl.concat(*parts, dim=0)


def qsa_paged_prefill_compacted_headpar(
    q_local,        # [256, 4, 256] BF16 OCM (4 Q heads belonging to 1 kv_head)
    qsa_cache,      # [P_max, 2, 256, 2, 256] BF16 DDR
    layer_pages,    # [MAX_PAGES] INT32 OCM
    best_ids_all,   # [256, 512] INT32 DDR (shared across cores)
    positions,      # [256] INT32 OCM
    kv_length,      # [1] INT32 OCM
    kv_head: int,   # 0 or 1
    active_pages,   # [1] INT32 OCM
    *,
    chunk_pages: int = 64,
    sub_rows: int = 64,
):
    """Head-parallel compacted sparse prefill: this core owns 4 Q heads of ONE kv_head across all 256 rows.

    Reads ONLY 1 KV head (50% fewer KV reads per core; 2x fewer KV heads/tile; zero q_all/local_attn DDR!).
    Processes 256 rows in sub_rows (64 or 32) subgroups so union sparsity is tight and OCM fits cleanly.
    """
    total_rows, heads, dim = q_local.shape
    assert heads == 4 and total_rows == PAGE_SIZE and total_rows % sub_rows == 0
    query_rows = sub_rows * heads
    budget = best_ids_all.shape[1]
    chunk_blocks = chunk_pages * BLOCKS_PER_PAGE
    tile_blocks = BLOCKS_PER_PAGE  # 64 blocks = 256 tokens
    slots = chunk_blocks * sub_rows

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    bpp_s = ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE)
    two_bpp_s = ax.dsl.full((1,), ax.int32, 2 * BLOCKS_PER_PAGE)
    chunk_p_s = ax.dsl.full((1,), ax.int32, chunk_pages)
    chunk_b_s = ax.dsl.full((1,), ax.int32, chunk_blocks)
    max_rel_b = ax.dsl.full((1,), ax.int32, chunk_blocks - 1)
    tile_b_s = ax.dsl.full((1,), ax.int32, tile_blocks)
    rows_s = ax.dsl.full((1,), ax.int32, sub_rows)
    slots_s = ax.dsl.full((1,), ax.int32, slots)
    inv_bpp = ax.dsl.full((1,), ax.fp32, 1.0 / BLOCKS_PER_PAGE)
    page_width = ax.dsl.full((1,), ax.int32, PAGE_SIZE)
    reciprocal = ax.dsl.full((1,), ax.fp32, 0.25)
    scale = ax.dsl.full((1,), ax.fp32, dim ** -0.5)
    negative = ax.dsl.full((1,), ax.bf16, -1e30)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    ones_scatter = ax.dsl.full((sub_rows * budget,), ax.uint8, 1)
    nz_pad = ax.dsl.zeros((32,), ax.int32)

    row_col = ax.dsl.from_numpy(np.arange(sub_rows, dtype=np.int32).reshape(sub_rows, 1))
    tile_lanes = ax.dsl.from_numpy(np.arange(tile_blocks, dtype=np.int32))
    token_lanes = ax.dsl.from_numpy(np.arange(PAGE_SIZE, dtype=np.int32).reshape(1, PAGE_SIZE))

    last_page = ax.dsl.maximum(active_pages - one, zero)
    history_blocks = last_page * bpp_s
    # View ONLY our kv_head! qsa_cache [P_max, 2, 256, 2, 256] -> slice kv_head -> [P_max*2*64, 4*256]?
    # Note: kv_head is dim 3 (stride 256 BF16 = 512 B). Gathering both heads [4, 2, 256] = 4 KiB burst
    # is contiguous in DDR, then slicing kv_head in OCM avoids strided 512B DMA!
    flat_kv_blks = qsa_cache.reshape(-1, COMPRESS * KV_HEADS * dim)

    out_parts = []
    for s0 in range(0, total_rows, sub_rows):
        s1 = s0 + sub_rows
        best_ids = ax.dsl.load(best_ids_all[s0:s1]) if best_ids_all.memory_type == ax.MemoryType.DDR else best_ids_all[s0:s1]
        pos_g = positions[s0:s1]
        visible = ax.dsl.minimum(pos_g.reshape(sub_rows, 1) + one, kv_length)
        complete = _block_count(visible, four)
        valid_all = ax.dsl.mul(
            ax.dsl.minimum(ax.dsl.maximum(complete - best_ids, zero), one, output_dtype=ax.uint8),
            ax.dsl.minimum(ax.dsl.maximum(best_ids + one, zero), one, output_dtype=ax.uint8),
            output_dtype=ax.uint8,
        )
        q_g = ax.dsl.mul(q_local[s0:s1], scale, output_dtype=ax.bf16).reshape(query_rows, dim)
        ws = ax.dsl.create_tensor((query_rows, PAGE_SIZE + 16), ax.bf16)
        m_st = ax.dsl.full((query_rows, 1), ax.bf16, -1e15)
        d_st = ax.dsl.zeros((1, query_rows), ax.fp32)
        a_st = ax.dsl.zeros((1, query_rows, dim), ax.bf16)

        def chunk_body(chunk_start, m_c, d_c, a_c):
            b0 = chunk_start * bpp_s
            b1 = ax.dsl.minimum(b0 + chunk_b_s, history_blocks)
            in_lo = ax.dsl.minimum(ax.dsl.maximum(best_ids - b0 + one, zero), one, output_dtype=ax.uint8)
            in_hi = ax.dsl.minimum(ax.dsl.maximum(b1 - best_ids, zero), one, output_dtype=ax.uint8)
            in_chunk = ax.dsl.mul(ax.dsl.mul(valid_all, in_lo, output_dtype=ax.uint8), in_hi, output_dtype=ax.uint8)
            rel_b = ax.dsl.minimum(ax.dsl.maximum(best_ids - b0, zero), max_rel_b)
            flat_ids = ax.dsl.where(in_chunk, rel_b * rows_s + row_col, slots_s).reshape(-1)

            bitmap = ax.dsl.create_tensor((slots + 16,), ax.uint8)
            ax.dsl.expand(zero_u8, shape=(slots + 16,), r=bitmap)
            ax.dsl.scatter(ones_scatter, flat_ids, dim=0, r=bitmap)
            chunk_bm = bitmap[:slots].reshape(chunk_blocks, sub_rows)

            blk_counts = ax.dsl.sum(chunk_bm, dim=1, output_dtype=ax.int32)
            active_rel, n_active_u = ax.dsl.nonzero(ax.dsl.concat(blk_counts, nz_pad, dim=0))
            n_active = ax.dsl.cast(n_active_u.reshape(1), dtype=ax.int32)
            max_act = ax.dsl.maximum(n_active - one, zero)

            def tile_body(t_pos0, m_t, d_t, a_t):
                t_pos = t_pos0 + tile_lanes
                t_valid = ax.dsl.minimum(ax.dsl.maximum(n_active - t_pos, zero), one, output_dtype=ax.uint8)
                safe_t = ax.dsl.minimum(t_pos, max_act)
                rel_blks = ax.dsl.index_select(active_rel, safe_t, dim=0)

                m_bq = ax.dsl.index_select(chunk_bm, rel_blks, dim=0)
                m_bq = ax.dsl.mul(m_bq, t_valid.reshape(tile_blocks, 1), output_dtype=ax.uint8)
                m_qb = ax.dsl.transpose(m_bq, perm=(1, 0))
                keep = ax.dsl.expand(m_qb.reshape(sub_rows, tile_blocks, 1), shape=(sub_rows, tile_blocks, COMPRESS)).reshape(sub_rows, PAGE_SIZE)
                bias = ax.dsl.where(keep, zero_bf16, negative)
                bias = ax.dsl.expand(bias.reshape(sub_rows, 1, PAGE_SIZE), shape=(sub_rows, heads, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)

                abs_blks = b0 + rel_blks
                lp = ax.dsl.floor(ax.dsl.mul(abs_blks, inv_bpp, output_dtype=ax.fp32))
                bo = abs_blks - lp * bpp_s
                ps = ax.dsl.index_select(layer_pages, lp, dim=0)
                k_idx = ps * two_bpp_s + bo
                v_idx = k_idx + bpp_s

                k_both = ax.dsl.index_select(flat_kv_blks, k_idx, dim=0).reshape(PAGE_SIZE, KV_HEADS, dim)
                v_both = ax.dsl.index_select(flat_kv_blks, v_idx, dim=0).reshape(PAGE_SIZE, KV_HEADS, dim)
                k_page = k_both[:, kv_head : kv_head + 1, :].reshape(PAGE_SIZE, dim)
                v_page = v_both[:, kv_head : kv_head + 1, :].reshape(PAGE_SIZE, dim)
                paged_attn_update(q_g, (k_page,), (v_page,), m_t, d_t, a_t, ws, tail_mask=bias)
                return m_t, d_t, a_t

            t_idx = ax.dsl.zeros((1,), ax.int32)
            return ax.dsl.range(t_idx, zero, n_active, tile_b_s, tile_body, m_c, d_c, a_c, unroll_factor=1)

        c_idx = ax.dsl.zeros((1,), ax.int32)
        m_st, d_st, a_st = ax.dsl.range(c_idx, zero, last_page, chunk_p_s, chunk_body, m_st, d_st, a_st, unroll_factor=1)

        # Last page with current_tail
        lb0 = last_page * bpp_s
        in_last = ax.dsl.mul(
            valid_all,
            ax.dsl.minimum(ax.dsl.maximum(best_ids - lb0 + one, zero), one, output_dtype=ax.uint8),
            output_dtype=ax.uint8,
        )
        l_rel = ax.dsl.minimum(ax.dsl.maximum(best_ids - lb0, zero), ax.dsl.full((1,), ax.int32, BLOCKS_PER_PAGE - 1))
        last_slots = sub_rows * BLOCKS_PER_PAGE
        flat_last = ax.dsl.where(in_last, row_col * bpp_s + l_rel, ax.dsl.full((1,), ax.int32, last_slots)).reshape(-1)
        lbm = ax.dsl.create_tensor((last_slots + 16,), ax.uint8)
        ax.dsl.expand(zero_u8, shape=(last_slots + 16,), r=lbm)
        ax.dsl.scatter(ones_scatter, flat_last, dim=0, r=lbm)
        last_block_mask = lbm[:last_slots].reshape(sub_rows, BLOCKS_PER_PAGE, 1)
        last_token_mask = ax.dsl.expand(last_block_mask, shape=(sub_rows, BLOCKS_PER_PAGE, COMPRESS)).reshape(sub_rows, PAGE_SIZE)

        rel_visible = visible - last_page * page_width
        tail_begin = ax.dsl.floor(ax.dsl.mul(rel_visible, reciprocal, output_dtype=ax.fp32)) * four
        current_tail = ax.dsl.minimum(
            ax.dsl.minimum(
                ax.dsl.maximum(rel_visible - token_lanes, zero),
                ax.dsl.maximum(token_lanes - tail_begin + one, zero),
            ),
            one,
            output_dtype=ax.uint8,
        )
        last_keep = ax.dsl.maximum(last_token_mask, current_tail, output_dtype=ax.uint8)
        last_bias = ax.dsl.where(last_keep, zero_bf16, negative)
        last_bias = ax.dsl.expand(last_bias.reshape(sub_rows, 1, PAGE_SIZE), shape=(sub_rows, heads, PAGE_SIZE)).reshape(query_rows, PAGE_SIZE)

        last_phys = ax.dsl.index_select(layer_pages, last_page, dim=0)
        kv = ax.dsl.index_select(qsa_cache[:, :, :, kv_head : kv_head + 1, :], last_phys, dim=0).reshape(2, PAGE_SIZE, dim)
        k_page = kv[0:1].reshape(PAGE_SIZE, dim)
        v_page = kv[1:2].reshape(PAGE_SIZE, dim)
        paged_attn_update(q_g, (k_page,), (v_page,), m_st, d_st, a_st, ws, active_mask=last_bias)

        res_g = ax.dsl.div(a_st, d_st.reshape(1, query_rows, 1), output_dtype=ax.bf16).reshape(sub_rows, heads, dim)
        out_parts.append(res_g)

    return ax.dsl.concat(*out_parts, dim=0)


def pre_qsa_opt_value(
    res_in, layer_index, qsa_index, positions, prefix, kv_length, query_count,
    cache_location, pages, q_cos, q_sin, index_cos, index_sin,
    cos_block_base, valid_tokens, res_mid, mixed_attn, injection_attn,
    mixed_ffn, injection_ffn, q_scratch, gate_scratch, **weights,
):
    rows = res_in.shape[0]
    assert rows == 256 and res_in.shape[1:] == (BRANCHES, HIDDEN)
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)

    par_idx = _env_int("OPT_PAR_IDX", 1)
    win_pages = _env_int("OPT_WIN_PAGES", 32)
    qtile = _env_int("OPT_QTILE", 16)
    compact_pages = _env_int("OPT_COMPACT_PAGES", 64)
    sub_rows = _env_int("OPT_SUB_ROWS", 64)
    head_par = _env_int("OPT_HEAD_PAR", 0)
    hc_opt = _env_int("OPT_HC_FUSED", 1)
    hc_private = _env_int("OPT_HC_PRIVATE", 0)
    wo_shard = _env_int("OPT_WO_SHARD", 0)
    attn_ocm_flag = _env_int("OPT_ATTN_OCM", 0)
    short_bf16 = _env_int("OPT_SHORT_BF16", 0)
    skip_sparse = _env_int("OPT_SKIP_SPARSE", 0)
    idx_bf16 = _env_int("OPT_IDX_BF16", 1)
    idx_dot_fp32 = _env_int("OPT_IDX_DOT_FP32", 0)
    idx_fast = _env_int("OPT_IDX_FAST", 1)
    idx_skip_topk = _env_int("OPT_IDX_SKIP_TOPK", 0)
    idx_prune = _env_int("OPT_IDX_PRUNE", 0)
    prune_tile = _env_int("OPT_PRUNE_TILE", 256)
    idx_hier = _env_int("OPT_IDX_HIER", 0)
    hier_subs = _env_int("OPT_HIER_SUBS", 4)
    hier_single = _env_int("OPT_HIER_SINGLE", 0)
    idx_collect = _env_int("OPT_IDX_COLLECT", 0)
    collect_group = _env_int("OPT_COLLECT_GROUP", 8)
    collect_ddr = _env_int("OPT_COLLECT_DDR", 0)
    collect_notransp = _env_int("OPT_COLLECT_NOTRANSP", 0)

    layer_index = _stage_scalar(layer_index)
    qsa_index = _stage_scalar(qsa_index)
    banks = {}
    hc_attn, hc_ffn = _hc_attn_ffn_fp8(weights, banks, layer_index)
    qsa_w = _qsa_weights_fp8(weights, banks, qsa_index)
    start, stop = _row_shard(rows)
    per_core = stop - start  # 64

    # 1) Fast HC attn read
    if hc_private:
        import v8g_kernels as _v8g
        from sgl_kernel_axera.models.qwen38_fn.ops import is_mxfp8_scale
        _v8g.HC_UP_OC_TILE = _env_int("OPT_HC_UP_OC", 1024)
        down_s2 = None if is_mxfp8_scale(hc_attn[4]) else hc_attn[5]
        up_s2 = None if is_mxfp8_scale(hc_attn[6]) else hc_attn[7]
        mixed_loc, inj_loc = _v8g.hc_read_fast(
            res_in[start:stop],
            hc_attn[0], hc_attn[1], hc_attn[2], hc_attn[3],
            banks=banks,
            w_down_scale=hc_attn[4], w_down_scale2=down_s2,
            w_up_scale=hc_attn[6], w_up_scale2=up_s2,
        )
        ax.dsl.store(mixed_loc, r=mixed_attn[start:stop])
        ax.dsl.store(inj_loc, r=injection_attn[start:stop])
        mixed_shared = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_qsa_priv_mixed_sh")
        ax.dsl.move(mixed_loc, r=mixed_shared[start:stop])
        axd.pub(mixed_shared)
        axd.pub(injection_attn)
        mixed_shared = axd.sub(mixed_shared)
        axd.sub(injection_attn)
        x = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
        ax.dsl.move(mixed_shared, r=x)
    elif hc_opt:
        mixed_shared = hc_read_sharded_fast(
            res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop, tag="qsa_attn",
        )
        axd.pub(injection_attn)
        axd.sub(injection_attn)
        x = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
        ax.dsl.move(mixed_shared, r=x)
    else:
        from sgl_kernel_axera.models.qwen38_fn.pre_qsa_v2 import _hc_read_rows
        _hc_read_rows(res_in, hc_attn, banks, mixed_attn, injection_attn, start, stop)
        axd.pub(mixed_attn)
        axd.sub(mixed_attn)
        axd.pub(injection_attn)
        axd.sub(injection_attn)
        x = _stage(mixed_attn)

    kv_head = core // 2
    head_start = core * HEADS_PER_CORE
    head_stop = head_start + HEADS_PER_CORE
    local_width = HEADS_PER_CORE * HEAD_DIM  # 1024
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

    # 2) Q + Gate projection (4 Q heads/core, all 256 rows)
    q_local = bank_linear(
        x,
        qsa_w["w_q"][q_row_start:q_row_stop],
        "q38fn_qsa_q",
        banks=banks,
        oc_tile=1024,
        weight_scale=None if qsa_w.get("w_q_scale") is None else qsa_w["w_q_scale"][q_row_start:q_row_stop],
        weight_scale2=qsa_w.get("w_q_scale2"),
    ).reshape(rows, HEADS_PER_CORE, 2, HEAD_DIM)

    ax.dsl.store(
        q_local[:, :, 1:2, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        r=gate_scratch[:, head_start:head_stop, :],
    )
    q_rot = rmsnorm(
        q_local[:, :, 0:1, :].reshape(rows, HEADS_PER_CORE, HEAD_DIM),
        _gain(qsa_w["q_norm"], banks=banks),
        eps=1e-6,
        output_dtype=ax.bf16,
    )
    q_rot = rope_impl(q_rot, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
    if not head_par:
        ax.dsl.store(q_rot, r=q_scratch[:, head_start:head_stop, :])

    # 3) K/V projection & paged store (core 0 -> kv_head 0, core 2 -> kv_head 1)
    qsa_cache = weights["qsa_cache"]
    qsa_index_cache = weights["qsa_index_cache"]
    qsa_raw_tail = weights["qsa_raw_tail"]
    if core in (0, 2):
        keys = bank_linear(
            x,
            qsa_w["w_k"][kv_row_start:kv_row_stop],
            "q38fn_qsa_k",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_k_scale") is None else qsa_w["w_k_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_k_scale2"),
        ).reshape(rows, 1, HEAD_DIM)
        keys = rmsnorm(keys, _gain(qsa_w["k_norm"], banks=banks), eps=1e-6, output_dtype=ax.bf16)
        keys = rope_impl(keys, q_cos_s, q_sin_s, head_less=False, rotary_dim=ROTARY_DIM)
        values = bank_linear(
            x,
            qsa_w["w_v"][kv_row_start:kv_row_stop],
            "q38fn_qsa_v",
            banks=banks,
            oc_tile=256,
            weight_scale=None if qsa_w.get("w_v_scale") is None else qsa_w["w_v_scale"][kv_row_start:kv_row_stop],
            weight_scale2=qsa_w.get("w_v_scale2"),
        ).reshape(rows, 1, HEAD_DIM)
        store_paged_kv(keys, qsa_cache, write_location, 0, kv_head, banks=banks, valid_tokens=vt_s)
        store_paged_kv(values, qsa_cache, write_location, 1, kv_head, banks=banks, valid_tokens=vt_s)

    # 4) Indexer K raw update on core 0; each core projects its own 64 rows of index_q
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

    local_index_q = _project_index_q(
        x[start:stop], qsa_w["w_index_qk"], qsa_w["index_q_norm"],
        q_cos_s[start:stop], q_sin_s[start:stop], per_core, banks=banks,
        w_qk_scale=qsa_w.get("w_index_qk_scale"),
        q_scale2=qsa_w.get("w_index_q_scale2"),
    )

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)

    if par_idx:
        all_index_q = ax.dsl.create_tensor(
            (rows, INDEX_HEADS, INDEX_DIM), ax.bf16, ax.MemoryType.SHARED_OCM,
            name="opt_pre_qsa_all_iq",
        )
        ax.dsl.move(local_index_q, r=all_index_q[start:stop])
        sync_list = (all_index_q, gate_scratch, qsa_cache, qsa_index_cache, qsa_raw_tail)
        if not head_par:
            sync_list = (q_scratch,) + sync_list
        kvl_s = _sync_before_cf(sync_list, kvl_s)
        iq_full = ax.dsl.create_tensor((rows, INDEX_HEADS, INDEX_DIM), ax.bf16)
        ax.dsl.move(all_index_q, r=iq_full)
    else:
        sync_list = (gate_scratch, qsa_cache, qsa_index_cache, qsa_raw_tail)
        if not head_par:
            sync_list = (q_scratch,) + sync_list
        kvl_s = _sync_before_cf(sync_list, kvl_s)

    total_blocks = _block_count(kvl_s, four)
    active_pages = _active_page_count(kvl_s)
    sparse_sel = ax.dsl.minimum(
        ax.dsl.maximum(total_blocks - ax.dsl.full((1,), ax.int32, BLOCK_TOPK), zero), one
    )

    # 5) Parallel Indexer (if par_idx=1) -> top-level SHARED_OCM exchange (board-proven dec_loop40 pattern!)
    if par_idx:
        sc_dtype = ax.bf16 if (idx_fast and idx_bf16) else ax.fp32
        sc_neg = -60000.0 if (idx_fast and idx_bf16) else -1e30
        loc_scores = ax.dsl.full((rows, BLOCK_TOPK), sc_dtype, sc_neg)
        loc_ids = ax.dsl.full((rows, BLOCK_TOPK), ax.int32, 1 << 28)

        def idx_noop(iq_in, idx_in, lp_in, pos_in, kvl_in, sc_out, id_out):
            ax.dsl.add(sc_out, ax.dsl.zeros((1,), sc_dtype), r=sc_out)
            ax.dsl.add(id_out, zero, r=id_out)
            return sc_out, id_out

        def idx_par(iq_in, idx_in, lp_in, pos_in, kvl_in, sc_out, id_out):
            if idx_collect:
                sc, bi = qsa_select_blocks_collect(
                    iq_in, idx_in, lp_in, pos_in, kvl_in,
                    block_topk=BLOCK_TOPK,
                    window_pages=win_pages,
                    sub_windows=2,
                    group_windows=collect_group,
                    query_tile=qtile,
                    window_start=core,
                    window_step=4,
                    cand_ddr=bool(collect_ddr),
                    no_transpose=bool(collect_notransp),
                    dot_fp32=bool(idx_dot_fp32),
                    return_scores=True,
                )
                if sc_dtype == ax.bf16:
                    sc = ax.dsl.cast(sc, dtype=ax.bf16)
            elif idx_fast:
                sc, bi = qsa_select_blocks_fast(
                    iq_in, idx_in, lp_in, pos_in, kvl_in,
                    block_topk=BLOCK_TOPK,
                    window_pages=win_pages,
                    query_tile=qtile,
                    window_start=core,
                    window_step=4,
                    use_bf16=bool(idx_bf16),
                    dot_fp32=bool(idx_dot_fp32),
                    return_scores=True,
                )
            else:
                sc, bi = qsa_select_blocks_dynamic(
                    iq_in, idx_in, lp_in, pos_in, kvl_in,
                    block_topk=BLOCK_TOPK,
                    window_pages=win_pages,
                    query_tile=qtile,
                    window_start=core,
                    window_step=4,
                    return_scores=True,
                )
            ax.dsl.move(sc, r=sc_out)
            ax.dsl.move(bi, r=id_out)
            return sc_out, id_out

        loc_scores, loc_ids = ax.dsl.switch(
            sparse_sel,
            {0: idx_noop, 1: idx_par},
            iq_full, qsa_index_cache, layer_pages, pos_s, kvl_s, loc_scores, loc_ids,
        )
        all_scores_sh = ax.dsl.create_tensor(
            (4, rows, BLOCK_TOPK), sc_dtype, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_idx_sc_sh"
        )
        all_ids_sh = ax.dsl.create_tensor(
            (4, rows, BLOCK_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_idx_id_sh"
        )
        ax.dsl.move(loc_scores.reshape(1, rows, BLOCK_TOPK), r=all_scores_sh[core : core + 1])
        ax.dsl.move(loc_ids.reshape(1, rows, BLOCK_TOPK), r=all_ids_sh[core : core + 1])
        kvl_s = _sync_before_cf((all_scores_sh, all_ids_sh), kvl_s)

        # Each core merges its own 64 rows BEFORE entering attention switch so all_scores_sh/all_ids_sh die early!
        best_ids_loc = ax.dsl.create_tensor((per_core, BLOCK_TOPK), ax.int32, name="opt_pre_qsa_best_ids_loc")

        def merge_noop(sc_in, id_in, b_out):
            ax.dsl.expand(zero, shape=(per_core, BLOCK_TOPK), r=b_out)
            return (b_out,)

        def merge_par(sc_in, id_in, b_out):
            sc_parts = []
            id_parts = []
            for c in range(4):
                sp = ax.dsl.create_tensor((per_core, BLOCK_TOPK), sc_dtype)
                ip = ax.dsl.create_tensor((per_core, BLOCK_TOPK), ax.int32)
                ax.dsl.move(sc_in[c : c + 1, start:stop, :].reshape(per_core, BLOCK_TOPK), r=sp)
                ax.dsl.move(id_in[c : c + 1, start:stop, :].reshape(per_core, BLOCK_TOPK), r=ip)
                sc_parts.append(sp)
                id_parts.append(ip)
            merged_sc = ax.dsl.concat(*sc_parts, dim=-1)
            merged_id = ax.dsl.concat(*id_parts, dim=-1)
            _, order = ax.dsl.topk(merged_sc, k=BLOCK_TOPK, dim=-1)
            best_64 = ax.dsl.gather(merged_id, order, dim=-1)
            ax.dsl.move(best_64, r=b_out)
            return (b_out,)

        (best_ids_loc,) = ax.dsl.switch(
            sparse_sel,
            {0: merge_noop, 1: merge_par},
            all_scores_sh, all_ids_sh, best_ids_loc,
        )

        if head_par:
            best_ids_all_sh = ax.dsl.create_tensor(
                (rows, BLOCK_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_best_ids_all_sh"
            )
            ax.dsl.move(best_ids_loc, r=best_ids_all_sh[start:stop])
            kvl_s = _sync_before_cf((best_ids_all_sh,), kvl_s)
            best_ids_all_ddr = best_ids_all_sh

    # 6) Attention + Gate + O_proj
    if head_par:
        attn_out = ax.dsl.create_tensor((rows, HEADS_PER_CORE, HEAD_DIM), ax.bf16)

        def hp_causal(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, bi_in, out_in):
            res = _paged_prefill_core_headpar(q_in, cache_in, lp_in, pos_in, kvl_in, kv_head, ap_in)
            ax.dsl.move(res, r=out_in)
            return (out_in,)

        def hp_sparse(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, bi_in, out_in):
            res = qsa_paged_prefill_compacted_headpar(
                q_in, cache_in, lp_in, bi_in, pos_in, kvl_in, kv_head, ap_in,
                chunk_pages=compact_pages, sub_rows=sub_rows,
            )
            ax.dsl.move(res, r=out_in)
            return (out_in,)

        (attn_out,) = ax.dsl.switch(
            sparse_sel,
            {0: hp_causal, 1: hp_sparse},
            q_rot, qsa_cache, layer_pages, pos_s, kvl_s, active_pages, best_ids_all_ddr, attn_out,
        )

        # Gate * attn + Row-parallel O_proj (w_o loaded 1x instead of 4x!)
        local_gate = ax.dsl.sigmoid(ax.dsl.load(gate_scratch[:, head_start:head_stop, :]), output_dtype=ax.bf16)
        gated = ax.dsl.mul(attn_out, local_gate, output_dtype=ax.bf16).reshape(rows, local_width)
        branch_shared = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_branch",
        )
        store_row_parallel_o_proj_residual_nmc(
            gated,
            qsa_w["w_o"],
            qsa_w.get("w_o_scale"),
            qsa_w.get("w_o_scale2"),
            branch_shared.reshape(1, rows, HIDDEN),
            None,
            branch_shared.reshape(1, rows, HIDDEN),
            slice(core * local_width, (core + 1) * local_width),
            core,
            4,
            name_prefix="opt_pre_qsa_o",
            ic_tile=512,
            oc_tile=512,
            banks=banks,
            add_residual=False,
        )
        axd.pub(branch_shared)
        axd.sub(branch_shared)
        branch_for_hc = branch_shared
    else:
        local_q = q_scratch[start:stop]
        local_pos = pos_s[start:stop]
        if attn_ocm_flag:
            local_attn = ax.dsl.create_tensor((per_core, Q_HEADS, HEAD_DIM), ax.bf16, name="opt_pre_qsa_attn_loc_ocm")
        else:
            local_attn = ax.dsl.create_tensor((per_core, Q_HEADS, HEAD_DIM), ax.bf16, ax.MemoryType.DDR, name="opt_pre_qsa_attn_loc")

        if par_idx:
            def rs_causal(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, bi_in, out_in):
                _paged_prefill_core(q_in, cache_in, lp_in, pos_in, kvl_in, out_in, ap_in, page_bitmap=None)
                return (out_in,)

            def rs_sparse(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, bi_in, out_in):
                if not skip_sparse:
                    qsa_paged_prefill_compacted_subgrouped(
                        q_in, cache_in, lp_in, bi_in, pos_in, kvl_in, out_in, ap_in,
                        chunk_pages=compact_pages, sub_rows=sub_rows,
                    )
                return (out_in,)

            (local_attn,) = ax.dsl.switch(
                sparse_sel,
                {0: rs_causal, 1: rs_sparse},
                local_q, qsa_cache, layer_pages, local_pos, kvl_s, active_pages, best_ids_loc, local_attn,
            )
        else:
            def rs_causal_np(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, iq_in, idx_in, out_in):
                _paged_prefill_core(q_in, cache_in, lp_in, pos_in, kvl_in, out_in, ap_in, page_bitmap=None)
                return (out_in,)

            def rs_sparse_np(q_in, cache_in, lp_in, pos_in, kvl_in, ap_in, iq_in, idx_in, out_in):
                if idx_collect:
                    # 100% exact for KV <= 16K (<=2 windows of w=32), super-window collect256 for KV > 16K!
                    long_sel = ax.dsl.minimum(
                        ax.dsl.maximum(kvl_in - ax.dsl.full((1,), ax.int32, 16384), zero), one
                    )
                    bi_buf = ax.dsl.create_tensor((per_core, BLOCK_TOPK), ax.int32)

                    def idx_short_exact(iq_s, idx_s, lp_s, pos_s2, kvl_s2, b_out):
                        b = qsa_select_blocks_fast(
                            iq_s, idx_s, lp_s, pos_s2, kvl_s2,
                            block_topk=BLOCK_TOPK, window_pages=32, query_tile=qtile,
                            use_bf16=bool(short_bf16), dot_fp32=bool(idx_dot_fp32), return_scores=False,
                        )
                        ax.dsl.move(b, r=b_out)
                        return (b_out,)

                    def idx_long_collect(iq_s, idx_s, lp_s, pos_s2, kvl_s2, b_out):
                        b = qsa_select_blocks_collect(
                            iq_s, idx_s, lp_s, pos_s2, kvl_s2,
                            block_topk=BLOCK_TOPK, window_pages=32, sub_windows=2,
                            group_windows=collect_group, query_tile=qtile,
                            cand_ddr=bool(collect_ddr), no_transpose=bool(collect_notransp),
                            dot_fp32=bool(idx_dot_fp32),
                        )
                        ax.dsl.move(b, r=b_out)
                        return (b_out,)

                    (best_ids,) = ax.dsl.switch(
                        long_sel, {0: idx_short_exact, 1: idx_long_collect},
                        iq_in, idx_in, lp_in, pos_in, kvl_in, bi_buf,
                    )
                elif idx_hier:
                    best_ids = qsa_select_blocks_hier128(
                        iq_in, idx_in, lp_in, pos_in, kvl_in,
                        block_topk=BLOCK_TOPK, window_pages=win_pages,
                        sub_windows=hier_subs, query_tile=qtile,
                        dot_fp32=bool(idx_dot_fp32),
                        single_loop=bool(hier_single),
                    )
                elif idx_prune:
                    best_ids = qsa_select_blocks_pruned(
                        iq_in, idx_in, lp_in, pos_in, kvl_in,
                        block_topk=BLOCK_TOPK, window_pages=win_pages, query_tile=qtile,
                        prune_tile=prune_tile, dot_fp32=bool(idx_dot_fp32),
                    )
                elif idx_fast:
                    best_ids = qsa_select_blocks_fast(
                        iq_in, idx_in, lp_in, pos_in, kvl_in,
                        block_topk=BLOCK_TOPK, window_pages=win_pages, query_tile=qtile,
                        use_bf16=bool(idx_bf16), dot_fp32=bool(idx_dot_fp32),
                        return_scores=False, skip_topk=bool(idx_skip_topk),
                    )
                else:
                    best_ids = qsa_select_blocks_dynamic(
                        iq_in, idx_in, lp_in, pos_in, kvl_in,
                        block_topk=BLOCK_TOPK, window_pages=win_pages, query_tile=qtile,
                    )
                if not skip_sparse:
                    qsa_paged_prefill_compacted_subgrouped(
                        q_in, cache_in, lp_in, best_ids, pos_in, kvl_in, out_in, ap_in,
                        chunk_pages=compact_pages, sub_rows=sub_rows,
                    )
                return (out_in,)

            (local_attn,) = ax.dsl.switch(
                sparse_sel,
                {0: rs_causal_np, 1: rs_sparse_np},
                local_q, qsa_cache, layer_pages, local_pos, kvl_s, active_pages, local_index_q, qsa_index_cache, local_attn,
            )

        local_gate = ax.dsl.sigmoid(ax.dsl.load(gate_scratch[start:stop]), output_dtype=ax.bf16)
        attn_ocm = local_attn if attn_ocm_flag else ax.dsl.load(local_attn)
        gated = ax.dsl.mul(
            attn_ocm.reshape(per_core, Q_HEADS * HEAD_DIM),
            local_gate.reshape(per_core, Q_HEADS * HEAD_DIM),
            output_dtype=ax.bf16,
        )
        if wo_shard:
            # 4-core OC-sharded W_o: 4x less w_o DDR (33.6 MB -> 8.4 MB/call)!
            # Explicit consumer-done barriers after SHARED_OCM reads prevent allocator
            # aliasing races between g_sh halves and branch_shared -> normed_all.
            oc_per_c = HIDDEN // 4  # 512
            oc_sl = slice(core * oc_per_c, (core + 1) * oc_per_c)
            wo_slice = qsa_w["w_o"][oc_sl, :]
            wos_slice = None if qsa_w.get("w_o_scale") is None else qsa_w["w_o_scale"][oc_sl, :]
            branch_shared = ax.dsl.create_tensor(
                (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_branch_wos",
            )
            g_sh = ax.dsl.create_tensor(
                (rows // 2, Q_HEADS * HEAD_DIM), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_qsa_gsh",
            )
            gated_cur = gated
            # 2 x 128-row tiles keep g_sh at 1.0 MiB SHOCM
            for t_half in range(2):
                r_loc_sl = slice(t_half * (per_core // 2), (t_half + 1) * (per_core // 2))
                r_sh_sl = slice(core * (per_core // 2), (core + 1) * (per_core // 2))
                ax.dsl.move(gated_cur[r_loc_sl, :], r=g_sh[r_sh_sl, :])
                axd.pub(g_sh)
                g_sh = axd.sub(g_sh)
                g_loc = ax.dsl.create_tensor((rows // 2, Q_HEADS * HEAD_DIM), ax.bf16)
                ax.dsl.move(g_sh, r=g_loc)
                if t_half == 0:
                    # Consumer-done barrier so no core overwrites g_sh for t_half=1 before all 4 read t_half=0
                    sync_g0 = ax.dsl.create_tensor((4, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_qsa_gsh_done0")
                    ax.dsl.move(g_loc[0:1, 0:1], r=sync_g0[core : core + 1, :])
                    axd.pub(sync_g0)
                    sync_g0 = axd.sub(sync_g0)
                    z_g0 = ax.dsl.clip(ax.dsl.sub(sync_g0[0:1, :], sync_g0[0:1, :], output_dtype=ax.bf16), min=0.0, max=0.0)
                    gated_cur = ax.dsl.add(gated, z_g0, output_dtype=ax.bf16)
                bo_t = bank_linear(
                    g_loc, wo_slice, f"q38fn_qsa_o_sh{t_half}", banks=banks,
                    ic_tile=512, oc_tile=512,
                    weight_scale=wos_slice,
                    weight_scale2=qsa_w.get("w_o_scale2"),
                )
                # Map interleaved core halves back to exact global rows: core c wrote rows [c*64 + t_half*32 : c*64 + (t_half+1)*32]
                for c_src in range(4):
                    src_sl = slice(c_src * (per_core // 2), (c_src + 1) * (per_core // 2))
                    dst_r0 = c_src * per_core + t_half * (per_core // 2)
                    ax.dsl.move(bo_t[src_sl, :], r=branch_shared[dst_r0 : dst_r0 + (per_core // 2), oc_sl])
            axd.pub(branch_shared)
            branch_shared = axd.sub(branch_shared)
            # Copy this core's 64 rows to private OCM & fence before hc_write_norm allocates normed_all in SHARED_OCM
            branch_loc = ax.dsl.create_tensor((per_core, HIDDEN), ax.bf16, name="opt_pre_qsa_branch_loc")
            ax.dsl.move(branch_shared[start:stop], r=branch_loc)
            sync_br = ax.dsl.create_tensor((4, 1), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_qsa_br_done")
            ax.dsl.move(branch_loc[0:1, 0:1], r=sync_br[core : core + 1, :])
            axd.pub(sync_br)
            sync_br = axd.sub(sync_br)
            z_br = ax.dsl.clip(ax.dsl.sub(sync_br[0:1, :], sync_br[0:1, :], output_dtype=ax.bf16), min=0.0, max=0.0)
            branch_for_hc = ax.dsl.add(branch_loc, z_br, output_dtype=ax.bf16)
        else:
            branch_local = bank_linear(
                gated, qsa_w["w_o"], "q38fn_qsa_o", banks=banks,
                ic_tile=512, oc_tile=512,
                weight_scale=qsa_w.get("w_o_scale"),
                weight_scale2=qsa_w.get("w_o_scale2"),
            )
            # Put into SHARED_OCM [256, 2048] if needed, or pass slice to hc_write_norm
            branch_shared = ax.dsl.create_tensor(
                (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_branch_rs",
            )
            ax.dsl.move(branch_local, r=branch_shared[start:stop])
            branch_for_hc = branch_shared

    # 7) Fused HC attn write + FFN HC read (zero res_mid DDR reload!)
    if hc_private:
        normed_local = ax.dsl.create_tensor((per_core, BRANCHES, HIDDEN), ax.bf16, name="opt_pre_qsa_ffn_norm_priv")
        hc_write_norm(
            res_in, branch_for_hc, injection_attn, hc_ffn[0], banks, res_mid,
            normed_local, None, start, stop, tile=_env_int("Q38_R43_HC_TILE", 32), write_all=False,
        )
        hc_read_from_normed_private(
            normed_local, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop, tag="qsa_ffn",
        )
        axd.pub(mixed_ffn)
        axd.pub(injection_ffn)
        axd.sub(mixed_ffn)
        axd.sub(injection_ffn)
    elif hc_opt:
        normed_local = ax.dsl.create_tensor((per_core, BRANCHES, HIDDEN), ax.bf16, name="opt_pre_qsa_ffn_norm_loc")
        normed_all = ax.dsl.create_tensor((rows, BRANCHES, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="opt_pre_qsa_ffn_norm_all")
        hc_write_norm(
            res_in, branch_for_hc, injection_attn, hc_ffn[0], banks, res_mid,
            normed_local, normed_all, start, stop, tile=16, write_all=True,
        )
        hc_read_from_normed(
            normed_local, normed_all, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop, tag="qsa_ffn",
        )
        axd.pub(mixed_ffn)
        axd.sub(mixed_ffn)
        axd.pub(injection_ffn)
        axd.sub(injection_ffn)
    else:
        from sgl_kernel_axera.models.qwen38_fn.model import _hc_write_tiled
        from sgl_kernel_axera.models.qwen38_fn.pre_qsa_v2 import _hc_read_rows
        _hc_write_tiled(
            res_in[start:stop], branch_for_hc[start:stop], injection_attn[start:stop],
            hc_attn, banks, per_core, "attn", out=res_mid[start:stop], hc_tile=16,
        )
        _hc_read_rows(res_mid, hc_ffn, banks, mixed_ffn, injection_ffn, start, stop)
    return res_mid


def make_pre_qsa_opt_kernel(run_mode="CRUN"):
    return create_kernel(pre_qsa_opt_value, _weight_names(), run_mode=run_mode)


if __name__ == "__main__":
    import argparse, inspect, json, shutil, time, torch
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/manifest.json"))
    args = ap.parse_args()

    from build_q4a35 import make_tensor  # noqa
    ax.init(chip_num=1)
    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_qsa"]
    kernel = make_pre_qsa_opt_kernel(run_mode="CRUN")[4, 4]
    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and param.default is inspect.Parameter.empty:
            pos_args.append(t)
        else:
            kw_args[pname] = t
    t0 = time.monotonic()
    built = Path(str(kernel.compile(*pos_args, **kw_args)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size} B) in {time.monotonic()-t0:.1f}s", flush=True)
