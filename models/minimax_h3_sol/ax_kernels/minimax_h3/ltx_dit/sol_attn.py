"""LTX-2.5 32-head Diagonal-Threshold Sol-Attn AX8860 DSL kernels (Core/Head-Major).

Implements the exact Sol-H3-Spark Stage 2 video self-attention sparse kernel
contract (``BLOCK = 64``, ``thresh_type = "diag"``, ``taus = (1.0, 1.25, 1.5)``,
per-head independent routing on 32 heads = 8 heads/core across 4 AX8860 cores,
with zero cross-core synchronization and 100% on-device dynamic exact worklist).

Uses 3 single-launch kernels over Core/Head-Major persistent workspaces
(``[core_num, local_heads, capacity_blocks, ...]``) to eliminate full-tensor
CPU padding round-trips, cross-chunk launch overhead, and redundant DDR
summary reloads across all 48 layers x 3 steps:

1. ``ltx_sol_attn_chunk_repack_kernel``: single-launch repack that streams
   zero-copy device ``q/k/v`` (plus only a single ``<= block_size`` device-padded
   tail block) in bounded 512-token sequential Q -> K -> V tiles, writing
   contiguous Core/Head-Major ``q_blks`` (pre-scaled), ``k_blks``, ``v_blks``
   and per-block summaries ``qbar``, ``kc``, ``vc``.
2. ``ltx_sol_attn_stats_thresh_kernel``: single-launch 64-block batched
   reduction over clamped ``kc`` and ``qbar`` summaries to compute per-head
   ``(kc_mean, kc_var_diag)`` and contiguous Core/Head-Major diagonal thresholds
   ``threshold[core, hl, qb] = mean + tau * sqrt(max(var, 0) + 1e-6)`` in
   ``log2`` units (matching ``triton_ref/preprocess.py``).
3. ``ltx_sol_attn_forward_kernel``: single-launch full-sequence forward keeping
   each head's ``kc_h / vc_h / thr_h`` resident in OCM across all query chunks,
   with chunk-wide approximate routing MatMuls (``M=256`` grouped exact KV union
   + on-device adaptive overlap gate for ``cap >= 512`` by default, or baseline
   ``M=512``/per-QB when ``LTX_SOL_ADAPTIVE_GROUP_EXACT=0``), in-place BF16
   ``approx_buf`` softmax, native ``AxGreater/AxEqual`` UINT16 masks, hardware
   ``ax.dsl.nonzero`` worklist compaction, fused ``exp_sum`` + in-place
   ``output_add_assign`` accumulation, and wide Head-Major exact KV batches.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Optional

import numpy as np
import torch

from axnn.dsl import util as axdsl_util
import axnn.dsl as ax

from ..common import _require_bf16
from ..norm3d_common import _check_same_device
from ..runtime import ensure_brun_session
from .common import _ltx_scalar_i32

LTX_SOL_BLOCK = 64
LTX_SOL_GROUP = 32
LTX_SOL_STREAM_CHUNK_BLOCKS = 8  # 8 * 64 = 512 tokens per OCM repack/routing tile (~2.2 MiB peak OCM)
LTX_SOL_THRESHOLD_EPS = 1e-6
LTX_SOL_MAX_FLOOR = -1e10
LTX_SOL_MASK_NEG = -1e20
LOG2_E = 1.4426950408889634


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    """Parse boolean environment toggle (default enabled; 0/false/no/off disables)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _gt_mask_u16(left, right):
    """Return native UINT16 0/1 mask for ``left > right`` in one compare op."""
    return axdsl_util.op_convert("AxGreater", {}, {"x": left, "y": right}, {"r": None})


def _ge_mask_u16(left, right):
    """Return native UINT16 0/1 mask for ``left >= right`` in one compare op."""
    return axdsl_util.op_convert("AxGreaterOrEqual", {}, {"x": left, "y": right}, {"r": None})


def _eq_mask_u16(left, right):
    """Return native UINT16 0/1 mask for ``left == right`` in one compare op."""
    return axdsl_util.op_convert("AxEqual", {}, {"x": left, "y": right}, {"r": None})


def _abs_le_one_mask_u16(a, b):
    """Return UINT16 0/1 mask for ``|a - b| <= 1`` via native AxEqual compares."""
    # sub: a, b INT32 -> d INT32.
    d = ax.dsl.sub(a, b, output_dtype=ax.int32)
    # Full-rank constants avoid scalar/broadcast ambiguity in nested DSL graphs;
    # {-1, 0, 1} are mutually exclusive so their sum is strictly 0 or 1.
    eq_m1 = _eq_mask_u16(d, ax.dsl.full(d.shape, dtype=ax.int32, fill_value=-1))
    eq_0 = _eq_mask_u16(d, ax.dsl.full(d.shape, dtype=ax.int32, fill_value=0))
    eq_p1 = _eq_mask_u16(d, ax.dsl.full(d.shape, dtype=ax.int32, fill_value=1))
    return ax.dsl.add(ax.dsl.add(eq_m1, eq_0, output_dtype=ax.uint16), eq_p1, output_dtype=ax.uint16)


def _matmul_m_split(a, b, *, m_splits: int, transposed: bool, output_dtype, output_add_assign: bool = False, r=None):
    """Split a narrow-N BF16 matmul along M across multiple AX8860 CONV engines."""
    if output_add_assign and r is None:
        raise ValueError("output_add_assign=True requires r")
    m_rows = a.shape[0]
    n_cols = b.shape[0] if transposed else b.shape[1]
    if m_splits <= 1 or m_rows < m_splits or (m_rows % m_splits) != 0:
        if r is None:
            return ax.dsl.matmul(a, b, transposed=transposed, output_dtype=output_dtype)
        ax.dsl.matmul(a, b, transposed=transposed, output_dtype=output_dtype, output_add_assign=output_add_assign, r=r)
        return r
    out = ax.dsl.create_tensor((m_rows, n_cols), dtype=output_dtype) if r is None else r
    m_part = m_rows // m_splits
    for mi in range(m_splits):
        m0 = mi * m_part
        m1 = m0 + m_part
        ax.dsl.matmul(
            a[m0:m1],
            b,
            transposed=transposed,
            output_dtype=output_dtype,
            output_add_assign=output_add_assign,
            r=out[m0:m1],
        )
    return out


def _select_qk_m_splits(m_rows: int, n_cols: int) -> int:
    """Return CONV M-split count for QK matmul when N is too narrow to saturate 4 engines."""
    if m_rows < 64:
        return 1
    if n_cols <= 128 and (m_rows % 4 == 0):
        return 4
    if n_cols <= 256 and (m_rows % 2 == 0):
        return 2
    return 1


def _reduce_max_row_4way(scores_2d):
    """Split row-wise max into 4 M-shards for parallel TENG execution on compact score tiles."""
    m_rows, k_len = scores_2d.shape
    if m_rows * k_len <= 131072 and m_rows >= 64 and (m_rows % 4 == 0):
        m_part = m_rows // 4
        out = ax.dsl.create_tensor((m_rows, 1), dtype=scores_2d.dtype)
        for mi in range(4):
            m0 = mi * m_part
            m1 = m0 + m_part
            ax.dsl.max(scores_2d[m0:m1], dim=-1, keepdim=True, r=out[m0:m1])
        return out
    return ax.dsl.max(scores_2d, dim=-1, keepdim=True)


def _select_pv_m_splits(m_rows: int, k_len: int, head_dim: int, *, pretransposed: bool = False) -> int:
    """Return CONV M-split count for PV matmul (D <= 128)."""
    if head_dim > 128 or m_rows < 64:
        return 1
    if k_len < 512 and (m_rows % 4 == 0):
        return 4
    if (pretransposed or k_len <= 1024) and (m_rows % 2 == 0):
        return 2
    return 1


def _online_exact_update(ex_scores, v_blk, row_max, row_sum, acc):
    """Apply one BF16 online-softmax exact update with fused exp_sum and in-place acc."""
    block_size = ex_scores.shape[0]
    # max: ex_scores [B,K] BF16 -> ex_tile_max [B,1] FP32.
    ex_tile_max = ax.dsl.cast(ax.dsl.max(ex_scores, dim=-1, keepdim=True), dtype=ax.fp32)
    # maximum: row_max [B,1] FP32, ex_tile_max [B,1] FP32 -> ex_new_max [B,1] FP32.
    ex_new_max = ax.dsl.maximum(row_max, ex_tile_max, output_dtype=ax.fp32)
    # sub/exp: row_max [B,1] FP32 - ex_new_max [B,1] FP32 -> ex_alpha [B,1] FP32.
    ex_alpha = ax.dsl.exp(ax.dsl.sub(row_max, ex_new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
    # sub (in-place): ex_scores [B,K] BF16 -= ex_new_max [B,1] BF16.
    # Overwriting ex_scores in place avoids a second 1 MiB OCM buffer and eliminates
    # the ~26 us CONV stall caused by OCM pressure in the exact KV loop.
    ax.dsl.sub(ex_scores, ax.dsl.cast(ex_new_max, dtype=ax.bf16), output_dtype=ax.bf16, r=ex_scores)
    # Dual exp (BF16 + FP32) with keepdim=False triggers AxExp_AxExp_AxReduceSum_to_exp_sum fusion.
    # exp: ex_scores [B,K] BF16 -> ex_probs_bf16 [B,K] BF16, ex_probs_fp32 [B,K] FP32.
    ex_probs_bf16 = ax.dsl.exp(ex_scores, output_dtype=ax.bf16)
    ex_probs_fp32 = ax.dsl.exp(ex_scores, output_dtype=ax.fp32)
    # sum: ex_probs_fp32 [B,K] FP32 -> ex_sum [B,1] FP32.
    ex_sum = ax.dsl.sum(ex_probs_fp32, dim=-1, keepdim=False, output_dtype=ax.fp32).reshape(block_size, 1)
    # mul/add: row_sum [B,1] FP32 * ex_alpha [B,1] FP32 + ex_sum [B,1] FP32 -> row_sum [B,1] FP32.
    ax.dsl.add(ax.dsl.mul(row_sum, ex_alpha, output_dtype=ax.fp32), ex_sum, output_dtype=ax.fp32, r=row_sum)
    # mul: acc [B,D] FP32 * ex_alpha [B,1] FP32 -> acc [B,D] FP32.
    ax.dsl.mul(acc, ex_alpha, output_dtype=ax.fp32, r=acc)
    # matmul: ex_probs_bf16 [B,K] BF16 @ v_blk [K,D] BF16 -> acc [B,D] FP32 (in-place add-assign).
    ax.dsl.matmul(ex_probs_bf16, v_blk, transposed=False, output_dtype=ax.fp32, output_add_assign=True, r=acc)
    ax.dsl.move(ex_new_max, r=row_max)
    return row_max, row_sum, acc


def _online_exact_update_bf16max(ex_scores, v_blk, row_max_bf16, row_sum, acc):
    """Exact online-softmax update keeping ``row_max`` in BF16.

    Because ``ex_scores`` and ``approx_buf`` are BF16, the running row maximum
    is always an exact BF16 value. Keeping ``row_max_bf16`` in BF16 eliminates
    two per-batch FP32<->BF16 casts with zero mathematical precision loss.
    """
    block_size, k_len = ex_scores.shape
    head_dim = v_blk.shape[1]
    ex_tile_max = _reduce_max_row_4way(ex_scores)
    ex_new_max = ax.dsl.maximum(row_max_bf16, ex_tile_max, output_dtype=ax.bf16)
    ex_alpha = ax.dsl.exp(ax.dsl.sub(row_max_bf16, ex_new_max, output_dtype=ax.fp32), output_dtype=ax.fp32)
    ax.dsl.sub(ex_scores, ex_new_max, output_dtype=ax.bf16, r=ex_scores)
    ex_probs_bf16 = ax.dsl.exp(ex_scores, output_dtype=ax.bf16)
    ex_probs_fp32 = ax.dsl.exp(ex_scores, output_dtype=ax.fp32)
    ex_sum = ax.dsl.sum(ex_probs_fp32, dim=-1, keepdim=False, output_dtype=ax.fp32).reshape(block_size, 1)
    ax.dsl.add(ax.dsl.mul(row_sum, ex_alpha, output_dtype=ax.fp32), ex_sum, output_dtype=ax.fp32, r=row_sum)
    ax.dsl.mul(acc, ex_alpha, output_dtype=ax.fp32, r=acc)
    pv_splits = _select_pv_m_splits(block_size, k_len, head_dim)
    if pv_splits > 1:
        v_blk_t = ax.dsl.transpose(v_blk, perm=(1, 0))
        _matmul_m_split(
            ex_probs_bf16,
            v_blk_t,
            m_splits=pv_splits,
            transposed=True,
            output_dtype=ax.fp32,
            output_add_assign=True,
            r=acc,
        )
    else:
        ax.dsl.matmul(ex_probs_bf16, v_blk, transposed=False, output_dtype=ax.fp32, output_add_assign=True, r=acc)
    ax.dsl.move(ex_new_max, r=row_max_bf16)
    return row_max_bf16, row_sum, acc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_SOL_REPACK_DUMP_PATH", "/tmp/minimax_h3_ltx_sol_repack"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_sol_attn_chunk_repack_kernel(
    q_main,
    k_main,
    v_main,
    tail_q,
    tail_k,
    tail_v,
    block_lengths,
    q_blks,
    k_blks,
    v_blks,
    qbar,
    kc,
    vc,
    scale_f,
    block_size,
    has_tail_blk,
):
    """4-core single-launch repack into Core/Head-Major workspaces.

    Streams ``q_main/k_main/v_main [main_tokens, H, D]`` plus optional zero-padded
    ``tail_q/k/v [block_size, H, D]`` in bounded ``<= 8``-block (512-token) sequential
    Q -> K -> V OCM tiles (~2.2 MiB peak OCM) and writes contiguous per-head slices
    into ``[core_num, local_heads, capacity_blocks, B, D]`` and
    ``[core_num, local_heads, capacity_blocks, D]`` via ``ax.dsl.dynamic_st``.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    main_tokens, heads, head_dim = q_main.shape
    assert k_main.shape == (main_tokens, heads, head_dim)
    assert v_main.shape == (main_tokens, heads, head_dim)
    assert tail_q.shape == (block_size, heads, head_dim)
    assert tail_k.shape == (block_size, heads, head_dim)
    assert tail_v.shape == (block_size, heads, head_dim)
    assert main_tokens % block_size == 0
    assert heads % core_num == 0

    main_blocks = main_tokens // block_size
    local_heads = heads // core_num
    capacity_blocks = q_blks.shape[2]
    assert block_lengths.shape == (capacity_blocks,)
    assert q_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert k_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert v_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert qbar.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert kc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert vc.shape == (core_num, local_heads, capacity_blocks, head_dim)

    h0 = core_id * local_heads
    h1 = h0 + local_heads

    q_core = q_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    k_core = k_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    v_core = v_blks[core_id : core_id + 1].reshape(local_heads, capacity_blocks, block_size, head_dim)
    qbar_core = qbar[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    kc_core = kc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    vc_core = vc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)

    q_core_flat = q_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    k_core_flat = k_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    v_core_flat = v_blks[core_id : core_id + 1].reshape(local_heads * capacity_blocks, block_size, head_dim)
    qbar_core_flat = qbar[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)
    kc_core_flat = kc[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)
    vc_core_flat = vc[core_id : core_id + 1].reshape(local_heads * capacity_blocks, head_dim)

    scale_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(scale_f))
    blens = ax.dsl.load(block_lengths)
    # reciprocal: blens [capacity_blocks] FP32 -> inv_blens [capacity_blocks] FP32.
    inv_blens = ax.dsl.reciprocal(blens, output_dtype=ax.fp32)
    zero_u32 = ax.dsl.zeros((1,), dtype=ax.uint32)

    def _store_static_tile(q_tile, k_tile, v_tile, inv_b, b0: int, nb: int, tag: str):
        # Static-offset store uses select_scatter along dim=0 on [local_heads*cap_N, ...],
        # avoiding AxDynamicSt's multi-thread 0-unit SDMA split when nb < num_threads (e.g. nb=1).
        rows_u32 = ax.dsl.from_numpy(
            (
                np.arange(local_heads, dtype=np.uint32)[:, None] * capacity_blocks
                + (b0 + np.arange(nb, dtype=np.uint32))[None, :]
            ).reshape(local_heads * nb),
            prefix=f"rp_sr_{tag}",
        )
        # Q stage: [nb, B, local_heads, D] BF16 -> [local_heads*nb, B, D] BF16 + [local_heads*nb, D] FP32.
        q_scaled_t = ax.dsl.transpose(ax.dsl.mul(q_tile, scale_bf16, output_dtype=ax.bf16), perm=(2, 0, 1, 3)).reshape(
            local_heads * nb, block_size, head_dim
        )
        ax.dsl.select_scatter(q_scaled_t, rows_u32, dim=0, r=q_core_flat)
        q_bar = ax.dsl.transpose(
            ax.dsl.mul(ax.dsl.sum(q_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
            perm=(1, 0, 2),
        ).reshape(local_heads * nb, head_dim)
        ax.dsl.select_scatter(q_bar, rows_u32, dim=0, r=qbar_core_flat)

        # K stage: [nb, B, local_heads, D] BF16 -> [local_heads*nb, B, D] BF16 + [local_heads*nb, D] BF16.
        k_t = ax.dsl.transpose(k_tile, perm=(2, 0, 1, 3)).reshape(local_heads * nb, block_size, head_dim)
        ax.dsl.select_scatter(k_t, rows_u32, dim=0, r=k_core_flat)
        kc_bf16 = ax.dsl.transpose(
            ax.dsl.cast(
                ax.dsl.mul(ax.dsl.sum(k_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
                dtype=ax.bf16,
            ),
            perm=(1, 0, 2),
        ).reshape(local_heads * nb, head_dim)
        ax.dsl.select_scatter(kc_bf16, rows_u32, dim=0, r=kc_core_flat)

        # V stage: [nb, B, local_heads, D] BF16 -> [local_heads*nb, B, D] BF16 + [local_heads*nb, D] BF16.
        v_t = ax.dsl.transpose(v_tile, perm=(2, 0, 1, 3)).reshape(local_heads * nb, block_size, head_dim)
        ax.dsl.select_scatter(v_t, rows_u32, dim=0, r=v_core_flat)
        vc_bf16 = ax.dsl.transpose(
            ax.dsl.cast(ax.dsl.sum(v_tile, dim=1, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16),
            perm=(1, 0, 2),
        ).reshape(local_heads * nb, head_dim)
        ax.dsl.select_scatter(vc_bf16, rows_u32, dim=0, r=vc_core_flat)

    sub_blocks = min(main_blocks, LTX_SOL_STREAM_CHUNK_BLOCKS)
    full_tiles = main_blocks // sub_blocks
    rem_blocks = main_blocks - full_tiles * sub_blocks

    if full_tiles == 1:
        # Fast path when entire main_tokens fits in one <= 512-token tile.
        t1 = sub_blocks * block_size
        inv_b = inv_blens[:sub_blocks].reshape(sub_blocks, 1, 1)
        q_tile = ax.dsl.load(q_main[:t1, h0:h1, :]).reshape(sub_blocks, block_size, local_heads, head_dim)
        k_tile = ax.dsl.load(k_main[:t1, h0:h1, :]).reshape(sub_blocks, block_size, local_heads, head_dim)
        v_tile = ax.dsl.load(v_main[:t1, h0:h1, :]).reshape(sub_blocks, block_size, local_heads, head_dim)
        _store_static_tile(q_tile, k_tile, v_tile, inv_b, 0, sub_blocks, "f1")
    elif full_tiles > 1:
        sub_tokens = sub_blocks * block_size
        q_main_rows = q_main.reshape(main_tokens * core_num, local_heads, head_dim)
        k_main_rows = k_main.reshape(main_tokens * core_num, local_heads, head_dim)
        v_main_rows = v_main.reshape(main_tokens * core_num, local_heads, head_dim)
        tok_lane_u32 = ax.dsl.from_numpy(np.arange(sub_tokens, dtype=np.uint32) * core_num + core_id, prefix="rp_tl_u")
        sub_blk_lane_u32 = ax.dsl.from_numpy(np.arange(sub_blocks, dtype=np.uint32), prefix="rp_sbl_u")
        sub_blk_stride_i32 = _ltx_scalar_i32(sub_blocks, "rp_sbs")
        row_stride_i32 = _ltx_scalar_i32(sub_tokens * core_num, "rp_rs")
        sub_nb_u32 = ax.dsl.full((1,), dtype=ax.uint32, fill_value=sub_blocks)

        def tile_body(tile_i, q_c, k_c, v_c, qb_c, kc_c, vc_c):
            b0_u32 = ax.dsl.cast(ax.dsl.mul(tile_i, sub_blk_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)
            row_off_u32 = ax.dsl.cast(ax.dsl.mul(tile_i, row_stride_i32, output_dtype=ax.int32), dtype=ax.uint32)
            rows_u32 = ax.dsl.add(tok_lane_u32, row_off_u32, output_dtype=ax.uint32)
            inv_b = ax.dsl.index_select(
                inv_blens, ax.dsl.add(sub_blk_lane_u32, b0_u32, output_dtype=ax.uint32), dim=0
            ).reshape(sub_blocks, 1, 1)

            # Stage Q -> K -> V sequentially so only one 1.0 MiB input tile is live in OCM.
            q_tile = ax.dsl.index_select(q_main_rows, rows_u32, dim=0).reshape(
                sub_blocks, block_size, local_heads, head_dim
            )
            q_scaled_t = ax.dsl.transpose(ax.dsl.mul(q_tile, scale_bf16, output_dtype=ax.bf16), perm=(2, 0, 1, 3))
            ax.dsl.dynamic_st(q_scaled_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=q_c)
            q_bar = ax.dsl.transpose(
                ax.dsl.mul(ax.dsl.sum(q_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32),
                perm=(1, 0, 2),
            )
            ax.dsl.dynamic_st(q_bar, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=qb_c)

            k_tile = ax.dsl.index_select(k_main_rows, rows_u32, dim=0).reshape(
                sub_blocks, block_size, local_heads, head_dim
            )
            k_t = ax.dsl.transpose(k_tile, perm=(2, 0, 1, 3))
            ax.dsl.dynamic_st(k_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=k_c)
            kc_bf16 = ax.dsl.transpose(
                ax.dsl.cast(
                    ax.dsl.mul(
                        ax.dsl.sum(k_tile, dim=1, keepdim=False, output_dtype=ax.fp32), inv_b, output_dtype=ax.fp32
                    ),
                    dtype=ax.bf16,
                ),
                perm=(1, 0, 2),
            )
            ax.dsl.dynamic_st(kc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=kc_c)

            v_tile = ax.dsl.index_select(v_main_rows, rows_u32, dim=0).reshape(
                sub_blocks, block_size, local_heads, head_dim
            )
            v_t = ax.dsl.transpose(v_tile, perm=(2, 0, 1, 3))
            ax.dsl.dynamic_st(v_t, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=v_c)
            vc_bf16 = ax.dsl.transpose(
                ax.dsl.cast(ax.dsl.sum(v_tile, dim=1, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16),
                perm=(1, 0, 2),
            )
            ax.dsl.dynamic_st(vc_bf16, zero_u32, b0_u32, sub_nb_u32, dim=(1,), r=vc_c)
            return q_c, k_c, v_c, qb_c, kc_c, vc_c

        t_idx = _ltx_scalar_i32(0, "rp_ti")
        t_zero = _ltx_scalar_i32(0, "rp_tz")
        t_stop = _ltx_scalar_i32(full_tiles, "rp_ts")
        t_step = _ltx_scalar_i32(1, "rp_tst")
        ax.dsl.range(t_idx, t_zero, t_stop, t_step, tile_body, q_core, k_core, v_core, qbar_core, kc_core, vc_core)

    if rem_blocks > 0:
        b0 = full_tiles * sub_blocks
        t0 = b0 * block_size
        t1 = main_tokens
        inv_b = inv_blens[b0:main_blocks].reshape(rem_blocks, 1, 1)
        q_tile = ax.dsl.load(q_main[t0:t1, h0:h1, :]).reshape(rem_blocks, block_size, local_heads, head_dim)
        k_tile = ax.dsl.load(k_main[t0:t1, h0:h1, :]).reshape(rem_blocks, block_size, local_heads, head_dim)
        v_tile = ax.dsl.load(v_main[t0:t1, h0:h1, :]).reshape(rem_blocks, block_size, local_heads, head_dim)
        _store_static_tile(q_tile, k_tile, v_tile, inv_b, b0, rem_blocks, "rem")

    if has_tail_blk:
        inv_b = inv_blens[main_blocks : main_blocks + 1].reshape(1, 1, 1)
        q_tile = ax.dsl.load(tail_q[:, h0:h1, :]).reshape(1, block_size, local_heads, head_dim)
        k_tile = ax.dsl.load(tail_k[:, h0:h1, :]).reshape(1, block_size, local_heads, head_dim)
        v_tile = ax.dsl.load(tail_v[:, h0:h1, :]).reshape(1, block_size, local_heads, head_dim)
        _store_static_tile(q_tile, k_tile, v_tile, inv_b, main_blocks, 1, "tail")

    return q_blks, k_blks, v_blks, qbar, kc, vc


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_SOL_STATS_DUMP_PATH", "/tmp/minimax_h3_ltx_sol_stats"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_sol_attn_stats_thresh_kernel(
    qbar,
    kc,
    valid_blocks_t,
    threshold_out,
    tau_f,
    scale_f,
):
    """4-core single-launch key centroid stats + per-block diagonal thresholds.

    Reads Core/Head-Major ``kc`` and ``qbar`` ``[core_num, local_heads, capacity_blocks, D]``
    with clamped indices (immune to uninitialized/NaN trailing capacity slots) and writes
    contiguous ``threshold_out [core_num, local_heads, capacity_blocks]`` in one store.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    c_dim, local_heads, capacity_blocks, head_dim = kc.shape
    assert c_dim == core_num
    assert qbar.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert threshold_out.shape == (core_num, local_heads, capacity_blocks)

    kc_core = kc[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    qbar_core = qbar[core_id : core_id + 1].reshape(local_heads, capacity_blocks, head_dim)
    thr_core = threshold_out[core_id : core_id + 1].reshape(local_heads, capacity_blocks)

    valid_blocks_i32 = ax.dsl.load(valid_blocks_t)
    one_i = _ltx_scalar_i32(1, "st_one")
    last_valid_i32 = ax.dsl.sub(valid_blocks_i32, one_i, output_dtype=ax.int32)

    tile_blocks = min(capacity_blocks, 64)
    sum_kc = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)
    sum_kc2 = ax.dsl.zeros((local_heads, head_dim), dtype=ax.fp32)

    for b0 in range(0, capacity_blocks, tile_blocks):
        b1 = min(b0 + tile_blocks, capacity_blocks)
        tb = b1 - b0
        tile_lane = ax.dsl.from_numpy(np.arange(b0, b1, dtype=np.int32), prefix=f"st_tl_{b0}")
        safe_idx_u32 = ax.dsl.cast(ax.dsl.minimum(tile_lane, last_valid_i32), dtype=ax.uint32)
        kc_tile = ax.dsl.index_select(kc_core, safe_idx_u32, dim=1)
        tile_valid_f = ax.dsl.cast(_gt_mask_u16(valid_blocks_i32, tile_lane), dtype=ax.fp32).reshape(1, tb, 1)
        # cast/mul: kc_tile [local_heads, tb, D] BF16 -> kc_q [local_heads, tb, D] FP32.
        kc_q = ax.dsl.mul(ax.dsl.cast(kc_tile, dtype=ax.fp32), tile_valid_f, output_dtype=ax.fp32)
        # sum/add: kc_q [local_heads, tb, D] FP32 -> sum_kc, sum_kc2 [local_heads, D] FP32.
        ax.dsl.add(sum_kc, ax.dsl.sum(kc_q, dim=1, keepdim=False, output_dtype=ax.fp32), output_dtype=ax.fp32, r=sum_kc)
        ax.dsl.add(
            sum_kc2,
            ax.dsl.sum(ax.dsl.mul(kc_q, kc_q, output_dtype=ax.fp32), dim=1, keepdim=False, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
            r=sum_kc2,
        )

    # reciprocal/mul/sub/maximum: compute per-head kc_mean, kc_var [local_heads, 1, D] FP32.
    inv_n = ax.dsl.reciprocal(ax.dsl.cast(valid_blocks_i32, dtype=ax.fp32), output_dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), dtype=ax.fp32)
    kc_mean_2d = ax.dsl.mul(sum_kc, inv_n, output_dtype=ax.fp32)
    kc_mean = kc_mean_2d.reshape(local_heads, 1, head_dim)
    kc_var_raw = ax.dsl.sub(
        ax.dsl.mul(sum_kc2, inv_n, output_dtype=ax.fp32),
        ax.dsl.mul(kc_mean_2d, kc_mean_2d, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    kc_var = ax.dsl.maximum(kc_var_raw, zero_f, output_dtype=ax.fp32).reshape(local_heads, 1, head_dim)

    scale_log2_val = float(scale_f * LOG2_E)
    scale_log2 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale_log2_val)
    scale_log2_sq = ax.dsl.full((1,), dtype=ax.fp32, fill_value=scale_log2_val * scale_log2_val)
    tau_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(tau_f))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=LTX_SOL_THRESHOLD_EPS)

    thr_tiles = []
    for b0 in range(0, capacity_blocks, tile_blocks):
        b1 = min(b0 + tile_blocks, capacity_blocks)
        tile_lane = ax.dsl.from_numpy(np.arange(b0, b1, dtype=np.int32), prefix=f"st_ql_{b0}")
        safe_idx_u32 = ax.dsl.cast(ax.dsl.minimum(tile_lane, last_valid_i32), dtype=ax.uint32)
        q_bar = ax.dsl.index_select(qbar_core, safe_idx_u32, dim=1)
        # mul/sum/mul: q_bar [local_heads, tb, D] FP32 * kc_mean -> mean_s [local_heads, tb] FP32.
        mean_s = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(q_bar, kc_mean, output_dtype=ax.fp32), dim=-1, keepdim=False, output_dtype=ax.fp32),
            scale_log2,
            output_dtype=ax.fp32,
        )
        # mul/sum/mul: q_bar^2 * kc_var -> var_s [local_heads, tb] FP32.
        q_bar_sq = ax.dsl.mul(q_bar, q_bar, output_dtype=ax.fp32)
        var_s = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(q_bar_sq, kc_var, output_dtype=ax.fp32), dim=-1, keepdim=False, output_dtype=ax.fp32),
            scale_log2_sq,
            output_dtype=ax.fp32,
        )
        # maximum/add/sqrt/mul/add -> thr [local_heads, tb] FP32.
        std_s = ax.dsl.sqrt(
            ax.dsl.add(ax.dsl.maximum(var_s, zero_f, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        thr = ax.dsl.add(mean_s, ax.dsl.mul(tau_t, std_s, output_dtype=ax.fp32), output_dtype=ax.fp32)
        thr_tiles.append(thr)

    thr_all = thr_tiles[0] if len(thr_tiles) == 1 else ax.dsl.concat(*thr_tiles, dim=1)
    ax.dsl.store(thr_all, r=thr_core)
    return threshold_out


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LTX_SOL_FWD_DUMP_PATH", "/tmp/minimax_h3_ltx_sol_fwd"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def ltx_sol_attn_forward_kernel(
    q_blks,
    k_blks,
    v_blks,
    kc,
    vc,
    threshold,
    block_lengths,
    valid_blocks_t,
    valid_tokens_t,
    out_buf,
    k_batch,
    sink_start_block,
    sink_end_block,
    has_sink,
    has_tail_pad,
    has_capacity_pad,
    enable_grouped_exact=True,
    overlap_gate=-1.0,
    max_q_group=4,
):
    """4-core single-launch per-head Sol-Attn forward over the full sequence.

    Reads Core/Head-Major ``q_blks/k_blks/v_blks`` ``[core_num, local_heads, cap_N, B, D]``
    and keeps each head's ``kc_h / vc_h / thr_h`` (~400 KiB) resident in OCM across all
    ``valid_blocks`` query blocks, eliminating repeated chunk launches and 75-91x redundant
    DDR summary reloads.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    c_dim, local_heads, capacity_blocks, block_size, head_dim = q_blks.shape
    heads = core_num * local_heads
    assert c_dim == core_num
    assert k_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert v_blks.shape == (core_num, local_heads, capacity_blocks, block_size, head_dim)
    assert kc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert vc.shape == (core_num, local_heads, capacity_blocks, head_dim)
    assert threshold.shape == (core_num, local_heads, capacity_blocks)
    assert out_buf.shape == (capacity_blocks * block_size, heads, head_dim)

    h0 = core_id * local_heads

    log2_e_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=LOG2_E)
    neg_mask_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=LTX_SOL_MASK_NEG)
    max_floor_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=LTX_SOL_MAX_FLOOR)
    one_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=1.0)
    one_i32 = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)
    one_u16 = ax.dsl.full((1,), dtype=ax.uint16, fill_value=1)

    valid_blocks_i32 = ax.dsl.load(valid_blocks_t)
    valid_tokens_i32 = ax.dsl.load(valid_tokens_t) if has_tail_pad else None

    b_stride = _ltx_scalar_i32(block_size, "sf_bs")
    b_heads_stride = _ltx_scalar_i32(block_size * heads, "sf_bhs")
    h0_i32 = _ltx_scalar_i32(h0, "sf_h0")
    cap_blocks_i32 = _ltx_scalar_i32(capacity_blocks, "sf_cap")
    kb_i32 = _ltx_scalar_i32(k_batch, "sf_kb")
    kb_m1_i32 = _ltx_scalar_i32(k_batch - 1, "sf_kbm1")
    # k_batch is a power of 2 (1, 4, 8, 16, or 32), so 1.0 / k_batch is exact in IEEE FP32
    # and floor((exact_count + k_batch - 1) * inv_kb) implements exact integer ceil division.
    inv_kb_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(k_batch))

    tok_lane_i32 = (
        ax.dsl.from_numpy(np.arange(block_size, dtype=np.int32), prefix="sf_tl_i").reshape(1, block_size)
        if has_tail_pad
        else None
    )
    blk_lane_i32 = ax.dsl.from_numpy(np.arange(capacity_blocks, dtype=np.int32), prefix="sf_bl_i")
    batch_lane_i32 = ax.dsl.from_numpy(np.arange(k_batch, dtype=np.int32), prefix="sf_kbl_i")
    nz_tail_pad_i32 = ax.dsl.zeros((k_batch,), dtype=ax.int32)
    sink_s_i32 = _ltx_scalar_i32(sink_start_block, "sf_ss") if has_sink else None
    sink_e_i32 = _ltx_scalar_i32(sink_end_block, "sf_se") if has_sink else None

    blens_1d = ax.dsl.load(block_lengths)
    block_size_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(block_size))
    # Snake-strided cross-core head assignment ([0,7,8,15,...] for core 0 at 4 cores)
    # balances per-head sparsity skew across cores while remaining 100% ABI-compatible
    # with the [core_num, local_heads, capacity_blocks, ...] workspace layout.
    head_ids = np.array(
        [hl * core_num + (core_id if (hl % 2 == 0) else (core_num - 1 - core_id)) for hl in range(local_heads)],
        dtype=np.int32,
    )
    head_map_i32 = ax.dsl.from_numpy(head_ids, prefix=f"sf_hm_c{core_id}")
    q_core_flat = q_blks.reshape(heads * capacity_blocks, block_size, head_dim)
    k_core_flat = k_blks.reshape(heads * capacity_blocks, block_size, head_dim)
    v_core_flat = v_blks.reshape(heads * capacity_blocks, block_size, head_dim)
    kc_core = kc.reshape(heads, capacity_blocks, head_dim)
    vc_core = vc.reshape(heads, capacity_blocks, head_dim)
    thr_core = threshold.reshape(heads, capacity_blocks)
    kc_core_flat = kc_core.reshape(heads * capacity_blocks, head_dim)
    vc_core_flat = vc_core.reshape(heads * capacity_blocks, head_dim)
    thr_core_flat = thr_core.reshape(heads * capacity_blocks)
    out_flat = out_buf.reshape(capacity_blocks * block_size * heads, head_dim)

    # Fast path (default grouped mode: enable_grouped_exact=True, overlap_gate < 0, max_q_group >= 2):
    # - Amortizes Phase 1 approximate routing over P=8 (or 4/2) query blocks (M=512 at B=64)
    #   with a merged [2*P, D] @ [cap_N, D].T two-term BF16 (q_hi + q_lo) routing matmul.
    # - Uses rotated cross-core Q-chunk striding ((core_id + h) % core_num) across all heads to
    #   eliminate per-head sparsity skew across cores (imbalance ~1.002x vs 1.046x snake / 1.365x contiguous).
    # - Evaluates Phase 2 in a single-copy sub-loop of G=2 exact unions (M=128) with BF16 row_max
    #   and non-power-of-2 unroll=6 (cap >= 512) / 3 (64 <= cap < 512) / 1 (< 64).
    phase1_qbs_fast = 0
    if (
        enable_grouped_exact
        and float(overlap_gate) < 0.0
        and int(max_q_group) >= 2
        and capacity_blocks % 2 == 0
        and 2 * block_size * k_batch * block_size * 2 <= 1024 * 1024
    ):
        for cand in (8, 4, 2):
            if capacity_blocks % cand == 0 and cand * block_size * capacity_blocks * 2 <= 1024 * 1024:
                phase1_qbs_fast = cand
                break

    if phase1_qbs_fast >= 2:
        q_chunk_blocks = phase1_qbs_fast
        chunk_m = q_chunk_blocks * block_size
        sub_g = 2
        num_subs = q_chunk_blocks // sub_g
        sub_m = sub_g * block_size
        unroll_main = 6 if capacity_blocks >= 512 else (3 if capacity_blocks >= 64 else 1)
        use_qchunk_rot = core_num > 1 and (core_num & (core_num - 1)) == 0

        max_floor_bf16 = ax.dsl.full((1,), dtype=ax.bf16, fill_value=LTX_SOL_MAX_FLOOR)
        sub_b_heads_stride = _ltx_scalar_i32(sub_g * block_size * heads, "sf_sbhs")
        out_sub_lane_u32 = ax.dsl.from_numpy(np.arange(sub_m, dtype=np.uint32) * heads, prefix="sf_osubl_u")
        qcb_i32 = _ltx_scalar_i32(q_chunk_blocks, "sf_qcb")
        qcb_m1_i32 = _ltx_scalar_i32(q_chunk_blocks - 1, "sf_qcbm1")
        inv_qcb_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(q_chunk_blocks))
        qcb_lane_i32 = ax.dsl.from_numpy(np.arange(q_chunk_blocks, dtype=np.int32), prefix="sf_qcbl_i")
        blk_lane_2d = blk_lane_i32.reshape(1, capacity_blocks)
        ones_q_reduce_bf16 = ax.dsl.full((q_chunk_blocks, 1, block_size), dtype=ax.bf16, fill_value=1.0)
        sub_g_m1_i32 = _ltx_scalar_i32(sub_g - 1, "sf_sgm1")
        inv_sub_g_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(sub_g))
        num_subs_i32 = _ltx_scalar_i32(num_subs, "sf_nsubs")

        if use_qchunk_rot:
            rot_offs = np.array([(core_id + h) % core_num for h in range(heads)], dtype=np.int32)
            rot_off_map_i32 = ax.dsl.from_numpy(rot_offs, prefix=f"sf_rot_c{core_id}")
            core_num_i32 = _ltx_scalar_i32(core_num, "sf_cnum")
            core_num_m1_i32 = _ltx_scalar_i32(core_num - 1, "sf_cnum_m1")
            inv_core_num_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(core_num))
            h_loop_count = heads
        else:
            rot_off_map_i32 = None
            core_num_i32 = None
            core_num_m1_i32 = None
            inv_core_num_f = None
            h_loop_count = local_heads

        h_idx = _ltx_scalar_i32(0, "sf_hi")
        zero_i = _ltx_scalar_i32(0, "sf_z")
        h_stop = _ltx_scalar_i32(h_loop_count, "sf_he")
        step_1 = _ltx_scalar_i32(1, "sf_step")

        last_blk_i32 = ax.dsl.sub(valid_blocks_i32, one_i32, output_dtype=ax.int32)
        if has_capacity_pad:
            valid_kb_mask_2d_u16 = _gt_mask_u16(valid_blocks_i32, blk_lane_i32).reshape(1, capacity_blocks)
            safe_blk_u32 = ax.dsl.cast(ax.dsl.minimum(blk_lane_i32, last_blk_i32), dtype=ax.uint32)
        else:
            valid_kb_mask_2d_u16 = None
            safe_blk_u32 = None

        if has_tail_pad:
            last_blk_u32 = ax.dsl.cast(last_blk_i32, dtype=ax.uint32)
            not_last_blk_mask_u16 = _gt_mask_u16(last_blk_i32, blk_lane_i32)
            last_blk_len_f = ax.dsl.index_select(blens_1d, last_blk_u32, dim=0)
            tail_len_deficit_f = ax.dsl.sub(block_size_f, last_blk_len_f, output_dtype=ax.fp32)
            tail_tok_i32 = ax.dsl.add(
                ax.dsl.mul(last_blk_i32.reshape(1, 1), b_stride, output_dtype=ax.int32),
                tok_lane_i32,
                output_dtype=ax.int32,
            )
            tail_tok_valid_bf16 = ax.dsl.cast(_gt_mask_u16(valid_tokens_i32, tail_tok_i32), dtype=ax.bf16)
            tail_tok_bias_bf16 = ax.dsl.mul(
                ax.dsl.sub(one_bf16, tail_tok_valid_bf16, output_dtype=ax.bf16),
                neg_mask_bf16,
                output_dtype=ax.bf16,
            )
        else:
            last_blk_u32 = None
            not_last_blk_mask_u16 = None
            tail_len_deficit_f = None
            tail_tok_bias_bf16 = None

        if has_sink:
            in_sink_all_2d_u16 = ax.dsl.mul(
                _ge_mask_u16(blk_lane_i32, sink_s_i32),
                _gt_mask_u16(sink_e_i32, blk_lane_i32),
                output_dtype=ax.uint16,
            ).reshape(1, capacity_blocks)
        else:
            in_sink_all_2d_u16 = None

        num_q_chunks_val = ax.dsl.cast(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.cast(ax.dsl.add(valid_blocks_i32, qcb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                    inv_qcb_f,
                    output_dtype=ax.fp32,
                )
            ),
            dtype=ax.int32,
        )
        num_q_chunks_i32 = ax.dsl.create_tensor((1,), dtype=ax.int32)
        ax.dsl.move(num_q_chunks_val, r=num_q_chunks_i32)

        def fast_head_body(hl, out_flat):
            hl_u32 = ax.dsl.cast(hl, dtype=ax.uint32)
            if use_qchunk_rot:
                h_abs = hl
                h_abs_u32 = hl_u32
                rot_off_i32 = ax.dsl.index_select(rot_off_map_i32, hl_u32, dim=0)
                num_rem = ax.dsl.sub(
                    ax.dsl.add(num_q_chunks_i32, core_num_m1_i32, output_dtype=ax.int32),
                    rot_off_i32,
                    output_dtype=ax.int32,
                )
                q_trips_raw = ax.dsl.cast(
                    ax.dsl.floor(ax.dsl.mul(ax.dsl.cast(num_rem, dtype=ax.fp32), inv_core_num_f, output_dtype=ax.fp32)),
                    dtype=ax.int32,
                )
                q_trips_i32 = ax.dsl.maximum(q_trips_raw, zero_i, output_dtype=ax.int32)
            else:
                h_abs = ax.dsl.index_select(head_map_i32, hl_u32, dim=0)
                h_abs_u32 = ax.dsl.cast(h_abs, dtype=ax.uint32)
                rot_off_i32 = None
                q_trips_i32 = num_q_chunks_i32

            h_blk_base_u32 = ax.dsl.cast(ax.dsl.mul(h_abs, cap_blocks_i32, output_dtype=ax.int32), dtype=ax.uint32)

            if has_capacity_pad:
                h_safe_rows = ax.dsl.add(safe_blk_u32, h_blk_base_u32, output_dtype=ax.uint32)
                kc_h = ax.dsl.index_select(kc_core_flat, h_safe_rows, dim=0)
                vc_h = ax.dsl.index_select(vc_core_flat, h_safe_rows, dim=0)
                thr_h = ax.dsl.index_select(thr_core_flat, h_safe_rows, dim=0)
            else:
                kc_h = ax.dsl.index_select(kc_core, h_abs_u32, dim=0).reshape(capacity_blocks, head_dim)
                vc_h = ax.dsl.index_select(vc_core, h_abs_u32, dim=0).reshape(capacity_blocks, head_dim)
                thr_h = ax.dsl.index_select(thr_core, h_abs_u32, dim=0).reshape(capacity_blocks)
            vc_h_t = ax.dsl.transpose(vc_h, perm=(1, 0))

            def fast_q_chunk_body(q_loc_i, out_flat):
                if use_qchunk_rot:
                    qc_i = ax.dsl.add(
                        ax.dsl.mul(q_loc_i, core_num_i32, output_dtype=ax.int32),
                        rot_off_i32,
                        output_dtype=ax.int32,
                    )
                else:
                    qc_i = q_loc_i

                qb_base_i32 = ax.dsl.mul(qc_i, qcb_i32, output_dtype=ax.int32)
                qb_chunk_i32 = ax.dsl.add(qcb_lane_i32, qb_base_i32, output_dtype=ax.int32)
                safe_qb_i32 = ax.dsl.minimum(qb_chunk_i32, last_blk_i32)
                safe_qb_u32 = ax.dsl.cast(safe_qb_i32, dtype=ax.uint32)

                q_rows_u32 = ax.dsl.add(h_blk_base_u32, safe_qb_u32, output_dtype=ax.uint32)
                q_chunk_2d = ax.dsl.index_select(q_core_flat, q_rows_u32, dim=0).reshape(chunk_m, head_dim)
                qlen_chunk = ax.dsl.index_select(blens_1d, safe_qb_u32, dim=0)
                inv_qlen_log2 = ax.dsl.mul(
                    ax.dsl.reciprocal(qlen_chunk, output_dtype=ax.fp32), log2_e_t, output_dtype=ax.fp32
                ).reshape(q_chunk_blocks, 1)
                route_thr_chunk = ax.dsl.index_select(thr_h, safe_qb_u32, dim=0).reshape(q_chunk_blocks, 1)

                # Phase 1: Merged two-term BF16 split (q_hi + q_lo) routing matmul + BF16 approx_buf.
                q_3d = q_chunk_2d.reshape(q_chunk_blocks, block_size, head_dim)
                q_sum_fp32 = ax.dsl.matmul(ones_q_reduce_bf16, q_3d, transposed=False, output_dtype=ax.fp32).reshape(
                    q_chunk_blocks, head_dim
                )
                q_hi_bf16 = ax.dsl.cast(q_sum_fp32, dtype=ax.bf16)
                q_lo_bf16 = ax.dsl.cast(
                    ax.dsl.sub(q_sum_fp32, ax.dsl.cast(q_hi_bf16, dtype=ax.fp32), output_dtype=ax.fp32),
                    dtype=ax.bf16,
                )
                q_hl_bf16 = ax.dsl.concat(q_hi_bf16, q_lo_bf16, dim=0)
                col_sum_hl = ax.dsl.matmul(q_hl_bf16, kc_h, transposed=True, output_dtype=ax.fp32)
                mean_col_all = ax.dsl.mul(
                    ax.dsl.add(col_sum_hl[:q_chunk_blocks, :], col_sum_hl[q_chunk_blocks:, :], output_dtype=ax.fp32),
                    inv_qlen_log2,
                    output_dtype=ax.fp32,
                )
                p1_qk_splits = _select_qk_m_splits(chunk_m, capacity_blocks)
                approx_buf = _matmul_m_split(
                    q_chunk_2d, kc_h, m_splits=p1_qk_splits, transposed=True, output_dtype=ax.bf16
                ).reshape(q_chunk_blocks, block_size, capacity_blocks)

                above_all_u16 = _gt_mask_u16(mean_col_all, route_thr_chunk)
                nbr_all_u16 = _abs_le_one_mask_u16(safe_qb_i32.reshape(q_chunk_blocks, 1), blk_lane_2d)
                exact_mask_all_u16 = ax.dsl.maximum(above_all_u16, nbr_all_u16, output_dtype=ax.uint16)
                if has_sink:
                    exact_mask_all_u16 = ax.dsl.maximum(exact_mask_all_u16, in_sink_all_2d_u16, output_dtype=ax.uint16)
                if has_capacity_pad:
                    exact_mask_all_u16 = ax.dsl.mul(exact_mask_all_u16, valid_kb_mask_2d_u16, output_dtype=ax.uint16)
                    approx_mask_all_u16 = ax.dsl.sub(valid_kb_mask_2d_u16, exact_mask_all_u16, output_dtype=ax.uint16)
                else:
                    approx_mask_all_u16 = ax.dsl.sub(one_u16, exact_mask_all_u16, output_dtype=ax.uint16)

                approx_bias_blk = ax.dsl.mul(
                    ax.dsl.sub(one_bf16, ax.dsl.cast(approx_mask_all_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                    neg_mask_bf16,
                    output_dtype=ax.bf16,
                ).reshape(q_chunk_blocks, 1, capacity_blocks)
                ax.dsl.add(approx_buf, approx_bias_blk, output_dtype=ax.bf16, r=approx_buf)
                approx_2d = approx_buf.reshape(chunk_m, capacity_blocks)
                row_max_2d = ax.dsl.maximum(_reduce_max_row_4way(approx_2d), max_floor_bf16, output_dtype=ax.bf16)
                ax.dsl.sub(approx_2d, row_max_2d, output_dtype=ax.bf16, r=approx_2d)
                approx_probs_bf16 = ax.dsl.exp(approx_2d, output_dtype=ax.bf16)
                approx_probs_fp32 = ax.dsl.exp(approx_2d, output_dtype=ax.fp32)
                row_sum_unit = ax.dsl.sum(approx_probs_fp32, dim=-1, keepdim=False, output_dtype=ax.fp32).reshape(
                    chunk_m, 1
                )
                row_sum_2d = ax.dsl.mul(row_sum_unit, block_size_f, output_dtype=ax.fp32)
                if has_tail_pad:
                    p_last_f32 = ax.dsl.cast(
                        ax.dsl.index_select(approx_probs_bf16, last_blk_u32, dim=1).reshape(chunk_m, 1),
                        dtype=ax.fp32,
                    )
                    ax.dsl.sub(
                        row_sum_2d,
                        ax.dsl.mul(p_last_f32, tail_len_deficit_f, output_dtype=ax.fp32),
                        output_dtype=ax.fp32,
                        r=row_sum_2d,
                    )
                p1_pv_splits = _select_pv_m_splits(chunk_m, capacity_blocks, head_dim, pretransposed=True)
                acc_2d = _matmul_m_split(
                    approx_probs_bf16, vc_h_t, m_splits=p1_pv_splits, transposed=True, output_dtype=ax.fp32
                )

                out_tok_off_base = ax.dsl.mul(qb_base_i32, b_heads_stride, output_dtype=ax.int32)
                out_blk_base_u32 = ax.dsl.add(
                    ax.dsl.cast(out_tok_off_base, dtype=ax.uint32), h_abs_u32, output_dtype=ax.uint32
                )

                if has_tail_pad:
                    tail_mask_grp_u16 = ax.dsl.index_select(exact_mask_all_u16, last_blk_u32, dim=1).reshape(
                        q_chunk_blocks
                    )
                    exact_mask_full_2d = ax.dsl.mul(
                        exact_mask_all_u16, not_last_blk_mask_u16.reshape(1, capacity_blocks), output_dtype=ax.uint16
                    )
                else:
                    tail_mask_grp_u16 = None
                    exact_mask_full_2d = exact_mask_all_u16

                q_sub_3d = q_chunk_2d.reshape(num_subs, sub_m, head_dim)
                rm_sub_3d = row_max_2d.reshape(num_subs, sub_m, 1)
                rs_sub_3d = row_sum_2d.reshape(num_subs, sub_m, 1)
                acc_sub_3d = acc_2d.reshape(num_subs, sub_m, head_dim)
                mask_sub_3d = exact_mask_full_2d.reshape(num_subs, sub_g, capacity_blocks)
                tail_sub_2d = tail_mask_grp_u16.reshape(num_subs, sub_g) if has_tail_pad else None

                def fast_sub_body(sub_i, out_cur):
                    sub_u32 = ax.dsl.cast(sub_i, dtype=ax.uint32)
                    q_s = ax.dsl.index_select(q_sub_3d, sub_u32, dim=0).reshape(sub_m, head_dim)
                    rm_s = ax.dsl.index_select(rm_sub_3d, sub_u32, dim=0).reshape(sub_m, 1)
                    rs_s = ax.dsl.index_select(rs_sub_3d, sub_u32, dim=0).reshape(sub_m, 1)
                    acc_s = ax.dsl.index_select(acc_sub_3d, sub_u32, dim=0).reshape(sub_m, head_dim)
                    m_s = ax.dsl.index_select(mask_sub_3d, sub_u32, dim=0).reshape(sub_g, capacity_blocks)
                    m_s_t = ax.dsl.transpose(m_s, perm=(1, 0))
                    u_s = ax.dsl.maximum(m_s[0:1], m_s[1:2], output_dtype=ax.uint16).reshape(capacity_blocks)
                    nz_i, nz_n = ax.dsl.nonzero(ax.dsl.cast(u_s, dtype=ax.int32))
                    cnt = ax.dsl.cast(nz_n.reshape(1), dtype=ax.int32)
                    nz_p = ax.dsl.concat(nz_i.reshape(capacity_blocks), nz_tail_pad_i32, dim=0)
                    n_b = ax.dsl.cast(
                        ax.dsl.floor(
                            ax.dsl.mul(
                                ax.dsl.cast(ax.dsl.add(cnt, kb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                                inv_kb_f,
                                output_dtype=ax.fp32,
                            )
                        ),
                        dtype=ax.int32,
                    )

                    def fast_exact_body(eb_i, rm_c, rs_c, acc_c):
                        slot_off_i32 = ax.dsl.mul(eb_i, kb_i32, output_dtype=ax.int32)
                        slot_idx_i32 = ax.dsl.add(batch_lane_i32, slot_off_i32, output_dtype=ax.int32)
                        slot_idx_u32 = ax.dsl.cast(slot_idx_i32, dtype=ax.uint32)
                        sel_blks_i32 = ax.dsl.index_select(nz_p, slot_idx_u32, dim=0)
                        slot_valid_u16 = _gt_mask_u16(cnt, slot_idx_i32)
                        safe_blks_u32 = ax.dsl.cast(
                            ax.dsl.mul(
                                sel_blks_i32, ax.dsl.cast(slot_valid_u16, dtype=ax.int32), output_dtype=ax.int32
                            ),
                            dtype=ax.uint32,
                        )
                        blk_ids_u32 = ax.dsl.add(safe_blks_u32, h_blk_base_u32, output_dtype=ax.uint32)
                        k_blk = ax.dsl.index_select(k_core_flat, blk_ids_u32, dim=0).reshape(
                            k_batch * block_size, head_dim
                        )
                        v_blk = ax.dsl.index_select(v_core_flat, blk_ids_u32, dim=0).reshape(
                            k_batch * block_size, head_dim
                        )
                        ex_scores = ax.dsl.matmul(q_s, k_blk, transposed=True, output_dtype=ax.bf16)
                        qb_valid_u16 = ax.dsl.transpose(ax.dsl.index_select(m_s_t, safe_blks_u32, dim=0), perm=(1, 0))
                        valid_2d_u16 = ax.dsl.mul(
                            qb_valid_u16, slot_valid_u16.reshape(1, k_batch), output_dtype=ax.uint16
                        )
                        slot_bias_bf16 = ax.dsl.mul(
                            ax.dsl.sub(one_bf16, ax.dsl.cast(valid_2d_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                            neg_mask_bf16,
                            output_dtype=ax.bf16,
                        ).reshape(sub_g, 1, k_batch, 1)
                        ex_scores_4d = ex_scores.reshape(sub_g, block_size, k_batch, block_size)
                        ax.dsl.add(ex_scores_4d, slot_bias_bf16, output_dtype=ax.bf16, r=ex_scores_4d)
                        return _online_exact_update_bf16max(ex_scores, v_blk, rm_c, rs_c, acc_c)

                    rm_s, rs_s, acc_s = ax.dsl.range(
                        _ltx_scalar_i32(0, "sf_eb"),
                        zero_i,
                        n_b,
                        step_1,
                        fast_exact_body,
                        rm_s,
                        rs_s,
                        acc_s,
                        unroll_factor=int(unroll_main),
                    )

                    if has_tail_pad:
                        t_m = ax.dsl.index_select(tail_sub_2d, sub_u32, dim=0).reshape(sub_g)
                        t_ex = ax.dsl.cast(
                            ax.dsl.maximum(t_m[0:1], t_m[1:2], output_dtype=ax.uint16).reshape(1), dtype=ax.int32
                        )
                        t_qb_bias = ax.dsl.mul(
                            ax.dsl.sub(one_bf16, ax.dsl.cast(t_m, dtype=ax.bf16), output_dtype=ax.bf16),
                            neg_mask_bf16,
                            output_dtype=ax.bf16,
                        ).reshape(sub_g, 1, 1)
                        l_bias = ax.dsl.add(
                            tail_tok_bias_bf16.reshape(1, 1, block_size), t_qb_bias, output_dtype=ax.bf16
                        )

                        def fast_tail_body(et_i, rm_c, rs_c, acc_c):
                            last_row_u32 = ax.dsl.add(h_blk_base_u32, last_blk_u32, output_dtype=ax.uint32)
                            k_last = ax.dsl.index_select(k_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                            v_last = ax.dsl.index_select(v_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                            last_scores = ax.dsl.matmul(q_s, k_last, transposed=True, output_dtype=ax.bf16)
                            ls_3d = last_scores.reshape(sub_g, block_size, block_size)
                            ax.dsl.add(ls_3d, l_bias, output_dtype=ax.bf16, r=ls_3d)
                            return _online_exact_update_bf16max(last_scores, v_last, rm_c, rs_c, acc_c)

                        rm_s, rs_s, acc_s = ax.dsl.range(
                            _ltx_scalar_i32(0, "sf_ets"), zero_i, t_ex, step_1, fast_tail_body, rm_s, rs_s, acc_s
                        )

                    out_s = ax.dsl.div(acc_s, rs_s, output_dtype=ax.bf16)
                    sub_off_u32 = ax.dsl.cast(
                        ax.dsl.mul(sub_i, sub_b_heads_stride, output_dtype=ax.int32), dtype=ax.uint32
                    )
                    out_rows = ax.dsl.add(
                        out_sub_lane_u32,
                        ax.dsl.add(out_blk_base_u32, sub_off_u32, output_dtype=ax.uint32),
                        output_dtype=ax.uint32,
                    )
                    ax.dsl.select_scatter(out_s, out_rows, dim=0, r=out_cur)
                    return out_cur

                rem_valid_blks = ax.dsl.sub(valid_blocks_i32, qb_base_i32, output_dtype=ax.int32)
                valid_subs = ax.dsl.minimum(
                    num_subs_i32,
                    ax.dsl.cast(
                        ax.dsl.floor(
                            ax.dsl.mul(
                                ax.dsl.cast(
                                    ax.dsl.add(rem_valid_blks, sub_g_m1_i32, output_dtype=ax.int32), dtype=ax.fp32
                                ),
                                inv_sub_g_f,
                                output_dtype=ax.fp32,
                            )
                        ),
                        dtype=ax.int32,
                    ),
                )
                ax.dsl.range(_ltx_scalar_i32(0, "sf_subi"), zero_i, valid_subs, step_1, fast_sub_body, out_flat)
                return out_flat

            ax.dsl.range(_ltx_scalar_i32(0, "sf_qci"), zero_i, q_trips_i32, step_1, fast_q_chunk_body, out_flat)
            return out_flat

        ax.dsl.range(h_idx, zero_i, h_stop, step_1, fast_head_body, out_flat)
        return out_buf

    # When enable_grouped_exact=True (default; LTX_SOL_ADAPTIVE_GROUP_EXACT=1), group up to
    # 4 contiguous query blocks (M=256 at B=64) across Phase 1 approximate routing and Phase 2
    # exact KV union reuse with an on-device adaptive overlap gate (cap >= 512).
    # When enable_grouped_exact=False (LTX_SOL_ADAPTIVE_GROUP_EXACT=0), retain the baseline
    # batched Phase-1 routing (up to 8 blocks) + per-QB G_q=1 exact loop with zero union/gate
    # overhead (best on 0%-overlap interleaved 15s workloads).
    if enable_grouped_exact:
        eff_max_q_group = max(1, int(max_q_group))
        q_chunk_blocks = 1
        for cand in (4, 2):
            if (
                cand <= eff_max_q_group
                and capacity_blocks % cand == 0
                and cand * block_size * capacity_blocks * 4 <= 2 * 1024 * 1024
                and cand * block_size * k_batch * block_size * 2 <= 1024 * 1024
            ):
                q_chunk_blocks = cand
                break
    else:
        q_chunk_blocks = 1
        for cand in (8, 4, 2):
            if capacity_blocks % cand == 0 and cand * block_size * capacity_blocks * 4 <= 2 * 1024 * 1024:
                q_chunk_blocks = cand
                break
    chunk_m = q_chunk_blocks * block_size
    # On-device adaptive overlap-ratio threshold (only active when enable_grouped_exact=True):
    # - overlap_gate < 0 (default): pure Depth-3 union for cap < 512 (zero gate overhead),
    #   and adaptive gate (1.85/1.45 with 2*k_batch small-union floor) for cap >= 512.
    # - overlap_gate == 0: force pure Depth-3 union at all capacities.
    # - overlap_gate > 0: activate adaptive gate with that threshold at any capacity.
    gate_arg = float(overlap_gate)
    overlap_gate_val = gate_arg if gate_arg >= 0.0 else (1.50 if q_chunk_blocks >= 4 else 1.45)
    enable_adaptive_per_qb = (
        enable_grouped_exact and q_chunk_blocks > 1 and ((gate_arg < 0.0 and capacity_blocks >= 512) or gate_arg > 0.0)
    )
    need_per_qb_lane = (not enable_grouped_exact) or enable_adaptive_per_qb or q_chunk_blocks == 1
    out_blk_lane_u32 = (
        ax.dsl.from_numpy(np.arange(block_size, dtype=np.uint32) * heads, prefix="sf_obl_u")
        if need_per_qb_lane
        else None
    )
    out_grp_lane_u32 = (
        ax.dsl.from_numpy(np.arange(chunk_m, dtype=np.uint32) * heads, prefix="sf_ogl_u")
        if (enable_grouped_exact and q_chunk_blocks > 1)
        else out_blk_lane_u32
    )
    overlap_gate_f32 = ax.dsl.full((1,), dtype=ax.fp32, fill_value=overlap_gate_val) if enable_adaptive_per_qb else None
    min_union_per_qb_val = (
        0.0 if (capacity_blocks < 512 or overlap_gate_val > float(q_chunk_blocks)) else float(2 * k_batch)
    )
    min_union_per_qb_f32 = (
        ax.dsl.full((1,), dtype=ax.fp32, fill_value=min_union_per_qb_val) if enable_adaptive_per_qb else None
    )
    qcb_i32 = _ltx_scalar_i32(q_chunk_blocks, "sf_qcb")
    qcb_m1_i32 = _ltx_scalar_i32(q_chunk_blocks - 1, "sf_qcbm1")
    inv_qcb_f = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(q_chunk_blocks))
    qcb_lane_i32 = (
        ax.dsl.from_numpy(np.arange(q_chunk_blocks, dtype=np.int32), prefix="sf_qcbl_i") if q_chunk_blocks > 1 else None
    )
    blk_lane_2d = blk_lane_i32.reshape(1, capacity_blocks)
    ones_q_reduce_bf16 = ax.dsl.full((q_chunk_blocks, 1, block_size), dtype=ax.bf16, fill_value=1.0)

    h_idx = _ltx_scalar_i32(0, "sf_hi")
    zero_i = _ltx_scalar_i32(0, "sf_z")
    h_stop = _ltx_scalar_i32(local_heads, "sf_he")
    step_1 = _ltx_scalar_i32(1, "sf_step")

    last_blk_i32 = ax.dsl.sub(valid_blocks_i32, one_i32, output_dtype=ax.int32)
    if has_capacity_pad:
        valid_kb_mask_2d_u16 = _gt_mask_u16(valid_blocks_i32, blk_lane_i32).reshape(1, capacity_blocks)
        # Clamp summary gather indices to [0, valid_blocks - 1] so uninitialized/NaN
        # capacity tail slots are never loaded into OCM (zero AxWhere cost).
        safe_blk_u32 = ax.dsl.cast(ax.dsl.minimum(blk_lane_i32, last_blk_i32), dtype=ax.uint32)
    else:
        valid_kb_mask_2d_u16 = None
        safe_blk_u32 = None

    if has_tail_pad:
        # Isolate the single partial tail block (valid_blocks - 1) so all batched exact
        # iterations contain strictly full 64-token blocks and skip per-token masking.
        last_blk_u32 = ax.dsl.cast(last_blk_i32, dtype=ax.uint32)
        not_last_blk_mask_u16 = _gt_mask_u16(last_blk_i32, blk_lane_i32)
        last_blk_len_f = ax.dsl.index_select(blens_1d, last_blk_u32, dim=0)
        tail_len_deficit_f = ax.dsl.sub(block_size_f, last_blk_len_f, output_dtype=ax.fp32)
        tail_tok_i32 = ax.dsl.add(
            ax.dsl.mul(last_blk_i32.reshape(1, 1), b_stride, output_dtype=ax.int32),
            tok_lane_i32,
            output_dtype=ax.int32,
        )
        tail_tok_valid_bf16 = ax.dsl.cast(_gt_mask_u16(valid_tokens_i32, tail_tok_i32), dtype=ax.bf16)
        tail_tok_bias_bf16 = ax.dsl.mul(
            ax.dsl.sub(one_bf16, tail_tok_valid_bf16, output_dtype=ax.bf16),
            neg_mask_bf16,
            output_dtype=ax.bf16,
        )
    else:
        last_blk_u32 = None
        not_last_blk_mask_u16 = None
        tail_len_deficit_f = None
        tail_tok_bias_bf16 = None

    if has_sink:
        in_sink_all_2d_u16 = ax.dsl.mul(
            _ge_mask_u16(blk_lane_i32, sink_s_i32),
            _gt_mask_u16(sink_e_i32, blk_lane_i32),
            output_dtype=ax.uint16,
        ).reshape(1, capacity_blocks)
    else:
        in_sink_all_2d_u16 = None

    if q_chunk_blocks > 1:
        num_q_chunks_val = ax.dsl.cast(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.cast(ax.dsl.add(valid_blocks_i32, qcb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                    inv_qcb_f,
                    output_dtype=ax.fp32,
                )
            ),
            dtype=ax.int32,
        )
        num_q_chunks_i32 = ax.dsl.create_tensor((1,), dtype=ax.int32)
        ax.dsl.move(num_q_chunks_val, r=num_q_chunks_i32)
    else:
        num_q_chunks_i32 = valid_blocks_i32

    def head_body(hl, out_flat):
        hl_u32 = ax.dsl.cast(hl, dtype=ax.uint32)
        h_abs = ax.dsl.index_select(head_map_i32, hl_u32, dim=0)
        h_abs_u32 = ax.dsl.cast(h_abs, dtype=ax.uint32)
        h_blk_base_u32 = ax.dsl.cast(ax.dsl.mul(h_abs, cap_blocks_i32, output_dtype=ax.int32), dtype=ax.uint32)

        # Load per-head summaries ONCE and keep resident in OCM across all query chunks.
        if has_capacity_pad:
            h_safe_rows = ax.dsl.add(safe_blk_u32, h_blk_base_u32, output_dtype=ax.uint32)
            kc_h = ax.dsl.index_select(kc_core_flat, h_safe_rows, dim=0)
            vc_h = ax.dsl.index_select(vc_core_flat, h_safe_rows, dim=0)
            thr_h = ax.dsl.index_select(thr_core_flat, h_safe_rows, dim=0)
        else:
            kc_h = ax.dsl.index_select(kc_core, h_abs_u32, dim=0).reshape(capacity_blocks, head_dim)
            vc_h = ax.dsl.index_select(vc_core, h_abs_u32, dim=0).reshape(capacity_blocks, head_dim)
            thr_h = ax.dsl.index_select(thr_core, h_abs_u32, dim=0).reshape(capacity_blocks)

        def _pairwise_max_u16_dim0(mask_2d):
            """Reduce ``[G, C]`` UINT16 0/1 mask along dim 0 via pairwise ``maximum``."""
            g_cnt, cols = mask_2d.shape
            if g_cnt == 1:
                return mask_2d.reshape(cols)
            if g_cnt == 2:
                return ax.dsl.maximum(mask_2d[0:1], mask_2d[1:2], output_dtype=ax.uint16).reshape(cols)
            if g_cnt == 4:
                u01 = ax.dsl.maximum(mask_2d[0:1], mask_2d[1:2], output_dtype=ax.uint16)
                u23 = ax.dsl.maximum(mask_2d[2:3], mask_2d[3:4], output_dtype=ax.uint16)
                return ax.dsl.maximum(u01, u23, output_dtype=ax.uint16).reshape(cols)
            acc_u = mask_2d[0:1]
            for g_i in range(1, g_cnt):
                acc_u = ax.dsl.maximum(acc_u, mask_2d[g_i : g_i + 1], output_dtype=ax.uint16)
            return acc_u.reshape(cols)

        def _run_exact_group_and_store(qb_base_i32, q_grp_2d, exact_mask_grp_u16, row_max, row_sum, acc, out_flat):
            # Precompute chunk output row base once outside branch subgraphs so
            # qb_base_i32 stays live across FMA fusion and both branches share it.
            out_tok_off_base = ax.dsl.mul(qb_base_i32, b_heads_stride, output_dtype=ax.int32)
            out_blk_base_u32 = ax.dsl.add(
                ax.dsl.cast(out_tok_off_base, dtype=ax.uint32), h_abs_u32, output_dtype=ax.uint32
            )

            # Transpose [G, cap_N] -> [cap_N, G] once for OCM dim=0 index_select inside exact loop.
            need_mask_t = (enable_grouped_exact and q_chunk_blocks > 1) or has_tail_pad
            exact_mask_t_u16 = ax.dsl.transpose(exact_mask_grp_u16, perm=(1, 0)) if need_mask_t else None
            if has_tail_pad:
                tail_mask_grp_u16 = ax.dsl.index_select(exact_mask_t_u16, last_blk_u32, dim=0).reshape(q_chunk_blocks)
                exact_mask_full_2d = ax.dsl.mul(
                    exact_mask_grp_u16, not_last_blk_mask_u16.reshape(1, capacity_blocks), output_dtype=ax.uint16
                )
            else:
                tail_mask_grp_u16 = None
                exact_mask_full_2d = exact_mask_grp_u16

            def _run_per_qb_exact(per_qb_trips, unroll_per_qb, out_dst):
                pq_idx = _ltx_scalar_i32(0, "sf_pqi")
                q_grp_3d = q_grp_2d.reshape(q_chunk_blocks, block_size, head_dim)
                rm_3d = row_max.reshape(q_chunk_blocks, block_size, 1)
                rs_3d = row_sum.reshape(q_chunk_blocks, block_size, 1)
                acc_3d = acc.reshape(q_chunk_blocks, block_size, head_dim)

                def per_qb_branch_body(loc_i, out_cur):
                    loc_u32 = ax.dsl.cast(loc_i, dtype=ax.uint32)
                    q_1 = ax.dsl.index_select(q_grp_3d, loc_u32, dim=0).reshape(block_size, head_dim)
                    rm_1 = ax.dsl.index_select(rm_3d, loc_u32, dim=0).reshape(block_size, 1)
                    rs_1 = ax.dsl.index_select(rs_3d, loc_u32, dim=0).reshape(block_size, 1)
                    acc_1 = ax.dsl.index_select(acc_3d, loc_u32, dim=0).reshape(block_size, head_dim)
                    mask_1_i32 = ax.dsl.cast(
                        ax.dsl.index_select(exact_mask_full_2d, loc_u32, dim=0).reshape(capacity_blocks), dtype=ax.int32
                    )
                    nz1_idx, nz1_num = ax.dsl.nonzero(mask_1_i32)
                    cnt1 = ax.dsl.cast(nz1_num.reshape(1), dtype=ax.int32)
                    nz1_pad = ax.dsl.concat(nz1_idx.reshape(capacity_blocks), nz_tail_pad_i32, dim=0)
                    batches1 = ax.dsl.cast(
                        ax.dsl.floor(
                            ax.dsl.mul(
                                ax.dsl.cast(ax.dsl.add(cnt1, kb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                                inv_kb_f,
                                output_dtype=ax.fp32,
                            )
                        ),
                        dtype=ax.int32,
                    )

                    def exact1_batch_body(eb1_i, rm_c, rs_c, acc_c):
                        slot_off_i32 = ax.dsl.mul(eb1_i, kb_i32, output_dtype=ax.int32)
                        slot_idx_i32 = ax.dsl.add(batch_lane_i32, slot_off_i32, output_dtype=ax.int32)
                        slot_idx_u32 = ax.dsl.cast(slot_idx_i32, dtype=ax.uint32)
                        sel_blks_i32 = ax.dsl.index_select(nz1_pad, slot_idx_u32, dim=0)
                        if k_batch > 1:
                            slot_valid_u16 = _gt_mask_u16(cnt1, slot_idx_i32)
                            safe_blks_i32 = ax.dsl.mul(
                                sel_blks_i32, ax.dsl.cast(slot_valid_u16, dtype=ax.int32), output_dtype=ax.int32
                            )
                        else:
                            slot_valid_u16 = None
                            safe_blks_i32 = sel_blks_i32
                        safe_blks_u32 = ax.dsl.cast(safe_blks_i32, dtype=ax.uint32)
                        blk_ids_u32 = ax.dsl.add(safe_blks_u32, h_blk_base_u32, output_dtype=ax.uint32)
                        k_blk = ax.dsl.index_select(k_core_flat, blk_ids_u32, dim=0).reshape(
                            k_batch * block_size, head_dim
                        )
                        v_blk = ax.dsl.index_select(v_core_flat, blk_ids_u32, dim=0).reshape(
                            k_batch * block_size, head_dim
                        )
                        # matmul: q_1 [B,D] BF16 @ k_blk^T [k_batch*B,D] BF16 -> ex_scores [B,k_batch*B] BF16.
                        ex_scores = ax.dsl.matmul(q_1, k_blk, transposed=True, output_dtype=ax.bf16)
                        if slot_valid_u16 is not None:
                            slot_bias_bf16 = ax.dsl.mul(
                                ax.dsl.sub(one_bf16, ax.dsl.cast(slot_valid_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                                neg_mask_bf16,
                                output_dtype=ax.bf16,
                            ).reshape(1, k_batch, 1)
                            ex_scores_3d = ex_scores.reshape(block_size, k_batch, block_size)
                            ax.dsl.add(ex_scores_3d, slot_bias_bf16, output_dtype=ax.bf16, r=ex_scores_3d)
                        return _online_exact_update(ex_scores, v_blk, rm_c, rs_c, acc_c)

                    eb1_idx = _ltx_scalar_i32(0, "sf_eb1i")
                    rm_1, rs_1, acc_1 = ax.dsl.range(
                        eb1_idx,
                        zero_i,
                        batches1,
                        step_1,
                        exact1_batch_body,
                        rm_1,
                        rs_1,
                        acc_1,
                        unroll_factor=unroll_per_qb,
                    )

                    if has_tail_pad:
                        t1_is_exact = ax.dsl.cast(
                            ax.dsl.index_select(tail_mask_grp_u16, loc_u32, dim=0).reshape(1), dtype=ax.int32
                        )
                        et1_idx = _ltx_scalar_i32(0, "sf_et1i")

                        def exact1_last_blk_body(et1_i, rm_c, rs_c, acc_c):
                            last_row_u32 = ax.dsl.add(h_blk_base_u32, last_blk_u32, output_dtype=ax.uint32)
                            k_last = ax.dsl.index_select(k_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                            v_last = ax.dsl.index_select(v_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                            # matmul/add: q_1 [B,D] BF16 @ k_last^T [B,D] BF16 + tail bias -> [B,B] BF16.
                            last_scores = ax.dsl.matmul(q_1, k_last, transposed=True, output_dtype=ax.bf16)
                            ax.dsl.add(last_scores, tail_tok_bias_bf16, output_dtype=ax.bf16, r=last_scores)
                            return _online_exact_update(last_scores, v_last, rm_c, rs_c, acc_c)

                        rm_1, rs_1, acc_1 = ax.dsl.range(
                            et1_idx, zero_i, t1_is_exact, step_1, exact1_last_blk_body, rm_1, rs_1, acc_1
                        )

                    out_blk_1 = ax.dsl.div(acc_1, rs_1, output_dtype=ax.bf16)
                    loc_tok_off_u32 = ax.dsl.cast(
                        ax.dsl.mul(loc_i, b_heads_stride, output_dtype=ax.int32), dtype=ax.uint32
                    )
                    out_rows_1_u32 = ax.dsl.add(
                        out_blk_lane_u32,
                        ax.dsl.add(out_blk_base_u32, loc_tok_off_u32, output_dtype=ax.uint32),
                        output_dtype=ax.uint32,
                    )
                    ax.dsl.select_scatter(out_blk_1, out_rows_1_u32, dim=0, r=out_cur)
                    return out_cur

                ax.dsl.range(pq_idx, zero_i, per_qb_trips, step_1, per_qb_branch_body, out_dst)
                return out_dst

            # Baseline per-QB path (LTX_SOL_ADAPTIVE_GROUP_EXACT=0): skip union/gate completely.
            if not enable_grouped_exact and q_chunk_blocks > 1:
                rem_valid_blks = ax.dsl.sub(valid_blocks_i32, qb_base_i32, output_dtype=ax.int32)
                qcb_stop_val = ax.dsl.minimum(qcb_i32, rem_valid_blks)
                qcb_stop_t = ax.dsl.create_tensor((1,), dtype=ax.int32)
                ax.dsl.move(qcb_stop_val, r=qcb_stop_t)
                baseline_unroll = 3 if capacity_blocks >= 512 else 1
                return _run_per_qb_exact(qcb_stop_t, baseline_unroll, out_flat)

            tail_is_exact = (
                ax.dsl.cast(
                    _pairwise_max_u16_dim0(tail_mask_grp_u16.reshape(q_chunk_blocks, 1)).reshape(1), dtype=ax.int32
                )
                if has_tail_pad
                else None
            )
            union_mask_full_u16 = _pairwise_max_u16_dim0(exact_mask_full_2d)
            # unroll=3 forms the full 3-stage SDMA/CONV/TENG pipeline for both 5s (cap=256,
            # ~3 exact batches) and 15s (cap=728, ~7 exact batches), outperforming u=1 and u=2
            # whenever total_batches >= 3 while staying well below 7 MiB OCM (0 MB swap).
            unroll = 3 if (capacity_blocks >= (128 if enable_grouped_exact else 512)) else 1

            union_mask_full_i32 = ax.dsl.cast(union_mask_full_u16, dtype=ax.int32)
            nz_idx, nz_num = ax.dsl.nonzero(union_mask_full_i32)
            exact_count = ax.dsl.cast(nz_num.reshape(1), dtype=ax.int32)
            nz_pad = ax.dsl.concat(nz_idx.reshape(capacity_blocks), nz_tail_pad_i32, dim=0)

            total_batches = ax.dsl.cast(
                ax.dsl.floor(
                    ax.dsl.mul(
                        ax.dsl.cast(ax.dsl.add(exact_count, kb_m1_i32, output_dtype=ax.int32), dtype=ax.fp32),
                        inv_kb_f,
                        output_dtype=ax.fp32,
                    )
                ),
                dtype=ax.int32,
            )

            if enable_adaptive_per_qb:
                # Adaptive overlap-ratio gate: sum_cnt / union_cnt >= overlap_gate -> G_q=4 union;
                # otherwise fall back on-device to G_q=1 per-QB exact loops (zero host sync).
                # Reduce [G, cap_N] -> [G] -> [1] (avoids flattening across non-32B-aligned cap_N rows).
                # sum: exact_mask_full_2d [G,cap_N] FP32 -> sum_per_qb_f32 [G] -> sum_cnt_f32 [1] FP32.
                sum_per_qb_f32 = ax.dsl.sum(
                    ax.dsl.cast(exact_mask_full_2d, dtype=ax.fp32),
                    dim=1,
                    keepdim=False,
                    output_dtype=ax.fp32,
                )
                sum_cnt_f32 = ax.dsl.sum(sum_per_qb_f32, dim=0, keepdim=True, output_dtype=ax.fp32)
                # sum: union_mask_full_u16 [cap_N] FP32 -> union_cnt_f32 [1] FP32.
                union_cnt_f32 = ax.dsl.sum(
                    ax.dsl.cast(union_mask_full_u16, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32
                )
                union_thresh_f32 = ax.dsl.mul(union_cnt_f32, overlap_gate_f32, output_dtype=ax.fp32)
                high_overlap_u16 = _ge_mask_u16(sum_cnt_f32, union_thresh_f32)
                small_union_u16 = _ge_mask_u16(min_union_per_qb_f32, union_cnt_f32)
                use_union_i32 = ax.dsl.cast(
                    ax.dsl.maximum(high_overlap_u16, small_union_u16, output_dtype=ax.uint16).reshape(1),
                    dtype=ax.int32,
                )
                use_per_qb_i32 = ax.dsl.sub(step_1, use_union_i32, output_dtype=ax.int32)
                union_batches = ax.dsl.mul(total_batches, use_union_i32, output_dtype=ax.int32)
                union_tail_trips = (
                    ax.dsl.mul(tail_is_exact, use_union_i32, output_dtype=ax.int32) if has_tail_pad else None
                )
            else:
                use_union_i32 = None
                use_per_qb_i32 = None
                union_batches = total_batches
                union_tail_trips = tail_is_exact

            # Branch 1 (Depth-3 union exact loop; zero-trip when adaptive gate selects per-QB).
            def exact_batch_body(eb_i, row_max_c, row_sum_c, acc_c):
                slot_off_i32 = ax.dsl.mul(eb_i, kb_i32, output_dtype=ax.int32)
                slot_idx_i32 = ax.dsl.add(batch_lane_i32, slot_off_i32, output_dtype=ax.int32)
                slot_idx_u32 = ax.dsl.cast(slot_idx_i32, dtype=ax.uint32)
                sel_blks_i32 = ax.dsl.index_select(nz_pad, slot_idx_u32, dim=0)
                if k_batch > 1:
                    slot_valid_u16 = _gt_mask_u16(exact_count, slot_idx_i32)
                    safe_blks_i32 = ax.dsl.mul(
                        sel_blks_i32, ax.dsl.cast(slot_valid_u16, dtype=ax.int32), output_dtype=ax.int32
                    )
                else:
                    slot_valid_u16 = None
                    safe_blks_i32 = sel_blks_i32
                safe_blks_u32 = ax.dsl.cast(safe_blks_i32, dtype=ax.uint32)
                # Head-Major gather: contiguous per-head blocks with single add (no mul by heads).
                blk_ids_u32 = ax.dsl.add(safe_blks_u32, h_blk_base_u32, output_dtype=ax.uint32)
                k_blk = ax.dsl.index_select(k_core_flat, blk_ids_u32, dim=0).reshape(k_batch * block_size, head_dim)
                v_blk = ax.dsl.index_select(v_core_flat, blk_ids_u32, dim=0).reshape(k_batch * block_size, head_dim)
                # matmul: q_grp_2d [G*B,D] BF16 @ k_blk^T [k_batch*B,D] BF16 -> ex_scores [G*B,k_batch*B] BF16.
                ex_scores = ax.dsl.matmul(q_grp_2d, k_blk, transposed=True, output_dtype=ax.bf16)
                if q_chunk_blocks > 1:
                    # Exact per-qb mask over the union batch: guarantees 100% mathematical identity with G=1.
                    qb_valid_u16 = ax.dsl.transpose(
                        ax.dsl.index_select(exact_mask_t_u16, safe_blks_u32, dim=0), perm=(1, 0)
                    )
                    if slot_valid_u16 is not None:
                        valid_2d_u16 = ax.dsl.mul(
                            qb_valid_u16, slot_valid_u16.reshape(1, k_batch), output_dtype=ax.uint16
                        )
                    else:
                        valid_2d_u16 = qb_valid_u16
                    slot_bias_bf16 = ax.dsl.mul(
                        ax.dsl.sub(one_bf16, ax.dsl.cast(valid_2d_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                        neg_mask_bf16,
                        output_dtype=ax.bf16,
                    ).reshape(q_chunk_blocks, 1, k_batch, 1)
                    ex_scores_4d = ex_scores.reshape(q_chunk_blocks, block_size, k_batch, block_size)
                    ax.dsl.add(ex_scores_4d, slot_bias_bf16, output_dtype=ax.bf16, r=ex_scores_4d)
                elif slot_valid_u16 is not None:
                    slot_bias_bf16 = ax.dsl.mul(
                        ax.dsl.sub(one_bf16, ax.dsl.cast(slot_valid_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                        neg_mask_bf16,
                        output_dtype=ax.bf16,
                    ).reshape(1, k_batch, 1)
                    ex_scores_3d = ex_scores.reshape(block_size, k_batch, block_size)
                    ax.dsl.add(ex_scores_3d, slot_bias_bf16, output_dtype=ax.bf16, r=ex_scores_3d)
                return _online_exact_update(ex_scores, v_blk, row_max_c, row_sum_c, acc_c)

            eb_idx = _ltx_scalar_i32(0, "sf_ebi")
            row_max, row_sum, acc = ax.dsl.range(
                eb_idx, zero_i, union_batches, step_1, exact_batch_body, row_max, row_sum, acc, unroll_factor=unroll
            )

            if has_tail_pad:
                et_idx = _ltx_scalar_i32(0, "sf_eti")
                if q_chunk_blocks > 1:
                    tail_qb_bias_bf16 = ax.dsl.mul(
                        ax.dsl.sub(one_bf16, ax.dsl.cast(tail_mask_grp_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                        neg_mask_bf16,
                        output_dtype=ax.bf16,
                    ).reshape(q_chunk_blocks, 1, 1)
                    last_bias_bf16 = ax.dsl.add(
                        tail_tok_bias_bf16.reshape(1, 1, block_size), tail_qb_bias_bf16, output_dtype=ax.bf16
                    )
                else:
                    last_bias_bf16 = tail_tok_bias_bf16

                def exact_last_blk_body(et_i, row_max_c, row_sum_c, acc_c):
                    last_row_u32 = ax.dsl.add(h_blk_base_u32, last_blk_u32, output_dtype=ax.uint32)
                    k_last = ax.dsl.index_select(k_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                    v_last = ax.dsl.index_select(v_core_flat, last_row_u32, dim=0).reshape(block_size, head_dim)
                    # matmul/add: q_grp_2d [G*B,D] BF16 @ k_last^T [B,D] BF16 + tail bias -> [G*B,B] BF16.
                    last_scores = ax.dsl.matmul(q_grp_2d, k_last, transposed=True, output_dtype=ax.bf16)
                    if q_chunk_blocks > 1:
                        ls_3d = last_scores.reshape(q_chunk_blocks, block_size, block_size)
                        ax.dsl.add(ls_3d, last_bias_bf16, output_dtype=ax.bf16, r=ls_3d)
                    else:
                        ax.dsl.add(last_scores, last_bias_bf16, output_dtype=ax.bf16, r=last_scores)
                    return _online_exact_update(last_scores, v_last, row_max_c, row_sum_c, acc_c)

                row_max, row_sum, acc = ax.dsl.range(
                    et_idx, zero_i, union_tail_trips, step_1, exact_last_blk_body, row_max, row_sum, acc
                )

            if not enable_adaptive_per_qb:
                out_blk = ax.dsl.div(acc, row_sum, output_dtype=ax.bf16)
                out_rows_u32 = ax.dsl.add(out_grp_lane_u32, out_blk_base_u32, output_dtype=ax.uint32)
                ax.dsl.select_scatter(out_blk, out_rows_u32, dim=0, r=out_flat)
                return out_flat

            # Leaf 0/1-trip union store (Depth 3, no nested loops).
            us_idx = _ltx_scalar_i32(0, "sf_usi")

            def union_store_body(us_i, out_dst):
                out_blk = ax.dsl.div(acc, row_sum, output_dtype=ax.bf16)
                out_rows_u32 = ax.dsl.add(out_grp_lane_u32, out_blk_base_u32, output_dtype=ax.uint32)
                ax.dsl.select_scatter(out_blk, out_rows_u32, dim=0, r=out_dst)
                return out_dst

            ax.dsl.range(us_idx, zero_i, use_union_i32, step_1, union_store_body, out_flat)

            # Branch 2 (0 or <= q_chunk_blocks trips): per-QB exact fallback for low-overlap groups.
            # Clamp to remaining valid blocks so partial tail chunks skip padded QB lanes.
            # Use unroll=2 at cap >= 512 (15s, batches1 >= 3) to overlap SDMA/CONV/TENG without 3x IDMA bloat.
            rem_valid_blks = ax.dsl.sub(valid_blocks_i32, qb_base_i32, output_dtype=ax.int32)
            valid_qcb = ax.dsl.minimum(qcb_i32, rem_valid_blks)
            per_qb_trips = ax.dsl.mul(valid_qcb, use_per_qb_i32, output_dtype=ax.int32)
            return _run_per_qb_exact(per_qb_trips, 3 if capacity_blocks >= 512 else 1, out_flat)

        qc_idx = _ltx_scalar_i32(0, "sf_qci")

        def q_chunk_body(qc_i, out_flat):
            if q_chunk_blocks > 1:
                qb_base_i32 = ax.dsl.mul(qc_i, qcb_i32, output_dtype=ax.int32)
                qb_chunk_i32 = ax.dsl.add(qcb_lane_i32, qb_base_i32, output_dtype=ax.int32)
                safe_qb_i32 = ax.dsl.minimum(qb_chunk_i32, last_blk_i32)
                safe_qb_u32 = ax.dsl.cast(safe_qb_i32, dtype=ax.uint32)
            else:
                qb_base_i32 = qc_i
                safe_qb_i32 = qc_i
                safe_qb_u32 = ax.dsl.cast(qc_i, dtype=ax.uint32)

            q_rows_u32 = ax.dsl.add(h_blk_base_u32, safe_qb_u32, output_dtype=ax.uint32)
            q_chunk_2d = ax.dsl.index_select(q_core_flat, q_rows_u32, dim=0).reshape(chunk_m, head_dim)
            qlen_chunk = ax.dsl.index_select(blens_1d, safe_qb_u32, dim=0)
            # reciprocal/mul: qlen_chunk [qcb] FP32 -> inv_qlen_log2 [qcb, 1] FP32.
            inv_qlen_log2 = ax.dsl.mul(
                ax.dsl.reciprocal(qlen_chunk, output_dtype=ax.fp32), log2_e_t, output_dtype=ax.fp32
            ).reshape(q_chunk_blocks, 1)
            route_thr_chunk = ax.dsl.index_select(thr_h, safe_qb_u32, dim=0).reshape(q_chunk_blocks, 1)

            # Phase 1: Compute exact routing column sums via two-term BF16 split
            # q_sum = q_hi + q_lo so sum_r (q_r @ kc^T) = (q_hi @ kc^T) + (q_lo @ kc^T)
            # in FP32 without materializing a [M, cap_N] FP32 score buffer or running
            # a slow non-contiguous dim=1 AxReduceSum (~64 us/chunk).
            q_3d = q_chunk_2d.reshape(q_chunk_blocks, block_size, head_dim)
            q_sum_fp32 = ax.dsl.matmul(ones_q_reduce_bf16, q_3d, transposed=False, output_dtype=ax.fp32).reshape(
                q_chunk_blocks, head_dim
            )
            q_hi_bf16 = ax.dsl.cast(q_sum_fp32, dtype=ax.bf16)
            q_lo_bf16 = ax.dsl.cast(
                ax.dsl.sub(q_sum_fp32, ax.dsl.cast(q_hi_bf16, dtype=ax.fp32), output_dtype=ax.fp32),
                dtype=ax.bf16,
            )
            col_sum_hi = ax.dsl.matmul(q_hi_bf16, kc_h, transposed=True, output_dtype=ax.fp32)
            col_sum_lo = ax.dsl.matmul(q_lo_bf16, kc_h, transposed=True, output_dtype=ax.fp32)
            mean_col_all = ax.dsl.mul(
                ax.dsl.add(col_sum_hi, col_sum_lo, output_dtype=ax.fp32),
                inv_qlen_log2,
                output_dtype=ax.fp32,
            )
            # Materialize approx scores directly in BF16 (saves 372 KiB OCM + AxCast).
            approx_buf = ax.dsl.matmul(q_chunk_2d, kc_h, transposed=True, output_dtype=ax.bf16).reshape(
                q_chunk_blocks, block_size, capacity_blocks
            )

            # Build chunk-wide per-head exact routing mask (UINT16 0/1 of shape [qcb, cap_N]).
            above_all_u16 = _gt_mask_u16(mean_col_all, route_thr_chunk)
            nbr_all_u16 = _abs_le_one_mask_u16(safe_qb_i32.reshape(q_chunk_blocks, 1), blk_lane_2d)
            exact_mask_all_u16 = ax.dsl.maximum(above_all_u16, nbr_all_u16, output_dtype=ax.uint16)
            if has_sink:
                exact_mask_all_u16 = ax.dsl.maximum(exact_mask_all_u16, in_sink_all_2d_u16, output_dtype=ax.uint16)
            if has_capacity_pad:
                exact_mask_all_u16 = ax.dsl.mul(exact_mask_all_u16, valid_kb_mask_2d_u16, output_dtype=ax.uint16)
                approx_mask_all_u16 = ax.dsl.sub(valid_kb_mask_2d_u16, exact_mask_all_u16, output_dtype=ax.uint16)
            else:
                approx_mask_all_u16 = ax.dsl.sub(one_u16, exact_mask_all_u16, output_dtype=ax.uint16)

            approx_bias_blk = ax.dsl.mul(
                ax.dsl.sub(one_bf16, ax.dsl.cast(approx_mask_all_u16, dtype=ax.bf16), output_dtype=ax.bf16),
                neg_mask_bf16,
                output_dtype=ax.bf16,
            ).reshape(q_chunk_blocks, 1, capacity_blocks)
            # add/max/sub: prepare shifted BF16 approx scores in-place for hardware exp_sum fusion.
            ax.dsl.add(approx_buf, approx_bias_blk, output_dtype=ax.bf16, r=approx_buf)
            row_max_2d = ax.dsl.maximum(
                ax.dsl.cast(
                    ax.dsl.max(approx_buf.reshape(chunk_m, capacity_blocks), dim=-1, keepdim=True), dtype=ax.fp32
                ),
                max_floor_f,
                output_dtype=ax.fp32,
            )
            approx_2d = approx_buf.reshape(chunk_m, capacity_blocks)
            ax.dsl.sub(approx_2d, ax.dsl.cast(row_max_2d, dtype=ax.bf16), output_dtype=ax.bf16, r=approx_2d)
            # Dual exp (BF16 + FP32) + reduce_sum triggers hardware exp_sum fusion (eliminating
            # per-qb FP32 cast + multiply loops). Since all full blocks have length B and only
            # last_blk has deficit (B - L_{N-1}), sum_j L_j p_j = B*sum(p) - (B-L_{N-1})*p_{N-1}.
            approx_probs_bf16 = ax.dsl.exp(approx_2d, output_dtype=ax.bf16)
            approx_probs_fp32 = ax.dsl.exp(approx_2d, output_dtype=ax.fp32)
            row_sum_unit = ax.dsl.sum(approx_probs_fp32, dim=-1, keepdim=False, output_dtype=ax.fp32).reshape(
                chunk_m, 1
            )
            row_sum_2d = ax.dsl.mul(row_sum_unit, block_size_f, output_dtype=ax.fp32)
            if has_tail_pad:
                # Extract column last_blk directly along dim=1 (avoids full [M, cap_N] transpose).
                p_last_f32 = ax.dsl.cast(
                    ax.dsl.index_select(approx_probs_bf16, last_blk_u32, dim=1).reshape(chunk_m, 1),
                    dtype=ax.fp32,
                )
                ax.dsl.sub(
                    row_sum_2d,
                    ax.dsl.mul(p_last_f32, tail_len_deficit_f, output_dtype=ax.fp32),
                    output_dtype=ax.fp32,
                    r=row_sum_2d,
                )

            # matmul: approx_probs_bf16 [M,cap_N] BF16 @ vc_h [cap_N,D] BF16 -> acc_2d [M,D] FP32.
            acc_2d = ax.dsl.matmul(approx_probs_bf16, vc_h, transposed=False, output_dtype=ax.fp32)

            # Phase 2: Exact KV correction (grouped union with optional adaptive per-QB fallback,
            # or baseline per-QB loop when LTX_SOL_ADAPTIVE_GROUP_EXACT=0).
            return _run_exact_group_and_store(
                qb_base_i32, q_chunk_2d, exact_mask_all_u16, row_max_2d, row_sum_2d, acc_2d, out_flat
            )

        ax.dsl.range(qc_idx, zero_i, num_q_chunks_i32, step_1, q_chunk_body, out_flat)
        return out_flat

    ax.dsl.range(h_idx, zero_i, h_stop, step_1, head_body, out_flat)
    return out_buf


@dataclass
class LtxSolAttnStreamContext:
    """Pre-allocated Core/Head-Major device workspaces for LTX Sol-Attn.

    Owns the Core/Head-Major ``[core_num, local_heads, capacity_blocks, ...]``
    workspaces, compact summary buffers, single-block ``tail_q/k/v`` device
    buffers, ``out_buf`` (with zero-copy ``output = out_buf[:tokens]``), and
    pre-uploaded runtime control tensors so 48 layers x 3 steps incur zero
    per-call allocation or host-to-device control transfers.
    """

    tokens: int
    heads: int
    head_dim: int
    block_size: int
    chunk_blocks: int
    chunk_tokens: int
    num_blocks: int
    capacity_blocks: int
    core_num: int
    device: torch.device
    q_blks: torch.Tensor
    k_blks: torch.Tensor
    v_blks: torch.Tensor
    qbar: torch.Tensor
    kc: torch.Tensor
    vc: torch.Tensor
    threshold: torch.Tensor
    block_lengths: torch.Tensor
    valid_blocks_t: torch.Tensor
    valid_tokens_t: torch.Tensor
    chunk_block_offsets: torch.Tensor
    chunk_valid_blocks: torch.Tensor
    tail_q: torch.Tensor
    tail_k: torch.Tensor
    tail_v: torch.Tensor
    out_buf: torch.Tensor
    output: torch.Tensor


def init_ltx_sol_attn_stream(
    tokens: int,
    heads: int,
    head_dim: int,
    *,
    device: torch.device | str = "cpu",
    block_size: int = LTX_SOL_BLOCK,
    chunk_blocks: Optional[int] = None,
    kv_chunks: Optional[int] = None,
    core_num: int = 4,
) -> LtxSolAttnStreamContext:
    """Allocate persistent Core/Head-Major device workspaces for LTX Sol-Attn.

    Workspace capacity is always a multiple of ``chunk_blocks`` so Phase 1
    chunk-wide approximate routing cleanly tiles ``capacity_blocks``. When
    ``kv_chunks`` is provided (e.g. ``100`` chunks = ``51,200`` tokens), the
    workspaces use a fixed ``kv_chunks * chunk_blocks`` capacity so different
    video durations share the same compiled AX8860 forward/stats binaries.
    """
    if tokens <= 0 or heads <= 0 or head_dim <= 0 or block_size <= 0 or core_num <= 0:
        raise ValueError("tokens, heads, head_dim, block_size, and core_num must be positive")
    if heads % core_num != 0:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")

    dev = torch.device(device)
    num_blocks = (tokens + block_size - 1) // block_size
    eff_chunk_blocks = (
        int(chunk_blocks) if chunk_blocks is not None else max(1, min(num_blocks, LTX_SOL_STREAM_CHUNK_BLOCKS))
    )
    if eff_chunk_blocks <= 0:
        raise ValueError("chunk_blocks must be positive")
    chunk_tokens = eff_chunk_blocks * block_size
    num_chunks = (tokens + chunk_tokens - 1) // chunk_tokens

    if kv_chunks is not None:
        if int(kv_chunks) < num_chunks:
            raise ValueError(
                f"kv_chunks={kv_chunks} provides {int(kv_chunks) * eff_chunk_blocks} blocks, "
                f"fewer than required {num_chunks * eff_chunk_blocks} for {num_chunks} chunks ({num_blocks} blocks)"
            )
        capacity_blocks = int(kv_chunks) * eff_chunk_blocks
    else:
        capacity_blocks = num_chunks * eff_chunk_blocks

    # Fill trailing capacity block lengths with 1.0 so reciprocal never divides by zero.
    lengths = [float(min(block_size, tokens - b * block_size)) for b in range(num_blocks)]
    if capacity_blocks > num_blocks:
        lengths.extend([1.0] * (capacity_blocks - num_blocks))

    offsets_list = []
    valid_blks_list = []
    for c_idx in range(num_chunks):
        c0 = c_idx * chunk_tokens
        c_len = min(chunk_tokens, tokens - c0)
        offsets_list.append([c_idx * eff_chunk_blocks])
        valid_blks_list.append([(c_len + block_size - 1) // block_size])

    local_heads = heads // core_num
    # Zero summary buffers when unused trailing chunks exist beyond num_chunks so
    # capacity-padded slots stay finite (0.0) across repeated context reuse.
    has_extra_chunks = capacity_blocks > num_chunks * eff_chunk_blocks
    qbar = (
        torch.zeros((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.float32, device=dev)
        if has_extra_chunks
        else torch.empty((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.float32, device=dev)
    )
    kc = (
        torch.zeros((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
        if has_extra_chunks
        else torch.empty((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
    )
    vc = (
        torch.zeros((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
        if has_extra_chunks
        else torch.empty((core_num, local_heads, capacity_blocks, head_dim), dtype=torch.bfloat16, device=dev)
    )
    out_buf = torch.empty((capacity_blocks * block_size, heads, head_dim), dtype=torch.bfloat16, device=dev)

    return LtxSolAttnStreamContext(
        tokens=int(tokens),
        heads=int(heads),
        head_dim=int(head_dim),
        block_size=int(block_size),
        chunk_blocks=int(eff_chunk_blocks),
        chunk_tokens=int(chunk_tokens),
        num_blocks=int(num_blocks),
        capacity_blocks=int(capacity_blocks),
        core_num=int(core_num),
        device=dev,
        q_blks=torch.empty(
            (core_num, local_heads, capacity_blocks, block_size, head_dim), dtype=torch.bfloat16, device=dev
        ),
        k_blks=torch.empty(
            (core_num, local_heads, capacity_blocks, block_size, head_dim), dtype=torch.bfloat16, device=dev
        ),
        v_blks=torch.empty(
            (core_num, local_heads, capacity_blocks, block_size, head_dim), dtype=torch.bfloat16, device=dev
        ),
        qbar=qbar,
        kc=kc,
        vc=vc,
        threshold=torch.empty((core_num, local_heads, capacity_blocks), dtype=torch.float32, device=dev),
        block_lengths=torch.tensor(lengths, dtype=torch.float32, device=dev),
        valid_blocks_t=torch.tensor([num_blocks], dtype=torch.int32, device=dev),
        valid_tokens_t=torch.tensor([tokens], dtype=torch.int32, device=dev),
        chunk_block_offsets=torch.tensor(offsets_list, dtype=torch.int32, device=dev),
        chunk_valid_blocks=torch.tensor(valid_blks_list, dtype=torch.int32, device=dev),
        tail_q=torch.empty((block_size, heads, head_dim), dtype=torch.bfloat16, device=dev),
        tail_k=torch.empty((block_size, heads, head_dim), dtype=torch.bfloat16, device=dev),
        tail_v=torch.empty((block_size, heads, head_dim), dtype=torch.bfloat16, device=dev),
        out_buf=out_buf,
        output=out_buf[:tokens],
    )


def _sink_block_bounds(tokens: int, sink_tokens: int, sink_start: int, block_size: int) -> tuple[int, int]:
    if sink_tokens <= 0:
        return 0, 0
    num_blocks = (tokens + block_size - 1) // block_size
    s0 = min(sink_start // block_size, num_blocks)
    s1 = min((sink_start + sink_tokens + block_size - 1) // block_size, num_blocks)
    return s0, max(s0, s1)


def _validate_sol_stream_context(
    ctx: LtxSolAttnStreamContext,
    *,
    tokens: int,
    heads: int,
    head_dim: int,
    block_size: int,
    core_num: int,
    device: torch.device,
) -> None:
    if (
        ctx.tokens != tokens
        or ctx.heads != heads
        or ctx.head_dim != head_dim
        or ctx.block_size != block_size
        or ctx.core_num != core_num
        or ctx.device != device
    ):
        raise ValueError(
            "stream_ctx mismatch: expected "
            f"(tokens={tokens}, heads={heads}, head_dim={head_dim}, block_size={block_size}, "
            f"core_num={core_num}, device={device}), got "
            f"(tokens={ctx.tokens}, heads={ctx.heads}, head_dim={ctx.head_dim}, "
            f"block_size={ctx.block_size}, core_num={ctx.core_num}, device={ctx.device})"
        )


def _select_sol_k_batch(capacity_blocks: int, block_size: int, head_dim: int) -> int:
    """Select exact KV batch width (power of 2) for ``ltx_sol_attn_forward_kernel``."""
    # On very long sequences (cap >= 512), 32-block (2048-token) exact batches with unroll=3
    # maximize DMA/Compute overlap and minimize loop/IDMA overhead; on medium sequences
    # (32 <= cap < 512, e.g. 5s video at ~85-88% sparsity with ~34 exact blocks/qb), use
    # 16-block batches (256 KiB K/V at B=64, D=128) to keep exact iterations compact (~3/qb).
    if capacity_blocks >= 512 and block_size * head_dim * 32 * 2 <= 512 * 1024:
        return 32
    if capacity_blocks >= 32 and block_size * head_dim * 16 * 2 <= 512 * 1024:
        return 16
    if capacity_blocks >= 16 and block_size * head_dim * 8 * 2 <= 512 * 1024:
        return 8
    if capacity_blocks >= 4:
        return 4
    return 1


def run_ltx_sol_attn_prepacked(
    stream_ctx: LtxSolAttnStreamContext,
    *,
    tau: float = 1.0,
    scale: Optional[float] = None,
    sink_tokens: int = 0,
    sink_start: int = 0,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch Sol-Attn Phase 2 (stats/threshold) + Phase 3 (sparse forward) on a prepacked context.

    Expects ``stream_ctx.q_blks``, ``k_blks``, ``v_blks``, ``qbar``, ``kc``, and ``vc``
    to have already been populated on-device (e.g. by ``run_ltx_qkv_sol_repack``), avoiding
    any intermediate ``[T, H, D]`` Q/K/V DDR buffers and skipping ``ltx_sol_attn_chunk_repack_kernel``.
    """
    if sink_tokens < 0 or sink_start < 0:
        raise ValueError("sink_tokens and sink_start must be non-negative")
    tokens = stream_ctx.tokens
    heads = stream_ctx.heads
    head_dim = stream_ctx.head_dim
    block_size = stream_ctx.block_size
    core_num = stream_ctx.core_num

    eff_scale = float(head_dim**-0.5) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {scale}")

    out = stream_ctx.output if output is None else output
    _require_bf16("output", out, (tokens, heads, head_dim))
    if not out.is_contiguous():
        raise ValueError("output tensor must be contiguous")
    _check_same_device(stream_ctx.q_blks, output=out)

    capacity_blocks = stream_ctx.capacity_blocks
    sink_s, sink_e = _sink_block_bounds(tokens, sink_tokens, sink_start, block_size)
    k_batch = _select_sol_k_batch(capacity_blocks, block_size, head_dim)
    has_tail_pad = (tokens % block_size) != 0
    has_capacity_pad = capacity_blocks != stream_ctx.num_blocks

    ensure_brun_session()

    # Phase 2: Single-launch global key-centroid stats + diagonal thresholds.
    ltx_sol_attn_stats_thresh_kernel[core_num](
        stream_ctx.qbar,
        stream_ctx.kc,
        stream_ctx.valid_blocks_t,
        stream_ctx.threshold,
        float(tau),
        eff_scale,
    )

    # Phase 3: Single-launch sparse attention forward over all valid query blocks.
    # Pass env-controlled optimization flags as compile-time kernel args so BRUN cache keys
    # stay strictly isolated when toggling LTX_SOL_ADAPTIVE_GROUP_EXACT, LTX_SOL_UNION_OVERLAP_MIN,
    # or LTX_SOL_EXACT_GROUP.
    enable_grouped_exact = _env_flag_enabled("LTX_SOL_ADAPTIVE_GROUP_EXACT", default=True)
    raw_gate = os.environ.get("LTX_SOL_UNION_OVERLAP_MIN", "").strip()
    if enable_grouped_exact and raw_gate:
        overlap_gate = float(raw_gate)
        if not math.isfinite(overlap_gate):
            raise ValueError(f"LTX_SOL_UNION_OVERLAP_MIN must be finite, got {raw_gate!r}")
        if overlap_gate < 0.0:
            overlap_gate = -1.0
    else:
        overlap_gate = -1.0
    raw_grp = os.environ.get("LTX_SOL_EXACT_GROUP", "").strip()
    max_q_group = max(1, int(raw_grp)) if (enable_grouped_exact and raw_grp) else 4
    out_buf_arg = out if (output is not None and tokens == capacity_blocks * block_size) else stream_ctx.out_buf
    ltx_sol_attn_forward_kernel[core_num](
        stream_ctx.q_blks,
        stream_ctx.k_blks,
        stream_ctx.v_blks,
        stream_ctx.kc,
        stream_ctx.vc,
        stream_ctx.threshold,
        stream_ctx.block_lengths,
        stream_ctx.valid_blocks_t,
        stream_ctx.valid_tokens_t,
        out_buf_arg,
        int(k_batch),
        int(sink_s),
        int(sink_e),
        bool(sink_tokens > 0),
        bool(has_tail_pad),
        bool(has_capacity_pad),
        bool(enable_grouped_exact),
        float(overlap_gate),
        int(max_q_group),
    )
    if output is not None and out_buf_arg is not out:
        out.copy_(stream_ctx.out_buf[:tokens])

    return out


def run_ltx_sol_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float = 1.0,
    scale: Optional[float] = None,
    sink_tokens: int = 0,
    sink_start: int = 0,
    block_size: int = LTX_SOL_BLOCK,
    group_size: int = LTX_SOL_GROUP,
    core_num: int = 4,
    output: Optional[torch.Tensor] = None,
    stream_ctx: Optional[LtxSolAttnStreamContext] = None,
) -> torch.Tensor:
    """Launch LTX-2.5 32-head diagonal-threshold Sol-Attn in 3 single-launch kernels.

    Executes single-launch Core/Head-Major repack (zero-copy ``q/k/v`` plus at
    most one ``block_size`` device-padded tail block), single-launch batched
    key-centroid statistics & diagonal thresholds, and single-launch full-sequence
    sparse attention forward with OCM-resident summaries and chunk-wide
    approximate routing (grouped exact KV union + adaptive overlap gate by default).
    """
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if block_size <= 0 or group_size <= 0:
        raise ValueError("block_size and group_size must be positive")
    if sink_tokens < 0 or sink_start < 0:
        raise ValueError("sink_tokens and sink_start must be non-negative")
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    if q_c.ndim != 3 or k_c.shape != q_c.shape or v_c.shape != q_c.shape:
        raise ValueError(f"q, k, v must have matching shape [T, H, D], got {q_c.shape}, {k_c.shape}, {v_c.shape}")
    tokens, heads, head_dim = q_c.shape
    _require_bf16("q", q_c, (tokens, heads, head_dim))
    _require_bf16("k", k_c, (tokens, heads, head_dim))
    _require_bf16("v", v_c, (tokens, heads, head_dim))
    if output is not None:
        _require_bf16("output", output, (tokens, heads, head_dim))
        if not output.is_contiguous():
            raise ValueError("output tensor must be contiguous")
    if heads % core_num != 0:
        raise ValueError(f"heads ({heads}) must be divisible by core_num ({core_num})")
    _check_same_device(q_c, k=k_c, v=v_c, output=output)

    eff_scale = float(head_dim**-0.5) if scale is None else float(scale)
    if not math.isfinite(eff_scale):
        raise ValueError(f"scale must be finite, got {scale}")

    dev = q_c.device
    if stream_ctx is None:
        ctx = init_ltx_sol_attn_stream(tokens, heads, head_dim, device=dev, block_size=block_size, core_num=core_num)
    else:
        _validate_sol_stream_context(
            stream_ctx,
            tokens=tokens,
            heads=heads,
            head_dim=head_dim,
            block_size=block_size,
            core_num=core_num,
            device=dev,
        )
        ctx = stream_ctx

    ensure_brun_session()

    # Phase 1: Single-launch device-only repack into Core/Head-Major workspaces.
    full_blocks = tokens // block_size
    full_tokens = full_blocks * block_size
    tail_tokens = tokens - full_tokens
    if full_blocks == 0:
        ctx.tail_q.zero_()
        ctx.tail_k.zero_()
        ctx.tail_v.zero_()
        ctx.tail_q[:tokens] = q_c
        ctx.tail_k[:tokens] = k_c
        ctx.tail_v[:tokens] = v_c
        q_main, k_main, v_main = ctx.tail_q, ctx.tail_k, ctx.tail_v
        has_tail_blk = False
    else:
        q_main = q_c[:full_tokens]
        k_main = k_c[:full_tokens]
        v_main = v_c[:full_tokens]
        has_tail_blk = tail_tokens > 0
        if has_tail_blk:
            ctx.tail_q.zero_()
            ctx.tail_k.zero_()
            ctx.tail_v.zero_()
            ctx.tail_q[:tail_tokens] = q_c[full_tokens:]
            ctx.tail_k[:tail_tokens] = k_c[full_tokens:]
            ctx.tail_v[:tail_tokens] = v_c[full_tokens:]

    ltx_sol_attn_chunk_repack_kernel[core_num](
        q_main,
        k_main,
        v_main,
        ctx.tail_q,
        ctx.tail_k,
        ctx.tail_v,
        ctx.block_lengths,
        ctx.q_blks,
        ctx.k_blks,
        ctx.v_blks,
        ctx.qbar,
        ctx.kc,
        ctx.vc,
        eff_scale,
        int(block_size),
        bool(has_tail_blk),
    )

    return run_ltx_sol_attn_prepacked(
        ctx,
        tau=tau,
        scale=eff_scale,
        sink_tokens=sink_tokens,
        sink_start=sink_start,
        output=output,
    )
