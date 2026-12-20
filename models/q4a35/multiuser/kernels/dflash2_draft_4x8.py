"""Fused 4-Core Multi-Slot DFlash2 Draft Kernel (S=1..4 slots x 8 rows = 32 rows) on AX8860P.

Single NPU launch drafts 7 speculative tokens for up to 4 concurrent users simultaneously:
  - Reads ALL 5-layer Draft weights (hidden_norm, input_norm, attn_conv, q/k/v/o_proj,
    post_norm, mlp_conv, gate/up/down_proj, final_norm, sel_hidden, NVFP4 lm_head) ONCE
    across all S=1..4 slots (~4x lower weight bandwidth per user -> ~5.5-6.5 ms for 4 users!).
  - Block-local 2-tap grouped dynamic conv runs fully vectorized across [4, 8, 512] with
    strict zero-padding at row 0 of each slot's 8-token block (ZERO cross-slot bleed!).
  - Per-slot historical sliding-window KV attention indexes directly into llama.cpp-axera's
    contiguous multi-slot pool (pool_df2_kv_k / pool_df2_kv_v: [8, 5, 2, 2052, 128] BF16)
    using single 64 KB contiguous dynamic_ld bursts, while keeping draft_kv_* 100% READ-ONLY
    during layers 0..4 and scattering new ctx K/V AFTER the Layer-4 final_norm barrier!
  - Fused streaming NVFP4 LM Head + online 4-core Top-16 across all 28 draft rows
    (outputs [4, 7, 16] vals/ids + [4, 7, 256] sel_hidden + [4, 7, 2048] h7_out).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_DFLASH2_KDIR = str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels")
if _DFLASH2_KDIR not in sys.path:
    sys.path.insert(0, _DFLASH2_KDIR)

from dflash2_draft_fused import (
    BLOCK,
    CORES,
    DRAFT_ROWS,
    GROUP_SIZE,
    GROUPS_PER_CORE,
    HEAD_DIM,
    HEAD_TILE_N,
    HEAD_UNROLL_N,
    HIDDEN,
    HIDDEN_PER_CORE,
    INTER,
    INTER_PER_CORE,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    KV_TILE,
    LAYERS,
    MASK_NEG_INF,
    Q_HEADS_PER_CORE,
    SEL_RANK,
    SEL_TOPK,
    _apply_rope_neox_2d,
    _layer_view,
    _mm,
    _rmsnorm_4core,
    _rmsnorm_head128,
)

S_MAX = 4
MAX_SLOTS = 8
ROWS_4X8 = S_MAX * BLOCK        # 32
DRAFT_4X7 = S_MAX * DRAFT_ROWS  # 28


def _apply_conv_local_4x8(x_loc, dyn_t0, dyn_t1, base_t0, base_t1):
    """Block-local 2-tap grouped dynamic conv on [32, 512] = [4, 8, 512] (ZERO cross-slot bleed!)."""
    c0 = ax.dsl.expand(dyn_t0.reshape(ROWS_4X8, GROUPS_PER_CORE, 1), shape=(ROWS_4X8, GROUPS_PER_CORE, GROUP_SIZE)).reshape(ROWS_4X8, HIDDEN_PER_CORE)
    c1 = ax.dsl.expand(dyn_t1.reshape(ROWS_4X8, GROUPS_PER_CORE, 1), shape=(ROWS_4X8, GROUPS_PER_CORE, GROUP_SIZE)).reshape(ROWS_4X8, HIDDEN_PER_CORE)
    w0 = ax.dsl.add(base_t0, c0, output_dtype=ax.bf16)
    w1 = ax.dsl.add(base_t1, c1, output_dtype=ax.bf16)
    out0 = ax.dsl.mul(w0, x_loc, output_dtype=ax.bf16)
    x_3d = x_loc.reshape(S_MAX, BLOCK, HIDDEN_PER_CORE)
    x_prev = ax.dsl.concat(
        ax.dsl.zeros((S_MAX, 1, HIDDEN_PER_CORE), ax.bf16),
        x_3d[:, 0 : BLOCK - 1, :],
        dim=1,
    ).reshape(ROWS_4X8, HIDDEN_PER_CORE)
    out1 = ax.dsl.mul(w1, x_prev, output_dtype=ax.bf16)
    return ax.dsl.add(out0, out1, output_dtype=ax.bf16)


def _streaming_head_top16_4x7(h28_ocm, lm_head_w, lm_head_s, lm_head_s2, core, top16_vals_out, top16_ids_out):
    """4-core streaming NVFP4 LM Head + online Top-16 across all 28 draft rows (4 slots x 7)."""
    vocab = lm_head_w.shape[0]
    total_tiles = math.ceil(vocab / HEAD_TILE_N)
    total_groups = total_tiles // HEAD_UNROLL_N

    s2 = ax.dsl.load(lm_head_s2) if lm_head_s2 is not None else None
    one_i = ax.dsl.full((1,), ax.int32, 1)
    topk_i = ax.dsl.full((1,), ax.int32, SEL_TOPK)
    topk_m1_i = ax.dsl.full((1,), ax.int32, SEL_TOPK - 1)

    run_v = ax.dsl.full((DRAFT_4X7, SEL_TOPK), ax.fp32, -1.0e30)
    run_id = ax.dsl.zeros((DRAFT_4X7, SEL_TOPK), ax.int32)

    def _merge_tile(tile_scores, col_start):
        cat_v = ax.dsl.concat(run_v, tile_scores, dim=-1)
        new_v, pick = ax.dsl.topk(cat_v, k=SEL_TOPK, dim=-1)
        ax.dsl.move(new_v, r=run_v)
        old_idx = ax.dsl.clip(pick, min=0, max=SEL_TOPK - 1)
        old_gid = ax.dsl.gather(run_id, old_idx, dim=-1)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), ax.dsl.full((1,), ax.int32, col_start), output_dtype=ax.int32)
        is_new = ax.dsl.clip(ax.dsl.sub(pick, topk_m1_i, output_dtype=ax.int32), min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        merged = ax.dsl.add(ax.dsl.mul(old_gid, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        ax.dsl.move(merged, r=run_id)

    for g_idx in range(core, total_groups, CORES):
        base = g_idx * HEAD_UNROLL_N * HEAD_TILE_N
        w_tiles, s_tiles, starts = [], [], []
        for u in range(HEAD_UNROLL_N):
            off = base + u * HEAD_TILE_N
            end = min(vocab, off + HEAD_TILE_N)
            starts.append(off)
            w_tiles.append(ax.dsl.load(lm_head_w[off:end, :]))
            s_tiles.append(ax.dsl.load(lm_head_s[off:end, :]) if lm_head_s is not None else None)
        for u in range(HEAD_UNROLL_N):
            sc = _mm(h28_ocm, w_tiles[u], s_tiles[u], s2, out_dtype=ax.fp32)
            _merge_tile(sc, starts[u])

    for t_idx in range(total_groups * HEAD_UNROLL_N, total_tiles):
        if t_idx % CORES != core:
            continue
        off = t_idx * HEAD_TILE_N
        end = min(vocab, off + HEAD_TILE_N)
        sc = _mm(h28_ocm, ax.dsl.load(lm_head_w[off:end, :]), ax.dsl.load(lm_head_s[off:end, :]) if lm_head_s is not None else None, s2, out_dtype=ax.fp32)
        _merge_tile(sc, off)

    sh_v = ax.dsl.create_tensor((DRAFT_4X7, CORES * SEL_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM, name="df2_4x8_top16_v")
    sh_i = ax.dsl.create_tensor((DRAFT_4X7, CORES * SEL_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="df2_4x8_top16_i")
    ax.dsl.move(run_v, r=sh_v[:, core * SEL_TOPK : (core + 1) * SEL_TOPK])
    ax.dsl.move(run_id, r=sh_i[:, core * SEL_TOPK : (core + 1) * SEL_TOPK])
    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((DRAFT_4X7, CORES * SEL_TOPK), ax.fp32)
        all_i = ax.dsl.create_tensor((DRAFT_4X7, CORES * SEL_TOPK), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        fin_v, fin_ord = ax.dsl.topk(all_v, k=SEL_TOPK, dim=-1)
        fin_id = ax.dsl.gather(all_i, fin_ord, dim=-1)
        ax.dsl.store(fin_v.reshape(S_MAX, DRAFT_ROWS, SEL_TOPK), r=top16_vals_out)
        ax.dsl.store(fin_id.reshape(S_MAX, DRAFT_ROWS, SEL_TOPK), r=top16_ids_out)


@ax.builder(run_mode="CRUN")
def qwen4_dflash2_draft_4x8(
    # --- Runtime dynamic inputs (S=1..4 slots x 8 rows) ---
    active_slots,      # [1] INT32 (1..4)
    slot_ids,          # [4] INT32 (0..7; inactive lanes repeat slot_ids[0])
    noise_embd,        # [4, 8, 2048] BF16
    ctx_raw,           # [4, 8, 2048] BF16 (fc-projected, pre-hidden_norm)
    ctx_slots,         # [4, 8] INT32 (0..2047 valid, 2048 dummy sink)
    ctx_pos,           # [4, 8] INT32 (logical pos valid, -1 invalid)
    ctx_cos,           # [4, 8, 128] BF16
    ctx_sin,           # [4, 8, 128] BF16
    noise_cos,         # [4, 8, 128] BF16
    noise_sin,         # [4, 8, 128] BF16
    kv_pos,            # [4, 2048] INT32 (HISTORICAL committed ring slots! -1 for empty/overwritten)
    noise_pos,         # [4, 8] INT32
    kv_tiles_active,   # [4] INT32 (0..8 active 256-slot tiles per slot)
    # --- Persistent Multi-Slot Draft KV pool (exact pool_df2_kv_k/v!) ---
    draft_kv_k_pool,   # [8, 5, 2, 2052, 128] BF16
    draft_kv_v_pool,   # [8, 5, 2, 2052, 128] BF16
    # --- Stacked 5-layer weights (100% shared with dflash2-npu-banks.bin!) ---
    hidden_norm_w,     # [2048] BF16
    input_norm_w,      # [5, 2048] BF16
    post_norm_w,       # [5, 2048] BF16
    q_norm_w,          # [5, 128] BF16
    k_norm_w,          # [5, 128] BF16
    attn_conv_base,    # [5, 2, 2, 2048] BF16
    mlp_conv_base,     # [5, 2, 2, 2048] BF16
    k_proj_w,          # [5, 256, 2048] BF16
    v_proj_w,          # [5, 256, 2048] BF16
    q_proj_w,          # [5, 2048, 2048] BF16
    o_proj_w,          # [5, 2048, 2048] BF16
    gate_proj_w, gate_proj_s,   # [5, 6144, 2048] MXFP8 + [5, 6144, 64] E8M0
    up_proj_w, up_proj_s,       # [5, 6144, 2048] MXFP8 + [5, 6144, 64] E8M0
    down_proj_w, down_proj_s,   # [5, 2048, 6144] MXFP8 + [5, 2048, 192] E8M0
    attn_conv_w,       # [5, 512, 2048] BF16
    mlp_conv_w,        # [5, 512, 2048] BF16
    final_norm_w,      # [2048] BF16
    sel_hidden_w,      # [256, 2048] BF16
    lm_head_w,         # [V, 1024] NVFP4 packed
    lm_head_s,         # [V, 128] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # --- Outputs ---
    top16_vals_out,    # [4, 7, 16] FP32
    top16_ids_out,     # [4, 7, 16] INT32
    sel_hidden_out,    # [4, 7, 256] FP32
    h7_out,            # [4, 7, 2048] BF16
):
    core = ax.program_id(0)
    kv_head = core // 2
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    kv_sl = slice(kv_head * HEAD_DIM, (kv_head + 1) * HEAD_DIM)
    conv_sl = slice(core * 128, (core + 1) * 128)
    inter_sl = slice(core * INTER_PER_CORE, (core + 1) * INTER_PER_CORE)

    # Load small per-call metadata once into OCM
    as_ocm = ax.dsl.load(active_slots)
    sids_ocm = ax.dsl.load(slot_ids)
    ctx_slots_ocm = ax.dsl.load(ctx_slots)                                # [4, 8]
    ctx_pos_ocm = ax.dsl.load(ctx_pos)                                    # [4, 8]
    ctx_cos_ocm = ax.dsl.load(ctx_cos).reshape(ROWS_4X8, 1, HEAD_DIM)     # [32, 1, 128]
    ctx_sin_ocm = ax.dsl.load(ctx_sin).reshape(ROWS_4X8, 1, HEAD_DIM)
    noise_cos_ocm = ax.dsl.load(noise_cos).reshape(ROWS_4X8, 1, HEAD_DIM)
    noise_sin_ocm = ax.dsl.load(noise_sin).reshape(ROWS_4X8, 1, HEAD_DIM)
    noise_pos_ocm = ax.dsl.load(noise_pos)                                # [4, 8]
    kv_tiles_ocm = ax.dsl.load(kv_tiles_active)                           # [4]

    both_cos = ax.dsl.concat(ctx_cos_ocm, noise_cos_ocm, dim=0)           # [64, 1, 128]
    both_sin = ax.dsl.concat(ctx_sin_ocm, noise_sin_ocm, dim=0)

    # Normalize all 32 ctx_raw rows once with hidden_norm -> [32, 2048]
    ctx_loc = ax.dsl.load(ctx_raw.reshape(ROWS_4X8, HIDDEN)[:, col_sl])
    _, ctx_norm_full = _rmsnorm_4core(ctx_loc, hidden_norm_w, core, ROWS_4X8, "df2_4x8_hn")

    # Initial noise residual shard [32, 512]
    x_loc = ax.dsl.load(noise_embd.reshape(ROWS_4X8, HIDDEN)[:, col_sl])

    # Constants & pre-computed causal mask
    tri_mask_np = np.where(
        np.arange(BLOCK)[:, None] >= np.arange(BLOCK)[None, :], 0.0, MASK_NEG_INF
    ).astype(np.float32)
    tri_mask_2d = ax.dsl.from_numpy(tri_mask_np)  # [8, 8]
    scale_f = ax.dsl.full((1,), ax.fp32, 1.0 / math.sqrt(HEAD_DIM))
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    win_m1 = ax.dsl.full((1,), ax.int32, KV_SLOTS - 1)
    tile_sz_i = ax.dsl.full((1,), ax.int32, KV_TILE)
    tile_chunks_i = ax.dsl.full((1,), ax.int32, KV_TILE // 4)             # 64 chunks of 4 rows (1 KB each)
    ring_chunks_i = ax.dsl.full((1,), ax.int32, KV_RING_SLOTS // 4)       # 513 (2052 / 4 exact!)
    chunk_lanes = ax.dsl.from_numpy(np.arange(KV_TILE // 4, dtype=np.int32))
    tiles_per_slot_i = ax.dsl.full((1,), ax.int32, KV_SLOTS // KV_TILE)   # 8
    planes_per_slot_i = ax.dsl.full((1,), ax.int32, LAYERS * KV_HEADS)    # 10
    ring_i = ax.dsl.full((1,), ax.int32, KV_RING_SLOTS)                   # 2052

    # 64-bit-safe 1 KB chunk views (avoids dynamic_ld 18-bit SDMA bound on 42 MB pool!)
    kv_k_chunks = draft_kv_k_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * (KV_RING_SLOTS // 4), 4, HEAD_DIM)
    kv_v_chunks = draft_kv_v_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * (KV_RING_SLOTS // 4), 4, HEAD_DIM)
    kv_k_flat = draft_kv_k_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * KV_RING_SLOTS, HEAD_DIM)
    kv_v_flat = draft_kv_v_pool.reshape(MAX_SLOTS * LAYERS * KV_HEADS * KV_RING_SLOTS, HEAD_DIM)
    kv_pos_tiles = kv_pos.reshape(S_MAX * (KV_SLOTS // KV_TILE), KV_TILE)

    saved_ctx_k = []
    saved_ctx_v = []

    for li in range(LAYERS):
        # --- 1. Input RMSNorm + 4-core sharded attn_conv_prepare across all 32 rows ONCE! ---
        y_loc, y_full = _rmsnorm_4core(x_loc, _layer_view(input_norm_w, li), core, ROWS_4X8, f"df2_4x8_l{li}_in")
        ac_w = ax.dsl.load(_layer_view(attn_conv_w, li)[conv_sl, :])
        ac_dyn = _mm(y_full, ac_w, None, None, out_dtype=ax.bf16)  # [32, 128]
        ab = ax.dsl.load(_layer_view(attn_conv_base, li)[:, :, col_sl])
        y_conv_loc = _apply_conv_local_4x8(
            y_loc,
            ac_dyn[:, 0:32], ac_dyn[:, 32:64],
            ab[0:1, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            ab[0:1, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        y_attn_sh = ax.dsl.create_tensor((ROWS_4X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_4x8_l{li}_ya")
        ax.dsl.move(y_conv_loc, r=y_attn_sh[:, col_sl])
        axd.pub(y_attn_sh)
        y_attn_sh = axd.sub(y_attn_sh)
        y_attn_full = ax.dsl.create_tensor((ROWS_4X8, HIDDEN), ax.bf16)
        ax.dsl.move(y_attn_sh, r=y_attn_full)

        # --- 2. Shared Q + Combined [ctx(32); noise(32)] K/V projections (read weights ONCE!) ---
        q_w = ax.dsl.load(_layer_view(q_proj_w, li)[col_sl, :])
        q_raw = _mm(y_attn_full, q_w, None, None, out_dtype=ax.bf16).reshape(ROWS_4X8 * Q_HEADS_PER_CORE, HEAD_DIM)
        qn_w = ax.dsl.load(_layer_view(q_norm_w, li))
        q_normed = _rmsnorm_head128(q_raw, qn_w).reshape(ROWS_4X8, Q_HEADS_PER_CORE, HEAD_DIM)
        q_rot = _apply_rope_neox_2d(q_normed, noise_cos_ocm, noise_sin_ocm)  # [32, 4, 128]
        q_4s = q_rot.reshape(S_MAX, BLOCK, Q_HEADS_PER_CORE, HEAD_DIM)

        both_in = ax.dsl.concat(ctx_norm_full, y_attn_full, dim=0)  # [64, 2048]
        k_w = ax.dsl.load(_layer_view(k_proj_w, li)[kv_sl, :])
        v_w = ax.dsl.load(_layer_view(v_proj_w, li)[kv_sl, :])
        k_both = _mm(both_in, k_w, None, None, out_dtype=ax.bf16)   # [64, 128]
        v_both = _mm(both_in, v_w, None, None, out_dtype=ax.bf16)   # [64, 128]
        kn_w = ax.dsl.load(_layer_view(k_norm_w, li))
        k_both = _rmsnorm_head128(k_both, kn_w).reshape(2 * ROWS_4X8, 1, HEAD_DIM)
        k_both = _apply_rope_neox_2d(k_both, both_cos, both_sin).reshape(2 * ROWS_4X8, HEAD_DIM)

        k_ctx_4s = ax.dsl.create_tensor((S_MAX, BLOCK, HEAD_DIM), ax.bf16)
        v_ctx_4s = ax.dsl.create_tensor((S_MAX, BLOCK, HEAD_DIM), ax.bf16)
        k_noi_4s = ax.dsl.create_tensor((S_MAX, BLOCK, HEAD_DIM), ax.bf16)
        v_noi_4s = ax.dsl.create_tensor((S_MAX, BLOCK, HEAD_DIM), ax.bf16)
        ax.dsl.move(k_both[0:ROWS_4X8, :].reshape(S_MAX, BLOCK, HEAD_DIM), r=k_ctx_4s)
        ax.dsl.move(v_both[0:ROWS_4X8, :].reshape(S_MAX, BLOCK, HEAD_DIM), r=v_ctx_4s)
        ax.dsl.move(k_both[ROWS_4X8 : 2 * ROWS_4X8, :].reshape(S_MAX, BLOCK, HEAD_DIM), r=k_noi_4s)
        ax.dsl.move(v_both[ROWS_4X8 : 2 * ROWS_4X8, :].reshape(S_MAX, BLOCK, HEAD_DIM), r=v_noi_4s)
        saved_ctx_k.append(k_ctx_4s)
        saved_ctx_v.append(v_ctx_4s)

        # --- 3. Per-Slot Historical + In-OCM [ctx(8); noise(8)] GQA (ZERO cross-core sync!) ---
        lh_off_i = ax.dsl.full((1,), ax.int32, li * KV_HEADS + kv_head)
        attn_4s_init = ax.dsl.zeros((S_MAX, BLOCK * HIDDEN_PER_CORE), ax.bf16)

        def _slot_attn_body(s_idx, attn_acc):
            sid = ax.dsl.index_select(sids_ocm, s_idx, dim=0)
            n_tiles_s = ax.dsl.index_select(kv_tiles_ocm, s_idx, dim=0)
            plane_s = ax.dsl.add(ax.dsl.mul(sid, planes_per_slot_i, output_dtype=ax.int32), lh_off_i, output_dtype=ax.int32)
            plane_chunk_base = ax.dsl.mul(plane_s, ring_chunks_i, output_dtype=ax.int32)
            pos_tile_base = ax.dsl.mul(s_idx, tiles_per_slot_i, output_dtype=ax.int32)

            q_s_bh = ax.dsl.index_select(q_4s, s_idx, dim=0).reshape(BLOCK, Q_HEADS_PER_CORE, HEAD_DIM)
            q_flat = ax.dsl.transpose(q_s_bh, perm=(1, 0, 2)).reshape(Q_HEADS_PER_CORE * BLOCK, HEAD_DIM)

            q_pos_col = ax.dsl.index_select(noise_pos_ocm, s_idx, dim=0).reshape(BLOCK, 1)
            q_win_lo = ax.dsl.sub(q_pos_col, win_m1, output_dtype=ax.int32)
            ctx_pos_s = ax.dsl.index_select(ctx_pos_ocm, s_idx, dim=0).reshape(1, BLOCK)

            m_acc = ax.dsl.full((Q_HEADS_PER_CORE * BLOCK, 1), ax.fp32, MASK_NEG_INF)
            l_acc = ax.dsl.zeros((Q_HEADS_PER_CORE * BLOCK, 1), ax.fp32)
            o_acc = ax.dsl.zeros((Q_HEADS_PER_CORE * BLOCK, HEAD_DIM), ax.fp32)

            def _kv_tile_body(t_idx, m_cur, l_cur, o_cur):
                pt_idx = ax.dsl.add(pos_tile_base, t_idx, output_dtype=ax.int32)
                pos_tile = ax.dsl.index_select(kv_pos_tiles, pt_idx, dim=0)  # [1, KV_TILE]
                chunk_base = ax.dsl.add(plane_chunk_base, ax.dsl.mul(t_idx, tile_chunks_i, output_dtype=ax.int32), output_dtype=ax.int32)
                chunk_ids = ax.dsl.add(chunk_base, chunk_lanes, output_dtype=ax.int32)
                kt = ax.dsl.index_select(kv_k_chunks, chunk_ids, dim=0).reshape(KV_TILE, HEAD_DIM)
                vt = ax.dsl.index_select(kv_v_chunks, chunk_ids, dim=0).reshape(KV_TILE, HEAD_DIM)

                ge0 = ax.dsl.clip(ax.dsl.add(pos_tile, one_i, output_dtype=ax.int32), min=0, max=1)
                le_q = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(q_pos_col, pos_tile, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
                ge_w = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(pos_tile, q_win_lo, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
                valid_i = ax.dsl.mul(ax.dsl.mul(ge0, le_q, output_dtype=ax.int32), ge_w, output_dtype=ax.int32)
                mask_add = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_i, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
                mask_exp = ax.dsl.expand(mask_add.reshape(1, BLOCK, KV_TILE), shape=(Q_HEADS_PER_CORE, BLOCK, KV_TILE)).reshape(Q_HEADS_PER_CORE * BLOCK, KV_TILE)

                sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_flat, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
                m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
                alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
                o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
                return m_new, l_new, o_new

            m_acc, l_acc, o_acc = ax.dsl.range(
                ax.dsl.zeros((1,), ax.int32), zero_i, n_tiles_s, one_i,
                _kv_tile_body, m_acc, l_acc, o_acc, unroll_factor=1,
            )

            # In-OCM [ctx_s(8); noise_s(8)] attention
            c_ge0 = ax.dsl.clip(ax.dsl.add(ctx_pos_s, one_i, output_dtype=ax.int32), min=0, max=1)
            c_leq = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(q_pos_col, ctx_pos_s, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
            c_gew = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(ctx_pos_s, q_win_lo, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
            c_val = ax.dsl.mul(ax.dsl.mul(c_ge0, c_leq, output_dtype=ax.int32), c_gew, output_dtype=ax.int32)
            ctx_m = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, c_val, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
            both_m = ax.dsl.expand(ax.dsl.concat(ctx_m, tri_mask_2d, dim=-1).reshape(1, BLOCK, 2 * BLOCK), shape=(Q_HEADS_PER_CORE, BLOCK, 2 * BLOCK)).reshape(Q_HEADS_PER_CORE * BLOCK, 2 * BLOCK)

            kb_s = ax.dsl.concat(ax.dsl.index_select(k_ctx_4s, s_idx, dim=0).reshape(BLOCK, HEAD_DIM), ax.dsl.index_select(k_noi_4s, s_idx, dim=0).reshape(BLOCK, HEAD_DIM), dim=0)
            vb_s = ax.dsl.concat(ax.dsl.index_select(v_ctx_4s, s_idx, dim=0).reshape(BLOCK, HEAD_DIM), ax.dsl.index_select(v_noi_4s, s_idx, dim=0).reshape(BLOCK, HEAD_DIM), dim=0)
            sc_b = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_flat, kb_s, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), both_m, output_dtype=ax.fp32)
            m_new = ax.dsl.maximum(m_acc, ax.dsl.max(sc_b, dim=-1, keepdim=True))
            alpha = ax.dsl.exp(ax.dsl.sub(m_acc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
            p_b = ax.dsl.exp(ax.dsl.sub(sc_b, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
            l_acc = ax.dsl.add(ax.dsl.mul(l_acc, alpha, output_dtype=ax.fp32), ax.dsl.sum(p_b, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
            o_acc = ax.dsl.add(ax.dsl.mul(o_acc, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p_b, dtype=ax.bf16), vb_s, output_dtype=ax.fp32), output_dtype=ax.fp32)

            att_s = ax.dsl.transpose(ax.dsl.div(o_acc, l_acc, output_dtype=ax.bf16).reshape(Q_HEADS_PER_CORE, BLOCK, HEAD_DIM), perm=(1, 0, 2)).reshape(1, BLOCK * HIDDEN_PER_CORE)
            ax.dsl.select_scatter(att_s, s_idx, dim=0, r=attn_acc)
            return (attn_acc,)

        (attn_4s,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, as_ocm, one_i,
            _slot_attn_body, attn_4s_init, unroll_factor=1,
        )
        attn_loc = attn_4s.reshape(ROWS_4X8, HIDDEN_PER_CORE)
        attn_sh = ax.dsl.create_tensor((ROWS_4X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_4x8_l{li}_att")
        ax.dsl.move(attn_loc, r=attn_sh[:, col_sl])
        axd.pub(attn_sh)
        attn_sh = axd.sub(attn_sh)
        attn_full = ax.dsl.create_tensor((ROWS_4X8, HIDDEN), ax.bf16)
        ax.dsl.move(attn_sh, r=attn_full)

        # --- 4. Shared O_proj + block-local attn_conv_finish + residual ---
        o_w = ax.dsl.load(_layer_view(o_proj_w, li)[col_sl, :])
        yo_loc = _apply_conv_local_4x8(
            _mm(attn_full, o_w, None, None, out_dtype=ax.bf16),
            ac_dyn[:, 64:96], ac_dyn[:, 96:128],
            ab[1:2, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            ab[1:2, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        x_loc = ax.dsl.add(x_loc, yo_loc, output_dtype=ax.bf16)

        # --- 5. Post RMSNorm + mlp_conv_prepare + Shared SwiGLU (MXFP8) + mlp_conv_finish ---
        m_loc, m_full = _rmsnorm_4core(x_loc, _layer_view(post_norm_w, li), core, ROWS_4X8, f"df2_4x8_l{li}_pn")
        mc_w = ax.dsl.load(_layer_view(mlp_conv_w, li)[conv_sl, :])
        mc_dyn = _mm(m_full, mc_w, None, None, out_dtype=ax.bf16)
        mb = ax.dsl.load(_layer_view(mlp_conv_base, li)[:, :, col_sl])
        m_conv_loc = _apply_conv_local_4x8(
            m_loc,
            mc_dyn[:, 0:32], mc_dyn[:, 32:64],
            mb[0:1, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            mb[0:1, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        m_in_sh = ax.dsl.create_tensor((ROWS_4X8, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_4x8_l{li}_mi")
        ax.dsl.move(m_conv_loc, r=m_in_sh[:, col_sl])
        axd.pub(m_in_sh)
        m_in_sh = axd.sub(m_in_sh)
        m_in_full = ax.dsl.create_tensor((ROWS_4X8, HIDDEN), ax.bf16)
        ax.dsl.move(m_in_sh, r=m_in_full)

        act_sh = ax.dsl.create_tensor((ROWS_4X8, INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_4x8_l{li}_act")
        half_inter = INTER_PER_CORE // 2
        g_lay_w, g_lay_s = _layer_view(gate_proj_w, li), _layer_view(gate_proj_s, li)
        u_lay_w, u_lay_s = _layer_view(up_proj_w, li), _layer_view(up_proj_s, li)
        act_tiles = []
        for t in range(2):
            tsl = slice(core * INTER_PER_CORE + t * half_inter, core * INTER_PER_CORE + (t + 1) * half_inter)
            g_out = _mm(m_in_full, ax.dsl.load(g_lay_w[tsl, :]), ax.dsl.load(g_lay_s[tsl, :]), None, out_dtype=ax.bf16)
            u_out = _mm(m_in_full, ax.dsl.load(u_lay_w[tsl, :]), ax.dsl.load(u_lay_s[tsl, :]), None, out_dtype=ax.bf16)
            act_tiles.append(ax.dsl.mul(ax.dsl.silu(g_out), u_out, output_dtype=ax.bf16))
        ax.dsl.move(ax.dsl.concat(act_tiles[0], act_tiles[1], dim=-1), r=act_sh[:, inter_sl])
        axd.pub(act_sh)
        act_sh = axd.sub(act_sh)
        act_full = ax.dsl.create_tensor((ROWS_4X8, INTER), ax.bf16)
        ax.dsl.move(act_sh, r=act_full)

        half_hid = HIDDEN_PER_CORE // 2
        d_lay_w, d_lay_s = _layer_view(down_proj_w, li), _layer_view(down_proj_s, li)
        yd_tiles = []
        for t in range(2):
            dsl_g = slice(core * HIDDEN_PER_CORE + t * half_hid, core * HIDDEN_PER_CORE + (t + 1) * half_hid)
            yd_tiles.append(_mm(act_full, ax.dsl.load(d_lay_w[dsl_g, :]), ax.dsl.load(d_lay_s[dsl_g, :]), None, out_dtype=ax.bf16))
        yd_loc = _apply_conv_local_4x8(
            ax.dsl.concat(yd_tiles[0], yd_tiles[1], dim=-1),
            mc_dyn[:, 64:96], mc_dyn[:, 96:128],
            mb[1:2, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            mb[1:2, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        x_loc = ax.dsl.add(x_loc, yd_loc, output_dtype=ax.bf16)

    # --- 6. Final RMSNorm on rows 1..7 of each slot (28 rows total) ---
    x_28_loc = ax.dsl.create_tensor((S_MAX, DRAFT_ROWS, HIDDEN_PER_CORE), ax.bf16)
    ax.dsl.move(x_loc.reshape(S_MAX, BLOCK, HIDDEN_PER_CORE)[:, 1:BLOCK, :], r=x_28_loc)
    h28_loc, h28_full = _rmsnorm_4core(x_28_loc.reshape(DRAFT_4X7, HIDDEN_PER_CORE), final_norm_w, core, DRAFT_4X7, "df2_4x8_fin")
    ax.dsl.store(h28_loc.reshape(S_MAX, DRAFT_ROWS, HIDDEN_PER_CORE), r=h7_out[:, :, col_sl])

    # --- 6b. Deferred post-barrier ctx K/V scatter into pool_df2_kv_k/v (Core 0 -> kv0, Core 2 -> kv1) ---
    # Static unrolled loop (ZERO ax.dsl.range inside `if core == 0 or core == 2:`!)
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(h28_full[0:1, 0:1], h28_full[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        max_s = ax.dsl.maximum(ax.dsl.sub(as_ocm, one_i, output_dtype=ax.int32), zero_i)

        for s in range(S_MAX):
            cs = ax.dsl.minimum(ax.dsl.full((1,), ax.int32, s), max_s)
            sid = ax.dsl.index_select(sids_ocm, cs, dim=0)
            slots_s = ax.dsl.index_select(ctx_slots_ocm, cs, dim=0).reshape(BLOCK)
            slot_plane0 = ax.dsl.mul(sid, planes_per_slot_i, output_dtype=ax.int32)
            for li in range(LAYERS):
                pl_i = ax.dsl.add(slot_plane0, ax.dsl.full((1,), ax.int32, li * KV_HEADS + kv_head), output_dtype=ax.int32)
                row_ids = ax.dsl.add(ax.dsl.mul(pl_i, ring_i, output_dtype=ax.int32), slots_s, output_dtype=ax.int32)
                ks = ax.dsl.add(ax.dsl.index_select(saved_ctx_k[li], cs, dim=0).reshape(BLOCK, HEAD_DIM), zero_gate, output_dtype=ax.bf16)
                vs = ax.dsl.add(ax.dsl.index_select(saved_ctx_v[li], cs, dim=0).reshape(BLOCK, HEAD_DIM), zero_gate, output_dtype=ax.bf16)
                ax.dsl.select_scatter(ks, row_ids, dim=0, r=kv_k_flat)
                ax.dsl.select_scatter(vs, row_ids, dim=0, r=kv_v_flat)

    # --- 7. Fused candidate_selector.hidden_projection [4, 7, 256] ---
    sel_w_sl = slice(core * (SEL_RANK // CORES), (core + 1) * (SEL_RANK // CORES))
    sw = ax.dsl.load(sel_hidden_w[sel_w_sl, :])
    sh_out_loc = _mm(h28_full, sw, None, None, out_dtype=ax.fp32)
    ax.dsl.store(sh_out_loc.reshape(S_MAX, DRAFT_ROWS, SEL_RANK // CORES), r=sel_hidden_out[:, :, sel_w_sl])

    # --- 8. Fused streaming NVFP4 LM Head + online 4-core Top-16 across all 28 rows ---
    _streaming_head_top16_4x7(h28_full, lm_head_w, lm_head_s, lm_head_s2, core, top16_vals_out, top16_ids_out)

    return top16_vals_out, top16_ids_out, sel_hidden_out, h7_out
