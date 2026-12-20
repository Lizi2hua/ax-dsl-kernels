"""Fused 4-core DFlash2 Draft kernel for Qwen3.8-Flash-Next (125B-A6B) on AX8860P.

Single NPU launch per speculative round:
  1. Fused context KV projection & attend-in-OCM + deferred scatter:
     - Historical draft_kv_k/v [5, 8, 2052, 128] is 100% READ-ONLY during layers 0..4.
     - Each core owns 2 disjoint KV heads (core*2, core*2+1) and 8 Q heads (4 per KV head).
     - Newly accepted ctx_raw[0..7] and noise[0..7] share a single k_proj/v_proj load,
       attend together in OCM, and ctx K/V are scattered into draft_kv_k/v AFTER the
       Layer-4 final_norm pub/sub barrier.
  2. 5-layer causal sliding-window DFlash2 backbone (H=2560, 32Q/8KV, D=128, I=7680):
     - Pre-permuted 4-core sharded conv_proj ([5, 640, 2560], 160/core -> 40 groups/core).
     - Dynamic KV tile loop (0..8 active 256-slot tiles).
     - BF16 Q/K/V/O/conv + MXFP8 SwiGLU MLP + exact BF16/FP32 norm boundaries.
  3. Fused final_norm + candidate_selector.hidden_projection [7, 256].
  4. Fused streaming NVFP4 LM Head (zero-copy shared from dense.bin!) + online 4-core Top-16.

Also provides `q38fn_dflash2_ctx_prefill` (C=256) and `q38fn_dflash2_tap_prefill` (C=256).
"""
from __future__ import annotations

import math
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

HIDDEN = 2560
LAYERS = 5
Q_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
Q_WIDTH = Q_HEADS * HEAD_DIM       # 4096
KV_WIDTH = KV_HEADS * HEAD_DIM     # 1024
INTER = 7680
BLOCK = 8
DRAFT_ROWS = BLOCK - 1             # 7
KV_SLOTS = 2048
KV_RING_SLOTS = KV_SLOTS + 4       # 2048..2051 per-core dummy sinks
KV_TILE = 256
GROUP_SIZE = 16
SEL_RANK = 256
SEL_TOPK = 16
CORES = 4
Q_HEADS_PER_CORE = Q_HEADS // CORES      # 8
KV_HEADS_PER_CORE = KV_HEADS // CORES    # 2
Q_PER_KV = Q_HEADS // KV_HEADS           # 4
HIDDEN_PER_CORE = HIDDEN // CORES        # 640
Q_WIDTH_PER_CORE = Q_WIDTH // CORES      # 1024
KV_WIDTH_PER_CORE = KV_WIDTH // CORES    # 256
INTER_PER_CORE = INTER // CORES          # 1920
GROUPS_PER_CORE = HIDDEN_PER_CORE // GROUP_SIZE  # 40
CONV_TOTAL = 4 * (HIDDEN // GROUP_SIZE)  # 640
CONV_PER_CORE = CONV_TOTAL // CORES      # 160
MASK_NEG_INF = -1.0e30
HEAD_TILE_N = 1024
HEAD_UNROLL_N = 2


def _layer_view(t, li):
    return t[li : li + 1].reshape(*t.shape[1:])


def _kv_view(t, li, h):
    return t[li : li + 1, h : h + 1].reshape(t.shape[2], t.shape[3])


def _mm(x, w, ws=None, ws2=None, out_dtype=ax.bf16):
    if ws is None:
        return ax.dsl.matmul(x, w, transposed=True, output_dtype=out_dtype)
    if ws2 is None:
        return ax.dsl.matmul(x, w, w_scale=ws, transposed=True, output_dtype=out_dtype)
    return ax.dsl.matmul(x, w, w_scale=ws, w_scale2=ws2, transposed=True, output_dtype=out_dtype)


def _rmsnorm_4core(x_local, w_norm_ddr, core, rows, name_prefix):
    w_loc = ax.dsl.load(w_norm_ddr[core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    sq_sh = ax.dsl.create_tensor((CORES, rows), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq")
    sq_loc = ax.dsl.sum(
        ax.dsl.mul(ax.dsl.cast(x_local, dtype=ax.fp32), ax.dsl.cast(x_local, dtype=ax.fp32), output_dtype=ax.fp32),
        dim=-1, keepdim=False, output_dtype=ax.fp32,
    ).reshape(1, rows)
    ax.dsl.move(sq_loc, r=sq_sh[core : core + 1, :])
    axd.pub(sq_sh)
    sq_sh = axd.sub(sq_sh)
    sq_all = ax.dsl.create_tensor((CORES, rows), ax.fp32)
    ax.dsl.move(sq_sh, r=sq_all)
    sq = ax.dsl.sum(sq_all, dim=0, keepdim=False, output_dtype=ax.fp32).reshape(rows, 1)
    inv_rms = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(HIDDEN)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, 1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    y_norm_unit = ax.dsl.mul(ax.dsl.cast(x_local, dtype=ax.fp32), inv_rms, output_dtype=ax.bf16)
    y_loc = ax.dsl.mul(y_norm_unit, w_loc, output_dtype=ax.bf16)
    y_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sh")
    ax.dsl.move(y_loc, r=y_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    axd.pub(y_sh)
    y_sh = axd.sub(y_sh)
    y_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(y_sh, r=y_full)
    return y_loc, y_full


def _rmsnorm_head128(x, w_norm_ocm):
    xf = ax.dsl.cast(x, dtype=ax.fp32)
    sq = ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(HEAD_DIM)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, 1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(ax.dsl.mul(xf, inv, output_dtype=ax.bf16), w_norm_ocm, output_dtype=ax.bf16)


def _apply_rope_neox_2d(x, cos_t, sin_t):
    half = HEAD_DIM // 2
    x0 = x[:, :, :half]
    x1 = x[:, :, half:]
    c0 = cos_t[:, :, :half]
    c1 = cos_t[:, :, half:]
    s0 = sin_t[:, :, :half]
    s1 = sin_t[:, :, half:]
    out0 = ax.dsl.sub(ax.dsl.mul(x0, c0, output_dtype=ax.bf16), ax.dsl.mul(x1, s0, output_dtype=ax.bf16), output_dtype=ax.bf16)
    out1 = ax.dsl.add(ax.dsl.mul(x1, c1, output_dtype=ax.bf16), ax.dsl.mul(x0, s1, output_dtype=ax.bf16), output_dtype=ax.bf16)
    return ax.dsl.concat(out0, out1, dim=-1)


def _apply_conv_local(x_loc, dyn_t0, dyn_t1, base_t0, base_t1):
    c0 = ax.dsl.expand(dyn_t0.reshape(BLOCK, GROUPS_PER_CORE, 1), shape=(BLOCK, GROUPS_PER_CORE, GROUP_SIZE)).reshape(BLOCK, HIDDEN_PER_CORE)
    c1 = ax.dsl.expand(dyn_t1.reshape(BLOCK, GROUPS_PER_CORE, 1), shape=(BLOCK, GROUPS_PER_CORE, GROUP_SIZE)).reshape(BLOCK, HIDDEN_PER_CORE)
    w0 = ax.dsl.add(base_t0, c0, output_dtype=ax.bf16)
    w1 = ax.dsl.add(base_t1, c1, output_dtype=ax.bf16)
    out0 = ax.dsl.mul(w0, x_loc, output_dtype=ax.bf16)
    x_prev = ax.dsl.concat(ax.dsl.zeros((1, HIDDEN_PER_CORE), ax.bf16), x_loc[0 : BLOCK - 1, :], dim=0)
    out1 = ax.dsl.mul(w1, x_prev, output_dtype=ax.bf16)
    return ax.dsl.add(out0, out1, output_dtype=ax.bf16)


def _streaming_head_top16(h7_ocm, lm_head_w, lm_head_s, lm_head_s2, core, top16_vals_out, top16_ids_out):
    vocab = lm_head_w.shape[0]
    total_tiles = math.ceil(vocab / HEAD_TILE_N)
    total_groups = total_tiles // HEAD_UNROLL_N

    s2 = ax.dsl.load(lm_head_s2) if lm_head_s2 is not None else None

    one_i = ax.dsl.full((1,), ax.int32, 1)
    topk_i = ax.dsl.full((1,), ax.int32, SEL_TOPK)
    topk_m1_i = ax.dsl.full((1,), ax.int32, SEL_TOPK - 1)

    run_v = ax.dsl.full((DRAFT_ROWS, SEL_TOPK), ax.fp32, -1.0e30)
    run_id = ax.dsl.zeros((DRAFT_ROWS, SEL_TOPK), ax.int32)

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
        w_tiles = []
        s_tiles = []
        starts = []
        for u in range(HEAD_UNROLL_N):
            off = base + u * HEAD_TILE_N
            end = min(vocab, off + HEAD_TILE_N)
            starts.append(off)
            w_tiles.append(ax.dsl.load(lm_head_w[off:end, :]))
            s_tiles.append(ax.dsl.load(lm_head_s[off:end, :]) if lm_head_s is not None else None)
        for u in range(HEAD_UNROLL_N):
            sc = _mm(h7_ocm, w_tiles[u], s_tiles[u], s2, out_dtype=ax.fp32)
            _merge_tile(sc, starts[u])

    for t_idx in range(total_groups * HEAD_UNROLL_N, total_tiles):
        if t_idx % CORES != core:
            continue
        off = t_idx * HEAD_TILE_N
        end = min(vocab, off + HEAD_TILE_N)
        wt = ax.dsl.load(lm_head_w[off:end, :])
        st = ax.dsl.load(lm_head_s[off:end, :]) if lm_head_s is not None else None
        sc = _mm(h7_ocm, wt, st, s2, out_dtype=ax.fp32)
        _merge_tile(sc, off)

    sh_v = ax.dsl.create_tensor((DRAFT_ROWS, CORES * SEL_TOPK), ax.fp32, ax.MemoryType.SHARED_OCM, name="df2_top16_sh_v")
    sh_i = ax.dsl.create_tensor((DRAFT_ROWS, CORES * SEL_TOPK), ax.int32, ax.MemoryType.SHARED_OCM, name="df2_top16_sh_i")
    ax.dsl.move(run_v, r=sh_v[:, core * SEL_TOPK : (core + 1) * SEL_TOPK])
    ax.dsl.move(run_id, r=sh_i[:, core * SEL_TOPK : (core + 1) * SEL_TOPK])
    axd.pub(sh_v)
    axd.pub(sh_i)
    sh_v = axd.sub(sh_v)
    sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((DRAFT_ROWS, CORES * SEL_TOPK), ax.fp32)
        all_i = ax.dsl.create_tensor((DRAFT_ROWS, CORES * SEL_TOPK), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        fin_v, fin_ord = ax.dsl.topk(all_v, k=SEL_TOPK, dim=-1)
        fin_id = ax.dsl.gather(all_i, fin_ord, dim=-1)
        ax.dsl.store(fin_v, r=top16_vals_out)
        ax.dsl.store(fin_id, r=top16_ids_out)


@ax.builder(run_mode="CRUN")
def q38fn_dflash2_draft_fused(
    # Runtime dynamic inputs
    noise_embd,        # [8, 2560] BF16
    ctx_raw,           # [8, 2560] BF16 (fc-projected, pre-hidden_norm)
    ctx_slots,         # [8] INT32 (0..2047 valid; 2048+core for invalid rows)
    ctx_pos,           # [8] INT32 (logical pos for valid rows, -1 for invalid)
    ctx_cos,           # [8, 128] BF16
    ctx_sin,           # [8, 128] BF16
    noise_cos,         # [8, 128] BF16
    noise_sin,         # [8, 128] BF16
    kv_pos,            # [2048] INT32 (historical committed slots only)
    noise_pos,         # [8] INT32
    kv_tiles_active,   # [1] INT32 (0..8)
    # Persistent Draft KV cache (READ-ONLY during layers 0..4; scattered post-barrier)
    draft_kv_k,        # [5, 8, 2052, 128] BF16
    draft_kv_v,        # [5, 8, 2052, 128] BF16
    # Stacked 5-layer weights
    hidden_norm_w,     # [2560] BF16
    input_norm_w,      # [5, 2560] BF16
    post_norm_w,       # [5, 2560] BF16
    q_norm_w,          # [5, 128] BF16
    k_norm_w,          # [5, 128] BF16
    attn_conv_base,    # [5, 2, 2, 2560] BF16
    mlp_conv_base,     # [5, 2, 2, 2560] BF16
    k_proj_w,          # [5, 1024, 2560] BF16
    v_proj_w,          # [5, 1024, 2560] BF16
    q_proj_w,          # [5, 4096, 2560] BF16
    o_proj_w,          # [5, 2560, 4096] BF16
    gate_proj_w, gate_proj_s,   # [5, 7680, 2560] MXFP8 + [5, 7680, 80] E8M0
    up_proj_w, up_proj_s,       # [5, 7680, 2560] MXFP8 + [5, 7680, 80] E8M0
    down_proj_w, down_proj_s,   # [5, 2560, 7680] MXFP8 + [5, 2560, 240] E8M0
    attn_conv_w,       # [5, 640, 2560] BF16 (permuted [core4,side2,tap2,g40])
    mlp_conv_w,        # [5, 640, 2560] BF16
    final_norm_w,      # [2560] BF16
    sel_hidden_w,      # [256, 2560] BF16
    lm_head_w,         # [V, 1280] NVFP4 packed (zero-copy shared from dense.bin)
    lm_head_s,         # [V, 160] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # Outputs
    top16_vals_out,    # [7, 16] FP32
    top16_ids_out,     # [7, 16] INT32
    sel_hidden_out,    # [7, 256] FP32
    h7_out,            # [7, 2560] BF16
):
    core = ax.program_id(0)
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)
    q_col_sl = slice(core * Q_WIDTH_PER_CORE, (core + 1) * Q_WIDTH_PER_CORE)
    conv_sl = slice(core * CONV_PER_CORE, (core + 1) * CONV_PER_CORE)
    inter_sl = slice(core * INTER_PER_CORE, (core + 1) * INTER_PER_CORE)

    ctx_slots_ocm = ax.dsl.load(ctx_slots)
    ctx_pos_ocm = ax.dsl.load(ctx_pos).reshape(1, BLOCK)
    ctx_cos_ocm = ax.dsl.load(ctx_cos).reshape(BLOCK, 1, HEAD_DIM)
    ctx_sin_ocm = ax.dsl.load(ctx_sin).reshape(BLOCK, 1, HEAD_DIM)
    noise_cos_ocm = ax.dsl.load(noise_cos).reshape(BLOCK, 1, HEAD_DIM)
    noise_sin_ocm = ax.dsl.load(noise_sin).reshape(BLOCK, 1, HEAD_DIM)
    noise_pos_ocm = ax.dsl.load(noise_pos)
    n_tiles_ocm = ax.dsl.load(kv_tiles_active)

    both_cos = ax.dsl.concat(ctx_cos_ocm, noise_cos_ocm, dim=0)
    both_sin = ax.dsl.concat(ctx_sin_ocm, noise_sin_ocm, dim=0)

    ctx_loc = ax.dsl.load(ctx_raw[:, col_sl])
    _, ctx_norm_full = _rmsnorm_4core(ctx_loc, hidden_norm_w, core, BLOCK, "df2_ctx_hn")

    x_loc = ax.dsl.load(noise_embd[:, col_sl])

    # Non-causal bidirectional self-attention across the 8-token noise block (config.json: "is_causal": false)
    noise_mask_2d = ax.dsl.zeros((BLOCK, BLOCK), ax.fp32)
    scale_f = ax.dsl.full((1,), ax.fp32, 1.0 / math.sqrt(HEAD_DIM))
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    win_m1 = ax.dsl.full((1,), ax.int32, KV_SLOTS - 1)

    q_pos_col = noise_pos_ocm.reshape(BLOCK, 1)
    q_win_lo = ax.dsl.sub(q_pos_col, win_m1, output_dtype=ax.int32)

    c_ge0 = ax.dsl.clip(ax.dsl.add(ctx_pos_ocm, one_i, output_dtype=ax.int32), min=0, max=1)
    c_leq = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(q_pos_col, ctx_pos_ocm, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
    c_gew = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(ctx_pos_ocm, q_win_lo, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
    c_valid = ax.dsl.mul(ax.dsl.mul(c_ge0, c_leq, output_dtype=ax.int32), c_gew, output_dtype=ax.int32)
    ctx_mask_2d = ax.dsl.mul(
        ax.dsl.cast(ax.dsl.sub(one_i, c_valid, output_dtype=ax.int32), dtype=ax.fp32),
        neg_inf,
        output_dtype=ax.fp32,
    )
    both_mask_2d = ax.dsl.concat(ctx_mask_2d, noise_mask_2d, dim=-1)  # [8, 16]
    both_mask_exp = ax.dsl.expand(both_mask_2d.reshape(1, BLOCK, 2 * BLOCK), shape=(Q_PER_KV, BLOCK, 2 * BLOCK)).reshape(Q_PER_KV * BLOCK, 2 * BLOCK)

    # Save [5][2] new ctx K/V matrices ([8, 128] each = 40 KB total in OCM) for deferred post-barrier scatter
    saved_ctx_k = []
    saved_ctx_v = []

    for li in range(LAYERS):
        # --- 1. Input RMSNorm + 4-core sharded attn_conv_prepare ---
        y_loc, y_full = _rmsnorm_4core(x_loc, _layer_view(input_norm_w, li), core, BLOCK, f"df2_l{li}_in")
        ac_w = ax.dsl.load(_layer_view(attn_conv_w, li)[conv_sl, :])
        ac_dyn = _mm(y_full, ac_w, None, None, out_dtype=ax.bf16)  # [8, 160] = [side2, tap2, g40]
        ab = ax.dsl.load(_layer_view(attn_conv_base, li)[:, :, col_sl])  # [2, 2, 640]
        y_conv_loc = _apply_conv_local(
            y_loc,
            ac_dyn[:, 0:GROUPS_PER_CORE], ac_dyn[:, GROUPS_PER_CORE : 2 * GROUPS_PER_CORE],
            ab[0:1, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            ab[0:1, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        y_attn_sh = ax.dsl.create_tensor((BLOCK, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_l{li}_ya")
        ax.dsl.move(y_conv_loc, r=y_attn_sh[:, col_sl])
        axd.pub(y_attn_sh)
        y_attn_sh = axd.sub(y_attn_sh)
        y_attn_full = ax.dsl.create_tensor((BLOCK, HIDDEN), ax.bf16)
        ax.dsl.move(y_attn_sh, r=y_attn_full)

        # --- 2 & 3. Per-KV-head (2 KV heads/core, 4 Q heads each) Q/K/V + GQA Attention ---
        both_in = ax.dsl.concat(ctx_norm_full, y_attn_full, dim=0)  # [16, 2560]
        qn_w = ax.dsl.load(_layer_view(q_norm_w, li))
        kn_w = ax.dsl.load(_layer_view(k_norm_w, li))
        q_lay_w = _layer_view(q_proj_w, li)
        k_lay_w = _layer_view(k_proj_w, li)
        v_lay_w = _layer_view(v_proj_w, li)

        layer_k_saved = []
        layer_v_saved = []
        attn_parts = []

        for kh_loc in range(KV_HEADS_PER_CORE):
            kv_head = core * KV_HEADS_PER_CORE + kh_loc
            q_sl_h = slice(kv_head * Q_PER_KV * HEAD_DIM, (kv_head + 1) * Q_PER_KV * HEAD_DIM)  # 512 rows (2.5 MB)
            kv_sl_h = slice(kv_head * HEAD_DIM, (kv_head + 1) * HEAD_DIM)  # 128 rows (0.64 MB)

            q_w = ax.dsl.load(q_lay_w[q_sl_h, :])
            q_raw = _mm(y_attn_full, q_w, None, None, out_dtype=ax.bf16).reshape(BLOCK * Q_PER_KV, HEAD_DIM)
            q_normed = _rmsnorm_head128(q_raw, qn_w).reshape(BLOCK, Q_PER_KV, HEAD_DIM)
            q_rot = _apply_rope_neox_2d(q_normed, noise_cos_ocm, noise_sin_ocm)  # [8, 4, 128]

            k_w = ax.dsl.load(k_lay_w[kv_sl_h, :])
            v_w = ax.dsl.load(v_lay_w[kv_sl_h, :])
            k_both = _mm(both_in, k_w, None, None, out_dtype=ax.bf16)  # [16, 128]
            v_both = _mm(both_in, v_w, None, None, out_dtype=ax.bf16)  # [16, 128]
            k_both = _rmsnorm_head128(k_both, kn_w).reshape(2 * BLOCK, 1, HEAD_DIM)
            k_both = _apply_rope_neox_2d(k_both, both_cos, both_sin).reshape(2 * BLOCK, HEAD_DIM)

            k_ctx_mat = ax.dsl.create_tensor((BLOCK, HEAD_DIM), ax.bf16)
            v_ctx_mat = ax.dsl.create_tensor((BLOCK, HEAD_DIM), ax.bf16)
            ax.dsl.move(k_both[0:BLOCK, :], r=k_ctx_mat)
            ax.dsl.move(v_both[0:BLOCK, :], r=v_ctx_mat)
            layer_k_saved.append(k_ctx_mat)
            layer_v_saved.append(v_ctx_mat)

            kv_k_lh = _kv_view(draft_kv_k, li, kv_head)
            kv_v_lh = _kv_view(draft_kv_v, li, kv_head)
            kv_k_tiles = kv_k_lh[0:KV_SLOTS, :].reshape(KV_SLOTS // KV_TILE, KV_TILE, HEAD_DIM)
            kv_v_tiles = kv_v_lh[0:KV_SLOTS, :].reshape(KV_SLOTS // KV_TILE, KV_TILE, HEAD_DIM)
            kv_pos_tiles = kv_pos.reshape(KV_SLOTS // KV_TILE, KV_TILE)

            q_flat = ax.dsl.transpose(q_rot, perm=(1, 0, 2)).reshape(Q_PER_KV * BLOCK, HEAD_DIM)
            m_acc = ax.dsl.full((Q_PER_KV * BLOCK, 1), ax.fp32, MASK_NEG_INF)
            l_acc = ax.dsl.zeros((Q_PER_KV * BLOCK, 1), ax.fp32)
            o_acc = ax.dsl.zeros((Q_PER_KV * BLOCK, HEAD_DIM), ax.fp32)

            kv_tile_idx = ax.dsl.zeros((1,), ax.int32)

            def _kv_tile_body(t_idx, m_cur, l_cur, o_cur):
                pos_tile = ax.dsl.dynamic_ld(kv_pos_tiles, t_idx, dim=(0,), output_shape=(1, KV_TILE))
                kt = ax.dsl.dynamic_ld(kv_k_tiles, t_idx, dim=(0,), output_shape=(1, KV_TILE, HEAD_DIM)).reshape(KV_TILE, HEAD_DIM)
                vt = ax.dsl.dynamic_ld(kv_v_tiles, t_idx, dim=(0,), output_shape=(1, KV_TILE, HEAD_DIM)).reshape(KV_TILE, HEAD_DIM)

                ge0 = ax.dsl.clip(ax.dsl.add(pos_tile, one_i, output_dtype=ax.int32), min=0, max=1)
                le_q = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(q_pos_col, pos_tile, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
                ge_w = ax.dsl.clip(ax.dsl.add(ax.dsl.sub(pos_tile, q_win_lo, output_dtype=ax.int32), one_i, output_dtype=ax.int32), min=0, max=1)
                valid_i = ax.dsl.mul(ax.dsl.mul(ge0, le_q, output_dtype=ax.int32), ge_w, output_dtype=ax.int32)
                mask_add = ax.dsl.mul(
                    ax.dsl.cast(ax.dsl.sub(one_i, valid_i, output_dtype=ax.int32), dtype=ax.fp32),
                    neg_inf,
                    output_dtype=ax.fp32,
                )
                mask_exp = ax.dsl.expand(mask_add.reshape(1, BLOCK, KV_TILE), shape=(Q_PER_KV, BLOCK, KV_TILE)).reshape(Q_PER_KV * BLOCK, KV_TILE)

                sc = ax.dsl.mul(ax.dsl.matmul(q_flat, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32)
                sc = ax.dsl.add(sc, mask_exp, output_dtype=ax.fp32)
                row_max = ax.dsl.max(sc, dim=-1, keepdim=True)
                m_new = ax.dsl.maximum(m_cur, row_max)
                alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
                l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
                pv = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32)
                o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
                return m_new, l_new, o_new

            m_acc, l_acc, o_acc = ax.dsl.range(
                kv_tile_idx, zero_i, n_tiles_ocm, one_i,
                _kv_tile_body,
                m_acc, l_acc, o_acc,
                unroll_factor=1,
            )

            sc_b = ax.dsl.mul(ax.dsl.matmul(q_flat, k_both, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32)
            sc_b = ax.dsl.add(sc_b, both_mask_exp, output_dtype=ax.fp32)
            m_new = ax.dsl.maximum(m_acc, ax.dsl.max(sc_b, dim=-1, keepdim=True))
            alpha = ax.dsl.exp(ax.dsl.sub(m_acc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
            p_b = ax.dsl.exp(ax.dsl.sub(sc_b, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
            l_acc = ax.dsl.add(ax.dsl.mul(l_acc, alpha, output_dtype=ax.fp32), ax.dsl.sum(p_b, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
            o_acc = ax.dsl.add(ax.dsl.mul(o_acc, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p_b, dtype=ax.bf16), v_both, output_dtype=ax.fp32), output_dtype=ax.fp32)

            part = ax.dsl.div(o_acc, l_acc, output_dtype=ax.bf16).reshape(Q_PER_KV, BLOCK, HEAD_DIM)
            part = ax.dsl.transpose(part, perm=(1, 0, 2)).reshape(BLOCK, Q_PER_KV * HEAD_DIM)  # [8, 512]
            attn_parts.append(part)

        saved_ctx_k.append(layer_k_saved)
        saved_ctx_v.append(layer_v_saved)

        attn_loc = ax.dsl.concat(attn_parts[0], attn_parts[1], dim=-1)  # [8, 1024]
        attn_sh = ax.dsl.create_tensor((BLOCK, Q_WIDTH), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_l{li}_att")
        ax.dsl.move(attn_loc, r=attn_sh[:, q_col_sl])
        axd.pub(attn_sh)
        attn_sh = axd.sub(attn_sh)
        attn_full = ax.dsl.create_tensor((BLOCK, Q_WIDTH), ax.bf16)
        ax.dsl.move(attn_sh, r=attn_full)

        # --- 4. O_proj (BF16 in 2 tiles of 320 -> 2.5 MB each) + attn_conv_finish + residual ---
        o_lay_w = _layer_view(o_proj_w, li)
        half_hid = HIDDEN_PER_CORE // 2  # 320
        yo_tiles = []
        for t in range(2):
            osl = slice(core * HIDDEN_PER_CORE + t * half_hid, core * HIDDEN_PER_CORE + (t + 1) * half_hid)
            ow = ax.dsl.load(o_lay_w[osl, :])
            yo_tiles.append(_mm(attn_full, ow, None, None, out_dtype=ax.bf16))
        yo_loc = ax.dsl.concat(yo_tiles[0], yo_tiles[1], dim=-1)  # [8, 640]
        yo_loc = _apply_conv_local(
            yo_loc,
            ac_dyn[:, 2 * GROUPS_PER_CORE : 3 * GROUPS_PER_CORE],
            ac_dyn[:, 3 * GROUPS_PER_CORE : 4 * GROUPS_PER_CORE],
            ab[1:2, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            ab[1:2, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        x_loc = ax.dsl.add(x_loc, yo_loc, output_dtype=ax.bf16)

        # --- 5. Post RMSNorm + mlp_conv_prepare + SwiGLU (MXFP8) + mlp_conv_finish ---
        m_loc, m_full = _rmsnorm_4core(x_loc, _layer_view(post_norm_w, li), core, BLOCK, f"df2_l{li}_pn")
        mc_w = ax.dsl.load(_layer_view(mlp_conv_w, li)[conv_sl, :])
        mc_dyn = _mm(m_full, mc_w, None, None, out_dtype=ax.bf16)  # [8, 160]
        mb = ax.dsl.load(_layer_view(mlp_conv_base, li)[:, :, col_sl])  # [2, 2, 640]
        m_conv_loc = _apply_conv_local(
            m_loc,
            mc_dyn[:, 0:GROUPS_PER_CORE], mc_dyn[:, GROUPS_PER_CORE : 2 * GROUPS_PER_CORE],
            mb[0:1, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            mb[0:1, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        m_in_sh = ax.dsl.create_tensor((BLOCK, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_l{li}_mi")
        ax.dsl.move(m_conv_loc, r=m_in_sh[:, col_sl])
        axd.pub(m_in_sh)
        m_in_sh = axd.sub(m_in_sh)
        m_in_full = ax.dsl.create_tensor((BLOCK, HIDDEN), ax.bf16)
        ax.dsl.move(m_in_sh, r=m_in_full)

        # Gate + Up sharded [1920, 2560] in 2 tiles of 960 (~2.4 MB each)
        act_sh = ax.dsl.create_tensor((BLOCK, INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_l{li}_act")
        half_inter = INTER_PER_CORE // 2  # 960
        g_lay_w, g_lay_s = _layer_view(gate_proj_w, li), _layer_view(gate_proj_s, li)
        u_lay_w, u_lay_s = _layer_view(up_proj_w, li), _layer_view(up_proj_s, li)
        act_tiles = []
        for t in range(2):
            tsl = slice(core * INTER_PER_CORE + t * half_inter, core * INTER_PER_CORE + (t + 1) * half_inter)
            gw = ax.dsl.load(g_lay_w[tsl, :])
            gs = ax.dsl.load(g_lay_s[tsl, :])
            g_out = _mm(m_in_full, gw, gs, None, out_dtype=ax.bf16)
            uw = ax.dsl.load(u_lay_w[tsl, :])
            us = ax.dsl.load(u_lay_s[tsl, :])
            u_out = _mm(m_in_full, uw, us, None, out_dtype=ax.bf16)
            act_tiles.append(ax.dsl.mul(ax.dsl.silu(g_out), u_out, output_dtype=ax.bf16))
        act_loc = ax.dsl.concat(act_tiles[0], act_tiles[1], dim=-1)
        ax.dsl.move(act_loc, r=act_sh[:, inter_sl])
        axd.pub(act_sh)
        act_sh = axd.sub(act_sh)
        act_full = ax.dsl.create_tensor((BLOCK, INTER), ax.bf16)
        ax.dsl.move(act_sh, r=act_full)

        # Down sharded [640, 7680] in 2 tiles of 320 (~2.4 MB each)
        d_lay_w, d_lay_s = _layer_view(down_proj_w, li), _layer_view(down_proj_s, li)
        yd_tiles = []
        for t in range(2):
            dsl_g = slice(core * HIDDEN_PER_CORE + t * half_hid, core * HIDDEN_PER_CORE + (t + 1) * half_hid)
            dw = ax.dsl.load(d_lay_w[dsl_g, :])
            ds = ax.dsl.load(d_lay_s[dsl_g, :])
            yd_tiles.append(_mm(act_full, dw, ds, None, out_dtype=ax.bf16))
        yd_loc = ax.dsl.concat(yd_tiles[0], yd_tiles[1], dim=-1)
        yd_loc = _apply_conv_local(
            yd_loc,
            mc_dyn[:, 2 * GROUPS_PER_CORE : 3 * GROUPS_PER_CORE],
            mc_dyn[:, 3 * GROUPS_PER_CORE : 4 * GROUPS_PER_CORE],
            mb[1:2, 0:1, :].reshape(1, HIDDEN_PER_CORE),
            mb[1:2, 1:2, :].reshape(1, HIDDEN_PER_CORE),
        )
        x_loc = ax.dsl.add(x_loc, yd_loc, output_dtype=ax.bf16)

    # --- 6. Final RMSNorm on rows 1..7 (ALL 4 cores sync here after finishing all 5 KV loops!) ---
    h7_loc, h7_full = _rmsnorm_4core(x_loc[1:BLOCK, :], final_norm_w, core, DRAFT_ROWS, "df2_fin")
    ax.dsl.store(h7_loc, r=h7_out[:, col_sl])

    # --- 6b. Deferred ctx K/V scatter (each core writes ONLY its own 2 disjoint KV heads!) ---
    zero_gate = ax.dsl.clip(
        ax.dsl.sub(h7_full[0:1, 0:1], h7_full[0:1, 0:1], output_dtype=ax.bf16),
        min=0.0,
        max=0.0,
    )
    for li in range(LAYERS):
        for kh_loc in range(KV_HEADS_PER_CORE):
            kv_head = core * KV_HEADS_PER_CORE + kh_loc
            kv_k_lh = _kv_view(draft_kv_k, li, kv_head)
            kv_v_lh = _kv_view(draft_kv_v, li, kv_head)
            ax.dsl.select_scatter(
                ax.dsl.add(saved_ctx_k[li][kh_loc], zero_gate, output_dtype=ax.bf16),
                ctx_slots_ocm,
                dim=0,
                r=kv_k_lh,
            )
            ax.dsl.select_scatter(
                ax.dsl.add(saved_ctx_v[li][kh_loc], zero_gate, output_dtype=ax.bf16),
                ctx_slots_ocm,
                dim=0,
                r=kv_v_lh,
            )

    # --- 7. Fused candidate_selector.hidden_projection [7, 256] ---
    sel_w_sl = slice(core * (SEL_RANK // CORES), (core + 1) * (SEL_RANK // CORES))
    sw = ax.dsl.load(sel_hidden_w[sel_w_sl, :])
    sh_out_loc = _mm(h7_full, sw, None, None, out_dtype=ax.fp32)
    ax.dsl.store(sh_out_loc, r=sel_hidden_out[:, sel_w_sl])

    # --- 8. Fused streaming NVFP4 LM Head + online 4-core Top-16 ---
    _streaming_head_top16(h7_full, lm_head_w, lm_head_s, lm_head_s2, core, top16_vals_out, top16_ids_out)

    return top16_vals_out, top16_ids_out, sel_hidden_out, h7_out


PREFILL_CHUNK = 256
PREFILL_PER_CORE = PREFILL_CHUNK // CORES  # 64


@ax.builder(run_mode="CRUN")
def q38fn_dflash2_ctx_prefill(
    ctx_raw,         # [256, 2560] BF16 (fc-projected, pre-hidden_norm)
    ctx_slots,       # [256] INT32 (0..2047 valid; 2048+core for invalid rows)
    ctx_cos,         # [256, 128] BF16
    ctx_sin,         # [256, 128] BF16
    hidden_norm_w,   # [2560] BF16
    k_proj_w,        # [5, 1024, 2560] BF16
    v_proj_w,        # [5, 1024, 2560] BF16
    k_norm_w,        # [5, 128] BF16
    draft_kv_k,      # [5, 8, 2052, 128] BF16
    draft_kv_v,      # [5, 8, 2052, 128] BF16
    done_out,        # [4] INT32
):
    core = ax.program_id(0)
    tok_sl = slice(core * PREFILL_PER_CORE, (core + 1) * PREFILL_PER_CORE)

    x_in = ax.dsl.load(ctx_raw[tok_sl, :])  # [64, 2560] BF16
    hn_w = ax.dsl.load(hidden_norm_w).reshape(1, HIDDEN)
    xf = ax.dsl.cast(x_in, dtype=ax.fp32)
    sq = ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(HIDDEN)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, 1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    ctx_norm = ax.dsl.mul(ax.dsl.mul(xf, inv, output_dtype=ax.bf16), hn_w, output_dtype=ax.bf16)

    slots_loc = ax.dsl.load(ctx_slots[tok_sl])
    cos_loc = ax.dsl.load(ctx_cos[tok_sl, :]).reshape(PREFILL_PER_CORE, 1, HEAD_DIM)
    sin_loc = ax.dsl.load(ctx_sin[tok_sl, :]).reshape(PREFILL_PER_CORE, 1, HEAD_DIM)

    for li in range(LAYERS):
        kw_all = _layer_view(k_proj_w, li)
        vw_all = _layer_view(v_proj_w, li)
        kn_w = ax.dsl.load(_layer_view(k_norm_w, li))
        for h in range(KV_HEADS):
            hsl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
            kw = ax.dsl.load(kw_all[hsl, :])
            vw = ax.dsl.load(vw_all[hsl, :])
            k_h = _mm(ctx_norm, kw, None, None, out_dtype=ax.bf16)
            v_h = _mm(ctx_norm, vw, None, None, out_dtype=ax.bf16)
            k_h = _rmsnorm_head128(k_h, kn_w).reshape(PREFILL_PER_CORE, 1, HEAD_DIM)
            k_h = _apply_rope_neox_2d(k_h, cos_loc, sin_loc).reshape(PREFILL_PER_CORE, HEAD_DIM)
            ax.dsl.select_scatter(k_h, slots_loc, dim=0, r=_kv_view(draft_kv_k, li, h))
            ax.dsl.select_scatter(v_h, slots_loc, dim=0, r=_kv_view(draft_kv_v, li, h))

    ax.dsl.store(ax.dsl.full((1,), ax.int32, 1), r=done_out[core : core + 1])
    return done_out


@ax.builder(run_mode="CRUN")
def q38fn_dflash2_tap_prefill(
    taps_in,         # [5, 256, 2560] BF16 (mean(4 HC branches) at completed layers [5,15,25,35,45])
    dflash_fc_w,     # [5, 2560, 2560] BF16
    ctx_slots,       # [256] INT32 (0..2047 valid; 2048+core for invalid rows)
    ctx_cos,         # [256, 128] BF16
    ctx_sin,         # [256, 128] BF16
    hidden_norm_w,   # [2560] BF16
    k_proj_w,        # [5, 1024, 2560] BF16
    v_proj_w,        # [5, 1024, 2560] BF16
    k_norm_w,        # [5, 128] BF16
    draft_kv_k,      # [5, 8, 2052, 128] BF16
    draft_kv_v,      # [5, 8, 2052, 128] BF16
    done_out,        # [4] INT32
):
    core = ax.program_id(0)
    tok_sl = slice(core * PREFILL_PER_CORE, (core + 1) * PREFILL_PER_CORE)

    t_locs = [ax.dsl.load(taps_in[k : k + 1, tok_sl, :].reshape(PREFILL_PER_CORE, HIDDEN)) for k in range(5)]

    # Project fc in 5 OC tiles of 512 (512 * 2560 * 2B = 2.5 MB -> zero OCM spill, zero sync!)
    oc_tiles = []
    for t_oc in range(5):
        osl = slice(t_oc * 512, (t_oc + 1) * 512)
        acc = ax.dsl.zeros((PREFILL_PER_CORE, 512), ax.fp32)
        for k in range(5):
            fw = ax.dsl.load(dflash_fc_w[k : k + 1, osl, :].reshape(512, HIDDEN))
            acc = ax.dsl.add(acc, ax.dsl.matmul(t_locs[k], fw, transposed=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        oc_tiles.append(ax.dsl.cast(acc, dtype=ax.bf16))
    x_in = ax.dsl.concat(*oc_tiles, dim=-1)  # [64, 2560] BF16

    hn_w = ax.dsl.load(hidden_norm_w).reshape(1, HIDDEN)
    xf = ax.dsl.cast(x_in, dtype=ax.fp32)
    sq = ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(HIDDEN)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, 1e-6),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    ctx_norm = ax.dsl.mul(ax.dsl.mul(xf, inv, output_dtype=ax.bf16), hn_w, output_dtype=ax.bf16)

    slots_loc = ax.dsl.load(ctx_slots[tok_sl])
    cos_loc = ax.dsl.load(ctx_cos[tok_sl, :]).reshape(PREFILL_PER_CORE, 1, HEAD_DIM)
    sin_loc = ax.dsl.load(ctx_sin[tok_sl, :]).reshape(PREFILL_PER_CORE, 1, HEAD_DIM)

    for li in range(LAYERS):
        kw_all = _layer_view(k_proj_w, li)
        vw_all = _layer_view(v_proj_w, li)
        kn_w = ax.dsl.load(_layer_view(k_norm_w, li))
        for h in range(KV_HEADS):
            hsl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
            kw = ax.dsl.load(kw_all[hsl, :])
            vw = ax.dsl.load(vw_all[hsl, :])
            k_h = _mm(ctx_norm, kw, None, None, out_dtype=ax.bf16)
            v_h = _mm(ctx_norm, vw, None, None, out_dtype=ax.bf16)
            k_h = _rmsnorm_head128(k_h, kn_w).reshape(PREFILL_PER_CORE, 1, HEAD_DIM)
            k_h = _apply_rope_neox_2d(k_h, cos_loc, sin_loc).reshape(PREFILL_PER_CORE, HEAD_DIM)
            ax.dsl.select_scatter(k_h, slots_loc, dim=0, r=_kv_view(draft_kv_k, li, h))
            ax.dsl.select_scatter(v_h, slots_loc, dim=0, r=_kv_view(draft_kv_v, li, h))

    ax.dsl.store(ax.dsl.full((1,), ax.int32, 1), r=done_out[core : core + 1])
    return done_out
