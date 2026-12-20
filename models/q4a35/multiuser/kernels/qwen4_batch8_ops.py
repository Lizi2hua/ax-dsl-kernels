"""4-core AX-DSL multi-slot building blocks for Qwen4-35B-A3B Batched Decode (B=1..8) on AX8860P.

Drop-in compatible with qwen4exp-banks.bin, qwen4exp-gdn-nvfp4.bin, dflash2-npu-banks.bin
(for NVFP4 lm_head), and the contiguous multi-slot CMM pools in llama.cpp-axera:
  - gdn_state_pool: [8, 30, 32, 128, 128] FP32
  - gdn_conv_pool:  [8, 30, 3, 8192] BF16
  - ple_state_pool: [8, 9, 8192] BF16
  - qsa_cache:      [10240, 2, 256, 2, 256] BF16
  - qsa_index_cache:[10240, 64, 128] BF16
  - qsa_raw_tail:   [10240, 4, 128] BF16

Reuses hc_read_bp, hc_write_bp, moe_verify8_layer, and streaming_lm_head_argmax verbatim
from qwen4_verify8_ops (with rows=8 and verify_rows=active_slots), while implementing
batched-projection + per-slot in-place state ops for PLE, GDN, and QSA.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_DFLASH2_KDIR = str(Path(__file__).resolve().parents[2] / "dflash2" / "kernels")
if _DFLASH2_KDIR not in sys.path:
    sys.path.insert(0, _DFLASH2_KDIR)

from qwen4_verify8_ops import (
    CORES,
    GDN_CONV_WIDTH,
    GDN_D,
    GDN_HK_PER_CORE,
    GDN_HV,
    GDN_HV_PER_CORE,
    GDN_LAYERS,
    HC_BRANCHES,
    HIDDEN,
    MASK_NEG_INF,
    MOE_EXPERTS,
    MOE_INTER,
    MOE_SH_INTER,
    MOE_TOPK,
    PLE_DIL,
    PLE_HIST,
    PLE_KERN,
    QSA_BLOCKS_PER_PAGE,
    QSA_COMPRESS,
    QSA_D,
    QSA_HKV,
    QSA_HQ,
    QSA_HQ_PER_CORE,
    QSA_IDX_D,
    QSA_IDX_H,
    QSA_INDEX_WIN_PAGES,
    QSA_LAYERS,
    QSA_PAGE,
    QSA_ROTARY,
    QSA_TOPK_BLOCKS,
    _mm_mxfp8,
    _mm_nvfp4,
    apply_partial_rope_neox,
    hc_read_bp,
    hc_read_bp_prefetch,
    hc_write_bp,
    l2norm_lastdim,
    ld_dyn0,
    moe_verify8_layer,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
    streaming_lm_head_argmax,
    sync_before_cf,
)

B_MAX = 8
MAX_SLOTS = 8
QSA_B8_TILE_BLOCKS = 64  # 64 blocks = 256 tokens; 512 / 64 = 8 exact tiles


# ---------------------------------------------------------------------------
# 1. Batched-Projection + Multi-Slot In-Place PLE (Layer 1)
# ---------------------------------------------------------------------------

def ple_batch8_bp(
    x_branch,         # [8, 2048] FP32 core-private OCM (Core c owns branch c)
    ple_embd,         # [1, 8, 2048] BF16 DDR
    active_slots,     # [1] INT32 OCM (1..8)
    slot_ids,         # [8] INT32 OCM (0..7; inactive lanes repeat slot_ids[0])
    state_active_f,   # [8] FP32 OCM (0.0 on c0==0 else 1.0)
    ple_key,          # [8192, 2048] FP8 DDR
    ple_key_s,        # [8192, 64] E8M0 DDR
    ple_value,        # [2048, 2048] FP8 DDR
    ple_value_s,      # [2048, 64] E8M0 DDR
    ple_norm_key,     # [8192] FP32 DDR
    ple_norm_query,   # [8192] FP32 DDR
    ple_norm_conv,    # [8192] FP32 DDR
    ple_conv,         # [8192, 1, 4] BF16 DDR
    ple_state_pool,   # [8, 9, 8192] BF16 DDR (MUTATED IN-PLACE for active slots!)
    core,
):
    """Branch-Parallel PLE for B=1..8 independent slots (1 token/slot)."""
    rows = B_MAX
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    v_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))  # [8, 2048] BF16

    # Value projection sharded across 4 cores -> SHARED_OCM [8, 2048]
    wv_c = ax.dsl.load(ple_value[v_sl, :])
    wvs_c = ax.dsl.load(ple_value_s[v_sl, :])
    val_c = _mm_mxfp8(emb, wv_c, wvs_c, out_dtype=ax.bf16)  # [8, 512]
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_b8_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, v_sl])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    # Key projection for branch c in 2 tiles of 1024
    half = HIDDEN // 2
    k_tiles = []
    for t in range(2):
        ksl = slice(core * HIDDEN + t * half, core * HIDDEN + (t + 1) * half)
        wk = ax.dsl.load(ple_key[ksl, :])
        wks = ax.dsl.load(ple_key_s[ksl, :])
        k_tiles.append(_mm_mxfp8(emb, wk, wks, out_dtype=ax.bf16))
    key_c = ax.dsl.concat(k_tiles[0], k_tiles[1], dim=-1)  # [8, 2048] BF16

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)

    key_n = rmsnorm_fp32(key_c, g_key, eps=1e-6, out_dtype=ax.bf16)
    qry_n = rmsnorm_fp32(x_branch, g_qry, eps=1e-6, out_dtype=ax.bf16)

    dot = ax.dsl.sum(ax.dsl.mul(key_n, qry_n, output_dtype=ax.bf16), dim=-1, keepdim=True, output_dtype=ax.bf16)
    score = ax.dsl.mul(dot, ax.dsl.full((1,), ax.bf16, HIDDEN ** -0.5), output_dtype=ax.fp32)
    neg_sc = ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    abs_sc = ax.dsl.maximum(ax.dsl.maximum(score, neg_sc, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, 1e-6), output_dtype=ax.fp32)
    root = ax.dsl.sqrt(abs_sc, output_dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    pos = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    neg = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(neg_sc, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    sgn_exact = ax.dsl.sub(pos, neg, output_dtype=ax.fp32)
    gate_c = sigmoid_exp(ax.dsl.mul(root, sgn_exact, output_dtype=ax.fp32), dtype=ax.bf16)

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)           # [8, 2048] BF16
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)   # [8, 2048] BF16

    # Vectorized 4-tap dilated conv (taps at t-9, t-6, t-3, t) across all 8 slots!
    ple_2d = ple_state_pool.reshape(MAX_SLOTS * PLE_HIST, HC_BRANCHES * HIDDEN)
    ple_2d_c = ple_2d[:, col_sl]
    nine_i = ax.dsl.full((1,), ax.int32, PLE_HIST)
    three_i = ax.dsl.full((1,), ax.int32, PLE_DIL)
    six_i = ax.dsl.full((1,), ax.int32, 2 * PLE_DIL)
    base9 = ax.dsl.mul(slot_ids, nine_i, output_dtype=ax.int32)  # [8] INT32
    sa_col = ax.dsl.cast(state_active_f, dtype=ax.bf16).reshape(rows, 1)

    tap0 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, base9, dim=0), sa_col, output_dtype=ax.bf16)
    tap1 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, ax.dsl.add(base9, three_i, output_dtype=ax.int32), dim=0), sa_col, output_dtype=ax.bf16)
    tap2 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, ax.dsl.add(base9, six_i, output_dtype=ax.int32), dim=0), sa_col, output_dtype=ax.bf16)
    taps = (tap0, tap1, tap2, normed_c)

    wc = ax.dsl.load(ple_conv[col_sl, 0:1, :].reshape(HIDDEN, PLE_KERN))
    wc_t = ax.dsl.transpose(wc, perm=(1, 0))  # [4, 2048] contiguous
    conv_acc = ax.dsl.zeros((rows, HIDDEN), ax.fp32)
    for k in range(PLE_KERN):
        conv_acc = ax.dsl.add(conv_acc, ax.dsl.mul(taps[k], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
    conv_out = ax.dsl.silu(ax.dsl.cast(conv_acc, dtype=ax.bf16), output_dtype=ax.bf16)

    # In-place shift & append normed_c[b] into ple_state_pool[slot_ids[b]] for b < active_slots
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    offs9 = ax.dsl.from_numpy(np.arange(PLE_HIST, dtype=np.int32))
    # True data dependency on conv_out so tap reads finish before in-place writes
    zero_gate = ax.dsl.clip(ax.dsl.sub(conv_out[0:1, 0:1], conv_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    normed_gated = ax.dsl.add(normed_c, zero_gate, output_dtype=ax.bf16)

    def _ple_shift_body(b_idx, dep):
        sid = ax.dsl.index_select(slot_ids, b_idx, dim=0)
        sa_b = ax.dsl.cast(ax.dsl.index_select(state_active_f, b_idx, dim=0), dtype=ax.bf16).reshape(1, 1)
        r_idx = ax.dsl.add(ax.dsl.mul(sid, nine_i, output_dtype=ax.int32), offs9, output_dtype=ax.int32)
        old_9 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, r_idx, dim=0), sa_b, output_dtype=ax.bf16)
        row_b = ax.dsl.index_select(normed_gated, b_idx, dim=0)  # [1, 2048] BF16
        new_9 = ax.dsl.concat(old_9[1:PLE_HIST, :], row_b, dim=0)
        ax.dsl.select_scatter(new_9, r_idx, dim=0, r=ple_2d_c)
        return (dep,)

    ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _ple_shift_body, zero_i, unroll_factor=1,
    )
    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Batched-Projection + Multi-Slot Pure-FP32 1-Step GDN
# ---------------------------------------------------------------------------

def gdn_batch8_layer(
    x_mixed,          # [8, 2048] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..29)
    active_slots,     # [1] INT32 OCM (1..8)
    slot_ids,         # [8] INT32 OCM
    state_active_f,   # [8] FP32 OCM
    gdn_state_pool,   # [8, 30, 32, 128, 128] FP32 DDR (MUTATED IN-PLACE!)
    gdn_conv_pool,    # [8, 30, 3, 8192] BF16 DDR (MUTATED IN-PLACE!)
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_b,
    w_q_conv, w_k_conv, w_v_conv,
    a_log, dt_bias, o_norm,
    w_o, w_o_s, w_o_s2,
    core,
    tag,
    prefetched=None,
):
    """Shared NVFP4 QKVZ/ab/W_o projections across 8 users + per-slot FP32 GDN state update."""
    rows = B_MAX
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1024, (core + 1) * 1024)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(2048 + core * 512, 2048 + (core + 1) * 512)
    cv_sl = slice(4096 + core * 1024, 4096 + (core + 1) * 1024)

    # 1) Shared Projections across all 8 users ONCE (consume prefetched w_v/w_z if supplied!)
    if prefetched is not None:
        wv_c, wvs_c, wvs2, wz_c, wzs_c, wzs2 = prefetched
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)
        z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)
    else:
        v_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_v[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s2, gdn_idx), out_dtype=ax.bf16)
        z_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_z[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s2, gdn_idx), out_dtype=ax.bf16)
    q_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_q[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s2, gdn_idx), out_dtype=ax.bf16)
    k_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_k[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s2, gdn_idx), out_dtype=ax.bf16)
    a_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_a[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32)  # [8, 8] FP32
    b_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_b[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32)  # [8, 8] FP32

    # 2) Vectorized 4-tap depthwise conv across all 8 slots + per-slot in-place conv history shift!
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    ngdn_i = ax.dsl.full((1,), ax.int32, GDN_LAYERS)
    sa_col = ax.dsl.cast(state_active_f, dtype=ax.bf16).reshape(rows, 1)

    conv_2d = gdn_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_CONV_WIDTH)
    conv_q = conv_2d[:, cq_sl]
    conv_k = conv_2d[:, ck_sl]
    conv_v = conv_2d[:, cv_sl]

    # Row base for each slot b: ((slot_ids[b] * 30) + gdn_idx) * 3
    sg_id = ax.dsl.add(ax.dsl.mul(slot_ids, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)  # [8]
    c_base = ax.dsl.mul(sg_id, three_i, output_dtype=ax.int32)  # [8]
    c_b1 = ax.dsl.add(c_base, one_i, output_dtype=ax.int32)
    c_b2 = ax.dsl.add(c_base, two_i, output_dtype=ax.int32)

    def _conv4_vec(cur_raw, conv_view, w_bank, ch_sl, ch_w):
        h0 = ax.dsl.mul(ax.dsl.index_select(conv_view, c_base, dim=0), sa_col, output_dtype=ax.bf16)
        h1 = ax.dsl.mul(ax.dsl.index_select(conv_view, c_b1, dim=0), sa_col, output_dtype=ax.bf16)
        h2 = ax.dsl.mul(ax.dsl.index_select(conv_view, c_b2, dim=0), sa_col, output_dtype=ax.bf16)
        wc = ax.dsl.transpose(ld_dyn0(w_bank[:, ch_sl, 0:1, :], gdn_idx).reshape(ch_w, 4), perm=(1, 0))
        acc = ax.dsl.mul(h0, wc[0:1, :], output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(h1, wc[1:2, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(h2, wc[2:3, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(cur_raw, wc[3:4, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        return ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16), h1, h2

    q_conv, q_h1, q_h2 = _conv4_vec(q_raw, conv_q, w_q_conv, q_sl, 512)
    k_conv, k_h1, k_h2 = _conv4_vec(k_raw, conv_k, w_k_conv, q_sl, 512)
    v_conv, v_h1, v_h2 = _conv4_vec(v_raw, conv_v, w_v_conv, v_sl, 1024)

    # Guarantee all h0/h1/h2 reads in _conv4_vec complete before _gdn_slot_body mutates conv_q/k/v!
    conv_zero_gate = ax.dsl.clip(
        ax.dsl.sub(
            ax.dsl.add(ax.dsl.add(q_conv[0:1, 0:1], k_conv[0:1, 0:1], output_dtype=ax.bf16), v_conv[0:1, 0:1], output_dtype=ax.bf16),
            ax.dsl.add(ax.dsl.add(q_conv[0:1, 0:1], k_conv[0:1, 0:1], output_dtype=ax.bf16), v_conv[0:1, 0:1], output_dtype=ax.bf16),
            output_dtype=ax.bf16,
        ),
        min=0.0,
        max=0.0,
    )
    q_raw_w = ax.dsl.add(q_raw, conv_zero_gate, output_dtype=ax.bf16)
    k_raw_w = ax.dsl.add(k_raw, conv_zero_gate, output_dtype=ax.bf16)
    v_raw_w = ax.dsl.add(v_raw, conv_zero_gate, output_dtype=ax.bf16)

    # 3) Vectorized L2Norm Q & K + repeat 4->8 heads + decay/write gates [8_slots, 8_heads]
    q_4 = l2norm_lastdim(q_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
    k_4 = l2norm_lastdim(k_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
    q_sh = ax.dsl.expand(q_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, 2, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D)
    k_sh = ax.dsl.expand(k_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, 2, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D)
    v_sh = ax.dsl.cast(v_conv.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.fp32)  # [8, 8, 128] FP32

    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(1, GDN_HV_PER_CORE)
    dtb_c = ld_dyn0(dt_bias[:, vh_sl], gdn_idx).reshape(1, GDN_HV_PER_CORE)
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    g_sh = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_raw, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
    exp_g_sh = ax.dsl.exp(g_sh, output_dtype=ax.fp32)   # [8, 8] FP32
    beta_sh = sigmoid_exp(b_raw, dtype=ax.fp32)         # [8, 8] FP32

    # 4) Per-slot Pure-FP32 1-step GDN recurrence & in-place conv+state write (ZERO cross-core sync!)
    gdn_state_2d = gdn_state_pool.reshape(MAX_SLOTS * GDN_LAYERS * GDN_HV, GDN_D * GDN_D)
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    o_init = ax.dsl.zeros((rows, GDN_HV_PER_CORE * GDN_D), ax.fp32)

    def _gdn_slot_body(b_idx, o_acc):
        # Issue 512 KB FP32 gdn_state load FIRST so it overlaps conv history scatter!
        sg_b = ax.dsl.index_select(sg_id, b_idx, dim=0)
        sa_b = ax.dsl.index_select(state_active_f, b_idx, dim=0).reshape(1, 1, 1)
        st_idx = ax.dsl.add(ax.dsl.mul(sg_b, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        s0_raw = ax.dsl.index_select(gdn_state_2d, st_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)

        # Update conv history [h1, h2, cur_raw] for slot b
        cb = ax.dsl.index_select(c_base, b_idx, dim=0)
        c_rows = ax.dsl.add(cb, offs3, output_dtype=ax.int32)
        nq_h = ax.dsl.concat(ax.dsl.index_select(q_h1, b_idx, dim=0), ax.dsl.index_select(q_h2, b_idx, dim=0), ax.dsl.index_select(q_raw_w, b_idx, dim=0), dim=0)
        nk_h = ax.dsl.concat(ax.dsl.index_select(k_h1, b_idx, dim=0), ax.dsl.index_select(k_h2, b_idx, dim=0), ax.dsl.index_select(k_raw_w, b_idx, dim=0), dim=0)
        nv_h = ax.dsl.concat(ax.dsl.index_select(v_h1, b_idx, dim=0), ax.dsl.index_select(v_h2, b_idx, dim=0), ax.dsl.index_select(v_raw_w, b_idx, dim=0), dim=0)
        ax.dsl.select_scatter(nq_h, c_rows, dim=0, r=conv_q)
        ax.dsl.select_scatter(nk_h, c_rows, dim=0, r=conv_k)
        ax.dsl.select_scatter(nv_h, c_rows, dim=0, r=conv_v)

        s0 = ax.dsl.mul(s0_raw, sa_b, output_dtype=ax.fp32)
        s0_bf16 = ax.dsl.cast(s0, dtype=ax.bf16)

        q_b = ax.dsl.index_select(q_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, GDN_D)      # [8, 1, 128] BF16
        k_b = ax.dsl.index_select(k_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, GDN_D)      # [8, 1, 128] BF16
        v_b = ax.dsl.index_select(v_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, GDN_D)      # [8, 1, 128] FP32
        eg_b = ax.dsl.index_select(exp_g_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, 1)     # [8, 1, 1] FP32
        bt_b = ax.dsl.index_select(beta_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, 1)      # [8, 1, 1] FP32

        # Exact 1-step delta rule matching verify8 (T=1) & dec_loop40:
        ks_b = ax.dsl.matmul(k_b, s0_bf16, output_dtype=ax.fp32)                              # [8, 1, 128] FP32
        qs_b = ax.dsl.matmul(q_b, s0_bf16, output_dtype=ax.fp32)                              # [8, 1, 128] FP32
        pred_b = ax.dsl.mul(ks_b, eg_b, output_dtype=ax.fp32)
        u_b = ax.dsl.mul(ax.dsl.sub(v_b, pred_b, output_dtype=ax.fp32), bt_b, output_dtype=ax.fp32)  # [8, 1, 128] FP32

        qk_b = ax.dsl.sum(
            ax.dsl.mul(ax.dsl.cast(q_b, dtype=ax.fp32), ax.dsl.cast(k_b, dtype=ax.fp32), output_dtype=ax.fp32),
            dim=-1, keepdim=True, output_dtype=ax.fp32,
        )  # [8, 1, 1] FP32
        o_b = ax.dsl.add(
            ax.dsl.mul(qs_b, eg_b, output_dtype=ax.fp32),
            ax.dsl.mul(qk_b, u_b, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        ).reshape(1, GDN_HV_PER_CORE * GDN_D)

        # In-place pure-FP32 state update: S_new = S_0 * exp(g) + k^T @ u
        delta_s = ax.dsl.mul(ax.dsl.cast(k_b, dtype=ax.fp32).reshape(GDN_HV_PER_CORE, GDN_D, 1), u_b, output_dtype=ax.fp32)
        s_new = ax.dsl.add(ax.dsl.mul(s0, eg_b, output_dtype=ax.fp32), delta_s, output_dtype=ax.fp32)
        ax.dsl.select_scatter(s_new.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), st_idx, dim=0, r=gdn_state_2d)

        ax.dsl.select_scatter(o_b, b_idx, dim=0, r=o_acc)
        return (o_acc,)

    (o_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _gdn_slot_body, o_init, unroll_factor=int(os.environ.get("AXDSL_B8_GDN_UNROLL", "2")),
    )

    # 5) Shared Gated Output RMSNorm + Row-parallel single-DMA NVFP4 W_o across all 8 rows ONCE!
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 64, (core + 1) * 64)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_single = os.environ.get("AXDSL_B8_WO_SINGLE", "1") != "0"
    if wo_single:
        wo_full = ld_dyn0(w_o[:, :, wo_ic_sl], gdn_idx)
        wos_full = ld_dyn0(w_o_s[:, :, wos_ic_sl], gdn_idx)

    o_th = o_flat.reshape(rows, GDN_HV_PER_CORE, GDN_D)
    on_w = ld_dyn0(o_norm, gdn_idx).reshape(1, 1, GDN_D)  # 1-centered, NO +1!
    o_normed = rmsnorm_fp32(o_th, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1024)

    if wo_single:
        wo_c = _mm_nvfp4(o_gated, wo_full, wos_full, wos2, out_dtype=ax.fp32)
    else:
        wo_tiles = []
        for t_oc in range(2):
            oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
            wo_tiles.append(_mm_nvfp4(o_gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], gdn_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], gdn_idx), wos2, out_dtype=ax.fp32))
        wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)  # [8, 2048] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn_b8_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 3. Batched-Projection + Multi-Slot In-Place QSA (Dense <=2048 + Exact 1-Row Sparse >2048)
# ---------------------------------------------------------------------------

def _qsa_index_update_batch8_core0(
    index_k_raw,      # [8, 128] BF16 OCM
    qsa_index_cache,  # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,     # [P_max, 4, 128] BF16 DDR (MUTATED IN-PLACE!)
    pages_ocm,        # [8, 1024] INT32 OCM
    cache_locations,  # [8, 2] INT32 OCM
    index_cos,        # [8, 32] BF16 OCM (block RoPE for positions[b] // 4)
    index_sin,        # [8, 32] BF16 OCM
    index_k_gain,     # [1, 128] FP32 OCM
    qsa_idx,          # [1] INT32 OCM
    active_slots,     # [1] INT32 OCM (1..8)
):
    """Core 0 updates qsa_raw_tail & qsa_index_cache in-place for each active slot (1 token/slot)."""
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    ten = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    bpp = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
    quarter = ax.dsl.full((1,), ax.fp32, 0.25)
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_raw_tail = qsa_raw_tail.reshape(-1, QSA_IDX_D)

    # Static unrolled loop (ZERO ax.dsl.range inside `if core == 0:` so all 4 cores keep identical range IDs!)
    for b in range(B_MAX):
        b_i = ax.dsl.full((1,), ax.int32, b)
        is_active = ax.dsl.clip(ax.dsl.sub(active_slots, b_i, output_dtype=ax.int32), min=0, max=1)
        act_f = ax.dsl.cast(is_active, dtype=ax.bf16).reshape(1, 1)
        keep_act_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), act_f, output_dtype=ax.bf16)

        pages_b = pages_ocm[b : b + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_b = ax.dsl.add(ax.dsl.mul(pages_b, ten, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
        cloc_b = cache_locations[b : b + 1, :].reshape(2)
        p0 = ax.dsl.minimum(cloc_b[0:1], max_lp)
        off0 = cloc_b[1:2]
        blk_in_page = ax.dsl.floor(ax.dsl.mul(off0, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
        slot_in_blk = ax.dsl.sub(off0, ax.dsl.mul(blk_in_page, four, output_dtype=ax.int32), output_dtype=ax.int32)

        phys_p = ax.dsl.index_select(layer_pages_b, p0, dim=0)
        tail_rows = ax.dsl.add(ax.dsl.mul(phys_p, four, output_dtype=ax.int32), lanes4, output_dtype=ax.int32)
        old_tail = ax.dsl.index_select(flat_raw_tail, tail_rows, dim=0)  # [4, 128] BF16

        k_b = index_k_raw[b : b + 1, :]  # [1, 128] BF16
        diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
        is_hit = ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
        hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
        keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
        cand_tail = ax.dsl.add(ax.dsl.mul(old_tail, keep_f, output_dtype=ax.bf16), ax.dsl.mul(k_b, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
        new_tail = ax.dsl.add(ax.dsl.mul(cand_tail, act_f, output_dtype=ax.bf16), ax.dsl.mul(old_tail, keep_act_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
        ax.dsl.select_scatter(new_tail, tail_rows, dim=0, r=flat_raw_tail)

        # Branchless pool & write when slot_in_blk == 3 AND b < active_slots
        is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, ax.dsl.full((1,), ax.int32, 2), output_dtype=ax.int32), min=0, max=1)
        do_pool_f = ax.dsl.cast(ax.dsl.mul(is_last, is_active, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
        keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

        pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(new_tail, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter, output_dtype=ax.bf16)
        normed = rmsnorm_fp32(pooled, index_k_gain, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
        c_row = index_cos[b : b + 1, :].reshape(1, 1, QSA_ROTARY // 2)
        s_row = index_sin[b : b + 1, :].reshape(1, 1, QSA_ROTARY // 2)
        rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)

        row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
        old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
        blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
        ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)


def qsa_batch8_layer(
    x_mixed,          # [8, 2048] BF16 OCM
    qsa_idx,          # [1] INT32 OCM (0..9)
    active_slots,     # [1] INT32 OCM (1..8)
    positions,        # [8] INT32 OCM
    kv_lengths,       # [8] INT32 OCM (positions[b] + 1)
    cache_locations,  # [8, 2] INT32 OCM ([p0_b, off0_b])
    pages_ocm,        # [8, 1024] INT32 OCM
    q_cos, q_sin,     # [8, 32] BF16 OCM
    index_cos, index_sin,  # [8, 32] BF16 OCM
    qsa_cache,        # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,  # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,     # [P_max, 4, 128] BF16 DDR (MUTATED IN-PLACE!)
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
    prefetched=None,
):
    """Shared MXFP8 QGKV/idx/W_o projections across 8 users + per-slot dense/exact-sparse 1-row QSA."""
    if os.environ.get("AXDSL_QSA_SLOT_PAR", "1") != "0":
        return _qsa_batch8_layer_slotpar(
            x_mixed, qsa_idx, active_slots, positions, kv_lengths, cache_locations, pages_ocm,
            q_cos, q_sin, index_cos, index_sin, qsa_cache, qsa_index_cache, qsa_raw_tail,
            w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s, w_index_qk, w_index_qk_s,
            q_norm, k_norm, index_q_norm, index_k_norm, core, tag, prefetched=prefetched,
        )

    rows = B_MAX
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    ten_i = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)

    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    # 1) Shared Q + Gate projection across all 8 users ONCE!
    qg_tiles = []
    for t_oc in range(2):
        sl = slice(core * 2048 + t_oc * 1024, core * 2048 + (t_oc + 1) * 1024)
        qg_tiles.append(_mm_mxfp8(x_mixed, ld_dyn0(w_q[:, sl, :], qsa_idx), ld_dyn0(w_q_s[:, sl, :], qsa_idx), out_dtype=ax.bf16))
    qg_loc = ax.dsl.concat(qg_tiles[0], qg_tiles[1], dim=-1).reshape(rows, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)  # [8, 4, 256]

    # 2) Shared K & V projections across all 8 users ONCE!
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_mxfp8(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(rows, QSA_D)
    v_cur = _mm_mxfp8(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_D)

    # 3) Core 0 runs batched indexer Q/K projection & updates qsa_raw_tail / qsa_index_cache per active slot
    iq_sh = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_iq_{tag}")
    if core == 0:
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
        iq_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 0:512, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
        ax.dsl.move(iq_rot, r=iq_sh)
        ik_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_IDX_D)
        _qsa_index_update_batch8_core0(
            ik_raw, qsa_index_cache, qsa_raw_tail, pages_ocm, cache_locations,
            index_cos, index_sin, ikn_g, qsa_idx, active_slots,
        )
    active_slots_s = sync_before_cf((iq_sh, qsa_index_cache), active_slots)
    iq_loc = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ax.dsl.move(iq_sh, r=iq_loc)

    # 4) Per-slot historical + current 1-row attention (qsa_cache is 100% READ-ONLY here!)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    win_pages = QSA_INDEX_WIN_PAGES               # 32
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE  # 2048
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    core_i = ax.dsl.full((1,), ax.int32, core)
    tb_sz = QSA_B8_TILE_BLOCKS     # 64
    tb_half = tb_sz // 2           # 32
    tb_tok = tb_sz * QSA_COMPRESS  # 256
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    bpg_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    kh_i = ax.dsl.full((1,), ax.int32, kv_head)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))

    # Hoist SHARED_OCM scratch buffers outside the per-slot range loop!
    sc_sh = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sc_{tag}")
    id_sh = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_id_{tag}")
    sync_sh = ax.dsl.create_tensor((CORES, 1), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sy_{tag}")
    kv_sh = ax.dsl.create_tensor((2, tb_sz, QSA_COMPRESS, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_kv_{tag}")
    kv_plane_own = core // 2
    blk_sl_own = slice((core % 2) * tb_half, (core % 2 + 1) * tb_half)
    kv_plane_off_i = ax.dsl.full((1,), ax.int32, kv_plane_own * QSA_BLOCKS_PER_PAGE)

    def _online_merge_1row(q_4, kt, vt, mask_1d, m_cur, l_cur, o_cur):
        """q_4: [4, 256] BF16, kt/vt: [K, 256] BF16, mask_1d: [1, K] FP32."""
        sc = ax.dsl.add(
            ax.dsl.mul(ax.dsl.matmul(q_4, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32),
            mask_1d,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        pv = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
        return m_new, l_new, o_new

    attn_init = ax.dsl.zeros((rows, QSA_HQ_PER_CORE * QSA_D), ax.bf16)

    def _qsa_slot_body(b_idx, attn_acc):
        q_b = ax.dsl.index_select(q_rot, b_idx, dim=0).reshape(QSA_HQ_PER_CORE, QSA_D)  # [4, 256] BF16
        iq_b = ax.dsl.index_select(iq_loc, b_idx, dim=0).reshape(QSA_IDX_H, QSA_IDX_D) # [4, 128] BF16
        k_b = ax.dsl.index_select(k_cur, b_idx, dim=0).reshape(1, QSA_D)
        v_b = ax.dsl.index_select(v_cur, b_idx, dim=0).reshape(1, QSA_D)
        pages_b = ax.dsl.index_select(pages_ocm, b_idx, dim=0).reshape(pages_ocm.shape[1])
        layer_pages_b = ax.dsl.add(ax.dsl.mul(pages_b, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)

        c0_b = ax.dsl.index_select(positions, b_idx, dim=0)     # [1]
        kvl_b = ax.dsl.index_select(kv_lengths, b_idx, dim=0)   # [1]
        hist_pages_b = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(c0_b, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
        )
        sparse_sel_b = ax.dsl.clip(ax.dsl.sub(kvl_b, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
        dense_sel_b = ax.dsl.sub(one_i, sparse_sel_b, output_dtype=ax.int32)
        dense_trips_b = ax.dsl.mul(dense_sel_b, hist_pages_b, output_dtype=ax.int32)

        m_init = ax.dsl.full((QSA_HQ_PER_CORE, 1), ax.fp32, MASK_NEG_INF)
        l_init = ax.dsl.zeros((QSA_HQ_PER_CORE, 1), ax.fp32)
        o_init = ax.dsl.zeros((QSA_HQ_PER_CORE, QSA_D), ax.fp32)

        # --- Dense branch (kvl_b <= 2048) ---
        def _dense_body(p_idx, m_c, l_c, o_c):
            phys_slot = ax.dsl.index_select(layer_pages_b, p_idx, dim=0)
            k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            kt = ax.dsl.index_select(cache_planes, k_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
            vt = ax.dsl.index_select(cache_planes, v_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
            pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
            valid_1d = ax.dsl.clip(ax.dsl.sub(c0_b, pos_k, output_dtype=ax.int32), min=0, max=1)
            mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
            return _online_merge_1row(q_b, kt, vt, mask_1d, m_c, l_c, o_c)

        m_acc, l_acc, o_acc = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips_b, one_i,
            _dense_body, m_init, l_init, o_init, unroll_factor=1,
        )

        # --- Exact 1-row Sparse branch (kvl_b > 2048; ZERO dedup/nonzero needed!) ---
        hist_blocks_b = ax.dsl.floor(ax.dsl.mul(c0_b, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
        n_wins_b = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(hist_pages_b, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32)
        )
        core_wins_b = ax.dsl.mul(
            sparse_sel_b,
            ax.dsl.maximum(
                ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_wins_b, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32),
                                        ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)),
                zero_i,
            ),
            output_dtype=ax.int32,
        )
        max_p_b = ax.dsl.maximum(ax.dsl.sub(hist_pages_b, one_i, output_dtype=ax.int32), zero_i)
        run_sc = ax.dsl.full((1, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
        run_id = ax.dsl.zeros((1, QSA_TOPK_BLOCKS), ax.int32)

        def _win_body_1row(k_idx, r_sc, r_id):
            w_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
            p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p_b)
            phys_slots = ax.dsl.index_select(layer_pages_b, p_ids, dim=0)
            k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
            raw_s = ax.dsl.mul(ax.dsl.matmul(iq_b, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
            rect_s = ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32)  # [4, 2048]
            w_sc = ax.dsl.sum(rect_s, dim=0, keepdim=True, output_dtype=ax.fp32)               # [1, 2048]

            b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
            b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
            b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks_b, b_gids, output_dtype=ax.int32), min=0, max=1)
            b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
            w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)

            cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)  # [1, 2560]
            new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
            old_idx = ax.dsl.clip(pick, min=0, max=QSA_TOPK_BLOCKS - 1)
            old_gid = ax.dsl.gather(r_id, old_idx, dim=-1)
            new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), b_base, output_dtype=ax.int32)
            is_new = ax.dsl.clip(ax.dsl.sub(pick, topkm1_i, output_dtype=ax.int32), min=0, max=1)
            is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
            new_id = ax.dsl.add(ax.dsl.mul(old_gid, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
            return new_sc, new_id

        loc_sc, loc_id = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, core_wins_b, one_i,
            _win_body_1row, run_sc, run_id, unroll_factor=1,
        )

        ax.dsl.move(loc_sc, r=sc_sh[core : core + 1, :])
        ax.dsl.move(loc_id, r=id_sh[core : core + 1, :])
        sc_synced = pub_sub(sc_sh)
        id_synced = pub_sub(id_sh)
        all_sc = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.fp32)
        all_id = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.int32)
        ax.dsl.move(sc_synced, r=all_sc)
        ax.dsl.move(id_synced, r=all_id)

        best_sc_init = ax.dsl.full((QSA_TOPK_BLOCKS,), ax.fp32, MASK_NEG_INF)
        best_id_init = ax.dsl.zeros((QSA_TOPK_BLOCKS,), ax.int32)

        def _merge_1row(_i, _sc_in, _id_in):
            bsc, bpk = ax.dsl.topk(all_sc.reshape(1, CORES * QSA_TOPK_BLOCKS), k=QSA_TOPK_BLOCKS, dim=-1)
            bid = ax.dsl.gather(all_id.reshape(1, CORES * QSA_TOPK_BLOCKS), bpk, dim=-1)
            return bsc.reshape(QSA_TOPK_BLOCKS), bid.reshape(QSA_TOPK_BLOCKS)

        best_sc_b, best_id_b = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel_b, one_i,
            _merge_1row, best_sc_init, best_id_init, unroll_factor=1,
        )

        # 8 tiles of 64 blocks (= 512 blocks = 2048 tokens) when sparse_sel_b == 1!
        n_btiles_b = ax.dsl.mul(sparse_sel_b, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS // tb_sz), output_dtype=ax.int32)

        def _btile_1row(bt_idx, m_c, l_c, o_c):
            u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
            sc_64 = ax.dsl.index_select(best_sc_b, u_offs, dim=0)
            id_64 = ax.dsl.index_select(best_id_b, u_offs, dim=0)
            v_64 = ax.dsl.clip(ax.dsl.add(sc_64, thresh_f, output_dtype=ax.fp32), min=0.0, max=1.0)
            v_256 = ax.dsl.expand(v_64.reshape(tb_sz, 1), shape=(tb_sz, QSA_COMPRESS)).reshape(1, tb_tok)
            mask_1d = ax.dsl.mul(ax.dsl.sub(one_f, v_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

            # Clamp invalid block ids to 0 before indexing layer_pages_b
            v_i = ax.dsl.cast(v_64, dtype=ax.int32)
            safe_ids = ax.dsl.mul(id_64, v_i, output_dtype=ax.int32)
            b_own = safe_ids[blk_sl_own]
            l_pg = ax.dsl.floor(ax.dsl.mul(b_own, inv_bpg_f, output_dtype=ax.fp32))
            in_pg_b = ax.dsl.sub(b_own, ax.dsl.mul(l_pg, bpg_i, output_dtype=ax.int32), output_dtype=ax.int32)
            p_slot = ax.dsl.index_select(layer_pages_b, l_pg, dim=0)
            blk_idx = ax.dsl.add(
                ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), kv_plane_off_i, output_dtype=ax.int32),
                in_pg_b,
                output_dtype=ax.int32,
            )
            blk_data = ax.dsl.index_select(block_cache, blk_idx, dim=0)  # [32, 4, 2, 256]
            ax.dsl.move(blk_data.reshape(1, tb_half, QSA_COMPRESS, QSA_HKV, QSA_D),
                        r=kv_sh[kv_plane_own : kv_plane_own + 1, blk_sl_own, :, :, :])
            kv_synced = pub_sub(kv_sh)
            kt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
            vt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
            ax.dsl.move(kv_synced[0:1, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=kt_loc)
            ax.dsl.move(kv_synced[1:2, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=vt_loc)
            return _online_merge_1row(q_b, kt_loc.reshape(tb_tok, QSA_D), vt_loc.reshape(tb_tok, QSA_D), mask_1d, m_c, l_c, o_c)

        m_acc, l_acc, o_acc = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles_b, one_i,
            _btile_1row, m_acc, l_acc, o_acc, unroll_factor=1,
        )

        # Incomplete historical tail tokens [hist_blocks_b*4 .. c0_b-1] (runs ONLY when sparse_sel_b == 1!)
        def _sparse_tail_1row(_i, m_c, l_c, o_c):
            tail_start = ax.dsl.mul(hist_blocks_b, four_i, output_dtype=ax.int32)
            t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
            t_valid = ax.dsl.clip(ax.dsl.sub(c0_b, t_ids, output_dtype=ax.int32), min=0, max=1)
            safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_b, one_i, output_dtype=ax.int32), zero_i))
            tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tp_slot = ax.dsl.index_select(layer_pages_b, tl_pg, dim=0)
            tk_rows = ax.dsl.add(
                ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32),
                kh_i,
                output_dtype=ax.int32,
            )
            tkt = ax.dsl.index_select(flat_cache, tk_rows, dim=0)
            tvt = ax.dsl.index_select(flat_cache, ax.dsl.add(tk_rows, val_off_i, output_dtype=ax.int32), dim=0)
            t_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4)
            return _online_merge_1row(q_b, tkt, tvt, t_mask, m_c, l_c, o_c)

        m_acc, l_acc, o_acc = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel_b, one_i,
            _sparse_tail_1row, m_acc, l_acc, o_acc, unroll_factor=1,
        )

        # Merge current token (k_b [1, 256], v_b [1, 256]) in pure FP32 (avoids K=1 matmul!)
        sc_cur = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(ax.dsl.cast(q_b, dtype=ax.fp32), ax.dsl.cast(k_b, dtype=ax.fp32), output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
            scale_f,
            output_dtype=ax.fp32,
        )  # [4, 1] FP32
        m_new = ax.dsl.maximum(m_acc, sc_cur)
        alpha = ax.dsl.exp(ax.dsl.sub(m_acc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p_cur = ax.dsl.exp(ax.dsl.sub(sc_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_acc = ax.dsl.add(ax.dsl.mul(l_acc, alpha, output_dtype=ax.fp32), p_cur, output_dtype=ax.fp32)
        o_acc = ax.dsl.add(
            ax.dsl.mul(o_acc, alpha, output_dtype=ax.fp32),
            ax.dsl.mul(p_cur, ax.dsl.cast(v_b, dtype=ax.fp32), output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        safe_l = ax.dsl.maximum(l_acc, ax.dsl.full((1,), ax.fp32, 1e-20))
        out_b = ax.dsl.div(o_acc, safe_l, output_dtype=ax.bf16).reshape(1, QSA_HQ_PER_CORE * QSA_D)
        # Non-DCE cross-core barrier: guarantees all 4 cores finished reading sc_sh/id_sh/kv_sh before next slot!
        ax.dsl.move(ax.dsl.mul(ax.dsl.cast(o_acc[0:1, 0:1], dtype=ax.int32), zero_i, output_dtype=ax.int32), r=sync_sh[core : core + 1, :])
        sy_done = pub_sub(sync_sh)
        sy_loc = ax.dsl.create_tensor((CORES, 1), ax.int32)
        ax.dsl.move(sy_done, r=sy_loc)
        sy_zero = ax.dsl.cast(ax.dsl.mul(ax.dsl.sum(sy_loc, dim=0, output_dtype=ax.int32), zero_i, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
        out_b = ax.dsl.add(out_b, sy_zero, output_dtype=ax.bf16)
        ax.dsl.select_scatter(out_b, b_idx, dim=0, r=attn_acc)
        return (attn_acc,)

    (attn_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots_s, one_i,
        _qsa_slot_body, attn_init, unroll_factor=1,
    )

    # 5) Shared Gate + Row-parallel MXFP8 W_o across all 8 users ONCE!
    attn_loc = attn_flat.reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gated = ax.dsl.mul(attn_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1024)

    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 32, (core + 1) * 32)
    wo_tiles = []
    for t_oc in range(2):
        oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
        wo_tiles.append(_mm_mxfp8(gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx), out_dtype=ax.fp32))
    wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)  # [8, 2048] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    qsa_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    # 6) Deferred post-barrier scatter of current K/V into qsa_cache (Core 0 -> kv0, Core 2 -> kv1)
    # Static unrolled loop (ZERO ax.dsl.range inside `if core == 0 or core == 2:`!)
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
        max_b = ax.dsl.maximum(ax.dsl.sub(active_slots_s, one_i, output_dtype=ax.int32), zero_i)
        ks_all = ax.dsl.add(k_cur, zero_gate, output_dtype=ax.bf16)
        vs_all = ax.dsl.add(v_cur, zero_gate, output_dtype=ax.bf16)

        for b in range(B_MAX):
            cb = ax.dsl.minimum(ax.dsl.full((1,), ax.int32, b), max_b)
            pages_b = ax.dsl.index_select(pages_ocm, cb, dim=0).reshape(pages_ocm.shape[1])
            layer_pages_b = ax.dsl.add(ax.dsl.mul(pages_b, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
            cloc_b = ax.dsl.index_select(cache_locations, cb, dim=0).reshape(2)
            p0 = ax.dsl.minimum(cloc_b[0:1], max_lp)
            off0 = cloc_b[1:2]
            phys_r = ax.dsl.index_select(layer_pages_b, p0, dim=0)
            k_idx = ax.dsl.add(
                ax.dsl.add(ax.dsl.mul(phys_r, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(off0, two_i, output_dtype=ax.int32), output_dtype=ax.int32),
                kh_i,
                output_dtype=ax.int32,
            )
            v_idx = ax.dsl.add(k_idx, val_off_i, output_dtype=ax.int32)
            ax.dsl.select_scatter(ax.dsl.index_select(ks_all, cb, dim=0), k_idx, dim=0, r=flat_cache)
            ax.dsl.select_scatter(ax.dsl.index_select(vs_all, cb, dim=0), v_idx, dim=0, r=flat_cache)

    return qsa_out


def _qsa_batch8_layer_slotpar(
    x_mixed,          # [8, 2048] BF16 OCM
    qsa_idx,          # [1] INT32 OCM (0..9)
    active_slots,     # [1] INT32 OCM (1..8)
    positions,        # [8] INT32 OCM
    kv_lengths,       # [8] INT32 OCM (positions[b] + 1)
    cache_locations,  # [8, 2] INT32 OCM ([p0_b, off0_b])
    pages_ocm,        # [8, 1024] INT32 OCM
    q_cos, q_sin,     # [8, 32] BF16 OCM
    index_cos, index_sin,  # [8, 32] BF16 OCM
    qsa_cache,        # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,  # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,     # [P_max, 4, 128] BF16 DDR (MUTATED IN-PLACE!)
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
    prefetched=None,
):
    """Slot-Parallel QSA for B=1..8: Core c owns slots {c, c+4} across ALL 16 Q heads!

    Benefits vs sequential-slot baseline:
      - Eliminates ALL cross-core barriers inside slot & sparse loops (260..880 -> 30 total!).
      - 2x less QSA KV cache DDR traffic (each physical page loaded ONCE for both kv_head 0 & 1).
      - 2x larger Q matmul tile (M=8 vs M=4).
      - 4x parallel post-barrier KV scatter + indexer tail/cache update with ZERO extra barriers.
      - All 3 QSA pools remain 100% READ-ONLY during attention across all 4 cores!
    """
    rows = B_MAX
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    qh_sl = slice(core * QSA_HQ_PER_CORE, (core + 1) * QSA_HQ_PER_CORE)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    ten_i = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    bpp_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    quarter_f = ax.dsl.full((1,), ax.fp32, 0.25)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)

    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    # 1) Shared Q + Gate projection across all 8 users ONCE (4 Q heads/core; consume prefetched tile 0!)
    sl0 = slice(core * 2048, core * 2048 + 1024)
    sl1 = slice(core * 2048 + 1024, (core + 1) * 2048)
    if prefetched is not None:
        wq0, wqs0 = prefetched
    else:
        wq0 = ld_dyn0(w_q[:, sl0, :], qsa_idx)
        wqs0 = ld_dyn0(w_q_s[:, sl0, :], qsa_idx)
    qg0 = _mm_mxfp8(x_mixed, wq0, wqs0, out_dtype=ax.bf16)
    qg1 = _mm_mxfp8(x_mixed, ld_dyn0(w_q[:, sl1, :], qsa_idx), ld_dyn0(w_q_s[:, sl1, :], qsa_idx), out_dtype=ax.bf16)
    qg_loc = ax.dsl.concat(qg0, qg1, dim=-1).reshape(rows, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)  # [8, 4, 256]

    # 2) Shared K & V projections across all 8 users ONCE
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_mxfp8(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(rows, QSA_D)
    v_cur = _mm_mxfp8(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_D)

    # 3) Parallel Indexer Q (Core 0) & K (Core 1) projections + 90 KB SHARED_OCM exchange
    q_sh = ax.dsl.create_tensor((rows, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_q_{tag}")
    kv_cur_sh = ax.dsl.create_tensor((2, rows, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_kv_{tag}")
    iq_sh = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_iq_{tag}")
    ik_sh = ax.dsl.create_tensor((rows, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_ik_{tag}")

    ax.dsl.move(q_rot, r=q_sh[:, qh_sl, :])
    if core == 0:
        ax.dsl.move(k_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[0:1, :, 0:1, :])
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        iq_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 0:512, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
        ax.dsl.move(iq_rot, r=iq_sh)
    elif core == 1:
        ax.dsl.move(v_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[1:2, :, 0:1, :])
        ik_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_IDX_D)
        ax.dsl.move(ik_raw, r=ik_sh)
    elif core == 2:
        ax.dsl.move(k_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[0:1, :, 1:2, :])
    else:
        ax.dsl.move(v_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[1:2, :, 1:2, :])

    # Single batched 4-tensor pub/sub instead of 4 sequential barriers (-30 barriers/step)!
    axd.pub(q_sh)
    axd.pub(kv_cur_sh)
    axd.pub(iq_sh)
    axd.pub(ik_sh)
    q_sy = axd.sub(q_sh)
    kv_sy = axd.sub(kv_cur_sh)
    iq_sy = axd.sub(iq_sh)
    ik_sy = axd.sub(ik_sh)

    # Copy ONLY this core's 2 owned slots (b = core, core+4) into private OCM before entering any range!
    q_my, k_my, v_my, iq_my, ik_my = [], [], [], [], []
    for pass_i in range(2):
        b = core + pass_i * CORES
        qb = ax.dsl.create_tensor((QSA_HQ, QSA_D), ax.bf16)
        kb = ax.dsl.create_tensor((QSA_HKV, QSA_D), ax.bf16)
        vb = ax.dsl.create_tensor((QSA_HKV, QSA_D), ax.bf16)
        iqb = ax.dsl.create_tensor((QSA_IDX_H, QSA_IDX_D), ax.bf16)
        ikb = ax.dsl.create_tensor((1, QSA_IDX_D), ax.bf16)
        ax.dsl.move(q_sy[b : b + 1, :, :].reshape(QSA_HQ, QSA_D), r=qb)
        ax.dsl.move(kv_sy[0:1, b : b + 1, :, :].reshape(QSA_HKV, QSA_D), r=kb)
        ax.dsl.move(kv_sy[1:2, b : b + 1, :, :].reshape(QSA_HKV, QSA_D), r=vb)
        ax.dsl.move(iq_sy[b : b + 1, :, :].reshape(QSA_IDX_H, QSA_IDX_D), r=iqb)
        ax.dsl.move(ik_sy[b : b + 1, :], r=ikb)
        q_my.append(qb)
        k_my.append(kb)
        v_my.append(vb)
        iq_my.append(iqb)
        ik_my.append(ikb)

    # 4) Slot-Parallel Attention (ZERO cross-core barriers inside! All 3 QSA pools 100% READ-ONLY!)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)
    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_raw_tail = qsa_raw_tail.reshape(-1, QSA_IDX_D)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    tb_sz = QSA_B8_TILE_BLOCKS     # 64 blocks = 256 tokens
    tb_tok = tb_sz * QSA_COMPRESS  # 256
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)

    hq_per_kv = QSA_HQ // QSA_HKV  # 8

    def _online_merge_8h(q_8, kt, vt, mask_1d, m_cur, l_cur, o_cur):
        sc = ax.dsl.add(
            ax.dsl.mul(ax.dsl.matmul(q_8, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32),
            mask_1d,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    def _merge_cur_8h(q_8, k_1, v_1, m_c, l_c, o_c):
        sc_cur = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(ax.dsl.cast(q_8, dtype=ax.fp32), ax.dsl.cast(k_1, dtype=ax.fp32), output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
            scale_f,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_c, sc_cur)
        alpha = ax.dsl.exp(ax.dsl.sub(m_c, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p_cur = ax.dsl.exp(ax.dsl.sub(sc_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_c, alpha, output_dtype=ax.fp32), p_cur, output_dtype=ax.fp32)
        o_new = ax.dsl.add(
            ax.dsl.mul(o_c, alpha, output_dtype=ax.fp32),
            ax.dsl.mul(p_cur, ax.dsl.cast(v_1, dtype=ax.fp32), output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        safe_l = ax.dsl.maximum(l_new, ax.dsl.full((1,), ax.fp32, 1e-20))
        return ax.dsl.div(o_new, safe_l, output_dtype=ax.bf16)

    att_my = []

    for pass_i in range(2):
        b = core + pass_i * CORES
        b_i = ax.dsl.full((1,), ax.int32, b)
        b_act = ax.dsl.clip(ax.dsl.sub(active_slots, b_i, output_dtype=ax.int32), min=0, max=1)
        pages_b = pages_ocm[b : b + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_b = ax.dsl.add(ax.dsl.mul(pages_b, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
        c0_b = positions[b : b + 1]
        kvl_b = kv_lengths[b : b + 1]
        hist_pages_b = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(c0_b, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
        )
        sparse_sel_b = ax.dsl.clip(ax.dsl.sub(kvl_b, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
        dense_trips_b = ax.dsl.mul(b_act, ax.dsl.mul(ax.dsl.sub(one_i, sparse_sel_b, output_dtype=ax.int32), hist_pages_b, output_dtype=ax.int32), output_dtype=ax.int32)
        sparse_act_b = ax.dsl.mul(b_act, sparse_sel_b, output_dtype=ax.int32)

        q_h0 = q_my[pass_i][0:hq_per_kv, :]
        q_h1 = q_my[pass_i][hq_per_kv:QSA_HQ, :]
        iq_b = iq_my[pass_i]

        m0_i = ax.dsl.full((hq_per_kv, 1), ax.fp32, MASK_NEG_INF)
        l0_i = ax.dsl.zeros((hq_per_kv, 1), ax.fp32)
        o0_i = ax.dsl.zeros((hq_per_kv, QSA_D), ax.fp32)
        m1_i = ax.dsl.full((hq_per_kv, 1), ax.fp32, MASK_NEG_INF)
        l1_i = ax.dsl.zeros((hq_per_kv, 1), ax.fp32)
        o1_i = ax.dsl.zeros((hq_per_kv, QSA_D), ax.fp32)

        # --- Dense branch (loads each 256-slot page ONCE for BOTH kv_head 0 & 1!) ---
        def _dense_sp(p_idx, m0, l0, o0, m1, l1, o1):
            phys_slot = ax.dsl.index_select(layer_pages_b, p_idx, dim=0)
            k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            k_pg = ax.dsl.index_select(cache_planes, k_plane, dim=0)  # [1, 256, 2, 256]
            v_pg = ax.dsl.index_select(cache_planes, v_plane, dim=0)
            pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
            valid_1d = ax.dsl.clip(ax.dsl.sub(c0_b, pos_k, output_dtype=ax.int32), min=0, max=1)
            mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
            m0, l0, o0 = _online_merge_8h(q_h0, k_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), mask_1d, m0, l0, o0)
            m1, l1, o1 = _online_merge_8h(q_h1, k_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), mask_1d, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips_b, one_i,
            _dense_sp, m0_i, l0_i, o0_i, m1_i, l1_i, o1_i,
            unroll_factor=int(os.environ.get("AXDSL_B8_QSA_UNROLL", "2")),
        )

        # --- Exact 1-row Single-Core Sparse Indexer (ZERO barriers, ZERO merge!) ---
        hist_blocks_b = ax.dsl.floor(ax.dsl.mul(c0_b, quarter_f, output_dtype=ax.fp32))
        n_wins_b = ax.dsl.mul(
            sparse_act_b,
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_pages_b, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
                                    ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32)),
            output_dtype=ax.int32,
        )
        max_p_b = ax.dsl.maximum(ax.dsl.sub(hist_pages_b, one_i, output_dtype=ax.int32), zero_i)
        run_sc = ax.dsl.full((1, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
        run_id = ax.dsl.zeros((1, QSA_TOPK_BLOCKS), ax.int32)

        def _win_sp(w_idx, r_sc, r_id):
            p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
            p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p_b)
            phys_slots = ax.dsl.index_select(layer_pages_b, p_ids, dim=0)
            k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
            raw_s = ax.dsl.mul(ax.dsl.matmul(iq_b, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
            w_sc = ax.dsl.sum(ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32)

            b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
            b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
            b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks_b, b_gids, output_dtype=ax.int32), min=0, max=1)
            b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
            w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)

            cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)
            new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
            old_gid = ax.dsl.gather(r_id, ax.dsl.clip(pick, min=0, max=QSA_TOPK_BLOCKS - 1), dim=-1)
            new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), b_base, output_dtype=ax.int32)
            is_new = ax.dsl.clip(ax.dsl.sub(pick, topkm1_i, output_dtype=ax.int32), min=0, max=1)
            new_id = ax.dsl.add(
                ax.dsl.mul(old_gid, ax.dsl.sub(one_i, is_new, output_dtype=ax.int32), output_dtype=ax.int32),
                ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            return new_sc, new_id

        best_sc_2d, best_id_2d = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_wins_b, one_i,
            _win_sp, run_sc, run_id, unroll_factor=1,
        )
        best_sc_b = best_sc_2d.reshape(QSA_TOPK_BLOCKS)
        best_id_b = best_id_2d.reshape(QSA_TOPK_BLOCKS)

        # --- Exact 1-row Single-Core Sparse KV Tiles (loads each block ONCE for both kv_head 0 & 1!) ---
        n_btiles_b = ax.dsl.mul(sparse_act_b, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS // tb_sz), output_dtype=ax.int32)

        def _btile_sp(bt_idx, m0, l0, o0, m1, l1, o1):
            u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
            sc_64 = ax.dsl.index_select(best_sc_b, u_offs, dim=0)
            id_64 = ax.dsl.index_select(best_id_b, u_offs, dim=0)
            v_64 = ax.dsl.clip(ax.dsl.add(sc_64, thresh_f, output_dtype=ax.fp32), min=0.0, max=1.0)
            v_256 = ax.dsl.expand(v_64.reshape(tb_sz, 1), shape=(tb_sz, QSA_COMPRESS)).reshape(1, tb_tok)
            mask_1d = ax.dsl.mul(ax.dsl.sub(one_f, v_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

            safe_ids = ax.dsl.mul(id_64, ax.dsl.cast(v_64, dtype=ax.int32), output_dtype=ax.int32)
            l_pg = ax.dsl.floor(ax.dsl.mul(safe_ids, inv_bpg_f, output_dtype=ax.fp32))
            in_pg_b = ax.dsl.sub(safe_ids, ax.dsl.mul(l_pg, bpp_i, output_dtype=ax.int32), output_dtype=ax.int32)
            p_slot = ax.dsl.index_select(layer_pages_b, l_pg, dim=0)
            blk_k = ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), in_pg_b, output_dtype=ax.int32)
            blk_v = ax.dsl.add(blk_k, bpp_i, output_dtype=ax.int32)
            k_blk = ax.dsl.index_select(block_cache, blk_k, dim=0)  # [64, 4, 2, 256]
            v_blk = ax.dsl.index_select(block_cache, blk_v, dim=0)
            m0, l0, o0 = _online_merge_8h(q_h0, k_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), v_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), mask_1d, m0, l0, o0)
            m1, l1, o1 = _online_merge_8h(q_h1, k_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), v_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), mask_1d, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles_b, one_i,
            _btile_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a,
            unroll_factor=int(os.environ.get("AXDSL_B8_QSA_UNROLL", "2")),
        )

        # --- Incomplete historical tail tokens [hist_blocks_b*4 .. c0_b-1] ---
        def _tail_sp(_i, m0, l0, o0, m1, l1, o1):
            tail_start = ax.dsl.mul(hist_blocks_b, four_i, output_dtype=ax.int32)
            t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
            t_valid = ax.dsl.clip(ax.dsl.sub(c0_b, t_ids, output_dtype=ax.int32), min=0, max=1)
            safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_b, one_i, output_dtype=ax.int32), zero_i))
            tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tp_slot = ax.dsl.index_select(layer_pages_b, tl_pg, dim=0)
            tk_r0 = ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tk_r1 = ax.dsl.add(tk_r0, one_i, output_dtype=ax.int32)
            tv_r0 = ax.dsl.add(tk_r0, val_off_i, output_dtype=ax.int32)
            tv_r1 = ax.dsl.add(tk_r1, val_off_i, output_dtype=ax.int32)
            t_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4)
            m0, l0, o0 = _online_merge_8h(q_h0, ax.dsl.index_select(flat_cache, tk_r0, dim=0), ax.dsl.index_select(flat_cache, tv_r0, dim=0), t_mask, m0, l0, o0)
            m1, l1, o1 = _online_merge_8h(q_h1, ax.dsl.index_select(flat_cache, tk_r1, dim=0), ax.dsl.index_select(flat_cache, tv_r1, dim=0), t_mask, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_act_b, one_i,
            _tail_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

        # Merge current token (both kv heads) and keep in private OCM until same-block pub_sub!
        out0 = _merge_cur_8h(q_h0, k_my[pass_i][0:1, :], v_my[pass_i][0:1, :], m0_a, l0_a, o0_a)
        out1 = _merge_cur_8h(q_h1, k_my[pass_i][1:2, :], v_my[pass_i][1:2, :], m1_a, l1_a, o1_a)
        att_my.append(ax.dsl.concat(out0, out1, dim=0).reshape(1, QSA_HQ, QSA_D))

    # 5) Single 4-core exchange of att_sh (both passes written in SAME block before pub_sub!)
    att_sh = ax.dsl.create_tensor((rows, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_att_{tag}")
    ax.dsl.move(att_my[0], r=att_sh[core : core + 1, :, :])
    ax.dsl.move(att_my[1], r=att_sh[core + CORES : core + CORES + 1, :, :])
    att_sy = pub_sub(att_sh)
    att_loc = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(att_sy[:, qh_sl, :], r=att_loc)

    gated = ax.dsl.mul(att_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1024)
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 32, (core + 1) * 32)
    wo_tiles = []
    for t_oc in range(2):
        oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
        wo_tiles.append(_mm_mxfp8(gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx), out_dtype=ax.fp32))
    wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    qsa_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    # 6) 4-Core Parallel Post-Barrier KV Scatter + Indexer Update (Core c updates ONLY its own active slots!)
    zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
    dep_acc = zero_i

    for pass_i in range(2):
        b = core + pass_i * CORES
        b_i = ax.dsl.full((1,), ax.int32, b)
        b_act = ax.dsl.clip(ax.dsl.sub(active_slots, b_i, output_dtype=ax.int32), min=0, max=1)
        pages_b = pages_ocm[b : b + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_b = ax.dsl.add(ax.dsl.mul(pages_b, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
        cloc_b = cache_locations[b : b + 1, :].reshape(2)
        kb_w = ax.dsl.add(k_my[pass_i], zero_gate, output_dtype=ax.bf16)
        vb_w = ax.dsl.add(v_my[pass_i], zero_gate, output_dtype=ax.bf16)
        ikb_w = ax.dsl.add(ik_my[pass_i], zero_gate, output_dtype=ax.bf16)
        c_row = index_cos[b : b + 1, :].reshape(1, 1, QSA_ROTARY // 2)
        s_row = index_sin[b : b + 1, :].reshape(1, 1, QSA_ROTARY // 2)

        def _post_update_b(_i, dep):
            p0 = ax.dsl.minimum(cloc_b[0:1], max_lp)
            off0 = cloc_b[1:2]
            phys_p = ax.dsl.index_select(layer_pages_b, p0, dim=0)

            # Scatter both kv_head 0 & 1 of K and V into qsa_cache
            k_r0 = ax.dsl.add(ax.dsl.mul(phys_p, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(off0, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            k_r1 = ax.dsl.add(k_r0, one_i, output_dtype=ax.int32)
            v_r0 = ax.dsl.add(k_r0, val_off_i, output_dtype=ax.int32)
            v_r1 = ax.dsl.add(k_r1, val_off_i, output_dtype=ax.int32)
            ax.dsl.select_scatter(kb_w, ax.dsl.concat(k_r0, k_r1, dim=0), dim=0, r=flat_cache)
            ax.dsl.select_scatter(vb_w, ax.dsl.concat(v_r0, v_r1, dim=0), dim=0, r=flat_cache)

            # Update qsa_raw_tail & (when slot_in_blk == 3) pool into qsa_index_cache
            blk_in_page = ax.dsl.floor(ax.dsl.mul(off0, quarter_f, output_dtype=ax.fp32))
            slot_in_blk = ax.dsl.sub(off0, ax.dsl.mul(blk_in_page, four_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tail_rows = ax.dsl.add(ax.dsl.mul(phys_p, four_i, output_dtype=ax.int32), lanes4, output_dtype=ax.int32)
            old_tail = ax.dsl.index_select(flat_raw_tail, tail_rows, dim=0)
            diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
            is_hit = ax.dsl.sub(one_i, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
            hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
            keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
            new_tail = ax.dsl.add(ax.dsl.mul(old_tail, keep_f, output_dtype=ax.bf16), ax.dsl.mul(ikb_w, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
            ax.dsl.select_scatter(new_tail, tail_rows, dim=0, r=flat_raw_tail)

            is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, two_i, output_dtype=ax.int32), min=0, max=1)
            do_pool_f = ax.dsl.cast(is_last, dtype=ax.bf16).reshape(1, 1)
            keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)
            pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(new_tail, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter_f, output_dtype=ax.bf16)
            normed = rmsnorm_fp32(pooled, ikn_g, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
            rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)
            row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp_i, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
            old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
            blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
            ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)
            return (ax.dsl.add(dep, ax.dsl.mul(ax.dsl.cast(blended[0:1, 0:1].reshape(1), dtype=ax.int32), zero_i, output_dtype=ax.int32), output_dtype=ax.int32),)

        (dep_acc,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, b_act, one_i,
            _post_update_b, dep_acc, unroll_factor=1,
        )

    dep_zero_bf16 = ax.dsl.cast(ax.dsl.mul(dep_acc, zero_i, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
    return ax.dsl.add(qsa_out, dep_zero_bf16, output_dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 4. Zero-Barrier Shared Expert + Pipelined EP-4 MoE for Batch8 (B=1..8)
# ---------------------------------------------------------------------------

def moe_batch8_layer(
    x_mixed,          # [8, 2048] BF16 OCM
    layer_idx,        # [1] INT32 (0..39)
    active_slots,     # [1] INT32 (1..8)
    w_route, w_route_s, w_route_s2,
    w_sh_gate,
    w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core,
    tag,
    rows=B_MAX,
    prefetched=None,
):
    """Lossless EP-4 MoE for Batch8: combined Router+SharedGateUp barrier (-40 barriers) + Zero-Barrier Shared Expert + unroll=2."""
    if os.environ.get("AXDSL_B8_MOE_ZB", "1") == "0":
        return moe_verify8_layer(
            x_mixed, layer_idx, active_slots,
            w_route, w_route_s, w_route_s2,
            w_sh_gate,
            w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
            w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
            w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
            core, tag, rows=rows, prefetched=prefetched,
        )

    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))
    h_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    # 1) Compute BOTH Router [8, 64] AND Shared Gate/Up [8, 128] before ONE combined sync (-40 barriers)!
    if prefetched is not None:
        wr_c, sh_gp_w, sh_gp_s, sh_up_w, sh_up_s = prefetched
    else:
        wr_c = ld_dyn0(w_route[:, e_sl, :], layer_idx)
        sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], layer_idx)
        sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], layer_idx)
        sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], layer_idx)
        sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], layer_idx)

    r_sc = ax.dsl.mul(ld_dyn0(w_route_s[:, e_sl], layer_idx), ld_dyn0(w_route_s2, layer_idx), output_dtype=ax.fp32).reshape(1, e_per_core)
    r_loc = ax.dsl.mul(ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32), r_sc, output_dtype=ax.fp32)
    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_mxfp8(x_mixed, sh_gp_w, sh_gp_s, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_mxfp8(x_mixed, sh_up_w, sh_up_s, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    r_sh = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_b8_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_b8_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    # Overlap Shared Down weight load (256 KB) with combined sync!
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], layer_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], layer_idx)
    sh_g_w = ld_dyn0(w_sh_gate, layer_idx)
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    # 2) Zero-Barrier Shared Expert Down (atomic SSA concat) + Router Softmax/TopK/Nonzero
    sh_out_c = _mm_mxfp8(sh_act_full, sh_dn_w, sh_dn_s, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)
    z_slice = ax.dsl.zeros((rows, HIDDEN // CORES), ax.fp32)
    acc_init = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)

    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    row_active_i = ax.dsl.clip(ax.dsl.sub(active_slots, row_idx_v, output_dtype=ax.int32), min=0, max=1)
    row_active_f = ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1)
    top_w_m = ax.dsl.mul(top_w, row_active_f, output_dtype=ax.fp32)

    t_i = ax.dsl.full((1,), ax.int32, rows)
    lin_e = ax.dsl.add(ax.dsl.mul(top_id, t_i, output_dtype=ax.int32), row_idx_v.reshape(rows, 1), output_dtype=ax.int32).reshape(rows * MOE_TOPK)
    w_table = ax.dsl.zeros((MOE_EXPERTS, rows), ax.fp32)
    ax.dsl.scatter(top_w_m.reshape(rows * MOE_TOPK), lin_e, dim=0, r=w_table.reshape(MOE_EXPERTS * rows))
    pres_u8 = ax.dsl.zeros((MOE_EXPERTS, rows), ax.uint8)
    pres_vals = ax.dsl.cast(ax.dsl.expand(row_active_i.reshape(rows, 1), shape=(rows, MOE_TOPK)).reshape(rows * MOE_TOPK), dtype=ax.uint8)
    ax.dsl.scatter(pres_vals, lin_e, dim=0, r=pres_u8.reshape(MOE_EXPERTS * rows))
    e_counts = ax.dsl.sum(ax.dsl.cast(pres_u8, dtype=ax.int32), dim=1, keepdim=False, output_dtype=ax.int32)
    active_ids, active_cnt = ax.dsl.nonzero(e_counts)
    active_cnt_i = ax.dsl.cast(active_cnt, dtype=ax.int32)

    # 3) Lossless Pipelined EP-4 Expert Loop (unroll_factor=2 overlaps expert k+1 DMA with expert k MAC!)
    n_le = w_exp_gu.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_le, 2 * MOE_INTER, HIDDEN)
    gus_flat = w_exp_gu_s.reshape(n_le, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_le, 2)
    dn_flat = w_exp_dn.reshape(n_le, HIDDEN, MOE_INTER)
    dns_flat = w_exp_dn_s.reshape(n_le, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_le, 1)

    layer_base = ax.dsl.mul(layer_idx, ax.dsl.full((1,), ax.int32, MOE_EXPERTS), output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    four_i = ax.dsl.full((1,), ax.int32, CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    core_trips = ax.dsl.maximum(
        ax.dsl.floor(ax.dsl.mul(ax.dsl.add(active_cnt_i, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)),
        zero_i,
    )

    def _ep4_body(k_idx, acc_cur):
        u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
        e_id = ax.dsl.index_select(active_ids, u_idx, dim=0)
        le_id = ax.dsl.add(layer_base, e_id, output_dtype=ax.int32)

        w_gu = ax.dsl.index_select(gu_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
        gu_raw = _mm_nvfp4(x_mixed, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)

        w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

        g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
        u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
        act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
        dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
        rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)
        return (ax.dsl.add(acc_cur, ax.dsl.mul(dn_val, rw_e, output_dtype=ax.fp32), output_dtype=ax.fp32),)

    (acc_c,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, core_trips, one_i,
        _ep4_body, acc_init, unroll_factor=2,
    )

    out_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_b8_out_{tag}")
    ax.dsl.move(acc_c.reshape(1, rows, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)
