"""4-core AX-DSL multi-slot building blocks for Qwen3.8-Flash-Next (125B-A6B) Batched Decode (B=1..8) on AX8860P.

100% drop-in compatible with dense.bin, experts_seg0..2.bin, rope.bin (or direct 4-shard GGUF->CMM banks)
and contiguous multi-slot CMM state pools (ZERO extra target weight CMM!):
  - gdn_state_pool:  [8, 36, 48, 128, 128] FP32
  - gdn_q_conv_pool: [8, 36, 3, 2048] BF16
  - gdn_k_conv_pool: [8, 36, 3, 2048] BF16
  - gdn_v_conv_pool: [8, 36, 3, 6144] BF16
  - ple_state_pool:  [8, 9, 4, 2560] BF16
  - qsa_cache:       [12288, 2, 256, 2, 256] BF16 (layer-contiguous: qsa_idx * 1024 + page_id!)
  - qsa_index_cache: [12288, 64, 128] BF16
  - qsa_raw_tail:    [12288, 4, 128] BF16

Reuses hc_read_bp_nvfp4, hc_write_bp, zero-spill 2-expert pipelined moe_verify8_layer,
and 1-ahead streaming_lm_head_argmax verbatim from q38fn_verify8_ops!
"""
from __future__ import annotations

import os
import sys
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_DF2_KDIR = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "dflash2" / "kernels")
if _DF2_KDIR not in sys.path:
    sys.path.insert(0, _DF2_KDIR)

from q38fn_verify8_ops import (
    CORES,
    GDN_D,
    GDN_GQA,
    GDN_HK_PER_CORE,
    GDN_HV,
    GDN_HV_PER_CORE,
    GDN_LAYERS,
    GDN_Q_WIDTH,
    GDN_V_WIDTH,
    HC_BRANCHES,
    HIDDEN,
    HIDDEN_PER_CORE,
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
    QSA_PAGES_PER_LAYER,
    QSA_ROTARY,
    QSA_TOPK_BLOCKS,
    _mm_nvfp4,
    apply_partial_rope_neox,
    hc_read_bp_nvfp4,
    hc_write_bp,
    l2norm_lastdim,
    ld_dyn0,
    moe_verify8_layer,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
    streaming_lm_head_argmax,
)

B_MAX = 8
MAX_SLOTS = 8
QSA_B8_TILE_BLOCKS = 64  # 64 blocks = 256 tokens; 512 / 64 = 8 exact tiles


# ---------------------------------------------------------------------------
# 1. Batched-Projection + Multi-Slot In-Place BF16 PLE (Layer 1)
# ---------------------------------------------------------------------------

def ple_batch8_bp(
    x_branch,         # [8, 2560] FP32 core-private OCM (Core c owns branch c)
    ple_embd,         # [8, 2560] BF16 DDR
    active_slots,     # [1] INT32 OCM (1..8)
    slot_ids,         # [8] INT32 OCM (0..7; inactive lanes repeat slot_ids[0])
    state_active_f,   # [8] FP32 OCM (0.0 on c0==0 else 1.0)
    ple_key,          # [10240, 2560] BF16 DDR
    ple_value,        # [2560, 2560] BF16 DDR
    ple_norm_key,     # [4, 2560] FP32 DDR
    ple_norm_query,   # [4, 2560] FP32 DDR
    ple_norm_conv,    # [4, 2560] FP32 DDR
    ple_conv,         # [4, 2560, 4] BF16 DDR
    ple_state_pool,   # [8, 9, 4, 2560] BF16 DDR (MUTATED IN-PLACE for active slots!)
    core,
):
    """Branch-Parallel BF16 PLE for B=1..8 independent slots (1 token/slot)."""
    rows = B_MAX
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)

    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))  # [8, 2560] BF16

    # Value projection sharded across 4 cores in 2 tiles of 320 (1.6 MB each) -> SHARED_OCM [8, 2560]
    half_v = HIDDEN_PER_CORE // 2  # 320
    v_tiles = []
    for t in range(2):
        vsl = slice(core * HIDDEN_PER_CORE + t * half_v, core * HIDDEN_PER_CORE + (t + 1) * half_v)
        wv = ax.dsl.load(ple_value[vsl, :])
        v_tiles.append(ax.dsl.matmul(emb, wv, transposed=True, output_dtype=ax.bf16))
    val_c = ax.dsl.concat(v_tiles[0], v_tiles[1], dim=-1)
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_b8_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    # Key projection for branch c in 5 tiles of 512 (2.5 MB each -> zero spill!)
    k_tiles = []
    for t in range(5):
        ksl = slice(core * HIDDEN + t * 512, core * HIDDEN + (t + 1) * 512)
        wk = ax.dsl.load(ple_key[ksl, :])
        k_tiles.append(ax.dsl.matmul(emb, wk, transposed=True, output_dtype=ax.bf16))
    key_c = ax.dsl.concat(*k_tiles, dim=-1)  # [8, 2560] BF16

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[core : core + 1, :]), one_f, output_dtype=ax.fp32)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[core : core + 1, :]), one_f, output_dtype=ax.fp32)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[core : core + 1, :]), one_f, output_dtype=ax.fp32)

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

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)           # [8, 2560] BF16
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)   # [8, 2560] BF16

    # Vectorized 4-tap dilated conv (taps at t-9, t-6, t-3, t) across all 8 slots!
    ple_2d_c = ple_state_pool.reshape(MAX_SLOTS * PLE_HIST, HC_BRANCHES * HIDDEN)[:, col_sl]
    nine_i = ax.dsl.full((1,), ax.int32, PLE_HIST)
    three_i = ax.dsl.full((1,), ax.int32, PLE_DIL)
    six_i = ax.dsl.full((1,), ax.int32, 2 * PLE_DIL)
    base9 = ax.dsl.mul(slot_ids, nine_i, output_dtype=ax.int32)
    sa_col = ax.dsl.cast(state_active_f, dtype=ax.bf16).reshape(rows, 1)

    tap0 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, base9, dim=0), sa_col, output_dtype=ax.bf16)
    tap1 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, ax.dsl.add(base9, three_i, output_dtype=ax.int32), dim=0), sa_col, output_dtype=ax.bf16)
    tap2 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, ax.dsl.add(base9, six_i, output_dtype=ax.int32), dim=0), sa_col, output_dtype=ax.bf16)
    taps = (tap0, tap1, tap2, normed_c)

    wc = ax.dsl.load(ple_conv[core : core + 1, :, :]).reshape(HIDDEN, PLE_KERN)
    wc_t = ax.dsl.transpose(wc, perm=(1, 0))
    conv_acc = ax.dsl.zeros((rows, HIDDEN), ax.fp32)
    for k in range(PLE_KERN):
        conv_acc = ax.dsl.add(conv_acc, ax.dsl.mul(taps[k], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
    conv_out = ax.dsl.silu(ax.dsl.cast(conv_acc, dtype=ax.bf16), output_dtype=ax.bf16)

    # In-place shift & append normed_c[b] into ple_state_pool[slot_ids[b]] for b < active_slots
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    offs9 = ax.dsl.from_numpy(np.arange(PLE_HIST, dtype=np.int32))
    zero_gate = ax.dsl.clip(ax.dsl.sub(conv_out[0:1, 0:1], conv_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    normed_gated = ax.dsl.add(normed_c, zero_gate, output_dtype=ax.bf16)

    def _ple_shift_body(b_idx, dep):
        sid = ax.dsl.index_select(slot_ids, b_idx, dim=0)
        sa_b = ax.dsl.cast(ax.dsl.index_select(state_active_f, b_idx, dim=0), dtype=ax.bf16).reshape(1, 1)
        r_idx = ax.dsl.add(ax.dsl.mul(sid, nine_i, output_dtype=ax.int32), offs9, output_dtype=ax.int32)
        old_9 = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, r_idx, dim=0), sa_b, output_dtype=ax.bf16)
        row_b = ax.dsl.index_select(normed_gated, b_idx, dim=0)
        new_9 = ax.dsl.concat(old_9[1:PLE_HIST, :], row_b, dim=0)
        ax.dsl.select_scatter(new_9, r_idx, dim=0, r=ple_2d_c)
        return (ax.dsl.add(dep, ax.dsl.mul(ax.dsl.cast(new_9[0:1, 0:1].reshape(1), dtype=ax.int32), zero_i, output_dtype=ax.int32), output_dtype=ax.int32),)

    (ple_dep,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _ple_shift_body, zero_i, unroll_factor=1,
    )
    dep_zero = ax.dsl.cast(ax.dsl.mul(ple_dep, zero_i, output_dtype=ax.int32), dtype=ax.fp32).reshape(1, 1)
    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(ax.dsl.add(x_branch, delta, output_dtype=ax.fp32), dep_zero, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Batched-Projection + Multi-Slot Pure-FP32 1-Step GDN (36L, Hv=48, Hk=16)
# ---------------------------------------------------------------------------

def gdn_batch8_layer(
    x_mixed,          # [8, 2560] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..35)
    active_slots,     # [1] INT32 OCM (1..8)
    slot_ids,         # [8] INT32 OCM
    state_active_f,   # [8] FP32 OCM
    gdn_state_pool,   # [8, 36, 48, 128, 128] FP32 DDR (MUTATED IN-PLACE!)
    gdn_q_conv_pool,  # [8, 36, 3, 2048] BF16 DDR (MUTATED IN-PLACE!)
    gdn_k_conv_pool,  # [8, 36, 3, 2048] BF16 DDR (MUTATED IN-PLACE!)
    gdn_v_conv_pool,  # [8, 36, 3, 6144] BF16 DDR (MUTATED IN-PLACE!)
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_a_s, w_a_s2,
    w_b, w_b_s, w_b_s2,
    w_q_conv, w_k_conv, w_v_conv,
    a_log, dt_bias, o_norm,
    w_o, w_o_s, w_o_s2,
    core,
    tag,
):
    """Shared NVFP4 QKVZ/ab/W_o projections across 8 users + per-slot FP32 GDN state update."""
    rows = B_MAX
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1536, (core + 1) * 1536)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)

    # 1) Shared NVFP4 Projections across all 8 users ONCE with DMA prefetch overlap
    wv_c = ld_dyn0(w_v[:, v_sl, :], gdn_idx)
    wvs_c = ld_dyn0(w_v_s[:, v_sl, :], gdn_idx)
    wvs2 = ld_dyn0(w_v_s2, gdn_idx)
    wz_c = ld_dyn0(w_z[:, v_sl, :], gdn_idx)
    wzs_c = ld_dyn0(w_z_s[:, v_sl, :], gdn_idx)
    wzs2 = ld_dyn0(w_z_s2, gdn_idx)
    v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)  # [8, 1536]

    wq_c = ld_dyn0(w_q[:, q_sl, :], gdn_idx)
    wqs_c = ld_dyn0(w_q_s[:, q_sl, :], gdn_idx)
    wqs2 = ld_dyn0(w_q_s2, gdn_idx)
    wk_c = ld_dyn0(w_k[:, q_sl, :], gdn_idx)
    wks_c = ld_dyn0(w_k_s[:, q_sl, :], gdn_idx)
    wks2 = ld_dyn0(w_k_s2, gdn_idx)
    z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)  # [8, 1536]

    wa_c = ld_dyn0(w_a[:, vh_sl, :], gdn_idx)
    was_c = ld_dyn0(w_a_s[:, vh_sl, :], gdn_idx)
    was2 = ld_dyn0(w_a_s2, gdn_idx)
    wb_c = ld_dyn0(w_b[:, vh_sl, :], gdn_idx)
    wbs_c = ld_dyn0(w_b_s[:, vh_sl, :], gdn_idx)
    wbs2 = ld_dyn0(w_b_s2, gdn_idx)
    q_raw = _mm_nvfp4(x_mixed, wq_c, wqs_c, wqs2, out_dtype=ax.bf16)  # [8, 512]
    k_raw = _mm_nvfp4(x_mixed, wk_c, wks_c, wks2, out_dtype=ax.bf16)  # [8, 512]
    a_raw = _mm_nvfp4(x_mixed, wa_c, was_c, was2, out_dtype=ax.fp32)  # [8, 12]
    b_raw = _mm_nvfp4(x_mixed, wb_c, wbs_c, wbs2, out_dtype=ax.fp32)  # [8, 12]

    # 2) Vectorized 4-tap depthwise conv across 3 separate conv pools (GQ, GK, GV!)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    ngdn_i = ax.dsl.full((1,), ax.int32, GDN_LAYERS)
    sa_col = ax.dsl.cast(state_active_f, dtype=ax.bf16).reshape(rows, 1)

    conv_q = gdn_q_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_Q_WIDTH)[:, q_sl]
    conv_k = gdn_k_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_Q_WIDTH)[:, q_sl]
    conv_v = gdn_v_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_V_WIDTH)[:, v_sl]

    sg_id = ax.dsl.add(ax.dsl.mul(slot_ids, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
    c_base = ax.dsl.mul(sg_id, three_i, output_dtype=ax.int32)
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
    v_conv, v_h1, v_h2 = _conv4_vec(v_raw, conv_v, w_v_conv, v_sl, 1536)

    conv_zero_gate = ax.dsl.clip(
        ax.dsl.sub(
            ax.dsl.add(ax.dsl.add(q_conv[0:1, 0:1], k_conv[0:1, 0:1], output_dtype=ax.bf16), v_conv[0:1, 0:1], output_dtype=ax.bf16),
            ax.dsl.add(ax.dsl.add(q_conv[0:1, 0:1], k_conv[0:1, 0:1], output_dtype=ax.bf16), v_conv[0:1, 0:1], output_dtype=ax.bf16),
            output_dtype=ax.bf16,
        ),
        min=0.0, max=0.0,
    )
    q_raw_w = ax.dsl.add(q_raw, conv_zero_gate, output_dtype=ax.bf16)
    k_raw_w = ax.dsl.add(k_raw, conv_zero_gate, output_dtype=ax.bf16)
    v_raw_w = ax.dsl.add(v_raw, conv_zero_gate, output_dtype=ax.bf16)

    # 3) Hoist decay params above L2Norm + GQA repeat 4 -> 12 heads (GDN_GQA=3!)
    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(1, GDN_HV_PER_CORE)
    dtb_c = ax.dsl.cast(ld_dyn0(dt_bias[:, vh_sl], gdn_idx), dtype=ax.fp32).reshape(1, GDN_HV_PER_CORE)

    q_4 = l2norm_lastdim(q_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
    k_4 = l2norm_lastdim(k_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
    q_sh = ax.dsl.expand(q_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, GDN_GQA, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D)
    k_sh = ax.dsl.expand(k_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, GDN_GQA, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D)
    v_sh = ax.dsl.cast(v_conv.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.fp32)  # [8, 12, 128] FP32

    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    g_sh = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_raw, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
    exp_g_sh = ax.dsl.exp(g_sh, output_dtype=ax.fp32)   # [8, 12] FP32
    beta_sh = sigmoid_exp(b_raw, dtype=ax.fp32)         # [8, 12] FP32

    # 4) Per-slot Pure-FP32 1-step GDN recurrence & in-place conv+state write (ZERO cross-core sync!)
    gdn_state_2d = gdn_state_pool.reshape(MAX_SLOTS * GDN_LAYERS * GDN_HV, GDN_D * GDN_D)
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    o_init = ax.dsl.zeros((rows, GDN_HV_PER_CORE * GDN_D), ax.fp32)

    def _gdn_slot_body(b_idx, o_acc):
        sg_b = ax.dsl.index_select(sg_id, b_idx, dim=0)
        sa_b = ax.dsl.index_select(state_active_f, b_idx, dim=0).reshape(1, 1, 1)
        st_idx = ax.dsl.add(ax.dsl.mul(sg_b, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        s0_raw = ax.dsl.index_select(gdn_state_2d, st_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)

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

        q_b = ax.dsl.index_select(q_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, GDN_D)      # [12, 1, 128]
        k_b = ax.dsl.index_select(k_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, GDN_D)
        v_b = ax.dsl.index_select(v_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, GDN_D)
        eg_b = ax.dsl.index_select(exp_g_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, 1)
        bt_b = ax.dsl.index_select(beta_sh, b_idx, dim=0).reshape(GDN_HV_PER_CORE, 1, 1)

        ks_b = ax.dsl.matmul(k_b, s0_bf16, output_dtype=ax.fp32)
        qs_b = ax.dsl.matmul(q_b, s0_bf16, output_dtype=ax.fp32)
        pred_b = ax.dsl.mul(ks_b, eg_b, output_dtype=ax.fp32)
        u_b = ax.dsl.mul(ax.dsl.sub(v_b, pred_b, output_dtype=ax.fp32), bt_b, output_dtype=ax.fp32)

        qk_b = ax.dsl.sum(
            ax.dsl.mul(ax.dsl.cast(q_b, dtype=ax.fp32), ax.dsl.cast(k_b, dtype=ax.fp32), output_dtype=ax.fp32),
            dim=-1, keepdim=True, output_dtype=ax.fp32,
        )
        o_b = ax.dsl.add(
            ax.dsl.mul(qs_b, eg_b, output_dtype=ax.fp32),
            ax.dsl.mul(qk_b, u_b, output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        ).reshape(1, GDN_HV_PER_CORE * GDN_D)

        delta_s = ax.dsl.mul(ax.dsl.cast(k_b, dtype=ax.fp32).reshape(GDN_HV_PER_CORE, GDN_D, 1), u_b, output_dtype=ax.fp32)
        s_new = ax.dsl.add(ax.dsl.mul(s0, eg_b, output_dtype=ax.fp32), delta_s, output_dtype=ax.fp32)
        ax.dsl.select_scatter(s_new.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), st_idx, dim=0, r=gdn_state_2d)

        ax.dsl.select_scatter(o_b, b_idx, dim=0, r=o_acc)
        return (o_acc,)

    # CRITICAL: unroll_factor=1 avoids AXNN up1214 odd-trip epilogue miscompilation inside nested _run_segment
    (o_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _gdn_slot_body, o_init, unroll_factor=1,
    )

    # 5) Hoist W_o panels (2.16 MB total) BEFORE Gated Output RMSNorm + sigmoid(z)!
    wo_ic_sl = slice(core * 1536, (core + 1) * 1536)
    wos_ic_sl = slice(core * 96, (core + 1) * 96)
    on_w = ax.dsl.cast(ld_dyn0(o_norm, gdn_idx), dtype=ax.fp32).reshape(1, 1, GDN_D)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_w0 = ld_dyn0(w_o[:, 0:1280, wo_ic_sl], gdn_idx)
    wo_s0 = ld_dyn0(w_o_s[:, 0:1280, wos_ic_sl], gdn_idx)
    wo_w1 = ld_dyn0(w_o[:, 1280:2560, wo_ic_sl], gdn_idx)
    wo_s1 = ld_dyn0(w_o_s[:, 1280:2560, wos_ic_sl], gdn_idx)

    o_th = o_flat.reshape(rows, GDN_HV_PER_CORE, GDN_D)
    o_normed = rmsnorm_fp32(o_th, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1536)

    wo_t0 = _mm_nvfp4(o_gated, wo_w0, wo_s0, wos2, out_dtype=ax.fp32)
    wo_t1 = _mm_nvfp4(o_gated, wo_w1, wo_s1, wos2, out_dtype=ax.fp32)
    wo_c = ax.dsl.concat(wo_t0, wo_t1, dim=-1)  # [8, 2560] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn_b8_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 3. Slot-Parallel Multi-Slot QSA (12L, Hq=24, Hkv=2, 1024 layer-contiguous pages)
# ---------------------------------------------------------------------------

def qsa_batch8_layer_slotpar(
    x_mixed,          # [8, 2560] BF16 OCM
    qsa_idx,          # [1] INT32 OCM (0..11)
    active_slots,     # [1] INT32 OCM (1..8)
    positions,        # [8] INT32 OCM
    kv_lengths,       # [8] INT32 OCM (positions[b] + 1)
    cache_locations,  # [8, 2] INT32 OCM ([p0_b, off0_b])
    pages_ocm,        # [8, 1024] INT32 OCM
    q_cos, q_sin,     # [8, 32] BF16 OCM
    index_cos, index_sin,  # [8, 32] BF16 OCM (block RoPE for positions[b] // 4)
    qsa_cache,        # [12288, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,  # [12288, 64, 128] BF16 DDR
    qsa_raw_tail,     # [12288, 4, 128] BF16 DDR (MUTATED IN-PLACE!)
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s, qsa_scales2,
    w_index_qk,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
):
    """Slot-Parallel QSA for B=1..8: Core c owns slots {c, c+4} across ALL 24 Q heads (12/KV head)."""
    rows = B_MAX
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    qh_sl = slice(core * QSA_HQ_PER_CORE, (core + 1) * QSA_HQ_PER_CORE)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    ppl_i = ax.dsl.full((1,), ax.int32, QSA_PAGES_PER_LAYER)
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
    layer_page_off = ax.dsl.mul(qsa_idx, ppl_i, output_dtype=ax.int32)

    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    s2_vec = ld_dyn0(qsa_scales2, qsa_idx)
    s2_q = s2_vec[8:9]
    s2_k = s2_vec[9:10]
    s2_v = s2_vec[10:11]
    s2_o = s2_vec[11:12]

    # 1) Shared Q + Gate projection (3 tiles of 1024 = 1.28 MB each, 2-ahead prefetch!)
    sl0 = slice(core * 3072, core * 3072 + 1024)
    sl1 = slice(core * 3072 + 1024, core * 3072 + 2048)
    sl2 = slice(core * 3072 + 2048, core * 3072 + 3072)
    wq0, wqs0 = ld_dyn0(w_q[:, sl0, :], qsa_idx), ld_dyn0(w_q_s[:, sl0, :], qsa_idx)
    wq1, wqs1 = ld_dyn0(w_q[:, sl1, :], qsa_idx), ld_dyn0(w_q_s[:, sl1, :], qsa_idx)
    qg0 = _mm_nvfp4(x_mixed, wq0, wqs0, s2_q, out_dtype=ax.bf16)
    wq2, wqs2 = ld_dyn0(w_q[:, sl2, :], qsa_idx), ld_dyn0(w_q_s[:, sl2, :], qsa_idx)
    qg1 = _mm_nvfp4(x_mixed, wq1, wqs1, s2_q, out_dtype=ax.bf16)
    wk_c, wks_c = ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx)
    wv_c, wvs_c = ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx)
    qg2 = _mm_nvfp4(x_mixed, wq2, wqs2, s2_q, out_dtype=ax.bf16)
    qg_loc = ax.dsl.concat(qg0, qg1, qg2, dim=-1).reshape(rows, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)  # [8, 6, 256]

    # 2) Shared K & V projections across all 8 users ONCE
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_nvfp4(x_mixed, wk_c, wks_c, s2_k, out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(rows, QSA_D)
    v_cur = _mm_nvfp4(x_mixed, wv_c, wvs_c, s2_v, out_dtype=ax.bf16).reshape(rows, QSA_D)

    # 3) Parallel BF16 Indexer Q (Core 0) & K (Core 1) + batched 4-tensor SHARED_OCM exchange
    q_sh = ax.dsl.create_tensor((rows, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_q_{tag}")
    kv_cur_sh = ax.dsl.create_tensor((2, rows, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_kv_{tag}")
    iq_sh = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_iq_{tag}")
    ik_sh = ax.dsl.create_tensor((rows, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_ik_{tag}")

    ax.dsl.move(q_rot, r=q_sh[:, qh_sl, :])
    if core == 0:
        ax.dsl.move(k_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[0:1, :, 0:1, :])
        wiq = ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx)
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        iq_raw = ax.dsl.matmul(x_mixed, wiq, transposed=True, output_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
        ax.dsl.move(iq_rot, r=iq_sh)
    elif core == 1:
        ax.dsl.move(v_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[1:2, :, 0:1, :])
        wik = ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx)
        ik_raw = ax.dsl.matmul(x_mixed, wik, transposed=True, output_dtype=ax.bf16).reshape(rows, QSA_IDX_D)
        ax.dsl.move(ik_raw, r=ik_sh)
    elif core == 2:
        ax.dsl.move(k_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[0:1, :, 1:2, :])
    else:
        ax.dsl.move(v_cur.reshape(1, rows, 1, QSA_D), r=kv_cur_sh[1:2, :, 1:2, :])

    axd.pub(q_sh); axd.pub(kv_cur_sh); axd.pub(iq_sh); axd.pub(ik_sh)
    q_sy = axd.sub(q_sh); kv_sy = axd.sub(kv_cur_sh); iq_sy = axd.sub(iq_sh); ik_sy = axd.sub(ik_sh)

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
        q_my.append(qb); k_my.append(kb); v_my.append(vb); iq_my.append(iqb); ik_my.append(ikb)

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

    hq_per_kv = QSA_HQ // QSA_HKV  # 12

    def _online_merge_12h(q_12, kt, vt, mask_1d, m_cur, l_cur, o_cur):
        sc = ax.dsl.add(
            ax.dsl.mul(ax.dsl.matmul(q_12, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32),
            mask_1d,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    def _merge_cur_12h(q_12, k_1, v_1, m_c, l_c, o_c):
        sc_cur = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.mul(ax.dsl.cast(q_12, dtype=ax.fp32), ax.dsl.cast(k_1, dtype=ax.fp32), output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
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
        # CRITICAL Flash-Next layer-contiguous layout: layer_pages = pages + qsa_idx * 1024!
        layer_pages_b = ax.dsl.add(pages_b, layer_page_off, output_dtype=ax.int32)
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

        def _dense_sp(p_idx, m0, l0, o0, m1, l1, o1):
            phys_slot = ax.dsl.index_select(layer_pages_b, p_idx, dim=0)
            k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            k_pg = ax.dsl.index_select(cache_planes, k_plane, dim=0)
            v_pg = ax.dsl.index_select(cache_planes, v_plane, dim=0)
            pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
            valid_1d = ax.dsl.clip(ax.dsl.sub(c0_b, pos_k, output_dtype=ax.int32), min=0, max=1)
            mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
            m0, l0, o0 = _online_merge_12h(q_h0, k_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), mask_1d, m0, l0, o0)
            m1, l1, o1 = _online_merge_12h(q_h1, k_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), mask_1d, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        # CRITICAL: unroll_factor=1 avoids AXNN up1214 odd-page epilogue corruption across pass_i={0,1}
        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips_b, one_i,
            _dense_sp, m0_i, l0_i, o0_i, m1_i, l1_i, o1_i, unroll_factor=1,
        )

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
            k_blk = ax.dsl.index_select(block_cache, blk_k, dim=0)
            v_blk = ax.dsl.index_select(block_cache, blk_v, dim=0)
            m0, l0, o0 = _online_merge_12h(q_h0, k_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), v_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), mask_1d, m0, l0, o0)
            m1, l1, o1 = _online_merge_12h(q_h1, k_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), v_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), mask_1d, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles_b, one_i,
            _btile_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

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
            m0, l0, o0 = _online_merge_12h(q_h0, ax.dsl.index_select(flat_cache, tk_r0, dim=0), ax.dsl.index_select(flat_cache, tv_r0, dim=0), t_mask, m0, l0, o0)
            m1, l1, o1 = _online_merge_12h(q_h1, ax.dsl.index_select(flat_cache, tk_r1, dim=0), ax.dsl.index_select(flat_cache, tv_r1, dim=0), t_mask, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_act_b, one_i,
            _tail_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

        out0 = _merge_cur_12h(q_h0, k_my[pass_i][0:1, :], v_my[pass_i][0:1, :], m0_a, l0_a, o0_a)
        out1 = _merge_cur_12h(q_h1, k_my[pass_i][1:2, :], v_my[pass_i][1:2, :], m1_a, l1_a, o1_a)
        att_my.append(ax.dsl.concat(out0, out1, dim=0).reshape(1, QSA_HQ, QSA_D))

    # 5) Same-block att_sh exchange + Column-parallel NVFP4 W_o ([12, 4, 6, 640, 1024] exact dense.bin layout!)
    att_sh = ax.dsl.create_tensor((rows, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_sp_att_{tag}")
    ax.dsl.move(att_my[0], r=att_sh[core : core + 1, :, :])
    ax.dsl.move(att_my[1], r=att_sh[core + CORES : core + CORES + 1, :, :])
    att_sy = pub_sub(att_sh)
    att_loc = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(att_sy[:, qh_sl, :], r=att_loc)

    gated_c = ax.dsl.mul(att_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1536)
    g_sh = ax.dsl.create_tensor((rows, 6144), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_g_{tag}")
    ax.dsl.move(gated_c, r=g_sh[:, core * 1536 : (core + 1) * 1536])
    axd.pub(g_sh)
    wo_cur = ld_dyn0(w_o[:, core : core + 1, 0:1, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 1024)
    wos_cur = ld_dyn0(w_o_s[:, core : core + 1, 0:1, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 64)
    g_sh = axd.sub(g_sh)
    g_full = ax.dsl.create_tensor((rows, 6144), ax.bf16)
    ax.dsl.move(g_sh, r=g_full)

    wo_acc = ax.dsl.zeros((rows, HIDDEN_PER_CORE), ax.fp32)
    for ic_t in range(6):
        if ic_t + 1 < 6:
            wo_nxt = ld_dyn0(w_o[:, core : core + 1, ic_t + 1 : ic_t + 2, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 1024)
            wos_nxt = ld_dyn0(w_o_s[:, core : core + 1, ic_t + 1 : ic_t + 2, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 64)
        wo_acc = ax.dsl.add(wo_acc, _mm_nvfp4(g_full[:, ic_t * 1024 : (ic_t + 1) * 1024], wo_cur, wos_cur, s2_o, out_dtype=ax.fp32), output_dtype=ax.fp32)
        if ic_t + 1 < 6:
            wo_cur, wos_cur = wo_nxt, wos_nxt

    wo_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_b8_o_{tag}")
    ax.dsl.move(ax.dsl.cast(wo_acc, dtype=ax.bf16), r=wo_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    wo_sh = pub_sub(wo_sh)
    qsa_out = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(wo_sh, r=qsa_out)

    # 6) 4-Core Parallel Post-Barrier KV Scatter + Indexer Update for owned slots {core, core+4}
    zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
    dep_acc = zero_i

    for pass_i in range(2):
        b = core + pass_i * CORES
        b_i = ax.dsl.full((1,), ax.int32, b)
        b_act = ax.dsl.clip(ax.dsl.sub(active_slots, b_i, output_dtype=ax.int32), min=0, max=1)
        pages_b = pages_ocm[b : b + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_b = ax.dsl.add(pages_b, layer_page_off, output_dtype=ax.int32)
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

            k_r0 = ax.dsl.add(ax.dsl.mul(phys_p, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(off0, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            k_r1 = ax.dsl.add(k_r0, one_i, output_dtype=ax.int32)
            v_r0 = ax.dsl.add(k_r0, val_off_i, output_dtype=ax.int32)
            v_r1 = ax.dsl.add(k_r1, val_off_i, output_dtype=ax.int32)
            ax.dsl.select_scatter(kb_w, ax.dsl.concat(k_r0, k_r1, dim=0), dim=0, r=flat_cache)
            ax.dsl.select_scatter(vb_w, ax.dsl.concat(v_r0, v_r1, dim=0), dim=0, r=flat_cache)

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
