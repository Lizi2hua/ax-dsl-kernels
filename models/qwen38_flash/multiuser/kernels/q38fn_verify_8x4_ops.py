"""4-core AX-DSL multi-slot building blocks for Qwen3.8-Flash-Next (125B-A6B) Batched Verify 8x4 (S=1..8 x T=4 = 32 rows) on AX8860P.

100% lossless (DISABLE_BF16_NMC=1), drop-in compatible with dense.bin, experts_seg0..2.bin,
dflash2-npu-banks.bin, and contiguous multi-slot CMM pools:
  - gdn_state_pool:  [8, 36, 48, 128, 128] FP32
  - gdn_q_conv_pool: [8, 36, 3, 2048] BF16
  - gdn_k_conv_pool: [8, 36, 3, 2048] BF16
  - gdn_v_conv_pool: [8, 36, 3, 6144] BF16
  - ple_state_pool:  [8, 9, 4, 2560] BF16 (READ-ONLY!)
  - delta_k_pool:    [16, 36, 48, 8, 128] BF16 (replays nprev 0..8, writes rows 0..3 zero-padded to 8!)
  - delta_u_pool:    [16, 36, 48, 8, 128] FP32
  - delta_g_pool:    [16, 36, 48, 8] FP32
  - delta_conv_pool: [16, 36, 8, 10240] BF16
  - qsa_cache / qsa_index_cache / qsa_raw_tail (unified global page pool, layer-contiguous: pages + qsa_idx * 1024!)

Serves BOTH np=2..4 (16 active rows) and np=5..8 (32 active rows) in a single compiled kernel!
Reuses hc_read_bp_nvfp4, hc_write_bp, capture_hc_mean_tap, and 1-ahead streaming_lm_head_argmax
directly from q38fn_verify8_ops!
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
    GDN_CONV_WIDTH,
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
    QSA_SPARSE_MAX_BLOCKS,
    QSA_TOPK_BLOCKS,
    _depthwise_conv4_silu_local,
    _mm_nvfp4,
    apply_partial_rope_neox,
    capture_hc_mean_tap,
    hc_read_bp_nvfp4,
    hc_write_bp,
    l2norm_lastdim,
    ld_dyn0,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
    streaming_lm_head_argmax,
)

S_MAX_8X4 = 8
MAX_SLOTS = 8
T_8X4 = 4
DELTA_T = 8  # Matches single-user Verify8 (100% seamless transitions between Verify8 <-> Verify_8x4!)
ROWS_8X4 = S_MAX_8X4 * T_8X4  # 32
QSA_SPARSE_TILE_BLOCKS = 64   # 64 blocks = 256 tokens per sparse tile
QSA_SPARSE_MAX_UNIQ_8X4 = T_8X4 * QSA_TOPK_BLOCKS  # 2048


# ---------------------------------------------------------------------------
# 1. Batched-Projection + Multi-Slot Read-Only BF16 PLE 8x4 (Layer 1)
# ---------------------------------------------------------------------------

def ple_8x4_bp_bf16(
    x_branch,         # [32, 2560] FP32 core-private OCM
    ple_embd,         # [8, 4, 2560] BF16 DDR
    active_slots,     # [1] INT32 OCM (1..8)
    slot_ids,         # [8] INT32 OCM (0..7)
    state_active_f,   # [8] FP32 OCM
    ple_key,          # [10240, 2560] BF16 DDR
    ple_value,        # [2560, 2560] BF16 DDR
    ple_norm_key,     # [4, 2560] FP32 DDR
    ple_norm_query,   # [4, 2560] FP32 DDR
    ple_norm_conv,    # [4, 2560] FP32 DDR
    ple_conv,         # [4, 2560, 4] BF16 DDR
    ple_state_pool,   # [8, 9, 4, 2560] BF16 DDR (READ-ONLY!)
    ple_norm_out,     # [8, 4, 4, 2560] BF16 DDR output
    core,
):
    """Branch-Parallel BF16 PLE for S=1..8 slots x T=4 rows (reads PLE weights ONCE across 32 rows)."""
    rows = ROWS_8X4
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)

    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))  # [32, 2560] BF16

    # Value projection sharded across 4 cores in 2 tiles of 320 (1.6 MB each) -> SHARED_OCM [32, 2560]
    half_v = HIDDEN_PER_CORE // 2  # 320
    v_tiles = []
    for t in range(2):
        vsl = slice(core * HIDDEN_PER_CORE + t * half_v, core * HIDDEN_PER_CORE + (t + 1) * half_v)
        wv = ax.dsl.load(ple_value[vsl, :])
        v_tiles.append(ax.dsl.matmul(emb, wv, transposed=True, output_dtype=ax.bf16))
    val_c = ax.dsl.concat(v_tiles[0], v_tiles[1], dim=-1)
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_8x4_val_sh")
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
    key_c = ax.dsl.concat(*k_tiles, dim=-1)  # [32, 2560] BF16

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

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)           # [32, 2560] BF16
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)   # [32, 2560] BF16
    ax.dsl.store(normed_c.reshape(S_MAX_8X4, T_8X4, 1, HIDDEN), r=ple_norm_out[:, :, core : core + 1, :])

    wc_t = ax.dsl.transpose(ax.dsl.load(ple_conv[core : core + 1, :, :]).reshape(HIDDEN, PLE_KERN), perm=(1, 0))
    ple_2d_c = ple_state_pool.reshape(MAX_SLOTS * PLE_HIST, HC_BRANCHES * HIDDEN)[:, col_sl]
    normed_8s = normed_c.reshape(S_MAX_8X4, T_8X4, HIDDEN)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    nine_i = ax.dsl.full((1,), ax.int32, PLE_HIST)
    offs9 = ax.dsl.from_numpy(np.arange(PLE_HIST, dtype=np.int32))
    conv_init = ax.dsl.zeros((S_MAX_8X4, T_8X4 * HIDDEN), ax.bf16)

    def _ple_slot_body(s_idx, conv_acc_all):
        sid = ax.dsl.index_select(slot_ids, s_idx, dim=0)
        sa_s = ax.dsl.cast(ax.dsl.index_select(state_active_f, s_idx, dim=0), dtype=ax.bf16).reshape(1, 1)
        r_idx = ax.dsl.add(ax.dsl.mul(sid, nine_i, output_dtype=ax.int32), offs9, output_dtype=ax.int32)
        hist_c = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, r_idx, dim=0), sa_s, output_dtype=ax.bf16)
        norm_s = ax.dsl.index_select(normed_8s, s_idx, dim=0).reshape(T_8X4, HIDDEN)
        padded = ax.dsl.concat(hist_c, norm_s, dim=0)  # [13, 2560]
        acc = ax.dsl.zeros((T_8X4, HIDDEN), ax.fp32)
        for k in range(PLE_KERN):
            start = k * PLE_DIL
            acc = ax.dsl.add(acc, ax.dsl.mul(padded[start : start + T_8X4, :], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        c_out = ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16).reshape(1, T_8X4 * HIDDEN)
        ax.dsl.select_scatter(c_out, s_idx, dim=0, r=conv_acc_all)
        return (conv_acc_all,)

    (conv_8s,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _ple_slot_body, conv_init, unroll_factor=1,
    )
    conv_out = conv_8s.reshape(rows, HIDDEN)
    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Batched-Projection + Multi-Slot Rank-1 Delta + 4-Step WY GDN 8x4 (36L, Hv=48, Hk=16)
# ---------------------------------------------------------------------------

def gdn_8x4_layer(
    x_mixed,          # [32, 2560] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..35)
    active_slots,     # [1] INT32 OCM (1..8)
    slot_ids,         # [8] INT32 OCM (0..7)
    nprev_i,          # [8] INT32 OCM (0..8 per slot — seamless from Verify8 & Verify_8x4!)
    state_active_f,   # [8] FP32 OCM
    prev_delta_idx,   # [8] INT32 OCM (sid*2 + prev_buf in 0..15)
    out_delta_idx,    # [8] INT32 OCM (sid*2 + out_buf in 0..15)
    # Persistent pools (3 separate conv pools GQ/GK/GV!)
    gdn_state_pool,   # [8, 36, 48, 128, 128] FP32 DDR
    gdn_q_conv_pool,  # [8, 36, 3, 2048] BF16 DDR
    gdn_k_conv_pool,  # [8, 36, 3, 2048] BF16 DDR
    gdn_v_conv_pool,  # [8, 36, 3, 6144] BF16 DDR
    delta_k_pool,     # [16, 36, 48, 8, 128] BF16 DDR
    delta_u_pool,     # [16, 36, 48, 8, 128] FP32 DDR
    delta_g_pool,     # [16, 36, 48, 8] FP32 DDR
    delta_conv_pool,  # [16, 36, 8, 10240] BF16 DDR
    # Layer weights (zero-copy from dense.bin!)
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
    """Shared NVFP4 QKVZ/ab/W_o across 32 rows + per-slot FP32 delta-replay & 4-step WY GDN."""
    rows = ROWS_8X4
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1536, (core + 1) * 1536)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(GDN_Q_WIDTH + core * 512, GDN_Q_WIDTH + (core + 1) * 512)
    cv_sl = slice(2 * GDN_Q_WIDTH + core * 1536, 2 * GDN_Q_WIDTH + (core + 1) * 1536)

    # 1) Shared NVFP4 Projections across ALL 32 rows ONCE with DMA prefetch overlap
    wv_c = ld_dyn0(w_v[:, v_sl, :], gdn_idx)
    wvs_c = ld_dyn0(w_v_s[:, v_sl, :], gdn_idx)
    wvs2 = ld_dyn0(w_v_s2, gdn_idx)
    wz_c = ld_dyn0(w_z[:, v_sl, :], gdn_idx)
    wzs_c = ld_dyn0(w_z_s[:, v_sl, :], gdn_idx)
    wzs2 = ld_dyn0(w_z_s2, gdn_idx)
    v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, 1536)

    wq_c = ld_dyn0(w_q[:, q_sl, :], gdn_idx)
    wqs_c = ld_dyn0(w_q_s[:, q_sl, :], gdn_idx)
    wqs2 = ld_dyn0(w_q_s2, gdn_idx)
    wk_c = ld_dyn0(w_k[:, q_sl, :], gdn_idx)
    wks_c = ld_dyn0(w_k_s[:, q_sl, :], gdn_idx)
    wks2 = ld_dyn0(w_k_s2, gdn_idx)
    z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)  # [32, 1536]

    wa_c = ld_dyn0(w_a[:, vh_sl, :], gdn_idx)
    was_c = ld_dyn0(w_a_s[:, vh_sl, :], gdn_idx)
    was2 = ld_dyn0(w_a_s2, gdn_idx)
    wb_c = ld_dyn0(w_b[:, vh_sl, :], gdn_idx)
    wbs_c = ld_dyn0(w_b_s[:, vh_sl, :], gdn_idx)
    wbs2 = ld_dyn0(w_b_s2, gdn_idx)
    q_raw = _mm_nvfp4(x_mixed, wq_c, wqs_c, wqs2, out_dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, 512)
    k_raw = _mm_nvfp4(x_mixed, wk_c, wks_c, wks2, out_dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, 512)
    a_raw = _mm_nvfp4(x_mixed, wa_c, was_c, was2, out_dtype=ax.fp32).reshape(S_MAX_8X4, T_8X4, GDN_HV_PER_CORE)
    b_raw = _mm_nvfp4(x_mixed, wb_c, wbs_c, wbs2, out_dtype=ax.fp32).reshape(S_MAX_8X4, T_8X4, GDN_HV_PER_CORE)

    wqc_c = ld_dyn0(w_q_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wkc_c = ld_dyn0(w_k_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wvc_c = ld_dyn0(w_v_conv[:, v_sl, 0:1, :], gdn_idx).reshape(1536, 4)
    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)
    dtb_c = ax.dsl.cast(ld_dyn0(dt_bias[:, vh_sl], gdn_idx), dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1)
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)

    gdn_state_2d = gdn_state_pool.reshape(MAX_SLOTS * GDN_LAYERS * GDN_HV, GDN_D * GDN_D)
    gdn_conv_q = gdn_q_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_Q_WIDTH)[:, q_sl]
    gdn_conv_k = gdn_k_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_Q_WIDTH)[:, q_sl]
    gdn_conv_v = gdn_v_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_V_WIDTH)[:, v_sl]

    n_db = MAX_SLOTS * 2
    dconv_2d = delta_conv_pool.reshape(n_db * GDN_LAYERS * DELTA_T, GDN_CONV_WIDTH)
    dconv_q, dconv_k, dconv_v = dconv_2d[:, cq_sl], dconv_2d[:, ck_sl], dconv_2d[:, cv_sl]
    dk_2d = delta_k_pool.reshape(n_db * GDN_LAYERS * GDN_HV, DELTA_T * GDN_D)
    du_2d = delta_u_pool.reshape(n_db * GDN_LAYERS * GDN_HV, DELTA_T * GDN_D)
    dg_2d = delta_g_pool.reshape(n_db * GDN_LAYERS * GDN_HV, DELTA_T)

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    dt_i = ax.dsl.full((1,), ax.int32, DELTA_T)
    ngdn_i = ax.dsl.full((1,), ax.int32, GDN_LAYERS)
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    offs_dt = ax.dsl.from_numpy(np.arange(DELTA_T, dtype=np.int32))
    offs_t4 = ax.dsl.from_numpy(np.arange(T_8X4, dtype=np.int32))
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    pad_ku_bf16 = ax.dsl.zeros((GDN_HV_PER_CORE, DELTA_T - T_8X4, GDN_D), ax.bf16)
    pad_ku_fp32 = ax.dsl.zeros((GDN_HV_PER_CORE, DELTA_T - T_8X4, GDN_D), ax.fp32)
    pad_g_fp32 = ax.dsl.zeros((GDN_HV_PER_CORE, DELTA_T - T_8X4), ax.fp32)

    o_init = ax.dsl.zeros((S_MAX_8X4, T_8X4 * GDN_HV_PER_CORE * GDN_D), ax.fp32)

    def _gdn_8x4_slot_body(s_idx, o_acc):
        sid = ax.dsl.index_select(slot_ids, s_idx, dim=0)
        np_s = ax.dsl.index_select(nprev_i, s_idx, dim=0)
        sa_s = ax.dsl.index_select(state_active_f, s_idx, dim=0)
        sa_bf16 = ax.dsl.cast(sa_s, dtype=ax.bf16)
        pd_s = ax.dsl.index_select(prev_delta_idx, s_idx, dim=0)
        od_s = ax.dsl.index_select(out_delta_idx, s_idx, dim=0)

        sg_id = ax.dsl.add(ax.dsl.mul(sid, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
        pg_id = ax.dsl.add(ax.dsl.mul(pd_s, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
        og_id = ax.dsl.add(ax.dsl.mul(od_s, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)

        # Issue 768 KB FP32 state load early so DMA overlaps with conv + L2norm + softplus
        state_r_idx = ax.dsl.add(ax.dsl.mul(sg_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        pdel_r_idx = ax.dsl.add(ax.dsl.mul(pg_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        odel_r_idx = ax.dsl.add(ax.dsl.mul(og_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        s0_raw = ax.dsl.index_select(gdn_state_2d, state_r_idx, dim=0)

        conv_r_idx = ax.dsl.add(ax.dsl.mul(sg_id, three_i, output_dtype=ax.int32), offs3, output_dtype=ax.int32)
        pconv_r_idx = ax.dsl.add(ax.dsl.mul(pg_id, dt_i, output_dtype=ax.int32), offs_dt, output_dtype=ax.int32)
        oconv_r_idx = ax.dsl.add(ax.dsl.mul(og_id, dt_i, output_dtype=ax.int32), offs_t4, output_dtype=ax.int32)

        old_q_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_q, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)
        old_k_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_k, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)
        old_v_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_v, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)

        prev_q_c = ax.dsl.index_select(dconv_q, pconv_r_idx, dim=0)
        prev_k_c = ax.dsl.index_select(dconv_k, pconv_r_idx, dim=0)
        prev_v_c = ax.dsl.index_select(dconv_v, pconv_r_idx, dim=0)

        qr_s = ax.dsl.index_select(q_raw, s_idx, dim=0).reshape(T_8X4, 512)
        kr_s = ax.dsl.index_select(k_raw, s_idx, dim=0).reshape(T_8X4, 512)
        vr_s = ax.dsl.index_select(v_raw, s_idx, dim=0).reshape(T_8X4, 1536)

        q_conv, comm_q_h = _depthwise_conv4_silu_local(qr_s, prev_q_c, old_q_h, wqc_c, np_s, rows=T_8X4)
        k_conv, comm_k_h = _depthwise_conv4_silu_local(kr_s, prev_k_c, old_k_h, wkc_c, np_s, rows=T_8X4)
        v_conv, comm_v_h = _depthwise_conv4_silu_local(vr_s, prev_v_c, old_v_h, wvc_c, np_s, rows=T_8X4)

        ax.dsl.select_scatter(comm_q_h, conv_r_idx, dim=0, r=gdn_conv_q)
        ax.dsl.select_scatter(comm_k_h, conv_r_idx, dim=0, r=gdn_conv_k)
        ax.dsl.select_scatter(comm_v_h, conv_r_idx, dim=0, r=gdn_conv_v)
        ax.dsl.select_scatter(qr_s, oconv_r_idx, dim=0, r=dconv_q)
        ax.dsl.select_scatter(kr_s, oconv_r_idx, dim=0, r=dconv_k)
        ax.dsl.select_scatter(vr_s, oconv_r_idx, dim=0, r=dconv_v)

        # Hoist delta-bank loads (~72 KB) above L2Norm + GQA repeat
        pk_c = ax.dsl.index_select(dk_2d, pdel_r_idx, dim=0).reshape(GDN_HV_PER_CORE, DELTA_T, GDN_D)
        pu_c = ax.dsl.index_select(du_2d, pdel_r_idx, dim=0).reshape(GDN_HV_PER_CORE, DELTA_T, GDN_D)
        pg_c = ax.dsl.index_select(dg_2d, pdel_r_idx, dim=0)

        q_4 = l2norm_lastdim(q_conv.reshape(T_8X4, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
        k_4 = l2norm_lastdim(k_conv.reshape(T_8X4, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
        q_h = ax.dsl.transpose(
            ax.dsl.expand(q_4.reshape(T_8X4, GDN_HK_PER_CORE, 1, GDN_D), shape=(T_8X4, GDN_HK_PER_CORE, GDN_GQA, GDN_D)).reshape(T_8X4, GDN_HV_PER_CORE, GDN_D),
            perm=(1, 0, 2),
        )
        k_h = ax.dsl.transpose(
            ax.dsl.expand(k_4.reshape(T_8X4, GDN_HK_PER_CORE, 1, GDN_D), shape=(T_8X4, GDN_HK_PER_CORE, GDN_GQA, GDN_D)).reshape(T_8X4, GDN_HV_PER_CORE, GDN_D),
            perm=(1, 0, 2),
        )
        v_h = ax.dsl.transpose(v_conv.reshape(T_8X4, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))

        a_ht = ax.dsl.transpose(ax.dsl.index_select(a_raw, s_idx, dim=0).reshape(T_8X4, GDN_HV_PER_CORE), perm=(1, 0))
        b_ht = ax.dsl.transpose(ax.dsl.index_select(b_raw, s_idx, dim=0).reshape(T_8X4, GDN_HV_PER_CORE), perm=(1, 0))
        g_ht = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_ht, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
        beta_ht = sigmoid_exp(b_ht, dtype=ax.fp32)

        # Pure-FP32 Rank-1 Delta Prologue (handles nprev in 0..8 seamlessly!)
        s0 = ax.dsl.mul(s0_raw.reshape(GDN_HV_PER_CORE, GDN_D, GDN_D), sa_s, output_dtype=ax.fp32)

        m_prev = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(np_s, offs_dt, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32).reshape(1, DELTA_T)
        pg_m = ax.dsl.mul(pg_c, m_prev, output_dtype=ax.fp32)
        g_prev_cols = []
        acc_p = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
        for j in range(DELTA_T):
            acc_p = ax.dsl.add(acc_p, pg_m[:, j : j + 1], output_dtype=ax.fp32)
            g_prev_cols.append(acc_p)
        g_prev_tot = acc_p

        s_comm = ax.dsl.mul(s0, ax.dsl.exp(g_prev_tot, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1), output_dtype=ax.fp32)
        suf_list = []
        for j in range(DELTA_T):
            suf_list.append(ax.dsl.mul(m_prev[:, j : j + 1], ax.dsl.exp(ax.dsl.sub(g_prev_tot, g_prev_cols[j], output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32))
        suf_all = ax.dsl.concat(*suf_list, dim=-1).reshape(GDN_HV_PER_CORE, DELTA_T, 1)
        u_w_bf16 = ax.dsl.mul(pu_c, suf_all, output_dtype=ax.bf16)
        delta_s = ax.dsl.matmul(ax.dsl.transpose(pk_c, perm=(0, 2, 1)), u_w_bf16, output_dtype=ax.fp32)
        s_comm = ax.dsl.add(s_comm, delta_s, output_dtype=ax.fp32)
        ax.dsl.select_scatter(s_comm.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), state_r_idx, dim=0, r=gdn_state_2d)

        # Pure-FP32 4-Step WY Recurrence
        s_bf16 = ax.dsl.cast(s_comm, dtype=ax.bf16)
        ks_all = ax.dsl.matmul(k_h, s_bf16, output_dtype=ax.fp32)
        qs_all = ax.dsl.matmul(q_h, s_bf16, output_dtype=ax.fp32)
        kk_all = ax.dsl.matmul(k_h, k_h, transposed=True, output_dtype=ax.fp32)
        qk_all = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)

        g_cur = []
        acc_c = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
        for t in range(T_8X4):
            acc_c = ax.dsl.add(acc_c, g_ht[:, t : t + 1], output_dtype=ax.fp32)
            g_cur.append(acc_c)

        u_list, o_list = [], []
        for t in range(T_8X4):
            exp_gt = ax.dsl.exp(g_cur[t], output_dtype=ax.fp32)
            pred_t = ax.dsl.mul(ks_all[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), exp_gt, output_dtype=ax.fp32)
            for j in range(t):
                d_tj = ax.dsl.exp(ax.dsl.sub(g_cur[t], g_cur[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
                c_tj = ax.dsl.mul(d_tj, kk_all[:, t : t + 1, j : j + 1].reshape(GDN_HV_PER_CORE, 1), output_dtype=ax.fp32)
                pred_t = ax.dsl.add(pred_t, ax.dsl.mul(c_tj, u_list[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
            vt = ax.dsl.cast(v_h[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), dtype=ax.fp32)
            u_t = ax.dsl.mul(ax.dsl.sub(vt, pred_t, output_dtype=ax.fp32), beta_ht[:, t : t + 1], output_dtype=ax.fp32)
            u_list.append(u_t)

            o_t = ax.dsl.mul(qs_all[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), exp_gt, output_dtype=ax.fp32)
            for j in range(t + 1):
                d_tj = ax.dsl.exp(ax.dsl.sub(g_cur[t], g_cur[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
                q_tj = ax.dsl.mul(d_tj, qk_all[:, t : t + 1, j : j + 1].reshape(GDN_HV_PER_CORE, 1), output_dtype=ax.fp32)
                o_t = ax.dsl.add(o_t, ax.dsl.mul(q_tj, u_list[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
            o_list.append(o_t.reshape(GDN_HV_PER_CORE, 1, GDN_D))

        u_all = ax.dsl.concat(*[u_t.reshape(GDN_HV_PER_CORE, 1, GDN_D) for u_t in u_list], dim=1)
        k_pad = ax.dsl.concat(k_h, pad_ku_bf16, dim=1)
        u_pad = ax.dsl.concat(u_all, pad_ku_fp32, dim=1)
        g_pad = ax.dsl.concat(g_ht, pad_g_fp32, dim=1)
        ax.dsl.select_scatter(k_pad.reshape(GDN_HV_PER_CORE, DELTA_T * GDN_D), odel_r_idx, dim=0, r=dk_2d)
        ax.dsl.select_scatter(u_pad.reshape(GDN_HV_PER_CORE, DELTA_T * GDN_D), odel_r_idx, dim=0, r=du_2d)
        ax.dsl.select_scatter(g_pad, odel_r_idx, dim=0, r=dg_2d)

        o_th = ax.dsl.transpose(ax.dsl.concat(*o_list, dim=1), perm=(1, 0, 2)).reshape(1, T_8X4 * GDN_HV_PER_CORE * GDN_D)
        ax.dsl.select_scatter(o_th, s_idx, dim=0, r=o_acc)
        return (o_acc,)

    (o_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _gdn_8x4_slot_body, o_init, unroll_factor=1,
    )

    # Hoist W_o panels (2.16 MB total) BEFORE Gated Output RMSNorm + sigmoid(z)
    wo_ic_sl = slice(core * 1536, (core + 1) * 1536)
    wos_ic_sl = slice(core * 96, (core + 1) * 96)
    on_w = ax.dsl.cast(ld_dyn0(o_norm, gdn_idx), dtype=ax.fp32).reshape(1, 1, GDN_D)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_w0 = ld_dyn0(w_o[:, 0:1280, wo_ic_sl], gdn_idx)
    wo_s0 = ld_dyn0(w_o_s[:, 0:1280, wos_ic_sl], gdn_idx)
    wo_w1 = ld_dyn0(w_o[:, 1280:2560, wo_ic_sl], gdn_idx)
    wo_s1 = ld_dyn0(w_o_s[:, 1280:2560, wos_ic_sl], gdn_idx)

    o_th_all = o_flat.reshape(rows, GDN_HV_PER_CORE, GDN_D)
    o_normed = rmsnorm_fp32(o_th_all, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1536)

    wo_t0 = _mm_nvfp4(o_gated, wo_w0, wo_s0, wos2, out_dtype=ax.fp32)
    wo_t1 = _mm_nvfp4(o_gated, wo_w1, wo_s1, wos2, out_dtype=ax.fp32)
    wo_c = ax.dsl.concat(wo_t0, wo_t1, dim=-1)  # [32, 2560] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn_8x4_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 3. Slot-Parallel QSA 8x4 (12L, Hq=24, Hkv=2, layer-contiguous 1024 pages/layer!)
# ---------------------------------------------------------------------------

def qsa_8x4_layer(
    x_mixed,           # [32, 2560] BF16 OCM
    qsa_idx,           # [1] INT32 OCM (0..11)
    active_slots,      # [1] INT32 OCM (1..8)
    positions,         # [8, 4] INT32 OCM
    kv_lengths,        # [8] INT32 OCM
    verify_rows,       # [8] INT32 OCM (1..4 per slot)
    cache_locations,   # [8, 2] INT32 OCM
    pages_ocm,         # [8, 1024] INT32 OCM
    q_cos, q_sin,      # [8, 4, 32] BF16 OCM
    index_cos, index_sin,  # [8, 4, 32] BF16 OCM
    cos_block_base,    # [8] INT32 OCM
    qsa_cache,         # [12288, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,   # [12288, 64, 128] BF16 DDR
    qsa_raw_tail,      # [12288, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out, # [8, 4, 12, 4, 128] BF16 DDR
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s, qsa_scales2,
    w_index_qk,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
):
    """Slot-Parallel QSA for Verify 8x4: Core c owns slots {c, c+4} across ALL 24 Q heads (12/KV head)."""
    rows = ROWS_8X4
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    qh_sl = slice(core * QSA_HQ_PER_CORE, (core + 1) * QSA_HQ_PER_CORE)
    hq_per_kv = QSA_HQ // QSA_HKV  # 12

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
    half_f = ax.dsl.full((1,), ax.fp32, 0.5)
    two_f = ax.dsl.full((1,), ax.fp32, 2.0)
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

    # 1) Shared Q + Gate projection across ALL 32 rows ONCE (3 tiles of 1024, 2-ahead prefetch!)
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
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX_8X4, T_8X4, QSA_HQ_PER_CORE, QSA_D)

    # 2) Shared K & V across ALL 32 rows ONCE
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_nvfp4(x_mixed, wk_c, wks_c, s2_k, out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(S_MAX_8X4, T_8X4, QSA_D)
    v_cur = _mm_nvfp4(x_mixed, wv_c, wvs_c, s2_v, out_dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, QSA_D)

    # 3) Parallel BF16 Indexer Q (Core 0) & K (Core 1) + batched 4-tensor SHARED_OCM exchange
    q_sh = ax.dsl.create_tensor((S_MAX_8X4, T_8X4, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_sp_q_{tag}")
    kv_cur_sh = ax.dsl.create_tensor((2, S_MAX_8X4, T_8X4, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_sp_kv_{tag}")
    iq_sh = ax.dsl.create_tensor((S_MAX_8X4, T_8X4, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_sp_iq_{tag}")
    ik_sh = ax.dsl.create_tensor((S_MAX_8X4, T_8X4, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_sp_ik_{tag}")

    ax.dsl.move(q_rot, r=q_sh[:, :, qh_sl, :])
    if core == 0:
        ax.dsl.move(k_cur.reshape(1, S_MAX_8X4, T_8X4, 1, QSA_D), r=kv_cur_sh[0:1, :, :, 0:1, :])
        wiq = ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx)
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        iq_raw = ax.dsl.matmul(x_mixed, wiq, transposed=True, output_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX_8X4, T_8X4, QSA_IDX_H, QSA_IDX_D)
        ax.dsl.move(iq_rot, r=iq_sh)
    elif core == 1:
        ax.dsl.move(v_cur.reshape(1, S_MAX_8X4, T_8X4, 1, QSA_D), r=kv_cur_sh[1:2, :, :, 0:1, :])
        wik = ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx)
        ik_raw = ax.dsl.matmul(x_mixed, wik, transposed=True, output_dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, QSA_IDX_D)
        ax.dsl.move(ik_raw, r=ik_sh)
    elif core == 2:
        ax.dsl.move(k_cur.reshape(1, S_MAX_8X4, T_8X4, 1, QSA_D), r=kv_cur_sh[0:1, :, :, 1:2, :])
    else:
        ax.dsl.move(v_cur.reshape(1, S_MAX_8X4, T_8X4, 1, QSA_D), r=kv_cur_sh[1:2, :, :, 1:2, :])

    axd.pub(q_sh); axd.pub(kv_cur_sh); axd.pub(iq_sh); axd.pub(ik_sh)
    q_sy = axd.sub(q_sh); kv_sy = axd.sub(kv_cur_sh); iq_sy = axd.sub(iq_sh); ik_sy = axd.sub(ik_sh)

    q_my, k_my, v_my, iq_my, ik_my = [], [], [], [], []
    for pass_i in range(2):
        s = core + pass_i * CORES
        qs = ax.dsl.create_tensor((T_8X4, QSA_HQ, QSA_D), ax.bf16)
        ks = ax.dsl.create_tensor((T_8X4, QSA_HKV, QSA_D), ax.bf16)
        vs = ax.dsl.create_tensor((T_8X4, QSA_HKV, QSA_D), ax.bf16)
        iqs = ax.dsl.create_tensor((T_8X4 * QSA_IDX_H, QSA_IDX_D), ax.bf16)
        iks = ax.dsl.create_tensor((T_8X4, QSA_IDX_D), ax.bf16)
        ax.dsl.move(q_sy[s : s + 1, :, :, :].reshape(T_8X4, QSA_HQ, QSA_D), r=qs)
        ax.dsl.move(kv_sy[0:1, s : s + 1, :, :, :].reshape(T_8X4, QSA_HKV, QSA_D), r=ks)
        ax.dsl.move(kv_sy[1:2, s : s + 1, :, :, :].reshape(T_8X4, QSA_HKV, QSA_D), r=vs)
        ax.dsl.move(iq_sy[s : s + 1, :, :, :].reshape(T_8X4 * QSA_IDX_H, QSA_IDX_D), r=iqs)
        ax.dsl.move(ik_sy[s : s + 1, :, :].reshape(T_8X4, QSA_IDX_D), r=iks)
        q_my.append(qs); k_my.append(ks); v_my.append(vs); iq_my.append(iqs); ik_my.append(iks)

    # 4) Slot-Parallel Attention for slots {core, core+4} (ZERO barriers inside!)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)
    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_tail_out = qsa_tail_rows_out.reshape(S_MAX_8X4 * T_8X4 * QSA_LAYERS * QSA_COMPRESS, QSA_IDX_D)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    bank_blks = QSA_SPARSE_MAX_BLOCKS // CORES  # 16384
    blks_i = ax.dsl.full((1,), ax.int32, bank_blks)
    sent_i = ax.dsl.full((1,), ax.int32, bank_blks)
    tb_sz = QSA_SPARSE_TILE_BLOCKS
    tb_tok = tb_sz * QSA_COMPRESS
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    inv_p2 = ax.dsl.from_numpy(np.array([1.0 / (1 << r) for r in range(T_8X4)], dtype=np.float32).reshape(T_8X4, 1))
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    tri_mask = ax.dsl.from_numpy(np.where(np.arange(T_8X4)[:, None] >= np.arange(T_8X4)[None, :], 0.0, MASK_NEG_INF).astype(np.float32))
    max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
    max_cos = ax.dsl.full((1,), ax.int32, index_cos.shape[1] - 1)

    def _online_merge_t4_12h(q_f, kt, vt, mask_2d, m_cur, l_cur, o_cur):
        k_len = kt.shape[0]
        mask_exp = ax.dsl.expand(mask_2d.reshape(1, T_8X4, k_len), shape=(hq_per_kv, T_8X4, k_len)).reshape(hq_per_kv * T_8X4, k_len)
        sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_f, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    att_my = []

    for pass_i in range(2):
        s = core + pass_i * CORES
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_act = ax.dsl.clip(ax.dsl.sub(active_slots, s_i, output_dtype=ax.int32), min=0, max=1)
        pages_s = pages_ocm[s : s + 1, :].reshape(pages_ocm.shape[1])
        # CRITICAL Flash-Next layer-contiguous layout: layer_pages = pages + qsa_idx * 1024!
        layer_pages_s = ax.dsl.add(pages_s, layer_page_off, output_dtype=ax.int32)
        c0_pos = positions[s : s + 1, 0:1].reshape(1)
        kvl_s = kv_lengths[s : s + 1]
        hist_pages = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
        )
        sparse_sel = ax.dsl.clip(ax.dsl.sub(kvl_s, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
        dense_trips = ax.dsl.mul(s_act, ax.dsl.mul(ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32), hist_pages, output_dtype=ax.int32), output_dtype=ax.int32)
        sparse_act = ax.dsl.mul(s_act, sparse_sel, output_dtype=ax.int32)

        q_h0_f = ax.dsl.transpose(q_my[pass_i][:, 0:hq_per_kv, :], perm=(1, 0, 2)).reshape(hq_per_kv * T_8X4, QSA_D)
        q_h1_f = ax.dsl.transpose(q_my[pass_i][:, hq_per_kv:QSA_HQ, :], perm=(1, 0, 2)).reshape(hq_per_kv * T_8X4, QSA_D)
        iq_s = iq_my[pass_i]

        m0_i = ax.dsl.full((hq_per_kv * T_8X4, 1), ax.fp32, MASK_NEG_INF)
        l0_i = ax.dsl.zeros((hq_per_kv * T_8X4, 1), ax.fp32)
        o0_i = ax.dsl.zeros((hq_per_kv * T_8X4, QSA_D), ax.fp32)
        m1_i = ax.dsl.full((hq_per_kv * T_8X4, 1), ax.fp32, MASK_NEG_INF)
        l1_i = ax.dsl.zeros((hq_per_kv * T_8X4, 1), ax.fp32)
        o1_i = ax.dsl.zeros((hq_per_kv * T_8X4, QSA_D), ax.fp32)

        def _dense_8x4_sp(p_idx, m0, l0, o0, m1, l1, o1):
            phys_slot = ax.dsl.index_select(layer_pages_s, p_idx, dim=0)
            k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            k_pg = ax.dsl.index_select(cache_planes, k_plane, dim=0)
            v_pg = ax.dsl.index_select(cache_planes, v_plane, dim=0)
            pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
            valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
            mask_2d = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32), shape=(T_8X4, QSA_PAGE))
            m0, l0, o0 = _online_merge_t4_12h(q_h0_f, k_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), mask_2d, m0, l0, o0)
            m1, l1, o1 = _online_merge_t4_12h(q_h1_f, k_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), mask_2d, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        # CRITICAL: unroll_factor=1 avoids an AXNN up1214 compiler bug on the odd-trip epilogue
        # (hist_pages = 1, 3, 5, 7 or odd sparse n_btiles) inside nested _run_segment loops.
        qsa_unroll = int(os.environ.get("AXDSL_Q38_V8X4_QSA_UNROLL", "1"))
        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
            _dense_8x4_sp, m0_i, l0_i, o0_i, m1_i, l1_i, o1_i, unroll_factor=qsa_unroll,
        )

        hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, quarter_f, output_dtype=ax.fp32))
        n_wins_act = ax.dsl.mul(
            sparse_act,
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
                                    ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32)),
            output_dtype=ax.int32,
        )
        max_p = ax.dsl.maximum(ax.dsl.sub(hist_pages, one_i, output_dtype=ax.int32), zero_i)
        run_sc = ax.dsl.full((T_8X4, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
        run_id = ax.dsl.zeros((T_8X4, QSA_TOPK_BLOCKS), ax.int32)

        def _win_8x4_sp(w_idx, r_sc, r_id):
            p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
            p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p)
            phys_slots = ax.dsl.index_select(layer_pages_s, p_ids, dim=0)
            k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
            raw_s = ax.dsl.mul(ax.dsl.matmul(iq_s, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
            w_sc = ax.dsl.sum(ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32).reshape(T_8X4, QSA_IDX_H, win_blocks), dim=1, keepdim=False, output_dtype=ax.fp32)
            b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
            b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
            b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks, b_gids, output_dtype=ax.int32), min=0, max=1)
            b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
            w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)
            cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)
            new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
            old_gid = ax.dsl.gather(r_id, ax.dsl.clip(pick, min=0, max=QSA_TOPK_BLOCKS - 1), dim=-1)
            new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), b_base, output_dtype=ax.int32)
            is_new = ax.dsl.clip(ax.dsl.sub(pick, topkm1_i, output_dtype=ax.int32), min=0, max=1)
            new_id = ax.dsl.add(ax.dsl.mul(old_gid, ax.dsl.sub(one_i, is_new, output_dtype=ax.int32), output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
            return new_sc, new_id

        best_sc_all, best_id_all = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_wins_act, one_i,
            _win_8x4_sp, run_sc, run_id, unroll_factor=1,
        )

        n_banks_act = ax.dsl.mul(
            sparse_act,
            ax.dsl.minimum(
                ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_blocks, ax.dsl.full((1,), ax.int32, bank_blks - 1), output_dtype=ax.int32),
                                        ax.dsl.full((1,), ax.fp32, 1.0 / bank_blks), output_dtype=ax.fp32)),
                ax.dsl.full((1,), ax.int32, CORES),
            ),
            output_dtype=ax.int32,
        )

        def _bank_dedup_attend(bk_idx, m0, l0, o0, m1, l1, o1):
            base_i = ax.dsl.mul(bk_idx, blks_i, output_dtype=ax.int32)
            b_bits = ax.dsl.zeros((bank_blks + 1,), ax.fp32)
            for r in range(T_8X4):
                sc_r = best_sc_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
                id_r = best_id_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
                rel_r = ax.dsl.sub(id_r, base_i, output_dtype=ax.int32)
                in_lo = ax.dsl.clip(ax.dsl.add(rel_r, one_i, output_dtype=ax.int32), min=0, max=1)
                in_hi = ax.dsl.clip(ax.dsl.sub(blks_i, rel_r, output_dtype=ax.int32), min=0, max=1)
                v_sc = ax.dsl.cast(ax.dsl.clip(ax.dsl.add(sc_r, thresh_f, output_dtype=ax.fp32), min=0.0, max=1.0), dtype=ax.int32)
                v_i = ax.dsl.mul(ax.dsl.mul(in_lo, in_hi, output_dtype=ax.int32), v_sc, output_dtype=ax.int32)
                idx_r = ax.dsl.add(
                    ax.dsl.mul(ax.dsl.clip(rel_r, min=0, max=bank_blks - 1), v_i, output_dtype=ax.int32),
                    ax.dsl.mul(sent_i, ax.dsl.sub(one_i, v_i, output_dtype=ax.int32), output_dtype=ax.int32),
                    output_dtype=ax.int32,
                )
                w_r = ax.dsl.mul(ax.dsl.cast(v_i, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, float(1 << r)), output_dtype=ax.fp32)
                ax.dsl.index_add(w_r, idx_r, dim=0, r=b_bits)

            real_bits = b_bits[0:bank_blks]
            uniq_loc, n_u = ax.dsl.nonzero(ax.dsl.cast(real_bits, dtype=ax.int32))
            n_u_i = ax.dsl.cast(n_u, dtype=ax.int32)
            u2k_loc = uniq_loc[0:QSA_SPARSE_MAX_UNIQ_8X4]
            u_bk = ax.dsl.add(u2k_loc, base_i, output_dtype=ax.int32)
            b_bk = ax.dsl.index_select(real_bits, ax.dsl.clip(u2k_loc, min=0, max=bank_blks - 1), dim=0)

            n_btiles = ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_u_i, ax.dsl.full((1,), ax.int32, tb_sz - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / tb_sz), output_dtype=ax.fp32))
            max_u = ax.dsl.maximum(ax.dsl.sub(n_u_i, one_i, output_dtype=ax.int32), zero_i)

            def _btile_8x4_sp(bt_idx, tm0, tl0, to0, tm1, tl1, to1):
                u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
                u_in_f = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(n_u_i, u_offs, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32)
                safe_u = ax.dsl.minimum(u_offs, max_u)
                b_ids = ax.dsl.index_select(u_bk, safe_u, dim=0)
                bits_64 = ax.dsl.index_select(b_bk, safe_u, dim=0)

                q0 = ax.dsl.floor(ax.dsl.mul(bits_64.reshape(1, tb_sz), inv_p2, output_dtype=ax.fp32))
                q1 = ax.dsl.floor(ax.dsl.mul(q0, half_f, output_dtype=ax.fp32))
                rm_64 = ax.dsl.mul(ax.dsl.sub(q0, ax.dsl.mul(q1, two_f, output_dtype=ax.fp32), output_dtype=ax.fp32), u_in_f.reshape(1, tb_sz), output_dtype=ax.fp32)
                rm_256 = ax.dsl.expand(rm_64.reshape(T_8X4, tb_sz, 1), shape=(T_8X4, tb_sz, QSA_COMPRESS)).reshape(T_8X4, tb_tok)
                mask_2d = ax.dsl.mul(ax.dsl.sub(one_f, rm_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

                l_pg = ax.dsl.floor(ax.dsl.mul(b_ids, inv_bpg_f, output_dtype=ax.fp32))
                in_pg_b = ax.dsl.sub(b_ids, ax.dsl.mul(l_pg, bpp_i, output_dtype=ax.int32), output_dtype=ax.int32)
                p_slot = ax.dsl.index_select(layer_pages_s, l_pg, dim=0)
                blk_k = ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), in_pg_b, output_dtype=ax.int32)
                blk_v = ax.dsl.add(blk_k, bpp_i, output_dtype=ax.int32)
                k_blk = ax.dsl.index_select(block_cache, blk_k, dim=0)
                v_blk = ax.dsl.index_select(block_cache, blk_v, dim=0)
                tm0, tl0, to0 = _online_merge_t4_12h(q_h0_f, k_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), v_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), mask_2d, tm0, tl0, to0)
                tm1, tl1, to1 = _online_merge_t4_12h(q_h1_f, k_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), v_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), mask_2d, tm1, tl1, to1)
                return tm0, tl0, to0, tm1, tl1, to1

            return ax.dsl.range(
                ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
                _btile_8x4_sp, m0, l0, o0, m1, l1, o1, unroll_factor=qsa_unroll,
            )

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_banks_act, one_i,
            _bank_dedup_attend, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

        def _sparse_tail_8x4_sp(_i, m0, l0, o0, m1, l1, o1):
            tail_start = ax.dsl.mul(hist_blocks, four_i, output_dtype=ax.int32)
            t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
            t_valid = ax.dsl.clip(ax.dsl.sub(c0_pos, t_ids, output_dtype=ax.int32), min=0, max=1)
            safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_pos, one_i, output_dtype=ax.int32), zero_i))
            tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tp_slot = ax.dsl.index_select(layer_pages_s, tl_pg, dim=0)
            tk_r0 = ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tk_r1 = ax.dsl.add(tk_r0, one_i, output_dtype=ax.int32)
            tv_r0 = ax.dsl.add(tk_r0, val_off_i, output_dtype=ax.int32)
            tv_r1 = ax.dsl.add(tk_r1, val_off_i, output_dtype=ax.int32)
            t_mask = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4), shape=(T_8X4, 4))
            m0, l0, o0 = _online_merge_t4_12h(q_h0_f, ax.dsl.index_select(flat_cache, tk_r0, dim=0), ax.dsl.index_select(flat_cache, tv_r0, dim=0), t_mask, m0, l0, o0)
            m1, l1, o1 = _online_merge_t4_12h(q_h1_f, ax.dsl.index_select(flat_cache, tk_r1, dim=0), ax.dsl.index_select(flat_cache, tv_r1, dim=0), t_mask, m1, l1, o1)
            return m0, l0, o0, m1, l1, o1

        m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_act, one_i,
            _sparse_tail_8x4_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
        )

        m0_a, l0_a, o0_a = _online_merge_t4_12h(q_h0_f, k_my[pass_i][:, 0:1, :].reshape(T_8X4, QSA_D), v_my[pass_i][:, 0:1, :].reshape(T_8X4, QSA_D), tri_mask, m0_a, l0_a, o0_a)
        m1_a, l1_a, o1_a = _online_merge_t4_12h(q_h1_f, k_my[pass_i][:, 1:2, :].reshape(T_8X4, QSA_D), v_my[pass_i][:, 1:2, :].reshape(T_8X4, QSA_D), tri_mask, m1_a, l1_a, o1_a)
        out0 = ax.dsl.transpose(ax.dsl.div(o0_a, ax.dsl.maximum(l0_a, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(hq_per_kv, T_8X4, QSA_D), perm=(1, 0, 2))
        out1 = ax.dsl.transpose(ax.dsl.div(o1_a, ax.dsl.maximum(l1_a, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(hq_per_kv, T_8X4, QSA_D), perm=(1, 0, 2))
        att_my.append(ax.dsl.concat(out0, out1, dim=1).reshape(1, T_8X4, QSA_HQ, QSA_D))

    # 5) Same-block att_sh exchange + Column-parallel NVFP4 W_o ([12, 4, 6, 640, 1024] exact dense.bin layout!)
    att_sh = ax.dsl.create_tensor((S_MAX_8X4, T_8X4, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_sp_att_{tag}")
    ax.dsl.move(att_my[0], r=att_sh[core : core + 1, :, :, :])
    ax.dsl.move(att_my[1], r=att_sh[core + CORES : core + CORES + 1, :, :, :])
    att_sy = pub_sub(att_sh)
    att_loc = ax.dsl.create_tensor((S_MAX_8X4, T_8X4, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(att_sy[:, :, qh_sl, :], r=att_loc)

    gated_c = ax.dsl.mul(att_loc.reshape(rows, QSA_HQ_PER_CORE, QSA_D), sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1536)
    g_sh = ax.dsl.create_tensor((rows, 6144), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_g_{tag}")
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

    wo_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_8x4_o_{tag}")
    ax.dsl.move(ax.dsl.cast(wo_acc, dtype=ax.bf16), r=wo_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    wo_sh = pub_sub(wo_sh)
    qsa_out = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(wo_sh, r=qsa_out)

    # 6) 4-Core Parallel Post-Barrier KV Scatter + Indexer Update for slots {core, core+4}
    zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
    tok_r = ax.dsl.from_numpy(np.arange(T_8X4, dtype=np.int32))
    r_base_stride = ax.dsl.full((1,), ax.int32, QSA_LAYERS * QSA_COMPRESS)  # 48
    dep_acc = zero_i

    for pass_i in range(2):
        s = core + pass_i * CORES
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_act = ax.dsl.clip(ax.dsl.sub(active_slots, s_i, output_dtype=ax.int32), min=0, max=1)
        pages_s = pages_ocm[s : s + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_s = ax.dsl.add(pages_s, layer_page_off, output_dtype=ax.int32)
        k_w = ax.dsl.add(k_my[pass_i], zero_gate, output_dtype=ax.bf16)
        v_w = ax.dsl.add(v_my[pass_i], zero_gate, output_dtype=ax.bf16)
        ik_w = ax.dsl.add(ik_my[pass_i], zero_gate, output_dtype=ax.bf16)
        vt_s = verify_rows[s : s + 1]
        cbb_s = cos_block_base[s : s + 1]
        cloc_s = cache_locations[s : s + 1, :].reshape(2)
        icos_s = index_cos[s : s + 1, :, :].reshape(index_cos.shape[1], QSA_ROTARY // 2)
        isin_s = index_sin[s : s + 1, :, :].reshape(index_sin.shape[1], QSA_ROTARY // 2)
        s_tail_base = ax.dsl.full((1,), ax.int32, s * T_8X4 * QSA_LAYERS * QSA_COMPRESS)

        def _post_update_8x4(_i, dep):
            clamped_r = ax.dsl.minimum(tok_r, ax.dsl.maximum(ax.dsl.sub(vt_s, one_i, output_dtype=ax.int32), zero_i))
            k0_s = ax.dsl.index_select(k_w[:, 0:1, :].reshape(T_8X4, QSA_D), clamped_r, dim=0)
            k1_s = ax.dsl.index_select(k_w[:, 1:2, :].reshape(T_8X4, QSA_D), clamped_r, dim=0)
            v0_s = ax.dsl.index_select(v_w[:, 0:1, :].reshape(T_8X4, QSA_D), clamped_r, dim=0)
            v1_s = ax.dsl.index_select(v_w[:, 1:2, :].reshape(T_8X4, QSA_D), clamped_r, dim=0)

            p0 = ax.dsl.minimum(cloc_s[0:1], max_lp)
            off0 = cloc_s[1:2]
            abs_slot = ax.dsl.add(off0, clamped_r, output_dtype=ax.int32)
            p_inc_kv = ax.dsl.floor(ax.dsl.mul(abs_slot, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            in_pg = ax.dsl.sub(abs_slot, ax.dsl.mul(p_inc_kv, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            l_pg_r = ax.dsl.minimum(ax.dsl.add(p0, p_inc_kv, output_dtype=ax.int32), max_lp)
            phys_r = ax.dsl.index_select(layer_pages_s, l_pg_r, dim=0)
            k_idx0 = ax.dsl.add(ax.dsl.mul(phys_r, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(in_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            k_idx1 = ax.dsl.add(k_idx0, one_i, output_dtype=ax.int32)
            v_idx0 = ax.dsl.add(k_idx0, val_off_i, output_dtype=ax.int32)
            v_idx1 = ax.dsl.add(k_idx1, val_off_i, output_dtype=ax.int32)
            ax.dsl.select_scatter(k0_s, k_idx0, dim=0, r=flat_cache)
            ax.dsl.select_scatter(k1_s, k_idx1, dim=0, r=flat_cache)
            ax.dsl.select_scatter(v0_s, v_idx0, dim=0, r=flat_cache)
            ax.dsl.select_scatter(v1_s, v_idx1, dim=0, r=flat_cache)

            slot0 = ax.dsl.index_select(layer_pages_s, p0, dim=0)
            tail_buf = ax.dsl.index_select(qsa_raw_tail, slot0, dim=0).reshape(QSA_COMPRESS, QSA_IDX_D)
            last_bl = None
            for r in range(T_8X4):
                r_i = ax.dsl.full((1,), ax.int32, r)
                abs_off = ax.dsl.add(off0, r_i, output_dtype=ax.int32)
                p_inc = ax.dsl.floor(ax.dsl.mul(abs_off, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
                in_page = ax.dsl.sub(abs_off, ax.dsl.mul(p_inc, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
                blk_in_page = ax.dsl.floor(ax.dsl.mul(in_page, quarter_f, output_dtype=ax.fp32))
                slot_in_blk = ax.dsl.sub(in_page, ax.dsl.mul(blk_in_page, four_i, output_dtype=ax.int32), output_dtype=ax.int32)

                k_r = ik_w[r : r + 1, :]
                diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
                is_hit = ax.dsl.sub(one_i, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
                hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
                keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
                tail_buf = ax.dsl.add(ax.dsl.mul(tail_buf, keep_f, output_dtype=ax.bf16), ax.dsl.mul(k_r, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)

                dst_base = ax.dsl.add(
                    ax.dsl.add(s_tail_base, ax.dsl.mul(r_i, r_base_stride, output_dtype=ax.int32), output_dtype=ax.int32),
                    ax.dsl.mul(qsa_idx, four_i, output_dtype=ax.int32),
                    output_dtype=ax.int32,
                )
                ax.dsl.select_scatter(tail_buf, ax.dsl.add(dst_base, lanes4, output_dtype=ax.int32), dim=0, r=flat_tail_out)

                is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, two_i, output_dtype=ax.int32), min=0, max=1)
                is_valid_r = ax.dsl.clip(ax.dsl.sub(vt_s, r_i, output_dtype=ax.int32), min=0, max=1)
                do_pool_f = ax.dsl.cast(ax.dsl.mul(is_last, is_valid_r, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
                keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

                pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(tail_buf, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter_f, output_dtype=ax.bf16)
                normed = rmsnorm_fp32(pooled, ikn_g, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
                p_cur_r = ax.dsl.add(p0, p_inc, output_dtype=ax.int32)
                g_blk = ax.dsl.add(ax.dsl.mul(p_cur_r, bpp_i, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
                c_slot = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(g_blk, cbb_s, output_dtype=ax.int32), zero_i), max_cos)
                c_row = ax.dsl.index_select(icos_s, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
                s_row = ax.dsl.index_select(isin_s, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
                rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)
                phys_p = ax.dsl.index_select(layer_pages_s, ax.dsl.minimum(p_cur_r, max_lp), dim=0)
                row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp_i, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
                old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
                blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
                ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)
                last_bl = blended

            return (ax.dsl.add(dep, ax.dsl.mul(ax.dsl.cast(last_bl[0:1, 0:1].reshape(1), dtype=ax.int32), zero_i, output_dtype=ax.int32), output_dtype=ax.int32),)

        (dep_acc,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, s_act, one_i,
            _post_update_8x4, dep_acc, unroll_factor=1,
        )

    dep_zero_bf16 = ax.dsl.cast(ax.dsl.mul(dep_acc, zero_i, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
    return ax.dsl.add(qsa_out, dep_zero_bf16, output_dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 4. Lossless 2-Expert Zero-Spill Pipelined EP-4 MoE for Verify 8x4 (explicit row_active_i [32]!)
# ---------------------------------------------------------------------------

def moe_8x4_layer(
    x_mixed,          # [32, 2560] BF16 OCM
    bank_idx,         # [1] INT32 (0..35 for GDN, 0..11 for QSA)
    seg_blk_idx,      # [1] INT32 (0..3 within current expert segment)
    row_active_i,     # [32] INT32 OCM: 1 iff (s < active_slots) & (r < verify_rows[s])
    w_route, w_route_s, w_route_s2,
    w_sh_gate,
    w_sh_gp, w_sh_gp_s, s2_sh_gp,
    w_sh_up, w_sh_up_s, s2_sh_up,
    w_sh_dn, w_sh_dn_s, s2_sh_dn,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core, tag,
):
    """EP-4 MoE across 32 rows (512 experts, top-10, zero-spill 2-expert software pipeline)."""
    rows = ROWS_8X4
    e_per_core = MOE_EXPERTS // CORES  # 128
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))  # 160
    h_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)  # 640

    wr_c = ld_dyn0(w_route[:, e_sl, :], bank_idx)
    wrs_c = ld_dyn0(w_route_s[:, e_sl, :], bank_idx).reshape(1, e_per_core)
    wrs2 = ld_dyn0(w_route_s2, bank_idx)
    sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], bank_idx)
    sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], bank_idx)
    sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], bank_idx)
    sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], bank_idx)
    r_sc = ax.dsl.mul(wrs_c, wrs2, output_dtype=ax.fp32)
    r_loc = ax.dsl.mul(ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32), r_sc, output_dtype=ax.fp32)

    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_nvfp4(x_mixed, sh_gp_w, sh_gp_s, s2_sh_gp, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_nvfp4(x_mixed, sh_up_w, sh_up_s, s2_sh_up, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    r_sh = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_8x4_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_8x4_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], bank_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], bank_idx)
    sh_g_w = ld_dyn0(w_sh_gate, bank_idx)
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    sh_out_c = _mm_nvfp4(sh_act_full, sh_dn_w, sh_dn_s, s2_sh_dn, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)
    z_slice = ax.dsl.zeros((rows, HIDDEN_PER_CORE), ax.fp32)
    acc_init = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)

    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    top_w_m = ax.dsl.mul(top_w, ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1), output_dtype=ax.fp32)

    t_i = ax.dsl.full((1,), ax.int32, rows)
    top_id_t = ax.dsl.transpose(top_id, perm=(1, 0))   # [10, 32] INT32
    top_w_t = ax.dsl.transpose(top_w_m, perm=(1, 0))   # [10, 32] FP32
    w_table = ax.dsl.zeros((MOE_EXPERTS, rows), ax.fp32)
    pres_i32 = ax.dsl.zeros((MOE_EXPERTS, rows), ax.int32)
    w_flat = w_table.reshape(MOE_EXPERTS * rows)
    p_flat = pres_i32.reshape(MOE_EXPERTS * rows)
    for k in range(MOE_TOPK):
        ek = top_id_t[k : k + 1, :].reshape(rows)
        wk = top_w_t[k : k + 1, :].reshape(rows)
        lin_k = ax.dsl.add(ax.dsl.mul(ek, t_i, output_dtype=ax.int32), row_idx_v, output_dtype=ax.int32)
        ax.dsl.scatter(wk, lin_k, dim=0, r=w_flat)
        ax.dsl.scatter(row_active_i, lin_k, dim=0, r=p_flat)
    e_counts = ax.dsl.sum(pres_i32, dim=1, keepdim=False, output_dtype=ax.int32)
    active_ids, active_cnt = ax.dsl.nonzero(e_counts)
    active_cnt_i = ax.dsl.cast(active_cnt, dtype=ax.int32)

    n_seg_e = w_exp_gu.shape[0] * MOE_EXPERTS
    n_lay_e = w_exp_gu_s.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_seg_e, 2 * MOE_INTER, HIDDEN)
    dn_flat = w_exp_dn.reshape(n_seg_e, HIDDEN, MOE_INTER)
    gus_flat = w_exp_gu_s.reshape(n_lay_e, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_lay_e, 2)
    dns_flat = w_exp_dn_s.reshape(n_lay_e, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_lay_e, 1)

    e_stride = ax.dsl.full((1,), ax.int32, MOE_EXPERTS)
    seg_base = ax.dsl.mul(seg_blk_idx, e_stride, output_dtype=ax.int32)
    lay_base = ax.dsl.mul(bank_idx, e_stride, output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    eight_i = ax.dsl.full((1,), ax.int32, 2 * CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    core_plus4_i = ax.dsl.full((1,), ax.int32, core + CORES)
    core_trips = ax.dsl.maximum(
        ax.dsl.floor(ax.dsl.mul(ax.dsl.add(active_cnt_i, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)),
        zero_i,
    )
    n_pairs = ax.dsl.floor(ax.dsl.mul(core_trips, ax.dsl.full((1,), ax.fp32, 0.5), output_dtype=ax.fp32))
    rem_trips = ax.dsl.sub(core_trips, ax.dsl.mul(n_pairs, two_i, output_dtype=ax.int32), output_dtype=ax.int32)

    def _ep4_pair_body(p_idx, acc_cur):
        base_u = ax.dsl.mul(p_idx, eight_i, output_dtype=ax.int32)
        u0 = ax.dsl.add(base_u, core_i, output_dtype=ax.int32)
        u1 = ax.dsl.add(base_u, core_plus4_i, output_dtype=ax.int32)
        e0 = ax.dsl.index_select(active_ids, u0, dim=0)
        e1 = ax.dsl.index_select(active_ids, u1, dim=0)
        se0 = ax.dsl.add(seg_base, e0, output_dtype=ax.int32)
        le0 = ax.dsl.add(lay_base, e0, output_dtype=ax.int32)
        se1 = ax.dsl.add(seg_base, e1, output_dtype=ax.int32)
        le1 = ax.dsl.add(lay_base, e1, output_dtype=ax.int32)

        w_gu0 = ax.dsl.index_select(gu_flat, se0, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu0 = ax.dsl.index_select(gus_flat, le0, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu0 = ax.dsl.index_select(gus2_flat, le0, dim=0).reshape(2)
        w_dn0 = ax.dsl.index_select(dn_flat, se0, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn0 = ax.dsl.index_select(dns_flat, le0, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn0 = ax.dsl.index_select(dns2_flat, le0, dim=0).reshape(1)
        rw0 = ax.dsl.index_select(w_table, e0, dim=0).reshape(rows, 1)

        gu_raw0 = _mm_nvfp4(x_mixed, w_gu0, s_gu0, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
        g_val0 = ax.dsl.mul(gu_raw0[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu0[0:1], output_dtype=ax.bf16)
        u_val0 = ax.dsl.mul(gu_raw0[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu0[1:2], output_dtype=ax.bf16)
        act0 = ax.dsl.mul(ax.dsl.silu(g_val0, output_dtype=ax.bf16), u_val0, output_dtype=ax.bf16)

        w_gu1 = ax.dsl.index_select(gu_flat, se1, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu1 = ax.dsl.index_select(gus_flat, le1, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu1 = ax.dsl.index_select(gus2_flat, le1, dim=0).reshape(2)

        dn_val0 = _mm_nvfp4(act0, w_dn0, s_dn0, s2_dn0, out_dtype=ax.fp32)
        acc0 = ax.dsl.add(acc_cur, ax.dsl.mul(dn_val0, rw0, output_dtype=ax.fp32), output_dtype=ax.fp32)

        w_dn1 = ax.dsl.index_select(dn_flat, se1, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn1 = ax.dsl.index_select(dns_flat, le1, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn1 = ax.dsl.index_select(dns2_flat, le1, dim=0).reshape(1)
        rw1 = ax.dsl.index_select(w_table, e1, dim=0).reshape(rows, 1)

        gu_raw1 = _mm_nvfp4(x_mixed, w_gu1, s_gu1, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
        g_val1 = ax.dsl.mul(gu_raw1[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu1[0:1], output_dtype=ax.bf16)
        u_val1 = ax.dsl.mul(gu_raw1[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu1[1:2], output_dtype=ax.bf16)
        act1 = ax.dsl.mul(ax.dsl.silu(g_val1, output_dtype=ax.bf16), u_val1, output_dtype=ax.bf16)
        dn_val1 = _mm_nvfp4(act1, w_dn1, s_dn1, s2_dn1, out_dtype=ax.fp32)
        return (ax.dsl.add(acc0, ax.dsl.mul(dn_val1, rw1, output_dtype=ax.fp32), output_dtype=ax.fp32),)

    def _ep4_tail_body(_t_idx, acc_cur):
        u_idx = ax.dsl.add(ax.dsl.mul(n_pairs, eight_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
        e_id = ax.dsl.index_select(active_ids, u_idx, dim=0)
        se_id = ax.dsl.add(seg_base, e_id, output_dtype=ax.int32)
        le_id = ax.dsl.add(lay_base, e_id, output_dtype=ax.int32)

        w_gu = ax.dsl.index_select(gu_flat, se_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
        w_dn = ax.dsl.index_select(dn_flat, se_id, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)
        rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)

        gu_raw = _mm_nvfp4(x_mixed, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
        g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
        u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
        act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
        dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
        return (ax.dsl.add(acc_cur, ax.dsl.mul(dn_val, rw_e, output_dtype=ax.fp32), output_dtype=ax.fp32),)

    (acc_p,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, n_pairs, one_i, _ep4_pair_body, acc_init, unroll_factor=1)
    (acc_c,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, rem_trips, one_i, _ep4_tail_body, acc_p, unroll_factor=1)

    out_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_8x4_out_{tag}")
    ax.dsl.move(acc_c.reshape(1, rows, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)
