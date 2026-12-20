"""4-core AX-DSL multi-slot building blocks for Qwen4-35B-A3B Batched Verify 4x8 (S=1..4 x T=8 = 32 rows) on AX8860P.

Drop-in compatible with qwen4exp-banks.bin, qwen4exp-gdn-nvfp4.bin, dflash2-npu-banks.bin,
and llama.cpp-axera's contiguous multi-slot CMM pools:
  - gdn_state_pool:  [8, 30, 32, 128, 128] FP32
  - gdn_conv_pool:   [8, 30, 3, 8192] BF16
  - ple_state_pool:  [8, 9, 8192] BF16 (READ-ONLY!)
  - delta_k_pool:    [16, 30, 32, 8, 128] BF16 (8 slots x 2 double-buffers!)
  - delta_u_pool:    [16, 30, 32, 8, 128] FP32
  - delta_g_pool:    [16, 30, 32, 8] FP32
  - delta_conv_pool: [16, 30, 8, 8192] BF16
  - qsa_cache / qsa_index_cache / qsa_raw_tail (unified global page pool!)

All Dense projections (HC, PLE, GDN QKVZ/ab/O, QSA QGKV/idx/O, MoE Router/Shared,
5-layer DFlash2 fc tap, Final HC, Streaming NVFP4 LM Head/Argmax) run ONCE across all
32 rows, while MoE experts are globally deduplicated across all active rows via exact
per-row [32] active masking, and per-slot stateful ops loop dynamically over active_slots (1..4).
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
    QSA_SPARSE_MAX_BLOCKS,
    QSA_SPARSE_MAX_UNIQ,
    QSA_SPARSE_TILE_BLOCKS,
    QSA_TOPK_BLOCKS,
    T,
    _depthwise_conv4_silu_local,
    _mm_mxfp8,
    _mm_nvfp4,
    apply_partial_rope_neox,
    hc_read_bp,
    hc_read_bp_prefetch,
    hc_write_bp,
    l2norm_lastdim,
    ld_dyn0,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
    streaming_lm_head_argmax,
    sync_before_cf,
)

S_MAX = 4
MAX_SLOTS = 8
ROWS_4X8 = S_MAX * T  # 32


# ---------------------------------------------------------------------------
# 1. Batched-Projection + Multi-Slot Read-Only PLE 4x8 (Layer 1)
# ---------------------------------------------------------------------------

def ple_4x8_bp(
    x_branch,         # [32, 2048] FP32 core-private OCM
    ple_embd,         # [4, 8, 2048] BF16 DDR
    active_slots,     # [1] INT32 OCM (1..4)
    slot_ids,         # [4] INT32 OCM (0..7)
    state_active_f,   # [4] FP32 OCM
    ple_key, ple_key_s,
    ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv,
    ple_conv,
    ple_state_pool,   # [8, 9, 8192] BF16 DDR (READ-ONLY! Host commits accepted rows!)
    ple_norm_out,     # [4, 8, 8192] BF16 DDR output
    core,
):
    """Branch-Parallel PLE for S=1..4 slots x T=8 rows (reads PLE weights ONCE across 32 rows)."""
    rows = ROWS_4X8
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    v_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))  # [32, 2048] BF16

    wv_c = ax.dsl.load(ple_value[v_sl, :])
    wvs_c = ax.dsl.load(ple_value_s[v_sl, :])
    val_c = _mm_mxfp8(emb, wv_c, wvs_c, out_dtype=ax.bf16)  # [32, 512]
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_4x8_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, v_sl])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    half = HIDDEN // 2
    k_tiles = []
    for t in range(2):
        ksl = slice(core * HIDDEN + t * half, core * HIDDEN + (t + 1) * half)
        k_tiles.append(_mm_mxfp8(emb, ax.dsl.load(ple_key[ksl, :]), ax.dsl.load(ple_key_s[ksl, :]), out_dtype=ax.bf16))
    key_c = ax.dsl.concat(k_tiles[0], k_tiles[1], dim=-1)  # [32, 2048] BF16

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

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)  # [32, 2048] BF16
    ax.dsl.store(normed_c.reshape(S_MAX, T, HIDDEN), r=ple_norm_out[:, :, col_sl])

    # Per-slot dilated causal conv1d (kern=4, dil=3, hist=9 -> taps at 0, 3, 6, 9)
    wc_t = ax.dsl.transpose(ax.dsl.load(ple_conv[col_sl, 0:1, :].reshape(HIDDEN, PLE_KERN)), perm=(1, 0))
    ple_2d_c = ple_state_pool.reshape(MAX_SLOTS * PLE_HIST, HC_BRANCHES * HIDDEN)[:, col_sl]
    normed_4s = normed_c.reshape(S_MAX, T, HIDDEN)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    nine_i = ax.dsl.full((1,), ax.int32, PLE_HIST)
    offs9 = ax.dsl.from_numpy(np.arange(PLE_HIST, dtype=np.int32))
    conv_init = ax.dsl.zeros((S_MAX, T * HIDDEN), ax.bf16)

    def _ple_slot_body(s_idx, conv_acc_all):
        sid = ax.dsl.index_select(slot_ids, s_idx, dim=0)
        sa_s = ax.dsl.cast(ax.dsl.index_select(state_active_f, s_idx, dim=0), dtype=ax.bf16).reshape(1, 1)
        r_idx = ax.dsl.add(ax.dsl.mul(sid, nine_i, output_dtype=ax.int32), offs9, output_dtype=ax.int32)
        hist_c = ax.dsl.mul(ax.dsl.index_select(ple_2d_c, r_idx, dim=0), sa_s, output_dtype=ax.bf16)  # [9, 2048]
        norm_s = ax.dsl.index_select(normed_4s, s_idx, dim=0).reshape(T, HIDDEN)
        padded = ax.dsl.concat(hist_c, norm_s, dim=0)  # [17, 2048]
        acc = ax.dsl.zeros((T, HIDDEN), ax.fp32)
        for k in range(PLE_KERN):
            start = k * PLE_DIL
            acc = ax.dsl.add(acc, ax.dsl.mul(padded[start : start + T, :], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        c_out = ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16).reshape(1, T * HIDDEN)
        ax.dsl.select_scatter(c_out, s_idx, dim=0, r=conv_acc_all)
        return (conv_acc_all,)

    (conv_4s,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _ple_slot_body, conv_init, unroll_factor=1,
    )
    conv_out = conv_4s.reshape(rows, HIDDEN)
    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Batched-Projection + Multi-Slot Rank-1 Delta + WY-Chunked GDN 4x8
# ---------------------------------------------------------------------------

def gdn_4x8_layer(
    x_mixed,          # [32, 2048] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..29)
    active_slots,     # [1] INT32 OCM (1..4)
    slot_ids,         # [4] INT32 OCM (0..7)
    nprev_i,          # [4] INT32 OCM (0..8 per slot)
    state_active_f,   # [4] FP32 OCM (0.0 or 1.0 per slot)
    prev_delta_idx,   # [4] INT32 OCM (sid*2 + prev_buf in 0..15)
    out_delta_idx,    # [4] INT32 OCM (sid*2 + out_buf in 0..15)
    # Persistent pools (mutated in-place!)
    gdn_state_pool,   # [8, 30, 32, 128, 128] FP32 DDR
    gdn_conv_pool,    # [8, 30, 3, 8192] BF16 DDR
    delta_k_pool,     # [16, 30, 32, 8, 128] BF16 DDR
    delta_u_pool,     # [16, 30, 32, 8, 128] FP32 DDR
    delta_g_pool,     # [16, 30, 32, 8] FP32 DDR
    delta_conv_pool,  # [16, 30, 8, 8192] BF16 DDR
    # Layer weight banks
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
    """Shared NVFP4 QKVZ/ab/W_o across 32 rows + per-slot FP32 delta-replay & 8-step WY GDN."""
    rows = ROWS_4X8
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1024, (core + 1) * 1024)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(2048 + core * 512, 2048 + (core + 1) * 512)
    cv_sl = slice(4096 + core * 1024, 4096 + (core + 1) * 1024)

    # 1) Shared NVFP4/BF16 Projections across ALL 32 rows ONCE (consume prefetched w_v/w_z if supplied!)
    if prefetched is not None:
        wv_c, wvs_c, wvs2, wz_c, wzs_c, wzs2 = prefetched
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16).reshape(S_MAX, T, 1024)
        z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)  # [32, 1024]
    else:
        v_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_v[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s2, gdn_idx), out_dtype=ax.bf16).reshape(S_MAX, T, 1024)
        z_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_z[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s2, gdn_idx), out_dtype=ax.bf16)  # [32, 1024]
    q_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_q[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s2, gdn_idx), out_dtype=ax.bf16).reshape(S_MAX, T, 512)
    k_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_k[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s2, gdn_idx), out_dtype=ax.bf16).reshape(S_MAX, T, 512)
    a_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_a[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32).reshape(S_MAX, T, GDN_HV_PER_CORE)
    b_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_b[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32).reshape(S_MAX, T, GDN_HV_PER_CORE)

    # Load layer's small conv weights & decay params ONCE into OCM
    wqc_c = ld_dyn0(w_q_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wkc_c = ld_dyn0(w_k_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wvc_c = ld_dyn0(w_v_conv[:, v_sl, 0:1, :], gdn_idx).reshape(1024, 4)
    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)
    dtb_c = ld_dyn0(dt_bias[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)

    # Flat views into persistent pools
    gdn_state_2d = gdn_state_pool.reshape(MAX_SLOTS * GDN_LAYERS * GDN_HV, GDN_D * GDN_D)
    gdn_conv_2d = gdn_conv_pool.reshape(MAX_SLOTS * GDN_LAYERS * 3, GDN_CONV_WIDTH)
    gdn_conv_q, gdn_conv_k, gdn_conv_v = gdn_conv_2d[:, cq_sl], gdn_conv_2d[:, ck_sl], gdn_conv_2d[:, cv_sl]

    n_db = MAX_SLOTS * 2
    dconv_2d = delta_conv_pool.reshape(n_db * GDN_LAYERS * T, GDN_CONV_WIDTH)
    dconv_q, dconv_k, dconv_v = dconv_2d[:, cq_sl], dconv_2d[:, ck_sl], dconv_2d[:, cv_sl]
    dk_2d = delta_k_pool.reshape(n_db * GDN_LAYERS * GDN_HV, T * GDN_D)
    du_2d = delta_u_pool.reshape(n_db * GDN_LAYERS * GDN_HV, T * GDN_D)
    dg_2d = delta_g_pool.reshape(n_db * GDN_LAYERS * GDN_HV, T)

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    t_i = ax.dsl.full((1,), ax.int32, T)
    ngdn_i = ax.dsl.full((1,), ax.int32, GDN_LAYERS)
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    offs_t = ax.dsl.from_numpy(np.arange(T, dtype=np.int32))
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))

    o_init = ax.dsl.zeros((S_MAX, T * GDN_HV_PER_CORE * GDN_D), ax.fp32)

    # 2) Per-slot Pure-FP32 Rank-1 Delta Prologue + WY-Chunked 8-Token Recurrence (ZERO cross-core sync!)
    def _gdn_4x8_slot_body(s_idx, o_acc):
        sid = ax.dsl.index_select(slot_ids, s_idx, dim=0)
        np_s = ax.dsl.index_select(nprev_i, s_idx, dim=0)
        sa_s = ax.dsl.index_select(state_active_f, s_idx, dim=0)
        sa_bf16 = ax.dsl.cast(sa_s, dtype=ax.bf16)
        pd_s = ax.dsl.index_select(prev_delta_idx, s_idx, dim=0)
        od_s = ax.dsl.index_select(out_delta_idx, s_idx, dim=0)

        sg_id = ax.dsl.add(ax.dsl.mul(sid, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
        pg_id = ax.dsl.add(ax.dsl.mul(pd_s, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)
        og_id = ax.dsl.add(ax.dsl.mul(od_s, ngdn_i, output_dtype=ax.int32), gdn_idx, output_dtype=ax.int32)

        # Issue 512 KB FP32 gdn_state load FIRST so it overlaps conv & L2Norm compute!
        state_r_idx = ax.dsl.add(ax.dsl.mul(sg_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        pdel_r_idx = ax.dsl.add(ax.dsl.mul(pg_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        odel_r_idx = ax.dsl.add(ax.dsl.mul(og_id, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
        s0_raw = ax.dsl.index_select(gdn_state_2d, state_r_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)

        # Conv prologue commit + 4-tap depthwise conv + SiLU
        conv_r_idx = ax.dsl.add(ax.dsl.mul(sg_id, three_i, output_dtype=ax.int32), offs3, output_dtype=ax.int32)
        pconv_r_idx = ax.dsl.add(ax.dsl.mul(pg_id, t_i, output_dtype=ax.int32), offs_t, output_dtype=ax.int32)
        oconv_r_idx = ax.dsl.add(ax.dsl.mul(og_id, t_i, output_dtype=ax.int32), offs_t, output_dtype=ax.int32)

        old_q_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_q, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)
        old_k_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_k, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)
        old_v_h = ax.dsl.mul(ax.dsl.index_select(gdn_conv_v, conv_r_idx, dim=0), sa_bf16, output_dtype=ax.bf16)

        prev_q_c = ax.dsl.index_select(dconv_q, pconv_r_idx, dim=0)
        prev_k_c = ax.dsl.index_select(dconv_k, pconv_r_idx, dim=0)
        prev_v_c = ax.dsl.index_select(dconv_v, pconv_r_idx, dim=0)

        qr_s = ax.dsl.index_select(q_raw, s_idx, dim=0).reshape(T, 512)
        kr_s = ax.dsl.index_select(k_raw, s_idx, dim=0).reshape(T, 512)
        vr_s = ax.dsl.index_select(v_raw, s_idx, dim=0).reshape(T, 1024)

        q_conv, comm_q_h = _depthwise_conv4_silu_local(qr_s, prev_q_c, old_q_h, wqc_c, np_s, rows=T)
        k_conv, comm_k_h = _depthwise_conv4_silu_local(kr_s, prev_k_c, old_k_h, wkc_c, np_s, rows=T)
        v_conv, comm_v_h = _depthwise_conv4_silu_local(vr_s, prev_v_c, old_v_h, wvc_c, np_s, rows=T)

        ax.dsl.select_scatter(comm_q_h, conv_r_idx, dim=0, r=gdn_conv_q)
        ax.dsl.select_scatter(comm_k_h, conv_r_idx, dim=0, r=gdn_conv_k)
        ax.dsl.select_scatter(comm_v_h, conv_r_idx, dim=0, r=gdn_conv_v)
        ax.dsl.select_scatter(qr_s, oconv_r_idx, dim=0, r=dconv_q)
        ax.dsl.select_scatter(kr_s, oconv_r_idx, dim=0, r=dconv_k)
        ax.dsl.select_scatter(vr_s, oconv_r_idx, dim=0, r=dconv_v)

        # L2Norm Q & K + repeat 4 -> 8 heads
        q_4 = l2norm_lastdim(q_conv.reshape(T, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
        k_4 = l2norm_lastdim(k_conv.reshape(T, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
        q_h = ax.dsl.transpose(ax.dsl.expand(q_4.reshape(T, GDN_HK_PER_CORE, 1, GDN_D), shape=(T, GDN_HK_PER_CORE, 2, GDN_D)).reshape(T, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))
        k_h = ax.dsl.transpose(ax.dsl.expand(k_4.reshape(T, GDN_HK_PER_CORE, 1, GDN_D), shape=(T, GDN_HK_PER_CORE, 2, GDN_D)).reshape(T, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))
        v_h = ax.dsl.transpose(v_conv.reshape(T, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))

        a_ht = ax.dsl.transpose(ax.dsl.index_select(a_raw, s_idx, dim=0).reshape(T, GDN_HV_PER_CORE), perm=(1, 0))
        b_ht = ax.dsl.transpose(ax.dsl.index_select(b_raw, s_idx, dim=0).reshape(T, GDN_HV_PER_CORE), perm=(1, 0))
        g_ht = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_ht, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
        beta_ht = sigmoid_exp(b_ht, dtype=ax.fp32)

        # Pure-FP32 Rank-1 Delta Prologue (consume early-loaded s0_raw!)
        s0 = ax.dsl.mul(s0_raw, sa_s, output_dtype=ax.fp32)
        pk_c = ax.dsl.index_select(dk_2d, pdel_r_idx, dim=0).reshape(GDN_HV_PER_CORE, T, GDN_D)
        pu_c = ax.dsl.index_select(du_2d, pdel_r_idx, dim=0).reshape(GDN_HV_PER_CORE, T, GDN_D)
        pg_c = ax.dsl.index_select(dg_2d, pdel_r_idx, dim=0)  # [8, 8] FP32

        m_prev = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(np_s, offs_t, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32).reshape(1, T)
        pg_m = ax.dsl.mul(pg_c, m_prev, output_dtype=ax.fp32)
        g_prev_cols = []
        acc_p = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
        for j in range(T):
            acc_p = ax.dsl.add(acc_p, pg_m[:, j : j + 1], output_dtype=ax.fp32)
            g_prev_cols.append(acc_p)
        g_prev_tot = acc_p

        s_comm = ax.dsl.mul(s0, ax.dsl.exp(g_prev_tot, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1), output_dtype=ax.fp32)
        suf_list = []
        for j in range(T):
            suf_list.append(ax.dsl.mul(m_prev[:, j : j + 1], ax.dsl.exp(ax.dsl.sub(g_prev_tot, g_prev_cols[j], output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32))
        suf_all = ax.dsl.concat(*suf_list, dim=-1).reshape(GDN_HV_PER_CORE, T, 1)
        u_w_bf16 = ax.dsl.mul(pu_c, suf_all, output_dtype=ax.bf16)
        delta_s = ax.dsl.matmul(ax.dsl.transpose(pk_c, perm=(0, 2, 1)), u_w_bf16, output_dtype=ax.fp32)
        s_comm = ax.dsl.add(s_comm, delta_s, output_dtype=ax.fp32)
        ax.dsl.select_scatter(s_comm.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), state_r_idx, dim=0, r=gdn_state_2d)

        # Pure-FP32 WY-Chunked 8-Token Recurrence (100% identical to gdn_verify8_layer!)
        s_bf16 = ax.dsl.cast(s_comm, dtype=ax.bf16)
        ks_all = ax.dsl.matmul(k_h, s_bf16, output_dtype=ax.fp32)
        qs_all = ax.dsl.matmul(q_h, s_bf16, output_dtype=ax.fp32)
        kk_all = ax.dsl.matmul(k_h, k_h, transposed=True, output_dtype=ax.fp32)
        qk_all = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)

        g_cur = []
        acc_c = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
        for t in range(T):
            acc_c = ax.dsl.add(acc_c, g_ht[:, t : t + 1], output_dtype=ax.fp32)
            g_cur.append(acc_c)

        u_list, o_list = [], []
        for t in range(T):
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
        ax.dsl.select_scatter(k_h.reshape(GDN_HV_PER_CORE, T * GDN_D), odel_r_idx, dim=0, r=dk_2d)
        ax.dsl.select_scatter(u_all.reshape(GDN_HV_PER_CORE, T * GDN_D), odel_r_idx, dim=0, r=du_2d)
        ax.dsl.select_scatter(g_ht, odel_r_idx, dim=0, r=dg_2d)

        o_th = ax.dsl.transpose(ax.dsl.concat(*o_list, dim=1), perm=(1, 0, 2)).reshape(1, T * GDN_HV_PER_CORE * GDN_D)
        ax.dsl.select_scatter(o_th, s_idx, dim=0, r=o_acc)
        return (o_acc,)

    (o_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots, one_i,
        _gdn_4x8_slot_body, o_init, unroll_factor=1,
    )

    # 3) Shared Gated Output RMSNorm + Single-DMA Row-parallel NVFP4 W_o across ALL 32 rows ONCE!
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 64, (core + 1) * 64)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_single = os.environ.get("AXDSL_4X8_WO_SINGLE", "1") != "0"
    if wo_single:
        wo_full = ld_dyn0(w_o[:, :, wo_ic_sl], gdn_idx)
        wos_full = ld_dyn0(w_o_s[:, :, wos_ic_sl], gdn_idx)

    o_th_all = o_flat.reshape(rows, GDN_HV_PER_CORE, GDN_D)
    on_w = ld_dyn0(o_norm, gdn_idx).reshape(1, 1, GDN_D)
    o_normed = rmsnorm_fp32(o_th_all, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1024)

    if wo_single:
        wo_c = _mm_nvfp4(o_gated, wo_full, wos_full, wos2, out_dtype=ax.fp32)
    else:
        wo_tiles = []
        for t_oc in range(2):
            oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
            wo_tiles.append(_mm_nvfp4(o_gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], gdn_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], gdn_idx), wos2, out_dtype=ax.fp32))
        wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)  # [32, 2048] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn_4x8_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 3. Batched-Projection + Multi-Slot Causal QSA 4x8 (Dense <=2048 + Exact 256K Sparse >2048)
# ---------------------------------------------------------------------------

def _qsa_index_update_4x8_core0(
    index_k_raw,       # [4, 8, 128] BF16 OCM
    qsa_index_cache,   # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,      # [P_max, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out, # [4, 8, 10, 4, 128] BF16 DDR
    pages_ocm,         # [4, 1024] INT32 OCM
    cache_locations,   # [4, 2] INT32 OCM
    index_cos,         # [4, 4, 32] BF16 OCM
    index_sin,         # [4, 4, 32] BF16 OCM
    cos_block_base,    # [4] INT32 OCM
    index_k_gain,      # [1, 128] FP32 OCM
    qsa_idx,           # [1] INT32 OCM
    active_slots,      # [1] INT32 OCM (1..4)
    verify_rows,       # [4] INT32 OCM (1..8 per slot)
):
    """Static-unrolled Core-0 indexer update (ZERO ax.dsl.range inside `if core == 0:`!)."""
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    ten = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    page_sz = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    bpp = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
    max_cos = ax.dsl.full((1,), ax.int32, index_cos.shape[1] - 1)
    quarter = ax.dsl.full((1,), ax.fp32, 0.25)
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    r_base_stride = ax.dsl.full((1,), ax.int32, QSA_LAYERS * QSA_COMPRESS)
    s_base_stride = ax.dsl.full((1,), ax.int32, T * QSA_LAYERS * QSA_COMPRESS)

    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_tail_out = qsa_tail_rows_out.reshape(S_MAX * T * QSA_LAYERS * QSA_COMPRESS, QSA_IDX_D)

    for s in range(S_MAX):
        s_i = ax.dsl.full((1,), ax.int32, s)
        s_active = ax.dsl.clip(ax.dsl.sub(active_slots, s_i, output_dtype=ax.int32), min=0, max=1)
        vt_s = verify_rows[s : s + 1]
        cbb_s = cos_block_base[s : s + 1]
        cloc_s = cache_locations[s : s + 1, :].reshape(2)
        p0 = ax.dsl.minimum(cloc_s[0:1], max_lp)
        off0 = cloc_s[1:2]
        pages_s = pages_ocm[s : s + 1, :].reshape(pages_ocm.shape[1])
        layer_pages_s = ax.dsl.add(ax.dsl.mul(pages_s, ten, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
        icos_s = index_cos[s : s + 1, :, :].reshape(index_cos.shape[1], QSA_ROTARY // 2)
        isin_s = index_sin[s : s + 1, :, :].reshape(index_sin.shape[1], QSA_ROTARY // 2)
        ik_s = index_k_raw[s : s + 1, :, :].reshape(T, QSA_IDX_D)

        slot0 = ax.dsl.index_select(layer_pages_s, p0, dim=0)
        tail_buf = ax.dsl.index_select(qsa_raw_tail, slot0, dim=0).reshape(QSA_COMPRESS, QSA_IDX_D)
        s_tail_base = ax.dsl.mul(s_i, s_base_stride, output_dtype=ax.int32)

        for r in range(T):
            r_i = ax.dsl.full((1,), ax.int32, r)
            abs_off = ax.dsl.add(off0, r_i, output_dtype=ax.int32)
            p_inc = ax.dsl.floor(ax.dsl.mul(abs_off, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            in_page = ax.dsl.sub(abs_off, ax.dsl.mul(p_inc, page_sz, output_dtype=ax.int32), output_dtype=ax.int32)
            blk_in_page = ax.dsl.floor(ax.dsl.mul(in_page, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
            slot_in_blk = ax.dsl.sub(in_page, ax.dsl.mul(blk_in_page, four, output_dtype=ax.int32), output_dtype=ax.int32)

            k_r = ik_s[r : r + 1, :]
            diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
            is_hit = ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
            hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
            keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
            tail_buf = ax.dsl.add(ax.dsl.mul(tail_buf, keep_f, output_dtype=ax.bf16), ax.dsl.mul(k_r, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)

            dst_base = ax.dsl.add(
                ax.dsl.add(s_tail_base, ax.dsl.mul(r_i, r_base_stride, output_dtype=ax.int32), output_dtype=ax.int32),
                ax.dsl.mul(qsa_idx, four, output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            ax.dsl.select_scatter(tail_buf, ax.dsl.add(dst_base, lanes4, output_dtype=ax.int32), dim=0, r=flat_tail_out)

            is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, ax.dsl.full((1,), ax.int32, 2), output_dtype=ax.int32), min=0, max=1)
            is_valid_r = ax.dsl.clip(ax.dsl.sub(vt_s, r_i, output_dtype=ax.int32), min=0, max=1)
            do_pool_i = ax.dsl.mul(ax.dsl.mul(is_last, is_valid_r, output_dtype=ax.int32), s_active, output_dtype=ax.int32)
            do_pool_f = ax.dsl.cast(do_pool_i, dtype=ax.bf16).reshape(1, 1)
            keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

            pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(tail_buf, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter, output_dtype=ax.bf16)
            normed = rmsnorm_fp32(pooled, index_k_gain, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
            p_cur_r = ax.dsl.add(p0, p_inc, output_dtype=ax.int32)
            g_blk = ax.dsl.add(ax.dsl.mul(p_cur_r, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
            c_slot = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(g_blk, cbb_s, output_dtype=ax.int32), zero), max_cos)
            c_row = ax.dsl.index_select(icos_s, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
            s_row = ax.dsl.index_select(isin_s, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
            rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)
            phys_p = ax.dsl.index_select(layer_pages_s, ax.dsl.minimum(p_cur_r, max_lp), dim=0)
            row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
            old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
            blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
            ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)


def qsa_4x8_layer(
    x_mixed,           # [32, 2048] BF16 OCM
    qsa_idx,           # [1] INT32 OCM (0..9)
    active_slots,      # [1] INT32 OCM (1..4)
    positions,         # [4, 8] INT32 OCM
    kv_lengths,        # [4] INT32 OCM
    verify_rows,       # [4] INT32 OCM (1..8 per slot)
    cache_locations,   # [4, 2] INT32 OCM
    pages_ocm,         # [4, 1024] INT32 OCM
    q_cos, q_sin,      # [4, 8, 32] BF16 OCM
    index_cos, index_sin,  # [4, 4, 32] BF16 OCM
    cos_block_base,    # [4] INT32 OCM
    qsa_cache,         # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,   # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,      # [P_max, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out, # [4, 8, 10, 4, 128] BF16 DDR
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
    prefetched=None,
):
    """Shared MXFP8 QGKV/idx/W_o across 32 rows + per-slot T=8 Dense/256K-Exact-Sparse QSA."""
    if os.environ.get("AXDSL_QSA_SLOT_PAR", "1") != "0":
        return _qsa_4x8_layer_slotpar(
            x_mixed, qsa_idx, active_slots, positions, kv_lengths, verify_rows,
            cache_locations, pages_ocm, q_cos, q_sin, index_cos, index_sin, cos_block_base,
            qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
            w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s, w_index_qk, w_index_qk_s,
            q_norm, k_norm, index_q_norm, index_k_norm, core, tag, prefetched=prefetched,
        )

    rows = ROWS_4X8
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

    # 1) Shared Q + Gate projection across ALL 32 rows ONCE!
    qg_tiles = []
    for t_oc in range(2):
        sl = slice(core * 2048 + t_oc * 1024, core * 2048 + (t_oc + 1) * 1024)
        qg_tiles.append(_mm_mxfp8(x_mixed, ld_dyn0(w_q[:, sl, :], qsa_idx), ld_dyn0(w_q_s[:, sl, :], qsa_idx), out_dtype=ax.bf16))
    qg_loc = ax.dsl.concat(qg_tiles[0], qg_tiles[1], dim=-1).reshape(rows, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX, T, QSA_HQ_PER_CORE, QSA_D)

    # 2) Shared K & V projections across ALL 32 rows ONCE!
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_mxfp8(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(S_MAX, T, QSA_D)
    v_cur = _mm_mxfp8(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(S_MAX, T, QSA_D)

    # 3) Core 0 runs batched indexer Q/K projection & updates qsa_index_cache + qsa_tail_rows_out
    iq_sh = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_iq_{tag}")
    if core == 0:
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
        iq_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 0:512, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
        ax.dsl.move(iq_rot, r=iq_sh)
        ik_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx), out_dtype=ax.bf16).reshape(S_MAX, T, QSA_IDX_D)
        _qsa_index_update_4x8_core0(
            ik_raw, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
            pages_ocm, cache_locations, index_cos, index_sin, cos_block_base,
            ikn_g, qsa_idx, active_slots, verify_rows,
        )
    active_slots_s = sync_before_cf((iq_sh, qsa_index_cache), active_slots)
    iq_loc = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ax.dsl.move(iq_sh, r=iq_loc)
    iq_4s = iq_loc.reshape(S_MAX, T * QSA_IDX_H, QSA_IDX_D)

    # 4) Per-slot T=8 Dense + Exact 256K Sparse Causal QSA (qsa_cache is 100% READ-ONLY!)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    core_i = ax.dsl.full((1,), ax.int32, core)
    r_per_c = T // CORES  # 2
    r_sl = slice(core * r_per_c, (core + 1) * r_per_c)
    bank_blks = QSA_SPARSE_MAX_BLOCKS // CORES  # 16,384
    bank_base = core * bank_blks
    tb_sz = QSA_SPARSE_TILE_BLOCKS  # 64
    tb_half = tb_sz // 2            # 32
    tb_tok = tb_sz * QSA_COMPRESS   # 256
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    bpg_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    inv_p2 = ax.dsl.from_numpy(np.array([1.0 / (1 << r) for r in range(T)], dtype=np.float32).reshape(T, 1))
    half_f = ax.dsl.full((1,), ax.fp32, 0.5)
    two_f = ax.dsl.full((1,), ax.fp32, 2.0)
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    kh_i = ax.dsl.full((1,), ax.int32, kv_head)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
    tri_mask = ax.dsl.from_numpy(np.where(np.arange(T)[:, None] >= np.arange(T)[None, :], 0.0, MASK_NEG_INF).astype(np.float32))

    # Hoist all SHARED_OCM scratch buffers outside the per-slot range loop!
    sc_sh = ax.dsl.create_tensor((CORES, T, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sc_{tag}")
    id_sh = ax.dsl.create_tensor((CORES, T, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_id_{tag}")
    g_sc_sh = ax.dsl.create_tensor((T, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_gsc_{tag}")
    g_id_sh = ax.dsl.create_tensor((T, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_gid_{tag}")
    bk_u_sh = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_bku_{tag}")
    bk_b_sh = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_bkb_{tag}")
    bk_n_sh = ax.dsl.create_tensor((CORES,), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_bkn_{tag}")
    kv_sh = ax.dsl.create_tensor((2, tb_sz, QSA_COMPRESS, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_kv_{tag}")
    sync_sh = ax.dsl.create_tensor((CORES, 1), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sy_{tag}")
    kv_plane_own = core // 2
    blk_sl_own = slice((core % 2) * tb_half, (core % 2 + 1) * tb_half)
    kv_plane_off_i = ax.dsl.full((1,), ax.int32, kv_plane_own * QSA_BLOCKS_PER_PAGE)

    def _online_merge_t8(q_f, kt, vt, mask_2d, m_cur, l_cur, o_cur):
        k_len = kt.shape[0]
        mask_exp = ax.dsl.expand(mask_2d.reshape(1, T, k_len), shape=(QSA_HQ_PER_CORE, T, k_len)).reshape(QSA_HQ_PER_CORE * T, k_len)
        sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_f, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    attn_init = ax.dsl.zeros((S_MAX, T * QSA_HQ_PER_CORE * QSA_D), ax.bf16)

    def _qsa_4x8_slot_body(s_idx, attn_acc):
        q_s = ax.dsl.index_select(q_rot, s_idx, dim=0).reshape(T, QSA_HQ_PER_CORE, QSA_D)
        q_flat = ax.dsl.transpose(q_s, perm=(1, 0, 2)).reshape(QSA_HQ_PER_CORE * T, QSA_D)
        iq_flat = ax.dsl.index_select(iq_4s, s_idx, dim=0).reshape(T * QSA_IDX_H, QSA_IDX_D)
        k_s = ax.dsl.index_select(k_cur, s_idx, dim=0).reshape(T, QSA_D)
        v_s = ax.dsl.index_select(v_cur, s_idx, dim=0).reshape(T, QSA_D)
        pages_s = ax.dsl.index_select(pages_ocm, s_idx, dim=0).reshape(pages_ocm.shape[1])
        layer_pages_s = ax.dsl.add(ax.dsl.mul(pages_s, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)

        pos_s = ax.dsl.index_select(positions, s_idx, dim=0).reshape(T)
        c0_pos = pos_s[0:1]
        kvl_s = ax.dsl.index_select(kv_lengths, s_idx, dim=0)
        hist_pages = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
        )
        sparse_sel = ax.dsl.clip(ax.dsl.sub(kvl_s, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
        dense_trips = ax.dsl.mul(ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32), hist_pages, output_dtype=ax.int32)

        m_init = ax.dsl.full((QSA_HQ_PER_CORE * T, 1), ax.fp32, MASK_NEG_INF)
        l_init = ax.dsl.zeros((QSA_HQ_PER_CORE * T, 1), ax.fp32)
        o_init = ax.dsl.zeros((QSA_HQ_PER_CORE * T, QSA_D), ax.fp32)

        # Branch 0: Dense T=8 tiled causal
        def _dense_body(p_idx, m_c, l_c, o_c):
            phys_slot = ax.dsl.index_select(layer_pages_s, p_idx, dim=0)
            k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
            v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
            kt = ax.dsl.index_select(cache_planes, k_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
            vt = ax.dsl.index_select(cache_planes, v_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
            pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
            valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
            mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
            return _online_merge_t8(q_flat, kt, vt, ax.dsl.expand(mask_1d, shape=(T, QSA_PAGE)), m_c, l_c, o_c)

        m_acc, l_acc, o_acc = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
            _dense_body, m_init, l_init, o_init, unroll_factor=1,
        )

        # Branch 1: Exact 4-Core Parallel 256K Union Sparse (identical to qsa_verify8_layer!)
        hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
        n_wins = ax.dsl.floor(
            ax.dsl.mul(ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
                       ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32)
        )
        core_wins = ax.dsl.mul(
            sparse_sel,
            ax.dsl.maximum(
                ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_wins, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32),
                                        ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)),
                zero_i,
            ),
            output_dtype=ax.int32,
        )
        max_p = ax.dsl.maximum(ax.dsl.sub(hist_pages, one_i, output_dtype=ax.int32), zero_i)
        run_sc = ax.dsl.full((T, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
        run_id = ax.dsl.zeros((T, QSA_TOPK_BLOCKS), ax.int32)

        def _win_body(k_idx, r_sc, r_id):
            w_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
            p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
            p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p)
            phys_slots = ax.dsl.index_select(layer_pages_s, p_ids, dim=0)
            k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
            raw_s = ax.dsl.mul(ax.dsl.matmul(iq_flat, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
            w_sc = ax.dsl.sum(ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32).reshape(T, QSA_IDX_H, win_blocks), dim=1, keepdim=False, output_dtype=ax.fp32)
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

        loc_sc, loc_id = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, core_wins, one_i,
            _win_body, run_sc, run_id, unroll_factor=1,
        )

        ax.dsl.move(loc_sc.reshape(1, T, QSA_TOPK_BLOCKS), r=sc_sh[core : core + 1, :, :])
        ax.dsl.move(loc_id.reshape(1, T, QSA_TOPK_BLOCKS), r=id_sh[core : core + 1, :, :])
        sc_sy = pub_sub(sc_sh)
        id_sy = pub_sub(id_sh)
        c_sc_4 = ax.dsl.create_tensor((CORES, r_per_c, QSA_TOPK_BLOCKS), ax.fp32)
        c_id_4 = ax.dsl.create_tensor((CORES, r_per_c, QSA_TOPK_BLOCKS), ax.int32)
        ax.dsl.move(sc_sy[:, r_sl, :], r=c_sc_4)
        ax.dsl.move(id_sy[:, r_sl, :], r=c_id_4)

        def _merge_once(_i, _sc_in, _id_in):
            m_sc_in = ax.dsl.transpose(c_sc_4, perm=(1, 0, 2)).reshape(r_per_c, CORES * QSA_TOPK_BLOCKS)
            m_id_in = ax.dsl.transpose(c_id_4, perm=(1, 0, 2)).reshape(r_per_c, CORES * QSA_TOPK_BLOCKS)
            g_sc_c, g_pick = ax.dsl.topk(m_sc_in, k=QSA_TOPK_BLOCKS, dim=-1)
            return g_sc_c, ax.dsl.gather(m_id_in, g_pick, dim=-1)

        g_sc_c, g_id_c = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
            _merge_once, ax.dsl.full((r_per_c, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF), ax.dsl.zeros((r_per_c, QSA_TOPK_BLOCKS), ax.int32), unroll_factor=1,
        )

        ax.dsl.move(g_sc_c, r=g_sc_sh[r_sl, :])
        ax.dsl.move(g_id_c, r=g_id_sh[r_sl, :])
        g_sc_sy = pub_sub(g_sc_sh)
        g_id_sy = pub_sub(g_id_sh)
        best_sc_all = ax.dsl.create_tensor((T, QSA_TOPK_BLOCKS), ax.fp32)
        best_id_all = ax.dsl.create_tensor((T, QSA_TOPK_BLOCKS), ax.int32)
        ax.dsl.move(g_sc_sy, r=best_sc_all)
        ax.dsl.move(g_id_sy, r=best_id_all)

        u_init = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ,), ax.int32)
        b_init = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ,), ax.fp32)
        nu_init = ax.dsl.zeros((1,), ax.int32)

        def _dedup_bank_once(_i, _u, _b, _nu):
            b_bits = ax.dsl.zeros((bank_blks + 1,), ax.fp32)
            base_i = ax.dsl.full((1,), ax.int32, bank_base)
            blks_i = ax.dsl.full((1,), ax.int32, bank_blks)
            sent_i = ax.dsl.full((1,), ax.int32, bank_blks)
            thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)
            for r in range(T):
                sc_r = best_sc_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
                id_r = best_id_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
                rel_r = ax.dsl.sub(id_r, base_i, output_dtype=ax.int32)
                in_lo = ax.dsl.clip(ax.dsl.add(rel_r, one_i, output_dtype=ax.int32), min=0, max=1)
                in_hi = ax.dsl.clip(ax.dsl.sub(blks_i, rel_r, output_dtype=ax.int32), min=0, max=1)
                v_sc = ax.dsl.cast(ax.dsl.clip(ax.dsl.add(sc_r, thresh_f, output_dtype=ax.fp32), min=0.0, max=1.0), dtype=ax.int32)
                v_i = ax.dsl.mul(ax.dsl.mul(in_lo, in_hi, output_dtype=ax.int32), v_sc, output_dtype=ax.int32)
                idx_r = ax.dsl.add(ax.dsl.mul(ax.dsl.clip(rel_r, min=0, max=bank_blks - 1), v_i, output_dtype=ax.int32), ax.dsl.mul(sent_i, ax.dsl.sub(one_i, v_i, output_dtype=ax.int32), output_dtype=ax.int32), output_dtype=ax.int32)
                w_r = ax.dsl.mul(ax.dsl.cast(v_i, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, float(1 << r)), output_dtype=ax.fp32)
                ax.dsl.index_add(w_r, idx_r, dim=0, r=b_bits)
            real_bits = b_bits[0:bank_blks]
            uniq_loc, n_u = ax.dsl.nonzero(ax.dsl.cast(real_bits, dtype=ax.int32))
            u4k_loc = uniq_loc[0:QSA_SPARSE_MAX_UNIQ]
            b4k_loc = ax.dsl.index_select(real_bits, ax.dsl.clip(u4k_loc, min=0, max=bank_blks - 1), dim=0)
            return ax.dsl.add(u4k_loc, base_i, output_dtype=ax.int32), b4k_loc, ax.dsl.cast(n_u, dtype=ax.int32)

        u_bk, b_bk, nu_bk = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
            _dedup_bank_once, u_init, b_init, nu_init, unroll_factor=1,
        )
        ax.dsl.move(u_bk.reshape(1, QSA_SPARSE_MAX_UNIQ), r=bk_u_sh[core : core + 1, :])
        ax.dsl.move(b_bk.reshape(1, QSA_SPARSE_MAX_UNIQ), r=bk_b_sh[core : core + 1, :])
        ax.dsl.move(nu_bk, r=bk_n_sh[core : core + 1])
        bku_sy = pub_sub(bk_u_sh)
        bkb_sy = pub_sub(bk_b_sh)
        bkn_sy = pub_sub(bk_n_sh)
        ns_loc = ax.dsl.create_tensor((CORES,), ax.int32)
        bku_loc = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.int32)
        bkb_loc = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.fp32)
        ax.dsl.move(bkn_sy, r=ns_loc)
        ax.dsl.move(bku_sy, r=bku_loc)
        ax.dsl.move(bkb_sy, r=bkb_loc)

        def _pack_once(_i, _u, _b, _nu):
            n0, n1, n2, n3 = ns_loc[0:1], ns_loc[1:2], ns_loc[2:3], ns_loc[3:4]
            offs = [zero_i, n0, ax.dsl.add(n0, n1, output_dtype=ax.int32), ax.dsl.add(ax.dsl.add(n0, n1, output_dtype=ax.int32), n2, output_dtype=ax.int32)]
            ns_l = [n0, n1, n2, n3]
            tot_n = ax.dsl.add(offs[3], n3, output_dtype=ax.int32)
            packed_u = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ + 1,), ax.int32)
            packed_b = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ + 1,), ax.fp32)
            lanes_4k = ax.dsl.from_numpy(np.arange(QSA_SPARSE_MAX_UNIQ, dtype=np.int32))
            sent_4k = ax.dsl.full((1,), ax.int32, QSA_SPARSE_MAX_UNIQ)
            for bk in range(CORES):
                ub_src = bku_loc[bk : bk + 1, :].reshape(QSA_SPARSE_MAX_UNIQ)
                bb_src = bkb_loc[bk : bk + 1, :].reshape(QSA_SPARSE_MAX_UNIQ)
                in_bk = ax.dsl.clip(ax.dsl.sub(ns_l[bk], lanes_4k, output_dtype=ax.int32), min=0, max=1)
                dst_pos = ax.dsl.clip(ax.dsl.add(offs[bk], lanes_4k, output_dtype=ax.int32), min=0, max=QSA_SPARSE_MAX_UNIQ - 1)
                dst_idx = ax.dsl.add(ax.dsl.mul(dst_pos, in_bk, output_dtype=ax.int32), ax.dsl.mul(sent_4k, ax.dsl.sub(one_i, in_bk, output_dtype=ax.int32), output_dtype=ax.int32), output_dtype=ax.int32)
                ax.dsl.scatter(ub_src, dst_idx, dim=0, r=packed_u)
                ax.dsl.scatter(bb_src, dst_idx, dim=0, r=packed_b)
            return packed_u[0:QSA_SPARSE_MAX_UNIQ], packed_b[0:QSA_SPARSE_MAX_UNIQ], tot_n

        uniq_b, uniq_bits, n_uniq_i = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
            _pack_once, u_init, b_init, nu_init, unroll_factor=1,
        )

        n_btiles = ax.dsl.mul(
            sparse_sel,
            ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_uniq_i, ax.dsl.full((1,), ax.int32, tb_sz - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / tb_sz), output_dtype=ax.fp32)),
            output_dtype=ax.int32,
        )
        max_u = ax.dsl.maximum(ax.dsl.sub(n_uniq_i, one_i, output_dtype=ax.int32), zero_i)

        def _btile_body(bt_idx, m_c, l_c, o_c):
            u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
            u_in_f = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(n_uniq_i, u_offs, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32)
            safe_u = ax.dsl.minimum(u_offs, max_u)
            b_ids = ax.dsl.index_select(uniq_b, safe_u, dim=0)
            bits_64 = ax.dsl.index_select(uniq_bits, safe_u, dim=0)

            q0 = ax.dsl.floor(ax.dsl.mul(bits_64.reshape(1, tb_sz), inv_p2, output_dtype=ax.fp32))
            q1 = ax.dsl.floor(ax.dsl.mul(q0, half_f, output_dtype=ax.fp32))
            rm_64 = ax.dsl.mul(ax.dsl.sub(q0, ax.dsl.mul(q1, two_f, output_dtype=ax.fp32), output_dtype=ax.fp32), u_in_f.reshape(1, tb_sz), output_dtype=ax.fp32)
            rm_256 = ax.dsl.expand(rm_64.reshape(T, tb_sz, 1), shape=(T, tb_sz, QSA_COMPRESS)).reshape(T, tb_tok)
            mask_2d = ax.dsl.mul(ax.dsl.sub(one_f, rm_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

            b_own = b_ids[blk_sl_own]
            l_pg = ax.dsl.floor(ax.dsl.mul(b_own, inv_bpg_f, output_dtype=ax.fp32))
            in_pg_b = ax.dsl.sub(b_own, ax.dsl.mul(l_pg, bpg_i, output_dtype=ax.int32), output_dtype=ax.int32)
            p_slot = ax.dsl.index_select(layer_pages_s, l_pg, dim=0)
            blk_idx = ax.dsl.add(ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), kv_plane_off_i, output_dtype=ax.int32), in_pg_b, output_dtype=ax.int32)
            blk_data = ax.dsl.index_select(block_cache, blk_idx, dim=0)
            ax.dsl.move(blk_data.reshape(1, tb_half, QSA_COMPRESS, QSA_HKV, QSA_D), r=kv_sh[kv_plane_own : kv_plane_own + 1, blk_sl_own, :, :, :])
            kv_sy = pub_sub(kv_sh)
            kt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
            vt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
            ax.dsl.move(kv_sy[0:1, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=kt_loc)
            ax.dsl.move(kv_sy[1:2, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=vt_loc)
            return _online_merge_t8(q_flat, kt_loc.reshape(tb_tok, QSA_D), vt_loc.reshape(tb_tok, QSA_D), mask_2d, m_c, l_c, o_c)

        m_acc, l_acc, o_acc = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
            _btile_body, m_acc, l_acc, o_acc, unroll_factor=1,
        )

        def _sparse_tail_once(_i, m_c, l_c, o_c):
            tail_start = ax.dsl.mul(hist_blocks, four_i, output_dtype=ax.int32)
            t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
            t_valid = ax.dsl.clip(ax.dsl.sub(c0_pos, t_ids, output_dtype=ax.int32), min=0, max=1)
            safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_pos, one_i, output_dtype=ax.int32), zero_i))
            tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            tp_slot = ax.dsl.index_select(layer_pages_s, tl_pg, dim=0)
            tk_rows = ax.dsl.add(ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32), kh_i, output_dtype=ax.int32)
            tkt = ax.dsl.index_select(flat_cache, tk_rows, dim=0)
            tvt = ax.dsl.index_select(flat_cache, ax.dsl.add(tk_rows, val_off_i, output_dtype=ax.int32), dim=0)
            t_mask = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4), shape=(T, 4))
            return _online_merge_t8(q_flat, tkt, tvt, t_mask, m_c, l_c, o_c)

        m_acc, l_acc, o_acc = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
            _sparse_tail_once, m_acc, l_acc, o_acc, unroll_factor=1,
        )

        # In-OCM causal attention over current T=8 tokens
        m_acc, l_acc, o_acc = _online_merge_t8(q_flat, k_s, v_s, tri_mask, m_acc, l_acc, o_acc)
        safe_l = ax.dsl.maximum(l_acc, ax.dsl.full((1,), ax.fp32, 1e-20))
        att_s = ax.dsl.transpose(ax.dsl.div(o_acc, safe_l, output_dtype=ax.bf16).reshape(QSA_HQ_PER_CORE, T, QSA_D), perm=(1, 0, 2)).reshape(1, T * QSA_HQ_PER_CORE * QSA_D)
        # Non-DCE cross-core barrier: guarantees all 4 cores finished reading all hoisted SHARED_OCM buffers before next slot!
        ax.dsl.move(ax.dsl.mul(ax.dsl.cast(o_acc[0:1, 0:1], dtype=ax.int32), zero_i, output_dtype=ax.int32), r=sync_sh[core : core + 1, :])
        sy_done = pub_sub(sync_sh)
        sy_loc = ax.dsl.create_tensor((CORES, 1), ax.int32)
        ax.dsl.move(sy_done, r=sy_loc)
        sy_zero = ax.dsl.cast(ax.dsl.mul(ax.dsl.sum(sy_loc, dim=0, output_dtype=ax.int32), zero_i, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
        att_s = ax.dsl.add(att_s, sy_zero, output_dtype=ax.bf16)
        ax.dsl.select_scatter(att_s, s_idx, dim=0, r=attn_acc)
        return (attn_acc,)

    (attn_flat,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, active_slots_s, one_i,
        _qsa_4x8_slot_body, attn_init, unroll_factor=1,
    )

    # 5) Shared Gate + Row-parallel MXFP8 W_o across ALL 32 rows ONCE!
    attn_loc = attn_flat.reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gated = ax.dsl.mul(attn_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1024)

    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 32, (core + 1) * 32)
    wo_tiles = []
    for t_oc in range(2):
        oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
        wo_tiles.append(_mm_mxfp8(gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx), out_dtype=ax.fp32))
    wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)  # [32, 2048] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    qsa_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    # 6) Deferred post-barrier scatter of current 4x8 K/V into qsa_cache (static unrolled -> ZERO range!)
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
        max_s = ax.dsl.maximum(ax.dsl.sub(active_slots_s, one_i, output_dtype=ax.int32), zero_i)
        tok_r = ax.dsl.from_numpy(np.arange(T, dtype=np.int32))
        ks_all = ax.dsl.add(k_cur, zero_gate, output_dtype=ax.bf16)
        vs_all = ax.dsl.add(v_cur, zero_gate, output_dtype=ax.bf16)

        for s in range(S_MAX):
            cs = ax.dsl.minimum(ax.dsl.full((1,), ax.int32, s), max_s)
            vt_s = ax.dsl.index_select(verify_rows, cs, dim=0)
            clamped_r = ax.dsl.minimum(tok_r, ax.dsl.maximum(ax.dsl.sub(vt_s, one_i, output_dtype=ax.int32), zero_i))
            ks_s = ax.dsl.index_select(ax.dsl.index_select(ks_all, cs, dim=0).reshape(T, QSA_D), clamped_r, dim=0)
            vs_s = ax.dsl.index_select(ax.dsl.index_select(vs_all, cs, dim=0).reshape(T, QSA_D), clamped_r, dim=0)

            cloc_s = ax.dsl.index_select(cache_locations, cs, dim=0).reshape(2)
            pages_s = ax.dsl.index_select(pages_ocm, cs, dim=0).reshape(pages_ocm.shape[1])
            layer_pages_s = ax.dsl.add(ax.dsl.mul(pages_s, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
            abs_slot = ax.dsl.add(cloc_s[1:2], clamped_r, output_dtype=ax.int32)
            p_inc = ax.dsl.floor(ax.dsl.mul(abs_slot, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            in_pg = ax.dsl.sub(abs_slot, ax.dsl.mul(p_inc, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            l_pg_r = ax.dsl.minimum(ax.dsl.add(cloc_s[0:1], p_inc, output_dtype=ax.int32), max_lp)
            phys_r = ax.dsl.index_select(layer_pages_s, l_pg_r, dim=0)
            k_idx = ax.dsl.add(ax.dsl.add(ax.dsl.mul(phys_r, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(in_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32), kh_i, output_dtype=ax.int32)
            v_idx = ax.dsl.add(k_idx, val_off_i, output_dtype=ax.int32)
            ax.dsl.select_scatter(ks_s, k_idx, dim=0, r=flat_cache)
            ax.dsl.select_scatter(vs_s, v_idx, dim=0, r=flat_cache)

    return qsa_out


def _qsa_4x8_layer_slotpar(
    x_mixed,           # [32, 2048] BF16 OCM
    qsa_idx,           # [1] INT32 OCM (0..9)
    active_slots,      # [1] INT32 OCM (1..4)
    positions,         # [4, 8] INT32 OCM
    kv_lengths,        # [4] INT32 OCM
    verify_rows,       # [4] INT32 OCM (1..8 per slot)
    cache_locations,   # [4, 2] INT32 OCM
    pages_ocm,         # [4, 1024] INT32 OCM
    q_cos, q_sin,      # [4, 8, 32] BF16 OCM
    index_cos, index_sin,  # [4, 4, 32] BF16 OCM
    cos_block_base,    # [4] INT32 OCM
    qsa_cache,         # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,   # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,      # [P_max, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out, # [4, 8, 10, 4, 128] BF16 DDR
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
    prefetched=None,
):
    """Slot-Parallel QSA for Verify 4x8: Core c owns slot s=c across ALL 16 Q heads!

    - Eliminates ALL cross-core barriers inside slot & 256K sparse loops (320..700+ -> 30 total!).
    - 2x less QSA KV DDR traffic (loads each 256-slot page / 64-block tile ONCE for both kv heads).
    - 2x larger Q matmul tile (M=64 vs M=32).
    - Streaming 4-bank 256K dedup skips empty upper banks at <=64K/128K context with 0 pub_sub!
    - 4x parallel post-barrier KV scatter + qsa_tail_rows_out / qsa_index_cache update.
    """
    rows = ROWS_4X8
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    qh_sl = slice(core * QSA_HQ_PER_CORE, (core + 1) * QSA_HQ_PER_CORE)
    hq_per_kv = QSA_HQ // QSA_HKV  # 8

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
    half_f = ax.dsl.full((1,), ax.fp32, 0.5)
    two_f = ax.dsl.full((1,), ax.fp32, 2.0)
    quarter_f = ax.dsl.full((1,), ax.fp32, 0.25)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)

    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    # 1) Shared Q + Gate projection across ALL 32 rows ONCE (consume prefetched tile 0!)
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
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX, T, QSA_HQ_PER_CORE, QSA_D)

    # 2) Shared K & V projections across ALL 32 rows ONCE
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_mxfp8(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(S_MAX, T, QSA_D)
    v_cur = _mm_mxfp8(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(S_MAX, T, QSA_D)

    # 3) Parallel Indexer Q (Core 0) & K (Core 1) + SHARED_OCM exchange (360 KB total!)
    q_sh = ax.dsl.create_tensor((S_MAX, T, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sp_q_{tag}")
    kv_cur_sh = ax.dsl.create_tensor((2, S_MAX, T, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sp_kv_{tag}")
    iq_sh = ax.dsl.create_tensor((S_MAX, T, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sp_iq_{tag}")
    ik_sh = ax.dsl.create_tensor((S_MAX, T, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sp_ik_{tag}")

    ax.dsl.move(q_rot, r=q_sh[:, :, qh_sl, :])
    if core == 0:
        ax.dsl.move(k_cur.reshape(1, S_MAX, T, 1, QSA_D), r=kv_cur_sh[0:1, :, :, 0:1, :])
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        iq_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 0:512, :], qsa_idx), out_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(S_MAX, T, QSA_IDX_H, QSA_IDX_D)
        ax.dsl.move(iq_rot, r=iq_sh)
    elif core == 1:
        ax.dsl.move(v_cur.reshape(1, S_MAX, T, 1, QSA_D), r=kv_cur_sh[1:2, :, :, 0:1, :])
        ik_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx), out_dtype=ax.bf16).reshape(S_MAX, T, QSA_IDX_D)
        ax.dsl.move(ik_raw, r=ik_sh)
    elif core == 2:
        ax.dsl.move(k_cur.reshape(1, S_MAX, T, 1, QSA_D), r=kv_cur_sh[0:1, :, :, 1:2, :])
    else:
        ax.dsl.move(v_cur.reshape(1, S_MAX, T, 1, QSA_D), r=kv_cur_sh[1:2, :, :, 1:2, :])

    # Single batched 4-tensor pub/sub instead of 4 sequential barriers (-30 barriers/step)!
    axd.pub(q_sh)
    axd.pub(kv_cur_sh)
    axd.pub(iq_sh)
    axd.pub(ik_sh)
    q_sy = axd.sub(q_sh)
    kv_sy = axd.sub(kv_cur_sh)
    iq_sy = axd.sub(iq_sh)
    ik_sy = axd.sub(ik_sh)

    # Copy ONLY this core's ONE owned slot s = core into private OCM before entering any range!
    q_my = ax.dsl.create_tensor((T, QSA_HQ, QSA_D), ax.bf16)
    k_my = ax.dsl.create_tensor((T, QSA_HKV, QSA_D), ax.bf16)
    v_my = ax.dsl.create_tensor((T, QSA_HKV, QSA_D), ax.bf16)
    iq_my = ax.dsl.create_tensor((T * QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ik_my = ax.dsl.create_tensor((T, QSA_IDX_D), ax.bf16)
    ax.dsl.move(q_sy[core : core + 1, :, :, :].reshape(T, QSA_HQ, QSA_D), r=q_my)
    ax.dsl.move(kv_sy[0:1, core : core + 1, :, :, :].reshape(T, QSA_HKV, QSA_D), r=k_my)
    ax.dsl.move(kv_sy[1:2, core : core + 1, :, :, :].reshape(T, QSA_HKV, QSA_D), r=v_my)
    ax.dsl.move(iq_sy[core : core + 1, :, :, :].reshape(T * QSA_IDX_H, QSA_IDX_D), r=iq_my)
    ax.dsl.move(ik_sy[core : core + 1, :, :].reshape(T, QSA_IDX_D), r=ik_my)

    # 4) Slot-Parallel Attention for slot s = core (ZERO cross-core barriers inside!)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)
    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_tail_out = qsa_tail_rows_out.reshape(S_MAX * T * QSA_LAYERS * QSA_COMPRESS, QSA_IDX_D)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    bank_blks = QSA_SPARSE_MAX_BLOCKS // CORES  # 16,384 blocks = 65,536 tokens per bank
    blks_i = ax.dsl.full((1,), ax.int32, bank_blks)
    sent_i = ax.dsl.full((1,), ax.int32, bank_blks)
    tb_sz = QSA_SPARSE_TILE_BLOCKS  # 64
    tb_tok = tb_sz * QSA_COMPRESS   # 256
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    inv_p2 = ax.dsl.from_numpy(np.array([1.0 / (1 << r) for r in range(T)], dtype=np.float32).reshape(T, 1))
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    tri_mask = ax.dsl.from_numpy(np.where(np.arange(T)[:, None] >= np.arange(T)[None, :], 0.0, MASK_NEG_INF).astype(np.float32))
    max_lp = ax.dsl.full((1,), ax.int32, pages_ocm.shape[1] - 1)
    max_cos = ax.dsl.full((1,), ax.int32, index_cos.shape[1] - 1)

    def _online_merge_t8_8h(q_f, kt, vt, mask_2d, m_cur, l_cur, o_cur):
        k_len = kt.shape[0]
        mask_exp = ax.dsl.expand(mask_2d.reshape(1, T, k_len), shape=(hq_per_kv, T, k_len)).reshape(hq_per_kv * T, k_len)
        sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_f, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    s_i = ax.dsl.full((1,), ax.int32, core)
    s_act = ax.dsl.clip(ax.dsl.sub(active_slots, s_i, output_dtype=ax.int32), min=0, max=1)
    pages_s = pages_ocm[core : core + 1, :].reshape(pages_ocm.shape[1])
    layer_pages_s = ax.dsl.add(ax.dsl.mul(pages_s, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
    c0_pos = positions[core : core + 1, 0:1].reshape(1)
    kvl_s = kv_lengths[core : core + 1]
    hist_pages = ax.dsl.floor(
        ax.dsl.mul(ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
                   ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
    )
    sparse_sel = ax.dsl.clip(ax.dsl.sub(kvl_s, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
    dense_trips = ax.dsl.mul(s_act, ax.dsl.mul(ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32), hist_pages, output_dtype=ax.int32), output_dtype=ax.int32)
    sparse_act = ax.dsl.mul(s_act, sparse_sel, output_dtype=ax.int32)

    q_h0_f = ax.dsl.transpose(q_my[:, 0:hq_per_kv, :], perm=(1, 0, 2)).reshape(hq_per_kv * T, QSA_D)
    q_h1_f = ax.dsl.transpose(q_my[:, hq_per_kv:QSA_HQ, :], perm=(1, 0, 2)).reshape(hq_per_kv * T, QSA_D)

    m0_i = ax.dsl.full((hq_per_kv * T, 1), ax.fp32, MASK_NEG_INF)
    l0_i = ax.dsl.zeros((hq_per_kv * T, 1), ax.fp32)
    o0_i = ax.dsl.zeros((hq_per_kv * T, QSA_D), ax.fp32)
    m1_i = ax.dsl.full((hq_per_kv * T, 1), ax.fp32, MASK_NEG_INF)
    l1_i = ax.dsl.zeros((hq_per_kv * T, 1), ax.fp32)
    o1_i = ax.dsl.zeros((hq_per_kv * T, QSA_D), ax.fp32)

    # Branch 0: Dense T=8 tiled causal (each page loaded ONCE for both kv_head 0 & 1!)
    def _dense_4x8_sp(p_idx, m0, l0, o0, m1, l1, o1):
        phys_slot = ax.dsl.index_select(layer_pages_s, p_idx, dim=0)
        k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
        v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
        k_pg = ax.dsl.index_select(cache_planes, k_plane, dim=0)
        v_pg = ax.dsl.index_select(cache_planes, v_plane, dim=0)
        pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
        valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
        mask_2d = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32), shape=(T, QSA_PAGE))
        m0, l0, o0 = _online_merge_t8_8h(q_h0_f, k_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 0:1, :].reshape(QSA_PAGE, QSA_D), mask_2d, m0, l0, o0)
        m1, l1, o1 = _online_merge_t8_8h(q_h1_f, k_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), v_pg[0:1, :, 1:2, :].reshape(QSA_PAGE, QSA_D), mask_2d, m1, l1, o1)
        return m0, l0, o0, m1, l1, o1

    m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
        _dense_4x8_sp, m0_i, l0_i, o0_i, m1_i, l1_i, o1_i,
        unroll_factor=int(os.environ.get("AXDSL_4X8_QSA_UNROLL", "1")),
    )

    # Branch 1: Single-Core Exact 256K Streaming Sparse (ZERO cross-core barriers!)
    hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, quarter_f, output_dtype=ax.fp32))
    n_wins_act = ax.dsl.mul(
        sparse_act,
        ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
                                ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32)),
        output_dtype=ax.int32,
    )
    max_p = ax.dsl.maximum(ax.dsl.sub(hist_pages, one_i, output_dtype=ax.int32), zero_i)
    run_sc = ax.dsl.full((T, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.zeros((T, QSA_TOPK_BLOCKS), ax.int32)

    def _win_4x8_sp(w_idx, r_sc, r_id):
        p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
        p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p)
        phys_slots = ax.dsl.index_select(layer_pages_s, p_ids, dim=0)
        k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
        raw_s = ax.dsl.mul(ax.dsl.matmul(iq_my, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
        w_sc = ax.dsl.sum(ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32).reshape(T, QSA_IDX_H, win_blocks), dim=1, keepdim=False, output_dtype=ax.fp32)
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
        _win_4x8_sp, run_sc, run_id, unroll_factor=1,
    )

    # Streaming 1..4 bank dedup + KV attention (skips upper banks <=64K/128K, exact to 256K!)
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
        for r in range(T):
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
        u4k_loc = uniq_loc[0:QSA_SPARSE_MAX_UNIQ]
        u_bk = ax.dsl.add(u4k_loc, base_i, output_dtype=ax.int32)
        b_bk = ax.dsl.index_select(real_bits, ax.dsl.clip(u4k_loc, min=0, max=bank_blks - 1), dim=0)

        n_btiles = ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_u_i, ax.dsl.full((1,), ax.int32, tb_sz - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / tb_sz), output_dtype=ax.fp32))
        max_u = ax.dsl.maximum(ax.dsl.sub(n_u_i, one_i, output_dtype=ax.int32), zero_i)

        def _btile_4x8_sp(bt_idx, tm0, tl0, to0, tm1, tl1, to1):
            u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
            u_in_f = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(n_u_i, u_offs, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32)
            safe_u = ax.dsl.minimum(u_offs, max_u)
            b_ids = ax.dsl.index_select(u_bk, safe_u, dim=0)
            bits_64 = ax.dsl.index_select(b_bk, safe_u, dim=0)

            q0 = ax.dsl.floor(ax.dsl.mul(bits_64.reshape(1, tb_sz), inv_p2, output_dtype=ax.fp32))
            q1 = ax.dsl.floor(ax.dsl.mul(q0, half_f, output_dtype=ax.fp32))
            rm_64 = ax.dsl.mul(ax.dsl.sub(q0, ax.dsl.mul(q1, two_f, output_dtype=ax.fp32), output_dtype=ax.fp32), u_in_f.reshape(1, tb_sz), output_dtype=ax.fp32)
            rm_256 = ax.dsl.expand(rm_64.reshape(T, tb_sz, 1), shape=(T, tb_sz, QSA_COMPRESS)).reshape(T, tb_tok)
            mask_2d = ax.dsl.mul(ax.dsl.sub(one_f, rm_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

            l_pg = ax.dsl.floor(ax.dsl.mul(b_ids, inv_bpg_f, output_dtype=ax.fp32))
            in_pg_b = ax.dsl.sub(b_ids, ax.dsl.mul(l_pg, bpp_i, output_dtype=ax.int32), output_dtype=ax.int32)
            p_slot = ax.dsl.index_select(layer_pages_s, l_pg, dim=0)
            blk_k = ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), in_pg_b, output_dtype=ax.int32)
            blk_v = ax.dsl.add(blk_k, bpp_i, output_dtype=ax.int32)
            k_blk = ax.dsl.index_select(block_cache, blk_k, dim=0)
            v_blk = ax.dsl.index_select(block_cache, blk_v, dim=0)
            tm0, tl0, to0 = _online_merge_t8_8h(q_h0_f, k_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), v_blk[:, :, 0:1, :].reshape(tb_tok, QSA_D), mask_2d, tm0, tl0, to0)
            tm1, tl1, to1 = _online_merge_t8_8h(q_h1_f, k_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), v_blk[:, :, 1:2, :].reshape(tb_tok, QSA_D), mask_2d, tm1, tl1, to1)
            return tm0, tl0, to0, tm1, tl1, to1

        return ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
            _btile_4x8_sp, m0, l0, o0, m1, l1, o1,
            unroll_factor=int(os.environ.get("AXDSL_4X8_QSA_UNROLL", "1")),
        )

    m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, n_banks_act, one_i,
        _bank_dedup_attend, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
    )

    def _sparse_tail_4x8_sp(_i, m0, l0, o0, m1, l1, o1):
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
        t_mask = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4), shape=(T, 4))
        m0, l0, o0 = _online_merge_t8_8h(q_h0_f, ax.dsl.index_select(flat_cache, tk_r0, dim=0), ax.dsl.index_select(flat_cache, tv_r0, dim=0), t_mask, m0, l0, o0)
        m1, l1, o1 = _online_merge_t8_8h(q_h1_f, ax.dsl.index_select(flat_cache, tk_r1, dim=0), ax.dsl.index_select(flat_cache, tv_r1, dim=0), t_mask, m1, l1, o1)
        return m0, l0, o0, m1, l1, o1

    m0_a, l0_a, o0_a, m1_a, l1_a, o1_a = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_act, one_i,
        _sparse_tail_4x8_sp, m0_a, l0_a, o0_a, m1_a, l1_a, o1_a, unroll_factor=1,
    )

    # In-OCM causal attention over current T=8 tokens (both kv heads)
    m0_a, l0_a, o0_a = _online_merge_t8_8h(q_h0_f, k_my[:, 0:1, :].reshape(T, QSA_D), v_my[:, 0:1, :].reshape(T, QSA_D), tri_mask, m0_a, l0_a, o0_a)
    m1_a, l1_a, o1_a = _online_merge_t8_8h(q_h1_f, k_my[:, 1:2, :].reshape(T, QSA_D), v_my[:, 1:2, :].reshape(T, QSA_D), tri_mask, m1_a, l1_a, o1_a)
    out0 = ax.dsl.transpose(ax.dsl.div(o0_a, ax.dsl.maximum(l0_a, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(hq_per_kv, T, QSA_D), perm=(1, 0, 2))
    out1 = ax.dsl.transpose(ax.dsl.div(o1_a, ax.dsl.maximum(l1_a, ax.dsl.full((1,), ax.fp32, 1e-20)), output_dtype=ax.bf16).reshape(hq_per_kv, T, QSA_D), perm=(1, 0, 2))
    att_s = ax.dsl.concat(out0, out1, dim=1).reshape(1, T, QSA_HQ, QSA_D)

    att_sh = ax.dsl.create_tensor((S_MAX, T, QSA_HQ, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sp_att_{tag}")
    ax.dsl.move(att_s, r=att_sh[core : core + 1, :, :, :])
    att_sy = pub_sub(att_sh)

    # 5) Shared Gate + Row-parallel MXFP8 W_o across ALL 32 rows ONCE!
    att_loc = ax.dsl.create_tensor((S_MAX, T, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(att_sy[:, :, qh_sl, :], r=att_loc)
    gated = ax.dsl.mul(att_loc.reshape(rows, QSA_HQ_PER_CORE, QSA_D), sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1024)

    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 32, (core + 1) * 32)
    wo_tiles = []
    for t_oc in range(2):
        oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
        wo_tiles.append(_mm_mxfp8(gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx), out_dtype=ax.fp32))
    wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_4x8_sp_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    qsa_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    # 6) 4-Core Parallel Post-Barrier KV Scatter + Indexer Update for slot s = core!
    zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
    k_my_w = ax.dsl.add(k_my, zero_gate, output_dtype=ax.bf16)
    v_my_w = ax.dsl.add(v_my, zero_gate, output_dtype=ax.bf16)
    ik_my_w = ax.dsl.add(ik_my, zero_gate, output_dtype=ax.bf16)
    vt_s = verify_rows[core : core + 1]
    cbb_s = cos_block_base[core : core + 1]
    cloc_s = cache_locations[core : core + 1, :].reshape(2)
    icos_s = index_cos[core : core + 1, :, :].reshape(index_cos.shape[1], QSA_ROTARY // 2)
    isin_s = index_sin[core : core + 1, :, :].reshape(index_sin.shape[1], QSA_ROTARY // 2)
    tok_r = ax.dsl.from_numpy(np.arange(T, dtype=np.int32))
    r_base_stride = ax.dsl.full((1,), ax.int32, QSA_LAYERS * QSA_COMPRESS)
    s_tail_base = ax.dsl.full((1,), ax.int32, core * T * QSA_LAYERS * QSA_COMPRESS)

    def _post_update_4x8(_i, dep):
        # 6a) Scatter current T=8 K & V (both kv heads!) into qsa_cache
        clamped_r = ax.dsl.minimum(tok_r, ax.dsl.maximum(ax.dsl.sub(vt_s, one_i, output_dtype=ax.int32), zero_i))
        k0_s = ax.dsl.index_select(k_my_w[:, 0:1, :].reshape(T, QSA_D), clamped_r, dim=0)
        k1_s = ax.dsl.index_select(k_my_w[:, 1:2, :].reshape(T, QSA_D), clamped_r, dim=0)
        v0_s = ax.dsl.index_select(v_my_w[:, 0:1, :].reshape(T, QSA_D), clamped_r, dim=0)
        v1_s = ax.dsl.index_select(v_my_w[:, 1:2, :].reshape(T, QSA_D), clamped_r, dim=0)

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

        # 6b) Update qsa_tail_rows_out[core] + qsa_index_cache for slot s = core
        slot0 = ax.dsl.index_select(layer_pages_s, p0, dim=0)
        tail_buf = ax.dsl.index_select(qsa_raw_tail, slot0, dim=0).reshape(QSA_COMPRESS, QSA_IDX_D)
        last_bl = None
        for r in range(T):
            r_i = ax.dsl.full((1,), ax.int32, r)
            abs_off = ax.dsl.add(off0, r_i, output_dtype=ax.int32)
            p_inc = ax.dsl.floor(ax.dsl.mul(abs_off, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
            in_page = ax.dsl.sub(abs_off, ax.dsl.mul(p_inc, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
            blk_in_page = ax.dsl.floor(ax.dsl.mul(in_page, quarter_f, output_dtype=ax.fp32))
            slot_in_blk = ax.dsl.sub(in_page, ax.dsl.mul(blk_in_page, four_i, output_dtype=ax.int32), output_dtype=ax.int32)

            k_r = ik_my_w[r : r + 1, :]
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

    (dep_out,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, s_act, one_i,
        _post_update_4x8, zero_i, unroll_factor=1,
    )
    dep_zero_bf16 = ax.dsl.cast(ax.dsl.mul(dep_out, zero_i, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
    return ax.dsl.add(qsa_out, dep_zero_bf16, output_dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 4. 32-Row Globally Deduplicated Lossless EP-4 MoE (per-row [32] active mask!)
# ---------------------------------------------------------------------------

def moe_4x8_layer(
    x_mixed,          # [32, 2048] BF16 OCM
    layer_idx,        # [1] INT32 (0..39)
    row_active_i,     # [32] INT32 OCM (1 if row is active, 0 if inactive/padded!)
    w_route, w_route_s, w_route_s2,
    w_sh_gate,
    w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core,
    tag,
    prefetched=None,
):
    """32-row globally deduplicated EP-4 MoE: combined Router+SharedGateUp barrier (-40 barriers) + Zero-Barrier Shared Expert."""
    rows = ROWS_4X8
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))
    h_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    # 1) Compute BOTH Router [32, 64] AND Shared Gate/Up [32, 128] before ONE combined sync (-40 barriers)!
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

    r_sh = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_4x8_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_4x8_sha_{tag}")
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

    # 2) Shared Expert Down + Router Softmax/TopK/Nonzero
    sh_out_c = _mm_mxfp8(sh_act_full, sh_dn_w, sh_dn_s, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)

    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    row_active_f = ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1)
    top_w_m = ax.dsl.mul(top_w, row_active_f, output_dtype=ax.fp32)

    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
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

    use_compact = os.environ.get("AXDSL_MOE_COMPACT", "0") != "0"
    use_zb = os.environ.get("AXDSL_MOE_ZB", "1") != "0"
    m_tile = int(os.environ.get("AXDSL_MOE_MTILE", "4"))

    if use_compact:
        z_slice = ax.dsl.zeros((rows, HIDDEN // CORES), ax.fp32)
        acc_top = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)
        acc_init = ax.dsl.concat(acc_top, ax.dsl.zeros((m_tile, HIDDEN), ax.fp32), dim=0)
    elif use_zb:
        # Zero-Barrier Shared Expert via atomic SSA concat (zero partial-slice local races, -40 pub_sub!)
        z_slice = ax.dsl.zeros((rows, HIDDEN // CORES), ax.fp32)
        acc_init = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)
    else:
        sh_out_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_4x8_sho_{tag}")
        ax.dsl.move(sh_out_c, r=sh_out_sh[:, h_sl])
        sh_out_sh = pub_sub(sh_out_sh)
        if core == 0:
            acc_init = ax.dsl.create_tensor((rows, HIDDEN), ax.fp32)
            ax.dsl.move(sh_out_sh, r=acc_init)
        else:
            acc_init = ax.dsl.zeros((rows, HIDDEN), ax.fp32)

    # 3) Globally deduplicated EP-4 Expert Loop across all 32 rows!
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
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    core_rev_i = ax.dsl.full((1,), ax.int32, CORES - 1 - core)
    core_trips = ax.dsl.maximum(
        ax.dsl.floor(ax.dsl.mul(ax.dsl.add(active_cnt_i, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)),
        zero_i,
    )

    if use_compact:
        # Descending-count Snake EP-4 load balancing (balances heavy experts across all 4 cores!)
        _, sorted_e = ax.dsl.topk(ax.dsl.cast(e_counts, dtype=ax.fp32).reshape(1, MOE_EXPERTS), k=MOE_EXPERTS, dim=-1)
        sorted_e = sorted_e.reshape(MOE_EXPERTS)
        mt_i = ax.dsl.full((1,), ax.int32, m_tile)
        mt_m1_i = ax.dsl.full((1,), ax.int32, m_tile - 1)
        inv_mt_f = ax.dsl.full((1,), ax.fp32, 1.0 / m_tile)
        half_f = ax.dsl.full((1,), ax.fp32, 0.5)
        lanes_mt = ax.dsl.from_numpy(np.arange(m_tile, dtype=np.int32))
        sink_mt = ax.dsl.from_numpy(np.arange(rows, rows + m_tile, dtype=np.int32))

        def _ep4_compact_body(k_idx, acc_cur):
            half_k = ax.dsl.floor(ax.dsl.mul(k_idx, half_f, output_dtype=ax.fp32))
            is_odd = ax.dsl.sub(k_idx, ax.dsl.mul(half_k, two_i, output_dtype=ax.int32), output_dtype=ax.int32)
            lane = ax.dsl.add(
                ax.dsl.mul(core_i, ax.dsl.sub(one_i, is_odd, output_dtype=ax.int32), output_dtype=ax.int32),
                ax.dsl.mul(core_rev_i, is_odd, output_dtype=ax.int32),
                output_dtype=ax.int32,
            )
            u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), lane, output_dtype=ax.int32)
            e_id = ax.dsl.index_select(sorted_e, u_idx, dim=0)
            le_id = ax.dsl.add(layer_base, e_id, output_dtype=ax.int32)

            # Load expert weights ONCE into OCM (reuse across all ceil(n_hits / m_tile) active-row tiles!)
            w_gu = ax.dsl.index_select(gu_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
            s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
            s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
            w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
            s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
            s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

            # Compact active rows for this expert (~1.6 rows avg -> 1 tile of m_tile=4 for ~95% of experts!)
            pres_row = ax.dsl.index_select(pres_u8, e_id, dim=0).reshape(rows)
            hit_rows, nh_u = ax.dsl.nonzero(pres_row)
            nh = ax.dsl.cast(nh_u, dtype=ax.int32)
            n_tiles = ax.dsl.floor(ax.dsl.mul(ax.dsl.add(nh, mt_m1_i, output_dtype=ax.int32), inv_mt_f, output_dtype=ax.fp32))
            max_hi = ax.dsl.maximum(ax.dsl.sub(nh, one_i, output_dtype=ax.int32), zero_i)
            rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows)

            def _tile_body(t_idx, a_cur):
                pos_t = ax.dsl.add(ax.dsl.mul(t_idx, mt_i, output_dtype=ax.int32), lanes_mt, output_dtype=ax.int32)
                v_t = ax.dsl.clip(ax.dsl.sub(nh, pos_t, output_dtype=ax.int32), min=0, max=1)
                raw_r = ax.dsl.index_select(hit_rows, ax.dsl.minimum(pos_t, max_hi), dim=0)
                dst_r = ax.dsl.add(
                    ax.dsl.mul(raw_r, v_t, output_dtype=ax.int32),
                    ax.dsl.mul(sink_mt, ax.dsl.sub(one_i, v_t, output_dtype=ax.int32), output_dtype=ax.int32),
                    output_dtype=ax.int32,
                )
                x_sub = ax.dsl.index_select(x_mixed, raw_r, dim=0)
                gu_raw = _mm_nvfp4(x_sub, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(m_tile, 2, MOE_INTER)
                g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(m_tile, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
                u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(m_tile, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
                act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
                dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
                rw_t = ax.dsl.mul(
                    ax.dsl.index_select(rw_e, raw_r, dim=0),
                    ax.dsl.cast(v_t, dtype=ax.fp32),
                    output_dtype=ax.fp32,
                ).reshape(m_tile, 1)
                old_acc = ax.dsl.index_select(a_cur, dst_r, dim=0)
                new_acc = ax.dsl.add(old_acc, ax.dsl.mul(dn_val, rw_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
                ax.dsl.select_scatter(new_acc, dst_r, dim=0, r=a_cur)
                return (a_cur,)

            (acc_cur,) = ax.dsl.range(
                ax.dsl.zeros((1,), ax.int32), zero_i, n_tiles, one_i,
                _tile_body, acc_cur, unroll_factor=1,
            )
            return (acc_cur,)

        (acc_c_pad,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero_i, core_trips, one_i,
            _ep4_compact_body, acc_init, unroll_factor=1,
        )
        acc_c = acc_c_pad[0:rows, :]
    else:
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

    out_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_4x8_out_{tag}")
    ax.dsl.move(acc_c.reshape(1, rows, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)
