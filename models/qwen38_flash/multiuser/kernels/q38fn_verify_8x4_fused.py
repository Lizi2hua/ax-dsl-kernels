"""Fused 48-Layer 4-Core Multi-Slot Verify 8x4 Kernel (S=1..8 x T=4 = 32 rows) + LM Head 32 for Qwen3.8-Flash-Next (125B-A6B) on AX8860P.

Single NPU launch verifies up to 8 concurrent users x 4 speculative tokens = 32 rows across all 48 layers:
  - Serves BOTH np=2..4 (16 active rows) and np=5..8 (32 active rows) with exact row_active_i [32] MoE masking!
  - 100% lossless (DISABLE_BF16_NMC=1), drop-in compatible with dense.bin, experts_seg0..2.bin,
    dflash2-npu-banks.bin, and contiguous multi-slot CMM pools.
  - Seamless transitions Verify8 (T=8) <-> Verify_8x4 (T=4) via shared DELTA_T=8 ping-pong delta pools!
  - Exact on-chip 5-layer tap capture at completed layers [5, 15, 25, 35, 45] (`mean(4 HC branches)` + fc)
    -> ctx_raw_out [8, 4, 2560] BF16 ready for q38fn_dflash2_draft_8x4!
  - Also exports `q38fn_lm_head32` for non-greedy temperature sampling across 32 rows.
"""
from __future__ import annotations

import math
import numpy as np
import axnn.dsl as ax
from q38fn_verify_8x4_ops import (
    CORES,
    HIDDEN,
    HIDDEN_PER_CORE,
    ROWS_8X4,
    S_MAX_8X4,
    T_8X4,
    capture_hc_mean_tap,
    gdn_8x4_layer,
    hc_read_bp_nvfp4,
    hc_write_bp,
    ld_dyn0,
    moe_8x4_layer,
    ple_8x4_bp_bf16,
    qsa_8x4_layer,
    streaming_lm_head_argmax,
)


def _is_eq_i32(x, val):
    one = ax.dsl.full((1,), ax.int32, 1)
    d = ax.dsl.sub(x, ax.dsl.full((1,), ax.int32, val), output_dtype=ax.int32)
    return ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(d, d, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)


def _run_gdn_moe_8x4(
    x_c, gi, sb,
    gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe,
    exp_gate, exp_down,
    core, tag,
    tap_active=None, tap_slot=None, dflash_fc_w=None, ctx_acc_c=None,
):
    as_ocm, sids_ocm, nprev_ocm, sa_ocm, pdel_ocm, odel_ocm, row_active_i = gdn_meta
    (
        gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s, gdn_attn_write, gdn_attn_write_s,
        gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s, gdn_mlp_write, gdn_mlp_write_s,
        gdn_nvfp4_scales2,
    ) = gdn_hc

    mixed_a, w_inj_a = hc_read_bp_nvfp4(
        x_c, gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s,
        gdn_attn_write, gdn_attn_write_s, gdn_nvfp4_scales2, 1, 2, 3, gi, core, f"{tag}_ha", rows=ROWS_8X4,
    )
    attn_out = gdn_8x4_layer(
        mixed_a, gi, as_ocm, sids_ocm, nprev_ocm, sa_ocm, pdel_ocm, odel_ocm,
        *gdn_pools, *gdn_w, core, f"{tag}_gdn",
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f = hc_read_bp_nvfp4(
        x_c, gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s,
        gdn_mlp_write, gdn_mlp_write_s, gdn_nvfp4_scales2, 5, 6, 7, gi, core, f"{tag}_hf", rows=ROWS_8X4,
    )
    (
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, w_sh_gp_s2,
        w_sh_up, w_sh_up_s, w_sh_up_s2,
        w_sh_dn, w_sh_dn_s, w_sh_dn_s2,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = gdn_moe
    ffn_out = moe_8x4_layer(
        mixed_f, gi, sb, row_active_i,
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, ld_dyn0(w_sh_gp_s2, gi),
        w_sh_up, w_sh_up_s, ld_dyn0(w_sh_up_s2, gi),
        w_sh_dn, w_sh_dn_s, ld_dyn0(w_sh_dn_s2, gi),
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe",
    )
    x_c = hc_write_bp(x_c, ffn_out, w_inj_f)

    if tap_active is not None:
        ctx_acc_c = capture_hc_mean_tap(x_c, tap_active, tap_slot, dflash_fc_w, ctx_acc_c, core, tag, rows=ROWS_8X4)
    return x_c, ctx_acc_c


def _run_qsa_moe_8x4(
    x_c, qi, sb,
    qsa_meta, qsa_pools, qsa_hc, qsa_w, qsa_moe,
    exp_gate, exp_down,
    core, tag,
    tap_active=None, tap_slot=None, dflash_fc_w=None, ctx_acc_c=None,
):
    as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i = qsa_meta
    (
        qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s, qsa_attn_write, qsa_attn_write_s,
        qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s, qsa_mlp_write, qsa_mlp_write_s,
        qsa_nvfp4_scales2,
    ) = qsa_hc

    mixed_a, w_inj_a = hc_read_bp_nvfp4(
        x_c, qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s,
        qsa_attn_write, qsa_attn_write_s, qsa_nvfp4_scales2, 1, 2, 3, qi, core, f"{tag}_ha", rows=ROWS_8X4,
    )
    attn_out = qsa_8x4_layer(
        mixed_a, qi, as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm,
        *qsa_pools, *qsa_w, core, f"{tag}_qsa",
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f = hc_read_bp_nvfp4(
        x_c, qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s,
        qsa_mlp_write, qsa_mlp_write_s, qsa_nvfp4_scales2, 5, 6, 7, qi, core, f"{tag}_hf", rows=ROWS_8X4,
    )
    (
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s,
        w_sh_up, w_sh_up_s,
        w_sh_dn, w_sh_dn_s,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = qsa_moe
    q_s2 = ld_dyn0(qsa_nvfp4_scales2, qi)
    ffn_out = moe_8x4_layer(
        mixed_f, qi, sb, row_active_i,
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, q_s2[14:15],
        w_sh_up, w_sh_up_s, q_s2[15:16],
        w_sh_dn, w_sh_dn_s, q_s2[16:17],
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe",
    )
    x_c = hc_write_bp(x_c, ffn_out, w_inj_f)

    if tap_active is not None:
        ctx_acc_c = capture_hc_mean_tap(x_c, tap_active, tap_slot, dflash_fc_w, ctx_acc_c, core, tag, rows=ROWS_8X4)
    return x_c, ctx_acc_c


@ax.builder(run_mode="CRUN")
def q38fn_verify_8x4_fused(
    # --- Runtime dynamic inputs (S=1..8 slots x T=4 rows = 32 rows) ---
    tok_embd_in,       # [8, 4, 2560] BF16
    ple_embd,          # [8, 4, 2560] BF16
    active_slots,      # [1] INT32 (1..8)
    slot_ids,          # [8] INT32 (0..7)
    nprev_i,           # [8] INT32 (0..8 per slot)
    state_active_f,    # [8] FP32
    verify_rows,       # [8] INT32 (1..4 per slot)
    prev_delta_idx,    # [8] INT32 (0..15)
    out_delta_idx,     # [8] INT32 (0..15)
    positions,         # [8, 4] INT32
    kv_lengths,        # [8] INT32
    cache_locations,   # [8, 2] INT32
    pages,             # [8, 1024] INT32
    q_cos, q_sin,      # [8, 4, 32] BF16
    index_cos, index_sin,  # [8, 4, 32] BF16
    cos_block_base,    # [8] INT32
    # --- Persistent multi-slot state pools ---
    gdn_state_pool,    # [8, 36, 48, 128, 128] FP32
    gdn_q_conv_pool,   # [8, 36, 3, 2048] BF16
    gdn_k_conv_pool,   # [8, 36, 3, 2048] BF16
    gdn_v_conv_pool,   # [8, 36, 3, 6144] BF16
    ple_state_pool,    # [8, 9, 4, 2560] BF16 (READ-ONLY!)
    qsa_cache,         # [12288, 2, 256, 2, 256] BF16
    qsa_index_cache,   # [12288, 64, 128] BF16
    qsa_raw_tail,      # [12288, 4, 128] BF16 (READ-ONLY!)
    delta_k_pool,      # [16, 36, 48, 8, 128] BF16
    delta_u_pool,      # [16, 36, 48, 8, 128] FP32
    delta_g_pool,      # [16, 36, 48, 8] FP32
    delta_conv_pool,   # [16, 36, 8, 10240] BF16
    # --- PLE weights (zero-copy dense.bin) ---
    ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight,
    # --- HC + Final HC weights (zero-copy dense.bin) ---
    gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s, gdn_attn_write, gdn_attn_write_s,
    gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s, gdn_mlp_write, gdn_mlp_write_s,
    gdn_nvfp4_scales2,
    qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s, qsa_attn_write, qsa_attn_write_s,
    qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s, qsa_mlp_write, qsa_mlp_write_s,
    qsa_nvfp4_scales2,
    final_gr_norm, final_gr_down, final_gr_down_s, final_gr_up, final_gr_up_s, final_gr_nvfp4_scales2,
    # --- GDN attention weights ---
    gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
    gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
    gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
    gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
    gdn_w_a, gdn_w_a_s, gdn_w_a_s2,
    gdn_w_b, gdn_w_b_s, gdn_w_b_s2,
    gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
    gdn_a_log, gdn_dt_bias, gdn_o_norm_w,
    gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    # --- QSA attention weights ---
    qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
    qsa_w_index_qk,
    qsa_w_q_norm, qsa_w_k_norm, qsa_w_index_q_norm, qsa_w_index_k_norm,
    # --- MoE router + shared + expert scale banks ---
    gdn_w_route, gdn_w_scale_route, gdn_w_scale2_route, gdn_shared_expert_gate,
    gdn_w_sh_gate, gdn_w_sh_gate_s, gdn_w_sh_gate_s2,
    gdn_w_sh_up, gdn_w_sh_up_s, gdn_w_sh_up_s2,
    gdn_w_sh_down, gdn_w_sh_down_s, gdn_w_sh_down_s2,
    gdn_w_scale_gate, gdn_w_scale2_gate, gdn_w_scale_down, gdn_w_scale2_down,
    qsa_w_route, qsa_w_scale_route, qsa_w_scale2_route, qsa_shared_expert_gate,
    qsa_w_sh_gate, qsa_w_sh_gate_s,
    qsa_w_sh_up, qsa_w_sh_up_s,
    qsa_w_sh_down, qsa_w_sh_down_s,
    qsa_w_scale_gate, qsa_w_scale2_gate, qsa_w_scale_down, qsa_w_scale2_down,
    # --- 3 expert segments (zero-copy experts_seg0..2.bin!) ---
    expert_gate_0_0, expert_down_0_0, expert_gate_0_1, expert_down_0_1,
    expert_gate_0_2, expert_down_0_2, expert_gate_0_3, expert_down_0_3,
    expert_gate_1_0, expert_down_1_0, expert_gate_1_1, expert_down_1_1,
    expert_gate_1_2, expert_down_1_2, expert_gate_1_3, expert_down_1_3,
    expert_gate_2_0, expert_down_2_0, expert_gate_2_1, expert_down_2_1,
    expert_gate_2_2, expert_down_2_2, expert_gate_2_3, expert_down_2_3,
    # --- DFlash2 on-chip fc projection + LM head (zero-copy dense.bin) ---
    dflash_fc_w,       # [5, 2560, 2560] BF16
    lm_head_w,         # [248320, 1280] NVFP4 packed
    lm_head_s,         # [248320, 160] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # --- Outputs (6) ---
    argmax_ids_out,    # [8, 4] INT32
    argmax_vals_out,   # [8, 4] FP32
    ctx_raw_out,       # [8, 4, 2560] BF16
    h_final_out,       # [8, 4, 2560] BF16
    ple_norm_out,      # [8, 4, 4, 2560] BF16
    qsa_tail_rows_out, # [8, 4, 12, 4, 128] BF16
):
    core = ax.program_id(0)
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)

    as_ocm = ax.dsl.load(active_slots)
    sids_ocm = ax.dsl.load(slot_ids)
    nprev_ocm = ax.dsl.load(nprev_i)
    sa_ocm = ax.dsl.load(state_active_f)
    vr_ocm = ax.dsl.load(verify_rows)
    pdel_ocm = ax.dsl.load(prev_delta_idx)
    odel_ocm = ax.dsl.load(out_delta_idx)
    pos_ocm = ax.dsl.load(positions)
    kvl_ocm = ax.dsl.load(kv_lengths)
    cloc_ocm = ax.dsl.load(cache_locations)
    pages_ocm = ax.dsl.load(pages)
    qcos_ocm = ax.dsl.load(q_cos)
    qsin_ocm = ax.dsl.load(q_sin)
    icos_ocm = ax.dsl.load(index_cos)
    isin_ocm = ax.dsl.load(index_sin)
    cbb_ocm = ax.dsl.load(cos_block_base)

    # Exact per-row [32] active mask: (s < active_slots) AND (r < verify_rows[s])
    s_map_32 = ax.dsl.from_numpy(np.repeat(np.arange(S_MAX_8X4, dtype=np.int32), T_8X4))
    r_map_32 = ax.dsl.from_numpy(np.tile(np.arange(T_8X4, dtype=np.int32), S_MAX_8X4))
    vr_32 = ax.dsl.index_select(vr_ocm, s_map_32, dim=0)
    row_active_i = ax.dsl.mul(
        ax.dsl.clip(ax.dsl.sub(as_ocm, s_map_32, output_dtype=ax.int32), min=0, max=1),
        ax.dsl.clip(ax.dsl.sub(vr_32, r_map_32, output_dtype=ax.int32), min=0, max=1),
        output_dtype=ax.int32,
    )

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in.reshape(ROWS_8X4, HIDDEN)), dtype=ax.fp32)
    ctx_acc_c = ax.dsl.zeros((ROWS_8X4, HIDDEN_PER_CORE), ax.fp32)

    gdn_meta = (as_ocm, sids_ocm, nprev_ocm, sa_ocm, pdel_ocm, odel_ocm, row_active_i)
    qsa_meta = (as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i)
    gdn_pools = (
        gdn_state_pool, gdn_q_conv_pool, gdn_k_conv_pool, gdn_v_conv_pool,
        delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool,
    )
    qsa_pools = (qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out)
    gdn_hc = (
        gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s, gdn_attn_write, gdn_attn_write_s,
        gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s, gdn_mlp_write, gdn_mlp_write_s,
        gdn_nvfp4_scales2,
    )
    qsa_hc = (
        qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s, qsa_attn_write, qsa_attn_write_s,
        qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s, qsa_mlp_write, qsa_mlp_write_s,
        qsa_nvfp4_scales2,
    )
    gdn_w = (
        gdn_w_q, gdn_w_q_s, gdn_w_q_s2, gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
        gdn_w_v, gdn_w_v_s, gdn_w_v_s2, gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
        gdn_w_a, gdn_w_a_s, gdn_w_a_s2, gdn_w_b, gdn_w_b_s, gdn_w_b_s2,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm_w,
        gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    )
    qsa_w = (
        qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s, qsa_nvfp4_scales2,
        qsa_w_index_qk,
        qsa_w_q_norm, qsa_w_k_norm, qsa_w_index_q_norm, qsa_w_index_k_norm,
    )
    gdn_moe = (
        gdn_w_route, gdn_w_scale_route, gdn_w_scale2_route, gdn_shared_expert_gate,
        gdn_w_sh_gate, gdn_w_sh_gate_s, gdn_w_sh_gate_s2,
        gdn_w_sh_up, gdn_w_sh_up_s, gdn_w_sh_up_s2,
        gdn_w_sh_down, gdn_w_sh_down_s, gdn_w_sh_down_s2,
        gdn_w_scale_gate, gdn_w_scale2_gate, gdn_w_scale_down, gdn_w_scale2_down,
    )
    qsa_moe = (
        qsa_w_route, qsa_w_scale_route, qsa_w_scale2_route, qsa_shared_expert_gate,
        qsa_w_sh_gate, qsa_w_sh_gate_s,
        qsa_w_sh_up, qsa_w_sh_up_s,
        qsa_w_sh_down, qsa_w_sh_down_s,
        qsa_w_scale_gate, qsa_w_scale2_gate, qsa_w_scale_down, qsa_w_scale2_down,
    )

    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)

    # --- Block 0 (Explicit: Layer 0 -> PLE 8x4 -> Layer 1 -> Layer 2 -> Layer 3) ---
    x_c, _ = _run_gdn_moe_8x4(x_c, zero_i, zero_i, gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe, expert_gate_0_0, expert_down_0_0, core, "b0_l0")
    x_c = ple_8x4_bp_bf16(
        x_c, ple_embd, as_ocm, sids_ocm, sa_ocm,
        ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight,
        ple_state_pool, ple_norm_out, core,
    )
    x_c, _ = _run_gdn_moe_8x4(x_c, one_i, zero_i, gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe, expert_gate_0_1, expert_down_0_1, core, "b0_l1")
    x_c, _ = _run_gdn_moe_8x4(x_c, two_i, zero_i, gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe, expert_gate_0_2, expert_down_0_2, core, "b0_l2")
    x_c, _ = _run_qsa_moe_8x4(x_c, zero_i, zero_i, qsa_meta, qsa_pools, qsa_hc, qsa_w, qsa_moe, expert_gate_0_3, expert_down_0_3, core, "b0_l3")

    def _run_segment(seg_id, blk_start, sb_start, sb_stop, exps, tap_p1_sb, tap_p1_slot, tap_p3_sb, tap_p3_slot, xc_in, ca_in):
        eg0, ed0, eg1, ed1, eg2, ed2, eg3, ed3 = exps
        b_base = ax.dsl.full((1,), ax.int32, blk_start)

        def _body(sb, xc_cur, ca_cur):
            blk = ax.dsl.add(b_base, sb, output_dtype=ax.int32)
            g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
            xc_cur, _ = _run_gdn_moe_8x4(xc_cur, g0, sb, gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe, eg0, ed0, core, f"s{seg_id}_p0")
            p1_act = _is_eq_i32(sb, tap_p1_sb) if tap_p1_sb is not None else None
            p1_sl = ax.dsl.full((1,), ax.int32, tap_p1_slot) if tap_p1_slot is not None else None
            xc_cur, ca_cur = _run_gdn_moe_8x4(
                xc_cur, ax.dsl.add(g0, one_i, output_dtype=ax.int32), sb,
                gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe, eg1, ed1, core, f"s{seg_id}_p1",
                tap_active=p1_act, tap_slot=p1_sl, dflash_fc_w=dflash_fc_w, ctx_acc_c=ca_cur,
            )
            xc_cur, _ = _run_gdn_moe_8x4(xc_cur, ax.dsl.add(g0, two_i, output_dtype=ax.int32), sb, gdn_meta, gdn_pools, gdn_hc, gdn_w, gdn_moe, eg2, ed2, core, f"s{seg_id}_p2")
            p3_act = _is_eq_i32(sb, tap_p3_sb) if tap_p3_sb is not None else None
            p3_sl = ax.dsl.full((1,), ax.int32, tap_p3_slot) if tap_p3_slot is not None else None
            xc_cur, ca_cur = _run_qsa_moe_8x4(
                xc_cur, blk, sb, qsa_meta, qsa_pools, qsa_hc, qsa_w, qsa_moe, eg3, ed3, core, f"s{seg_id}_p3",
                tap_active=p3_act, tap_slot=p3_sl, dflash_fc_w=dflash_fc_w, ctx_acc_c=ca_cur,
            )
            return xc_cur, ca_cur

        return ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.full((1,), ax.int32, sb_start),
            ax.dsl.full((1,), ax.int32, sb_stop),
            one_i, _body, xc_in, ca_in, unroll_factor=1,
        )

    # Seg 0: Blocks 1..3 (sb=1..3) -> taps at Layer 5 (slot 0) & Layer 15 (slot 1)
    x_c, ctx_acc_c = _run_segment(
        0, 0, 1, 4,
        (expert_gate_0_0, expert_down_0_0, expert_gate_0_1, expert_down_0_1, expert_gate_0_2, expert_down_0_2, expert_gate_0_3, expert_down_0_3),
        1, 0, 3, 1, x_c, ctx_acc_c,
    )
    # Seg 1: Blocks 4..7 (sb=0..3) -> tap at Layer 25 (slot 2)
    x_c, ctx_acc_c = _run_segment(
        1, 4, 0, 4,
        (expert_gate_1_0, expert_down_1_0, expert_gate_1_1, expert_down_1_1, expert_gate_1_2, expert_down_1_2, expert_gate_1_3, expert_down_1_3),
        2, 2, None, None, x_c, ctx_acc_c,
    )
    # Seg 2: Blocks 8..11 (sb=0..3) -> taps at Layer 35 (slot 3) & Layer 45 (slot 4)
    x_c, ctx_acc_c = _run_segment(
        2, 8, 0, 4,
        (expert_gate_2_0, expert_down_2_0, expert_gate_2_1, expert_down_2_1, expert_gate_2_2, expert_down_2_2, expert_gate_2_3, expert_down_2_3),
        3, 4, 0, 3, x_c, ctx_acc_c,
    )

    ax.dsl.store(ax.dsl.cast(ctx_acc_c, dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, HIDDEN_PER_CORE), r=ctx_raw_out[:, :, col_sl])

    # Final Branch-Parallel HC readout (true scale, NO dummy RMSNorm!)
    h_final, _ = hc_read_bp_nvfp4(
        x_c, final_gr_norm, final_gr_down, final_gr_down_s, final_gr_up, final_gr_up_s,
        None, None, final_gr_nvfp4_scales2, 1, 2, None, None, core, "fin", rows=ROWS_8X4,
    )
    ax.dsl.store(h_final[:, col_sl].reshape(S_MAX_8X4, T_8X4, HIDDEN_PER_CORE), r=h_final_out[:, :, col_sl])

    streaming_lm_head_argmax(
        h_final, lm_head_w, lm_head_s, lm_head_s2, core,
        argmax_ids_out.reshape(ROWS_8X4), argmax_vals_out.reshape(ROWS_8X4),
        rows=ROWS_8X4, tile_n=1024, unroll_n=2,
    )

    return (
        argmax_ids_out,
        argmax_vals_out,
        ctx_raw_out,
        h_final_out,
        ple_norm_out,
        qsa_tail_rows_out,
    )


@ax.builder(run_mode="CRUN")
def q38fn_lm_head32(
    h_final_in,    # [32, 2560] BF16
    lm_head_w,     # [248320, 1280] NVFP4 packed
    lm_head_s,     # [248320, 160] FP8 E4M3
    lm_head_s2,    # [1] FP32
    logits_out,    # [32, 248320] FP32
):
    core = ax.program_id(0)
    vocab = lm_head_w.shape[0]
    tile_n = 1024
    total_tiles = math.ceil(vocab / tile_n)

    h_loc = ax.dsl.load(h_final_in)
    s2 = ax.dsl.load(lm_head_s2)

    my_tiles = list(range(core, total_tiles, CORES))
    off0 = my_tiles[0] * tile_n
    end0 = min(vocab, off0 + tile_n)
    w_cur = ax.dsl.load(lm_head_w[off0:end0, :])
    s_cur = ax.dsl.load(lm_head_s[off0:end0, :])
    for idx, t_idx in enumerate(my_tiles):
        off = t_idx * tile_n
        end = min(vocab, off + tile_n)
        if idx + 1 < len(my_tiles):
            nxt_off = my_tiles[idx + 1] * tile_n
            nxt_end = min(vocab, nxt_off + tile_n)
            w_nxt = ax.dsl.load(lm_head_w[nxt_off:nxt_end, :])
            s_nxt = ax.dsl.load(lm_head_s[nxt_off:nxt_end, :])
        lg = ax.dsl.matmul(h_loc, w_cur, w_scale=s_cur, w_scale2=s2, transposed=True, output_dtype=ax.fp32)
        ax.dsl.store(lg, r=logits_out[:, off:end])
        if idx + 1 < len(my_tiles):
            w_cur, s_cur = w_nxt, s_nxt

    return logits_out
