"""Fused 40-Layer 4-Core Multi-Slot Verify 8x4 Kernel (S=1..8 slots x T=4 = 32 rows) on AX8860P.

Single NPU launch verifies up to 8 concurrent users x 4 speculative tokens = 32 rows across all 40 layers:
  - Cuts 8-user speculative weight traffic nearly in HALF (1 pass ~14.4 GB vs 2x verify_4x8 ~25.2 GB)!
  - Shares 100% of persistent CMM pools (gdn_state, gdn_conv, ple_state, delta_*, qsa_*) and
    qwen4_lm_head32 with verify_4x8 (ZERO extra persistent CMM!).
  - Uses SSA-concat Zero-Barrier Shared Expert + unroll=2 EP-4 MoE + Slot-Parallel QSA.
"""
from __future__ import annotations

import os
import numpy as np
import axnn.dsl as ax
from qwen4_verify_8x4_ops import (
    CORES,
    HIDDEN,
    MOE_EXPERTS,
    MOE_SH_INTER,
    ROWS_8X4,
    S_MAX_8X4,
    T_8X4,
    gdn_8x4_layer,
    hc_read_bp,
    hc_read_bp_prefetch,
    hc_write_bp,
    ld_dyn0,
    moe_4x8_layer,
    ple_8x4_bp,
    qsa_8x4_layer,
    streaming_lm_head_argmax,
)


def _run_gdn_moe_8x4(
    x_c, li, gi,
    active_slots, slot_ids, nprev_i, state_active_f, prev_delta_idx, out_delta_idx, row_active_i,
    gdn_state_pool, gdn_conv_pool, delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool,
    hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
    gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
    gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
    gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
    gdn_w_a, gdn_w_b,
    gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
    gdn_a_log, gdn_dt_bias, gdn_o_norm,
    gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    moe_route, moe_route_s, moe_route_s2,
    moe_shared_gate,
    moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
    moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
    moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    core, tag,
    tap_fc_w=None, tap_blk=None, ctx_acc_c=None,
):
    use_pf = os.environ.get("AXDSL_V8X4_PREFETCH", "1") != "0"
    v_sl = slice(core * 1024, (core + 1) * 1024)
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_gdn():
        return (
            ld_dyn0(gdn_w_v[:, v_sl, :], gi),
            ld_dyn0(gdn_w_v_s[:, v_sl, :], gi),
            ld_dyn0(gdn_w_v_s2, gi),
            ld_dyn0(gdn_w_z[:, v_sl, :], gi),
            ld_dyn0(gdn_w_z_s[:, v_sl, :], gi),
            ld_dyn0(gdn_w_z_s2, gi),
        )

    def _pf_moe():
        return (
            ld_dyn0(moe_route[:, e_sl, :], li),
            ld_dyn0(moe_sh_gp[:, sh_sl, :], li),
            ld_dyn0(moe_sh_gp_s[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up_s[:, sh_sl, :], li),
        )

    # Guard against live-prefetch OCM spill across if_op(_do_tap) (which loads 2.0 MB fc_bank)
    do_gdn_pf = use_pf and (tap_fc_w is None)
    mixed_a, w_inj_a, pf_g = hc_read_bp_prefetch(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        li, core, f"{tag}_ha", rows=ROWS_8X4, prefetch_fn=_pf_gdn if do_gdn_pf else None,
    )
    if tap_fc_w is not None and tap_blk is not None and ctx_acc_c is not None:
        tap_active = ax.dsl.clip(ax.dsl.sub(tap_blk, ax.dsl.full((1,), ax.int32, 4), output_dtype=ax.int32), min=0, max=1)
        tap_slot = ax.dsl.clip(ax.dsl.sub(tap_blk, ax.dsl.full((1,), ax.int32, 5), output_dtype=ax.int32), min=0, max=4)
        col_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

        def _do_tap(cond, t_slot, m_in, fc_bank, c_acc):
            fw = ld_dyn0(fc_bank[:, col_sl, :], t_slot)
            part = ax.dsl.matmul(m_in, fw, transposed=True, output_dtype=ax.fp32)
            ax.dsl.add(c_acc, part, output_dtype=ax.fp32, r=c_acc)
            return (c_acc,)

        def _no_tap(cond, t_slot, m_in, fc_bank, c_acc):
            ax.dsl.add(c_acc, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32, r=c_acc)
            return (c_acc,)

        (ctx_acc_c,) = ax.dsl.if_op(
            tap_active, None, _do_tap, _no_tap,
            tap_active, tap_slot, mixed_a, tap_fc_w, ctx_acc_c,
        )

    attn_out = gdn_8x4_layer(
        mixed_a, gi, active_slots, slot_ids, nprev_i, state_active_f, prev_delta_idx, out_delta_idx,
        gdn_state_pool, gdn_conv_pool, delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool,
        gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
        gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
        gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
        gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
        gdn_w_a, gdn_w_b,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm,
        gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
        core, f"{tag}_gdn", prefetched=pf_g,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_bp_prefetch(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
        li, core, f"{tag}_hf", rows=ROWS_8X4, prefetch_fn=_pf_moe if use_pf else None,
    )
    ffn_out = moe_4x8_layer(
        mixed_f, li, row_active_i,
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
        core, f"{tag}_moe", prefetched=pf_m,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f), ctx_acc_c


def _run_qsa_moe_8x4(
    x_c, li, qi,
    active_slots, positions, kv_lengths, verify_rows, cache_locations, pages_ocm,
    q_cos, q_sin, index_cos, index_sin, cos_block_base, row_active_i,
    qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
    hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
    qsa_w_index_qk, qsa_w_index_qk_s,
    qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    moe_route, moe_route_s, moe_route_s2,
    moe_shared_gate,
    moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
    moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
    moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    core, tag,
):
    use_pf = os.environ.get("AXDSL_V8X4_PREFETCH", "1") != "0"
    sl0 = slice(core * 2048, core * 2048 + 1024)
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_qsa():
        return (ld_dyn0(qsa_w_q[:, sl0, :], qi), ld_dyn0(qsa_w_q_s[:, sl0, :], qi))

    def _pf_moe():
        return (
            ld_dyn0(moe_route[:, e_sl, :], li),
            ld_dyn0(moe_sh_gp[:, sh_sl, :], li),
            ld_dyn0(moe_sh_gp_s[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up[:, sh_sl, :], li),
            ld_dyn0(moe_sh_up_s[:, sh_sl, :], li),
        )

    mixed_a, w_inj_a, pf_q = hc_read_bp_prefetch(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        li, core, f"{tag}_ha", rows=ROWS_8X4, prefetch_fn=_pf_qsa if use_pf else None,
    )
    attn_out = qsa_8x4_layer(
        mixed_a, qi, active_slots, positions, kv_lengths, verify_rows, cache_locations, pages_ocm,
        q_cos, q_sin, index_cos, index_sin, cos_block_base,
        qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
        qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
        qsa_w_index_qk, qsa_w_index_qk_s,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
        core, f"{tag}_qsa", prefetched=pf_q,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_bp_prefetch(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
        li, core, f"{tag}_hf", rows=ROWS_8X4, prefetch_fn=_pf_moe if use_pf else None,
    )
    ffn_out = moe_4x8_layer(
        mixed_f, li, row_active_i,
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
        core, f"{tag}_moe", prefetched=pf_m,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


@ax.builder(run_mode="CRUN")
def qwen4_verify_8x4_fused(
    # --- Runtime dynamic inputs (S=1..8 slots x T=4 rows = 32 rows) ---
    tok_embd_in,       # [8, 4, 2048] BF16
    ple_embd,          # [8, 4, 2048] BF16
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
    gdn_state_pool,
    gdn_conv_pool,
    ple_state_pool,
    qsa_cache,
    qsa_index_cache,
    qsa_raw_tail,
    delta_k_pool,
    delta_u_pool,
    delta_g_pool,
    delta_conv_pool,
    # --- Target Qwen4 weight banks ---
    ple_key, ple_key_s,
    ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv,
    ple_conv,
    hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    final_hc_norm, final_hc_down, final_hc_down_s, final_hc_up, final_hc_up_s,
    gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
    gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
    gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
    gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
    gdn_w_a, gdn_w_b,
    gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
    gdn_a_log, gdn_dt_bias, gdn_o_norm,
    gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
    qsa_w_index_qk, qsa_w_index_qk_s,
    qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    moe_route, moe_route_s, moe_route_s2,
    moe_shared_gate,
    moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
    moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
    moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    # --- DFlash2 on-chip fc + NVFP4 LM Head ---
    dflash_fc_w,
    lm_head_w,
    lm_head_s,
    lm_head_s2,
    # --- Outputs ---
    argmax_ids_out,    # [8, 4] INT32
    argmax_vals_out,   # [8, 4] FP32
    ctx_raw_out,       # [8, 4, 2048] BF16
    h_final_out,       # [8, 4, 2048] BF16
    ple_norm_out,      # [8, 4, 8192] BF16
    qsa_tail_rows_out, # [8, 4, 10, 4, 128] BF16
):
    core = ax.program_id(0)
    col_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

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

    # Precompute exact per-row [32] active mask: (s < active_slots) AND (r < verify_rows[s])
    s_map_32 = ax.dsl.from_numpy(np.repeat(np.arange(S_MAX_8X4, dtype=np.int32), T_8X4))
    r_map_32 = ax.dsl.from_numpy(np.tile(np.arange(T_8X4, dtype=np.int32), S_MAX_8X4))
    vr_32 = ax.dsl.index_select(vr_ocm, s_map_32, dim=0)
    row_active_i = ax.dsl.mul(
        ax.dsl.clip(ax.dsl.sub(as_ocm, s_map_32, output_dtype=ax.int32), min=0, max=1),
        ax.dsl.clip(ax.dsl.sub(vr_32, r_map_32, output_dtype=ax.int32), min=0, max=1),
        output_dtype=ax.int32,
    )

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in.reshape(ROWS_8X4, HIDDEN)), dtype=ax.fp32)
    ctx_acc_c = ax.dsl.zeros((ROWS_8X4, HIDDEN // CORES), ax.fp32)

    common_weights = (
        hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
    )
    gdn_weights = (
        gdn_w_q, gdn_w_q_s, gdn_w_q_s2,
        gdn_w_k, gdn_w_k_s, gdn_w_k_s2,
        gdn_w_v, gdn_w_v_s, gdn_w_v_s2,
        gdn_w_z, gdn_w_z_s, gdn_w_z_s2,
        gdn_w_a, gdn_w_b,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm,
        gdn_w_o, gdn_w_o_s, gdn_w_o_s2,
    )
    qsa_weights = (
        qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
        qsa_w_index_qk, qsa_w_index_qk_s,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    )
    moe_weights = (
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
    )
    gdn_pools = (gdn_state_pool, gdn_conv_pool, delta_k_pool, delta_u_pool, delta_g_pool, delta_conv_pool)
    gdn_meta = (as_ocm, sids_ocm, nprev_ocm, sa_ocm, pdel_ocm, odel_ocm, row_active_i)

    # Block 0 (Explicit: Layer 0 -> PLE 8x4 -> Layer 1 -> Layer 2 -> Layer 3)
    x_c, _ = _run_gdn_moe_8x4(
        x_c, ax.dsl.full((1,), ax.int32, 0), ax.dsl.full((1,), ax.int32, 0),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l0",
    )
    x_c = ple_8x4_bp(
        x_c, ple_embd, as_ocm, sids_ocm, sa_ocm,
        ple_key, ple_key_s, ple_value, ple_value_s,
        ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv, ple_state_pool, ple_norm_out, core,
    )
    x_c, _ = _run_gdn_moe_8x4(
        x_c, ax.dsl.full((1,), ax.int32, 1), ax.dsl.full((1,), ax.int32, 1),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l1",
    )
    x_c, _ = _run_gdn_moe_8x4(
        x_c, ax.dsl.full((1,), ax.int32, 2), ax.dsl.full((1,), ax.int32, 2),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l2",
    )
    x_c = _run_qsa_moe_8x4(
        x_c, ax.dsl.full((1,), ax.int32, 3), ax.dsl.full((1,), ax.int32, 0),
        as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i,
        qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
        *common_weights, *qsa_weights, *moe_weights, core, "b0_l3",
    )

    # Blocks 1..9 (Layers 4..39, taps at blk=5..9)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    four_i = ax.dsl.full((1,), ax.int32, 4)

    def _block_body(blk, xc_in, ca_in):
        l0 = ax.dsl.mul(blk, four_i, output_dtype=ax.int32)
        g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
        xc_cur, ca_cur = _run_gdn_moe_8x4(
            xc_in, l0, g0, *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights,
            core, "r_s0", tap_fc_w=dflash_fc_w, tap_blk=blk, ctx_acc_c=ca_in,
        )
        xc_cur, _ = _run_gdn_moe_8x4(
            xc_cur, ax.dsl.add(l0, one_i, output_dtype=ax.int32), ax.dsl.add(g0, one_i, output_dtype=ax.int32),
            *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "r_s1",
        )
        xc_cur, _ = _run_gdn_moe_8x4(
            xc_cur, ax.dsl.add(l0, two_i, output_dtype=ax.int32), ax.dsl.add(g0, two_i, output_dtype=ax.int32),
            *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "r_s2",
        )
        xc_cur = _run_qsa_moe_8x4(
            xc_cur, ax.dsl.add(l0, three_i, output_dtype=ax.int32), blk,
            as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
            qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i,
            qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
            *common_weights, *qsa_weights, *moe_weights, core, "r_s3",
        )
        return xc_cur, ca_cur

    x_c, ctx_acc_c = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), one_i, ax.dsl.full((1,), ax.int32, 10), one_i,
        _block_body, x_c, ctx_acc_c, unroll_factor=1,
    )

    ax.dsl.store(ax.dsl.cast(ctx_acc_c, dtype=ax.bf16).reshape(S_MAX_8X4, T_8X4, HIDDEN // CORES), r=ctx_raw_out[:, :, col_sl])

    h_final, _ = hc_read_bp(
        x_c, final_hc_norm, final_hc_down, final_hc_down_s, final_hc_up, final_hc_up_s, None,
        None, core, "fin", rows=ROWS_8X4,
    )
    ax.dsl.store(h_final[:, col_sl].reshape(S_MAX_8X4, T_8X4, HIDDEN // CORES), r=h_final_out[:, :, col_sl])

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
