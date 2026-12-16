"""Fused 40-Layer 4-Core Multi-Slot Verify 4x8 Kernel (S=1..4 slots x T=8 = 32 rows) + LM Head32 on AX8860P.

Single NPU launch verifies up to 4 concurrent users x 8 speculative tokens = 32 rows across all 40 layers:
  - Block 0 (Layers 0..3) explicit with Branch-Parallel Multi-Slot PLE 4x8 before Layer 1.
  - Blocks 1..9 (Layers 4..39) in ONE compact dynamic ax.dsl.range(blk, 1, 10, 1) loop.
  - On-chip 5-layer DFlash2 tap capture + fc.weight [5, 2048, 2048] projection at blk=5..9
    (layers 20, 24, 28, 32, 36) -> ctx_raw_out [4, 8, 2048] BF16 ready for Draft 4x8!
  - All Dense projections read ONCE across all 32 rows; MoE globally deduplicates experts
    across all active rows using exact [32] row_active_mask (mixed verify_rows supported!).
  - Final Branch-Parallel HC readout -> h_final_out [4, 8, 2048] BF16 + fused streaming
    NVFP4 LM Head + online 4-core Argmax -> argmax_ids_out [4, 8] INT32, argmax_vals_out [4, 8] FP32.
  - Also provides qwen4_lm_head32 for fast non-greedy/grammar multi-slot logits fallback.
"""
from __future__ import annotations

import math
import os
import numpy as np
import axnn.dsl as ax
from qwen4_verify_4x8_ops import (
    CORES,
    HIDDEN,
    MOE_EXPERTS,
    MOE_SH_INTER,
    ROWS_4X8,
    S_MAX,
    T,
    gdn_4x8_layer,
    hc_read_bp,
    hc_read_bp_prefetch,
    hc_write_bp,
    ld_dyn0,
    moe_4x8_layer,
    ple_4x8_bp,
    qsa_4x8_layer,
    streaming_lm_head_argmax,
)


def _run_gdn_moe_4x8(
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
    use_pf = os.environ.get("AXDSL_V4X8_PREFETCH", "1") != "0"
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
        li, core, f"{tag}_ha", rows=ROWS_4X8, prefetch_fn=_pf_gdn if do_gdn_pf else None,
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

    attn_out = gdn_4x8_layer(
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
        li, core, f"{tag}_hf", rows=ROWS_4X8, prefetch_fn=_pf_moe if use_pf else None,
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


def _run_qsa_moe_4x8(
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
    use_pf = os.environ.get("AXDSL_V4X8_PREFETCH", "1") != "0"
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
        li, core, f"{tag}_ha", rows=ROWS_4X8, prefetch_fn=_pf_qsa if use_pf else None,
    )
    attn_out = qsa_4x8_layer(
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
        li, core, f"{tag}_hf", rows=ROWS_4X8, prefetch_fn=_pf_moe if use_pf else None,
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
def qwen4_verify_4x8_fused(
    # --- Runtime dynamic inputs (S=1..4 slots x T=8 rows = 32 rows) ---
    tok_embd_in,       # [4, 8, 2048] BF16
    ple_embd,          # [4, 8, 2048] BF16
    active_slots,      # [1] INT32 (1..4)
    slot_ids,          # [4] INT32 (0..7)
    nprev_i,           # [4] INT32 (0..8 per slot)
    state_active_f,    # [4] FP32 (0.0 on c0==0 else 1.0)
    verify_rows,       # [4] INT32 (1..8 per slot)
    prev_delta_idx,    # [4] INT32 (sid*2 + prev_buf in 0..15)
    out_delta_idx,     # [4] INT32 (sid*2 + out_buf in 0..15)
    positions,         # [4, 8] INT32
    kv_lengths,        # [4] INT32
    cache_locations,   # [4, 2] INT32
    pages,             # [4, 1024] INT32
    q_cos, q_sin,      # [4, 8, 32] BF16
    index_cos, index_sin,  # [4, 4, 32] BF16
    cos_block_base,    # [4] INT32
    # --- Persistent multi-slot state pools (exact pool_* CMM buffers!) ---
    gdn_state_pool,    # [8, 30, 32, 128, 128] FP32
    gdn_conv_pool,     # [8, 30, 3, 8192] BF16
    ple_state_pool,    # [8, 9, 8192] BF16 (READ-ONLY!)
    qsa_cache,         # [10240, 2, 256, 2, 256] BF16
    qsa_index_cache,   # [10240, 64, 128] BF16
    qsa_raw_tail,      # [10240, 4, 128] BF16 (READ-ONLY!)
    delta_k_pool,      # [16, 30, 32, 8, 128] BF16
    delta_u_pool,      # [16, 30, 32, 8, 128] FP32
    delta_g_pool,      # [16, 30, 32, 8] FP32
    delta_conv_pool,   # [16, 30, 8, 8192] BF16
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
    dflash_fc_w,       # [5, 2048, 2048] BF16
    lm_head_w,         # [248320, 1024] NVFP4 packed
    lm_head_s,         # [248320, 128] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # --- Outputs ---
    argmax_ids_out,    # [4, 8] INT32
    argmax_vals_out,   # [4, 8] FP32
    ctx_raw_out,       # [4, 8, 2048] BF16
    h_final_out,       # [4, 8, 2048] BF16
    ple_norm_out,      # [4, 8, 8192] BF16
    qsa_tail_rows_out, # [4, 8, 10, 4, 128] BF16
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
    s_map_32 = ax.dsl.from_numpy(np.repeat(np.arange(S_MAX, dtype=np.int32), T))
    r_map_32 = ax.dsl.from_numpy(np.tile(np.arange(T, dtype=np.int32), S_MAX))
    vr_32 = ax.dsl.index_select(vr_ocm, s_map_32, dim=0)
    row_active_i = ax.dsl.mul(
        ax.dsl.clip(ax.dsl.sub(as_ocm, s_map_32, output_dtype=ax.int32), min=0, max=1),
        ax.dsl.clip(ax.dsl.sub(vr_32, r_map_32, output_dtype=ax.int32), min=0, max=1),
        output_dtype=ax.int32,
    )

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in.reshape(ROWS_4X8, HIDDEN)), dtype=ax.fp32)
    ctx_acc_c = ax.dsl.zeros((ROWS_4X8, HIDDEN // CORES), ax.fp32)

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

    # --- Block 0 (Explicit: Layer 0 -> PLE 4x8 -> Layer 1 -> Layer 2 -> Layer 3) ---
    x_c, _ = _run_gdn_moe_4x8(
        x_c, ax.dsl.full((1,), ax.int32, 0), ax.dsl.full((1,), ax.int32, 0),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l0",
    )
    x_c = ple_4x8_bp(
        x_c, ple_embd, as_ocm, sids_ocm, sa_ocm,
        ple_key, ple_key_s, ple_value, ple_value_s,
        ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv, ple_state_pool, ple_norm_out, core,
    )
    x_c, _ = _run_gdn_moe_4x8(
        x_c, ax.dsl.full((1,), ax.int32, 1), ax.dsl.full((1,), ax.int32, 1),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l1",
    )
    x_c, _ = _run_gdn_moe_4x8(
        x_c, ax.dsl.full((1,), ax.int32, 2), ax.dsl.full((1,), ax.int32, 2),
        *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "b0_l2",
    )
    x_c = _run_qsa_moe_4x8(
        x_c, ax.dsl.full((1,), ax.int32, 3), ax.dsl.full((1,), ax.int32, 0),
        as_ocm, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, row_active_i,
        qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
        *common_weights, *qsa_weights, *moe_weights, core, "b0_l3",
    )

    # --- Blocks 1..9 (Dynamic compact Range -> Layers 4..39, taps at blk=5..9!) ---
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    four_i = ax.dsl.full((1,), ax.int32, 4)

    def _block_body(blk, xc_in, ca_in):
        l0 = ax.dsl.mul(blk, four_i, output_dtype=ax.int32)
        g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
        xc_cur, ca_cur = _run_gdn_moe_4x8(
            xc_in, l0, g0, *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights,
            core, "r_s0", tap_fc_w=dflash_fc_w, tap_blk=blk, ctx_acc_c=ca_in,
        )
        xc_cur, _ = _run_gdn_moe_4x8(
            xc_cur, ax.dsl.add(l0, one_i, output_dtype=ax.int32), ax.dsl.add(g0, one_i, output_dtype=ax.int32),
            *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "r_s1",
        )
        xc_cur, _ = _run_gdn_moe_4x8(
            xc_cur, ax.dsl.add(l0, two_i, output_dtype=ax.int32), ax.dsl.add(g0, two_i, output_dtype=ax.int32),
            *gdn_meta, *gdn_pools, *common_weights, *gdn_weights, *moe_weights, core, "r_s2",
        )
        xc_cur = _run_qsa_moe_4x8(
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

    ax.dsl.store(ax.dsl.cast(ctx_acc_c, dtype=ax.bf16).reshape(S_MAX, T, HIDDEN // CORES), r=ctx_raw_out[:, :, col_sl])

    h_final, _ = hc_read_bp(
        x_c, final_hc_norm, final_hc_down, final_hc_down_s, final_hc_up, final_hc_up_s, None,
        None, core, "fin", rows=ROWS_4X8,
    )
    ax.dsl.store(h_final[:, col_sl].reshape(S_MAX, T, HIDDEN // CORES), r=h_final_out[:, :, col_sl])

    streaming_lm_head_argmax(
        h_final, lm_head_w, lm_head_s, lm_head_s2, core,
        argmax_ids_out.reshape(ROWS_4X8), argmax_vals_out.reshape(ROWS_4X8),
        rows=ROWS_4X8, tile_n=1024, unroll_n=2,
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
def qwen4_lm_head32(
    h_final_in,    # [32, 2048] BF16
    lm_head_w,     # [248320, 1024] NVFP4 packed
    lm_head_s,     # [248320, 128] FP8 E4M3
    lm_head_s2,    # [1] FP32
    logits_out,    # [32, 248320] FP32
):
    """4-core streaming NVFP4 LM Head for non-greedy/grammar 4x8 multi-slot fallback."""
    core = ax.program_id(0)
    vocab = lm_head_w.shape[0]
    tile_n = 1024
    unroll_n = 2
    total_tiles = math.ceil(vocab / tile_n)
    total_groups = total_tiles // unroll_n

    h_loc = ax.dsl.load(h_final_in)
    s2 = ax.dsl.load(lm_head_s2)

    for g_idx in range(core, total_groups, CORES):
        base = g_idx * unroll_n * tile_n
        ws, ss, sls = [], [], []
        for u in range(unroll_n):
            off = base + u * tile_n
            end = min(vocab, off + tile_n)
            sls.append(slice(off, end))
            ws.append(ax.dsl.load(lm_head_w[off:end, :]))
            ss.append(ax.dsl.load(lm_head_s[off:end, :]))
        for u in range(unroll_n):
            lg = ax.dsl.matmul(h_loc, ws[u], w_scale=ss[u], w_scale2=s2, transposed=True, output_dtype=ax.fp32)
            ax.dsl.store(lg, r=logits_out[:, sls[u]])

    for t_idx in range(total_groups * unroll_n, total_tiles):
        if t_idx % CORES != core:
            continue
        off = t_idx * tile_n
        end = min(vocab, off + tile_n)
        lg = ax.dsl.matmul(
            h_loc, ax.dsl.load(lm_head_w[off:end, :]),
            w_scale=ax.dsl.load(lm_head_s[off:end, :]), w_scale2=s2,
            transposed=True, output_dtype=ax.fp32,
        )
        ax.dsl.store(lg, r=logits_out[:, off:end])

    return logits_out
