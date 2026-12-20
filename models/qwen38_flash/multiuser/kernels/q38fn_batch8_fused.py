"""Fused 48-Layer 4-Core Multi-Slot Batched Decode Kernel (B=1..8) for Qwen3.8-Flash-Next (125B-A6B) on AX8860P.

Single NPU launch decodes up to 8 independent concurrent user slots x 1 token each:
  - Block 0 (Layers 0..3) explicit with Multi-Slot Branch-Parallel BF16 PLE before Layer 1.
  - Segments 0 (Blocks 1..3), 1 (Blocks 4..7), 2 (Blocks 8..11) in 3 compact dynamic Range loops
    sharing 100% of dense + experts_seg0..2 CMM banks (ZERO extra weight CMM!).
  - Slot-Parallel QSA (Core c owns slots {c, c+4} across all 24 Q heads, layer-contiguous pages).
  - Zero-spill 2-expert software-pipelined EP-4 MoE + 1-ahead streaming NVFP4 LM Head + online argmax.
  - Outputs: argmax_ids_out [8] INT32, argmax_vals_out [8] FP32, h_final_out [8, 2560] BF16
    (reuses existing q38fn_lm_head8.axmodel for non-greedy sampling!).
"""
from __future__ import annotations

import axnn.dsl as ax
from q38fn_batch8_ops import (
    B_MAX,
    HIDDEN_PER_CORE,
    gdn_batch8_layer,
    hc_read_bp_nvfp4,
    hc_write_bp,
    ld_dyn0,
    moe_verify8_layer,
    ple_batch8_bp,
    qsa_batch8_layer_slotpar,
    streaming_lm_head_argmax,
)


def _run_gdn_moe_b8(
    x_c, gi, sb, active_slots, slot_ids, state_active_f,
    gdn_states, gdn_hc, gdn_w, gdn_moe,
    exp_gate, exp_down, core, tag,
):
    (
        gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s, gdn_attn_write, gdn_attn_write_s,
        gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s, gdn_mlp_write, gdn_mlp_write_s,
        gdn_nvfp4_scales2,
    ) = gdn_hc

    mixed_a, w_inj_a = hc_read_bp_nvfp4(
        x_c, gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s,
        gdn_attn_write, gdn_attn_write_s, gdn_nvfp4_scales2, 1, 2, 3, gi, core, f"{tag}_ha", rows=B_MAX,
    )
    attn_out = gdn_batch8_layer(
        mixed_a, gi, active_slots, slot_ids, state_active_f,
        *gdn_states, *gdn_w, core, f"{tag}_gdn",
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f = hc_read_bp_nvfp4(
        x_c, gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s,
        gdn_mlp_write, gdn_mlp_write_s, gdn_nvfp4_scales2, 5, 6, 7, gi, core, f"{tag}_hf", rows=B_MAX,
    )
    (
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, w_sh_gp_s2,
        w_sh_up, w_sh_up_s, w_sh_up_s2,
        w_sh_dn, w_sh_dn_s, w_sh_dn_s2,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = gdn_moe
    ffn_out = moe_verify8_layer(
        mixed_f, gi, sb, active_slots,
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, ld_dyn0(w_sh_gp_s2, gi),
        w_sh_up, w_sh_up_s, ld_dyn0(w_sh_up_s2, gi),
        w_sh_dn, w_sh_dn_s, ld_dyn0(w_sh_dn_s2, gi),
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe", rows=B_MAX,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


def _run_qsa_moe_b8(
    x_c, qi, sb,
    active_slots, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm,
    qcos_ocm, qsin_ocm, icos_ocm, isin_ocm,
    qsa_states, qsa_hc, qsa_w, qsa_moe,
    exp_gate, exp_down, core, tag,
):
    (
        qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s, qsa_attn_write, qsa_attn_write_s,
        qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s, qsa_mlp_write, qsa_mlp_write_s,
        qsa_nvfp4_scales2,
    ) = qsa_hc

    mixed_a, w_inj_a = hc_read_bp_nvfp4(
        x_c, qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s,
        qsa_attn_write, qsa_attn_write_s, qsa_nvfp4_scales2, 1, 2, 3, qi, core, f"{tag}_ha", rows=B_MAX,
    )
    attn_out = qsa_batch8_layer_slotpar(
        mixed_a, qi, active_slots, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm,
        *qsa_states, *qsa_w, core, f"{tag}_qsa",
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f = hc_read_bp_nvfp4(
        x_c, qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s,
        qsa_mlp_write, qsa_mlp_write_s, qsa_nvfp4_scales2, 5, 6, 7, qi, core, f"{tag}_hf", rows=B_MAX,
    )
    (
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s,
        w_sh_up, w_sh_up_s,
        w_sh_dn, w_sh_dn_s,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = qsa_moe
    q_s2 = ld_dyn0(qsa_nvfp4_scales2, qi)
    ffn_out = moe_verify8_layer(
        mixed_f, qi, sb, active_slots,
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, q_s2[14:15],
        w_sh_up, w_sh_up_s, q_s2[15:16],
        w_sh_dn, w_sh_dn_s, q_s2[16:17],
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe", rows=B_MAX,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


@ax.builder(run_mode="CRUN")
def q38fn_dec_batch8(
    # --- Runtime dynamic inputs ---
    tok_embd_in,       # [8, 2560] BF16
    ple_embd,          # [8, 2560] BF16
    active_slots,      # [1] INT32 (1..8)
    slot_ids,          # [8] INT32 (0..7)
    state_active_f,    # [8] FP32 (0.0 on c0==0 else 1.0)
    positions,         # [8] INT32
    kv_lengths,        # [8] INT32 (positions[b] + 1)
    cache_locations,   # [8, 2] INT32 ([p0_b, off0_b])
    pages,             # [8, 1024] INT32
    q_cos, q_sin,      # [8, 32] BF16
    index_cos, index_sin,  # [8, 32] BF16
    # --- Persistent multi-slot state pools (MUTATED IN-PLACE!) ---
    gdn_state_pool,    # [8, 36, 48, 128, 128] FP32
    gdn_q_conv_pool,   # [8, 36, 3, 2048] BF16
    gdn_k_conv_pool,   # [8, 36, 3, 2048] BF16
    gdn_v_conv_pool,   # [8, 36, 3, 6144] BF16
    ple_state_pool,    # [8, 9, 4, 2560] BF16
    qsa_cache,         # [12288, 2, 256, 2, 256] BF16
    qsa_index_cache,   # [12288, 64, 128] BF16
    qsa_raw_tail,      # [12288, 4, 128] BF16
    # --- PLE weights ---
    ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight,
    # --- HC weights ---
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
    # --- MoE router + shared + expert scales ---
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
    # --- 3 expert segments ---
    expert_gate_0_0, expert_down_0_0, expert_gate_0_1, expert_down_0_1,
    expert_gate_0_2, expert_down_0_2, expert_gate_0_3, expert_down_0_3,
    expert_gate_1_0, expert_down_1_0, expert_gate_1_1, expert_down_1_1,
    expert_gate_1_2, expert_down_1_2, expert_gate_1_3, expert_down_1_3,
    expert_gate_2_0, expert_down_2_0, expert_gate_2_1, expert_down_2_1,
    expert_gate_2_2, expert_down_2_2, expert_gate_2_3, expert_down_2_3,
    # --- LM Head ---
    lm_head_w, lm_head_s, lm_head_s2,
    # --- Outputs (3) ---
    argmax_ids_out,    # [8] INT32
    argmax_vals_out,   # [8] FP32
    h_final_out,       # [8, 2560] BF16
):
    core = ax.program_id(0)
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)

    as_ocm = ax.dsl.load(active_slots)
    sids_ocm = ax.dsl.load(slot_ids)
    sa_ocm = ax.dsl.load(state_active_f)
    pos_ocm = ax.dsl.load(positions)
    kvl_ocm = ax.dsl.load(kv_lengths)
    cloc_ocm = ax.dsl.load(cache_locations)
    pages_ocm = ax.dsl.load(pages)
    qcos_ocm = ax.dsl.load(q_cos)
    qsin_ocm = ax.dsl.load(q_sin)
    icos_ocm = ax.dsl.load(index_cos)
    isin_ocm = ax.dsl.load(index_sin)

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in), dtype=ax.fp32)

    gdn_states = (gdn_state_pool, gdn_q_conv_pool, gdn_k_conv_pool, gdn_v_conv_pool)
    qsa_states = (qsa_cache, qsa_index_cache, qsa_raw_tail)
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

    # --- Block 0 explicit (L0 -> Multi-Slot PLE -> L1 -> L2 -> L3) ---
    x_c = _run_gdn_moe_b8(x_c, zero_i, zero_i, as_ocm, sids_ocm, sa_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, expert_gate_0_0, expert_down_0_0, core, "b0_l0")
    x_c = ple_batch8_bp(x_c, ple_embd, as_ocm, sids_ocm, sa_ocm, ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight, ple_state_pool, core)
    x_c = _run_gdn_moe_b8(x_c, one_i, zero_i, as_ocm, sids_ocm, sa_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, expert_gate_0_1, expert_down_0_1, core, "b0_l1")
    x_c = _run_gdn_moe_b8(x_c, two_i, zero_i, as_ocm, sids_ocm, sa_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, expert_gate_0_2, expert_down_0_2, core, "b0_l2")
    x_c = _run_qsa_moe_b8(x_c, zero_i, zero_i, as_ocm, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, qsa_states, qsa_hc, qsa_w, qsa_moe, expert_gate_0_3, expert_down_0_3, core, "b0_l3")

    def _run_segment(seg_id, blk_start, sb_start, sb_stop, exps, xc_in):
        eg0, ed0, eg1, ed1, eg2, ed2, eg3, ed3 = exps
        b_base = ax.dsl.full((1,), ax.int32, blk_start)

        def _body(sb, xc_cur):
            blk = ax.dsl.add(b_base, sb, output_dtype=ax.int32)
            g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
            xc_cur = _run_gdn_moe_b8(xc_cur, g0, sb, as_ocm, sids_ocm, sa_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, eg0, ed0, core, f"s{seg_id}_p0")
            xc_cur = _run_gdn_moe_b8(xc_cur, ax.dsl.add(g0, one_i, output_dtype=ax.int32), sb, as_ocm, sids_ocm, sa_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, eg1, ed1, core, f"s{seg_id}_p1")
            xc_cur = _run_gdn_moe_b8(xc_cur, ax.dsl.add(g0, two_i, output_dtype=ax.int32), sb, as_ocm, sids_ocm, sa_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, eg2, ed2, core, f"s{seg_id}_p2")
            xc_cur = _run_qsa_moe_b8(xc_cur, blk, sb, as_ocm, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, qsa_states, qsa_hc, qsa_w, qsa_moe, eg3, ed3, core, f"s{seg_id}_p3")
            return (xc_cur,)

        (xc_out,) = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.full((1,), ax.int32, sb_start),
            ax.dsl.full((1,), ax.int32, sb_stop),
            one_i, _body, xc_in, unroll_factor=1,
        )
        return xc_out

    x_c = _run_segment(0, 0, 1, 4, (expert_gate_0_0, expert_down_0_0, expert_gate_0_1, expert_down_0_1, expert_gate_0_2, expert_down_0_2, expert_gate_0_3, expert_down_0_3), x_c)
    x_c = _run_segment(1, 4, 0, 4, (expert_gate_1_0, expert_down_1_0, expert_gate_1_1, expert_down_1_1, expert_gate_1_2, expert_down_1_2, expert_gate_1_3, expert_down_1_3), x_c)
    x_c = _run_segment(2, 8, 0, 4, (expert_gate_2_0, expert_down_2_0, expert_gate_2_1, expert_down_2_1, expert_gate_2_2, expert_down_2_2, expert_gate_2_3, expert_down_2_3), x_c)

    # Final Branch-Parallel HC readout + 1-ahead streaming NVFP4 LM Head + argmax
    h_final, _ = hc_read_bp_nvfp4(
        x_c, final_gr_norm, final_gr_down, final_gr_down_s, final_gr_up, final_gr_up_s,
        None, None, final_gr_nvfp4_scales2, 1, 2, None, None, core, "fin", rows=B_MAX,
    )
    ax.dsl.store(h_final[:, col_sl], r=h_final_out[:, col_sl])

    streaming_lm_head_argmax(
        h_final, lm_head_w, lm_head_s, lm_head_s2, core,
        argmax_ids_out, argmax_vals_out, rows=B_MAX, tile_n=1024, unroll_n=2,
    )
    return argmax_ids_out, argmax_vals_out, h_final_out
