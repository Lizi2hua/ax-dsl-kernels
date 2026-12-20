"""Fused 48-Layer 4-Core Lossless Verify8 Kernel for Qwen3.8-Flash-Next (125B-A6B) + DFlash2 on AX8860P.

Single NPU launch per speculative round:
  - Block 0 (Layers 0..3) explicit with Branch-Parallel PLE right before Layer 1.
  - Segments 0 (Blocks 1..3), 1 (Blocks 4..7), 2 (Blocks 8..11) in 3 compact dynamic Range loops
    binding experts_seg0..2.bin with ZERO extra target weight CMM!
  - Exact on-chip 5-layer tap capture at completed layers [5, 15, 25, 35, 45] averaged over
    the 4 HC branches (`mean(4 branches)` per qwen38-dflash2-capture.patch) + fc.weight projection
    -> ctx_raw_out [8, 2560] BF16 ready for Draft!
  - Final Branch-Parallel HC readout + fused streaming NVFP4 LM Head (true-scale, no dummy norm!)
    + online 4-core argmax -> argmax_ids_out [8] INT32 + h_final_out [8, 2560] BF16.
  - Also exports `q38fn_lm_head8` for non-greedy temperature sampling fallback.
"""
from __future__ import annotations

import math
import axnn.dsl as ax
from q38fn_verify8_ops import (
    CORES,
    HIDDEN,
    HIDDEN_PER_CORE,
    T,
    capture_hc_mean_tap,
    gdn_verify8_layer,
    hc_read_bp_nvfp4,
    hc_write_bp,
    ld_dyn0,
    moe_verify8_layer,
    ple_bp_bf16,
    qsa_verify8_layer,
    streaming_lm_head_argmax,
)


def _is_eq_i32(x, val):
    one = ax.dsl.full((1,), ax.int32, 1)
    d = ax.dsl.sub(x, ax.dsl.full((1,), ax.int32, val), output_dtype=ax.int32)
    return ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(d, d, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)


def _run_gdn_moe(
    x_c, gi, sb, nprev_i, sa_f, vr_i,
    gdn_states, gdn_hc, gdn_w, gdn_moe,
    exp_gate, exp_down,
    core, tag,
    tap_active=None, tap_slot=None, dflash_fc_w=None, ctx_acc_c=None,
):
    (
        gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s, gdn_attn_write, gdn_attn_write_s,
        gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s, gdn_mlp_write, gdn_mlp_write_s,
        gdn_nvfp4_scales2,
    ) = gdn_hc

    mixed_a, w_inj_a = hc_read_bp_nvfp4(
        x_c, gdn_attn_norm, gdn_attn_down, gdn_attn_down_s, gdn_attn_up, gdn_attn_up_s,
        gdn_attn_write, gdn_attn_write_s, gdn_nvfp4_scales2, 1, 2, 3, gi, core, f"{tag}_ha", rows=T,
    )
    attn_out = gdn_verify8_layer(
        mixed_a, gi, nprev_i, sa_f, *gdn_states, *gdn_w, core, f"{tag}_gdn", rows=T,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f = hc_read_bp_nvfp4(
        x_c, gdn_mlp_norm, gdn_mlp_down, gdn_mlp_down_s, gdn_mlp_up, gdn_mlp_up_s,
        gdn_mlp_write, gdn_mlp_write_s, gdn_nvfp4_scales2, 5, 6, 7, gi, core, f"{tag}_hf", rows=T,
    )
    (
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, w_sh_gp_s2,
        w_sh_up, w_sh_up_s, w_sh_up_s2,
        w_sh_dn, w_sh_dn_s, w_sh_dn_s2,
        w_exp_gu_s, w_exp_gu_s2, w_exp_dn_s, w_exp_dn_s2,
    ) = gdn_moe
    ffn_out = moe_verify8_layer(
        mixed_f, gi, sb, vr_i,
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, ld_dyn0(w_sh_gp_s2, gi),
        w_sh_up, w_sh_up_s, ld_dyn0(w_sh_up_s2, gi),
        w_sh_dn, w_sh_dn_s, ld_dyn0(w_sh_dn_s2, gi),
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe", rows=T,
    )
    x_c = hc_write_bp(x_c, ffn_out, w_inj_f)

    if tap_active is not None:
        ctx_acc_c = capture_hc_mean_tap(x_c, tap_active, tap_slot, dflash_fc_w, ctx_acc_c, core, tag, rows=T)
    return x_c, ctx_acc_c


def _run_qsa_moe(
    x_c, qi, sb,
    pos_ocm, kvl_ocm, vr_i, cloc_ocm, pages_ocm,
    qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm,
    qsa_states, qsa_hc, qsa_w, qsa_moe,
    exp_gate, exp_down,
    core, tag,
    tap_active=None, tap_slot=None, dflash_fc_w=None, ctx_acc_c=None,
):
    (
        qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s, qsa_attn_write, qsa_attn_write_s,
        qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s, qsa_mlp_write, qsa_mlp_write_s,
        qsa_nvfp4_scales2,
    ) = qsa_hc

    mixed_a, w_inj_a = hc_read_bp_nvfp4(
        x_c, qsa_attn_norm, qsa_attn_down, qsa_attn_down_s, qsa_attn_up, qsa_attn_up_s,
        qsa_attn_write, qsa_attn_write_s, qsa_nvfp4_scales2, 1, 2, 3, qi, core, f"{tag}_ha", rows=T,
    )
    attn_out = qsa_verify8_layer(
        mixed_a, qi, pos_ocm, kvl_ocm, vr_i, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm,
        *qsa_states, *qsa_w, core, f"{tag}_qsa", rows=T,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f = hc_read_bp_nvfp4(
        x_c, qsa_mlp_norm, qsa_mlp_down, qsa_mlp_down_s, qsa_mlp_up, qsa_mlp_up_s,
        qsa_mlp_write, qsa_mlp_write_s, qsa_nvfp4_scales2, 5, 6, 7, qi, core, f"{tag}_hf", rows=T,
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
        mixed_f, qi, sb, vr_i,
        w_route, w_route_s, w_route_s2, w_sh_gate,
        w_sh_gp, w_sh_gp_s, q_s2[14:15],
        w_sh_up, w_sh_up_s, q_s2[15:16],
        w_sh_dn, w_sh_dn_s, q_s2[16:17],
        exp_gate, w_exp_gu_s, w_exp_gu_s2,
        exp_down, w_exp_dn_s, w_exp_dn_s2,
        core, f"{tag}_moe", rows=T,
    )
    x_c = hc_write_bp(x_c, ffn_out, w_inj_f)

    if tap_active is not None:
        ctx_acc_c = capture_hc_mean_tap(x_c, tap_active, tap_slot, dflash_fc_w, ctx_acc_c, core, tag, rows=T)
    return x_c, ctx_acc_c


@ax.builder(run_mode="CRUN")
def q38fn_verify8_fused(
    # --- Runtime dynamic inputs ---
    tok_embd_in,       # [8, 2560] BF16
    ple_embd,          # [8, 2560] BF16
    nprev_i,           # [1] INT32 (0..8)
    state_active_f,    # [1] FP32 (0.0 on c0==0, 1.0 otherwise)
    verify_rows,       # [1] INT32 (1..8)
    positions,         # [8] INT32
    kv_length,         # [1] INT32
    cache_location,    # [2] INT32 ([c0 // 256, c0 % 256])
    pages,             # [1024] INT32
    q_cos, q_sin,      # [8, 32] BF16
    index_cos, index_sin,  # [4, 32] BF16
    cos_block_base,    # [1] INT32
    # --- Persistent shared state banks (in-place with decode & prefill!) ---
    gdn_state,         # [36, 1, 48, 128, 128] FP32
    gdn_q_conv_state,  # [36, 1, 3, 2048] BF16
    gdn_k_conv_state,  # [36, 1, 3, 2048] BF16
    gdn_v_conv_state,  # [36, 1, 3, 6144] BF16
    ple_state,         # [9, 4, 2560] BF16 (READ-ONLY!)
    qsa_cache,         # [12288, 2, 256, 2, 256] BF16
    qsa_index_cache,   # [12288, 64, 128] BF16
    qsa_raw_tail,      # [12288, 4, 128] BF16 (READ-ONLY!)
    # --- Previous round GDN rank-1 delta banks (READ-ONLY) ---
    prev_k_bank,       # [36, 48, 8, 128] BF16
    prev_u_bank,       # [36, 48, 8, 128] FP32
    prev_g_bank,       # [36, 48, 8] FP32
    prev_conv_bank,    # [36, 8, 10240] BF16
    # --- PLE weights (zero-copy dense.bin) ---
    ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight,
    # --- GDN HC + Final HC weights (zero-copy dense.bin) ---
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
    # --- Outputs ---
    argmax_ids_out,    # [8] INT32
    argmax_vals_out,   # [8] FP32
    ctx_raw_out,       # [8, 2560] BF16
    h_final_out,       # [8, 2560] BF16
    ple_norm_out,      # [8, 4, 2560] BF16
    qsa_tail_rows_out, # [8, 12, 4, 128] BF16
    out_k_bank,        # [36, 48, 8, 128] BF16
    out_u_bank,        # [36, 48, 8, 128] FP32
    out_g_bank,        # [36, 48, 8] FP32
    out_conv_bank,     # [36, 8, 10240] BF16
):
    core = ax.program_id(0)
    col_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)

    nprev_ocm = ax.dsl.load(nprev_i)
    sa_ocm = ax.dsl.load(state_active_f)
    vr_ocm = ax.dsl.load(verify_rows)
    pos_ocm = ax.dsl.load(positions)
    kvl_ocm = ax.dsl.load(kv_length)
    cloc_ocm = ax.dsl.load(cache_location)
    pages_ocm = ax.dsl.load(pages)
    qcos_ocm = ax.dsl.load(q_cos)
    qsin_ocm = ax.dsl.load(q_sin)
    icos_ocm = ax.dsl.load(index_cos)
    isin_ocm = ax.dsl.load(index_sin)
    cbb_ocm = ax.dsl.load(cos_block_base)

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in), dtype=ax.fp32)
    ctx_acc_c = ax.dsl.zeros((T, HIDDEN_PER_CORE), ax.fp32)

    gdn_states = (
        gdn_state, gdn_q_conv_state, gdn_k_conv_state, gdn_v_conv_state,
        prev_k_bank, prev_u_bank, prev_g_bank, prev_conv_bank,
        out_k_bank, out_u_bank, out_g_bank, out_conv_bank,
    )
    qsa_states = (qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out)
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
    four_i = ax.dsl.full((1,), ax.int32, 4)

    # --- Block 0 (Explicit: Layer 0 -> PLE -> Layer 1 -> Layer 2 -> Layer 3) ---
    x_c, _ = _run_gdn_moe(x_c, zero_i, zero_i, nprev_ocm, sa_ocm, vr_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, expert_gate_0_0, expert_down_0_0, core, "b0_l0")
    x_c = ple_bp_bf16(x_c, ple_embd, ple_key, ple_value, ple_key_norm, ple_query_norm, ple_conv_norm, ple_conv_weight, ple_state, ple_norm_out, core, rows=T)
    x_c, _ = _run_gdn_moe(x_c, one_i, zero_i, nprev_ocm, sa_ocm, vr_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, expert_gate_0_1, expert_down_0_1, core, "b0_l1")
    x_c, _ = _run_gdn_moe(x_c, two_i, zero_i, nprev_ocm, sa_ocm, vr_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, expert_gate_0_2, expert_down_0_2, core, "b0_l2")
    x_c, _ = _run_qsa_moe(x_c, zero_i, zero_i, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm, qsa_states, qsa_hc, qsa_w, qsa_moe, expert_gate_0_3, expert_down_0_3, core, "b0_l3")

    # Helper to emit a compact dynamic Range over blocks within one expert segment
    def _run_segment(seg_id, blk_start, sb_start, sb_stop, exps, tap_p1_sb, tap_p1_slot, tap_p3_sb, tap_p3_slot, xc_in, ca_in):
        eg0, ed0, eg1, ed1, eg2, ed2, eg3, ed3 = exps
        b_base = ax.dsl.full((1,), ax.int32, blk_start)

        def _body(sb, xc_cur, ca_cur):
            blk = ax.dsl.add(b_base, sb, output_dtype=ax.int32)
            g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
            xc_cur, _ = _run_gdn_moe(xc_cur, g0, sb, nprev_ocm, sa_ocm, vr_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, eg0, ed0, core, f"s{seg_id}_p0")
            p1_act = _is_eq_i32(sb, tap_p1_sb) if tap_p1_sb is not None else None
            p1_sl = ax.dsl.full((1,), ax.int32, tap_p1_slot) if tap_p1_slot is not None else None
            xc_cur, ca_cur = _run_gdn_moe(
                xc_cur, ax.dsl.add(g0, one_i, output_dtype=ax.int32), sb, nprev_ocm, sa_ocm, vr_ocm,
                gdn_states, gdn_hc, gdn_w, gdn_moe, eg1, ed1, core, f"s{seg_id}_p1",
                tap_active=p1_act, tap_slot=p1_sl, dflash_fc_w=dflash_fc_w, ctx_acc_c=ca_cur,
            )
            xc_cur, _ = _run_gdn_moe(xc_cur, ax.dsl.add(g0, two_i, output_dtype=ax.int32), sb, nprev_ocm, sa_ocm, vr_ocm, gdn_states, gdn_hc, gdn_w, gdn_moe, eg2, ed2, core, f"s{seg_id}_p2")
            p3_act = _is_eq_i32(sb, tap_p3_sb) if tap_p3_sb is not None else None
            p3_sl = ax.dsl.full((1,), ax.int32, tap_p3_slot) if tap_p3_slot is not None else None
            xc_cur, ca_cur = _run_qsa_moe(
                xc_cur, blk, sb, pos_ocm, kvl_ocm, vr_ocm, cloc_ocm, pages_ocm,
                qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm,
                qsa_states, qsa_hc, qsa_w, qsa_moe, eg3, ed3, core, f"s{seg_id}_p3",
                tap_active=p3_act, tap_slot=p3_sl, dflash_fc_w=dflash_fc_w, ctx_acc_c=ca_cur,
            )
            return xc_cur, ca_cur

        return ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            ax.dsl.full((1,), ax.int32, sb_start),
            ax.dsl.full((1,), ax.int32, sb_stop),
            one_i, _body, xc_in, ca_in, unroll_factor=1,
        )

    # Seg 0: Blocks 1..3 (sb=1..3) -> taps at Layer 5 (sb=1, p1 -> slot 0) & Layer 15 (sb=3, p3 -> slot 1)
    x_c, ctx_acc_c = _run_segment(
        0, 0, 1, 4,
        (expert_gate_0_0, expert_down_0_0, expert_gate_0_1, expert_down_0_1, expert_gate_0_2, expert_down_0_2, expert_gate_0_3, expert_down_0_3),
        1, 0, 3, 1, x_c, ctx_acc_c,
    )
    # Seg 1: Blocks 4..7 (sb=0..3) -> tap at Layer 25 (blk=6, sb=2, p1 -> slot 2)
    x_c, ctx_acc_c = _run_segment(
        1, 4, 0, 4,
        (expert_gate_1_0, expert_down_1_0, expert_gate_1_1, expert_down_1_1, expert_gate_1_2, expert_down_1_2, expert_gate_1_3, expert_down_1_3),
        2, 2, None, None, x_c, ctx_acc_c,
    )
    # Seg 2: Blocks 8..11 (sb=0..3) -> taps at Layer 35 (blk=8, sb=0, p3 -> slot 3) & Layer 45 (blk=11, sb=3, p1 -> slot 4)
    x_c, ctx_acc_c = _run_segment(
        2, 8, 0, 4,
        (expert_gate_2_0, expert_down_2_0, expert_gate_2_1, expert_down_2_1, expert_gate_2_2, expert_down_2_2, expert_gate_2_3, expert_down_2_3),
        3, 4, 0, 3, x_c, ctx_acc_c,
    )

    ax.dsl.store(ax.dsl.cast(ctx_acc_c, dtype=ax.bf16), r=ctx_raw_out[:, col_sl])

    # Final Branch-Parallel HC readout (true scale, NO dummy RMSNorm!)
    h_final, _ = hc_read_bp_nvfp4(
        x_c, final_gr_norm, final_gr_down, final_gr_down_s, final_gr_up, final_gr_up_s,
        None, None, final_gr_nvfp4_scales2, 1, 2, None, None, core, "fin", rows=T,
    )
    ax.dsl.store(h_final[:, col_sl], r=h_final_out[:, col_sl])

    streaming_lm_head_argmax(
        h_final, lm_head_w, lm_head_s, lm_head_s2, core,
        argmax_ids_out, argmax_vals_out, rows=T, tile_n=1024, unroll_n=2,
    )
    return (
        argmax_ids_out, argmax_vals_out, ctx_raw_out, h_final_out,
        ple_norm_out, qsa_tail_rows_out,
        out_k_bank, out_u_bank, out_g_bank, out_conv_bank,
    )


@ax.builder(run_mode="CRUN")
def q38fn_lm_head8(
    h_final_in,    # [8, 2560] BF16
    lm_head_w,     # [248320, 1280] NVFP4 packed
    lm_head_s,     # [248320, 160] FP8 E4M3
    lm_head_s2,    # [1] FP32
    logits_out,    # [8, 248320] FP32
):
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
