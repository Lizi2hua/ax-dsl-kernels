"""Fused 40-Layer 4-Core Multi-Slot Batched Decode Kernel (B=1..8) for Qwen4-35B-A3B on AX8860P.

Single NPU launch decodes up to 8 independent concurrent user slots x 1 token each:
  - Block 0 (Layers 0..3) explicit with Branch-Parallel Multi-Slot PLE before Layer 1.
  - Blocks 1..9 (Layers 4..39) in ONE compact dynamic ax.dsl.range(blk, 1, 10, 1) loop.
  - Dense weights (HC, PLE, GDN QKVZ/ab/O, QSA QGKV/idx/O, MoE Router/Shared, Final HC,
    NVFP4 LM Head) are read ONCE across all B=1..8 active users!
  - MoE experts are globally deduplicated across all active users via ax.dsl.nonzero
    with dynamic active_slots masking (zero wasted experts on inactive lanes!).
  - Persistent state pools (gdn_state_pool, gdn_conv_pool, ple_state_pool, qsa_cache,
    qsa_index_cache, qsa_raw_tail) are updated IN-PLACE directly inside llama.cpp-axera's
    contiguous multi-slot CMM pools (ZERO extra host copy!).
  - Outputs: argmax_ids_out [8] INT32, argmax_vals_out [8] FP32, h_final_out [8, 2048] BF16
    (for non-greedy sampling fallback via qwen4_lm_head8).
"""
from __future__ import annotations

import os
import axnn.dsl as ax
from qwen4_batch8_ops import (
    B_MAX,
    CORES,
    HIDDEN,
    MOE_EXPERTS,
    MOE_SH_INTER,
    gdn_batch8_layer,
    hc_read_bp,
    hc_read_bp_prefetch,
    hc_write_bp,
    ld_dyn0,
    moe_batch8_layer,
    ple_batch8_bp,
    qsa_batch8_layer,
    streaming_lm_head_argmax,
)


def _run_gdn_moe_b8(
    x_c, li, gi, active_slots, slot_ids, state_active_f,
    gdn_state_pool, gdn_conv_pool,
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
):
    use_pf = os.environ.get("AXDSL_B8_PREFETCH", "1") != "0"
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

    mixed_a, w_inj_a, pf_g = hc_read_bp_prefetch(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_s, hc_attn_up, hc_attn_up_s, hc_attn_inject,
        li, core, f"{tag}_ha", rows=B_MAX, prefetch_fn=_pf_gdn if use_pf else None,
    )
    attn_out = gdn_batch8_layer(
        mixed_a, gi, active_slots, slot_ids, state_active_f,
        gdn_state_pool, gdn_conv_pool,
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
        li, core, f"{tag}_hf", rows=B_MAX, prefetch_fn=_pf_moe if use_pf else None,
    )
    ffn_out = moe_batch8_layer(
        mixed_f, li, active_slots,
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
        core, f"{tag}_moe", rows=B_MAX, prefetched=pf_m,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


def _run_qsa_moe_b8(
    x_c, li, qi, active_slots,
    positions, kv_lengths, cache_locations, pages_ocm,
    q_cos, q_sin, index_cos, index_sin,
    qsa_cache, qsa_index_cache, qsa_raw_tail,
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
    use_pf = os.environ.get("AXDSL_B8_PREFETCH", "1") != "0"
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
        li, core, f"{tag}_ha", rows=B_MAX, prefetch_fn=_pf_qsa if use_pf else None,
    )
    attn_out = qsa_batch8_layer(
        mixed_a, qi, active_slots,
        positions, kv_lengths, cache_locations, pages_ocm,
        q_cos, q_sin, index_cos, index_sin,
        qsa_cache, qsa_index_cache, qsa_raw_tail,
        qsa_w_q, qsa_w_q_s, qsa_w_k, qsa_w_k_s, qsa_w_v, qsa_w_v_s, qsa_w_o, qsa_w_o_s,
        qsa_w_index_qk, qsa_w_index_qk_s,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
        core, f"{tag}_qsa", prefetched=pf_q,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_bp_prefetch(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_s, hc_ffn_up, hc_ffn_up_s, hc_ffn_inject,
        li, core, f"{tag}_hf", rows=B_MAX, prefetch_fn=_pf_moe if use_pf else None,
    )
    ffn_out = moe_batch8_layer(
        mixed_f, li, active_slots,
        moe_route, moe_route_s, moe_route_s2,
        moe_shared_gate,
        moe_sh_gp, moe_sh_gp_s, moe_sh_up, moe_sh_up_s, moe_sh_dn, moe_sh_dn_s,
        moe_exp_gu, moe_exp_gu_s, moe_exp_gu_s2,
        moe_exp_dn, moe_exp_dn_s, moe_exp_dn_s2,
        core, f"{tag}_moe", rows=B_MAX, prefetched=pf_m,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


@ax.builder(run_mode="CRUN")
def dec_loop40_batch8(
    # --- Runtime dynamic inputs ---
    tok_embd_in,       # [8, 2048] BF16
    ple_embd,          # [1, 8, 2048] BF16
    active_slots,      # [1] INT32 (1..8)
    slot_ids,          # [8] INT32 (0..7; inactive lanes repeat slot_ids[0])
    state_active_f,    # [8] FP32 (0.0 on c0==0 else 1.0)
    positions,         # [8] INT32
    kv_lengths,        # [8] INT32 (positions[b] + 1)
    cache_locations,   # [8, 2] INT32 ([p0_b, off0_b])
    pages,             # [8, 1024] INT32
    q_cos, q_sin,      # [8, 32] BF16
    index_cos, index_sin,  # [8, 32] BF16 (block RoPE for positions[b] // 4)
    # --- Persistent multi-slot state pools (MUTATED IN-PLACE!) ---
    gdn_state_pool,    # [8, 30, 32, 128, 128] FP32
    gdn_conv_pool,     # [8, 30, 3, 8192] BF16
    ple_state_pool,    # [8, 9, 8192] BF16
    qsa_cache,         # [10240, 2, 256, 2, 256] BF16
    qsa_index_cache,   # [10240, 64, 128] BF16
    qsa_raw_tail,      # [10240, 4, 128] BF16
    # --- Target Qwen4 weight banks (exact qwen4exp-banks.json shapes!) ---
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
    # --- Streaming NVFP4 LM Head (shared with dflash2-npu-banks.bin!) ---
    lm_head_w,         # [248320, 1024] NVFP4 packed
    lm_head_s,         # [248320, 128] FP8 E4M3
    lm_head_s2,        # [1] FP32
    # --- Outputs ---
    argmax_ids_out,    # [8] INT32
    argmax_vals_out,   # [8] FP32
    h_final_out,       # [8, 2048] BF16
):
    core = ax.program_id(0)
    col_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    # Load small per-call metadata once into OCM (~33 KB total)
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

    x_c = ax.dsl.cast(ax.dsl.load(tok_embd_in), dtype=ax.fp32)  # [8, 2048] FP32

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

    # --- Block 0 (Explicit: Layer 0 -> Multi-Slot PLE -> Layer 1 -> Layer 2 -> Layer 3) ---
    x_c = _run_gdn_moe_b8(
        x_c, ax.dsl.full((1,), ax.int32, 0), ax.dsl.full((1,), ax.int32, 0),
        as_ocm, sids_ocm, sa_ocm, gdn_state_pool, gdn_conv_pool,
        *common_weights, *gdn_weights, *moe_weights, core, "b0_l0",
    )
    x_c = ple_batch8_bp(
        x_c, ple_embd, as_ocm, sids_ocm, sa_ocm,
        ple_key, ple_key_s, ple_value, ple_value_s,
        ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv, ple_state_pool, core,
    )
    x_c = _run_gdn_moe_b8(
        x_c, ax.dsl.full((1,), ax.int32, 1), ax.dsl.full((1,), ax.int32, 1),
        as_ocm, sids_ocm, sa_ocm, gdn_state_pool, gdn_conv_pool,
        *common_weights, *gdn_weights, *moe_weights, core, "b0_l1",
    )
    x_c = _run_gdn_moe_b8(
        x_c, ax.dsl.full((1,), ax.int32, 2), ax.dsl.full((1,), ax.int32, 2),
        as_ocm, sids_ocm, sa_ocm, gdn_state_pool, gdn_conv_pool,
        *common_weights, *gdn_weights, *moe_weights, core, "b0_l2",
    )
    x_c = _run_qsa_moe_b8(
        x_c, ax.dsl.full((1,), ax.int32, 3), ax.dsl.full((1,), ax.int32, 0),
        as_ocm, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm,
        qcos_ocm, qsin_ocm, icos_ocm, isin_ocm,
        qsa_cache, qsa_index_cache, qsa_raw_tail,
        *common_weights, *qsa_weights, *moe_weights, core, "b0_l3",
    )

    # --- Blocks 1..9 (Dynamic compact Range -> Layers 4..39) ---
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    four_i = ax.dsl.full((1,), ax.int32, 4)

    def _block_body(blk, xc_in):
        l0 = ax.dsl.mul(blk, four_i, output_dtype=ax.int32)
        g0 = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
        xc_cur = _run_gdn_moe_b8(
            xc_in, l0, g0, as_ocm, sids_ocm, sa_ocm, gdn_state_pool, gdn_conv_pool,
            *common_weights, *gdn_weights, *moe_weights, core, "r_s0",
        )
        xc_cur = _run_gdn_moe_b8(
            xc_cur, ax.dsl.add(l0, one_i, output_dtype=ax.int32), ax.dsl.add(g0, one_i, output_dtype=ax.int32),
            as_ocm, sids_ocm, sa_ocm, gdn_state_pool, gdn_conv_pool,
            *common_weights, *gdn_weights, *moe_weights, core, "r_s1",
        )
        xc_cur = _run_gdn_moe_b8(
            xc_cur, ax.dsl.add(l0, two_i, output_dtype=ax.int32), ax.dsl.add(g0, two_i, output_dtype=ax.int32),
            as_ocm, sids_ocm, sa_ocm, gdn_state_pool, gdn_conv_pool,
            *common_weights, *gdn_weights, *moe_weights, core, "r_s2",
        )
        xc_cur = _run_qsa_moe_b8(
            xc_cur, ax.dsl.add(l0, three_i, output_dtype=ax.int32), blk,
            as_ocm, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm,
            qcos_ocm, qsin_ocm, icos_ocm, isin_ocm,
            qsa_cache, qsa_index_cache, qsa_raw_tail,
            *common_weights, *qsa_weights, *moe_weights, core, "r_s3",
        )
        return (xc_cur,)

    (x_c,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        one_i,
        ax.dsl.full((1,), ax.int32, 10),
        one_i,
        _block_body,
        x_c,
        unroll_factor=1,
    )

    # Final Branch-Parallel HC readout -> h_final [8, 2048] BF16
    h_final, _ = hc_read_bp(
        x_c, final_hc_norm, final_hc_down, final_hc_down_s, final_hc_up, final_hc_up_s, None,
        None, core, "fin", rows=B_MAX,
    )
    ax.dsl.store(h_final[:, col_sl], r=h_final_out[:, col_sl])

    # Fused Streaming NVFP4 LM Head + Online 4-core Argmax!
    streaming_lm_head_argmax(
        h_final, lm_head_w, lm_head_s, lm_head_s2, core,
        argmax_ids_out, argmax_vals_out, rows=B_MAX, tile_n=1024, unroll_n=2,
    )

    return argmax_ids_out, argmax_vals_out, h_final_out
