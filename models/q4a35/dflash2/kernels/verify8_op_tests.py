"""Standalone 1-layer AX-DSL test harnesses for Qwen4 Verify8 core operators."""
from __future__ import annotations

import axnn.dsl as ax
from qwen4_verify8_ops import (
    CORES,
    HIDDEN,
    T,
    gdn_verify8_layer,
    hc_read_bp,
    hc_write_bp,
    moe_verify8_layer,
    ple_bp,
    qsa_verify8_layer,
)


@ax.builder(run_mode="CRUN")
def test_gdn_verify8_kernel(
    x_mixed,          # [8, 2048] BF16
    gdn_idx,          # [1] INT32
    nprev_i,          # [1] INT32
    state_active_f,   # [1] FP32
    gdn_state,        # [1, 1, 32, 128, 128] FP32
    gdn_conv,         # [1, 1, 3, 8192] BF16
    prev_k_bank,      # [1, 32, 8, 128] BF16
    prev_u_bank,      # [1, 32, 8, 128] FP32
    prev_g_bank,      # [1, 32, 8] FP32
    prev_conv_bank,   # [1, 8, 8192] BF16
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_b,
    w_q_conv, w_k_conv, w_v_conv,
    a_log, dt_bias, o_norm,
    w_o, w_o_s, w_o_s2,
    # Outputs
    out_y,            # [8, 2048] BF16
    out_k_bank,       # [1, 32, 8, 128] BF16
    out_u_bank,       # [1, 32, 8, 128] FP32
    out_g_bank,       # [1, 32, 8] FP32
    out_conv_bank,    # [1, 8, 8192] BF16
):
    core = ax.program_id(0)
    x_ocm = ax.dsl.load(x_mixed)
    gi = ax.dsl.load(gdn_idx)
    npv = ax.dsl.load(nprev_i)
    sa = ax.dsl.load(state_active_f)
    y = gdn_verify8_layer(
        x_ocm, gi, npv, sa,
        gdn_state, gdn_conv,
        prev_k_bank, prev_u_bank, prev_g_bank, prev_conv_bank,
        out_k_bank, out_u_bank, out_g_bank, out_conv_bank,
        w_q, w_q_s, w_q_s2,
        w_k, w_k_s, w_k_s2,
        w_v, w_v_s, w_v_s2,
        w_z, w_z_s, w_z_s2,
        w_a, w_b,
        w_q_conv, w_k_conv, w_v_conv,
        a_log, dt_bias, o_norm,
        w_o, w_o_s, w_o_s2,
        core, "t0", rows=T,
    )
    sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    ax.dsl.store(y[:, sl], r=out_y[:, sl])
    return out_y, out_k_bank, out_u_bank, out_g_bank, out_conv_bank


@ax.builder(run_mode="CRUN")
def test_qsa_verify8_kernel(
    x_mixed,           # [8, 2048] BF16
    qsa_idx,           # [1] INT32
    positions,         # [8] INT32
    kv_length,         # [1] INT32
    valid_tokens,      # [1] INT32
    cache_location,    # [2] INT32
    pages,             # [32] INT32
    q_cos, q_sin,      # [8, 32] BF16
    index_cos, index_sin,  # [4, 32] BF16
    cos_block_base,    # [1] INT32
    qsa_cache,         # [200, 2, 256, 2, 256] BF16 (20 pages x 10 layers = 5120 ctx!)
    qsa_index_cache,   # [200, 64, 128] BF16
    qsa_raw_tail,      # [200, 4, 128] BF16
    w_q, w_q_s,
    w_k, w_k_s,
    w_v, w_v_s,
    w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    # Outputs
    out_y,             # [8, 2048] BF16
    qsa_tail_rows_out, # [8, 10, 4, 128] BF16
):
    core = ax.program_id(0)
    y = qsa_verify8_layer(
        ax.dsl.load(x_mixed),
        ax.dsl.load(qsa_idx),
        ax.dsl.load(positions),
        ax.dsl.load(kv_length),
        ax.dsl.load(valid_tokens),
        ax.dsl.load(cache_location),
        ax.dsl.load(pages),
        ax.dsl.load(q_cos), ax.dsl.load(q_sin),
        ax.dsl.load(index_cos), ax.dsl.load(index_sin),
        ax.dsl.load(cos_block_base),
        qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
        w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
        w_index_qk, w_index_qk_s,
        q_norm, k_norm, index_q_norm, index_k_norm,
        core, "q0", rows=T,
    )
    sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    ax.dsl.store(y[:, sl], r=out_y[:, sl])
    return out_y, qsa_tail_rows_out


@ax.builder(run_mode="CRUN")
def test_hc_ple_moe_verify8_kernel(
    res_in,            # [8, 4, 2048] FP32
    layer_idx,         # [1] INT32
    verify_rows,       # [1] INT32
    ple_embd,          # [1, 8, 2048] BF16
    ple_key, ple_key_s,
    ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv,
    ple_conv, ple_state_in,
    hc_norm, hc_down, hc_down_s, hc_up, hc_up_s, hc_inject,
    w_route, w_route_s, w_route_s2,
    w_sh_gate,
    w_sh_gp, w_sh_gp_s,
    w_sh_up, w_sh_up_s,
    w_sh_dn, w_sh_dn_s,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    # Outputs
    res_out,           # [8, 4, 2048] FP32
    mixed_out,         # [8, 2048] BF16
    ffn_out_save,      # [8, 2048] BF16
    ple_norm_out,      # [8, 8192] BF16
):
    core = ax.program_id(0)
    li = ax.dsl.load(layer_idx)
    vr = ax.dsl.load(verify_rows)

    # Branch-Parallel ownership: Core c loads ONLY its own branch c [8, 2048] FP32!
    x_c = ax.dsl.load(res_in[:, core : core + 1, :].reshape(T, HIDDEN))
    x_c = ple_bp(
        x_c, ple_embd,
        ple_key, ple_key_s, ple_value, ple_value_s,
        ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv, ple_state_in, ple_norm_out, core, rows=T,
    )
    mixed, w_inj_c = hc_read_bp(
        x_c, hc_norm, hc_down, hc_down_s, hc_up, hc_up_s, hc_inject, li, core, "h0", rows=T,
    )
    ffn = moe_verify8_layer(
        mixed, li, vr,
        w_route, w_route_s, w_route_s2,
        w_sh_gate,
        w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
        w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
        w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
        core, "m0", rows=T,
    )
    x_c = hc_write_bp(x_c, ffn, w_inj_c)

    ax.dsl.store(x_c.reshape(T, 1, HIDDEN), r=res_out[:, core : core + 1, :])
    sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))
    ax.dsl.store(mixed[:, sl], r=mixed_out[:, sl])
    ax.dsl.store(ffn[:, sl], r=ffn_out_save[:, sl])
    return res_out, mixed_out, ffn_out_save, ple_norm_out
