"""Qwen3.8-27B ragged mixed step (roles ``mixed.step.t128`` / ``mixed.step``): a 128 / 256-row packed page.

One page holds the rows of several requests: prefill chunks of several tokens plus 1-token decodes, packed
back to back with a row offset table (``qo_indptr``) instead of a fixed stride. The GDN sublayers run
``gdn_mixed`` (``ax_kernels.attention.gdn_mixed``), the GQA sublayer ``flash_attn_mixed_fp8`` (Qwen3.6's), the MLP
the 27B's dense SwiGLU. ``x`` is the page's input and ``output`` its output.

Upstream ``gdn_mixed`` writes the updated state in place only if the stage's ``*_out`` entries alias its ``*_in``
entries, so the stages get those aliases added before anything runs.
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.gdn_mixed import gdn_mixed
from ax_kernels.config import RUN_MODE
from ax_kernels.models.common.mlp import dense_mlp
from ax_kernels.models.weights import block_layer, block_stages

from kernels.mixed_step_llama import flash_attn_mixed_fp8


@ax.builder(run_mode=RUN_MODE)
def mixed_step_qwen38_27b_blocks(
    # The page's input rows [rows, H] bf16.
    x,
    *,
    position_ids,
    qo_indptr,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    # 1-block mode (always): the block's index and its KV pool.
    block_index,
    paged_kv_cache,
    # The slot-major GDN state pools [MAX_SLOTS * 48, 1, ...].
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    # The 136 MXFP4 banks of the shipped prefill kernel.
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_mlp_w_norm, b0_mlp_input_permutation,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3,
    b1_attn_a_log, b1_attn_dt_bias, b1_attn_input_norm_w,
    b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2,
    b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2,
    b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_mlp_w_norm, b1_mlp_input_permutation,
    b1_mlp_w1, b1_mlp_w_scale1, b1_mlp_w_scale2_1, b1_mlp_w_zp_scale1,
    b1_mlp_w2, b1_mlp_w_scale2, b1_mlp_w_scale2_2, b1_mlp_w_zp_scale2,
    b1_mlp_w3, b1_mlp_w_scale3, b1_mlp_w_scale2_3, b1_mlp_w_zp_scale3,
    b2_attn_a_log, b2_attn_dt_bias, b2_attn_input_norm_w,
    b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2,
    b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2,
    b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_mlp_w_norm, b2_mlp_input_permutation,
    b2_mlp_w1, b2_mlp_w_scale1, b2_mlp_w_scale2_1, b2_mlp_w_zp_scale1,
    b2_mlp_w2, b2_mlp_w_scale2, b2_mlp_w_scale2_2, b2_mlp_w_zp_scale2,
    b2_mlp_w3, b2_mlp_w_scale3, b2_mlp_w_scale2_3, b2_mlp_w_zp_scale3,
    b3_attn_w_norm_attn,
    b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o,
    b3_attn_cos, b3_attn_sin,
    b3_mlp_w_norm, b3_mlp_input_permutation,
    b3_mlp_w1, b3_mlp_w_scale1, b3_mlp_w_scale2_1, b3_mlp_w_zp_scale1,
    b3_mlp_w2, b3_mlp_w_scale2, b3_mlp_w_scale2_2, b3_mlp_w_zp_scale2,
    b3_mlp_w3, b3_mlp_w_scale3, b3_mlp_w_scale2_3, b3_mlp_w_zp_scale3,
    # The page's output rows [rows, H] bf16.
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (128, 256) and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    input_banks = {value.name: value for value in weights.values()}
    raw_stages = block_stages(layout, input_banks)
    blocks = raw_stages[0][2]["w_norm"].shape[0]  # 16

    # upstream gdn_mixed updates the state in place when its *_out entries alias its *_in ones
    stages = []
    for phase, (kv, attn, mlp) in enumerate(raw_stages):
        if phase < 3:
            attn_m = dict(attn)
            for base in ("state", "q_conv_state", "k_conv_state", "v_conv_state"):
                attn_m.setdefault(base + "_out", attn_m[base + "_in"])
            stages.append((kv, attn_m, mlp))
        else:
            stages.append((kv, attn, mlp))

    zero = ax.dsl.zeros((1,), ax.int32)
    block = ax.dsl.load(block_index)
    for phase in range(4):
        (_, attn, mlp), layer_banks = block_layer(stages[phase], block, input_banks)
        if phase < 3:
            gdn_mixed(  # chunked recurrent GDN over each request's rows
                x.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
                qo_indptr=qo_indptr,
                request_count=request_count,
                mamba_slots=mamba_slots,
                query_offset=zero,
                stage=stages[phase],
                block_index=block,
                input_banks=input_banks,
                slot_blocks=blocks,
            )
        else:
            flash_attn_mixed_fp8(  # shared projections + per-request bucketed attention
                x.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
                position_ids=position_ids,
                qo_indptr=qo_indptr,
                indptr=indptr,
                indices=indices,
                valid_kv_len=valid_kv_len,
                cache_location=cache_location,
                request_count=request_count,
                paged_kv_cache=paged_kv_cache,
                attn=attn,
                banks=layer_banks,
                mrope_section=mrope_section,
            )
        axd.pub(output)
        axd.sub(output)
        dense_mlp(
            output.reshape(1, rows, hidden_size),
            residual=None,
            output=x.reshape(1, rows, hidden_size),
            tile_size=[rows],
            banks=layer_banks,
            **mlp,
        )
        axd.pub(x)
        axd.sub(x)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output
