"""Qwen3.8-27B multi-concurrency batch decode (role ``decode.batch``): B = 8 rows, one token per request.

The layer bodies are Qwen3.6-35B-A3B's (``gdn_batch_decode_impl``, ``flash_attn_batch_decode_impl``), imported
from ``models/qwen36_35b_a3b/kernels`` and fed the 27B's MXFP4 banks. The only substitution is the MLP: the 35B's
``moe_experts`` becomes the dense SwiGLU ``dense_mlp`` of ``ax_kernels.models.common.mlp``.

The banks keep the shipped prefill kernel's ``[16, ...]`` layout, so one compiled 4-layer body serves all 16 blocks:
the kernel takes ``block_index`` and one ``paged_kv_cache`` IO, and the host loops ``block_index`` 0..15 rebinding
the per-attention-layer KV pool each time (a 16-block kernel would be ~300 MB of microcode; this one is ~6 MB).
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.common.mlp import dense_mlp
from ax_kernels.models.weights import block_layer, block_stages

from kernels.mixed_batch_llama import flash_attn_batch_decode_impl, gdn_batch_decode_impl


@ax.builder(run_mode=RUN_MODE)
def batch_decode_qwen38_27b_blocks(
    # Runtime batch inputs (B = 8, one token per concurrent request). x holds the input rows and is overwritten
    # with the block's output rows (it is an output of the kernel too).
    x,
    *,
    position_ids,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    # The slot-major GDN state pools [MAX_SLOTS * 48, 1, ...]: request r of the batch uses slot mamba_slots[r],
    # the kernel addresses layer block * 3 + phase inside that slot's 48 layers.
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    # 1-block mode (the shipped form): the block's index and its KV pool.
    block_index=None,
    paged_kv_cache=None,
    # The 136 MXFP4 banks of the shipped prefill kernel (b0_* GDN phase 0, b1_* phase 1, b2_* phase 2, b3_* GQA;
    # an MLP bank set per phase).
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
    # The ping-pong DDR workspace [B, H] bf16 of the layer bodies.
    output,
    # The banks' layout (``block_arguments``'s pickled tuple).
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (4, 8, 16) and hidden_size % cores == 0

    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, input_banks)  # 4 stages: 3 GDN + 1 GQA, each with its MLP banks
    blocks = stages[0][2]["w_norm"].shape[0]  # 16

    def block_body(block, kv_cur):
        for phase, stage in enumerate(stages):
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_batch_decode_impl(
                    x.reshape(1, rows, hidden_size),
                    residual_in=None,
                    request_count=request_count,
                    mamba_slots=mamba_slots,
                    stage=stage,
                    block_index=block,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                )
            else:
                flash_attn_batch_decode_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    request_count=request_count,
                    indptr=indptr,
                    indices=indices,
                    valid_kv_len=valid_kv_len,
                    cache_location=cache_location,
                    paged_kv_cache=kv_cur,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    banks=layer_banks,
                    mrope_section=mrope_section,
                )
            axd.pub(output)
            axd.sub(output)
            # The MLP reads the attention sublayer's output (residual included) and writes x with its own
            # residual added: the next layer's input.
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

    if block_index is not None and paged_kv_cache is not None:
        block_body(ax.dsl.load(block_index), paged_kv_cache)  # the shipped form: one block per call
    else:
        raise AssertionError("batch_decode_qwen38_27b_blocks is built for the 1-block form (block_index + paged_kv_cache)")
    return x
