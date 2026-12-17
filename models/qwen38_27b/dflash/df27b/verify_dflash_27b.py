"""Qwen3.8-27B 1-Block (4-layer) DFlash2 Target kernels:
  - mixed_step_qwen38_27b_dflash_blocks: 128-row ragged mixed step + DFlash layer taps
  - verify_qwen38_27b_dflash_1x8_1blk / 2x8_1blk / 4x8_1blk: 1-block multi-slot verify
    with WY GDN prologue, in-kernel Conv1D snapshot restore, MXFP4 dense SwiGLU MLP,
    and per-slot DFlash layer taps [6, 8, 5120] BF16.
  - Reuses gdn_apply_t8_bf16 from qwen36_35b_a3b (parameterized by state_in.shape[0]=48, VH=48).
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.gdn_mixed import gdn_mixed
from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import load_tile
from ax_kernels.models.common.mlp import dense_mlp
from ax_kernels.models.weights import block_layer, block_stages

from kernels.mixed_step_llama import flash_attn_mixed_fp8
from kernels.verify_dflash_1blk import gdn_apply_t8_bf16, gdn_verify_1blk_impl
from kernels.verify_dflash_multi import flash_attn_verify_multi_impl


@ax.builder(run_mode=RUN_MODE)
def mixed_step_qwen38_27b_dflash_blocks(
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
    block_index,
    paged_kv_cache,
    dflash_tap_slot,
    dflash_taps,
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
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
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == 128 and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    input_banks = {value.name: value for value in weights.values()}
    raw_stages = block_stages(layout, input_banks)
    blocks = raw_stages[0][2]["w_norm"].shape[0]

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
    four = ax.dsl.full((1,), ax.int32, 4)
    block = ax.dsl.load(block_index)
    tap_slots_ocm = load_tile(dflash_tap_slot)

    for phase in range(4):
        (_, attn, mlp), layer_banks = block_layer(stages[phase], block, input_banks)
        if phase < 3:
            gdn_mixed(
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
            flash_attn_mixed_fp8(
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

        il = ax.dsl.add(ax.dsl.mul(block, four), ax.dsl.full((1,), ax.int32, phase))
        slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
        # Store in 32-row chunks to keep OCM footprint tiny (32 * 1280 * 2B = 80 KiB).
        for r0 in range(0, rows, 32):
            hidden_shard = ax.dsl.load(x[r0 : r0 + 32, owned])
            ax.dsl.select_scatter(
                hidden_shard.reshape(1, 32, width),
                slot,
                dim=0,
                r=dflash_taps[:, r0 : r0 + 32, owned],
            )

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output


def _verify_27b_dflash_1blk_impl(
    x,
    *,
    block_index,
    paged_kv_cache,
    position_ids,
    mamba_slots,
    nprev,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    dflash_tap_slot,
    pu_list, pk_list, pg_list,
    du_list, dk_list, dg_list,
    cqsnap_list, cksnap_list, cvsnap_list,
    dflash_taps_list,
    weights,
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    num_slots = len(pu_list)
    slot_tokens = rows // num_slots
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == num_slots * slot_tokens and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, input_banks)
    blocks = stages[0][2]["w_norm"].shape[0]
    four = ax.dsl.full((1,), ax.int32, 4)
    block = ax.dsl.load(block_index)
    tap_slots_ocm = load_tile(dflash_tap_slot)

    for phase, stage in enumerate(stages):
        (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
        if phase < 3:
            gdn_verify_1blk_impl(
                x.reshape(1, rows, hidden_size),
                mamba_slots=mamba_slots,
                nprev=nprev,
                pu_list=pu_list, pk_list=pk_list, pg_list=pg_list,
                du_list=du_list, dk_list=dk_list, dg_list=dg_list,
                cqsnap_list=cqsnap_list, cksnap_list=cksnap_list, cvsnap_list=cvsnap_list,
                stage=stage,
                block_index=block,
                phase=phase,
                input_banks=input_banks,
                slot_blocks=blocks,
                output=output.reshape(1, rows, hidden_size),
                residual_out=output.reshape(1, rows, hidden_size),
            )
        else:
            flash_attn_verify_multi_impl(
                x.reshape(1, rows, hidden_size),
                position_ids=position_ids,
                indptr=indptr,
                indices=indices,
                valid_kv_len=valid_kv_len,
                cache_location=cache_location,
                paged_kv_cache=paged_kv_cache,
                attn=attn,
                output=output.reshape(1, rows, hidden_size),
                num_slots=num_slots,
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

        il = ax.dsl.add(ax.dsl.mul(block, four), ax.dsl.full((1,), ax.int32, phase))
        slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
        for s_idx in range(num_slots):
            r0 = s_idx * slot_tokens
            hidden_shard = ax.dsl.load(x[r0 : r0 + slot_tokens, owned])
            ax.dsl.select_scatter(
                hidden_shard.reshape(1, slot_tokens, width),
                slot,
                dim=0,
                r=dflash_taps_list[s_idx][:, :, owned],
            )

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen38_27b_dflash_1x8_1blk(
    x, *, block_index, paged_kv_cache, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location, dflash_tap_slot,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_taps0,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w, b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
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
    b1_attn_o_norm_w, b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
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
    b2_attn_o_norm_w, b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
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
    output, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and not k.startswith("b3_kv") and v is not None}
    _verify_27b_dflash_1blk_impl(
        x,
        block_index=block_index, paged_kv_cache=paged_kv_cache, position_ids=position_ids,
        mamba_slots=mamba_slots, nprev=nprev, indptr=indptr, indices=indices,
        valid_kv_len=valid_kv_len, cache_location=cache_location, dflash_tap_slot=dflash_tap_slot,
        pu_list=[pu0], pk_list=[pk0], pg_list=[pg0],
        du_list=[du0], dk_list=[dk0], dg_list=[dg0],
        cqsnap_list=[cqsnap0], cksnap_list=[cksnap0], cvsnap_list=[cvsnap0],
        dflash_taps_list=[dflash_taps0],
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen38_27b_dflash_2x8_1blk(
    x, *, block_index, paged_kv_cache, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location, dflash_tap_slot,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_taps0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1, dflash_taps1,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w, b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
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
    b1_attn_o_norm_w, b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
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
    b2_attn_o_norm_w, b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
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
    output, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and not k.startswith("b3_kv") and v is not None}
    _verify_27b_dflash_1blk_impl(
        x,
        block_index=block_index, paged_kv_cache=paged_kv_cache, position_ids=position_ids,
        mamba_slots=mamba_slots, nprev=nprev, indptr=indptr, indices=indices,
        valid_kv_len=valid_kv_len, cache_location=cache_location, dflash_tap_slot=dflash_tap_slot,
        pu_list=[pu0, pu1], pk_list=[pk0, pk1], pg_list=[pg0, pg1],
        du_list=[du0, du1], dk_list=[dk0, dk1], dg_list=[dg0, dg1],
        cqsnap_list=[cqsnap0, cqsnap1], cksnap_list=[cksnap0, cksnap1], cvsnap_list=[cvsnap0, cvsnap1],
        dflash_taps_list=[dflash_taps0, dflash_taps1],
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen38_27b_dflash_4x8_1blk(
    x, *, block_index, paged_kv_cache, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location, dflash_tap_slot,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_taps0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1, dflash_taps1,
    pu2, pk2, pg2, du2, dk2, dg2, cqsnap2, cksnap2, cvsnap2, dflash_taps2,
    pu3, pk3, pg3, du3, dk3, dg3, cqsnap3, cksnap3, cvsnap3, dflash_taps3,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_o_norm_w, b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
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
    b1_attn_o_norm_w, b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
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
    b2_attn_o_norm_w, b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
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
    output, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and not k.startswith("b3_kv") and v is not None}
    _verify_27b_dflash_1blk_impl(
        x,
        block_index=block_index, paged_kv_cache=paged_kv_cache, position_ids=position_ids,
        mamba_slots=mamba_slots, nprev=nprev, indptr=indptr, indices=indices,
        valid_kv_len=valid_kv_len, cache_location=cache_location, dflash_tap_slot=dflash_tap_slot,
        pu_list=[pu0, pu1, pu2, pu3], pk_list=[pk0, pk1, pk2, pk3], pg_list=[pg0, pg1, pg2, pg3],
        du_list=[du0, du1, du2, du3], dk_list=[dk0, dk1, dk2, dk3], dg_list=[dg0, dg1, dg2, dg3],
        cqsnap_list=[cqsnap0, cqsnap1, cqsnap2, cqsnap3],
        cksnap_list=[cksnap0, cksnap1, cksnap2, cksnap3],
        cvsnap_list=[cvsnap0, cvsnap1, cvsnap2, cvsnap3],
        dflash_taps_list=[dflash_taps0, dflash_taps1, dflash_taps2, dflash_taps3],
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output
