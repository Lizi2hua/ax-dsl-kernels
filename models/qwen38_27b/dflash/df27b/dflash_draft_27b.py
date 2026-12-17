"""DFlash2 5-layer non-causal block-diffusion draft kernels for Qwen3.8-27B (H=5120, I=17408) on AX8860.

Parameterized version of Qwen3.6-35B-A3B DFlash2 draft kernels:
  - Supports arbitrary hidden_size H divisible by 64 (H=5120 -> conv_rows=1280, 320 rows/core, 80 groups/core).
  - Provides:
      * dflash_fc_proj_27b: [tap_slots, T, H] BF16 -> [T, H] BF16 (T=8 or T=128/256, 5 active taps)
      * dflash_ctx_prefill_27b: [C, H] BF16 -> 5-layer FP8 paged Draft KV pool
      * dflash_draft_27b: 1x8 fused 5-layer DFlash2 + LM Head (V=248320) + Top-16 + ArgMax
      * dflash_draft_4x8_27b / dflash_draft_8x8_27b: multi-slot fused 5-layer DFlash2
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import load_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.dflash_draft import _dflash2_apply_conv_local, _dflash2_rmsnorm
from kernels.dflash_draft_multi import _dflash2_apply_conv_local_multi
from kernels.flash_attn_fp8 import (
    _KV_PROJECTION_TOKEN_TILE,
    dflash_store_context_kv,
    gather_rope_cos_sin,
    paged_flash_attention,
    prefill_attention_tile,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm,
    rope_impl,
    store_paged_kv,
)
from kernels.lm_head_online import rmsnorm_gemm
from kernels.mlp_dflash2 import dense_mlp


def _dflash2_project_conv_dyn_param(x_norm_shared, conv_w, conv_scale, conv_scale2, core, cores=4):
    """Project core's dynamic conv coefficients [rows, conv_rows // 4] = (side=2, tap=2, gpc groups)."""
    rows_per_core = conv_w.shape[0] // cores
    row_slice = slice(core * rows_per_core, (core + 1) * rows_per_core)
    w = ax.dsl.load(conv_w[row_slice, :])
    ws = ax.dsl.load(conv_scale[row_slice, :]) if conv_scale is not None else None
    ws2 = ax.dsl.load(conv_scale2) if conv_scale2 is not None else None
    return ax.dsl.matmul(
        x_norm_shared,
        w,
        w_scale=ws,
        w_scale2=ws2,
        transposed=True,
        output_dtype=ax.bf16,
    )


def _project_conv_dyn_bank_param(x_norm_shared, conv_w, conv_scale, conv_scale2, core, banks, cores=4):
    rows_per_core = conv_w.shape[1] // cores
    row_slice = slice(core * rows_per_core, (core + 1) * rows_per_core)
    w = load_tile(conv_w[0:1, row_slice, :].reshape(rows_per_core, conv_w.shape[-1]), banks=banks)
    ws = load_tile(conv_scale[0:1, row_slice, :].reshape(rows_per_core, conv_scale.shape[-1]), banks=banks)
    ws2 = load_tile(conv_scale2[0:1].reshape(1), banks=banks)
    return ax.dsl.matmul(
        x_norm_shared,
        w,
        w_scale=ws,
        w_scale2=ws2,
        transposed=True,
        output_dtype=ax.bf16,
    )


@ax.builder(run_mode=RUN_MODE)
def dflash_draft_27b(
    noise_embedding,
    *,
    ctx_raw,
    ctx_valid,
    ctx_position_ids,
    ctx_cache_location,
    noise_position_ids,
    indptr,
    indices,
    valid_kv_len,
    kv_pool,
    kv_pool_page_count=None,
    kv_pool_layer_start_addr=None,
    cos_ctx,
    sin_ctx,
    cos_noise,
    sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q,
    b0_attn_w_scale_q,
    b0_attn_w_scale2_q,
    b0_attn_w_zeropoint_q,
    b0_attn_w_norm_q,
    b0_attn_w_k,
    b0_attn_w_scale_k,
    b0_attn_w_scale2_k,
    b0_attn_w_zeropoint_k,
    b0_attn_w_norm_k,
    b0_attn_w_v,
    b0_attn_w_scale_v,
    b0_attn_w_scale2_v,
    b0_attn_w_zeropoint_v,
    b0_attn_w_o,
    b0_attn_w_scale_o,
    b0_attn_w_scale2_o,
    b0_attn_w_zeropoint_o,
    b0_mlp_w_norm,
    b0_mlp_input_permutation=None,
    b0_mlp_w1,
    b0_mlp_w_scale1,
    b0_mlp_w_scale2_1,
    b0_mlp_w_zp_scale1=None,
    b0_mlp_w2,
    b0_mlp_w_scale2,
    b0_mlp_w_scale2_2,
    b0_mlp_w_zp_scale2=None,
    b0_mlp_w3,
    b0_mlp_w_scale3,
    b0_mlp_w_scale2_3,
    b0_mlp_w_zp_scale3=None,
    lm_norm_weight=None,
    lm_head_weight=None,
    lm_head_scale=None,
    lm_head_scale2=None,
    df2_attn_conv_w=None,
    df2_attn_conv_scale=None,
    df2_attn_conv_scale2=None,
    df2_attn_conv_base=None,
    df2_ffn_conv_w=None,
    df2_ffn_conv_scale=None,
    df2_ffn_conv_scale2=None,
    df2_ffn_conv_base=None,
    output,
    draft_logits=None,
    draft_ids=None,
    draft_topk_vals=None,
    draft_topk_ids=None,
    head_x=None,
    layout,
    swa_layers=0,
    sliding_window_pages=16,
):
    rows, hidden_size = noise_embedding.shape
    ctx_rows = ctx_raw.shape[0]
    activation_dtype = noise_embedding.dtype
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4
    assert rows % cores == 0 and ctx_rows % cores == 0 and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)
    gpc = width // 16

    weights = {name: value for name, value in locals().copy().items() if name.startswith("b0_") and value is not None}
    banks = dict(weights, kv_pool=kv_pool)
    input_banks = {value.name: value for value in banks.values()}
    (stage,) = block_stages(layout, banks)
    layers = stage[2]["w_norm"].shape[0]
    kv_page_count = ax.dsl.load(kv_pool_page_count) if kv_pool_page_count is not None else None
    kv_layer_bases = ax.dsl.load(kv_pool_layer_start_addr) if kv_pool_layer_start_addr is not None else None

    ctx_rows_per_core = ctx_rows // cores
    ctx_row_slice = (slice(None), slice(core * ctx_rows_per_core, (core + 1) * ctx_rows_per_core), slice(None))
    _, shared_ctx_scaled, shared_ctx_rms = prepare_shared_projection_input(
        ctx_raw.reshape(1, ctx_rows, hidden_size),
        hidden_norm_w,
        ctx_row_slice,
        residual=None,
        post_residual_addition=None,
        query_indices=None,
        output=None,
        banks=input_banks,
    )

    hidden = ax.dsl.load(noise_embedding[:, owned])
    use_dflash2 = df2_attn_conv_w is not None
    conv_rows = df2_attn_conv_w.shape[1] if use_dflash2 else 0

    def layer_body(layer, hidden, *, swa_pages=None, layer_idx=None):
        (kv, attention, mlp), layer_banks = block_layer(
            stage, layer, input_banks, kv_page_count=kv_page_count, kv_layer_start_addr=kv_layer_bases
        )
        dflash_store_context_kv(
            shared_ctx_scaled,
            shared_ctx_rms,
            position_ids=ctx_position_ids,
            cache_location=ctx_cache_location,
            valid_tokens=ctx_valid,
            paged_kv_cache=kv,
            w_k=attention["w_k"],
            w_scale_k=attention["w_scale_k"],
            w_scale2_k=attention["w_scale2_k"],
            k_norm_w=attention["w_norm_k"],
            w_v=attention["w_v"],
            w_scale_v=attention["w_scale_v"],
            w_scale2_v=attention["w_scale2_v"],
            cos=cos_ctx,
            sin=sin_ctx,
            partial_rotary_factor=1.0,
            apply_qk_norm=True,
            core_id=core,
            core_count=cores,
            banks=layer_banks,
        )

        current = ax.dsl.create_tensor(
            (rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="df_layer_input"
        )
        activation = ax.dsl.create_tensor(
            (rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="df_attn_out"
        )
        if use_dflash2:
            assert layer_idx is not None
            attn_norm = _dflash2_rmsnorm(
                hidden, attention["w_norm_attn"], core, cores, hidden_size, rows, width, owned, f"df2_an_{layer_idx}", banks=layer_banks
            )
            attn_dyn = _dflash2_project_conv_dyn_param(
                attn_norm,
                df2_attn_conv_w[layer_idx : layer_idx + 1].reshape(conv_rows, df2_attn_conv_w.shape[-1]),
                None if df2_attn_conv_scale is None else df2_attn_conv_scale[layer_idx : layer_idx + 1].reshape(conv_rows, df2_attn_conv_scale.shape[-1]),
                None if df2_attn_conv_scale2 is None else df2_attn_conv_scale2[layer_idx : layer_idx + 1].reshape(1),
                core,
                cores,
            )
            ab = ax.dsl.load(df2_attn_conv_base[layer_idx : layer_idx + 1, :, owned].reshape(4, width))
            conv_in = _dflash2_apply_conv_local(
                attn_norm[:, owned], attn_dyn[:, 0:gpc], attn_dyn[:, gpc : 2 * gpc], ab[0:1, :], ab[1:2, :], rows, width
            )
            ax.dsl.move(conv_in, r=current[:, owned])
            axd.pub(current)
            axd.sub(current)
            attn_norm_arg = None
        else:
            ax.dsl.move(hidden, r=current[:, owned])
            axd.pub(current)
            axd.sub(current)
            attn_norm_arg = attention["w_norm_attn"]

        prefill_attention_tile(
            current.reshape(1, rows, hidden_size),
            position_ids=noise_position_ids,
            valid_tokens=None,
            residual=None,
            post_residual_addition=None,
            paged_kv_cache=kv,
            indptr=indptr,
            indices=indices,
            cache_location=None,
            kv_write_page_cursor=None,
            x_norm_w=attn_norm_arg,
            w_q=attention["w_q"],
            w_scale_q=attention["w_scale_q"],
            w_scale2_q=attention["w_scale2_q"],
            w_zeropoint_q=attention["w_zeropoint_q"],
            q_norm_w=attention["w_norm_q"],
            w_k=attention["w_k"],
            w_scale_k=attention["w_scale_k"],
            w_scale2_k=attention["w_scale2_k"],
            w_zeropoint_k=attention["w_zeropoint_k"],
            k_norm_w=attention["w_norm_k"],
            w_v=attention["w_v"],
            w_scale_v=attention["w_scale_v"],
            w_scale2_v=attention["w_scale2_v"],
            w_zeropoint_v=attention["w_zeropoint_v"],
            w_o=attention["w_o"],
            w_scale_o=attention["w_scale_o"],
            w_scale2_o=attention["w_scale2_o"],
            w_zeropoint_o=attention["w_zeropoint_o"],
            cos=cos_noise,
            sin=sin_noise,
            cos_sin_cache=None,
            output=activation.reshape(1, rows, hidden_size),
            kv_page_out=None,
            has_mrope=False,
            partial_rotary_factor=1.0,
            attn_output_gate=False,
            apply_qk_norm=True,
            core_id=core,
            core_count=cores,
            banks=layer_banks,
            is_causal=False,
            valid_kv_len=valid_kv_len,
            store_kv=False,
            sliding_window_pages=swa_pages,
        )
        axd.pub(activation)
        axd.sub(activation)

        if use_dflash2:
            attn_conv_out = _dflash2_apply_conv_local(
                activation[:, owned], attn_dyn[:, 2 * gpc : 3 * gpc], attn_dyn[:, 3 * gpc : 4 * gpc], ab[2:3, :], ab[3:4, :], rows, width
            )
            ffn_inp = ax.dsl.add(hidden, attn_conv_out, output_dtype=activation_dtype)
            ffn_norm = _dflash2_rmsnorm(
                ffn_inp, mlp["w_norm"], core, cores, hidden_size, rows, width, owned, f"df2_fn_{layer_idx}", banks=layer_banks
            )
            ffn_dyn = _dflash2_project_conv_dyn_param(
                ffn_norm,
                df2_ffn_conv_w[layer_idx : layer_idx + 1].reshape(conv_rows, df2_ffn_conv_w.shape[-1]),
                None if df2_ffn_conv_scale is None else df2_ffn_conv_scale[layer_idx : layer_idx + 1].reshape(conv_rows, df2_ffn_conv_scale.shape[-1]),
                None if df2_ffn_conv_scale2 is None else df2_ffn_conv_scale2[layer_idx : layer_idx + 1].reshape(1),
                core,
                cores,
            )
            fb = ax.dsl.load(df2_ffn_conv_base[layer_idx : layer_idx + 1, :, owned].reshape(4, width))
            ffn_conv_in = _dflash2_apply_conv_local(
                ffn_norm[:, owned], ffn_dyn[:, 0:gpc], ffn_dyn[:, gpc : 2 * gpc], fb[0:1, :], fb[1:2, :], rows, width
            )
            ax.dsl.move(ffn_conv_in, r=current[:, owned])
            axd.pub(current)
            axd.sub(current)
            mlp_no_norm = dict(mlp, w_norm=None)
            dense_mlp(
                current.reshape(1, rows, hidden_size),
                residual=None,
                output=activation.reshape(1, rows, hidden_size),
                residual_buffer=None,
                tile_size=[rows],
                banks=layer_banks,
                **mlp_no_norm,
            )
            axd.pub(activation)
            axd.sub(activation)
            ffn_conv_out = _dflash2_apply_conv_local(
                activation[:, owned], ffn_dyn[:, 2 * gpc : 3 * gpc], ffn_dyn[:, 3 * gpc : 4 * gpc], fb[2:3, :], fb[3:4, :], rows, width
            )
            ax.dsl.add(ffn_inp, ffn_conv_out, r=hidden, output_dtype=activation_dtype)
        else:
            dense_mlp(
                activation.reshape(1, rows, hidden_size),
                residual=None,
                output=activation.reshape(1, rows, hidden_size),
                residual_buffer=hidden,
                tile_size=[rows],
                banks=layer_banks,
                **mlp,
            )
            axd.pub(activation)
            axd.sub(activation)
            ax.dsl.move(activation[:, owned], r=hidden)
        return (hidden,)

    result = hidden
    for li in range(layers):
        li_t = ax.dsl.full((1,), ax.int32, li)
        swp = sliding_window_pages if li < swa_layers else None
        (result,) = layer_body(li_t, result, swa_pages=swp, layer_idx=li)

    ax.dsl.store(result, r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    if lm_head_weight is not None:
        tile_m = min(rows, 16)
        rmsnorm_gemm(
            output,
            norm_weight=lm_norm_weight,
            b_t=lm_head_weight,
            b_scale=lm_head_scale,
            b_scale2=lm_head_scale2,
            bias=None,
            output=draft_logits,
            normalized_ddr=head_x,
            eps=1e-6,
            tile_size=(tile_m, 256, tile_m),
            argmax_ids=draft_ids,
            topk_vals=draft_topk_vals,
            topk_ids=draft_topk_ids,
            store_output=(draft_logits is not None),
        )
    return output


def _dflash2_draft_multi_27b_impl(
    num_slots,
    noise_embedding,
    *,
    ctx_raw,
    ctx_valid,
    ctx_position_ids,
    ctx_cache_location,
    noise_position_ids,
    indptr,
    indices,
    valid_kv_len,
    kv_pool,
    cos_ctx,
    sin_ctx,
    cos_noise,
    sin_noise,
    hidden_norm_w,
    weights,
    lm_norm_weight,
    lm_head_weight,
    lm_head_scale,
    lm_head_scale2,
    df2_attn_conv_w,
    df2_attn_conv_scale,
    df2_attn_conv_scale2,
    df2_attn_conv_base,
    df2_ffn_conv_w,
    df2_ffn_conv_scale,
    df2_ffn_conv_scale2,
    df2_ffn_conv_base,
    output,
    draft_ids,
    draft_topk_vals,
    draft_topk_ids,
    head_x,
    layout,
):
    rows, hidden_size = noise_embedding.shape
    slot_tokens = rows // num_slots
    activation_dtype = noise_embedding.dtype
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == num_slots * slot_tokens and hidden_size % cores == 0
    assert ctx_raw.shape[0] == rows
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)
    gpc = width // 16

    banks = dict(weights, kv_pool=kv_pool)
    input_banks = {value.name: value for value in banks.values()}
    (stage,) = block_stages(layout, banks)
    layers = stage[2]["w_norm"].shape[0]

    ctx_rows_per_core = rows // cores
    ctx_row_slice = (slice(None), slice(core * ctx_rows_per_core, (core + 1) * ctx_rows_per_core), slice(None))
    _, shared_ctx_scaled, shared_ctx_rms = prepare_shared_projection_input(
        ctx_raw.reshape(1, rows, hidden_size),
        hidden_norm_w,
        ctx_row_slice,
        residual=None,
        post_residual_addition=None,
        query_indices=None,
        output=None,
        banks=input_banks,
    )

    ctx_valid_ocm = ax.dsl.load(ctx_valid)
    do_store = ax.dsl.clip(ax.dsl.sum(ctx_valid_ocm, dim=0, keepdim=True, output_dtype=ax.int32), min=0, max=1)
    indptr_ocm = ax.dsl.load(indptr)
    indices_ocm = ax.dsl.load(indices)
    vlen_ocm = ax.dsl.load(valid_kv_len)

    hidden = ax.dsl.load(noise_embedding[:, owned])
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, layers)

    def layer_body(li_t, hidden_in):
        (kv, attention, mlp), layer_banks = block_layer(stage, li_t, input_banks)
        for t in (
            df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
            df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
        ):
            rpl = t.shape_size // t.shape[0] // t.shape[-1]
            layer_banks[t.name] = (t, (li_t, rpl, 0))

        head_dim = attention["w_norm_k"].shape[-1]
        q_heads = attention["w_q"].shape[0] // head_dim
        kv_heads = attention["w_k"].shape[0] // head_dim
        q_hpc = q_heads // cores
        kv_hpc = kv_heads // cores
        q_dim_start = core * q_hpc * head_dim
        kv_head_start = core * kv_hpc
        kv_dim_start = kv_head_start * head_dim

        k_norm_local = load_tile(attention["w_norm_k"], banks=layer_banks)
        q_norm_local = load_tile(attention["w_norm_q"], banks=layer_banks)

        def _do_ctx_store(_i, dummy):
            ctx_pos_l = ax.dsl.load(ctx_position_ids)
            ctx_loc_l = ax.dsl.load(ctx_cache_location)
            ctx_cos, ctx_sin = gather_rope_cos_sin(
                cos_ctx, sin_ctx, ctx_pos_l, rows, (16, 24, 24), False, False, None, banks=layer_banks
            )
            proj_k_ctx = project_component(
                shared_ctx_scaled, shared_ctx_rms,
                attention["w_k"], attention["w_scale_k"], attention["w_scale2_k"],
                kv_dim_start, kv_hpc * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows), "dfm_kctx",
                banks=layer_banks,
            ).reshape(rows, kv_hpc, head_dim)
            v_ctx = project_component(
                shared_ctx_scaled, shared_ctx_rms,
                attention["w_v"], attention["w_scale_v"], attention["w_scale2_v"],
                kv_dim_start, kv_hpc * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows), "dfm_vctx",
                banks=layer_banks,
            ).reshape(rows, kv_hpc, head_dim)
            k_ctx = ax.dsl.create_tensor(proj_k_ctx.shape, dtype=ax.bf16, name="dfm_kctx_rot")
            rope_impl(rmsnorm(proj_k_ctx, k_norm_local), ctx_cos, ctx_sin, r=k_ctx, rotary_dim=head_dim, banks=layer_banks)
            store_paged_kv(k_ctx, kv, ctx_loc_l, 0, kv_head_start, banks=layer_banks)
            store_paged_kv(v_ctx, kv, ctx_loc_l, 1, kv_head_start, banks=layer_banks)
            return (dummy,)

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, do_store, one, _do_ctx_store, zero, unroll_factor=1)
        axd.pub(kv)
        axd.sub(kv)

        current = ax.dsl.create_tensor((rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="dfm_in")
        activation = ax.dsl.create_tensor((rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="dfm_out")
        attn_norm = _dflash2_rmsnorm(
            hidden_in, attention["w_norm_attn"], core, cores, hidden_size, rows, width, owned, "dfm_an", banks=layer_banks
        )
        attn_dyn = _project_conv_dyn_bank_param(
            attn_norm, df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, core, layer_banks, cores
        )
        ab = load_tile(df2_attn_conv_base[0:1, :, owned].reshape(4, width), banks=layer_banks)
        conv_in = _dflash2_apply_conv_local_multi(
            attn_norm[:, owned], attn_dyn[:, 0:gpc], attn_dyn[:, gpc : 2 * gpc], ab[0:1, :], ab[1:2, :], num_slots, slot_tokens, width
        )
        ax.dsl.move(conv_in, r=current[:, owned])
        axd.pub(current)
        axd.sub(current)

        shared_x = current.reshape(1, rows, hidden_size)
        ones_rms = ax.dsl.full((1, rows, 1), ax.fp32, 1.0)
        proj_q = project_component(
            shared_x, ones_rms, attention["w_q"], attention["w_scale_q"], attention["w_scale2_q"],
            q_dim_start, q_hpc * head_dim, min(32, rows), "dfm_q", banks=layer_banks,
        ).reshape(rows, q_hpc, head_dim)
        proj_k = project_component(
            shared_x, ones_rms, attention["w_k"], attention["w_scale_k"], attention["w_scale2_k"],
            kv_dim_start, kv_hpc * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows), "dfm_k", banks=layer_banks,
        ).reshape(rows, kv_hpc, head_dim)
        v = project_component(
            shared_x, ones_rms, attention["w_v"], attention["w_scale_v"], attention["w_scale2_v"],
            kv_dim_start, kv_hpc * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows), "dfm_v", banks=layer_banks,
        ).reshape(rows, kv_hpc, head_dim)

        noise_pos_l = ax.dsl.load(noise_position_ids)
        noise_cos, noise_sin = gather_rope_cos_sin(
            cos_noise, sin_noise, noise_pos_l, rows, (16, 24, 24), False, False, None, banks=layer_banks
        )
        k = ax.dsl.create_tensor(proj_k.shape, dtype=ax.bf16, name="dfm_krot")
        rope_impl(rmsnorm(proj_k, k_norm_local), noise_cos, noise_sin, r=k, rotary_dim=head_dim, banks=layer_banks)
        q = ax.dsl.create_tensor(proj_q.shape, dtype=ax.bf16, name="dfm_qrot")
        rope_impl(rmsnorm(proj_q, q_norm_local), noise_cos, noise_sin, r=q, rotary_dim=head_dim, banks=layer_banks)

        slot_attns = []
        for s in range(num_slots):
            rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
            s_i = ax.dsl.full((1,), ax.int32, s)
            s_p1 = ax.dsl.full((1,), ax.int32, s + 1)
            page_beg = ax.dsl.index_select(indptr_ocm, s_i, dim=0)
            page_end = ax.dsl.index_select(indptr_ocm, s_p1, dim=0)
            history_pages_s = ax.dsl.sub(page_end, page_beg, output_dtype=ax.int32)
            vlen_s = ax.dsl.index_select(vlen_ocm, s_i, dim=0)
            attn_s = paged_flash_attention(
                q[rs], k[rs], v[rs],
                kv, indices_ocm, page_beg, history_pages_s,
                kv_head_start, banks=layer_banks, is_causal=False, valid_kv_len=vlen_s,
            )
            slot_attns.append(attn_s)

        local_heads = ax.dsl.concat(*slot_attns, dim=0)
        project_attention_output(
            local_heads,
            attention["w_o"], attention["w_scale_o"], attention["w_scale2_o"],
            activation.reshape(1, rows, hidden_size), activation_dtype, core, cores,
            q_dim_start, width, banks=layer_banks,
        )
        axd.pub(activation)
        axd.sub(activation)

        attn_conv_out = _dflash2_apply_conv_local_multi(
            activation[:, owned], attn_dyn[:, 2 * gpc : 3 * gpc], attn_dyn[:, 3 * gpc : 4 * gpc], ab[2:3, :], ab[3:4, :], num_slots, slot_tokens, width
        )
        ffn_inp = ax.dsl.add(hidden_in, attn_conv_out, output_dtype=activation_dtype)
        ffn_norm = _dflash2_rmsnorm(
            ffn_inp, mlp["w_norm"], core, cores, hidden_size, rows, width, owned, "dfm_fn", banks=layer_banks
        )
        ffn_dyn = _project_conv_dyn_bank_param(
            ffn_norm, df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, core, layer_banks, cores
        )
        fb = load_tile(df2_ffn_conv_base[0:1, :, owned].reshape(4, width), banks=layer_banks)
        ffn_conv_in = _dflash2_apply_conv_local_multi(
            ffn_norm[:, owned], ffn_dyn[:, 0:gpc], ffn_dyn[:, gpc : 2 * gpc], fb[0:1, :], fb[1:2, :], num_slots, slot_tokens, width
        )
        ax.dsl.move(ffn_conv_in, r=current[:, owned])
        axd.pub(current)
        axd.sub(current)
        mlp_no_norm = dict(mlp, w_norm=None)
        dense_mlp(
            current.reshape(1, rows, hidden_size),
            residual=None,
            output=activation.reshape(1, rows, hidden_size),
            residual_buffer=None,
            tile_size=[min(rows, 16)],
            banks=layer_banks,
            **mlp_no_norm,
        )
        axd.pub(activation)
        axd.sub(activation)
        ffn_conv_out = _dflash2_apply_conv_local_multi(
            activation[:, owned], ffn_dyn[:, 2 * gpc : 3 * gpc], ffn_dyn[:, 3 * gpc : 4 * gpc], fb[2:3, :], fb[3:4, :], num_slots, slot_tokens, width
        )
        return (ax.dsl.add(ffn_inp, ffn_conv_out, output_dtype=activation_dtype),)

    (result,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, layer_body, hidden, unroll_factor=1)
    ax.dsl.store(result, r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    rmsnorm_gemm(
        output,
        norm_weight=lm_norm_weight,
        b_t=lm_head_weight,
        b_scale=lm_head_scale,
        b_scale2=lm_head_scale2,
        bias=None,
        output=None,
        normalized_ddr=head_x,
        eps=1e-6,
        tile_size=(rows, 256, rows),
        argmax_ids=draft_ids,
        topk_vals=draft_topk_vals,
        topk_ids=draft_topk_ids,
        store_output=False,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def dflash_draft_4x8_27b(
    noise_embedding, *,
    ctx_raw, ctx_valid, ctx_position_ids, ctx_cache_location,
    noise_position_ids, indptr, indices, valid_kv_len, kv_pool,
    cos_ctx, sin_ctx, cos_noise, sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q, b0_attn_w_scale_q, b0_attn_w_scale2_q, b0_attn_w_zeropoint_q, b0_attn_w_norm_q,
    b0_attn_w_k, b0_attn_w_scale_k, b0_attn_w_scale2_k, b0_attn_w_zeropoint_k, b0_attn_w_norm_k,
    b0_attn_w_v, b0_attn_w_scale_v, b0_attn_w_scale2_v, b0_attn_w_zeropoint_v,
    b0_attn_w_o, b0_attn_w_scale_o, b0_attn_w_scale2_o, b0_attn_w_zeropoint_o,
    b0_mlp_w_norm, b0_mlp_input_permutation=None,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1=None,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2=None,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3=None,
    lm_norm_weight, lm_head_weight, lm_head_scale, lm_head_scale2,
    df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
    df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
    output, draft_ids, draft_topk_vals, draft_topk_ids, head_x, layout,
):
    weights = {k: v for k, v in locals().items() if k.startswith("b0_") and v is not None}
    _dflash2_draft_multi_27b_impl(
        4, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_position_ids=ctx_position_ids,
        ctx_cache_location=ctx_cache_location, noise_position_ids=noise_position_ids,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w, weights=weights,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight,
        lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        output=output, draft_ids=draft_ids, draft_topk_vals=draft_topk_vals,
        draft_topk_ids=draft_topk_ids, head_x=head_x, layout=layout,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def dflash_draft_8x8_27b(
    noise_embedding, *,
    ctx_raw, ctx_valid, ctx_position_ids, ctx_cache_location,
    noise_position_ids, indptr, indices, valid_kv_len, kv_pool,
    cos_ctx, sin_ctx, cos_noise, sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q, b0_attn_w_scale_q, b0_attn_w_scale2_q, b0_attn_w_zeropoint_q, b0_attn_w_norm_q,
    b0_attn_w_k, b0_attn_w_scale_k, b0_attn_w_scale2_k, b0_attn_w_zeropoint_k, b0_attn_w_norm_k,
    b0_attn_w_v, b0_attn_w_scale_v, b0_attn_w_scale2_v, b0_attn_w_zeropoint_v,
    b0_attn_w_o, b0_attn_w_scale_o, b0_attn_w_scale2_o, b0_attn_w_zeropoint_o,
    b0_mlp_w_norm, b0_mlp_input_permutation=None,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1=None,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2=None,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3=None,
    lm_norm_weight, lm_head_weight, lm_head_scale, lm_head_scale2,
    df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
    df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
    output, draft_ids, draft_topk_vals, draft_topk_ids, head_x, layout,
):
    weights = {k: v for k, v in locals().items() if k.startswith("b0_") and v is not None}
    _dflash2_draft_multi_27b_impl(
        8, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_position_ids=ctx_position_ids,
        ctx_cache_location=ctx_cache_location, noise_position_ids=noise_position_ids,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w, weights=weights,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight,
        lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        output=output, draft_ids=draft_ids, draft_topk_vals=draft_topk_vals,
        draft_topk_ids=draft_topk_ids, head_x=head_x, layout=layout,
    )
    return output
