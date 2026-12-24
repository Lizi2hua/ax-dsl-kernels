"""Unlimited-SVG (DeepSeek-V2-OCR MoE text tower) 4-core AX8860 DSL kernel.

Exact model geometry (cfg/config.json):
  - hidden_size = 1280 (320 / core)
  - num_hidden_layers = 12:
      Layer 0 (group g0): Dense MLP (intermediate_size = 6848, zero-padded to 6912 = 4*1728)
      Layers 1..11 (groups g1..g11 in decode; 1-layer reusable g1 body in prefill): MoE
        n_routed_experts = 64 (16 / core), top_k = 6, moe_intermediate_size = 896 (224 / core)
        scoring_func = softmax, norm_topk_prob = False, routed_scaling_factor = 1.0
        n_shared_experts = 2 -> ungated shared MLP intermediate = 1792 (448 / core)
  - num_attention_heads = 10, num_key_value_heads = 10, head_dim = 128, no QK-norm, no bias
      Zero-padded to 12 Q / 12 KV heads (3 / core) for 4-core head-sharded flash_attn;
      mathematically bit-exact since padded heads 10..11 have zero Q/K/V/O weights.
  - 1D NeoX RoPE (rope_theta = 10000.0, max_position_embeddings = 32768)
  - vocab_size = 129280 (32 * 4040), untied NVFP4 LM head + 4-core argmax + chunked top-K.
"""
from __future__ import annotations

import importlib.util
import math
import pickle
from pathlib import Path

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from unlimited_svg_attn import decode_attention, prefill_attention
from ax_kernels.models.common.lm_head import rmsnorm_gemm
from ax_kernels.models.common.mlp import dense_mlp
from ax_kernels.models.weights import block_arguments, block_layer, block_stages

from unlimited_svg_mlp_bf16 import dense_mlp_bf16
from unlimited_svg_moe import moe_experts
from unlimited_svg_moe_bf16 import moe_experts_bf16
from unlimited_svg_mlp_mxfp8 import dense_mlp_mxfp8
from unlimited_svg_moe_mxfp8 import moe_experts_mxfp8
from unlimited_svg_mlp_nvfp8 import dense_mlp_nvfp8
from unlimited_svg_moe_nvfp8 import moe_experts_nvfp8
from unlimited_svg_mlp_nvfp8 import dense_mlp_nvfp8
from unlimited_svg_moe_nvfp8 import moe_experts_nvfp8


def patch_multi_kv_head_store():
    """Fix flash_attn.store_paged_kv for local_heads > 1 when valid_tokens is not None."""
    import ax_kernels.attention.flash_attn as fa

    if getattr(fa, "_multi_kv_head_patched", False):
        return

    def fixed_store_paged_kv(values, cache, location, plane, head_start, banks=None, valid_tokens=None):
        tokens, local_heads, head_dim = values.shape
        heads, page_size = cache.shape[2:4]
        target = fa.load_tile(location, banks=banks) if location.memory_type == ax.MemoryType.DDR else location
        page_rows = 2 * heads * page_size
        factor_dtype = ax.uint16 if page_rows <= 65535 else ax.uint32
        first_row = ax.dsl.mul(
            target[:1], ax.dsl.full((1,), factor_dtype, page_rows), high_precision=True, output_dtype=ax.uint32
        )
        first_row = ax.dsl.add(first_row, target[1:2], output_dtype=ax.uint32)
        token_rows = ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32))
        if valid_tokens is not None:
            count = fa.load_tile(valid_tokens, banks=banks) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
            token_rows = ax.dsl.minimum(token_rows, count - ax.dsl.full((1,), ax.int32, 1))
            values = ax.dsl.index_select(values, token_rows, dim=0)
        for hi in range(local_heads):
            hr = int((plane * heads + head_start + hi) * page_size)
            local_r = ax.dsl.add(token_rows, ax.dsl.full((1,), ax.int32, hr), output_dtype=ax.int32)
            row_indices = ax.dsl.add(first_row, local_r, output_dtype=ax.uint32)
            val_h = ax.dsl.create_tensor((tokens, head_dim), values.dtype)
            ax.dsl.move(values[:, hi : hi + 1, :].reshape(tokens, head_dim), r=val_h)
            fa.scatter_rows(
                val_h,
                row_indices,
                dim=0,
                r=cache.reshape(-1, head_dim),
                banks=banks,
            )

    fa.store_paged_kv = fixed_store_paged_kv
    fa._multi_kv_head_patched = True


patch_multi_kv_head_store()

TOPK = 1024
TOPK_CHUNKS = 32
ARGMAX_VOCAB_ALIGN = 65536


def enable_nonzero_padding():
    """Pad 1D int32 nonzero(counts) by 1 zero slot for multi-page MoE prefill."""
    if getattr(ax.dsl, "_unlimited_svg_nonzero_padded", False):
        return
    original = ax.dsl.nonzero

    def padded_nonzero(x, *args, **kwargs):
        if len(getattr(x, "shape", ())) == 1 and getattr(x, "dtype", None) == ax.int32:
            x = ax.dsl.concat(x, ax.dsl.zeros((1,), ax.int32), dim=0)
        return original(x, *args, **kwargs)

    ax.dsl.nonzero = padded_nonzero
    ax.dsl._unlimited_svg_nonzero_padded = True


def _rename_layout_expr(val, rename_map: dict[str, str]):
    if isinstance(val, str):
        return rename_map.get(val, val)
    if isinstance(val, tuple):
        if len(val) == 2 and isinstance(val[0], str):
            return (rename_map.get(val[0], val[0]), val[1])
        if len(val) == 3 and isinstance(val[0], str):
            return (rename_map.get(val[0], val[0]), val[1], val[2])
    return val


def prefixed_group_arguments(layers, mlp_kind: str, prefix: str):
    """Wrap ax_kernels.models.weights.block_arguments with group prefix g<i>_."""
    raw_layout_bytes, raw_tensors = block_arguments(layers, mlp_kind, layers_per_block=1)
    rename_map = {}
    prefixed_tensors = {}
    for k, v in raw_tensors.items():
        nk = f"{prefix}b0_kv" if k == "kv_pool" else f"{prefix}{k}"
        rename_map[k] = nk
        prefixed_tensors[nk] = v
    raw_layout = pickle.loads(raw_layout_bytes)
    new_layout = tuple(
        (
            _rename_layout_expr(kv, rename_map),
            {name: _rename_layout_expr(val, rename_map) for name, val in attn.items()},
            {name: _rename_layout_expr(val, rename_map) for name, val in mlp.items()},
        )
        for kv, attn, mlp in raw_layout
    )
    return pickle.dumps(new_layout, protocol=5), prefixed_tensors


def _rmsnorm_gemm_bf16(a, *, norm_weight, b_t, output, eps=1e-6, tile_m=8, tile_n=256, out_ids=None, out_vmax=None, b_scale=None, b_scale2=None):
    """4-core BF16 LM head with exact HF DeepseekV2RMSNorm + optional zero-DDR-read inline OCM argmax."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, hidden = a.shape
    vocab = b_t.shape[0]
    width = hidden // core_num
    hs = slice(core_id * width, (core_id + 1) * width)

    w_norm_bf = ax.dsl.cast(ax.dsl.load(norm_weight[hs]), dtype=ax.bf16)
    h_f32 = ax.dsl.full((1,), ax.fp32, hidden)
    eps_f32 = ax.dsl.full((1,), ax.fp32, eps)
    norm_shared = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM, name="usvg_head_norm")

    for r0 in range(0, rows, tile_m):
        r1 = min(rows, r0 + tile_m)
        rm = r1 - r0
        r_sl = slice(r0, r1)
        a_tile = ax.dsl.load(a[r_sl, hs])
        sq = ax.dsl.mul(a_tile, a_tile, output_dtype=ax.fp32)
        ps = ax.dsl.create_tensor((core_num, rm), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"usvg_head_ps_{r0}")
        ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32, r=ps[core_id : core_id + 1, :].reshape(rm, 1))
        axd.pub(ps)
        axd.sub(ps)
        sq_sum = ax.dsl.sum(ps, dim=0, keepdim=True, output_dtype=ax.fp32).reshape(rm, 1)
        rms = ax.dsl.sqrt(ax.dsl.add(ax.dsl.div(sq_sum, h_f32, output_dtype=ax.fp32), eps_f32, output_dtype=ax.fp32), output_dtype=ax.fp32)
        norm_bf = ax.dsl.div(a_tile, rms, output_dtype=ax.bf16)
        ax.dsl.mul(norm_bf, w_norm_bf, output_dtype=ax.bf16, r=norm_shared[r_sl, hs])
    axd.pub(norm_shared)
    axd.sub(norm_shared)

    total_n_tiles = math.ceil(vocab / tile_n)
    do_inline_argmax = (out_ids is not None and out_vmax is not None and rows == 1)
    if do_inline_argmax:
        sh_vals = ax.dsl.create_tensor((1, total_n_tiles), ax.fp32, ax.MemoryType.SHARED_OCM, name="usvg_head_mvals")
        sh_idxs = ax.dsl.create_tensor((1, total_n_tiles), ax.int32, ax.MemoryType.SHARED_OCM, name="usvg_head_midxs")

    s2_head = ax.dsl.load(b_scale2) if b_scale2 is not None else None
    for n_idx in range(core_id, total_n_tiles, core_num):
        n0 = n_idx * tile_n
        n1 = min(vocab, n0 + tile_n)
        w_tile = ax.dsl.load(b_t[n0:n1, :])
        s_tile = ax.dsl.load(b_scale[n0:n1, :]) if b_scale is not None else None
        for r0 in range(0, rows, tile_m):
            r1 = min(rows, r0 + tile_m)
            if s2_head is not None:
                out_raw = ax.dsl.matmul(norm_shared[r0:r1, :], w_tile, w_scale=s_tile, transposed=True, output_dtype=ax.fp32)
                out_tile = ax.dsl.mul(out_raw, s2_head, output_dtype=ax.fp32)
            else:
                out_bf16 = ax.dsl.matmul(norm_shared[r0:r1, :], w_tile, w_scale=s_tile, transposed=True, output_dtype=ax.bf16)
                out_tile = ax.dsl.cast(out_bf16, dtype=ax.fp32)
            ax.dsl.store(out_tile, r=output[r0:r1, n0:n1])
            if do_inline_argmax:
                l_idx = ax.dsl.argmax(out_tile, dim=1, keepdim=1)
                ax.dsl.gather(out_tile, l_idx, dim=1, r=sh_vals[:, n_idx : n_idx + 1])
                if n0 != 0:
                    ax.dsl.add(l_idx, ax.dsl.full((1,), ax.int32, n0), r=sh_idxs[:, n_idx : n_idx + 1])
                else:
                    ax.dsl.move(l_idx, r=sh_idxs[:, n_idx : n_idx + 1])

    if do_inline_argmax:
        axd.pub(sh_vals)
        axd.pub(sh_idxs)
        axd.sub(sh_vals)
        axd.sub(sh_idxs)
        if core_id == 0:
            win = ax.dsl.argmax(sh_vals, dim=1, keepdim=1)
            best_id = ax.dsl.gather(sh_idxs, win, dim=1).reshape(1)
            best_val = ax.dsl.gather(sh_vals, win, dim=1).reshape(1)
            ax.dsl.store(best_id, r=out_ids)
            ax.dsl.store(best_val, r=out_vmax)


def _argmax_rows(logits, output_ids):
    """4-core vocabulary ArgMax over [M, V] FP32 logits -> [M] INT32 token IDs."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, vocab = logits.shape
    max_id = vocab - 1
    chunk_count = max(4, math.ceil(vocab / ARGMAX_VOCAB_ALIGN))
    chunk_width = math.ceil(vocab / chunk_count)
    chunk_count = math.ceil(vocab / chunk_width)
    row_tile = min(rows, 4)

    for r0 in range(0, rows, row_tile):
        r1 = min(rows, r0 + row_tile)
        rm = r1 - r0
        r_slice = slice(r0, r1)
        shared_vals = ax.dsl.create_tensor(
            (rm, chunk_count), logits.dtype, ax.MemoryType.SHARED_OCM, name=f"usvg_argmax_vals_{r0}"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rm, chunk_count), ax.int32, ax.MemoryType.SHARED_OCM, name=f"usvg_argmax_idxs_{r0}"
        )
        for chunk_id in range(core_id, chunk_count, core_num):
            v0 = chunk_id * chunk_width
            v1 = min(vocab, v0 + chunk_width)
            tile = ax.dsl.load(logits[r_slice, v0:v1])
            dest_idx = shared_idxs[:, chunk_id : chunk_id + 1]
            idx = ax.dsl.argmax(tile, dim=1, keepdim=1)
            ax.dsl.gather(tile, idx, dim=1, r=shared_vals[:, chunk_id : chunk_id + 1])
            if v0 != 0:
                ax.dsl.add(idx, ax.dsl.full(shape=(1,), dtype=ax.int32, fill_value=v0), r=dest_idx)
            else:
                ax.dsl.move(idx, r=dest_idx)
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core_id == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
            result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rm)
            result = ax.dsl.clip(result, min=0, max=max_id)
            ax.dsl.store(r=output_ids[r_slice], x=result)
    axd.pub(output_ids)
    axd.sub(output_ids)


def _topk_chunks(logits, values, ids, vmax, sumexp):
    """Chunked exact top-K over one row of logits (vocab=129280 -> 32 chunks x 4040)."""
    vocab = logits.shape[1]
    k = TOPK
    ch = TOPK_CHUNKS
    cw = vocab // ch
    assert vocab % ch == 0 and cw >= k
    cand_v = ax.dsl.create_tensor((1, ch * k), ax.fp32, ax.MemoryType.OCM, name="head_cand_v")
    cand_i = ax.dsl.create_tensor((1, ch * k), ax.int32, ax.MemoryType.OCM, name="head_cand_i")
    cmin = ax.dsl.create_tensor((1, ch), ax.fp32, ax.MemoryType.OCM, name="head_chunk_min")
    csum = ax.dsl.create_tensor((1, ch), ax.fp32, ax.MemoryType.OCM, name="head_chunk_sum")
    for c in range(ch):
        tile = ax.dsl.load(logits[:, c * cw : (c + 1) * cw])
        ax.dsl.topk(
            tile, k=k, dim=-1,
            r_values=cand_v[:, c * k : (c + 1) * k],
            r_indices=cand_i[:, c * k : (c + 1) * k],
        )
        ax.dsl.add(
            cand_i[:, c * k : (c + 1) * k],
            ax.dsl.full((1, 1), ax.int32, c * cw),
            r=cand_i[:, c * k : (c + 1) * k],
        )
        cmax = ax.dsl.max(tile, dim=-1, keepdim=True)
        ax.dsl.max(cmax, dim=-1, keepdim=True, r=cmin[:, c : c + 1])
        ex = ax.dsl.exp(ax.dsl.sub(tile, cmax, output_dtype=ax.fp32), output_dtype=ax.fp32)
        ax.dsl.sum(ex, dim=-1, keepdim=True, r=csum[:, c : c + 1])
    ax.dsl.store(cand_v, r=values)
    ax.dsl.store(cand_i, r=ids)
    gmax = ax.dsl.max(cmin, dim=-1, keepdim=True)
    ax.dsl.store(gmax.reshape(1), r=vmax)
    acc = ax.dsl.zeros((1, 1), ax.fp32)
    for c in range(ch):
        scale = ax.dsl.exp(ax.dsl.sub(cmin[:, c : c + 1], gmax, output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(csum[:, c : c + 1], scale, output_dtype=ax.fp32), output_dtype=ax.fp32)
    ax.dsl.store(acc.reshape(1), r=sumexp)
    return values, ids, vmax, sumexp


def _attention(
    current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
    cache_location, activation, banks, cos, sin, valid_tokens=None,
):
    common = dict(
        position_ids=position_ids,
        paged_kv_cache=kv,
        indptr=indptr,
        indices=indices,
        cache_location=cache_location,
        x_norm_w=attn["w_norm_attn"],
        w_q=attn["w_q"], w_scale_q=attn.get("w_scale_q"), w_scale2_q=attn.get("w_scale2_q"), w_zeropoint_q=attn.get("w_zeropoint_q"),
        q_norm_w=attn["w_norm_q"],
        w_k=attn["w_k"], w_scale_k=attn.get("w_scale_k"), w_scale2_k=attn.get("w_scale2_k"), w_zeropoint_k=attn.get("w_zeropoint_k"),
        k_norm_w=attn["w_norm_k"],
        w_v=attn["w_v"], w_scale_v=attn.get("w_scale_v"), w_scale2_v=attn.get("w_scale2_v"), w_zeropoint_v=attn.get("w_zeropoint_v"),
        w_o=attn["w_o"], w_scale_o=attn.get("w_scale_o"), w_scale2_o=attn.get("w_scale2_o"), w_zeropoint_o=attn.get("w_zeropoint_o"),
        cos=cos, sin=sin,
        output=activation.reshape(1, rows, current.shape[-1]),
        has_mrope=False,
        partial_rotary_factor=1.0,
        attn_output_gate=False,
        apply_qk_norm=False,
        banks=banks,
    )
    if rows == 1:
        decode_attention(
            current.reshape(1, rows, current.shape[-1]),
            last_page_len=last_page_len,
            k_cache_out=None,
            v_cache_out=None,
            PAGE_SIZE=256,
            **common,
        )
    else:
        prefill_attention(
            current.reshape(1, rows, current.shape[-1]),
            valid_tokens=valid_tokens,
            last_page_len=last_page_len if rows == 8 else None,
            kv_write_page_cursor=None,
            kv_page_out=None,
            **common,
        )


def _forward_unlimited_svg_impl(
    x,
    position_ids,
    indptr,
    indices,
    last_page_len,
    cache_location,
    output,
    head_x,
    head_rows,
    head_run,
    layer0_run,
    head_logits,
    head_ids,
    head_topk_v,
    head_topk_i,
    head_vmax,
    head_sumexp,
    cos,
    sin,
    layouts,
    valid_tokens,
    weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows in (1, 8, 64, 256, 1024) and x.shape == output.shape
    assert rows == 1 or valid_tokens is not None
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    current = x
    for gi, layout in enumerate(layouts):
        stages = block_stages(layout, weights)
        blocks = stages[0][1]["w_q"].shape[0]
        is_dense = "w_norm" in stages[0][2]

        def run_group():
            for bi in range(blocks):
                layer_index = ax.dsl.full((1,), ax.int32, bi)
                (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)
                kv = weights[f"g{gi}_kv{bi}"]
                _attention(
                    current, attn, kv, rows, position_ids, indptr, indices, last_page_len,
                    cache_location, output, banks, cos, sin, valid_tokens=valid_tokens,
                )
                axd.pub(output)
                axd.sub(output)
                is_bf16 = weights["head_w"].dtype == ax.bf16
                is_nvfp8 = (weights["head_w"].dtype == ax.fp8_e4m3 and weights.get("head_s2") is not None)
                is_mxfp8 = (weights["head_w"].dtype == ax.fp8_e4m3 and not is_nvfp8)
                if is_dense:
                    if is_bf16:
                        dense_mlp_bf16(
                            output.reshape(1, rows, hidden_dim),
                            output=current.reshape(1, rows, hidden_dim),
                            tile_size=min(rows, 128),
                            banks=banks,
                            **mlp,
                        )
                    elif is_nvfp8:
                        dense_mlp_nvfp8(
                            output.reshape(1, rows, hidden_dim),
                            output=current.reshape(1, rows, hidden_dim),
                            tile_size=min(rows, 128),
                            banks=banks,
                            **mlp,
                        )
                    elif is_mxfp8:
                        dense_mlp_mxfp8(
                            output.reshape(1, rows, hidden_dim),
                            output=current.reshape(1, rows, hidden_dim),
                            tile_size=min(rows, 128),
                            banks=banks,
                            **mlp,
                        )
                    else:
                        dense_mlp(
                            output.reshape(1, rows, hidden_dim),
                            residual=None,
                            output=current.reshape(1, rows, hidden_dim),
                            tile_size=[min(rows, 256)],
                            banks=banks,
                            **mlp,
                        )
                else:
                    if is_bf16:
                        moe_experts_bf16(output, output_ax=current, banks=banks, **mlp)
                    elif is_nvfp8:
                        moe_experts_nvfp8(output, output_ax=current, banks=banks, **mlp)
                    elif is_mxfp8:
                        moe_experts_mxfp8(output, output_ax=current, banks=banks, **mlp)
                    else:
                        moe_experts(output, output_ax=current, banks=banks, **mlp)
                axd.pub(current)
                axd.sub(current)

        if is_dense and rows > 8:
            # Prefill can skip dense layer 0 on subsequent MoE calls via layer0_run=0
            l0_idx = ax.dsl.zeros((1,), ax.int32)
            l0_state = ax.dsl.zeros((1,), ax.int32)
            l0_stop = ax.dsl.load(layer0_run)
            l0_zero = ax.dsl.zeros((1,), ax.int32)
            l0_one = ax.dsl.full((1,), ax.int32, 1)

            def l0_step(_, state):
                run_group()
                return (state,)

            ax.dsl.range(l0_idx, l0_zero, l0_stop, l0_one, l0_step, l0_state, unroll_factor=1)
        else:
            run_group()

    ax.dsl.move(current[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    hr = head_x.shape[0]
    tile_m = min(hr, 8)

    def head_body():
        idx = ax.dsl.load(head_rows)
        ax.dsl.index_select(output, idx, dim=0, r=head_x)
        axd.pub(head_x)
        axd.sub(head_x)
        import os as _os
        _inline_am = (_os.environ.get("USVG_INLINE_ARGMAX", "0") == "1" and hr == 1)
        if weights["head_w"].dtype in (ax.bf16, ax.fp8_e4m3):
            _rmsnorm_gemm_bf16(
                head_x,
                norm_weight=weights["head_norm"],
                b_t=weights["head_w"],
                b_scale=weights.get("head_s") if weights["head_w"].dtype == ax.fp8_e4m3 else None,
                b_scale2=weights.get("head_s2") if weights["head_w"].dtype == ax.fp8_e4m3 else None,
                output=head_logits,
                eps=1e-6,
                tile_m=tile_m,
                tile_n=1024 if hr == 1 else 512,
                out_ids=head_ids if _inline_am else None,
                out_vmax=head_vmax if _inline_am else None,
            )
        else:
            rmsnorm_gemm(
                head_x,
                norm_weight=weights["head_norm"],
                b_t=weights["head_w"],
                b_scale=weights.get("head_s"),
                b_scale2=weights.get("head_s2"),
                bias=None,
                output=head_logits,
                normalized_ddr=head_x,
                eps=1e-6,
                tile_size=(tile_m, 256, tile_m),
            )
        import os
        if os.environ.get("USVG_SKIP_UNUSED_HEAD_POST", "0") == "1":
            if core == 0:
                if not _inline_am:
                    ax.dsl.store(ax.dsl.zeros(head_ids.shape, ax.int32), r=head_ids)
                    ax.dsl.store(ax.dsl.zeros(head_vmax.shape, ax.fp32), r=head_vmax)
                ax.dsl.store(ax.dsl.zeros(head_topk_v.shape, ax.fp32), r=head_topk_v)
                ax.dsl.store(ax.dsl.zeros(head_topk_i.shape, ax.int32), r=head_topk_i)
                ax.dsl.store(ax.dsl.zeros(head_sumexp.shape, ax.fp32), r=head_sumexp)
        else:
            axd.pub(head_logits)
            axd.sub(head_logits)
            _argmax_rows(head_logits, head_ids)
            if core == 0:
                _topk_chunks(
                    head_logits[hr - 1 : hr],
                    head_topk_v[0:1],
                    head_topk_i[0:1],
                    head_vmax[0:1],
                    head_sumexp[0:1],
                )

    head_index = ax.dsl.zeros((1,), ax.int32)
    head_state = ax.dsl.zeros((1,), ax.int32)
    head_stop = ax.dsl.load(head_run)
    head_zero = ax.dsl.zeros((1,), ax.int32)
    head_one = ax.dsl.full((1,), ax.int32, 1)

    def head_step(_, state):
        head_body()
        return (state,)

    ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)
    return output


def create_unlimited_svg_kernel(
    weight_names: list[str],
    wrapper_dir: Path,
    func_name: str,
    *,
    run_mode=ax.RunMode.CRUN,
    enable_cache: bool = True,
    cache_path: Path | None = None,
    dump_path: Path | None = None,
):
    """Generate a static-signature wrapper module compatible with ax.builder AST inspection."""
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    fixed = [
        "x", "position_ids", "indptr", "indices", "last_page_len", "cache_location",
        "output", "head_x", "head_rows", "head_run", "layer0_run", "head_logits", "head_ids",
        "head_topk_v", "head_topk_i", "head_vmax", "head_sumexp",
        "cos", "sin", "layouts", "valid_tokens=None",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "from unlimited_svg_text_kernel import _forward_unlimited_svg_impl",
        "",
        f"def {func_name}(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    _weights = {",
        *kw_dict,
        "    }",
        "    output = _forward_unlimited_svg_impl(",
        "        x, position_ids, indptr, indices, last_page_len, cache_location,",
        "        output, head_x, head_rows, head_run, layer0_run, head_logits, head_ids,",
        "        head_topk_v, head_topk_i, head_vmax, head_sumexp,",
        "        cos, sin, layouts, valid_tokens, _weights,",
        "    )",
        "    return output",
        "",
    ])
    mod_path = wrapper_dir / f"_gen_{func_name}.py"
    mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"_gen_{func_name}", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, func_name)
    kwargs = dict(run_mode=run_mode, enable_cache=enable_cache)
    if cache_path is not None:
        kwargs["cache_path"] = cache_path
    if dump_path is not None:
        kwargs["dump_path"] = dump_path
    return ax.builder(**kwargs)(fn)
