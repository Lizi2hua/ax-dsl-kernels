"""Babelfish-30B-A3B (Qwen3-Omni-MoE text tower) graph for AX8860 (4 cores).

Architecture (Babelfish-30B-A3B/config.json -> thinker_config.text_config):
  hidden_size = 2048, num_hidden_layers = 48 (all MoE, no dense layer, no shared expert),
  num_attention_heads = 32, num_key_value_heads = 4, head_dim = 128, use_qk_norm = True,
  num_experts = 128, num_experts_per_tok = 8, moe_intermediate_size = 768,
  norm_topk_prob = True, rms_norm_eps = 1e-6, vocab_size = 152064,
  mrope_interleaved = True, mrope_section = [24, 20, 20], rope_theta = 1000000.

Matches llama.cpp/ggml/src/ggml-axera/models/moe_gqa/moe_gqa.cpp (manifest model: babelfish):
  - Eight 6-layer MoE groups (48 = 8 * 6), per-layer paged BF16 KV pools g<i>_kv<j>
    sized from -c at runtime.
  - Prefill (4096 rows): one reusable 6-layer MoE bank launched 8x by the host,
    plus final RMSNorm + NVFP4 LM head (256 rows) + NPU argmax + chunked top-K.
  - Decode (1 row): all 8 six-layer banks in one launch + gated 1-row LM head +
    NPU argmax + chunked top-K.
  - No deepstack planes (Babelfish has no vision tower).
"""
from __future__ import annotations

import importlib.util
import math
import pickle
from pathlib import Path

import numpy as np

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.attn_utils.common import rmsnorm, rope_impl
from ax_kernels.attention.flash_attn import (
    decode_attention,
    paged_attention,
    prefill_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
)
from ax_kernels.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from ax_kernels.models.common.lm_head import rmsnorm_gemm
from ax_kernels.models.weights import block_arguments, block_layer, block_stages
from ax_kernels.moe.m_qwen3 import moe_experts
from ax_kernels.utils.mixed_kernel_helper import select_scatter_add

TOPK = 1024
TOPK_CHUNKS = 32
ARGMAX_VOCAB_ALIGN = 65536


def enable_nonzero_padding():
    """Pad 1D int32 nonzero(counts) by 1 zero slot for 4096-row MoE prefill."""
    if getattr(ax.dsl, "_babelfish_nonzero_padded", False):
        return
    original = ax.dsl.nonzero

    def padded_nonzero(x, *args, **kwargs):
        if len(getattr(x, "shape", ())) == 1 and getattr(x, "dtype", None) == ax.int32:
            x = ax.dsl.concat(x, ax.dsl.zeros((1,), ax.int32), dim=0)
        return original(x, *args, **kwargs)

    ax.dsl.nonzero = padded_nonzero
    ax.dsl._babelfish_nonzero_padded = True


def _rename_layout_expr(val, rename_map: dict[str, str]):
    if isinstance(val, str):
        return rename_map.get(val, val)
    if isinstance(val, tuple):
        if len(val) == 2 and isinstance(val[0], str):
            return (rename_map.get(val[0], val[0]), val[1])
        if len(val) == 3 and isinstance(val[0], str):
            return (rename_map.get(val[0], val[0]), val[1], val[2])
    return val


def prefixed_group_arguments(layers, prefix: str):
    """Wrap ax_kernels.models.weights.block_arguments with group prefix g<i>_."""
    raw_layout_bytes, raw_tensors = block_arguments(layers, "moe", layers_per_block=1)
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
            (rm, chunk_count), logits.dtype, ax.MemoryType.SHARED_OCM, name=f"bf_argmax_vals_{r0}"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rm, chunk_count), ax.int32, ax.MemoryType.SHARED_OCM, name=f"bf_argmax_idxs_{r0}"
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
    """Chunked exact top-K over one row of logits (vocab=152064 -> 32 chunks x 4752)."""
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
        w_q=attn["w_q"], w_scale_q=attn["w_scale_q"], w_scale2_q=attn["w_scale2_q"], w_zeropoint_q=attn["w_zeropoint_q"],
        q_norm_w=attn["w_norm_q"],
        w_k=attn["w_k"], w_scale_k=attn["w_scale_k"], w_scale2_k=attn["w_scale2_k"], w_zeropoint_k=attn["w_zeropoint_k"],
        k_norm_w=attn["w_norm_k"],
        w_v=attn["w_v"], w_scale_v=attn["w_scale_v"], w_scale2_v=attn["w_scale2_v"], w_zeropoint_v=attn["w_zeropoint_v"],
        w_o=attn["w_o"], w_scale_o=attn["w_scale_o"], w_scale2_o=attn["w_scale2_o"], w_zeropoint_o=attn["w_zeropoint_o"],
        cos=cos, sin=sin,
        output=activation.reshape(1, rows, current.shape[-1]),
        has_mrope=False,
        partial_rotary_factor=1.0,
        attn_output_gate=False,
        apply_qk_norm=True,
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
            kv_write_page_cursor=None,
            kv_page_out=None,
            **common,
        )


def _forward_babelfish_impl(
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
    assert rows in (1, 256, 4096) and x.shape == output.shape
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
        assert blocks == 6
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
            moe_experts(output, output_ax=current, banks=banks, **mlp)
            axd.pub(current)
            axd.sub(current)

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
        rmsnorm_gemm(
            head_x,
            norm_weight=weights["head_norm"],
            b_t=weights["head_w"],
            b_scale=weights["head_s"],
            b_scale2=weights["head_s2"],
            bias=None,
            output=head_logits,
            normalized_ddr=head_x,
            eps=1e-6,
            tile_size=(tile_m, 256, tile_m),
        )
        axd.pub(head_logits)
        axd.sub(head_logits)
        _argmax_rows(head_logits, head_ids)
        _topk_chunks(
            head_logits[hr - 1 : hr],
            head_topk_v[0:1],
            head_topk_i[0:1],
            head_vmax[0:1],
            head_sumexp[0:1],
        )

    if rows == 1:
        head_index = ax.dsl.zeros((1,), ax.int32)
        head_state = ax.dsl.zeros((1,), ax.int32)
        head_stop = ax.dsl.load(head_run)
        head_zero = ax.dsl.zeros((1,), ax.int32)
        head_one = ax.dsl.full((1,), ax.int32, 1)

        def head_step(_, state):
            head_body()
            return (state,)

        ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)
    else:
        head_body()
    return output


def create_babelfish_kernel(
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
        "output", "head_x", "head_rows", "head_run", "head_logits", "head_ids",
        "head_topk_v", "head_topk_i", "head_vmax", "head_sumexp",
        "cos", "sin", "layouts", "valid_tokens=None",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "from babelfish_text_kernel import _forward_babelfish_impl",
        "",
        f"def {func_name}(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    _weights = {",
        *kw_dict,
        "    }",
        "    output = _forward_babelfish_impl(",
        "        x, position_ids, indptr, indices, last_page_len, cache_location,",
        "        output, head_x, head_rows, head_run, head_logits, head_ids,",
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


def _store_batch_paged_kv(values, cache, location, valid_tokens, plane, head_start, banks=None):
    """Scatter per-request K or V rows [B, 1, D] into [P, 2, KVH, 256, D] BF16 KV pool."""
    tokens, local_heads, head_dim = values.shape
    heads, page_size = cache.shape[2:4]
    page_rows = 2 * heads * page_size
    factor_dtype = ax.uint16 if page_rows <= 65535 else ax.uint32

    target = load_tile(location, banks=banks)
    count = load_tile(valid_tokens, banks=banks)
    token_rows = ax.dsl.minimum(
        ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32)),
        count - ax.dsl.full((1,), ax.int32, 1),
    )
    values = ax.dsl.index_select(values, token_rows, dim=0)
    target = ax.dsl.index_select(target, token_rows, dim=0)

    pages_u32 = ax.dsl.mul(
        target[:, 0:1],
        ax.dsl.full((1, 1), factor_dtype, page_rows),
        high_precision=True,
        output_dtype=ax.uint32,
    )
    token_base = ax.dsl.add(pages_u32, target[:, 1:2], output_dtype=ax.uint32)
    head_rows = (plane * heads + np.arange(head_start, head_start + local_heads, dtype=np.int32)) * page_size
    row_indices = ax.dsl.add(
        token_base,
        ax.dsl.from_numpy(head_rows).reshape(1, -1),
        output_dtype=ax.uint32,
    ).reshape(-1)
    scatter_rows(
        values.reshape(tokens * local_heads, head_dim),
        row_indices,
        dim=0,
        r=cache.reshape(-1, head_dim),
        banks=banks,
    )


def _batch_decode_attention(
    current,
    attn,
    kv,
    request_count,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    output,
    cos,
    sin,
    banks,
):
    """Multi-request (B=8, 1 tok/req) GQA with shared NVFP4 projections and BF16 paged KV."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    rows, hidden_dim = current.shape
    head_dim = kv.shape[-1]
    page_size = kv.shape[3]
    q_heads_per_core = (attn["w_q"].shape[0] // head_dim) // core_count
    kv_heads_per_core = (attn["w_k"].shape[0] // head_dim) // core_count
    q_head_start = core_id * q_heads_per_core
    kv_head_start = core_id * kv_heads_per_core
    rows_per_core = rows // core_count
    row_slice = (
        slice(None),
        slice(core_id * rows_per_core, (core_id + 1) * rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    x_3d = current.reshape(1, rows, hidden_dim)
    out_3d = output.reshape(1, rows, hidden_dim)
    shared_output, shared_x_scaled, shared_x_rms = prepare_shared_projection_input(
        x_3d, attn["w_norm_attn"], row_slice, None, None, None, out_3d, banks=banks
    )

    projected_q = project_component(
        shared_x_scaled,
        shared_x_rms,
        attn["w_q"],
        attn["w_scale_q"],
        attn["w_scale2_q"],
        q_head_start * head_dim,
        q_heads_per_core * head_dim,
        rows,
        "q",
        banks=banks,
    ).reshape(rows, q_heads_per_core, head_dim)
    projected_k = project_component(
        shared_x_scaled,
        shared_x_rms,
        attn["w_k"],
        attn["w_scale_k"],
        attn["w_scale2_k"],
        kv_head_start * head_dim,
        kv_heads_per_core * head_dim,
        rows,
        "k",
        banks=banks,
    ).reshape(rows, kv_heads_per_core, head_dim)
    v = project_component(
        shared_x_scaled,
        shared_x_rms,
        attn["w_v"],
        attn["w_scale_v"],
        attn["w_scale2_v"],
        kv_head_start * head_dim,
        kv_heads_per_core * head_dim,
        rows,
        "v",
        banks=banks,
    ).reshape(rows, kv_heads_per_core, head_dim)

    normalized_q = rmsnorm(projected_q, load_tile(attn["w_norm_q"], banks=banks))
    normalized_k = rmsnorm(projected_k, load_tile(attn["w_norm_k"], banks=banks))
    cos_ocm = load_tile(cos, banks=banks)
    sin_ocm = load_tile(sin, banks=banks)
    q = ax.dsl.create_tensor(normalized_q.shape, dtype=ax.bf16, name="bf_bd_q")
    k = ax.dsl.create_tensor(normalized_k.shape, dtype=ax.bf16, name="bf_bd_k")
    rope_impl(normalized_q, cos_ocm, sin_ocm, r=q, banks=banks)
    rope_impl(normalized_k, cos_ocm, sin_ocm, r=k, banks=banks)

    indptr_ocm = load_tile(indptr, banks=banks)
    indices_ocm = load_tile(indices, banks=banks)
    vlen_ocm = load_tile(valid_kv_len, banks=banks)
    req_stop = load_tile(request_count, banks=banks)
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    one = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)
    attn_all = ax.dsl.zeros((rows, q_heads_per_core, head_dim), dtype=current.dtype)

    def attn_req_body(req_idx, out_buf, q_t, k_t, v_t, indptr_t, indices_t, vlen_t):
        p_start_raw = gather_rows(indptr_t, req_idx, dim=0)
        p_end = gather_rows(indptr_t, ax.dsl.add(req_idx, one, output_dtype=ax.int32), dim=0)
        p_count = ax.dsl.sub(p_end, p_start_raw, output_dtype=ax.int32)
        p_start = ax.dsl.create_tensor((1,), dtype=ax.int32)
        ax.dsl.move(x=p_start_raw, r=p_start)
        vlen_r = gather_rows(vlen_t, req_idx, dim=0)

        qr = ax.dsl.index_select(q_t, req_idx, dim=0).reshape(q_heads_per_core, head_dim)
        kr = ax.dsl.index_select(k_t, req_idx, dim=0).reshape(kv_heads_per_core, 1, head_dim)
        vr = ax.dsl.index_select(v_t, req_idx, dim=0).reshape(kv_heads_per_core, 1, head_dim)
        req_out = ax.dsl.create_tensor((1, q_heads_per_core, head_dim), dtype=current.dtype)
        paged_attention(
            qr,
            kv,
            indices_t,
            p_start,
            p_count,
            kr,
            vr,
            req_out,
            page_size,
            kv_head_start,
            ax.fp32,
            vlen_r,
            banks=banks,
        )
        select_scatter_add(req_out, req_idx, dim=0, r=out_buf)
        return (out_buf, q_t, k_t, v_t, indptr_t, indices_t, vlen_t)

    (attn_all, *_) = ax.dsl.range(
        ax.dsl.zeros((1,), dtype=ax.int32),
        zero,
        req_stop,
        one,
        attn_req_body,
        attn_all,
        q,
        k,
        v,
        indptr_ocm,
        indices_ocm,
        vlen_ocm,
        unroll_factor=1,
    )

    _store_batch_paged_kv(k, kv, cache_location, request_count, 0, kv_head_start, banks=banks)
    _store_batch_paged_kv(v, kv, cache_location, request_count, 1, kv_head_start, banks=banks)

    project_attention_output(
        attn_all.reshape(rows, q_heads_per_core * head_dim),
        attn["w_o"],
        attn["w_scale_o"],
        attn["w_scale2_o"],
        shared_output,
        output.dtype,
        core_id,
        core_count,
        q_head_start * head_dim,
        hidden_dim_per_core,
        banks=banks,
    )
    store_tile(shared_output[row_slice], r=out_3d[row_slice], banks=banks)


def _batch_moe_experts(
    x,
    *,
    input_norm_w,
    w_route,
    w_scale_route,
    w_scale2_route,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    valid_tokens,
    output_ax,
    norm_eps=1e-6,
    top_k=8,
    num_experts=128,
    banks=None,
):
    """Babelfish EP4 ping-pong double-buffered MoE (B=8, E=128, MI=768, no shared expert)."""
    tokens, hidden = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    experts, _, intermediate = w_down.shape
    assert cores == 4 and tokens == 8 and experts == num_experts
    hidden_width = hidden // cores
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    es = slice(core * (experts // cores), (core + 1) * (experts // cores))
    ts = slice(core * (tokens // cores), (core + 1) * (tokens // cores))
    rc = tokens // cores

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    two = ax.dsl.full((1,), ax.int32, fill_value=2)
    four = ax.dsl.full((1,), ax.int32, fill_value=4)
    two_f32 = ax.dsl.full((1,), ax.fp32, fill_value=2.0)
    four_f32 = ax.dsl.full((1,), ax.fp32, fill_value=4.0)
    core_const = ax.dsl.full((1,), ax.int32, fill_value=core)
    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)

    normed = ax.dsl.create_tensor((tokens, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    router = ax.dsl.create_tensor((tokens, experts), ax.fp32, ax.MemoryType.SHARED_OCM)
    token_map = ax.dsl.create_tensor((tokens, experts), ax.uint8, ax.MemoryType.SHARED_OCM)
    weight_map = ax.dsl.create_tensor((tokens, experts), ax.bf16, ax.MemoryType.SHARED_OCM)

    x_local = load_tile(x[ts], banks=banks)
    rmsnorm(x_local, load_tile(input_norm_w, banks=banks), eps=norm_eps, r=normed[ts])
    axd.pub(normed)
    axd.sub(normed)

    router_weight = load_tile(w_route[es], banks=banks)
    router_scale = ax.dsl.mul(
        load_tile(w_scale_route[es], banks=banks),
        load_tile(w_scale2_route, banks=banks),
    )
    router_acc = ax.dsl.create_tensor((tokens, experts // cores), ax.fp32, name="bf_router_acc")
    ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=router_acc.shape, r=router_acc)
    logits = ax.dsl.matmul(
        normed,
        router_weight,
        transposed=True,
        output_dtype=ax.fp32,
        output_add_assign=True,
        r=router_acc,
    )
    ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=ax.fp32, r=router[:, es])
    axd.pub(router)
    axd.sub(router)

    topk_logits, ids = ax.dsl.topk(router[ts], k=top_k, dim=-1)
    values = ax.dsl.softmax(topk_logits, dim=-1, output_dtype=ax.bf16)

    rows = ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32))
    valid_tokens_ocm = load_tile(valid_tokens, banks=banks)
    row_ok = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(valid_tokens_ocm, rows[ts], output_dtype=ax.int32), zero), one)
    row_ok_u8 = ax.dsl.cast(row_ok, dtype=ax.uint8).reshape(-1, 1)
    row_ok_bf16 = ax.dsl.cast(row_ok, dtype=ax.bf16).reshape(-1, 1)
    values = ax.dsl.mul(values, row_ok_bf16, output_dtype=ax.bf16)
    row_mem = ax.dsl.expand(row_ok_u8, shape=(rc, top_k)).reshape(-1)

    local_rows = ax.dsl.from_numpy(np.arange(rc, dtype=np.int32)).reshape(-1, 1)
    exp_stride = ax.dsl.full((1,), ax.int32, fill_value=experts)
    local_locs = (local_rows * exp_stride + ids).reshape(-1)
    loc_w = ax.dsl.expand(zero_bf16, shape=(rc, experts))
    loc_m = ax.dsl.expand(zero_u8, shape=(rc, experts))
    ax.dsl.scatter(values.reshape(-1), local_locs, dim=0, r=loc_w.reshape(-1))
    ax.dsl.scatter(row_mem, local_locs, dim=0, r=loc_m.reshape(-1))
    ax.dsl.move(loc_w, r=weight_map[ts])
    ax.dsl.move(loc_m, r=token_map[ts])
    axd.pub(token_map)
    axd.pub(weight_map)
    axd.sub(token_map)
    axd.sub(weight_map)

    local_x = ax.dsl.create_tensor((tokens, hidden), ax.bf16)
    ax.dsl.move(normed, r=local_x)
    counts = ax.dsl.sum(token_map, dim=0, output_dtype=ax.int32)
    if not getattr(ax.dsl, "_babelfish_nonzero_padded", False):
        counts = ax.dsl.concat(counts, zero, dim=0)
    weight_map_et = ax.dsl.transpose(weight_map, perm=(1, 0))
    active_ids, active_count = ax.dsl.nonzero(counts)
    active_i32 = ax.dsl.add(active_count, zero, output_dtype=ax.int32)
    last_valid = ax.dsl.sub(active_i32, one, output_dtype=ax.int32)
    n_waves = ax.dsl.cast(
        ax.dsl.floor(
            ax.dsl.div(
                ax.dsl.add(active_count, ax.dsl.full((1,), ax.fp32, fill_value=3.0), output_dtype=ax.fp32),
                four_f32,
                output_dtype=ax.fp32,
            )
        ),
        dtype=ax.int32,
    )
    local_acc = ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=(tokens, hidden))

    w_g_only = w_gate[:, :intermediate, :]
    ws_g_only = w_scale_gate[:, :intermediate, :]
    w_u_only = w_gate[:, intermediate:, :]
    ws_u_only = w_scale_gate[:, intermediate:, :]

    def load_gate_for_wave(w_i32, dst_w, dst_s):
        idx = ax.dsl.minimum(
            ax.dsl.add(ax.dsl.mul(w_i32, four, output_dtype=ax.int32), core_const, output_dtype=ax.int32),
            last_valid,
        )
        exp = gather_rows(active_ids, idx, dim=0, banks=banks).reshape(1)
        load_tile(w_g_only, index=exp, r=dst_w, banks=banks)
        load_tile(ws_g_only, index=exp, r=dst_s, banks=banks)

    def run_wave(wave, acc, cur_gw, cur_gs, pf_wave, pf_gw, pf_gs):
        idx = ax.dsl.add(ax.dsl.mul(wave, four, output_dtype=ax.int32), core_const, output_dtype=ax.int32)
        rem = ax.dsl.sub(active_i32, idx, output_dtype=ax.int32)
        valid_f = ax.dsl.cast(ax.dsl.minimum(ax.dsl.maximum(rem, zero), one), dtype=ax.bf16)
        safe_idx = ax.dsl.minimum(idx, last_valid)
        expert = gather_rows(active_ids, safe_idx, dim=0, banks=banks).reshape(1)
        w_row = ax.dsl.mul(
            gather_rows(weight_map_et, expert, dim=0, banks=banks).reshape(tokens, 1),
            valid_f,
            output_dtype=ax.bf16,
        )
        gate_s2 = gather_rows(w_scale2_gate, expert, dim=0, banks=banks).reshape(1, 2)
        g_s2 = gate_s2[:, :1].reshape(1)
        u_s2 = gate_s2[:, 1:].reshape(1)
        down_s2 = gather_rows(w_scale2_down, expert, dim=0, banks=banks).reshape(1)

        up_w = load_tile(w_u_only, index=expert, banks=banks)
        up_s = load_tile(ws_u_only, index=expert, banks=banks)
        g_proj = ax.dsl.matmul(
            local_x,
            cur_gw,
            w_scale=cur_gs,
            w_scale2=g_s2,
            transposed=True,
            output_dtype=ax.bf16,
        )

        down_w = load_tile(w_down, index=expert, banks=banks)
        down_s = load_tile(w_scale_down, index=expert, banks=banks)
        u_proj = ax.dsl.matmul(
            local_x,
            up_w,
            w_scale=up_s,
            w_scale2=u_s2,
            transposed=True,
            output_dtype=ax.bf16,
        )
        act = ax.dsl.mul(ax.dsl.silu(g_proj), u_proj, output_dtype=ax.bf16)

        if pf_wave is not None:
            load_gate_for_wave(pf_wave, pf_gw, pf_gs)
        dout = ax.dsl.matmul(
            act,
            down_w,
            w_scale=down_s,
            w_scale2=down_s2,
            transposed=True,
            output_dtype=ax.bf16,
        )
        dout = ax.dsl.mul(dout, w_row, output_dtype=ax.bf16)
        return ax.dsl.add(acc, dout, output_dtype=ax.fp32)

    gw_a = ax.dsl.create_tensor((intermediate, hidden), w_gate.dtype)
    gs_a = ax.dsl.create_tensor((intermediate, w_scale_gate.shape[-1]), w_scale_gate.dtype)
    gw_b = ax.dsl.create_tensor((intermediate, hidden), w_gate.dtype)
    gs_b = ax.dsl.create_tensor((intermediate, w_scale_gate.shape[-1]), w_scale_gate.dtype)

    load_gate_for_wave(zero, gw_a, gs_a)
    load_gate_for_wave(one, gw_b, gs_b)
    local_acc = run_wave(zero, local_acc, gw_a, gs_a, None, None, None)

    pairs = ax.dsl.cast(
        ax.dsl.floor(
            ax.dsl.div(
                ax.dsl.cast(ax.dsl.sub(n_waves, two, output_dtype=ax.int32), dtype=ax.fp32),
                two_f32,
                output_dtype=ax.fp32,
            )
        ),
        dtype=ax.int32,
    )

    def pair_body(p, acc, ga, sa, gb, sb):
        w1 = ax.dsl.add(ax.dsl.mul(p, two, output_dtype=ax.int32), one, output_dtype=ax.int32)
        w2 = ax.dsl.add(w1, one, output_dtype=ax.int32)
        w3 = ax.dsl.add(w2, one, output_dtype=ax.int32)
        acc = run_wave(w1, acc, gb, sb, w2, ga, sa)
        acc = run_wave(w2, acc, ga, sa, w3, gb, sb)
        return (acc, ga, sa, gb, sb)

    local_acc, gw_a, gs_a, gw_b, gs_b = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        zero,
        pairs,
        one,
        pair_body,
        local_acc,
        gw_a,
        gs_a,
        gw_b,
        gs_b,
        unroll_factor=1,
    )

    w_rem = ax.dsl.add(ax.dsl.mul(pairs, two, output_dtype=ax.int32), one, output_dtype=ax.int32)
    has_two = ax.dsl.sub(ax.dsl.sub(n_waves, w_rem, output_dtype=ax.int32), one, output_dtype=ax.int32)
    w_last = ax.dsl.add(w_rem, one, output_dtype=ax.int32)
    local_acc = run_wave(w_rem, local_acc, gw_b, gs_b, w_last, gw_a, gs_a)

    def tail2(_, acc):
        return (run_wave(w_last, acc, gw_a, gs_a, None, None, None),)

    (local_acc,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, has_two, one, tail2, local_acc, unroll_factor=1)

    reduce_buf = ax.dsl.create_tensor((cores, tokens, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    ax.dsl.cast(local_acc, dtype=ax.bf16, r=reduce_buf[core : core + 1].reshape(tokens, hidden))
    axd.pub(reduce_buf)
    axd.sub(reduce_buf)

    s01 = ax.dsl.add(
        reduce_buf[0:1, :, hs].reshape(tokens, hidden_width),
        reduce_buf[1:2, :, hs].reshape(tokens, hidden_width),
        output_dtype=ax.fp32,
    )
    s23 = ax.dsl.add(
        reduce_buf[2:3, :, hs].reshape(tokens, hidden_width),
        reduce_buf[3:4, :, hs].reshape(tokens, hidden_width),
        output_dtype=ax.fp32,
    )
    routed_shard = ax.dsl.add(s01, s23, output_dtype=ax.bf16)
    residual_shard = load_tile(x[:, hs], banks=banks)
    final_shard = ax.dsl.add(residual_shard, routed_shard, output_dtype=ax.bf16)
    ax.dsl.store(final_shard, r=output_ax[:, hs])
    return output_ax


def _forward_babelfish_batch_decode_impl(
    x,
    request_count,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    output,
    head_logits,
    cos,
    sin,
    layouts,
    weights,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows == 8 and x.shape == output.shape
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    assert cores == 4
    width = hidden_dim // cores
    owned = slice(core * width, (core + 1) * width)

    current = x
    for gi, layout in enumerate(layouts):
        stages = block_stages(layout, weights)
        blocks = stages[0][1]["w_q"].shape[0]
        for bi in range(blocks):
            layer_index = ax.dsl.full((1,), ax.int32, bi)
            (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)
            kv = weights[f"g{gi}_kv{bi}"]
            _batch_decode_attention(
                current,
                attn,
                kv,
                request_count,
                indptr,
                indices,
                valid_kv_len,
                cache_location,
                output,
                cos,
                sin,
                banks,
            )
            axd.pub(output)
            axd.sub(output)
            _batch_moe_experts(
                output,
                input_norm_w=mlp["input_norm_w"],
                w_route=mlp["w_route"],
                w_scale_route=mlp["w_scale_route"],
                w_scale2_route=mlp["w_scale2_route"],
                w_gate=mlp["w_gate"],
                w_scale_gate=mlp["w_scale_gate"],
                w_scale2_gate=mlp["w_scale2_gate"],
                w_down=mlp["w_down"],
                w_scale_down=mlp["w_scale_down"],
                w_scale2_down=mlp["w_scale2_down"],
                valid_tokens=request_count,
                output_ax=current,
                norm_eps=mlp["norm_eps"],
                top_k=mlp["top_k"],
                num_experts=mlp["num_experts"],
                banks=banks,
            )
            axd.pub(current)
            axd.sub(current)

    ax.dsl.move(current[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    rmsnorm_gemm(
        output,
        norm_weight=weights["head_norm"],
        b_t=weights["head_w"],
        b_scale=weights["head_s"],
        b_scale2=weights["head_s2"],
        bias=None,
        output=head_logits,
        normalized_ddr=x,
        eps=1e-6,
        tile_size=(8, 256, 8),
    )
    axd.pub(head_logits)
    axd.sub(head_logits)
    return output


def create_babelfish_batch_decode_kernel(
    weight_names: list[str],
    wrapper_dir: Path,
    func_name: str,
    *,
    run_mode=ax.RunMode.CRUN,
    enable_cache: bool = True,
    cache_path: Path | None = None,
    dump_path: Path | None = None,
):
    """Generate a static-signature wrapper module for B=8 multi-concurrency decode."""
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    fixed = [
        "x", "request_count", "indptr", "indices", "valid_kv_len",
        "cache_location", "output", "head_logits", "cos", "sin", "layouts",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "from babelfish_text_kernel import _forward_babelfish_batch_decode_impl",
        "",
        f"def {func_name}(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    _weights = {",
        *kw_dict,
        "    }",
        "    output = _forward_babelfish_batch_decode_impl(",
        "        x, request_count, indptr, indices, valid_kv_len,",
        "        cache_location, output, head_logits, cos, sin, layouts, _weights,",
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
