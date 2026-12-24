"""Qwen3-Omni-30B-A3B 4-core multi-bucket (B=4/8/16) online-argmax batch decode kernel (AX8860P).

Key capabilities:
  1. Parameterized for B in {4, 8, 16} (4-core symmetric rows_per_core = B // 4):
     - B=4  (`decode.batch4`): dedicated bucket for 2..4 concurrent slots (-np 4).
     - B=8  (`decode.batch`):  5..8 concurrent slots (-np 8).
     - B=16 (`decode.batch16`): 9..16 concurrent slots (-np 16, peak throughput).
  2. Online-ArgMax fused LM head (`rmsnorm_gemm_online_argmax`, UNROLL_N=2,
     tile_size=(B, 256, B)): computes per-tile argmax & top logit in OCM while
     `out [B, 256]` is hot, eliminating the full-vocab DDR read-back pass while
     keeping `store_output=True` for seamless non-greedy fallback (`temperature > 0`).
  3. Hardware-validated AX8860P implementation:
     - Exact power-of-two multiply (`mul(..., 0.25)` / `mul(..., 0.5)`) instead of hardware
       reciprocal `ax.dsl.div` inside `_batch_moe_experts` wave counting.
     - Inline 2D-view `select_scatter_add` (compatible with pinned `ax_kernels-0.1.0`).
     - Ordered non-NMC FP32 router matmul (`DISABLE_BF16_NMC=1`).
     - 100% shared weight banks & KV pool layout with `decode` and `prefill_*` kernels.
"""
from __future__ import annotations

import gc
import importlib.util
import math
import pickle
from pathlib import Path

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.attn_utils.common import rmsnorm, rope_impl
from ax_kernels.attention.flash_attn import (
    paged_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
)
from ax_kernels.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from ax_kernels.models.weights import block_arguments, block_layer, block_stages

H = 2048
HQ = 32
KVH = 4
HD = 128
E = 128
MI = 768
TOPK_EXPERTS = 8
VOCAB = 152064
ROPE_THETA = 1000000.0
SUPPORTED_BATCH_ROWS = (4, 8, 16)
GROUPS = 8
GROUP_LAYERS = 6
ROT = HD
LM_HEAD_UNROLL_N = 2
LM_HEAD_TILE_N = 256


def select_scatter_add(x, indices, *, dim: int = 0, r):
    """Write disjoint row slice ``x`` into ``r`` at ``indices`` along dim 0 via 2D view."""
    assert dim == 0
    inner = 1
    for s in r.shape[1:]:
        inner *= s
    ax.dsl.select_scatter(
        x.reshape(x.shape[0], inner),
        indices,
        dim=0,
        r=r.reshape(r.shape[0], inner),
    )
    return r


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


def rmsnorm_gemm_online_argmax(
    a,
    *,
    norm_weight,
    b_t,
    b_scale=None,
    b_scale2=None,
    bias=None,
    output=None,
    normalized_ddr=None,
    eps=1e-6,
    tile_size=(8, LM_HEAD_TILE_N, 8),
    argmax_ids=None,
    argmax_top_logits=None,
    store_output=True,
    unroll_n=LM_HEAD_UNROLL_N,
):
    """Fused RMSNorm + TP4 NVFP4 LM head + OCM online argmax (zero DDR logit read-back)."""
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tile_m, tile_n, shared_m = tile_size
    if a.shape[-1] % core_num != 0:
        raise ValueError(f"hidden size {a.shape[-1]} must be divisible by core_num={core_num}")
    shared_mem_type = ax.MemoryType.SHARED_OCM
    hidden_per_core = a.shape[-1] // core_num
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    hidden_size = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=a.shape[-1])
    eps_value = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)
    norm_weight_tile = ax.dsl.load(norm_weight[hidden_slice])
    total_n_tiles = math.ceil(b_t.shape[0] / tile_n)
    projection_dtype = ax.bf16 if b_scale is not None else b_t.dtype
    scale2 = ax.dsl.load(b_scale2) if b_scale2 is not None else None
    normalized_shared = (
        ax.dsl.create_tensor(
            (shared_m, a.shape[-1]),
            projection_dtype,
            shared_mem_type,
            name="rmsnorm_gemm_normalized_shared",
        )
        if a.shape[0] <= shared_m
        else None
    )

    # Stage 1: normalize every M tile across 4 cores in SHARED_OCM.
    for chunk_offset in range(0, a.shape[0], shared_m):
        chunk_end = min(a.shape[0], chunk_offset + shared_m)
        for offset_m in range(chunk_offset, chunk_end, tile_m):
            m_end = min(chunk_end, offset_m + tile_m)
            row_slice = slice(offset_m, m_end)
            shared_row_slice = slice(offset_m - chunk_offset, m_end - chunk_offset)
            a_tile = ax.dsl.load(a[row_slice, hidden_slice])
            square = ax.dsl.mul(a_tile, a_tile, output_dtype=ax.fp32)
            partial_sums = ax.dsl.create_tensor(
                (core_num, m_end - offset_m),
                ax.fp32,
                shared_mem_type,
                name=f"rmsnorm_gemm_partial_sums_{offset_m}",
            )
            ax.dsl.sum(
                square,
                dim=-1,
                keepdim=True,
                output_dtype=ax.fp32,
                r=partial_sums[core_id : core_id + 1, :].reshape(m_end - offset_m, 1),
            )
            axd.pub(partial_sums)
            axd.sub(partial_sums)
            square_sum_shared = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32)
            square_sum_shared = square_sum_shared.reshape(m_end - offset_m, 1)
            variance = ax.dsl.div(square_sum_shared, hidden_size, output_dtype=ax.fp32)
            rms = ax.dsl.sqrt(ax.dsl.add(variance, eps_value, output_dtype=ax.fp32))
            normalized = ax.dsl.mul(
                ax.dsl.div(a_tile, rms, output_dtype=ax.fp32),
                norm_weight_tile,
                output_dtype=projection_dtype,
                r=(
                    None
                    if a.shape[0] > shared_m
                    else normalized_shared[shared_row_slice, hidden_slice]
                ),
            )
            if a.shape[0] > shared_m:
                ax.dsl.store(r=normalized_ddr[row_slice, hidden_slice], x=normalized)
            elif normalized_ddr is not None:
                ax.dsl.store(
                    r=normalized_ddr[row_slice, hidden_slice],
                    x=normalized_shared[shared_row_slice, hidden_slice],
                )

    # Stage 2: N-outer weight streaming with UNROLL_N=2 prefetch & OCM online argmax.
    normalized_input = normalized_shared if a.shape[0] <= shared_m else normalized_ddr
    axd.pub(normalized_input)
    axd.sub(normalized_input)
    total_groups = total_n_tiles // unroll_n

    do_online_argmax = argmax_ids is not None
    if do_online_argmax:
        assert a.shape[0] <= shared_m and tile_m == a.shape[0], "online argmax expects single M tile"
        core_groups = len(range(core_id, total_groups, core_num))
        core_tails = sum(1 for ti in range(total_groups * unroll_n, total_n_tiles) if ti % core_num == core_id)
        core_tile_count = core_groups * unroll_n + core_tails
        core_vals = ax.dsl.create_tensor((a.shape[0], max(1, core_tile_count)), ax.fp32)
        core_idxs = ax.dsl.create_tensor((a.shape[0], max(1, core_tile_count)), ax.int32)
        core_pos = 0

    for group_idx in range(core_id, total_groups, core_num):
        group_base = group_idx * unroll_n * tile_n
        n_slices = []
        n_offsets = []
        b_tiles = []
        scale_tiles = []
        bias_tiles = [] if bias is not None else None
        for u in range(unroll_n):
            offset_n = group_base + u * tile_n
            n_end = min(b_t.shape[0], offset_n + tile_n)
            n_slice = slice(offset_n, n_end)
            n_slices.append(n_slice)
            n_offsets.append(offset_n)
            b_tiles.append(ax.dsl.load(b_t[n_slice, :]))
            scale_tiles.append(ax.dsl.load(b_scale[n_slice, :]) if b_scale is not None else None)
            if bias is not None:
                bias_tiles.append(ax.dsl.load(bias[n_slice]).reshape(1, n_end - offset_n))
        for chunk_offset in range(0, a.shape[0], shared_m):
            chunk_end = min(a.shape[0], chunk_offset + shared_m)
            for offset_m in range(chunk_offset, chunk_end, tile_m):
                m_end = min(chunk_end, offset_m + tile_m)
                row_slice = slice(offset_m, m_end)
                shared_row_slice = slice(offset_m - chunk_offset, m_end - chunk_offset)
                if a.shape[0] > shared_m:
                    normalized_tile = ax.dsl.load(normalized_ddr[row_slice, :])
                else:
                    normalized_tile = normalized_shared[shared_row_slice, :]
                for u in range(unroll_n):
                    out = ax.dsl.matmul(
                        normalized_tile,
                        b_tiles[u],
                        w_scale=scale_tiles[u],
                        w_scale2=scale2,
                        transposed=True,
                        output_dtype=ax.fp32,
                    )
                    if bias is not None:
                        out = ax.dsl.add(out, bias_tiles[u], output_dtype=ax.fp32)
                    if store_output and output is not None:
                        ax.dsl.store(r=output[row_slice, n_slices[u]], x=out)
                    if do_online_argmax:
                        t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
                        ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, core_pos : core_pos + 1])
                        if n_offsets[u] != 0:
                            ax.dsl.add(
                                t_idx,
                                ax.dsl.full((1,), ax.int32, fill_value=n_offsets[u]),
                                r=core_idxs[:, core_pos : core_pos + 1],
                            )
                        else:
                            ax.dsl.move(t_idx, r=core_idxs[:, core_pos : core_pos + 1])
                        core_pos += 1

    # Handle any unpaired tail N tile on its round-robin core.
    for tile_idx in range(total_groups * unroll_n, total_n_tiles):
        if tile_idx % core_num != core_id:
            continue
        offset_n = tile_idx * tile_n
        n_end = min(b_t.shape[0], offset_n + tile_n)
        n_slice = slice(offset_n, n_end)
        b_tile = ax.dsl.load(b_t[n_slice, :])
        scale_tile = ax.dsl.load(b_scale[n_slice, :]) if b_scale is not None else None
        if bias is not None:
            bias_tile = ax.dsl.load(bias[n_slice]).reshape(1, n_end - offset_n)
        for chunk_offset in range(0, a.shape[0], shared_m):
            chunk_end = min(a.shape[0], chunk_offset + shared_m)
            for offset_m in range(chunk_offset, chunk_end, tile_m):
                m_end = min(chunk_end, offset_m + tile_m)
                row_slice = slice(offset_m, m_end)
                shared_row_slice = slice(offset_m - chunk_offset, m_end - chunk_offset)
                if a.shape[0] > shared_m:
                    normalized_tile = ax.dsl.load(normalized_ddr[row_slice, :])
                else:
                    normalized_tile = normalized_shared[shared_row_slice, :]
                out = ax.dsl.matmul(
                    normalized_tile,
                    b_tile,
                    w_scale=scale_tile,
                    w_scale2=scale2,
                    transposed=True,
                    output_dtype=ax.fp32,
                )
                if bias is not None:
                    out = ax.dsl.add(out, bias_tile, output_dtype=ax.fp32)
                if store_output and output is not None:
                    ax.dsl.store(r=output[row_slice, n_slice], x=out)
                if do_online_argmax:
                    t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
                    ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, core_pos : core_pos + 1])
                    if offset_n != 0:
                        ax.dsl.add(
                            t_idx,
                            ax.dsl.full((1,), ax.int32, fill_value=offset_n),
                            r=core_idxs[:, core_pos : core_pos + 1],
                        )
                    else:
                        ax.dsl.move(t_idx, r=core_idxs[:, core_pos : core_pos + 1])
                    core_pos += 1

    # Stage 3: 4-core OCM reduction of per-core winners -> head_ids [B], head_top_vals [B].
    if do_online_argmax:
        rows = a.shape[0]
        vocab = b_t.shape[0]
        shared_vals = ax.dsl.create_tensor(
            (rows, core_num), ax.fp32, ax.MemoryType.SHARED_OCM, name="online_argmax_vals"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rows, core_num), ax.int32, ax.MemoryType.SHARED_OCM, name="online_argmax_idxs"
        )
        local_win = ax.dsl.argmax(core_vals, dim=1, keepdim=1)
        ax.dsl.gather(core_vals, local_win, dim=1, r=shared_vals[:, core_id : core_id + 1])
        ax.dsl.gather(core_idxs, local_win, dim=1, r=shared_idxs[:, core_id : core_id + 1])
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core_id == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
            top_val = ax.dsl.gather(shared_vals, winner, dim=1).reshape(rows)
            result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rows)
            result = ax.dsl.clip(result, min=0, max=vocab - 1)
            ax.dsl.store(r=argmax_ids, x=result)
            if argmax_top_logits is not None:
                ax.dsl.store(r=argmax_top_logits, x=top_val)
        axd.pub(argmax_ids)
        axd.sub(argmax_ids)
        if argmax_top_logits is not None:
            axd.pub(argmax_top_logits)
            axd.sub(argmax_top_logits)
    if store_output and output is not None:
        axd.pub(output)
        axd.sub(output)

    return output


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
    """Multi-request (B in {4, 8, 16}, 1 tok/req) GQA with shared NVFP4 projections and BF16 paged KV."""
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
    q = ax.dsl.create_tensor(normalized_q.shape, dtype=ax.bf16, name="omni_bd_q")
    k = ax.dsl.create_tensor(normalized_k.shape, dtype=ax.bf16, name="omni_bd_k")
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
    """EP4 ping-pong double-buffered MoE (B in {4, 8, 16}, E=128, MI=768, no shared expert)."""
    tokens, hidden = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    experts, _, intermediate = w_down.shape
    assert cores == 4 and tokens in SUPPORTED_BATCH_ROWS and experts == num_experts
    hidden_width = hidden // cores
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    es = slice(core * (experts // cores), (core + 1) * (experts // cores))
    rc = tokens // cores
    ts = slice(core * rc, (core + 1) * rc)

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    two = ax.dsl.full((1,), ax.int32, fill_value=2)
    four = ax.dsl.full((1,), ax.int32, fill_value=4)
    inv_two_f32 = ax.dsl.full((1,), ax.fp32, fill_value=0.5)
    inv_four_f32 = ax.dsl.full((1,), ax.fp32, fill_value=0.25)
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
    # Ordered non-NMC FP32 router matmul (matches ordered.patch policy).
    logits = ax.dsl.matmul(
        normed,
        router_weight,
        transposed=True,
        output_dtype=ax.fp32,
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
    counts = ax.dsl.concat(counts, zero, dim=0)
    weight_map_et = ax.dsl.transpose(weight_map, perm=(1, 0))
    active_ids, active_count = ax.dsl.nonzero(counts)
    active_i32 = ax.dsl.add(active_count, zero, output_dtype=ax.int32)
    last_valid = ax.dsl.sub(active_i32, one, output_dtype=ax.int32)
    # Exact IEEE-754 power-of-two multiply (0.25) instead of hardware reciprocal div(..., 4.0).
    n_waves = ax.dsl.cast(
        ax.dsl.floor(
            ax.dsl.mul(
                ax.dsl.add(active_count, ax.dsl.full((1,), ax.fp32, fill_value=3.0), output_dtype=ax.fp32),
                inv_four_f32,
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

    # Exact power-of-two multiply (0.5) instead of hardware reciprocal div(..., 2.0).
    pairs = ax.dsl.cast(
        ax.dsl.floor(
            ax.dsl.mul(
                ax.dsl.cast(ax.dsl.sub(n_waves, two, output_dtype=ax.int32), dtype=ax.fp32),
                inv_two_f32,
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


def _forward_omni_batch_decode_impl(
    x,
    request_count,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    output,
    head_logits,
    head_ids,
    head_top_vals,
    cos,
    sin,
    layouts,
    weights,
    store_logits: bool = True,
):
    input_banks = {value.name: value for value in weights.values() if hasattr(value, "name")}
    rows, hidden_dim = x.shape
    assert rows in SUPPORTED_BATCH_ROWS and x.shape == output.shape, f"Unsupported batch rows {rows}"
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

    rmsnorm_gemm_online_argmax(
        output,
        norm_weight=weights["head_norm"],
        b_t=weights["head_w"],
        b_scale=weights["head_s"],
        b_scale2=weights["head_s2"],
        bias=None,
        output=head_logits,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(rows, LM_HEAD_TILE_N, rows),
        argmax_ids=head_ids,
        argmax_top_logits=head_top_vals,
        store_output=store_logits,
    )
    return output


def create_omni_batch_decode_kernel(
    weight_names: list[str],
    wrapper_dir: Path,
    func_name: str,
    *,
    store_logits: bool = True,
    run_mode=ax.RunMode.CRUN,
    enable_cache: bool = True,
    cache_path: Path | None = None,
    dump_path: Path | None = None,
    dump_dsl_perf: bool = False,
):
    """Generate a static-signature wrapper module for B in {4, 8, 16} online-argmax decode."""
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    fixed = [
        "x", "request_count", "indptr", "indices", "valid_kv_len",
        "cache_location", "output", "head_logits", "head_ids", "head_top_vals",
        "cos", "sin", "layouts",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "from omni_batch_decode import _forward_omni_batch_decode_impl",
        "",
        f"def {func_name}(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    _weights = {",
        *kw_dict,
        "    }",
        "    output = _forward_omni_batch_decode_impl(",
        "        x, request_count, indptr, indices, valid_kv_len,",
        "        cache_location, output, head_logits, head_ids, head_top_vals,",
        "        cos, sin, layouts, _weights,",
        f"        store_logits={store_logits!r},",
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
    kwargs = dict(run_mode=run_mode, enable_cache=enable_cache, dump_dsl_perf=dump_dsl_perf)
    if cache_path is not None:
        kwargs["cache_path"] = cache_path
    if dump_path is not None:
        kwargs["dump_path"] = dump_path
    return ax.builder(**kwargs)(fn)


def rope_tables(rows: int):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    ang = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def nv(n: int, k: int, rng: torch.Generator, empty: bool = False):
    if empty:
        q = torch.empty((n, k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s = torch.empty((n, k // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
        return q, s
    q = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.randint(120, 126, (n, k // 16), generator=rng, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return q, s


def attn_weights(rng: torch.Generator, empty: bool = False):
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.float32),
        "w_norm_q": torch.ones(HD, dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.float32),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name] = nv(n, k, rng, empty=empty)
        w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
        w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def moe_weights(rng: torch.Generator, empty: bool = False):
    w = {
        "input_norm_w": torch.ones(H, dtype=torch.float32),
        "add_residual": True,
        "shared_expert_gate": None,
        "w_shared_expert_mlp_gate": None,
        "w_scale_shared_expert_mlp_gate": None,
        "w_scale2_shared_expert_mlp_gate": None,
        "w_shared_expert_mlp_up": None,
        "w_scale_shared_expert_mlp_up": None,
        "w_scale2_shared_expert_mlp_up": None,
        "w_shared_expert_mlp_down": None,
        "w_scale_shared_expert_mlp_down": None,
        "w_scale2_shared_expert_mlp_down": None,
        "norm_eps": 1e-6,
        "top_k": TOPK_EXPERTS,
        "num_experts": E,
        "norm_topk_prob": True,
        "fused_gate_up": True,
        "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
        "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
        "w_scale2_route": torch.ones(1, dtype=torch.float32),
    }
    q, s = nv(E * 2 * MI, H, rng, empty=empty)
    q = q.reshape(E, 2 * MI, H // 2)
    s = s.reshape(E, 2 * MI, H // 16)
    s2 = torch.ones(E, 2, dtype=torch.float32)
    w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"] = q, s, s2
    w["w_up"], w["w_scale_up"], w["w_scale2_up"] = q, s, s2
    q, s = nv(E * H, MI, rng, empty=empty)
    w["w_down"] = q.reshape(E, H, MI // 2)
    w["w_scale_down"] = s.reshape(E, H, MI // 16)
    w["w_scale2_down"] = torch.ones(E, dtype=torch.float32)
    return w


def head_weights(rng: torch.Generator, empty: bool = False):
    q, s = nv(VOCAB, H, rng, empty=empty)
    return {
        "head_norm": torch.ones(H, dtype=torch.float32),
        "head_w": q,
        "head_s": s,
        "head_s2": torch.ones(1, dtype=torch.float32),
    }


def make_layouts(
    group_count: int,
    pages: int,
    rng: torch.Generator,
    empty: bool = False,
    group_layers: int = GROUP_LAYERS,
):
    xs = []
    tensors = {}
    if empty:
        kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
        layers = [(kv_dummy, attn_weights(rng, empty=True), moe_weights(rng, empty=True)) for _ in range(group_layers)]
        layout0, weights0 = prefixed_group_arguments(layers, prefix="g0_")
        specs = [(k, tuple(v.shape), v.dtype) for k, v in weights0.items()]
        raw0 = pickle.loads(layout0)
        del layers, weights0
        gc.collect()
        for gi in range(group_count):
            pre = f"g{gi}_"
            rename = {k: pre + k[3:] for k, _, _ in specs}
            lay_i = tuple(
                (
                    _rename_layout_expr(kv, rename),
                    {nm: _rename_layout_expr(val, rename) for nm, val in attn.items()},
                    {nm: _rename_layout_expr(val, rename) for nm, val in mlp.items()},
                )
                for kv, attn, mlp in raw0
            )
            xs.append(pickle.dumps(lay_i, protocol=5))
            for k, shp, dt in specs:
                tensors[pre + k[3:]] = torch.empty(shp, dtype=dt)
            for j in range(group_layers):
                tensors[f"{pre}kv{j}"] = torch.empty((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
        return tuple(xs), tensors
    for gi in range(group_count):
        kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
        layers = [(kv_dummy, attn_weights(rng), moe_weights(rng)) for _ in range(group_layers)]
        layout, weights = prefixed_group_arguments(layers, prefix=f"g{gi}_")
        for j in range(group_layers):
            weights[f"g{gi}_kv{j}"] = torch.empty((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
        xs.append(layout)
        tensors.update(weights)
    return tuple(xs), tensors


def compile_batch_decode(out: Path, pages: int, batch_rows: int, *, store_logits: bool = True) -> Path:
    assert batch_rows in SUPPORTED_BATCH_ROWS, f"Unsupported batch_rows={batch_rows}"
    torch.set_num_threads(8)
    ax.init(chip_num=1)
    rng = torch.Generator().manual_seed(20261210)
    lay, bank_weights = make_layouts(GROUPS, pages, rng, empty=True)
    weights = dict(head_weights(rng, empty=True))
    weights.update(bank_weights)
    cos, sin = rope_tables(batch_rows)
    cache_dir = out / f"cache_batch_decode{batch_rows}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel = create_omni_batch_decode_kernel(
        sorted(weights.keys()),
        wrapper_dir=cache_dir,
        func_name=f"forward_omni_batch_decode{batch_rows}",
        store_logits=store_logits,
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / f"artifacts_batch_decode{batch_rows}",
    )
    x = (torch.randn(batch_rows, H, generator=rng) * 0.03).bfloat16()
    request_count = torch.tensor([batch_rows], dtype=torch.int32)
    indptr = torch.arange(batch_rows + 1, dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    valid_kv_len = torch.full((batch_rows,), 16, dtype=torch.int32)
    cache_location = torch.zeros((batch_rows, 2), dtype=torch.int32)
    output = torch.empty_like(x)
    head_logits = torch.empty((batch_rows, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((batch_rows,), dtype=torch.int32)
    head_top_vals = torch.empty((batch_rows,), dtype=torch.float32)

    args = (
        x, request_count, indptr, indices, valid_kv_len,
        cache_location, output, head_logits, head_ids, head_top_vals, cos, sin, lay,
    )
    binary = kernel[4, 4].compile(*args, **weights)
    return Path(binary)
def compile_decode1_online(out: Path, pages: int) -> Path:
    """Compile the 48-layer B=1 online-argmax decode graph (drops unused topk/argmax second pass)."""
    torch.set_num_threads(8)
    ax.init(chip_num=1)
    rng = torch.Generator().manual_seed(20261210)
    lay, bank_weights = make_layouts(GROUPS, pages, rng, empty=True)
    weights = dict(head_weights(rng, empty=True))
    weights.update(bank_weights)
    cos, sin = rope_tables(1)

    cache_dir = out / "cache_decode1_online"
    cache_dir.mkdir(parents=True, exist_ok=True)
    weight_names = sorted(weights.keys())

    fixed = [
        "x", "position_ids", "indptr", "indices", "last_page_len", "cache_location",
        "output", "head_x", "head_rows", "head_run", "head_logits", "head_ids",
        "head_vmax", "cos", "sin", "layouts",
    ]
    kw_params = [f"    {n}=None," for n in weight_names]
    kw_dict = [f'        "{n}": {n},' for n in weight_names]
    src = "\n".join([
        "import axnn.dsl as ax",
        "from axnn.dsl import parallel as axd",
        "from babelfish_text_kernel import _attention",
        "from ax_kernels.models.weights import block_layer, block_stages",
        "from ax_kernels.moe.m_qwen3 import moe_experts",
        "from omni_batch_decode import rmsnorm_gemm_online_argmax",
        "",
        "def forward_omni_decode1_online(",
        *[f"    {p}," for p in fixed],
        "    *,",
        *kw_params,
        "):",
        "    weights = {",
        *kw_dict,
        "    }",
        "    input_banks = {v.name: v for v in weights.values() if hasattr(v, 'name')}",
        "    rows, hidden_dim = x.shape",
        "    assert rows == 1 and x.shape == output.shape",
        "    core = ax.program_id(0)",
        "    cores = ax.num_programs(0)",
        "    assert cores == 4",
        "    width = hidden_dim // cores",
        "    owned = slice(core * width, (core + 1) * width)",
        "    current = x",
        "    for gi, layout in enumerate(layouts):",
        "        stages = block_stages(layout, weights)",
        "        blocks = stages[0][1]['w_q'].shape[0]",
        "        for bi in range(blocks):",
        "            layer_index = ax.dsl.full((1,), ax.int32, bi)",
        "            (_, attn, mlp), banks = block_layer(stages[0], layer_index, input_banks)",
        "            kv = weights[f'g{gi}_kv{bi}']",
        "            _attention(",
        "                current, attn, kv, rows, position_ids, indptr, indices,",
        "                last_page_len, cache_location, output, banks, cos, sin, None,",
        "            )",
        "            axd.pub(output)",
        "            axd.sub(output)",
        "            moe_experts(output, output_ax=current, banks=banks, **mlp)",
        "            axd.pub(current)",
        "            axd.sub(current)",
        "    ax.dsl.move(current[:, owned], r=output[:, owned])",
        "    axd.pub(output)",
        "    axd.sub(output)",
        "    def head_step(_, state):",
        "        idx = ax.dsl.load(head_rows)",
        "        ax.dsl.index_select(output, idx, dim=0, r=head_x)",
        "        axd.pub(head_x)",
        "        axd.sub(head_x)",
        "        rmsnorm_gemm_online_argmax(",
        "            head_x,",
        "            norm_weight=weights['head_norm'],",
        "            b_t=weights['head_w'],",
        "            b_scale=weights['head_s'],",
        "            b_scale2=weights['head_s2'],",
        "            bias=None,",
        "            output=head_logits,",
        "            normalized_ddr=None,",
        "            eps=1e-6,",
        "            tile_size=(1, 256, 1),",
        "            argmax_ids=head_ids,",
        "            argmax_top_logits=head_vmax,",
        "            store_output=True,",
        "        )",
        "        return (state,)",
        "    head_index = ax.dsl.zeros((1,), ax.int32)",
        "    head_state = ax.dsl.zeros((1,), ax.int32)",
        "    head_stop = ax.dsl.load(head_run)",
        "    head_zero = ax.dsl.zeros((1,), ax.int32)",
        "    head_one = ax.dsl.full((1,), ax.int32, 1)",
        "    ax.dsl.range(head_index, head_zero, head_stop, head_one, head_step, head_state, unroll_factor=1)",
        "    return output",
        "",
    ])
    mod_path = cache_dir / "_gen_forward_omni_decode1_online.py"
    mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location("_gen_forward_omni_decode1_online", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / "artifacts_decode1_online",
    )(mod.forward_omni_decode1_online)

    x = (torch.randn(1, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(1, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    last = torch.tensor([1], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    head_rows = torch.arange(1, dtype=torch.int32)
    head_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((1, H), dtype=torch.bfloat16)
    head_logits = torch.empty((1, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((1,), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    args = (
        x, pos, indptr, indices, last, loc, output,
        head_x, head_rows, head_run, head_logits, head_ids, vmax,
        cos, sin, lay,
    )
    return Path(kernel[4, 4].compile(*args, **weights))
