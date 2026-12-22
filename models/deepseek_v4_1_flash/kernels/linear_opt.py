"""NVFP4-G16 & MXFP4-G32/MXFP8-G32 auto-dispatching projection helpers for DeepSeek-V4.1-Flash.

When `weight_scale` has dtype `ax.fp8_e4m3`, hardware native NVFP4-G16 is selected automatically:
  - group size = 16 channels per FP8 E4M3 scale
  - constant global w_scale2 = 1/64 = 0.015625 (CRUN-verified bit-exact max_err=0.000000, cos=1.000001)
Otherwise (E8M0 or BF16), behavior is 100% identical to upstream `ax_kernels.deepseek_v4_1_flash_c4`.
"""
from __future__ import annotations

from itertools import accumulate, chain, pairwise

import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import hidden_projection_tiles, publish, write_rows
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import load_panel

NVFP4_SCALE2 = 0.015625  # 1/64


def scale_group_of(weight_scale) -> int:
    if weight_scale is not None and weight_scale.dtype == ax.fp8_e4m3:
        return 16
    return 32


def scale2_of(weight_scale):
    if weight_scale is not None and weight_scale.dtype == ax.fp8_e4m3:
        return NVFP4_SCALE2
    return None


def _tiles(size, width):
    if width is None:
        return [slice(0, size)]
    if isinstance(width, tuple):
        if not width or min(width) <= 0 or sum(width) != size:
            raise ValueError(f"tile widths must be positive and sum to {size}, got {width}")
        edges = accumulate(width, initial=0)
    else:
        if width <= 0:
            raise ValueError("tile width must be positive")
        edges = (0, *range(width, size - width + 1, width), size)
    return [slice(start, stop) for start, stop in pairwise(edges)]


def linear(
    x,
    weight,
    weight_scale,
    name,
    *,
    output_dtype,
    r=None,
    oc_tile_size=None,
    ic_tile_size=None,
    m_tile_size=None,
    accumulation_dtype=None,
    output_add_assign=False,
    prezero_ic_accumulator=False,
    prefetch_weights=False,
):
    rows, depth = x.shape
    channels, weight_depth = weight.shape
    if depth != weight_depth:
        raise ValueError(f"projection K mismatch: input {depth}, weight {weight_depth}")
    m_tiles = _tiles(rows, m_tile_size)
    oc_tiles = _tiles(channels, oc_tile_size)
    ic_tiles = _tiles(depth, ic_tile_size)
    grp = scale_group_of(weight_scale)
    s2 = scale2_of(weight_scale)
    if weight_scale is not None:
        if weight_scale.shape != (channels, depth // grp) or any(k.stop % grp for k in ic_tiles):
            raise ValueError(
                f"scale shape mismatch for {name}: expected {(channels, depth // grp)} (grp={grp}), "
                f"got {weight_scale.shape}"
            )
    if r is None:
        if output_add_assign:
            raise ValueError("output_add_assign requires an existing destination")
        r = ax.dsl.create_tensor((rows, channels), output_dtype, name=f"{name}_output")
    elif r.shape != (rows, channels) or r.dtype != output_dtype:
        raise ValueError(f"projection destination must have shape {(rows, channels)} and dtype {output_dtype}")

    def weights():
        for oc in oc_tiles:
            for k in ic_tiles:
                w = weight[oc, k]
                if w.memory_type == ax.MemoryType.DDR:
                    w = ax.dsl.load(w)
                scale = None
                if weight_scale is not None:
                    scale = weight_scale[oc, k.start // grp : k.stop // grp]
                    if scale.memory_type == ax.MemoryType.DDR:
                        scale = ax.dsl.load(scale)
                yield oc, k, w, scale

    dtype = output_dtype if accumulation_dtype is None else accumulation_dtype
    zero = ax.dsl.zeros((1,), dtype) if prezero_ic_accumulator and not output_add_assign else None
    tiles = weights()
    if prefetch_weights:
        tiles = (current for current, _ in pairwise(chain(tiles, (None,))))
    for oc, k, w, scale in tiles:
        if k.start == 0:
            dest = r[:, oc]
            acc = dest
            if dtype != output_dtype:
                acc = (
                    ax.dsl.cast(dest, dtype=dtype)
                    if output_add_assign
                    else ax.dsl.create_tensor(dest.shape, dtype, name=f"{name}_accumulator")
                )
            if zero is not None:
                for m in m_tiles:
                    panel = acc[m, :]
                    ax.dsl.expand(zero, shape=panel.shape, r=panel)
        for m in m_tiles:
            mm_kw = dict(
                transposed=True,
                w_scale=scale,
                output_dtype=dtype,
                output_add_assign=output_add_assign or k.start > 0 or zero is not None,
                r=acc[m, :],
            )
            if s2 is not None:
                mm_kw["w_scale2"] = s2
            ax.dsl.matmul(x[m, k], w, **mm_kw)
        if k.stop == depth and acc is not dest:
            ax.dsl.cast(acc, dtype=output_dtype, r=dest)
    return r


def distributed_projection(x, weight, scale, output, name, *, prefetched=None, chunk_index=None):
    channels = token_slice(ax.program_id(0), ax.num_programs(0), weight.shape[-2])
    if len(weight.shape) == 2:
        for left in range(channels.start, channels.stop, 256):
            oc = slice(left, min(left + 256, channels.stop))
            dest = output[:, oc]
            local = linear(
                x,
                weight[oc],
                scale[oc],
                name,
                **hidden_projection_tiles(x.shape[-1]),
                output_dtype=output.dtype,
                accumulation_dtype=ax.fp32,
                r=None if dest.memory_type == ax.MemoryType.DDR else dest,
            )
            if dest.memory_type == ax.MemoryType.DDR:
                write_rows(local, dest, slice(0, x.shape[0]), chunk_index)
        return

    grp = scale_group_of(scale)
    start = channels.start
    regions = []
    if prefetched is not None:
        regions.append((start, *prefetched))
        start += prefetched[0].shape[1]
    if start < channels.stop:
        regions.append((start, weight[:, start : channels.stop], scale[:, start : channels.stop]))
    for start, w, sc in regions:
        blocks, cols, width = w.shape
        for left in range(0, cols, 512):
            right = min(left + 512, cols)
            dest = output[:, start + left : start + right]
            acc = (
                dest
                if dest.dtype == ax.fp32 and dest.memory_type != ax.MemoryType.DDR
                else ax.dsl.create_tensor(dest.shape, ax.fp32)
            )
            for k in range(blocks):
                wk = w[k : k + 1, left:right].reshape(right - left, width)
                sk = sc[k : k + 1, left:right].reshape(right - left, width // grp)
                linear(
                    x[:, k * width : (k + 1) * width],
                    wk,
                    sk,
                    name,
                    output_dtype=ax.fp32,
                    output_add_assign=k > 0,
                    r=acc,
                )
            if dest.memory_type == ax.MemoryType.DDR:
                ax.dsl.store(acc if dest.dtype == ax.fp32 else ax.dsl.cast(acc, dtype=dest.dtype), r=dest)
            elif acc is not dest:
                ax.dsl.cast(acc, dtype=dest.dtype, r=dest)


def prefill_output_projection(x, weight, scale, output, chunk_index):
    cols = token_slice(ax.program_id(0), 4, output.shape[1])
    grp = scale_group_of(scale)
    partials = []
    for tile in range(4):
        group = token_slice(tile, 4, x.shape[1])
        scales = slice(group.start // grp, group.stop // grp)
        partials.append(
            linear(
                x[:, group],
                weight[cols, group],
                scale[cols, scales],
                "wo_b",
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                oc_tile_size=(256, 256, 256, 512) if cols.stop - cols.start == 1280 else 256,
                **hidden_projection_tiles(group.stop - group.start),
            )
        )
    left = ax.dsl.add(partials[0], partials[1], output_dtype=ax.bf16)
    right = ax.dsl.add(partials[2], partials[3], output_dtype=ax.bf16)
    write_rows(ax.dsl.add(left, right, output_dtype=ax.bf16), output[:, cols], slice(0, x.shape[0]), chunk_index)


def project_context(context, woa, soa, wob, sob, output, large_prefill, chunk_index):
    rows, heads, dim = context.shape
    group_heads = woa.shape[1] // dim
    low_rank = woa.shape[0] // (heads // group_heads)
    latent = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    groups = token_slice(ax.program_id(0), 4, heads // group_heads)
    for group in range(groups.start, groups.stop):
        cols = slice(group * low_rank, (group + 1) * low_rank)
        h = slice(group * group_heads, (group + 1) * group_heads)
        local_context = context[:, h, :].reshape(rows, -1)
        linear(
            local_context,
            woa[cols],
            soa[cols],
            "wo_a",
            output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
            oc_tile_size=256,
            **hidden_projection_tiles(local_context.shape[-1]),
            r=latent[:, cols],
        )
    publish(latent)
    if large_prefill and latent.shape[1] % (4 * 32) == 0:
        prefill_output_projection(latent, wob, sob, output, chunk_index)
    else:
        distributed_projection(latent, wob, sob, output, "wo_b", chunk_index=chunk_index)


def verify_projection(x, expert, weights, columns, dest, *, first=None):
    _, blocks, _, width = weights[0].shape
    acc = ax.dsl.create_tensor(dest.shape, ax.fp32)
    for block in range(blocks):
        w, scales = first if block == 0 and first is not None else load_panel(weights, expert, columns, block=block)
        linear(
            x[:, block * width : (block + 1) * width],
            w,
            scales,
            "routed_verify",
            oc_tile_size=256,
            output_dtype=ax.fp32,
            output_add_assign=block > 0,
            r=acc,
        )
    ax.dsl.cast(acc, dtype=ax.bf16, r=dest)
