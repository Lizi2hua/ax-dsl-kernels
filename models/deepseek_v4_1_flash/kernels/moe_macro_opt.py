"""Token-Compacted T=2048 Macro-Prefill MoE with configurable expert bucket width (lanes=32/64/128).

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 modifications to upstream ax-kernels).
Each active expert's tokens are first compacted via `expert_slot_map` + `nonzero`, then processed in
contiguous `lanes`-row tiles so each expert's weights are loaded at most `ceil(tok_per_expert / lanes)`
times instead of repeated per fixed-token slice.

For TP4-MoE-v2 (384 experts, inter=576, 2048 tokens * top_k=6 -> avg 32 tokens/expert):
  - Old upstream lanes=128 wastes ~75% compute on zero-padded lanes.
  - Token-Compacted lanes=32/64 eliminates most zero padding while preserving 1x weight reads for typical experts.
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import (
    activated,
    bucket_routes,
    expert_slot_map,
    load_panel,
    prefill_panel,
)
from models.deepseek_v4_1_flash.kernels import linear_opt


def routed_macro_prefill_compacted(
    x,
    ids,
    probs,
    gate_weights,
    down_weights,
    accumulator,
    rank,
    *,
    lanes: int = 32,
):
    """Token-Compacted T=2048 routed MoE with configurable `lanes` (32, 64, or 128)."""
    assert lanes in (32, 64, 128), f"Unsupported lanes={lanes}"
    rows, hidden = x.shape
    experts, _, gate_up_width, _ = gate_weights[0].shape
    intermediate = gate_up_width // 2
    core = ax.program_id(0)
    inner = token_slice(core, 4, intermediate)
    outputs = token_slice(core, 4, hidden)
    gate_columns = slice(2 * inner.start, 2 * inner.stop)

    one = scalar(1, ax.int32)
    lane_ids = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
    slot_map = expert_slot_map(ids, experts, first_expert=rank * experts)

    # Count live tokens per expert: U8[E, padded_rows] -> I32[E].
    active_tags = ax.dsl.minimum(slot_map, scalar(1, ax.uint8))
    activity = ax.dsl.sum(active_tags, dim=1, output_dtype=ax.int32)

    # Flatten nonempty (expert, bucket_offset) pairs in expert-major order (32B-aligned bucket count).
    buckets = ((rows + lanes - 1) // lanes + 7) // 8 * 8
    offsets = np.arange(buckets, dtype=np.int32) * lanes
    remaining = activity.reshape(experts, 1) - ax.dsl.from_numpy(offsets).reshape(1, buckets)
    jobs, active_count = ax.dsl.nonzero(ax.dsl.maximum(remaining, scalar(0, ax.int32)).reshape(-1))
    id_map = ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets))
    offset_map = ax.dsl.from_numpy(np.tile(offsets, experts))

    down_head = slice(outputs.start, min(outputs.start + 64, outputs.stop))

    def prepare_expert(index):
        code = ax.dsl.index_select(jobs, index, dim=0)
        expert = ax.dsl.index_select(id_map, code, dim=0)
        offset = ax.dsl.index_select(offset_map, code, dim=0)
        down = load_panel(down_weights, expert, down_head, block=0)
        return expert, offset, *down

    def compute_prefill(inputs, prob, expert, indices, out, head):
        width = inner.stop - inner.start
        mid = ax.dsl.create_tensor((lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)

        full_width = width // 256 * 256
        panels = [(start, min(128, width - start), "both") for start in range(full_width, width, 128)]
        panels.extend((start, 256, part) for start in range(0, full_width, 256) for part in ("gate", "up"))

        def gate_panel(index):
            start, size, part = panels[index]
            gate = gate_columns.start + start
            up = gate + width
            spans = (slice(gate, gate + size), slice(up, up + size))
            if part != "both":
                spans = (spans[1] if part == "up" else spans[0],)
            return prefill_panel(gate_weights, expert, spans, None, gate_columns.start, private=index % 2 == 1)

        weights = gate_panel(0)
        for index, (start, size, part) in enumerate(panels):
            weight, scale = weights
            if index + 1 < len(panels):
                weights = gate_panel(index + 1)
            if part == "gate":
                gate = linear_opt.linear(
                    inputs,
                    weight,
                    scale,
                    "routed_gate",
                    prezero_ic_accumulator=True,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
                continue
            row_step = min(64, lanes) if part == "up" else lanes
            for row in range(0, lanes, row_step):
                tile = slice(row, min(row + row_step, lanes))
                projection = linear_opt.linear(
                    inputs[tile],
                    weight,
                    scale,
                    "routed_up",
                    prezero_ic_accumulator=True,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
                gate_values, up_values = (
                    (gate[tile], projection) if part == "up" else (projection[:, :size], projection[:, size:])
                )
                for col in range(0, size, 64):
                    end = min(col + 64, size)
                    dest = mid[tile, inner.start + start + col : inner.start + start + end]
                    activated(gate_values[:, col:end], up_values[:, col:end], prob[tile], r=dest)

        publish(mid)

        columns = [slice(start, min(start + 256, outputs.stop)) for start in range(outputs.start, outputs.stop, 256)]
        columns = columns[-1:] + columns[:-1]
        current = prefill_panel(down_weights, expert, (columns[0],), head, outputs.start)
        for index, cols in enumerate(columns):
            start, stop = cols.start, cols.stop
            weight, scale = current
            if index + 1 < len(columns):
                current = prefill_panel(
                    down_weights, expert, (columns[index + 1],), head, outputs.start, private=index % 2 == 0
                )
            panel = ax.dsl.create_tensor((4, lanes, stop - start), ax.bf16, ax.MemoryType.SHARED_OCM)[
                core : core + 1
            ].reshape(lanes, stop - start)
            linear_opt.linear(
                mid,
                weight,
                scale,
                "routed_down",
                prezero_ic_accumulator=True,
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                r=panel,
            )
            for col in range(start, stop, 64):
                end = min(col + 64, stop)
                data = panel[:, col - start : end - start]
                ax.dsl.index_add(data, indices, dim=0, r=out[:, col - outputs.start : end - outputs.start])
            publish(panel)

    def expert_body(index, out, *current):
        next_index = index + one if index is not None else None
        expert, offset, *panel = current
        lookup = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
        token_ids, live = ax.dsl.nonzero(lookup)
        last = ax.dsl.sub(live, one, output_dtype=ax.int32)
        following = prepare_expert(next_index) if next_index is not None else ()
        places = offset + lane_ids
        ix, prob, out_indices = bucket_routes(lookup, token_ids, last, places, probs)
        input_rows = ax.dsl.create_tensor((lanes, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        owned = token_slice(core, 4, lanes)
        ax.dsl.index_select(x, ix[owned], dim=0, r=input_rows[owned])
        publish(input_rows)
        compute_prefill(input_rows, prob, expert, out_indices, out, panel)
        return out, *following

    def nonempty(n, out):
        zero_init = scalar(0, ax.int32)
        zero_start = scalar(0, ax.int32)
        last = ax.dsl.sub(n, one, output_dtype=ax.int32)
        first = prepare_expert(zero_start)
        out, *panel = ax.dsl.range(zero_init, zero_start, last, one, expert_body, out, *first)
        (out,) = expert_body(None, out, *panel)
        return n, out

    def empty(n, out):
        return n, out

    _, total = ax.dsl.if_op(active_count, None, nonempty, empty, active_count, accumulator)
    return total
