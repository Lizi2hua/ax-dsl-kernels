"""P1 Wave-8: Lockstep 4-Core Cross-Expert T=2048 Macro-Prefill MoE (TP4-MoE-v2).

Two-phase lockstep cross-expert design fitting 100% in AX8860 OCM (0 B extra weight/DDR CMM):
  Phase 1 (Cross-Expert Gate+Up): each core c processes its own job (4*r + c) with FULL inter=576
    into SHARED_OCM mid_all[c, lanes, 576] (NO publish(input_rows)!).
  Sync: 1 publish per 4 jobs (8x fewer barriers than single-expert 4-core slicing!).
  Phase 2 (Column-Parallel Down): each core c owns outputs=token_slice(c, 4, 5120) (1280 cols)
    and multiplies mid_all[0..3] against down_weights[e_k, outputs] directly into private OCM
    accumulator[rows+1, 1280] via OCM-resident index_add (0 DDR scatter, 0 final reduction!).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar, value
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import (
    activated,
    bucket_routes,
    expert_slot_map,
    load_panel,
    prefill_panel,
    select_experts,
)
from models.deepseek_v4_1_flash.kernels import linear_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import SHARED_EXPERT_CHUNK, scale_group_of, verify_projection_pipelined


def route_and_init_accumulator_no_mhc(
    x,
    valid,
    router,
    router_scale,
    bias,
    shared_down_weights,
    columns,
    *,
    router_bf16,
):
    """P0 SP4: Router + Shared Expert on pre-normed mid_x [rows, 5120] (ZERO mHC compute!)."""
    rows = x.shape[0]
    width = columns.stop - columns.start
    ids = ax.dsl.create_tensor((rows, 6), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor((rows * 6,), ax.fp32, ax.MemoryType.SHARED_OCM).reshape(rows, 6)
    accumulator = ax.dsl.create_tensor((rows + 1, width), ax.bf16, name="token_acc")
    core = ax.program_id(0)
    chunk = min(rows, SHARED_EXPERT_CHUNK)
    owned = token_slice(core, 4, chunk)

    bias_v = value(bias)
    shared_width = shared_down_weights[0].shape[1]
    router_cols = token_slice(core, 4, bias_v.shape[0])
    router_channels = router_cols.stop - router_cols.start
    shared_cols = token_slice(core, 4, shared_width)
    ns = shared_cols.stop - shared_cols.start
    middle = ax.dsl.create_tensor((rows, shared_width), ax.bf16, ax.MemoryType.SHARED_OCM)

    pending_routes = []
    for start in range(0, rows, chunk):
        sl = slice(start, start + chunk)
        token_rows = slice(start + owned.start, start + owned.stop)
        chunk_input = ax.dsl.load(x[sl])
        if start == 0:
            w_full, sc_full = (value(bank[core : core + 1]).reshape(*bank.shape[1:]) for bank in (router, router_scale))
        blocks, channels, step = w_full.shape
        logits = linear_opt.linear(
            chunk_input,
            router_bf16[router_cols, :],
            None,
            "router_bf16_sp4",
            output_dtype=ax.fp32,
            ic_tile_size=1024,
            prefetch_weights=True,
        )
        sh_offset = 0 if channels == 2 * ns else router_channels
        sh_ch = channels - sh_offset
        sh_fused = ax.dsl.create_tensor((chunk, sh_ch), ax.fp32)
        for k in range(blocks):
            linear_opt.linear(
                chunk_input[:, k * step : (k + 1) * step],
                w_full[k : k + 1, sh_offset:].reshape(sh_ch, step),
                sc_full[k : k + 1, sh_offset:].reshape(sh_ch, step // scale_group_of(sc_full)),
                "shared_gate_up_sp4",
                output_dtype=ax.fp32,
                r=sh_fused,
                output_add_assign=k > 0,
            )
        gate_up = ax.dsl.cast(sh_fused, dtype=ax.bf16)
        if len(pending_routes) == 2:
            select_experts(*pending_routes.pop(0))
        scores = ax.dsl.create_tensor((chunk, bias_v.shape[0]), ax.fp32, ax.MemoryType.SHARED_OCM)
        ax.dsl.softplus(logits, r=scores[:, router_cols])
        activated(gate_up[:, :ns], gate_up[:, ns:], r=middle[sl, shared_cols])
        if start + chunk >= rows:
            shared_down_weights = tuple(value(t) for t in shared_down_weights)
        publish(scores)
        pending_routes.append((scores[owned], bias_v, valid[token_rows], ids[token_rows], probs[token_rows]))

    for route in pending_routes:
        select_experts(*route)
    publish(middle)
    ax.dsl.expand(scalar(0, ax.bf16), shape=accumulator[rows:].shape, r=accumulator[rows:])
    for start in range(0, rows, chunk):
        sl = slice(start, start + chunk)
        linear_opt.linear(
            middle[sl],
            *shared_down_weights,
            "shared_down_sp4",
            oc_tile_size=256,
            output_dtype=ax.bf16,
            r=accumulator[sl],
        )
    publish(ids, probs)
    return ids, probs, accumulator


def routed_macro_prefill_cross_expert_tp4(
    x,
    ids,
    probs,
    gate_weights,
    down_weights,
    accumulator,
    *,
    lanes: int = 64,
):
    """Lockstep 4-core cross-expert T=2048 TP4-MoE (experts=384, inter=576, 100% OCM-resident)."""
    assert lanes in (32, 64), f"Unsupported lanes={lanes}"
    rows, hidden = x.shape
    experts, _, gate_up_width, _ = gate_weights[0].shape
    intermediate = gate_up_width // 2  # 576
    assert experts == 384 and intermediate == 576 and hidden == 5120

    core = ax.program_id(0)
    outputs = token_slice(core, 4, hidden)  # 1280 cols owned by this core
    one = scalar(1, ax.int32)
    zero_i = scalar(0, ax.int32)
    four = scalar(4, ax.int32)
    core_i = scalar(core, ax.int32)
    lane_ids = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
    guard_vec = ax.dsl.from_numpy(np.full((lanes,), rows, dtype=np.int32))

    # 1. Identical compacted (expert, offset) job queue across all 4 cores
    slot_map = expert_slot_map(ids, experts, first_expert=0)
    active_tags = ax.dsl.minimum(slot_map, scalar(1, ax.uint8))
    activity = ax.dsl.sum(active_tags, dim=1, output_dtype=ax.int32)

    buckets = ((rows + lanes - 1) // lanes + 7) // 8 * 8
    offsets = np.arange(buckets, dtype=np.int32) * lanes
    remaining = activity.reshape(experts, 1) - ax.dsl.from_numpy(offsets).reshape(1, buckets)
    jobs, active_count = ax.dsl.nonzero(ax.dsl.maximum(remaining, zero_i).reshape(-1))
    id_map = ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets))
    offset_map = ax.dsl.from_numpy(np.tile(offsets, experts))

    # Lockstep round count across all 4 cores: n_rounds = ceil(active_count / 4)
    three = scalar(3, ax.int32)
    n_rounds = ax.dsl.div(ax.dsl.add(active_count, three, output_dtype=ax.int32), four, output_dtype=ax.int32)
    max_idx = ax.dsl.sub(active_count, one, output_dtype=ax.int32)
    down_cols = [slice(c0, min(c0 + 256, outputs.stop)) for c0 in range(outputs.start, outputs.stop, 256)]

    # Cross-expert SHARED_OCM handoff buffers: mid_all [4, lanes, 576] (144-288 KB) + out_idx_all [4, lanes]
    mid_all = ax.dsl.create_tensor((4, lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
    out_idx_all = ax.dsl.create_tensor((4, lanes), ax.int32, ax.MemoryType.SHARED_OCM)
    input_all = ax.dsl.create_tensor((4, lanes, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)

    def _job_expert_offset(job_pos):
        valid_i = ax.dsl.clip(ax.dsl.sub(active_count, job_pos, output_dtype=ax.int32), min=0, max=1)
        safe_pos = ax.dsl.minimum(job_pos, max_idx)
        code = ax.dsl.index_select(jobs, safe_pos, dim=0)
        expert = ax.dsl.index_select(id_map, code, dim=0)
        offset = ax.dsl.index_select(offset_map, code, dim=0)
        return expert, offset, valid_i

    def prepare_round(round_idx):
        base_pos = ax.dsl.mul(round_idx, four, output_dtype=ax.int32)
        my_pos = ax.dsl.add(base_pos, core_i, output_dtype=ax.int32)
        expert, offset, valid_i = _job_expert_offset(my_pos)
        gate0 = load_panel(gate_weights, expert, slice(0, 576), block=0)
        return base_pos, expert, offset, valid_i, *gate0

    def run_round(round_idx, acc, *cur):
        next_round = round_idx + one if round_idx is not None else None
        base_pos, expert, offset, valid_i, g0_w, g0_s = cur

        # Phase 1: Cross-Expert Gate+Up (each core owns 1 full expert, inter=576, 0 input publish!)
        lookup = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
        token_ids, live = ax.dsl.nonzero(lookup)
        last_tok = ax.dsl.sub(live, one, output_dtype=ax.int32)
        places = offset + lane_ids
        ix, prob, out_indices = bucket_routes(lookup, token_ids, last_tok, places, probs)

        valid_f32 = ax.dsl.cast(valid_i, dtype=ax.fp32).reshape(1, 1)
        prob = ax.dsl.mul(prob, valid_f32, output_dtype=ax.fp32)
        valid_b = ax.dsl.expand(valid_i, shape=(lanes,))
        masked_out = ax.dsl.add(
            ax.dsl.mul(out_indices, valid_b, output_dtype=ax.int32),
            ax.dsl.mul(guard_vec, ax.dsl.sub(one, valid_b, output_dtype=ax.int32), output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
        ax.dsl.add(masked_out, zero_i, output_dtype=ax.int32, r=out_idx_all[core : core + 1].reshape(lanes))

        input_rows = input_all[core : core + 1].reshape(lanes, hidden)
        ax.dsl.index_select(x, ix, dim=0, r=input_rows)

        my_mid = mid_all[core : core + 1].reshape(lanes, intermediate)
        gu0 = ax.dsl.create_tensor((lanes, 576), ax.bf16)
        g1_panel = verify_projection_pipelined(
            input_rows, expert, gate_weights, slice(0, 576), gu0,
            first=(g0_w, g0_s),
            prefetch_next=lambda: load_panel(gate_weights, expert, slice(576, 1152), block=0),
        )
        activated(gu0[:, 0:144], gu0[:, 144:288], prob, r=my_mid[:, 0:144])
        activated(gu0[:, 288:432], gu0[:, 432:576], prob, r=my_mid[:, 144:288])

        # Precompute expert IDs for all 4 slots in this round (identical queue on all 4 cores -> no SHARED_OCM needed!)
        e_list = [
            _job_expert_offset(ax.dsl.add(base_pos, scalar(k, ax.int32), output_dtype=ax.int32))[0]
            for k in range(4)
        ]

        gu1 = ax.dsl.create_tensor((lanes, 576), ax.bf16)
        down0 = verify_projection_pipelined(
            input_rows, expert, gate_weights, slice(576, 1152), gu1,
            first=g1_panel,
            prefetch_next=lambda: prefill_panel(down_weights, e_list[0], (down_cols[0],), None, 0, private=True),
        )
        activated(gu1[:, 0:144], gu1[:, 144:288], prob, r=my_mid[:, 288:432])
        activated(gu1[:, 288:432], gu1[:, 432:576], prob, r=my_mid[:, 432:576])

        # ONE single sync for all 4 experts' mid + out_idx!
        publish(mid_all)
        publish(out_idx_all)

        # Phase 2: Column-Parallel Down (1280 cols/core, K=576, OCM-resident index_add into acc!)
        cur_d = down0
        following = ()
        for k in range(4):
            mk = mid_all[k : k + 1].reshape(lanes, intermediate)
            ok = out_idx_all[k : k + 1].reshape(lanes)
            ek = e_list[k]
            for di, cols in enumerate(down_cols):
                dw, ds = cur_d
                is_last_col = (di + 1 == len(down_cols))
                is_last_k = (k == 3)
                if not is_last_col:
                    cur_d = prefill_panel(down_weights, ek, (down_cols[di + 1],), None, 0, private=((k * 5 + di) % 2 == 0))
                elif not is_last_k:
                    cur_d = prefill_panel(down_weights, e_list[k + 1], (down_cols[0],), None, 0, private=((k * 5 + di) % 2 == 0))
                elif next_round is not None:
                    following = prepare_round(next_round)

                panel = ax.dsl.create_tensor((lanes, cols.stop - cols.start), ax.bf16)
                linear_opt.linear(
                    mk, dw, ds, "routed_down_xexp",
                    prezero_ic_accumulator=True, output_dtype=ax.bf16, accumulation_dtype=ax.fp32, r=panel,
                )
                c_rel0 = cols.start - outputs.start
                for c_sub in range(0, cols.stop - cols.start, 64):
                    c_end = min(c_sub + 64, cols.stop - cols.start)
                    ax.dsl.index_add(
                        panel[:, c_sub:c_end], ok, dim=0, r=acc[:, c_rel0 + c_sub : c_rel0 + c_end],
                    )
        return acc, *following

    def nonempty(nr, acc):
        z_iter = scalar(0, ax.int32)
        z_start = scalar(0, ax.int32)
        last_r = ax.dsl.sub(nr, one, output_dtype=ax.int32)
        first = prepare_round(z_start)
        acc, *cur = ax.dsl.range(z_iter, z_start, last_r, one, run_round, acc, *first)
        (acc,) = run_round(None, acc, *cur)
        return nr, acc

    def empty(nr, acc):
        return nr, acc

    _, total = ax.dsl.if_op(n_rounds, None, nonempty, empty, n_rounds, accumulator)
    return total
