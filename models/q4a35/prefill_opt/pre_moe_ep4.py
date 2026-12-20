"""4-Way Expert-Parallel pre_moe_4096 kernel using existing moe_scratch[4, 4097, 2048] ABI!

Architectural breakthrough over TP-4 m_qwen3.py:
- Each core independently owns 64 strided experts (e = core, core+4, ..., core+252):
  * ZERO cross-core barriers inside the entire routed expert loop (1,200 barriers -> 1!).
  * 4x larger NVFP4 matmul OC (Gate/Up OC=1024, Down OC=2048 -> full CONV-EU utilization!).
  * 4x fewer nonzero(4096) route scans per core (64 experts vs 256).
  * Per-expert active token rows are strictly distinct -> safe DDR RMW into private
    moe_scratch[core] [4097, 2048] BF16 (already allocated in manifest.json!).
  * Final sharded 4-core reduce across moe_scratch[0..3] + shared expert + fused HC write
    directly to res_out[:, :, hs].
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np

NPU_DIR = Path("/data/qtang/qwen4-work/prefill_opt/npu_work")
TOOLS_DIR = Path("/data/qtang/qwen4-work/ax-dsl-kernels/models/q4a35/tools")
for p in (
    str(TOOLS_DIR),
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
    str(NPU_DIR / "sgl-kernel-axera/python"),
    str(NPU_DIR / "ax-kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.moe.m_qwen3 import (
    _load_expert_weight_tiles,
    _prefill_router_projection,
    _prefill_shared_gate_projection,
)
from ax_kernels.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from ax_kernels.utils.linear import linear
from sgl_kernel_axera.models.qwen38_fn.pre_moe_upwrap import (
    BRANCHES,
    HC_TILE,
    HIDDEN,
    MOE_TOP_K,
    NUM_EXPERTS,
    _hc_write,
    _stage_scalar,
    _view,
)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def build_pre_moe_ep4_kernel(run_mode: str = "CRUN"):
    row_tile_e = _env_int("OPT_EP_TILE", 64)
    hc_tile = _env_int("OPT_HC_TILE", 128)
    ep_unroll = _env_int("OPT_EP_UNROLL", 1)
    tile_unroll = _env_int("OPT_TILE_UNROLL", 1)
    gu_oc_step = _env_int("OPT_GU_OC_STEP", 1024)
    dn_oc_step = _env_int("OPT_DN_OC_STEP", 1024 if row_tile_e <= 64 else 512)
    prep_tile = _env_int("OPT_PREP_TILE", 256)
    fuse_shared_into_s0 = _env_int("OPT_FUSE_SHARED_S0", 1)
    snake_bal = _env_int("OPT_EP_SNAKE", 1)
    sw_prefetch = _env_int("OPT_EP_PREFETCH", 0)
    per_tile_chk = _env_int("OPT_EP_TILE_CHK", 0)

    @ax.builder(run_mode=ax.RunMode(run_mode), enable_cache=False)
    def pre_moe_ep4(
        res_mid,
        layer_index,
        valid_tokens,
        mixed_ffn,
        injection_ffn,
        moe_scratch,
        moe_out,
        res_out,
        *,
        hc_ffn_down=None,
        hc_ffn_inject=None,
        hc_ffn_norm=None,
        hc_ffn_up=None,
        moe_expert_down=None,
        moe_expert_down_scale=None,
        moe_expert_down_scale2=None,
        moe_expert_gate_up=None,
        moe_expert_gate_up_scale=None,
        moe_expert_gate_up_scale2=None,
        moe_route=None,
        moe_route_scale=None,
        moe_route_scale2=None,
        moe_shared_down_proj=None,
        moe_shared_down_proj_scale=None,
        moe_shared_gate=None,
        moe_shared_gate_proj=None,
        moe_shared_gate_proj_scale=None,
        moe_shared_up_proj=None,
        moe_shared_up_proj_scale=None,
    ):
        tokens = int(res_mid.shape[0])
        core, cores = ax.program_id(0), ax.num_programs(0)
        assert cores == 4 and tokens > 0 and tokens % 256 == 0
        assert res_mid.shape[1:] == (BRANCHES, HIDDEN)
        assert mixed_ffn.shape == (tokens, HIDDEN)
        assert injection_ffn.shape == (tokens, BRANCHES)
        assert moe_scratch.shape == (4, tokens + 1, HIDDEN)
        assert moe_out.shape == (tokens, HIDDEN)
        assert res_out is not res_mid

        layer_idx = _stage_scalar(layer_index)
        banks = {}
        _ = (
            _view(banks, hc_ffn_norm, layer_idx),
            _view(banks, hc_ffn_down, layer_idx),
            _view(banks, hc_ffn_up, layer_idx),
            _view(banks, hc_ffn_inject, layer_idx),
        )
        v_route = _view(banks, moe_route, layer_idx)
        v_route_scale = _view(banks, moe_route_scale, layer_idx)
        v_route_scale2 = _view(banks, moe_route_scale2, layer_idx)
        v_shared_gate = _view(banks, moe_shared_gate, layer_idx)
        v_shared_gate_proj = _view(banks, moe_shared_gate_proj, layer_idx)
        v_shared_gate_proj_scale = _view(banks, moe_shared_gate_proj_scale, layer_idx)
        v_shared_up_proj = _view(banks, moe_shared_up_proj, layer_idx)
        v_shared_up_proj_scale = _view(banks, moe_shared_up_proj_scale, layer_idx)
        v_shared_down_proj = _view(banks, moe_shared_down_proj, layer_idx)
        v_shared_down_proj_scale = _view(banks, moe_shared_down_proj_scale, layer_idx)
        v_gate_up = _view(banks, moe_expert_gate_up, layer_idx)
        v_gate_up_scale = _view(banks, moe_expert_gate_up_scale, layer_idx)
        v_gate_up_scale2 = _view(banks, moe_expert_gate_up_scale2, layer_idx)
        v_down = _view(banks, moe_expert_down, layer_idx)
        v_down_scale = _view(banks, moe_expert_down_scale, layer_idx)
        v_down_scale2 = _view(banks, moe_expert_down_scale2, layer_idx)
        unit_scale2 = ax.dsl.full((1,), ax.fp32, fill_value=1)

        intermediate = int(v_down.shape[-1])  # 512
        hs = slice(core * (HIDDEN // cores), (core + 1) * (HIDDEN // cores))
        cs = slice(core * (intermediate // cores), (core + 1) * (intermediate // cores))
        es = slice(core * (NUM_EXPERTS // cores), (core + 1) * (NUM_EXPERTS // cores))
        row_tile = prep_tile
        ts = slice(core * (row_tile // cores), (core + 1) * (row_tile // cores))

        # 1) Zero token_map, weight_map, and my private moe_scratch[core] [tokens+1, HIDDEN]
        token_map = ax.dsl.create_tensor((NUM_EXPERTS, tokens), ax.uint8, ax.MemoryType.SHARED_OCM)
        weight_map = ax.dsl.create_tensor((NUM_EXPERTS, tokens), ax.bf16, ax.MemoryType.SHARED_OCM)
        zero_u8 = ax.dsl.zeros((1,), ax.uint8)
        zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
        ax.dsl.expand(zero_u8, shape=(NUM_EXPERTS // cores, tokens), r=token_map[es])
        ax.dsl.expand(zero_bf16, shape=(NUM_EXPERTS // cores, tokens), r=weight_map[es])
        axd.pub(token_map)
        axd.pub(weight_map)
        token_map = axd.sub(token_map)
        weight_map = axd.sub(weight_map)

        my_scratch_init = moe_scratch[core : core + 1].reshape(tokens + 1, HIDDEN)
        if not (fuse_shared_into_s0 and core == 0):
            # When fuse_shared_into_s0=1, prepare_tile overwrites ALL of moe_scratch[0, :tokens, :] directly!
            z_tile = ax.dsl.expand(zero_bf16, shape=(256, HIDDEN))
            for r0 in range(0, tokens, 256):
                ax.dsl.store(z_tile, r=my_scratch_init[r0 : r0 + 256])
        ax.dsl.store(ax.dsl.expand(zero_bf16, shape=(1, HIDDEN)), r=my_scratch_init[tokens : tokens + 1])

        # 2) Preparation: Routing + Shared Expert -> store shared expert to moe_out[:, hs]
        normed = ax.dsl.create_tensor((row_tile, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM)
        router = ax.dsl.create_tensor((row_tile, NUM_EXPERTS), ax.bf16, ax.MemoryType.SHARED_OCM)
        activation = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        shared_gate = ax.dsl.create_tensor((row_tile, 1), ax.bf16, ax.MemoryType.SHARED_OCM)

        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, fill_value=1)
        stride = ax.dsl.full((1,), ax.int32, fill_value=row_tile)
        positions = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
        token_stride = ax.dsl.full((1,), ax.int32, fill_value=tokens)
        unit = ax.dsl.full((1,), ax.fp32, fill_value=1)
        preparation_index = ax.dsl.zeros((1,), ax.int32)
        preparation_tiles = ax.dsl.full((1,), ax.int32, fill_value=tokens // row_tile)
        route_membership = ax.dsl.full((row_tile // cores * MOE_TOP_K,), ax.uint8, fill_value=1)

        router_weight = load_tile(v_route[es], banks=banks)
        router_scale = ax.dsl.mul(
            load_tile(v_route_scale[es], banks=banks),
            load_tile(v_route_scale2, banks=banks),
        )
        channels = intermediate // cores
        shared_gate_up = ax.dsl.create_tensor((2 * channels, HIDDEN), v_shared_gate_proj.dtype)
        shared_gate_up_scale = ax.dsl.create_tensor(
            (2 * channels, v_shared_gate_proj_scale.shape[-1]), v_shared_gate_proj_scale.dtype
        )
        shared_gate_up_scale2 = ax.dsl.create_tensor((1, 2, 1), unit_scale2.dtype)
        load_tile(v_shared_gate_proj[cs], r=shared_gate_up[:channels], banks=banks)
        load_tile(v_shared_up_proj[cs], r=shared_gate_up[channels:], banks=banks)
        load_tile(v_shared_gate_proj_scale[cs], r=shared_gate_up_scale[:channels], banks=banks)
        load_tile(v_shared_up_proj_scale[cs], r=shared_gate_up_scale[channels:], banks=banks)
        load_tile(unit_scale2, r=shared_gate_up_scale2[:, :1].reshape(1), banks=banks)
        load_tile(unit_scale2, r=shared_gate_up_scale2[:, 1:].reshape(1), banks=banks)
        shared_ops = (
            shared_gate_up,
            shared_gate_up_scale,
            shared_gate_up_scale2,
            load_tile(v_shared_down_proj[hs], banks=banks),
            load_tile(v_shared_down_proj_scale[hs], banks=banks),
            load_tile(unit_scale2, banks=banks),
            load_tile(v_shared_gate, banks=banks),
        )

        def prepare_tile(tile, loop_map, loop_weights, router_w, router_s, *s_ops):
            rows = tile * stride + positions
            gather_rows(mixed_ffn, rows[ts], dim=0, banks=banks, r=normed[ts])
            s_gu, s_gu_sc, s_gu_sc2, s_dn, s_dn_sc, s_dn_sc2, s_gw = s_ops
            ax.dsl.sigmoid(
                _prefill_shared_gate_projection(normed[ts], s_gw, output_dtype=ax.bf16),
                r=shared_gate[ts],
            )
            axd.pub(normed)
            axd.sub(normed)
            logits = _prefill_router_projection(normed, router_w)
            ax.dsl.mul(logits, router_s.reshape(1, -1), output_dtype=ax.bf16, r=router[:, es])
            axd.pub(router)
            axd.sub(router)
            top_logits, ids = ax.dsl.topk(router[ts], k=MOE_TOP_K, dim=-1)
            values = ax.dsl.softmax(top_logits, dim=-1, output_dtype=ax.bf16)
            locations = ids * token_stride + rows[ts].reshape(-1, 1)
            if not (locations.is_contiguous() and values.is_contiguous()):
                locations = ax.dsl.transpose(locations, perm=(1, 0))
                values = ax.dsl.transpose(values, perm=(1, 0))
            locations = locations.reshape(-1)
            ax.dsl.scatter(values.reshape(-1), locations, dim=0, r=loop_weights.reshape(-1))
            ax.dsl.scatter(route_membership, locations, dim=0, r=loop_map.reshape(-1))

            projected = linear(
                normed, s_gu, s_gu_sc, "ep4_shared_gu",
                weight_scale2=None if s_gu_sc.dtype == ax.mxe8m0 else unit,
                ic_tile_size=512, m_tile_size=64, output_dtype=ax.bf16, accumulation_dtype=ax.fp32,
            )
            projected = ax.dsl.mul(projected.reshape(row_tile, 2, channels), s_gu_sc2, output_dtype=ax.bf16)
            gate = projected[:, :1].reshape(row_tile, -1)
            up = projected[:, 1:].reshape(row_tile, -1)
            ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
            axd.pub(activation)
            axd.pub(shared_gate)
            axd.sub(activation)
            axd.sub(shared_gate)
            result = linear(
                activation, s_dn, s_dn_sc, "ep4_shared_dn",
                weight_scale2=None if s_dn_sc.dtype == ax.mxe8m0 else s_dn_sc2,
                oc_tile_size=256, m_tile_size=64, output_dtype=ax.bf16, accumulation_dtype=ax.fp32,
            )
            result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
            if fuse_shared_into_s0:
                scatter_rows(result, rows, dim=0, r=moe_scratch[0:1, :tokens, hs].reshape(tokens, HIDDEN // cores), banks=banks)
            else:
                scatter_rows(result, rows, dim=0, r=moe_out[:, hs], banks=banks)
            axd.pub(normed)
            axd.sub(normed)
            return loop_map, loop_weights, router_w, router_s, *s_ops

        prepared = prepare_tile(
            zero, token_map, weight_map, router_weight, router_scale, *shared_ops,
        )
        prepared = ax.dsl.range(
            preparation_index, one, preparation_tiles, one, prepare_tile,
            *prepared,
            unroll_factor=1,
        )
        token_map, weight_map = prepared[:2]
        axd.pub(token_map)
        axd.pub(weight_map)
        if fuse_shared_into_s0:
            axd.pub(moe_scratch)
        token_map = axd.sub(token_map)
        weight_map = axd.sub(weight_map)
        if fuse_shared_into_s0:
            moe_scratch = axd.sub(moe_scratch)
        my_scratch = moe_scratch[core : core + 1].reshape(tokens + 1, HIDDEN)

        # 3) 4-Way Expert-Parallel Routed Experts (ZERO cross-core barriers & ZERO SHARED_OCM inside!)
        # Snake-draft load balancing: sort all 256 experts by descending token count (15 us),
        # then deal ranks 0,1,2,3, 3,2,1,0, ... across cores so EVERY core gets balanced work
        # even under extreme Zipf routing skew!
        if snake_bal:
            # Compute all_counts [256] per core using only 64-row local sum -> 1 tiny 1 KB SHARED_OCM exchange!
            e_counts_loc = ax.dsl.sum(token_map[es], dim=1, output_dtype=ax.int32)  # [64]
            e_counts_sh = ax.dsl.create_tensor((NUM_EXPERTS,), ax.int32, ax.MemoryType.SHARED_OCM, name="ep4_ecounts")
            ax.dsl.move(e_counts_loc, r=e_counts_sh[es])
            axd.pub(e_counts_sh)
            e_counts_sh = axd.sub(e_counts_sh)
            e_counts_f = ax.dsl.cast(e_counts_sh, dtype=ax.fp32)
            # Break ties deterministically with 1e-3 expert-id bias (>2 ULP of FP32 even at count=4096, max 0.255 < 1.0)!
            tie_bias = ax.dsl.from_numpy(np.arange(NUM_EXPERTS, dtype=np.float32) * np.float32(1e-3))
            _, sorted_ids = ax.dsl.topk(ax.dsl.add(e_counts_f, tie_bias, output_dtype=ax.fp32), k=NUM_EXPERTS, dim=0)
            snake_ranks = np.array(
                [g * cores + (core if (g % 2 == 0) else (cores - 1 - core)) for g in range(NUM_EXPERTS // cores)],
                dtype=np.int32,
            )
            my_expert_ids = ax.dsl.index_select(sorted_ids, ax.dsl.from_numpy(snake_ranks), dim=0)
        else:
            my_expert_ids = ax.dsl.from_numpy(np.arange(core, NUM_EXPERTS, cores, dtype=np.int32))
        my_token_map = ax.dsl.index_select(token_map, my_expert_ids, dim=0)     # [64, tokens] uint8 (LOCAL OCM)
        my_weight_map = ax.dsl.index_select(weight_map, my_expert_ids, dim=0)   # [64, tokens] bf16 (LOCAL OCM)
        my_counts = ax.dsl.sum(my_token_map, dim=1, output_dtype=ax.int32)      # [64]
        nz_pad = ax.dsl.zeros((32,), ax.int32)
        active_local, active_count_u = ax.dsl.nonzero(ax.dsl.concat(my_counts, nz_pad, dim=0))
        active_count = ax.dsl.cast(active_count_u.reshape(1), dtype=ax.int32)

        tile_s = ax.dsl.full((1,), ax.int32, fill_value=row_tile_e)
        sentinel = ax.dsl.full((1,), ax.int32, fill_value=tokens)
        e_pos = ax.dsl.from_numpy(np.arange(row_tile_e, dtype=np.int32))
        gu_rows = 2 * intermediate  # 1024
        full_cs = slice(0, intermediate)
        full_hs = slice(0, HIDDEN)

        def _load_ep_expert(ei_idx):
            loc_i = ax.dsl.index_select(active_local, ei_idx, dim=0).reshape(1)
            expert = ax.dsl.index_select(my_expert_ids, loc_i, dim=0).reshape(1)
            indices, count_u = ax.dsl.nonzero(ax.dsl.index_select(my_token_map, loc_i, dim=0))
            count = ax.dsl.cast(count_u.reshape(1), dtype=ax.int32)
            weight_row = ax.dsl.index_select(my_weight_map, loc_i, dim=0)
            gu_w, gu_sc, dn_w, dn_sc = _load_expert_weight_tiles(
                expert, v_gate_up, v_gate_up_scale, v_down, v_down_scale,
                full_cs, full_hs, banks=banks,
            )
            gu_sc2 = gather_rows(v_gate_up_scale2, expert, dim=0, banks=banks).reshape(1, 2, 1)
            dn_sc2 = gather_rows(v_down_scale2, expert, dim=0, banks=banks).reshape(1)
            return indices, count, weight_row, gu_w, gu_sc, gu_sc2, dn_w, dn_sc, dn_sc2

        def _run_ep_tiles(cur_scratch, _dummy, indices, count, weight_row, gu_w, gu_sc, gu_sc2, dn_w, dn_sc, dn_sc2):
            stop = ax.dsl.ceil(ax.dsl.div(count, tile_s, output_dtype=ax.fp32))

            def ep_tile_body(chunk, sc_buf, _d):
                slots = chunk * tile_s + e_pos
                raw = gather_rows(indices.reshape(tokens), slots, dim=0, banks=banks)
                active = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(count, slots, output_dtype=ax.int32), zero), one)
                selected = raw * active
                rows = selected + sentinel * (one - active)
                w_tok = gather_rows(weight_row.reshape(tokens), selected, dim=0, banks=banks)
                w_tok = ax.dsl.mul(w_tok, active, output_dtype=ax.bf16).reshape(-1, 1)

                x_in = gather_rows(mixed_ffn, selected, dim=0, banks=banks)  # [R, 2048] BF16

                # Gate/Up: [R, 2048] x [1024, 2048]^T NVFP4 directly into proj (ZERO expand/move!)
                proj = ax.dsl.create_tensor((row_tile_e, gu_rows), ax.bf16)
                for oc0 in range(0, gu_rows, gu_oc_step):
                    oc1 = oc0 + gu_oc_step
                    ax.dsl.matmul(
                        x_in, gu_w[oc0:oc1],
                        w_scale=gu_sc[oc0:oc1], w_scale2=unit,
                        transposed=True, output_dtype=ax.bf16, r=proj[:, oc0:oc1],
                    )
                proj = ax.dsl.mul(proj.reshape(row_tile_e, 2, intermediate), gu_sc2, output_dtype=ax.bf16)
                gate = proj[:, 0:1, :].reshape(row_tile_e, intermediate)
                up = proj[:, 1:2, :].reshape(row_tile_e, intermediate)
                act = ax.dsl.mul(
                    ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16),
                    w_tok, output_dtype=ax.bf16,
                )  # [R, 512] BF16

                # Down: [R, 512] x [2048, 512]^T NVFP4 -> [R, 2048] BF16 (wide OC tiles!)
                out_e = ax.dsl.create_tensor((row_tile_e, HIDDEN), ax.bf16)
                if row_tile_e <= 64:
                    for oc0 in range(0, HIDDEN, dn_oc_step):
                        oc1 = oc0 + dn_oc_step
                        ax.dsl.matmul(
                            act, dn_w[oc0:oc1],
                            w_scale=dn_sc[oc0:oc1], w_scale2=dn_sc2,
                            transposed=True, output_dtype=ax.bf16, r=out_e[:, oc0:oc1],
                        )
                else:
                    for m0 in range(0, row_tile_e, 64):
                        m1 = min(m0 + 64, row_tile_e)
                        for oc0 in range(0, HIDDEN, dn_oc_step):
                            oc1 = oc0 + dn_oc_step
                            ax.dsl.matmul(
                                act[m0:m1], dn_w[oc0:oc1],
                                w_scale=dn_sc[oc0:oc1], w_scale2=dn_sc2,
                                transposed=True, output_dtype=ax.bf16, r=out_e[m0:m1, oc0:oc1],
                            )

                # Safe per-core DDR RMW into loop-carried sc_buf (rows are strictly unique per expert!)
                prev = ax.dsl.index_select(sc_buf, rows, dim=0)
                upd = ax.dsl.add(prev, out_e, output_dtype=ax.bf16)
                ax.dsl.select_scatter(upd, rows, dim=0, r=sc_buf)
                if per_tile_chk:
                    chk = ax.dsl.load(sc_buf[tokens : tokens + 1, :16]).reshape(16)
                    probe = ax.dsl.cast(ax.dsl.sum(chk, dim=0, output_dtype=ax.fp32).reshape(1), dtype=ax.int32)
                else:
                    probe = ax.dsl.cast(ax.dsl.sum(upd[:1, :16].reshape(16), dim=0, output_dtype=ax.fp32).reshape(1), dtype=ax.int32)
                return (sc_buf, _d + ax.dsl.mul(probe, zero))

            t_idx = ax.dsl.zeros((1,), ax.int32)
            return ax.dsl.range(
                t_idx, zero, stop, one, ep_tile_body, cur_scratch, _dummy, unroll_factor=tile_unroll
            )

        if sw_prefetch:
            has_work = ax.dsl.minimum(ax.dsl.maximum(active_count, zero), one)
            done_slot = ax.dsl.zeros((1,), ax.int32)

            def _ep_noop(sc_in, d_in):
                ax.dsl.move(ax.dsl.add(d_in, zero, output_dtype=ax.int32), r=d_in)
                return (d_in,)

            def _ep_pipelined(sc_in, d_in):
                ep0 = _load_ep_expert(zero)
                active_stop = ax.dsl.maximum(ax.dsl.sub(active_count, one, output_dtype=ax.int32), zero)

                def _ep_pipe_body(ei, sc_cur, d_cur, *ep_cur):
                    # Overlap next expert's 1.7 MB DDR weight fetch with current expert's tiles!
                    ep_next = _load_ep_expert(ei + one)
                    sc_cur, d_cur = _run_ep_tiles(sc_cur, d_cur, *ep_cur)
                    return (sc_cur, d_cur, *ep_next)

                e_idx = ax.dsl.zeros((1,), ax.int32)
                state = ax.dsl.range(
                    e_idx, zero, active_stop, one, _ep_pipe_body, sc_in, zero, *ep0, unroll_factor=1
                )
                _, d_fin = _run_ep_tiles(state[0], state[1], *state[2:])
                ax.dsl.move(d_fin, r=d_in)
                return (d_in,)

            (loop_done,) = ax.dsl.switch(
                has_work, {0: _ep_noop, 1: _ep_pipelined}, my_scratch, done_slot
            )
            my_scratch_done = my_scratch
        else:
            def ep_expert_body(ei, cur_scratch, _dummy):
                ep_cur = _load_ep_expert(ei)
                return _run_ep_tiles(cur_scratch, _dummy, *ep_cur)

            e_idx = ax.dsl.zeros((1,), ax.int32)
            my_scratch_done, loop_done = ax.dsl.range(
                e_idx, zero, active_count, one, ep_expert_body, my_scratch, zero, unroll_factor=ep_unroll
            )

        # 4) Single cross-core barrier anchored in outer body_0 AFTER the asymmetric expert loop:
        #    Force DDR RAW fence on my_scratch_done before publishing ep_done + moe_scratch!
        post_chk = ax.dsl.sum(
            ax.dsl.load(my_scratch_done[tokens : tokens + 1, :16]).reshape(16),
            dim=0, output_dtype=ax.fp32,
        )
        done_val = ax.dsl.cast(
            ax.dsl.mul(ax.dsl.add(ax.dsl.cast(loop_done, dtype=ax.fp32), post_chk, output_dtype=ax.fp32), ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32),
            dtype=ax.bf16,
        )
        ep_done = ax.dsl.create_tensor((cores, 16), ax.bf16, ax.MemoryType.SHARED_OCM, name="ep4_done_barrier")
        ax.dsl.expand(done_val, shape=(1, 16), r=ep_done[core : core + 1])
        ax.dsl.store(ax.dsl.expand(done_val, shape=(1, 1, 16)), r=moe_scratch[core : core + 1, tokens : tokens + 1, :16])
        axd.pub(ep_done)
        axd.pub(moe_scratch)
        ep_done = axd.sub(ep_done)
        moe_scratch = axd.sub(moe_scratch)
        barrier_zero = ax.dsl.mul(
            ax.dsl.sum(ep_done.reshape(cores * 16), dim=0, output_dtype=ax.fp32),
            ax.dsl.zeros((1,), ax.fp32),
            output_dtype=ax.fp32,
        )
        for start in range(0, tokens, hc_tile):
            stop_r = min(start + hc_tile, tokens)
            s0 = ax.dsl.load(moe_scratch[0:1, start:stop_r, hs]).reshape(stop_r - start, HIDDEN // cores)
            s1 = ax.dsl.load(moe_scratch[1:2, start:stop_r, hs]).reshape(stop_r - start, HIDDEN // cores)
            s2 = ax.dsl.load(moe_scratch[2:3, start:stop_r, hs]).reshape(stop_r - start, HIDDEN // cores)
            s3 = ax.dsl.load(moe_scratch[3:4, start:stop_r, hs]).reshape(stop_r - start, HIDDEN // cores)
            acc_fp32 = ax.dsl.add(
                ax.dsl.add(s0, s1, output_dtype=ax.fp32),
                ax.dsl.add(s2, s3, output_dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
            if not fuse_shared_into_s0:
                sh = ax.dsl.load(moe_out[start:stop_r, hs])
                acc_fp32 = ax.dsl.add(acc_fp32, sh, output_dtype=ax.fp32)
            # Attach barrier_zero to EVERY tile so no start > 0 tile can hoist ahead of ep_done!
            acc_fp32 = ax.dsl.add(acc_fp32, barrier_zero, output_dtype=ax.fp32)
            acc = ax.dsl.cast(acc_fp32, dtype=ax.bf16)
            _hc_write(
                res_mid[start:stop_r, :, hs],
                acc,
                injection_ffn[start:stop_r],
                res_out[start:stop_r, :, hs],
            )
        return res_out

    return pre_moe_ep4


if __name__ == "__main__":
    import argparse, inspect, json, time, torch
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--role", default="pre_moe_4096")
    ap.add_argument("--manifest", type=Path, default=Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/manifest.json"))
    args = ap.parse_args()

    from build_q4a35 import make_tensor  # noqa
    ax.init(chip_num=1)
    manifest = json.loads(args.manifest.read_text())["kernels"][args.role]
    kernel = build_pre_moe_ep4_kernel(run_mode="CRUN")[4, 4]
    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and param.default is inspect.Parameter.empty:
            pos_args.append(t)
        else:
            kw_args[pname] = t
    t0 = time.monotonic()
    kernel._prepare_context(pos_args, kw_args)
    kernel._compile_graph()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kernel.dump_compiled_axmodel(args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size} B) in {time.monotonic()-t0:.1f}s", flush=True)
