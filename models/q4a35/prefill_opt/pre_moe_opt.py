"""Optimized pre_moe_4096 (and 2048/1024) kernel with exact published manifest.json ABI.

Key optimizations over shipped pre_moe_upwrap.py + ax_kernels/moe/m_qwen3.py:
1. OPT_SKIP_NORM_COPY=1 (bit-exact): input_norm_w is None, so mixed_ffn is already normalized
   in DDR. Skip the redundant 16.8 MB DDR write of normed -> moe_out and read directly from mixed_ffn.
2. OPT_FUSE_HC_WRITE=1 (bit-exact): accumulated[:tokens] [T, 512] BF16 is already in private OCM
   on the exact hs = core*512..(core+1)*512 shard needed by _hc_write_tiled_sharded. Fuse HC write
   directly onto accumulated[:tokens] (eliminates 16.8 MB DDR write + pub/sub + 16.8 MB DDR read).
   Total DDR saved: 50.4 MB/layer = 2.01 GB per 4096-token prefill chunk!
3. OPT_CHUNK_SIZE (default 128, test 64): expert row_tile size.
4. OPT_NO_EPOCH (default 0, test 1): eliminate 3rd cross-core barrier per expert tile if board-safe.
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
    _hc_write_tiled_sharded,
    _stage_scalar,
    _view,
)


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def _prefill_routed_experts_opt(
    x,
    token_map,
    weight_map,
    accumulated,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    output,
    core,
    cores,
    row_tile,
    *,
    fuse_hc_write=True,
    no_epoch=False,
    res_mid=None,
    injection_ffn=None,
    res_out=None,
    hc_tile=HC_TILE,
    banks=None,
):
    tokens = token_map.shape[1]
    experts, hidden, intermediate = w_down.shape
    hidden_width = hidden // cores
    channels = intermediate // cores
    prefetch_input = tokens > 2048
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    cs = slice(core * channels, (core + 1) * channels)
    local_input = x[:, hs] if prefetch_input else load_tile(x[:, hs], banks=banks)
    shared_input = ax.dsl.create_tensor((row_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    activated = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
    epoch = None if no_epoch else ax.dsl.create_tensor(
        (cores, ((row_tile + 63) // 64) * ((hidden_width + 255) // 256)),
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
    )
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    tile = ax.dsl.full((1,), ax.int32, fill_value=row_tile)
    sentinel = ax.dsl.full((1,), ax.int32, fill_value=tokens)
    expert_loop_index = ax.dsl.zeros((1,), ax.int32)
    token_loop_index = ax.dsl.zeros((1,), ax.int32)
    final_token_loop_index = ax.dsl.zeros((1,), ax.int32)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    positions = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
    unit_scale = ax.dsl.full((1,), ax.fp32, fill_value=1)

    def prepare_tokens(indices, count, weight_row, slots, *, r=None):
        raw = gather_rows(indices.reshape(tokens), slots, dim=0, banks=banks)
        active = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(count, slots, output_dtype=ax.int32), zero), one)
        selected = raw * active
        rows = selected + sentinel * (one - active)
        weights = gather_rows(weight_row.reshape(tokens), selected, dim=0, banks=banks)
        weights = ax.dsl.mul(weights, active, output_dtype=ax.bf16).reshape(-1, 1)
        loaded = gather_rows(local_input, selected, dim=0, r=r, banks=banks)
        return rows, weights, loaded

    def chunk_body(
        chunk,
        indices,
        count,
        weight_row,
        total,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        prepared=None,
    ):
        if prepared is None:
            slots = chunk * tile + positions
            rows, weights, _ = prepare_tokens(indices, count, weight_row, slots, r=shared_input[:, hs])
        else:
            rows, weights, loaded_input = prepared
            ax.dsl.move(loaded_input, r=shared_input[:, hs])
        axd.pub(shared_input)
        axd.sub(shared_input)

        projected = ax.dsl.expand(zero_bf16, shape=(row_tile, 2 * channels))
        ax.dsl.matmul(
            shared_input,
            gate_weight,
            w_scale=gate_scale,
            w_scale2=unit_scale,
            transposed=True,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=projected,
        )
        projected = ax.dsl.mul(projected.reshape(row_tile, 2, channels), gate_scale2, output_dtype=ax.bf16)
        gate = projected[:, :1].reshape(row_tile, channels)
        up = projected[:, 1:].reshape(row_tile, channels)
        swiglu = ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16)
        ax.dsl.mul(swiglu, weights, output_dtype=ax.bf16, r=activated[:, cs])
        axd.pub(activated)
        axd.sub(activated)

        result = ax.dsl.create_tensor((row_tile, hidden_width), ax.bf16)
        for m in range(0, row_tile, 64):
            m_stop = min(m + 64, row_tile)
            ax.dsl.matmul(
                activated[m:m_stop],
                down_weight,
                w_scale=down_scale,
                w_scale2=down_scale2,
                transposed=True,
                output_dtype=ax.bf16,
                r=result[m:m_stop],
            )
        ax.dsl.index_add(result, rows, dim=0, r=total)
        if not no_epoch:
            completed = [result[m : m + 1, o : o + 1] for m in range(0, row_tile, 64) for o in range(0, hidden_width, 256)]
            ax.dsl.concat(*completed, dim=1, r=epoch[core : core + 1])
            axd.pub(epoch)
            axd.sub(epoch)
        return (
            indices,
            count,
            weight_row,
            total,
            gate_weight,
            gate_scale,
            gate_scale2,
            down_weight,
            down_scale,
            down_scale2,
        )

    def load_weights(expert):
        gate_weight, gate_scale, down_weight, down_scale = _load_expert_weight_tiles(
            expert, w_gate, w_scale_gate, w_down, w_scale_down, cs, hs, banks=banks
        )
        gate_scale2 = gather_rows(w_scale2_gate, expert, dim=0, banks=banks).reshape(1, 2, 1)
        down_scale2 = gather_rows(w_scale2_down, expert, dim=0, banks=banks).reshape(1)
        return gate_weight, gate_scale, gate_scale2, down_weight, down_scale, down_scale2

    def load_routes(expert):
        indices, count = ax.dsl.nonzero(gather_rows(token_map, expert, dim=0, banks=banks))
        weight_row = gather_rows(weight_map, expert, dim=0, banks=banks)
        return indices, count.reshape(1), weight_row

    def expert_body(
        expert_index,
        total,
        indices,
        count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        *prepared,
    ):
        first_tile = chunk_body(
            zero, indices, count, weight_row, total,
            gate_weight, gate_scale, gate_scale2, down_weight, down_scale, down_scale2,
            prepared=prepared if prefetch_input else None,
        )
        next_expert = gather_rows(active_ids, expert_index + one, dim=0, banks=banks).reshape(1)
        next_routes = load_routes(next_expert)
        next_weights = load_weights(next_expert)
        next_prepared = prepare_tokens(*next_routes, positions) if prefetch_input else ()
        stop = ax.dsl.ceil(ax.dsl.div(count, tile, output_dtype=ax.fp32))
        total = ax.dsl.range(token_loop_index, one, stop, one, chunk_body, *first_tile, unroll_factor=1)[3]
        return total, *next_routes, *next_weights, *next_prepared

    counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
    active_ids, active_count = ax.dsl.nonzero(counts)
    active_stop = ax.dsl.sub(active_count, one, output_dtype=ax.int32)
    expert = gather_rows(active_ids, zero, dim=0, banks=banks).reshape(1)
    routes = load_routes(expert)
    cached_weights = load_weights(expert)
    prepared = prepare_tokens(*routes, positions) if prefetch_input else ()
    state = ax.dsl.range(
        expert_loop_index, zero, active_stop, one, expert_body,
        accumulated, *routes, *cached_weights, *prepared, unroll_factor=1,
    )
    (
        total, indices, token_count, weight_row,
        gate_weight, gate_scale, gate_scale2,
        down_weight, down_scale, down_scale2, *prepared,
    ) = state
    first_tile = chunk_body(
        zero, indices, token_count, weight_row, total,
        gate_weight, gate_scale, gate_scale2, down_weight, down_scale, down_scale2,
        prepared=prepared if prefetch_input else None,
    )
    stop = ax.dsl.ceil(ax.dsl.div(token_count, tile, output_dtype=ax.fp32))
    accumulated = ax.dsl.range(
        final_token_loop_index, one, stop, one, chunk_body, *first_tile, unroll_factor=1,
    )[3]

    if fuse_hc_write:
        # Fused sharded HC write directly from private OCM accumulated[:tokens] (0 DDR round-trip!)
        for start in range(0, tokens, hc_tile):
            stop_r = min(start + hc_tile, tokens)
            _hc_write(
                res_mid[start:stop_r, :, hs],
                accumulated[start:stop_r],
                injection_ffn[start:stop_r],
                res_out[start:stop_r, :, hs],
            )
        return res_out
    else:
        store_tile(accumulated[:tokens], r=output[:, hs], banks=banks)
        return output


def build_pre_moe_opt_kernel(run_mode: str = "CRUN"):
    skip_norm_copy = bool(_env_int("OPT_SKIP_NORM_COPY", 1))
    fuse_hc_write = bool(_env_int("OPT_FUSE_HC_WRITE", 1))
    no_epoch = bool(_env_int("OPT_NO_EPOCH", 0))
    chunk_size = _env_int("OPT_CHUNK_SIZE", 128)
    hc_tile = _env_int("OPT_HC_TILE", HC_TILE)

    @ax.builder(run_mode=ax.RunMode(run_mode), enable_cache=False)
    def pre_moe_opt(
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

        intermediate = v_down.shape[-1]
        hs = slice(core * (HIDDEN // cores), (core + 1) * (HIDDEN // cores))
        cs = slice(core * (intermediate // cores), (core + 1) * (intermediate // cores))
        es = slice(core * (NUM_EXPERTS // cores), (core + 1) * (NUM_EXPERTS // cores))
        row_tile = 256
        ts = slice(core * (row_tile // cores), (core + 1) * (row_tile // cores))

        token_map = ax.dsl.create_tensor((NUM_EXPERTS, tokens), ax.uint8, ax.MemoryType.SHARED_OCM)
        weight_map = ax.dsl.create_tensor((NUM_EXPERTS, tokens), ax.bf16, ax.MemoryType.SHARED_OCM)
        zero_u8 = ax.dsl.zeros((1,), ax.uint8)
        zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
        ax.dsl.expand(zero_u8, shape=(NUM_EXPERTS // cores, tokens), r=token_map[es])
        ax.dsl.expand(zero_bf16, shape=(NUM_EXPERTS // cores, tokens), r=weight_map[es])
        axd.pub(token_map)
        axd.pub(weight_map)
        axd.sub(token_map)
        axd.sub(weight_map)

        accumulated = ax.dsl.create_tensor((tokens + 1, HIDDEN // cores), ax.bf16)
        ax.dsl.expand(zero_bf16, shape=(1, HIDDEN // cores), r=accumulated[tokens : tokens + 1])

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
        shared_operands = (
            shared_gate_up,
            shared_gate_up_scale,
            shared_gate_up_scale2,
            load_tile(v_shared_down_proj[hs], banks=banks),
            load_tile(v_shared_down_proj_scale[hs], banks=banks),
            load_tile(unit_scale2, banks=banks),
            load_tile(v_shared_gate, banks=banks),
        )

        def prepare_tile(
            tile, loop_map, loop_weights, total, normalized_input,
            router_weight, router_scale, *shared_ops, first=False,
        ):
            rows = tile * stride + positions
            gather_rows(mixed_ffn, rows[ts], dim=0, banks=banks, r=normed[ts])
            (
                s_gate_up, s_gate_up_scale, s_gate_up_scale2,
                s_down, s_down_scale, s_down_scale2, s_gate_w,
            ) = shared_ops
            ax.dsl.sigmoid(
                _prefill_shared_gate_projection(normed[ts], s_gate_w, output_dtype=ax.bf16),
                r=shared_gate[ts],
            )
            axd.pub(normed)
            axd.sub(normed)
            if not skip_norm_copy:
                if first:
                    store_tile(normed[ts], r=normalized_input[ts], banks=banks)
                else:
                    scatter_rows(normed[ts], rows[ts], dim=0, r=normalized_input, banks=banks)
            logits = _prefill_router_projection(normed, router_weight)
            ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=ax.bf16, r=router[:, es])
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
                normed, s_gate_up, s_gate_up_scale, "prefill_shared_gate_up",
                weight_scale2=None if s_gate_up_scale.dtype == ax.mxe8m0 else unit,
                ic_tile_size=512, m_tile_size=64, output_dtype=ax.bf16, accumulation_dtype=ax.fp32,
            )
            projected = ax.dsl.mul(projected.reshape(row_tile, 2, channels), s_gate_up_scale2, output_dtype=ax.bf16)
            gate = projected[:, :1].reshape(row_tile, -1)
            up = projected[:, 1:].reshape(row_tile, -1)
            ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
            axd.pub(activation)
            axd.pub(shared_gate)
            axd.sub(activation)
            axd.sub(shared_gate)
            result = linear(
                activation, s_down, s_down_scale, "prefill_shared_down",
                weight_scale2=None if s_down_scale.dtype == ax.mxe8m0 else s_down_scale2,
                oc_tile_size=256, m_tile_size=64, output_dtype=ax.bf16, accumulation_dtype=ax.fp32,
            )
            result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
            scatter_rows(result, rows, dim=0, r=total, banks=banks)
            axd.pub(normed)
            axd.sub(normed)
            return loop_map, loop_weights, total, normalized_input, router_weight, router_scale, *shared_ops

        prepared = prepare_tile(
            zero, token_map, weight_map, accumulated, moe_out,
            router_weight, router_scale, *shared_operands, first=True,
        )
        prepared = ax.dsl.range(
            preparation_index, one, preparation_tiles, one, prepare_tile, *prepared, unroll_factor=1,
        )
        token_map, weight_map, accumulated, _ = prepared[:4]
        axd.pub(token_map)
        axd.pub(weight_map)
        if not skip_norm_copy:
            axd.pub(moe_out)
        axd.sub(token_map)
        axd.sub(weight_map)
        if not skip_norm_copy:
            axd.sub(moe_out)

        routed_src = mixed_ffn if skip_norm_copy else moe_out
        _prefill_routed_experts_opt(
            routed_src, token_map, weight_map, accumulated,
            v_gate_up, v_gate_up_scale, v_gate_up_scale2,
            v_down, v_down_scale, v_down_scale2,
            moe_out, core, cores, row_tile=chunk_size,
            fuse_hc_write=fuse_hc_write, no_epoch=no_epoch,
            res_mid=res_mid, injection_ffn=injection_ffn, res_out=res_out,
            hc_tile=hc_tile, banks=banks,
        )
        if not fuse_hc_write:
            axd.pub(moe_out)
            axd.sub(moe_out)
            _hc_write_tiled_sharded(res_mid, moe_out, injection_ffn, res_out, tokens, hc_tile=hc_tile)
        return res_out

    return pre_moe_opt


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
    kernel = build_pre_moe_opt_kernel(run_mode="CRUN")[4, 4]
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
