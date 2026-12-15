"""MiniMax H3 attention and DiT block forward paths recorded with the AXNN DSL.

All model parameters are runtime tensors. Long-lived hidden, K/V, attention, and MLP
activations are materialized in DDR because the target sequence is approximately 38K tokens;
only bounded token, head, feature, and weight tiles reside on chip.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from sgl_kernel_axera.runtime import ensure_brun_session
from .projection import FP8_BLOCK_SIZE
from .projection import WEIGHT_IC_LOAD_TILE
from .projection import accumulate_lora_up as _accumulate_lora_up
from .projection import is_fp8_projection_weight as _is_fp8_projection_weight
from .projection import is_nvfp4_weight as _is_nvfp4_weight
from .projection import nvfp4_storage_factor as _nvfp4_storage_factor
from .projection import project_lora_down as _project_lora_down
from .projection import project_runtime_weight as _project
from .projection import projection_scale_rows as _projection_scale_rows
from .projection import (
    validate_runtime_lora_pair as _validate_runtime_lora_pair,
)
from .projection import (
    validate_runtime_projection_weight as _validate_runtime_projection_weight,
)
from .dense_attn_kernel import (
    ADALN_MODALITY_COUNT,
    ADALN_PARAMETER_COUNT,
    BLOCK_TILE,
    FC1_MATMUL_IC_TILE,
    HEAD_CNT,
    HEAD_DIM,
    HIDDEN_CHANNEL_TILE,
    KV_TILE,
    POSITION_LANES,
    QUERY_GROUP_TILE,
    QUERY_STATE_TILE,
    QUERY_TILE,
    RMS_EPS,
    _apply_rope_embeddings,
    _attention_group_tile,
    _combined_indices_tile,
    _core_qkv_views,
    _load_scalar_rows,
    _load_token_rows,
    _minimax_h3_attention,
    _modulate_norm_tile,
    _normalize_bounds,
    _ocm_rmsnorm,
    _padded_scalar_tile,
    _project_attention_output,
    _project_qkv_tile,
    _local_qkv_layout,
    _rope_embeddings,
    _scalar_i32,
    _scalar_u32,
    _scatter_rows,
    _store_token_rows,
    _token_indices,
)


# Compiled K/V capacity of the fixed-512 streaming kernels, in 512-row
# chunks: one set of compiled stream graphs serves every request whose packed
# segments fit (51,200 tokens per segment at the default).
MAX_KV_CHUNKS = 100


def _is_fp8_scale(scale) -> bool:
    return isinstance(scale, torch.Tensor) and "float8_e4m3" in str(scale.dtype).lower()


def _is_mxfp8_scale(scale) -> bool:
    return scale is not None and "e8m0" in str(scale.dtype).lower()


def _is_fp8_payload(weight) -> bool:
    weight_dtype = str(weight.dtype).lower()
    return "mxfp8" in weight_dtype or "e4m3" in weight_dtype or "e5m2" in weight_dtype


def _is_mxfp8_weight(weight, scale) -> bool:
    """Recognize runtime MXFP8 payloads paired with their E8M0 block scales."""
    return _is_fp8_payload(weight) and _is_mxfp8_scale(scale)


def _matches_mxfp8_scale_layout(weight, scale) -> bool:
    return tuple(scale.shape) == (weight.shape[0], weight.shape[1] // 32)


def _matches_fp8_block_scale_layout(weight, scale) -> bool:
    return tuple(scale.shape) == (weight.shape[0] // 128, weight.shape[1] // 128)


def _is_mxfp8_candidate(weight, scale) -> bool:
    """Classify an FP8 payload by E8M0 dtype or MX scale layout."""
    return _is_fp8_payload(weight) and (
        _is_mxfp8_scale(scale) or (scale is not None and _matches_mxfp8_scale_layout(weight, scale))
    )


def _is_block_fp8_candidate(weight, scale) -> bool:
    """Classify an FP8 payload by BF16 dtype or 128x128 scale layout."""
    return _is_fp8_payload(weight) and (
        _is_bf16_block_scale(scale) or (scale is not None and _matches_fp8_block_scale_layout(weight, scale))
    )


def _is_bf16_block_scale(scale) -> bool:
    dtype_name = "" if scale is None else str(scale.dtype).lower()
    return dtype_name in ("bf16", "bfloat16") or dtype_name.endswith("bfloat16")


def _is_block_fp8_weight(weight, scale) -> bool:
    """Recognize native FP8 weights with BF16 scales on 128x128 blocks."""
    return _is_fp8_payload(weight) and _is_bf16_block_scale(scale)


def _mxfp8_scale_slice(scale, output_slice, input_slice):
    """Map an element-level input slice to an MXFP8 32-channel scale slice."""
    return scale[
        output_slice,
        slice(input_slice.start // 32, input_slice.stop // 32),
    ]


def _fp8_block_scale_slice(scale, output_slice, input_slice):
    """Map element-level 128x128 weight blocks to their BF16 scale blocks."""
    output_start = 0 if output_slice.start is None else output_slice.start
    output_stop = output_slice.stop
    input_start = 0 if input_slice.start is None else input_slice.start
    input_stop = input_slice.stop
    return scale[
        slice(output_start // 128, None if output_stop is None else output_stop // 128),
        slice(input_start // 128, None if input_stop is None else input_stop // 128),
    ]


def _fp8_block_shard(hidden_size: int, core_id: int, core_num: int):
    """Split FC2 output channels on 128-row scale-block boundaries."""
    block_count = hidden_size // 128
    base_blocks, extra_blocks = divmod(block_count, core_num)
    start_block = core_id * base_blocks + min(core_id, extra_blocks)
    stop_block = start_block + base_blocks + (1 if core_id < extra_blocks else 0)
    start = start_block * 128
    stop = min(stop_block * 128, hidden_size)
    return slice(start, stop), stop - start


def _publish_for_readers(tensor, core_num: int):
    if core_num > 1:
        axd.pub(tensor)
        axd.sub(tensor)


def _project_runtime_bias(x, weight, bias, output_shape):
    """Run a runtime projection and add its runtime bias in the projection dtype."""
    projected = _project(x, weight, output_shape)
    return ax.dsl.add(projected, ax.dsl.load(bias), output_dtype=x.dtype)


def _token_stage(
    token_count: int,
    tile_size: int,
    core_id: int,
    core_num: int,
    stage_name: str,
    target,
    transform,
    *,
    single_writer: bool,
):
    """Apply a tile transform with one full-row writer or per-core feature writers."""
    full_tiles, tail = divmod(token_count, tile_size)
    if single_writer and full_tiles:
        first_tile = 0
        last_tile = full_tiles
        write_range = core_id == core_num - 1
    else:
        first_tile = 0
        last_tile = full_tiles
        write_range = True

    # Keep the bounded static tail before the runtime range.
    if tail and (not single_writer or core_id == core_num - 1):
        tail_start = full_tiles * tile_size
        transform(None, tail_start, tail, True)

    local_tiles = last_tile - first_tile
    if not full_tiles:
        return target
    index = _scalar_i32(0, f"{stage_name}_index")
    start = _scalar_i32(0, f"{stage_name}_start")
    stop = _scalar_i32(local_tiles, f"{stage_name}_stop")
    step = _scalar_i32(1, f"{stage_name}_step")
    tile_stride = _scalar_i32(tile_size, f"{stage_name}_stride")
    base_offset = _scalar_i32(first_tile * tile_size, f"{stage_name}_base")

    def body(index, target):
        offset_i32 = ax.dsl.add(ax.dsl.mul(index, tile_stride), base_offset)
        offset = ax.dsl.cast(offset_i32, dtype=ax.uint32)
        indices = _token_indices(offset, tile_size, stage_name)
        transform(indices, offset, tile_size, write_range)
        return target

    ax.dsl.range(index, start, stop, step, body, target)
    return target


def _project_adaln(
    adaln_input,
    adaln_weight,
    adaln_bias,
    adaln_workspace,
    hidden_size: int,
    core_id: int,
    core_num: int,
    adaln_scale=None,
    adaln_scale2=None,
):
    """Project `[M, time_dim]` into `[M, modality, parameter, H]` in DDR."""
    # ``adaln_input`` is a runtime argument and therefore lives in DDR.  The
    # AX8860 MatMul implementation only accepts OCM operands; unlike the
    # token paths below, this small projection input is not obtained through a
    # tile load/index-select first.  Materialize it once so every output
    # channel tile uses a valid OCM activation rather than making MatMul try to
    # service DDR IO through its CONV EU (which has no DDR-capable EU).
    adaln_input = ax.dsl.load(adaln_input)
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_end = hidden_start + hidden_per_core
    hidden_slice = slice(hidden_start, hidden_end)
    for modality in range(ADALN_MODALITY_COUNT):
        for parameter in range(ADALN_PARAMETER_COUNT):
            block = modality * ADALN_PARAMETER_COUNT + parameter
            row_start = block * hidden_size + hidden_start
            row_end = block * hidden_size + hidden_end
            projected = _project(
                adaln_input,
                adaln_weight[row_start:row_end, :],
                (adaln_input.shape[0], hidden_per_core),
                None if adaln_scale is None else adaln_scale[row_start:row_end, :],
                adaln_scale2,
            )
            bias = ax.dsl.load(adaln_bias[row_start:row_end])
            projected = ax.dsl.add(projected, bias, output_dtype=adaln_input.dtype)
            ax.dsl.store(
                r=adaln_workspace[
                    :,
                    modality : modality + 1,
                    parameter : parameter + 1,
                    hidden_slice,
                ],
                x=projected.reshape(adaln_input.shape[0], 1, 1, hidden_per_core),
            )
    _publish_for_readers(adaln_workspace, core_num)


def _project_dit_mlp(
    *,
    residual_workspace,
    output,
    ffn_workspace,
    norm2,
    shift_mlp,
    scale_mlp,
    gate_mlp,
    combined_indices,
    fc1_weight,
    fc1_scale,
    fc1_scale2,
    fc2_weight,
    fc2_scale,
    fc2_scale2,
    core_id,
    core_num,
    output_dtype,
    fc1_lora=None,
    fc2_lora=None,
):
    """Publish the attention residual and record the shared DiT MLP stages."""
    token_count, hidden_size = output.shape
    ffn_size = fc1_weight.shape[0] // 2
    fp4_fc1 = _is_nvfp4_weight(fc1_weight)
    fp4_fc2 = _is_nvfp4_weight(fc2_weight)
    fc2_storage_factor = _nvfp4_storage_factor(fc2_weight) if fp4_fc2 else 1
    mxfp8_fc2 = _is_mxfp8_weight(fc2_weight, fc2_scale)
    block_fp8_fc1 = _is_block_fp8_weight(fc1_weight, fc1_scale)
    block_fp8_fc2 = _is_block_fp8_weight(fc2_weight, fc2_scale)
    _publish_for_readers(residual_workspace, core_num)

    ffn_per_core = ffn_size // core_num
    ffn_start = core_id * ffn_per_core
    ffn_end = ffn_start + ffn_per_core
    gate_rows = slice(ffn_start, ffn_end)
    up_rows = slice(ffn_size + ffn_start, ffn_size + ffn_end)

    def project_fc1(indices, start, length, write_output):
        x_tile = _load_token_rows(residual_workspace, indices, start, length)
        parameter_indices = _combined_indices_tile(combined_indices, indices, start, length)
        x_tile = _modulate_norm_tile(x_tile, norm2, shift_mlp, scale_mlp, parameter_indices)
        # One down-projection per token tile feeds every gate/up OC wave (the
        # adapter's IC is the same reduction the main FC1 GEMM walks).
        fc1_t = None
        if fc1_lora is not None:
            fc1_t = _project_lora_down(x_tile, fc1_lora[0], "block_fc1_lora")
        gate_weight = fc1_weight[gate_rows, :]
        up_weight = fc1_weight[up_rows, :]
        if block_fp8_fc1:
            gate_scale = _fp8_block_scale_slice(fc1_scale, gate_rows, slice(None))
            up_scale = _fp8_block_scale_slice(fc1_scale, up_rows, slice(None))
        else:
            gate_scale = None if fc1_scale is None else fc1_scale[gate_rows, :]
            up_scale = None if fc1_scale is None else fc1_scale[up_rows, :]
        # The secondary scale is tiny and shared by every gate/up tile; keep one
        # load live for this token tile instead of reloading it per OC wave.
        scale2 = None if fc1_scale2 is None else ax.dsl.load(fc1_scale2)

        def project_oc_tile(weight, runtime_scale, output_start, name):
            output_channels, input_channels = weight.shape
            packed_fp4 = _is_nvfp4_weight(weight)
            storage_factor = _nvfp4_storage_factor(weight) if packed_fp4 else 1
            logical_input_channels = input_channels * storage_factor
            result = ax.dsl.create_tensor(
                (length, output_channels),
                dtype=x_tile.dtype,
                name=f"{name}_result_oc{output_start}",
            )
            # Split the long FC1 reduction so each resident weight tile is
            # bounded while accumulating all IC partials into one output tile.
            for input_start in range(0, logical_input_channels, FC1_MATMUL_IC_TILE):
                input_end = min(input_start + FC1_MATMUL_IC_TILE, logical_input_channels)
                packed_start = input_start // storage_factor
                packed_end = (input_end + storage_factor - 1) // storage_factor
                weight_tile = ax.dsl.create_tensor(
                    (output_channels, packed_end - packed_start),
                    dtype=weight.dtype,
                    name=f"{name}_weight_oc{output_start}_ic{input_start}",
                )
                ax.dsl.load(
                    weight[:, packed_start:packed_end],
                    r=weight_tile,
                )
                scale_tile = None
                if runtime_scale is not None:
                    assert logical_input_channels % runtime_scale.shape[-1] == 0
                    scale_block = logical_input_channels // runtime_scale.shape[-1]
                    scale_tile = ax.dsl.load(
                        runtime_scale[
                            ...,
                            input_start // scale_block : input_end // scale_block,
                        ]
                    )
                ax.dsl.matmul(
                    x_tile[:, input_start:input_end],
                    weight_tile,
                    transposed=True,
                    output_dtype=x_tile.dtype,
                    output_add_assign=input_start > 0,
                    w_scale=scale_tile if scale_tile is not None else 1.0,
                    w_scale2=scale2 if scale2 is not None else 1.0,
                    r=result,
                )
            return result

        def scale_wave(scale, output_start: int, output_end: int):
            if block_fp8_fc1:
                return scale[output_start // 128 : output_end // 128, :]
            return scale[output_start:output_end, :]

        # Retire one gate/up OC wave before loading the next weight. A complete
        # FC1 result is 917,504 bytes at BLOCK_TILE=128 and forces the scheduler
        # to swap it to DDR; these bounded results can instead feed SiLU and the
        # ffn_workspace store immediately.
        # FC1 权重是压缩行 scale 布局 (每 128 OC 行共享 scale 行), OC>128 触发后端
        # 标量断言, 故固定 128 不随 MINIMAX_H3_PROJ_OC_TILE 放大.
        for output_start in range(0, ffn_per_core, 128):
            output_end = min(output_start + 128, ffn_per_core)
            gate = project_oc_tile(
                gate_weight[output_start:output_end, :],
                None if gate_scale is None else scale_wave(gate_scale, output_start, output_end),
                output_start,
                "block_fc1_gate",
            )
            up = project_oc_tile(
                up_weight[output_start:output_end, :],
                None if up_scale is None else scale_wave(up_scale, output_start, output_end),
                output_start,
                "block_fc1_up",
            )
            if fc1_t is not None:
                # Fold the adapter delta into the wave before SiLU*up — the
                # bypass is part of the fused gate/up linear. B rows follow the
                # same gate/up split the weight waves use.
                wave_rows = slice(ffn_start + output_start, ffn_start + output_end)
                _accumulate_lora_up(
                    gate,
                    fc1_t,
                    fc1_lora[1][wave_rows, :],
                    "block_fc1_gate_lora",
                )
                _accumulate_lora_up(
                    up,
                    fc1_t,
                    fc1_lora[1][ffn_size + wave_rows.start : ffn_size + wave_rows.stop, :],
                    "block_fc1_up_lora",
                )
            activation = ax.dsl.mul(
                ax.dsl.silu(gate, output_dtype=x_tile.dtype),
                up,
                output_dtype=x_tile.dtype,
            )
            channel_slice = slice(ffn_start + output_start, ffn_start + output_end)
            if indices is not None:
                _scatter_rows(ffn_workspace[:, channel_slice], indices, activation)
            else:
                ax.dsl.store(
                    r=ffn_workspace[start : start + length, channel_slice],
                    x=activation,
                )

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "block_fc1",
        ffn_workspace,
        project_fc1,
        single_writer=False,
    )
    _publish_for_readers(ffn_workspace, core_num)

    if block_fp8_fc2:
        hidden_slice, hidden_per_core = _fp8_block_shard(hidden_size, core_id, core_num)
    else:
        hidden_per_core = hidden_size // core_num
        hidden_start = core_id * hidden_per_core
        hidden_end = hidden_start + hidden_per_core
        hidden_slice = slice(hidden_start, hidden_end)

    def project_fc2(indices, start, length, write_output):
        projected = None
        fc2_t = None
        for source_core in range(core_num):
            source_start = source_core * ffn_per_core
            source_end = source_start + ffn_per_core
            source_slice = slice(source_start, source_end)
            if indices is not None:
                activation = ax.dsl.index_select(ffn_workspace[:, source_slice], indices, dim=0)
            else:
                activation = ax.dsl.load(ffn_workspace[start : start + length, source_slice])
            source_scale = None
            if fc2_scale is not None:
                if fp4_fc2:
                    source_scale = fc2_scale[
                        hidden_slice,
                        slice(source_start // 16, (source_end + 15) // 16),
                    ]
                elif mxfp8_fc2:
                    source_scale = _mxfp8_scale_slice(
                        fc2_scale,
                        hidden_slice,
                        slice(source_start, source_end),
                    )
                elif block_fp8_fc2:
                    source_scale = _fp8_block_scale_slice(
                        fc2_scale,
                        hidden_slice,
                        source_slice,
                    )
                else:
                    source_scale = fc2_scale[hidden_slice, source_slice]
            if projected is None:
                projected = _project(
                    activation,
                    fc2_weight[
                        hidden_slice,
                        slice(
                            source_start // fc2_storage_factor,
                            source_end // fc2_storage_factor,
                        ),
                    ],
                    (length, hidden_per_core),
                    source_scale,
                    fc2_scale2,
                )
            else:
                _project(
                    activation,
                    fc2_weight[
                        hidden_slice,
                        slice(
                            source_start // fc2_storage_factor,
                            source_end // fc2_storage_factor,
                        ),
                    ],
                    (length, hidden_per_core),
                    source_scale,
                    fc2_scale2,
                    result=projected,
                    output_add_assign=True,
                )
            if fc2_lora is not None:
                # The FC2 reduction spans every core's FFN shard; the adapter's
                # down projection splits on the same boundary, so t accumulates
                # one partial per source core here and is consumed once after
                # the loop.
                fc2_t = _project_lora_down(
                    activation,
                    fc2_lora[0][:, source_slice],
                    "block_fc2_lora",
                    result=fc2_t,
                    accumulate=source_core > 0,
                )
        if fc2_t is not None:
            _accumulate_lora_up(projected, fc2_t, fc2_lora[1][hidden_slice, :], "block_fc2_lora")

        residual_source = residual_workspace[:, hidden_slice]
        residual = _load_token_rows(residual_source, indices, start, length)
        parameter_indices = _combined_indices_tile(combined_indices, indices, start, length)
        local_gate = ax.dsl.index_select(gate_mlp[:, hidden_slice], parameter_indices, dim=0)
        gated = ax.dsl.mul(local_gate, projected, output_dtype=output_dtype)
        result = ax.dsl.add(residual, gated, output_dtype=output_dtype)
        if indices is not None:
            _scatter_rows(output[:, hidden_slice], indices, result)
        else:
            ax.dsl.store(r=output[start : start + length, hidden_slice], x=result)

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "block_fc2",
        output,
        project_fc2,
        single_writer=False,
    )

    return output, ffn_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_block_output"),
    # CRUN per-op 台账开关 (lijun 的 DUMP_DSL_PERF 机制):
    # =1 时 dump dsl perf artifacts 且强制关 cache (CRUN-only 合法组合).
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", "0"))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", "0"))),
)
def minimax_h3_dit_block_kernel(
    x,
    adaln_input,
    combined_indices,
    norm1_weight,
    norm2_weight,
    adaln_weight,
    adaln_bias,
    adaln_scale,
    adaln_scale2,
    shift_msa_input,
    scale_msa_input,
    gate_msa_input,
    shift_mlp_input,
    scale_mlp_input,
    gate_mlp_input,
    qkv_weight,
    qkv_scale,
    qkv_scale2,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    out_weight,
    out_scale,
    out_scale2,
    fc1_weight,
    fc2_weight,
    fc1_scale,
    fc1_scale2,
    fc2_scale,
    fc2_scale2,
    qkv_lora_a,
    qkv_lora_b,
    out_lora_a,
    out_lora_b,
    fc1_lora_a,
    fc1_lora_b,
    fc2_lora_a,
    fc2_lora_b,
    adaln_workspace,
    residual_workspace,
    attention_output,
    mlp_workspace,
    ffn_workspace,
    k_workspace,
    v_workspace,
    attention_workspace,
    q_workspace,
    k_mean_workspace,
    k_variance_workspace,
    k_second_workspace,
    k_summary_workspace,
    v_summary_workspace,
    output,
    sequence_bounds: Sequence[int],
    use_rope: bool = True,
    use_precomputed_adaln: bool = False,
    attention_impl: str = "dense",
):
    """Record the complete MiniMaxH3DiTBlock forward path.

    The eight ``*_lora_*`` runtime tensors carry the optional turbo-LoRA
    bypass: BF16 (A, B) pairs per linear whose low-rank delta joins each
    projection result post-dequant. All-None records the un-bypassed graph.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert hidden_size % core_num == 0
    assert norm1_weight.shape == (hidden_size,)
    assert norm2_weight.shape == (hidden_size,)
    assert residual_workspace.shape == x.shape
    assert attention_output.shape == x.shape
    assert mlp_workspace.shape == x.shape
    assert output.shape == x.shape
    assert combined_indices.shape == (token_count,)
    assert fc1_weight.shape[0] % 2 == 0
    ffn_size = fc1_weight.shape[0] // 2
    assert ffn_size % core_num == 0
    fp4_fc1 = _is_nvfp4_weight(fc1_weight)
    fp4_fc2 = _is_nvfp4_weight(fc2_weight)
    mxfp8_fc1 = _is_mxfp8_weight(fc1_weight, fc1_scale)
    mxfp8_fc2 = _is_mxfp8_weight(fc2_weight, fc2_scale)
    block_fp8_fc1 = _is_block_fp8_weight(fc1_weight, fc1_scale)
    block_fp8_fc2 = _is_block_fp8_weight(fc2_weight, fc2_scale)
    fc1_fp8_payload = _is_fp8_payload(fc1_weight)
    fc2_fp8_payload = _is_fp8_payload(fc2_weight)
    assert fc1_weight.shape[1] * (_nvfp4_storage_factor(fc1_weight) if fp4_fc1 else 1) == hidden_size
    assert fc2_weight.shape == (
        hidden_size,
        ffn_size // (_nvfp4_storage_factor(fc2_weight) if fp4_fc2 else 1),
    )
    assert ffn_workspace.shape == (token_count, ffn_size)
    assert not mxfp8_fc1 or (
        hidden_size % 32 == 0 and fc1_scale2 is None and fc1_scale.shape == (fc1_weight.shape[0], hidden_size // 32)
    )
    assert not mxfp8_fc2 or (
        fc2_scale2 is None and fc2_scale.shape == (hidden_size, ffn_size // 32) and ffn_size % (core_num * 32) == 0
    )
    assert not block_fp8_fc1 or (
        fc1_scale2 is None
        and fc1_weight.shape[0] % 128 == 0
        and hidden_size % 128 == 0
        and ffn_size % (core_num * 128) == 0
        and fc1_scale.shape == (fc1_weight.shape[0] // 128, hidden_size // 128)
    )
    assert not block_fp8_fc2 or (
        fc2_scale2 is None
        and hidden_size % 128 == 0
        and ffn_size % 128 == 0
        and ffn_size % (core_num * 128) == 0
        and hidden_size // 128 >= core_num
        and fc2_scale.shape == (hidden_size // 128, ffn_size // 128)
    )
    assert not fc1_fp8_payload or (
        _is_mxfp8_weight(fc1_weight, fc1_scale) or _is_block_fp8_weight(fc1_weight, fc1_scale)
    )
    assert not fc2_fp8_payload or (
        _is_mxfp8_weight(fc2_weight, fc2_scale) or _is_block_fp8_weight(fc2_weight, fc2_scale)
    )

    # Optional turbo-LoRA bypass adapters: BF16 (A, B) per linear, with B
    # already carrying alpha/rank. A's width is the linear's logical input and
    # B's rows are its output channels.
    qkv_lora = None if qkv_lora_a is None else (qkv_lora_a, qkv_lora_b)
    out_lora = None if out_lora_a is None else (out_lora_a, out_lora_b)
    fc1_lora = None if fc1_lora_a is None else (fc1_lora_a, fc1_lora_b)
    fc2_lora = None if fc2_lora_a is None else (fc2_lora_a, fc2_lora_b)
    inner_dim = qkv_weight.shape[0] // 3
    for lora_name, lora, lora_weight, lora_ic in (
        ("qkv", qkv_lora, qkv_weight, hidden_size),
        ("out", out_lora, out_weight, inner_dim),
        ("fc1", fc1_lora, fc1_weight, hidden_size),
        ("fc2", fc2_lora, fc2_weight, ffn_size),
    ):
        if lora is None:
            continue
        role_a, role_b = lora
        assert role_a.dtype == ax.bf16 and role_b.dtype == ax.bf16
        assert role_a.ndim == 2 and role_b.ndim == 2
        rank = role_a.shape[0]
        assert rank % 16 == 0, f"{lora_name} lora rank must be a multiple of 16"
        assert tuple(role_a.shape) == (rank, lora_ic)
        assert tuple(role_b.shape) == (lora_weight.shape[0], rank)

    plan_rows = adaln_input.shape[0] * ADALN_MODALITY_COUNT
    if use_precomputed_adaln:
        expected = (plan_rows, hidden_size)
        assert shift_msa_input.shape == expected
        assert scale_msa_input.shape == expected
        assert gate_msa_input.shape == expected
        assert shift_mlp_input.shape == expected
        assert scale_mlp_input.shape == expected
        assert gate_mlp_input.shape == expected
        shift_msa = shift_msa_input
        scale_msa = scale_msa_input
        gate_msa = gate_msa_input
        shift_mlp = shift_mlp_input
        scale_mlp = scale_mlp_input
        gate_mlp = gate_mlp_input
    else:
        assert adaln_weight.shape == (
            ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size,
            adaln_input.shape[1],
        )
        assert adaln_bias.shape == (ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size,)
        assert adaln_workspace.shape == (
            adaln_input.shape[0],
            ADALN_MODALITY_COUNT,
            ADALN_PARAMETER_COUNT,
            hidden_size,
        )
        _project_adaln(
            adaln_input,
            adaln_weight,
            adaln_bias,
            adaln_workspace,
            hidden_size,
            core_id,
            core_num,
            adaln_scale,
            adaln_scale2,
        )
        adaln_params = adaln_workspace.reshape(plan_rows, ADALN_PARAMETER_COUNT, hidden_size)
        shift_msa = adaln_params[:, 0:1, :].reshape(plan_rows, hidden_size)
        scale_msa = adaln_params[:, 1:2, :].reshape(plan_rows, hidden_size)
        gate_msa = adaln_params[:, 2:3, :].reshape(plan_rows, hidden_size)
        shift_mlp = adaln_params[:, 3:4, :].reshape(plan_rows, hidden_size)
        scale_mlp = adaln_params[:, 4:5, :].reshape(plan_rows, hidden_size)
        gate_mlp = adaln_params[:, 5:6, :].reshape(plan_rows, hidden_size)

    norm1 = ax.dsl.load(norm1_weight)
    norm2 = ax.dsl.load(norm2_weight)

    if attention_impl != "dense":
        raise ValueError(f"attention_impl must be 'dense', got {attention_impl!r}")
    (attention_output, k_workspace, v_workspace, attention_workspace,) = _minimax_h3_attention(
        x,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        rope_cache,
        position_ids,
        out_weight,
        k_workspace,
        v_workspace,
        attention_workspace,
        attention_output,
        sequence_bounds,
        use_rope,
        q_workspace,
        qkv_scale=qkv_scale,
        qkv_scale2=qkv_scale2,
        out_scale=out_scale,
        out_scale2=out_scale2,
        input_norm=norm1,
        input_shift=shift_msa,
        input_scale=scale_msa,
        combined_indices=combined_indices,
        residual_source=x,
        residual_gate=gate_msa,
        residual_output=residual_workspace,
        qkv_lora=qkv_lora,
        out_lora=out_lora,
    )
    output, ffn_workspace = _project_dit_mlp(
        residual_workspace=residual_workspace,
        output=output,
        ffn_workspace=ffn_workspace,
        norm2=norm2,
        shift_mlp=shift_mlp,
        scale_mlp=scale_mlp,
        gate_mlp=gate_mlp,
        combined_indices=combined_indices,
        fc1_weight=fc1_weight,
        fc1_scale=fc1_scale,
        fc1_scale2=fc1_scale2,
        fc2_weight=fc2_weight,
        fc2_scale=fc2_scale,
        fc2_scale2=fc2_scale2,
        core_id=core_id,
        core_num=core_num,
        output_dtype=x.dtype,
        fc1_lora=fc1_lora,
        fc2_lora=fc2_lora,
    )

    return (
        output,
        attention_output,
        residual_workspace,
        ffn_workspace,
    )


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_ADALN_DUMP_PATH", "/tmp/minimax_h3_stream_adaln"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_adaln_kernel(
    adaln_input,
    adaln_weight,
    adaln_bias,
    adaln_workspace,
):
    """Project AdaLN parameters without coupling the graph to token count."""
    _project_adaln(
        adaln_input,
        adaln_weight,
        adaln_bias,
        adaln_workspace,
        adaln_workspace.shape[-1],
        ax.program_id(0),
        ax.num_programs(0),
    )
    return adaln_workspace


QKV_M512_FP8_IC_TILE = 768
QKV_M512_LORA_RANK_TILE = 128
QKV_M512_LORA_IC_TILE = 512


def _project_fp8_ic_wave(x, weight, weight_scale, *, ic_tile: int):
    """Project one 128-row FP8 head weight with streaming IC waves."""
    rows = x.shape[0]
    oc, ic = weight.shape
    scale_out_blk = oc // weight_scale.shape[0]
    result = ax.dsl.create_tensor((rows, oc), dtype=x.dtype)
    for k0 in range(0, ic, ic_tile):
        k1 = min(k0 + ic_tile, ic)
        w_tile = ax.dsl.create_tensor((oc, k1 - k0), dtype=weight.dtype, name=f"qkv512_w_ic{k0}")
        ax.dsl.load(weight[:, k0:k1], r=w_tile)
        s_tile = ax.dsl.load(weight_scale[0 : oc // scale_out_blk, k0 // FP8_BLOCK_SIZE : k1 // FP8_BLOCK_SIZE])
        ax.dsl.matmul(
            x[:, k0:k1],
            w_tile,
            transposed=True,
            output_dtype=x.dtype,
            output_add_assign=(k0 > 0),
            w_scale=s_tile,
            w_scale2=1.0,
            r=result,
        )
    return result


def _shocm_modulate_norm_tile(
    *,
    x_local,
    norm_weight_local,
    shift,
    scale,
    parameter_indices,
    normed_shared,
    hidden_slice: slice,
    hidden_size: int,
    core_id: int,
    core_num: int,
    tag: str,
):
    """Apply distributed 4-core RMSNorm + AdaLN modulation into ``normed_shared``."""
    rows, local_hidden = x_local.shape
    sq_local = None
    for c0 in range(0, local_hidden, HIDDEN_CHANNEL_TILE):
        c1 = min(c0 + HIDDEN_CHANNEL_TILE, local_hidden)
        xc = x_local[:, c0:c1]
        sq = ax.dsl.mul(xc, xc, output_dtype=ax.fp32)
        part = ax.dsl.sum(sq, dim=-1, keepdim=True, output_dtype=ax.fp32)
        sq_local = part if sq_local is None else ax.dsl.add(sq_local, part, output_dtype=ax.fp32)

    if core_num > 1:
        sq_shared = ax.dsl.create_tensor(
            (core_num, rows, 1),
            ax.fp32,
            ax.MemoryType.SHARED_OCM,
            name=f"{tag}_sq",
        )
        ax.dsl.move(sq_local, r=sq_shared[core_id : core_id + 1].reshape(rows, 1))
        _publish_for_readers(sq_shared, core_num)
        sq_sum = sq_shared[0:1].reshape(rows, 1)
        for owner in range(1, core_num):
            sq_sum = ax.dsl.add(sq_sum, sq_shared[owner : owner + 1].reshape(rows, 1), output_dtype=ax.fp32)
    else:
        sq_sum = sq_local

    inv_h = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1.0 / float(hidden_size))
    eps_t = ax.dsl.full((1,), dtype=ax.fp32, fill_value=float(RMS_EPS))
    denom = ax.dsl.sqrt(
        ax.dsl.add(ax.dsl.mul(sq_sum, inv_h, output_dtype=ax.fp32), eps_t, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )

    one = ax.dsl.full((1,), dtype=x_local.dtype, fill_value=1.0)
    h0 = hidden_slice.start
    for c0 in range(0, local_hidden, HIDDEN_CHANNEL_TILE):
        c1 = min(c0 + HIDDEN_CHANNEL_TILE, local_hidden)
        global_ch = slice(h0 + c0, h0 + c1)
        normalized = ax.dsl.div(x_local[:, c0:c1], denom, output_dtype=x_local.dtype)
        weighted = ax.dsl.mul(normalized, norm_weight_local[c0:c1], output_dtype=x_local.dtype)
        scale_tile = ax.dsl.index_select(scale[:, global_ch], parameter_indices, dim=0)
        scale_factor = ax.dsl.add(scale_tile, one, output_dtype=x_local.dtype)
        scaled = ax.dsl.mul(weighted, scale_factor, output_dtype=x_local.dtype)
        shift_tile = ax.dsl.index_select(shift[:, global_ch], parameter_indices, dim=0)
        ax.dsl.add(scaled, shift_tile, output_dtype=x_local.dtype, r=normed_shared[:, global_ch])


def _shocm_project_lora_h_chunks(
    x_shared,
    lora_a_ddr,
    *,
    core_id: int,
    core_num: int,
    tag: str,
):
    """Precompute ``x_shared @ A^T`` in bounded ``QKV_M512_LORA_RANK_TILE`` chunks.

    Shards ``IC`` across ``core_num`` cores and reduces each ``[rows, r_len]`` chunk via
    temporary ``SHARED_OCM`` (0.50 MiB for 4x512x128 BF16, keeping total SHOCM <= 5.75 MiB),
    returning private-OCM ``(r0, r1, h_chunk)`` tuples reused across all Q/K/V heads.
    """
    rows, in_features = x_shared.shape
    rank = lora_a_ddr.shape[0]
    x_shocm_bytes = rows * in_features * 2
    max_chunk_shocm = core_num * rows * min(rank, QKV_M512_LORA_RANK_TILE) * 2
    use_ic_shocm = bool(
        core_num > 1 and in_features % core_num == 0 and (x_shocm_bytes + max_chunk_shocm) <= 6 * 1024 * 1024
    )
    chunks = []
    for r0 in range(0, rank, QKV_M512_LORA_RANK_TILE):
        r1 = min(r0 + QKV_M512_LORA_RANK_TILE, rank)
        r_len = r1 - r0
        if use_ic_shocm:
            ic_pc = in_features // core_num
            ic0 = core_id * ic_pc
            ic1 = ic0 + ic_pc
            h_shocm = ax.dsl.create_tensor(
                (core_num, rows, r_len),
                x_shared.dtype,
                ax.MemoryType.SHARED_OCM,
                name=f"{tag}_r{r0}_sh",
            )
            my_view = h_shocm[core_id : core_id + 1].reshape(rows, r_len)
            for k0 in range(0, ic_pc, QKV_M512_LORA_IC_TILE):
                k1 = min(k0 + QKV_M512_LORA_IC_TILE, ic_pc)
                a_tile = ax.dsl.create_tensor(
                    (r_len, k1 - k0),
                    dtype=lora_a_ddr.dtype,
                    name=f"{tag}_r{r0}_ic{k0}",
                )
                ax.dsl.load(lora_a_ddr[r0:r1, ic0 + k0 : ic0 + k1], r=a_tile)
                ax.dsl.matmul(
                    x_shared[:, ic0 + k0 : ic0 + k1],
                    a_tile,
                    transposed=True,
                    output_dtype=x_shared.dtype,
                    output_add_assign=(k0 > 0),
                    r=my_view,
                )
            _publish_for_readers(h_shocm, core_num)
            acc = ax.dsl.add(
                h_shocm[0:1].reshape(rows, r_len),
                h_shocm[1:2].reshape(rows, r_len),
                output_dtype=ax.fp32,
            )
            for owner in range(2, core_num):
                out_dt = x_shared.dtype if owner == core_num - 1 else ax.fp32
                acc = ax.dsl.add(acc, h_shocm[owner : owner + 1].reshape(rows, r_len), output_dtype=out_dt)
            h_chunk = acc if core_num > 2 else ax.dsl.cast(acc, dtype=x_shared.dtype)
        else:
            h_chunk = _project_lora_down(x_shared, lora_a_ddr[r0:r1, :], f"{tag}_r{r0}")
        chunks.append((r0, r1, h_chunk))
    return chunks


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_QKV_DUMP_PATH", "/tmp/minimax_h3_stream_qkv"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_qkv_kernel(
    x,
    combined_indices,
    norm1_weight,
    shift_msa,
    scale_msa,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    rope_cache,
    position_ids,
    qkv_scale,
    qkv_scale2,
    q_workspace,
    k_workspace,
    v_workspace,
    chunk_offset,
    use_rope: bool = True,
    qkv_lora_a=None,
    qkv_lora_b=None,
):
    """Project one fixed 512-token DiT chunk into a full-capacity K/V workspace.

    The K/V outputs are the whole per-segment workspaces.  ``chunk_offset`` is a
    runtime row offset, so every chunk writes its own window and the compiled
    model never depends on the request token count.  A turbo-LoRA bypass pair
    joins every K/V/Q projection wave post-dequant.
    """
    qkv_lora = None if qkv_lora_a is None else (qkv_lora_a, qkv_lora_b)
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    assert token_count == QUERY_GROUP_TILE
    layout = _local_qkv_layout(qkv_weight, core_id, core_num, HEAD_DIM)
    local_heads = layout.local_heads
    workspace_heads = layout.workspace_heads
    q_rows = layout.q_rows
    k_rows = layout.k_rows
    v_rows = layout.v_rows
    chunk_offset = ax.dsl.load(chunk_offset)
    kv_rows = k_workspace.shape[2]
    core_q, core_k, core_v = _core_qkv_views(
        q_workspace,
        k_workspace,
        v_workspace,
        core_id,
        local_heads,
        workspace_heads,
        HEAD_DIM,
    )
    q_norm = ax.dsl.load(q_norm_weight)
    k_norm = ax.dsl.load(k_norm_weight)

    assert q_workspace.shape == (
        core_num,
        token_count,
        workspace_heads,
        HEAD_DIM,
    )
    assert k_workspace.shape == v_workspace.shape
    assert k_workspace.shape[:2] == (core_num, workspace_heads)
    assert k_workspace.shape[3] == HEAD_DIM
    assert kv_rows >= token_count

    # Single-pass M=512 SHOCM FP8 fast path: halves QKV weight & LoRA reads across 512 tokens,
    # distributes RMSNorm+AdaLN across 4 cores in SHARED_OCM (5.25 MiB <= 6 MiB), precomputes
    # LoRA hidden chunks once across all Q/K/V heads, and schedules K -> Q -> V-last at ic_tile=768.
    use_fast_m512 = bool(
        core_num > 1
        and hidden_size % core_num == 0
        and token_count * hidden_size * 2 <= 6 * 1024 * 1024
        and qkv_scale is not None
        and qkv_scale2 is None
        and _is_fp8_projection_weight(qkv_weight, qkv_scale)
    )
    if use_fast_m512:
        norm1_per_core = hidden_size // core_num
        hidden_slice = slice(core_id * norm1_per_core, (core_id + 1) * norm1_per_core)
        norm1_local = ax.dsl.load(norm1_weight[hidden_slice])
        normed_shared = ax.dsl.create_tensor(
            (token_count, hidden_size),
            x.dtype,
            ax.MemoryType.SHARED_OCM,
            name="qkv512_normed",
        )
        x_local = ax.dsl.load(x[:, hidden_slice])
        param_idx = _combined_indices_tile(combined_indices, None, 0, token_count)
        _shocm_modulate_norm_tile(
            x_local=x_local,
            norm_weight_local=norm1_local,
            shift=shift_msa,
            scale=scale_msa,
            parameter_indices=param_idx,
            normed_shared=normed_shared,
            hidden_slice=hidden_slice,
            hidden_size=hidden_size,
            core_id=core_id,
            core_num=core_num,
            tag="qkv512",
        )
        _publish_for_readers(normed_shared, core_num)

        h_chunks = (
            _shocm_project_lora_h_chunks(
                normed_shared,
                qkv_lora_a,
                core_id=core_id,
                core_num=core_num,
                tag="qkv512_lora_h",
            )
            if qkv_lora_a is not None
            else None
        )

        pos_tile = _padded_scalar_tile(position_ids, None, 0, token_count) if use_rope else None
        rope_emb = _rope_embeddings(rope_cache, pos_tile) if use_rope else None
        store_indices = _token_indices(chunk_offset, token_count, "qkv512_store_idx")
        scale_tensor = ax.dsl.full((1,), dtype=x.dtype, fill_value=HEAD_DIM**-0.5)

        # 1. K heads (ic_tile=768, w=1)
        for h in range(local_heads):
            w_rows = slice(k_rows.start + h * HEAD_DIM, k_rows.start + (h + 1) * HEAD_DIM)
            k_fc = _project_fp8_ic_wave(
                normed_shared,
                qkv_weight[w_rows, :],
                _projection_scale_rows(qkv_weight, qkv_scale, w_rows),
                ic_tile=QKV_M512_FP8_IC_TILE,
            )
            if h_chunks is not None:
                for r0, r1, h_chunk in h_chunks:
                    _accumulate_lora_up(k_fc, h_chunk, qkv_lora_b[w_rows, r0:r1], f"qkv512_k{h}_r{r0}")
            k_h = _ocm_rmsnorm(k_fc.reshape(token_count, 1, HEAD_DIM), k_norm)
            if rope_emb is not None:
                k_h = _apply_rope_embeddings(k_h, *rope_emb)
            _scatter_rows(
                core_k[h : h + 1, :, :].reshape(core_k.shape[1], HEAD_DIM),
                store_indices,
                k_h.reshape(token_count, HEAD_DIM),
            )

        # 2. Q heads
        q_heads = ax.dsl.create_tensor((token_count, local_heads, HEAD_DIM), dtype=x.dtype)
        for h in range(local_heads):
            w_rows = slice(q_rows.start + h * HEAD_DIM, q_rows.start + (h + 1) * HEAD_DIM)
            q_fc = _project_fp8_ic_wave(
                normed_shared,
                qkv_weight[w_rows, :],
                _projection_scale_rows(qkv_weight, qkv_scale, w_rows),
                ic_tile=QKV_M512_FP8_IC_TILE,
            )
            if h_chunks is not None:
                for r0, r1, h_chunk in h_chunks:
                    _accumulate_lora_up(q_fc, h_chunk, qkv_lora_b[w_rows, r0:r1], f"qkv512_q{h}_r{r0}")
            q_h = _ocm_rmsnorm(q_fc.reshape(token_count, 1, HEAD_DIM), q_norm)
            if rope_emb is not None:
                q_h = _apply_rope_embeddings(q_h, *rope_emb)
            ax.dsl.mul(q_h, scale_tensor, output_dtype=x.dtype, r=q_heads[:, h : h + 1, :])
        ax.dsl.store(r=core_q, x=q_heads)

        # 3. V heads last (overlaps V scatter store with tail)
        for h in range(local_heads):
            w_rows = slice(v_rows.start + h * HEAD_DIM, v_rows.start + (h + 1) * HEAD_DIM)
            v_fc = _project_fp8_ic_wave(
                normed_shared,
                qkv_weight[w_rows, :],
                _projection_scale_rows(qkv_weight, qkv_scale, w_rows),
                ic_tile=QKV_M512_FP8_IC_TILE,
            )
            if h_chunks is not None:
                for r0, r1, h_chunk in h_chunks:
                    _accumulate_lora_up(v_fc, h_chunk, qkv_lora_b[w_rows, r0:r1], f"qkv512_v{h}_r{r0}")
            _scatter_rows(
                core_v[h : h + 1, :, :].reshape(core_v.shape[1], HEAD_DIM),
                store_indices,
                v_fc.reshape(token_count, HEAD_DIM),
            )

        return q_workspace, k_workspace, v_workspace

    norm1 = ax.dsl.load(norm1_weight)
    staged_qkv_scale2 = None if qkv_scale2 is None else ax.dsl.load(qkv_scale2)

    for tile_start in range(0, token_count, BLOCK_TILE):
        tile_end = min(tile_start + BLOCK_TILE, token_count)
        x_tile = ax.dsl.load(x[tile_start:tile_end, :])
        parameter_indices = _combined_indices_tile(combined_indices, None, tile_start, tile_end - tile_start)
        x_tile = _modulate_norm_tile(x_tile, norm1, shift_msa, scale_msa, parameter_indices)
        position_tile = _padded_scalar_tile(position_ids, None, tile_start, tile_end - tile_start) if use_rope else None
        _project_qkv_tile(
            x_tile,
            qkv_weight,
            q_rows,
            k_rows,
            v_rows,
            q_norm,
            k_norm,
            rope_cache,
            position_tile,
            use_rope,
            local_heads,
            HEAD_DIM,
            core_k,
            core_v,
            core_q,
            tile_start=tile_start,
            qkv_scale=qkv_scale,
            qkv_scale2=staged_qkv_scale2,
            chunk_offset=chunk_offset,
            qkv_lora=qkv_lora,
        )

    return q_workspace, k_workspace, v_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get(
        "MINIMAX_H3_STREAM_ATTENTION_DUMP_PATH",
        "/tmp/minimax_h3_stream_attention",
    ),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_attention_kernel(
    q_chunk,
    k_workspace,
    v_workspace,
    range_stop,
    range_step,
    segment_offset,
    valid_len,
    tail_offset,
    x,
    combined_indices,
    gate_msa,
    out_weight,
    out_scale,
    out_scale2,
    attention_workspace,
    residual_workspace,
    attention_output,
    out_lora_a=None,
    out_lora_b=None,
):
    """Run dense streaming attention over a runtime-sized K/V range.

    ``k_workspace``/``v_workspace`` are head-major
    ``[core_num, heads, tokens, dim]`` tensors.  Full 512-row blocks are
    processed by ``ax.dsl.range`` with a runtime stop; the final granule is
    merged unconditionally with a ``valid_len``-derived tail penalty.  This
    keeps the full/tail split structural (no runtime ``if``) and uses
    ``index_select`` instead of dynamic loads.  Every launch starts from the
    online-softmax identity, which is materialized in OCM below; no host-side
    zero-filled state buffer is read.  The same launch normalizes the query
    states and applies the fused attention output projection and gated
    residual; a turbo-LoRA bypass pair joins the output projection
    post-dequant.
    """
    out_lora = None if out_lora_a is None else (out_lora_a, out_lora_b)
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    local_heads = q_chunk.shape[2]
    assert q_chunk.shape[1] == QUERY_GROUP_TILE
    # Runtime control scalars arrive as DDR inputs.  Load them into OCM before
    # the address arithmetic so no TENG command needs a DDR read EU.
    range_stop = ax.dsl.load(range_stop)
    range_step = ax.dsl.load(range_step)
    segment_offset = ax.dsl.load(segment_offset)
    valid_len = ax.dsl.load(valid_len)
    tail_offset = ax.dsl.load(tail_offset)
    block_shape = _scalar_u32(QUERY_GROUP_TILE, "stream_kv_range_shape")
    block_stride = _scalar_i32(1, "stream_kv_range_stride")
    k_ws = k_workspace[core_id : core_id + 1, :, :, :].reshape(local_heads, k_workspace.shape[2], HEAD_DIM)
    v_ws = v_workspace[core_id : core_id + 1, :, :, :].reshape(local_heads, v_workspace.shape[2], HEAD_DIM)
    # Reuse the dense-attention query-group sweep: the K/V range is the outer
    # loop, the pair update loops over head groups inside the body, and the
    # loop-carried state covers all local_heads. The production split uses
    # core_num=4 (14 local heads), which fits the two-state OCM footprint.
    q0_tokens = ax.dsl.load(
        q_chunk[core_id : core_id + 1, :QUERY_STATE_TILE, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM)
    )
    q1_tokens = ax.dsl.load(
        q_chunk[core_id : core_id + 1, QUERY_STATE_TILE:, :, :].reshape(QUERY_STATE_TILE, local_heads, HEAD_DIM)
    )
    attention_states = _attention_group_tile(
        q0_tokens,
        q1_tokens,
        k_ws,
        v_ws,
        segment_start=0,
        segment_length=None,
        valid_len=valid_len,
        runtime_tail_offset=tail_offset,
        range_control=(
            ax.dsl.zeros((1,), dtype=ax.int32),
            ax.dsl.zeros((1,), dtype=ax.int32),
            range_stop,
            range_step,
            block_shape,
            segment_offset,
            block_stride,
        ),
    )
    # The shared helper already normalizes by the online-softmax sum. Store
    # each 256-row state into the attention workspace so the shared O
    # projection below can reduce over every core's head shard.
    for state_index, attention in enumerate(attention_states):
        state_slice = slice(
            state_index * QUERY_STATE_TILE,
            (state_index + 1) * QUERY_STATE_TILE,
        )
        ax.dsl.store(
            r=attention_workspace[core_id : core_id + 1, state_slice, :, :].reshape(
                QUERY_STATE_TILE, local_heads, HEAD_DIM
            ),
            x=attention,
        )

    _project_attention_output(
        attention_workspace=attention_workspace,
        out_weight=out_weight,
        out_scale=out_scale,
        out_scale2=out_scale2,
        output=attention_output,
        core_id=core_id,
        core_num=core_num,
        token_count=QUERY_GROUP_TILE,
        hidden_size=x.shape[1],
        head_count=HEAD_CNT,
        head_dim=HEAD_DIM,
        combined_indices=combined_indices,
        residual_source=x,
        residual_gate=gate_msa,
        residual_output=residual_workspace,
        dynamic=False,
        out_lora=out_lora,
    )
    return attention_workspace, residual_workspace, attention_output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_MLP_DUMP_PATH", "/tmp/minimax_h3_stream_mlp"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def minimax_h3_dit_stream_mlp_kernel(
    residual_workspace,
    combined_indices,
    norm2_weight,
    shift_mlp,
    scale_mlp,
    gate_mlp,
    fc1_weight,
    fc2_weight,
    fc1_scale,
    fc1_scale2,
    fc2_scale,
    fc2_scale2,
    ffn_workspace,
    output,
    fc1_lora_a=None,
    fc1_lora_b=None,
    fc2_lora_a=None,
    fc2_lora_b=None,
):
    """Run the row-local DiT MLP stages on the merged attention residual."""
    fc1_lora = None if fc1_lora_a is None else (fc1_lora_a, fc1_lora_b)
    fc2_lora = None if fc2_lora_a is None else (fc2_lora_a, fc2_lora_b)
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert residual_workspace.shape[0] == QUERY_GROUP_TILE
    output, ffn_workspace = _project_dit_mlp(
        residual_workspace=residual_workspace,
        output=output,
        ffn_workspace=ffn_workspace,
        norm2=ax.dsl.load(norm2_weight),
        shift_mlp=shift_mlp,
        scale_mlp=scale_mlp,
        gate_mlp=gate_mlp,
        combined_indices=combined_indices,
        fc1_weight=fc1_weight,
        fc1_scale=fc1_scale,
        fc1_scale2=fc1_scale2,
        fc2_weight=fc2_weight,
        fc2_scale=fc2_scale,
        fc2_scale2=fc2_scale2,
        core_id=core_id,
        core_num=core_num,
        output_dtype=residual_workspace.dtype,
        fc1_lora=fc1_lora,
        fc2_lora=fc2_lora,
    )
    return ffn_workspace, output


def _project_final_adaln(
    adaln_input,
    adaln_weight,
    adaln_bias,
    adaln_workspace,
    hidden_size: int,
    core_id: int,
    core_num: int,
):
    """Project final-layer AdaLN into two hidden-wide parameters per timestep."""
    adaln_input = ax.dsl.load(adaln_input)
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_end = hidden_start + hidden_per_core
    hidden_slice = slice(hidden_start, hidden_end)
    for parameter in range(2):
        row_start = parameter * hidden_size + hidden_start
        row_end = row_start + hidden_per_core
        projected = _project(
            adaln_input,
            adaln_weight[row_start:row_end, :],
            (adaln_input.shape[0], hidden_per_core),
        )
        projected = ax.dsl.add(
            projected,
            ax.dsl.load(adaln_bias[row_start:row_end]),
            output_dtype=adaln_input.dtype,
        )
        ax.dsl.store(
            r=adaln_workspace[:, parameter : parameter + 1, hidden_slice],
            x=projected.reshape(adaln_input.shape[0], 1, hidden_per_core),
        )
    _publish_for_readers(adaln_workspace, core_num)


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_final_output"),
)
def minimax_h3_final_layer_kernel(
    x,
    inverse_indices,
    adaln_input,
    norm_weight,
    adaln_weight,
    adaln_bias,
    shift_input,
    scale_input,
    final_adaln_workspace,
    video_weight,
    video_bias,
    audio_weight,
    audio_bias,
    video_output,
    audio_output,
    use_precomputed_adaln: bool = False,
):
    """Record final RMSNorm, AdaLN, and BF16 video/audio projections."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    video_size = video_weight.shape[0]
    audio_size = audio_weight.shape[0]
    assert x.dtype == ax.bf16
    assert video_output.shape == (token_count, video_size)
    assert audio_output.shape == (token_count, audio_size)
    assert hidden_size % core_num == 0
    assert video_size % core_num == 0
    assert audio_size % core_num == 0
    assert norm_weight.shape == (hidden_size,)
    assert video_weight.shape[1] == hidden_size
    assert audio_weight.shape[1] == hidden_size

    plan_rows = adaln_input.shape[0]
    if use_precomputed_adaln:
        assert shift_input.shape == (plan_rows, hidden_size)
        assert scale_input.shape == (plan_rows, hidden_size)
        shift = shift_input
        scale = scale_input
    else:
        assert adaln_weight.shape == (2 * hidden_size, adaln_input.shape[1])
        assert adaln_bias.shape == (2 * hidden_size,)
        assert final_adaln_workspace.shape == (
            plan_rows,
            2,
            hidden_size,
        )
        _project_final_adaln(
            adaln_input,
            adaln_weight,
            adaln_bias,
            final_adaln_workspace,
            hidden_size,
            core_id,
            core_num,
        )
        params = final_adaln_workspace.reshape(plan_rows, 2, hidden_size)
        shift = params[:, 0:1, :].reshape(plan_rows, hidden_size)
        scale = params[:, 1:2, :].reshape(plan_rows, hidden_size)

    norm_weight = ax.dsl.load(norm_weight)
    video_per_core = video_size // core_num
    audio_per_core = audio_size // core_num
    video_slice = slice(core_id * video_per_core, (core_id + 1) * video_per_core)
    audio_slice = slice(core_id * audio_per_core, (core_id + 1) * audio_per_core)

    def final_tile(indices, start, length, write_output):
        x_tile = _load_token_rows(x, indices, start, length)
        parameter_indices = _load_scalar_rows(inverse_indices, indices, start, length)
        normalized = _modulate_norm_tile(
            x_tile,
            norm_weight,
            shift,
            scale,
            parameter_indices,
        )
        video = _project(
            normalized,
            video_weight[video_slice, :],
            (length, video_per_core),
        )
        video = ax.dsl.add(
            video,
            ax.dsl.load(video_bias[video_slice]),
            output_dtype=ax.bf16,
        )
        audio = _project(
            normalized,
            audio_weight[audio_slice, :],
            (length, audio_per_core),
        )
        audio = ax.dsl.add(
            audio,
            ax.dsl.load(audio_bias[audio_slice]),
            output_dtype=ax.bf16,
        )
        if write_output:
            if indices is None:
                ax.dsl.store(r=video_output[start : start + length, video_slice], x=video)
                ax.dsl.store(r=audio_output[start : start + length, audio_slice], x=audio)
            else:
                _scatter_rows(video_output[:, video_slice], indices, video)
                _scatter_rows(audio_output[:, audio_slice], indices, audio)

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "final_layer",
        video_output,
        final_tile,
        single_writer=False,
    )
    return video_output, audio_output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_STREAM_FINAL_DUMP_PATH", "/tmp/minimax_h3_stream_final"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", "0"))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", "0"))),
)
def minimax_h3_final_layer_stream_kernel(
    x,
    inverse_indices,
    norm_weight,
    shift,
    scale,
    video_weight,
    video_bias,
    audio_weight,
    audio_bias,
    video_output,
    audio_output,
):
    """Final RMSNorm/AdaLN and dual head projections for one fixed chunk.

    Length-independent counterpart of :func:`minimax_h3_final_layer_kernel`:
    every tensor has a fixed shape (``QUERY_GROUP_TILE`` rows), so one
    compiled graph serves every request length. The request length lives in
    the host launch plan exactly like the dense-stream block kernels: full
    chunks are [512]-row views of the packed buffers whose base carries the
    chunk offset (the stream-MLP output precedent -- no runtime offset math in
    the graph), and the ragged tail runs on host-padded buffers whose filler
    rows produce finite, write-only results. AdaLN arrives precomputed
    (``[M, hidden]`` shift/scale with ``M`` fixed at compile time); the
    padding slots of a padded ``M`` plan are simply never referenced by real
    rows, so the math is unchanged.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    video_size = video_weight.shape[0]
    audio_size = audio_weight.shape[0]
    assert token_count == QUERY_GROUP_TILE
    assert x.dtype == ax.bf16
    assert video_output.shape == (token_count, video_size)
    assert audio_output.shape == (token_count, audio_size)
    assert hidden_size % core_num == 0
    assert video_size % core_num == 0
    assert audio_size % core_num == 0
    assert norm_weight.shape == (hidden_size,)
    assert shift.shape == scale.shape
    assert shift.shape[1] == hidden_size
    assert video_weight.shape[1] == hidden_size
    assert audio_weight.shape[1] == hidden_size

    norm_weight = ax.dsl.load(norm_weight)
    video_per_core = video_size // core_num
    audio_per_core = audio_size // core_num
    video_slice = slice(core_id * video_per_core, (core_id + 1) * video_per_core)
    audio_slice = slice(core_id * audio_per_core, (core_id + 1) * audio_per_core)

    # QUERY_GROUP_TILE splits into exact BLOCK_TILE tiles, so the loop is
    # fully static: contiguous loads/stores, no runtime ranges or offsets.
    for tile_start in range(0, token_count, BLOCK_TILE):
        tile_end = tile_start + BLOCK_TILE
        x_tile = ax.dsl.load(x[tile_start:tile_end, :])
        # Runtime VALUES (the per-row AdaLN slot) fed to index_select below,
        # exactly like the stream QKV chunk's combined indices.
        parameter_indices = ax.dsl.load(inverse_indices[tile_start:tile_end])
        normalized = _modulate_norm_tile(
            x_tile,
            norm_weight,
            shift,
            scale,
            parameter_indices,
        )
        video = _project(
            normalized,
            video_weight[video_slice, :],
            (BLOCK_TILE, video_per_core),
        )
        video = ax.dsl.add(
            video,
            ax.dsl.load(video_bias[video_slice]),
            output_dtype=ax.bf16,
        )
        audio = _project(
            normalized,
            audio_weight[audio_slice, :],
            (BLOCK_TILE, audio_per_core),
        )
        audio = ax.dsl.add(
            audio,
            ax.dsl.load(audio_bias[audio_slice]),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(r=video_output[tile_start:tile_end, video_slice], x=video)
        ax.dsl.store(r=audio_output[tile_start:tile_end, audio_slice], x=audio)

    return video_output, audio_output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_embedding_output"),
)
def minimax_h3_embedding_kernel(
    video_input,
    audio_input,
    video_weight,
    video_bias,
    audio_weight,
    audio_bias,
    video_source_indices,
    audio_source_indices,
    destination_bases,
    working,
):
    """Project media rows into the packed BF16 decoder embedding.

    ``destination_bases`` is an INT32 ``[2]`` runtime tensor with the packed
    write offsets for (video, audio). Keeping the bases in device memory —
    instead of compile-time scalars — lets one compiled entry serve every
    packed layout whose input shapes match: the per-request text length
    shifts the media destinations without changing the cache key.

    The text modality of the original kernel is gone: serving feeds refined
    hidden-width rows the kernel could never project, and the engine rejects
    the zero-sized-text IO bindings the old contract compiled with
    (``axclrtEngineExecuteAsyncV2`` 0x80305803, board-probed 2026-11-30).
    Callers assemble the text rows themselves; a video-only call passes a
    real dummy-audio tensor whose rows land in throwaway working rows.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert working.dtype == ax.bf16
    hidden_size = working.shape[1]
    assert hidden_size % core_num == 0
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_slice = slice(hidden_start, hidden_start + hidden_per_core)

    def embed_rows(source, source_indices, weight, bias, modality_index, name):
        """Project one modality in bounded row tiles on each hidden shard."""

        dest_base = ax.dsl.cast(
            ax.dsl.index_select(
                destination_bases,
                _scalar_i32(modality_index, f"{name}_dest_index"),
                dim=0,
            ),
            dtype=ax.uint32,
        )

        # A short modality already fits one bounded OCM tile. Large media spans
        # use the Range path below so a 37K-row request does not materialize
        # its complete activation for the scheduler.
        if source_indices.shape[0] <= BLOCK_TILE:
            rows = ax.dsl.index_select(source, source_indices, dim=0)
            rows = _project_runtime_bias(
                rows,
                weight[hidden_slice, :],
                bias[hidden_slice],
                (rows.shape[0], hidden_per_core),
            )
            destination_indices = ax.dsl.add(
                ax.dsl.from_numpy(
                    np.arange(source_indices.shape[0], dtype=np.uint32),
                    prefix=f"{name}_small_destinations",
                ),
                dest_base,
            )
            _scatter_rows(working[:, hidden_slice], destination_indices, rows)
            return

        def project(indices, start, length, write_output):
            if indices is None:
                indices = ax.dsl.from_numpy(
                    np.arange(start, start + length, dtype=np.uint32),
                    prefix=f"{name}_tail_indices",
                )
            selected_indices = ax.dsl.index_select(source_indices, indices, dim=0)
            rows = ax.dsl.index_select(source, selected_indices, dim=0)
            rows = _project_runtime_bias(
                rows,
                weight[hidden_slice, :],
                bias[hidden_slice],
                (length, hidden_per_core),
            )
            destination_indices = ax.dsl.add(indices, dest_base)
            _scatter_rows(working[:, hidden_slice], destination_indices, rows)

        _token_stage(
            source_indices.shape[0],
            BLOCK_TILE,
            core_id,
            core_num,
            name,
            working,
            project,
            single_writer=False,
        )

    if video_input.shape[0] > 0:
        embed_rows(
            video_input,
            video_source_indices,
            video_weight,
            video_bias,
            0,
            "embedding_video",
        )
    if audio_input.shape[0] > 0:
        embed_rows(
            audio_input,
            audio_source_indices,
            audio_weight,
            audio_bias,
            1,
            "embedding_audio",
        )
    return working


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_refiner_output"),
)
def minimax_h3_token_refiner_kernel(
    x,
    norm1_weight,
    norm2_weight,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    out_weight,
    fc1_weight,
    fc2_weight,
    k_workspace,
    v_workspace,
    attention_workspace,
    attention_output,
    residual_workspace,
    mlp_workspace,
    ffn_workspace,
    output,
    sequence_bounds: Sequence[int],
):
    """Record one standard pre-norm token-refiner block without AdaLN or RoPE."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    token_count, hidden_size = x.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert hidden_size % core_num == 0
    assert norm1_weight.shape == (hidden_size,)
    assert norm2_weight.shape == (hidden_size,)
    assert fc1_weight.shape[0] % 2 == 0
    ffn_size = fc1_weight.shape[0] // 2
    assert ffn_size % core_num == 0
    assert fc1_weight.shape[1] == hidden_size
    assert fc2_weight.shape == (hidden_size, ffn_size)

    norm1 = ax.dsl.load(norm1_weight)
    norm2 = ax.dsl.load(norm2_weight)
    positions = ax.dsl.zeros((token_count, POSITION_LANES), dtype=ax.int32)
    (attention_output, k_workspace, v_workspace, attention_workspace,) = _minimax_h3_attention(
        x,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        None,
        positions,
        out_weight,
        k_workspace,
        v_workspace,
        attention_workspace,
        attention_output,
        sequence_bounds,
        False,
        input_norm=norm1,
    )
    _publish_for_readers(attention_output, core_num)

    def add_attention(indices, start, length, write_output):
        # Three full-width 256-row residual tensors exceed per-core OCM. Retire
        # each channel block independently, as the DiT residual path does.
        for channel_start in range(0, hidden_size, HIDDEN_CHANNEL_TILE):
            channel_end = min(channel_start + HIDDEN_CHANNEL_TILE, hidden_size)
            channels = slice(channel_start, channel_end)
            residual = _load_token_rows(x[:, channels], indices, start, length)
            branch = _load_token_rows(attention_output[:, channels], indices, start, length)
            result = ax.dsl.add(residual, branch, output_dtype=x.dtype)
            if write_output:
                _store_token_rows(
                    residual_workspace[:, channels],
                    result,
                    indices,
                    start,
                    length,
                )

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "refiner_attention_residual",
        residual_workspace,
        add_attention,
        single_writer=True,
    )
    _publish_for_readers(residual_workspace, core_num)

    def prepare_mlp(indices, start, length, write_output):
        x_tile = _load_token_rows(residual_workspace, indices, start, length)
        normalized = _ocm_rmsnorm(x_tile, norm2)
        if write_output:
            _store_token_rows(mlp_workspace, normalized, indices, start, length)

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "refiner_norm2",
        mlp_workspace,
        prepare_mlp,
        single_writer=True,
    )
    _publish_for_readers(mlp_workspace, core_num)

    ffn_per_core = ffn_size // core_num
    ffn_start = core_id * ffn_per_core
    ffn_slice = slice(ffn_start, ffn_start + ffn_per_core)
    gate_slice = ffn_slice
    up_slice = slice(ffn_size + ffn_start, ffn_size + ffn_start + ffn_per_core)
    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_slice = slice(hidden_start, hidden_start + hidden_per_core)

    def project_fc1(indices, start, length, write_output):
        x_tile = _load_token_rows(mlp_workspace, indices, start, length)
        gate = _project(x_tile, fc1_weight[gate_slice, :], (length, ffn_per_core))
        up = _project(x_tile, fc1_weight[up_slice, :], (length, ffn_per_core))
        activation = ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16)
        if indices is None:
            ax.dsl.store(r=ffn_workspace[start : start + length, ffn_slice], x=activation)
        else:
            _scatter_rows(ffn_workspace[:, ffn_slice], indices, activation)

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "refiner_fc1",
        ffn_workspace,
        project_fc1,
        single_writer=False,
    )
    _publish_for_readers(ffn_workspace, core_num)

    def project_fc2(indices, start, length, write_output):
        projected = None
        for source_core in range(core_num):
            source_start = source_core * ffn_per_core
            source_slice = slice(source_start, source_start + ffn_per_core)
            activation = (
                ax.dsl.index_select(ffn_workspace[:, source_slice], indices, dim=0)
                if indices is not None
                else ax.dsl.load(ffn_workspace[start : start + length, source_slice])
            )
            partial = _project(
                activation,
                fc2_weight[hidden_slice, source_slice],
                (length, hidden_per_core),
            )
            projected = partial if projected is None else ax.dsl.add(projected, partial)
        residual = _load_token_rows(residual_workspace[:, hidden_slice], indices, start, length)
        result = ax.dsl.add(residual, projected, output_dtype=ax.bf16)
        if indices is None:
            ax.dsl.store(r=output[start : start + length, hidden_slice], x=result)
        else:
            _scatter_rows(output[:, hidden_slice], indices, result)

    _token_stage(
        token_count,
        BLOCK_TILE,
        core_id,
        core_num,
        "refiner_fc2",
        output,
        project_fc2,
        single_writer=False,
    )
    # Keep residual materialized as a graph output. AX8860 can otherwise delay
    # the static tail of this internal workspace behind FC2, causing the final
    # residual add to read stale values even though the residual producer itself
    # computed the tail correctly.
    return output, attention_output, ffn_workspace, residual_workspace


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_norm_output"),
)
def minimax_h3_rmsnorm_kernel(x, weight, output):
    """Record a tiled BF16 RMSNorm used by the token-refiner stack epilogue."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert x.shape == output.shape
    assert x.dtype == ax.bf16 and output.dtype == ax.bf16
    assert weight.shape == (x.shape[-1],)

    def normalize(indices, start, length, write_output):
        if not write_output:
            return
        value = _load_token_rows(x, indices, start, length)
        value = _ocm_rmsnorm(value, ax.dsl.load(weight))
        _store_token_rows(output, value, indices, start, length)

    _token_stage(
        x.shape[0],
        BLOCK_TILE,
        core_id,
        core_num,
        "rmsnorm",
        output,
        normalize,
        single_writer=True,
    )
    return output


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_DUMP_PATH", "/tmp/minimax_h3_time_output"),
)
def minimax_h3_time_projection_kernel(
    frequency_input,
    proj_in_weight,
    proj_in_bias,
    proj_out_weight,
    proj_out_bias,
    hidden_workspace,
    output,
):
    """Project a request-side BF16 sinusoidal timestep cache through the time MLP."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert frequency_input.dtype == ax.bf16
    assert hidden_workspace.dtype == ax.bf16
    assert output.dtype == ax.bf16
    hidden_size = proj_in_weight.shape[0]
    output_size = proj_out_weight.shape[0]
    assert hidden_size % core_num == 0
    assert output_size % core_num == 0
    assert hidden_workspace.shape == (frequency_input.shape[0], hidden_size)

    hidden_per_core = hidden_size // core_num
    hidden_start = core_id * hidden_per_core
    hidden_slice = slice(hidden_start, hidden_start + hidden_per_core)
    hidden = _project_runtime_bias(
        ax.dsl.load(frequency_input),
        proj_in_weight[hidden_slice, :],
        proj_in_bias[hidden_slice],
        (frequency_input.shape[0], hidden_per_core),
    )
    hidden = ax.dsl.silu(hidden, output_dtype=ax.bf16)
    ax.dsl.store(r=hidden_workspace[:, hidden_slice], x=hidden)
    _publish_for_readers(hidden_workspace, core_num)

    output_per_core = output_size // core_num
    output_start = core_id * output_per_core
    output_slice = slice(output_start, output_start + output_per_core)
    result = _project_runtime_bias(
        ax.dsl.load(hidden_workspace),
        proj_out_weight[output_slice, :],
        proj_out_bias[output_slice],
        (frequency_input.shape[0], output_per_core),
    )
    ax.dsl.store(r=output[:, output_slice], x=result)
    return output


def _require_bf16(name: str, tensor: torch.Tensor, shape=None) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
        dtype = getattr(tensor, "dtype", None)
        raise ValueError(f"{name} must be a BF16 tensor, got dtype={dtype}")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")


@dataclass
class MinimaxH3DitStreamContext:
    """Host-side streaming workspace and per-segment launch plan.

    The context owns the large K/V workspace, the per-chunk Q buffer, the
    attention/MLP scratch buffers, the gathered RoPE rows, the per-segment
    runtime control tensors, and the output buffer.  The optional
    attention/residual/FFN intermediate buffers exist only when the context
    was created with ``return_intermediates=True``; rows outside the streamed
    bounds stay undefined.  It also pins the token count, hidden/FFN sizes,
    core plan, stream bounds, K/V chunk capacity, and RoPE mode passed at
    init; changing any of them requires a new context.  Creating it is the
    "init" phase; :func:`run_minimax_h3_dit_block` only launches kernels when
    a context is supplied.
    """

    output: torch.Tensor
    attention_output: torch.Tensor | None
    residual_workspace: torch.Tensor | None
    ffn_workspace: torch.Tensor | None
    k_workspace: torch.Tensor
    v_workspace: torch.Tensor
    chunk_attention_workspace: torch.Tensor
    chunk_residual: torch.Tensor
    chunk_ffn: torch.Tensor
    chunk_attention_output: torch.Tensor
    chunk_output: torch.Tensor
    tail_x: torch.Tensor
    tail_indices: torch.Tensor
    tail_rope: torch.Tensor | None
    position_ids: torch.Tensor
    rope_rows: torch.Tensor | None
    int32_controls: torch.Tensor
    uint32_controls: torch.Tensor
    segments: list[dict]
    token_count: int
    hidden_size: int
    core_num: int
    ffn_size: int
    stream_bounds: tuple[int, ...]
    kv_chunks: int
    use_rope: bool
    unit_lora_scale: torch.Tensor | None = None
    tail_valid_len: int = 0
    tail_rope_valid_len: int = 0


def _validate_dit_stream_context(
    stream_ctx: MinimaxH3DitStreamContext,
    *,
    x: torch.Tensor,
    core_num: int,
    ffn_size: int,
    stream_bounds: tuple[int, ...],
    kv_chunks: int,
    use_rope: bool,
) -> None:
    """Reject a context created for a different DiT run contract."""
    mismatches = []
    if stream_ctx.token_count != x.shape[0]:
        mismatches.append(f"token_count {x.shape[0]} != {stream_ctx.token_count}")
    if stream_ctx.hidden_size != x.shape[1]:
        mismatches.append(f"hidden_size {x.shape[1]} != {stream_ctx.hidden_size}")
    if stream_ctx.core_num != core_num:
        mismatches.append(f"core_num {core_num} != {stream_ctx.core_num}")
    if stream_ctx.ffn_size != ffn_size:
        mismatches.append(f"ffn_size {ffn_size} != {stream_ctx.ffn_size}")
    if tuple(stream_ctx.stream_bounds) != tuple(stream_bounds):
        mismatches.append(f"stream_bounds {tuple(stream_bounds)} != " f"{tuple(stream_ctx.stream_bounds)}")
    if stream_ctx.kv_chunks != kv_chunks:
        mismatches.append(f"kv_chunks {kv_chunks} != {stream_ctx.kv_chunks}")
    if stream_ctx.use_rope != use_rope:
        mismatches.append(f"use_rope {use_rope} != {stream_ctx.use_rope}")
    if mismatches:
        raise ValueError("stream_ctx does not match the run arguments: " + "; ".join(mismatches))


def _init_dit_stream_context(
    *,
    x: torch.Tensor,
    stream_bounds: tuple[int, ...],
    workspace_heads: int,
    rope_positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    ffn_size: int,
    hidden_size: int,
    core_num: int,
    token_count: int,
    use_rope: bool,
    return_intermediates: bool = False,
    kv_chunks: int = MAX_KV_CHUNKS,
) -> MinimaxH3DitStreamContext:
    """Allocate every host-side streaming buffer and build the segment plan.

    This is the untimed init phase: workspace/q_chunks allocation, the
    whole-sequence RoPE gather, position-id construction, two packed
    per-segment control uploads, and the output buffer.  The subsequent run
    only launches the QKV/attention/MLP kernels.  ``kv_chunks`` is the
    compiled K/V capacity in 512-row chunks; the DiT uses the default
    ``MAX_KV_CHUNKS``.  Pass ``return_intermediates=True`` to also allocate
    the returned attention/residual/FFN buffers.
    """
    ensure_brun_session()
    device = x.device
    if kv_chunks <= 0:
        raise ValueError(f"kv_chunks must be positive, got {kv_chunks}")
    from .arena import h3_activation_arena

    act_arena = h3_activation_arena() if device.type == "axera" else None

    def _ws_empty(shape, dtype):
        if act_arena is not None:
            return act_arena.alloc_tensor(shape, dtype)
        return torch.empty(shape, dtype=dtype, device=device)

    output = _ws_empty(x.shape, x.dtype)
    # The returned intermediates are never read by a streaming kernel; the
    # run only copies per-chunk scratch into them for the caller.  Allocate
    # them only on request, and leave unstreamed padding rows undefined: the
    # block contract is that a dynamic-bounds caller slices the valid prefix.
    if return_intermediates:
        attention_output = torch.empty_like(x)
        residual_workspace = torch.empty_like(x)
        ffn_workspace = torch.empty((token_count, ffn_size), dtype=x.dtype, device=device)
    else:
        attention_output = None
        residual_workspace = None
        ffn_workspace = None
    # The per-chunk position ids are identical for every 512-row chunk
    # (local 0..511 broadcast over the lane axis), so build them once.
    # Materializing the broadcast on the host: torch_axera's contiguous()
    # lowers expand views to a copy_ it does not implement.
    position_ids = (
        torch.arange(QUERY_GROUP_TILE, dtype=torch.int32)
        .reshape(QUERY_GROUP_TILE, 1)
        .expand(QUERY_GROUP_TILE, POSITION_LANES)
        .contiguous()
        .to(device)
    )
    # Gather every token's RoPE rows once. A per-chunk gather costs ~100 ms
    # on AXERA, so the 75 gathers dominated the qkv host phase; full chunks
    # below are then contiguous views into this buffer. torch_axera has no
    # advanced-indexing kernel (the device copy_ it lowers to only supports
    # int32/fp16/bf16/int8/uint8), so this one-shot gather runs on the host
    # and uploads the result once per request context.
    if use_rope:
        rope_host = cos_sin_cache.detach().cpu()[rope_positions.detach().cpu()]
        if act_arena is not None:
            rope_rows = act_arena.alloc_tensor(rope_host.shape, rope_host.dtype)
            rope_rows.copy_(rope_host)
        else:
            rope_rows = rope_host.to(cos_sin_cache.device)
    else:
        rope_rows = None
    # One K/V workspace and one set of attention/MLP scratch buffers per
    # block, reused across segments and query chunks. Every element these
    # kernels later read is written first, so none of them needs zero fill.
    k_workspace = _ws_empty(
        (
            core_num,
            workspace_heads,
            kv_chunks * QUERY_GROUP_TILE,
            HEAD_DIM,
        ),
        x.dtype,
    )
    v_workspace = _ws_empty(k_workspace.shape, k_workspace.dtype)
    chunk_attention_workspace = _ws_empty(
        (core_num, QUERY_GROUP_TILE, workspace_heads, HEAD_DIM),
        x.dtype,
    )
    chunk_residual = _ws_empty((QUERY_GROUP_TILE, hidden_size), x.dtype)
    chunk_ffn = _ws_empty((QUERY_GROUP_TILE, ffn_size), x.dtype)
    chunk_attention_output = _ws_empty((QUERY_GROUP_TILE, hidden_size), x.dtype)
    chunk_output = _ws_empty((QUERY_GROUP_TILE, hidden_size), x.dtype)
    # Partial chunks are the only allocation in the launch loop; process
    # segments sequentially so one padded tail set can serve every chunk.
    # Pre-fill padding once at init so per-block launches avoid repeating
    # full-buffer fills when chunk_length stays constant across all blocks.
    tail_x = _ws_empty((QUERY_GROUP_TILE, hidden_size), x.dtype)
    tail_x.fill_(1.0)
    tail_indices = _ws_empty((QUERY_GROUP_TILE,), torch.uint32)
    tail_rope = (
        _ws_empty(
            (QUERY_GROUP_TILE, cos_sin_cache.shape[1]),
            cos_sin_cache.dtype,
        )
        if use_rope
        else None
    )
    if tail_rope is not None:
        tail_rope.zero_()

    segment_plans = []
    for segment_start, segment_end in zip(stream_bounds[:-1], stream_bounds[1:]):
        segment_length = segment_end - segment_start
        segment_chunks_count = (segment_length + QUERY_GROUP_TILE - 1) // QUERY_GROUP_TILE
        if segment_chunks_count > kv_chunks:
            raise ValueError(
                f"packed segment of {segment_length} tokens needs "
                f"{segment_chunks_count} K/V chunks, exceeding the compiled "
                f"capacity of {kv_chunks} chunks "
                f"({kv_chunks * QUERY_GROUP_TILE} tokens); "
                f"raise the K/V chunk capacity and recompile"
            )
        range_stop_value = (segment_chunks_count - 1) * QUERY_GROUP_TILE
        segment_plans.append(
            (
                segment_start,
                segment_end,
                segment_chunks_count,
                segment_length,
                range_stop_value,
            )
        )

    # Controls are context-invariant, so pack all rows into two uploads
    # instead of five singleton uploads per segment. Row slices remain
    # contiguous because both backing tensors are C-contiguous.
    int32_controls = torch.tensor(
        [[range_stop, QUERY_GROUP_TILE, segment_length] for _, _, _, segment_length, range_stop in segment_plans],
        dtype=torch.int32,
        device=device,
    )
    uint32_controls = torch.tensor(
        [[0, range_stop] for _, _, _, _, range_stop in segment_plans],
        dtype=torch.uint32,
        device=device,
    )

    segments = []
    for (
        segment_start,
        segment_end,
        segment_chunks_count,
        _segment_length,
        _range_stop_value,
    ) in segment_plans:
        # Batched per-chunk Q buffer: one allocation per segment instead of
        # one per chunk. The views below persist until finalization, so the
        # storage must outlive the qkv loop. Because a context is reused across
        # runs, every segment's Q buffers live for the whole context lifetime;
        # peak memory therefore scales with the total chunk count across all
        # segments, not with one segment.
        q_chunks = torch.empty(
            (
                segment_chunks_count,
                core_num,
                QUERY_GROUP_TILE,
                workspace_heads,
                HEAD_DIM,
            ),
            dtype=x.dtype,
            device=device,
        )
        # One H2D upload of all chunk offsets; each launch slices one row.
        chunk_offsets = torch.tensor(
            list(
                range(
                    0,
                    segment_chunks_count * QUERY_GROUP_TILE,
                    QUERY_GROUP_TILE,
                )
            ),
            dtype=torch.uint32,
            device=device,
        )
        segments.append(
            {
                "start": segment_start,
                "end": segment_end,
                "chunks_count": segment_chunks_count,
                "q_chunks": q_chunks,
                "chunk_offsets": chunk_offsets,
            }
        )

    return MinimaxH3DitStreamContext(
        output=output,
        attention_output=attention_output,
        residual_workspace=residual_workspace,
        ffn_workspace=ffn_workspace,
        k_workspace=k_workspace,
        v_workspace=v_workspace,
        chunk_attention_workspace=chunk_attention_workspace,
        chunk_residual=chunk_residual,
        chunk_ffn=chunk_ffn,
        chunk_attention_output=chunk_attention_output,
        chunk_output=chunk_output,
        tail_x=tail_x,
        tail_indices=tail_indices,
        tail_rope=tail_rope,
        position_ids=position_ids,
        rope_rows=rope_rows,
        int32_controls=int32_controls,
        uint32_controls=uint32_controls,
        segments=segments,
        token_count=token_count,
        hidden_size=hidden_size,
        core_num=core_num,
        ffn_size=ffn_size,
        stream_bounds=tuple(stream_bounds),
        kv_chunks=kv_chunks,
        use_rope=use_rope,
    )


def _run_dit_block_dense_stream(
    *,
    x,
    adaln_input,
    combined_indices_runtime,
    plan_rows,
    norm1_weight,
    norm2_weight,
    shift_msa,
    scale_msa,
    gate_msa,
    shift_mlp,
    scale_mlp,
    gate_mlp,
    use_precomputed_adaln,
    adaln_weight,
    adaln_bias,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    out_weight,
    fc1_weight,
    fc2_weight,
    qkv_scale,
    qkv_scale2,
    out_scale,
    out_scale2,
    fc1_scale,
    fc1_scale2,
    fc2_scale,
    fc2_scale2,
    qkv_lora,
    out_lora,
    fc1_lora,
    fc2_lora,
    bounds,
    valid_len,
    rope_positions,
    cos_sin_cache,
    use_rope,
    core_num,
    token_count,
    hidden_size,
    ffn_size,
    return_intermediates,
    stream_ctx,
    kv_chunks,
    assume_contiguous,
    _init_only,
):
    """Fixed-512-token streaming launches for one DiT block.

    Every kernel below has a fixed shape, so one compiled graph set serves
    every request length up to the compiled K/V capacity. The launch plan
    (segments, chunk count, runtime control rows) lives in the host context
    created by ``_init_dit_stream_context``; reusing one context across the
    blocks and steps of a denoise amortizes its init cost.
    """
    if not assume_contiguous:
        # The launch loop slices full chunks as contiguous row views, so a
        # strided caller input must be materialized once here.
        x = x.contiguous()
    if valid_len is not None:
        # Static host bounds with a separate valid length: chunk only the
        # valid prefix and ignore the physical padding tail.
        if len(bounds) != 2:
            raise ValueError(
                "valid_len is only supported for single-sequence packing; got " f"cu_seqlens bounds {bounds}"
            )
        if not 0 < valid_len <= token_count:
            raise ValueError(f"valid_len must be in (0, {token_count}], got {valid_len}")
        stream_bounds = (0, int(valid_len))
    else:
        stream_bounds = tuple(bounds)
    workspace_heads = (HEAD_CNT + core_num - 1) // core_num
    if stream_ctx is None:
        stream_ctx = _init_dit_stream_context(
            x=x,
            stream_bounds=stream_bounds,
            workspace_heads=workspace_heads,
            # Some torch_axera builds lack on-device integer casts (notably
            # int32->int64), so route the once-per-request positions cast
            # through the host; the 162 KB round trip is noise at init time.
            rope_positions=(
                rope_positions.detach().cpu().to(torch.int64).to(cos_sin_cache.device) if use_rope else None
            ),
            cos_sin_cache=cos_sin_cache,
            ffn_size=ffn_size,
            hidden_size=hidden_size,
            core_num=core_num,
            token_count=token_count,
            use_rope=use_rope,
            return_intermediates=return_intermediates,
            kv_chunks=kv_chunks,
        )
        if _init_only:
            return stream_ctx
    _validate_dit_stream_context(
        stream_ctx,
        x=x,
        core_num=core_num,
        ffn_size=ffn_size,
        stream_bounds=stream_bounds,
        kv_chunks=kv_chunks,
        use_rope=use_rope,
    )
    if return_intermediates and stream_ctx.attention_output is None:
        raise ValueError(
            "stream_ctx was initialized without return_intermediates=True; "
            "recreate it with init_minimax_h3_dit_stream(..., "
            "return_intermediates=True)"
        )
    ensure_brun_session()
    output = stream_ctx.output
    attention_output = stream_ctx.attention_output
    residual_workspace = stream_ctx.residual_workspace
    ffn_workspace = stream_ctx.ffn_workspace
    position_ids = stream_ctx.position_ids
    rope_rows = stream_ctx.rope_rows
    k_workspace = stream_ctx.k_workspace
    v_workspace = stream_ctx.v_workspace
    chunk_attention_workspace = stream_ctx.chunk_attention_workspace
    chunk_residual = stream_ctx.chunk_residual
    chunk_ffn = stream_ctx.chunk_ffn
    chunk_attention_output = stream_ctx.chunk_attention_output
    chunk_output = stream_ctx.chunk_output
    if not use_precomputed_adaln:
        # _project_adaln writes every (parameter, modality, hidden) element.
        # The workspace is parameter-major, so unbind(0) yields the six
        # contiguous parameter tensors without further copies.
        adaln_workspace = torch.empty(
            (
                ADALN_PARAMETER_COUNT,
                adaln_input.shape[0],
                ADALN_MODALITY_COUNT,
                hidden_size,
            ),
            dtype=x.dtype,
            device=x.device,
        )
        minimax_h3_dit_stream_adaln_kernel[core_num](
            adaln_input,
            adaln_weight,
            adaln_bias,
            adaln_workspace,
        )
        adaln_params = tuple(parameter.reshape(plan_rows, hidden_size) for parameter in adaln_workspace.unbind(0))
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = adaln_params

    attention_builder = minimax_h3_dit_stream_attention_kernel
    mlp_builder = minimax_h3_dit_stream_mlp_kernel
    mlp_args = (*(fc1_lora or (None, None)), *(fc2_lora or (None, None)))
    if (
        os.environ.get("MINIMAX_H3_DENSE_29604") == "1"
        and stream_bounds == (0, 29604)
        and tuple(x.shape) == (29604, 5376)
        and core_num == 4
        and kv_chunks == 60
        and use_rope
        and not return_intermediates
        and all(pair is not None for pair in (qkv_lora, out_lora, fc1_lora, fc2_lora))
        and (qkv_lora[0].shape[0], out_lora[0].shape[0], fc1_lora[0].shape[0], fc2_lora[0].shape[0])
        == (384, 128, 128, 128)
        and all(w.dtype == torch.float8_e4m3fn for w in (qkv_weight, out_weight, fc1_weight, fc2_weight))
        and all(t is None for t in (qkv_scale2, out_scale2, fc1_scale2, fc2_scale2))
        and all(
            t is not None and t.dtype == torch.bfloat16 and tuple(t.shape) == shape
            for t, shape in (
                (qkv_scale, (21504, 42)),
                (out_scale, (5376, 56)),
                (fc1_scale, (224, 42)),
                (fc2_scale, (42, 112)),
            )
        )
    ):
        from .lowres_attention import attention_29604
        from ax_kernels.minimax_h3.dit_stream import minimax_h3_dit_stream_mlp_kernel as onchip_mlp

        attention_builder = attention_29604
        mlp_builder = onchip_mlp
        attention_builder.cache_path = minimax_h3_dit_stream_attention_kernel.cache_path
        attention_builder.run_mode = minimax_h3_dit_stream_attention_kernel.run_mode
        mlp_builder.cache_path = minimax_h3_dit_stream_mlp_kernel.cache_path
        mlp_builder.run_mode = minimax_h3_dit_stream_mlp_kernel.run_mode
        # The packed B matrices include the LoRA scale. The on-chip MLP ABI
        # needs a scalar for each branch and can skip publishing its FFN buffer.
        if stream_ctx.unit_lora_scale is None:
            stream_ctx.unit_lora_scale = torch.tensor([1.0], dtype=torch.float32, device=x.device)
        unit = stream_ctx.unit_lora_scale
        mlp_args = (False, *fc1_lora, unit, *fc2_lora, unit)

    stream_timing = (
        {"qkv": [], "attention": [], "mlp": [], "qkv_phase": 0.0, "qkv_prep": 0.0}
        if os.environ.get("MINIMAX_H3_TIME_STREAM") == "1"
        else None
    )
    for segment_index, segment in enumerate(stream_ctx.segments):
        segment_chunks: list[dict] = []
        segment_start = segment["start"]
        segment_end = segment["end"]
        q_chunks = segment["q_chunks"]
        chunk_offsets = segment["chunk_offsets"]
        int32_row = stream_ctx.int32_controls[segment_index]
        uint32_row = stream_ctx.uint32_controls[segment_index]
        range_stop = int32_row[0:1]
        range_step = int32_row[1:2]
        segment_valid_len = int32_row[2:3]
        segment_offset = uint32_row[0:1]
        tail_offset = uint32_row[1:2]
        if stream_timing is not None:
            _qkv_phase_t0 = time.perf_counter()
        for chunk_index, chunk_start in enumerate(range(segment_start, segment_end, QUERY_GROUP_TILE)):
            if stream_timing is not None:
                _qkv_prep_t0 = time.perf_counter()
            chunk_length = min(QUERY_GROUP_TILE, segment_end - chunk_start)
            if chunk_length == QUERY_GROUP_TILE:
                # A full chunk is a contiguous row range of the caller's
                # tensors, so pass the views directly instead of copying
                # 5.5 MB per chunk.
                x_chunk = x[chunk_start : chunk_start + QUERY_GROUP_TILE]
                index_chunk = combined_indices_runtime[chunk_start : chunk_start + QUERY_GROUP_TILE]
            else:
                # Only the final partial chunk needs a padded copy. RMSNorm(0)
                # is undefined, so the padding rows get a finite filler.
                # tail_x is pre-filled with 1.0 at context init; only refill when
                # a subsequent segment shrinks chunk_length below the prior write.
                x_chunk = stream_ctx.tail_x
                if chunk_length < stream_ctx.tail_valid_len:
                    x_chunk.fill_(1.0)
                x_chunk[:chunk_length] = x[chunk_start : chunk_start + chunk_length]
                stream_ctx.tail_valid_len = chunk_length
                # torch_axera has no uint32 device zero/slice-copy kernel,
                # so build the padded index chunk on the host once per
                # segment (2 KB upload); later blocks and steps reuse it.
                index_chunk = segment.get("tail_indices")
                if index_chunk is None:
                    index_chunk = torch.tensor(
                        combined_indices_runtime[chunk_start : chunk_start + chunk_length].detach().cpu().tolist()
                        + [0] * (QUERY_GROUP_TILE - chunk_length),
                        dtype=torch.uint32,
                        device=x.device,
                    )
                    segment["tail_indices"] = index_chunk
            if use_rope:
                if chunk_length == QUERY_GROUP_TILE:
                    # A full chunk is a contiguous row range of the gathered
                    # RoPE rows, so pass the view directly.
                    rope_chunk = rope_rows[chunk_start : chunk_start + QUERY_GROUP_TILE]
                else:
                    # Only the final partial chunk needs a padded copy.
                    rope_chunk = stream_ctx.tail_rope
                    if chunk_length < stream_ctx.tail_rope_valid_len:
                        rope_chunk.zero_()
                    rope_chunk[:chunk_length] = rope_rows[chunk_start : chunk_start + chunk_length]
                    stream_ctx.tail_rope_valid_len = chunk_length
            else:
                rope_chunk = None
            # The RoPE rows above are already gathered for this chunk; the
            # kernel only needs local 0..511 indices into those rows.
            q_chunk = q_chunks[chunk_index]
            # Offsets are relative to this segment's workspace so every
            # segment reuses rows [0, segment_chunks_count * 512) and the
            # capacity guard above stays per segment.
            chunk_offset = chunk_offsets[chunk_index : chunk_index + 1]
            if stream_timing is not None:
                stream_timing["qkv_prep"] += time.perf_counter() - _qkv_prep_t0
                _qkv_t0 = time.perf_counter()
            minimax_h3_dit_stream_qkv_kernel[core_num](
                x_chunk,
                index_chunk,
                norm1_weight,
                shift_msa,
                scale_msa,
                qkv_weight,
                q_norm_weight,
                k_norm_weight,
                rope_chunk,
                position_ids,
                qkv_scale,
                qkv_scale2,
                q_chunk,
                k_workspace,
                v_workspace,
                chunk_offset,
                use_rope,
                None if qkv_lora is None else qkv_lora[0],
                None if qkv_lora is None else qkv_lora[1],
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["qkv"].append(time.perf_counter() - _qkv_t0)
            segment_chunks.append(
                {
                    "start": chunk_start,
                    "length": chunk_length,
                    "x": x_chunk,
                    "indices": index_chunk,
                    "q": q_chunk,
                    "full": chunk_length == QUERY_GROUP_TILE,
                }
            )
        if stream_timing is not None:
            ax.synchronize_stream()
            stream_timing["qkv_phase"] += time.perf_counter() - _qkv_phase_t0
        for query_chunk in segment_chunks:
            if stream_timing is not None:
                _attention_t0 = time.perf_counter()
            chunk_full = query_chunk["full"]
            chunk_start = query_chunk["start"]
            chunk_length = query_chunk["length"]
            output_slice = slice(chunk_start, chunk_start + chunk_length)
            if chunk_full and return_intermediates:
                attention_residual = residual_workspace[output_slice]
                attention_target = attention_output[output_slice]
            else:
                attention_residual = chunk_residual
                attention_target = chunk_attention_output
            attention_builder[core_num](
                query_chunk["q"],
                k_workspace,
                v_workspace,
                range_stop,
                range_step,
                segment_offset,
                segment_valid_len,
                tail_offset,
                query_chunk["x"],
                query_chunk["indices"],
                gate_msa,
                out_weight,
                out_scale,
                out_scale2,
                chunk_attention_workspace,
                attention_residual,
                attention_target,
                None if out_lora is None else out_lora[0],
                None if out_lora is None else out_lora[1],
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["attention"].append(time.perf_counter() - _attention_t0)

            if stream_timing is not None:
                _mlp_t0 = time.perf_counter()
            if chunk_full and return_intermediates:
                mlp_residual = attention_residual
                ffn_target = ffn_workspace[output_slice]
            else:
                mlp_residual = chunk_residual
                ffn_target = chunk_ffn
            mlp_builder[core_num](
                mlp_residual,
                query_chunk["indices"],
                norm2_weight,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                fc1_weight,
                fc2_weight,
                fc1_scale,
                fc1_scale2,
                fc2_scale,
                fc2_scale2,
                ffn_target,
                output[chunk_start : chunk_start + QUERY_GROUP_TILE] if chunk_full else chunk_output,
                *mlp_args,
            )
            if stream_timing is not None:
                ax.synchronize_stream()
                stream_timing["mlp"].append(time.perf_counter() - _mlp_t0)
            if not chunk_full:
                output[output_slice] = chunk_output[:chunk_length]
                if return_intermediates:
                    attention_output[output_slice] = chunk_attention_output[:chunk_length]
                    residual_workspace[output_slice] = chunk_residual[:chunk_length]
                    ffn_workspace[output_slice] = chunk_ffn[:chunk_length]

    if stream_timing is not None:
        for kernel_name in ("qkv", "attention", "mlp"):
            samples = stream_timing[kernel_name]
            if samples:
                print(
                    f"kernel_timing {kernel_name}: n={len(samples)} "
                    f"min={min(samples) * 1000:.3f}ms "
                    f"avg={sum(samples) / len(samples) * 1000:.3f}ms "
                    f"max={max(samples) * 1000:.3f}ms "
                    f"total={sum(samples):.6f}s"
                )
        print(
            "stream_timing: "
            f"qkv_phase={stream_timing['qkv_phase']:.6f}s "
            f"qkv_prep={stream_timing['qkv_prep']:.6f}s "
            f"attention_phase={sum(stream_timing['attention']):.6f}s "
            f"mlp_phase={sum(stream_timing['mlp']):.6f}s"
        )

    if return_intermediates:
        return output, attention_output, residual_workspace, ffn_workspace
    return output


def run_minimax_h3_dit_block(
    x: torch.Tensor,
    adaln_input: torch.Tensor,
    combined_indices: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    fc1_scale: torch.Tensor | None = None,
    fc1_scale2: torch.Tensor | None = None,
    fc2_scale: torch.Tensor | None = None,
    fc2_scale2: torch.Tensor | None = None,
    qkv_scale: torch.Tensor | None = None,
    qkv_scale2: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_scale2: torch.Tensor | None = None,
    adaln_scale: torch.Tensor | None = None,
    adaln_scale2: torch.Tensor | None = None,
    qkv_lora: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_lora: tuple[torch.Tensor, torch.Tensor] | None = None,
    fc1_lora: tuple[torch.Tensor, torch.Tensor] | None = None,
    fc2_lora: tuple[torch.Tensor, torch.Tensor] | None = None,
    cu_seqlens: torch.Tensor | Sequence[int],
    cu_seqlens_host: Sequence[int] | None = None,
    max_seqlen: int | None = None,
    rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    adaln_weight: torch.Tensor | None = None,
    adaln_bias: torch.Tensor | None = None,
    adaln_params: tuple[torch.Tensor, ...] | None = None,
    core_num: int = 4,
    ulysses_active: bool = False,
    ring_active: bool = False,
    return_intermediates: bool = False,
    attention_impl: str = "dense",
    valid_len: int | None = None,
    stream_ctx: "MinimaxH3DitStreamContext | None" = None,
    kv_chunks: int = MAX_KV_CHUNKS,
    assume_contiguous: bool = False,
    _init_only: bool = False,
):
    """Launch the complete MiniMaxH3DiTBlock forward path.

    Activations and non-attention weights are BF16. QKV and output projection
    weights may independently be BF16, MXFP8 with E8M0 block scales, or FP8
    with BF16 128-channel block scales.

    ``attention_impl="dense"`` launches the monolithic fused block kernel (one
    compiled graph per packed sequence length). ``attention_impl=
    "dense_stream"`` launches the fixed-512-token streaming kernels instead:
    one set of compiled graphs serves every request length up to the compiled
    K/V capacity (``kv_chunks`` x 512 tokens per packed segment), and the
    optional turbo-LoRA bypass threads through both paths identically. Pass a
    context from :func:`init_minimax_h3_dit_stream` as ``stream_ctx`` to skip
    the untimed init phase (workspace allocation, RoPE gather, chunk plan);
    one context is weight-agnostic and reusable across all blocks and steps
    of a denoise. ``valid_len`` chunks only the valid prefix of a padded
    single-sequence input on the streaming path.

    The four optional ``*_lora`` pairs carry the runtime turbo-LoRA bypass:
    BF16 ``(A, B)`` adapters whose low-rank delta joins every projection result
    post-dequant (``out += (x @ A.T) @ B.T``), reproducing the ComfyUI
    quantize-then-merge ordering that merge-then-requantize destroys. ``B``
    must already carry ``alpha / rank`` (the packer folds it in).

    `adaln_params` follows the source cache order: shift/scale/gate for attention,
    then shift/scale/gate for the MLP. When it is absent, `adaln_weight` and
    `adaln_bias` project the already-SiLU-activated `adaln_input` at runtime.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"x must be BF16 [T, hidden], got shape={tuple(x.shape)}, dtype={x.dtype}")
    if adaln_input.ndim != 2 or adaln_input.dtype != torch.bfloat16:
        raise ValueError(
            "adaln_input must be the BF16 [M, time_dim] SiLU output, got "
            f"shape={tuple(adaln_input.shape)}, dtype={adaln_input.dtype}"
        )
    if core_num <= 0 or core_num > HEAD_CNT:
        raise ValueError(f"core_num must be between 1 and MiniMax H3's {HEAD_CNT} heads, got {core_num}")
    if ulysses_active or ring_active:
        raise NotImplementedError("this DSL kernel requires Ulysses and Ring parallelism to be disabled")
    if attention_impl not in ("dense", "dense_stream"):
        raise ValueError(f"attention_impl must be 'dense' or 'dense_stream', got {attention_impl!r}")
    if _init_only and attention_impl != "dense_stream":
        raise ValueError("init_minimax_h3_dit_stream requires the dense_stream path")
    if stream_ctx is not None and attention_impl != "dense_stream":
        raise ValueError("stream_ctx is only supported by the dense_stream path")

    token_count, hidden_size = x.shape
    if token_count <= 0:
        raise ValueError("x must contain at least one packed token")
    if hidden_size % core_num:
        raise ValueError(f"hidden size {hidden_size} must be divisible by core_num {core_num}")
    _require_bf16("norm1_weight", norm1_weight, (hidden_size,))
    _require_bf16("norm2_weight", norm2_weight, (hidden_size,))
    for name, weight, scale, scale2, logical_k in (
        ("qkv", qkv_weight, qkv_scale, qkv_scale2, hidden_size),
        ("out", out_weight, out_scale, out_scale2, HEAD_CNT * HEAD_DIM),
    ):
        packed = _is_nvfp4_weight(weight)
        expected = (weight.shape[0], logical_k // 16)
        if tuple(weight.shape) != (
            weight.shape[0],
            logical_k // (_nvfp4_storage_factor(weight) if packed else 1),
        ):
            raise ValueError(f"{name}_weight has an invalid packed input dimension")
        if packed and (
            not _is_fp8_scale(scale)
            or tuple(scale.shape) != expected
            or scale2 is None
            or scale2.dtype != torch.float32
            or scale2.numel() != 1
        ):
            raise ValueError(f"NVFP4 {name} weights require FP8 {name}_scale {expected} and scalar FP32 {name}_scale2")
        if not packed:
            if scale2 is not None:
                raise ValueError(f"{name}_scale2 requires NVFP4_X2 weights")
            _validate_runtime_projection_weight(
                f"{name}_weight",
                weight,
                scale,
                (weight.shape[0], logical_k),
            )
    _require_bf16("q_norm_weight", q_norm_weight, (HEAD_DIM,))
    _require_bf16("k_norm_weight", k_norm_weight, (HEAD_DIM,))
    if fc1_weight.ndim != 2 or fc2_weight.ndim != 2:
        raise ValueError("fc1_weight and fc2_weight must be 2-D [OC, IC]")
    if fc1_weight.shape[0] % 2:
        raise ValueError("fc1_weight must have shape [2 * ffn_hidden, K]")
    fc1_fp4 = _is_nvfp4_weight(fc1_weight)
    fc2_fp4 = _is_nvfp4_weight(fc2_weight)
    fc1_mxfp8 = _is_mxfp8_candidate(fc1_weight, fc1_scale)
    fc2_mxfp8 = _is_mxfp8_candidate(fc2_weight, fc2_scale)
    fc1_block_fp8 = _is_block_fp8_candidate(fc1_weight, fc1_scale)
    fc2_block_fp8 = _is_block_fp8_candidate(fc2_weight, fc2_scale)
    ffn_size = fc1_weight.shape[0] // 2
    if tuple(fc1_weight.shape) != (
        2 * ffn_size,
        hidden_size // (_nvfp4_storage_factor(fc1_weight) if fc1_fp4 else 1),
    ):
        raise ValueError("fc1_weight shape does not match hidden size")
    if tuple(fc2_weight.shape) != (
        hidden_size,
        ffn_size // (_nvfp4_storage_factor(fc2_weight) if fc2_fp4 else 1),
    ):
        raise ValueError("fc2_weight shape does not match FFN size")
    for name, packed, mxfp8, block_fp8, weight, scale, scale2, logical_k in (
        (
            "fc1",
            fc1_fp4,
            fc1_mxfp8,
            fc1_block_fp8,
            fc1_weight,
            fc1_scale,
            fc1_scale2,
            hidden_size,
        ),
        (
            "fc2",
            fc2_fp4,
            fc2_mxfp8,
            fc2_block_fp8,
            fc2_weight,
            fc2_scale,
            fc2_scale2,
            ffn_size,
        ),
    ):
        if packed:
            expected = (weight.shape[0], logical_k // 16)
            if not _is_fp8_scale(scale) or tuple(scale.shape) != expected:
                raise ValueError(f"{name}_scale must be FP8 E4M3 with shape {expected}")
            if scale2 is None or scale2.numel() != 1 or scale2.dtype != torch.float32:
                raise ValueError(f"{name}_scale2 must be a per-tensor FP32 scalar")
        elif mxfp8:
            if scale is None:
                raise ValueError(f"MXFP8 {name} weights require {name}_scale")
            if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"MXFP8 {name}_weight must use FP8 E4M3 or E5M2")
            if logical_k % 32:
                raise ValueError(f"MXFP8 {name}_weight input width must be divisible by 32")
            expected = (weight.shape[0], logical_k // 32)
            if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != expected:
                raise ValueError(f"MXFP8 {name}_scale must be E8M0 with shape {expected}")
            if scale2 is not None:
                raise ValueError(f"MXFP8 {name} weights do not use {name}_scale2")
            if name == "fc2" and ffn_size % (core_num * 32):
                raise ValueError(f"MXFP8 fc2 FFN size must keep each {core_num}-core reduction shard divisible by 32")
        elif block_fp8:
            if scale is None:
                raise ValueError(f"FP8 {name} weights require {name}_scale")
            if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"FP8 {name}_weight must use FP8 E4M3 or E5M2")
            if weight.shape[0] % 128 or logical_k % 128:
                raise ValueError(f"FP8 {name}_weight output and input widths must be divisible by 128")
            expected = (weight.shape[0] // 128, logical_k // 128)
            if scale.dtype != torch.bfloat16 or tuple(scale.shape) != expected:
                raise ValueError(f"FP8 {name}_scale must be BF16 with 128x128-block shape {expected}")
            if scale2 is not None:
                raise ValueError(f"FP8 {name} weights do not use {name}_scale2")
            if ffn_size % (core_num * 128):
                raise ValueError(f"FP8 {name} FFN size must keep each {core_num}-core reduction shard divisible by 128")
            if name == "fc2" and hidden_size % 128:
                raise ValueError("FP8 fc2 hidden size must be divisible by 128")
            if name == "fc2" and hidden_size // 128 < core_num:
                raise ValueError("FP8 fc2 hidden size must provide at least one " "128-channel block per core")
        elif _is_fp8_payload(weight):
            if scale is None:
                raise ValueError(f"FP8/MXFP8 {name} weights require {name}_scale")
            raise ValueError(f"MXFP8 {name} weights require an E8M0 or BF16 block scale")
        elif weight.dtype != torch.bfloat16:
            raise ValueError(f"{name}_weight must be BF16, NVFP4_X2, MXFP8, or FP8")
        elif scale is not None or scale2 is not None:
            raise ValueError(f"{name} scales require NVFP4_X2 weights")
    qkv_lora = _validate_runtime_lora_pair("qkv", qkv_lora, qkv_weight, hidden_size)
    out_lora = _validate_runtime_lora_pair("out", out_lora, out_weight, HEAD_CNT * HEAD_DIM)
    fc1_lora = _validate_runtime_lora_pair("fc1", fc1_lora, fc1_weight, hidden_size)
    fc2_lora = _validate_runtime_lora_pair("fc2", fc2_lora, fc2_weight, ffn_size)
    if adaln_weight is not None:
        adaln_fp4 = _is_nvfp4_weight(adaln_weight)
        adaln_k = adaln_input.shape[1]
        expected_adaln_scale = (adaln_weight.shape[0], adaln_k // 16)
        if adaln_fp4:
            if tuple(adaln_weight.shape) != (
                ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size,
                adaln_k // 2,
            ):
                raise ValueError("adaln_weight has an invalid NVFP4 packed input dimension")
            if (
                not _is_fp8_scale(adaln_scale)
                or tuple(adaln_scale.shape) != expected_adaln_scale
                or adaln_scale2 is None
                or adaln_scale2.dtype != torch.float32
                or adaln_scale2.numel() != 1
            ):
                raise ValueError(f"NVFP4 AdaLN weights require scale {expected_adaln_scale} and scalar FP32 scale2")
        else:
            _require_bf16(
                "adaln_weight",
                adaln_weight,
                (ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size, adaln_k),
            )
            if adaln_scale is not None or adaln_scale2 is not None:
                raise ValueError("AdaLN scales require NVFP4_X2 weights")
    elif adaln_scale is not None or adaln_scale2 is not None:
        raise ValueError("AdaLN scales require projected adaln_weight")
    if ffn_size % core_num:
        raise ValueError(f"FFN size {ffn_size} must be divisible by core_num {core_num}")

    if (
        combined_indices.ndim != 1
        or combined_indices.shape[0] != token_count
        or combined_indices.dtype not in (torch.int32, torch.int64, torch.uint32)
    ):
        raise ValueError(
            f"combined_indices must be INT32/INT64/UINT32 [{token_count}], got "
            f"shape={tuple(combined_indices.shape)}, dtype={combined_indices.dtype}"
        )
    plan_rows = adaln_input.shape[0] * ADALN_MODALITY_COUNT
    if combined_indices.dtype == torch.uint32:
        # Serving plans arrive pre-cast to the kernel's UINT32 runtime layout
        # (int64->uint32 has no axera device cast kernel); the denoise branch
        # range-checked the values when it built the plan on the host.
        combined_indices_runtime = combined_indices.contiguous()
    else:
        indices_i64 = combined_indices.to(torch.int64)
        if torch.any(indices_i64 < 0) or torch.any(indices_i64 >= plan_rows):
            raise ValueError(
                f"combined_indices values must be in [0, {plan_rows}), got "
                f"min={int(indices_i64.min())}, max={int(indices_i64.max())}"
            )
        combined_indices_runtime = indices_i64.to(torch.uint32).contiguous()

    use_precomputed_adaln = adaln_params is not None
    if use_precomputed_adaln:
        if len(adaln_params) != ADALN_PARAMETER_COUNT:
            raise ValueError(f"adaln_params must contain {ADALN_PARAMETER_COUNT} tensors")
        for index, parameter in enumerate(adaln_params):
            _require_bf16(f"adaln_params[{index}]", parameter, (plan_rows, hidden_size))
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = adaln_params
        adaln_weight_input = None
        adaln_bias_input = None
    else:
        if adaln_weight is None or adaln_bias is None:
            raise ValueError("adaln_weight and adaln_bias are required when adaln_params is absent")
        _require_bf16(
            "adaln_bias",
            adaln_bias,
            (ADALN_MODALITY_COUNT * ADALN_PARAMETER_COUNT * hidden_size,),
        )
        adaln_weight_input = adaln_weight
        adaln_bias_input = adaln_bias
        shift_msa = scale_msa = gate_msa = None
        shift_mlp = scale_mlp = gate_mlp = None

    host_bounds = cu_seqlens_host
    if host_bounds is None:
        host_bounds = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens
    bounds = _normalize_bounds(host_bounds, token_count)
    actual_max_seqlen = max(right - left for left, right in zip(bounds, bounds[1:]))
    if max_seqlen is not None and max_seqlen != actual_max_seqlen:
        raise ValueError(f"max_seqlen must equal the largest packed segment ({actual_max_seqlen}), got {max_seqlen}")

    use_rope = rope_cache is not None
    rope_positions = None
    if use_rope:
        cos_sin_cache, positions_1d = rope_cache
        if cos_sin_cache.ndim != 2 or positions_1d.ndim != 1 or positions_1d.shape[0] != token_count:
            raise ValueError("rope_cache must contain [max_position, rope_dim] and [T] positions")
    else:
        cos_sin_cache = None
        positions_1d = None

    if attention_impl == "dense_stream":
        return _run_dit_block_dense_stream(
            x=x,
            adaln_input=adaln_input,
            combined_indices_runtime=combined_indices_runtime,
            plan_rows=plan_rows,
            norm1_weight=norm1_weight,
            norm2_weight=norm2_weight,
            shift_msa=shift_msa,
            scale_msa=scale_msa,
            gate_msa=gate_msa,
            shift_mlp=shift_mlp,
            scale_mlp=scale_mlp,
            gate_mlp=gate_mlp,
            use_precomputed_adaln=use_precomputed_adaln,
            adaln_weight=adaln_weight,
            adaln_bias=adaln_bias,
            qkv_weight=qkv_weight,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            out_weight=out_weight,
            fc1_weight=fc1_weight,
            fc2_weight=fc2_weight,
            qkv_scale=qkv_scale,
            qkv_scale2=qkv_scale2,
            out_scale=out_scale,
            out_scale2=out_scale2,
            fc1_scale=fc1_scale,
            fc1_scale2=fc1_scale2,
            fc2_scale=fc2_scale,
            fc2_scale2=fc2_scale2,
            qkv_lora=qkv_lora,
            out_lora=out_lora,
            fc1_lora=fc1_lora,
            fc2_lora=fc2_lora,
            bounds=bounds,
            valid_len=valid_len,
            rope_positions=positions_1d,
            cos_sin_cache=cos_sin_cache,
            use_rope=use_rope,
            core_num=core_num,
            token_count=token_count,
            hidden_size=hidden_size,
            ffn_size=ffn_size,
            return_intermediates=return_intermediates,
            stream_ctx=stream_ctx,
            kv_chunks=kv_chunks,
            assume_contiguous=assume_contiguous,
            _init_only=_init_only,
        )

    # repeat (not expand+contiguous): materializing a stride-0 expanded
    # view routes through copy_, which rejects overlapping sources on the
    # axera device; repeat is a registered device op.
    positions = positions_1d.to(torch.int32).reshape(token_count, 1).repeat(1, POSITION_LANES)
    if not use_rope:
        positions = torch.zeros((token_count, POSITION_LANES), dtype=torch.int32, device=x.device)

    workspace_heads = (HEAD_CNT + core_num - 1) // core_num
    kv_workspace_shape = (core_num, workspace_heads, token_count, HEAD_DIM)
    # Large workspaces are fully written before any read inside the kernel, so
    # empty() suffices: zero-filling ~7 GB per block here measured as ~4.2 s of
    # serialized per-block time on AX8860 e2e (trace_e2e_a0b0, 2026-11-16).
    k_workspace = torch.empty(kv_workspace_shape, dtype=x.dtype, device=x.device)
    v_workspace = torch.empty_like(k_workspace)
    attention_workspace = torch.empty(
        (core_num, token_count, workspace_heads, HEAD_DIM),
        dtype=x.dtype,
        device=x.device,
    )
    # Both attention paths stage projected Q during their K/V projection sweep.
    q_workspace = torch.empty_like(attention_workspace)
    k_mean_workspace = None
    k_variance_workspace = None
    k_second_workspace = None
    k_summary_workspace = None
    v_summary_workspace = None
    adaln_workspace = torch.zeros(
        (
            adaln_input.shape[0],
            ADALN_MODALITY_COUNT,
            ADALN_PARAMETER_COUNT,
            hidden_size,
        ),
        dtype=x.dtype,
        device=x.device,
    )
    residual_workspace = torch.empty_like(x)
    attention_output = torch.empty_like(x)
    mlp_workspace = torch.empty_like(x)
    ffn_workspace = torch.empty((token_count, ffn_size), dtype=x.dtype, device=x.device)
    output = torch.empty_like(x)

    ensure_brun_session()
    minimax_h3_dit_block_kernel[core_num](
        x,
        adaln_input,
        combined_indices_runtime,
        norm1_weight,
        norm2_weight,
        adaln_weight_input,
        adaln_bias_input,
        adaln_scale if not use_precomputed_adaln else None,
        adaln_scale2 if not use_precomputed_adaln else None,
        shift_msa,
        scale_msa,
        gate_msa,
        shift_mlp,
        scale_mlp,
        gate_mlp,
        qkv_weight,
        qkv_scale,
        qkv_scale2,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        out_weight,
        out_scale,
        out_scale2,
        fc1_weight,
        fc2_weight,
        fc1_scale,
        fc1_scale2,
        fc2_scale,
        fc2_scale2,
        None if qkv_lora is None else qkv_lora[0],
        None if qkv_lora is None else qkv_lora[1],
        None if out_lora is None else out_lora[0],
        None if out_lora is None else out_lora[1],
        None if fc1_lora is None else fc1_lora[0],
        None if fc1_lora is None else fc1_lora[1],
        None if fc2_lora is None else fc2_lora[0],
        None if fc2_lora is None else fc2_lora[1],
        adaln_workspace,
        residual_workspace,
        attention_output,
        mlp_workspace,
        ffn_workspace,
        k_workspace,
        v_workspace,
        attention_workspace,
        q_workspace,
        k_mean_workspace,
        k_variance_workspace,
        k_second_workspace,
        k_summary_workspace,
        v_summary_workspace,
        output,
        bounds,
        use_rope,
        use_precomputed_adaln,
        attention_impl,
    )
    if return_intermediates:
        return (
            output,
            attention_output,
            residual_workspace,
            ffn_workspace,
        )
    return output


def init_minimax_h3_dit_stream(*args, **kwargs):
    """Allocate the dense-streaming workspace and return the context.

    This is the untimed init phase.  The returned context owns the K/V
    workspace, per-segment Q buffers, attention/MLP scratch, gathered RoPE
    rows, runtime control tensors, and the output buffer; it is
    weight-agnostic, so one context serves every block of a forward pass and
    every step of a denoise with the same packed layout. Pass
    ``return_intermediates=True`` to also allocate the returned
    attention/residual/FFN buffers. Requires ``attention_impl="dense_stream"``
    (the default when called with the serving argument shape).
    """
    kwargs.setdefault("attention_impl", "dense_stream")
    return run_minimax_h3_dit_block(*args, **kwargs, _init_only=True)


def run_minimax_h3_final_layer(
    x: torch.Tensor,
    inverse_indices: torch.Tensor,
    norm_weight: torch.Tensor,
    video_weight: torch.Tensor,
    video_bias: torch.Tensor,
    audio_weight: torch.Tensor,
    audio_bias: torch.Tensor,
    *,
    adaln_input: torch.Tensor,
    adaln_weight: torch.Tensor | None = None,
    adaln_bias: torch.Tensor | None = None,
    adaln_params: tuple[torch.Tensor, ...] | None = None,
    core_num: int = 4,
    return_intermediates: bool = False,
):
    """Launch final RMSNorm/AdaLN and BF16 video/audio output projections."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    if adaln_input.ndim != 2 or adaln_input.dtype != torch.bfloat16:
        raise ValueError("adaln_input must be BF16 [M, time_dim]")
    if inverse_indices.ndim != 1 or inverse_indices.shape[0] != x.shape[0]:
        raise ValueError("inverse_indices must be [T]")
    if norm_weight.shape != (x.shape[1],) or norm_weight.dtype != torch.bfloat16:
        raise ValueError("norm_weight must be BF16 [hidden]")
    for name, weight, bias in (
        ("video", video_weight, video_bias),
        ("audio", audio_weight, audio_bias),
    ):
        if weight.ndim != 2 or weight.shape[1] != x.shape[1]:
            raise ValueError(f"{name}_weight must be [output, hidden]")
        if bias.shape != (weight.shape[0],):
            raise ValueError(f"{name}_bias shape mismatch")
        if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
            raise ValueError(f"{name} output parameters must be BF16")
    if core_num <= 0 or x.shape[1] % core_num:
        raise ValueError("core_num must divide hidden size")
    if video_weight.shape[0] % core_num or audio_weight.shape[0] % core_num:
        raise ValueError("core_num must divide both output widths")

    plan_rows = adaln_input.shape[0]
    use_precomputed = adaln_params is not None
    if use_precomputed:
        if len(adaln_params) != 2:
            raise ValueError("final adaln_params must contain shift and scale")
        shift, scale = adaln_params
        for name, parameter in (("shift", shift), ("scale", scale)):
            _require_bf16(name, parameter, (plan_rows, x.shape[1]))
        adaln_weight_input = adaln_bias_input = None
        shift_input, scale_input = shift, scale
    else:
        if adaln_weight is None or adaln_bias is None:
            raise ValueError("adaln_weight and adaln_bias are required")
        _require_bf16("adaln_weight", adaln_weight, (2 * x.shape[1], adaln_input.shape[1]))
        _require_bf16("adaln_bias", adaln_bias, (2 * x.shape[1],))
        adaln_weight_input, adaln_bias_input = adaln_weight, adaln_bias
        shift_input = scale_input = None

    output_dtype = torch.bfloat16
    video_output = torch.empty((x.shape[0], video_weight.shape[0]), dtype=output_dtype, device=x.device)
    audio_output = torch.empty((x.shape[0], audio_weight.shape[0]), dtype=output_dtype, device=x.device)
    final_adaln_workspace = torch.zeros((plan_rows, 2, x.shape[1]), dtype=x.dtype, device=x.device)
    ensure_brun_session()
    minimax_h3_final_layer_kernel[core_num](
        x,
        inverse_indices.to(torch.int32),
        adaln_input,
        norm_weight,
        adaln_weight_input,
        adaln_bias_input,
        shift_input,
        scale_input,
        final_adaln_workspace,
        video_weight,
        video_bias,
        audio_weight,
        audio_bias,
        video_output,
        audio_output,
        use_precomputed,
    )
    if return_intermediates:
        return video_output, audio_output, final_adaln_workspace
    return video_output, audio_output


def run_minimax_h3_final_layer_stream(
    x: torch.Tensor,
    inverse_indices: torch.Tensor,
    norm_weight: torch.Tensor,
    video_weight: torch.Tensor,
    video_bias: torch.Tensor,
    audio_weight: torch.Tensor,
    audio_bias: torch.Tensor,
    *,
    adaln_params: tuple[torch.Tensor, torch.Tensor],
    core_num: int = 4,
):
    """Launch the fixed-512 final-layer stream over a variable-length ``x``.

    Length-independent counterpart of :func:`run_minimax_h3_final_layer`
    using the dense-stream launch discipline: full chunks are passed as
    [512]-row views of the caller's buffers (the view base carries the chunk
    offset, like the stream MLP output), and only the ragged tail runs on
    host-padded scratch whose filler rows produce finite, write-only results
    that are never copied back. One compiled entry serves every request
    length; ``adaln_params`` must be the precomputed ``(shift, scale)`` pair
    (the in-kernel AdaLN projection mode is not part of the stream contract).
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    if inverse_indices.ndim != 1 or inverse_indices.shape[0] != x.shape[0]:
        raise ValueError("inverse_indices must be [T]")
    if inverse_indices.dtype != torch.int32:
        # Device int64->int32 casts have no axera kernel; this mirrors the
        # per-length wrapper, which also expects the pre-cast INT32 plan.
        inverse_indices = inverse_indices.to(torch.int32)
    if not x.is_contiguous():
        # Full chunks are launched as contiguous row views of ``x``.
        x = x.contiguous()
    if norm_weight.shape != (x.shape[1],) or norm_weight.dtype != torch.bfloat16:
        raise ValueError("norm_weight must be BF16 [hidden]")
    for name, weight, bias in (
        ("video", video_weight, video_bias),
        ("audio", audio_weight, audio_bias),
    ):
        if weight.ndim != 2 or weight.shape[1] != x.shape[1]:
            raise ValueError(f"{name}_weight must be [output, hidden]")
        if bias.shape != (weight.shape[0],):
            raise ValueError(f"{name}_bias shape mismatch")
        if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
            raise ValueError(f"{name} output parameters must be BF16")
    if core_num <= 0 or x.shape[1] % core_num:
        raise ValueError("core_num must divide hidden size")
    if video_weight.shape[0] % core_num or audio_weight.shape[0] % core_num:
        raise ValueError("core_num must divide both output widths")
    if len(adaln_params) != 2:
        raise ValueError("final adaln_params must contain shift and scale")
    shift, scale = adaln_params
    plan_rows = shift.shape[0]
    if plan_rows <= 0:
        raise ValueError("adaln_params must carry at least one timestep slot")
    for name, parameter in (("shift", shift), ("scale", scale)):
        _require_bf16(name, parameter, (plan_rows, x.shape[1]))

    device = x.device
    token_count = x.shape[0]
    hidden_size = x.shape[1]
    video_output = torch.empty((token_count, video_weight.shape[0]), dtype=torch.bfloat16, device=device)
    audio_output = torch.empty((token_count, audio_weight.shape[0]), dtype=torch.bfloat16, device=device)
    # Tail scratch is allocated per call: the final layer runs once per
    # denoise step, so a per-call ~5.5 MB scratch is noise next to the chunk
    # loop and no module-level cache can outlive its request.
    tail_x = torch.empty((QUERY_GROUP_TILE, hidden_size), dtype=torch.bfloat16, device=device)
    tail_video = torch.empty((QUERY_GROUP_TILE, video_weight.shape[0]), dtype=torch.bfloat16, device=device)
    tail_audio = torch.empty((QUERY_GROUP_TILE, audio_weight.shape[0]), dtype=torch.bfloat16, device=device)
    ensure_brun_session()
    for chunk_start in range(0, token_count, QUERY_GROUP_TILE):
        chunk_length = min(QUERY_GROUP_TILE, token_count - chunk_start)
        chunk_stop = chunk_start + chunk_length
        if chunk_length == QUERY_GROUP_TILE:
            # A full chunk is a contiguous row range of every buffer, so the
            # views carry the chunk base offset directly (5.5 MB saved per
            # chunk versus a padded copy).
            x_chunk = x[chunk_start:chunk_stop]
            index_chunk = inverse_indices[chunk_start:chunk_stop]
            video_target = video_output[chunk_start:chunk_stop]
            audio_target = audio_output[chunk_start:chunk_stop]
        else:
            # Only the final partial chunk needs padding. RMSNorm(0) is
            # undefined, so the filler rows get a finite value; the padded
            # index rows point at slot 0 (finite parameters), and the scratch
            # outputs they produce are simply never copied back.
            x_chunk = tail_x
            x_chunk.fill_(1.0)
            x_chunk[:chunk_length] = x[chunk_start:chunk_stop]
            # torch_axera has no int32 device slice-copy for a padded build,
            # so the tail index chunk is assembled on the host (2 KB upload).
            index_chunk = torch.tensor(
                inverse_indices[chunk_start:chunk_stop].detach().cpu().tolist()
                + [0] * (QUERY_GROUP_TILE - chunk_length),
                dtype=torch.int32,
                device=device,
            )
            video_target = tail_video
            audio_target = tail_audio
        minimax_h3_final_layer_stream_kernel[core_num](
            x_chunk,
            index_chunk,
            norm_weight,
            shift,
            scale,
            video_weight,
            video_bias,
            audio_weight,
            audio_bias,
            video_target,
            audio_target,
        )
        if chunk_length != QUERY_GROUP_TILE:
            video_output[chunk_start:chunk_stop] = tail_video[:chunk_length]
            audio_output[chunk_start:chunk_stop] = tail_audio[:chunk_length]
    return video_output, audio_output


def run_minimax_h3_embedding(
    video_input: torch.Tensor,
    audio_input: torch.Tensor,
    video_weight: torch.Tensor,
    video_bias: torch.Tensor,
    audio_weight: torch.Tensor,
    audio_bias: torch.Tensor,
    *,
    video_source_indices: torch.Tensor,
    audio_source_indices: torch.Tensor,
    destination_bases: torch.Tensor,
    working: torch.Tensor,
    core_num: int = 4,
):
    """Launch media projection and packed-row embedding assembly.

    ``destination_bases`` (INT32 ``[2]``, device) carries the packed write
    offsets for (video, audio); ``working`` (BF16 ``[rows, hidden]``) is the
    caller-owned packed output. The kernel writes only the two modality
    spans, so the caller pre-fills every other row (refined text rows, zero
    padding).
    """
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if video_input.ndim != 2 or audio_input.ndim != 2:
        raise ValueError("all embedding inputs must be rank-2")
    for name, tensor in (
        ("video_input", video_input),
        ("audio_input", audio_input),
        ("video_weight", video_weight),
        ("video_bias", video_bias),
        ("audio_weight", audio_weight),
        ("audio_bias", audio_bias),
    ):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be BF16 for AX8860 MatMul")
    hidden = video_weight.shape[0]
    if hidden % core_num:
        raise ValueError(f"hidden size {hidden} must be divisible by core_num {core_num}")
    if (
        video_weight.shape[1] != video_input.shape[1]
        or audio_weight.shape[1] != audio_input.shape[1]
        or video_weight.shape[0] != hidden
        or audio_weight.shape[0] != hidden
    ):
        raise ValueError("embedding projection widths must agree")
    if working.shape[1] != hidden or working.dtype != torch.bfloat16:
        raise ValueError("working must be BF16 [rows, hidden] matching the weights")
    if destination_bases.dtype != torch.int32 or destination_bases.numel() != 2:
        raise ValueError("destination_bases must be an INT32 [2] tensor")
    ensure_brun_session()
    minimax_h3_embedding_kernel[core_num](
        video_input,
        audio_input,
        video_weight,
        video_bias,
        audio_weight,
        audio_bias,
        video_source_indices.to(torch.int32),
        audio_source_indices.to(torch.int32),
        destination_bases.to(torch.int32),
        working,
    )
    return working


def run_minimax_h3_token_refiner(
    x: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    qkv_weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    out_weight: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc2_weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | Sequence[int],
    core_num: int = 4,
    return_intermediates: bool = False,
):
    """Launch one no-RoPE standard token-refiner block."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    token_count, hidden = x.shape
    ffn_size = fc1_weight.shape[0] // 2
    if fc1_weight.shape != (2 * ffn_size, hidden) or fc2_weight.shape != (
        hidden,
        ffn_size,
    ):
        raise ValueError("token-refiner MLP weight shapes are invalid")
    if core_num <= 0 or hidden % core_num or ffn_size % core_num:
        raise ValueError("core_num must divide hidden and ffn sizes")
    bounds = _normalize_bounds(
        cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else cu_seqlens,
        token_count,
    )
    workspace_heads = (HEAD_CNT + core_num - 1) // core_num
    kv_workspace_shape = (core_num, workspace_heads, token_count, HEAD_DIM)
    k_workspace = torch.zeros(kv_workspace_shape, dtype=x.dtype, device=x.device)
    v_workspace = torch.zeros_like(k_workspace)
    attention_workspace = torch.zeros(
        (core_num, token_count, workspace_heads, HEAD_DIM),
        dtype=x.dtype,
        device=x.device,
    )
    attention_output = torch.zeros_like(x)
    residual_workspace = torch.zeros_like(x)
    mlp_workspace = torch.zeros_like(x)
    ffn_workspace = torch.zeros((token_count, ffn_size), dtype=x.dtype, device=x.device)
    output = torch.empty_like(x)
    ensure_brun_session()
    minimax_h3_token_refiner_kernel[core_num](
        x,
        norm1_weight,
        norm2_weight,
        qkv_weight,
        q_norm_weight,
        k_norm_weight,
        out_weight,
        fc1_weight,
        fc2_weight,
        k_workspace,
        v_workspace,
        attention_workspace,
        attention_output,
        residual_workspace,
        mlp_workspace,
        ffn_workspace,
        output,
        bounds,
    )
    if return_intermediates:
        return output, attention_output, ffn_workspace
    return output


def run_minimax_h3_token_refiner_stack(
    x: torch.Tensor,
    blocks: Sequence[tuple[torch.Tensor, ...]],
    final_norm_weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | Sequence[int],
    core_num: int = 4,
):
    """Run all standard token-refiner blocks followed by their final RMSNorm."""
    hidden = x
    for block in blocks:
        if len(block) != 8:
            raise ValueError(
                "each token-refiner block must contain norm1, norm2, qkv, q_norm, " "k_norm, out, fc1, and fc2"
            )
        norm1, norm2, qkv, q_norm, k_norm, out, fc1, fc2 = block
        hidden = run_minimax_h3_token_refiner(
            hidden,
            norm1,
            norm2,
            qkv,
            q_norm,
            k_norm,
            out,
            fc1,
            fc2,
            cu_seqlens=cu_seqlens,
            core_num=core_num,
        )
    return run_minimax_h3_rmsnorm(hidden, final_norm_weight, core_num=core_num)


def run_minimax_h3_rmsnorm(x: torch.Tensor, weight: torch.Tensor, *, core_num: int = 4):
    """Launch the standalone BF16 RMSNorm boundary."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, hidden]")
    _require_bf16("weight", weight, (x.shape[1],))
    output = torch.empty_like(x)
    ensure_brun_session()
    minimax_h3_rmsnorm_kernel[core_num](
        x,
        weight,
        output,
    )
    return output


def run_minimax_h3_time_projection(
    frequency_input: torch.Tensor,
    proj_in_weight: torch.Tensor,
    proj_in_bias: torch.Tensor,
    proj_out_weight: torch.Tensor,
    proj_out_bias: torch.Tensor,
    *,
    core_num: int = 4,
):
    """Launch the BF16 learned timestep projection after host-side frequency caching."""
    if frequency_input.ndim != 2 or frequency_input.dtype != torch.bfloat16:
        raise ValueError("frequency_input must be BF16 [M, timestep_input_dim]")
    for name, weight, bias in (
        ("proj_in", proj_in_weight, proj_in_bias),
        ("proj_out", proj_out_weight, proj_out_bias),
    ):
        if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
            raise ValueError(f"{name} parameters must be BF16")
        if weight.shape[0] != bias.shape[0]:
            raise ValueError(f"{name} bias shape mismatch")
    if proj_in_weight.shape[1] != frequency_input.shape[1]:
        raise ValueError("proj_in weight input width must match frequency_input")
    if proj_out_weight.shape[1] != proj_in_weight.shape[0]:
        raise ValueError("proj_out weight input width must match proj_in output width")
    if core_num <= 0:
        raise ValueError("core_num must be positive")
    if proj_in_weight.shape[0] % core_num or proj_out_weight.shape[0] % core_num:
        raise ValueError(f"time-projection output widths must be divisible by core_num {core_num}")
    hidden_workspace = torch.empty(
        frequency_input.shape[:1] + proj_in_weight.shape[:1],
        dtype=torch.bfloat16,
        device=frequency_input.device,
    )
    output = torch.empty(
        (frequency_input.shape[0], proj_out_weight.shape[0]),
        dtype=torch.bfloat16,
        device=frequency_input.device,
    )
    ensure_brun_session()
    minimax_h3_time_projection_kernel[core_num](
        frequency_input,
        proj_in_weight,
        proj_in_bias,
        proj_out_weight,
        proj_out_bias,
        hidden_workspace,
        output,
    )
    return output


__all__ = [
    "BLOCK_TILE",
    "KV_TILE",
    "RMS_EPS",
    "QUERY_GROUP_TILE",
    "QUERY_TILE",
    "QUERY_STATE_TILE",
    "minimax_h3_dit_block_kernel",
    "minimax_h3_final_layer_kernel",
    "minimax_h3_final_layer_stream_kernel",
    "minimax_h3_embedding_kernel",
    "minimax_h3_token_refiner_kernel",
    "minimax_h3_rmsnorm_kernel",
    "minimax_h3_time_projection_kernel",
    "run_minimax_h3_dit_block",
    "run_minimax_h3_final_layer",
    "run_minimax_h3_final_layer_stream",
    "run_minimax_h3_embedding",
    "run_minimax_h3_token_refiner",
    "run_minimax_h3_token_refiner_stack",
    "run_minimax_h3_rmsnorm",
    "run_minimax_h3_time_projection",
]
