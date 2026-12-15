"""Shared BF16 LoRA data structures, AX8860 DSL on-chip primitives, and weight utilities.

Supports runtime BF16 LoRA side-branch adaptation (``y += scale * ((x @ A^T) @ B^T)``)
for both LTX-2.5 22B AudioVideo DiT (Stage 2) and MiniMax-H3 Joint AV DiT (Stage 1)
across BF16, Block FP8, MXFP8, and NVFP4 base weights, as well as offline BF16 merge
and upstream checkpoint key normalization.

All LoRA weights (``a``, ``b``) and the effective ``scale`` scalar are passed as
runtime DDR tensors (strictly ``const_inputs=[]``). Wide ranks (up to ``R=512+``) are
handled via bounded ``r_tile`` streaming so per-core OCM stays well under the 7 MiB
AX8860 hardware limit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from .projection import project_runtime_weight as _project
from .runtime import ensure_brun_session

LORA_RANK_TILE = 128
LORA_STANDALONE_ROW_TILE = 256
# Keep every runtime SDMA transfer safely below AX8860's 18-bit bytes_max (262,143 B).
LORA_MAX_LOAD_BYTES = 128 * 1024
# Bounded OCM staging budget per streaming A/B wave when weights are not hoisted.
LORA_STREAM_TILE_BYTES = 256 * 1024
# Maximum per-core OCM bytes for hoisting a single LoRA A or B shard outside the row loop.
LORA_HOIST_MAX_BYTES = 512 * 1024


def _publish_for_readers(tensor, core_num: int):
    if core_num > 1:
        axd.pub(tensor)
        axd.sub(tensor)


def _require_bf16(name: str, tensor: torch.Tensor, shape=None) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16:
        dtype = getattr(tensor, "dtype", None)
        raise ValueError(f"{name} must be a BF16 tensor, got dtype={dtype}")
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(tensor.shape)}")


def _check_same_device(reference: torch.Tensor, **tensors: Optional[torch.Tensor]) -> None:
    for name, tensor in tensors.items():
        if tensor is not None and tensor.device != reference.device:
            raise ValueError(f"{name} resides on {tensor.device}, expected {reference.device}")


# Upstream FastVideo DenseLoRAPatch key suffixes (fastvideo/models/loader/lora_patch.py).
_H3_DENSE_ADDITIVE_SUFFIXES = (".diff_b", ".diff")
_H3_DENSE_REPLACEMENT_SUFFIXES = (".set_weight",)
_H3_ADAPTER_NAME_INFIX = re.compile(r"\.(lora_[AB])\.[^.]+\.weight$")
_H3_LOW_RANK_ALIASES = ((".lora_down", ".lora_A"), (".lora_up", ".lora_B"))


@dataclass
class Bf16LoRAWeight:
    """Runtime BF16 low-rank adapter weights for one Linear projection.

    Attributes:
        a: Down-projection matrix ``[rank, in_features]`` in BF16.
        b: Up-projection matrix ``[out_features, rank]`` in BF16.
        scale: Effective scalar multiplier ``strength * (alpha / rank)``. May be a
            Python float or a 1-element FP32/BF16 tensor; converted to a 1-element
            FP32 runtime tensor on ``a.device`` during kernel launch so changing
            LoRA strength never triggers recompilation.
    """

    a: torch.Tensor
    b: torch.Tensor
    scale: float | torch.Tensor = 1.0

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.b.shape[0])


def _scalar_scale_tensor(scale: float | torch.Tensor, device: torch.device, name: str) -> torch.Tensor:
    """Convert a Python float or 1-element tensor into a contiguous FP32 ``[1]`` tensor."""
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1:
            raise ValueError(f"{name}.scale tensor must have 1 element, got shape {tuple(scale.shape)}")
        s_t = scale.reshape(1).to(device=device, dtype=torch.float32).contiguous()
        if s_t.device.type == "cpu" and not bool(torch.isfinite(s_t).all()):
            raise ValueError(f"{name}.scale must be finite")
        return s_t
    val = float(scale)
    if not math.isfinite(val):
        raise ValueError(f"{name}.scale must be finite, got {val}")
    return torch.tensor([val], dtype=torch.float32, device=device)


def validate_bf16_lora_weight(
    name: str,
    lora: Optional[Bf16LoRAWeight],
    logical_shape: tuple[int, int],
    *,
    device: Optional[torch.device] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Validate an optional ``Bf16LoRAWeight`` against ``(out_features, in_features)``.

    Returns contiguous ``(a, b, scale_f32_1)`` ready for AX8860 DSL runtime binding,
    or ``(None, None, None)`` when ``lora`` is ``None``.
    """
    if lora is None:
        return None, None, None
    if not isinstance(lora, Bf16LoRAWeight):
        raise TypeError(f"{name} must be a Bf16LoRAWeight or None, got {type(lora).__name__}")
    out_features, in_features = logical_shape
    a_c = lora.a.contiguous()
    b_c = lora.b.contiguous()
    if a_c.ndim != 2 or b_c.ndim != 2:
        raise ValueError(f"{name} A/B must be 2D, got A={tuple(a_c.shape)} B={tuple(b_c.shape)}")
    rank = int(a_c.shape[0])
    if rank <= 0:
        raise ValueError(f"{name} rank must be positive, got {rank}")
    _require_bf16(f"{name}.a", a_c, (rank, in_features))
    _require_bf16(f"{name}.b", b_c, (out_features, rank))
    if a_c.device != b_c.device:
        raise ValueError(f"{name}.a ({a_c.device}) and {name}.b ({b_c.device}) must reside on the same device")
    if device is not None and a_c.device != device:
        raise ValueError(f"{name} resides on {a_c.device}, expected {device}")
    scale_t = _scalar_scale_tensor(lora.scale, a_c.device, name)
    return a_c, b_c, scale_t


def concat_bf16_loras(
    loras: Sequence[Bf16LoRAWeight],
    *,
    pad_rank_to: Optional[int] = None,
) -> Bf16LoRAWeight:
    """Fold multiple BF16 LoRAs into one rank-concatenated ``Bf16LoRAWeight``.

    Each adapter's scalar ``scale`` is folded into its ``B`` factor in FP32 before
    converting back to BF16 so the merged adapter uses ``scale=1.0`` and executes in a
    single runtime side-branch pass. Optional ``pad_rank_to`` zero-pads the combined
    rank up to a fixed compile-cache bucket (e.g. 64 / 128 / 256 / 512).
    """
    if not loras:
        raise ValueError("concat_bf16_loras requires at least one Bf16LoRAWeight")
    first = loras[0]
    in_features = first.in_features
    out_features = first.out_features
    device = first.a.device
    a_parts: list[torch.Tensor] = []
    b_parts: list[torch.Tensor] = []
    for idx, item in enumerate(loras):
        a_c, b_c, s_t = validate_bf16_lora_weight(f"loras[{idx}]", item, (out_features, in_features), device=device)
        assert a_c is not None and b_c is not None and s_t is not None
        a_parts.append(a_c)
        b_scaled = (b_c.float() * s_t.reshape(1, 1)).to(dtype=torch.bfloat16)
        b_parts.append(b_scaled)
    a_cat = torch.cat(a_parts, dim=0).contiguous()
    b_cat = torch.cat(b_parts, dim=1).contiguous()
    total_rank = int(a_cat.shape[0])
    if pad_rank_to is not None:
        if pad_rank_to < total_rank:
            raise ValueError(f"pad_rank_to ({pad_rank_to}) must be >= combined rank ({total_rank})")
        if pad_rank_to > total_rank:
            pad_r = pad_rank_to - total_rank
            a_cat = torch.cat(
                [a_cat, torch.zeros((pad_r, in_features), dtype=torch.bfloat16, device=device)], dim=0
            ).contiguous()
            b_cat = torch.cat(
                [b_cat, torch.zeros((out_features, pad_r), dtype=torch.bfloat16, device=device)], dim=1
            ).contiguous()
    return Bf16LoRAWeight(a=a_cat, b=b_cat, scale=1.0)


_LTX_MODEL_PREFIXES = ("model.diffusion_model.", "base_model.model.", "diffusion_model.")


def normalize_ltx_lora_key(key: str) -> str:
    """Normalize an LTX-2.5 LoRA key (Comfy, Diffusers, and PEFT conventions).

    Strips leading ``model.diffusion_model.``, ``base_model.model.``, or
    ``diffusion_model.`` prefixes, maps ``.lora_down``/``.lora_up`` to
    ``.lora_A``/``.lora_B``, collapses PEFT adapter-name infixes
    (e.g. ``.lora_A.default.weight`` -> ``.lora_A.weight``), and normalizes
    ``.alpha`` -> ``.lora_alpha``.
    """
    name = key
    for prefix in _LTX_MODEL_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if "diffusion_model." in name:
        name = name.replace("diffusion_model.", "")
    for alias, canonical in _H3_LOW_RANK_ALIASES:
        name = name.replace(alias + ".", canonical + ".")
        if name.endswith(alias):
            name = name[: -len(alias)] + canonical
    name = _H3_ADAPTER_NAME_INFIX.sub(r".\1.weight", name)
    if name.endswith(".alpha"):
        name = name[: -len(".alpha")] + ".lora_alpha"
    return name


def normalize_h3_lora_key(key: str) -> Optional[str]:
    """Normalize a MiniMax-H3 LoRA key to ``<module>.lora_A|lora_B|lora_alpha``.

    Returns ``None`` for non-low-rank dense payloads (``.diff``, ``.diff_b``,
    ``.set_weight`` such as VSA ``to_gate_compress``, and ``.dora_scale``), matching
    FastVideo's ``fastvideo/models/loader/lora_patch.py:normalize_lora_key``.
    """
    if (
        key.endswith(_H3_DENSE_ADDITIVE_SUFFIXES)
        or key.endswith(_H3_DENSE_REPLACEMENT_SUFFIXES)
        or key.endswith(".dora_scale")
    ):
        return None
    name = key.replace("diffusion_model.", "")
    for alias, canonical in _H3_LOW_RANK_ALIASES:
        name = name.replace(alias + ".", canonical + ".")
        if name.endswith(alias):
            name = name[: -len(alias)] + canonical
    name = _H3_ADAPTER_NAME_INFIX.sub(r".\1.weight", name)
    if name.endswith(".alpha"):
        name = name[: -len(".alpha")] + ".lora_alpha"
    return name


def resolve_ref2va_lora_scale(
    rank: int,
    declared_alpha: Optional[float],
    *,
    strength: float = 1.0,
) -> float:
    """Preserve Sol-H3-Spark Ref2VA's exact ``alpha=8 / rank=128`` scaling contract.

    Mirrors ``Sol-H3-Spark/runtime/stage1_ops/tasks.py:ref_lora_alpha`` so missing
    per-tensor alpha keys never silently drift to unit scaling (16x error).
    """
    if rank != 128 or declared_alpha not in (None, 8, 8.0):
        raise RuntimeError(f"Ref2VA adapter must retain native rank128/alpha8, got rank={rank}, alpha={declared_alpha}")
    return (8.0 / 128.0) * float(strength)


def classify_h3_lora_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor]]:
    """Split a MiniMax-H3 adapter state_dict into low-rank vs ``DenseLoRAPatch`` buckets.

    Separates:
      * ``low_rank``: normalized ``.lora_A.weight`` / ``.lora_B.weight`` / ``.lora_alpha``;
      * ``dense_additive``: ``.diff`` / ``.diff_b`` additive parameter deltas;
      * ``dense_replacement``: ``.set_weight`` whole-parameter replacements (e.g.
        50-layer VSA ``to_gate_compress`` BF16 weights).
    """
    low_rank: dict[str, torch.Tensor] = {}
    dense_additive: dict[str, torch.Tensor] = {}
    dense_replacement: dict[str, torch.Tensor] = {}
    for raw_key, tensor in state_dict.items():
        if raw_key.endswith(_H3_DENSE_ADDITIVE_SUFFIXES):
            dense_additive[raw_key.replace("diffusion_model.", "")] = tensor
        elif raw_key.endswith(_H3_DENSE_REPLACEMENT_SUFFIXES):
            dense_replacement[raw_key.replace("diffusion_model.", "")] = tensor
        else:
            norm = normalize_h3_lora_key(raw_key)
            if norm is not None:
                low_rank[norm] = tensor
    return {
        "low_rank": low_rank,
        "dense_additive": dense_additive,
        "dense_replacement": dense_replacement,
    }


def merge_bf16_lora_weight(base_weight: torch.Tensor, lora: Bf16LoRAWeight) -> torch.Tensor:
    """Offline/load-time BF16 merge: ``W_base + scale * (B @ A)`` (accumulated in FP32)."""
    if base_weight.ndim != 2:
        raise ValueError(f"base_weight must be 2D, got {tuple(base_weight.shape)}")
    a_c, b_c, s_t = validate_bf16_lora_weight(
        "lora", lora, (int(base_weight.shape[0]), int(base_weight.shape[1])), device=base_weight.device
    )
    assert a_c is not None and b_c is not None and s_t is not None
    scale_val = float(s_t.item())
    merged = base_weight.float() + scale_val * (b_c.float() @ a_c.float())
    return merged.to(dtype=torch.bfloat16).contiguous()


def lora_delta_reference(x: torch.Tensor, lora: Bf16LoRAWeight) -> torch.Tensor:
    """Deterministic FP32 reference for ``scale * ((x @ A^T) @ B^T)``."""
    scale_val = float(lora.scale.item()) if isinstance(lora.scale, torch.Tensor) else float(lora.scale)
    h = x.float() @ lora.a.float().T
    return (scale_val * (h @ lora.b.float().T)).to(dtype=torch.float32)


def _lora_scalar_i32(value: int, prefix: str):
    return ax.dsl.from_numpy(np.asarray([value], dtype=np.int32), prefix=prefix)


def _lora_range_indices(tile_idx, *, start_offset: int, tile_size: int, prefix: str):
    """Build ``[tile_size]`` UINT32 indices ``start_offset + tile_idx * tile_size + arange(tile_size)``."""
    stride = _lora_scalar_i32(tile_size, f"{prefix}_stride")
    base_off = _lora_scalar_i32(start_offset, f"{prefix}_start_off")
    lane = ax.dsl.from_numpy(np.arange(tile_size, dtype=np.uint32), prefix=f"{prefix}_lane")
    # mul/add/cast/add: scalar tile_idx INT32 -> [tile_size] UINT32 row indices.
    off_i32 = ax.dsl.add(ax.dsl.mul(tile_idx, stride, output_dtype=ax.int32), base_off, output_dtype=ax.int32)
    off_u32 = ax.dsl.cast(off_i32, dtype=ax.uint32)
    return ax.dsl.add(lane, off_u32, output_dtype=ax.uint32)


@dataclass(frozen=True)
class HoistedBf16LoRA:
    """Compile-time handle for LoRA A/B shards hoisted into per-core OCM outside a row loop."""

    a_ocm: object = None
    b_ocm: object = None
    a_prescaled: bool = False
    # "ic" = each core holds A[:, ic0:ic1] [R, IC/C] (full N=R across all 4 CONV procs),
    # "r"  = each core holds A[r0:r1, :] [R/C, IC], "full" = unsharded A [R, IC].
    a_shard_mode: str = "full"


def _select_lora_a_shard_mode(
    rank: int,
    in_features: int,
    *,
    core_num: int,
    use_shocm: bool,
    rows: Optional[int] = None,
) -> str:
    """Choose the fastest 4-core sharding mode for ``h = x @ A^T`` on AX8860.

    AX8860 cores each have 4 CONV processors with 64-OC MAC units. Splitting ``A`` along
    ``rank`` when ``R=128`` yields ``N=32`` per core, which serializes the entire ``K``
    reduction onto a single CONV processor (~43% CONV eff, 68 us wall time). Splitting
    along ``in_features`` instead keeps the full ``N=R`` output width (e.g. ``[256, 1024]
    @ [128, 1024]^T``) so all 4 CONV processors execute in parallel (~76% CONV eff,
    ~11 us wall time) with identical per-core OCM/DDR footprint (256 KiB).
    """
    if not (use_shocm and core_num > 1):
        return "full"
    shocm_ok = rows is None or (core_num * rows * rank * 2 <= 1024 * 1024)
    if (
        in_features % core_num == 0
        and (in_features // core_num) >= 64
        and (in_features // core_num) % 16 == 0
        and shocm_ok
    ):
        return "ic"
    if rank % core_num == 0:
        return "r"
    return "full"


def _load_bf16_2d_bounded(src_ddr, *, max_load_bytes: int = LORA_MAX_LOAD_BYTES, name: Optional[str] = None):
    """Load a 2D BF16 DDR tensor/slice into OCM using chunks <= ``max_load_bytes``."""
    rows, cols = src_ddr.shape
    row_bytes = cols * 2
    if rows * row_bytes <= max_load_bytes:
        return ax.dsl.load(src_ddr)
    dst = ax.dsl.create_tensor((rows, cols), ax.bf16, ax.MemoryType.OCM, name=name)
    if row_bytes <= max_load_bytes:
        row_step = max(1, max_load_bytes // row_bytes)
        if row_step >= 32:
            row_step = (row_step // 32) * 32
        for r0 in range(0, rows, row_step):
            r1 = min(r0 + row_step, rows)
            ax.dsl.load(src_ddr[r0:r1, :], r=dst[r0:r1, :])
        return dst
    col_step = max(1, (max_load_bytes // 2) // max(rows, 1))
    if col_step >= 128:
        col_step = (col_step // 128) * 128
    elif col_step >= 16:
        col_step = (col_step // 16) * 16
    for c0 in range(0, cols, col_step):
        c1 = min(c0 + col_step, cols)
        ax.dsl.load(src_ddr[:, c0:c1], r=dst[:, c0:c1])
    return dst


def _lora_matmul_a(x_ocm, lora_a_src, result, *, name_prefix: str = "lora_a"):
    """Compute ``x_ocm [rows, IC] @ lora_a_src [r_len, IC]^T -> result [rows, r_len]`` (BF16).

    Avoids ``projection.py``'s 128-OC / 768-IC base-weight schedule so narrow LoRA ``A``
    projections execute in large contiguous K waves (or one MatMul when hoisted in OCM).
    """
    r_len, ic = lora_a_src.shape
    if lora_a_src.memory_type != ax.MemoryType.DDR:
        # matmul: x_ocm [rows,IC] BF16 @ lora_a_src [r_len,IC]^T BF16 -> result [rows,r_len] BF16.
        ax.dsl.matmul(x_ocm, lora_a_src, transposed=True, output_dtype=ax.bf16, r=result)
        return result
    if r_len * ic * 2 <= LORA_STREAM_TILE_BYTES:
        a_ocm = _load_bf16_2d_bounded(lora_a_src, name=f"{name_prefix}_w")
        # matmul: x_ocm [rows,IC] BF16 @ a_ocm [r_len,IC]^T BF16 -> result [rows,r_len] BF16.
        ax.dsl.matmul(x_ocm, a_ocm, transposed=True, output_dtype=ax.bf16, r=result)
        return result
    raw_ic_tile = max(1, LORA_STREAM_TILE_BYTES // max(r_len * 2, 1))
    if raw_ic_tile >= 256:
        ic_tile = (raw_ic_tile // 256) * 256
    elif raw_ic_tile >= 16:
        ic_tile = (raw_ic_tile // 16) * 16
    else:
        ic_tile = raw_ic_tile
    for ic0 in range(0, ic, ic_tile):
        ic1 = min(ic0 + ic_tile, ic)
        a_tile = _load_bf16_2d_bounded(lora_a_src[:, ic0:ic1], name=f"{name_prefix}_ic{ic0}")
        # matmul: x_ocm[:,ic0:ic1] [rows,K] BF16 @ a_tile [r_len,K]^T BF16 -> result [rows,r_len] BF16 (+= if ic0>0).
        ax.dsl.matmul(
            x_ocm[:, ic0:ic1],
            a_tile,
            transposed=True,
            output_dtype=ax.bf16,
            output_add_assign=ic0 > 0,
            r=result,
        )
    return result


def _lora_matmul_b_add(h_ocm, lora_b_src, target_ocm, *, name_prefix: str = "lora_b"):
    """Accumulate ``target_ocm += h_ocm [rows, r_len] @ lora_b_src [local_oc, r_len]^T`` (BF16).

    Replaces ``projection.py``'s 128-OC fragmentation (which runs ``[256,128]@[128,128]^T`` at
    ~18% CONV active efficiency) with full-shard or up to 1024-OC waves in a single MatMul.
    """
    local_oc, r_len = lora_b_src.shape
    if lora_b_src.memory_type != ax.MemoryType.DDR:
        # matmul: h_ocm [rows,r_len] BF16 @ lora_b_src [local_oc,r_len]^T BF16 -> target_ocm (+=).
        ax.dsl.matmul(
            h_ocm,
            lora_b_src,
            transposed=True,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=target_ocm,
        )
        return target_ocm
    if local_oc * r_len * 2 <= LORA_STREAM_TILE_BYTES:
        b_ocm = _load_bf16_2d_bounded(lora_b_src, name=f"{name_prefix}_w")
        # matmul: h_ocm [rows,r_len] BF16 @ b_ocm [local_oc,r_len]^T BF16 -> target_ocm (+=).
        ax.dsl.matmul(
            h_ocm,
            b_ocm,
            transposed=True,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=target_ocm,
        )
        return target_ocm
    raw_oc_tile = max(1, LORA_STREAM_TILE_BYTES // max(r_len * 2, 1))
    if raw_oc_tile >= 128:
        oc_tile = (raw_oc_tile // 128) * 128
    elif raw_oc_tile >= 16:
        oc_tile = (raw_oc_tile // 16) * 16
    else:
        oc_tile = raw_oc_tile
    for oc0 in range(0, local_oc, oc_tile):
        oc1 = min(oc0 + oc_tile, local_oc)
        b_tile = _load_bf16_2d_bounded(lora_b_src[oc0:oc1, :], name=f"{name_prefix}_oc{oc0}")
        # matmul: h_ocm [rows,r_len] BF16 @ b_tile [N,r_len]^T BF16 -> target_ocm[:,oc0:oc1] (+=).
        ax.dsl.matmul(
            h_ocm,
            b_tile,
            transposed=True,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=target_ocm[:, oc0:oc1],
        )
    return target_ocm


def hoist_ocm_lora_bf16(
    lora_a_ddr,
    lora_b_ddr,
    scale_ocm,
    *,
    oc_slice: Optional[slice] = None,
    core_id: int = 0,
    core_num: int = 1,
    rows: Optional[int] = None,
    r_tile: int = LORA_RANK_TILE,
    use_shocm: bool = True,
    hoist_a: bool = True,
    hoist_b: bool = True,
    prescale_a: bool = True,
    max_a_bytes: int = LORA_HOIST_MAX_BYTES,
    max_b_bytes: int = LORA_HOIST_MAX_BYTES,
    tag: str = "lora_hoist",
) -> Optional[HoistedBf16LoRA]:
    """Hoist per-core LoRA ``A`` (pre-multiplied by ``scale_ocm``) and/or ``B`` into OCM.

    Prefers IC-sharding for ``A`` (``[R, IC/core_num]`` = 256 KiB per core for ``R=128,
    IC=4096``) so the down-projection runs at full ``N=R`` across all 4 CONV processors
    instead of serializing ``N=R/4`` on a single CONV processor. Wide ranks
    (``rank > r_tile``) or shards exceeding the byte budget fall back to bounded streaming.
    """
    if lora_a_ddr is None:
        return None
    rank, in_features = lora_a_ddr.shape
    if rank > r_tile:
        return HoistedBf16LoRA()
    a_mode = _select_lora_a_shard_mode(rank, in_features, core_num=core_num, use_shocm=use_shocm, rows=rows)
    a_ocm = None
    a_prescaled = False
    if hoist_a:
        if a_mode == "ic":
            ic_pc = in_features // core_num
            ic0 = core_id * ic_pc
            a_src = lora_a_ddr[:, ic0 : ic0 + ic_pc]
            a_bytes = rank * ic_pc * 2
        elif a_mode == "r":
            r_pc = rank // core_num
            rc0 = core_id * r_pc
            a_src = lora_a_ddr[rc0 : rc0 + r_pc, :]
            a_bytes = r_pc * in_features * 2
        else:
            a_src = lora_a_ddr
            a_bytes = rank * in_features * 2
        if a_bytes <= max_a_bytes:
            a_raw = _load_bf16_2d_bounded(a_src, name=f"{tag}_a")
            if prescale_a and scale_ocm is not None:
                # mul: a_raw [R_s,IC_s] BF16, scale_ocm [1] FP32 -> a_ocm [R_s,IC_s] BF16 (once per launch).
                a_ocm = ax.dsl.mul(a_raw, scale_ocm, output_dtype=ax.bf16)
                a_prescaled = True
            else:
                a_ocm = a_raw
    b_ocm = None
    if hoist_b and lora_b_ddr is not None and oc_slice is not None:
        s0, s1, step = oc_slice.indices(lora_b_ddr.shape[0])
        local_oc = len(range(s0, s1, step))
        if local_oc * rank * 2 <= max_b_bytes:
            b_ocm = _load_bf16_2d_bounded(lora_b_ddr[oc_slice, :], name=f"{tag}_b")
    return HoistedBf16LoRA(a_ocm=a_ocm, b_ocm=b_ocm, a_prescaled=a_prescaled, a_shard_mode=a_mode)


def _reduce_shocm_core_sum(h_shocm, core_num: int, *, output_dtype):
    """Tree-reduce ``h_shocm [core_num, rows, cols]`` along dim 0 with minimal TENG jobs.

    ``ax.dsl.sum(..., dim=0)`` on a 3D SHOCM tensor lowers into ~40 tiny TENG jobs (inflating
    IDMA instruction chunks), whereas a pairwise ``ax.dsl.add`` tree emits only ``core_num - 1``
    ops (3 ops / 12 jobs for 4 cores) while accumulating in FP32 natively in hardware.
    """
    rows, cols = h_shocm.shape[1], h_shocm.shape[2]
    slices = [h_shocm[i : i + 1].reshape(rows, cols) for i in range(core_num)]
    if core_num == 1:
        return slices[0] if slices[0].dtype == output_dtype else ax.dsl.cast(slices[0], dtype=output_dtype)
    if core_num == 2:
        # add: slices[0] [rows,cols] BF16, slices[1] [rows,cols] BF16 -> [rows,cols] output_dtype.
        return ax.dsl.add(slices[0], slices[1], output_dtype=output_dtype)
    if core_num == 4:
        # add: pairwise FP32 tree reduction across 4 cores -> [rows,cols] output_dtype.
        s01 = ax.dsl.add(slices[0], slices[1], output_dtype=ax.fp32)
        s23 = ax.dsl.add(slices[2], slices[3], output_dtype=ax.fp32)
        return ax.dsl.add(s01, s23, output_dtype=output_dtype)
    acc = ax.dsl.add(slices[0], slices[1], output_dtype=ax.fp32)
    for idx in range(2, core_num - 1):
        acc = ax.dsl.add(acc, slices[idx], output_dtype=ax.fp32)
    return ax.dsl.add(acc, slices[core_num - 1], output_dtype=output_dtype)


def _project_lora_h_tile(
    x_ocm,
    lora_a_slice,
    scale_ocm,
    *,
    core_id: int,
    core_num: int,
    use_shocm: bool,
    in_range_loop: bool,
    hoisted: Optional[HoistedBf16LoRA],
    low_ocm: bool = False,
    tag: str = "lora_h",
):
    """Compute one scaled hidden tile ``h = scale * (x_ocm @ A^T)`` in OCM or SHOCM.

    When ``low_ocm=True`` (e.g., full-precision BF16 FFN where base weights saturate
    private OCM), prefers R-sharded ``SHARED_OCM`` output (0 private OCM residency across
    downstream OC waves) and small-tile ``_project`` weight streaming.
    """
    rows, in_features = x_ocm.shape
    rank = lora_a_slice.shape[0]
    if low_ocm:
        if use_shocm and core_num > 1 and rank % core_num == 0:
            r_pc = rank // core_num
            rc0 = core_id * r_pc
            rc1 = rc0 + r_pc
            h_shared = ax.dsl.create_tensor((rows, rank), ax.bf16, ax.MemoryType.SHARED_OCM, name=tag)
            # matmul (project_runtime_weight): x_ocm [rows,IC] BF16 @ A[rc0:rc1]^T -> h_local BF16.
            h_local = _project(x_ocm, lora_a_slice[rc0:rc1, :], (rows, r_pc))
            # mul: h_local [rows,r_pc] BF16, scale_ocm [1] FP32 -> h_shared[:,rc0:rc1] [rows,r_pc] BF16.
            ax.dsl.mul(h_local, scale_ocm, output_dtype=ax.bf16, r=h_shared[:, rc0:rc1])
            _publish_for_readers(h_shared, core_num)
            return h_shared
        # matmul (project_runtime_weight): x_ocm [rows,IC] BF16 @ A^T [R,IC] BF16 -> h_raw [rows,R] BF16.
        h_raw = _project(x_ocm, lora_a_slice, (rows, rank))
        # mul: h_raw [rows,R] BF16, scale_ocm [1] FP32 -> h_scaled [rows,R] BF16.
        return ax.dsl.mul(h_raw, scale_ocm, output_dtype=ax.bf16)

    mode = _select_lora_a_shard_mode(rank, in_features, core_num=core_num, use_shocm=use_shocm, rows=rows)
    if mode == "ic":
        ic_pc = in_features // core_num
        ic0 = core_id * ic_pc
        ic1 = ic0 + ic_pc
        h_shocm = ax.dsl.create_tensor((core_num, rows, rank), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_sh")
        has_hoisted = hoisted is not None and hoisted.a_ocm is not None and hoisted.a_shard_mode == "ic"
        a_src = hoisted.a_ocm if has_hoisted else lora_a_slice[:, ic0:ic1]
        _lora_matmul_a(
            x_ocm[:, ic0:ic1],
            a_src,
            h_shocm[core_id : core_id + 1].reshape(rows, rank),
            name_prefix=f"{tag}_a",
        )
        _publish_for_readers(h_shocm, core_num)
        if has_hoisted and hoisted.a_prescaled:
            h_out = _reduce_shocm_core_sum(h_shocm, core_num, output_dtype=ax.bf16)
        else:
            h_sum = _reduce_shocm_core_sum(h_shocm, core_num, output_dtype=ax.fp32)
            # mul: h_sum [rows,R] FP32, scale_ocm [1] FP32 -> h_out [rows,R] BF16.
            h_out = ax.dsl.mul(h_sum, scale_ocm, output_dtype=ax.bf16)
        if in_range_loop:
            _publish_for_readers(h_shocm, core_num)
        return h_out

    if mode == "r":
        r_pc = rank // core_num
        rc0 = core_id * r_pc
        rc1 = rc0 + r_pc
        h_shared = ax.dsl.create_tensor((rows, rank), ax.bf16, ax.MemoryType.SHARED_OCM, name=tag)
        has_hoisted = hoisted is not None and hoisted.a_ocm is not None and hoisted.a_shard_mode == "r"
        if has_hoisted and hoisted.a_prescaled:
            _lora_matmul_a(x_ocm, hoisted.a_ocm, h_shared[:, rc0:rc1], name_prefix=f"{tag}_a")
        else:
            a_src = hoisted.a_ocm if has_hoisted else lora_a_slice[rc0:rc1, :]
            h_local = ax.dsl.create_tensor((rows, r_pc), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_loc")
            _lora_matmul_a(x_ocm, a_src, h_local, name_prefix=f"{tag}_a")
            # mul: h_local [rows,r_pc] BF16, scale_ocm [1] FP32 -> h_shared[:,rc0:rc1] [rows,r_pc] BF16.
            ax.dsl.mul(h_local, scale_ocm, output_dtype=ax.bf16, r=h_shared[:, rc0:rc1])
        _publish_for_readers(h_shared, core_num)
        return h_shared

    has_hoisted = hoisted is not None and hoisted.a_ocm is not None and hoisted.a_shard_mode == "full"
    if has_hoisted and hoisted.a_prescaled:
        h_out = ax.dsl.create_tensor((rows, rank), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_out")
        return _lora_matmul_a(x_ocm, hoisted.a_ocm, h_out, name_prefix=f"{tag}_a")
    a_src = hoisted.a_ocm if has_hoisted else lora_a_slice
    h_raw = ax.dsl.create_tensor((rows, rank), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_raw")
    _lora_matmul_a(x_ocm, a_src, h_raw, name_prefix=f"{tag}_a")
    # mul: h_raw [rows,R] BF16, scale_ocm [1] FP32 -> h_scaled [rows,R] BF16.
    return ax.dsl.mul(h_raw, scale_ocm, output_dtype=ax.bf16)


def ocm_project_lora_h_bf16(
    x_ocm,
    lora_a_ddr,
    scale_ocm,
    *,
    core_id: int,
    core_num: int,
    use_shocm: bool = True,
    in_range_loop: bool = False,
    hoisted: Optional[HoistedBf16LoRA] = None,
    low_ocm: bool = False,
    tag: str = "lora_h",
):
    """Compute scaled low-rank hidden ``h = scale * (x_ocm @ A^T)`` in OCM or SHOCM.

    Prefers IC-sharding across cores so each core runs full-width ``N=R`` across all 4 CONV
    processors and returns a private-OCM ``[rows, R]`` BF16 tensor (releasing ``SHARED_OCM``
    immediately). Falls back to R-sharding or unsharded projection when IC cannot be sharded,
    or when ``low_ocm=True`` is requested to minimize private-OCM pressure.
    """
    return _project_lora_h_tile(
        x_ocm,
        lora_a_ddr,
        scale_ocm,
        core_id=core_id,
        core_num=core_num,
        use_shocm=use_shocm,
        in_range_loop=in_range_loop,
        hoisted=hoisted,
        low_ocm=low_ocm,
        tag=tag,
    )


def ocm_project_lora_pair_h_bf16(
    x_ocm,
    lora_a0_ddr,
    scale0_ocm,
    lora_a1_ddr,
    scale1_ocm,
    *,
    core_id: int,
    core_num: int,
    in_range_loop: bool = False,
    hoisted0: Optional[HoistedBf16LoRA] = None,
    hoisted1: Optional[HoistedBf16LoRA] = None,
    fused_a_ocm=None,
    tag: str = "lora_pair_h",
):
    """Project two LoRA hidden tiles (e.g. K and V) together with ONE cross-core barrier.

    When IC-sharding applies (the common ``D=4096, R=128`` case) and ``fused_a_ocm`` holds
    the concatenated pre-scaled ``[r0 + r1, IC/4]`` matrix, BOTH K and V down-projections
    execute in a SINGLE ``[rows, IC/4] @ [r0 + r1, IC/4]^T`` MatMul across all 4 CONV
    processors, reducing into a private-OCM ``[rows, r0 + r1]`` tensor and immediately
    releasing ``SHARED_OCM``.
    """
    rows, in_features = x_ocm.shape
    r0_tot = lora_a0_ddr.shape[0]
    r1_tot = lora_a1_ddr.shape[0]
    r_sum = r0_tot + r1_tot
    mode = _select_lora_a_shard_mode(r_sum, in_features, core_num=core_num, use_shocm=True, rows=rows)
    if mode == "ic":
        ic_pc = in_features // core_num
        ic0 = core_id * ic_pc
        ic1 = ic0 + ic_pc
        h_shocm = ax.dsl.create_tensor((core_num, rows, r_sum), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_sh")
        my_view = h_shocm[core_id : core_id + 1].reshape(rows, r_sum)
        both_prescaled = False
        if fused_a_ocm is not None:
            _lora_matmul_a(x_ocm[:, ic0:ic1], fused_a_ocm, my_view, name_prefix=f"{tag}_af")
            both_prescaled = True
        else:
            prescaled_flags = []
            for idx, (a_ddr, hoisted, r_tot, col_off) in enumerate(
                ((lora_a0_ddr, hoisted0, r0_tot, 0), (lora_a1_ddr, hoisted1, r1_tot, r0_tot))
            ):
                has_h = hoisted is not None and hoisted.a_ocm is not None and hoisted.a_shard_mode == "ic"
                a_src = hoisted.a_ocm if has_h else a_ddr[:, ic0:ic1]
                _lora_matmul_a(
                    x_ocm[:, ic0:ic1], a_src, my_view[:, col_off : col_off + r_tot], name_prefix=f"{tag}_a{idx}"
                )
                prescaled_flags.append(bool(has_h and hoisted.a_prescaled))
            both_prescaled = all(prescaled_flags)
        _publish_for_readers(h_shocm, core_num)
        if both_prescaled:
            h_pair = _reduce_shocm_core_sum(h_shocm, core_num, output_dtype=ax.bf16)
        else:
            h_sum = _reduce_shocm_core_sum(h_shocm, core_num, output_dtype=ax.fp32)
            h_pair = ax.dsl.create_tensor((rows, r_sum), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_p")
            # Scale each half independently so a prescaled half is cast, never double-scaled.
            if prescaled_flags[0]:
                ax.dsl.cast(h_sum[:, :r0_tot], dtype=ax.bf16, r=h_pair[:, :r0_tot])
            else:
                ax.dsl.mul(h_sum[:, :r0_tot], scale0_ocm, output_dtype=ax.bf16, r=h_pair[:, :r0_tot])
            if prescaled_flags[1]:
                ax.dsl.cast(h_sum[:, r0_tot:], dtype=ax.bf16, r=h_pair[:, r0_tot:])
            else:
                ax.dsl.mul(h_sum[:, r0_tot:], scale1_ocm, output_dtype=ax.bf16, r=h_pair[:, r0_tot:])
        if in_range_loop:
            _publish_for_readers(h_shocm, core_num)
        return h_pair

    if mode == "r" and core_num > 1 and r0_tot % core_num == 0 and r1_tot % core_num == 0:
        h_pair = ax.dsl.create_tensor((rows, r_sum), ax.bf16, ax.MemoryType.SHARED_OCM, name=tag)
        for idx, (a_ddr, s_ocm, hoisted, r_tot, col_off) in enumerate(
            ((lora_a0_ddr, scale0_ocm, hoisted0, r0_tot, 0), (lora_a1_ddr, scale1_ocm, hoisted1, r1_tot, r0_tot))
        ):
            r_pc = r_tot // core_num
            rc0 = core_id * r_pc
            dst = h_pair[:, col_off + rc0 : col_off + rc0 + r_pc]
            has_h = hoisted is not None and hoisted.a_ocm is not None and hoisted.a_shard_mode == "r"
            if has_h and hoisted.a_prescaled:
                _lora_matmul_a(x_ocm, hoisted.a_ocm, dst, name_prefix=f"{tag}_a{idx}")
            else:
                a_src = hoisted.a_ocm if has_h else a_ddr[rc0 : rc0 + r_pc, :]
                h_loc = ax.dsl.create_tensor((rows, r_pc), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_loc{idx}")
                _lora_matmul_a(x_ocm, a_src, h_loc, name_prefix=f"{tag}_a{idx}")
                # mul: h_loc [rows,r_pc] BF16, s_ocm [1] FP32 -> dst [rows,r_pc] BF16.
                ax.dsl.mul(h_loc, s_ocm, output_dtype=ax.bf16, r=dst)
        _publish_for_readers(h_pair, core_num)
        return h_pair

    # Private-OCM "full" fallback (core_num == 1, non-divisible ranks, or SHOCM budget exceeded).
    h_pair = ax.dsl.create_tensor((rows, r_sum), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_full")
    for idx, (a_ddr, s_ocm, hoisted, r_tot, col_off) in enumerate(
        ((lora_a0_ddr, scale0_ocm, hoisted0, r0_tot, 0), (lora_a1_ddr, scale1_ocm, hoisted1, r1_tot, r0_tot))
    ):
        dst = h_pair[:, col_off : col_off + r_tot]
        has_h = hoisted is not None and hoisted.a_ocm is not None and hoisted.a_shard_mode == "full"
        if has_h and hoisted.a_prescaled:
            _lora_matmul_a(x_ocm, hoisted.a_ocm, dst, name_prefix=f"{tag}_f{idx}")
        else:
            a_src = hoisted.a_ocm if has_h else a_ddr
            h_loc = ax.dsl.create_tensor((rows, r_tot), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_fl{idx}")
            _lora_matmul_a(x_ocm, a_src, h_loc, name_prefix=f"{tag}_f{idx}")
            # mul: h_loc [rows,r_tot] BF16, s_ocm [1] FP32 -> dst [rows,r_tot] BF16.
            ax.dsl.mul(h_loc, s_ocm, output_dtype=ax.bf16, r=dst)
    return h_pair


def ocm_add_lora_from_h_bf16(
    h_ocm,
    lora_b_ddr,
    oc_slice: slice,
    target_ocm,
    *,
    r_tile: int = LORA_RANK_TILE,
    hoisted_b_ocm=None,
    low_ocm: bool = False,
):
    """Accumulate ``h_ocm @ B[oc_slice, :]^T`` into ``target_ocm`` in bounded ``r_tile`` waves."""
    if hoisted_b_ocm is not None and not low_ocm:
        return _lora_matmul_b_add(h_ocm, hoisted_b_ocm, target_ocm, name_prefix="lora_hb")
    rows, rank = h_ocm.shape
    local_oc = oc_slice.stop - oc_slice.start
    for r0 in range(0, rank, r_tile):
        r1 = min(r0 + r_tile, rank)
        if low_ocm:
            _project(
                h_ocm[:, r0:r1],
                lora_b_ddr[oc_slice, r0:r1],
                (rows, local_oc),
                result=target_ocm,
                output_add_assign=True,
            )
        else:
            _lora_matmul_b_add(
                h_ocm[:, r0:r1],
                lora_b_ddr[oc_slice, r0:r1],
                target_ocm,
                name_prefix=f"lora_hb_r{r0}",
            )
    return target_ocm


def ocm_add_lora_bf16(
    x_ocm,
    lora_a_ddr,
    lora_b_ddr,
    scale_ocm,
    oc_slice: slice,
    target_ocm,
    *,
    core_id: int = 0,
    core_num: int = 1,
    r_tile: int = LORA_RANK_TILE,
    use_shocm: bool = False,
    in_range_loop: bool = False,
    hoisted: Optional[HoistedBf16LoRA] = None,
    tag: str = "lora_oc",
):
    """In-place add ``scale * ((x_ocm @ A^T) @ B[oc_slice]^T)`` to ``target_ocm`` in OCM.

    Streams over ``rank`` in bounded ``r_tile`` blocks so wide ranks (e.g. ``R=256/512``)
    never materialize a full ``[R, IC]`` weight matrix in OCM. Prefers IC-sharded ``A``
    when ``use_shocm=True`` and ``core_num > 1`` so all 4 CONV processors execute full-width
    ``N=r_len`` in parallel. Pass ``in_range_loop=True`` inside ``ax.dsl.range`` so a
    post-read release ``pub``/``sub`` prevents WAR overwrite on the next loop iteration.
    """
    rank = lora_a_ddr.shape[0]
    if hoisted is not None and rank <= r_tile and (hoisted.a_ocm is not None or hoisted.b_ocm is not None):
        h_tile = _project_lora_h_tile(
            x_ocm,
            lora_a_ddr,
            scale_ocm,
            core_id=core_id,
            core_num=core_num,
            use_shocm=use_shocm,
            in_range_loop=in_range_loop,
            hoisted=hoisted,
            tag=f"{tag}_r0",
        )
        b_src = hoisted.b_ocm if hoisted.b_ocm is not None else lora_b_ddr[oc_slice, :]
        _lora_matmul_b_add(h_tile, b_src, target_ocm, name_prefix=f"{tag}_b")
        if in_range_loop and h_tile.memory_type == ax.MemoryType.SHARED_OCM:
            _publish_for_readers(h_tile, core_num)
        return target_ocm

    for r0 in range(0, rank, r_tile):
        r1 = min(r0 + r_tile, rank)
        h_tile = _project_lora_h_tile(
            x_ocm,
            lora_a_ddr[r0:r1, :],
            scale_ocm,
            core_id=core_id,
            core_num=core_num,
            use_shocm=use_shocm,
            in_range_loop=in_range_loop,
            hoisted=None,
            tag=f"{tag}_r{r0}",
        )
        _lora_matmul_b_add(h_tile, lora_b_ddr[oc_slice, r0:r1], target_ocm, name_prefix=f"{tag}_b{r0}")
        if in_range_loop and h_tile.memory_type == ax.MemoryType.SHARED_OCM:
            # Prevent WAR overwrite on the next ax.dsl.range iteration before peers finish reading h_tile.
            _publish_for_readers(h_tile, core_num)
    return target_ocm


def shocm_ic_sharded_add_lora_bf16(
    x_local_ocm,
    lora_a_ddr,
    lora_b_ddr,
    scale_ocm,
    target_ocm,
    *,
    ic_slice: slice,
    oc_slice: slice,
    core_id: int,
    core_num: int,
    r_tile: int = LORA_RANK_TILE,
    in_range_loop: bool = False,
    hoisted_b_ocm=None,
    low_ocm: bool = False,
    tag: str = "lora_ic",
):
    """In-place add BF16 LoRA for an IC-sharded private-OCM activation ``x_local_ocm``.

    Designed for on-chip FFN FC2 (both LTX-2.5 GELU-tanh FFN and MiniMax-H3 SwiGLU FFN)
    where each core holds only ``x_local_ocm [rows, IC_per_core]`` in private OCM with
    zero DDR workspace. Streams ``rank`` in ``r_tile`` slices, computes ``h_part`` in
    private OCM, moves it into ``[core_num, rows, r_len]`` ``SHARED_OCM``, reduces
    serially in FP32, scales, and accumulates locally into ``target_ocm [rows, OC_per_core]``.
    When ``low_ocm=True`` (full-precision BF16 base FFN), uses small-tile ``_project``
    streaming to avoid starving base-weight OCM double-buffering.
    """
    rows = x_local_ocm.shape[0]
    rank = lora_a_ddr.shape[0]
    local_oc = oc_slice.stop - oc_slice.start
    for r0 in range(0, rank, r_tile):
        r1 = min(r0 + r_tile, rank)
        r_len = r1 - r0
        if low_ocm:
            h_part = _project(x_local_ocm, lora_a_ddr[r0:r1, ic_slice], (rows, r_len))
        else:
            h_part = ax.dsl.create_tensor((rows, r_len), ax.bf16, ax.MemoryType.OCM, name=f"{tag}_p{r0}")
            _lora_matmul_a(x_local_ocm, lora_a_ddr[r0:r1, ic_slice], h_part, name_prefix=f"{tag}_a{r0}")
        if core_num > 1:
            h_shocm = ax.dsl.create_tensor(
                (core_num, rows, r_len), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{tag}_r{r0}"
            )
            ax.dsl.move(h_part, r=h_shocm[core_id : core_id + 1].reshape(rows, r_len))
            _publish_for_readers(h_shocm, core_num)
            # cast/add: reduce core_num partial sums [core_num,rows,r_len] BF16 -> h_sum [rows,r_len] FP32.
            h_sum = ax.dsl.cast(h_shocm[0:1].reshape(rows, r_len), dtype=ax.fp32)
            for owner in range(1, core_num):
                h_sum = ax.dsl.add(
                    h_sum,
                    ax.dsl.cast(h_shocm[owner : owner + 1].reshape(rows, r_len), dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
            if in_range_loop:
                _publish_for_readers(h_shocm, core_num)
            # mul: h_sum [rows,r_len] FP32, scale_ocm [1] FP32 -> h_scaled [rows,r_len] BF16.
            h_scaled = ax.dsl.mul(h_sum, scale_ocm, output_dtype=ax.bf16)
        else:
            # mul: h_part [rows,r_len] BF16, scale_ocm [1] FP32 -> h_scaled [rows,r_len] BF16.
            h_scaled = ax.dsl.mul(h_part, scale_ocm, output_dtype=ax.bf16)
        if low_ocm:
            _project(
                h_scaled,
                lora_b_ddr[oc_slice, r0:r1],
                (rows, local_oc),
                result=target_ocm,
                output_add_assign=True,
            )
        else:
            b_src = hoisted_b_ocm if (hoisted_b_ocm is not None and rank <= r_tile) else lora_b_ddr[oc_slice, r0:r1]
            _lora_matmul_b_add(h_scaled, b_src, target_ocm, name_prefix=f"{tag}_b{r0}")
    return target_ocm


@ax.builder(
    run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")),
    dump_path=os.environ.get("MINIMAX_H3_LORA_LINEAR_DUMP_PATH", "/tmp/minimax_h3_lora_linear"),
    dump_dsl_perf=bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
    enable_cache=not bool(int(os.environ.get("DUMP_DSL_PERF", 0))),
)
def standalone_lora_linear_bf16_kernel(
    x,
    base_out,
    lora_a,
    lora_b,
    lora_scale,
    output,
    row_tile,
    r_tile,
    add_base,
):
    """4-core standalone BF16 LoRA linear delta kernel (``[base_out +] scale * x @ A^T @ B^T``)."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert len(x.shape) == 2 and len(output.shape) == 2
    assert x.dtype == ax.bf16 and lora_a.dtype == ax.bf16 and lora_b.dtype == ax.bf16 and output.dtype == ax.bf16
    tokens, in_features = x.shape
    rank, a_in = lora_a.shape
    out_features, b_rank = lora_b.shape
    assert a_in == in_features and b_rank == rank and output.shape == (tokens, out_features)
    assert out_features % core_num == 0

    oc_per_core = out_features // core_num
    c0 = core_id * oc_per_core
    c1 = c0 + oc_per_core
    oc_slice = slice(c0, c1)
    scale_ocm = ax.dsl.load(lora_scale)
    hoisted = hoist_ocm_lora_bf16(
        lora_a,
        lora_b,
        scale_ocm,
        oc_slice=oc_slice,
        core_id=core_id,
        core_num=core_num,
        rows=row_tile,
        r_tile=r_tile,
        use_shocm=True,
        tag="lora_st",
    )
    use_shocm_x = bool(
        core_num > 1
        and in_features % core_num == 0
        and (in_features // core_num) % 16 == 0
        and row_tile * in_features * 2 <= 4 * 1024 * 1024
    )
    ic_per_core = in_features // core_num if use_shocm_x else in_features
    ic0 = core_id * ic_per_core
    ic1 = ic0 + ic_per_core
    full_tiles, tail_rows = divmod(tokens, row_tile)

    def _run_tile(x_tile, base_tile, rows_count: int, tag: str, *, in_range_loop: bool):
        if add_base:
            acc = base_tile
        else:
            acc = ax.dsl.zeros((rows_count, oc_per_core), dtype=ax.bf16)
        ocm_add_lora_bf16(
            x_tile,
            lora_a,
            lora_b,
            scale_ocm,
            oc_slice,
            acc,
            core_id=core_id,
            core_num=core_num,
            r_tile=r_tile,
            use_shocm=True,
            in_range_loop=in_range_loop,
            hoisted=hoisted,
            tag=tag,
        )
        return acc

    if full_tiles > 0:
        idx = _lora_scalar_i32(0, "lora_idx")
        start = _lora_scalar_i32(0, "lora_start")
        stop = _lora_scalar_i32(full_tiles, "lora_stop")
        step = _lora_scalar_i32(1, "lora_step")

        def body(tile_idx, output):
            rows = _lora_range_indices(tile_idx, start_offset=0, tile_size=row_tile, prefix="lora_r")
            if use_shocm_x:
                x_tile = ax.dsl.create_tensor((row_tile, in_features), ax.bf16, ax.MemoryType.SHARED_OCM, name="lx_sh")
                ax.dsl.index_select(x[:, ic0:ic1], rows, dim=0, r=x_tile[:, ic0:ic1])
                _publish_for_readers(x_tile, core_num)
            else:
                x_tile = ax.dsl.index_select(x, rows, dim=0)
            base_tile = ax.dsl.index_select(base_out[:, c0:c1], rows, dim=0) if add_base else None
            y_tile = _run_tile(x_tile, base_tile, row_tile, "lora_loop", in_range_loop=True)
            if use_shocm_x:
                _publish_for_readers(x_tile, core_num)
            ax.dsl.select_scatter(y_tile, rows, dim=0, r=output[:, c0:c1])
            return output

        ax.dsl.range(idx, start, stop, step, body, output)

    if tail_rows > 0:
        r0 = full_tiles * row_tile
        r1 = r0 + tail_rows
        if use_shocm_x:
            x_tile = ax.dsl.create_tensor((tail_rows, in_features), ax.bf16, ax.MemoryType.SHARED_OCM, name="lx_tail")
            ax.dsl.load(x[r0:r1, ic0:ic1], r=x_tile[:, ic0:ic1])
            _publish_for_readers(x_tile, core_num)
        else:
            x_tile = ax.dsl.load(x[r0:r1, :])
        base_tile = ax.dsl.load(base_out[r0:r1, c0:c1]) if add_base else None
        y_tile = _run_tile(x_tile, base_tile, tail_rows, "lora_tail", in_range_loop=False)
        ax.dsl.store(y_tile, r=output[r0:r1, c0:c1])
    return output


def run_standalone_lora_linear_bf16(
    x: torch.Tensor,
    lora: Bf16LoRAWeight,
    *,
    base_out: Optional[torch.Tensor] = None,
    core_num: int = 4,
    row_tile: int = LORA_STANDALONE_ROW_TILE,
    r_tile: int = LORA_RANK_TILE,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch standalone 4-core BF16 LoRA linear delta (optionally added onto ``base_out``)."""
    if core_num <= 0 or row_tile <= 0 or r_tile <= 0:
        raise ValueError("core_num, row_tile, and r_tile must be positive")
    x_c = x.contiguous()
    if x_c.ndim != 2 or x_c.dtype != torch.bfloat16 or x_c.numel() == 0:
        raise ValueError(f"x must be non-empty BF16 [T, IC], got shape={tuple(x_c.shape)} dtype={x_c.dtype}")
    tokens, in_features = x_c.shape
    out_features = lora.out_features
    if out_features % core_num:
        raise ValueError(f"out_features ({out_features}) must be divisible by core_num ({core_num})")
    a_c, b_c, s_c = validate_bf16_lora_weight("lora", lora, (out_features, in_features), device=x_c.device)
    assert a_c is not None and b_c is not None and s_c is not None

    add_base = base_out is not None
    if add_base:
        base_c = base_out.contiguous()
        _require_bf16("base_out", base_c, (tokens, out_features))
    else:
        base_c = torch.empty((1, 1), dtype=torch.bfloat16, device=x_c.device)

    out = torch.empty((tokens, out_features), dtype=torch.bfloat16, device=x_c.device) if output is None else output
    _require_bf16("output", out, (tokens, out_features))
    if not out.is_contiguous():
        raise ValueError("output must be contiguous")
    _check_same_device(x_c, lora_a=a_c, lora_b=b_c, lora_scale=s_c, base_out=base_c, output=out)
    ensure_brun_session()
    standalone_lora_linear_bf16_kernel[core_num](
        x_c,
        base_c,
        a_c,
        b_c,
        s_c,
        out,
        int(min(row_tile, tokens)),
        int(r_tile),
        bool(add_base),
    )
    return out
