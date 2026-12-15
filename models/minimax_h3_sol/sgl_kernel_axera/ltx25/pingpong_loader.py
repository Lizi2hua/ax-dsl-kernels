# SPDX-License-Identifier: Apache-2.0
"""Arena-backed Form-B Ping-Pong loader for LTX-2.5 22B FP8-block payloads.

Reuses ``CmmArena`` (weight_arena) and ``DitPingPongStreamer`` so that the 48
transformer blocks (~370 MiB FP8 codes each, 17.3 GiB total) stream through
two fixed 370 MiB Ping-Pong slots (~0.72 GiB CMM) while small scales, norms,
biases, and global embeddings (~1.2 GiB) remain resident inside ``weight_arena``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from sgl_kernel_axera.minimax_h3 import cmm_weights
from sgl_kernel_axera.minimax_h3.cmm_weights import FileWeightGroup, tensor_header
from sgl_kernel_axera.minimax_h3.gc_utils import fast_gc_collect
from sgl_kernel_axera.minimax_h3.pingpong import DitPingPongStreamer

from .fp8_linear import LTX25FP8BlockLinear

logger = logging.getLogger(__name__)

LTX25_SMALL_CMM_PACK_ENV = "H3_TWO_STAGE_LTX_SMALL_CMM_PACK"
LTX25_SMALL_CMM_PACK_FILENAME = "small_weights.bf16scale.cmm.st"


def default_ltx25_small_cmm_pack_path(payload_dir: str | Path) -> Path:
    return Path(payload_dir).expanduser().resolve() / LTX25_SMALL_CMM_PACK_FILENAME


def resolve_ltx25_small_cmm_pack_path(payload_dir: str | Path) -> Path | None:
    if os.environ.get("H3_STAGE2_CMM_PACK", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return None
    env_override = os.environ.get(LTX25_SMALL_CMM_PACK_ENV, "").strip()
    if env_override:
        p = Path(env_override).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"{LTX25_SMALL_CMM_PACK_ENV} points to missing pack file: {p}")
        return p
    sibling = default_ltx25_small_cmm_pack_path(payload_dir)
    if sibling.is_file():
        return sibling
    return None


def build_ltx25_small_cmm_pack(
    payload_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Pack ``shared.pt`` + all non-FP8 small tensors from ``blocks/block*.pt``
    into a single 64B-aligned ``h3_layout_v1`` CMM pack for direct disk->CMM load.

    ``*.weight_scale`` tensors are pre-cast to ``scale_dtype`` (default BF16) to
    eliminate per-layer runtime ``.to(torch.bfloat16)`` copies.
    """
    root = Path(payload_dir).expanduser().resolve(strict=True)
    meta = json.loads((root / "meta.json").read_text())
    num_blocks = int(meta["num_blocks"])
    quantized_stems = {s[: -len(".weight")] for s in meta["quantized_suffixes"] if s.endswith(".weight")}
    dst = Path(output_path).expanduser() if output_path is not None else default_ltx25_small_cmm_pack_path(root)
    dst.parent.mkdir(parents=True, exist_ok=True)

    shared_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(root / "shared.pt"), framework="pt", device="cpu") as sf:
        for k in sorted(sf.keys()):
            shared_tensors[k] = sf.get_tensor(k).contiguous()

    blocks_tensors: list[dict[str, torch.Tensor]] = []
    for blk_idx in range(num_blocks):
        blk_path = root / "blocks" / f"block{blk_idx}.pt"
        blk_dict: dict[str, torch.Tensor] = {}
        with safe_open(str(blk_path), framework="pt", device="cpu") as bf:
            for k in sorted(bf.keys()):
                if k.endswith(".weight") and k[: -len(".weight")] in quantized_stems:
                    continue
                t = bf.get_tensor(k)
                if k.endswith(".weight_scale"):
                    t = t.to(dtype=scale_dtype)
                blk_dict[k] = t.contiguous()
        blocks_tensors.append(blk_dict)

    cmm_weights.write_pack(dst, {"shared": shared_tensors, "blocks": blocks_tensors})
    return dst


def _resolve_parent_and_leaf(root: nn.Module, attr_path: str) -> tuple[nn.Module, str]:
    parts = attr_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _replace_with_fp8_linear(block: nn.Module, stem: str, core_num: int = 4) -> LTX25FP8BlockLinear:
    parent, leaf = _resolve_parent_and_leaf(block, stem)
    old = getattr(parent, leaf)
    if isinstance(old, LTX25FP8BlockLinear):
        return old
    in_f = getattr(old, "in_features", None) or getattr(old, "input_size", None)
    out_f = getattr(old, "out_features", None) or getattr(old, "output_size", None)
    has_bias = getattr(old, "bias", None) is not None
    if in_f is None or out_f is None:
        raise TypeError(f"Expected Linear-like module at {stem}, got {type(old).__name__}")
    fp8_mod = LTX25FP8BlockLinear(in_f, out_f, has_bias=has_bias, core_num=core_num)
    fp8_mod.return_tuple = type(old).__name__ in (
        "ColumnParallelLinear",
        "RowParallelLinear",
        "ReplicatedLinear",
    )
    setattr(parent, leaf, fp8_mod)
    return fp8_mod


def _stage_tensor(tensor: torch.Tensor, arena, device: torch.device) -> torch.Tensor:
    src = tensor.contiguous()
    if arena is not None:
        dst = arena.alloc_tensor(src.shape, src.dtype)
        dst.copy_(src)
        return dst
    return src.to(device=device)


@dataclass
class LTX25PingPongContext:
    """Holds the active Ping-Pong streamer and metadata for a staged LTX-2.5 session."""

    streamer: DitPingPongStreamer
    meta: dict[str, Any]
    num_blocks: int

    def close(self) -> None:
        self.streamer.close()


def load_ltx25_fp8block_staged(
    model: nn.Module,
    payload_dir: str | Path,
    *,
    arena=None,
    device: str | torch.device = "axera",
    core_num: int = 4,
    param_mapper=None,
    glue_on_cpu: bool = False,
) -> LTX25PingPongContext:
    """Stage LTX-2.5 FP8-block weights into ``arena`` with dual-slot Ping-Pong streaming.

    Parameters
    ----------
    model:
        An ``LTX2VideoTransformer3DModel`` (or compatible module with ``transformer_blocks``).
    payload_dir:
        Directory produced by ``tools/minimax_h3/pack_ltx25_fp8block.py``.
    arena:
        Optional ``CmmArena`` (weight_arena). When provided, both resident small
        tensors and the two 370 MiB Ping-Pong slots are carved from ``arena``.
    """
    root = Path(payload_dir).expanduser().resolve(strict=True)
    meta = json.loads((root / "meta.json").read_text())
    num_blocks = int(meta["num_blocks"])
    quantized_stems = {s[: -len(".weight")] for s in meta["quantized_suffixes"] if s.endswith(".weight")}
    dev = torch.device(device)

    # Try direct single-blob CMM pack for shared + all 48 blocks' small weights.
    packed_small = None
    pack_path = None
    if not glue_on_cpu and dev.type == "axera" and cmm_weights._direct_reads_requested():
        pack_path = resolve_ltx25_small_cmm_pack_path(root)
        if pack_path is not None:
            if arena is not None:
                packed_small = cmm_weights.load_pack_into(arena, pack_path)
            else:
                packed_small = cmm_weights.load_pack(pack_path, device=dev)
            if (
                not isinstance(packed_small, dict)
                or "shared" not in packed_small
                or "blocks" not in packed_small
                or len(packed_small["blocks"]) < num_blocks
            ):
                raise ValueError(f"Invalid LTX-2.5 small CMM pack: {pack_path}")
            logger.info(
                "LTX-2.5 small weights loaded directly from CMM pack %s (arena=%s)",
                pack_path,
                arena is not None,
            )

    # 1) Load global shared weights into arena (or CPU when glue_on_cpu=True).
    shared_sd: dict[str, torch.Tensor] = {}
    if packed_small is not None:
        for k, t in packed_small["shared"].items():
            mapped = param_mapper(k)[0] if param_mapper is not None else k
            shared_sd[mapped] = t
    else:
        shared_path = root / "shared.pt"
        with safe_open(str(shared_path), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                mapped = param_mapper(k)[0] if param_mapper is not None else k
                t = sf.get_tensor(k)
                shared_sd[mapped] = t.contiguous() if glue_on_cpu else _stage_tensor(t, arena, dev)
                del t
    missing_shared, unexpected_shared = model.load_state_dict(shared_sd, strict=False, assign=True)
    n_shared = len(shared_sd)
    del shared_sd
    if packed_small is None:
        fast_gc_collect()
    logger.info(
        "LTX-2.5 shared weights staged: %d loaded (missing=%d, unexpected=%d, cmm_pack=%s)",
        n_shared,
        len(missing_shared),
        len(unexpected_shared),
        packed_small is not None,
    )

    # 2) For each of the 48 blocks: replace quantized linears with LTX25FP8BlockLinear,
    #    stage small tensors (scales, norms, biases, gate logits, scale_shift_tables)
    #    into arena, and register the FP8 uint8 codes into a FileWeightGroup for Ping-Pong.
    blocks = model.transformer_blocks
    if len(blocks) < num_blocks:
        raise ValueError(f"model has {len(blocks)} blocks, payload has {num_blocks}")

    groups: list[FileWeightGroup] = []
    block_meta: list[list[tuple[str, str, int, tuple[int, ...]]]] = []

    for blk_idx in range(num_blocks):
        blk = blocks[blk_idx]
        blk_path = root / "blocks" / f"block{blk_idx}.pt"
        header, data_offset = tensor_header(blk_path)

        # Build FileWeightGroup covering ONLY the FP8 .weight uint8 tensors in this block.
        code_keys: list[str] = []
        per_block_entries: list[tuple[str, str, int, tuple[int, ...]]] = []
        small_sd: dict[str, torch.Tensor] = {}

        if packed_small is not None:
            for k in sorted(header.keys()):
                if k == "__metadata__":
                    continue
                if k.endswith(".weight") and k[: -len(".weight")] in quantized_stems:
                    code_keys.append(k)
            blk_packed = packed_small["blocks"][blk_idx]
            for k, t in blk_packed.items():
                if k.endswith(".weight_scale"):
                    stem = k[: -len(".weight_scale")]
                    mapped_stem = (
                        param_mapper(f"transformer_blocks.{blk_idx}.{stem}.weight")[0]
                        if param_mapper is not None
                        else f"transformer_blocks.{blk_idx}.{stem}.weight"
                    )
                    local_stem = mapped_stem.split(f"transformer_blocks.{blk_idx}.", 1)[-1]
                    if local_stem.endswith(".weight"):
                        local_stem = local_stem[: -len(".weight")]
                    fp8_mod = _replace_with_fp8_linear(blk, local_stem, core_num=core_num)
                    fp8_mod.weight_scale = t
                else:
                    mapped_full = (
                        param_mapper(f"transformer_blocks.{blk_idx}.{k}")[0]
                        if param_mapper is not None
                        else f"transformer_blocks.{blk_idx}.{k}"
                    )
                    local_key = mapped_full.split(f"transformer_blocks.{blk_idx}.", 1)[-1]
                    small_sd[local_key] = t
        else:
            with safe_open(str(blk_path), framework="pt", device="cpu") as bf:
                for k in sorted(bf.keys()):
                    if k.endswith(".weight") and k[: -len(".weight")] in quantized_stems:
                        code_keys.append(k)
                    elif k.endswith(".weight_scale"):
                        stem = k[: -len(".weight_scale")]
                        mapped_stem = (
                            param_mapper(f"transformer_blocks.{blk_idx}.{stem}.weight")[0]
                            if param_mapper is not None
                            else f"transformer_blocks.{blk_idx}.{stem}.weight"
                        )
                        # Strip leading transformer_blocks.{i}. and trailing .weight
                        local_stem = mapped_stem.split(f"transformer_blocks.{blk_idx}.", 1)[-1]
                        if local_stem.endswith(".weight"):
                            local_stem = local_stem[: -len(".weight")]
                        fp8_mod = _replace_with_fp8_linear(blk, local_stem, core_num=core_num)
                        fp8_mod.weight_scale = _stage_tensor(bf.get_tensor(k), arena, dev)
                    else:
                        mapped_full = (
                            param_mapper(f"transformer_blocks.{blk_idx}.{k}")[0]
                            if param_mapper is not None
                            else f"transformer_blocks.{blk_idx}.{k}"
                        )
                        local_key = mapped_full.split(f"transformer_blocks.{blk_idx}.", 1)[-1]
                        t = bf.get_tensor(k)
                        is_fp8_bias = k.endswith(".bias") and k[: -len(".bias")] in quantized_stems
                        if glue_on_cpu and not is_fp8_bias:
                            small_sd[local_key] = t.contiguous()
                        else:
                            small_sd[local_key] = _stage_tensor(t, arena, dev)

        missing_blk, unexpected_blk = blk.load_state_dict(small_sd, strict=False, assign=True)
        real_missing_blk = [k for k in missing_blk if not k.endswith(".weight")]
        if real_missing_blk or unexpected_blk:
            raise RuntimeError(
                f"LTX-2.5 block {blk_idx} weight mismatch: "
                f"missing={real_missing_blk[:10]}, unexpected={unexpected_blk[:10]}"
            )
        del small_sd
        if packed_small is None and (blk_idx + 1) % 8 == 0:
            fast_gc_collect()

        # Build FileWeightGroup covering the contiguous FP8 .weight uint8 span in this block.
        names: dict[str, str] = {}
        for k in code_keys:
            stem = k[: -len(".weight")]
            mapped_full = (
                param_mapper(f"transformer_blocks.{blk_idx}.{k}")[0]
                if param_mapper is not None
                else f"transformer_blocks.{blk_idx}.{k}"
            )
            local_stem = mapped_full.split(f"transformer_blocks.{blk_idx}.", 1)[-1]
            if local_stem.endswith(".weight"):
                local_stem = local_stem[: -len(".weight")]
            names[local_stem] = k

        group = FileWeightGroup(blk_path, header, data_offset, names, lazy_host=True)
        groups.append(group)
        for local_stem, k in names.items():
            shape = tuple(int(d) for d in header[k]["shape"])
            per_block_entries.append((local_stem, k, group.offsets[local_stem], shape))
        block_meta.append(per_block_entries)

    streamer = DitPingPongStreamer(groups, block_meta, arena)
    logger.info(
        "LTX-2.5 Ping-Pong armed: %d blocks, dual-slot %.1f MiB inside weight_arena",
        num_blocks,
        streamer.slot_bytes / 1024**2,
    )
    return LTX25PingPongContext(streamer=streamer, meta=meta, num_blocks=num_blocks)
