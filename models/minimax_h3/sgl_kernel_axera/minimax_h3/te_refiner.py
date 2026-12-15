# SPDX-License-Identifier: Apache-2.0
"""H3 text conditioning: fixed-row projection, two bidirectional blocks and final RMSNorm."""

import os

import torch

import axnn.dsl as ax

from ax_kernels.minimax_h3_te.vit_common import core_tile_band
from ax_kernels.utils import linear

from .kernels import run_minimax_h3_rmsnorm
from .dense_attn_kernel import QUERY_GROUP_TILE, HEAD_DIM
from .refiner_stream import (
    minimax_h3_refiner_attention,
    minimax_h3_refiner_mlp,
    minimax_h3_refiner_qkv,
)
from sgl_kernel_axera.runtime import ensure_brun_session

COND_ROW_TILE = 128
COND_OC_TILE = 256
DEFAULT_MAX_TOKENS = 2560


# RUN_MODE env selects the execution channel: CRUN host check / BRUN board
# launch (same convention as the other minimax_h3 kernels; enable_cache stays
# at the builder default True so BRUN can load/compile its cache entry).
@ax.builder(run_mode=ax.RunMode(os.environ.get("RUN_MODE", "CRUN")))
def minimax_h3_te_cond_proj_kernel(x, weight, bias, out):
    """Record the TE refiner ``condition_proj``: [T, 5120] @ [5376, 5120].T + bias.

    Args:
        x: [T, 5120] BF16 TE hidden stream.
        weight: [5376, 5120] BF16 runtime weight (checkpoint layout [OC, IC]).
        bias: [5376] BF16.
        out: [T, 5376] BF16 DDR output.
    """
    token_count = x.shape[0]
    tile_count = -(-token_count // COND_ROW_TILE)
    band_lo, band_hi = core_tile_band(tile_count)
    for tile_index in range(band_lo, band_hi):
        row_start = tile_index * COND_ROW_TILE
        row_stop = min(row_start + COND_ROW_TILE, token_count)
        rows = row_stop - row_start
        tile = ax.dsl.load(x[row_start:row_stop]).reshape(rows, x.shape[1])
        projected = linear(
            tile,
            weight,
            None,
            "minimax_h3_te_cond_proj",
            output_dtype=ax.bf16,
            oc_tile_size=COND_OC_TILE,
        )
        projected = ax.dsl.add(
            projected,
            ax.dsl.load(bias).reshape(1, bias.shape[0]),
            output_dtype=ax.bf16,
        )
        ax.dsl.store(projected, r=out[row_start:row_stop])
    return out


def run_te_cond_proj(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Launch ``condition_proj``; x/weight/bias are BF16 device tensors."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [T, 5120]")
    if weight.shape[1] != x.shape[1] or weight.shape[0] != bias.shape[0]:
        raise ValueError(
            f"condition_proj weight {tuple(weight.shape)} / bias {tuple(bias.shape)} "
            f"do not match x {tuple(x.shape)}"
        )
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    minimax_h3_te_cond_proj_kernel[4](x, weight, bias, out)
    return out


def load_te_refiner_weights(shared_pt: str, device: str = "axera") -> dict:
    """Stage the refiner weights from ``shared.pt`` onto ``device`` (bf16).

    Staged serving reads the pack into the weight arena instead; the returned
    tree is only valid until the arena rewinds, so callers must not cache it
    across a phase exit.
    """
    from safetensors.torch import load_file
    from .arena import ensure_h3_arenas
    from .cmm_weights import load_pack, load_pack_into, pack_root

    root = pack_root(device)
    if root:
        weight_arena, _ = ensure_h3_arenas()
        if weight_arena is not None:
            return load_pack_into(weight_arena, root / "refiner.st")
        return load_pack(root / "refiner.st", device)

    sh = load_file(shared_pt)

    def w(name):
        return sh[name].to(torch.bfloat16).contiguous().to(device)

    blocks = []
    for i in range(2):
        p = f"tr.{i}."
        blocks.append(
            (
                w(p + "norm1.weight"),
                w(p + "norm2.weight"),
                w(p + "attn.qkv_proj"),
                w(p + "attn.q_norm.weight"),
                w(p + "attn.k_norm.weight"),
                w(p + "attn.out_proj"),
                w(p + "mlp.fc1"),
                w(p + "mlp.fc2"),
            )
        )
    return {
        "cond_weight": w("condition_proj.weight"),
        "cond_bias": w("condition_proj.bias"),
        "blocks": blocks,
        "final_norm": w("tr.final_norm"),
    }


def run_te_refiner_dsl(
    x: torch.Tensor, weights: dict, core_num: int = 4, *, max_tokens=DEFAULT_MAX_TOKENS
) -> torch.Tensor:
    """Run the full TE token refiner on the device.

    Args:
        x: [S, 5120] BF16 device tensor (the TE LLM output stream).
        weights: staged dict from :func:`load_te_refiner_weights`.
        core_num: core split for the refiner blocks (4 = production).
        max_tokens: compiled K/V capacity in rows; must be a multiple of 512.

    Returns:
        [S, 5376] BF16 device tensor (the DiT context).
    """
    chunk = QUERY_GROUP_TILE
    length = x.shape[0]
    if max_tokens % chunk or not 0 < length <= max_tokens:
        raise ValueError(f"expected 1..{max_tokens} rows and a whole-chunk capacity, got {length}")
    first = weights["blocks"][0]
    heads = first[5].shape[1] // HEAD_DIM
    if heads % core_num:
        raise ValueError("refiner stream needs equal head shards")
    ensure_brun_session()
    count = (length + chunk - 1) // chunk
    offsets = torch.arange(count, dtype=torch.int32).mul(chunk).to(torch.uint32).to(x.device)
    controls = torch.tensor([length, (count - 1) * chunk], dtype=torch.int32).to(x.device)
    hidden_chunks = []
    for start in range(0, length, chunk):
        tile = x[start : start + chunk]
        if tile.shape[0] < chunk:
            padded = x.new_ones((chunk, x.shape[1]))
            padded[: tile.shape[0]].copy_(tile)
            tile = padded
        hidden_chunks.append(run_te_cond_proj(tile, weights["cond_weight"], weights["cond_bias"]))
    shard = heads // core_num
    keys = x.new_empty((core_num, shard, max_tokens, HEAD_DIM))
    values = torch.empty_like(keys)
    queries = x.new_empty((count, core_num, chunk, shard, HEAD_DIM))
    scratch = torch.empty_like(queries[0])
    branch = torch.empty_like(hidden_chunks[0])
    residual = torch.empty_like(branch)
    ffn = x.new_empty((chunk, first[7].shape[1]))
    for norm1, norm2, qkv, qnorm, knorm, out, fc1, fc2 in weights["blocks"]:
        for index, hidden in enumerate(hidden_chunks):
            minimax_h3_refiner_qkv[core_num](
                hidden,
                norm1,
                qkv,
                qnorm,
                knorm,
                queries[index],
                keys,
                values,
                offsets[index : index + 1],
            )
        for index, hidden in enumerate(hidden_chunks):
            minimax_h3_refiner_attention[core_num](
                queries[index],
                keys,
                values,
                controls[:1],
                controls[1:],
                out,
                scratch,
                branch,
            )
            output = torch.empty_like(hidden)
            minimax_h3_refiner_mlp[core_num](hidden, branch, norm2, fc1, fc2, residual, ffn, output)
            hidden_chunks[index] = output
    return torch.cat(
        [run_minimax_h3_rmsnorm(tile, weights["final_norm"], core_num=core_num) for tile in hidden_chunks],
        dim=0,
    )[:length]
