#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline 128x128 FP8-block quantization & CMM packing for LTX-2.5 Gemma-4 12B + Video Connector.

Produces a self-contained Ping-Pong CMM-direct-readable payload directory:
  <output_dir>/
    meta.json
    tokenizer/                    (copied tokenizer assets from gemma-dir)
    embed_tokens.safetensors      (BF16 [262144, 3840], 2.01 GB, sliced on CPU via safe_open)
    small_weights.bf16scale.cmm.st (64B-aligned CMM pack: all norms, scales, biases, gates, agg0)
    gemma_blocks/block{0..47}.pt  (contiguous FP8 u8 codes: attn + mlp + agg_next[i+1], ~240-258 MB)
    conn_blocks/block{0..7}.pt    (contiguous FP8 u8 codes: 8-layer video_embeddings_connector, ~201 MB)

Usage:
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tools/minimax_h3/pack_ltx25_gemma4_fp8block.py \
        --gemma-dir /data/lihongjie/MiniMax-H3/Lightricks/LTX-2.5-Pre-Trained/ltx-2.5-22b-gemma4-12b \
        --connector-ckpt /data/lihongjie/MiniMax-H3/Lightricks/LTX-2.5-Pre-Trained/ltx-2.5-22b-pt-bf16.safetensors \
        --output-dir /data/lihongjie/MiniMax-H3/two_stage_weights/ltx25_gemma4_fp8block
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "sgl-kernel-axera" / "python", REPO_ROOT / "ax-kernels", REPO_ROOT / "axnn"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sgl_kernel_axera.minimax_h3 import cmm_weights

FP8_BLOCK_SIZE = 128
FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
NUM_GEMMA_LAYERS = 48
NUM_CONN_LAYERS = 8

GEMMA_SLIDING_QUANT_KEYS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
GEMMA_FULL_QUANT_KEYS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
CONN_QUANT_KEYS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)


def quantize_fp8_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D [OC, IC] weight to 128x128 blockwise FP8 E4M3 codes (u8) + BF16 scales."""
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight, got {tuple(weight.shape)}")
    oc, ic = weight.shape
    if oc % FP8_BLOCK_SIZE != 0 or ic % FP8_BLOCK_SIZE != 0:
        raise ValueError(f"weight shape {(oc, ic)} not divisible by {FP8_BLOCK_SIZE}")
    w = weight.float().reshape(oc // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE, ic // FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    amax = w.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.bfloat16)
    inv_scale = (1.0 / scale.float()).unsqueeze(1).unsqueeze(3)
    q = (w * inv_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    codes_u8 = q.reshape(oc, ic).view(torch.uint8).contiguous()
    return codes_u8, scale.contiguous()


def _precompute_connector_rope(
    max_len: int = 1024, heads: int = 32, head_dim: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    inner_dim = heads * head_dim
    indices = torch.tensor(
        np.power(10000.0, np.linspace(0.0, 1.0, inner_dim // 2, dtype=np.float64)) * (math.pi / 2.0),
        dtype=torch.float32,
    )
    frac_pos = torch.arange(max_len, dtype=torch.float32) / 4096.0
    freqs = (frac_pos[:, None] * 2.0 - 1.0) * indices[None, :]  # [1024, 2048]
    cos = freqs.cos().to(torch.bfloat16).reshape(max_len, heads, head_dim // 2).contiguous()
    sin = freqs.sin().to(torch.bfloat16).reshape(max_len, heads, head_dim // 2).contiguous()
    return cos, sin


def _precompute_gemma4_rope(
    max_len: int, head_dim: int, theta: float, partial_rotary_factor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    pos_ids = torch.arange(max_len, dtype=torch.float32)
    rope_angles = int(partial_rotary_factor * head_dim // 2)
    inv_freq_rot = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / float(head_dim)))
    if rope_angles < head_dim // 2:
        inv_freq = torch.cat([inv_freq_rot, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)], dim=0)
    else:
        inv_freq = inv_freq_rot
    freqs = torch.outer(pos_ids, inv_freq)  # [T, D/2]
    return freqs.cos().to(torch.bfloat16).contiguous(), freqs.sin().to(torch.bfloat16).contiguous()


def pack_gemma4_connector(
    gemma_dir: Path,
    connector_ckpt: Path,
    output_dir: Path,
    *,
    max_length: int = 1024,
    quant_workers: int = 8,
) -> dict:
    t0 = time.perf_counter()
    gemma_dir = gemma_dir.expanduser().resolve(strict=True)
    connector_ckpt = connector_ckpt.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve()
    gemma_blocks_dir = output_dir / "gemma_blocks"
    conn_blocks_dir = output_dir / "conn_blocks"
    tok_dir = output_dir / "tokenizer"
    gemma_blocks_dir.mkdir(parents=True, exist_ok=True)
    conn_blocks_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    cfg_full = json.loads((gemma_dir / "config.json").read_text())
    text_cfg = cfg_full["text_config"]
    layer_types: list[str] = list(text_cfg["layer_types"])
    assert len(layer_types) == NUM_GEMMA_LAYERS, f"expected {NUM_GEMMA_LAYERS} layers, got {len(layer_types)}"
    assert int(text_cfg["hidden_size"]) == 3840
    assert int(text_cfg["intermediate_size"]) == 15360

    # 1. Copy tokenizer assets so output_dir is self-contained on board.
    copied_tok: list[str] = []
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
    ):
        src = gemma_dir / fname
        if src.is_file():
            shutil.copy2(src, tok_dir / fname)
            copied_tok.append(fname)
    print(f"[pack_gemma4] copied tokenizer files: {copied_tok}", flush=True)

    gemma_sf_path = gemma_dir / "model.safetensors"
    with safe_open(str(gemma_sf_path), framework="pt", device="cpu") as gsf, safe_open(
        str(connector_ckpt), framework="pt", device="cpu"
    ) as csf:
        # 2. Export embed_tokens.safetensors (2.01 GB BF16, CPU-sliced per request).
        emb_path = output_dir / "embed_tokens.safetensors"
        if not emb_path.is_file() or emb_path.stat().st_size == 0:
            t_emb = time.perf_counter()
            emb_w = gsf.get_tensor("model.language_model.embed_tokens.weight").to(torch.bfloat16).contiguous()
            save_file({"embed_tokens.weight": emb_w}, str(emb_path))
            del emb_w
            print(
                f"[pack_gemma4] saved embed_tokens.safetensors ({emb_path.stat().st_size / 1024**3:.2f} GiB) "
                f"in {time.perf_counter() - t_emb:.1f}s",
                flush=True,
            )
        else:
            print(f"[pack_gemma4] reusing existing {emb_path}", flush=True)

        # 3. Load video_aggregate_embed [4096, 3840*49] -> view [4096, 3840, 49] (interleaved!)
        t_agg = time.perf_counter()
        vid_agg_w = csf.get_tensor("text_embedding_projection.video_aggregate_embed.weight").view(
            4096, 3840, NUM_GEMMA_LAYERS + 1
        )
        vid_agg_b = (
            csf.get_tensor("text_embedding_projection.video_aggregate_embed.bias").to(torch.bfloat16).contiguous()
        )
        agg0_codes, agg0_scale = quantize_fp8_block128(vid_agg_w[:, :, 0].contiguous())
        print(
            f"[pack_gemma4] loaded video_aggregate_embed & quantized agg0 in {time.perf_counter() - t_agg:.1f}s",
            flush=True,
        )

        cos_sliding, sin_sliding = _precompute_gemma4_rope(max_length, 256, 10000.0, 1.0)
        cos_full, sin_full = _precompute_gemma4_rope(max_length, 512, 1000000.0, 0.25)
        cos_conn, sin_conn = _precompute_connector_rope(max_length, 32, 128)

        conn_registers = (
            csf.get_tensor("model.diffusion_model.video_embeddings_connector.learnable_registers")
            .to(torch.bfloat16)
            .contiguous()
        )
        shared_small: dict[str, torch.Tensor] = {
            "final_norm.weight": gsf.get_tensor("model.language_model.norm.weight").to(torch.bfloat16).contiguous(),
            "agg0.weight": agg0_codes.contiguous(),
            "agg0.weight_scale": agg0_scale.contiguous(),
            "agg.bias": vid_agg_b,
            "conn.learnable_registers": conn_registers,
            "rope.sliding.cos": cos_sliding,
            "rope.sliding.sin": sin_sliding,
            "rope.full.cos": cos_full,
            "rope.full.sin": sin_full,
            "rope.conn.cos": cos_conn,
            "rope.conn.sin": sin_conn,
        }

        # 4. Pack 48 Gemma-4 layers + interleaved video_aggregate_embed slices 1..48.
        gemma_small_blocks: list[dict[str, torch.Tensor]] = []
        gemma_block_sizes: list[int] = []
        gemma_block_code_keys: list[list[str]] = []

        with ThreadPoolExecutor(max_workers=quant_workers) as pool:
            for blk_idx in range(NUM_GEMMA_LAYERS):
                is_sliding = layer_types[blk_idx] == "sliding_attention"
                prefix = f"model.language_model.layers.{blk_idx}"
                qkeys = GEMMA_SLIDING_QUANT_KEYS if is_sliding else GEMMA_FULL_QUANT_KEYS

                # Read raw tensors and quantize in parallel across threads.
                raw_jobs: list[tuple[str, torch.Tensor]] = [
                    (qk, gsf.get_tensor(f"{prefix}.{qk}.weight")) for qk in qkeys
                ]
                raw_jobs.append(("agg_next", vid_agg_w[:, :, blk_idx + 1].contiguous()))

                futs = [(name, pool.submit(quantize_fp8_block128, t)) for name, t in raw_jobs]
                codes_out: dict[str, torch.Tensor] = {}
                small_blk: dict[str, torch.Tensor] = {}
                for name, fut in futs:
                    codes_u8, scale_bf16 = fut.result()
                    codes_out[f"{name}.weight"] = codes_u8
                    small_blk[f"{name}.weight_scale"] = scale_bf16
                del raw_jobs, futs

                # Norms and layer_scalar go into resident CMM small pack.
                for nk in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                    "layer_scalar",
                ):
                    small_blk[nk] = gsf.get_tensor(f"{prefix}.{nk}").to(torch.bfloat16).contiguous()

                blk_path = gemma_blocks_dir / f"block{blk_idx}.pt"
                save_file(codes_out, str(blk_path))
                gemma_small_blocks.append(small_blk)
                gemma_block_sizes.append(blk_path.stat().st_size)
                gemma_block_code_keys.append(list(codes_out.keys()))
                if blk_idx % 8 == 0 or blk_idx == NUM_GEMMA_LAYERS - 1:
                    print(
                        f"[pack_gemma4] gemma block {blk_idx:02d}/47 ({'sliding' if is_sliding else 'full   '}): "
                        f"{blk_path.stat().st_size / 1024**2:.1f} MiB (elapsed {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        del vid_agg_w

        # 5. Pack 8 video_embeddings_connector layers.
        conn_small_blocks: list[dict[str, torch.Tensor]] = []
        conn_block_sizes: list[int] = []
        conn_block_code_keys: list[list[str]] = []
        conn_prefix = "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks"

        with ThreadPoolExecutor(max_workers=quant_workers) as pool:
            for blk_idx in range(NUM_CONN_LAYERS):
                bp = f"{conn_prefix}.{blk_idx}"
                raw_jobs = [(qk, csf.get_tensor(f"{bp}.{qk}.weight")) for qk in CONN_QUANT_KEYS]
                futs = [(name, pool.submit(quantize_fp8_block128, t)) for name, t in raw_jobs]
                codes_out = {}
                small_blk = {}
                for name, fut in futs:
                    codes_u8, scale_bf16 = fut.result()
                    codes_out[f"{name}.weight"] = codes_u8
                    small_blk[f"{name}.weight_scale"] = scale_bf16
                del raw_jobs, futs

                for sk in (
                    "attn1.to_q.bias",
                    "attn1.to_k.bias",
                    "attn1.to_v.bias",
                    "attn1.to_out.0.bias",
                    "attn1.q_norm.weight",
                    "attn1.k_norm.weight",
                    "attn1.to_gate_logits.weight",
                    "attn1.to_gate_logits.bias",
                    "ff.net.0.proj.bias",
                    "ff.net.2.bias",
                ):
                    small_blk[sk] = csf.get_tensor(f"{bp}.{sk}").to(torch.bfloat16).contiguous()

                blk_path = conn_blocks_dir / f"block{blk_idx}.pt"
                save_file(codes_out, str(blk_path))
                conn_small_blocks.append(small_blk)
                conn_block_sizes.append(blk_path.stat().st_size)
                conn_block_code_keys.append(list(codes_out.keys()))
                print(
                    f"[pack_gemma4] conn  block {blk_idx:02d}/07: "
                    f"{blk_path.stat().st_size / 1024**2:.1f} MiB (elapsed {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    # 6. Write single 64B-aligned CMM pack for all small resident tensors (~25 MiB).
    small_pack_path = output_dir / "small_weights.bf16scale.cmm.st"
    cmm_weights.write_pack(
        small_pack_path,
        {
            "shared": shared_small,
            "gemma_blocks": gemma_small_blocks,
            "conn_blocks": conn_small_blocks,
        },
    )
    print(
        f"[pack_gemma4] saved small_weights.bf16scale.cmm.st " f"({small_pack_path.stat().st_size / 1024**2:.2f} MiB)",
        flush=True,
    )

    total_stream_bytes = sum(gemma_block_sizes) + sum(conn_block_sizes)
    meta = {
        "schema_version": 1,
        "model": "LTX-2.5-Gemma4-12B-VideoConnector-FP8Block128",
        "max_length": max_length,
        "hidden_size": 3840,
        "intermediate_size": 15360,
        "num_attention_heads": 16,
        "num_gemma_layers": NUM_GEMMA_LAYERS,
        "num_conn_layers": NUM_CONN_LAYERS,
        "layer_types": layer_types,
        "rms_norm_eps": float(text_cfg["rms_norm_eps"]),
        "fp8_block_size": FP8_BLOCK_SIZE,
        "gemma_source": str(gemma_dir),
        "connector_source": str(connector_ckpt),
        "embed_tokens_bytes": emb_path.stat().st_size,
        "small_cmm_pack_bytes": small_pack_path.stat().st_size,
        "max_block_bytes": max(max(gemma_block_sizes), max(conn_block_sizes)),
        "total_stream_bytes": total_stream_bytes,
        "gemma_block_code_keys": gemma_block_code_keys,
        "conn_block_code_keys": conn_block_code_keys,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[pack_gemma4] DONE in {time.perf_counter() - t0:.1f}s! "
        f"stream={total_stream_bytes / 1024**3:.2f} GiB, "
        f"small_pack={small_pack_path.stat().st_size / 1024**2:.1f} MiB, "
        f"max_slot={meta['max_block_bytes'] / 1024**2:.1f} MiB",
        flush=True,
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gemma-dir",
        type=Path,
        default=Path("/data/lihongjie/MiniMax-H3/Lightricks/LTX-2.5-Pre-Trained/ltx-2.5-22b-gemma4-12b"),
    )
    parser.add_argument(
        "--connector-ckpt",
        type=Path,
        default=Path("/data/lihongjie/MiniMax-H3/Lightricks/LTX-2.5-Pre-Trained/ltx-2.5-22b-pt-bf16.safetensors"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/lihongjie/MiniMax-H3/two_stage_weights/ltx25_gemma4_fp8block"),
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pack_gemma4_connector(args.gemma_dir, args.connector_ckpt, args.output_dir, quant_workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
