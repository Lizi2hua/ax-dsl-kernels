#!/usr/bin/env python3
"""Compile & pack Qwen3.8-Flash-Next DFlash2 Draft kernels and weights (100% lossless N0/N1)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernels"))
import axnn.dsl as ax
if os.environ.get("AX_DSL_NATIVE_DIR"): ax.__path__.insert(0, os.environ["AX_DSL_NATIVE_DIR"])
import axnn.dsl.cache as _ax_cache
import axnn.yamain.command.version as _ax_ver
_ax_ver.version = lambda: "up1214-q38fn-df2"
_ax_ver.commit = lambda: "1e41fafd7c"
_ax_cache.version = lambda: "up1214-q38fn-df2"
_ax_cache.commit = lambda: "1e41fafd7c"

from q38fn_dflash2_draft_fused import (
    BLOCK,
    CONV_TOTAL,
    CORES,
    DRAFT_ROWS,
    GROUP_SIZE,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    KV_WIDTH,
    LAYERS,
    PREFILL_CHUNK,
    Q_WIDTH,
    SEL_RANK,
    SEL_TOPK,
    q38fn_dflash2_ctx_prefill,
    q38fn_dflash2_draft_fused,
    q38fn_dflash2_tap_prefill,
)

ALIGN = 4096
VOCAB = 248320


def quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = w.shape
    ic = orig_shape[-1]
    assert ic % 32 == 0
    wf = w.float().reshape(-1, ic // 32, 32)
    amax = wf.abs().amax(dim=-1).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    scale_f = torch.pow(2.0, exp)
    q = (wf / scale_f.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    e8m0_u8 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    s = e8m0_u8.view(torch.float8_e8m0fnu)
    return q.reshape(orig_shape).contiguous(), s.reshape(*orig_shape[:-1], ic // 32).contiguous()


def permute_conv_proj(w: torch.Tensor) -> torch.Tensor:
    """Permute [640, 2560] = [side2, tap2, 160_groups, 2560] -> [core4, side2, tap2, 40_groups, 2560]."""
    assert w.shape == (CONV_TOTAL, HIDDEN), w.shape
    g_total = HIDDEN // GROUP_SIZE  # 160
    g_per_core = g_total // CORES   # 40
    w5 = w.view(2, 2, CORES, g_per_core, HIDDEN)
    return w5.permute(2, 0, 1, 3, 4).contiguous().view(CONV_TOTAL, HIDDEN)


def compile_all(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    print(f"=== Compiling q38fn_dflash2_draft_fused (L={LAYERS}, H={HIDDEN}, Q=32, KV=8, I={INTER}, V={VOCAB}) ===", flush=True)
    t0 = time.time()
    q38fn_dflash2_draft_fused.cache_path = out_dir / "cache"
    q38fn_dflash2_draft_fused.dump_path = out_dir / "dump"
    compiled = q38fn_dflash2_draft_fused[4, 4].compile(
        torch.zeros((BLOCK, HIDDEN), dtype=torch.bfloat16),               # noise_embd
        torch.zeros((BLOCK, HIDDEN), dtype=torch.bfloat16),               # ctx_raw
        torch.full((BLOCK,), KV_SLOTS, dtype=torch.int32),                # ctx_slots
        torch.full((BLOCK,), -1, dtype=torch.int32),                      # ctx_pos
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),             # ctx_cos
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),             # ctx_sin
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),             # noise_cos
        torch.zeros((BLOCK, HEAD_DIM), dtype=torch.bfloat16),             # noise_sin
        torch.full((KV_SLOTS,), -1, dtype=torch.int32),                   # kv_pos
        torch.arange(BLOCK, dtype=torch.int32),                           # noise_pos
        torch.tensor([1], dtype=torch.int32),                             # kv_tiles_active
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                      # hidden_norm_w
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),               # input_norm_w
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),               # post_norm_w
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),             # q_norm_w
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),             # k_norm_w
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),        # attn_conv_base
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),        # mlp_conv_base
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),    # k_proj_w
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),    # v_proj_w
        torch.zeros((LAYERS, Q_WIDTH, HIDDEN), dtype=torch.bfloat16),     # q_proj_w
        torch.zeros((LAYERS, HIDDEN, Q_WIDTH), dtype=torch.bfloat16),     # o_proj_w
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),
        torch.zeros((LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),
        torch.zeros((LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),  # attn_conv_w
        torch.zeros((LAYERS, CONV_TOTAL, HIDDEN), dtype=torch.bfloat16),  # mlp_conv_w
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                      # final_norm_w
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),            # sel_hidden_w
        torch.zeros((VOCAB, HIDDEN // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((VOCAB, HIDDEN // 16), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((DRAFT_ROWS, SEL_TOPK), dtype=torch.float32),
        torch.zeros((DRAFT_ROWS, SEL_TOPK), dtype=torch.int32),
        torch.zeros((DRAFT_ROWS, SEL_RANK), dtype=torch.float32),
        torch.zeros((DRAFT_ROWS, HIDDEN), dtype=torch.bfloat16),
    )
    dst = out_dir / f"q38fn_dflash2_draft_fused_v{VOCAB}.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"DRAFT COMPILED OK in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)

    print(f"=== Compiling q38fn_dflash2_ctx_prefill (C={PREFILL_CHUNK}) ===", flush=True)
    t1 = time.time()
    q38fn_dflash2_ctx_prefill.cache_path = out_dir / "cache"
    q38fn_dflash2_ctx_prefill.dump_path = out_dir / "dump"
    c_pre = q38fn_dflash2_ctx_prefill[4, 4].compile(
        torch.zeros((PREFILL_CHUNK, HIDDEN), dtype=torch.bfloat16),
        torch.full((PREFILL_CHUNK,), KV_SLOTS, dtype=torch.int32),
        torch.zeros((PREFILL_CHUNK, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((PREFILL_CHUNK, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((CORES,), dtype=torch.int32),
    )
    dst_pre = out_dir / f"q38fn_dflash2_ctx_prefill_c{PREFILL_CHUNK}.axmodel"
    shutil.copy2(str(c_pre), dst_pre)
    print(f"CTX_PREFILL COMPILED OK in {time.time()-t1:.1f}s -> {dst_pre} ({dst_pre.stat().st_size:,} bytes)", flush=True)

    print(f"=== Compiling q38fn_dflash2_tap_prefill (C={PREFILL_CHUNK}) ===", flush=True)
    t2 = time.time()
    q38fn_dflash2_tap_prefill.cache_path = out_dir / "cache"
    q38fn_dflash2_tap_prefill.dump_path = out_dir / "dump"
    c_tap = q38fn_dflash2_tap_prefill[4, 4].compile(
        torch.zeros((5, PREFILL_CHUNK, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((5, HIDDEN, HIDDEN), dtype=torch.bfloat16),
        torch.full((PREFILL_CHUNK,), KV_SLOTS, dtype=torch.int32),
        torch.zeros((PREFILL_CHUNK, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((PREFILL_CHUNK, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_WIDTH, HIDDEN), dtype=torch.bfloat16),
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((CORES,), dtype=torch.int32),
    )
    dst_tap = out_dir / f"q38fn_dflash2_tap_prefill_c{PREFILL_CHUNK}.axmodel"
    shutil.copy2(str(c_tap), dst_tap)
    print(f"TAP_PREFILL COMPILED OK in {time.time()-t2:.1f}s -> {dst_tap} ({dst_tap.stat().st_size:,} bytes)", flush=True)


def pack_weights(hf_dir: Path, out_dir: Path):
    from safetensors.torch import load_file
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Packing DFlash2 weights from {hf_dir} ...", flush=True)
    w = load_file(str(hf_dir / "model.safetensors"))

    g_w, g_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.gate_proj.weight"] for i in range(LAYERS)]))
    u_w, u_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.up_proj.weight"] for i in range(LAYERS)]))
    d_w, d_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.down_proj.weight"] for i in range(LAYERS)]))

    # fc.weight [2560, 12800] -> [5, 2560, 2560] BF16 (5 target layers [5, 15, 25, 35, 45])
    fc_w = w["fc.weight"].to(torch.bfloat16).reshape(HIDDEN, 5, HIDDEN).permute(1, 0, 2).contiguous()

    npu_tensors = {
        "dflash_fc_w": fc_w,
        "hidden_norm_w": w["hidden_norm.weight"].to(torch.bfloat16).contiguous(),
        "input_norm_w": torch.stack([w[f"layers.{i}.input_layernorm.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "post_norm_w": torch.stack([w[f"layers.{i}.post_attention_layernorm.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "q_norm_w": torch.stack([w[f"layers.{i}.self_attn.q_norm.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "k_norm_w": torch.stack([w[f"layers.{i}.self_attn.k_norm.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "attn_conv_base": torch.stack([w[f"layers.{i}.attention_conv.base_kernel"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "mlp_conv_base": torch.stack([w[f"layers.{i}.mlp_conv.base_kernel"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "k_proj_w": torch.stack([w[f"layers.{i}.self_attn.k_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "v_proj_w": torch.stack([w[f"layers.{i}.self_attn.v_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "q_proj_w": torch.stack([w[f"layers.{i}.self_attn.q_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "o_proj_w": torch.stack([w[f"layers.{i}.self_attn.o_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "gate_proj_w": g_w, "gate_proj_s": g_s,
        "up_proj_w": u_w, "up_proj_s": u_s,
        "down_proj_w": d_w, "down_proj_s": d_s,
        "attn_conv_w": torch.stack([permute_conv_proj(w[f"layers.{i}.attention_conv.kernel_projection.weight"]) for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "mlp_conv_w": torch.stack([permute_conv_proj(w[f"layers.{i}.mlp_conv.kernel_projection.weight"]) for i in range(LAYERS)]).to(torch.bfloat16).contiguous(),
        "final_norm_w": w["norm.weight"].to(torch.bfloat16).contiguous(),
        "sel_hidden_w": w["candidate_selector.hidden_projection.weight"].to(torch.bfloat16).contiguous(),
    }

    npu_meta = {}
    off = 0
    with open(out_dir / "dflash2-npu-banks.bin", "wb") as f:
        for name, t in npu_tensors.items():
            raw = t.contiguous().view(torch.uint8).numpy().tobytes()
            off = (off + ALIGN - 1) // ALIGN * ALIGN
            f.seek(off)
            f.write(raw)
            npu_meta[name] = {
                "off": off,
                "bytes": len(raw),
                "shape": list(t.shape),
                "dtype": str(t.dtype).replace("torch.", ""),
            }
            off += len(raw)

    cpu_tensors = {
        "pred_codebook": w["candidate_selector.predecessor_codebook"].to(torch.bfloat16).contiguous(),
        "succ_codebook": w["candidate_selector.successor_codebook"].to(torch.bfloat16).contiguous(),
    }
    cpu_meta = {}
    coff = 0
    with open(out_dir / "dflash2-selector-cpu.bin", "wb") as f:
        for name, t in cpu_tensors.items():
            raw = t.contiguous().view(torch.uint8).numpy().tobytes()
            coff = (coff + ALIGN - 1) // ALIGN * ALIGN
            f.seek(coff)
            f.write(raw)
            cpu_meta[name] = {
                "off": coff,
                "bytes": len(raw),
                "shape": list(t.shape),
                "dtype": str(t.dtype).replace("torch.", ""),
            }
            coff += len(raw)

    meta = {
        "format": "q38fn-dflash2-v1",
        "hidden_size": HIDDEN,
        "num_layers": LAYERS,
        "num_q_heads": 32,
        "num_kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "intermediate_size": INTER,
        "vocab_size": VOCAB,
        "block_size": BLOCK,
        "kv_slots": KV_SLOTS,
        "kv_ring_slots": KV_RING_SLOTS,
        "mask_token_id": 248077,
        "rope_theta": 10000.0,
        "target_layer_ids": [5, 15, 25, 35, 45],
        "npu_file": "dflash2-npu-banks.bin",
        "npu_bytes": off,
        "cpu_file": "dflash2-selector-cpu.bin",
        "cpu_bytes": coff,
        "npu_banks": npu_meta,
        "cpu_banks": cpu_meta,
    }
    (out_dir / "dflash2-banks.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"PACKED OK: npu={off/1048576:.1f} MiB, cpu={coff/1048576:.1f} MiB -> {out_dir / 'dflash2-banks.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "build"))
    ap.add_argument("--hf-dir", default=os.environ.get("Q38FN_DFLASH2_HF_DIR", ""))
    a = ap.parse_args()
    out = Path(a.out)
    if a.compile:
        compile_all(out)
    if a.pack:
        pack_weights(Path(a.hf_dir), out)


if __name__ == "__main__":
    main()
