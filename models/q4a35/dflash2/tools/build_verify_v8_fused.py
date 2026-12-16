#!/usr/bin/env python3
"""Compile qwen4_verify8_fused_v248320.axmodel (40-layer fused lossless Verify8 +
on-chip 5-layer DFlash2 fc tap + streaming NVFP4 LM Head/argmax) and pack the
DFlash2 runtime weight bank (dflash2_weights.bin + dflash2_manifest.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

_DF2_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_DF2_ROOT / "kernels"))
sys.path.insert(0, str(_DF2_ROOT / "tools"))
from qwen4_verify8_fused import qwen4_verify8_fused
from qwen4_verify8_ops import HIDDEN, T

BANKS_JSON = Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/qwen4exp-banks.json")
HF_DFLASH2 = Path("/data/junda/hf/Qwen4-35B-A3B-Dflash2")


def compile_verify8_fused(out_dir: Path, vocab: int = 248320, max_pages: int = 1024):
    out_dir.mkdir(parents=True, exist_ok=True)
    p_max = max_pages * 10
    print(f"=== Compiling qwen4_verify8_fused (40L, T={T}, V={vocab}, P_max={p_max}) ===", flush=True)
    t0 = time.time()
    c = qwen4_verify8_fused[4, 4].compile(
        # Runtime dynamic inputs
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),       # tok_embd_in
        torch.zeros((1, T, HIDDEN), dtype=torch.bfloat16),    # ple_embd
        torch.zeros((1,), dtype=torch.int32),                 # nprev_i
        torch.ones((1,), dtype=torch.float32),                # state_active_f
        torch.tensor([T], dtype=torch.int32),                 # verify_rows
        torch.arange(T, dtype=torch.int32),                   # positions
        torch.tensor([T], dtype=torch.int32),                 # kv_length
        torch.zeros((2,), dtype=torch.int32),                 # cache_location
        torch.arange(max_pages, dtype=torch.int32),           # pages
        torch.zeros((T, 32), dtype=torch.bfloat16),           # q_cos
        torch.zeros((T, 32), dtype=torch.bfloat16),           # q_sin
        torch.zeros((4, 32), dtype=torch.bfloat16),           # index_cos
        torch.zeros((4, 32), dtype=torch.bfloat16),           # index_sin
        torch.zeros((1,), dtype=torch.int32),                 # cos_block_base
        # Shared persistent state banks
        torch.zeros((30, 1, 32, 128, 128), dtype=torch.float32),      # gdn_state
        torch.zeros((30, 1, 3, 8192), dtype=torch.bfloat16),          # gdn_conv
        torch.zeros((1, 9, 8192), dtype=torch.bfloat16),              # ple_state
        torch.zeros((p_max, 2, 256, 2, 256), dtype=torch.bfloat16),   # qsa_cache
        torch.zeros((p_max, 64, 128), dtype=torch.bfloat16),          # qsa_index_cache
        torch.zeros((p_max, 4, 128), dtype=torch.bfloat16),           # qsa_raw_tail
        # Previous GDN rank-1 delta inputs
        torch.zeros((30, 32, T, 128), dtype=torch.bfloat16),          # prev_k_bank
        torch.zeros((30, 32, T, 128), dtype=torch.float32),           # prev_u_bank
        torch.zeros((30, 32, T), dtype=torch.float32),                # prev_g_bank
        torch.zeros((30, T, 8192), dtype=torch.bfloat16),             # prev_conv_bank
        # PLE weights
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        # HC attn/ffn/final weights
        torch.zeros((40, 8192), dtype=torch.float32),
        torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((40, 8192), dtype=torch.float32),
        torch.zeros((40, 256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 8192, 8), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 8), dtype=torch.float8_e8m0fnu),
        # GDN weights (30 layers)
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 4096, 1, 4), dtype=torch.bfloat16),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.zeros((30, 32), dtype=torch.float32),
        torch.ones((30, 128), dtype=torch.float32),
        torch.zeros((30, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((30, 2048, 256), dtype=torch.float8_e4m3fn),
        torch.ones((30, 1), dtype=torch.float32),
        # QSA weights (10 layers)
        torch.zeros((10, 8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 2048, 4096), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 2048, 128), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 640, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((10, 640, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 256), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        torch.zeros((10, 128), dtype=torch.float32),
        # MoE weights (40 layers)
        torch.zeros((40, 256, 2048), dtype=torch.bfloat16),
        torch.ones((40, 256), dtype=torch.float32),
        torch.ones((40, 1), dtype=torch.float32),
        torch.zeros((40, 2048, 1), dtype=torch.bfloat16),
        torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 2048, 512), dtype=torch.float8_e4m3fn),
        torch.zeros((40, 2048, 16), dtype=torch.float8_e8m0fnu),
        torch.zeros((40, 256, 1024, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 1024, 128), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256, 2), dtype=torch.float32),
        torch.zeros((40, 256, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((40, 256, 2048, 32), dtype=torch.float8_e4m3fn),
        torch.ones((40, 256), dtype=torch.float32),
        # DFlash2 fc + NVFP4 LM Head
        torch.zeros((5, 2048, 2048), dtype=torch.bfloat16),
        torch.zeros((vocab, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((vocab, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1,), dtype=torch.float32),
        # Outputs
        torch.zeros((T,), dtype=torch.int32),                  # argmax_ids_out
        torch.zeros((T,), dtype=torch.float32),                # argmax_vals_out
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),        # ctx_raw_out
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),        # h_final_out
        torch.zeros((T, 8192), dtype=torch.bfloat16),          # ple_norm_out
        torch.zeros((T, 10, 4, 128), dtype=torch.bfloat16),    # qsa_tail_rows_out
        torch.zeros((30, 32, T, 128), dtype=torch.bfloat16),   # out_k_bank
        torch.zeros((30, 32, T, 128), dtype=torch.float32),    # out_u_bank
        torch.zeros((30, 32, T), dtype=torch.float32),         # out_g_bank
        torch.zeros((30, T, 8192), dtype=torch.bfloat16),      # out_conv_bank
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_verify8_fused_v{vocab}.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED 40L VERIFY8 FUSED in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)
    return dst


def pack_dflash2_weights(out_dir: Path):
    """Pack RadixArk/Qwen4-35B-A3B-Dflash2 + NVFP4 lm_head into a clean 128B-aligned binary bank + JSON manifest."""
    from safetensors.torch import load_file
    from build_verify_draft import load_real_lm_head_nvfp4, permute_conv_proj, quantize_mxfp8

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Packing DFlash2 weights from {HF_DFLASH2} + {BANKS_JSON} ...", flush=True)
    w = load_file(str(HF_DFLASH2 / "model.safetensors"))
    lm_w, lm_s, lm_s2, _ = load_real_lm_head_nvfp4(BANKS_JSON)

    # Split fc.weight [2048, 10240] -> [5, 2048, 2048] BF16 (plane k corresponds to target tap k!)
    fc_5 = w["fc.weight"].to(torch.bfloat16).reshape(2048, 5, 2048).permute(1, 0, 2).contiguous()

    g_w, g_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.gate_proj.weight"] for i in range(5)]))
    u_w, u_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.up_proj.weight"] for i in range(5)]))
    d_w, d_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.down_proj.weight"] for i in range(5)]))

    npu_tensors = {
        "dflash_fc_w": fc_5,
        "hidden_norm_w": w["hidden_norm.weight"].to(torch.bfloat16),
        "input_norm_w": torch.stack([w[f"layers.{i}.input_layernorm.weight"] for i in range(5)]).to(torch.bfloat16),
        "post_norm_w": torch.stack([w[f"layers.{i}.post_attention_layernorm.weight"] for i in range(5)]).to(torch.bfloat16),
        "q_norm_w": torch.stack([w[f"layers.{i}.self_attn.q_norm.weight"] for i in range(5)]).to(torch.bfloat16),
        "k_norm_w": torch.stack([w[f"layers.{i}.self_attn.k_norm.weight"] for i in range(5)]).to(torch.bfloat16),
        "attn_conv_base": torch.stack([w[f"layers.{i}.attention_conv.base_kernel"] for i in range(5)]).to(torch.bfloat16),
        "mlp_conv_base": torch.stack([w[f"layers.{i}.mlp_conv.base_kernel"] for i in range(5)]).to(torch.bfloat16),
        "k_proj_w": torch.stack([w[f"layers.{i}.self_attn.k_proj.weight"] for i in range(5)]).to(torch.bfloat16),
        "v_proj_w": torch.stack([w[f"layers.{i}.self_attn.v_proj.weight"] for i in range(5)]).to(torch.bfloat16),
        "q_proj_w": torch.stack([w[f"layers.{i}.self_attn.q_proj.weight"] for i in range(5)]).to(torch.bfloat16),
        "o_proj_w": torch.stack([w[f"layers.{i}.self_attn.o_proj.weight"] for i in range(5)]).to(torch.bfloat16),
        "gate_proj_w": g_w, "gate_proj_s": g_s,
        "up_proj_w": u_w, "up_proj_s": u_s,
        "down_proj_w": d_w, "down_proj_s": d_s,
        "attn_conv_w": torch.stack([permute_conv_proj(w[f"layers.{i}.attention_conv.kernel_projection.weight"]) for i in range(5)]).to(torch.bfloat16),
        "mlp_conv_w": torch.stack([permute_conv_proj(w[f"layers.{i}.mlp_conv.kernel_projection.weight"]) for i in range(5)]).to(torch.bfloat16),
        "final_norm_w": w["norm.weight"].to(torch.bfloat16),
        "sel_hidden_w": w["candidate_selector.hidden_projection.weight"].to(torch.bfloat16),
        "lm_head_w": lm_w,
        "lm_head_s": lm_s,
        "lm_head_s2": lm_s2,
    }
    cpu_tensors = {
        "pred_codebook": w["candidate_selector.predecessor_codebook"].to(torch.bfloat16).contiguous(),
        "succ_codebook": w["candidate_selector.successor_codebook"].to(torch.bfloat16).contiguous(),
    }

    dt_str = {
        torch.float32: "f32",
        torch.bfloat16: "bf16",
        torch.float8_e4m3fn: "fp8",
        torch.float8_e8m0fnu: "e8m0",
        torch.float4_e2m1fn_x2: "fp4",
    }

    def write_pack(bin_path: Path, tensors: dict[str, torch.Tensor]) -> dict:
        index = {}
        off = 0
        with open(bin_path, "wb") as f:
            for name, t in tensors.items():
                raw = t.contiguous().view(torch.uint8).numpy().tobytes()
                pad = (128 - (off % 128)) % 128
                if pad:
                    f.write(b"\x00" * pad)
                    off += pad
                f.write(raw)
                index[name] = {
                    "off": off,
                    "bytes": len(raw),
                    "dtype": dt_str[t.dtype],
                    "shape": list(t.shape),
                    "file": bin_path.name,
                }
                off += len(raw)
        return index

    npu_bin = out_dir / "dflash2-npu-banks.bin"
    cpu_bin = out_dir / "dflash2-selector-cpu.bin"
    npu_idx = write_pack(npu_bin, npu_tensors)
    cpu_idx = write_pack(cpu_bin, cpu_tensors)

    cfg = json.loads((HF_DFLASH2 / "config.json").read_text())
    dc = cfg["dflash_config"]
    manifest = {
        "format": 1,
        "checkpoint": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "block_size": dc.get("block_size", 8),
        "mask_token_id": dc["mask_token_id"],
        "sliding_window": cfg.get("sliding_window", 2048),
        "rope_theta": cfg.get("rope_theta", 10_000_000.0),
        "target_layer_ids": dc["target_layer_ids"],
        "selector_rank": dc.get("selector_rank", 256),
        "selector_top_k": dc.get("selector_top_k", 16),
        "kernels": {
            "draft": "qwen4_dflash2_draft_fused_v248320.axmodel",
            "ctx_prefill": "qwen4_dflash2_ctx_prefill_c256.axmodel",
            "verify8": "qwen4_verify8_fused_v248320.axmodel",
        },
        "npu_banks": npu_idx,
        "cpu_banks": cpu_idx,
    }
    (out_dir / "dflash2-banks.json").write_text(json.dumps(manifest, indent=2))
    print(f"Packed NPU bank: {npu_bin} ({npu_bin.stat().st_size / 1048576:.1f} MiB)", flush=True)
    print(f"Packed CPU selector bank: {cpu_bin} ({cpu_bin.stat().st_size / 1048576:.1f} MiB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--out", default="/data/qtang/qwen4-work/dflash2/build")
    a = ap.parse_args()
    out = Path(a.out)
    if a.compile:
        compile_verify8_fused(out)
    if a.pack:
        pack_dflash2_weights(out)


if __name__ == "__main__":
    main()
