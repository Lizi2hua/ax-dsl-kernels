#!/usr/bin/env python3
"""Compile, pack real RadixArk/Qwen4-35B-A3B-Dflash2 weights, generate PyTorch golden
reference fixtures, and verify outputs from 10.126.35.209 for qwen4_dflash2_draft_fused.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/qtang/qwen4-work/dflash2/kernels")
from dflash2_draft_fused import (
    BLOCK,
    CORES,
    DRAFT_ROWS,
    GROUP_SIZE,
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    KV_RING_SLOTS,
    KV_SLOTS,
    KV_TILE,
    LAYERS,
    PREFILL_CHUNK,
    Q_HEADS,
    SEL_RANK,
    SEL_TOPK,
    qwen4_dflash2_ctx_prefill,
    qwen4_dflash2_draft_fused,
)
from sgl_kernel_axera.quantization import quantize_nvfp4


def quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., OC, IC] tensor to MXFP8 (E4M3 data + E8M0 per-32 exponent scale)."""
    orig_shape = w.shape
    oc, ic = orig_shape[-2], orig_shape[-1]
    assert ic % 32 == 0
    wf = w.float().reshape(-1, ic // 32, 32)
    amax = wf.abs().amax(dim=-1).clamp_min(1e-30)
    # E4M3 max normal is 448.0; pick power-of-two exponent so amax / 2^exp <= 448
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    scale_f = torch.pow(2.0, exp)
    q = (wf / scale_f.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    e8m0_u8 = (exp.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8)
    s = e8m0_u8.view(torch.float8_e8m0fnu)
    return q.reshape(orig_shape).contiguous(), s.reshape(*orig_shape[:-1], ic // 32).contiguous()


def dequantize_mxfp8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    exp = s.view(torch.uint8).to(torch.int32) - 127
    scale_f = torch.pow(2.0, exp.float())
    return (q.float().reshape(*q.shape[:-1], q.shape[-1] // 32, 32) * scale_f.unsqueeze(-1)).reshape(q.shape)


def permute_conv_proj(w: torch.Tensor) -> torch.Tensor:
    """Permute [512, 2048] = [side2, tap2, 128_groups, 2048] -> [core4, side2, tap2, 32_groups, 2048] -> [512, 2048]."""
    assert w.shape == (512, HIDDEN)
    # Original layout: [side(2), tap(2), groups(128), H]
    g_per_core = 128 // CORES  # 32
    w5 = w.view(2, 2, CORES, g_per_core, HIDDEN)
    w_perm = w5.permute(2, 0, 1, 3, 4).contiguous()
    return w_perm.view(512, HIDDEN)


def compile_kernel(out_dir: Path, vocab: int = 248320):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Compiling qwen4_dflash2_draft_fused (L={LAYERS}, H={HIDDEN}, V={vocab}) ===", flush=True)
    t0 = time.time()
    compiled = qwen4_dflash2_draft_fused[4, 4].compile(
        # Dynamic inputs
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
        # Draft KV cache
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),  # draft_kv_k
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),  # draft_kv_v
        # Weights
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                      # hidden_norm_w
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),               # input_norm_w
        torch.ones((LAYERS, HIDDEN), dtype=torch.bfloat16),               # post_norm_w
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),             # q_norm_w
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),             # k_norm_w
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),        # attn_conv_base
        torch.zeros((LAYERS, 2, 2, HIDDEN), dtype=torch.bfloat16),        # mlp_conv_base
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),  # k_proj_w
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),  # v_proj_w
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),               # q_proj_w (BF16)
        torch.zeros((LAYERS, HIDDEN, HIDDEN), dtype=torch.bfloat16),               # o_proj_w (BF16)
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),           # gate_proj_w
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),    # gate_proj_s
        torch.zeros((LAYERS, INTER, HIDDEN), dtype=torch.float8_e4m3fn),           # up_proj_w
        torch.zeros((LAYERS, INTER, HIDDEN // 32), dtype=torch.float8_e8m0fnu),    # up_proj_s
        torch.zeros((LAYERS, HIDDEN, INTER), dtype=torch.float8_e4m3fn),           # down_proj_w
        torch.zeros((LAYERS, HIDDEN, INTER // 32), dtype=torch.float8_e8m0fnu),    # down_proj_s
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),                  # attn_conv_w (BF16)
        torch.zeros((LAYERS, 512, HIDDEN), dtype=torch.bfloat16),                  # mlp_conv_w (BF16)
        torch.ones((HIDDEN,), dtype=torch.bfloat16),                               # final_norm_w
        torch.zeros((SEL_RANK, HIDDEN), dtype=torch.bfloat16),                     # sel_hidden_w
        torch.zeros((vocab, HIDDEN // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),  # lm_head_w
        torch.zeros((vocab, HIDDEN // 16), dtype=torch.float8_e4m3fn),             # lm_head_s
        torch.ones((1,), dtype=torch.float32),                                     # lm_head_s2
        # Outputs
        torch.zeros((DRAFT_ROWS, SEL_TOPK), dtype=torch.float32),         # top16_vals_out
        torch.zeros((DRAFT_ROWS, SEL_TOPK), dtype=torch.int32),           # top16_ids_out
        torch.zeros((DRAFT_ROWS, SEL_RANK), dtype=torch.float32),         # sel_hidden_out
        torch.zeros((DRAFT_ROWS, HIDDEN), dtype=torch.bfloat16),          # h7_out
    )
    dt = time.time() - t0
    dst = out_dir / f"qwen4_dflash2_draft_fused_v{vocab}.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"COMPILED OK in {dt:.1f}s -> {dst} ({dst.stat().st_size:,} bytes)", flush=True)

    print(f"=== Compiling qwen4_dflash2_ctx_prefill (C={PREFILL_CHUNK}, L={LAYERS}) ===", flush=True)
    t1 = time.time()
    compiled_pre = qwen4_dflash2_ctx_prefill[4, 4].compile(
        torch.zeros((PREFILL_CHUNK, HIDDEN), dtype=torch.bfloat16),
        torch.full((PREFILL_CHUNK,), KV_SLOTS, dtype=torch.int32),
        torch.zeros((PREFILL_CHUNK, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((PREFILL_CHUNK, HEAD_DIM), dtype=torch.bfloat16),
        torch.ones((HIDDEN,), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS * HEAD_DIM, HIDDEN), dtype=torch.bfloat16),
        torch.ones((LAYERS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16),
        torch.zeros((CORES,), dtype=torch.int32),
    )
    dt2 = time.time() - t1
    dst_pre = out_dir / f"qwen4_dflash2_ctx_prefill_c{PREFILL_CHUNK}.axmodel"
    shutil.copy2(str(compiled_pre), dst_pre)
    print(f"COMPILED OK in {dt2:.1f}s -> {dst_pre} ({dst_pre.stat().st_size:,} bytes)", flush=True)
    return dst


def save_tensor_bin(path: Path, t: torch.Tensor):
    raw = t.contiguous().view(torch.uint8).numpy().tobytes()
    path.write_bytes(raw)


def load_real_lm_head_nvfp4(banks_json: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load target MXFP8 lm_head from qwen4exp-banks.bin and quantize to NVFP4."""
    meta = json.loads(banks_json.read_text())
    b_w = meta["banks"]["lm_head"]
    b_s = meta["banks"]["lm_head_scale"]
    bin_path = banks_json.parent / b_w["file"]
    with open(bin_path, "rb") as f:
        f.seek(b_w["off"])
        w_u8 = np.frombuffer(f.read(b_w["bytes"]), dtype=np.uint8).copy()
        f.seek(b_s["off"])
        s_u8 = np.frombuffer(f.read(b_s["bytes"]), dtype=np.uint8).copy()
    w_fp8 = torch.from_numpy(w_u8).view(torch.float8_e4m3fn).reshape(b_w["shape"])
    s_e8m0 = torch.from_numpy(s_u8).view(torch.float8_e8m0fnu).reshape(b_s["shape"])
    w_bf16 = dequantize_mxfp8(w_fp8, s_e8m0).to(torch.bfloat16)
    w_fp4, w_s, w_s2 = quantize_nvfp4(w_bf16)
    return w_fp4, w_s, w_s2.reshape(1).float(), w_bf16


def build_golden_fixture(hf_dir: Path, banks_json: Path, fix_dir: Path, kv_tiles: int = 1):
    """Build real-weight binary inputs for ax_kernel_bench + exact PyTorch BF16 reference outputs."""
    from safetensors.torch import load_file
    sys.path.insert(0, "/data/junda/work/qsmall/q4a35/build/df1")
    from df1_ref import DFlash2Draft, build_rope_cache

    fix_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading real RadixArk/Qwen4-35B-A3B-Dflash2 from {hf_dir} ...", flush=True)
    w = load_file(str(hf_dir / "model.safetensors"))
    ref_model = DFlash2Draft(hf_dir, weights=w, device="cpu")

    print("Quantizing real target lm_head to NVFP4 ...", flush=True)
    lm_w, lm_s, lm_s2, lm_bf16 = load_real_lm_head_nvfp4(banks_json)

    # Stack and quantize 5-layer weights
    input_norm_w = torch.stack([w[f"layers.{i}.input_layernorm.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    post_norm_w = torch.stack([w[f"layers.{i}.post_attention_layernorm.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    q_norm_w = torch.stack([w[f"layers.{i}.self_attn.q_norm.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    k_norm_w = torch.stack([w[f"layers.{i}.self_attn.k_norm.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    attn_conv_base = torch.stack([w[f"layers.{i}.attention_conv.base_kernel"] for i in range(LAYERS)]).to(torch.bfloat16)
    mlp_conv_base = torch.stack([w[f"layers.{i}.mlp_conv.base_kernel"] for i in range(LAYERS)]).to(torch.bfloat16)
    k_proj_w = torch.stack([w[f"layers.{i}.self_attn.k_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    v_proj_w = torch.stack([w[f"layers.{i}.self_attn.v_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16)

    q_w = torch.stack([w[f"layers.{i}.self_attn.q_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    o_w = torch.stack([w[f"layers.{i}.self_attn.o_proj.weight"] for i in range(LAYERS)]).to(torch.bfloat16)
    g_w, g_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.gate_proj.weight"] for i in range(LAYERS)]))
    u_w, u_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.up_proj.weight"] for i in range(LAYERS)]))
    d_w, d_s = quantize_mxfp8(torch.stack([w[f"layers.{i}.mlp.down_proj.weight"] for i in range(LAYERS)]))
    ac_w = torch.stack([permute_conv_proj(w[f"layers.{i}.attention_conv.kernel_projection.weight"]) for i in range(LAYERS)]).to(torch.bfloat16)
    mc_w = torch.stack([permute_conv_proj(w[f"layers.{i}.mlp_conv.kernel_projection.weight"]) for i in range(LAYERS)]).to(torch.bfloat16)

    # Build a realistic test state: 32 prior context tokens + 3 newly accepted ctx tokens -> anchor_pos = 35
    g = torch.Generator().manual_seed(1234)
    n_prev = 32
    n_new = 3
    anchor_pos = n_prev + n_new
    cos_all, sin_all = build_rope_cache(4096, HEAD_DIM, 10_000_000.0, torch.device("cpu"))

    # Simulate pre-fc target aux features (already projected by fc.weight -> ctx_raw_all [35, 2048])
    ctx_raw_all = (torch.randn((anchor_pos, HIDDEN), generator=g) * 0.5).to(torch.bfloat16)
    ctx_norm_all = torch.stack([
        (ctx_raw_all[t].float() * torch.rsqrt(ctx_raw_all[t].float().pow(2).mean() + 1e-6)).to(torch.bfloat16) * w["hidden_norm.weight"]
        for t in range(anchor_pos)
    ])
    full_ctx_kv = ref_model.context_kv(ctx_norm_all, torch.arange(anchor_pos))

    # Populate draft_kv_k/v with ONLY the first 32 tokens (let the fused kernel append tokens 32..34!)
    draft_kv_k = torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16)
    draft_kv_v = torch.zeros((LAYERS, KV_HEADS, KV_RING_SLOTS, HEAD_DIM), dtype=torch.bfloat16)
    for li in range(LAYERS):
        ck, cv = full_ctx_kv[li]  # [35, 2, 128]
        draft_kv_k[li, :, :n_prev, :] = ck[:n_prev].transpose(0, 1)
        draft_kv_v[li, :, :n_prev, :] = cv[:n_prev].transpose(0, 1)

    ctx_raw_in = torch.zeros((BLOCK, HIDDEN), dtype=torch.bfloat16)
    ctx_raw_in[:n_new] = ctx_raw_all[n_prev:anchor_pos]
    ctx_slots = torch.full((BLOCK,), KV_SLOTS, dtype=torch.int32)
    ctx_slots[:n_new] = torch.arange(n_prev, anchor_pos, dtype=torch.int32)
    ctx_pos_in = torch.full((BLOCK,), -1, dtype=torch.int32)
    ctx_pos_in[:n_new] = torch.arange(n_prev, anchor_pos, dtype=torch.int32)
    ctx_pos_arr = torch.zeros((BLOCK,), dtype=torch.long)
    ctx_pos_arr[:n_new] = torch.arange(n_prev, anchor_pos)
    ctx_cos = cos_all[ctx_pos_arr].to(torch.bfloat16)
    ctx_sin = sin_all[ctx_pos_arr].to(torch.bfloat16)

    # Historical committed slots only (new ctx rows are attended in-OCM and scattered post-barrier!)
    kv_pos = torch.full((KV_SLOTS,), -1, dtype=torch.int32)
    kv_pos[:n_prev] = torch.arange(n_prev, dtype=torch.int32)

    noise_pos = torch.arange(anchor_pos, anchor_pos + BLOCK, dtype=torch.int32)
    noise_cos = cos_all[noise_pos.long()].to(torch.bfloat16)
    noise_sin = sin_all[noise_pos.long()].to(torch.bfloat16)
    noise_embd = (torch.randn((BLOCK, HIDDEN), generator=g) * 0.15).to(torch.bfloat16)

    # Exact PyTorch BF16 reference forward
    with torch.no_grad():
        x_ref = noise_embd.clone()
        for blk, (ck, cv) in zip(ref_model.blocks, full_ctx_kv):
            x_ref = blk.forward(x_ref, noise_pos.long(), ck, cv, cos_all, sin_all)
        h8_ref = (x_ref.float() * torch.rsqrt(x_ref.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * w["norm.weight"]
        h7_ref = h8_ref[1:]
        sel_ref = F.linear(h7_ref, w["candidate_selector.hidden_projection.weight"]).float()
        logits_ref = F.linear(h7_ref, lm_bf16).float()
        vals_ref, ids_ref = torch.topk(logits_ref, SEL_TOPK, dim=-1)

    in_dir = fix_dir / "in"
    ref_dir = fix_dir / "ref"
    in_dir.mkdir(exist_ok=True)
    ref_dir.mkdir(exist_ok=True)

    inputs = {
        "noise_embd": noise_embd,
        "ctx_raw": ctx_raw_in,
        "ctx_slots": ctx_slots,
        "ctx_pos": ctx_pos_in,
        "ctx_cos": ctx_cos,
        "ctx_sin": ctx_sin,
        "noise_cos": noise_cos,
        "noise_sin": noise_sin,
        "kv_pos": kv_pos,
        "noise_pos": noise_pos,
        "kv_tiles_active": torch.tensor([kv_tiles], dtype=torch.int32),
        "draft_kv_k": draft_kv_k,
        "draft_kv_v": draft_kv_v,
        "hidden_norm_w": w["hidden_norm.weight"].to(torch.bfloat16),
        "input_norm_w": input_norm_w,
        "post_norm_w": post_norm_w,
        "q_norm_w": q_norm_w,
        "k_norm_w": k_norm_w,
        "attn_conv_base": attn_conv_base,
        "mlp_conv_base": mlp_conv_base,
        "k_proj_w": k_proj_w,
        "v_proj_w": v_proj_w,
        "q_proj_w": q_w,
        "o_proj_w": o_w,
        "gate_proj_w": g_w, "gate_proj_s": g_s,
        "up_proj_w": u_w, "up_proj_s": u_s,
        "down_proj_w": d_w, "down_proj_s": d_s,
        "attn_conv_w": ac_w,
        "mlp_conv_w": mc_w,
        "final_norm_w": w["norm.weight"].to(torch.bfloat16),
        "sel_hidden_w": w["candidate_selector.hidden_projection.weight"].to(torch.bfloat16),
        "lm_head_w": lm_w,
        "lm_head_s": lm_s,
        "lm_head_s2": lm_s2,
    }
    for name, tensor in inputs.items():
        save_tensor_bin(in_dir / f"{name}.bin", tensor)

    torch.save({
        "h7_ref": h7_ref,
        "sel_ref": sel_ref,
        "vals_ref": vals_ref,
        "ids_ref": ids_ref.to(torch.int32),
    }, ref_dir / "golden.pt")
    print(f"Saved {len(inputs)} binary inputs -> {in_dir} and golden.pt -> {ref_dir}", flush=True)


def compare_outputs(ref_pt: Path, out_dir: Path):
    ref = torch.load(ref_pt, weights_only=True)
    h7_got = torch.from_numpy(np.frombuffer((out_dir / "h7_out.bin").read_bytes(), dtype=np.uint16).copy()).view(torch.bfloat16).reshape(DRAFT_ROWS, HIDDEN)
    sel_got = torch.from_numpy(np.frombuffer((out_dir / "sel_hidden_out.bin").read_bytes(), dtype=np.float32).copy()).reshape(DRAFT_ROWS, SEL_RANK)
    vals_got = torch.from_numpy(np.frombuffer((out_dir / "top16_vals_out.bin").read_bytes(), dtype=np.float32).copy()).reshape(DRAFT_ROWS, SEL_TOPK)
    ids_got = torch.from_numpy(np.frombuffer((out_dir / "top16_ids_out.bin").read_bytes(), dtype=np.int32).copy()).reshape(DRAFT_ROWS, SEL_TOPK)

    h7_cos = F.cosine_similarity(h7_got.float(), ref["h7_ref"].float(), dim=-1)
    sel_cos = F.cosine_similarity(sel_got.float(), ref["sel_ref"].float(), dim=-1)
    top1_match = int((ids_got[:, 0] == ref["ids_ref"][:, 0]).sum().item())
    overlap = sum(len(set(ids_got[r].tolist()) & set(ref["ids_ref"][r].tolist())) for r in range(DRAFT_ROWS))
    val_max_diff = (vals_got - ref["vals_ref"]).abs().max().item()
    print(f"h7_out   cos: mean={h7_cos.mean():.6f} min={h7_cos.min():.6f} per_row={[round(x,5) for x in h7_cos.tolist()]}")
    print(f"sel_hid  cos: mean={sel_cos.mean():.6f} min={sel_cos.min():.6f}")
    print(f"top16   match: top1={top1_match}/{DRAFT_ROWS}, top16_overlap={overlap}/{DRAFT_ROWS * SEL_TOPK}, top1_ids_got={ids_got[:,0].tolist()} vs ref={ref['ids_ref'][:,0].tolist()}")
    print(f"top16_vals max_abs_diff={val_max_diff:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--out", default="/data/qtang/qwen4-work/dflash2/build")
    ap.add_argument("--hf-dir", default="/data/junda/hf/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--banks-json", default="/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/qwen4exp-banks.json")
    ap.add_argument("--kv-tiles", type=int, default=1)
    ap.add_argument("--board-out", default="/data/qtang/qwen4-work/dflash2/build/draft_out")
    a = ap.parse_args()
    out = Path(a.out)
    if a.compile:
        compile_kernel(out)
    if a.fixture:
        build_golden_fixture(Path(a.hf_dir), Path(a.banks_json), out / "draft_fix", kv_tiles=a.kv_tiles)
    if a.compare:
        compare_outputs(out / "draft_fix/ref/golden.pt", Path(a.board_out))


if __name__ == "__main__":
    main()
