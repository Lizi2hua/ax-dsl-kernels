#!/usr/bin/env python3
"""Compile, generate real-weight Qwen4 fixtures + exact PyTorch oracles, and compare
board outputs for all 3 Verify8 core operators (GDN, QSA, HC+PLE+EP4-MoE).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/qtang/qwen4-work/dflash2/kernels")
from verify8_op_tests import (
    test_gdn_verify8_kernel,
    test_hc_ple_moe_verify8_kernel,
    test_qsa_verify8_kernel,
)

BANKS_JSON = Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/qwen4exp-banks.json")
T = 8
HIDDEN = 2048


def save_bin(path: Path, t: torch.Tensor):
    path.write_bytes(t.contiguous().view(torch.uint8).numpy().tobytes())


def load_bank_slice(meta: dict, root: Path, name: str, layer_slice: slice | None = None) -> torch.Tensor:
    b = meta[name]
    dt_map = {
        "f32": (torch.float32, 4),
        "bf16": (torch.bfloat16, 2),
        "fp8": (torch.float8_e4m3fn, 1),
        "e8m0": (torch.float8_e8m0fnu, 1),
        "fp4": (torch.float4_e2m1fn_x2, 1),
    }
    tdt, elem_b = dt_map[b["dtype"]]
    shape = list(b["shape"])
    row0_bytes = math.prod(shape[1:]) * elem_b if len(shape) > 1 else elem_b
    with open(root / b["file"], "rb") as f:
        if layer_slice is not None:
            start = layer_slice.start or 0
            stop = layer_slice.stop or shape[0]
            f.seek(b["off"] + start * row0_bytes)
            raw = np.frombuffer(f.read((stop - start) * row0_bytes), dtype=np.uint8).copy()
            shape[0] = stop - start
        else:
            f.seek(b["off"])
            raw = np.frombuffer(f.read(b["bytes"]), dtype=np.uint8).copy()
    return torch.from_numpy(raw).view(tdt).reshape(shape)


def dequant_mxfp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    exp = s.view(torch.uint8).to(torch.int32) - 127
    sf = torch.pow(2.0, exp.float())
    return (w.float().reshape(*w.shape[:-1], w.shape[-1] // 32, 32) * sf.unsqueeze(-1)).reshape(w.shape)


_FP4_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant_nvfp4(w_packed: torch.Tensor, s: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    u8 = w_packed.view(torch.uint8)
    lo = _FP4_LUT[(u8 & 0x0F).long()]
    hi = _FP4_LUT[((u8 >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_packed.shape[:-1], w_packed.shape[-1] * 2)
    sf = s.float() * s2.float().reshape(*([1] * (s.ndim - 1)), 1) if s2.numel() == 1 else s.float() * s2.float()
    return (vals.reshape(*vals.shape[:-1], vals.shape[-1] // 16, 16) * sf.unsqueeze(-1)).reshape(vals.shape)


def rms_norm_ref(x: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * gain.float()).to(torch.bfloat16)


def partial_rope_ref(x: torch.Tensor, cos32: torch.Tensor, sin32: torch.Tensor, rdim: int = 64) -> torch.Tensor:
    half = rdim // 2
    x0 = x[..., :half].float()
    x1 = x[..., half:rdim].float()
    c = cos32.float()
    s = sin32.float()
    r0 = (x0 * c - x1 * s).to(torch.bfloat16)
    r1 = (x1 * c + x0 * s).to(torch.bfloat16)
    if rdim < x.shape[-1]:
        return torch.cat([r0, r1, x[..., rdim:]], dim=-1)
    return torch.cat([r0, r1], dim=-1)


# ---------------------------------------------------------------------------
# Compile standalone operator kernels
# ---------------------------------------------------------------------------

def compile_gdn(out_dir: Path):
    print("=== Compiling test_gdn_verify8 ===", flush=True)
    t0 = time.time()
    c = test_gdn_verify8_kernel[4, 4].compile(
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((1, 1, 32, 128, 128), dtype=torch.float32),
        torch.zeros((1, 1, 3, 8192), dtype=torch.bfloat16),
        torch.zeros((1, 32, T, 128), dtype=torch.bfloat16),
        torch.zeros((1, 32, T, 128), dtype=torch.float32),
        torch.zeros((1, 32, T), dtype=torch.float32),
        torch.zeros((1, T, 8192), dtype=torch.bfloat16),
        torch.zeros((1, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1, 1), dtype=torch.float32),
        torch.zeros((1, 2048, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 2048, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1, 1), dtype=torch.float32),
        torch.zeros((1, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1, 1), dtype=torch.float32),
        torch.zeros((1, 4096, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 4096, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1, 1), dtype=torch.float32),
        torch.zeros((1, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((1, 32, 2048), dtype=torch.bfloat16),
        torch.zeros((1, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((1, 2048, 1, 4), dtype=torch.bfloat16),
        torch.zeros((1, 4096, 1, 4), dtype=torch.bfloat16),
        torch.zeros((1, 32), dtype=torch.float32),
        torch.zeros((1, 32), dtype=torch.float32),
        torch.ones((1, 128), dtype=torch.float32),
        torch.zeros((1, 2048, 2048), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 2048, 256), dtype=torch.float8_e4m3fn),
        torch.ones((1, 1), dtype=torch.float32),
        # Outputs
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((1, 32, T, 128), dtype=torch.bfloat16),
        torch.zeros((1, 32, T, 128), dtype=torch.float32),
        torch.zeros((1, 32, T), dtype=torch.float32),
        torch.zeros((1, T, 8192), dtype=torch.bfloat16),
    )
    dst = out_dir / "test_gdn_verify8.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED GDN in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_qsa(out_dir: Path):
    print("=== Compiling test_qsa_verify8 ===", flush=True)
    t0 = time.time()
    c = test_qsa_verify8_kernel[4, 4].compile(
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((1,), dtype=torch.int32),
        torch.arange(T, dtype=torch.int32),
        torch.tensor([T], dtype=torch.int32),
        torch.tensor([T], dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.arange(32, dtype=torch.int32),
        torch.zeros((T, 32), dtype=torch.bfloat16),
        torch.zeros((T, 32), dtype=torch.bfloat16),
        torch.zeros((4, 32), dtype=torch.bfloat16),
        torch.zeros((4, 32), dtype=torch.bfloat16),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((200, 2, 256, 2, 256), dtype=torch.bfloat16),
        torch.zeros((200, 64, 128), dtype=torch.bfloat16),
        torch.zeros((200, 4, 128), dtype=torch.bfloat16),
        torch.zeros((1, 8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 2048, 4096), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 2048, 128), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 640, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 640, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 256), dtype=torch.float32),
        torch.zeros((1, 256), dtype=torch.float32),
        torch.zeros((1, 128), dtype=torch.float32),
        torch.zeros((1, 128), dtype=torch.float32),
        # Outputs
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((T, 10, 4, 128), dtype=torch.bfloat16),
    )
    dst = out_dir / "test_qsa_verify8.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED QSA in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


def compile_moe(out_dir: Path):
    print("=== Compiling test_hc_ple_moe_verify8 ===", flush=True)
    t0 = time.time()
    c = test_hc_ple_moe_verify8_kernel[4, 4].compile(
        torch.zeros((T, 4, HIDDEN), dtype=torch.float32),
        torch.zeros((1,), dtype=torch.int32),
        torch.tensor([T], dtype=torch.int32),
        torch.zeros((1, T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((8192, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((8192, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((2048, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192,), dtype=torch.float32),
        torch.zeros((8192, 1, 4), dtype=torch.bfloat16),
        torch.zeros((1, 9, 8192), dtype=torch.bfloat16),
        torch.zeros((1, 8192), dtype=torch.float32),
        torch.zeros((1, 256, 8192), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 256, 256), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 8192, 256), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 8192, 8), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 4, 8192), dtype=torch.bfloat16),
        torch.zeros((1, 256, 2048), dtype=torch.bfloat16),
        torch.ones((1, 256), dtype=torch.float32),
        torch.ones((1, 1), dtype=torch.float32),
        torch.zeros((1, 2048, 1), dtype=torch.bfloat16),
        torch.zeros((1, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 512, 2048), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 512, 64), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 2048, 512), dtype=torch.float8_e4m3fn),
        torch.zeros((1, 2048, 16), dtype=torch.float8_e8m0fnu),
        torch.zeros((1, 256, 1024, 1024), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 256, 1024, 128), dtype=torch.float8_e4m3fn),
        torch.ones((1, 256, 2), dtype=torch.float32),
        torch.zeros((1, 256, 2048, 256), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.zeros((1, 256, 2048, 32), dtype=torch.float8_e4m3fn),
        torch.ones((1, 256), dtype=torch.float32),
        # Outputs
        torch.zeros((T, 4, HIDDEN), dtype=torch.float32),
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((T, HIDDEN), dtype=torch.bfloat16),
        torch.zeros((T, 8192), dtype=torch.bfloat16),
    )
    dst = out_dir / "test_hc_ple_moe_verify8.axmodel"
    shutil.copy2(str(c), dst)
    print(f"COMPILED HC+PLE+MoE in {time.time()-t0:.1f}s -> {dst} ({dst.stat().st_size:,} B)", flush=True)


# ---------------------------------------------------------------------------
# Real-weight fixtures + exact PyTorch oracles
# ---------------------------------------------------------------------------

def make_gdn_fixture(fix_dir: Path):
    """Build 2-round GDN Verify8 fixture (Round 1 nprev=0 -> Round 2 nprev=5 partial accept & rollback)."""
    meta = json.loads(BANKS_JSON.read_text())["banks"]
    root = BANKS_JSON.parent
    sl = slice(0, 1)
    w_q, w_q_s, w_q_s2 = load_bank_slice(meta, root, "gdn_w_q", sl), load_bank_slice(meta, root, "gdn_w_q_scale", sl), load_bank_slice(meta, root, "gdn_w_q_scale2", sl)
    w_k, w_k_s, w_k_s2 = load_bank_slice(meta, root, "gdn_w_k", sl), load_bank_slice(meta, root, "gdn_w_k_scale", sl), load_bank_slice(meta, root, "gdn_w_k_scale2", sl)
    w_v, w_v_s, w_v_s2 = load_bank_slice(meta, root, "gdn_w_v", sl), load_bank_slice(meta, root, "gdn_w_v_scale", sl), load_bank_slice(meta, root, "gdn_w_v_scale2", sl)
    w_z, w_z_s, w_z_s2 = load_bank_slice(meta, root, "gdn_w_z", sl), load_bank_slice(meta, root, "gdn_w_z_scale", sl), load_bank_slice(meta, root, "gdn_w_z_scale2", sl)
    w_a, w_b = load_bank_slice(meta, root, "gdn_w_a", sl), load_bank_slice(meta, root, "gdn_w_b", sl)
    w_qc, w_kc, w_vc = load_bank_slice(meta, root, "gdn_w_q_conv", sl), load_bank_slice(meta, root, "gdn_w_k_conv", sl), load_bank_slice(meta, root, "gdn_w_v_conv", sl)
    a_log, dt_bias, o_norm = load_bank_slice(meta, root, "gdn_a_log", sl), load_bank_slice(meta, root, "gdn_dt_bias", sl), load_bank_slice(meta, root, "gdn_o_norm", sl)
    w_o, w_o_s, w_o_s2 = load_bank_slice(meta, root, "gdn_w_o", sl), load_bank_slice(meta, root, "gdn_w_o_scale", sl), load_bank_slice(meta, root, "gdn_w_o_scale2", sl)

    # Dequantized exact weights for serial FP32 oracle
    dq = dequant_nvfp4(w_q[0], w_q_s[0], w_q_s2[0])
    dk = dequant_nvfp4(w_k[0], w_k_s[0], w_k_s2[0])
    dv = dequant_nvfp4(w_v[0], w_v_s[0], w_v_s2[0])
    dz = dequant_nvfp4(w_z[0], w_z_s[0], w_z_s2[0])
    do = dequant_nvfp4(w_o[0], w_o_s[0], w_o_s2[0])

    g = torch.Generator().manual_seed(42)
    s0 = (torch.randn((32, 128, 128), generator=g) * 0.05).float()
    c0 = (torch.randn((3, 8192), generator=g) * 0.2).to(torch.bfloat16)
    x1 = (torch.randn((T, HIDDEN), generator=g) * 0.5).to(torch.bfloat16)
    x2 = (torch.randn((T, HIDDEN), generator=g) * 0.5).to(torch.bfloat16)

    def serial_gdn_oracle(x_in, state_in, conv_in):
        # Exact step-by-step serial FP32 recurrence
        qr = F.linear(x_in.float(), dq).to(torch.bfloat16)
        kr = F.linear(x_in.float(), dk).to(torch.bfloat16)
        vr = F.linear(x_in.float(), dv).to(torch.bfloat16)
        zr = F.linear(x_in.float(), dz).to(torch.bfloat16)
        ar = F.linear(x_in.float(), w_a[0].float())
        br = F.linear(x_in.float(), w_b[0].float())
        qkv_r = torch.cat([qr, kr, vr], dim=-1)  # [T, 8192]
        win = torch.cat([conv_in, qkv_r], dim=0)  # [3+T, 8192]
        wc_all = torch.cat([w_qc[0, :, 0, :], w_kc[0, :, 0, :], w_vc[0, :, 0, :]], dim=0).float()  # [8192, 4]
        conv_o = sum(win[k : k + T].float() * wc_all[:, k].unsqueeze(0) for k in range(4))
        conv_s = F.silu(conv_o.to(torch.bfloat16))
        qc = conv_s[:, :2048].reshape(T, 16, 128)
        kc = conv_s[:, 2048:4096].reshape(T, 16, 128)
        vc = conv_s[:, 4096:].reshape(T, 32, 128)
        qn = (qc.float() * torch.rsqrt(qc.float().pow(2).sum(-1, keepdim=True) + 1e-6) * (128 ** -0.5)).to(torch.bfloat16).repeat_interleave(2, dim=1)
        kn = (kc.float() * torch.rsqrt(kc.float().pow(2).sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).repeat_interleave(2, dim=1)
        g_t = -torch.exp(a_log[0].float()).unsqueeze(0) * F.softplus(ar + dt_bias[0].float().unsqueeze(0))  # [T, 32]
        beta_t = torch.sigmoid(br)  # [T, 32]
        S = state_in.clone()
        outs, states, us = [], [], []
        for t in range(T):
            S = S * torch.exp(g_t[t]).reshape(32, 1, 1)
            pred = torch.bmm(kn[t].unsqueeze(1).float(), S.to(torch.bfloat16).float()).squeeze(1)
            u = beta_t[t].unsqueeze(-1) * (vc[t].float() - pred)
            S = S + kn[t].float().unsqueeze(-1) * u.unsqueeze(1)
            o = torch.bmm(qn[t].unsqueeze(1).float(), S.to(torch.bfloat16).float()).squeeze(1)
            outs.append(o)
            states.append(S.clone())
            us.append(u)
        O = torch.stack(outs, dim=0)  # [T, 32, 128]
        On = rms_norm_ref(O, o_norm[0].reshape(1, 1, 128))
        Og = (On.float() * torch.sigmoid(zr.reshape(T, 32, 128).float())).to(torch.bfloat16).reshape(T, 4096)
        Y = F.linear(Og.float(), do).to(torch.bfloat16)
        # Return Y, per-step states, and delta tensors (k, u, g, qkv_r)
        return Y, states, kn.transpose(0, 1).contiguous(), torch.stack(us, dim=1).contiguous(), g_t.transpose(0, 1).contiguous(), qkv_r

    # Round 1: start from (s0, c0), nprev=0
    y1_ref, states1, k1, u1, g1, conv1 = serial_gdn_oracle(x1, s0, c0)
    # Round 2: accept ONLY nprev=5 tokens from Round 1 (rollback tokens 5,6,7!), then verify x2!
    nprev_r2 = 5
    s_after5 = states1[nprev_r2 - 1]
    c_after5 = torch.cat([c0, conv1], dim=0)[nprev_r2 : nprev_r2 + 3]
    y2_ref, _, _, _, _, _ = serial_gdn_oracle(x2, s_after5, c_after5)

    for rname, x_in, nprev_v, pk, pu, pg, pc in [
        ("r1", x1, 0, torch.zeros((1, 32, T, 128), dtype=torch.bfloat16), torch.zeros((1, 32, T, 128), dtype=torch.float32), torch.zeros((1, 32, T), dtype=torch.float32), torch.zeros((1, T, 8192), dtype=torch.bfloat16)),
        ("r2", x2, nprev_r2, k1.unsqueeze(0), u1.unsqueeze(0), g1.unsqueeze(0), conv1.unsqueeze(0)),
    ]:
        d = fix_dir / f"gdn_{rname}" / "in"
        d.mkdir(parents=True, exist_ok=True)
        tensors = {
            "x_mixed": x_in, "gdn_idx": torch.zeros((1,), dtype=torch.int32),
            "nprev_i": torch.tensor([nprev_v], dtype=torch.int32),
            "state_active_f": torch.ones((1,), dtype=torch.float32),
            "gdn_state": s0.reshape(1, 1, 32, 128, 128), "gdn_conv": c0.reshape(1, 1, 3, 8192),
            "prev_k_bank": pk, "prev_u_bank": pu, "prev_g_bank": pg, "prev_conv_bank": pc,
            "w_q": w_q, "w_q_s": w_q_s, "w_q_s2": w_q_s2,
            "w_k": w_k, "w_k_s": w_k_s, "w_k_s2": w_k_s2,
            "w_v": w_v, "w_v_s": w_v_s, "w_v_s2": w_v_s2,
            "w_z": w_z, "w_z_s": w_z_s, "w_z_s2": w_z_s2,
            "w_a": w_a, "w_b": w_b, "w_q_conv": w_qc, "w_k_conv": w_kc, "w_v_conv": w_vc,
            "a_log": a_log, "dt_bias": dt_bias, "o_norm": o_norm,
            "w_o": w_o, "w_o_s": w_o_s, "w_o_s2": w_o_s2,
        }
        for k, v in tensors.items():
            save_bin(d / f"{k}.bin", v)
    (fix_dir / "gdn_ref.pt").parent.mkdir(parents=True, exist_ok=True)
    torch.save({"y1_ref": y1_ref, "y2_ref": y2_ref, "u1_ref": u1, "k1_ref": k1, "g1_ref": g1}, fix_dir / "gdn_ref.pt")
    print("Generated GDN 2-round real-weight fixtures (r1 nprev=0, r2 nprev=5)!", flush=True)


def make_qsa_fixture(fix_dir: Path):
    """Build QSA Verify8 fixtures at ctx=512 (dense), ctx=2048 (dense boundary), and ctx=4096 (sparse)."""
    meta = json.loads(BANKS_JSON.read_text())["banks"]
    root = BANKS_JSON.parent
    sl = slice(0, 1)
    w_q, w_q_s = load_bank_slice(meta, root, "qsa_w_q", sl), load_bank_slice(meta, root, "qsa_w_q_scale", sl)
    w_k, w_k_s = load_bank_slice(meta, root, "qsa_w_k", sl), load_bank_slice(meta, root, "qsa_w_k_scale", sl)
    w_v, w_v_s = load_bank_slice(meta, root, "qsa_w_v", sl), load_bank_slice(meta, root, "qsa_w_v_scale", sl)
    w_o, w_o_s = load_bank_slice(meta, root, "qsa_w_o", sl), load_bank_slice(meta, root, "qsa_w_o_scale", sl)
    w_iqk, w_iqk_s = load_bank_slice(meta, root, "qsa_w_index_qk", sl), load_bank_slice(meta, root, "qsa_w_index_qk_scale", sl)
    qn, kn = load_bank_slice(meta, root, "qsa_q_norm", sl), load_bank_slice(meta, root, "qsa_k_norm", sl)
    iqn, ikn = load_bank_slice(meta, root, "qsa_index_q_norm", sl), load_bank_slice(meta, root, "qsa_index_k_norm", sl)

    dq = dequant_mxfp8(w_q[0], w_q_s[0])
    dk = dequant_mxfp8(w_k[0], w_k_s[0])
    dv = dequant_mxfp8(w_v[0], w_v_s[0])
    do = dequant_mxfp8(w_o[0], w_o_s[0])
    diqk = dequant_mxfp8(w_iqk[0], w_iqk_s[0])

    g = torch.Generator().manual_seed(99)
    # 20 pages x 10 layers = 200 slots; populate 18 pages (4608 tokens) for layer 0
    qsa_cache = torch.zeros((200, 2, 256, 2, 256), dtype=torch.bfloat16)
    qsa_idx_cache = torch.zeros((200, 64, 128), dtype=torch.bfloat16)
    qsa_raw_tail = torch.zeros((200, 4, 128), dtype=torch.bfloat16)
    for p in range(18):
        slot = p * 10 + 0
        qsa_cache[slot] = (torch.randn((2, 256, 2, 256), generator=g) * 0.25).to(torch.bfloat16)
        qsa_idx_cache[slot] = (torch.randn((64, 128), generator=g) * 0.5).to(torch.bfloat16)
        qsa_raw_tail[slot] = (torch.randn((4, 128), generator=g) * 0.5).to(torch.bfloat16)

    # Precompute partial RoPE cos/sin [8192, 32]
    inv = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2).float() / 64.0))
    freqs = torch.outer(torch.arange(8192).float(), inv)
    cos_all, sin_all = freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)
    x_in = (torch.randn((T, HIDDEN), generator=g) * 0.5).to(torch.bfloat16)
    pages = torch.arange(32, dtype=torch.int32)

    refs = {}
    for c0 in [504, 2040, 4090]:
        kvl = c0 + T
        pos = torch.arange(c0, c0 + T, dtype=torch.int32)
        q_cos, q_sin = cos_all[pos.long()], sin_all[pos.long()]
        cbb = max(c0 // 4 - 1, 0)
        idx_cos, idx_sin = cos_all[(cbb + torch.arange(4)) * 4], sin_all[(cbb + torch.arange(4)) * 4]
        cloc = torch.tensor([c0 // 256, c0 % 256], dtype=torch.int32)

        # Exact PyTorch QSA oracle
        qg = F.linear(x_in.float(), dq).to(torch.bfloat16).reshape(T, 16, 2, 256)
        Q = partial_rope_ref(rms_norm_ref(qg[:, :, 0, :], 1.0 + qn[0]), q_cos.unsqueeze(1), q_sin.unsqueeze(1))
        gate = torch.sigmoid(qg[:, :, 1, :].float()).to(torch.bfloat16)
        K_cur = partial_rope_ref(rms_norm_ref(F.linear(x_in.float(), dk).to(torch.bfloat16).reshape(T, 2, 256), 1.0 + kn[0]), q_cos.unsqueeze(1), q_sin.unsqueeze(1))
        V_cur = F.linear(x_in.float(), dv).to(torch.bfloat16).reshape(T, 2, 256)

        # Assemble full historical K, V [c0, 2, 256]
        n_hp = (c0 + 255) // 256
        K_hist = torch.cat([qsa_cache[p * 10, 0] for p in range(n_hp)], dim=0)[:c0]
        V_hist = torch.cat([qsa_cache[p * 10, 1] for p in range(n_hp)], dim=0)[:c0]
        K_all = torch.cat([K_hist, K_cur], dim=0)  # [c0+T, 2, 256]
        V_all = torch.cat([V_hist, V_cur], dim=0)
        K_all_h = K_all.repeat_interleave(8, dim=1)  # [S, 16, 256]
        V_all_h = V_all.repeat_interleave(8, dim=1)
        scores = torch.einsum("thd,shd->hts", Q.float(), K_all_h.float()) * (256 ** -0.5)
        kpos = torch.arange(c0 + T)[None, :]
        qpos = pos[:, None]
        valid = kpos <= qpos
        if kvl > 2048:
            # Sparse exact per-row top-512 over complete historical blocks + tail + current T
            iq = partial_rope_ref(rms_norm_ref(F.linear(x_in.float(), diqk[:512]).to(torch.bfloat16).reshape(T, 4, 128), 1.0 + iqn[0]), q_cos.unsqueeze(1), q_sin.unsqueeze(1))
            hb = c0 // 4
            k_pool = torch.cat([qsa_idx_cache[p * 10] for p in range(n_hp)], dim=0)[:hb]  # [hb, 128]
            isc = torch.relu(torch.einsum("thd,bd->thb", iq.float(), k_pool.float()) * (128 ** -0.5)).sum(dim=1)  # [T, hb]
            top_b = torch.topk(isc, 512, dim=-1).indices  # [T, 512]
            sp_mask = torch.zeros((T, c0 + T), dtype=torch.bool)
            for r in range(T):
                for b in top_b[r].tolist():
                    sp_mask[r, b * 4 : b * 4 + 4] = True
                sp_mask[r, hb * 4 : c0 + r + 1] = True
            valid = valid & sp_mask
        scores = scores.masked_fill(~valid.unsqueeze(0), -1e30)
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
        attn = torch.einsum("hts,shd->thd", probs.float(), V_all_h.float()).to(torch.bfloat16)
        gated = (attn.float() * gate.float()).to(torch.bfloat16).reshape(T, 4096)
        Y_ref = F.linear(gated.float(), do).to(torch.bfloat16)
        refs[f"c{c0}"] = Y_ref

        d = fix_dir / f"qsa_c{c0}" / "in"
        d.mkdir(parents=True, exist_ok=True)
        tensors = {
            "x_mixed": x_in, "qsa_idx": torch.zeros((1,), dtype=torch.int32),
            "positions": pos, "kv_length": torch.tensor([kvl], dtype=torch.int32),
            "valid_tokens": torch.tensor([T], dtype=torch.int32),
            "cache_location": cloc, "pages": pages,
            "q_cos": q_cos, "q_sin": q_sin, "index_cos": idx_cos, "index_sin": idx_sin,
            "cos_block_base": torch.tensor([cbb], dtype=torch.int32),
            "qsa_cache": qsa_cache, "qsa_index_cache": qsa_idx_cache, "qsa_raw_tail": qsa_raw_tail,
            "w_q": w_q, "w_q_s": w_q_s, "w_k": w_k, "w_k_s": w_k_s,
            "w_v": w_v, "w_v_s": w_v_s, "w_o": w_o, "w_o_s": w_o_s,
            "w_index_qk": w_iqk, "w_index_qk_s": w_iqk_s,
            "q_norm": qn, "k_norm": kn, "index_q_norm": iqn, "index_k_norm": ikn,
        }
        for k, v in tensors.items():
            save_bin(d / f"{k}.bin", v)
    torch.save(refs, fix_dir / "qsa_ref.pt")
    print("Generated QSA real-weight fixtures (c504 dense, c2040 dense boundary, c4090 sparse)!", flush=True)


def make_moe_fixture(fix_dir: Path):
    """Build real Layer-1 HC + PLE + Lossless EP-4 MoE fixture and exact PyTorch oracle."""
    meta = json.loads(BANKS_JSON.read_text())["banks"]
    root = BANKS_JSON.parent
    sl = slice(1, 2)  # Layer 1 (where PLE lives!)
    ple_key, ple_key_s = load_bank_slice(meta, root, "ple_key"), load_bank_slice(meta, root, "ple_key_scale")
    ple_val, ple_val_s = load_bank_slice(meta, root, "ple_value"), load_bank_slice(meta, root, "ple_value_scale")
    ple_nk, ple_nq, ple_nc = load_bank_slice(meta, root, "ple_norm_key"), load_bank_slice(meta, root, "ple_norm_query"), load_bank_slice(meta, root, "ple_norm_conv")
    ple_conv = load_bank_slice(meta, root, "ple_conv")

    hc_n = load_bank_slice(meta, root, "hc_ffn_norm", sl)
    hc_d, hc_ds = load_bank_slice(meta, root, "hc_ffn_down", sl), load_bank_slice(meta, root, "hc_ffn_down_scale", sl)
    hc_u, hc_us = load_bank_slice(meta, root, "hc_ffn_up", sl), load_bank_slice(meta, root, "hc_ffn_up_scale", sl)
    hc_inj = load_bank_slice(meta, root, "hc_ffn_inject", sl)

    wr, wrs, wrs2 = load_bank_slice(meta, root, "moe_route", sl), load_bank_slice(meta, root, "moe_route_scale", sl), load_bank_slice(meta, root, "moe_route_scale2", sl)
    wsg = load_bank_slice(meta, root, "moe_shared_gate", sl)
    wsgp, wsgps = load_bank_slice(meta, root, "moe_shared_gate_proj", sl), load_bank_slice(meta, root, "moe_shared_gate_proj_scale", sl)
    wsup, wsups = load_bank_slice(meta, root, "moe_shared_up_proj", sl), load_bank_slice(meta, root, "moe_shared_up_proj_scale", sl)
    wsdn, wsdns = load_bank_slice(meta, root, "moe_shared_down_proj", sl), load_bank_slice(meta, root, "moe_shared_down_proj_scale", sl)
    wegu, wegus, wegus2 = load_bank_slice(meta, root, "moe_expert_gate_up", sl), load_bank_slice(meta, root, "moe_expert_gate_up_scale", sl), load_bank_slice(meta, root, "moe_expert_gate_up_scale2", sl)
    wedn, wedns, wedns2 = load_bank_slice(meta, root, "moe_expert_down", sl), load_bank_slice(meta, root, "moe_expert_down_scale", sl), load_bank_slice(meta, root, "moe_expert_down_scale2", sl)

    g = torch.Generator().manual_seed(77)
    res_in = (torch.randn((T, 4, HIDDEN), generator=g) * 0.5).float()
    ple_embd = (torch.randn((1, T, HIDDEN), generator=g) * 0.3).to(torch.bfloat16)
    ple_state = (torch.randn((1, 9, 8192), generator=g) * 0.2).to(torch.bfloat16)

    # Exact PyTorch oracle
    dpk = dequant_mxfp8(ple_key, ple_key_s)
    dpv = dequant_mxfp8(ple_val, ple_val_s)
    key = rms_norm_ref(F.linear(ple_embd[0].float(), dpk).to(torch.bfloat16).reshape(T, 4, HIDDEN), (1.0 + ple_nk).reshape(1, 4, HIDDEN))
    val = F.linear(ple_embd[0].float(), dpv).to(torch.bfloat16).reshape(T, 1, HIDDEN)
    qry = rms_norm_ref(res_in, (1.0 + ple_nq).reshape(1, 4, HIDDEN))
    dot = (key.float() * qry.float()).sum(dim=-1, keepdim=True) * (HIDDEN ** -0.5)
    pgate = torch.sigmoid(torch.sign(dot) * torch.sqrt(dot.abs().clamp_min(1e-6))).to(torch.bfloat16)
    gated = (val.float() * pgate.float()).to(torch.bfloat16).reshape(T, 8192)
    pnorm = rms_norm_ref(gated.reshape(T, 4, HIDDEN), (1.0 + ple_nc).reshape(1, 4, HIDDEN)).reshape(T, 8192)
    padded = torch.cat([ple_state[0], pnorm], dim=0)  # [17, 8192]
    pconv_o = sum(padded[k * 3 : k * 3 + T].float() * ple_conv[:, 0, k].float().unsqueeze(0) for k in range(4))
    pconv_s = F.silu(pconv_o.to(torch.bfloat16))
    x_after_ple = res_in + (gated.float() + pconv_s.float()).reshape(T, 4, HIDDEN)

    # HC read
    xn = rms_norm_ref(x_after_ple, (1.0 + hc_n[0]).reshape(1, 4, HIDDEN)).reshape(T, 8192)
    lo = F.silu((F.linear(xn.float(), dequant_mxfp8(hc_d[0], hc_ds[0])) * 0.25).to(torch.bfloat16))
    hgate = torch.sigmoid(F.linear(lo.float(), dequant_mxfp8(hc_u[0], hc_us[0]))).to(torch.bfloat16)
    mixed_ref = ((xn.float() * hgate.float()).reshape(T, 4, HIDDEN).mean(dim=1)).to(torch.bfloat16)
    inj_w = 2.0 * torch.sigmoid(F.linear(xn.float(), hc_inj[0].float()) * 0.25)  # [T, 4]

    # MoE router + shared + routed
    rlogits = F.linear(mixed_ref.float(), wr[0].float()) * (wrs[0] * wrs2[0]).unsqueeze(0)
    rprobs = torch.softmax(rlogits, dim=-1)
    tw, tid = torch.topk(rprobs, 8, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    uniq_e = sorted(set(tid.reshape(-1).tolist()))
    print(f"MoE Layer 1 fixture: T=8 has {len(uniq_e)} unique active experts (lossless!)", flush=True)

    sh_act = (F.silu(F.linear(mixed_ref.float(), dequant_mxfp8(wsgp[0], wsgps[0])).to(torch.bfloat16)).float() *
              F.linear(mixed_ref.float(), dequant_mxfp8(wsup[0], wsups[0])).to(torch.bfloat16).float()).to(torch.bfloat16)
    sh_out = F.linear(sh_act.float(), dequant_mxfp8(wsdn[0], wsdns[0])) * torch.sigmoid(mixed_ref.float() @ wsg[0].float())

    acc = sh_out.clone()
    for e in uniq_e:
        gu_w = dequant_nvfp4(wegu[0, e], wegus[0, e], torch.tensor([1.0]))
        gu = F.linear(mixed_ref.float(), gu_w).reshape(T, 2, 512)
        gv = (gu[:, 0, :] * wegus2[0, e, 0]).to(torch.bfloat16)
        uv = (gu[:, 1, :] * wegus2[0, e, 1]).to(torch.bfloat16)
        act = (F.silu(gv).float() * uv.float()).to(torch.bfloat16)
        dn_w = dequant_nvfp4(wedn[0, e], wedns[0, e], wedns2[0, e : e + 1])
        dn = F.linear(act.float(), dn_w)
        mask_w = torch.where(tid == e, tw, torch.zeros_like(tw)).sum(dim=-1, keepdim=True)
        acc = acc + dn * mask_w
    ffn_ref = acc.to(torch.bfloat16)
    res_out_ref = x_after_ple + ffn_ref.float().unsqueeze(1) * inj_w.unsqueeze(-1)

    d = fix_dir / "moe_l1" / "in"
    d.mkdir(parents=True, exist_ok=True)
    tensors = {
        "res_in": res_in, "layer_idx": torch.zeros((1,), dtype=torch.int32),
        "verify_rows": torch.tensor([T], dtype=torch.int32),
        "ple_embd": ple_embd, "ple_key": ple_key, "ple_key_s": ple_key_s,
        "ple_value": ple_val, "ple_value_s": ple_val_s,
        "ple_norm_key": ple_nk, "ple_norm_query": ple_nq, "ple_norm_conv": ple_nc,
        "ple_conv": ple_conv, "ple_state_in": ple_state,
        "hc_norm": hc_n, "hc_down": hc_d, "hc_down_s": hc_ds, "hc_up": hc_u, "hc_up_s": hc_us, "hc_inject": hc_inj,
        "w_route": wr, "w_route_s": wrs, "w_route_s2": wrs2,
        "w_sh_gate": wsg, "w_sh_gp": wsgp, "w_sh_gp_s": wsgps, "w_sh_up": wsup, "w_sh_up_s": wsups, "w_sh_dn": wsdn, "w_sh_dn_s": wsdns,
        "w_exp_gu": wegu, "w_exp_gu_s": wegus, "w_exp_gu_s2": wegus2,
        "w_exp_dn": wedn, "w_exp_dn_s": wedns, "w_exp_dn_s2": wedns2,
    }
    for k, v in tensors.items():
        save_bin(d / f"{k}.bin", v)
    torch.save({"res_out_ref": res_out_ref, "mixed_ref": mixed_ref, "ffn_ref": ffn_ref, "ple_norm_ref": pnorm, "n_uniq": len(uniq_e)}, fix_dir / "moe_ref.pt")
    print("Generated HC+PLE+MoE Layer-1 real-weight fixture!", flush=True)


def compare_all(fix_dir: Path, out_root: Path):
    def rd_bf16(p, shape):
        return torch.from_numpy(np.frombuffer(p.read_bytes(), dtype=np.uint16).copy()).view(torch.bfloat16).reshape(shape)
    def rd_f32(p, shape):
        return torch.from_numpy(np.frombuffer(p.read_bytes(), dtype=np.float32).copy()).reshape(shape)

    if (out_root / "gdn_r1/out_y.bin").exists():
        ref = torch.load(fix_dir / "gdn_ref.pt", weights_only=True)
        y1 = rd_bf16(out_root / "gdn_r1/out_y.bin", (T, HIDDEN))
        y2 = rd_bf16(out_root / "gdn_r2/out_y.bin", (T, HIDDEN))
        u1 = rd_f32(out_root / "gdn_r1/out_u_bank.bin", (32, T, 128))
        c1 = F.cosine_similarity(y1.float(), ref["y1_ref"].float(), dim=-1)
        c2 = F.cosine_similarity(y2.float(), ref["y2_ref"].float(), dim=-1)
        cu = F.cosine_similarity(u1.reshape(-1), ref["u1_ref"].reshape(-1), dim=0).item()
        print(f"[GDN r1 nprev=0] cos: mean={c1.mean():.6f} min={c1.min():.6f} per_row={[round(x,5) for x in c1.tolist()]} | u1_cos={cu:.6f}")
        print(f"[GDN r2 nprev=5] cos: mean={c2.mean():.6f} min={c2.min():.6f} per_row={[round(x,5) for x in c2.tolist()]}")

    if (out_root / "qsa_c504/out_y.bin").exists():
        ref = torch.load(fix_dir / "qsa_ref.pt", weights_only=True)
        for tag in ["c504", "c2040", "c4090"]:
            p = out_root / f"qsa_{tag}/out_y.bin"
            if p.exists():
                y = rd_bf16(p, (T, HIDDEN))
                c = F.cosine_similarity(y.float(), ref[tag].float(), dim=-1)
                print(f"[QSA {tag:5s}]      cos: mean={c.mean():.6f} min={c.min():.6f} per_row={[round(x,5) for x in c.tolist()]}")

    if (out_root / "moe_l1/res_out.bin").exists():
        ref = torch.load(fix_dir / "moe_ref.pt", weights_only=True)
        ro = rd_f32(out_root / "moe_l1/res_out.bin", (T, 4, HIDDEN))
        mo = rd_bf16(out_root / "moe_l1/mixed_out.bin", (T, HIDDEN))
        fo = rd_bf16(out_root / "moe_l1/ffn_out_save.bin", (T, HIDDEN))
        po = rd_bf16(out_root / "moe_l1/ple_norm_out.bin", (T, 8192))
        print(f"[PLE norm]       cos: mean={F.cosine_similarity(po.float(), ref['ple_norm_ref'].float(), dim=-1).mean():.6f}")
        print(f"[HC  read]       cos: mean={F.cosine_similarity(mo.float(), ref['mixed_ref'].float(), dim=-1).mean():.6f}")
        print(f"[MoE EP4 U={ref['n_uniq']}]  cos: mean={F.cosine_similarity(fo.float(), ref['ffn_ref'].float(), dim=-1).mean():.6f} min={F.cosine_similarity(fo.float(), ref['ffn_ref'].float(), dim=-1).min():.6f}")
        print(f"[HC+PLE+MoE res] cos: mean={F.cosine_similarity(ro.reshape(T, -1), ref['res_out_ref'].reshape(T, -1), dim=-1).mean():.6f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=["gdn", "qsa", "moe", "all"], default="all")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--out", default="/data/qtang/qwen4-work/dflash2/build/ops")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.compile:
        if a.op in ("gdn", "all"): compile_gdn(out)
        if a.op in ("qsa", "all"): compile_qsa(out)
        if a.op in ("moe", "all"): compile_moe(out)
    if a.fixture:
        if a.op in ("gdn", "all"): make_gdn_fixture(out / "fix")
        if a.op in ("qsa", "all"): make_qsa_fixture(out / "fix")
        if a.op in ("moe", "all"): make_moe_fixture(out / "fix")
    if a.compare:
        compare_all(out / "fix", out / "board_out")


if __name__ == "__main__":
    main()
