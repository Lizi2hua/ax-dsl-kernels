#!/usr/bin/env python3
"""Quantize Unlimited-SVG BF16 GGUF -> native GGML_TYPE_NVFP8 (type=44) GGUF.

NVFP8 format (two-level scaling, 32-element block):
  - Weight elements: FP8_E4M3FN (1 byte/weight)
  - Block scale: FP8_E4M3FN (1 byte / 32 weights -> 3-bit mantissa, 8x finer than MXFP8 E8M0)
  - Per-tensor (or per-expert) FP32 scale2 stored as `<name>.scale` sidecar (exact mirror of NVFP4)
  - Packed block_nvfp8: 33 bytes per 32 weights ([1B E4M3 scale, 32B E4M3 codes])
  - Keeps token_embd.weight BF16 and all norms + MoE routers F32.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import os
if os.environ.get("LLAMA_CPP_DIR"):
    sys.path.insert(0, str(Path(os.environ["LLAMA_CPP_DIR"]) / "gguf-py"))
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType  # noqa: E402


def should_quantize_nvfp8(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) < 2 or shape[-1] % 32 != 0:
        return False
    if name == "token_embd.weight":
        return False  # keep exact BF16 embeddings
    if name.endswith("ffn_gate_inp.weight"):
        return False  # keep exact F32 MoE routers
    if name.endswith("_norm.weight") or name.endswith("norm.weight"):
        return False
    return True


def quantize_2d_nvfp8(raw: torch.Tensor) -> tuple[np.ndarray, float, float]:
    """[N, K] float32 -> (packed uint8 [N, K//32*33], s2_fp32, rel_l2_err)."""
    n, k = raw.shape
    assert k % 32 == 0
    amax = float(raw.abs().amax().item())
    s2 = max(amax / (448.0 * 448.0), 1e-30)
    g = raw.reshape(n, k // 32, 32)
    am = g.abs().amax(dim=-1)
    sb = (am / (448.0 * s2)).clamp(min=2.0 ** -9, max=448.0).to(torch.float8_e4m3fn)
    den = sb.float().unsqueeze(-1) * s2
    q = (g / den).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() * den).reshape(n, k)
    rel = float(((raw - dq).norm() / raw.norm().clamp(min=1e-12)).item())
    sb_u8 = sb.view(torch.uint8).unsqueeze(-1)
    q_u8 = q.view(torch.uint8)
    packed = torch.cat([sb_u8, q_u8], dim=-1).reshape(n, (k // 32) * 33).contiguous().numpy()
    return packed, s2, rel


def quantize_tensor_nvfp8(raw: torch.Tensor) -> tuple[np.ndarray, np.ndarray, float]:
    """2D [N, K] -> scale2 [1]; 3D [E, N, K] -> scale2 [E]."""
    if raw.ndim == 2:
        packed, s2, rel = quantize_2d_nvfp8(raw)
        return packed, np.array([s2], dtype=np.float32), rel
    elif raw.ndim == 3:
        E, n, k = raw.shape
        out_p = np.empty((E, n, (k // 32) * 33), dtype=np.uint8)
        out_s2 = np.empty((E,), dtype=np.float32)
        rels = []
        for e in range(E):
            p, s2, rel = quantize_2d_nvfp8(raw[e])
            out_p[e] = p
            out_s2[e] = s2
            rels.append(rel)
        return out_p, out_s2, float(np.mean(rels))
    raise ValueError(f"Unexpected rank {raw.ndim}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()

    t0 = time.perf_counter()
    reader = GGUFReader(str(args.src))
    arch = None
    for f in reader.fields.values():
        if f.name == "general.architecture":
            arch = bytes(f.parts[f.data[0]]).decode("utf-8")
            break
    assert arch is not None, "general.architecture missing"

    writer = GGUFWriter(str(args.dst), arch=arch)

    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k == "general.file_type":
            writer.add_file_type(43)  # LLAMA_FTYPE_MOSTLY_NVFP8
            continue
        vt = field.types[0]
        if vt == GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(k, val)
        elif vt == GGUFValueType.ARRAY:
            sub = field.types[1]
            if sub == GGUFValueType.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
            else:
                vals = [field.parts[idx][0].item() for idx in field.data]
            writer.add_array(k, vals)
        else:
            val = field.parts[field.data[0]][0].item()
            if vt == GGUFValueType.UINT8:
                writer.add_uint8(k, val)
            elif vt == GGUFValueType.INT8:
                writer.add_int8(k, val)
            elif vt == GGUFValueType.UINT16:
                writer.add_uint16(k, val)
            elif vt == GGUFValueType.INT16:
                writer.add_int16(k, val)
            elif vt == GGUFValueType.UINT32:
                writer.add_uint32(k, val)
            elif vt == GGUFValueType.INT32:
                writer.add_int32(k, val)
            elif vt == GGUFValueType.FLOAT32:
                writer.add_float32(k, val)
            elif vt == GGUFValueType.BOOL:
                writer.add_bool(k, bool(val))
            elif vt == GGUFValueType.UINT64:
                writer.add_uint64(k, val)
            elif vt == GGUFValueType.INT64:
                writer.add_int64(k, val)
            elif vt == GGUFValueType.FLOAT64:
                writer.add_float64(k, val)

    n_nv8 = 0
    n_kept = 0
    rels = []
    tensor_payloads = []
    for t in reader.tensors:
        np_shape = tuple(int(x) for x in reversed(t.shape))
        if should_quantize_nvfp8(t.name, np_shape):
            if t.tensor_type == GGMLQuantizationType.BF16:
                raw = torch.from_numpy(np.array(t.data, copy=True)).view(torch.bfloat16).reshape(np_shape).float()
            elif t.tensor_type == GGMLQuantizationType.F16:
                raw = torch.from_numpy(np.array(t.data, copy=True)).view(torch.float16).reshape(np_shape).float()
            elif t.tensor_type == GGMLQuantizationType.F32:
                raw = torch.from_numpy(np.array(t.data, copy=True)).view(torch.float32).reshape(np_shape)
            else:
                raise ValueError(f"Unsupported source type {t.tensor_type} for {t.name}")
            packed, s2, rel = quantize_tensor_nvfp8(raw)
            rels.append(rel)
            writer.add_tensor_info(t.name, packed.shape, packed.dtype, packed.nbytes, raw_dtype=GGMLQuantizationType.NVFP8)
            tensor_payloads.append((t.name, packed))
            assert t.name.endswith(".weight"), f"Expected .weight suffix for {t.name}"
            sname = t.name[:-7] + ".scale"
            writer.add_tensor_info(sname, s2.shape, s2.dtype, s2.nbytes, raw_dtype=GGMLQuantizationType.F32)
            tensor_payloads.append((sname, s2))
            n_nv8 += 1
        else:
            raw_arr = np.array(t.data, copy=True)
            writer.add_tensor_info(t.name, raw_arr.shape, raw_arr.dtype, raw_arr.nbytes, raw_dtype=t.tensor_type)
            tensor_payloads.append((t.name, raw_arr))
            n_kept += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, arr in tensor_payloads:
        writer.write_tensor_data(arr)
    writer.close()

    sz_gb = args.dst.stat().st_size / (1024 ** 3)
    print(f"Wrote {args.dst} ({sz_gb:.2f} GiB) in {time.perf_counter()-t0:.1f}s: {n_nv8} NVFP8 (+{n_nv8} .scale) + {n_kept} kept | avg_rel_err={np.mean(rels):.5f}")


if __name__ == "__main__":
    main()
