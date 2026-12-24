#!/usr/bin/env python3
"""Quantize unlimited-svg-bf16.gguf -> unlimited-svg-mxfp8.gguf (native GGML_TYPE_MXFP8 = 43).

Exact OCP MXFP8 rule matching llama.cpp quantize_row_mxfp8_ref and ggml-axera axera_quantize_row_mxfp8_f32:
  - Group size = 32 along innermost dim (K)
  - e = clamp(ceil(log2(max(amax, 2^-126) / 448.0)), -127, 127)
  - scale_u8 = e + 127 (E8M0)
  - q_u8 = round_to_nearest_even_e4m3fn(x * 2^-e)
  - Packed block_mxfp8 = [e_u8 (1B), qs_u8 (32B)] = 33 bytes per 32 floats.

Tensors quantized to MXFP8: all 2D/3D linear projections (attn_{q,k,v,output}, ffn_{gate,up,down},
ffn_*_exps, ffn_*_shexp, output.weight) matching unlimited-svg-nvfp4.gguf's 118 projection tensors.
Kept exact: token_embd.weight (BF16), all 1D norms & ffn_gate_inp.weight MoE routers (F32).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llama.cpp" / "gguf-py"))
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType


def quantize_tensor_mxfp8(arr_f32: torch.Tensor) -> np.ndarray:
    """Vectorized OCP MXFP8 quantization matching axera_quantize_row_mxfp8_f32 bit-for-bit."""
    assert arr_f32.dtype == torch.float32
    K = arr_f32.shape[-1]
    assert K % 32 == 0, f"K={K} not divisible by 32"
    x = arr_f32.reshape(-1, 32)
    amax = x.abs().amax(dim=-1).clamp(min=2.0 ** -126)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0).to(torch.int32)
    scale_u8 = (e + 127).to(torch.uint8)  # [N_blocks]
    inv = torch.ldexp(torch.ones_like(amax), -e)  # exact power-of-two scaling!
    scaled = (x * inv[:, None]).clamp(-448.0, 448.0)
    # PyTorch float8_e4m3fn uses IEEE round-to-nearest-even (exact match to axera_f32_to_e4m3)
    q_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)  # [N_blocks, 32]
    # Pack block_mxfp8: [e (1 byte), qs (32 bytes)] -> [N_blocks, 33] uint8
    packed = torch.cat([scale_u8[:, None], q_u8], dim=1).contiguous().cpu().numpy()
    return packed.reshape(*arr_f32.shape[:-1], (K // 32) * 33)


def should_quantize_mxfp8(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) < 2 or shape[-1] % 32 != 0:
        return False
    if name == "token_embd.weight":
        return False  # keep exact BF16 embeddings
    if name.endswith("ffn_gate_inp.weight"):
        return False  # keep exact F32 MoE routers
    if name.endswith("_norm.weight") or name.endswith("norm.weight"):
        return False
    return True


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

    # Copy all KV metadata (updating general.file_type -> 42 = LLAMA_FTYPE_MOSTLY_MXFP8)
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k == "general.file_type":
            writer.add_file_type(42)  # LLAMA_FTYPE_MOSTLY_MXFP8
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

    n_mx8 = 0
    n_kept = 0
    tensor_payloads = []
    for t in reader.tensors:
        # GGUF shape is [ne0, ne1, ne2...]; numpy view in gguf-py is reversed [..., ne1, ne0]
        np_shape = tuple(int(x) for x in reversed(t.shape))
        if should_quantize_mxfp8(t.name, np_shape):
            if t.tensor_type == GGMLQuantizationType.BF16:
                raw = torch.from_numpy(np.array(t.data, copy=True)).view(torch.bfloat16).reshape(np_shape).float()
            elif t.tensor_type == GGMLQuantizationType.F16:
                raw = torch.from_numpy(np.array(t.data, copy=True)).view(torch.float16).reshape(np_shape).float()
            elif t.tensor_type == GGMLQuantizationType.F32:
                raw = torch.from_numpy(np.array(t.data, copy=True)).view(torch.float32).reshape(np_shape)
            else:
                raise ValueError(f"Unsupported source type {t.tensor_type} for {t.name}")
            packed = quantize_tensor_mxfp8(raw)
            writer.add_tensor_info(t.name, packed.shape, packed.dtype, packed.nbytes, raw_dtype=GGMLQuantizationType.MXFP8)
            tensor_payloads.append((t.name, packed))
            n_mx8 += 1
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
    print(f"Wrote {args.dst} ({sz_gb:.2f} GiB) in {time.perf_counter()-t0:.1f}s: {n_mx8} MXFP8 + {n_kept} kept")


if __name__ == "__main__":
    main()
