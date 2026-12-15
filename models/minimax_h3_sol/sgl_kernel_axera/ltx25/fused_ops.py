# SPDX-License-Identifier: Apache-2.0
"""Fused 4-core AX8860 NPU kernels for Stage 2 LTX-2.5 22B Transformer blocks.

Keeps all Stage 2 activations resident on AX8860 NPU DDR (``act_arena`` / device
memory), eliminating ``glue_on_cpu=True`` and all CPU<->NPU round-trips:
  1. ``run_ltx25_rms_norm_modulate``: fused ``RMSNormNoWeight(x) * (1 + scale) + shift``
  2. ``run_ltx25_modulate``: fused ``x * (1 + scale) + shift``
  3. ``run_ltx25_residual_gate_add``: fused ``x + y * gate``
  4. ``run_ltx25_rmsnorm_weight``: fused weighted ``RMSNorm(x, weight)``
  5. ``run_ltx25_rmsnorm_split_rope``: fused full-dim ``RMSNorm(x, weight)`` + split RoPE
  6. ``run_ltx25_linear_sigmoid_gate``: fused ``to_gate_logits`` + ``2*sigmoid`` + head multiply
  7. ``run_ltx25_gelu``: 4-core tiled native ``ax.dsl.gelu`` (for 16384/8192 FFN)
  8. ``run_ltx25_dense_attention``: 4-core NPU FlashAttention in native ``[B, T, H, D]`` layout
  9. ``run_ltx25_bthd_to_chnd`` / ``run_ltx25_kv_block_stats``: NPU-side layout & stats for Sol/VSA
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

FUSED_ROW_CHUNK = 512
FUSED_SUPER_CHUNK = 4096
DENSE_ATTN_Q_TILE = 256
DENSE_ATTN_KV_TILE = 128


def _select_row_chunk(total_rows: int) -> int:
    return FUSED_SUPER_CHUNK if total_rows >= 2048 else FUSED_ROW_CHUNK


def _cache_kwargs() -> dict:
    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()
    return {
        "enable_cache": bool(cache_env),
        "cache_path": Path(cache_env) if cache_env else None,
    }


def _pad_and_stream_2d(
    kernel_fn,
    x_2d: torch.Tensor,
    extra_args: tuple,
    out_2d: torch.Tensor,
    *,
    chunk_rows: Optional[int] = None,
    core_num: int = 4,
) -> torch.Tensor:
    """Stream [M, D] tensor in fixed chunk_rows (512 or 4096) slices through a 4-core kernel."""
    total_rows, dim = x_2d.shape
    if chunk_rows is None:
        chunk_rows = _select_row_chunk(total_rows)
    pad_in = None
    pad_out = None
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        valid = end - start
        if valid == chunk_rows:
            kernel_fn[(core_num,), core_num](x_2d[start:end], *extra_args, out_2d[start:end])
        else:
            if pad_in is None:
                pad_in = torch.zeros((chunk_rows, dim), device=x_2d.device, dtype=x_2d.dtype)
                pad_out = torch.empty((chunk_rows, out_2d.shape[1]), device=out_2d.device, dtype=out_2d.dtype)
            pad_in[:valid].copy_(x_2d[start:end])
            pad_in[valid:].zero_()
            kernel_fn[(core_num,), core_num](pad_in, *extra_args, pad_out)
            out_2d[start:end].copy_(pad_out[:valid])
    return out_2d


# ---------------------------------------------------------------------------
# 1. Fused RMSNormNoWeight + Modulate: rms_norm(x, eps) * (1 + scale) + shift
# ---------------------------------------------------------------------------
_RMS_NORM_MOD_KERNEL = None


def _build_rms_norm_mod_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_rms_norm_modulate_kernel(x, scale, shift, out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        dim = x.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128

        from sgl_kernel_axera.attention.attn_utils.common import rmsnorm_sqrt

        one_t = ax.dsl.full((1,), dtype=ax.bf16, fill_value=1.0)
        sc = ax.dsl.add(ax.dsl.load(scale).reshape(1, dim), one_t, output_dtype=ax.bf16)
        sh = ax.dsl.load(shift).reshape(1, dim)

        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_bf = ax.dsl.load(x[r0:r1, :])
            denom = rmsnorm_sqrt(x_bf, eps=1e-6)
            normed = ax.dsl.div(x_bf, denom, output_dtype=ax.bf16)
            y = ax.dsl.add(ax.dsl.mul(normed, sc, output_dtype=ax.bf16), sh, output_dtype=ax.bf16)
            ax.dsl.store(r=out[r0:r1, :], x=y)
        return out

    return ltx25_rms_norm_modulate_kernel


def run_ltx25_rms_norm_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    if x.device.type != "axera":
        normed = F.rms_norm(x.float(), normalized_shape=(x.shape[-1],), eps=eps).to(dtype=x.dtype)
        return normed * (1.0 + scale.to(dtype=x.dtype)) + shift.to(dtype=x.dtype)

    global _RMS_NORM_MOD_KERNEL
    if _RMS_NORM_MOD_KERNEL is None:
        _RMS_NORM_MOD_KERNEL = _build_rms_norm_mod_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.to(torch.bfloat16).reshape(-1, dim).contiguous()
    sc_1d = scale.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    sh_1d = shift.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    out_2d = torch.empty_like(x_2d)
    _pad_and_stream_2d(_RMS_NORM_MOD_KERNEL, x_2d, (sc_1d, sh_1d), out_2d, core_num=core_num)
    return out_2d.view(*orig_shape)


# ---------------------------------------------------------------------------
# 2. Fused Modulate: x * (1 + scale) + shift
# ---------------------------------------------------------------------------
_MODULATE_KERNEL = None


def _build_modulate_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_modulate_kernel(x, scale, shift, out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        dim = x.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128

        one_t = ax.dsl.full((1,), dtype=ax.bf16, fill_value=1.0)
        sc = ax.dsl.add(ax.dsl.load(scale).reshape(1, dim), one_t, output_dtype=ax.bf16)
        sh = ax.dsl.load(shift).reshape(1, dim)
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_bf = ax.dsl.load(x[r0:r1, :])
            y = ax.dsl.add(ax.dsl.mul(x_bf, sc, output_dtype=ax.bf16), sh, output_dtype=ax.bf16)
            ax.dsl.store(r=out[r0:r1, :], x=y)
        return out

    return ltx25_modulate_kernel


def run_ltx25_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    if x.device.type != "axera":
        return x * (1.0 + scale.to(dtype=x.dtype)) + shift.to(dtype=x.dtype)

    global _MODULATE_KERNEL
    if _MODULATE_KERNEL is None:
        _MODULATE_KERNEL = _build_modulate_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.to(torch.bfloat16).reshape(-1, dim).contiguous()
    sc_1d = scale.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    sh_1d = shift.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    out_2d = torch.empty_like(x_2d)
    _pad_and_stream_2d(_MODULATE_KERNEL, x_2d, (sc_1d, sh_1d), out_2d, core_num=core_num)
    return out_2d.view(*orig_shape)


# ---------------------------------------------------------------------------
# 3. Fused Residual Gate Add: x + y * gate
# ---------------------------------------------------------------------------
_RES_GATE_ADD_KERNEL = None


def _build_res_gate_add_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_residual_gate_add_kernel(x, y, gate, out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        dim = x.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128

        g = ax.dsl.load(gate).reshape(1, dim)
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_bf = ax.dsl.load(x[r0:r1, :])
            y_bf = ax.dsl.load(y[r0:r1, :])
            res = ax.dsl.add(x_bf, ax.dsl.mul(y_bf, g, output_dtype=ax.bf16), output_dtype=ax.bf16)
            ax.dsl.store(r=out[r0:r1, :], x=res)
        return out

    return ltx25_residual_gate_add_kernel


def run_ltx25_residual_gate_add(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    if x.device.type != "axera":
        return x + y * gate.to(dtype=x.dtype)

    global _RES_GATE_ADD_KERNEL
    if _RES_GATE_ADD_KERNEL is None:
        _RES_GATE_ADD_KERNEL = _build_res_gate_add_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.to(torch.bfloat16).reshape(-1, dim).contiguous()
    y_2d = y.to(device=x.device, dtype=torch.bfloat16).reshape(-1, dim).contiguous()
    g_1d = gate.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    out_2d = torch.empty_like(x_2d)

    total_rows = x_2d.shape[0]
    chunk = _select_row_chunk(total_rows)
    pad_x = pad_y = pad_o = None
    for start in range(0, total_rows, chunk):
        end = min(total_rows, start + chunk)
        valid = end - start
        if valid == chunk:
            _RES_GATE_ADD_KERNEL[(core_num,), core_num](x_2d[start:end], y_2d[start:end], g_1d, out_2d[start:end])
        else:
            if pad_x is None:
                pad_x = torch.zeros((chunk, dim), device=x.device, dtype=torch.bfloat16)
                pad_y = torch.zeros((chunk, dim), device=x.device, dtype=torch.bfloat16)
                pad_o = torch.empty((chunk, dim), device=x.device, dtype=torch.bfloat16)
            pad_x[:valid].copy_(x_2d[start:end])
            pad_y[:valid].copy_(y_2d[start:end])
            pad_x[valid:].zero_()
            pad_y[valid:].zero_()
            _RES_GATE_ADD_KERNEL[(core_num,), core_num](pad_x, pad_y, g_1d, pad_o)
            out_2d[start:end].copy_(pad_o[:valid])
    return out_2d.view(*orig_shape)


# ---------------------------------------------------------------------------
# 4. Fused Weighted RMSNorm: rms_norm(x, weight, eps)
# ---------------------------------------------------------------------------
_RMS_NORM_W_KERNEL = None


def _build_rms_norm_w_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_rmsnorm_weight_kernel(x, weight, out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        dim = x.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128

        from sgl_kernel_axera.attention.attn_utils.common import rmsnorm_sqrt

        w = ax.dsl.load(weight).reshape(1, dim)
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_bf = ax.dsl.load(x[r0:r1, :])
            denom = rmsnorm_sqrt(x_bf, eps=1e-6)
            y = ax.dsl.mul(ax.dsl.div(x_bf, denom, output_dtype=ax.bf16), w, output_dtype=ax.bf16)
            ax.dsl.store(r=out[r0:r1, :], x=y)
        return out

    return ltx25_rmsnorm_weight_kernel


def run_ltx25_rmsnorm_weight(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    if x.device.type != "axera":
        return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps=eps).to(dtype=x.dtype)

    global _RMS_NORM_W_KERNEL
    if _RMS_NORM_W_KERNEL is None:
        _RMS_NORM_W_KERNEL = _build_rms_norm_w_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.to(torch.bfloat16).reshape(-1, dim).contiguous()
    w_1d = weight.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    out_2d = torch.empty_like(x_2d)
    _pad_and_stream_2d(_RMS_NORM_W_KERNEL, x_2d, (w_1d,), out_2d, core_num=core_num)
    return out_2d.view(*orig_shape)


# ---------------------------------------------------------------------------
# 5. Fused Full-Dim RMSNorm + Split RoPE (ONE OCM pass!)
# ---------------------------------------------------------------------------
_RMSNORM_SPLIT_ROPE_KERNEL = None


def _build_rmsnorm_split_rope_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_rmsnorm_split_rope_kernel(x, weight, cos_th, sin_th, out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        dim = x.shape[1]
        heads = cos_th.shape[1]
        half_d = cos_th.shape[2]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128

        from sgl_kernel_axera.attention.attn_utils.common import rmsnorm_sqrt

        w = ax.dsl.load(weight).reshape(1, dim)
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            x_bf = ax.dsl.load(x[r0:r1, :])
            denom = rmsnorm_sqrt(x_bf, eps=1e-6)
            normed = ax.dsl.mul(ax.dsl.div(x_bf, denom, output_dtype=ax.bf16), w, output_dtype=ax.bf16)

            n4 = normed.reshape(tile_r, heads, 2, half_d)
            x1 = n4[:, :, 0:1, :].reshape(tile_r, heads, half_d)
            x2 = n4[:, :, 1:2, :].reshape(tile_r, heads, half_d)
            c = ax.dsl.load(cos_th[r0:r1, :, :])
            s = ax.dsl.load(sin_th[r0:r1, :, :])

            o1 = ax.dsl.sub(
                ax.dsl.mul(x1, c, output_dtype=ax.bf16), ax.dsl.mul(x2, s, output_dtype=ax.bf16), output_dtype=ax.bf16
            )
            o2 = ax.dsl.add(
                ax.dsl.mul(x2, c, output_dtype=ax.bf16), ax.dsl.mul(x1, s, output_dtype=ax.bf16), output_dtype=ax.bf16
            )
            o_cat = ax.dsl.concat(
                o1.reshape(tile_r, heads, 1, half_d),
                o2.reshape(tile_r, heads, 1, half_d),
                dim=2,
            )
            ax.dsl.store(r=out[r0:r1, :], x=o_cat.reshape(tile_r, dim))
        return out

    return ltx25_rmsnorm_split_rope_kernel


def run_ltx25_rmsnorm_split_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_thd: torch.Tensor,
    sin_thd: torch.Tensor,
    eps: float = 1e-6,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """Fused RMSNorm(x, weight, eps) + split RoPE.

    ``x``: ``[B, T, H*D]``, ``weight``: ``[H*D]``,
    ``cos_thd, sin_thd``: ``[B*T, H, D//2]`` (contiguous).
    """
    if x.device.type != "axera":
        bsz, seq, dim = x.shape
        heads, half_d = cos_thd.shape[1], cos_thd.shape[2]
        normed = F.rms_norm(x.float(), (dim,), weight.float(), eps=eps).view(bsz * seq, heads, 2, half_d)
        x1, x2 = normed[:, :, 0], normed[:, :, 1]
        c, s = cos_thd.float(), sin_thd.float()
        o1 = x1 * c - x2 * s
        o2 = x2 * c + x1 * s
        return torch.stack([o1, o2], dim=2).reshape(bsz, seq, dim).to(dtype=x.dtype)

    global _RMSNORM_SPLIT_ROPE_KERNEL
    if _RMSNORM_SPLIT_ROPE_KERNEL is None:
        _RMSNORM_SPLIT_ROPE_KERNEL = _build_rmsnorm_split_rope_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    dim = orig_shape[-1]
    heads, half_d = cos_thd.shape[1], cos_thd.shape[2]
    x_2d = x.to(torch.bfloat16).reshape(-1, dim).contiguous()
    w_1d = weight.to(device=x.device, dtype=torch.bfloat16).reshape(dim).contiguous()
    c_3d = cos_thd.to(device=x.device, dtype=torch.bfloat16).reshape(-1, heads, half_d).contiguous()
    s_3d = sin_thd.to(device=x.device, dtype=torch.bfloat16).reshape(-1, heads, half_d).contiguous()
    out_2d = torch.empty_like(x_2d)

    total_rows = x_2d.shape[0]
    chunk = _select_row_chunk(total_rows)
    pad_x = pad_c = pad_s = pad_o = None
    for start in range(0, total_rows, chunk):
        end = min(total_rows, start + chunk)
        valid = end - start
        if valid == chunk:
            _RMSNORM_SPLIT_ROPE_KERNEL[(core_num,), core_num](
                x_2d[start:end], w_1d, c_3d[start:end], s_3d[start:end], out_2d[start:end]
            )
        else:
            if pad_x is None:
                pad_x = torch.zeros((chunk, dim), device=x.device, dtype=torch.bfloat16)
                pad_c = torch.ones((chunk, heads, half_d), device=x.device, dtype=torch.bfloat16)
                pad_s = torch.zeros((chunk, heads, half_d), device=x.device, dtype=torch.bfloat16)
                pad_o = torch.empty((chunk, dim), device=x.device, dtype=torch.bfloat16)
            pad_x[:valid].copy_(x_2d[start:end])
            pad_c[:valid].copy_(c_3d[start:end])
            pad_s[:valid].copy_(s_3d[start:end])
            pad_x[valid:].zero_()
            _RMSNORM_SPLIT_ROPE_KERNEL[(core_num,), core_num](pad_x, w_1d, pad_c, pad_s, pad_o)
            out_2d[start:end].copy_(pad_o[:valid])
    return out_2d.view(*orig_shape)


# ---------------------------------------------------------------------------
# 6. Fused Head Gate: out * (2 * sigmoid(gate_in @ gate_w.T + gate_b))
# ---------------------------------------------------------------------------
_HEAD_GATE_KERNEL = None


def _build_head_gate_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_linear_sigmoid_gate_kernel(out_in, gate_in, gate_w, gate_b, y_out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = out_in.shape[0]
        total_dim = out_in.shape[1]
        heads = gate_w.shape[0]
        head_dim = total_dim // heads
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128

        two_t = ax.dsl.full((1,), dtype=ax.bf16, fill_value=2.0)
        gw = ax.dsl.load(gate_w)  # [H, Din]
        gb = ax.dsl.load(gate_b).reshape(1, heads)

        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            gi = ax.dsl.load(gate_in[r0:r1, :])
            logits = ax.dsl.cast(ax.dsl.matmul(gi, gw, transposed=True, output_dtype=ax.fp32), dtype=ax.bf16)
            logits = ax.dsl.add(logits, gb, output_dtype=ax.bf16)
            g = ax.dsl.mul(ax.dsl.sigmoid(logits, output_dtype=ax.bf16), two_t, output_dtype=ax.bf16).reshape(
                tile_r, heads, 1
            )
            o_sub = ax.dsl.load(out_in[r0:r1, :]).reshape(tile_r, heads, head_dim)
            y = ax.dsl.mul(o_sub, g, output_dtype=ax.bf16).reshape(tile_r, total_dim)
            ax.dsl.store(r=y_out[r0:r1, :], x=y)
        return y_out

    return ltx25_linear_sigmoid_gate_kernel


def run_ltx25_linear_sigmoid_gate(
    out_tensor: torch.Tensor,
    gate_input: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    num_heads: int,
    head_dim: int,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    if out_tensor.device.type != "axera":
        b, t = out_tensor.shape[:2]
        logits = F.linear(gate_input.float(), gate_weight.float(), gate_bias.float() if gate_bias is not None else None)
        g = (2.0 * torch.sigmoid(logits)).unsqueeze(-1).to(dtype=out_tensor.dtype)
        return (out_tensor.reshape(b, t, num_heads, head_dim) * g).reshape(b, t, num_heads * head_dim)

    global _HEAD_GATE_KERNEL
    if _HEAD_GATE_KERNEL is None:
        _HEAD_GATE_KERNEL = _build_head_gate_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    b, t = out_tensor.shape[:2]
    total_dim = num_heads * head_dim
    d_in = gate_input.shape[-1]
    o_2d = out_tensor.to(torch.bfloat16).reshape(-1, total_dim).contiguous()
    gi_2d = gate_input.to(device=out_tensor.device, dtype=torch.bfloat16).reshape(-1, d_in).contiguous()
    gw = gate_weight.to(device=out_tensor.device, dtype=torch.bfloat16).contiguous()
    gb = (
        gate_bias.to(device=out_tensor.device, dtype=torch.bfloat16).contiguous()
        if gate_bias is not None
        else torch.zeros((num_heads,), device=out_tensor.device, dtype=torch.bfloat16)
    )
    y_2d = torch.empty_like(o_2d)

    total_rows = o_2d.shape[0]
    chunk = _select_row_chunk(total_rows)
    pad_o = pad_g = pad_y = None
    for start in range(0, total_rows, chunk):
        end = min(total_rows, start + chunk)
        valid = end - start
        if valid == chunk:
            _HEAD_GATE_KERNEL[(core_num,), core_num](o_2d[start:end], gi_2d[start:end], gw, gb, y_2d[start:end])
        else:
            if pad_o is None:
                pad_o = torch.zeros((chunk, total_dim), device=out_tensor.device, dtype=torch.bfloat16)
                pad_g = torch.zeros((chunk, d_in), device=out_tensor.device, dtype=torch.bfloat16)
                pad_y = torch.empty((chunk, total_dim), device=out_tensor.device, dtype=torch.bfloat16)
            pad_o[:valid].copy_(o_2d[start:end])
            pad_g[:valid].copy_(gi_2d[start:end])
            pad_o[valid:].zero_()
            pad_g[valid:].zero_()
            _HEAD_GATE_KERNEL[(core_num,), core_num](pad_o, pad_g, gw, gb, pad_y)
            y_2d[start:end].copy_(pad_y[:valid])
    return y_2d.view(b, t, total_dim)


# ---------------------------------------------------------------------------
# 7. Native 4-core Tiled GELU (for 16384 / 8192 FFN)
# ---------------------------------------------------------------------------
_GELU_KERNEL = None


def _build_gelu_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_gelu_kernel(x, out):
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = x.shape[0]
        dim = x.shape[1]
        r_per_core = rows // core_num
        r_base = core_id * r_per_core
        tile_r = 128
        c_tile = 2048
        for off in range(0, r_per_core, tile_r):
            r0 = r_base + off
            r1 = r0 + tile_r
            for c0 in range(0, dim, c_tile):
                c1 = min(dim, c0 + c_tile)
                x_sub = ax.dsl.load(x[r0:r1, c0:c1])
                y_sub = ax.dsl.gelu(x_sub, output_dtype=ax.bf16)
                ax.dsl.store(r=out[r0:r1, c0:c1], x=y_sub)
        return out

    return ltx25_gelu_kernel


def run_ltx25_gelu(x: torch.Tensor, *, approximate: str = "tanh", core_num: int = 4) -> torch.Tensor:
    if x.device.type != "axera":
        return F.gelu(x.float(), approximate=approximate).to(dtype=x.dtype)

    global _GELU_KERNEL
    if _GELU_KERNEL is None:
        _GELU_KERNEL = _build_gelu_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_2d = x.to(torch.bfloat16).reshape(-1, dim).contiguous()
    out_2d = torch.empty_like(x_2d)
    _pad_and_stream_2d(_GELU_KERNEL, x_2d, (), out_2d, core_num=core_num)
    return out_2d.view(*orig_shape)


# ---------------------------------------------------------------------------
# 8. 4-Core AX8860 NPU Dense FlashAttention in native [B, T, H, D] layout
#    (Covers attn2 46k x 1024, a2v 46k x 375, v2a 375 x 46k, audio_attn1/2)
# ---------------------------------------------------------------------------
_DENSE_ATTN_KERNEL = None


def _build_dense_attn_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_dense_attn_bthd_kernel(q_tile, k_all, v_all, kv_mask, out_tile):
        # q_tile, out_tile: [Q_TILE=256, H, D] bf16
        # k_all, v_all:     [NB, KV_TILE=128, H, D] bf16
        # kv_mask:          [NB, KV_TILE=128] bf16 (0.0 for valid, -3e38 for padded)
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        q_rows = q_tile.shape[0]
        heads = q_tile.shape[1]
        head_dim = q_tile.shape[2]
        nb = k_all.shape[0]
        kv_tile = k_all.shape[1]
        local_heads = heads // core_num
        h_base = core_id * local_heads

        scale_t = ax.dsl.full((1,), dtype=ax.bf16, fill_value=float(head_dim**-0.5))

        q_list = []
        m_list = []
        l_list = []
        o_list = []
        for lh in range(local_heads):
            h = h_base + lh
            q_h = ax.dsl.load(q_tile[:, h : h + 1, :]).reshape(q_rows, head_dim)
            q_list.append(q_h)
            m_list.append(ax.dsl.full((q_rows, 1), dtype=ax.bf16, fill_value=-3e38))
            l_list.append(ax.dsl.zeros((q_rows, 1), dtype=ax.fp32))
            o_list.append(ax.dsl.zeros((q_rows, head_dim), dtype=ax.bf16))

        step_i = ax.dsl.zeros((1,), dtype=ax.int32)
        loop_start = ax.dsl.zeros((1,), dtype=ax.int32)
        loop_stop = ax.dsl.full((1,), dtype=ax.int32, fill_value=nb)
        loop_step = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)

        def body(step_i, *state):
            n = local_heads
            l_q = state[0:n]
            l_m = state[n : 2 * n]
            l_l = state[2 * n : 3 * n]
            l_o = state[3 * n : 4 * n]
            k_blk_all = ax.dsl.index_select(k_all, step_i, dim=0).reshape(kv_tile, heads, head_dim)
            v_blk_all = ax.dsl.index_select(v_all, step_i, dim=0).reshape(kv_tile, heads, head_dim)
            msk = ax.dsl.index_select(kv_mask, step_i, dim=0).reshape(1, kv_tile)

            new_m = []
            new_l = []
            new_o = []
            for lh in range(n):
                h = h_base + lh
                k_t = k_blk_all[:, h : h + 1, :].reshape(kv_tile, head_dim)
                v_t = v_blk_all[:, h : h + 1, :].reshape(kv_tile, head_dim)

                s_cur = ax.dsl.mul(
                    ax.dsl.matmul(l_q[lh], k_t, transposed=True, output_dtype=ax.bf16), scale_t, output_dtype=ax.bf16
                )
                s_cur = ax.dsl.add(s_cur, msk, output_dtype=ax.bf16)

                m_cur = ax.dsl.max(s_cur, dim=-1).reshape(q_rows, 1)
                m_new = ax.dsl.maximum(l_m[lh], m_cur, output_dtype=ax.bf16)
                alpha_f32 = ax.dsl.exp(ax.dsl.sub(l_m[lh], m_new, output_dtype=ax.bf16), output_dtype=ax.fp32)
                alpha_bf16 = ax.dsl.cast(alpha_f32, dtype=ax.bf16)
                s_shift = ax.dsl.sub(s_cur, m_new, output_dtype=ax.bf16)
                p_bf16 = ax.dsl.exp(s_shift, output_dtype=ax.bf16)
                p_f32 = ax.dsl.exp(s_shift, output_dtype=ax.fp32)

                l_new = ax.dsl.add(
                    ax.dsl.mul(l_l[lh], alpha_f32, output_dtype=ax.fp32),
                    ax.dsl.sum(p_f32, dim=-1, output_dtype=ax.fp32).reshape(q_rows, 1),
                    output_dtype=ax.fp32,
                )
                o_new = ax.dsl.add(
                    ax.dsl.mul(l_o[lh], alpha_bf16, output_dtype=ax.bf16),
                    ax.dsl.matmul(p_bf16, v_t, transposed=False, output_dtype=ax.bf16),
                    output_dtype=ax.bf16,
                )
                new_m.append(m_new)
                new_l.append(l_new)
                new_o.append(o_new)
            return (*l_q, *new_m, *new_l, *new_o)

        res = ax.dsl.range(
            step_i,
            loop_start,
            loop_stop,
            loop_step,
            body,
            *q_list,
            *m_list,
            *l_list,
            *o_list,
            unroll_factor=1,
        )
        n = local_heads
        final_l = res[2 * n : 3 * n]
        final_o = res[3 * n : 4 * n]
        for lh in range(local_heads):
            h = h_base + lh
            o_fin = ax.dsl.div(final_o[lh], ax.dsl.cast(final_l[lh], dtype=ax.bf16), output_dtype=ax.bf16)
            ax.dsl.store(r=out_tile[:, h : h + 1, :], x=o_fin.reshape(q_rows, 1, head_dim))
        return out_tile

    return ltx25_dense_attn_bthd_kernel


def run_ltx25_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    core_num: int = 4,
) -> torch.Tensor:
    """Exact 4-core AX8860 FlashAttention for ``[B, T, H, D]`` tensors on NPU."""
    bsz, t_q, heads, head_dim = q.shape
    t_kv = k.shape[1]
    if q.device.type != "axera" or heads % core_num != 0:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
        )
        return out.transpose(1, 2).to(dtype=q.dtype).contiguous()

    global _DENSE_ATTN_KERNEL
    if _DENSE_ATTN_KERNEL is None:
        _DENSE_ATTN_KERNEL = _build_dense_attn_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    dev = q.device
    nb = (t_kv + DENSE_ATTN_KV_TILE - 1) // DENSE_ATTN_KV_TILE
    t_kv_pad = nb * DENSE_ATTN_KV_TILE

    kv_mask_cpu = torch.zeros((nb, DENSE_ATTN_KV_TILE), dtype=torch.bfloat16)
    if t_kv_pad > t_kv:
        kv_mask_cpu.view(-1)[t_kv:] = -3e38
    kv_mask_dev = kv_mask_cpu.to(dev)

    out = torch.empty((bsz, t_q, heads, head_dim), device=dev, dtype=torch.bfloat16)
    pad_q = None
    pad_o = None
    for b in range(bsz):
        qb = q[b].to(torch.bfloat16).contiguous()
        kb = k[b].to(torch.bfloat16).contiguous()
        vb = v[b].to(torch.bfloat16).contiguous()
        if t_kv_pad == t_kv:
            k_blk = kb.view(nb, DENSE_ATTN_KV_TILE, heads, head_dim)
            v_blk = vb.view(nb, DENSE_ATTN_KV_TILE, heads, head_dim)
        else:
            k_blk = torch.zeros((t_kv_pad, heads, head_dim), device=dev, dtype=torch.bfloat16)
            v_blk = torch.zeros((t_kv_pad, heads, head_dim), device=dev, dtype=torch.bfloat16)
            k_blk[:t_kv].copy_(kb)
            v_blk[:t_kv].copy_(vb)
            k_blk = k_blk.view(nb, DENSE_ATTN_KV_TILE, heads, head_dim)
            v_blk = v_blk.view(nb, DENSE_ATTN_KV_TILE, heads, head_dim)

        for q0 in range(0, t_q, DENSE_ATTN_Q_TILE):
            q1 = min(t_q, q0 + DENSE_ATTN_Q_TILE)
            valid = q1 - q0
            if valid == DENSE_ATTN_Q_TILE:
                _DENSE_ATTN_KERNEL[(core_num,), core_num](qb[q0:q1], k_blk, v_blk, kv_mask_dev, out[b, q0:q1])
            else:
                if pad_q is None:
                    pad_q = torch.zeros((DENSE_ATTN_Q_TILE, heads, head_dim), device=dev, dtype=torch.bfloat16)
                    pad_o = torch.empty((DENSE_ATTN_Q_TILE, heads, head_dim), device=dev, dtype=torch.bfloat16)
                pad_q[:valid].copy_(qb[q0:q1])
                pad_q[valid:].zero_()
                _DENSE_ATTN_KERNEL[(core_num,), core_num](pad_q, k_blk, v_blk, kv_mask_dev, pad_o)
                out[b, q0:q1].copy_(pad_o[:valid])
    return out


# ---------------------------------------------------------------------------
# 9. 4-Core AX8860 NPU Small-M BF16 Linear (with optional fused input SiLU)
#    Used by Stage 2 AdaLayerNormSingle (M=1, K in {256, 2048, 4096}, N up to 36864)
#    so AdaLN weights stay resident in CMM weight_arena without copying to CPU.
# ---------------------------------------------------------------------------
_SMALL_M_BF16_LINEAR_KERNEL = None
SMALL_M_LINEAR_M_CHUNK = 16
SMALL_M_LINEAR_N_CHUNK = 2048


def _build_small_m_bf16_linear_kernel():
    import axnn.dsl as ax

    @ax.builder(run_mode=ax.RunMode.BRUN, **_cache_kwargs())
    def ltx25_bf16_small_m_linear_kernel(a, w, bias, has_bias, apply_silu_in, output):
        # a:      [M_CHUNK, K] bf16
        # w:      [N_CHUNK, K] bf16
        # bias:   [N_CHUNK] bf16
        # output: [M_CHUNK, N_CHUNK] bf16
        core_num = ax.num_programs(0)
        core_id = ax.program_id(0)
        rows = a.shape[0]
        k_dim = a.shape[1]
        oc = w.shape[0]

        oc_per_core = oc // core_num
        oc_start = core_id * oc_per_core
        oc_end = oc_start + oc_per_core

        b_tile = ax.dsl.load(bias[oc_start:oc_end]).reshape(1, oc_per_core) if has_bias else None

        # Keep each OCM tile <= ~0.6 MiB per core (512 x 512 bf16 = 512 KiB).
        k_tile = 512
        acc = ax.dsl.zeros((rows, oc_per_core), dtype=ax.fp32)
        for k_start in range(0, k_dim, k_tile):
            k_end = min(k_dim, k_start + k_tile)
            a_sub = ax.dsl.load(a[:, k_start:k_end])
            if apply_silu_in:
                a_sub = ax.dsl.silu(a_sub, output_dtype=ax.bf16)
            w_sub = ax.dsl.load(w[oc_start:oc_end, k_start:k_end])
            part = ax.dsl.matmul(a_sub, w_sub, transposed=True, output_dtype=ax.fp32)
            acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
        y_bf16 = ax.dsl.cast(acc, dtype=ax.bf16)
        if b_tile is not None:
            y_bf16 = ax.dsl.add(y_bf16, b_tile, output_dtype=ax.bf16)
        ax.dsl.store(r=output[:, oc_start:oc_end], x=y_bf16)
        return output

    return ltx25_bf16_small_m_linear_kernel


def run_ltx25_bf16_small_m_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    apply_silu_in: bool = False,
    core_num: int = 4,
    m_chunk: int = SMALL_M_LINEAR_M_CHUNK,
    n_chunk: int = SMALL_M_LINEAR_N_CHUNK,
) -> torch.Tensor:
    """Compute ``linear(silu(x) if apply_silu_in else x, weight, bias)`` on AX8860 NPU.

    Tiles output channels in fixed ``n_chunk`` (default 2048) slices so large AdaLN
    projections (e.g. ``4096 -> 36864``) stay well within AX8860 OCM limits and share
    a single compiled BRUN kernel per ``(m_chunk, K, n_chunk, apply_silu_in)``.
    """
    orig_shape = x.shape
    k_dim = int(orig_shape[-1])
    oc = int(weight.shape[0])
    if x.device.type != "axera":
        x_in = F.silu(x) if apply_silu_in else x
        w = weight.to(device=x_in.device, dtype=x_in.dtype)
        b = bias.to(device=x_in.device, dtype=x_in.dtype) if bias is not None else None
        return F.linear(x_in, w, b)

    if n_chunk % core_num != 0 or n_chunk < core_num:
        raise ValueError(f"n_chunk ({n_chunk}) must be a positive multiple of core_num ({core_num})")

    global _SMALL_M_BF16_LINEAR_KERNEL
    if _SMALL_M_BF16_LINEAR_KERNEL is None:
        _SMALL_M_BF16_LINEAR_KERNEL = _build_small_m_bf16_linear_kernel()
    from sgl_kernel_axera.runtime import ensure_brun_session

    ensure_brun_session()
    dev = x.device
    a_2d = x.to(dtype=torch.bfloat16).reshape(-1, k_dim).contiguous()
    w_2d = weight.to(device=dev, dtype=torch.bfloat16).contiguous()
    has_bias = bias is not None
    b_1d = (
        bias.to(device=dev, dtype=torch.bfloat16).contiguous()
        if has_bias
        else torch.zeros((oc,), device=dev, dtype=torch.bfloat16)
    )

    total_rows = int(a_2d.shape[0])
    out_2d = torch.empty((total_rows, oc), device=dev, dtype=torch.bfloat16)
    pad_a = None
    pad_w = None
    pad_b = None
    out_buf = torch.empty((m_chunk, n_chunk), device=dev, dtype=torch.bfloat16)

    for m_start in range(0, total_rows, m_chunk):
        m_end = min(total_rows, m_start + m_chunk)
        valid_m = m_end - m_start
        if valid_m == m_chunk:
            a_chunk = a_2d[m_start:m_end]
        else:
            if pad_a is None:
                pad_a = torch.zeros((m_chunk, k_dim), device=dev, dtype=torch.bfloat16)
            pad_a[:valid_m].copy_(a_2d[m_start:m_end])
            pad_a[valid_m:].zero_()
            a_chunk = pad_a

        for n_start in range(0, oc, n_chunk):
            n_end = min(oc, n_start + n_chunk)
            valid_n = n_end - n_start
            if valid_n == n_chunk:
                w_chunk = w_2d[n_start:n_end]
                b_chunk = b_1d[n_start:n_end]
            else:
                if pad_w is None:
                    pad_w = torch.zeros((n_chunk, k_dim), device=dev, dtype=torch.bfloat16)
                    pad_b = torch.zeros((n_chunk,), device=dev, dtype=torch.bfloat16)
                pad_w[:valid_n].copy_(w_2d[n_start:n_end])
                pad_w[valid_n:].zero_()
                pad_b[:valid_n].copy_(b_1d[n_start:n_end])
                pad_b[valid_n:].zero_()
                w_chunk = pad_w
                b_chunk = pad_b

            _SMALL_M_BF16_LINEAR_KERNEL[(core_num,), core_num](
                a_chunk,
                w_chunk,
                b_chunk,
                has_bias,
                apply_silu_in,
                out_buf,
            )
            out_2d[m_start:m_end, n_start:n_end].copy_(out_buf[:valid_m, :valid_n])

    return out_2d.view(*orig_shape[:-1], oc)
