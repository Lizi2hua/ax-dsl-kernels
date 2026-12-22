"""4-core AX8860 DSpark MTP Bidirectional Window Attention kernel (`mtp.0..2`, `block_size=5`).

Implements exact official `DSparkAttention` from DeepSeek-V4.1-Flash:
  - 4-stream mHC pre/post/comb + attn_norm via `begin_branch`
  - MXFP8 `wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b` + BF16 `q_norm`, `kv_norm` + FP32 `attn_sink`
  - Bidirectional 5-token draft block attending over `[window_kv (128), kv_draft (5)]`
  - Zero modifications to `npu-codebase`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import axnn.dsl as ax

from ax_kernels.utils import rmsnorm, token_slice
from .linear_opt import distributed_projection, linear, project_context
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import rotate
from ax_kernels.deepseek_v4_1_flash_c4.common import begin_branch, publish, scalar, value
from .attention_opt import _sparse_context_fp32


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dspark_mtp_attn_c4(
    residual,
    incoming_pre,
    cos,
    sin,
    window_kv,
    window_valid,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wqa,
    sqa,
    nq,
    wqb,
    sqb,
    wkv,
    skv,
    nkv,
    woa,
    soa,
    wob,
    sob,
    sink,
    partial,
    post,
    comb,
    next_pre,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
):
    """4-core DSpark MTP bidirectional SWA-128 attention for `rows=5` draft block."""
    rows, _, hidden = residual.shape
    heads = sink.shape[0]
    head_dim = wkv.shape[0]
    win_len = window_kv.shape[0]
    core = ax.program_id(0)
    assert ax.num_programs(0) == 4
    assert win_len == 128 and head_dim == 512 and heads in (16, 64)

    x = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    previous = (prev_branch, prev_post, prev_comb, residual_out) if prev_branch is not None else None
    begin_branch(
        residual,
        incoming_pre,
        hc,
        hc_scale,
        base,
        gain,
        norm,
        x,
        next_pre,
        post,
        comb,
        previous=previous,
    )
    publish(x)

    q_latent = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    kv_new = ax.dsl.create_tensor((rows, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    distributed_projection(x, wqa, sqa, q_latent, "wqa")
    distributed_projection(x, wkv, skv, kv_new, "wkv")
    publish(q_latent, kv_new)

    owner = token_slice(core, 4, rows)
    if owner.start < owner.stop:
        c_loc = value(cos[owner])
        s_loc = value(sin[owner])
        rmsnorm(q_latent[owner], value(nq), eps=1e-20, r=q_latent[owner])
        kv_n = rmsnorm(kv_new[owner], value(nkv), eps=1e-20)
        rotate(kv_n, c_loc, s_loc, r=kv_new[owner])
    publish(q_latent, kv_new)

    raw_query = ax.dsl.create_tensor((rows, wqb.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    distributed_projection(q_latent, wqb, sqb, raw_query, "wqb")
    publish(raw_query)

    total_keys = 144
    pad_keys = total_keys - win_len - rows
    assert pad_keys >= 0
    context_heads = raw_query.reshape(rows, heads, head_dim)
    if owner.start < owner.stop:
        n_loc = owner.stop - owner.start
        c_loc = value(cos[owner])
        s_loc = value(sin[owner])
        head_rows = context_heads[owner]
        q = ax.dsl.mul(head_rows, scalar(head_dim**-0.5), output_dtype=ax.bf16, r=head_rows)
        rotate(q, c_loc, s_loc, r=q)

        w_kv_loc = ax.dsl.load(window_kv)
        new_kv_loc = ax.dsl.create_tensor((rows, head_dim), ax.bf16)
        ax.dsl.move(kv_new, r=new_kv_loc)
        pad_kv = ax.dsl.full((pad_keys, head_dim), ax.bf16, fill_value=0.0)
        source = ax.dsl.concat(w_kv_loc, new_kv_loc, pad_kv, dim=0)

        w_val_loc = ax.dsl.load(window_valid)
        new_val = ax.dsl.from_numpy(np.array([1 if i < 5 else 0 for i in range(rows)], dtype=np.uint8))
        pad_val = ax.dsl.full((pad_keys,), ax.uint8, fill_value=0)
        valid_1d = ax.dsl.concat(w_val_loc, new_val, pad_val, dim=0)
        valid_2d = ax.dsl.expand(valid_1d.reshape(1, total_keys), shape=(n_loc, total_keys))

        head_sink = value(sink)
        _sparse_context_fp32(q, source, valid_2d, head_sink, r=head_rows)
        rotate(head_rows, c_loc, s_loc, inverse=True, r=head_rows)

    publish(context_heads)
    project_context(context_heads, woa, soa, wob, sob, partial, False, None)
    return partial, next_pre, post, comb


def update_dspark_window_kv_cpu(
    main_x: torch.Tensor,
    wkv_bf16: torch.Tensor,
    kv_norm_bf16: torch.Tensor,
    window_kv: torch.Tensor,
    window_valid: torch.Tensor,
    start_pos: int,
) -> None:
    """Update one MTP stage's SWA-128 window_kv ring buffer from newly committed `main_x` tokens."""
    from ax_kernels.deepseek_v4_1_flash_c4.benchmark import rotary

    seqlen = main_x.shape[0]
    if seqlen <= 0:
        return
    win = window_kv.shape[0]
    raw_kv = F.linear(main_x, wkv_bf16)
    rms = (raw_kv.square().mean(-1, keepdim=True) + 1e-20).rsqrt()
    kv = (raw_kv * rms * kv_norm_bf16).to(torch.bfloat16)

    pos = torch.arange(start_pos, start_pos + seqlen, dtype=torch.int32)
    cos, sin = rotary(pos, ratio=0)
    tail = kv[:, -64:].float().reshape(seqlen, 32, 2)
    x0, x1 = tail[..., 0], tail[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    kv_rot = kv.clone()
    kv_rot[:, -64:] = torch.stack([y0, y1], dim=-1).reshape(seqlen, 64).to(torch.bfloat16)

    for i in range(seqlen):
        slot = (start_pos + i) % win
        window_kv[slot].copy_(kv_rot[i])
        window_valid[slot] = 1


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dspark_main_proj_c4(
    tap0,
    tap1,
    tap2,
    w_proj,
    s_proj,
    norm_w,
    out_main_x,
):
    """4-core NPU DSpark 3-layer tap mean-pool + MXFP8 main_proj (15360->5120) + RMSNorm.

    Replaces ~10 ms CPU SGEMM + pipe broadcast with ~0.3 ms on-chip AX8860 execution.
      tap0, tap1, tap2: BF16[T, 4, 5120]  (L37, L38, L39 attention-input residuals)
      w_proj, s_proj:   FP8[5120, 15360], E8M0[5120, 480]
      norm_w:           BF16[5120]
      out_main_x:       BF16[T, 5120]
    """
    from ax_kernels.deepseek_v4_1_flash_c4.linear import linear

    rows, streams, hidden = tap0.shape
    core = ax.program_id(0)
    assert ax.num_programs(0) == 4 and streams == 4 and w_proj.shape == (hidden, 3 * hidden)

    h_cat = ax.dsl.create_tensor((rows, 3 * hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    t_sl = token_slice(core, 4, rows)
    if t_sl.start < t_sl.stop:
        inv4 = scalar(0.25, ax.fp32)
        for ti, tap in enumerate((tap0, tap1, tap2)):
            r_loc = ax.dsl.load(tap[t_sl])
            m = ax.dsl.mul(ax.dsl.sum(r_loc, dim=1, output_dtype=ax.fp32), inv4, output_dtype=ax.bf16)
            ax.dsl.move(m, r=h_cat[t_sl, ti * hidden : (ti + 1) * hidden])
    publish(h_cat)

    y_shared = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    oc_sl = token_slice(core, 4, hidden)
    for left in range(oc_sl.start, oc_sl.stop, 256):
        oc = slice(left, min(left + 256, oc_sl.stop))
        linear(
            h_cat,
            w_proj[oc],
            s_proj[oc],
            f"main_proj_{left}",
            ic_tile_size=1024,
            oc_tile_size=min(256, oc.stop - oc.start),
            output_dtype=ax.bf16,
            accumulation_dtype=ax.fp32,
            prefetch_weights=True,
            r=y_shared[:, oc],
        )
    publish(y_shared)

    if t_sl.start < t_sl.stop:
        y_norm = rmsnorm(y_shared[t_sl], value(norm_w), eps=1e-20)
        ax.dsl.store(y_norm, r=out_main_x[t_sl])
    return out_main_x


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dspark_main_proj_kv_c4(
    tap0,
    tap1,
    tap2,
    w_proj,
    s_proj,
    norm_w,
    wkv_b,
    skv_b,
    nkv_b,
    out_mtp_kv,
    cos0=None,
    sin0=None,
):
    """4-core NPU DSpark tap mean-pool + main_proj + 3-stage MTP KV projection + RMSNorm.

    Reuses already-loaded `mtp_super_banks` (`wkv_b`, `skv_b`, `nkv_b`, 0 extra CMM) to sink
    CPU `commit_dspark_main_x` GEMM (3 x n_acc x 512 x 5120) directly into the NPU tail.
    Handles any T in {1, 6, 8, 16, 32, 64} using OCM-safe <=32-row chunks.
      tap0, tap1, tap2: BF16[T, 4, 5120]
      w_proj, s_proj:   MXFP8[5120, 15360], E8M0[5120, 480]
      norm_w:           BF16[5120]
      wkv_b, skv_b:     NVFP4[3, 512, 2560] + E4M3[3, 512, 320] (or MXFP8[3, 512, 5120] + E8M0[3, 512, 160])
      nkv_b:            BF16[3, 512]
      out_mtp_kv:       BF16[3, T, 512] (RMSNorm'd; CPU only applies 32-dim RoPE + ring scatter)
    """
    rows, streams, hidden = tap0.shape
    core = ax.program_id(0)
    assert ax.num_programs(0) == 4 and streams == 4 and w_proj.shape == (hidden, 3 * hidden)
    assert wkv_b.shape[0] == 3 and wkv_b.shape[1] == 512 and out_mtp_kv.shape == (3, rows, 512)

    inv4 = scalar(0.25, ax.fp32)
    oc_sl = token_slice(core, 4, hidden)
    kv_oc = token_slice(core, 4, 512)  # 128 cols/core
    norm_v = value(norm_w)
    chunk_step = 32 if rows > 32 else rows

    for c0 in range(0, rows, chunk_step):
        c_rows = min(chunk_step, rows - c0)
        t_sl = token_slice(core, 4, c_rows)

        h_cat = ax.dsl.create_tensor((c_rows, 3 * hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        if t_sl.start < t_sl.stop:
            g_sl = slice(c0 + t_sl.start, c0 + t_sl.stop)
            for ti, tap in enumerate((tap0, tap1, tap2)):
                r_loc = ax.dsl.load(tap[g_sl])
                m = ax.dsl.mul(ax.dsl.sum(r_loc, dim=1, output_dtype=ax.fp32), inv4, output_dtype=ax.bf16)
                ax.dsl.move(m, r=h_cat[t_sl, ti * hidden : (ti + 1) * hidden])
        publish(h_cat)

        y_shared = ax.dsl.create_tensor((c_rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        for left in range(oc_sl.start, oc_sl.stop, 256):
            oc = slice(left, min(left + 256, oc_sl.stop))
            linear(
                h_cat,
                w_proj[oc],
                s_proj[oc],
                f"main_proj_{c0}_{left}",
                ic_tile_size=1024,
                oc_tile_size=min(256, oc.stop - oc.start),
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                prefetch_weights=True,
                r=y_shared[:, oc],
            )
        publish(y_shared)

        if t_sl.start < t_sl.stop:
            rmsnorm(y_shared[t_sl], norm_v, eps=1e-20, r=y_shared[t_sl])
        publish(y_shared)

        for st in range(3):
            kv_shared = ax.dsl.create_tensor((c_rows, 512), ax.bf16, ax.MemoryType.SHARED_OCM)
            w_st = wkv_b[st : st + 1].reshape(512, wkv_b.shape[2])
            s_st = skv_b[st : st + 1].reshape(512, skv_b.shape[2])
            n_st = nkv_b[st : st + 1].reshape(512)
            linear(
                y_shared,
                w_st[kv_oc],
                s_st[kv_oc],
                f"mtp_wkv_{c0}_{st}",
                ic_tile_size=1024,
                oc_tile_size=128,
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                prefetch_weights=True,
                r=kv_shared[:, kv_oc],
            )
            publish(kv_shared)
            if t_sl.start < t_sl.stop:
                g_sl = slice(c0 + t_sl.start, c0 + t_sl.stop)
                kv_n = rmsnorm(kv_shared[t_sl], value(n_st), eps=1e-20)
                if cos0 is not None and sin0 is not None:
                    rotate(kv_n, value(cos0[g_sl]), value(sin0[g_sl]), r=kv_n)
                ax.dsl.store(kv_n.reshape(1, t_sl.stop - t_sl.start, 512), r=out_mtp_kv[st : st + 1, g_sl, :])

    return out_mtp_kv
