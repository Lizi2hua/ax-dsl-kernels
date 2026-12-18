"""Qwen3.8-27B 8-row fused head (role ``lm_head.verify8``): RMSNorm + MXFP4 GEMM + 4-core ArgMax.

Qwen3.6's ``kernels.lm_head_online.rmsnorm_gemm`` carries the fused RMSNorm + MXFP4 GEMM + 4-core ArgMax with
``argmax_ids`` / ``argmax_top_logits`` (``ax_kernels.models.common.lm_head.rmsnorm_gemm`` has no ``argmax_ids``);
the 27B head is that function at K = 5120, V = 248320 with 8 rows. ``m_scalar`` is the live row count, so one
kernel serves T <= 8 (the adapter feeds a batch decode's 8-row output buffer straight into it, skipping the F32
round trip).
"""
from __future__ import annotations

import axnn.dsl as ax

from ax_kernels.config import RUN_MODE

from kernels.lm_head_online import rmsnorm_gemm

VOCAB, HIDDEN = 248320, 5120


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify8_27b(x, norm_w, w, s, m, *, ids, top_logits, out):
    """``x [8, 5120]`` bf16 -> ``ids [8]``, ``top_logits [8]``, ``out [8, 248320]`` f32; ``m [1]``: live rows."""
    rows = x.shape[0]
    tile_m = min(rows, 16)
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=out,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(tile_m, 256, tile_m),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=True,
        m_scalar=m,
    )
    return ids, top_logits, out
