"""P0-1: 4-Stream K-Split mHC branch entry helper for DeepSeek-V4.1-Flash (ax-dsl-kernels).

Eliminates 4-core x 4x redundant DDR reads of `hc` ([24, 20480]) across all 80 mHC branches
(40 Attention + 40 MoE):
  - Native BF16 `hc`: 314.6 MB -> 78.6 MB/step (-235.9 MB/chip!)
  - MXFP4 `hc`:       88.5 MB -> 22.1 MB/step (-66.4 MB/chip!)

Each core c loads ONLY stream c's 1/4 slice `hc[:, c*5120:(c+1)*5120]` from disjoint DDR addresses
(eliminating 4-core DDR bank conflicts), computes partial FP32 mix [T, 24] + partial sq_sum [T, 1],
reduces deterministically 0->1->2->3 in FP32, and evaluates exact `mhc_pre` + `mhc_post_comb`.
Zero modifications to npu-codebase / ax-kernels.
"""

from __future__ import annotations

import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import (
    mhc_post_comb,
    mhc_pre,
    publish,
    residual_tile,
    scalar,
    value,
)
from ax_kernels.deepseek_v4_1_flash_c4.linear import linear


def mhc_ksplit_begin(
    residual,
    incoming_pre,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    normalized,
    next_pre,
    post,
    comb,
    *,
    previous,
    store_post_comb: bool = True,
):
    """4-Stream K-Split mHC entry for decode/verify (rows <= 32, chunk_index is None)."""
    rows, streams, hidden = residual.shape
    assert streams == 4 and hc.shape == (24, 4 * hidden)
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    base_v, gain_v, norm_v = value(base), value(gain), value(norm)

    # 1. Each core produces its owned rows' residual_tile + RMSNormed layer input, and publishes residual to SHOCM.
    res_sh = ax.dsl.create_tensor((rows, streams, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    if owner.start < owner.stop:
        r = residual_tile(residual, owner, previous, None)
        ax.dsl.move(r, r=res_sh[owner])
        if incoming_pre is None:
            x_fold = r[:, 0:1, :].reshape(owner.stop - owner.start, hidden)
        else:
            weighted = ax.dsl.mul(
                r, value(incoming_pre[owner]).reshape(owner.stop - owner.start, streams, 1), output_dtype=ax.fp32
            )
            x_fold = ax.dsl.sum(weighted, dim=1, output_dtype=ax.bf16)
        rmsnorm(x_fold, norm_v, eps=1e-20, r=normalized[owner])
    publish(res_sh, normalized)

    # 2. Core c owns stream c: loads ONLY 1/4 of hc from disjoint DDR addresses.
    stream_c = ax.dsl.create_tensor((rows, hidden), ax.bf16)
    ax.dsl.move(res_sh[:, core : core + 1, :].reshape(rows, hidden), r=stream_c)
    k_sl = slice(core * hidden, (core + 1) * hidden)
    sc_sl = slice(core * (hidden // 32), (core + 1) * (hidden // 32))
    w_c = hc[:, k_sl]
    s_c = hc_scale[:, sc_sl] if hc_scale is not None else None
    mix_c = linear(
        stream_c,
        w_c,
        s_c,
        "hc_ksplit",
        output_dtype=ax.fp32,
        ic_tile_size=5120,
        prefetch_weights=True,
    )
    sq_c = ax.dsl.sum(ax.dsl.mul(stream_c, stream_c, output_dtype=ax.fp32), dim=-1, keepdim=True)

    mix_sh = ax.dsl.create_tensor((4, rows, 24), ax.fp32, ax.MemoryType.SHARED_OCM)
    sq_sh = ax.dsl.create_tensor((4, rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.move(mix_c.reshape(1, rows, 24), r=mix_sh[core : core + 1])
    ax.dsl.move(sq_c.reshape(1, rows, 1), r=sq_sh[core : core + 1])
    publish(mix_sh, sq_sh)

    # 3. Deterministic 0->1->2->3 FP32 reduction on each core's owned rows + exact mhc_pre / mhc_post_comb.
    local_post = local_comb = None
    if owner.start < owner.stop:
        n_loc = owner.stop - owner.start
        mix_acc = ax.dsl.create_tensor((n_loc, 24), ax.fp32)
        sq_acc = ax.dsl.create_tensor((n_loc, 1), ax.fp32)
        ax.dsl.move(mix_sh[0:1, owner, :].reshape(n_loc, 24), r=mix_acc)
        ax.dsl.move(sq_sh[0:1, owner, :].reshape(n_loc, 1), r=sq_acc)
        for s in range(1, 4):
            ax.dsl.add(mix_acc, mix_sh[s : s + 1, owner, :].reshape(n_loc, 24), output_dtype=ax.fp32, r=mix_acc)
            ax.dsl.add(sq_acc, sq_sh[s : s + 1, owner, :].reshape(n_loc, 1), output_dtype=ax.fp32, r=sq_acc)
        mean_sq = sq_acc * scalar(1.0 / (streams * hidden))
        logits = ax.dsl.div(mix_acc, ax.dsl.sqrt(mean_sq + scalar(1e-20)))
        pre, _ = mhc_pre(logits, None, base_v, gain_v)
        local_post, local_comb = mhc_post_comb(logits, base_v, gain_v)
        ax.dsl.store(pre, r=next_pre[owner])
        if store_post_comb:
            ax.dsl.store(local_post, r=post[owner])
            ax.dsl.store(local_comb, r=comb[owner])
    return local_post, local_comb
