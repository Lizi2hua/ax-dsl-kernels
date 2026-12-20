"""HC write fused with the FFN hyper-connection read.

The published prefill graph writes ``res_mid = res_in + s*y`` to DDR and then
the FFN HC read immediately loads ``res_mid`` back and normalizes it.  This
helper keeps the FP32 write result in OCM, stores it to DDR for the MoE, and
computes exactly the same per-branch RMS-normalized activation from that OCM
copy.  The FFN read therefore skips one 8.4 MB DDR read (and its load job)
while every arithmetic operation keeps the published ordering.
"""

from __future__ import annotations

import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from sgl_kernel_axera.models.bank_access import load_tile
from sgl_kernel_axera.models.qwen38_fn.ops import (
    bank_linear,
    is_mxfp8_scale,
)


def _store_or_move(src, dst):
    if dst.memory_type == ax.MemoryType.DDR:
        ax.dsl.store(src, r=dst)
    else:
        ax.dsl.move(src, r=dst)


def hc_write_norm(
    residual, branch, injection, norm_weight, banks, out,
    normed_local, normed_all, row_start, row_stop, *, tile=16, eps=1e-6,
    write_all=True,
):
    """Write ``res_mid`` and its FFN RMS-normalized form in one pass."""
    rows, branches, hidden = residual.shape
    gain = ax.dsl.add(
        load_tile(norm_weight, banks=banks),
        ax.dsl.full((1,), ax.fp32, 1),
        output_dtype=ax.fp32,
    ).reshape(branches, hidden)
    branch_local = branch.shape[0] == (row_stop - row_start) and rows != (row_stop - row_start)
    for start in range(row_start, row_stop, tile):
        stop = min(start + tile, row_stop)
        n = stop - start
        value = (
            ax.dsl.load(residual[start:stop])
            if residual.memory_type == ax.MemoryType.DDR else residual[start:stop]
        )
        b_sl = slice(start - row_start, stop - row_start) if branch_local else slice(start, stop)
        y = (
            ax.dsl.load(branch[b_sl])
            if branch.memory_type == ax.MemoryType.DDR else branch[b_sl]
        )
        s = (
            ax.dsl.load(injection[start:stop])
            if injection.memory_type == ax.MemoryType.DDR
            else injection[start:stop]
        )
        contribution = ax.dsl.mul(
            s.reshape(n, branches, 1),
            y.reshape(n, 1, hidden),
            output_dtype=ax.fp32,
        )
        result = ax.dsl.add(value, contribution, output_dtype=ax.fp32)
        ax.dsl.store(result, r=out[start:stop])

        squared = ax.dsl.mul(result, result, output_dtype=ax.fp32)
        square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True,
                                output_dtype=ax.fp32)
        mean = ax.dsl.div(
            square_sum, ax.dsl.full((1,), ax.fp32, float(hidden)),
            output_dtype=ax.fp32,
        )
        denom = ax.dsl.sqrt(
            ax.dsl.add(mean, ax.dsl.full((1,), ax.fp32, eps),
                       output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )
        inv = ax.dsl.reciprocal(denom, output_dtype=ax.fp32)
        normalized = ax.dsl.mul(
            ax.dsl.mul(result, inv, output_dtype=ax.fp32),
            gain.reshape(1, branches, hidden),
            output_dtype=ax.bf16,
        )
        ax.dsl.move(normalized, r=normed_local[start - row_start:stop - row_start])
        if write_all:
            ax.dsl.move(normalized, r=normed_all[start:stop])
    return normed_all if write_all else normed_local


def hc_read_from_normed_private(
    normed_local, hc_weights, banks, out_mixed, out_injection,
    row_start, row_stop, *, tag,
):
    """FFN HC read with every projection kept inside one core.

    This keeps the C3 write/normalization fusion but deliberately avoids the
    cross-core low-rank and normalized exchanges used by C2.  Each core owns
    64 rows and performs the full-width up projection for those rows.
    """
    rows, branches, hidden = normed_local.shape
    norm_weight, w_down, w_up, w_inject = hc_weights[:4]
    w_down_scale = hc_weights[4]
    w_down_scale2 = hc_weights[5]
    w_up_scale = hc_weights[6]
    w_up_scale2 = hc_weights[7]
    local_rows = row_stop - row_start
    assert local_rows == rows
    assert branches == 4 and hidden == 2048
    flat = normed_local.reshape(local_rows, branches * hidden)
    divisor = ax.dsl.full((1,), ax.fp32, float(branches))

    if w_inject is not None:
        write_logits = bank_linear(
            flat, w_inject, f"q38fn_hc_private_inject_{tag}", banks=banks,
            oc_tile=4,
        )
        injection = ax.dsl.mul(
            ax.dsl.sigmoid(
                ax.dsl.div(write_logits, divisor, output_dtype=ax.bf16),
                output_dtype=ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        _store_or_move(injection, out_injection[row_start:row_stop])

    down_scale2 = None if is_mxfp8_scale(w_down_scale) else w_down_scale2
    projected = bank_linear(
        flat, w_down, f"q38fn_hc_private_down_{tag}", banks=banks,
        oc_tile=w_down.shape[0],
        ic_tile=int(os.environ.get("Q38_R43_HC_DOWN_IC", "1024")),
        weight_scale=w_down_scale,
        weight_scale2=down_scale2,
    )
    low_rank = ax.dsl.silu(
        ax.dsl.div(projected, divisor, output_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )
    up_scale2 = None if is_mxfp8_scale(w_up_scale) else w_up_scale2
    up_acc = (
        ax.bf16 if os.environ.get("Q38_R43_HC_UP_ACC") == "bf16" else ax.fp32
    )
    logits = bank_linear(
        low_rank, w_up, f"q38fn_hc_private_up_{tag}", banks=banks,
        ic_tile=w_down.shape[0],
        oc_tile=int(os.environ.get("Q38_R43_HC_UP_OC", "512")),
        weight_scale=w_up_scale,
        weight_scale2=up_scale2,
        accumulation_dtype=up_acc,
    )
    gate = ax.dsl.sigmoid(logits, output_dtype=ax.bf16).reshape(
        local_rows, branches, hidden
    )
    weighted = ax.dsl.mul(gate, normed_local, output_dtype=ax.bf16)
    mixed = ax.dsl.div(
        ax.dsl.sum(weighted, dim=1, output_dtype=ax.fp32),
        divisor, output_dtype=ax.bf16,
    )
    _store_or_move(mixed, out_mixed[row_start:row_stop])
    return mixed


def hc_read_from_normed(
    normed_local, normed_all, hc_weights, banks, out_mixed, out_injection,
    row_start, row_stop, *, tag,
):
    """FFN HC read from an already-normalized activation."""
    rows, branches, hidden = normed_all.shape
    norm_weight, w_down, w_up, w_inject = hc_weights[:4]
    w_down_scale = hc_weights[4]
    w_down_scale2 = hc_weights[5]
    w_up_scale = hc_weights[6]
    w_up_scale2 = hc_weights[7]
    core = ax.program_id(0)
    cores = ax.num_programs(0)
    lowrank = w_down.shape[0]
    assert cores == 4 and rows == 256
    assert branches == 4 and hidden == 2048 and lowrank == 256
    local_rows = row_stop - row_start
    hidden_per_core = hidden // cores
    lowrank_per_core = lowrank // cores
    hidden_owned = slice(core * hidden_per_core, (core + 1) * hidden_per_core)
    lowrank_owned = slice(core * lowrank_per_core,
                          (core + 1) * lowrank_per_core)

    normalized = normed_local[:local_rows]
    flat = normalized.reshape(local_rows, branches * hidden)

    if w_inject is not None:
        write_logits = bank_linear(
            flat, w_inject, f"q38fn_hc_shard_inject_{tag}", banks=banks,
            oc_tile=4,
        )
        injection = ax.dsl.mul(
            ax.dsl.sigmoid(
                ax.dsl.div(
                    write_logits,
                    ax.dsl.full((1,), ax.fp32, float(branches)),
                    output_dtype=ax.bf16,
                ),
                output_dtype=ax.bf16,
            ),
            ax.dsl.full((1,), ax.fp32, 2),
            output_dtype=ax.bf16,
        )
        _store_or_move(injection, out_injection[row_start:row_stop])

    down_scale2 = None if is_mxfp8_scale(w_down_scale) else w_down_scale2
    projected = bank_linear(
        flat, w_down,
        f"q38fn_hc_shard_down_{tag}",
        banks=banks,
        oc_tile=lowrank,
        weight_scale=w_down_scale,
        weight_scale2=down_scale2,
    )
    low_rank = ax.dsl.silu(
        ax.dsl.div(
            projected, ax.dsl.full((1,), ax.fp32, float(branches)),
            output_dtype=ax.bf16,
        ),
        output_dtype=ax.bf16,
    )
    low_all = ax.dsl.create_tensor(
        (rows, lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_hc_shard_lowrank_{tag}",
    )
    ax.dsl.move(low_rank, r=low_all[row_start:row_stop])
    axd.pub(low_all)
    axd.sub(low_all)
    # All rows of ``normed_all`` were written by hc_write_norm; publish before
    # the output-channel-sharded up projection reads other cores' rows.
    axd.pub(normed_all)
    axd.sub(normed_all)

    up_scale2 = None if is_mxfp8_scale(w_up_scale) else w_up_scale2
    divisor = ax.dsl.full((1,), ax.fp32, float(branches))
    accumulated = None
    for branch in range(branches):
        row_lo = branch * hidden + hidden_owned.start
        row_hi = branch * hidden + hidden_owned.stop
        logits = bank_linear(
            low_all,
            w_up[row_lo:row_hi, :],
            f"q38fn_hc_shard_up_b{branch}_{tag}",
            banks=banks,
            ic_tile=lowrank,
            oc_tile=hidden_per_core,
            weight_scale=None if w_up_scale is None
            else w_up_scale[row_lo:row_hi, :],
            weight_scale2=up_scale2,
        )
        gate = ax.dsl.sigmoid(logits, output_dtype=ax.bf16)
        weighted = ax.dsl.mul(
            gate,
            normed_all[:, branch:branch + 1, hidden_owned].reshape(
                rows, hidden_per_core
            ),
            output_dtype=ax.bf16,
        )
        accumulated = (
            weighted if accumulated is None
            else ax.dsl.add(accumulated, weighted, output_dtype=ax.fp32)
        )
    mixed = ax.dsl.div(accumulated, divisor, output_dtype=ax.bf16)
    mixed_shared = ax.dsl.create_tensor(
        (rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM,
        name=f"q38fn_hc_shard_mixed_{tag}",
    )
    ax.dsl.move(mixed, r=mixed_shared[:, hidden_owned])
    axd.pub(mixed_shared)
    axd.sub(mixed_shared)
    _store_or_move(mixed_shared[row_start:row_stop],
                   out_mixed[row_start:row_stop])
    return mixed_shared


__all__ = ["hc_write_norm", "hc_read_from_normed", "hc_read_from_normed_private"]
