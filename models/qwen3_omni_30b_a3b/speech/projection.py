"""Compensated BF16 projection and fixed-order, four-core FP32 residuals."""

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear


def project(x, matrix, tag):
    # A single weight tile serves both the high and the residual activation rows.
    # Cast x [1,K] FP32 to the high row [1,K] BF16.
    hi = ax.dsl.cast(x, dtype=ax.bf16)
    # Widen hi and subtract it from x, both [1,K] FP32, to get the residual [1,K] FP32.
    delta = ax.dsl.sub(x, ax.dsl.cast(hi, dtype=ax.fp32), output_dtype=ax.fp32)
    # Cast the residual [1,K] FP32 to BF16 and stack both rows into [2,K] BF16.
    pair = ax.dsl.concat(hi, ax.dsl.cast(delta, dtype=ax.bf16), dim=0)
    # Linear [2,K] x [N,K] BF16 -> [2,N] FP32, tiled by 128 output channels.
    y = linear(pair, matrix, None, tag, output_dtype=ax.fp32, oc_tile_size=128)
    # Add the two projected [1,N] FP32 rows -> [1,N] FP32.
    return ax.dsl.add(y[0:1, :], y[1:2, :], output_dtype=ax.fp32)


def reduce_residual(x, partial, core, tag):
    # Each tensor-parallel down projection contributes to all 1024 residual channels.
    shared = ax.dsl.create_tensor((4, 1024), ax.fp32, ax.MemoryType.SHARED_OCM, name=tag)
    ax.dsl.move(x=partial, r=shared[core : core + 1, :])
    axd.pub(shared)
    axd.sub(shared)
    total = shared[0:1, :]
    for i in range(1, 4):
        # Add [1,1024] FP32 partials in core order -> [1,1024] FP32.
        total = ax.dsl.add(total, shared[i : i + 1, :], output_dtype=ax.fp32)
    # Residual add [1,1024] + [1,1024] -> [1,1024], all FP32.
    return ax.dsl.add(x, total, output_dtype=ax.fp32)
