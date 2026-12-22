"""Bound temporary OCM for the Omni ViT FP32 GELU cubic term."""
import axnn.dsl as ax
from ax_kernels.utils.activation import gelu_tanh


def vision_gelu(x, tag):
    assert x.shape == (1,128,4304) and x.dtype == ax.fp32
    result = ax.dsl.create_tensor(x.shape, ax.bf16, name=tag)
    # Preserve the original rounding points and output layout. Each FP32
    # intermediate now covers 538 KiB, one quarter of the projection.
    for row in range(0,128,32):
        rows = slice(row,row+32)
        # tanh-GELU [1,32,4304] FP32 -> the corresponding BF16 output slice.
        gelu_tanh(x[:,rows,:], r=result[:,rows,:])
    return result
