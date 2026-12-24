"""Multi-resolution vision projection and normalization for Qwen3-Omni (N in {512, 1024, 1536})."""
import os

import axnn.dsl as ax
from ax_kernels.utils.linear import linear
from config import load_config

VC = load_config()["vision_config"]
H, NH, F, OUT = VC["hidden_size"], VC["num_heads"], VC["intermediate_size"], VC["out_hidden_size"]
HD = H // NH
PS, TPS, MERGE = VC["patch_size"], VC["temporal_patch_size"], VC["spatial_merge_size"]
CP = 3 * PS * PS  # pixels per patch (one temporal frame)
EPS = 1e-6
N = int(os.environ.get("VIT_N", "1536"))
BC, QB, CORES, MT = 128, 512, 4, 128
RC = N // CORES  # rows per core (embed, pre, post, merge)
NHC = NH // CORES  # heads per core (attention)
assert N % BC == 0 and N % QB == 0 and RC % MT == 0 and MT % (MERGE * MERGE) == 0 and NH % CORES == 0


def oc_tile(cols):
    """Output-channel tile so one bf16 weight tile stays around 512 KB of OCM."""
    return max(16, min(256, (512 * 1024) // (cols * 2)))


def proj(x, w, b, name, output_dtype=ax.bf16):
    """x @ w.T + b (bias added in fp32)"""
    y = linear(x, w, None, name, output_dtype=ax.fp32, oc_tile_size=oc_tile(w.shape[1]))
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, w.shape[0]), output_dtype=output_dtype)


def layernorm(x, w, b):
    """LayerNorm over the last dim in fp32, bf16 out"""
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=EPS)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), ax.dsl.load(w).reshape(1, 1, x.shape[-1]), output_dtype=ax.fp32)
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, x.shape[-1]), output_dtype=ax.bf16)
