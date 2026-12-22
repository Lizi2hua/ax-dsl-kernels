"""One M17 Code Predictor position through all five layers on four cores."""

import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, rope, silu_mul

from projection import project, reduce_residual


def attend(q, k, v, past_k, past_v, m, core, layer, tag):
    # Each core owns two GQA groups. Past slots 0..14 are masked beyond the
    # context length. Slot 15 is always the newly computed K/V for this step.
    dst = ax.dsl.create_tensor((4, 128), ax.fp32, ax.MemoryType.OCM, name=tag)
    scale = ax.dsl.full((1,), ax.fp32, 128**-0.5)
    for group in range(2):
        row = (layer * 8 + core * 2 + group) * 15
        pk = ax.dsl.load(past_k[row : row + 15, :])
        pv = ax.dsl.load(past_v[row : row + 15, :])
        keys = ax.dsl.concat(pk, k[group : group + 1, :], dim=0)
        values = ax.dsl.concat(pv, v[group : group + 1, :], dim=0)
        pair = slice(2 * group, 2 * group + 2)
        # Multiply [2,1,128] by [1,16,128] -> [2,16,128] FP32.
        products = ax.dsl.mul(q[pair, :].reshape(2, 1, 128), keys.reshape(1, 16, 128), output_dtype=ax.fp32)
        # Sum [2,16,128] across channels -> [2,16] FP32.
        dots = ax.dsl.sum(products, dim=-1, output_dtype=ax.fp32)
        # Scale [2,16] by 1/sqrt(128) and add [1,16] mask -> [2,16] FP32.
        scores = ax.dsl.add(ax.dsl.mul(dots, scale, output_dtype=ax.fp32), m, output_dtype=ax.fp32)
        # Softmax each [2,16] row over the 16 positions -> [2,16] FP32.
        probs = ax.dsl.softmax(scores, dim=-1, output_dtype=ax.fp32)
        # Multiply [2,16,1] by [1,16,128] -> [2,16,128] FP32.
        weighted = ax.dsl.mul(probs.reshape(2, 16, 1), values.reshape(1, 16, 128), output_dtype=ax.fp32)
        # Sum [2,16,128] across positions -> [2,128] FP32.
        a = ax.dsl.sum(weighted, dim=1, output_dtype=ax.fp32)
        ax.dsl.move(x=a, r=dst[pair, :])
    return dst.reshape(1, 512)


def cp_step(
    x,
    past_k,
    past_v,
    cs,
    attention,
    norm1,
    norm2,
    q_norm,
    k_norm,
    final_norm,
    wq,
    wk,
    wv,
    wo,
    gate,
    up,
    down,
    head,
    new_k,
    new_v,
    logits,
):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    hidden = ax.dsl.load(x)
    cosine = ax.dsl.load(cs[0:1, :])
    sine = ax.dsl.load(cs[1:2, :])
    m = ax.dsl.load(attention)
    for i in range(5):
        tag = f"cp{i}_"
        # RMSNorm [1,1024] with [1,1024] scale -> [1,1024] FP32.
        h = rmsnorm(hidden, ax.dsl.load(norm1[i : i + 1, :]))
        part = i * 4 + core
        qs = slice(part * 512, (part + 1) * 512)
        ks = slice(part * 256, (part + 1) * 256)
        # Core-local Q/K/V channels are contiguous. Apply QK norm per 128-wide head.
        # Project [1,1024] FP32 to Q [1,512], K and V [1,256] FP32 with BF16 weights.
        q = project(h, wq[qs, :], tag + "q").reshape(1, 4, 128)
        k = project(h, wk[ks, :], tag + "k").reshape(1, 2, 128)
        v = project(h, wv[ks, :], tag + "v").reshape(2, 128)
        # Q/K RMSNorm with [1,1,128] scales preserves [1,H,128] FP32 (H = 4 or 2).
        q = rmsnorm(q, ax.dsl.load(q_norm[i : i + 1, :]).reshape(1, 1, 128))
        k = rmsnorm(k, ax.dsl.load(k_norm[i : i + 1, :]).reshape(1, 1, 128))
        # Q/K RoPE with two [1,64] FP32 tables preserves [1,H,128] FP32 before flattening.
        q = rope(q, cosine, sine).reshape(4, 128)
        k = rope(k, cosine, sine).reshape(2, 128)
        out = slice(2 * part, 2 * part + 2)
        ax.dsl.store(x=k, r=new_k[out, :])
        ax.dsl.store(x=v, r=new_v[out, :])
        a = attend(q, k, v, past_k, past_v, m, core, i, tag + "attended")
        # Columns of attention output and FFN down are packed into four row-major strips.
        cols = slice(part * 1024, (part + 1) * 1024)
        # Project [1,512] FP32 through a BF16 strip, reduce and add hidden -> [1,1024] FP32.
        hidden = reduce_residual(hidden, project(a, wo[cols, :], tag + "o"), core, tag + "attn_reduce")
        # RMSNorm [1,1024] with [1,1024] scale -> [1,1024] FP32.
        z = rmsnorm(hidden, ax.dsl.load(norm2[i : i + 1, :]))
        fs = slice(part * 768, (part + 1) * 768)
        # Gate and up each project [1,1024] FP32 through [768,1024] BF16 -> [1,768] FP32.
        g = project(z, gate[fs, :], tag + "gate")
        u = project(z, up[fs, :], tag + "up")
        # SiLU(g) * u, both [1,768] FP32 -> [1,768] FP32.
        act = silu_mul(g, u, activation_output_dtype=ax.fp32, output_dtype=ax.fp32)
        # Project [1,768] FP32 through a BF16 strip, reduce and add hidden -> [1,1024] FP32.
        hidden = reduce_residual(hidden, project(act, down[cols, :], tag + "down"), core, tag + "mlp_reduce")
    # RMSNorm [1,1024] with [1,1024] scale -> [1,1024] FP32.
    last = rmsnorm(hidden, ax.dsl.load(final_norm))
    rows = slice(core * 512, (core + 1) * 512)
    # Head projection [1,1024] FP32 x [512,1024] BF16 -> [1,512] FP32 per core.
    ax.dsl.store(x=project(last, head[rows, :], "cp_head"), r=logits[:, rows])
    return new_k, new_v, logits
