"""One M17 Talker layer and its separately compiled semantic head."""

import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, rope, silu_mul

from projection import project, reduce_residual


def attend(q, k, v, pk, pv, m, group):
    length = m.shape[-1]
    start = group * (length - 1)
    past = slice(start, start + length - 1)
    keys = ax.dsl.concat(ax.dsl.load(pk[past, :]), k, dim=0)
    values = ax.dsl.concat(ax.dsl.load(pv[past, :]), v, dim=0)
    # Four query heads on each core. Two adjacent cores share the same KV group.
    # L = 2048, including the current slot. Multiply [4,1,128] by [1,L,128] -> [4,L,128] FP32.
    product = ax.dsl.mul(q.reshape(4, 1, 128), keys.reshape(1, length, 128), output_dtype=ax.fp32)
    # Sum [4,L,128] FP32 across head channels -> [4,L] FP32.
    dots = ax.dsl.sum(product, dim=-1, output_dtype=ax.fp32)
    # Scale [4,L] by 1/sqrt(128) -> [4,L] FP32.
    scaled = ax.dsl.mul(dots, ax.dsl.full((1,), ax.fp32, 128**-0.5), output_dtype=ax.fp32)
    # Add [1,L] mask to [4,L], then softmax over L -> [4,L], all FP32.
    probs = ax.dsl.softmax(ax.dsl.add(scaled, m, output_dtype=ax.fp32), dim=-1, output_dtype=ax.fp32)
    # Multiply [4,L,1] by [1,L,128] -> [4,L,128] FP32.
    weighted = ax.dsl.mul(probs.reshape(4, length, 1), values.reshape(1, length, 128), output_dtype=ax.fp32)
    # Sum [4,L,128] over L -> [4,128] FP32, flattened per core.
    return ax.dsl.sum(weighted, dim=1, output_dtype=ax.fp32).reshape(1, 512)


def tile(bank, index, rows, cols):
    return ax.dsl.dynamic_ld(bank, index, dim=(0,), output_shape=(1, rows, cols)).reshape(rows, cols)


def decode(
    x,
    pk,
    pv,
    cs,
    mask,
    n1,
    n2,
    qn,
    kn,
    qw,
    kw,
    vw,
    ow,
    router,
    shared_score,
    sg,
    su,
    sd,
    gu,
    down,
    result,
    nk,
    nv,
    indices,
    weights,
    logits,
    coefficient,
):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    group = core // 2
    h = ax.dsl.load(x)
    # RMSNorm [1,1024] with [1,1024] scale -> [1,1024] FP32.
    z = rmsnorm(h, ax.dsl.load(n1))
    cr = ax.dsl.load(cs[0:1, :])
    sr = ax.dsl.load(cs[1:2, :])
    # Project one [1,1024] FP32 row to Q [1,512], K and V [1,128] FP32 using BF16 weights.
    q = project(z, qw[core * 512 : (core + 1) * 512, :], "q").reshape(1, 4, 128)
    kvrows = slice(group * 128, (group + 1) * 128)
    k = project(z, kw[kvrows, :], "k").reshape(1, 1, 128)
    v = project(z, vw[kvrows, :], "v")
    # Q/K RMSNorm then RoPE preserve [1,H,128] FP32 (H = 4 or 1), with [1,64] FP32 tables.
    q = rope(rmsnorm(q, ax.dsl.load(qn).reshape(1, 1, 128)), cr, sr).reshape(4, 128)
    k = rope(rmsnorm(k, ax.dsl.load(kn).reshape(1, 1, 128)), cr, sr).reshape(1, 128)
    # Only the even core in each pair writes the shared KV group to DDR.
    if core % 2 == 0:
        ax.dsl.store(x=k, r=nk[group : group + 1, :])
        ax.dsl.store(x=v, r=nv[group : group + 1, :])
    a = attend(q, k, v, pk, pv, ax.dsl.load(mask), group)
    outrows = slice(core * 1024, (core + 1) * 1024)
    # Project [1,512] through a BF16 strip, reduce and add h -> [1,1024] FP32.
    h = reduce_residual(h, project(a, ow[outrows, :], "o"), core, "attention")
    # RMSNorm [1,1024] with [1,1024] scale -> [1,1024] FP32.
    z = rmsnorm(h, ax.dsl.load(n2))
    # Router projection [1,1024] FP32 x [128,1024] BF16 -> [1,128] FP32.
    scores = project(z, router, "routing")
    # Softmax [1,128] over experts -> [1,128] FP32.
    prob = ax.dsl.softmax(scores, dim=-1, output_dtype=ax.fp32)
    # Top-k [1,128] FP32 -> [1,6] FP32 probabilities and [1,6] INT32 indices.
    scale, ids = ax.dsl.topk(prob, k=6, dim=-1)
    # Sum [1,6] FP32 over selected experts -> [1,1] FP32.
    total = ax.dsl.sum(scale, dim=-1, keepdim=True, output_dtype=ax.fp32)
    # Normalize [1,6] by [1,1] -> [1,6] FP32.
    scale = ax.dsl.div(scale, total, output_dtype=ax.fp32)
    # Elementwise product of two [1,1024] FP32 rows -> [1,1024] FP32.
    dot = ax.dsl.mul(z, ax.dsl.load(shared_score), output_dtype=ax.fp32)
    # Sum [1,1024] FP32, then sigmoid the [1,1] FP32 shared gate.
    coeff = ax.dsl.sigmoid(ax.dsl.sum(dot, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
    if core == 0:
        ax.dsl.store(x=scores, r=logits)
        ax.dsl.store(x=ids, r=indices)
        ax.dsl.store(x=scale, r=weights)
        ax.dsl.store(x=coeff, r=coefficient)
    # Each core holds 192 channels of the shared path and 96 of each selected expert.
    ss = slice(core * 192, (core + 1) * 192)
    # Gate and up each project [1,1024] FP32 through [192,1024] BF16 -> [1,192] FP32.
    g = project(z, sg[ss, :], "shared_gate")
    u = project(z, su[ss, :], "shared_up")
    # SiLU(g) * u, both [1,192] FP32 -> [1,192] FP32.
    act = silu_mul(g, u, activation_output_dtype=ax.fp32, output_dtype=ax.fp32)
    # Down projection [1,192] FP32 x [1024,192] BF16 -> [1,1024] FP32.
    shared = project(act, sd[outrows, :], "shared_down")
    # Scale [1,1024] by [1,1] -> [1,1024] FP32.
    mixed = ax.dsl.mul(shared, coeff, output_dtype=ax.fp32)
    for j in range(6):
        idx = ids[:, j : j + 1].reshape(1)
        tag = f"expert{j}"
        # Dynamic load selects a single expert from the full 128-entry BF16 bank.
        gate = tile(gu[:, core * 96 : (core + 1) * 96, :], idx, 96, 1024)
        up = tile(gu[:, 384 + core * 96 : 384 + (core + 1) * 96, :], idx, 96, 1024)
        # Gate and up each project [1,1024] FP32 through [96,1024] BF16 -> [1,96] FP32.
        g = project(z, gate, tag + "_g")
        u = project(z, up, tag + "_u")
        # SiLU(g) * u, both [1,96] FP32 -> [1,96] FP32.
        a = silu_mul(g, u, activation_output_dtype=ax.fp32, output_dtype=ax.fp32)
        d = tile(down[:, outrows, :], idx, 1024, 96)
        # Down projection [1,96] FP32 x [1024,96] BF16 -> [1,1024] FP32.
        partial = project(a, d, tag + "_d")
        # Multiply [1,1024] by [1,1] and add to [1,1024] -> [1,1024] FP32 in top-k order.
        mixed = ax.dsl.add(
            mixed, ax.dsl.mul(partial, scale[:, j : j + 1], output_dtype=ax.fp32), output_dtype=ax.fp32
        )
    # Reduce four [1,1024] FP32 partials and add h -> [1,1024] FP32.
    y = reduce_residual(h, mixed, core, "expert_reduction")
    if core == 0:
        ax.dsl.store(x=y, r=result)
    return result, nk, nv, indices, weights, logits, coefficient


def final_head(x, norm, head, hidden, scores):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    # RMSNorm [1,1024] with [1,1024] scale -> [1,1024] FP32.
    z = rmsnorm(ax.dsl.load(x), ax.dsl.load(norm))
    if core == 0:
        ax.dsl.store(x=z, r=hidden)
    rows = slice(core * 768, (core + 1) * 768)
    # Semantic projection [1,1024] FP32 x [768,1024] BF16 -> [1,768] FP32 per core.
    ax.dsl.store(x=project(z, head[rows, :], "semantic"), r=scores[:, rows])
    return hidden, scores
