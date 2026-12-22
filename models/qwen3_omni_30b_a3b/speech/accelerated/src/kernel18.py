"""Multi-row Talker prefill. All projections use the resident M14 BF16 weights."""
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear, rope
from schedule18 import B, G, TOP


def quotient(numerator, denom):
    # One residual correction restores precision lost by the approximate division.
    ratio = ax.dsl.div(numerator, denom, output_dtype=ax.fp32)
    delta = ax.dsl.sub(numerator, ax.dsl.mul(ratio, denom, output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(ratio, ax.dsl.div(delta, denom, output_dtype=ax.fp32), output_dtype=ax.fp32)


def rmsnorm(x, weight):
    # All widths are powers of two. Multiplication by the exact reciprocal
    # avoids introducing a hardware division error into the mean square.
    squared = ax.dsl.mul(x, x, output_dtype=ax.fp32)
    s = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
    mean = ax.dsl.mul(s, ax.dsl.full((1,), ax.fp32, 1. / x.shape[-1]), output_dtype=ax.fp32)
    var = ax.dsl.add(mean, ax.dsl.full((1,), ax.fp32, 1.e-6), output_dtype=ax.fp32)
    # Refine the scalar inverse RMS once per row before channel broadcasting.
    inv = ax.dsl.div(ax.dsl.full((1,), ax.fp32, 1.), ax.dsl.sqrt(var), output_dtype=ax.fp32)
    square = ax.dsl.mul(inv, inv, output_dtype=ax.fp32)
    residual = ax.dsl.sub(ax.dsl.full((1,), ax.fp32, 1.), ax.dsl.mul(var, square, output_dtype=ax.fp32), output_dtype=ax.fp32)
    half = ax.dsl.mul(inv, ax.dsl.full((1,), ax.fp32, .5), output_dtype=ax.fp32)
    inv = ax.dsl.add(inv, ax.dsl.mul(half, residual, output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.mul(ax.dsl.mul(x, inv, output_dtype=ax.fp32), weight, output_dtype=ax.fp32)


def logistic(x):
    # Stable FP32 sigmoid = exp(min(x,0)) / (1 + exp(-abs(x))). Both
    # exponentials have non-positive arguments, including on saturated gates.
    zero = ax.dsl.full((1,), ax.fp32, 0.)
    one = ax.dsl.full((1,), ax.fp32, 1.)
    neg = ax.dsl.sub(zero, x, output_dtype=ax.fp32)
    numerator = ax.dsl.exp(ax.dsl.minimum(x, zero, output_dtype=ax.fp32), output_dtype=ax.fp32)
    small = ax.dsl.exp(ax.dsl.minimum(x, neg, output_dtype=ax.fp32), output_dtype=ax.fp32)
    return quotient(numerator, ax.dsl.add(one, small, output_dtype=ax.fp32))


def swiglu(gate, up):
    # The fused AX8860 SiLU approximation affects very small router margins downstream.
    silu = ax.dsl.mul(gate, logistic(gate), output_dtype=ax.fp32)
    return ax.dsl.mul(silu, up, output_dtype=ax.fp32)


def split(x):
    # A BF16 high part carries eight significant bits. Split both residuals to
    # retain about 24 significant bits before the FP32 matrix accumulation.
    hi = ax.dsl.cast(x, dtype=ax.bf16)
    r1 = ax.dsl.sub(x, ax.dsl.cast(hi, dtype=ax.fp32), output_dtype=ax.fp32)
    mid = ax.dsl.cast(r1, dtype=ax.bf16)
    r2 = ax.dsl.sub(r1, ax.dsl.cast(mid, dtype=ax.fp32), output_dtype=ax.fp32)
    return hi, mid, ax.dsl.cast(r2, dtype=ax.bf16)


def expanded(x):
    high, middle, low = split(x)
    return ax.dsl.concat(high, ax.dsl.concat(middle, low, dim=0), dim=0)


def project(parts, weight, tag):
    # BF16 [3M,K] @ BF16 [D,K]^T -> FP32 [3M,D]. Sum smaller terms first.
    m = parts.shape[0] // 3
    y = linear(parts, weight, None, tag, output_dtype=ax.fp32, oc_tile_size=128)
    correction = ax.dsl.add(y[m:2*m, :], y[2*m:, :], output_dtype=ax.fp32)
    return ax.dsl.add(y[:m, :], correction, output_dtype=ax.fp32)


def qkv(x, cs, n1, qn, kn, qw, kw, vw, q, k0, k1, v0, v1):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    group = core // 2
    # FP32 [64,1024] -> BF16 [192,1024] shared by the three projections.
    z = expanded(rmsnorm(ax.dsl.load(x), ax.dsl.load(n1)))
    cos = ax.dsl.load(cs[:, 0:1, :]).reshape(B, 64)
    sin = ax.dsl.load(cs[:, 1:2, :]).reshape(B, 64)
    cols = slice(512 * core, 512 * (core + 1))
    query = project(z, qw[cols, :], 'query').reshape(B, 4, 128)
    # Apply Q/K norm independently per 128-wide head, then the live FP32 MRoPE.
    query = rmsnorm(query, ax.dsl.load(qn).reshape(1, 1, 128))
    ax.dsl.store(x=rope(query, cos, sin).reshape(B, 512), r=q[:, cols])
    if core % 2 == 0:
        rows = slice(128 * group, 128 * (group + 1))
        key = project(z, kw[rows, :], 'key').reshape(B, 1, 128)
        key = rmsnorm(key, ax.dsl.load(kn).reshape(1, 1, 128))
        value = project(z, vw[rows, :], 'value')
        # One writer per group. The host binds this tile directly into the FP32 banks.
        ax.dsl.store(x=rope(key, cos, sin).reshape(B, 128), r=(k0, k1)[group])
        ax.dsl.store(x=value, r=(v0, v1)[group])
    return q, k0, k1, v0, v1


def reduce4(part, core, tag):
    # Four disjoint FP32 [64,1024] slices. All readers see all producers after sub.
    shared = ax.dsl.create_tensor((4 * B, 1024), ax.fp32, ax.MemoryType.SHARED_OCM, name=tag)
    ax.dsl.move(x=part, r=shared[core * B:(core + 1) * B, :])
    axd.pub(shared)
    axd.sub(shared)
    total = shared[:B, :]
    for i in range(1, 4):
        total = ax.dsl.add(total, shared[i * B:(i + 1) * B, :], output_dtype=ax.fp32)
    return total


def router_dot(z, router):
    # Compute a 16-row shard by streaming eight experts at a time. Each
    # product is accumulated along the hidden dimension by the vector unit.
    x = z.reshape(16, 1, 1024)
    for offset in range(0, 128, 8):
        w = ax.dsl.load(router[offset:offset+8, :]).reshape(1, 8, 1024)
        weight = ax.dsl.cast(w, dtype=ax.fp32)
        products = ax.dsl.mul(x, weight, output_dtype=ax.fp32)
        block = ax.dsl.sum(products, dim=-1, keepdim=False, output_dtype=ax.fp32)
        full = block if offset == 0 else ax.dsl.concat(full, block, dim=1)
    return full


def post(x, context, n2, ow, router, shared_score, sg, su, sd, z, base, ids, prob, logits):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    rows = slice(core * 1024, (core + 1) * 1024)
    # FP32 [64,512] shards -> [64,1024]. Add the attention residual once.
    ctx = ax.dsl.load(context[:, core * 512:(core + 1) * 512])
    o = project(expanded(ctx), ow[rows, :], 'output')
    h = ax.dsl.add(ax.dsl.load(x), reduce4(o, core, 'attention_sum'), output_dtype=ax.fp32)
    norm = rmsnorm(h, ax.dsl.load(n2))
    p = expanded(norm)
    # Positive normalization preserves the ranking. Select before softmax so
    # that exponent rounding cannot collapse nearby but unequal logits.
    span = slice(core * 16, (core + 1) * 16)
    scores = router_dot(norm[span, :], router)
    selected, indices = ax.dsl.topk(scores, k=TOP, dim=-1)
    scale = ax.dsl.softmax(selected, dim=-1, output_dtype=ax.fp32)
    ax.dsl.store(x=norm[span, :], r=z[span, :])
    ax.dsl.store(x=indices, r=ids[span, :])
    ax.dsl.store(x=scale, r=prob[span, :])
    ax.dsl.store(x=scores, r=logits[span, :])
    # Each core owns 192 channels of the shared FP32 SwiGLU.
    strip = slice(core * 192, (core + 1) * 192)
    g = project(p, sg[strip, :], 'shared_gate')
    u = project(p, su[strip, :], 'shared_up')
    act = swiglu(g, u)
    shared = project(expanded(act), sd[rows, :], 'shared_down')
    dot = ax.dsl.mul(norm, ax.dsl.load(shared_score), output_dtype=ax.fp32)
    score = ax.dsl.sum(dot, dim=-1, keepdim=True, output_dtype=ax.fp32)
    coeff = logistic(score)
    mixed = ax.dsl.mul(shared, coeff, output_dtype=ax.fp32)
    y = reduce4(mixed, core, 'shared_sum')
    if core == 0:
        ax.dsl.store(x=ax.dsl.add(h, y, output_dtype=ax.fp32), r=base)
    return z, base, ids, prob, logits


def expert(z, tok, gu0, gu1, gu2, gu3, down0, down1, down2, down3, out):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    # A slot owns one expert and up to 32 independent FP32 normalized rows.
    indexes = ax.dsl.load(tok[core:core + 1, :]).reshape(G)
    values = ax.dsl.index_select(z, indexes, dim=0)
    gu = (gu0, gu1, gu2, gu3)[core]
    down = (down0, down1, down2, down3)[core]
    gates = project(expanded(values), gu, 'gate_up')
    act = swiglu(gates[:, :384], gates[:, 384:])
    # The decode graph stores a logical [1024,384] down weight as four [1024,96] strips.
    for i in range(4):
        p = expanded(act[:, i * 96:(i + 1) * 96])
        d = project(p, down[i * 1024:(i + 1) * 1024, :], f'down{i}')
        total = d if i == 0 else ax.dsl.add(total, d, output_dtype=ax.fp32)
    ax.dsl.store(x=total, r=out[core * G:(core + 1) * G, :])
    return out


def combine(base, loc, scale, pool, out):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    size = B // 4
    span = slice(core * size, (core + 1) * size)
    # Each core owns 16 complete rows. Only the six inverse locations can contribute.
    residual = ax.dsl.load(base[span, :])
    coeff = ax.dsl.load(scale[span, :])
    for rank in range(TOP):
        ids = ax.dsl.load(loc[rank:rank + 1, span]).reshape(size)
        x = ax.dsl.index_select(pool, ids, dim=0)
        term = ax.dsl.mul(x, coeff[:, rank:rank + 1], output_dtype=ax.fp32)
        total = term if rank == 0 else ax.dsl.add(total, term, output_dtype=ax.fp32)
    ax.dsl.store(x=ax.dsl.add(residual, total, output_dtype=ax.fp32), r=out[span, :])
    return out


def product(a, b):
    # Keep products of orders 0, 1 and 2. The first omitted term is O(2^-24).
    ah, am, al = split(a)
    bh, bm, bl = b
    hi = ax.dsl.matmul(ah, bh, transposed=True, output_dtype=ax.fp32)
    correction = ax.dsl.matmul(am, bm, transposed=True, output_dtype=ax.fp32)
    for x, w in ((al, bh), (ah, bl), (am, bh), (ah, bm)):
        term = ax.dsl.matmul(x, w, transposed=True, output_dtype=ax.fp32)
        correction = ax.dsl.add(correction, term, output_dtype=ax.fp32)
    return ax.dsl.add(hi, correction, output_dtype=ax.fp32)


def attention(q, k0, k1, v0, v1, mask, context):
    assert ax.num_programs(0) == 4
    core = ax.program_id(0)
    group = core // 2
    # Two adjacent cores use the same KV bank. Reuse [W,128] K and [128,W] V^T.
    keys = split(ax.dsl.load((k0, k1)[group]))
    values = split(ax.dsl.transpose(ax.dsl.load((v0, v1)[group]), perm=(1, 0)))
    bias = ax.dsl.load(mask)
    scale = ax.dsl.full((1,), ax.fp32, 128 ** -0.5)
    for head in range(4 * core, 4 * (core + 1)):
        cols = slice(head * 128, (head + 1) * 128)
        # FP32 [64,W] softmax is causal by absolute sequence row, independent of MRoPE.
        dots = product(ax.dsl.load(q[:, cols]), keys)
        scores = ax.dsl.mul(dots, scale, output_dtype=ax.fp32)
        masked = ax.dsl.add(scores, bias, output_dtype=ax.fp32)
        probs = ax.dsl.softmax(masked, dim=-1, output_dtype=ax.fp32)
        ax.dsl.store(x=product(probs, values), r=context[:, cols])
    return context
