"""Four independent AX8860 programs. No checkpoint data enters graph constants."""
import axnn.dsl as ax
from ax_kernels.utils import linear


def scalar(x):
    return ax.dsl.full((1,), ax.fp32, x)


def add(x, y):
    # FP32 x, y broadcast to the larger matrix shape -> FP32 matrix.
    return ax.dsl.add(x, y, output_dtype=ax.fp32)


def mul(x, y):
    # FP32 x, y broadcast to the larger matrix shape -> FP32 matrix.
    return ax.dsl.mul(x, y, output_dtype=ax.fp32)


def snake(x, alpha, inverse):
    # [rows,C] * [C] FP32. sin^2 has period pi. Reduce into [-pi/2,pi/2]
    # with a split pi to retain precision near a zero. Coefficients are structural.
    angle = mul(x, alpha)
    # floor: [rows,C] FP32 -> [rows,C] FP32.
    turns = ax.dsl.floor(add(mul(angle, scalar(0.3183098861837907)), scalar(0.5)))
    y = add(add(angle, mul(turns, scalar(-3.1415927410125732))), mul(turns, scalar(8.742278e-8)))
    z = mul(y, y)
    # Odd Taylor polynomial through degree 15. Truncation < 7e-12 on this interval.
    p = scalar(-1./1307674368000.)
    for c in (1./6227020800.,-1./39916800.,1./362880.,-1./5040.,1./120.,-1./6.,1.):
        p = add(scalar(c), mul(z, p))
    s = mul(y, p)
    return add(x, mul(mul(s, s), inverse))


def project(x, weight, tag):
    rows, k = x.shape
    n = weight.shape[0]
    # cast: [M,K] FP32 -> BF16. Subtract the expanded high part before rounding the low part.
    hi = ax.dsl.cast(x,dtype=ax.bf16)
    # cast: [M,K] BF16 -> FP32, sub: two [M,K] FP32 -> FP32.
    err = ax.dsl.sub(x,ax.dsl.cast(hi,dtype=ax.fp32),output_dtype=ax.fp32)
    # cast: [M,K] FP32 -> BF16.
    lo = ax.dsl.cast(err,dtype=ax.bf16)
    both = ax.dsl.concat(hi,lo,dim=0)
    # [2M,K] BF16 @ [N,K]^T BF16 -> [2M,N] FP32. Tiling bounds live weight buffers.
    y = linear(both,weight,None,tag,output_dtype=ax.fp32,oc_tile_size=min(128,n),
               ic_tile_size=min(k,512) if k>1536 else None, m_tile_size=min(256,2*rows))
    return add(y[:rows, :],y[rows:, :])


def dense(x, w, out):
    count = ax.num_programs(0)
    assert count in (1,4)
    core = ax.program_id(0)
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1]==k and out.shape==(m,n)
    if m<=256:
        assert n%count==0
        width = n//count
        cols = slice(core*width,(core+1)*width)
        y = project(ax.dsl.load(x),w[cols,:],'wave_dense')
        ax.dsl.store(x=y,r=out[:,cols])
    else:
        assert m%count==0
        height = m//count
        span = slice(core*height,(core+1)*height)
        y = project(ax.dsl.load(x[span,:]),w,'wave_dense')
        ax.dsl.store(x=y,r=out[span,:])
    return out


def residual(x, idx, alpha, inverse, w1, b1, alpha2, inverse2, w2, b2, out):
    count = ax.num_programs(0)
    assert count in (1,4)
    core = ax.program_id(0)
    m, c = out.shape
    b = m//count
    assert m%count==0 and x.shape==(m+54,c) and idx.shape==(7*b,)
    assert w1.shape==(c,7*c) and w2.shape==(c,c)
    start=core*b
    # 54 prior raw rows cover all supported dilations. Halo rows are read-only.
    source=ax.dsl.load(x[start:start+b+54,:])
    activated=snake(source,ax.dsl.load(alpha),ax.dsl.load(inverse))
    # [B+54,C] FP32 indexed by [7B] INT32 -> [7B,C] FP32 in oldest-to-newest order.
    patch=ax.dsl.index_select(activated,ax.dsl.load(idx),dim=0).reshape(b,7*c)
    first=add(project(patch,w1,'wave_conv7'),ax.dsl.load(b1))
    second=snake(first,ax.dsl.load(alpha2),ax.dsl.load(inverse2))
    delta=add(project(second,w2,'wave_conv1'),ax.dsl.load(b2))
    value=add(source[54:,:],delta)
    ax.dsl.store(x=value,r=out[start:start+b,:])
    return out
