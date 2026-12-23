"""The Qwen3-Omni vision encoder (27 layers of 1152, 16 heads of 72) in ONE four-core kernel:
patch embedding, every layer, the main merger, and the three deepstack mergers, for N patches.

Each core keeps a whole copy of the hidden state x [N, H] in its own DDR (written only by itself), so no core reads
DDR another core wrote in the same call; cores exchange data only through shared OCM (pub / sub):
  pre    by heads: every core LayerNorm1 of all N rows (cheap), q / k / v of its NH / 4 heads, RoPE -> its own DDR
  attn   by heads: its heads over its own q / k / v (as q35_vit.vit_attn)
  post   by rows, in rounds: round r, core c's tile = its rows c * RC + r * MT ..; every core puts its heads'
         attention rows of the four tiles of the round into shared OCM, each core takes its tile's 16 heads and runs
         o projection + residual + LayerNorm2 + MLP + residual on it; the four new x tiles go through shared OCM into
         every core's copy
  deepstack  after layers 8 / 16 / 24, merge that layer's output by rows into the
             corresponding 2048-wide plane of the 8192-wide output row.
  embed  by rows (rounds as post), merge by rows from the core's own copy.

"""
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils.rope import rope
from vision_gelu import vision_gelu
import q3vl30_vit as V

N, H, NH, HD, F, OUT, CORES = V.N, V.H, V.NH, V.HD, V.F, V.OUT, V.CORES
RC, NHC, MT, QB, BC, CP, MERGE = V.RC, V.NHC, V.MT, V.QB, V.BC, V.CP, V.MERGE
HC = NHC * HD  # a core's attention width
OUT_ALL = OUT * 4  # main + deepstack planes
assert CORES == 4 and N % (CORES * MT) == 0
ROUNDS = RC // MT
LAYERS = None  # Compile all 27 layers.

ORDER = ["px", "pos", "cos", "sin", "kmask", "nblk", "w_patch", "b_patch",
         "ln1_w", "ln1_b", "w_qkv", "b_qkv", "w_o", "b_o", "ln2_w", "ln2_b", "w_up", "b_up", "w_down", "b_down",
         "post_w", "post_b", "w0", "b0", "w2", "b2",
         "ds_post_w", "ds_post_b", "ds_w0", "ds_b0", "ds_w2", "ds_b2",
         "xr", "qo", "ko", "vo", "ao", "out", "xo"]


def at(t, *idx):
    """t[i, j, ..] for integer indices (the DSL takes slices only)"""
    for i in idx:
        t = t[i : i + 1].reshape(*t.shape[1:])
    return t


def shm(shape, dtype, name):
    return ax.dsl.create_tensor(shape, dtype, ax.MemoryType.SHARED_OCM, name=name)


def tile_rows(k, r):
    """core k's tile of round r"""
    return slice(k * RC + r * MT, k * RC + (r + 1) * MT)


def vit_full(px, pos, cos, sin, kmask, nblk, w_patch, b_patch, ln1_w, ln1_b, w_qkv, b_qkv, w_o, b_o, ln2_w, ln2_b,
             w_up, b_up, w_down, b_down, post_w, post_b, w0, b0, w2, b2,
             ds_post_w, ds_post_b, ds_w0, ds_b0, ds_w2, ds_b2,
             xr, qo, ko, vo, ao, out, xo):
    c = ax.program_id(0)
    L = ln1_w.shape[0]
    h0 = c * NHC
    X, Q, K, Vv, A = at(xr, c), at(qo, c), at(ko, c), at(vo, c), at(ao, c)  # this core's own DDR
    scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=HD**-0.5)

    def exchange_x(r, new, tag):
        """this core's new x tile of round r -> every core's copy (through shared OCM)"""
        sx = shm((CORES, MT, H), ax.bf16, f"{tag}_sx")
        ax.dsl.move(x=new, r=at(sx, c))
        axd.pub(sx)
        axd.sub(sx)
        for k in range(CORES):
            ax.dsl.store(at(sx, k), r=X[tile_rows(k, r)])

    def merge_into(xt, rows, ln_w, ln_b, mw0, mb0, mw2, mb2, plane, postshuffle, tag):
        """Merger for one MT-row tile; plane selects the output's 2048-wide slice."""
        G = MERGE * MERGE
        if postshuffle:
            h = V.layernorm(xt.reshape(1, MT // G, G * H), ln_w, ln_b)
        else:
            h = V.layernorm(xt.reshape(1, MT, H), ln_w, ln_b).reshape(1, MT // G, G * H)
        u = ax.dsl.gelu(V.proj(h, mw0, mb0, f"{tag}_m0", output_dtype=ax.fp32), output_dtype=ax.bf16)
        y = V.proj(u, mw2, mb2, f"{tag}_m2", output_dtype=ax.fp32)
        ax.dsl.store(y.reshape(MT // G, OUT), r=out[rows.start // G : rows.stop // G,
                                                       plane * OUT : (plane + 1) * OUT])

    # embed by rows, rounds
    for r in range(ROUNDS):
        rows = tile_rows(c, r)
        e = V.proj(ax.dsl.load(px[rows]).reshape(1, MT, CP), w_patch, b_patch, f"e{r}", output_dtype=ax.fp32)
        e = ax.dsl.add(e, ax.dsl.load(pos[rows]).reshape(1, MT, H), output_dtype=ax.bf16).reshape(MT, H)
        exchange_x(r, e, f"e{r}")

    for l in range(L):
        t = f"l{l}_"
        # pre: all rows, this core's heads
        for i in range(N // MT):
            rows = slice(i * MT, (i + 1) * MT)
            h = V.layernorm(ax.dsl.load(X[rows]).reshape(1, MT, H), at(ln1_w, l), at(ln1_b, l))
            cs, sn = ax.dsl.load(cos[rows]), ax.dsl.load(sin[rows])

            def part(p, nm):  # q / k / v of this core's heads: rows p * H + h0 * HD .. of w_qkv
                a, b = p * H + h0 * HD, p * H + (h0 + NHC) * HD
                return V.proj(h, at(w_qkv, l)[a:b], at(b_qkv, l)[a:b], f"{t}{nm}{i}")
            qh = rope(part(0, "q").reshape(MT, NHC, HD), cs, sn)
            kh = rope(part(1, "k").reshape(MT, NHC, HD), cs, sn)
            ax.dsl.store(ax.dsl.mul(qh, scale, output_dtype=ax.bf16), r=Q[rows].reshape(MT, NHC, HD))
            ax.dsl.store(kh, r=K[rows].reshape(MT, NHC, HD))
            ax.dsl.store(part(2, "v").reshape(MT, HC), r=Vv[rows])
        # attention: this core's heads over its own q / k / v
        attn_heads(Q, K, Vv, nblk, kmask, A, t)
        # post: rounds of four row tiles, one per core
        for r in range(ROUNDS):
            sa = shm((CORES, CORES, MT, HC), ax.bf16, f"{t}r{r}_sa")  # [owner k][source core][rows][its heads]
            for k in range(CORES):
                ax.dsl.move(x=ax.dsl.load(A[tile_rows(k, r)]), r=at(sa, k, c))
            axd.pub(sa)
            axd.sub(sa)
            att = ax.dsl.create_tensor((MT, H), ax.bf16, name=f"{t}r{r}_att")
            for s in range(CORES):
                ax.dsl.move(x=at(sa, c, s), r=att[:, s * HC : (s + 1) * HC])
            rows = tile_rows(c, r)
            xt = ax.dsl.load(X[rows]).reshape(1, MT, H)
            a = V.proj(att.reshape(1, MT, H), at(w_o, l), at(b_o, l), f"{t}o{r}", output_dtype=ax.fp32)
            x1 = ax.dsl.add(xt, a, output_dtype=ax.bf16)
            u = vision_gelu(V.proj(V.layernorm(x1, at(ln2_w, l), at(ln2_b, l)), at(w_up, l), at(b_up, l), f"{t}up{r}", output_dtype=ax.fp32), f"{t}gelu{r}")
            d = V.proj(u, at(w_down, l), at(b_down, l), f"{t}dn{r}", output_dtype=ax.fp32)
            exchange_x(r, ax.dsl.add(x1, d, output_dtype=ax.bf16).reshape(MT, H), f"{t}r{r}")

        if l in (8, 16, 24):
            j = (8, 16, 24).index(l)
            for r in range(ROUNDS):
                rows = tile_rows(c, r)
                merge_into(ax.dsl.load(X[rows]), rows, at(ds_post_w, j), at(ds_post_b, j),
                           at(ds_w0, j), at(ds_b0, j), at(ds_w2, j), at(ds_b2, j),
                           j + 1, True, f"ds{j}r{r}")

    # the final hidden state (own rows) and the merge + projector
    G = MERGE * MERGE  # noqa: F841 - Preserve the validated DSL function body.
    for r in range(ROUNDS):
        rows = tile_rows(c, r)
        xt = ax.dsl.load(X[rows])
        ax.dsl.store(xt, r=xo[rows])
        merge_into(xt, rows, post_w, post_b, w0, b0, w2, b2, 0, False, f"main{r}")
    return out, xo


def attn_heads(qs, kc, vc, nblk, kmask, out, tag):
    """q35_vit.vit_attn on this core's own [N, NHC * HD] q / k / v (heads 0 .. NHC - 1 of its slice)"""
    import ml_dtypes
    kv_block_shape = ax.dsl.from_numpy(np.array([BC], dtype=np.uint32))
    mask_block_shape = ax.dsl.from_numpy(np.array([1], dtype=np.uint32))
    block_stride = ax.dsl.from_numpy(np.array([BC], dtype=np.int32))
    minus_1 = ax.dsl.from_numpy(np.full(shape=(1,), dtype=ml_dtypes.bfloat16, fill_value=-1))
    range_step = ax.dsl.from_numpy(np.array([1], dtype=np.int32), prefix=f"{tag}range_step")
    range_start = ax.dsl.from_numpy(np.array([0], dtype=np.int32), prefix=f"{tag}range_start")
    range_stop = ax.dsl.load(nblk)
    zero_col = ax.dsl.zeros(shape=(QB, 1), dtype=ax.bf16)

    def body(index, kc, vc, kmask, block_stride, kv_block_shape, mask_block_shape, zero_col, minus_1, *heads):
        t0 = ax.dsl.cast(ax.dsl.mul(index, block_stride), dtype=ax.uint32)
        kb = ax.dsl.dynamic_ld(kc, t0, kv_block_shape, dim=(0,), output_shape=(BC, HC))
        vb = ax.dsl.dynamic_ld(vc, t0, kv_block_shape, dim=(0,), output_shape=(BC, HC))
        mq = ax.dsl.dynamic_ld(kmask, ax.dsl.cast(index, dtype=ax.uint32), mask_block_shape, dim=(0,),
                               output_shape=(1, QB, BC)).reshape(QB, BC)
        for j in range(NHC):
            qh, mi, li, oi = heads[4 * j : 4 * j + 4]
            kj, vj = kb[:, j * HD : (j + 1) * HD], vb[:, j * HD : (j + 1) * HD]
            m_s = ax.dsl.create_tensor(shape=(QB, 1 + BC + 1), dtype=ax.bf16)
            ax.dsl.move(r=m_s[:, :1], x=mi)
            ax.dsl.move(r=m_s[:, -1:], x=zero_col)
            sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.bf16)
            ax.dsl.add(sj, mq, output_dtype=ax.bf16, r=m_s[:, 1 : 1 + BC])
            m_next = ax.dsl.max(m_s[:, : 1 + BC], dim=-1, keepdim=True)
            m_s = ax.dsl.sub(m_s, m_next, r=m_s)
            pj = ax.dsl.exp(m_s[:, 1 : 1 + BC])
            p32 = ax.dsl.exp(m_s[:, 1 : 1 + BC], output_dtype=ax.fp32)
            lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
            ratio = ax.dsl.exp(m_s[:, :1], output_dtype=ax.fp32).reshape(QB)
            ratio_li = ax.dsl.mul(li, ratio, output_dtype=ax.fp32)
            ax.dsl.add(ratio_li, lij, r=li, output_dtype=ax.fp32)
            oij = pj @ vj
            ratio_oi = ax.dsl.mul(ratio.reshape(QB, 1), oi, output_dtype=ax.fp32)
            ax.dsl.add(ratio_oi, oij, r=oi, output_dtype=ax.bf16)
            ax.dsl.mul(m_s[:, -1:], minus_1, r=mi)
        return (kc, vc, kmask, block_stride, kv_block_shape, mask_block_shape, zero_col, minus_1, *heads)

    for b in range(N // QB):
        rows = slice(b * QB, (b + 1) * QB)
        qa = ax.dsl.load(qs[rows]).reshape(QB, NHC, HD)
        heads = []
        for j in range(NHC):
            qh = ax.dsl.create_tensor((QB, HD), ax.bf16, name=f"{tag}q{b}_{j}")
            ax.dsl.move(x=qa[:, j : j + 1, :].reshape(QB, HD), r=qh)
            heads += [qh, ax.dsl.full(shape=(QB, 1), dtype=ax.bf16, fill_value=-3e38),
                      ax.dsl.zeros(shape=(QB,), dtype=ax.fp32), ax.dsl.zeros(shape=(QB, HD), dtype=ax.bf16)]
        index = ax.dsl.create_tensor((1,), ax.int32, name=f"{tag}index{b}")
        ax.dsl.move(x=range_start, r=index)
        res = ax.dsl.range(index, range_start, range_stop, range_step, body, kc, vc, kmask, block_stride,
                           kv_block_shape, mask_block_shape, zero_col, minus_1, *heads)
        heads = res[8:]
        o = ax.dsl.create_tensor((QB, HC), ax.bf16, name=f"{tag}o{b}")
        for j in range(NHC):
            _, _, li, oi = heads[4 * j : 4 * j + 4]
            ax.dsl.div(oi, li.reshape(QB, 1), r=o[:, j * HD : (j + 1) * HD])
        ax.dsl.store(o, r=out[rows])
