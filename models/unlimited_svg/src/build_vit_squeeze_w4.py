"""Wave 4 Surgical Polish — Combining Proven Wave 1-3 Hardware Winners:
  1. sam_win_v4b: hg={6,4,3} + bf16 fused bias scores + oc_tile=384 + fc_tile=768 (target < 4.0 ms/call!)
  2. clip_layer_v5: qb=384 + per-core 4-head K/V slice (4x less K/V DDR!) + oc_tile=512 + fc_tile=1024
                    + BC=256+128 (5 power-of-2 blocks vs 9!) vs BC=128!
"""
from __future__ import annotations
import shutil, time
from pathlib import Path
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from build_vit_squeeze_w3 import (
    CORES, SAM_H, SAM_NH, SAM_HD, SAM_F, SAM_EPS, SAM_WP, SAM_WTOK, SAM_WIN_N,
    CLIP_H, CLIP_NH, CLIP_NHC, CLIP_HD, CLIP_F, CLIP_EPS, CLIP_N,
    _layernorm_2d, _linear_bf16, make_sam_win_v4,
)


def make_clip_v5(qb: int = 384, bc256: bool = True, oc_tile: int = 512, fc_tile: int = 1024, sc_bf16: bool = False):
    sc_dt = ax.bf16 if sc_bf16 else ax.fp32

    def impl(x, ln1_w, ln1_b, w_qkv, b_qkv, nblk, kmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, q_buf, k_buf, v_buf, attn_buf, out):
        core = ax.program_id(0)
        rc = CLIP_N // CORES  # 288
        rows = slice(core * rc, (core + 1) * rc)
        scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=CLIP_HD ** -0.5)
        _ = ax.dsl.load(nblk)

        # Stage 1: LN1 + QKV (oc_tile=512 -> proven fastest double-buffering!)
        ln1_w_l = ax.dsl.load(ln1_w).reshape(1, CLIP_H)
        ln1_b_l = ax.dsl.load(ln1_b).reshape(1, CLIP_H)
        h = _layernorm_2d(ax.dsl.load(x[rows]), ln1_w_l, ln1_b_l, CLIP_EPS)
        q = ax.dsl.mul(_linear_bf16(h, w_qkv[0:CLIP_H], b_qkv[0:CLIP_H], oc_tile=oc_tile, out_dtype=ax.fp32), scale, output_dtype=ax.bf16).reshape(rc, CLIP_NH, CLIP_HD)
        k = _linear_bf16(h, w_qkv[CLIP_H : 2 * CLIP_H], b_qkv[CLIP_H : 2 * CLIP_H], oc_tile=oc_tile, out_dtype=ax.bf16)
        v = _linear_bf16(h, w_qkv[2 * CLIP_H : 3 * CLIP_H], b_qkv[2 * CLIP_H : 3 * CLIP_H], oc_tile=oc_tile, out_dtype=ax.bf16)
        ax.dsl.store(q, r=q_buf[rows])
        ax.dsl.store(k, r=k_buf[rows])
        ax.dsl.store(v, r=v_buf[rows])
        axd.pub(q_buf)
        axd.pub(k_buf)
        axd.pub(v_buf)
        axd.sub(q_buf)
        axd.sub(k_buf)
        axd.sub(v_buf)

        # Stage 2: Per-core 4-head K/V loaded ONCE in OCM (only 589 KB each!) + power-of-2 online softmax!
        h0 = core * CLIP_NHC
        c0 = h0 * CLIP_HD
        c1 = (h0 + CLIP_NHC) * CLIP_HD
        k_core = ax.dsl.transpose(ax.dsl.load(k_buf[:, c0:c1]).reshape(CLIP_N, CLIP_NHC, CLIP_HD), perm=(1, 0, 2))  # [4, 1152, 64]
        v_core = ax.dsl.transpose(ax.dsl.load(v_buf[:, c0:c1]).reshape(CLIP_N, CLIP_NHC, CLIP_HD), perm=(1, 0, 2))  # [4, 1152, 64]
        # Gather 1D key mask [1, 1152] (2.3 KB!)
        km_all = ax.dsl.create_tensor((9, 128), ax.bf16)
        for kb_i in range(9):
            ax.dsl.move(ax.dsl.load(kmask[kb_i : kb_i + 1, 0:1, :]).reshape(1, 128), r=km_all[kb_i : kb_i + 1, :])
        km_1d = km_all.reshape(1, CLIP_N)

        # Power-of-2 K-blocks: either 4x256 + 1x128 (5 blocks!) or 9x128 (9 blocks)
        k_slices = [(0, 256), (256, 512), (512, 768), (768, 1024), (1024, 1152)] if bc256 else [(i * 128, (i + 1) * 128) for i in range(9)]

        for b in range(CLIP_N // qb):
            brows = slice(b * qb, (b + 1) * qb)
            q_bh = ax.dsl.transpose(ax.dsl.load(q_buf[brows, h0 : h0 + CLIP_NHC, :]), perm=(1, 0, 2))  # [4, qb, 64]
            oa = ax.dsl.create_tensor((CLIP_NHC, qb, CLIP_HD), ax.bf16)
            for j in range(CLIP_NHC):
                qj = q_bh[j : j + 1].reshape(qb, CLIP_HD)
                kj_all = k_core[j : j + 1].reshape(CLIP_N, CLIP_HD)
                vj_all = v_core[j : j + 1].reshape(CLIP_N, CLIP_HD)
                mi = ax.dsl.full((qb, 1), sc_dt, fill_value=-1e30)
                li = ax.dsl.zeros((qb,), ax.fp32)
                oi = ax.dsl.zeros((qb, CLIP_HD), ax.fp32)
                for idx_k, (k0, k1) in enumerate(k_slices):
                    kj = kj_all[k0:k1]
                    vj = vj_all[k0:k1]
                    sj = ax.dsl.matmul(qj, kj, transposed=True, output_dtype=sc_dt)
                    # Only the last block (k1 > 1025) has non-zero mask!
                    if k1 > 1025:
                        sj = ax.dsl.add(sj, km_1d[:, k0:k1], r=sj, output_dtype=sc_dt)
                    m_cur = ax.dsl.max(sj, dim=-1, keepdim=True)
                    if idx_k == 0:
                        ax.dsl.move(m_cur, r=mi)
                        sj = ax.dsl.sub(sj, m_cur, r=sj, output_dtype=sc_dt)
                        p = ax.dsl.exp(sj, r=sj, output_dtype=sc_dt)
                        pj = p if sc_bf16 else ax.dsl.cast(p, dtype=ax.bf16)
                        ax.dsl.sum(p, dim=-1, output_dtype=ax.fp32, r=li)
                        ax.dsl.matmul(pj, vj, output_dtype=ax.fp32, r=oi)
                    else:
                        m_next = ax.dsl.maximum(mi, m_cur)
                        sj = ax.dsl.sub(sj, m_next, r=sj, output_dtype=sc_dt)
                        p = ax.dsl.exp(sj, r=sj, output_dtype=sc_dt)
                        pj = p if sc_bf16 else ax.dsl.cast(p, dtype=ax.bf16)
                        lij = ax.dsl.sum(p, dim=-1, output_dtype=ax.fp32)
                        ratio = ax.dsl.exp(ax.dsl.sub(mi, m_next, output_dtype=sc_dt), output_dtype=ax.fp32).reshape(qb)
                        ax.dsl.move(m_next, r=mi)
                        ax.dsl.add(ax.dsl.mul(li, ratio, output_dtype=ax.fp32), lij, r=li, output_dtype=ax.fp32)
                        ax.dsl.mul(oi, ratio.reshape(qb, 1), r=oi, output_dtype=ax.fp32)
                        ax.dsl.matmul(pj, vj, output_dtype=ax.fp32, output_add_assign=True, r=oi)
                ax.dsl.div(oi, li.reshape(qb, 1), output_dtype=ax.bf16, r=oa[j : j + 1].reshape(qb, CLIP_HD))
            ax.dsl.store(ax.dsl.transpose(oa, perm=(1, 0, 2)).reshape(qb, CLIP_NHC * CLIP_HD), r=attn_buf[brows, c0:c1])

        axd.pub(attn_buf)
        axd.sub(attn_buf)

        # Stage 3: OutProj(oc_tile=512) + Res(FP32) + LN2 + Fused FC1(fc_tile=1024)+QuickGELU+FC2
        a_in = ax.dsl.load(attn_buf[rows])
        o_f32 = _linear_bf16(a_in, w_o, b_o, oc_tile=oc_tile, out_dtype=ax.fp32)
        x_in = ax.dsl.load(x[rows])
        x1 = ax.dsl.add(x_in, o_f32, output_dtype=ax.bf16)
        ln2_w_l = ax.dsl.load(ln2_w).reshape(1, CLIP_H)
        ln2_b_l = ax.dsl.load(ln2_b).reshape(1, CLIP_H)
        h2 = _layernorm_2d(x1, ln2_w_l, ln2_b_l, CLIP_EPS)
        acc = ax.dsl.zeros((rc, CLIP_H), ax.fp32)
        for f0 in range(0, CLIP_F, fc_tile):
            f1 = f0 + fc_tile
            w1_t = ax.dsl.load(w_fc1[f0:f1])
            b1_t = ax.dsl.load(b_fc1[f0:f1]).reshape(1, fc_tile)
            m1 = ax.dsl.add(ax.dsl.matmul(h2, w1_t, transposed=True, output_dtype=ax.fp32), b1_t, output_dtype=ax.fp32)
            m1 = ax.dsl.quick_gelu(m1, output_dtype=ax.bf16)
            w2_t = ax.dsl.load(w_fc2[:, f0:f1])
            ax.dsl.matmul(m1, w2_t, transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=acc)
        b2_l = ax.dsl.load(b_fc2).reshape(1, CLIP_H)
        x2 = ax.dsl.add(x1, ax.dsl.add(acc, b2_l, output_dtype=ax.fp32), output_dtype=ax.bf16)
        ax.dsl.store(x2, r=out[rows])
        return out

    impl.__name__ = f"clip_v5_qb{qb}_{'bc256' if bc256 else 'bc128'}_oc{oc_tile}_fc{fc_tile}_{'bf' if sc_bf16 else 'fp'}"
    return impl


def _compile(fn, name: str, out_dir: Path, args: tuple):
    dest = out_dir / f"{name}.axmodel"
    if dest.exists():
        print(f"[{name}] CACHED ({dest.stat().st_size} bytes)", flush=True)
        return
    t0 = time.time()
    cdir = out_dir / f"cache_{name}"
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        b = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=cdir, dump_path=out_dir / f"art_{name}")(fn)
        comp = Path(b[4, 4].compile(*args))
        shutil.copyfile(comp, dest)
        print(f"[{name}] COMPILED ({time.time()-t0:.1f}s) -> {dest.stat().st_size} bytes", flush=True)
    except Exception as e:
        print(f"[{name}] FAILED ({time.time()-t0:.1f}s): {e}", flush=True)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out_vit_squeeze_w4"
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    # 1. sam_win_v4b
    x = torch.zeros(SAM_WIN_N, SAM_WTOK, SAM_H, dtype=torch.bfloat16)
    ln1_w = torch.ones(SAM_H, dtype=torch.bfloat16)
    ln1_b = torch.zeros(SAM_H, dtype=torch.bfloat16)
    pad_zero = torch.ones(SAM_WIN_N, SAM_WTOK, 1, dtype=torch.bfloat16)
    w_qkv = torch.zeros(3 * SAM_H, SAM_H, dtype=torch.bfloat16)
    b_qkv = torch.zeros(3 * SAM_H, dtype=torch.bfloat16)
    rh = torch.zeros(SAM_WP, SAM_WP, SAM_HD, dtype=torch.bfloat16)
    rw = torch.zeros(SAM_WP, SAM_WP, SAM_HD, dtype=torch.bfloat16)
    wmask = torch.zeros(1, SAM_WTOK, dtype=torch.bfloat16)
    w_o = torch.zeros(SAM_H, SAM_H, dtype=torch.bfloat16)
    b_o = torch.zeros(SAM_H, dtype=torch.bfloat16)
    ln2_w = torch.ones(SAM_H, dtype=torch.bfloat16)
    ln2_b = torch.zeros(SAM_H, dtype=torch.bfloat16)
    w_fc1 = torch.zeros(SAM_F, SAM_H, dtype=torch.bfloat16)
    b_fc1 = torch.zeros(SAM_F, dtype=torch.bfloat16)
    w_fc2 = torch.zeros(SAM_H, SAM_F, dtype=torch.bfloat16)
    b_fc2 = torch.zeros(SAM_H, dtype=torch.bfloat16)
    out_w = torch.zeros_like(x)
    w_args = (x, ln1_w, ln1_b, pad_zero, w_qkv, b_qkv, rh, rw, wmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out_w)
    for tag, hg, sbf, oc, fc in [
        ("hg6_bf_oc384_fc768", 6, True, 384, 768),
        ("hg4_bf_oc384_fc768", 4, True, 384, 768),
        ("hg3_bf_oc384_fc768", 3, True, 384, 768),
    ]:
        _compile(make_sam_win_v4(hg, sbf, oc, fc), f"usvg_sam_win_v4b_{tag}", out_dir, w_args)

    # 2. clip_v5
    xc = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
    c_args = (
        xc, torch.ones(CLIP_H, dtype=torch.bfloat16), torch.zeros(CLIP_H, dtype=torch.bfloat16),
        torch.zeros(3 * CLIP_H, CLIP_H, dtype=torch.bfloat16), torch.zeros(3 * CLIP_H, dtype=torch.bfloat16),
        torch.tensor([9], dtype=torch.int32), torch.zeros(9, 128, 128, dtype=torch.bfloat16),
        torch.zeros(CLIP_H, CLIP_H, dtype=torch.bfloat16), torch.zeros(CLIP_H, dtype=torch.bfloat16),
        torch.ones(CLIP_H, dtype=torch.bfloat16), torch.zeros(CLIP_H, dtype=torch.bfloat16),
        torch.zeros(CLIP_F, CLIP_H, dtype=torch.bfloat16), torch.zeros(CLIP_F, dtype=torch.bfloat16),
        torch.zeros(CLIP_H, CLIP_F, dtype=torch.bfloat16), torch.zeros(CLIP_H, dtype=torch.bfloat16),
        torch.zeros(CLIP_N, CLIP_NH, CLIP_HD, dtype=torch.bfloat16),
        torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16),
        torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16),
        torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16),
        torch.zeros_like(xc),
    )
    for tag, qb, bc256, oc, fc, sbf in [
        ("qb384_bc256_fp", 384, True,  512, 1024, False),
        ("qb384_bc256_bf", 384, True,  512, 1024, True),
        ("qb384_bc128_fp", 384, False, 512, 1024, False),
    ]:
        _compile(make_clip_v5(qb, bc256, oc, fc, sbf), f"usvg_clip_v5_{tag}", out_dir, c_args)


if __name__ == "__main__":
    main()
