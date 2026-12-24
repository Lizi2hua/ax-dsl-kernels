"""Wave 3 DeepEncoder ViT Squeeze — Surgical TENG & OCM-Pipeline Optimization:
  1. sam_win_v4: Zero-spill sam_win_v2 skeleton + zero-transpose 12-head rh/rw + fused BF16 scores (output_add_assign)
                 + hg=6 / hg=12 single-shot attention + FC_TILE=768 in Stage 2!
  2. sam_glb_attn_v5: Sweep the sj <= 1.05 MB OCM-overlap sweet spot discovered by q8k4_fuse_st (74.95 ms!):
                      q4k8_fuse_st, q4k4_fuse_st, q8k2_fuse_st, q4k16_fuse_st, + sum_bf16 & hoist_rw variants!
"""
from __future__ import annotations
import argparse, shutil, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import axnn.dsl as ax

from axnn.dsl import parallel as axd

CORES = 4
SAM_H, SAM_NH, SAM_NHC, SAM_HD, SAM_F, SAM_EPS = 768, 12, 3, 64, 3072, 1e-6
SAM_GH, SAM_GW = 128, 128
SAM_WP, SAM_WTOK, SAM_WIN_N, SAM_WIN_PER_CORE = 16, 256, 20, 5
CLIP_H, CLIP_NH, CLIP_NHC, CLIP_HD, CLIP_F, CLIP_EPS, CLIP_N = 1024, 16, 4, 64, 4096, 1e-5, 1152


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _layernorm_2d(x, w_l, b_l, eps: float):
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), w_l, output_dtype=ax.fp32)
    return ax.dsl.add(y, b_l, output_dtype=ax.bf16)


def _linear_bf16(x, w, b, oc_tile=768, out_dtype=ax.bf16):
    M, K = x.shape
    N = w.shape[0]
    if oc_tile >= N:
        wt = ax.dsl.load(w)
        bt = ax.dsl.load(b).reshape(1, N)
        return ax.dsl.add(ax.dsl.matmul(x, wt, transposed=True, output_dtype=ax.fp32), bt, output_dtype=out_dtype)
    y = ax.dsl.create_tensor((M, N), out_dtype)
    for n0 in range(0, N, oc_tile):
        n1 = min(N, n0 + oc_tile)
        wt = ax.dsl.load(w[n0:n1])
        bt = ax.dsl.load(b[n0:n1]).reshape(1, n1 - n0)
        acc = ax.dsl.matmul(x, wt, transposed=True, output_dtype=ax.fp32)
        ax.dsl.add(acc, bt, output_dtype=out_dtype, r=y[:, n0:n1])
    return y


# =====================================================================
# 1. SAM Window Block v4 (Zero-spill v2 skeleton + TENG transpose/bias/hg/fc768 squeeze!)
# =====================================================================
def make_sam_win_v4(hg: int = 12, score_bf16: bool = True, oc_tile: int = 768, fc_tile: int = 768):
    def impl(x, ln1_w, ln1_b, pad_zero, w_qkv, b_qkv, rh, rw, wmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out):
        core = ax.program_id(0)
        scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=SAM_HD ** -0.5)
        ln1_w_l = ax.dsl.load(ln1_w).reshape(1, SAM_H)
        ln1_b_l = ax.dsl.load(ln1_b).reshape(1, SAM_H)
        rh_l = ax.dsl.load(rh)  # [16, 16, 64]
        rw_l = ax.dsl.load(rw)  # [16, 16, 64]
        wm_l = ax.dsl.load(wmask).reshape(1, 1, SAM_WTOK)
        sc_dt = ax.bf16 if score_bf16 else ax.fp32
        w_base = core * SAM_WIN_PER_CORE

        # Stage 1: Keep OutProj here so x1 is stored ONCE & Stage 2 has zero w_o/x pressure!
        for wi_local in range(SAM_WIN_PER_CORE):
            wi = w_base + wi_local
            x_in = ax.dsl.load(x[wi : wi + 1]).reshape(SAM_WTOK, SAM_H)
            pz = ax.dsl.load(pad_zero[wi : wi + 1]).reshape(SAM_WTOK, 1)
            h = ax.dsl.mul(_layernorm_2d(x_in, ln1_w_l, ln1_b_l, SAM_EPS), pz, output_dtype=ax.bf16)

            q_all = _linear_bf16(h, w_qkv[0:SAM_H], b_qkv[0:SAM_H], oc_tile=oc_tile)
            k_all = _linear_bf16(h, w_qkv[SAM_H : 2 * SAM_H], b_qkv[SAM_H : 2 * SAM_H], oc_tile=oc_tile)
            v_all = _linear_bf16(h, w_qkv[2 * SAM_H : 3 * SAM_H], b_qkv[2 * SAM_H : 3 * SAM_H], oc_tile=oc_tile)

            # ZERO-TRANSPOSE 12-head rel_pos_h directly on q_all [16(qh), 16(qw)*12(nh), 64]!
            q_hw_nh = q_all.reshape(SAM_WP, SAM_WP, SAM_NH, SAM_HD)
            # rh: [16(qh), 192(qw*nh), 64] @ [16(qh), 16(kh), 64]^T -> [16(qh), 16(qw), 12(nh), 16(kh)]
            rh_all = ax.dsl.transpose(
                ax.dsl.matmul(q_hw_nh.reshape(SAM_WP, SAM_WP * SAM_NH, SAM_HD), rh_l, transposed=True, output_dtype=ax.bf16).reshape(SAM_WP, SAM_WP, SAM_NH, SAM_WP),
                perm=(2, 0, 1, 3),
            ).reshape(SAM_NH, SAM_WTOK, SAM_WP, 1)
            # rw: transpose (1,0,2,3) once -> [16(qw), 192(qh*nh), 64] @ [16(qw), 16(kw), 64]^T -> [16(qw), 16(qh), 12(nh), 16(kw)]
            q_wh_nh = ax.dsl.transpose(q_hw_nh, perm=(1, 0, 2, 3)).reshape(SAM_WP, SAM_WP * SAM_NH, SAM_HD)
            rw_all = ax.dsl.transpose(
                ax.dsl.matmul(q_wh_nh, rw_l, transposed=True, output_dtype=ax.bf16).reshape(SAM_WP, SAM_WP, SAM_NH, SAM_WP),
                perm=(2, 1, 0, 3),
            ).reshape(SAM_NH, SAM_WTOK, 1, SAM_WP)

            # Scale Q once, then transpose Q/K/V -> [12, 256, 64]
            q_sc_h = ax.dsl.transpose(ax.dsl.mul(q_all, scale, output_dtype=ax.bf16).reshape(SAM_WTOK, SAM_NH, SAM_HD), perm=(1, 0, 2))
            k_h = ax.dsl.transpose(k_all.reshape(SAM_WTOK, SAM_NH, SAM_HD), perm=(1, 0, 2))
            v_h = ax.dsl.transpose(v_all.reshape(SAM_WTOK, SAM_NH, SAM_HD), perm=(1, 0, 2))

            if hg == SAM_NH:
                # ALL 12 heads in 1 single batched matmul + softmax! Zero head loop!
                bias = ax.dsl.add(rh_all, rw_all, output_dtype=ax.bf16).reshape(SAM_NH, SAM_WTOK, SAM_WTOK)
                scores = ax.dsl.add(bias, wm_l, output_dtype=sc_dt)
                ax.dsl.matmul(q_sc_h, k_h, transposed=True, output_dtype=sc_dt, output_add_assign=True, r=scores)
                probs = ax.dsl.softmax(scores, dim=-1, output_dtype=ax.bf16)
                attn_h = ax.dsl.matmul(probs, v_h, output_dtype=ax.bf16)
            else:
                attn_h = ax.dsl.create_tensor((SAM_NH, SAM_WTOK, SAM_HD), ax.bf16)
                for h0 in range(0, SAM_NH, hg):
                    bias = ax.dsl.add(rh_all[h0 : h0 + hg], rw_all[h0 : h0 + hg], output_dtype=ax.bf16).reshape(hg, SAM_WTOK, SAM_WTOK)
                    scores = ax.dsl.add(bias, wm_l, output_dtype=sc_dt)
                    ax.dsl.matmul(q_sc_h[h0 : h0 + hg], k_h[h0 : h0 + hg], transposed=True, output_dtype=sc_dt, output_add_assign=True, r=scores)
                    probs = ax.dsl.softmax(scores, dim=-1, output_dtype=ax.bf16)
                    ax.dsl.matmul(probs, v_h[h0 : h0 + hg], output_dtype=ax.bf16, r=attn_h[h0 : h0 + hg])

            attn_cat = ax.dsl.transpose(attn_h, perm=(1, 0, 2)).reshape(SAM_WTOK, SAM_H)
            x1 = ax.dsl.add(x_in, _linear_bf16(attn_cat, w_o, b_o, oc_tile=oc_tile), output_dtype=ax.bf16)
            ax.dsl.store(x1.reshape(1, SAM_WTOK, SAM_H), r=out[wi : wi + 1])

        # Stage 2: Fused LN2 + FC1(fc_tile) + GELU + FC2(output_add_assign) + res on M=640 x 2 chunks!
        out_flat = out.reshape(SAM_WIN_N * SAM_WTOK, SAM_H)
        base_row = w_base * SAM_WTOK
        M_CHUNK = 640
        ln2_w_l = ax.dsl.load(ln2_w).reshape(1, SAM_H)
        ln2_b_l = ax.dsl.load(ln2_b).reshape(1, SAM_H)
        b2_l = ax.dsl.load(b_fc2).reshape(1, SAM_H)
        for c in range(2):
            r0 = base_row + c * M_CHUNK
            r1 = r0 + M_CHUNK
            x1 = ax.dsl.load(out_flat[r0:r1])
            h2 = _layernorm_2d(x1, ln2_w_l, ln2_b_l, SAM_EPS)
            acc = ax.dsl.zeros((M_CHUNK, SAM_H), ax.fp32)
            for f0 in range(0, SAM_F, fc_tile):
                f1 = f0 + fc_tile
                w1_t = ax.dsl.load(w_fc1[f0:f1])
                b1_t = ax.dsl.load(b_fc1[f0:f1]).reshape(1, fc_tile)
                m1 = ax.dsl.add(ax.dsl.matmul(h2, w1_t, transposed=True, output_dtype=ax.fp32), b1_t, output_dtype=ax.bf16)
                m1 = ax.dsl.gelu(m1, r=m1, output_dtype=ax.bf16)
                w2_t = ax.dsl.load(w_fc2[:, f0:f1])
                ax.dsl.matmul(m1, w2_t, transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=acc)
            mlp_out = ax.dsl.add(acc, b2_l, output_dtype=ax.bf16)
            x2 = ax.dsl.add(x1, mlp_out, output_dtype=ax.bf16)
            ax.dsl.store(x2, r=out_flat[r0:r1])
        return out

    impl.__name__ = f"sam_win_v4_hg{hg}_{'bf' if score_bf16 else 'fp'}_oc{oc_tile}_fc{fc_tile}"
    return impl


# =====================================================================
# 2. SAM Global Attention v5 (sj <= 1.05 MB OCM-overlap sweet spot sweep!)
# =====================================================================
def make_glb_attn_v5(BQ: int, BK: int, sum_bf16: bool = False, hoist_rw: bool = False):
    def impl(q_in, k_in, v_in, rh_tbl, rw_tbl, out):
        core = ax.program_id(0)
        h0 = core * SAM_NHC
        Q_TOK = BQ * SAM_GW
        K_TOK = BK * SAM_GW
        N_KB = SAM_GH // BK
        sum_dt = ax.bf16 if sum_bf16 else ax.fp32

        scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=SAM_HD ** -0.5)
        zero_i32 = ax.dsl.from_numpy(np.array([0], dtype=np.int32))
        one_i32 = ax.dsl.from_numpy(np.array([1], dtype=np.int32))
        bq_i32 = ax.dsl.from_numpy(np.array([BQ], dtype=np.int32))
        qb_stop = ax.dsl.from_numpy(np.array([SAM_GH // BQ], dtype=np.int32))
        bq_u32 = ax.dsl.from_numpy(np.array([BQ], dtype=np.uint32))
        zero_u32 = ax.dsl.from_numpy(np.array([0], dtype=np.uint32))
        rw_hoisted = ax.dsl.load(rw_tbl) if hoist_rw else None

        for j in range(SAM_NHC):
            hh = h0 + j
            h_base = hh * SAM_GH
            h_off_i32 = ax.dsl.from_numpy(np.array([h_base], dtype=np.int32))

            def qb_body(qb_idx, q_in, k_in, v_in, rh_tbl, rw_arg, out, h_off_i32, scale, bq_i32, bq_u32, zero_u32):
                qh0_i32 = ax.dsl.mul(qb_idx, bq_i32)
                qh0_u32 = ax.dsl.cast(qh0_i32, dtype=ax.uint32)
                q_off_u32 = ax.dsl.cast(ax.dsl.add(h_off_i32, qh0_i32, output_dtype=ax.int32), dtype=ax.uint32)
                q_raw = ax.dsl.dynamic_ld(q_in, q_off_u32, bq_u32, dim=(0,), output_shape=(BQ, SAM_GW, SAM_HD))
                q_sc = ax.dsl.mul(q_raw.reshape(Q_TOK, SAM_HD), scale, output_dtype=ax.bf16)
                rh_qb = ax.dsl.dynamic_ld(rh_tbl, qh0_u32, bq_u32, dim=(0,), output_shape=(BQ, SAM_GH, SAM_HD))
                rh_blk = ax.dsl.matmul(q_raw, rh_qb, transposed=True, output_dtype=ax.bf16).reshape(Q_TOK, SAM_GH)
                q_t = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
                rw_l = rw_arg if hoist_rw else ax.dsl.load(rw_arg)
                rw_blk = ax.dsl.transpose(
                    ax.dsl.matmul(q_t, rw_l, transposed=True, output_dtype=ax.bf16),
                    perm=(1, 0, 2),
                ).reshape(Q_TOK, 1, SAM_GW)

                mi = ax.dsl.full((Q_TOK, 1), ax.bf16, fill_value=-3e38)
                li = ax.dsl.zeros((Q_TOK,), ax.fp32)
                oi = ax.dsl.zeros((Q_TOK, SAM_HD), ax.fp32)
                for kb in range(N_KB):
                    kh0 = kb * BK
                    kh1 = kh0 + BK
                    kj = ax.dsl.load(k_in[h_base + kh0 : h_base + kh1]).reshape(K_TOK, SAM_HD)
                    vj = ax.dsl.load(v_in[h_base + kh0 : h_base + kh1]).reshape(K_TOK, SAM_HD)
                    rh_k = rh_blk[:, kh0:kh1].reshape(Q_TOK, BK, 1)
                    sj = ax.dsl.add(rh_k, rw_blk, output_dtype=ax.bf16).reshape(Q_TOK, K_TOK)
                    ax.dsl.matmul(q_sc, kj, transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=sj)

                    m_cur = ax.dsl.max(sj, dim=-1, keepdim=True)
                    if kb == 0:
                        ax.dsl.move(m_cur, r=mi)
                        sj = ax.dsl.sub(sj, m_cur, r=sj, output_dtype=ax.bf16)
                        sj = ax.dsl.exp(sj, r=sj, output_dtype=ax.bf16)
                        if sum_bf16:
                            lij = ax.dsl.sum(sj, dim=-1, output_dtype=ax.bf16)
                            ax.dsl.cast(lij, dtype=ax.fp32, r=li)
                        else:
                            ax.dsl.sum(sj, dim=-1, output_dtype=ax.fp32, r=li)
                        ax.dsl.matmul(sj, vj, output_dtype=ax.fp32, r=oi)
                    else:
                        m_next = ax.dsl.maximum(mi, m_cur)
                        sj = ax.dsl.sub(sj, m_next, r=sj, output_dtype=ax.bf16)
                        sj = ax.dsl.exp(sj, r=sj, output_dtype=ax.bf16)
                        lij = ax.dsl.sum(sj, dim=-1, output_dtype=sum_dt)
                        ratio = ax.dsl.exp(ax.dsl.sub(mi, m_next, output_dtype=ax.bf16), output_dtype=ax.fp32).reshape(Q_TOK)
                        ax.dsl.move(m_next, r=mi)
                        ax.dsl.add(ax.dsl.mul(li, ratio, output_dtype=ax.fp32), lij, r=li, output_dtype=ax.fp32)
                        ax.dsl.mul(oi, ratio.reshape(Q_TOK, 1), r=oi, output_dtype=ax.fp32)
                        ax.dsl.matmul(sj, vj, output_dtype=ax.fp32, output_add_assign=True, r=oi)

                norm_o = ax.dsl.div(oi, li.reshape(Q_TOK, 1), output_dtype=ax.bf16).reshape(BQ, SAM_GW, SAM_HD)
                ax.dsl.dynamic_st(norm_o, zero_u32, q_off_u32, bq_u32, dim=(0,), r=out)
                return (q_in, k_in, v_in, rh_tbl, rw_arg, out, h_off_i32, scale, bq_i32, bq_u32, zero_u32)

            qb_i = ax.dsl.zeros((1,), ax.int32)
            rw_in = rw_hoisted if hoist_rw else rw_tbl
            ax.dsl.range(qb_i, zero_i32, qb_stop, one_i32, qb_body,
                         q_in, k_in, v_in, rh_tbl, rw_in, out, h_off_i32, scale, bq_i32, bq_u32, zero_u32,
                         unroll_factor=1)
        return out

    impl.__name__ = f"sam_glb_attn_v5_q{BQ}k{BK}{'_sbf' if sum_bf16 else ''}{'_hrw' if hoist_rw else ''}"
    return impl


def _build(fn, name: str, out_dir: Path, args: tuple, verify_fn=None):
    dest = out_dir / f"{name}.axmodel"
    if dest.exists() and verify_fn is None:
        print(f"[{name}] CACHED ({dest.stat().st_size} bytes)", flush=True)
        return
    t0 = time.time()
    cdir = out_dir / f"cache_{name}"
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        b = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=cdir, dump_path=out_dir / f"art_{name}")(fn)
        if verify_fn is not None:
            b[4, 4](*args)
            cands = sorted(cdir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
            comp = cands[-1]
            cos = verify_fn()
            print(f"[{name}] cmodel cos={cos:.6f} ({time.time()-t0:.1f}s) -> {comp.stat().st_size} bytes", flush=True)
            assert cos > 0.9999
        else:
            comp = Path(b[4, 4].compile(*args))
            print(f"[{name}] COMPILED ({time.time()-t0:.1f}s) -> {comp.stat().st_size} bytes", flush=True)
        shutil.copyfile(comp, dest)
    except Exception as e:
        print(f"[{name}] FAILED ({time.time()-t0:.1f}s): {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out_vit_squeeze_w3"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ax.init(chip_num=1)

    if a.only in ("all", "sam_win"):
        rng = torch.Generator().manual_seed(303)
        x = (torch.randn(SAM_WIN_N, SAM_WTOK, SAM_H, generator=rng) * 0.2).bfloat16()
        ln1_w = (1.0 + 0.05 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ln1_b = (0.05 * torch.randn(SAM_H, generator=rng)).bfloat16()
        pad_zero = torch.ones(SAM_WIN_N, SAM_WTOK, 1, dtype=torch.bfloat16)
        w_qkv = (torch.randn(3 * SAM_H, SAM_H, generator=rng) * 0.03).bfloat16()
        b_qkv = (0.02 * torch.randn(3 * SAM_H, generator=rng)).bfloat16()
        rh = (torch.randn(SAM_WP, SAM_WP, SAM_HD, generator=rng) * 0.05).bfloat16()
        rw = (torch.randn(SAM_WP, SAM_WP, SAM_HD, generator=rng) * 0.05).bfloat16()
        wmask = torch.full((1, SAM_WTOK), -1e4, dtype=torch.bfloat16)
        for r in range(14):
            for c in range(14):
                wmask[0, r * SAM_WP + c] = 0.0
        w_o = (torch.randn(SAM_H, SAM_H, generator=rng) * 0.03).bfloat16()
        b_o = (0.02 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ln2_w = (1.0 + 0.05 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ln2_b = (0.05 * torch.randn(SAM_H, generator=rng)).bfloat16()
        w_fc1 = (torch.randn(SAM_F, SAM_H, generator=rng) * 0.03).bfloat16()
        b_fc1 = (0.02 * torch.randn(SAM_F, generator=rng)).bfloat16()
        w_fc2 = (torch.randn(SAM_H, SAM_F, generator=rng) * 0.03).bfloat16()
        b_fc2 = (0.02 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ref_win = None
        if a.verify:
            xf = x.float()
            h = F.layer_norm(xf, (SAM_H,), ln1_w.float(), ln1_b.float(), SAM_EPS) * pad_zero.float()
            qkv = F.linear(h, w_qkv.float(), b_qkv.float()).view(SAM_WIN_N, SAM_WTOK, 3, SAM_NH, SAM_HD)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            q2d = q.view(SAM_WIN_N, SAM_NH, SAM_WP, SAM_WP, SAM_HD)
            bias = (torch.einsum("bnhwc,hkc->bnhwk", q2d, rh.float()).view(SAM_WIN_N, SAM_NH, SAM_WTOK, SAM_WP, 1) +
                    torch.einsum("bnhwc,wkc->bnhwk", q2d, rw.float()).view(SAM_WIN_N, SAM_NH, SAM_WTOK, 1, SAM_WP)).view(SAM_WIN_N, SAM_NH, SAM_WTOK, SAM_WTOK)
            probs = F.softmax(torch.matmul(q * (SAM_HD ** -0.5), k.transpose(-2, -1)) + bias + wmask.float().view(1, 1, 1, SAM_WTOK), dim=-1)
            ao = torch.matmul(probs, v).transpose(1, 2).contiguous().view(SAM_WIN_N, SAM_WTOK, SAM_H)
            x1 = xf + F.linear(ao, w_o.float(), b_o.float())
            ref_win = x1 + F.linear(F.gelu(F.linear(F.layer_norm(x1, (SAM_H,), ln2_w.float(), ln2_b.float(), SAM_EPS), w_fc1.float(), b_fc1.float())), w_fc2.float(), b_fc2.float())
        for tag, hg, sbf, oc, fc in [
            ("hg12_bf_oc768_fc768", 12, True,  768, 768),
            ("hg6_bf_oc768_fc768",   6, True,  768, 768),
            ("hg6_fp_oc768_fc768",   6, False, 768, 768),
            ("hg12_bf_oc384_fc768", 12, True,  384, 768),
        ]:
            out_t = torch.zeros_like(x)
            fn = make_sam_win_v4(hg, sbf, oc, fc)
            _build(fn, f"usvg_sam_win_v4_{tag}", out_dir,
                   (x, ln1_w, ln1_b, pad_zero, w_qkv, b_qkv, rh, rw, wmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out_t),
                   (lambda o=out_t: _cos(o, ref_win)) if a.verify else None)

    if a.only in ("all", "glb_attn"):
        q = torch.zeros(SAM_NH * SAM_GH, SAM_GW, SAM_HD, dtype=torch.bfloat16)
        k, v, o = torch.zeros_like(q), torch.zeros_like(q), torch.zeros_like(q)
        rh = torch.zeros(SAM_GH, SAM_GH, SAM_HD, dtype=torch.bfloat16)
        rw = torch.zeros(SAM_GW, SAM_GW, SAM_HD, dtype=torch.bfloat16)
        for tag, bq, bk, sbf, hrw in [
            ("q4k8_st",       4,  8, False, False),
            ("q4k8_st_hrw",   4,  8, False, True),
            ("q4k8_st_sbf",   4,  8, True,  False),
            ("q4k4_st",       4,  4, False, False),
            ("q8k4_st_sbf",   8,  4, True,  False),
            ("q4k16_st",      4, 16, False, False),
        ]:
            fn = make_glb_attn_v5(bq, bk, sbf, hrw)
            _build(fn, f"usvg_sam_glb_attn_v5_{tag}", out_dir, (q, k, v, rh, rw, o), None)

    if a.only in ("all", "clip"):
        def make_clip_v4(qb: int = 384, fc_tile: int = 1024, oc_tile: int = 512, sc_fp32: bool = True):
            sc_dt = ax.fp32 if sc_fp32 else ax.bf16
            def impl(x, ln1_w, ln1_b, w_qkv, b_qkv, nblk, kmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, q_buf, k_buf, v_buf, attn_buf, out):
                core = ax.program_id(0)
                rc = CLIP_N // CORES  # 288
                rows = slice(core * rc, (core + 1) * rc)
                scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=CLIP_HD ** -0.5)
                _ = ax.dsl.load(nblk)

                # Stage 1: LN1 + QKV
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

                # Stage 2: FULL-SEQUENCE ZERO-ONLINE-SOFTMAX ATTENTION!
                # Load ONLY this core's 4 heads of K [1152, 256] (589 KB) & V [1152, 256] (589 KB) ONCE!
                h0 = core * CLIP_NHC
                c0 = h0 * CLIP_HD
                c1 = (h0 + CLIP_NHC) * CLIP_HD
                k_core = ax.dsl.load(k_buf[:, c0:c1]).reshape(CLIP_N, CLIP_NHC, CLIP_HD)
                v_core = ax.dsl.load(v_buf[:, c0:c1]).reshape(CLIP_N, CLIP_NHC, CLIP_HD)
                k_h = ax.dsl.transpose(k_core, perm=(1, 0, 2))  # [4, 1152, 64]
                v_h = ax.dsl.transpose(v_core, perm=(1, 0, 2))  # [4, 1152, 64]
                # Gather 1D key mask [1, 1152] from kmask [9, 128, 128]
                km_all = ax.dsl.create_tensor((9, 128), ax.bf16)
                for kb_i in range(9):
                    ax.dsl.move(ax.dsl.load(kmask[kb_i : kb_i + 1, 0:1, :]).reshape(1, 128), r=km_all[kb_i : kb_i + 1, :])
                km_1d = km_all.reshape(1, CLIP_N)

                for b in range(CLIP_N // qb):
                    brows = slice(b * qb, (b + 1) * qb)
                    q_blk = ax.dsl.load(q_buf[brows, h0 : h0 + CLIP_NHC, :])  # [qb, 4, 64]
                    q_bh = ax.dsl.transpose(q_blk, perm=(1, 0, 2))            # [4, qb, 64]
                    oa = ax.dsl.create_tensor((CLIP_NHC, qb, CLIP_HD), ax.bf16)
                    for j in range(CLIP_NHC):
                        qj = q_bh[j : j + 1].reshape(qb, CLIP_HD)
                        kj = k_h[j : j + 1].reshape(CLIP_N, CLIP_HD)
                        vj = v_h[j : j + 1].reshape(CLIP_N, CLIP_HD)
                        sj = ax.dsl.matmul(qj, kj, transposed=True, output_dtype=sc_dt)
                        sj = ax.dsl.add(sj, km_1d, r=sj, output_dtype=sc_dt)
                        pj = ax.dsl.softmax(sj, dim=-1, output_dtype=ax.bf16)
                        oj = ax.dsl.cast(ax.dsl.matmul(pj, vj, output_dtype=ax.fp32), dtype=ax.bf16)
                        ax.dsl.move(oj.reshape(1, qb, CLIP_HD), r=oa[j : j + 1])
                    oa_t = ax.dsl.transpose(oa, perm=(1, 0, 2)).reshape(qb, CLIP_NHC * CLIP_HD)
                    ax.dsl.store(oa_t, r=attn_buf[brows, c0:c1])

                axd.pub(attn_buf)
                axd.sub(attn_buf)

                # Stage 3: OutProj + Res + LN2 + Fused FC1+QuickGELU+FC2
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
            impl.__name__ = f"clip_v4_qb{qb}_oc{oc_tile}_fc{fc_tile}_{'fp' if sc_fp32 else 'bf'}"
            return impl

        x = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
        ln1_w = torch.ones(CLIP_H, dtype=torch.bfloat16)
        ln1_b = torch.zeros(CLIP_H, dtype=torch.bfloat16)
        w_qkv = torch.zeros(3 * CLIP_H, CLIP_H, dtype=torch.bfloat16)
        b_qkv = torch.zeros(3 * CLIP_H, dtype=torch.bfloat16)
        nblk = torch.tensor([9], dtype=torch.int32)
        kmask = torch.zeros(9, 128, 128, dtype=torch.bfloat16)
        w_o = torch.zeros(CLIP_H, CLIP_H, dtype=torch.bfloat16)
        b_o = torch.zeros(CLIP_H, dtype=torch.bfloat16)
        ln2_w = torch.ones(CLIP_H, dtype=torch.bfloat16)
        ln2_b = torch.zeros(CLIP_H, dtype=torch.bfloat16)
        w_fc1 = torch.zeros(CLIP_F, CLIP_H, dtype=torch.bfloat16)
        b_fc1 = torch.zeros(CLIP_F, dtype=torch.bfloat16)
        w_fc2 = torch.zeros(CLIP_H, CLIP_F, dtype=torch.bfloat16)
        b_fc2 = torch.zeros(CLIP_H, dtype=torch.bfloat16)
        q_buf = torch.zeros(CLIP_N, CLIP_NH, CLIP_HD, dtype=torch.bfloat16)
        k_buf = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
        v_buf = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
        attn_buf = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
        out_t = torch.zeros_like(x)
        args = (x, ln1_w, ln1_b, w_qkv, b_qkv, nblk, kmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, q_buf, k_buf, v_buf, attn_buf, out_t)
        for tag, qb, oc, fc, fp in [
            ("qb384_oc512_fc1024_fp", 384, 512, 1024, True),
            ("qb384_oc512_fc512_fp",  384, 512, 512,  True),
            ("qb576_oc512_fc1024_fp", 576, 512, 1024, True),
            ("qb384_oc512_fc1024_bf", 384, 512, 1024, False),
        ]:
            fn = make_clip_v4(qb, fc, oc, fp)
            _build(fn, f"usvg_clip_layer_v4_{tag}", out_dir, args, None)


if __name__ == "__main__":
    main()
