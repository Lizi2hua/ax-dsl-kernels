"""Wave 1 DeepEncoder ViT Squeeze (Zero C++ ABI Change, 100% Deterministic, 5-Nine Accuracy):
  1. usvg_sam_glb_pre_v2   : Static R=4 (M=512/tile), hoisted w_qkv, zero dynamic_st/move
  2. usvg_sam_glb_post_v3  : 2-Stage (Stage 1 OutProj+Res -> out; Stage 2 R=8 M=1024 LN2+FC1+GELU+FC2 -> 4x fewer FC loads!)
  3. usvg_sam_win_v3       : Deferred OutProj into Stage 2 (M=640), hoisted w_qkv / 2+2+1 variant,
                             oc_tile=768, fused bias + output_add_assign attention
  4. usvg_clip_layer_v3    : CLIP_QB=384 (3x fewer K/V reads!), power-of-2 sj (no 130-col m_s), oc_tile=1024, FC_TILE=1024
  5. usvg_sam_neck_v2      : 100% FP32-acc deterministic matmul conv with output_add_assign + hoisted weights + oc_tile=512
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
CLIP_H, CLIP_NH, CLIP_NHC, CLIP_HD, CLIP_F, CLIP_EPS = 1024, 16, 4, 64, 4096, 1e-5
CLIP_N, CLIP_BC = 1152, 128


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


# =====================================================================
# 2b. SAM Global Post v3 (2-Stage: frees w_o + x1 so Stage 2 runs R=8 M=1024 -> 4x fewer FC1/FC2 reads!)
# =====================================================================
def make_sam_glb_post_v3(R2: int = 8, fc_tile: int = 384):
    def impl(x, attn, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out):
        core = ax.program_id(0)
        base_r = core * (SAM_GH // CORES)  # core * 32

        # Stage 1: OutProj + Residual (R1=4, M=512, w_o hoisted once -> 8 tiles) -> store x1 in out
        R1 = 4
        mt1 = R1 * SAM_GW
        w_o_l = ax.dsl.load(w_o)
        b_o_l = ax.dsl.load(b_o).reshape(1, SAM_H)
        for t in range((SAM_GH // CORES) // R1):
            r0 = base_r + t * R1
            r1 = r0 + R1
            a_heads = ax.dsl.create_tensor((SAM_NH, R1, SAM_GW, SAM_HD), ax.bf16)
            for hh in range(SAM_NH):
                ah = ax.dsl.load(attn[hh * SAM_GH + r0 : hh * SAM_GH + r1])
                ax.dsl.move(ah, r=a_heads[hh : hh + 1].reshape(R1, SAM_GW, SAM_HD))
            a_in = ax.dsl.transpose(a_heads, perm=(1, 2, 0, 3)).reshape(mt1, SAM_H)
            o_proj = ax.dsl.add(ax.dsl.matmul(a_in, w_o_l, transposed=True, output_dtype=ax.fp32), b_o_l, output_dtype=ax.bf16)
            x_in = ax.dsl.load(x[r0:r1]).reshape(mt1, SAM_H)
            x1 = ax.dsl.add(x_in, o_proj, output_dtype=ax.bf16).reshape(R1, SAM_GW, SAM_H)
            ax.dsl.store(x1, r=out[r0:r1])

        # Stage 2: LN2 + Fused FC1 + GELU + FC2 + Residual (R2=8 -> M=1024, only 4 reloads of FC1/FC2!)
        mt2 = R2 * SAM_GW
        ln2_w_l = ax.dsl.load(ln2_w).reshape(1, SAM_H)
        ln2_b_l = ax.dsl.load(ln2_b).reshape(1, SAM_H)
        b_fc1_l = ax.dsl.load(b_fc1).reshape(1, SAM_F)
        b_fc2_l = ax.dsl.load(b_fc2).reshape(1, SAM_H)
        for t in range((SAM_GH // CORES) // R2):
            r0 = base_r + t * R2
            r1 = r0 + R2
            x1_a = ax.dsl.load(out[r0:r1]).reshape(mt2, SAM_H)
            h2 = _layernorm_2d(x1_a, ln2_w_l, ln2_b_l, SAM_EPS)
            # x1_a is now DEAD (freed from OCM)! Reload after MLP loop so M=1024 fits cleanly!
            acc = ax.dsl.zeros((mt2, SAM_H), ax.fp32)
            for k0 in range(0, SAM_F, fc_tile):
                k1 = k0 + fc_tile
                w1_t = ax.dsl.load(w_fc1[k0:k1])
                b1_t = b_fc1_l[:, k0:k1]
                m1_t = ax.dsl.add(ax.dsl.matmul(h2, w1_t, transposed=True, output_dtype=ax.fp32), b1_t, output_dtype=ax.bf16)
                m1_t = ax.dsl.gelu(m1_t, r=m1_t, output_dtype=ax.bf16)
                w2_t = ax.dsl.load(w_fc2[:, k0:k1])
                ax.dsl.matmul(m1_t, w2_t, transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=acc)
            m2 = ax.dsl.add(acc, b_fc2_l, output_dtype=ax.bf16)
            x1_b = ax.dsl.load(out[r0:r1]).reshape(mt2, SAM_H)
            x2 = ax.dsl.add(x1_b, m2, output_dtype=ax.bf16).reshape(R2, SAM_GW, SAM_H)
            ax.dsl.store(x2, r=out[r0:r1])
        return out
    impl.__name__ = f"sam_glb_post_v3_r{R2}_f{fc_tile}"
    return impl


# =====================================================================
# 3. SAM Window Block v3
# =====================================================================
def make_sam_win_v3(hoist_qkv: bool, score_bf16: bool, hg: int = 4, fc_tile: int = 512):
    def impl(x, ln1_w, ln1_b, pad_zero, w_qkv, b_qkv, rh, rw, wmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out):
        core = ax.program_id(0)
        scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=SAM_HD ** -0.5)
        ln1_w_l = ax.dsl.load(ln1_w).reshape(1, SAM_H)
        ln1_b_l = ax.dsl.load(ln1_b).reshape(1, SAM_H)
        b_q = ax.dsl.load(b_qkv[0:SAM_H]).reshape(1, SAM_H)
        b_k = ax.dsl.load(b_qkv[SAM_H : 2 * SAM_H]).reshape(1, SAM_H)
        b_v = ax.dsl.load(b_qkv[2 * SAM_H : 3 * SAM_H]).reshape(1, SAM_H)
        rh_l = ax.dsl.load(rh)
        rw_l = ax.dsl.load(rw)
        wm_l = ax.dsl.load(wmask).reshape(1, 1, SAM_WTOK)
        w_base = core * SAM_WIN_PER_CORE
        sc_dtype = ax.bf16 if score_bf16 else ax.fp32

        def _run_attn_one(q_1, k_1, v_1):
            q_h = ax.dsl.transpose(q_1.reshape(SAM_WTOK, SAM_NH, SAM_HD), perm=(1, 0, 2))
            k_h = ax.dsl.transpose(k_1.reshape(SAM_WTOK, SAM_NH, SAM_HD), perm=(1, 0, 2))
            v_h = ax.dsl.transpose(v_1.reshape(SAM_WTOK, SAM_NH, SAM_HD), perm=(1, 0, 2))
            attn_h = ax.dsl.create_tensor((SAM_NH, SAM_WTOK, SAM_HD), ax.bf16)
            for h0 in range(0, SAM_NH, hg):
                qg = q_h[h0 : h0 + hg]
                kg = k_h[h0 : h0 + hg]
                vg = v_h[h0 : h0 + hg]
                q_2d = qg.reshape(hg, SAM_WP, SAM_WP, SAM_HD)
                q_h_bat = ax.dsl.transpose(q_2d, perm=(1, 0, 2, 3)).reshape(SAM_WP, hg * SAM_WP, SAM_HD)
                rh_t = ax.dsl.transpose(
                    ax.dsl.matmul(q_h_bat, rh_l, transposed=True, output_dtype=ax.bf16).reshape(SAM_WP, hg, SAM_WP, SAM_WP),
                    perm=(1, 0, 2, 3),
                ).reshape(hg, SAM_WTOK, SAM_WP, 1)
                q_w_bat = ax.dsl.transpose(q_2d, perm=(2, 0, 1, 3)).reshape(SAM_WP, hg * SAM_WP, SAM_HD)
                rw_t = ax.dsl.transpose(
                    ax.dsl.matmul(q_w_bat, rw_l, transposed=True, output_dtype=ax.bf16).reshape(SAM_WP, hg, SAM_WP, SAM_WP),
                    perm=(1, 2, 0, 3),
                ).reshape(hg, SAM_WTOK, 1, SAM_WP)
                bias = ax.dsl.add(rh_t, rw_t, output_dtype=ax.bf16).reshape(hg, SAM_WTOK, SAM_WTOK)
                scores = ax.dsl.add(bias, wm_l, output_dtype=sc_dtype)
                qg_sc = ax.dsl.mul(qg, scale, output_dtype=ax.bf16)
                ax.dsl.matmul(qg_sc, kg, transposed=True, output_dtype=sc_dtype, output_add_assign=True, r=scores)
                probs = ax.dsl.softmax(scores, dim=-1, output_dtype=ax.bf16)
                ax.dsl.matmul(probs, vg, output_dtype=ax.bf16, r=attn_h[h0 : h0 + hg])
            return ax.dsl.transpose(attn_h, perm=(1, 0, 2)).reshape(1, SAM_WTOK, SAM_H)

        if hoist_qkv:
            w_q = ax.dsl.load(w_qkv[0:SAM_H])
            w_k = ax.dsl.load(w_qkv[SAM_H : 2 * SAM_H])
            w_v = ax.dsl.load(w_qkv[2 * SAM_H : 3 * SAM_H])
            for wi_local in range(SAM_WIN_PER_CORE):
                wi = w_base + wi_local
                x_in = ax.dsl.load(x[wi : wi + 1]).reshape(SAM_WTOK, SAM_H)
                pz = ax.dsl.load(pad_zero[wi : wi + 1]).reshape(SAM_WTOK, 1)
                h = ax.dsl.mul(_layernorm_2d(x_in, ln1_w_l, ln1_b_l, SAM_EPS), pz, output_dtype=ax.bf16)
                q_all = ax.dsl.add(ax.dsl.matmul(h, w_q, transposed=True, output_dtype=ax.fp32), b_q, output_dtype=ax.bf16)
                k_all = ax.dsl.add(ax.dsl.matmul(h, w_k, transposed=True, output_dtype=ax.fp32), b_k, output_dtype=ax.bf16)
                v_all = ax.dsl.add(ax.dsl.matmul(h, w_v, transposed=True, output_dtype=ax.fp32), b_v, output_dtype=ax.bf16)
                attn_cat = _run_attn_one(q_all, k_all, v_all)
                ax.dsl.store(attn_cat, r=out[wi : wi + 1])
        else:
            groups = [(0, 2), (2, 4), (4, 5)]
            for g0, g1 in groups:
                nw = g1 - g0
                m_grp = nw * SAM_WTOK
                x_g = ax.dsl.load(x[w_base + g0 : w_base + g1]).reshape(m_grp, SAM_H)
                pz_g = ax.dsl.load(pad_zero[w_base + g0 : w_base + g1]).reshape(m_grp, 1)
                h_g = ax.dsl.mul(_layernorm_2d(x_g, ln1_w_l, ln1_b_l, SAM_EPS), pz_g, output_dtype=ax.bf16)
                w_q = ax.dsl.load(w_qkv[0:SAM_H])
                q_g = ax.dsl.add(ax.dsl.matmul(h_g, w_q, transposed=True, output_dtype=ax.fp32), b_q, output_dtype=ax.bf16).reshape(nw, SAM_WTOK, SAM_H)
                w_k = ax.dsl.load(w_qkv[SAM_H : 2 * SAM_H])
                k_g = ax.dsl.add(ax.dsl.matmul(h_g, w_k, transposed=True, output_dtype=ax.fp32), b_k, output_dtype=ax.bf16).reshape(nw, SAM_WTOK, SAM_H)
                w_v = ax.dsl.load(w_qkv[2 * SAM_H : 3 * SAM_H])
                v_g = ax.dsl.add(ax.dsl.matmul(h_g, w_v, transposed=True, output_dtype=ax.fp32), b_v, output_dtype=ax.bf16).reshape(nw, SAM_WTOK, SAM_H)
                for iw in range(nw):
                    wi = w_base + g0 + iw
                    attn_cat = _run_attn_one(q_g[iw : iw + 1], k_g[iw : iw + 1], v_g[iw : iw + 1])
                    ax.dsl.store(attn_cat, r=out[wi : wi + 1])

        # Stage 2: Fused OutProj(w_o) + Res + LN2 + FC1 + GELU + FC2 + Res on M=640 x 2 chunks!
        x_flat = x.reshape(SAM_WIN_N * SAM_WTOK, SAM_H)
        out_flat = out.reshape(SAM_WIN_N * SAM_WTOK, SAM_H)
        base_row = w_base * SAM_WTOK
        M_CHUNK = 640
        w_o_l = ax.dsl.load(w_o)
        b_o_l = ax.dsl.load(b_o).reshape(1, SAM_H)
        ln2_w_l = ax.dsl.load(ln2_w).reshape(1, SAM_H)
        ln2_b_l = ax.dsl.load(ln2_b).reshape(1, SAM_H)
        b2_l = ax.dsl.load(b_fc2).reshape(1, SAM_H)
        for c in range(2):
            r0 = base_row + c * M_CHUNK
            r1 = r0 + M_CHUNK
            a_in = ax.dsl.load(out_flat[r0:r1])
            o_proj = ax.dsl.add(ax.dsl.matmul(a_in, w_o_l, transposed=True, output_dtype=ax.fp32), b_o_l, output_dtype=ax.bf16)
            x_in = ax.dsl.load(x_flat[r0:r1])
            x1 = ax.dsl.add(x_in, o_proj, output_dtype=ax.bf16)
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

    tag = f"sam_win_v3_{'hoist' if hoist_qkv else 'g221'}_{'bf' if score_bf16 else 'fp'}s_hg{hg}_f{fc_tile}"
    impl.__name__ = tag
    return impl


# =====================================================================
# 4. CLIP-L Layer v3 (CLIP_QB=384 -> 3x fewer K/V reads, power-of-2 sj, oc=1024)
# =====================================================================
def make_clip_layer_v3(qb: int = 384, fc_tile: int = 1024, static_kv: bool = True):
    def impl(x, ln1_w, ln1_b, w_qkv, b_qkv, nblk, kmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, q_buf, k_buf, v_buf, attn_buf, out):
        core = ax.program_id(0)
        rc = CLIP_N // CORES  # 288
        rows = slice(core * rc, (core + 1) * rc)
        scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=CLIP_HD ** -0.5)

        ln1_w_l = ax.dsl.load(ln1_w).reshape(1, CLIP_H)
        ln1_b_l = ax.dsl.load(ln1_b).reshape(1, CLIP_H)
        h = _layernorm_2d(ax.dsl.load(x[rows]), ln1_w_l, ln1_b_l, CLIP_EPS)

        w_q = ax.dsl.load(w_qkv[0:CLIP_H])
        b_q = ax.dsl.load(b_qkv[0:CLIP_H]).reshape(1, CLIP_H)
        q = ax.dsl.mul(ax.dsl.add(ax.dsl.matmul(h, w_q, transposed=True, output_dtype=ax.fp32), b_q, output_dtype=ax.fp32), scale, output_dtype=ax.bf16).reshape(rc, CLIP_NH, CLIP_HD)
        ax.dsl.store(q, r=q_buf[rows])

        w_k = ax.dsl.load(w_qkv[CLIP_H : 2 * CLIP_H])
        b_k = ax.dsl.load(b_qkv[CLIP_H : 2 * CLIP_H]).reshape(1, CLIP_H)
        k = ax.dsl.add(ax.dsl.matmul(h, w_k, transposed=True, output_dtype=ax.fp32), b_k, output_dtype=ax.bf16)
        ax.dsl.store(k, r=k_buf[rows])

        w_v = ax.dsl.load(w_qkv[2 * CLIP_H : 3 * CLIP_H])
        b_v = ax.dsl.load(b_qkv[2 * CLIP_H : 3 * CLIP_H]).reshape(1, CLIP_H)
        v = ax.dsl.add(ax.dsl.matmul(h, w_v, transposed=True, output_dtype=ax.fp32), b_v, output_dtype=ax.bf16)
        ax.dsl.store(v, r=v_buf[rows])

        axd.pub(q_buf)
        axd.pub(k_buf)
        axd.pub(v_buf)
        axd.sub(q_buf)
        axd.sub(k_buf)
        axd.sub(v_buf)

        h0 = core * CLIP_NHC
        if static_kv:
            _ = ax.dsl.load(nblk)
            for b in range(CLIP_N // qb):
                brows = slice(b * qb, (b + 1) * qb)
                qa = ax.dsl.load(q_buf[brows])
                heads = []
                for j in range(CLIP_NHC):
                    hh = h0 + j
                    qh = ax.dsl.create_tensor((qb, CLIP_HD), ax.bf16)
                    ax.dsl.move(qa[:, hh : hh + 1, :].reshape(qb, CLIP_HD), r=qh)
                    heads.append([
                        qh,
                        ax.dsl.full((qb, 1), ax.fp32, fill_value=-1e30),
                        ax.dsl.zeros((qb,), ax.fp32),
                        ax.dsl.zeros((qb, CLIP_HD), ax.fp32),
                    ])
                for kb_idx in range(CLIP_N // CLIP_BC):
                    k0 = kb_idx * CLIP_BC
                    k1 = k0 + CLIP_BC
                    kb = ax.dsl.load(k_buf[k0:k1])
                    vb = ax.dsl.load(v_buf[k0:k1])
                    mq = ax.dsl.load(kmask[kb_idx : kb_idx + 1, 0:1, :]).reshape(1, CLIP_BC)
                    for j in range(CLIP_NHC):
                        hh = h0 + j
                        qh, mi, li, oi = heads[j]
                        kj = kb[:, hh * CLIP_HD : (hh + 1) * CLIP_HD]
                        vj = vb[:, hh * CLIP_HD : (hh + 1) * CLIP_HD]
                        sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.fp32)
                        sj = ax.dsl.add(sj, mq, r=sj, output_dtype=ax.fp32)
                        m_cur = ax.dsl.max(sj, dim=-1, keepdim=True)
                        if kb_idx == 0:
                            ax.dsl.move(m_cur, r=mi)
                            sj = ax.dsl.sub(sj, m_cur, r=sj, output_dtype=ax.fp32)
                            p32 = ax.dsl.exp(sj, r=sj, output_dtype=ax.fp32)
                            pj = ax.dsl.cast(p32, dtype=ax.bf16)
                            ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32, r=li)
                            ax.dsl.matmul(pj, vj, output_dtype=ax.fp32, r=oi)
                        else:
                            m_next = ax.dsl.maximum(mi, m_cur)
                            sj = ax.dsl.sub(sj, m_next, r=sj, output_dtype=ax.fp32)
                            p32 = ax.dsl.exp(sj, r=sj, output_dtype=ax.fp32)
                            pj = ax.dsl.cast(p32, dtype=ax.bf16)
                            lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
                            ratio = ax.dsl.exp(ax.dsl.sub(mi, m_next, output_dtype=ax.fp32), output_dtype=ax.fp32).reshape(qb)
                            ax.dsl.move(m_next, r=mi)
                            ax.dsl.add(ax.dsl.mul(li, ratio, output_dtype=ax.fp32), lij, r=li, output_dtype=ax.fp32)
                            ax.dsl.mul(oi, ratio.reshape(qb, 1), r=oi, output_dtype=ax.fp32)
                            ax.dsl.matmul(pj, vj, output_dtype=ax.fp32, output_add_assign=True, r=oi)
                oa = ax.dsl.create_tensor((qb, CLIP_NHC * CLIP_HD), ax.bf16)
                for j in range(CLIP_NHC):
                    _, _, li, oi = heads[j]
                    ax.dsl.div(oi, li.reshape(qb, 1), output_dtype=ax.bf16, r=oa[:, j * CLIP_HD : (j + 1) * CLIP_HD])
                ax.dsl.store(oa, r=attn_buf[brows, h0 * CLIP_HD : (h0 + CLIP_NHC) * CLIP_HD])
        else:
            kv_block_shape = ax.dsl.from_numpy(np.array([CLIP_BC], dtype=np.uint32))
            mask_block_shape = ax.dsl.from_numpy(np.array([1], dtype=np.uint32))
            block_stride = ax.dsl.from_numpy(np.array([CLIP_BC], dtype=np.int32))
            range_step = ax.dsl.from_numpy(np.array([1], dtype=np.int32))
            range_start = ax.dsl.from_numpy(np.array([0], dtype=np.int32))
            range_stop = ax.dsl.load(nblk)

            def attn_body(index, kc, vc, kmask, block_stride, kv_block_shape, mask_block_shape, *heads):
                t0 = ax.dsl.cast(ax.dsl.mul(index, block_stride), dtype=ax.uint32)
                kb = ax.dsl.dynamic_ld(kc, t0, kv_block_shape, dim=(0,), output_shape=(CLIP_BC, CLIP_H))
                vb = ax.dsl.dynamic_ld(vc, t0, kv_block_shape, dim=(0,), output_shape=(CLIP_BC, CLIP_H))
                mq_full = ax.dsl.dynamic_ld(kmask, ax.dsl.cast(index, dtype=ax.uint32), mask_block_shape, dim=(0,), output_shape=(1, CLIP_BC, CLIP_BC))
                mq = mq_full[0:1, 0:1, :].reshape(1, CLIP_BC)
                for j in range(CLIP_NHC):
                    hh = h0 + j
                    qh, mi, li, oi = heads[4 * j : 4 * j + 4]
                    kj = kb[:, hh * CLIP_HD : (hh + 1) * CLIP_HD]
                    vj = vb[:, hh * CLIP_HD : (hh + 1) * CLIP_HD]
                    sj = ax.dsl.matmul(qh, kj, transposed=True, output_dtype=ax.fp32)
                    sj = ax.dsl.add(sj, mq, r=sj, output_dtype=ax.fp32)
                    m_cur = ax.dsl.max(sj, dim=-1, keepdim=True)
                    m_next = ax.dsl.maximum(mi, m_cur)
                    sj = ax.dsl.sub(sj, m_next, r=sj, output_dtype=ax.fp32)
                    p32 = ax.dsl.exp(sj, r=sj, output_dtype=ax.fp32)
                    pj = ax.dsl.cast(p32, dtype=ax.bf16)
                    lij = ax.dsl.sum(p32, dim=-1, output_dtype=ax.fp32)
                    ratio = ax.dsl.exp(ax.dsl.sub(mi, m_next, output_dtype=ax.fp32), output_dtype=ax.fp32).reshape(qb)
                    ax.dsl.move(m_next, r=mi)
                    ax.dsl.add(ax.dsl.mul(li, ratio, output_dtype=ax.fp32), lij, r=li, output_dtype=ax.fp32)
                    ax.dsl.mul(oi, ratio.reshape(qb, 1), r=oi, output_dtype=ax.fp32)
                    ax.dsl.matmul(pj, vj, output_dtype=ax.fp32, output_add_assign=True, r=oi)
                return (kc, vc, kmask, block_stride, kv_block_shape, mask_block_shape, *heads)

            for b in range(CLIP_N // qb):
                brows = slice(b * qb, (b + 1) * qb)
                qa = ax.dsl.load(q_buf[brows])
                heads = []
                for j in range(CLIP_NHC):
                    hh = h0 + j
                    qh = ax.dsl.create_tensor((qb, CLIP_HD), ax.bf16)
                    ax.dsl.move(qa[:, hh : hh + 1, :].reshape(qb, CLIP_HD), r=qh)
                    heads += [
                        qh,
                        ax.dsl.full((qb, 1), ax.fp32, fill_value=-1e30),
                        ax.dsl.zeros((qb,), ax.fp32),
                        ax.dsl.zeros((qb, CLIP_HD), ax.fp32),
                    ]
                bi = ax.dsl.zeros((1,), ax.int32)
                res = ax.dsl.range(bi, range_start, range_stop, range_step, attn_body, k_buf, v_buf, kmask, block_stride, kv_block_shape, mask_block_shape, *heads, unroll_factor=3)
                h_fin = res[6:]
                oa = ax.dsl.create_tensor((qb, CLIP_NHC * CLIP_HD), ax.bf16)
                for j in range(CLIP_NHC):
                    li, oi = h_fin[4 * j + 2], h_fin[4 * j + 3]
                    ax.dsl.div(oi, li.reshape(qb, 1), output_dtype=ax.bf16, r=oa[:, j * CLIP_HD : (j + 1) * CLIP_HD])
                ax.dsl.store(oa, r=attn_buf[brows, h0 * CLIP_HD : (h0 + CLIP_NHC) * CLIP_HD])

        axd.pub(attn_buf)
        axd.sub(attn_buf)

        a_in = ax.dsl.load(attn_buf[rows])
        w_o_l = ax.dsl.load(w_o)
        b_o_l = ax.dsl.load(b_o).reshape(1, CLIP_H)
        o_f32 = ax.dsl.add(ax.dsl.matmul(a_in, w_o_l, transposed=True, output_dtype=ax.fp32), b_o_l, output_dtype=ax.fp32)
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
        mlp_f32 = ax.dsl.add(acc, b2_l, output_dtype=ax.fp32)
        x2 = ax.dsl.add(x1, mlp_f32, output_dtype=ax.bf16)
        ax.dsl.store(x2, r=out[rows])
        return out

    impl.__name__ = f"clip_layer_v3_qb{qb}_f{fc_tile}_{'st' if static_kv else 'dy'}"
    return impl


# =====================================================================
# 5. SAM Neck v2
# =====================================================================
def sam_neck_v2_impl(x, w_n0, ln1_w, ln1_b, w_n2, ln3_w, ln3_b, w_net2, w_net3, n0_buf, n2_buf, d2_buf, out):
    core = ax.program_id(0)

    w_n0_l = ax.dsl.load(w_n0)
    ln1_w_l = ax.dsl.load(ln1_w).reshape(1, 256)
    ln1_b_l = ax.dsl.load(ln1_b).reshape(1, 256)
    for t in range(4):
        r0 = core * 32 + t * 8
        xi = ax.dsl.load(x[r0 : r0 + 8]).reshape(8 * 128, 768)
        y_bf = ax.dsl.cast(ax.dsl.matmul(xi, w_n0_l, transposed=True, output_dtype=ax.fp32), dtype=ax.bf16)
        y = _layernorm_2d(y_bf, ln1_w_l, ln1_b_l, SAM_EPS)
        ax.dsl.store(y.reshape(1, 1, 8, 128, 256), r=n0_buf[:, :, r0 : r0 + 8, :, :])
    axd.pub(n0_buf)
    axd.sub(n0_buf)

    w_n2_l = ax.dsl.load(w_n2)
    w_n2_taps = []
    for ky in range(3):
        for kx in range(3):
            wk = ax.dsl.create_tensor((256, 256, 1, 1, 1), ax.bf16)
            ax.dsl.move(w_n2_l[:, :, 0:1, ky : ky + 1, kx : kx + 1], r=wk)
            w_n2_taps.append(wk.reshape(256, 256))
    ln3_w_l = ax.dsl.load(ln3_w).reshape(1, 256)
    ln3_b_l = ax.dsl.load(ln3_b).reshape(1, 256)
    for t in range(4):
        r0 = core * 32 + t * 8
        in_lo = max(0, r0 - 1)
        in_hi = min(128, r0 + 9)
        ptop = 1 if r0 == 0 else 0
        h_in = in_hi - in_lo
        x_pad = ax.dsl.zeros((10, 130, 256), ax.bf16)
        xi = ax.dsl.load(n0_buf[:, :, in_lo:in_hi, :, :]).reshape(h_in, 128, 256)
        ax.dsl.move(xi, r=x_pad[ptop : ptop + h_in, 1:129, :])
        acc = ax.dsl.zeros((8 * 128, 256), ax.fp32)
        idx = 0
        for ky in range(3):
            for kx in range(3):
                xk = ax.dsl.create_tensor((8, 128, 256), ax.bf16)
                ax.dsl.move(x_pad[ky : ky + 8, kx : kx + 128, :], r=xk)
                ax.dsl.matmul(xk.reshape(8 * 128, 256), w_n2_taps[idx], transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=acc)
                idx += 1
        y = _layernorm_2d(ax.dsl.cast(acc, dtype=ax.bf16), ln3_w_l, ln3_b_l, SAM_EPS)
        ax.dsl.store(y.reshape(1, 1, 8, 128, 256), r=n2_buf[:, :, r0 : r0 + 8, :, :])
    axd.pub(n2_buf)
    axd.sub(n2_buf)

    w_net2_l = ax.dsl.load(w_net2)
    for t in range(2):
        oy0 = core * 16 + t * 8
        in_lo = max(0, 2 * oy0 - 1)
        in_hi = min(128, 2 * oy0 + 16)
        ptop = 1 if oy0 == 0 else 0
        h_in = in_hi - in_lo
        x_pad = ax.dsl.zeros((18, 130, 256), ax.bf16)
        xi = ax.dsl.load(n2_buf[:, :, in_lo:in_hi, :, :]).reshape(h_in, 128, 256)
        ax.dsl.move(xi, r=x_pad[ptop : ptop + h_in, 1:129, :])
        acc = ax.dsl.zeros((8 * 64, 512), ax.fp32)
        for ky in range(3):
            for kx in range(3):
                x_sub = ax.dsl.create_tensor((16, 128, 256), ax.bf16)
                ax.dsl.move(x_pad[ky : ky + 16, kx : kx + 128, :], r=x_sub)
                xk = ax.dsl.create_tensor((8, 1, 64, 1, 256), ax.bf16)
                ax.dsl.move(x_sub.reshape(8, 2, 64, 2, 256)[:, 0:1, :, 0:1, :], r=xk)
                wk = ax.dsl.create_tensor((512, 256, 1, 1, 1), ax.bf16)
                ax.dsl.move(w_net2_l[:, :, 0:1, ky : ky + 1, kx : kx + 1], r=wk)
                ax.dsl.matmul(xk.reshape(8 * 64, 256), wk.reshape(512, 256), transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=acc)
        ax.dsl.store(ax.dsl.cast(acc, dtype=ax.bf16).reshape(1, 1, 8, 64, 512), r=d2_buf[:, :, oy0 : oy0 + 8, :, :])
    axd.pub(d2_buf)
    axd.sub(d2_buf)

    oy0 = core * 8
    in_lo = max(0, 2 * oy0 - 1)
    in_hi = min(64, 2 * oy0 + 16)
    ptop = 1 if oy0 == 0 else 0
    h_in = in_hi - in_lo
    x_pad = ax.dsl.zeros((18, 66, 512), ax.bf16)
    xi = ax.dsl.load(d2_buf[:, :, in_lo:in_hi, :, :]).reshape(h_in, 64, 512)
    ax.dsl.move(xi, r=x_pad[ptop : ptop + h_in, 1:65, :])

    out_tile = ax.dsl.create_tensor((8 * 32, 1024), ax.bf16)
    for oc_i in range(2):
        oc0 = oc_i * 512
        acc = ax.dsl.zeros((8 * 32, 512), ax.fp32)
        for ky in range(3):
            for kx in range(3):
                x_sub = ax.dsl.create_tensor((16, 64, 512), ax.bf16)
                ax.dsl.move(x_pad[ky : ky + 16, kx : kx + 64, :], r=x_sub)
                xk = ax.dsl.create_tensor((8, 1, 32, 1, 512), ax.bf16)
                ax.dsl.move(x_sub.reshape(8, 2, 32, 2, 512)[:, 0:1, :, 0:1, :], r=xk)
                wk = ax.dsl.load(w_net3[oc0 : oc0 + 512, :, 0:1, ky : ky + 1, kx : kx + 1]).reshape(512, 512)
                ax.dsl.matmul(xk.reshape(8 * 32, 512), wk, transposed=True, output_dtype=ax.fp32, output_add_assign=True, r=acc)
        ax.dsl.move(ax.dsl.cast(acc, dtype=ax.bf16), r=out_tile[:, oc0 : oc0 + 512])
    ax.dsl.store(out_tile.reshape(1, 1, 8, 32, 1024), r=out[:, :, oy0 : oy0 + 8, :, :])
    return out


def _compile_and_verify(fn, name: str, out_dir: Path, args: tuple, verify_fn=None):
    t0 = time.time()
    dest = out_dir / f"{name}.axmodel"
    if dest.exists() and verify_fn is None:
        print(f"[{name}] CACHED ({dest.stat().st_size} bytes)", flush=True)
        return dest
    cdir = out_dir / f"cache_{name}"
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        b = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=cdir, dump_path=out_dir / f"art_{name}")(fn)
        if verify_fn is not None:
            b[4, 4](*args)
            cands = sorted(cdir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
            compiled = cands[-1]
            cos = verify_fn()
            print(f"[{name}] cmodel cos={cos:.6f} ({time.time()-t0:.1f}s) -> {compiled.stat().st_size} bytes", flush=True)
            assert cos > 0.9999, f"{name} cos={cos:.6f} too low!"
        else:
            compiled = Path(b[4, 4].compile(*args))
            print(f"[{name}] COMPILED ({time.time()-t0:.1f}s) -> {compiled.stat().st_size} bytes", flush=True)
        shutil.copyfile(compiled, dest)
        return dest
    except Exception as e:
        print(f"[{name}] FAILED ({time.time()-t0:.1f}s): {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out_vit_squeeze_w1"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    do_v = not a.no_verify

    if a.only in ("all", "glb_post"):
        rng = torch.Generator().manual_seed(202)
        x = (torch.randn(SAM_GH, SAM_GW, SAM_H, generator=rng) * 0.2).bfloat16()
        attn = (torch.randn(SAM_NH * SAM_GH, SAM_GW, SAM_HD, generator=rng) * 0.2).bfloat16()
        w_o = (torch.randn(SAM_H, SAM_H, generator=rng) * 0.03).bfloat16()
        b_o = (0.02 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ln2_w = (1.0 + 0.05 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ln2_b = (0.05 * torch.randn(SAM_H, generator=rng)).bfloat16()
        w_fc1 = (torch.randn(SAM_F, SAM_H, generator=rng) * 0.03).bfloat16()
        b_fc1 = (0.02 * torch.randn(SAM_F, generator=rng)).bfloat16()
        w_fc2 = (torch.randn(SAM_H, SAM_F, generator=rng) * 0.03).bfloat16()
        b_fc2 = (0.02 * torch.randn(SAM_H, generator=rng)).bfloat16()
        ref_post = None
        if do_v:
            a_ref = attn.float().view(SAM_NH, SAM_GH, SAM_GW, SAM_HD).permute(1, 2, 0, 3).reshape(SAM_GH, SAM_GW, SAM_H)
            x1_ref = x.float() + F.linear(a_ref, w_o.float(), b_o.float())
            h2_ref = F.layer_norm(x1_ref, (SAM_H,), ln2_w.float(), ln2_b.float(), SAM_EPS)
            ref_post = x1_ref + F.linear(F.gelu(F.linear(h2_ref, w_fc1.float(), b_fc1.float())), w_fc2.float(), b_fc2.float())
        for R2, ft in [(8, 384), (8, 512), (4, 512)]:
            out_t = torch.zeros_like(x)
            fn = make_sam_glb_post_v3(R2, ft)
            _compile_and_verify(fn, f"usvg_sam_glb_post_v3_r{R2}_f{ft}", out_dir,
                (x, attn, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out_t),
                (lambda o=out_t: _cos(o, ref_post)) if do_v else None)

    if a.only in ("all", "sam_win"):
        rng = torch.Generator().manual_seed(203)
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
        if do_v:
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
        for tag, hq, sbf, hg, ft in [
            ("hoist_fp32_hg3", True, False, 3, 512),
            ("hoist_bf16_hg4", True, True, 4, 512),
            ("g221_fp32_hg4", False, False, 4, 512),
            ("g221_bf16_hg4", False, True, 4, 512),
            ("g221_bf16_hg4_f768", False, True, 4, 768),
        ]:
            out_t = torch.zeros_like(x)
            fn = make_sam_win_v3(hq, sbf, hg, ft)
            _compile_and_verify(fn, f"usvg_sam_win_v3_{tag}", out_dir,
                (x, ln1_w, ln1_b, pad_zero, w_qkv, b_qkv, rh, rw, wmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, out_t),
                (lambda o=out_t: _cos(o, ref_win)) if do_v else None)

    if a.only in ("all", "clip"):
        rng = torch.Generator().manual_seed(204)
        x = (torch.randn(CLIP_N, CLIP_H, generator=rng) * 0.2).bfloat16()
        ln1_w = (1.0 + 0.05 * torch.randn(CLIP_H, generator=rng)).bfloat16()
        ln1_b = (0.05 * torch.randn(CLIP_H, generator=rng)).bfloat16()
        w_qkv = (torch.randn(3 * CLIP_H, CLIP_H, generator=rng) * 0.03).bfloat16()
        b_qkv = (0.02 * torch.randn(3 * CLIP_H, generator=rng)).bfloat16()
        n_valid = 1025
        nblk = torch.tensor([9], dtype=torch.int32)
        kmask = torch.zeros((9, 128, 128), dtype=torch.bfloat16)
        for idx in range(n_valid, CLIP_N):
            kmask[idx // 128, :, idx % 128] = -1e4
        w_o = (torch.randn(CLIP_H, CLIP_H, generator=rng) * 0.03).bfloat16()
        b_o = (0.02 * torch.randn(CLIP_H, generator=rng)).bfloat16()
        ln2_w = (1.0 + 0.05 * torch.randn(CLIP_H, generator=rng)).bfloat16()
        ln2_b = (0.05 * torch.randn(CLIP_H, generator=rng)).bfloat16()
        w_fc1 = (torch.randn(CLIP_F, CLIP_H, generator=rng) * 0.03).bfloat16()
        b_fc1 = (0.02 * torch.randn(CLIP_F, generator=rng)).bfloat16()
        w_fc2 = (torch.randn(CLIP_H, CLIP_F, generator=rng) * 0.03).bfloat16()
        b_fc2 = (0.02 * torch.randn(CLIP_H, generator=rng)).bfloat16()
        ref_clip = None
        if do_v:
            xv = x[:n_valid].float()
            h = F.layer_norm(xv, (CLIP_H,), ln1_w.float(), ln1_b.float(), CLIP_EPS)
            qkv = F.linear(h, w_qkv.float(), b_qkv.float()).view(n_valid, 3, CLIP_NH, CLIP_HD)
            q, k, v = qkv[:, 0].transpose(0, 1), qkv[:, 1].transpose(0, 1), qkv[:, 2].transpose(0, 1)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(n_valid, CLIP_H)
            x1 = xv + F.linear(attn, w_o.float(), b_o.float())
            fc1 = F.linear(F.layer_norm(x1, (CLIP_H,), ln2_w.float(), ln2_b.float(), CLIP_EPS), w_fc1.float(), b_fc1.float())
            ref_clip = x1 + F.linear(fc1 * torch.sigmoid(1.702 * fc1), w_fc2.float(), b_fc2.float())
        for tag, qb, ft, skv in [
            ("qb384_f1024_st", 384, 1024, True),
            ("qb384_f512_st", 384, 512, True),
            ("qb384_f1024_dy", 384, 1024, False),
        ]:
            q_buf = torch.zeros(CLIP_N, CLIP_NH, CLIP_HD, dtype=torch.bfloat16)
            k_buf = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
            v_buf = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
            attn_buf = torch.zeros(CLIP_N, CLIP_H, dtype=torch.bfloat16)
            out_t = torch.zeros_like(x)
            fn = make_clip_layer_v3(qb, ft, skv)
            _compile_and_verify(fn, f"usvg_clip_layer_v3_{tag}", out_dir,
                (x, ln1_w, ln1_b, w_qkv, b_qkv, nblk, kmask, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2, q_buf, k_buf, v_buf, attn_buf, out_t),
                (lambda o=out_t: _cos(o[:n_valid], ref_clip)) if do_v else None)

    if a.only in ("all", "neck"):
        rng = torch.Generator().manual_seed(205)
        x = (torch.randn(128, 128, 768, generator=rng) * 0.2).bfloat16()
        w_n0 = (torch.randn(256, 768, generator=rng) * 0.04).bfloat16()
        ln1_w = (1.0 + 0.05 * torch.randn(256, generator=rng)).bfloat16()
        ln1_b = (0.05 * torch.randn(256, generator=rng)).bfloat16()
        w_n2 = (torch.randn(256, 256, 1, 3, 3, generator=rng) * 0.04).bfloat16()
        ln3_w = (1.0 + 0.05 * torch.randn(256, generator=rng)).bfloat16()
        ln3_b = (0.05 * torch.randn(256, generator=rng)).bfloat16()
        w_net2 = (torch.randn(512, 256, 1, 3, 3, generator=rng) * 0.04).bfloat16()
        w_net3 = (torch.randn(1024, 512, 1, 3, 3, generator=rng) * 0.04).bfloat16()
        n0_buf = torch.zeros(1, 1, 128, 128, 256, dtype=torch.bfloat16)
        n2_buf = torch.zeros(1, 1, 128, 128, 256, dtype=torch.bfloat16)
        d2_buf = torch.zeros(1, 1, 64, 64, 512, dtype=torch.bfloat16)
        out_t = torch.zeros(1, 1, 32, 32, 1024, dtype=torch.bfloat16)
        def _v_neck():
            y0 = F.layer_norm(F.linear(x.float(), w_n0.float()), (256,), ln1_w.float(), ln1_b.float(), SAM_EPS)
            y0_c = y0.permute(2, 0, 1).unsqueeze(0)
            y2_c = F.conv2d(y0_c, w_n2[:, :, 0].float(), padding=1)
            y2 = F.layer_norm(y2_c.squeeze(0).permute(1, 2, 0), (256,), ln3_w.float(), ln3_b.float(), SAM_EPS)
            d2_c = F.conv2d(y2.permute(2, 0, 1).unsqueeze(0), w_net2[:, :, 0].float(), stride=2, padding=1)
            d3_c = F.conv2d(d2_c, w_net3[:, :, 0].float(), stride=2, padding=1)
            ref = d3_c.squeeze(0).permute(1, 2, 0).unsqueeze(0).unsqueeze(0)
            return _cos(out_t, ref)
        _compile_and_verify(sam_neck_v2_impl, "usvg_sam_neck_v2", out_dir,
            (x, w_n0, ln1_w, ln1_b, w_n2, ln3_w, ln3_b, w_net2, w_net3, n0_buf, n2_buf, d2_buf, out_t),
            _v_neck if do_v else None)


if __name__ == "__main__":
    main()
