"""Wave 2b DeepEncoder ViT Squeeze — Fast Non-Spilling SAM Global Attention v4 Sweep."""
from __future__ import annotations
import argparse, shutil, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import axnn.dsl as ax

CORES, SAM_NH, SAM_NHC, SAM_HD, SAM_GH, SAM_GW = 4, 12, 3, 64, 128, 128


def make_glb_attn_v4b(BQ: int, BK: int, static_kb: bool = True, kb_unroll: int = 2, sum_bf16: bool = False, qb_outer: bool = False):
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

        def _run_kb_static(h_base, q_sc, rh_blk, rw_blk):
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
            return li, oi

        def _run_kb_dynamic(h_off_i32, q_sc, rh_blk, rw_blk):
            rh_t = ax.dsl.transpose(rh_blk, perm=(1, 0))
            mi = ax.dsl.full((Q_TOK, 1), ax.bf16, fill_value=-3e38)
            li = ax.dsl.zeros((Q_TOK,), ax.fp32)
            oi = ax.dsl.zeros((Q_TOK, SAM_HD), ax.fp32)
            bk_i32 = ax.dsl.from_numpy(np.array([BK], dtype=np.int32))
            bk_u32 = ax.dsl.from_numpy(np.array([BK], dtype=np.uint32))
            kh_offs = ax.dsl.from_numpy(np.arange(BK, dtype=np.int32))
            kb_zero = ax.dsl.from_numpy(np.array([0], dtype=np.int32))
            kb_one = ax.dsl.from_numpy(np.array([1], dtype=np.int32))
            kb_stop = ax.dsl.from_numpy(np.array([N_KB], dtype=np.int32))

            def kb_body(kb_idx, k_in, v_in, h_off_i32, bk_i32, bk_u32, kh_offs,
                        q_sc, rh_t, rw_blk, mi, li, oi):
                kh0_i32 = ax.dsl.mul(kb_idx, bk_i32)
                k_off_u32 = ax.dsl.cast(ax.dsl.add(h_off_i32, kh0_i32, output_dtype=ax.int32), dtype=ax.uint32)
                kj = ax.dsl.dynamic_ld(k_in, k_off_u32, bk_u32, dim=(0,), output_shape=(BK, SAM_GW, SAM_HD)).reshape(K_TOK, SAM_HD)
                vj = ax.dsl.dynamic_ld(v_in, k_off_u32, bk_u32, dim=(0,), output_shape=(BK, SAM_GW, SAM_HD)).reshape(K_TOK, SAM_HD)
                kh_idx = ax.dsl.add(kh0_i32, kh_offs, output_dtype=ax.int32)
                rh_k = ax.dsl.transpose(ax.dsl.index_select(rh_t, kh_idx, dim=0), perm=(1, 0)).reshape(Q_TOK, BK, 1)
                sj = ax.dsl.add(rh_k, rw_blk, output_dtype=ax.bf16).reshape(Q_TOK, K_TOK)
                ax.dsl.matmul(q_sc, kj, transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=sj)

                m_cur = ax.dsl.max(sj, dim=-1, keepdim=True)
                m_next = ax.dsl.maximum(mi, m_cur)
                sj = ax.dsl.sub(sj, m_next, r=sj, output_dtype=ax.bf16)
                sj = ax.dsl.exp(sj, r=sj, output_dtype=ax.bf16)
                lij = ax.dsl.sum(sj, dim=-1, output_dtype=sum_dt)
                ratio = ax.dsl.exp(ax.dsl.sub(mi, m_next, output_dtype=ax.bf16), output_dtype=ax.fp32).reshape(Q_TOK)
                ax.dsl.move(m_next, r=mi)
                ax.dsl.add(ax.dsl.mul(li, ratio, output_dtype=ax.fp32), lij, r=li, output_dtype=ax.fp32)
                ax.dsl.mul(oi, ratio.reshape(Q_TOK, 1), r=oi, output_dtype=ax.fp32)
                ax.dsl.matmul(sj, vj, output_dtype=ax.fp32, output_add_assign=True, r=oi)
                return (k_in, v_in, h_off_i32, bk_i32, bk_u32, kh_offs,
                        q_sc, rh_t, rw_blk, mi, li, oi)

            kb_i = ax.dsl.zeros((1,), ax.int32)
            res = ax.dsl.range(
                kb_i, kb_zero, kb_stop, kb_one, kb_body,
                k_in, v_in, h_off_i32, bk_i32, bk_u32, kh_offs,
                q_sc, rh_t, rw_blk, mi, li, oi,
                unroll_factor=kb_unroll,
            )
            return res[10], res[11]

        if qb_outer:
            def qb_body_all(qb_idx, q_in, k_in, v_in, rh_tbl, rw_tbl, out, scale, bq_i32, bq_u32, zero_u32):
                qh0_i32 = ax.dsl.mul(qb_idx, bq_i32)
                qh0_u32 = ax.dsl.cast(qh0_i32, dtype=ax.uint32)
                rh_qb = ax.dsl.dynamic_ld(rh_tbl, qh0_u32, bq_u32, dim=(0,), output_shape=(BQ, SAM_GH, SAM_HD))
                rw_l = ax.dsl.load(rw_tbl)
                pre = []
                for j in range(SAM_NHC):
                    hh = h0 + j
                    h_base = hh * SAM_GH
                    h_off_i32 = ax.dsl.from_numpy(np.array([h_base], dtype=np.int32))
                    q_off_u32 = ax.dsl.cast(ax.dsl.add(h_off_i32, qh0_i32, output_dtype=ax.int32), dtype=ax.uint32)
                    q_raw = ax.dsl.dynamic_ld(q_in, q_off_u32, bq_u32, dim=(0,), output_shape=(BQ, SAM_GW, SAM_HD))
                    q_sc = ax.dsl.mul(q_raw.reshape(Q_TOK, SAM_HD), scale, output_dtype=ax.bf16)
                    rh_blk = ax.dsl.matmul(q_raw, rh_qb, transposed=True, output_dtype=ax.bf16).reshape(Q_TOK, SAM_GH)
                    q_t = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
                    rw_blk = ax.dsl.transpose(ax.dsl.matmul(q_t, rw_l, transposed=True, output_dtype=ax.bf16), perm=(1, 0, 2)).reshape(Q_TOK, 1, SAM_GW)
                    pre.append((h_base, h_off_i32, q_off_u32, q_sc, rh_blk, rw_blk))
                for j in range(SAM_NHC):
                    h_base, h_off_i32, q_off_u32, q_sc, rh_blk, rw_blk = pre[j]
                    li_fin, oi_fin = _run_kb_static(h_base, q_sc, rh_blk, rw_blk) if static_kb else _run_kb_dynamic(h_off_i32, q_sc, rh_blk, rw_blk)
                    norm_o = ax.dsl.div(oi_fin, li_fin.reshape(Q_TOK, 1), output_dtype=ax.bf16).reshape(BQ, SAM_GW, SAM_HD)
                    ax.dsl.dynamic_st(norm_o, zero_u32, q_off_u32, bq_u32, dim=(0,), r=out)
                return (q_in, k_in, v_in, rh_tbl, rw_tbl, out, scale, bq_i32, bq_u32, zero_u32)
            qb_i = ax.dsl.zeros((1,), ax.int32)
            ax.dsl.range(qb_i, zero_i32, qb_stop, one_i32, qb_body_all, q_in, k_in, v_in, rh_tbl, rw_tbl, out, scale, bq_i32, bq_u32, zero_u32, unroll_factor=1)
        else:
            for j in range(SAM_NHC):
                hh = h0 + j
                h_base = hh * SAM_GH
                h_off_i32 = ax.dsl.from_numpy(np.array([h_base], dtype=np.int32))
                def qb_body(qb_idx, q_in, k_in, v_in, rh_tbl, rw_tbl, out, h_off_i32, scale, bq_i32, bq_u32, zero_u32):
                    qh0_i32 = ax.dsl.mul(qb_idx, bq_i32)
                    qh0_u32 = ax.dsl.cast(qh0_i32, dtype=ax.uint32)
                    q_off_u32 = ax.dsl.cast(ax.dsl.add(h_off_i32, qh0_i32, output_dtype=ax.int32), dtype=ax.uint32)
                    q_raw = ax.dsl.dynamic_ld(q_in, q_off_u32, bq_u32, dim=(0,), output_shape=(BQ, SAM_GW, SAM_HD))
                    q_sc = ax.dsl.mul(q_raw.reshape(Q_TOK, SAM_HD), scale, output_dtype=ax.bf16)
                    rh_qb = ax.dsl.dynamic_ld(rh_tbl, qh0_u32, bq_u32, dim=(0,), output_shape=(BQ, SAM_GH, SAM_HD))
                    rh_blk = ax.dsl.matmul(q_raw, rh_qb, transposed=True, output_dtype=ax.bf16).reshape(Q_TOK, SAM_GH)
                    q_t = ax.dsl.transpose(q_raw, perm=(1, 0, 2))
                    rw_l = ax.dsl.load(rw_tbl)
                    rw_blk = ax.dsl.transpose(ax.dsl.matmul(q_t, rw_l, transposed=True, output_dtype=ax.bf16), perm=(1, 0, 2)).reshape(Q_TOK, 1, SAM_GW)
                    li_fin, oi_fin = _run_kb_static(h_base, q_sc, rh_blk, rw_blk) if static_kb else _run_kb_dynamic(h_off_i32, q_sc, rh_blk, rw_blk)
                    norm_o = ax.dsl.div(oi_fin, li_fin.reshape(Q_TOK, 1), output_dtype=ax.bf16).reshape(BQ, SAM_GW, SAM_HD)
                    ax.dsl.dynamic_st(norm_o, zero_u32, q_off_u32, bq_u32, dim=(0,), r=out)
                    return (q_in, k_in, v_in, rh_tbl, rw_tbl, out, h_off_i32, scale, bq_i32, bq_u32, zero_u32)
                qb_i = ax.dsl.zeros((1,), ax.int32)
                ax.dsl.range(qb_i, zero_i32, qb_stop, one_i32, qb_body, q_in, k_in, v_in, rh_tbl, rw_tbl, out, h_off_i32, scale, bq_i32, bq_u32, zero_u32, unroll_factor=1)
        return out
    impl.__name__ = f"sam_glb_attn_v4b_q{BQ}k{BK}_{'st' if static_kb else f'u{kb_unroll}'}{'_sbf' if sum_bf16 else ''}{'_qbo' if qb_outer else ''}"
    return impl


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out_vit_squeeze_w2"
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)
    q = torch.zeros(SAM_NH * SAM_GH, SAM_GW, SAM_HD, dtype=torch.bfloat16)
    k, v, o = torch.zeros_like(q), torch.zeros_like(q), torch.zeros_like(q)
    rh = torch.zeros(SAM_GH, SAM_GH, SAM_HD, dtype=torch.bfloat16)
    rw = torch.zeros(SAM_GW, SAM_GW, SAM_HD, dtype=torch.bfloat16)

    configs = [
        ("q4k16_fuse_st",      4, 16, True,  1, False, False),
        ("q4k8_fuse_st",       4,  8, True,  1, False, False),
        ("q8k8_fuse_st_sbf",   8,  8, True,  1, True,  False),
        ("q4k16_fuse_st_sbf",  4, 16, True,  1, True,  False),
        ("q8k8_fuse_u2",       8,  8, False, 2, False, False),
        ("q16k8_fuse_u2",     16,  8, False, 2, False, False),
        ("q8k16_fuse_u2",      8, 16, False, 2, False, False),
        ("q8k8_fuse_st_qbo",   8,  8, True,  1, False, True),
    ]
    for tag, bq, bk, skb, un, sbf, qbo in configs:
        dest = out_dir / f"usvg_sam_glb_attn_{tag}.axmodel"
        if dest.exists():
            print(f"[{tag}] CACHED ({dest.stat().st_size} bytes)", flush=True)
            continue
        t0 = time.time()
        fn = make_glb_attn_v4b(bq, bk, skb, un, sbf, qbo)
        cdir = out_dir / f"cache_{tag}"
        cdir.mkdir(parents=True, exist_ok=True)
        try:
            b = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=cdir, dump_path=out_dir / f"art_{tag}")(fn)
            comp = Path(b[4, 4].compile(q, k, v, rh, rw, o))
            shutil.copyfile(comp, dest)
            print(f"[{tag}] COMPILED ({time.time()-t0:.1f}s) -> {dest.stat().st_size} bytes", flush=True)
        except Exception as e:
            print(f"[{tag}] FAILED ({time.time()-t0:.1f}s): {e}", flush=True)


if __name__ == "__main__":
    main()
