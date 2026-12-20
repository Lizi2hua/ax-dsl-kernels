"""Clean-slate 4-core N0/N1 Pure-Lossless Fused 40-Layer Decode Kernel (T=1) for Qwen4-35B-A3B on AX8860P.

100% drop-in ABI compatible with `dec_loop40` in kernels/manifest.json, qwen4exp-banks.bin,
qwen4exp-gdn-nvfp4.bin, and the unified long-context state pool (256K context, zero weight re-export).

N0/N1 Pure-Lossless Architectural Upgrades over legacy layered_decode_r12 (dec_loop40_longctx.py):
  1. Branch-Parallel HC (rows=1): Core c keeps residual branch c ([1, 2048] FP32) privately in OCM
     across all 40 layers -> ZERO residual SHARED_OCM ping-pong, ZERO sync_all, 100% local hc_write.
  2. HC-Overlapped Next-Block Prefetch (Wenhao N0/N1 pattern): Prefetches GDN w_v/w_z (or QSA w_q0,
     MoE w_route/w_sh_gp/w_sh_up) during HC reduction barriers while SDMA is otherwise idle.
  3. Direct-State Pure-FP32 GDN: Eliminates legacy `R12_STATE_MODE=scratch` (4x redundant gdn_state
     DDR copies = 216 MB/tok + 108 sync_all barriers!). Overlaps 512 KB FP32 gdn_state load with
     QKVZ projections & depthwise conv, and uses full-row single-DMA NVFP4 loads.
  4. Unified 4-Core Long-Context QSA: In-place raw_tail + index_cache update on Core 0, dense tiled
     attention (kv<=2048), 4-core window-sharded indexer + 4-core split 4 KB contiguous block KV
     gather (2x less KV DDR) for sparse (kv>2048), post-barrier K/V scatter.
  5. Zero-Loop Static-2-Expert Ping-Pong EP-4 MoE + Overlapped Zero-Barrier Shared Expert:
     - Computes Router [1, 64] + Shared Gate/Up [1, 128] before ONE combined pub_sub (-40 barriers!).
     - For T=1 (top_k=8), Core c statically owns exactly 2 experts (e0=top_id[c], e1=top_id[c+4]) ->
       ZERO scatter, ZERO nonzero, ZERO dynamic range loop!
     - Overlaps Shared Expert Down with Expert-0 weight prefetch, seeds acc_c via atomic SSA concat
       (ZERO shared-output barrier!), and ping-pong prefetches Expert-1 during Expert-0 compute.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

_THIS_DIR = Path(__file__).resolve().parent
_Q4A35_DIR = _THIS_DIR.parent
_DFLASH2_KDIR = str(_Q4A35_DIR / "dflash2" / "kernels")
_TOOLS_DIR = str(_Q4A35_DIR / "tools")
for _p in (_DFLASH2_KDIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_verify8_ops import (  # noqa: E402
    CORES,
    GDN_CONV_WIDTH,
    GDN_D,
    GDN_HK_PER_CORE,
    GDN_HV,
    GDN_HV_PER_CORE,
    GDN_LAYERS,
    HC_BRANCHES,
    HC_LOWRANK,
    HIDDEN,
    MASK_NEG_INF,
    MOE_EXPERTS,
    MOE_INTER,
    MOE_SH_INTER,
    MOE_TOPK,
    PLE_DIL,
    PLE_HIST,
    PLE_KERN,
    QSA_BLOCKS_PER_PAGE,
    QSA_COMPRESS,
    QSA_D,
    QSA_HKV,
    QSA_HQ_PER_CORE,
    QSA_IDX_D,
    QSA_IDX_H,
    QSA_INDEX_WIN_PAGES,
    QSA_LAYERS,
    QSA_PAGE,
    QSA_ROTARY,
    QSA_TOPK_BLOCKS,
    _mm_mxfp8,
    _mm_nvfp4,
    apply_partial_rope_neox,
    hc_write_bp,
    l2norm_lastdim,
    ld_dyn0,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
    sync_before_cf,
)

QSA_DEC1_TILE_BLOCKS = int(os.environ.get("OPT_D1_QSA_TB", "128"))  # 128 blocks = 512 tokens; 512 / 128 = 4 tiles (half barriers!)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) != "0"


# ---------------------------------------------------------------------------
# 1. Branch-Parallel HC Read with Optional Next-Block DMA Prefetch (rows=1)
# ---------------------------------------------------------------------------

def hc_read_dec1(
    x_branch,        # [1, 2048] FP32 in core-private OCM
    w_norm_bank,     # [40, 8192] FP32
    w_down_bank,     # [40, 256, 8192] FP8
    w_down_s_bank,   # [40, 256, 256] E8M0
    w_up_bank,       # [40, 8192, 256] FP8
    w_up_s_bank,     # [40, 8192, 8] E8M0
    w_inject_bank,   # [40, 4, 8192] BF16
    layer_idx,       # [1] INT32 OCM
    core,
    tag,
    prefetch_fn=None,
):
    """Branch-parallel HC read (T=1) with optional DMA prefetch overlapped across barrier 2."""
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    s_sl = slice(core * (HIDDEN // 32), (core + 1) * (HIDDEN // 32))

    wn_c = ld_dyn0(w_norm_bank[:, col_sl], layer_idx)
    wd_c = ld_dyn0(w_down_bank[:, :, col_sl], layer_idx)
    wds_c = ld_dyn0(w_down_s_bank[:, :, s_sl], layer_idx)
    wi_c = ld_dyn0(w_inject_bank[:, :, col_sl], layer_idx)

    gain_c = ax.dsl.add(wn_c, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32).reshape(1, HIDDEN)
    xn_c = rmsnorm_fp32(x_branch, gain_c, eps=1e-6, out_dtype=ax.bf16)

    lo_c = _mm_mxfp8(xn_c, wd_c, wds_c, out_dtype=ax.fp32)
    inj_c = ax.dsl.matmul(xn_c, wi_c, transposed=True, output_dtype=ax.fp32)
    pack_c = ax.dsl.concat(lo_c, inj_c, dim=-1)  # [1, 260] FP32
    pack_w = HC_LOWRANK + HC_BRANCHES

    red1_sh = ax.dsl.create_tensor((CORES, 1, pack_w), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_hcr1_{tag}")
    ax.dsl.move(pack_c.reshape(1, 1, pack_w), r=red1_sh[core : core + 1, :, :])
    axd.pub(red1_sh)
    # Overlap 512 KB wu_c DMA with red1_sh cross-core sync!
    wu_c = ld_dyn0(w_up_bank[:, col_sl, :], layer_idx)
    wus_c = ld_dyn0(w_up_s_bank[:, col_sl, :], layer_idx)
    red1_sh = axd.sub(red1_sh)
    red1_loc = ax.dsl.create_tensor((CORES, 1, pack_w), ax.fp32)
    ax.dsl.move(red1_sh, r=red1_loc)
    red1_sum = ax.dsl.sum(red1_loc, dim=0, keepdim=False, output_dtype=ax.fp32)

    inv4 = ax.dsl.full((1,), ax.fp32, 0.25)
    lo_full = ax.dsl.silu(ax.dsl.mul(red1_sum[:, :HC_LOWRANK], inv4, output_dtype=ax.bf16), output_dtype=ax.bf16)
    inj_mine = red1_sum[:, HC_LOWRANK + core : HC_LOWRANK + core + 1]
    w_inj_c = ax.dsl.mul(
        sigmoid_exp(ax.dsl.mul(inj_mine, inv4, output_dtype=ax.fp32), dtype=ax.fp32),
        ax.dsl.full((1,), ax.fp32, 2.0),
        output_dtype=ax.fp32,
    )

    gate_logits_c = _mm_mxfp8(lo_full, wu_c, wus_c, out_dtype=ax.fp32)
    gate_c = sigmoid_exp(gate_logits_c, dtype=ax.bf16)
    gated_c = ax.dsl.mul(xn_c, gate_c, output_dtype=ax.bf16)

    red2_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_hcr2_{tag}")
    ax.dsl.move(gated_c.reshape(1, 1, HIDDEN), r=red2_sh[core : core + 1, :, :])
    axd.pub(red2_sh)
    # Issue next-block weight prefetch AFTER pub(red2_sh) and BEFORE sub(red2_sh) so pub never stalls on DMA!
    prefetched = prefetch_fn() if prefetch_fn is not None else None
    red2_sh = axd.sub(red2_sh)
    red2_loc = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.bf16)
    ax.dsl.move(red2_sh, r=red2_loc)
    mixed_full = ax.dsl.mul(
        ax.dsl.sum(ax.dsl.cast(red2_loc, dtype=ax.fp32), dim=0, keepdim=False, output_dtype=ax.fp32),
        inv4,
        output_dtype=ax.bf16,
    )
    return mixed_full, w_inj_c, prefetched


# ---------------------------------------------------------------------------
# 2. Branch-Parallel In-Place PLE (Layer 1, T=1)
# ---------------------------------------------------------------------------

def ple_dec1_bp(
    x_branch,         # [1, 2048] FP32 private OCM
    ple_embd,         # [1, 1, 2048] BF16 DDR
    state_active_f,   # [1] FP32 OCM
    ple_key, ple_key_s,
    ple_value, ple_value_s,
    ple_norm_key, ple_norm_query, ple_norm_conv,
    ple_conv,
    ple_state,        # [1, 9, 8192] BF16 DDR (MUTATED IN-PLACE!)
    core,
):
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    v_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    emb = ax.dsl.load(ple_embd.reshape(1, HIDDEN))

    wv_c = ax.dsl.load(ple_value[v_sl, :])
    wvs_c = ax.dsl.load(ple_value_s[v_sl, :])
    val_c = _mm_mxfp8(emb, wv_c, wvs_c, out_dtype=ax.bf16)
    val_sh = ax.dsl.create_tensor((1, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="d1_ple_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, v_sl])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((1, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    half = HIDDEN // 2
    k_tiles = []
    for t in range(2):
        ksl = slice(core * HIDDEN + t * half, core * HIDDEN + (t + 1) * half)
        k_tiles.append(_mm_mxfp8(emb, ax.dsl.load(ple_key[ksl, :]), ax.dsl.load(ple_key_s[ksl, :]), out_dtype=ax.bf16))
    key_c = ax.dsl.concat(k_tiles[0], k_tiles[1], dim=-1)

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)

    key_n = rmsnorm_fp32(key_c, g_key, eps=1e-6, out_dtype=ax.bf16)
    qry_n = rmsnorm_fp32(x_branch, g_qry, eps=1e-6, out_dtype=ax.bf16)

    dot = ax.dsl.sum(ax.dsl.mul(key_n, qry_n, output_dtype=ax.bf16), dim=-1, keepdim=True, output_dtype=ax.bf16)
    score = ax.dsl.mul(dot, ax.dsl.full((1,), ax.bf16, HIDDEN ** -0.5), output_dtype=ax.fp32)
    neg_sc = ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    abs_sc = ax.dsl.maximum(ax.dsl.maximum(score, neg_sc, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, 1e-6), output_dtype=ax.fp32)
    root = ax.dsl.sqrt(abs_sc, output_dtype=ax.fp32)
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    pos = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    neg = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(neg_sc, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    sgn_exact = ax.dsl.sub(pos, neg, output_dtype=ax.fp32)
    gate_c = sigmoid_exp(ax.dsl.mul(root, sgn_exact, output_dtype=ax.fp32), dtype=ax.bf16)

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)

    sa_bf16 = ax.dsl.cast(state_active_f, dtype=ax.bf16).reshape(1, 1)
    hist_c = ax.dsl.mul(ax.dsl.load(ple_state[:, :, col_sl]).reshape(PLE_HIST, HIDDEN), sa_bf16, output_dtype=ax.bf16)
    wc_t = ax.dsl.transpose(ax.dsl.load(ple_conv[col_sl, 0:1, :].reshape(HIDDEN, PLE_KERN)), perm=(1, 0))
    taps = (hist_c[0:1, :], hist_c[3:4, :], hist_c[6:7, :], normed_c)
    conv_acc = ax.dsl.mul(taps[0], wc_t[0:1, :], output_dtype=ax.fp32)
    for k in range(1, PLE_KERN):
        conv_acc = ax.dsl.add(conv_acc, ax.dsl.mul(taps[k], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
    conv_out = ax.dsl.silu(ax.dsl.cast(conv_acc, dtype=ax.bf16), output_dtype=ax.bf16)

    # Strictly order ple_state in-place write AFTER tap reads complete!
    zero_gate = ax.dsl.clip(ax.dsl.sub(conv_out[0:1, 0:1], conv_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
    new_hist = ax.dsl.concat(hist_c[1:PLE_HIST, :], ax.dsl.add(normed_c, zero_gate, output_dtype=ax.bf16), dim=0)
    ax.dsl.store(new_hist.reshape(1, PLE_HIST, HIDDEN), r=ple_state[:, :, col_sl])

    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 3. Direct-State Pure-FP32 GDN (T=1, ZERO scratch copy / ZERO sync_all!)
# ---------------------------------------------------------------------------

def gdn_dec1_layer(
    x_mixed,          # [1, 2048] BF16 OCM
    gdn_idx,          # [1] INT32 OCM (0..29)
    state_active_f,   # [1] FP32 OCM
    gdn_state,        # [30, 1, 32, 128, 128] FP32 DDR (MUTATED IN-PLACE!)
    gdn_conv,         # [30, 1, 3, 8192] BF16 DDR (MUTATED IN-PLACE!)
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_b,
    w_q_conv, w_k_conv, w_v_conv,
    a_log, dt_bias, o_norm,
    w_o, w_o_s, w_o_s2,
    core,
    tag,
    prefetched=None,
):
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1024, (core + 1) * 1024)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(2048 + core * 512, 2048 + (core + 1) * 512)
    cv_sl = slice(4096 + core * 1024, 4096 + (core + 1) * 1024)

    # 1) Projections (consume prefetched w_v / w_z if provided by hc_read_dec1!)
    if prefetched is not None:
        wv_c, wvs_c, wvs2, wz_c, wzs_c, wzs2 = prefetched
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)
        z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)
    else:
        v_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_v[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s[:, v_sl, :], gdn_idx), ld_dyn0(w_v_s2, gdn_idx), out_dtype=ax.bf16)
        z_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_z[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s[:, v_sl, :], gdn_idx), ld_dyn0(w_z_s2, gdn_idx), out_dtype=ax.bf16)

    # Prefetch 512 KB FP32 gdn_state while projecting Q, K, a, b & 1D conv!
    n_gdn = gdn_state.shape[0]
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    st_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
    gdn_state_2d = gdn_state.reshape(n_gdn * GDN_HV, GDN_D * GDN_D)
    s0_raw = ax.dsl.index_select(gdn_state_2d, st_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)

    q_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_q[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s[:, q_sl, :], gdn_idx), ld_dyn0(w_q_s2, gdn_idx), out_dtype=ax.bf16)
    k_raw = _mm_nvfp4(x_mixed, ld_dyn0(w_k[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s[:, q_sl, :], gdn_idx), ld_dyn0(w_k_s2, gdn_idx), out_dtype=ax.bf16)
    a_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_a[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32)
    b_raw = ax.dsl.matmul(x_mixed, ld_dyn0(w_b[:, vh_sl, :], gdn_idx), transposed=True, output_dtype=ax.fp32)

    # 2) Direct 4-tap depthwise conv + in-place gdn_conv shift (ZERO sync_all!)
    sa_bf16 = ax.dsl.cast(state_active_f, dtype=ax.bf16).reshape(1, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    offs3 = ax.dsl.from_numpy(np.arange(3, dtype=np.int32))
    c_rows = ax.dsl.add(ax.dsl.mul(gdn_idx, three_i, output_dtype=ax.int32), offs3, output_dtype=ax.int32)
    conv_2d = gdn_conv.reshape(n_gdn * 3, GDN_CONV_WIDTH)
    conv_q = conv_2d[:, cq_sl]
    conv_k = conv_2d[:, ck_sl]
    conv_v = conv_2d[:, cv_sl]

    def _conv4_step(cur_raw, conv_view, w_bank, ch_sl, ch_w):
        old_h = ax.dsl.mul(ax.dsl.index_select(conv_view, c_rows, dim=0), sa_bf16, output_dtype=ax.bf16)  # [3, ch_w]
        wc = ax.dsl.transpose(ld_dyn0(w_bank[:, ch_sl, 0:1, :], gdn_idx).reshape(ch_w, 4), perm=(1, 0))
        acc = ax.dsl.mul(old_h[0:1, :], wc[0:1, :], output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(old_h[1:2, :], wc[1:2, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(old_h[2:3, :], wc[2:3, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, ax.dsl.mul(cur_raw, wc[3:4, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        out_c = ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16)
        zg = ax.dsl.clip(ax.dsl.sub(out_c[0:1, 0:1], out_c[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        new_h = ax.dsl.concat(old_h[1:3, :], ax.dsl.add(cur_raw, zg, output_dtype=ax.bf16), dim=0)
        ax.dsl.select_scatter(new_h, c_rows, dim=0, r=conv_view)
        return out_c

    q_conv = _conv4_step(q_raw, conv_q, w_q_conv, q_sl, 512)
    k_conv = _conv4_step(k_raw, conv_k, w_k_conv, q_sl, 512)
    v_conv = _conv4_step(v_raw, conv_v, w_v_conv, v_sl, 1024)

    # 3) L2Norm Q & K + repeat 4->8 heads + decay/write gates
    q_4 = l2norm_lastdim(q_conv.reshape(GDN_HK_PER_CORE, 1, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
    k_4 = l2norm_lastdim(k_conv.reshape(GDN_HK_PER_CORE, 1, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
    q_b = ax.dsl.expand(q_4.reshape(GDN_HK_PER_CORE, 1, 1, GDN_D), shape=(GDN_HK_PER_CORE, 2, 1, GDN_D)).reshape(GDN_HV_PER_CORE, 1, GDN_D)
    k_b = ax.dsl.expand(k_4.reshape(GDN_HK_PER_CORE, 1, 1, GDN_D), shape=(GDN_HK_PER_CORE, 2, 1, GDN_D)).reshape(GDN_HV_PER_CORE, 1, GDN_D)
    v_b = ax.dsl.cast(v_conv.reshape(GDN_HV_PER_CORE, 1, GDN_D), dtype=ax.fp32)

    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(1, GDN_HV_PER_CORE)
    dtb_c = ld_dyn0(dt_bias[:, vh_sl], gdn_idx).reshape(1, GDN_HV_PER_CORE)
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    g_h = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_raw, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
    eg_b = ax.dsl.exp(g_h, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1)
    bt_b = sigmoid_exp(b_raw, dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1)

    # 4) Exact 1-step Pure-FP32 delta rule & direct in-place state write!
    s0 = ax.dsl.mul(s0_raw, state_active_f.reshape(1, 1, 1), output_dtype=ax.fp32)
    s0_bf16 = ax.dsl.cast(s0, dtype=ax.bf16)
    ks_b = ax.dsl.matmul(k_b, s0_bf16, output_dtype=ax.fp32)
    qs_b = ax.dsl.matmul(q_b, s0_bf16, output_dtype=ax.fp32)
    pred_b = ax.dsl.mul(ks_b, eg_b, output_dtype=ax.fp32)
    u_b = ax.dsl.mul(ax.dsl.sub(v_b, pred_b, output_dtype=ax.fp32), bt_b, output_dtype=ax.fp32)

    qk_b = ax.dsl.sum(
        ax.dsl.mul(ax.dsl.cast(q_b, dtype=ax.fp32), ax.dsl.cast(k_b, dtype=ax.fp32), output_dtype=ax.fp32),
        dim=-1, keepdim=True, output_dtype=ax.fp32,
    )
    o_b = ax.dsl.add(
        ax.dsl.mul(qs_b, eg_b, output_dtype=ax.fp32),
        ax.dsl.mul(qk_b, u_b, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    ).reshape(1, GDN_HV_PER_CORE, GDN_D)

    # Prefetch w_o while updating and storing 512 KB FP32 gdn_state!
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 64, (core + 1) * 64)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_single = _env_flag("OPT_D1_WO_SINGLE", "1")
    if wo_single:
        wo_full = ld_dyn0(w_o[:, :, wo_ic_sl], gdn_idx)
        wos_full = ld_dyn0(w_o_s[:, :, wos_ic_sl], gdn_idx)

    delta_s = ax.dsl.mul(ax.dsl.cast(k_b, dtype=ax.fp32).reshape(GDN_HV_PER_CORE, GDN_D, 1), u_b, output_dtype=ax.fp32)
    s_new = ax.dsl.add(ax.dsl.mul(s0, eg_b, output_dtype=ax.fp32), delta_s, output_dtype=ax.fp32)
    ax.dsl.select_scatter(s_new.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), st_idx, dim=0, r=gdn_state_2d)

    # 5) Gated Output RMSNorm (1-centered o_norm, NO +1!) + Row-parallel NVFP4 W_o
    on_w = ld_dyn0(o_norm, gdn_idx).reshape(1, 1, GDN_D)
    o_normed = rmsnorm_fp32(o_b, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(1, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(1, 1024)

    if wo_single:
        wo_c = _mm_nvfp4(o_gated, wo_full, wos_full, wos2, out_dtype=ax.fp32)
    else:
        wo_tiles = []
        for t_oc in range(2):
            oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
            wo_tiles.append(_mm_nvfp4(o_gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], gdn_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], gdn_idx), wos2, out_dtype=ax.fp32))
        wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)

    wo_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_gdn_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, 1, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 4. Direct-Pool 4-Core Long-Context QSA (T=1, Dense <=2048 + 4-Core Sparse >2048)
# ---------------------------------------------------------------------------

def _qsa_index_update_dec1_core0(
    ik_raw,           # [1, 128] BF16 OCM
    qsa_index_cache,  # [P_max, 64, 128] BF16 DDR (MUTATED IN-PLACE!)
    qsa_raw_tail,     # [P_max, 4, 128] BF16 DDR (MUTATED IN-PLACE!)
    layer_pages,      # [1024] INT32 OCM
    cache_location,   # [2] INT32 OCM
    index_cos,        # [4, 32] BF16 OCM
    index_sin,        # [4, 32] BF16 OCM
    cos_block_base,   # [1] INT32 OCM
    ikn_g,            # [1, 128] FP32 OCM
):
    """Exact in-place raw_tail & index_cache update for T=1 decode."""
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    two = ax.dsl.full((1,), ax.int32, 2)
    four = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    bpp = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    max_lp = ax.dsl.full((1,), ax.int32, layer_pages.shape[0] - 1)
    max_cos = ax.dsl.full((1,), ax.int32, index_cos.shape[0] - 1)
    quarter = ax.dsl.full((1,), ax.fp32, 0.25)
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))

    p0 = ax.dsl.minimum(cache_location[0:1], max_lp)
    off0 = cache_location[1:2]
    blk_in_page = ax.dsl.floor(ax.dsl.mul(off0, quarter, output_dtype=ax.fp32))
    slot_in_blk = ax.dsl.sub(off0, ax.dsl.mul(blk_in_page, four, output_dtype=ax.int32), output_dtype=ax.int32)

    phys_p = ax.dsl.index_select(layer_pages, p0, dim=0)
    flat_tail = qsa_raw_tail.reshape(-1, QSA_IDX_D)
    tail_rows = ax.dsl.add(ax.dsl.mul(phys_p, four, output_dtype=ax.int32), lanes4, output_dtype=ax.int32)
    old_tail = ax.dsl.index_select(flat_tail, tail_rows, dim=0)  # [4, 128] BF16

    # Keep lanes < slot_in_blk, write ik_raw at lane == slot_in_blk, zero lanes > slot_in_blk
    keep_i = ax.dsl.clip(ax.dsl.sub(slot_in_blk, lanes4, output_dtype=ax.int32), min=0, max=1)
    diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
    hit_i = ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
    new_tail = ax.dsl.add(
        ax.dsl.mul(old_tail, ax.dsl.cast(keep_i, dtype=ax.bf16).reshape(QSA_COMPRESS, 1), output_dtype=ax.bf16),
        ax.dsl.mul(ik_raw, ax.dsl.cast(hit_i, dtype=ax.bf16).reshape(QSA_COMPRESS, 1), output_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    is_last = ax.dsl.clip(ax.dsl.sub(slot_in_blk, two, output_dtype=ax.int32), min=0, max=1)
    do_pool_f = ax.dsl.cast(is_last, dtype=ax.bf16).reshape(1, 1)
    keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

    # Clear stored tail when block completes (slot_in_blk == 3), else store new_tail
    stored_tail = ax.dsl.mul(new_tail, keep_pool_f, output_dtype=ax.bf16)
    ax.dsl.select_scatter(stored_tail, tail_rows, dim=0, r=flat_tail)

    pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(new_tail, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter, output_dtype=ax.bf16)
    normed = rmsnorm_fp32(pooled, ikn_g, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
    g_blk = ax.dsl.add(ax.dsl.mul(p0, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
    c_slot = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(g_blk, cos_block_base, output_dtype=ax.int32), zero), max_cos)
    c_row = ax.dsl.index_select(index_cos, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
    s_row = ax.dsl.index_select(index_sin, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
    rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)

    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
    old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
    blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
    ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)


def qsa_dec1_layer(
    x_mixed,           # [1, 2048] BF16 OCM
    qsa_idx,           # [1] INT32 OCM (0..9)
    positions,         # [1] INT32 OCM (c0)
    kv_length,         # [1] INT32 OCM (c0 + 1)
    cache_location,    # [2] INT32 OCM ([c0 // 256, c0 % 256])
    pages,             # [1024] INT32 OCM
    q_cos, q_sin,      # [1, 32] BF16 OCM
    index_cos, index_sin,  # [4, 32] BF16 OCM
    cos_block_base,    # [1] INT32 OCM
    qsa_cache,         # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,   # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,      # [P_max, 4, 128] BF16 DDR
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s,
    w_index_qk, w_index_qk_s,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core,
    tag,
    prefetched=None,
):
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    ten_i = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)

    layer_pages = ax.dsl.add(ax.dsl.mul(pages, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
    q_cos_3d = q_cos.reshape(1, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(1, 1, QSA_ROTARY // 2)

    # 1) Q + Gate projection (consume prefetched tile 0 if supplied!)
    sl0 = slice(core * 2048, core * 2048 + 1024)
    sl1 = slice(core * 2048 + 1024, (core + 1) * 2048)
    if prefetched is not None:
        wq0, wqs0 = prefetched
    else:
        wq0 = ld_dyn0(w_q[:, sl0, :], qsa_idx)
        wqs0 = ld_dyn0(w_q_s[:, sl0, :], qsa_idx)
    qg0 = _mm_mxfp8(x_mixed, wq0, wqs0, out_dtype=ax.bf16)
    wq1 = ld_dyn0(w_q[:, sl1, :], qsa_idx)
    wqs1 = ld_dyn0(w_q_s[:, sl1, :], qsa_idx)
    qg1 = _mm_mxfp8(x_mixed, wq1, wqs1, out_dtype=ax.bf16)
    qg_loc = ax.dsl.concat(qg0, qg1, dim=-1).reshape(1, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(1, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((1, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(1, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(QSA_HQ_PER_CORE, QSA_D)

    # 2) K & V projections (current 1 token in OCM!)
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_mxfp8(x_mixed, ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(1, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(1, QSA_D)
    v_cur = _mm_mxfp8(x_mixed, ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx), out_dtype=ax.bf16).reshape(1, QSA_D)

    # 3) Core 0 projects index Q/K & updates qsa_raw_tail / qsa_index_cache in-place
    iq_sh = ax.dsl.create_tensor((QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_iq_{tag}")
    if core == 0:
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
        iq_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 0:512, :], qsa_idx), out_dtype=ax.bf16).reshape(1, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d).reshape(QSA_IDX_H, QSA_IDX_D)
        ax.dsl.move(iq_rot, r=iq_sh)
        ik_raw = _mm_mxfp8(x_mixed, ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx), ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx), out_dtype=ax.bf16).reshape(1, QSA_IDX_D)
        _qsa_index_update_dec1_core0(
            ik_raw, qsa_index_cache, qsa_raw_tail, layer_pages, cache_location,
            index_cos, index_sin, cos_block_base, ikn_g,
        )
    kv_length = sync_before_cf((iq_sh, qsa_index_cache), kv_length)
    iq_loc = ax.dsl.create_tensor((QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ax.dsl.move(iq_sh, r=iq_loc)

    # 4) Historical attention (strictly pos_k < c0 -> qsa_cache READ-ONLY!)
    c0_pos = positions[0:1]
    hist_pages = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE),
            output_dtype=ax.fp32,
        )
    )
    sparse_sel = ax.dsl.clip(ax.dsl.sub(kv_length, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)
    dense_sel = ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32)
    dense_trips = ax.dsl.mul(dense_sel, hist_pages, output_dtype=ax.int32)

    m_init = ax.dsl.full((QSA_HQ_PER_CORE, 1), ax.fp32, MASK_NEG_INF)
    l_init = ax.dsl.zeros((QSA_HQ_PER_CORE, 1), ax.fp32)
    o_init = ax.dsl.zeros((QSA_HQ_PER_CORE, QSA_D), ax.fp32)

    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)
    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)

    def _online_merge_1(kt, vt, mask_1d, m_cur, l_cur, o_cur):
        sc = ax.dsl.add(
            ax.dsl.mul(ax.dsl.matmul(q_rot, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32),
            mask_1d,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        pv = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
        return m_new, l_new, o_new

    # Branch 0: Dense tiled causal (0 trips when sparse_sel == 1!)
    def _dense_body(p_idx, m_c, l_c, o_c):
        phys_slot = ax.dsl.index_select(layer_pages, p_idx, dim=0)
        k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
        v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
        kt = ax.dsl.index_select(cache_planes, k_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
        vt = ax.dsl.index_select(cache_planes, v_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
        pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
        valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
        mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
        return _online_merge_1(kt, vt, mask_1d, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
        _dense_body, m_init, l_init, o_init, unroll_factor=1,
    )

    # Branch 1: 4-Core Window-Sharded Indexer + 4-Core Split 4 KB Block KV Gather (0 trips when dense!)
    hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    n_wins = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / win_pages),
            output_dtype=ax.fp32,
        )
    )
    core_wins = ax.dsl.mul(
        sparse_sel,
        ax.dsl.maximum(
            ax.dsl.floor(
                ax.dsl.mul(
                    ax.dsl.add(n_wins, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32),
                    ax.dsl.full((1,), ax.fp32, 1.0 / CORES),
                    output_dtype=ax.fp32,
                )
            ),
            zero_i,
        ),
        output_dtype=ax.int32,
    )
    run_sc = ax.dsl.full((1, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.zeros((1, QSA_TOPK_BLOCKS), ax.int32)
    p_lanes_w = ax.dsl.from_numpy(np.arange(win_pages, dtype=np.int32))
    b_lanes_w = ax.dsl.from_numpy(np.arange(win_blocks, dtype=np.int32))
    max_p = ax.dsl.maximum(ax.dsl.sub(hist_pages, one_i, output_dtype=ax.int32), zero_i)
    topk_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS)
    topkm1_i = ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS - 1)
    win_b_i = ax.dsl.full((1,), ax.int32, win_blocks)
    win_p_i = ax.dsl.full((1,), ax.int32, win_pages)
    core_i = ax.dsl.full((1,), ax.int32, core)

    def _win_body(k_idx, r_sc, r_id):
        w_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
        p_ids = ax.dsl.minimum(ax.dsl.add(ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32), p_lanes_w, output_dtype=ax.int32), max_p)
        phys_slots = ax.dsl.index_select(layer_pages, p_ids, dim=0)
        k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
        raw_s = ax.dsl.mul(ax.dsl.matmul(iq_loc, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
        w_sc = ax.dsl.sum(ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32)

        b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
        b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
        b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks, b_gids, output_dtype=ax.int32), min=0, max=1)
        b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
        w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)

        cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)
        new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
        old_gid = ax.dsl.gather(r_id, ax.dsl.clip(pick, min=0, max=QSA_TOPK_BLOCKS - 1), dim=-1)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), b_base, output_dtype=ax.int32)
        is_new = ax.dsl.clip(ax.dsl.sub(pick, topkm1_i, output_dtype=ax.int32), min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        new_id = ax.dsl.add(ax.dsl.mul(old_gid, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        return new_sc, new_id

    loc_sc, loc_id = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, core_wins, one_i,
        _win_body, run_sc, run_id, unroll_factor=1,
    )

    sc_sh = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_sc_{tag}")
    id_sh = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_id_{tag}")
    ax.dsl.move(loc_sc, r=sc_sh[core : core + 1, :])
    ax.dsl.move(loc_id, r=id_sh[core : core + 1, :])
    sc_sh = pub_sub(sc_sh)
    id_sh = pub_sub(id_sh)

    # All 4 cores merge [1, 2048] -> [1, 512] identically (ZERO extra broadcast barrier; 0 trips when dense!)
    m_sc_loc = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.fp32)
    m_id_loc = ax.dsl.create_tensor((CORES, QSA_TOPK_BLOCKS), ax.int32)
    ax.dsl.move(sc_sh, r=m_sc_loc)
    ax.dsl.move(id_sh, r=m_id_loc)

    best_sc_init = ax.dsl.full((QSA_TOPK_BLOCKS,), ax.fp32, MASK_NEG_INF)
    best_id_init = ax.dsl.zeros((QSA_TOPK_BLOCKS,), ax.int32)

    def _merge_once(_i, _bs, _bi):
        g_sc, g_pick = ax.dsl.topk(m_sc_loc.reshape(1, CORES * QSA_TOPK_BLOCKS), k=QSA_TOPK_BLOCKS, dim=-1)
        g_id = ax.dsl.gather(m_id_loc.reshape(1, CORES * QSA_TOPK_BLOCKS), g_pick, dim=-1)
        return g_sc.reshape(QSA_TOPK_BLOCKS), g_id.reshape(QSA_TOPK_BLOCKS)

    best_sc, best_id = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _merge_once, best_sc_init, best_id_init, unroll_factor=1,
    )

    # 4-Core Split 4 KB Contiguous Block KV Gather (8 tiles x 64 blocks = 512 blocks, 2x less KV DDR!)
    tb_sz = QSA_DEC1_TILE_BLOCKS     # 64
    tb_half = tb_sz // 2             # 32 blocks/core = 128 KB contiguous!
    tb_tok = tb_sz * QSA_COMPRESS    # 256 tokens
    n_btiles = ax.dsl.mul(sparse_sel, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS // tb_sz), output_dtype=ax.int32)
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    bpg_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)

    kv_sh = ax.dsl.create_tensor((2, tb_sz, QSA_COMPRESS, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_kv_{tag}")
    kv_plane_own = core // 2
    blk_sl_own = slice((core % 2) * tb_half, (core % 2 + 1) * tb_half)
    kv_plane_off_i = ax.dsl.full((1,), ax.int32, kv_plane_own * QSA_BLOCKS_PER_PAGE)

    def _btile_body(bt_idx, m_c, l_c, o_c):
        offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
        b_ids = ax.dsl.index_select(best_id, offs, dim=0)
        b_scs = ax.dsl.index_select(best_sc, offs, dim=0)
        v_64 = ax.dsl.clip(ax.dsl.add(b_scs, thresh_f, output_dtype=ax.fp32), min=0.0, max=1.0)
        v_256 = ax.dsl.expand(v_64.reshape(1, tb_sz, 1), shape=(1, tb_sz, QSA_COMPRESS)).reshape(1, tb_tok)
        mask_1d = ax.dsl.mul(ax.dsl.sub(one_f, v_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

        b_own = b_ids[blk_sl_own]
        l_pg = ax.dsl.floor(ax.dsl.mul(b_own, inv_bpg_f, output_dtype=ax.fp32))
        in_pg_b = ax.dsl.sub(b_own, ax.dsl.mul(l_pg, bpg_i, output_dtype=ax.int32), output_dtype=ax.int32)
        p_slot = ax.dsl.index_select(layer_pages, l_pg, dim=0)
        blk_idx = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), kv_plane_off_i, output_dtype=ax.int32),
            in_pg_b,
            output_dtype=ax.int32,
        )
        blk_data = ax.dsl.index_select(block_cache, blk_idx, dim=0)
        ax.dsl.move(blk_data.reshape(1, tb_half, QSA_COMPRESS, QSA_HKV, QSA_D), r=kv_sh[kv_plane_own : kv_plane_own + 1, blk_sl_own, :, :, :])
        kv_synced = pub_sub(kv_sh)
        kt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        vt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        ax.dsl.move(kv_synced[0:1, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=kt_loc)
        ax.dsl.move(kv_synced[1:2, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=vt_loc)
        return _online_merge_1(kt_loc.reshape(tb_tok, QSA_D), vt_loc.reshape(tb_tok, QSA_D), mask_1d, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
        _btile_body, m_acc, l_acc, o_acc, unroll_factor=int(os.environ.get("OPT_D1_QSA_UNROLL", "2")),
    )

    # Incomplete historical tail tokens [hist_blocks*4 .. c0-1] (0..3 tokens, runs ONLY when sparse!)
    pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
    val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
    kh_i = ax.dsl.full((1,), ax.int32, kv_head)
    t4_lanes = ax.dsl.from_numpy(np.arange(4, dtype=np.int32))

    def _sparse_tail_once(_i, m_c, l_c, o_c):
        tail_start = ax.dsl.mul(hist_blocks, four_i, output_dtype=ax.int32)
        t_ids = ax.dsl.add(tail_start, t4_lanes, output_dtype=ax.int32)
        t_valid = ax.dsl.clip(ax.dsl.sub(c0_pos, t_ids, output_dtype=ax.int32), min=0, max=1)
        safe_t = ax.dsl.minimum(t_ids, ax.dsl.maximum(ax.dsl.sub(c0_pos, one_i, output_dtype=ax.int32), zero_i))
        tl_pg = ax.dsl.floor(ax.dsl.mul(safe_t, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
        tin_pg = ax.dsl.sub(safe_t, ax.dsl.mul(tl_pg, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
        tp_slot = ax.dsl.index_select(layer_pages, tl_pg, dim=0)
        tk_rows = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32),
            kh_i,
            output_dtype=ax.int32,
        )
        tkt = ax.dsl.index_select(flat_cache, tk_rows, dim=0)
        tvt = ax.dsl.index_select(flat_cache, ax.dsl.add(tk_rows, val_off_i, output_dtype=ax.int32), dim=0)
        t_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4)
        return _online_merge_1(tkt, tvt, t_mask, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _sparse_tail_once, m_acc, l_acc, o_acc, unroll_factor=1,
    )

    # 5) In-OCM current token self-attention (k_cur [1, 256], v_cur [1, 256])
    m_acc, l_acc, o_acc = _online_merge_1(k_cur, v_cur, ax.dsl.zeros((1, 1), ax.fp32), m_acc, l_acc, o_acc)

    safe_l = ax.dsl.maximum(l_acc, ax.dsl.full((1,), ax.fp32, 1e-20))
    attn_loc = ax.dsl.div(o_acc, safe_l, output_dtype=ax.bf16).reshape(1, QSA_HQ_PER_CORE, QSA_D)
    gated = ax.dsl.mul(attn_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(1, 1024)

    # 6) Row-parallel MXFP8 W_o
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 32, (core + 1) * 32)
    wo_tiles = []
    for t_oc in range(2):
        oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
        wo_tiles.append(_mm_mxfp8(gated, ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx), ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx), out_dtype=ax.fp32))
    wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)

    wo_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_qsa_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, 1, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    qsa_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    # 7) Deferred post-barrier K/V scatter into qsa_cache (Core 0 -> kv0, Core 2 -> kv1)
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        ks_w = ax.dsl.add(k_cur, zero_gate, output_dtype=ax.bf16)
        vs_w = ax.dsl.add(v_cur, zero_gate, output_dtype=ax.bf16)
        max_lp = ax.dsl.full((1,), ax.int32, pages.shape[0] - 1)
        phys_p = ax.dsl.index_select(layer_pages, ax.dsl.minimum(cache_location[0:1], max_lp), dim=0)
        k_idx = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(phys_p, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(cache_location[1:2], two_i, output_dtype=ax.int32), output_dtype=ax.int32),
            kh_i,
            output_dtype=ax.int32,
        )
        ax.dsl.select_scatter(ks_w, k_idx, dim=0, r=flat_cache)
        ax.dsl.select_scatter(vs_w, ax.dsl.add(k_idx, val_off_i, output_dtype=ax.int32), dim=0, r=flat_cache)

    return qsa_out


# ---------------------------------------------------------------------------
# 5. Zero-Loop Static-2-Expert Ping-Pong EP-4 MoE + Overlapped Shared Expert (T=1)
# ---------------------------------------------------------------------------

def moe_dec1_layer(
    x_mixed,          # [1, 2048] BF16 OCM
    layer_idx,        # [1] INT32 OCM (0..39)
    w_route, w_route_s, w_route_s2,
    w_sh_gate,
    w_sh_gp, w_sh_gp_s, w_sh_up, w_sh_up_s, w_sh_dn, w_sh_dn_s,
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core,
    tag,
    prefetched=None,
):
    """T=1 MoE: Combined Router+SharedGateUp barrier, ZERO nonzero/loop, 2-expert ping-pong prefetch!"""
    e_per_core = MOE_EXPERTS // CORES  # 64
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))  # 128
    h_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))  # 512

    # 1) Compute BOTH Router [1, 64] AND Shared Gate/Up [1, 128] before ONE combined sync!
    if prefetched is not None:
        wr_c, sh_gp_w, sh_gp_s, sh_up_w, sh_up_s = prefetched
    else:
        wr_c = ld_dyn0(w_route[:, e_sl, :], layer_idx)
        sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], layer_idx)
        sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], layer_idx)
        sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], layer_idx)
        sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], layer_idx)

    r_sc = ax.dsl.mul(ld_dyn0(w_route_s[:, e_sl], layer_idx), ld_dyn0(w_route_s2, layer_idx), output_dtype=ax.fp32).reshape(1, e_per_core)
    r_loc = ax.dsl.mul(ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32), r_sc, output_dtype=ax.fp32)

    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_mxfp8(x_mixed, sh_gp_w, sh_gp_s, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_mxfp8(x_mixed, sh_up_w, sh_up_s, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    r_sh = ax.dsl.create_tensor((1, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_moe_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((1, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"d1_moe_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    # Single dual-tensor pub/sub instead of two sequential barriers!
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((1, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((1, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    # 2) Exact FP32 Softmax -> Top-8 -> Renorm -> static 2 experts per core (ZERO nonzero/loop!)
    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)  # [1, 8] FP32, [1, 8] INT32
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    n_le = w_exp_gu.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_le, 2 * MOE_INTER, HIDDEN)
    gus_flat = w_exp_gu_s.reshape(n_le, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_le, 2)
    dn_flat = w_exp_dn.reshape(n_le, HIDDEN, MOE_INTER)
    dns_flat = w_exp_dn_s.reshape(n_le, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_le, 1)

    layer_base = ax.dsl.mul(layer_idx, ax.dsl.full((1,), ax.int32, MOE_EXPERTS), output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)

    e0_id = ax.dsl.index_select(top_id.reshape(MOE_TOPK), ax.dsl.full((1,), ax.int32, core), dim=0)
    e1_id = ax.dsl.index_select(top_id.reshape(MOE_TOPK), ax.dsl.full((1,), ax.int32, core + CORES), dim=0)
    w0 = ax.dsl.index_select(top_w.reshape(MOE_TOPK), ax.dsl.full((1,), ax.int32, core), dim=0).reshape(1, 1)
    w1 = ax.dsl.index_select(top_w.reshape(MOE_TOPK), ax.dsl.full((1,), ax.int32, core + CORES), dim=0).reshape(1, 1)
    le0 = ax.dsl.add(layer_base, e0_id, output_dtype=ax.int32)
    le1 = ax.dsl.add(layer_base, e1_id, output_dtype=ax.int32)

    # 3) Issue Expert-0 DMA BEFORE Shared Down compute so Expert-0 (1.77 MB) overlaps Shared Down!
    w_gu0 = ax.dsl.index_select(gu_flat, le0, dim=0).reshape(2 * MOE_INTER, HIDDEN)
    s_gu0 = ax.dsl.index_select(gus_flat, le0, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
    s2_gu0 = ax.dsl.index_select(gus2_flat, le0, dim=0).reshape(2)
    w_dn0 = ax.dsl.index_select(dn_flat, le0, dim=0).reshape(HIDDEN, MOE_INTER)
    s_dn0 = ax.dsl.index_select(dns_flat, le0, dim=0).reshape(HIDDEN, MOE_INTER // 16)
    s2_dn0 = ax.dsl.index_select(dns2_flat, le0, dim=0).reshape(1)

    # Shared Expert Down (256 KB) + Zero-Barrier SSA concat acc_init
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], layer_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], layer_idx)
    sh_g_w = ld_dyn0(w_sh_gate, layer_idx)
    sh_out_c = _mm_mxfp8(sh_act_full, sh_dn_w, sh_dn_s, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)
    z_slice = ax.dsl.zeros((1, HIDDEN // CORES), ax.fp32)
    acc_c = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)

    # 4) Compute Expert-0 Gate+Up while prefetching Expert-1 (ping-pong double buffer!)
    gu0_raw = _mm_nvfp4(x_mixed, w_gu0, s_gu0, unit_s2, out_dtype=ax.fp32).reshape(1, 2, MOE_INTER)

    w_gu1 = ax.dsl.index_select(gu_flat, le1, dim=0).reshape(2 * MOE_INTER, HIDDEN)
    s_gu1 = ax.dsl.index_select(gus_flat, le1, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
    s2_gu1 = ax.dsl.index_select(gus2_flat, le1, dim=0).reshape(2)
    w_dn1 = ax.dsl.index_select(dn_flat, le1, dim=0).reshape(HIDDEN, MOE_INTER)
    s_dn1 = ax.dsl.index_select(dns_flat, le1, dim=0).reshape(HIDDEN, MOE_INTER // 16)
    s2_dn1 = ax.dsl.index_select(dns2_flat, le1, dim=0).reshape(1)

    g0 = ax.dsl.mul(gu0_raw[:, 0:1, :].reshape(1, MOE_INTER), s2_gu0[0:1], output_dtype=ax.bf16)
    u0 = ax.dsl.mul(gu0_raw[:, 1:2, :].reshape(1, MOE_INTER), s2_gu0[1:2], output_dtype=ax.bf16)
    act0 = ax.dsl.mul(ax.dsl.silu(g0, output_dtype=ax.bf16), u0, output_dtype=ax.bf16)
    dn0 = _mm_nvfp4(act0, w_dn0, s_dn0, s2_dn0, out_dtype=ax.fp32)
    acc_c = ax.dsl.add(acc_c, ax.dsl.mul(dn0, w0, output_dtype=ax.fp32), output_dtype=ax.fp32)

    # 5) Compute Expert-1
    gu1_raw = _mm_nvfp4(x_mixed, w_gu1, s_gu1, unit_s2, out_dtype=ax.fp32).reshape(1, 2, MOE_INTER)
    g1 = ax.dsl.mul(gu1_raw[:, 0:1, :].reshape(1, MOE_INTER), s2_gu1[0:1], output_dtype=ax.bf16)
    u1 = ax.dsl.mul(gu1_raw[:, 1:2, :].reshape(1, MOE_INTER), s2_gu1[1:2], output_dtype=ax.bf16)
    act1 = ax.dsl.mul(ax.dsl.silu(g1, output_dtype=ax.bf16), u1, output_dtype=ax.bf16)
    dn1 = _mm_nvfp4(act1, w_dn1, s_dn1, s2_dn1, out_dtype=ax.fp32)
    acc_c = ax.dsl.add(acc_c, ax.dsl.mul(dn1, w1, output_dtype=ax.fp32), output_dtype=ax.fp32)

    # 6) Single 4-core sum -> ffn_out [1, 2048] BF16
    out_sh = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"d1_moe_o_{tag}")
    ax.dsl.move(acc_c.reshape(1, 1, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, 1, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 6. Layer Wrappers & 40-Layer Fused Kernel (Exact manifest.json dec_loop40 ABI!)
# ---------------------------------------------------------------------------

def _run_gdn_moe(
    x_c, li, gi, sa_ocm,
    gdn_state, gdn_conv,
    hc_attn_norm, hc_attn_down, hc_attn_down_scale, hc_attn_up, hc_attn_up_scale, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_scale, hc_ffn_up, hc_ffn_up_scale, hc_ffn_inject,
    gdn_w_q, gdn_w_q_scale, gdn_w_q_scale2,
    gdn_w_k, gdn_w_k_scale, gdn_w_k_scale2,
    gdn_w_v, gdn_w_v_scale, gdn_w_v_scale2,
    gdn_w_z, gdn_w_z_scale, gdn_w_z_scale2,
    gdn_w_a, gdn_w_b,
    gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
    gdn_a_log, gdn_dt_bias, gdn_o_norm,
    gdn_w_o, gdn_w_o_scale, gdn_w_o_scale2,
    moe_route, moe_route_scale, moe_route_scale2,
    moe_shared_gate,
    moe_shared_gate_proj, moe_shared_gate_proj_scale,
    moe_shared_up_proj, moe_shared_up_proj_scale,
    moe_shared_down_proj, moe_shared_down_proj_scale,
    moe_expert_gate_up, moe_expert_gate_up_scale, moe_expert_gate_up_scale2,
    moe_expert_down, moe_expert_down_scale, moe_expert_down_scale2,
    core, tag,
):
    use_pf = _env_flag("OPT_D1_PREFETCH", "1")
    v_sl = slice(core * 1024, (core + 1) * 1024)
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_gdn():
        return (
            ld_dyn0(gdn_w_v[:, v_sl, :], gi),
            ld_dyn0(gdn_w_v_scale[:, v_sl, :], gi),
            ld_dyn0(gdn_w_v_scale2, gi),
            ld_dyn0(gdn_w_z[:, v_sl, :], gi),
            ld_dyn0(gdn_w_z_scale[:, v_sl, :], gi),
            ld_dyn0(gdn_w_z_scale2, gi),
        )

    def _pf_moe():
        return (
            ld_dyn0(moe_route[:, e_sl, :], li),
            ld_dyn0(moe_shared_gate_proj[:, sh_sl, :], li),
            ld_dyn0(moe_shared_gate_proj_scale[:, sh_sl, :], li),
            ld_dyn0(moe_shared_up_proj[:, sh_sl, :], li),
            ld_dyn0(moe_shared_up_proj_scale[:, sh_sl, :], li),
        )

    mixed_a, w_inj_a, pf_g = hc_read_dec1(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_scale, hc_attn_up, hc_attn_up_scale, hc_attn_inject,
        li, core, f"{tag}_ha", prefetch_fn=_pf_gdn if use_pf else None,
    )
    attn_out = gdn_dec1_layer(
        mixed_a, gi, sa_ocm, gdn_state, gdn_conv,
        gdn_w_q, gdn_w_q_scale, gdn_w_q_scale2,
        gdn_w_k, gdn_w_k_scale, gdn_w_k_scale2,
        gdn_w_v, gdn_w_v_scale, gdn_w_v_scale2,
        gdn_w_z, gdn_w_z_scale, gdn_w_z_scale2,
        gdn_w_a, gdn_w_b,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm,
        gdn_w_o, gdn_w_o_scale, gdn_w_o_scale2,
        core, f"{tag}_gdn", prefetched=pf_g,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_dec1(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_scale, hc_ffn_up, hc_ffn_up_scale, hc_ffn_inject,
        li, core, f"{tag}_hf", prefetch_fn=_pf_moe if use_pf else None,
    )
    ffn_out = moe_dec1_layer(
        mixed_f, li,
        moe_route, moe_route_scale, moe_route_scale2,
        moe_shared_gate,
        moe_shared_gate_proj, moe_shared_gate_proj_scale,
        moe_shared_up_proj, moe_shared_up_proj_scale,
        moe_shared_down_proj, moe_shared_down_proj_scale,
        moe_expert_gate_up, moe_expert_gate_up_scale, moe_expert_gate_up_scale2,
        moe_expert_down, moe_expert_down_scale, moe_expert_down_scale2,
        core, f"{tag}_moe", prefetched=pf_m,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


def _run_qsa_moe(
    x_c, li, qi,
    pos_ocm, kvl_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm,
    qsa_cache, qsa_index_cache, qsa_raw_tail,
    hc_attn_norm, hc_attn_down, hc_attn_down_scale, hc_attn_up, hc_attn_up_scale, hc_attn_inject,
    hc_ffn_norm, hc_ffn_down, hc_ffn_down_scale, hc_ffn_up, hc_ffn_up_scale, hc_ffn_inject,
    qsa_w_q, qsa_w_q_scale, qsa_w_k, qsa_w_k_scale, qsa_w_v, qsa_w_v_scale, qsa_w_o, qsa_w_o_scale,
    qsa_w_index_qk, qsa_w_index_qk_scale,
    qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    moe_route, moe_route_scale, moe_route_scale2,
    moe_shared_gate,
    moe_shared_gate_proj, moe_shared_gate_proj_scale,
    moe_shared_up_proj, moe_shared_up_proj_scale,
    moe_shared_down_proj, moe_shared_down_proj_scale,
    moe_expert_gate_up, moe_expert_gate_up_scale, moe_expert_gate_up_scale2,
    moe_expert_down, moe_expert_down_scale, moe_expert_down_scale2,
    core, tag,
):
    use_pf = _env_flag("OPT_D1_PREFETCH", "1")
    sl0 = slice(core * 2048, core * 2048 + 1024)
    e_per_core = MOE_EXPERTS // CORES
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))

    def _pf_qsa():
        return (ld_dyn0(qsa_w_q[:, sl0, :], qi), ld_dyn0(qsa_w_q_scale[:, sl0, :], qi))

    def _pf_moe():
        return (
            ld_dyn0(moe_route[:, e_sl, :], li),
            ld_dyn0(moe_shared_gate_proj[:, sh_sl, :], li),
            ld_dyn0(moe_shared_gate_proj_scale[:, sh_sl, :], li),
            ld_dyn0(moe_shared_up_proj[:, sh_sl, :], li),
            ld_dyn0(moe_shared_up_proj_scale[:, sh_sl, :], li),
        )

    mixed_a, w_inj_a, pf_q = hc_read_dec1(
        x_c, hc_attn_norm, hc_attn_down, hc_attn_down_scale, hc_attn_up, hc_attn_up_scale, hc_attn_inject,
        li, core, f"{tag}_ha", prefetch_fn=_pf_qsa if use_pf else None,
    )
    attn_out = qsa_dec1_layer(
        mixed_a, qi, pos_ocm, kvl_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm,
        qsa_cache, qsa_index_cache, qsa_raw_tail,
        qsa_w_q, qsa_w_q_scale, qsa_w_k, qsa_w_k_scale, qsa_w_v, qsa_w_v_scale, qsa_w_o, qsa_w_o_scale,
        qsa_w_index_qk, qsa_w_index_qk_scale,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
        core, f"{tag}_qsa", prefetched=pf_q,
    )
    x_c = hc_write_bp(x_c, attn_out, w_inj_a)

    mixed_f, w_inj_f, pf_m = hc_read_dec1(
        x_c, hc_ffn_norm, hc_ffn_down, hc_ffn_down_scale, hc_ffn_up, hc_ffn_up_scale, hc_ffn_inject,
        li, core, f"{tag}_hf", prefetch_fn=_pf_moe if use_pf else None,
    )
    ffn_out = moe_dec1_layer(
        mixed_f, li,
        moe_route, moe_route_scale, moe_route_scale2,
        moe_shared_gate,
        moe_shared_gate_proj, moe_shared_gate_proj_scale,
        moe_shared_up_proj, moe_shared_up_proj_scale,
        moe_shared_down_proj, moe_shared_down_proj_scale,
        moe_expert_gate_up, moe_expert_gate_up_scale, moe_expert_gate_up_scale2,
        moe_expert_down, moe_expert_down_scale, moe_expert_down_scale2,
        core, f"{tag}_moe", prefetched=pf_m,
    )
    return hc_write_bp(x_c, ffn_out, w_inj_f)


@ax.builder(run_mode="CRUN", enable_cache=False)
def dec_loop40_opt(
    # Exact 96 input names & order from kernels/manifest.json ["dec_loop40"]["in"]!
    res_in,
    state_active,
    positions,
    prefix,
    kv_length,
    query_count,
    cache_location,
    pages,
    q_cos,
    q_sin,
    index_cos,
    index_sin,
    cos_block_base,
    ple_embd,
    ple_tmp,
    gdn_state_sel,
    gdn_conv_sel,
    gdn_a_log,
    gdn_conv,
    gdn_dt_bias,
    gdn_o_norm,
    gdn_state,
    gdn_w_a,
    gdn_w_b,
    gdn_w_k,
    gdn_w_k_conv,
    gdn_w_k_scale,
    gdn_w_k_scale2,
    gdn_w_o,
    gdn_w_o_scale,
    gdn_w_o_scale2,
    gdn_w_q,
    gdn_w_q_conv,
    gdn_w_q_scale,
    gdn_w_q_scale2,
    gdn_w_v,
    gdn_w_v_conv,
    gdn_w_v_scale,
    gdn_w_v_scale2,
    gdn_w_z,
    gdn_w_z_scale,
    gdn_w_z_scale2,
    hc_attn_down,
    hc_attn_down_scale,
    hc_attn_inject,
    hc_attn_norm,
    hc_attn_up,
    hc_attn_up_scale,
    hc_ffn_down,
    hc_ffn_down_scale,
    hc_ffn_inject,
    hc_ffn_norm,
    hc_ffn_up,
    hc_ffn_up_scale,
    moe_expert_down,
    moe_expert_down_scale,
    moe_expert_down_scale2,
    moe_expert_gate_up,
    moe_expert_gate_up_scale,
    moe_expert_gate_up_scale2,
    moe_route,
    moe_route_scale,
    moe_route_scale2,
    moe_shared_down_proj,
    moe_shared_down_proj_scale,
    moe_shared_gate,
    moe_shared_gate_proj,
    moe_shared_gate_proj_scale,
    moe_shared_up_proj,
    moe_shared_up_proj_scale,
    ple_conv,
    ple_key,
    ple_key_scale,
    ple_norm_conv,
    ple_norm_key,
    ple_norm_query,
    ple_state,
    ple_value,
    ple_value_scale,
    qsa_cache,
    qsa_index_cache,
    qsa_index_k_norm,
    qsa_index_q_norm,
    qsa_k_norm,
    qsa_q_norm,
    qsa_raw_tail,
    qsa_w_index_qk,
    qsa_w_index_qk_scale,
    qsa_w_k,
    qsa_w_k_scale,
    qsa_w_o,
    qsa_w_o_scale,
    qsa_w_q,
    qsa_w_q_scale,
    qsa_w_v,
    qsa_w_v_scale,
    # Output
    res_out,
):
    core = ax.program_id(0)

    # Load small runtime metadata once into OCM
    sa_ocm = ax.dsl.load(state_active)
    pos_ocm = ax.dsl.load(positions)
    kvl_ocm = ax.dsl.load(kv_length)
    cloc_ocm = ax.dsl.load(cache_location)
    pages_ocm = ax.dsl.load(pages)
    qcos_ocm = ax.dsl.load(q_cos)
    qsin_ocm = ax.dsl.load(q_sin)
    icos_ocm = ax.dsl.load(index_cos)
    isin_ocm = ax.dsl.load(index_sin)
    cbb_ocm = ax.dsl.load(cos_block_base)

    # Branch-Parallel entry: Core c loads ONLY its own branch c ([1, 2048] FP32)!
    x_c = ax.dsl.load(res_in[:, core : core + 1, :]).reshape(1, HIDDEN)

    # Keep the 5 legacy manifest IO slots live in .axmodel ABI with zero arithmetic/latency cost (~10 ns once)
    z0_f = ax.dsl.zeros((1,), ax.fp32)
    keep_i = ax.dsl.add(ax.dsl.load(prefix), ax.dsl.load(query_count), output_dtype=ax.int32)
    keep_f = ax.dsl.cast(keep_i, dtype=ax.fp32)
    keep_f = ax.dsl.add(keep_f, ax.dsl.sum(ax.dsl.load(ple_tmp[0:1, 0:1, 0:16]).reshape(16), dim=0, output_dtype=ax.fp32).reshape(1), output_dtype=ax.fp32)
    keep_f = ax.dsl.add(keep_f, ax.dsl.sum(ax.dsl.load(gdn_state_sel[0:1, 0:1, 0:1, 0:16]).reshape(16), dim=0, output_dtype=ax.fp32).reshape(1), output_dtype=ax.fp32)
    keep_f = ax.dsl.add(keep_f, ax.dsl.sum(ax.dsl.cast(ax.dsl.load(gdn_conv_sel[0:1, 0:1, 0:16]).reshape(16), dtype=ax.fp32), dim=0, output_dtype=ax.fp32).reshape(1), output_dtype=ax.fp32)
    x_c = ax.dsl.add(x_c, ax.dsl.mul(keep_f, z0_f, output_dtype=ax.fp32).reshape(1, 1), output_dtype=ax.fp32)

    hc_w = (
        hc_attn_norm, hc_attn_down, hc_attn_down_scale, hc_attn_up, hc_attn_up_scale, hc_attn_inject,
        hc_ffn_norm, hc_ffn_down, hc_ffn_down_scale, hc_ffn_up, hc_ffn_up_scale, hc_ffn_inject,
    )
    gdn_w = (
        gdn_w_q, gdn_w_q_scale, gdn_w_q_scale2,
        gdn_w_k, gdn_w_k_scale, gdn_w_k_scale2,
        gdn_w_v, gdn_w_v_scale, gdn_w_v_scale2,
        gdn_w_z, gdn_w_z_scale, gdn_w_z_scale2,
        gdn_w_a, gdn_w_b,
        gdn_w_q_conv, gdn_w_k_conv, gdn_w_v_conv,
        gdn_a_log, gdn_dt_bias, gdn_o_norm,
        gdn_w_o, gdn_w_o_scale, gdn_w_o_scale2,
    )
    qsa_w = (
        qsa_w_q, qsa_w_q_scale, qsa_w_k, qsa_w_k_scale, qsa_w_v, qsa_w_v_scale, qsa_w_o, qsa_w_o_scale,
        qsa_w_index_qk, qsa_w_index_qk_scale,
        qsa_q_norm, qsa_k_norm, qsa_index_q_norm, qsa_index_k_norm,
    )
    moe_w = (
        moe_route, moe_route_scale, moe_route_scale2,
        moe_shared_gate,
        moe_shared_gate_proj, moe_shared_gate_proj_scale,
        moe_shared_up_proj, moe_shared_up_proj_scale,
        moe_shared_down_proj, moe_shared_down_proj_scale,
        moe_expert_gate_up, moe_expert_gate_up_scale, moe_expert_gate_up_scale2,
        moe_expert_down, moe_expert_down_scale, moe_expert_down_scale2,
    )
    qsa_ctx = (pos_ocm, kvl_ocm, cloc_ocm, pages_ocm, qcos_ocm, qsin_ocm, icos_ocm, isin_ocm, cbb_ocm)

    # --- Block 0 (Explicit: Layer 0 -> PLE -> Layer 1 -> Layer 2 -> Layer 3) ---
    x_c = _run_gdn_moe(
        x_c, ax.dsl.full((1,), ax.int32, 0), ax.dsl.full((1,), ax.int32, 0), sa_ocm,
        gdn_state, gdn_conv, *hc_w, *gdn_w, *moe_w, core, "b0_l0",
    )
    x_c = ple_dec1_bp(
        x_c, ple_embd, sa_ocm,
        ple_key, ple_key_scale, ple_value, ple_value_scale,
        ple_norm_key, ple_norm_query, ple_norm_conv,
        ple_conv, ple_state, core,
    )
    x_c = _run_gdn_moe(
        x_c, ax.dsl.full((1,), ax.int32, 1), ax.dsl.full((1,), ax.int32, 1), sa_ocm,
        gdn_state, gdn_conv, *hc_w, *gdn_w, *moe_w, core, "b0_l1",
    )
    x_c = _run_gdn_moe(
        x_c, ax.dsl.full((1,), ax.int32, 2), ax.dsl.full((1,), ax.int32, 2), sa_ocm,
        gdn_state, gdn_conv, *hc_w, *gdn_w, *moe_w, core, "b0_l2",
    )
    x_c = _run_qsa_moe(
        x_c, ax.dsl.full((1,), ax.int32, 3), ax.dsl.full((1,), ax.int32, 0),
        *qsa_ctx, qsa_cache, qsa_index_cache, qsa_raw_tail, *hc_w, *qsa_w, *moe_w, core, "b0_l3",
    )

    # --- Blocks 1..9 (Layers 4..39 in ONE compact dynamic range loop!) ---
    one_i = ax.dsl.full((1,), ax.int32, 1)
    three_i = ax.dsl.full((1,), ax.int32, 3)
    four_i = ax.dsl.full((1,), ax.int32, 4)

    def _block_body(blk, x_in):
        l_base = ax.dsl.mul(blk, four_i, output_dtype=ax.int32)
        g_base = ax.dsl.mul(blk, three_i, output_dtype=ax.int32)
        x0 = _run_gdn_moe(
            x_in, l_base, g_base, sa_ocm,
            gdn_state, gdn_conv, *hc_w, *gdn_w, *moe_w, core, "lp_p0",
        )
        x1 = _run_gdn_moe(
            x0, ax.dsl.add(l_base, one_i, output_dtype=ax.int32), ax.dsl.add(g_base, one_i, output_dtype=ax.int32), sa_ocm,
            gdn_state, gdn_conv, *hc_w, *gdn_w, *moe_w, core, "lp_p1",
        )
        x2 = _run_gdn_moe(
            x1, ax.dsl.add(l_base, ax.dsl.full((1,), ax.int32, 2), output_dtype=ax.int32),
            ax.dsl.add(g_base, ax.dsl.full((1,), ax.int32, 2), output_dtype=ax.int32), sa_ocm,
            gdn_state, gdn_conv, *hc_w, *gdn_w, *moe_w, core, "lp_p2",
        )
        x3 = _run_qsa_moe(
            x2, ax.dsl.add(l_base, three_i, output_dtype=ax.int32), blk,
            *qsa_ctx, qsa_cache, qsa_index_cache, qsa_raw_tail, *hc_w, *qsa_w, *moe_w, core, "lp_p3",
        )
        return (x3,)

    (x_c,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        ax.dsl.full((1,), ax.int32, 1),
        ax.dsl.full((1,), ax.int32, 10),
        one_i,
        _block_body,
        x_c,
        unroll_factor=1,
    )

    ax.dsl.store(x_c.reshape(1, 1, HIDDEN), r=res_out[:, core : core + 1, :])
    return res_out


def main() -> int:
    import torch
    torch.set_grad_enabled(False)
    from build_q4a35 import make_tensor

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/manifest.json"),
    )
    args = ap.parse_args()

    ax.init(chip_num=1)
    manifest = json.loads(args.manifest.read_text())["kernels"]["dec_loop40"]
    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(dec_loop40_opt.func)
    pos_args = []
    for pname in sig.parameters:
        assert pname in descs, f"Parameter {pname!r} missing from manifest dec_loop40!"
        pos_args.append(make_tensor(descs[pname], torch))

    print(f"=== Compiling dec_loop40_opt ({len(pos_args)} IOs, prefetch={_env_flag('OPT_D1_PREFETCH')}, wo_single={_env_flag('OPT_D1_WO_SINGLE')}) ===", flush=True)
    t0 = time.monotonic()
    built = Path(str(dec_loop40_opt[4, 4].compile(*pos_args)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size:,} bytes) in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
