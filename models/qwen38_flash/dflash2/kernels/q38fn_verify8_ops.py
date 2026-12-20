"""4-core AX-DSL building blocks for Qwen3.8-Flash-Next (125B-A6B) Lossless Verify8 on AX8860P.

100% drop-in compatible with dense.bin, experts_seg0..2.bin, rope.bin, and qwen38_flash.cpp's
shared state pool (GST, GQ, GK, GV, PST, CACHE, INDEX, RAW, PAGES) — ZERO extra target weight CMM!

Architecture:
  H=2560, 4 HC branches (rank=320), 48 layers (36 GDN + 12 QSA, 12 blocks of 3 GDN + 1 QSA)
  GDN: Hk=16, Hv=48 (ratio 3), D=128 (Q/K=2048, V=6144), 3 separate conv states (GQ/GK/GV)
  QSA: Hq=24 (6/core), Hkv=2, D=256, RoPE=64, Indexer Hi=4 Di=128 top-512 blocks, 1024 pages/layer
  MoE: 512 experts, top-10, FFN=640, Shared FFN=640, 3 expert segments (4 blocks/seg)
  PLE: Layer 1, BF16 key/value, kern=4 dil=3 hist=9 [9, 4, 2560]
  DFlash2 Capture: completed zero-based layers [5, 15, 25, 35, 45], mean over 4 HC branches!
"""
from __future__ import annotations

import math
import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

T = 8
CORES = 4
HIDDEN = 2560
HIDDEN_PER_CORE = HIDDEN // CORES  # 640
HC_BRANCHES = 4
HC_LOWRANK = 320

GDN_LAYERS = 36
GDN_HK = 16
GDN_HV = 48
GDN_D = 128
GDN_HV_PER_CORE = GDN_HV // CORES  # 12
GDN_HK_PER_CORE = GDN_HK // CORES  # 4
GDN_GQA = GDN_HV // GDN_HK         # 3
GDN_Q_WIDTH = GDN_HK * GDN_D       # 2048
GDN_V_WIDTH = GDN_HV * GDN_D       # 6144
GDN_CONV_WIDTH = GDN_Q_WIDTH * 2 + GDN_V_WIDTH  # 10240

QSA_LAYERS = 12
QSA_PAGES_PER_LAYER = 1024
QSA_HQ = 24
QSA_HKV = 2
QSA_D = 256
QSA_HQ_PER_CORE = QSA_HQ // CORES  # 6
QSA_ROTARY = 64
QSA_IDX_H = 4
QSA_IDX_D = 128
QSA_COMPRESS = 4
QSA_TOPK_BLOCKS = 512
QSA_PAGE = 256
QSA_BLOCKS_PER_PAGE = QSA_PAGE // QSA_COMPRESS  # 64
QSA_INDEX_WIN_PAGES = 32
QSA_SPARSE_MAX_BLOCKS = 65536
QSA_SPARSE_MAX_UNIQ = 4096

MOE_EXPERTS = 512
MOE_TOPK = 10
MOE_INTER = 640
MOE_SH_INTER = 640

PLE_KERN = 4
PLE_DIL = 3
PLE_HIST = (PLE_KERN - 1) * PLE_DIL  # 9

MASK_NEG_INF = -1.0e30


# ---------------------------------------------------------------------------
# Safe AX-DSL Primitives
# ---------------------------------------------------------------------------

def sigmoid_exp(x, dtype=ax.fp32):
    """Explicit 1 / (1 + exp(-x)) avoiding ax.dsl.sigmoid lowering edge cases."""
    neg = ax.dsl.mul(ax.dsl.cast(x, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    e = ax.dsl.exp(neg, output_dtype=ax.fp32)
    one = ax.dsl.full((1,), ax.fp32, 1.0)
    return ax.dsl.div(one, ax.dsl.add(one, e, output_dtype=ax.fp32), output_dtype=dtype)


def ld_dyn0(bank, idx):
    """Load bank[idx] along axis 0, using index_select for >4 GiB or large-stride banks."""
    _, extent = bank.span(alignment=1)
    if extent >= (1 << 32) or (bank.bit_strides[0] // 8) >= (1 << 32):
        return ax.dsl.index_select(bank, idx, dim=0).reshape(*bank.shape[1:])
    return ax.dsl.dynamic_ld(bank, idx, dim=(0,), output_shape=(1, *bank.shape[1:])).reshape(*bank.shape[1:])


def pub_sub(t):
    axd.pub(t)
    return axd.sub(t)


def sync_before_cf(tensors, dep_scalar):
    """Force hardware cross-core pub/sub edges before entering range/if_op."""
    for t in tensors:
        axd.pub(t)
    subs = [axd.sub(t) for t in tensors]
    zero_i = ax.dsl.zeros((1,), ax.int32)
    acc = zero_i
    for t in subs:
        n_el = min(16, t.shape[-1])
        idx = (slice(0, 1),) * (len(t.shape) - 1) + (slice(0, n_el),)
        probe = ax.dsl.load(t[idx]) if t.memory_type == ax.MemoryType.DDR else t[idx]
        s = ax.dsl.sum(ax.dsl.cast(probe.reshape(n_el), dtype=ax.fp32), dim=0, output_dtype=ax.fp32).reshape(1)
        acc = ax.dsl.add(acc, ax.dsl.mul(ax.dsl.cast(s, dtype=ax.int32), zero_i, output_dtype=ax.int32), output_dtype=ax.int32)
    return ax.dsl.add(dep_scalar, acc, output_dtype=ax.int32)


def rmsnorm_fp32(x, gain_fp32, eps=1e-6, out_dtype=ax.bf16):
    dim = x.shape[-1]
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(
            ax.dsl.add(
                ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(dim)), output_dtype=ax.fp32),
                ax.dsl.full((1,), ax.fp32, eps),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    return ax.dsl.mul(ax.dsl.mul(xf, inv, output_dtype=ax.fp32), gain_fp32, output_dtype=out_dtype)


def l2norm_lastdim(x, eps=1e-6, scale=1.0, out_dtype=ax.bf16):
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(
        ax.dsl.sqrt(ax.dsl.add(sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )
    if scale != 1.0:
        inv = ax.dsl.mul(inv, ax.dsl.full((1,), ax.fp32, scale), output_dtype=ax.fp32)
    return ax.dsl.mul(xf, inv, output_dtype=out_dtype)


def apply_partial_rope_neox(x, cos_32, sin_32, rotary_dim=QSA_ROTARY):
    half = rotary_dim // 2
    x0 = ax.dsl.cast(x[:, :, :half], dtype=ax.fp32)
    x1 = ax.dsl.cast(x[:, :, half:rotary_dim], dtype=ax.fp32)
    c = ax.dsl.cast(cos_32, dtype=ax.fp32)
    s = ax.dsl.cast(sin_32, dtype=ax.fp32)
    r0 = ax.dsl.cast(ax.dsl.sub(ax.dsl.mul(x0, c, output_dtype=ax.fp32), ax.dsl.mul(x1, s, output_dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
    r1 = ax.dsl.cast(ax.dsl.add(ax.dsl.mul(x1, c, output_dtype=ax.fp32), ax.dsl.mul(x0, s, output_dtype=ax.fp32), output_dtype=ax.fp32), dtype=ax.bf16)
    if rotary_dim < x.shape[-1]:
        return ax.dsl.concat(r0, r1, x[:, :, rotary_dim:], dim=-1)
    return ax.dsl.concat(r0, r1, dim=-1)


def _mm_nvfp4(x, w, ws, ws2, out_dtype=ax.bf16):
    return ax.dsl.matmul(x, w, w_scale=ws, w_scale2=ws2, transposed=True, output_dtype=out_dtype)


# ---------------------------------------------------------------------------
# 1. Branch-Parallel Hyper-Connections (NVFP4 banks from dense.bin) & PLE
# ---------------------------------------------------------------------------

def hc_read_bp_nvfp4(
    x_branch,          # [T, 2560] FP32 in core-private OCM (Core c owns branch c)
    w_norm_bank,       # [L, 4, 2560] FP32 (or [4, 2560] FP32 if layer_idx is None)
    w_down_bank,       # [L, 320, 10240] NVFP4 (or [320, 10240])
    w_down_s_bank,     # [L, 320, 640] E4M3
    w_up_bank,         # [L, 10240, 320] NVFP4
    w_up_s_bank,       # [L, 10240, 20] E4M3
    w_write_bank,      # [L, 4, 10240] NVFP4 or None
    w_write_s_bank,    # [L, 4, 640] E4M3 or None
    scales2_bank,      # [L, K] FP32 (or [K] FP32 if layer_idx is None)
    s2_idx_down,       # int slot in scales2
    s2_idx_up,         # int slot in scales2
    s2_idx_write,      # int slot in scales2 (or None)
    layer_idx,         # [1] INT32 or None
    core,
    tag,
    rows=T,
):
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    s_sl = slice(core * (HIDDEN // 16), (core + 1) * (HIDDEN // 16))  # 160

    if layer_idx is not None:
        wn_c = ld_dyn0(w_norm_bank[:, core : core + 1, :], layer_idx).reshape(HIDDEN)
        wd_c = ld_dyn0(w_down_bank[:, :, col_sl], layer_idx)
        wds_c = ld_dyn0(w_down_s_bank[:, :, s_sl], layer_idx)
        s2_vec = ld_dyn0(scales2_bank, layer_idx)
        s2_dn = s2_vec[s2_idx_down : s2_idx_down + 1]
        s2_up = s2_vec[s2_idx_up : s2_idx_up + 1]
        if w_write_bank is not None:
            wi_c = ld_dyn0(w_write_bank[:, :, col_sl], layer_idx)
            wis_c = ld_dyn0(w_write_s_bank[:, :, s_sl], layer_idx)
            s2_wr = s2_vec[s2_idx_write : s2_idx_write + 1]
        else:
            wi_c = wis_c = s2_wr = None
    else:
        wn_c = ax.dsl.load(w_norm_bank[core : core + 1, :]).reshape(HIDDEN)
        wd_c = ax.dsl.load(w_down_bank[:, col_sl])
        wds_c = ax.dsl.load(w_down_s_bank[:, s_sl])
        s2_vec = ax.dsl.load(scales2_bank)
        s2_dn = s2_vec[s2_idx_down : s2_idx_down + 1]
        s2_up = s2_vec[s2_idx_up : s2_idx_up + 1]
        if w_write_bank is not None:
            wi_c = ax.dsl.load(w_write_bank[:, col_sl])
            wis_c = ax.dsl.load(w_write_s_bank[:, s_sl])
            s2_wr = s2_vec[s2_idx_write : s2_idx_write + 1]
        else:
            wi_c = wis_c = s2_wr = None

    gain_c = ax.dsl.add(wn_c, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32).reshape(1, HIDDEN)
    xn_c = rmsnorm_fp32(x_branch, gain_c, eps=1e-6, out_dtype=ax.bf16)  # [T, 2560]

    lo_c = _mm_nvfp4(xn_c, wd_c, wds_c, s2_dn, out_dtype=ax.fp32)  # [T, 320] FP32
    if wi_c is not None:
        inj_c = _mm_nvfp4(xn_c, wi_c, wis_c, s2_wr, out_dtype=ax.fp32)  # [T, 4] FP32
        pack_c = ax.dsl.concat(lo_c, inj_c, dim=-1)
        pack_w = HC_LOWRANK + HC_BRANCHES
    else:
        pack_c = lo_c
        pack_w = HC_LOWRANK

    red1_sh = ax.dsl.create_tensor((CORES, rows, pack_w), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"hc_r1_{tag}")
    ax.dsl.move(pack_c.reshape(1, rows, pack_w), r=red1_sh[core : core + 1, :, :])
    axd.pub(red1_sh)
    # Overlap w_up load (400 KB) with red1_sh sync!
    if layer_idx is not None:
        wu_c = ld_dyn0(w_up_bank[:, col_sl, :], layer_idx)
        wus_c = ld_dyn0(w_up_s_bank[:, col_sl, :], layer_idx)
    else:
        wu_c = ax.dsl.load(w_up_bank[col_sl, :])
        wus_c = ax.dsl.load(w_up_s_bank[col_sl, :])
    red1_sh = axd.sub(red1_sh)
    red1_loc = ax.dsl.create_tensor((CORES, rows, pack_w), ax.fp32)
    ax.dsl.move(red1_sh, r=red1_loc)
    red1_sum = ax.dsl.sum(red1_loc, dim=0, keepdim=False, output_dtype=ax.fp32)

    inv4 = ax.dsl.full((1,), ax.fp32, 0.25)
    lo_full = ax.dsl.silu(ax.dsl.mul(red1_sum[:, :HC_LOWRANK], inv4, output_dtype=ax.bf16), output_dtype=ax.bf16)
    if wi_c is not None:
        inj_mine = red1_sum[:, HC_LOWRANK + core : HC_LOWRANK + core + 1]
        w_inj_c = ax.dsl.mul(
            sigmoid_exp(ax.dsl.mul(inj_mine, inv4, output_dtype=ax.fp32), dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 2.0),
            output_dtype=ax.fp32,
        )
    else:
        w_inj_c = None

    gate_logits_c = _mm_nvfp4(lo_full, wu_c, wus_c, s2_up, out_dtype=ax.fp32)  # [T, 2560]
    gate_c = sigmoid_exp(gate_logits_c, dtype=ax.bf16)
    gated_c = ax.dsl.mul(xn_c, gate_c, output_dtype=ax.bf16)

    red2_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"hc_r2_{tag}")
    ax.dsl.move(gated_c.reshape(1, rows, HIDDEN), r=red2_sh[core : core + 1, :, :])
    red2_sh = pub_sub(red2_sh)
    red2_loc = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16)
    ax.dsl.move(red2_sh, r=red2_loc)
    mixed_full = ax.dsl.mul(
        ax.dsl.sum(ax.dsl.cast(red2_loc, dtype=ax.fp32), dim=0, keepdim=False, output_dtype=ax.fp32),
        inv4,
        output_dtype=ax.bf16,
    )
    return mixed_full, w_inj_c


def hc_write_bp(x_branch, block_out, w_inj_c):
    return ax.dsl.add(
        x_branch,
        ax.dsl.mul(ax.dsl.cast(block_out, dtype=ax.fp32), w_inj_c, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )


def capture_hc_mean_tap(x_branch, tap_active, tap_slot, dflash_fc_w, ctx_acc_c, core, tag, rows=T):
    """Capture mean(4 HC branches) at completed tap layers [5, 15, 25, 35, 45] -> accumulate into ctx_acc_c!"""
    sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"df2_tap_{tag}")
    ax.dsl.move(ax.dsl.cast(x_branch, dtype=ax.bf16).reshape(1, rows, HIDDEN), r=sh[core : core + 1, :, :])
    sh = pub_sub(sh)
    all_b = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16)
    ax.dsl.move(sh, r=all_b)
    half_c = HIDDEN_PER_CORE // 2  # 320 -> 320*2560*2 = 1.6 MB per tile (zero spill!)
    sl0 = slice(core * HIDDEN_PER_CORE, core * HIDDEN_PER_CORE + half_c)
    sl1 = slice(core * HIDDEN_PER_CORE + half_c, (core + 1) * HIDDEN_PER_CORE)

    def _do_tap(_cond, t_slot, all_b_in, fc_bank, c_acc):
        fw0 = ld_dyn0(fc_bank[:, sl0, :], t_slot)
        mh = ax.dsl.mul(
            ax.dsl.sum(ax.dsl.cast(all_b_in, dtype=ax.fp32), dim=0, keepdim=False, output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 0.25),
            output_dtype=ax.bf16,
        )  # [T, 2560] BF16 (computed ONLY on actual tap layers!)
        fw1 = ld_dyn0(fc_bank[:, sl1, :], t_slot)
        p0 = ax.dsl.matmul(mh, fw0, transposed=True, output_dtype=ax.fp32)
        p1 = ax.dsl.matmul(mh, fw1, transposed=True, output_dtype=ax.fp32)
        part = ax.dsl.concat(p0, p1, dim=-1)  # [T, 640] FP32
        ax.dsl.add(c_acc, part, output_dtype=ax.fp32, r=c_acc)
        return (c_acc,)

    def _no_tap(_cond, t_slot, all_b_in, fc_bank, c_acc):
        ax.dsl.add(c_acc, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32, r=c_acc)
        return (c_acc,)

    (ctx_acc_c,) = ax.dsl.if_op(
        tap_active, None, _do_tap, _no_tap,
        tap_active, tap_slot, all_b, dflash_fc_w, ctx_acc_c,
    )
    return ctx_acc_c


def ple_bp_bf16(
    x_branch,         # [T, 2560] FP32 core-private OCM (Core c owns branch c)
    ple_embd,         # [T, 2560] BF16 DDR
    ple_key,          # [10240, 2560] BF16 DDR
    ple_value,        # [2560, 2560] BF16 DDR
    ple_norm_key,     # [4, 2560] FP32 DDR
    ple_norm_query,   # [4, 2560] FP32 DDR
    ple_norm_conv,    # [4, 2560] FP32 DDR
    ple_conv,         # [4, 2560, 4] BF16 DDR
    ple_state_in,     # [9, 4, 2560] BF16 DDR (READ-ONLY!)
    ple_norm_out,     # [T, 4, 2560] BF16 DDR (host shifts ple_state_in by n_accepted!)
    core,
    rows=T,
):
    """Branch-Parallel PLE block (Layer 1) matching qwen38_ngram_ple_kernel exactly."""
    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))  # [T, 2560] BF16

    # Value projection sharded across 4 cores in 2 tiles of 320 (1.6 MB each) -> SHARED_OCM [T, 2560]
    half_v = HIDDEN_PER_CORE // 2  # 320
    v_tiles = []
    for t in range(2):
        vsl = slice(core * HIDDEN_PER_CORE + t * half_v, core * HIDDEN_PER_CORE + (t + 1) * half_v)
        wv = ax.dsl.load(ple_value[vsl, :])
        v_tiles.append(ax.dsl.matmul(emb, wv, transposed=True, output_dtype=ax.bf16))
    val_c = ax.dsl.concat(v_tiles[0], v_tiles[1], dim=-1)
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    # Key projection for branch c in 5 tiles of 512 (2.5 MB each -> zero OCM spill!)
    k_tiles = []
    for t in range(5):
        ksl = slice(core * HIDDEN + t * 512, core * HIDDEN + (t + 1) * 512)
        wk = ax.dsl.load(ple_key[ksl, :])
        k_tiles.append(ax.dsl.matmul(emb, wk, transposed=True, output_dtype=ax.bf16))
    key_c = ax.dsl.concat(*k_tiles, dim=-1)  # [T, 2560] BF16

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[core : core + 1, :]), one_f, output_dtype=ax.fp32)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[core : core + 1, :]), one_f, output_dtype=ax.fp32)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[core : core + 1, :]), one_f, output_dtype=ax.fp32)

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
    ax.dsl.store(normed_c.reshape(rows, 1, HIDDEN), r=ple_norm_out[:, core : core + 1, :])

    hist_c = ax.dsl.load(ple_state_in[:, core : core + 1, :]).reshape(PLE_HIST, HIDDEN)
    padded_c = ax.dsl.concat(hist_c, normed_c, dim=0)
    wc = ax.dsl.load(ple_conv[core : core + 1, :, :]).reshape(HIDDEN, PLE_KERN)
    wc_t = ax.dsl.transpose(wc, perm=(1, 0))
    conv_acc = ax.dsl.zeros((rows, HIDDEN), ax.fp32)
    for k in range(PLE_KERN):
        start = k * PLE_DIL
        conv_acc = ax.dsl.add(conv_acc, ax.dsl.mul(padded_c[start : start + rows, :], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
    conv_out = ax.dsl.silu(ax.dsl.cast(conv_acc, dtype=ax.bf16), output_dtype=ax.bf16)
    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Full-FP32 Rank-1 Delta + WY-Chunked GDN Verify8 (Hv=48, Hk=16, 3 conv states)
# ---------------------------------------------------------------------------

def _depthwise_conv4_silu_local(cur_proj, prev_proj, old_hist, w_conv, nprev_i, rows=T):
    ch = cur_proj.shape[-1]
    prev_win = ax.dsl.concat(old_hist, prev_proj, dim=0)
    hist_offs = ax.dsl.from_numpy(np.array([0, 1, 2], dtype=np.int32))
    committed_hist = ax.dsl.index_select(prev_win, ax.dsl.add(nprev_i, hist_offs, output_dtype=ax.int32), dim=0)
    cur_win = ax.dsl.concat(committed_hist, cur_proj, dim=0)
    w_t = ax.dsl.transpose(w_conv, perm=(1, 0))
    acc = ax.dsl.zeros((rows, ch), ax.fp32)
    for k in range(4):
        acc = ax.dsl.add(acc, ax.dsl.mul(cur_win[k : k + rows, :], w_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16), committed_hist


def gdn_verify8_layer(
    x_mixed,          # [T, 2560] BF16 OCM
    gdn_idx,          # [1] INT32 (0..35)
    nprev_i,          # [1] INT32 (0..8)
    state_active_f,   # [1] FP32
    # Persistent committed states (in-place with decode & prefill!)
    gdn_state,        # [36, 1, 48, 128, 128] FP32
    gdn_q_conv_state, # [36, 1, 3, 2048] BF16
    gdn_k_conv_state, # [36, 1, 3, 2048] BF16
    gdn_v_conv_state, # [36, 1, 3, 6144] BF16
    # Rank-1 delta ping-pong banks
    prev_k_bank,      # [36, 48, 8, 128] BF16
    prev_u_bank,      # [36, 48, 8, 128] FP32
    prev_g_bank,      # [36, 48, 8] FP32
    prev_conv_bank,   # [36, 8, 10240] BF16
    out_k_bank,       # [36, 48, 8, 128] BF16
    out_u_bank,       # [36, 48, 8, 128] FP32
    out_g_bank,       # [36, 48, 8] FP32
    out_conv_bank,    # [36, 8, 10240] BF16
    # Layer weight banks (zero-copy from dense.bin!)
    w_q, w_q_s, w_q_s2,
    w_k, w_k_s, w_k_s2,
    w_v, w_v_s, w_v_s2,
    w_z, w_z_s, w_z_s2,
    w_a, w_a_s, w_a_s2,
    w_b, w_b_s, w_b_s2,
    w_q_conv, w_k_conv, w_v_conv,  # pf.* BF16 [36, C, 1, 4]
    a_log, dt_bias, o_norm,        # pf.* FP32 [36, 48], BF16 [36, 48], BF16 [36, 128]
    w_o, w_o_s, w_o_s2,
    core,
    tag,
    rows=T,
):
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1536, (core + 1) * 1536)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(GDN_Q_WIDTH + core * 512, GDN_Q_WIDTH + (core + 1) * 512)
    cv_sl = slice(2 * GDN_Q_WIDTH + core * 1536, 2 * GDN_Q_WIDTH + (core + 1) * 1536)

    # 1) NVFP4 projections with DMA/compute prefetch overlap (matching Round 3A prefetch_vz + prefetch_gdn_panels)
    n_gdn = gdn_state.shape[0]
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    state_r_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
    gdn_state_2d = gdn_state.reshape(n_gdn * GDN_HV, GDN_D * GDN_D)

    # Issue s0_raw (0.79 MB) + w_v (1.96 MB) together, then prefetch w_z while v_raw computes
    s0_raw = ax.dsl.index_select(gdn_state_2d, state_r_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)
    wv_c = ld_dyn0(w_v[:, v_sl, :], gdn_idx)
    wvs_c = ld_dyn0(w_v_s[:, v_sl, :], gdn_idx)
    wvs2 = ld_dyn0(w_v_s2, gdn_idx)
    wz_c = ld_dyn0(w_z[:, v_sl, :], gdn_idx)
    wzs_c = ld_dyn0(w_z_s[:, v_sl, :], gdn_idx)
    wzs2 = ld_dyn0(w_z_s2, gdn_idx)
    v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)  # [T, 1536]

    wq_c = ld_dyn0(w_q[:, q_sl, :], gdn_idx)
    wqs_c = ld_dyn0(w_q_s[:, q_sl, :], gdn_idx)
    wqs2 = ld_dyn0(w_q_s2, gdn_idx)
    wk_c = ld_dyn0(w_k[:, q_sl, :], gdn_idx)
    wks_c = ld_dyn0(w_k_s[:, q_sl, :], gdn_idx)
    wks2 = ld_dyn0(w_k_s2, gdn_idx)
    z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)  # [T, 1536]

    wa_c = ld_dyn0(w_a[:, vh_sl, :], gdn_idx)
    was_c = ld_dyn0(w_a_s[:, vh_sl, :], gdn_idx)
    was2 = ld_dyn0(w_a_s2, gdn_idx)
    wb_c = ld_dyn0(w_b[:, vh_sl, :], gdn_idx)
    wbs_c = ld_dyn0(w_b_s[:, vh_sl, :], gdn_idx)
    wbs2 = ld_dyn0(w_b_s2, gdn_idx)
    q_raw = _mm_nvfp4(x_mixed, wq_c, wqs_c, wqs2, out_dtype=ax.bf16)
    k_raw = _mm_nvfp4(x_mixed, wk_c, wks_c, wks2, out_dtype=ax.bf16)
    a_raw = _mm_nvfp4(x_mixed, wa_c, was_c, was2, out_dtype=ax.fp32)
    b_raw = _mm_nvfp4(x_mixed, wb_c, wbs_c, wbs2, out_dtype=ax.fp32)

    # 2) Conv prologue commit (3 separate persistent conv states GQ/GK/GV!) + 4-tap conv + SiLU
    sa_bf16 = ax.dsl.cast(state_active_f, dtype=ax.bf16)
    old_q_h = ax.dsl.mul(ld_dyn0(gdn_q_conv_state.reshape(n_gdn, 3, GDN_Q_WIDTH)[:, :, q_sl], gdn_idx), sa_bf16, output_dtype=ax.bf16)
    old_k_h = ax.dsl.mul(ld_dyn0(gdn_k_conv_state.reshape(n_gdn, 3, GDN_Q_WIDTH)[:, :, q_sl], gdn_idx), sa_bf16, output_dtype=ax.bf16)
    old_v_h = ax.dsl.mul(ld_dyn0(gdn_v_conv_state.reshape(n_gdn, 3, GDN_V_WIDTH)[:, :, v_sl], gdn_idx), sa_bf16, output_dtype=ax.bf16)

    prev_q_c = ld_dyn0(prev_conv_bank[:, :, cq_sl], gdn_idx)
    prev_k_c = ld_dyn0(prev_conv_bank[:, :, ck_sl], gdn_idx)
    prev_v_c = ld_dyn0(prev_conv_bank[:, :, cv_sl], gdn_idx)

    wqc_c = ld_dyn0(w_q_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wkc_c = ld_dyn0(w_k_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wvc_c = ld_dyn0(w_v_conv[:, v_sl, 0:1, :], gdn_idx).reshape(1536, 4)

    q_conv, comm_q_h = _depthwise_conv4_silu_local(q_raw, prev_q_c, old_q_h, wqc_c, nprev_i, rows=rows)
    k_conv, comm_k_h = _depthwise_conv4_silu_local(k_raw, prev_k_c, old_k_h, wkc_c, nprev_i, rows=rows)
    v_conv, comm_v_h = _depthwise_conv4_silu_local(v_raw, prev_v_c, old_v_h, wvc_c, nprev_i, rows=rows)

    three_i = ax.dsl.full((1,), ax.int32, 3)
    conv_r_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, three_i, output_dtype=ax.int32), ax.dsl.from_numpy(np.arange(3, dtype=np.int32)), output_dtype=ax.int32)
    ax.dsl.select_scatter(comm_q_h, conv_r_idx, dim=0, r=gdn_q_conv_state.reshape(n_gdn * 3, GDN_Q_WIDTH)[:, q_sl])
    ax.dsl.select_scatter(comm_k_h, conv_r_idx, dim=0, r=gdn_k_conv_state.reshape(n_gdn * 3, GDN_Q_WIDTH)[:, q_sl])
    ax.dsl.select_scatter(comm_v_h, conv_r_idx, dim=0, r=gdn_v_conv_state.reshape(n_gdn * 3, GDN_V_WIDTH)[:, v_sl])

    t_i = ax.dsl.full((1,), ax.int32, rows)
    out_r_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, t_i, output_dtype=ax.int32), ax.dsl.from_numpy(np.arange(rows, dtype=np.int32)), output_dtype=ax.int32)
    out_conv_2d = out_conv_bank.reshape(n_gdn * rows, GDN_CONV_WIDTH)
    ax.dsl.select_scatter(q_raw, out_r_idx, dim=0, r=out_conv_2d[:, cq_sl])
    ax.dsl.select_scatter(k_raw, out_r_idx, dim=0, r=out_conv_2d[:, ck_sl])
    ax.dsl.select_scatter(v_raw, out_r_idx, dim=0, r=out_conv_2d[:, cv_sl])

    # 3) Hoist decay/delta-bank loads (~72 KB) above L2Norm + GQA repeat so DMA overlaps vector math!
    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)
    dtb_c = ax.dsl.cast(ld_dyn0(dt_bias[:, vh_sl], gdn_idx), dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1)
    pk_c = ld_dyn0(prev_k_bank[:, vh_sl, :, :], gdn_idx)
    pu_c = ld_dyn0(prev_u_bank[:, vh_sl, :, :], gdn_idx)
    pg_c = ld_dyn0(prev_g_bank[:, vh_sl, :], gdn_idx)

    # L2Norm Q & K + repeat 4 K-heads -> 12 V-heads (GDN_GQA=3!)
    q_4 = l2norm_lastdim(q_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
    k_4 = l2norm_lastdim(k_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
    q_h = ax.dsl.transpose(
        ax.dsl.expand(q_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, GDN_GQA, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D),
        perm=(1, 0, 2),
    )
    k_h = ax.dsl.transpose(
        ax.dsl.expand(k_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, GDN_GQA, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D),
        perm=(1, 0, 2),
    )
    v_h = ax.dsl.transpose(v_conv.reshape(rows, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))

    # 4) Decay gate g [12, T] FP32 and write gate beta [12, T] FP32
    a_ht = ax.dsl.transpose(a_raw, perm=(1, 0))
    b_ht = ax.dsl.transpose(b_raw, perm=(1, 0))
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    g_ht = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_ht, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
    beta_ht = sigmoid_exp(b_ht, dtype=ax.fp32)

    # 5) Pure-FP32 Rank-1 Delta Prologue
    s0 = ax.dsl.mul(s0_raw, state_active_f, output_dtype=ax.fp32)

    j_arange = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    m_prev = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(nprev_i, j_arange, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32).reshape(1, rows)
    pg_m = ax.dsl.mul(pg_c, m_prev, output_dtype=ax.fp32)
    g_prev_cols = []
    acc_p = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
    for j in range(rows):
        acc_p = ax.dsl.add(acc_p, pg_m[:, j : j + 1], output_dtype=ax.fp32)
        g_prev_cols.append(acc_p)
    g_prev_tot = acc_p

    s_comm = ax.dsl.mul(s0, ax.dsl.exp(g_prev_tot, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1), output_dtype=ax.fp32)
    suf_list = []
    for j in range(rows):
        suf_j = ax.dsl.mul(m_prev[:, j : j + 1], ax.dsl.exp(ax.dsl.sub(g_prev_tot, g_prev_cols[j], output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)
        suf_list.append(suf_j)
    suf_all = ax.dsl.concat(*suf_list, dim=-1).reshape(GDN_HV_PER_CORE, rows, 1)
    u_w_bf16 = ax.dsl.mul(pu_c, suf_all, output_dtype=ax.bf16)
    pk_t = ax.dsl.transpose(pk_c, perm=(0, 2, 1))
    s_comm = ax.dsl.add(s_comm, ax.dsl.matmul(pk_t, u_w_bf16, output_dtype=ax.fp32), output_dtype=ax.fp32)
    ax.dsl.select_scatter(s_comm.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), state_r_idx, dim=0, r=gdn_state_2d)

    # 6) Pure-FP32 WY-Chunked 8-Token Recurrence
    s_bf16 = ax.dsl.cast(s_comm, dtype=ax.bf16)
    ks_all = ax.dsl.matmul(k_h, s_bf16, output_dtype=ax.fp32)
    qs_all = ax.dsl.matmul(q_h, s_bf16, output_dtype=ax.fp32)
    kk_all = ax.dsl.matmul(k_h, k_h, transposed=True, output_dtype=ax.fp32)
    qk_all = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)

    g_cur = []
    acc_c = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
    for t in range(rows):
        acc_c = ax.dsl.add(acc_c, g_ht[:, t : t + 1], output_dtype=ax.fp32)
        g_cur.append(acc_c)

    u_list, o_list = [], []
    for t in range(rows):
        exp_gt = ax.dsl.exp(g_cur[t], output_dtype=ax.fp32)
        pred_t = ax.dsl.mul(ks_all[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), exp_gt, output_dtype=ax.fp32)
        for j in range(t):
            d_tj = ax.dsl.exp(ax.dsl.sub(g_cur[t], g_cur[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
            c_tj = ax.dsl.mul(d_tj, kk_all[:, t : t + 1, j : j + 1].reshape(GDN_HV_PER_CORE, 1), output_dtype=ax.fp32)
            pred_t = ax.dsl.add(pred_t, ax.dsl.mul(c_tj, u_list[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
        vt = ax.dsl.cast(v_h[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), dtype=ax.fp32)
        u_t = ax.dsl.mul(ax.dsl.sub(vt, pred_t, output_dtype=ax.fp32), beta_ht[:, t : t + 1], output_dtype=ax.fp32)
        u_list.append(u_t)

        o_t = ax.dsl.mul(qs_all[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), exp_gt, output_dtype=ax.fp32)
        for j in range(t + 1):
            d_tj = ax.dsl.exp(ax.dsl.sub(g_cur[t], g_cur[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
            q_tj = ax.dsl.mul(d_tj, qk_all[:, t : t + 1, j : j + 1].reshape(GDN_HV_PER_CORE, 1), output_dtype=ax.fp32)
            o_t = ax.dsl.add(o_t, ax.dsl.mul(q_tj, u_list[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_list.append(o_t.reshape(GDN_HV_PER_CORE, 1, GDN_D))

    u_all = ax.dsl.concat(*[u_t.reshape(GDN_HV_PER_CORE, 1, GDN_D) for u_t in u_list], dim=1)
    ax.dsl.select_scatter(k_h.reshape(GDN_HV_PER_CORE, rows * GDN_D), state_r_idx, dim=0, r=out_k_bank.reshape(n_gdn * GDN_HV, rows * GDN_D))
    ax.dsl.select_scatter(u_all.reshape(GDN_HV_PER_CORE, rows * GDN_D), state_r_idx, dim=0, r=out_u_bank.reshape(n_gdn * GDN_HV, rows * GDN_D))
    ax.dsl.select_scatter(g_ht, state_r_idx, dim=0, r=out_g_bank.reshape(n_gdn * GDN_HV, rows))

    # 7) Prefetch W_o panels (2.16 MB total) BEFORE Gated Output RMSNorm + sigmoid(z) so DMA overlaps vector math!
    wo_ic_sl = slice(core * 1536, (core + 1) * 1536)
    wos_ic_sl = slice(core * 96, (core + 1) * 96)
    on_w = ax.dsl.cast(ld_dyn0(o_norm, gdn_idx), dtype=ax.fp32).reshape(1, 1, GDN_D)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    wo_w0 = ld_dyn0(w_o[:, 0:1280, wo_ic_sl], gdn_idx)
    wo_s0 = ld_dyn0(w_o_s[:, 0:1280, wos_ic_sl], gdn_idx)
    wo_w1 = ld_dyn0(w_o[:, 1280:2560, wo_ic_sl], gdn_idx)
    wo_s1 = ld_dyn0(w_o_s[:, 1280:2560, wos_ic_sl], gdn_idx)

    # Gated Output RMSNorm (plain o_norm_w, NO +1, sigmoid(z)!)
    o_th = ax.dsl.transpose(ax.dsl.concat(*o_list, dim=1), perm=(1, 0, 2))
    o_normed = rmsnorm_fp32(o_th, on_w, eps=1e-6, out_dtype=ax.bf16)
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1536)

    # 8) Row-parallel NVFP4 W_o (panels already streaming/resident in OCM!)
    wo_t0 = _mm_nvfp4(o_gated, wo_w0, wo_s0, wos2, out_dtype=ax.fp32)
    wo_t1 = _mm_nvfp4(o_gated, wo_w1, wo_s1, wos2, out_dtype=ax.fp32)
    wo_c = ax.dsl.concat(wo_t0, wo_t1, dim=-1)  # [T, 2560] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 3. Truly Batched T=8 Tiled Causal QSA Verify8 (12 layers, 1024 pages/layer, NVFP4 weights)
# ---------------------------------------------------------------------------

def _qsa_index_update_core0(
    index_k_raw, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
    layer_pages, cache_location, index_cos, index_sin, cos_block_base,
    index_k_gain, qsa_idx, valid_tokens, rows=T,
):
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    page_sz = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    bpp = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    max_lp = ax.dsl.full((1,), ax.int32, layer_pages.shape[0] - 1)
    max_cos = ax.dsl.full((1,), ax.int32, index_cos.shape[0] - 1)
    quarter = ax.dsl.full((1,), ax.fp32, 0.25)

    p0 = cache_location[0:1]
    off0 = cache_location[1:2]
    slot0 = ax.dsl.index_select(layer_pages, p0, dim=0)
    tail_buf = ax.dsl.index_select(qsa_raw_tail, slot0, dim=0).reshape(QSA_COMPRESS, QSA_IDX_D)

    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_tail_out = qsa_tail_rows_out.reshape(rows * QSA_LAYERS * QSA_COMPRESS, QSA_IDX_D)
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    r_base_stride = ax.dsl.full((1,), ax.int32, QSA_LAYERS * QSA_COMPRESS)

    for r in range(rows):
        r_i = ax.dsl.full((1,), ax.int32, r)
        abs_off = ax.dsl.add(off0, r_i, output_dtype=ax.int32)
        p_inc = ax.dsl.floor(ax.dsl.mul(abs_off, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
        in_page = ax.dsl.sub(abs_off, ax.dsl.mul(p_inc, page_sz, output_dtype=ax.int32), output_dtype=ax.int32)
        blk_in_page = ax.dsl.floor(ax.dsl.mul(in_page, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
        slot_in_blk = ax.dsl.sub(in_page, ax.dsl.mul(blk_in_page, four, output_dtype=ax.int32), output_dtype=ax.int32)

        k_r = index_k_raw[r : r + 1, :]
        diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
        is_hit = ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
        hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
        keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
        tail_buf = ax.dsl.add(ax.dsl.mul(tail_buf, keep_f, output_dtype=ax.bf16), ax.dsl.mul(k_r, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)

        dst_base = ax.dsl.add(ax.dsl.mul(r_i, r_base_stride, output_dtype=ax.int32), ax.dsl.mul(qsa_idx, four, output_dtype=ax.int32), output_dtype=ax.int32)
        ax.dsl.select_scatter(tail_buf, ax.dsl.add(dst_base, lanes4, output_dtype=ax.int32), dim=0, r=flat_tail_out)

        is_last_in_blk = ax.dsl.clip(ax.dsl.sub(slot_in_blk, ax.dsl.full((1,), ax.int32, 2), output_dtype=ax.int32), min=0, max=1)
        is_valid_r = ax.dsl.clip(ax.dsl.sub(valid_tokens, r_i, output_dtype=ax.int32), min=0, max=1)
        do_pool_f = ax.dsl.cast(ax.dsl.mul(is_last_in_blk, is_valid_r, output_dtype=ax.int32), dtype=ax.bf16).reshape(1, 1)
        keep_pool_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), do_pool_f, output_dtype=ax.bf16)

        pooled = ax.dsl.mul(ax.dsl.sum(ax.dsl.cast(tail_buf, dtype=ax.fp32), dim=0, keepdim=True, output_dtype=ax.fp32), quarter, output_dtype=ax.bf16)
        normed = rmsnorm_fp32(pooled, index_k_gain, eps=1e-6, out_dtype=ax.bf16).reshape(1, 1, QSA_IDX_D)
        p_cur_r = ax.dsl.add(p0, p_inc, output_dtype=ax.int32)
        g_blk = ax.dsl.add(ax.dsl.mul(p_cur_r, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
        c_slot = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(g_blk, cos_block_base, output_dtype=ax.int32), zero), max_cos)
        c_row = ax.dsl.index_select(index_cos, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
        s_row = ax.dsl.index_select(index_sin, c_slot, dim=0).reshape(1, 1, QSA_ROTARY // 2)
        rot = apply_partial_rope_neox(normed, c_row, s_row, rotary_dim=QSA_ROTARY).reshape(1, QSA_IDX_D)
        phys_p = ax.dsl.index_select(layer_pages, ax.dsl.minimum(p_cur_r, max_lp), dim=0)
        row_id = ax.dsl.add(ax.dsl.mul(phys_p, bpp, output_dtype=ax.int32), blk_in_page, output_dtype=ax.int32)
        old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)
        blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
        ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)


def qsa_verify8_layer(
    x_mixed, qsa_idx, positions, kv_length, valid_tokens, cache_location, pages,
    q_cos, q_sin, index_cos, index_sin, cos_block_base,
    qsa_cache, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
    # QSA weights from dense.bin (NVFP4 Q/K/V/O + BF16 index_qk + FP32 norms)
    w_q, w_q_s, w_k, w_k_s, w_v, w_v_s, w_o, w_o_s, qsa_scales2,
    w_index_qk,
    q_norm, k_norm, index_q_norm, index_k_norm,
    core, tag, rows=T,
):
    kv_head = core // 2
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    ppl_i = ax.dsl.full((1,), ax.int32, QSA_PAGES_PER_LAYER)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)

    # CRITICAL Flash-Next contiguous page layout: layer_pages = pages + qsa_idx * 1024!
    layer_pages = ax.dsl.add(pages, ax.dsl.mul(qsa_idx, ppl_i, output_dtype=ax.int32), output_dtype=ax.int32)
    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    s2_vec = ld_dyn0(qsa_scales2, qsa_idx)  # [18] FP32
    s2_q = s2_vec[8:9]
    s2_k = s2_vec[9:10]
    s2_v = s2_vec[10:11]
    s2_o = s2_vec[11:12]

    # 1) Q + Gate projection (3 tiles of 1024 = 1.28 MB each, 2-ahead DMA prefetch overlap!)
    sl0 = slice(core * 3072, core * 3072 + 1024)
    sl1 = slice(core * 3072 + 1024, core * 3072 + 2048)
    sl2 = slice(core * 3072 + 2048, core * 3072 + 3072)
    wq0, wqs0 = ld_dyn0(w_q[:, sl0, :], qsa_idx), ld_dyn0(w_q_s[:, sl0, :], qsa_idx)
    wq1, wqs1 = ld_dyn0(w_q[:, sl1, :], qsa_idx), ld_dyn0(w_q_s[:, sl1, :], qsa_idx)
    qg0 = _mm_nvfp4(x_mixed, wq0, wqs0, s2_q, out_dtype=ax.bf16)
    wq2, wqs2 = ld_dyn0(w_q[:, sl2, :], qsa_idx), ld_dyn0(w_q_s[:, sl2, :], qsa_idx)
    qg1 = _mm_nvfp4(x_mixed, wq1, wqs1, s2_q, out_dtype=ax.bf16)
    wk_c, wks_c = ld_dyn0(w_k[:, kv_sl, :], qsa_idx), ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx)
    wv_c, wvs_c = ld_dyn0(w_v[:, kv_sl, :], qsa_idx), ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx)
    qg2 = _mm_nvfp4(x_mixed, wq2, wqs2, s2_q, out_dtype=ax.bf16)
    qg_loc = ax.dsl.concat(qg0, qg1, qg2, dim=-1).reshape(rows, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
    q_flat = ax.dsl.transpose(q_rot, perm=(1, 0, 2)).reshape(QSA_HQ_PER_CORE * rows, QSA_D)  # [48, 256]

    # 2) K & V projections (already prefetched above!)
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_nvfp4(x_mixed, wk_c, wks_c, s2_k, out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(rows, QSA_D)
    v_cur = _mm_nvfp4(x_mixed, wv_c, wvs_c, s2_v, out_dtype=ax.bf16).reshape(rows, QSA_D)

    # 3) Core 0 runs BF16 indexer Q/K projection & updates qsa_index_cache + qsa_tail_rows_out
    iq_sh = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_iq_{tag}")
    if core == 0:
        wiq = ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx)
        wik = ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx)
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
        iq_raw = ax.dsl.matmul(x_mixed, wiq, transposed=True, output_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
        ax.dsl.move(iq_rot, r=iq_sh)
        ik_raw = ax.dsl.matmul(x_mixed, wik, transposed=True, output_dtype=ax.bf16).reshape(rows, QSA_IDX_D)
        _qsa_index_update_core0(
            ik_raw, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
            layer_pages, cache_location, index_cos, index_sin, cos_block_base,
            ikn_g, qsa_idx, valid_tokens, rows=rows,
        )
    kv_length = sync_before_cf((iq_sh, qsa_index_cache), kv_length)
    iq_loc = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ax.dsl.move(iq_sh, r=iq_loc)

    # 4) Historical Attention (Dense <=2048 + 4-core Parallel Exact 256K Sparse >2048)
    c0_pos = positions[0:1]
    hist_pages = ax.dsl.floor(
        ax.dsl.mul(ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32)
    )
    sparse_sel = ax.dsl.clip(ax.dsl.sub(kv_length, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)

    m_init = ax.dsl.full((QSA_HQ_PER_CORE * rows, 1), ax.fp32, MASK_NEG_INF)
    l_init = ax.dsl.zeros((QSA_HQ_PER_CORE * rows, 1), ax.fp32)
    o_init = ax.dsl.zeros((QSA_HQ_PER_CORE * rows, QSA_D), ax.fp32)

    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)

    def _online_merge(q_f, kt, vt, mask_2d, m_cur, l_cur, o_cur):
        k_len = kt.shape[0]
        mask_exp = ax.dsl.expand(mask_2d.reshape(1, rows, k_len), shape=(QSA_HQ_PER_CORE, rows, k_len)).reshape(QSA_HQ_PER_CORE * rows, k_len)
        sc = ax.dsl.add(ax.dsl.mul(ax.dsl.matmul(q_f, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32), mask_exp, output_dtype=ax.fp32)
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32), output_dtype=ax.fp32)
        return m_new, l_new, o_new

    dense_sel = ax.dsl.sub(one_i, sparse_sel, output_dtype=ax.int32)
    dense_trips = ax.dsl.mul(dense_sel, hist_pages, output_dtype=ax.int32)

    def _dense_page_body(p_idx, m_c, l_c, o_c):
        phys_slot = ax.dsl.index_select(layer_pages, p_idx, dim=0)
        k_plane = ax.dsl.mul(phys_slot, two_i, output_dtype=ax.int32)
        v_plane = ax.dsl.add(k_plane, one_i, output_dtype=ax.int32)
        kt = ax.dsl.index_select(cache_planes, k_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
        vt = ax.dsl.index_select(cache_planes, v_plane, dim=0)[0:1, :, kv_head : kv_head + 1, :].reshape(QSA_PAGE, QSA_D)
        pos_k = ax.dsl.add(ax.dsl.mul(p_idx, page_i, output_dtype=ax.int32), page_lanes, output_dtype=ax.int32)
        valid_1d = ax.dsl.clip(ax.dsl.sub(c0_pos, pos_k, output_dtype=ax.int32), min=0, max=1)
        mask_1d = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, valid_1d, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)
        return _online_merge(q_flat, kt, vt, ax.dsl.expand(mask_1d, shape=(rows, QSA_PAGE)), m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
        _dense_page_body, m_init, l_init, o_init, unroll_factor=2,
    )

    # Sparse branch (> 2048 tokens)
    hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    iq_flat = iq_loc.reshape(rows * QSA_IDX_H, QSA_IDX_D)

    win_pages = QSA_INDEX_WIN_PAGES
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE
    n_wins = ax.dsl.floor(ax.dsl.mul(ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / win_pages), output_dtype=ax.fp32))
    core_wins_raw = ax.dsl.maximum(ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_wins, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)), zero_i)
    core_wins = ax.dsl.mul(sparse_sel, core_wins_raw, output_dtype=ax.int32)
    run_sc = ax.dsl.full((rows, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.zeros((rows, QSA_TOPK_BLOCKS), ax.int32)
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
        p_base = ax.dsl.mul(w_idx, win_p_i, output_dtype=ax.int32)
        p_ids = ax.dsl.minimum(ax.dsl.add(p_base, p_lanes_w, output_dtype=ax.int32), max_p)
        phys_slots = ax.dsl.index_select(layer_pages, p_ids, dim=0)
        k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
        raw_s = ax.dsl.mul(ax.dsl.matmul(iq_flat, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
        rect_s = ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32).reshape(rows, QSA_IDX_H, win_blocks)
        w_sc = ax.dsl.sum(rect_s, dim=1, keepdim=False, output_dtype=ax.fp32)

        b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
        b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
        b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks, b_gids, output_dtype=ax.int32), min=0, max=1)
        b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
        w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)

        cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)
        new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)
        old_idx = ax.dsl.clip(pick, min=0, max=QSA_TOPK_BLOCKS - 1)
        old_gid = ax.dsl.gather(r_id, old_idx, dim=-1)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, topk_i, output_dtype=ax.int32), b_base, output_dtype=ax.int32)
        is_new = ax.dsl.clip(ax.dsl.sub(pick, topkm1_i, output_dtype=ax.int32), min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        new_id = ax.dsl.add(ax.dsl.mul(old_gid, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        return new_sc, new_id

    loc_sc, loc_id = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, core_wins, one_i,
        _win_body, run_sc, run_id, unroll_factor=1,
    )

    sc_sh = ax.dsl.create_tensor((CORES, rows, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_sc_{tag}")
    id_sh = ax.dsl.create_tensor((CORES, rows, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_id_{tag}")
    ax.dsl.move(loc_sc.reshape(1, rows, QSA_TOPK_BLOCKS), r=sc_sh[core : core + 1, :, :])
    ax.dsl.move(loc_id.reshape(1, rows, QSA_TOPK_BLOCKS), r=id_sh[core : core + 1, :, :])
    axd.pub(sc_sh)
    axd.pub(id_sh)
    sc_sh = axd.sub(sc_sh)
    id_sh = axd.sub(id_sh)

    r_per_c = rows // CORES
    r_sl = slice(core * r_per_c, (core + 1) * r_per_c)
    c_sc_4 = ax.dsl.create_tensor((CORES, r_per_c, QSA_TOPK_BLOCKS), ax.fp32)
    c_id_4 = ax.dsl.create_tensor((CORES, r_per_c, QSA_TOPK_BLOCKS), ax.int32)
    ax.dsl.move(sc_sh[:, r_sl, :], r=c_sc_4)
    ax.dsl.move(id_sh[:, r_sl, :], r=c_id_4)
    g_sc_init = ax.dsl.full((r_per_c, QSA_TOPK_BLOCKS), ax.fp32, MASK_NEG_INF)
    g_id_init = ax.dsl.zeros((r_per_c, QSA_TOPK_BLOCKS), ax.int32)

    def _merge_once(_i, _sc_in, _id_in):
        m_sc_in = ax.dsl.transpose(c_sc_4, perm=(1, 0, 2)).reshape(r_per_c, CORES * QSA_TOPK_BLOCKS)
        m_id_in = ax.dsl.transpose(c_id_4, perm=(1, 0, 2)).reshape(r_per_c, CORES * QSA_TOPK_BLOCKS)
        g_sc_c, g_pick = ax.dsl.topk(m_sc_in, k=QSA_TOPK_BLOCKS, dim=-1)
        g_id_c = ax.dsl.gather(m_id_in, g_pick, dim=-1)
        return g_sc_c, g_id_c

    g_sc_c, g_id_c = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i, _merge_once, g_sc_init, g_id_init, unroll_factor=1)

    g_sc_sh = ax.dsl.create_tensor((rows, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_gsc_{tag}")
    g_id_sh = ax.dsl.create_tensor((rows, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_gid_{tag}")
    ax.dsl.move(g_sc_c, r=g_sc_sh[r_sl, :])
    ax.dsl.move(g_id_c, r=g_id_sh[r_sl, :])
    axd.pub(g_sc_sh)
    axd.pub(g_id_sh)
    g_sc_sh = axd.sub(g_sc_sh)
    g_id_sh = axd.sub(g_id_sh)
    best_sc_all = ax.dsl.create_tensor((rows, QSA_TOPK_BLOCKS), ax.fp32)
    best_id_all = ax.dsl.create_tensor((rows, QSA_TOPK_BLOCKS), ax.int32)
    ax.dsl.move(g_sc_sh, r=best_sc_all)
    ax.dsl.move(g_id_sh, r=best_id_all)

    bank_blks = QSA_SPARSE_MAX_BLOCKS // CORES
    bank_base = core * bank_blks
    bk_u_sh = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_bku_{tag}")
    bk_b_sh = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_bkb_{tag}")
    bk_n_sh = ax.dsl.create_tensor((CORES,), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_bkn_{tag}")
    u_init = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ,), ax.int32)
    b_init = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ,), ax.fp32)
    nu_init = ax.dsl.zeros((1,), ax.int32)

    def _dedup_bank_once(_i, _u, _b, _nu):
        b_bits = ax.dsl.zeros((bank_blks + 1,), ax.fp32)
        base_i = ax.dsl.full((1,), ax.int32, bank_base)
        blks_i = ax.dsl.full((1,), ax.int32, bank_blks)
        sent_i = ax.dsl.full((1,), ax.int32, bank_blks)
        thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)
        for r in range(rows):
            sc_r = best_sc_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
            id_r = best_id_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
            rel_r = ax.dsl.sub(id_r, base_i, output_dtype=ax.int32)
            in_lo = ax.dsl.clip(ax.dsl.add(rel_r, one_i, output_dtype=ax.int32), min=0, max=1)
            in_hi = ax.dsl.clip(ax.dsl.sub(blks_i, rel_r, output_dtype=ax.int32), min=0, max=1)
            v_sc = ax.dsl.cast(ax.dsl.clip(ax.dsl.add(sc_r, thresh_f, output_dtype=ax.fp32), min=0.0, max=1.0), dtype=ax.int32)
            v_i = ax.dsl.mul(ax.dsl.mul(in_lo, in_hi, output_dtype=ax.int32), v_sc, output_dtype=ax.int32)
            inv_vi = ax.dsl.sub(one_i, v_i, output_dtype=ax.int32)
            safe_rel = ax.dsl.clip(rel_r, min=0, max=bank_blks - 1)
            idx_r = ax.dsl.add(ax.dsl.mul(safe_rel, v_i, output_dtype=ax.int32), ax.dsl.mul(sent_i, inv_vi, output_dtype=ax.int32), output_dtype=ax.int32)
            w_r = ax.dsl.mul(ax.dsl.cast(v_i, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, float(1 << r)), output_dtype=ax.fp32)
            ax.dsl.index_add(w_r, idx_r, dim=0, r=b_bits)
        real_bits = b_bits[0:bank_blks]
        uniq_loc, n_u = ax.dsl.nonzero(ax.dsl.cast(real_bits, dtype=ax.int32))
        u4k_loc = uniq_loc[0:QSA_SPARSE_MAX_UNIQ]
        b4k_loc = ax.dsl.index_select(real_bits, ax.dsl.clip(u4k_loc, min=0, max=bank_blks - 1), dim=0)
        return ax.dsl.add(u4k_loc, base_i, output_dtype=ax.int32), b4k_loc, ax.dsl.cast(n_u, dtype=ax.int32)

    u_bk, b_bk, nu_bk = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i, _dedup_bank_once, u_init, b_init, nu_init, unroll_factor=1)
    ax.dsl.move(u_bk.reshape(1, QSA_SPARSE_MAX_UNIQ), r=bk_u_sh[core : core + 1, :])
    ax.dsl.move(b_bk.reshape(1, QSA_SPARSE_MAX_UNIQ), r=bk_b_sh[core : core + 1, :])
    ax.dsl.move(nu_bk, r=bk_n_sh[core : core + 1])
    axd.pub(bk_u_sh); axd.pub(bk_b_sh); axd.pub(bk_n_sh)
    bk_u_sh = axd.sub(bk_u_sh); bk_b_sh = axd.sub(bk_b_sh); bk_n_sh = axd.sub(bk_n_sh)

    ns_loc = ax.dsl.create_tensor((CORES,), ax.int32)
    bku_loc = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.int32)
    bkb_loc = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.fp32)
    ax.dsl.move(bk_n_sh, r=ns_loc); ax.dsl.move(bk_u_sh, r=bku_loc); ax.dsl.move(bk_b_sh, r=bkb_loc)

    def _pack_once(_i, _u, _b, _nu):
        n0, n1, n2, n3 = ns_loc[0:1], ns_loc[1:2], ns_loc[2:3], ns_loc[3:4]
        offs = [zero_i, n0, ax.dsl.add(n0, n1, output_dtype=ax.int32), ax.dsl.add(ax.dsl.add(n0, n1, output_dtype=ax.int32), n2, output_dtype=ax.int32)]
        ns_l = [n0, n1, n2, n3]
        tot_n = ax.dsl.add(offs[3], n3, output_dtype=ax.int32)
        packed_u = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ + 1,), ax.int32)
        packed_b = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ + 1,), ax.fp32)
        lanes_4k = ax.dsl.from_numpy(np.arange(QSA_SPARSE_MAX_UNIQ, dtype=np.int32))
        sent_4k = ax.dsl.full((1,), ax.int32, QSA_SPARSE_MAX_UNIQ)
        for bk in range(CORES):
            in_bk = ax.dsl.clip(ax.dsl.sub(ns_l[bk], lanes_4k, output_dtype=ax.int32), min=0, max=1)
            inv_in = ax.dsl.sub(one_i, in_bk, output_dtype=ax.int32)
            dst_pos = ax.dsl.clip(ax.dsl.add(offs[bk], lanes_4k, output_dtype=ax.int32), min=0, max=QSA_SPARSE_MAX_UNIQ - 1)
            dst_idx = ax.dsl.add(ax.dsl.mul(dst_pos, in_bk, output_dtype=ax.int32), ax.dsl.mul(sent_4k, inv_in, output_dtype=ax.int32), output_dtype=ax.int32)
            ax.dsl.scatter(bku_loc[bk : bk + 1, :].reshape(QSA_SPARSE_MAX_UNIQ), dst_idx, dim=0, r=packed_u)
            ax.dsl.scatter(bkb_loc[bk : bk + 1, :].reshape(QSA_SPARSE_MAX_UNIQ), dst_idx, dim=0, r=packed_b)
        return packed_u[0:QSA_SPARSE_MAX_UNIQ], packed_b[0:QSA_SPARSE_MAX_UNIQ], tot_n

    uniq_b, uniq_bits, n_uniq_i = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i, _pack_once, u_init, b_init, nu_init, unroll_factor=1)

    tb_sz = 128
    tb_half = tb_sz // 2
    tb_tok = tb_sz * QSA_COMPRESS
    n_btiles = ax.dsl.mul(sparse_sel, ax.dsl.floor(ax.dsl.mul(ax.dsl.add(n_uniq_i, ax.dsl.full((1,), ax.int32, tb_sz - 1), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / tb_sz), output_dtype=ax.fp32)), output_dtype=ax.int32)
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    bpg_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    inv_p2 = ax.dsl.from_numpy(np.array([1.0 / (1 << r) for r in range(rows)], dtype=np.float32).reshape(rows, 1))
    half_f = ax.dsl.full((1,), ax.fp32, 0.5)
    two_f = ax.dsl.full((1,), ax.fp32, 2.0)
    max_u = ax.dsl.maximum(ax.dsl.sub(n_uniq_i, one_i, output_dtype=ax.int32), zero_i)

    kv_sh = ax.dsl.create_tensor((2, tb_sz, QSA_COMPRESS, QSA_HKV, QSA_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_kv_{tag}")
    kv_plane_own = core // 2
    blk_sl_own = slice((core % 2) * tb_half, (core % 2 + 1) * tb_half)
    kv_plane_off_i = ax.dsl.full((1,), ax.int32, kv_plane_own * QSA_BLOCKS_PER_PAGE)

    def _btile_body(bt_idx, m_c, l_c, o_c):
        u_offs = ax.dsl.add(ax.dsl.mul(bt_idx, tb_i, output_dtype=ax.int32), tb_lanes, output_dtype=ax.int32)
        u_in_f = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(n_uniq_i, u_offs, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32)
        safe_u = ax.dsl.minimum(u_offs, max_u)
        b_ids = ax.dsl.index_select(uniq_b, safe_u, dim=0)
        bits_64 = ax.dsl.index_select(uniq_bits, safe_u, dim=0)

        q0 = ax.dsl.floor(ax.dsl.mul(bits_64.reshape(1, tb_sz), inv_p2, output_dtype=ax.fp32))
        q1 = ax.dsl.floor(ax.dsl.mul(q0, half_f, output_dtype=ax.fp32))
        rm_64 = ax.dsl.mul(ax.dsl.sub(q0, ax.dsl.mul(q1, two_f, output_dtype=ax.fp32), output_dtype=ax.fp32), u_in_f.reshape(1, tb_sz), output_dtype=ax.fp32)
        rm_256 = ax.dsl.expand(rm_64.reshape(rows, tb_sz, 1), shape=(rows, tb_sz, QSA_COMPRESS)).reshape(rows, tb_tok)
        mask_2d = ax.dsl.mul(ax.dsl.sub(one_f, rm_256, output_dtype=ax.fp32), neg_inf, output_dtype=ax.fp32)

        b_own = b_ids[blk_sl_own]
        l_pg = ax.dsl.floor(ax.dsl.mul(b_own, inv_bpg_f, output_dtype=ax.fp32))
        in_pg_b = ax.dsl.sub(b_own, ax.dsl.mul(l_pg, bpg_i, output_dtype=ax.int32), output_dtype=ax.int32)
        p_slot = ax.dsl.index_select(layer_pages, l_pg, dim=0)
        blk_idx = ax.dsl.add(ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), kv_plane_off_i, output_dtype=ax.int32), in_pg_b, output_dtype=ax.int32)
        blk_data = ax.dsl.index_select(block_cache, blk_idx, dim=0)
        ax.dsl.move(blk_data.reshape(1, tb_half, QSA_COMPRESS, QSA_HKV, QSA_D), r=kv_sh[kv_plane_own : kv_plane_own + 1, blk_sl_own, :, :, :])
        kv_synced = pub_sub(kv_sh)
        kt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        vt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        ax.dsl.move(kv_synced[0:1, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=kt_loc)
        ax.dsl.move(kv_synced[1:2, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=vt_loc)
        return _online_merge(q_flat, kt_loc.reshape(tb_tok, QSA_D), vt_loc.reshape(tb_tok, QSA_D), mask_2d, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i, _btile_body, m_acc, l_acc, o_acc, unroll_factor=2)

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
        tk_rows = ax.dsl.add(ax.dsl.add(ax.dsl.mul(tp_slot, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(tin_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32), kh_i, output_dtype=ax.int32)
        tkt = ax.dsl.index_select(flat_cache, tk_rows, dim=0)
        tvt = ax.dsl.index_select(flat_cache, ax.dsl.add(tk_rows, val_off_i, output_dtype=ax.int32), dim=0)
        t_mask = ax.dsl.expand(ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4), shape=(rows, 4))
        return _online_merge(q_flat, tkt, tvt, t_mask, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i, _sparse_tail_once, m_acc, l_acc, o_acc, unroll_factor=1)

    # 5) Final in-OCM causal attention over current T=8 tokens
    tri_mask = ax.dsl.from_numpy(np.where(np.arange(rows)[:, None] >= np.arange(rows)[None, :], 0.0, MASK_NEG_INF).astype(np.float32))
    m_acc, l_acc, o_acc = _online_merge(q_flat, k_cur, v_cur, tri_mask, m_acc, l_acc, o_acc)

    safe_l = ax.dsl.maximum(l_acc, ax.dsl.full((1,), ax.fp32, 1e-20))
    attn_loc = ax.dsl.transpose(ax.dsl.div(o_acc, safe_l, output_dtype=ax.bf16).reshape(QSA_HQ_PER_CORE, rows, QSA_D), perm=(1, 0, 2))
    gated_c = ax.dsl.mul(attn_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1536)

    # 6) Column-parallel NVFP4 W_o using exact dense.bin layout [12, 4_oc_tiles, 6_ic_tiles, 640, 1024]!
    g_sh = ax.dsl.create_tensor((rows, 6144), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_g_{tag}")
    ax.dsl.move(gated_c, r=g_sh[:, core * 1536 : (core + 1) * 1536])
    axd.pub(g_sh)
    # Overlap first W_o tile (368 KB) load with g_sh cross-core sync!
    wo_cur = ld_dyn0(w_o[:, core : core + 1, 0:1, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 1024)
    wos_cur = ld_dyn0(w_o_s[:, core : core + 1, 0:1, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 64)
    g_sh = axd.sub(g_sh)
    g_full = ax.dsl.create_tensor((rows, 6144), ax.bf16)
    ax.dsl.move(g_sh, r=g_full)

    wo_acc = ax.dsl.zeros((rows, HIDDEN_PER_CORE), ax.fp32)
    # Software-pipelined 1-ahead prefetch across the 6 368 KB IC tiles
    for ic_t in range(6):
        if ic_t + 1 < 6:
            wo_nxt = ld_dyn0(w_o[:, core : core + 1, ic_t + 1 : ic_t + 2, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 1024)
            wos_nxt = ld_dyn0(w_o_s[:, core : core + 1, ic_t + 1 : ic_t + 2, :, :], qsa_idx).reshape(HIDDEN_PER_CORE, 64)
        wo_acc = ax.dsl.add(wo_acc, _mm_nvfp4(g_full[:, ic_t * 1024 : (ic_t + 1) * 1024], wo_cur, wos_cur, s2_o, out_dtype=ax.fp32), output_dtype=ax.fp32)
        if ic_t + 1 < 6:
            wo_cur, wos_cur = wo_nxt, wos_nxt

    wo_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_o_{tag}")
    ax.dsl.move(ax.dsl.cast(wo_acc, dtype=ax.bf16), r=wo_sh[:, core * HIDDEN_PER_CORE : (core + 1) * HIDDEN_PER_CORE])
    wo_sh = pub_sub(wo_sh)
    qsa_out = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(wo_sh, r=qsa_out)

    # 7) Deferred post-barrier scatter of current T=8 K/V into qsa_cache
    if core == 0 or core == 2:
        zero_gate = ax.dsl.clip(ax.dsl.sub(qsa_out[0:1, 0:1], qsa_out[0:1, 0:1], output_dtype=ax.bf16), min=0.0, max=0.0)
        tok_r = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
        clamped_r = ax.dsl.minimum(tok_r, ax.dsl.maximum(ax.dsl.sub(valid_tokens, one_i, output_dtype=ax.int32), zero_i))
        ks_w = ax.dsl.add(ax.dsl.index_select(k_cur, clamped_r, dim=0), zero_gate, output_dtype=ax.bf16)
        vs_w = ax.dsl.add(ax.dsl.index_select(v_cur, clamped_r, dim=0), zero_gate, output_dtype=ax.bf16)
        abs_slot = ax.dsl.add(cache_location[1:2], clamped_r, output_dtype=ax.int32)
        p_inc = ax.dsl.floor(ax.dsl.mul(abs_slot, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
        in_pg = ax.dsl.sub(abs_slot, ax.dsl.mul(p_inc, page_i, output_dtype=ax.int32), output_dtype=ax.int32)
        max_lp = ax.dsl.full((1,), ax.int32, pages.shape[0] - 1)
        l_pg_r = ax.dsl.minimum(ax.dsl.add(cache_location[0:1], p_inc, output_dtype=ax.int32), max_lp)
        phys_r = ax.dsl.index_select(layer_pages, l_pg_r, dim=0)
        k_idx = ax.dsl.add(ax.dsl.add(ax.dsl.mul(phys_r, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(in_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32), kh_i, output_dtype=ax.int32)
        v_idx = ax.dsl.add(k_idx, val_off_i, output_dtype=ax.int32)
        ax.dsl.select_scatter(ks_w, k_idx, dim=0, r=flat_cache)
        ax.dsl.select_scatter(vs_w, v_idx, dim=0, r=flat_cache)

    return qsa_out


# ---------------------------------------------------------------------------
# 4. 100% Lossless EP-4 MoE Verify8 (512 experts, top-10, 3 segments)
# ---------------------------------------------------------------------------

def moe_verify8_layer(
    x_mixed,          # [T, 2560] BF16 OCM
    bank_idx,         # [1] INT32 (0..35 for GDN, 0..11 for QSA)
    seg_blk_idx,      # [1] INT32 (0..3 within current expert segment)
    verify_rows,      # [1] INT32 (1..8)
    w_route, w_route_s, w_route_s2,  # [L, 512, 2560] BF16, [L, 512, 1] F32, [L, 1] F32
    w_sh_gate,                       # [L, 2560, 1] BF16 (pf.* contiguous!)
    w_sh_gp, w_sh_gp_s, s2_sh_gp,    # [L, 640, 2560] NVFP4, [L, 640, 160] E4M3, [1] F32 scalar (already indexed!)
    w_sh_up, w_sh_up_s, s2_sh_up,
    w_sh_dn, w_sh_dn_s, s2_sh_dn,
    # Routed experts for this segment & phase ([4, 512, ...]) + full layer scales ([L, 512, ...])
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,
    core, tag, rows=T,
):
    e_per_core = MOE_EXPERTS // CORES  # 128
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))  # 160
    h_sl = slice(core * HIDDEN_PER_CORE, (core + 1) * HIDDEN_PER_CORE)  # 640

    # 1) Router [T, 128] + Shared Gate/Up [T, 160] (overlap sh_gp/sh_up loads with router matmul!)
    wr_c = ld_dyn0(w_route[:, e_sl, :], bank_idx)
    wrs_c = ld_dyn0(w_route_s[:, e_sl, :], bank_idx).reshape(1, e_per_core)
    wrs2 = ld_dyn0(w_route_s2, bank_idx)
    sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], bank_idx)
    sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], bank_idx)
    sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], bank_idx)
    sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], bank_idx)
    r_sc = ax.dsl.mul(wrs_c, wrs2, output_dtype=ax.fp32)
    r_loc = ax.dsl.mul(ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32), r_sc, output_dtype=ax.fp32)

    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_nvfp4(x_mixed, sh_gp_w, sh_gp_s, s2_sh_gp, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_nvfp4(x_mixed, sh_up_w, sh_up_s, s2_sh_up, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )

    r_sh = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], bank_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], bank_idx)
    sh_g_w = ld_dyn0(w_sh_gate, bank_idx)
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    # 2) Zero-barrier Shared Down + Router Top-10 + Nonzero dedup
    sh_out_c = _mm_nvfp4(sh_act_full, sh_dn_w, sh_dn_s, s2_sh_dn, out_dtype=ax.fp32)
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)
    z_slice = ax.dsl.zeros((rows, HIDDEN_PER_CORE), ax.fp32)
    acc_init = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)

    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    row_active_i = ax.dsl.clip(ax.dsl.sub(verify_rows, row_idx_v, output_dtype=ax.int32), min=0, max=1)
    top_w_m = ax.dsl.mul(top_w, ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1), output_dtype=ax.fp32)

    t_i = ax.dsl.full((1,), ax.int32, rows)
    top_id_t = ax.dsl.transpose(top_id, perm=(1, 0))    # [10, 8] INT32 (row=8 int32 = 32B compact!)
    top_w_t = ax.dsl.transpose(top_w_m, perm=(1, 0))    # [10, 8] FP32 (row=8 fp32 = 32B compact!)
    w_table = ax.dsl.zeros((MOE_EXPERTS, rows), ax.fp32)
    pres_i32 = ax.dsl.zeros((MOE_EXPERTS, rows), ax.int32)
    w_flat = w_table.reshape(MOE_EXPERTS * rows)
    p_flat = pres_i32.reshape(MOE_EXPERTS * rows)
    for k in range(MOE_TOPK):
        ek = top_id_t[k : k + 1, :].reshape(rows)
        wk = top_w_t[k : k + 1, :].reshape(rows)
        lin_k = ax.dsl.add(ax.dsl.mul(ek, t_i, output_dtype=ax.int32), row_idx_v, output_dtype=ax.int32)
        ax.dsl.scatter(wk, lin_k, dim=0, r=w_flat)
        ax.dsl.scatter(row_active_i, lin_k, dim=0, r=p_flat)
    e_counts = ax.dsl.sum(pres_i32, dim=1, keepdim=False, output_dtype=ax.int32)
    active_ids, active_cnt = ax.dsl.nonzero(e_counts)
    active_cnt_i = ax.dsl.cast(active_cnt, dtype=ax.int32)

    # 3) EP-4 Round-Robin Expert Loop (seg_blk_idx selects into [4, 512, ...], bank_idx into [L, 512, ...])
    n_seg_e = w_exp_gu.shape[0] * MOE_EXPERTS
    n_lay_e = w_exp_gu_s.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_seg_e, 2 * MOE_INTER, HIDDEN)
    dn_flat = w_exp_dn.reshape(n_seg_e, HIDDEN, MOE_INTER)
    gus_flat = w_exp_gu_s.reshape(n_lay_e, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_lay_e, 2)
    dns_flat = w_exp_dn_s.reshape(n_lay_e, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_lay_e, 1)

    e_stride = ax.dsl.full((1,), ax.int32, MOE_EXPERTS)
    seg_base = ax.dsl.mul(seg_blk_idx, e_stride, output_dtype=ax.int32)
    lay_base = ax.dsl.mul(bank_idx, e_stride, output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    eight_i = ax.dsl.full((1,), ax.int32, 2 * CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    core_plus4_i = ax.dsl.full((1,), ax.int32, core + CORES)
    core_trips = ax.dsl.maximum(
        ax.dsl.floor(ax.dsl.mul(ax.dsl.add(active_cnt_i, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32), ax.dsl.full((1,), ax.fp32, 1.0 / CORES), output_dtype=ax.fp32)),
        zero_i,
    )
    n_pairs = ax.dsl.floor(ax.dsl.mul(core_trips, ax.dsl.full((1,), ax.fp32, 0.5), output_dtype=ax.fp32))
    rem_trips = ax.dsl.sub(core_trips, ax.dsl.mul(n_pairs, two_i, output_dtype=ax.int32), output_dtype=ax.int32)

    # Zero-spill 2-expert software-pipelined pair loop (peak live weights = 2.64 MiB):
    #   w_dn0 || gu0, w_gu1 || dn0, w_dn1 || gu1 -> 75% of expert DMA overlapped with zero loop-carried weight state!
    def _ep4_pair_body(p_idx, acc_cur):
        base_u = ax.dsl.mul(p_idx, eight_i, output_dtype=ax.int32)
        u0 = ax.dsl.add(base_u, core_i, output_dtype=ax.int32)
        u1 = ax.dsl.add(base_u, core_plus4_i, output_dtype=ax.int32)
        e0 = ax.dsl.index_select(active_ids, u0, dim=0)
        e1 = ax.dsl.index_select(active_ids, u1, dim=0)
        se0 = ax.dsl.add(seg_base, e0, output_dtype=ax.int32)
        le0 = ax.dsl.add(lay_base, e0, output_dtype=ax.int32)
        se1 = ax.dsl.add(seg_base, e1, output_dtype=ax.int32)
        le1 = ax.dsl.add(lay_base, e1, output_dtype=ax.int32)

        # Expert 0: load w_gu0 + w_dn0 (2.64 MiB) -> compute gu0 while w_dn0 finishes streaming
        w_gu0 = ax.dsl.index_select(gu_flat, se0, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu0 = ax.dsl.index_select(gus_flat, le0, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu0 = ax.dsl.index_select(gus2_flat, le0, dim=0).reshape(2)
        w_dn0 = ax.dsl.index_select(dn_flat, se0, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn0 = ax.dsl.index_select(dns_flat, le0, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn0 = ax.dsl.index_select(dns2_flat, le0, dim=0).reshape(1)
        rw0 = ax.dsl.index_select(w_table, e0, dim=0).reshape(rows, 1)

        gu_raw0 = _mm_nvfp4(x_mixed, w_gu0, s_gu0, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
        g_val0 = ax.dsl.mul(gu_raw0[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu0[0:1], output_dtype=ax.bf16)
        u_val0 = ax.dsl.mul(gu_raw0[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu0[1:2], output_dtype=ax.bf16)
        act0 = ax.dsl.mul(ax.dsl.silu(g_val0, output_dtype=ax.bf16), u_val0, output_dtype=ax.bf16)

        # w_gu0/s_gu0 now dead! Prefetch w_gu1/s_gu1 (1.76 MiB) BEFORE dn0 (peak = 0.88 + 1.76 = 2.64 MiB!)
        w_gu1 = ax.dsl.index_select(gu_flat, se1, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu1 = ax.dsl.index_select(gus_flat, le1, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu1 = ax.dsl.index_select(gus2_flat, le1, dim=0).reshape(2)

        dn_val0 = _mm_nvfp4(act0, w_dn0, s_dn0, s2_dn0, out_dtype=ax.fp32)
        acc0 = ax.dsl.add(acc_cur, ax.dsl.mul(dn_val0, rw0, output_dtype=ax.fp32), output_dtype=ax.fp32)

        # w_dn0/s_dn0 now dead! Prefetch w_dn1/s_dn1 (0.88 MiB) BEFORE gu1 (peak = 1.76 + 0.88 = 2.64 MiB!)
        w_dn1 = ax.dsl.index_select(dn_flat, se1, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn1 = ax.dsl.index_select(dns_flat, le1, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn1 = ax.dsl.index_select(dns2_flat, le1, dim=0).reshape(1)
        rw1 = ax.dsl.index_select(w_table, e1, dim=0).reshape(rows, 1)

        gu_raw1 = _mm_nvfp4(x_mixed, w_gu1, s_gu1, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
        g_val1 = ax.dsl.mul(gu_raw1[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu1[0:1], output_dtype=ax.bf16)
        u_val1 = ax.dsl.mul(gu_raw1[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu1[1:2], output_dtype=ax.bf16)
        act1 = ax.dsl.mul(ax.dsl.silu(g_val1, output_dtype=ax.bf16), u_val1, output_dtype=ax.bf16)
        dn_val1 = _mm_nvfp4(act1, w_dn1, s_dn1, s2_dn1, out_dtype=ax.fp32)
        return (ax.dsl.add(acc0, ax.dsl.mul(dn_val1, rw1, output_dtype=ax.fp32), output_dtype=ax.fp32),)

    def _ep4_tail_body(_t_idx, acc_cur):
        u_idx = ax.dsl.add(ax.dsl.mul(n_pairs, eight_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
        e_id = ax.dsl.index_select(active_ids, u_idx, dim=0)
        se_id = ax.dsl.add(seg_base, e_id, output_dtype=ax.int32)
        le_id = ax.dsl.add(lay_base, e_id, output_dtype=ax.int32)

        w_gu = ax.dsl.index_select(gu_flat, se_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
        w_dn = ax.dsl.index_select(dn_flat, se_id, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)
        rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)

        gu_raw = _mm_nvfp4(x_mixed, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)
        g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
        u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
        act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)
        dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)
        return (ax.dsl.add(acc_cur, ax.dsl.mul(dn_val, rw_e, output_dtype=ax.fp32), output_dtype=ax.fp32),)

    (acc_p,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, n_pairs, one_i, _ep4_pair_body, acc_init, unroll_factor=1)
    (acc_c,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero_i, rem_trips, one_i, _ep4_tail_body, acc_p, unroll_factor=1)

    out_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_out_{tag}")
    ax.dsl.move(acc_c.reshape(1, rows, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 5. Fused Streaming NVFP4 LM Head + Online 4-Core Argmax (zero-copy dense.bin!)
# ---------------------------------------------------------------------------

def streaming_lm_head_argmax(
    h_final, lm_head_w, lm_head_s, lm_head_s2, core,
    argmax_ids_out, argmax_vals_out, rows=T, tile_n=1024, unroll_n=2,
):
    vocab = lm_head_w.shape[0]
    total_tiles = math.ceil(vocab / tile_n)
    total_groups = total_tiles // unroll_n
    s2 = ax.dsl.load(lm_head_s2)

    one_i = ax.dsl.full((1,), ax.int32, 1)
    run_v = ax.dsl.full((rows, 1), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.zeros((rows, 1), ax.int32)

    def _merge(sc, col_start):
        cat_v = ax.dsl.concat(run_v, sc, dim=-1)
        new_v, pick = ax.dsl.topk(cat_v, k=1, dim=-1)
        ax.dsl.move(new_v, r=run_v)
        is_new = ax.dsl.clip(pick, min=0, max=1)
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, one_i, output_dtype=ax.int32), ax.dsl.full((1,), ax.int32, col_start), output_dtype=ax.int32)
        merged = ax.dsl.add(ax.dsl.mul(run_id, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        ax.dsl.move(merged, r=run_id)

    # 1-ahead software-pipelined tile streaming across core's owned tiles (peak = 2 tiles = 2.94 MiB, 60/61 overlapped!)
    my_tiles = list(range(core, total_tiles, CORES))
    off0 = my_tiles[0] * tile_n
    end0 = min(vocab, off0 + tile_n)
    w_cur = ax.dsl.load(lm_head_w[off0:end0, :])
    s_cur = ax.dsl.load(lm_head_s[off0:end0, :])
    for idx, t_idx in enumerate(my_tiles):
        off = t_idx * tile_n
        if idx + 1 < len(my_tiles):
            nxt_off = my_tiles[idx + 1] * tile_n
            nxt_end = min(vocab, nxt_off + tile_n)
            w_nxt = ax.dsl.load(lm_head_w[nxt_off:nxt_end, :])
            s_nxt = ax.dsl.load(lm_head_s[nxt_off:nxt_end, :])
        _merge(_mm_nvfp4(h_final, w_cur, s_cur, s2, out_dtype=ax.fp32), off)
        if idx + 1 < len(my_tiles):
            w_cur, s_cur = w_nxt, s_nxt

    sh_v = ax.dsl.create_tensor((rows, CORES), ax.fp32, ax.MemoryType.SHARED_OCM, name="v8_am_v")
    sh_i = ax.dsl.create_tensor((rows, CORES), ax.int32, ax.MemoryType.SHARED_OCM, name="v8_am_i")
    ax.dsl.move(run_v, r=sh_v[:, core : core + 1])
    ax.dsl.move(run_id, r=sh_i[:, core : core + 1])
    axd.pub(sh_v); axd.pub(sh_i)
    sh_v = axd.sub(sh_v); sh_i = axd.sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((rows, CORES), ax.fp32)
        all_i = ax.dsl.create_tensor((rows, CORES), ax.int32)
        ax.dsl.move(sh_v, r=all_v); ax.dsl.move(sh_i, r=all_i)
        fv, fo = ax.dsl.topk(all_v, k=1, dim=-1)
        fi = ax.dsl.gather(all_i, fo, dim=-1)
        ax.dsl.store(fi.reshape(rows), r=argmax_ids_out)
        ax.dsl.store(fv.reshape(rows), r=argmax_vals_out)
