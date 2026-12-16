"""Clean-slate 4-core AX-DSL building blocks for Qwen4-35B-A3B Lossless Verify8 on AX8860P.

Drop-in compatible with qwen4exp-banks.bin, qwen4exp-gdn-nvfp4.bin, and the existing
prefill/decode state pool (gdn_state, gdn_conv, ple_state, qsa_cache, qsa_index_cache,
qsa_raw_tail, pages).

Design highlights:
  1. Branch-Parallel Hyper-Connections (HC): Core c owns residual branch c ([8, 2048] FP32)
     privately in OCM across all 40 layers -> 0 residual SHARED_OCM ping-pong, 1 contiguous
     w_up DMA per core, 100% local RMSNorm and hc_write.
  2. Full-FP32 Rank-1 Delta GDN: Prologue replays nprev (0..8) accepted rank-1 deltas into
     gdn_state + commits gdn_conv in pure FP32 (~11.8 MB delta vs Junda's 503 MB full-state
     snapshots), then runs 2 batched GEMMs (K@S, Q@S) + pure-FP32 8-step WY forward
     substitution (zero BF16 inverse, zero 1e33 NaN risk).
  3. Truly Batched T=8 Tiled Causal QSA:
     - Dense (kv_length <= 2048): contiguous 256-slot page loads shared across all 8 rows
       x 4 heads ([32, 256] @ [256, 256]^T -> 8x less KV DDR traffic).
     - Sparse (kv_length > 2048): 4-core parallel windowed indexer + exact ax.dsl.nonzero
       union across all 8 rows' top-512 blocks, sharing K/V loads across all 8 rows while
       enforcing each row's exact per-row top-512 mask!
     - Post-barrier qsa_cache scatter (zero cross-block write/read race).
  4. 100% Lossless EP-4 MoE: Exact top-8 routing (NO cap16!), dynamic verify_rows (1..8)
     masking, ax.dsl.nonzero deduplicated active expert list, round-robin 4-core EP-4 loop
     with ZERO cross-core barriers inside the expert loop.
  5. Safe AX-DSL primitives everywhere: explicit sigmoid_exp (avoids ax.dsl.sigmoid bug),
     ax.dsl.concat (avoids partial-slice local races), _sync_before_cf across control-flow
     blocks, and >4 GiB extent-safe index_select for moe_expert_* / qsa_cache.
"""
from __future__ import annotations

import math
import os
import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

T = 8
CORES = 4
HIDDEN = 2048
HC_BRANCHES = 4
HC_LOWRANK = 256

GDN_LAYERS = 30
GDN_HK = 16
GDN_HV = 32
GDN_D = 128
GDN_HV_PER_CORE = GDN_HV // CORES  # 8
GDN_HK_PER_CORE = GDN_HK // CORES  # 4
GDN_Q_WIDTH = GDN_HK * GDN_D       # 2048
GDN_V_WIDTH = GDN_HV * GDN_D       # 4096
GDN_CONV_WIDTH = GDN_Q_WIDTH * 2 + GDN_V_WIDTH  # 8192

QSA_LAYERS = 10
QSA_HQ = 16
QSA_HKV = 2
QSA_D = 256
QSA_HQ_PER_CORE = QSA_HQ // CORES  # 4
QSA_ROTARY = 64
QSA_IDX_H = 4
QSA_IDX_D = 128
QSA_COMPRESS = 4
QSA_TOPK_BLOCKS = 512
QSA_PAGE = 256
QSA_BLOCKS_PER_PAGE = QSA_PAGE // QSA_COMPRESS  # 64
QSA_INDEX_WIN_PAGES = 32      # 32 pages = 2,048 blocks per window (4-core sharded -> 8 windows/core @ 256K!)
QSA_SPARSE_MAX_BLOCKS = 65536 # Exact full 262,144-token coverage (1024 pages x 64 blocks, ZERO clipping!)
QSA_SPARSE_MAX_UNIQ = 4096    # Upper bound on union of 8 rows x 512 blocks
QSA_SPARSE_TILE_BLOCKS = 64   # 64 blocks = 256 tokens per batched sparse KV tile

MOE_EXPERTS = 256
MOE_TOPK = 8
MOE_INTER = 512
MOE_SH_INTER = 512

PLE_KERN = 4
PLE_DIL = 3
PLE_HIST = (PLE_KERN - 1) * PLE_DIL  # 9

MASK_NEG_INF = -1.0e30


# ---------------------------------------------------------------------------
# Safe AX-DSL Primitives
# ---------------------------------------------------------------------------

def sigmoid_exp(x, dtype=ax.fp32):
    """Numerically explicit 1 / (1 + exp(-x)) avoiding ax.dsl.sigmoid lowering bug."""
    neg = ax.dsl.mul(ax.dsl.cast(x, dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    e = ax.dsl.exp(neg, output_dtype=ax.fp32)
    one = ax.dsl.full((1,), ax.fp32, 1.0)
    return ax.dsl.div(one, ax.dsl.add(one, e, output_dtype=ax.fp32), output_dtype=dtype)


def ld_dyn0(bank, idx):
    """Load bank[idx] along axis 0, automatically using index_select for >4 GiB extents."""
    _, extent = bank.span(alignment=1)
    if extent >= (1 << 32) or (bank.bit_strides[0] // 8) >= (1 << 32):
        return ax.dsl.index_select(bank, idx, dim=0).reshape(*bank.shape[1:])
    return ax.dsl.dynamic_ld(bank, idx, dim=(0,), output_shape=(1, *bank.shape[1:])).reshape(*bank.shape[1:])


def pub_sub(t):
    """Publish and subscribe a SHARED_OCM or DDR tensor within the same block."""
    axd.pub(t)
    return axd.sub(t)


def sync_before_cf(tensors, dep_scalar):
    """Force hardware cross-core pub/sub edges before entering range/switch/if_op."""
    for t in tensors:
        axd.pub(t)
    subs = [axd.sub(t) for t in tensors]
    zero_i = ax.dsl.zeros((1,), ax.int32)
    acc = zero_i
    for t in subs:
        # Probe 16 elements along last dim (32B aligned for bf16, 64B for i32/f32)
        n_el = min(16, t.shape[-1])
        idx = (slice(0, 1),) * (len(t.shape) - 1) + (slice(0, n_el),)
        probe = ax.dsl.load(t[idx]) if t.memory_type == ax.MemoryType.DDR else t[idx]
        s = ax.dsl.sum(ax.dsl.cast(probe.reshape(n_el), dtype=ax.fp32), dim=0, output_dtype=ax.fp32).reshape(1)
        acc = ax.dsl.add(acc, ax.dsl.mul(ax.dsl.cast(s, dtype=ax.int32), zero_i, output_dtype=ax.int32), output_dtype=ax.int32)
    return ax.dsl.add(dep_scalar, acc, output_dtype=ax.int32)


def rmsnorm_fp32(x, gain_fp32, eps=1e-6, out_dtype=ax.bf16):
    """RMSNorm along last dim in FP32 with caller-supplied gain (1+w or w)."""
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
    """L2Norm along last dim in FP32, optionally fused with scalar scale (e.g. 1/sqrt(128))."""
    xf = ax.dsl.cast(x, dtype=ax.fp32) if x.dtype != ax.fp32 else x
    sq = ax.dsl.sum(ax.dsl.mul(xf, xf, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32)
    denom = ax.dsl.sqrt(ax.dsl.add(sq, ax.dsl.full((1,), ax.fp32, eps), output_dtype=ax.fp32), output_dtype=ax.fp32)
    inv = ax.dsl.reciprocal(denom, output_dtype=ax.fp32)
    if scale != 1.0:
        inv = ax.dsl.mul(inv, ax.dsl.full((1,), ax.fp32, scale), output_dtype=ax.fp32)
    return ax.dsl.mul(xf, inv, output_dtype=out_dtype)


def apply_partial_rope_neox(x, cos_32, sin_32, rotary_dim=QSA_ROTARY):
    """Partial NeoX RoPE on x [T, H, D] BF16 with cos/sin [T, 1, 32] BF16 (atomic concat)."""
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


def _mm_mxfp8(x, w, ws, out_dtype=ax.bf16):
    return ax.dsl.matmul(x, w, w_scale=ws, transposed=True, output_dtype=out_dtype)


def _mm_nvfp4(x, w, ws, ws2, out_dtype=ax.bf16):
    return ax.dsl.matmul(x, w, w_scale=ws, w_scale2=ws2, transposed=True, output_dtype=out_dtype)


# ---------------------------------------------------------------------------
# 1. Branch-Parallel Hyper-Connections (HC) & PLE
# ---------------------------------------------------------------------------

def hc_read_bp(
    x_branch,        # [T, 2048] FP32 in core-private OCM (Core c owns branch c!)
    w_norm_bank,     # [40, 8192] FP32 (or [8192] FP32 if layer_idx is None)
    w_down_bank,     # [40, 256, 8192] FP8
    w_down_s_bank,   # [40, 256, 256] E8M0
    w_up_bank,       # [40, 8192, 256] FP8
    w_up_s_bank,     # [40, 8192, 8] E8M0
    w_inject_bank,   # [40, 4, 8192] BF16 (or None for final_hc)
    layer_idx,       # [1] INT32 scalar or None (if banks are already 1-layer)
    core,
    tag,
    rows=T,
):
    """Branch-parallel HC read: 0 residual ping-pong, 1 contiguous DMA per weight!

    Returns:
      mixed_full: [T, 2048] BF16 in core-private OCM (replicated on all 4 cores)
      w_inj_c:    [T, 1] FP32 in core-private OCM (this core's branch write weight, or None)
    """
    mixed_full, w_inj_c, _ = hc_read_bp_prefetch(
        x_branch, w_norm_bank, w_down_bank, w_down_s_bank, w_up_bank, w_up_s_bank, w_inject_bank,
        layer_idx, core, tag, rows=rows, prefetch_fn=None,
    )
    return mixed_full, w_inj_c


def hc_read_bp_prefetch(
    x_branch,        # [T, 2048] FP32 in core-private OCM (Core c owns branch c!)
    w_norm_bank,     # [40, 8192] FP32 (or [8192] FP32 if layer_idx is None)
    w_down_bank,     # [40, 256, 8192] FP8
    w_down_s_bank,   # [40, 256, 256] E8M0
    w_up_bank,       # [40, 8192, 256] FP8
    w_up_s_bank,     # [40, 8192, 8] E8M0
    w_inject_bank,   # [40, 4, 8192] BF16 (or None for final_hc)
    layer_idx,       # [1] INT32 scalar or None (if banks are already 1-layer)
    core,
    tag,
    rows=T,
    prefetch_fn=None,
):
    """Branch-parallel HC read overlapping wu_c load with red1_sh sync & optional next-block prefetch with red2_sh."""
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    s_sl = slice(core * (HIDDEN // 32), (core + 1) * (HIDDEN // 32))
    overlap_wu = os.environ.get("AXDSL_HC_OVERLAP_WU", "1") != "0"

    # Load core's branch weights (512 KB down + 16 KB inject first; wu_c overlapped with red1_sh sync!)
    if layer_idx is not None:
        wn_c = ld_dyn0(w_norm_bank[:, col_sl], layer_idx)          # [2048] FP32
        wd_c = ld_dyn0(w_down_bank[:, :, col_sl], layer_idx)       # [256, 2048] FP8
        wds_c = ld_dyn0(w_down_s_bank[:, :, s_sl], layer_idx)      # [256, 64] E8M0
        wi_c = ld_dyn0(w_inject_bank[:, :, col_sl], layer_idx) if w_inject_bank is not None else None
        if not overlap_wu:
            wu_c = ld_dyn0(w_up_bank[:, col_sl, :], layer_idx)
            wus_c = ld_dyn0(w_up_s_bank[:, col_sl, :], layer_idx)
    else:
        wn_c = ax.dsl.load(w_norm_bank[col_sl])
        wd_c = ax.dsl.load(w_down_bank[:, col_sl])
        wds_c = ax.dsl.load(w_down_s_bank[:, s_sl])
        wi_c = ax.dsl.load(w_inject_bank[:, col_sl]) if w_inject_bank is not None else None
        if not overlap_wu:
            wu_c = ax.dsl.load(w_up_bank[col_sl, :])
            wus_c = ax.dsl.load(w_up_s_bank[col_sl, :])

    # 1) Local RMSNorm over branch c with Qwen4 zero-centered gain (1 + wn_c)
    gain_c = ax.dsl.add(wn_c, ax.dsl.full((1,), ax.fp32, 1.0), output_dtype=ax.fp32).reshape(1, HIDDEN)
    xn_c = rmsnorm_fp32(x_branch, gain_c, eps=1e-6, out_dtype=ax.bf16)  # [T, 2048] BF16

    # 2) Partial low-rank down [T, 256] FP32 + partial inject [T, 4] FP32
    lo_c = _mm_mxfp8(xn_c, wd_c, wds_c, out_dtype=ax.fp32)  # [T, 256] FP32
    if wi_c is not None:
        inj_c = ax.dsl.matmul(xn_c, wi_c, transposed=True, output_dtype=ax.fp32)  # [T, 4] FP32
        pack_c = ax.dsl.concat(lo_c, inj_c, dim=-1)  # [T, 260] FP32
        pack_w = HC_LOWRANK + HC_BRANCHES
    else:
        pack_c = lo_c
        pack_w = HC_LOWRANK

    # Single tiny 4-core SHARED_OCM reduction: [4, T, 260] FP32
    red1_sh = ax.dsl.create_tensor((CORES, rows, pack_w), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"hc_r1_{tag}")
    ax.dsl.move(pack_c.reshape(1, rows, pack_w), r=red1_sh[core : core + 1, :, :])
    axd.pub(red1_sh)
    if overlap_wu:
        if layer_idx is not None:
            wu_c = ld_dyn0(w_up_bank[:, col_sl, :], layer_idx)
            wus_c = ld_dyn0(w_up_s_bank[:, col_sl, :], layer_idx)
        else:
            wu_c = ax.dsl.load(w_up_bank[col_sl, :])
            wus_c = ax.dsl.load(w_up_s_bank[col_sl, :])
    red1_sh = axd.sub(red1_sh)
    red1_loc = ax.dsl.create_tensor((CORES, rows, pack_w), ax.fp32)
    ax.dsl.move(red1_sh, r=red1_loc)
    red1_sum = ax.dsl.sum(red1_loc, dim=0, keepdim=False, output_dtype=ax.fp32)  # [T, pack_w] FP32

    inv4 = ax.dsl.full((1,), ax.fp32, 0.25)
    lo_full = ax.dsl.silu(ax.dsl.mul(red1_sum[:, :HC_LOWRANK], inv4, output_dtype=ax.bf16), output_dtype=ax.bf16)
    if wi_c is not None:
        inj_mine = red1_sum[:, HC_LOWRANK + core : HC_LOWRANK + core + 1]  # [T, 1] FP32
        w_inj_c = ax.dsl.mul(
            sigmoid_exp(ax.dsl.mul(inj_mine, inv4, output_dtype=ax.fp32), dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 2.0),
            output_dtype=ax.fp32,
        )  # [T, 1] FP32
    else:
        w_inj_c = None

    # 3) Local w_up [2048, 256] -> sigmoid_exp -> gated_c = xn_c * gate_c
    gate_logits_c = _mm_mxfp8(lo_full, wu_c, wus_c, out_dtype=ax.fp32)  # [T, 2048] FP32
    gate_c = sigmoid_exp(gate_logits_c, dtype=ax.bf16)                  # [T, 2048] BF16
    gated_c = ax.dsl.mul(xn_c, gate_c, output_dtype=ax.bf16)            # [T, 2048] BF16

    # 4) 4-core average -> mixed [T, 2048] BF16 (overlap next-block prefetch between pub & sub!)
    red2_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"hc_r2_{tag}")
    ax.dsl.move(gated_c.reshape(1, rows, HIDDEN), r=red2_sh[core : core + 1, :, :])
    axd.pub(red2_sh)
    prefetched = prefetch_fn() if prefetch_fn is not None else None
    red2_sh = axd.sub(red2_sh)
    red2_loc = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.bf16)
    ax.dsl.move(red2_sh, r=red2_loc)
    mixed_full = ax.dsl.mul(
        ax.dsl.sum(ax.dsl.cast(red2_loc, dtype=ax.fp32), dim=0, keepdim=False, output_dtype=ax.fp32),
        inv4,
        output_dtype=ax.bf16,
    )
    return mixed_full, w_inj_c, prefetched


def hc_write_bp(x_branch, block_out, w_inj_c):
    """100% local Branch-Parallel HC write (ZERO cross-core sync!)."""
    return ax.dsl.add(
        x_branch,
        ax.dsl.mul(ax.dsl.cast(block_out, dtype=ax.fp32), w_inj_c, output_dtype=ax.fp32),
        output_dtype=ax.fp32,
    )


def ple_bp(
    x_branch,         # [T, 2048] FP32 core-private OCM (Core c owns branch c)
    ple_embd,         # [1, T, 2048] BF16 DDR
    ple_key,          # [8192, 2048] FP8 DDR
    ple_key_s,        # [8192, 64] E8M0 DDR
    ple_value,        # [2048, 2048] FP8 DDR
    ple_value_s,      # [2048, 64] E8M0 DDR
    ple_norm_key,     # [8192] FP32 DDR
    ple_norm_query,   # [8192] FP32 DDR
    ple_norm_conv,    # [8192] FP32 DDR
    ple_conv,         # [8192, 1, 4] BF16 DDR
    ple_state_in,     # [1, 9, 8192] BF16 DDR (READ-ONLY! Host shifts by n_accepted!)
    ple_norm_out,     # [T, 8192] BF16 DDR output (for host to append accepted rows to ple_state!)
    core,
    rows=T,
):
    """Branch-Parallel PLE block (Layer 1): 100% local except 1 tiny value gather."""
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    v_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    emb = ax.dsl.load(ple_embd.reshape(rows, HIDDEN))  # [T, 2048] BF16

    # Value projection sharded across 4 cores ([512, 2048] = 1 MB per core) -> SHARED_OCM [T, 2048]
    wv_c = ax.dsl.load(ple_value[v_sl, :])
    wvs_c = ax.dsl.load(ple_value_s[v_sl, :])
    val_c = _mm_mxfp8(emb, wv_c, wvs_c, out_dtype=ax.bf16)  # [T, 512]
    val_sh = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, v_sl])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((rows, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)

    # Key projection for branch c in 2 tiles of 1024 (2 MB each -> fits OCM!)
    half = HIDDEN // 2
    k_tiles = []
    for t in range(2):
        ksl = slice(core * HIDDEN + t * half, core * HIDDEN + (t + 1) * half)
        wk = ax.dsl.load(ple_key[ksl, :])
        wks = ax.dsl.load(ple_key_s[ksl, :])
        k_tiles.append(_mm_mxfp8(emb, wk, wks, out_dtype=ax.bf16))
    key_c = ax.dsl.concat(k_tiles[0], k_tiles[1], dim=-1)  # [T, 2048] BF16

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)

    key_n = rmsnorm_fp32(key_c, g_key, eps=1e-6, out_dtype=ax.bf16)
    qry_n = rmsnorm_fp32(x_branch, g_qry, eps=1e-6, out_dtype=ax.bf16)

    # Match ple.py contrast score & signed sqrt gate
    dot = ax.dsl.sum(ax.dsl.mul(key_n, qry_n, output_dtype=ax.bf16), dim=-1, keepdim=True, output_dtype=ax.bf16)
    score = ax.dsl.mul(dot, ax.dsl.full((1,), ax.bf16, HIDDEN ** -0.5), output_dtype=ax.fp32)
    neg_sc = ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    abs_sc = ax.dsl.maximum(ax.dsl.maximum(score, neg_sc, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, 1e-6), output_dtype=ax.fp32)
    root = ax.dsl.sqrt(abs_sc, output_dtype=ax.fp32)
    # Exact sign(score) in FP32: (score > 0) - (score < 0) via smooth/hard clip on score / abs_sc
    sgn = ax.dsl.div(score, abs_sc, output_dtype=ax.fp32)  # exact +-1 for |score| >= 1e-6, smooth near 0
    # Wait: for |score| < 1e-6, clip(score*1e12, -1, 1) matches ple.py exact sign!
    zero_f = ax.dsl.zeros((1,), ax.fp32)
    pos = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    neg = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.mul(neg_sc, ax.dsl.full((1,), ax.fp32, 1e12), output_dtype=ax.fp32), zero_f), one_f)
    sgn_exact = ax.dsl.sub(pos, neg, output_dtype=ax.fp32)
    gate_c = sigmoid_exp(ax.dsl.mul(root, sgn_exact, output_dtype=ax.fp32), dtype=ax.bf16)  # [T, 1] BF16

    gated_c = ax.dsl.mul(val_full, gate_c, output_dtype=ax.bf16)  # [T, 2048] BF16
    normed_c = rmsnorm_fp32(gated_c, g_cnv, eps=1e-6, out_dtype=ax.bf16)  # [T, 2048] BF16
    ax.dsl.store(normed_c, r=ple_norm_out[:, col_sl])

    # Dilated causal depthwise conv1d: kern=4, dil=3, hist=9 -> taps at 0, 3, 6, 9
    hist_c = ax.dsl.load(ple_state_in.reshape(PLE_HIST, HC_BRANCHES * HIDDEN)[:, col_sl])  # [9, 2048] BF16
    padded_c = ax.dsl.concat(hist_c, normed_c, dim=0)  # [9+T, 2048] BF16
    wc = ax.dsl.load(ple_conv[col_sl, 0:1, :].reshape(HIDDEN, PLE_KERN))  # [2048, 4] BF16
    wc_t = ax.dsl.transpose(wc, perm=(1, 0))  # [4, 2048] contiguous!
    conv_acc = ax.dsl.zeros((rows, HIDDEN), ax.fp32)
    for k in range(PLE_KERN):
        start = k * PLE_DIL  # 0, 3, 6, 9
        tap_x = padded_c[start : start + rows, :]  # [T, 2048] BF16
        tap_w = wc_t[k : k + 1, :]                 # [1, 2048] contiguous BF16
        conv_acc = ax.dsl.add(conv_acc, ax.dsl.mul(tap_x, tap_w, output_dtype=ax.fp32), output_dtype=ax.fp32)
    conv_out = ax.dsl.silu(ax.dsl.cast(conv_acc, dtype=ax.bf16), output_dtype=ax.bf16)  # [T, 2048] BF16

    delta = ax.dsl.add(ax.dsl.cast(gated_c, dtype=ax.fp32), ax.dsl.cast(conv_out, dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.add(x_branch, delta, output_dtype=ax.fp32)


# ---------------------------------------------------------------------------
# 2. Full-FP32 Rank-1 Delta + WY-Chunked GDN Verify8
# ---------------------------------------------------------------------------

def _depthwise_conv4_silu_local(
    cur_proj,       # [T, C] BF16 OCM
    prev_proj,      # [T, C] BF16 OCM (from previous round)
    old_hist,       # [3, C] BF16 OCM (committed history before previous round, already masked by state_active)
    w_conv,         # [C, 4] BF16 OCM (oldest-to-newest)
    nprev_i,        # [1] INT32 (0..T)
    rows=T,
):
    """Commit conv history for nprev accepted tokens, run 4-tap depthwise conv + SiLU.
    Returns: (out_silu [T, C] BF16, committed_hist [3, C] BF16)
    """
    ch = cur_proj.shape[-1]
    # Build [3 + T, C] of [old_hist; prev_proj] and extract committed_hist at rows [nprev, nprev+1, nprev+2]
    prev_win = ax.dsl.concat(old_hist, prev_proj, dim=0)  # [3+T, C] BF16
    hist_offs = ax.dsl.from_numpy(np.array([0, 1, 2], dtype=np.int32))
    committed_hist = ax.dsl.index_select(prev_win, ax.dsl.add(nprev_i, hist_offs, output_dtype=ax.int32), dim=0)  # [3, C]

    # Prepend committed_hist to cur_proj -> [3+T, C] BF16, run exact 4-tap shift-mul-add
    cur_win = ax.dsl.concat(committed_hist, cur_proj, dim=0)
    w_t = ax.dsl.transpose(w_conv, perm=(1, 0))  # [4, C] contiguous!
    acc = ax.dsl.zeros((rows, ch), ax.fp32)
    for k in range(4):
        tap_w = w_t[k : k + 1, :]  # [1, C] contiguous BF16
        acc = ax.dsl.add(acc, ax.dsl.mul(cur_win[k : k + rows, :], tap_w, output_dtype=ax.fp32), output_dtype=ax.fp32)
    return ax.dsl.silu(ax.dsl.cast(acc, dtype=ax.bf16), output_dtype=ax.bf16), committed_hist


def gdn_verify8_layer(
    x_mixed,          # [T, 2048] BF16 OCM
    gdn_idx,          # [1] INT32 (0..29)
    nprev_i,          # [1] INT32 (0..8 accepted tokens from previous verify8 round)
    state_active_f,   # [1] FP32 (0.0 on fresh sequence c0==0, 1.0 otherwise)
    # Persistent committed state (mutated in-place by prologue commit of nprev!)
    gdn_state,        # [30, 1, 32, 128, 128] FP32 DDR
    gdn_conv,         # [30, 1, 3, 8192] BF16 DDR
    # Previous round's delta inputs (READ-ONLY) & current round's delta outputs (WRITE-ONLY)
    prev_k_bank,      # [30, 32, 8, 128] BF16 DDR
    prev_u_bank,      # [30, 32, 8, 128] FP32 DDR
    prev_g_bank,      # [30, 32, 8] FP32 DDR
    prev_conv_bank,   # [30, 8, 8192] BF16 DDR
    out_k_bank,       # [30, 32, 8, 128] BF16 DDR
    out_u_bank,       # [30, 32, 8, 128] FP32 DDR
    out_g_bank,       # [30, 32, 8] FP32 DDR
    out_conv_bank,    # [30, 8, 8192] BF16 DDR
    # Layer weight banks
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
    rows=T,
    prefetched=None,
):
    """Full-FP32 Rank-1 Delta Prologue + WY-Chunked 8-Token GDN Layer.

    Returns: gdn_out [T, 2048] BF16 in core-private OCM (replicated on all 4 cores).
    """
    q_sl = slice(core * 512, (core + 1) * 512)
    v_sl = slice(core * 1024, (core + 1) * 1024)
    vh_sl = slice(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE)
    # Channel slices inside gdn_conv [8192] = [Q(2048), K(2048), V(4096)]
    cq_sl = slice(core * 512, (core + 1) * 512)
    ck_sl = slice(2048 + core * 512, 2048 + (core + 1) * 512)
    cv_sl = slice(4096 + core * 1024, 4096 + (core + 1) * 1024)

    # 1) Projections (consume prefetched w_v/w_z if supplied & overlap 512 KB gdn_state load!)
    if prefetched is not None:
        wv_c, wvs_c, wvs2, wz_c, wzs_c, wzs2 = prefetched
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)
        z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)
    else:
        wv_c = ld_dyn0(w_v[:, v_sl, :], gdn_idx)
        wvs_c = ld_dyn0(w_v_s[:, v_sl, :], gdn_idx)
        wvs2 = ld_dyn0(w_v_s2, gdn_idx)
        v_raw = _mm_nvfp4(x_mixed, wv_c, wvs_c, wvs2, out_dtype=ax.bf16)

        wz_c = ld_dyn0(w_z[:, v_sl, :], gdn_idx)
        wzs_c = ld_dyn0(w_z_s[:, v_sl, :], gdn_idx)
        wzs2 = ld_dyn0(w_z_s2, gdn_idx)
        z_raw = _mm_nvfp4(x_mixed, wz_c, wzs_c, wzs2, out_dtype=ax.bf16)

    n_gdn = gdn_state.shape[0]
    hv_i = ax.dsl.full((1,), ax.int32, GDN_HV)
    head_offs = ax.dsl.from_numpy(np.arange(core * GDN_HV_PER_CORE, (core + 1) * GDN_HV_PER_CORE, dtype=np.int32))
    state_r_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, hv_i, output_dtype=ax.int32), head_offs, output_dtype=ax.int32)
    gdn_state_2d = gdn_state.reshape(n_gdn * GDN_HV, GDN_D * GDN_D)
    s0_raw = ax.dsl.index_select(gdn_state_2d, state_r_idx, dim=0).reshape(GDN_HV_PER_CORE, GDN_D, GDN_D)

    wq_c = ld_dyn0(w_q[:, q_sl, :], gdn_idx)
    wqs_c = ld_dyn0(w_q_s[:, q_sl, :], gdn_idx)
    wqs2 = ld_dyn0(w_q_s2, gdn_idx)
    q_raw = _mm_nvfp4(x_mixed, wq_c, wqs_c, wqs2, out_dtype=ax.bf16)  # [T, 512]

    wk_c = ld_dyn0(w_k[:, q_sl, :], gdn_idx)
    wks_c = ld_dyn0(w_k_s[:, q_sl, :], gdn_idx)
    wks2 = ld_dyn0(w_k_s2, gdn_idx)
    k_raw = _mm_nvfp4(x_mixed, wk_c, wks_c, wks2, out_dtype=ax.bf16)  # [T, 512]

    wa_c = ld_dyn0(w_a[:, vh_sl, :], gdn_idx)  # [8, 2048] BF16
    wb_c = ld_dyn0(w_b[:, vh_sl, :], gdn_idx)  # [8, 2048] BF16
    a_raw = ax.dsl.matmul(x_mixed, wa_c, transposed=True, output_dtype=ax.fp32)  # [T, 8] FP32
    b_raw = ax.dsl.matmul(x_mixed, wb_c, transposed=True, output_dtype=ax.fp32)  # [T, 8] FP32

    # 2) Conv prologue commit + 4-tap depthwise conv + SiLU
    sa_bf16 = ax.dsl.cast(state_active_f, dtype=ax.bf16)
    gdn_conv_3d = gdn_conv.reshape(n_gdn, 3, GDN_CONV_WIDTH)
    old_q_h = ax.dsl.mul(ld_dyn0(gdn_conv_3d[:, :, cq_sl], gdn_idx), sa_bf16, output_dtype=ax.bf16)
    old_k_h = ax.dsl.mul(ld_dyn0(gdn_conv_3d[:, :, ck_sl], gdn_idx), sa_bf16, output_dtype=ax.bf16)
    old_v_h = ax.dsl.mul(ld_dyn0(gdn_conv_3d[:, :, cv_sl], gdn_idx), sa_bf16, output_dtype=ax.bf16)

    prev_q_c = ld_dyn0(prev_conv_bank[:, :, cq_sl], gdn_idx)
    prev_k_c = ld_dyn0(prev_conv_bank[:, :, ck_sl], gdn_idx)
    prev_v_c = ld_dyn0(prev_conv_bank[:, :, cv_sl], gdn_idx)

    wqc_c = ld_dyn0(w_q_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wkc_c = ld_dyn0(w_k_conv[:, q_sl, 0:1, :], gdn_idx).reshape(512, 4)
    wvc_c = ld_dyn0(w_v_conv[:, v_sl, 0:1, :], gdn_idx).reshape(1024, 4)

    q_conv, comm_q_h = _depthwise_conv4_silu_local(q_raw, prev_q_c, old_q_h, wqc_c, nprev_i, rows=rows)
    k_conv, comm_k_h = _depthwise_conv4_silu_local(k_raw, prev_k_c, old_k_h, wkc_c, nprev_i, rows=rows)
    v_conv, comm_v_h = _depthwise_conv4_silu_local(v_raw, prev_v_c, old_v_h, wvc_c, nprev_i, rows=rows)

    # Store committed conv history back into gdn_conv[gdn_idx] & current pre-conv qkv into out_conv_bank[gdn_idx]
    three_i = ax.dsl.full((1,), ax.int32, 3)
    conv_r_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, three_i, output_dtype=ax.int32), ax.dsl.from_numpy(np.arange(3, dtype=np.int32)), output_dtype=ax.int32)
    gdn_conv_2d = gdn_conv.reshape(n_gdn * 3, GDN_CONV_WIDTH)
    ax.dsl.select_scatter(comm_q_h, conv_r_idx, dim=0, r=gdn_conv_2d[:, cq_sl])
    ax.dsl.select_scatter(comm_k_h, conv_r_idx, dim=0, r=gdn_conv_2d[:, ck_sl])
    ax.dsl.select_scatter(comm_v_h, conv_r_idx, dim=0, r=gdn_conv_2d[:, cv_sl])

    t_i = ax.dsl.full((1,), ax.int32, rows)
    out_r_idx = ax.dsl.add(ax.dsl.mul(gdn_idx, t_i, output_dtype=ax.int32), ax.dsl.from_numpy(np.arange(rows, dtype=np.int32)), output_dtype=ax.int32)
    out_conv_2d = out_conv_bank.reshape(n_gdn * rows, GDN_CONV_WIDTH)
    ax.dsl.select_scatter(q_raw, out_r_idx, dim=0, r=out_conv_2d[:, cq_sl])
    ax.dsl.select_scatter(k_raw, out_r_idx, dim=0, r=out_conv_2d[:, ck_sl])
    ax.dsl.select_scatter(v_raw, out_r_idx, dim=0, r=out_conv_2d[:, cv_sl])

    # 3) L2Norm Q & K + repeat 4 K-heads -> 8 V-heads (head-major [8, T, 128])
    q_4 = l2norm_lastdim(q_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=GDN_D ** -0.5, out_dtype=ax.bf16)
    k_4 = l2norm_lastdim(k_conv.reshape(rows, GDN_HK_PER_CORE, GDN_D), eps=1e-6, scale=1.0, out_dtype=ax.bf16)
    # Repeat interleave 4 -> 8 heads: [T, 4, 1, 128] -> expand [T, 4, 2, 128] -> [T, 8, 128] -> transpose [8, T, 128]
    q_h = ax.dsl.transpose(
        ax.dsl.expand(q_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, 2, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D),
        perm=(1, 0, 2),
    )  # [8, T, 128] BF16
    k_h = ax.dsl.transpose(
        ax.dsl.expand(k_4.reshape(rows, GDN_HK_PER_CORE, 1, GDN_D), shape=(rows, GDN_HK_PER_CORE, 2, GDN_D)).reshape(rows, GDN_HV_PER_CORE, GDN_D),
        perm=(1, 0, 2),
    )  # [8, T, 128] BF16
    v_h = ax.dsl.transpose(v_conv.reshape(rows, GDN_HV_PER_CORE, GDN_D), perm=(1, 0, 2))  # [8, T, 128] BF16

    # 4) Decay gate g [8, T] FP32 and write gate beta [8, T] FP32
    alog_c = ld_dyn0(a_log[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)    # [8, 1] FP32
    dtb_c = ld_dyn0(dt_bias[:, vh_sl], gdn_idx).reshape(GDN_HV_PER_CORE, 1)   # [8, 1] FP32
    a_ht = ax.dsl.transpose(a_raw, perm=(1, 0))  # [8, T] FP32
    b_ht = ax.dsl.transpose(b_raw, perm=(1, 0))  # [8, T] FP32
    decay_rate = ax.dsl.mul(ax.dsl.exp(alog_c, output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, -1.0), output_dtype=ax.fp32)
    g_ht = ax.dsl.mul(decay_rate, ax.dsl.softplus(ax.dsl.add(a_ht, dtb_c, output_dtype=ax.fp32), output_dtype=ax.fp32), output_dtype=ax.fp32)  # [8, T] FP32
    beta_ht = sigmoid_exp(b_ht, dtype=ax.fp32)  # [8, T] FP32

    # 5) Pure-FP32 Rank-1 Delta Prologue: commit previous nprev (0..8) accepted deltas into gdn_state!
    s0 = ax.dsl.mul(s0_raw, state_active_f, output_dtype=ax.fp32)

    pk_c = ld_dyn0(prev_k_bank[:, vh_sl, :, :], gdn_idx)  # [8, T, 128] BF16
    pu_c = ld_dyn0(prev_u_bank[:, vh_sl, :, :], gdn_idx)  # [8, T, 128] FP32
    pg_c = ld_dyn0(prev_g_bank[:, vh_sl, :], gdn_idx)     # [8, T] FP32

    # Mask j < nprev: clip(nprev - j, 0, 1) -> [1, T] FP32
    j_arange = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    m_prev = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(nprev_i, j_arange, output_dtype=ax.int32), min=0, max=1), dtype=ax.fp32).reshape(1, rows)
    pg_m = ax.dsl.mul(pg_c, m_prev, output_dtype=ax.fp32)  # [8, T] FP32
    # Exact prefix sum via static lower-triangular [T, T] FP32 matrix (zero cumsum edge issues!)
    tril_np = np.tril(np.ones((rows, rows), dtype=np.float32))
    tril_f = ax.dsl.from_numpy(tril_np)  # [T, T]
    # Prefix sum G_prev[h, j] = sum_{m<=j} pg_m[h, m]
    g_prev_cols = []
    acc_p = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
    for j in range(rows):
        acc_p = ax.dsl.add(acc_p, pg_m[:, j : j + 1], output_dtype=ax.fp32)
        g_prev_cols.append(acc_p)
    g_prev_tot = acc_p  # [8, 1] FP32 = sum_{m=0}^{nprev-1} g_m

    # S_committed = exp(g_prev_tot) * s0 + batched_matmul(pk^T [8,128,8], u_w [8,8,128] -> FP32)!
    # Uses CONV systolic array instead of 8x VPU [8,128,128] loops -> ~10x faster, identical BF16 exponent range!
    s_comm = ax.dsl.mul(s0, ax.dsl.exp(g_prev_tot, output_dtype=ax.fp32).reshape(GDN_HV_PER_CORE, 1, 1), output_dtype=ax.fp32)
    suf_list = []
    for j in range(rows):
        suf_j = ax.dsl.mul(
            m_prev[:, j : j + 1],
            ax.dsl.exp(ax.dsl.sub(g_prev_tot, g_prev_cols[j], output_dtype=ax.fp32), output_dtype=ax.fp32),
            output_dtype=ax.fp32,
        )  # [8, 1] FP32
        suf_list.append(suf_j)
    suf_all = ax.dsl.concat(*suf_list, dim=-1).reshape(GDN_HV_PER_CORE, rows, 1)  # [8, T, 1] FP32
    u_w_bf16 = ax.dsl.mul(pu_c, suf_all, output_dtype=ax.bf16)  # [8, T, 128] BF16
    pk_t = ax.dsl.transpose(pk_c, perm=(0, 2, 1))  # [8, 128, T] BF16
    delta_s = ax.dsl.matmul(pk_t, u_w_bf16, output_dtype=ax.fp32)  # [8, 128, 128] FP32
    s_comm = ax.dsl.add(s_comm, delta_s, output_dtype=ax.fp32)

    # Store committed S_comm back to gdn_state[gdn_idx]
    ax.dsl.select_scatter(s_comm.reshape(GDN_HV_PER_CORE, GDN_D * GDN_D), state_r_idx, dim=0, r=gdn_state_2d)

    # 6) Pure-FP32 WY-Chunked 8-Token Recurrence (NO BF16 inverse, ZERO 1e33 NaN!)
    s_bf16 = ax.dsl.cast(s_comm, dtype=ax.bf16)  # [8, 128, 128] BF16 (matches gdn_recurrent_step exact cast!)
    ks_all = ax.dsl.matmul(k_h, s_bf16, output_dtype=ax.fp32)  # [8, T, 128] FP32
    qs_all = ax.dsl.matmul(q_h, s_bf16, output_dtype=ax.fp32)  # [8, T, 128] FP32
    kk_all = ax.dsl.matmul(k_h, k_h, transposed=True, output_dtype=ax.fp32)  # [8, T, T] FP32
    qk_all = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)  # [8, T, T] FP32

    # Prefix sums G_cur[t] = sum_{m<=t} g_ht[m] (all <= 0, so exp(G[t] - G[j]) in (0, 1]!)
    g_cur = []
    acc_c = ax.dsl.zeros((GDN_HV_PER_CORE, 1), ax.fp32)
    for t in range(rows):
        acc_c = ax.dsl.add(acc_c, g_ht[:, t : t + 1], output_dtype=ax.fp32)
        g_cur.append(acc_c)

    u_list = []
    o_list = []
    for t in range(rows):
        exp_gt = ax.dsl.exp(g_cur[t], output_dtype=ax.fp32)  # [8, 1] FP32
        pred_t = ax.dsl.mul(ks_all[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), exp_gt, output_dtype=ax.fp32)
        for j in range(t):
            d_tj = ax.dsl.exp(ax.dsl.sub(g_cur[t], g_cur[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
            c_tj = ax.dsl.mul(d_tj, kk_all[:, t : t + 1, j : j + 1].reshape(GDN_HV_PER_CORE, 1), output_dtype=ax.fp32)
            pred_t = ax.dsl.add(pred_t, ax.dsl.mul(c_tj, u_list[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
        vt = ax.dsl.cast(v_h[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), dtype=ax.fp32)
        u_t = ax.dsl.mul(
            ax.dsl.sub(vt, pred_t, output_dtype=ax.fp32),
            beta_ht[:, t : t + 1],
            output_dtype=ax.fp32,
        )  # [8, 128] FP32
        u_list.append(u_t)

        o_t = ax.dsl.mul(qs_all[:, t : t + 1, :].reshape(GDN_HV_PER_CORE, GDN_D), exp_gt, output_dtype=ax.fp32)
        for j in range(t + 1):
            d_tj = ax.dsl.exp(ax.dsl.sub(g_cur[t], g_cur[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
            q_tj = ax.dsl.mul(d_tj, qk_all[:, t : t + 1, j : j + 1].reshape(GDN_HV_PER_CORE, 1), output_dtype=ax.fp32)
            o_t = ax.dsl.add(o_t, ax.dsl.mul(q_tj, u_list[j], output_dtype=ax.fp32), output_dtype=ax.fp32)
        o_list.append(o_t.reshape(GDN_HV_PER_CORE, 1, GDN_D))

    # Store current round's rank-1 deltas (k_h, u_all, g_ht) for next round's prologue!
    u_all = ax.dsl.concat(*[u_t.reshape(GDN_HV_PER_CORE, 1, GDN_D) for u_t in u_list], dim=1)  # [8, T, 128] FP32
    ax.dsl.select_scatter(k_h.reshape(GDN_HV_PER_CORE, rows * GDN_D), state_r_idx, dim=0, r=out_k_bank.reshape(n_gdn * GDN_HV, rows * GDN_D))
    ax.dsl.select_scatter(u_all.reshape(GDN_HV_PER_CORE, rows * GDN_D), state_r_idx, dim=0, r=out_u_bank.reshape(n_gdn * GDN_HV, rows * GDN_D))
    ax.dsl.select_scatter(g_ht, state_r_idx, dim=0, r=out_g_bank.reshape(n_gdn * GDN_HV, rows))

    # 7) Gated Output RMSNorm (gdn_o_norm is 1-centered, NO +1! Qwen4 uses sigmoid_exp(z), NOT silu!)
    o_ht = ax.dsl.concat(*o_list, dim=1)  # [8, T, 128] FP32
    o_th = ax.dsl.transpose(o_ht, perm=(1, 0, 2))  # [T, 8, 128] FP32
    on_w = ld_dyn0(o_norm, gdn_idx).reshape(1, 1, GDN_D)  # [1, 1, 128] FP32 (plain w, NO +1!)
    o_normed = rmsnorm_fp32(o_th, on_w, eps=1e-6, out_dtype=ax.bf16)  # [T, 8, 128] BF16
    z_gate = sigmoid_exp(z_raw.reshape(rows, GDN_HV_PER_CORE, GDN_D), dtype=ax.bf16)
    o_gated = ax.dsl.mul(o_normed, z_gate, output_dtype=ax.bf16).reshape(rows, 1024)

    # 8) Row-parallel NVFP4 W_o (AX-DSL exposes unpacked logical IC=4096 -> 1024/core)
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 64, (core + 1) * 64)
    wos2 = ld_dyn0(w_o_s2, gdn_idx)
    if os.environ.get("AXDSL_V8_WO_SINGLE", "1") != "0":
        wo_c = _mm_nvfp4(o_gated, ld_dyn0(w_o[:, :, wo_ic_sl], gdn_idx), ld_dyn0(w_o_s[:, :, wos_ic_sl], gdn_idx), wos2, out_dtype=ax.fp32)
    else:
        wo_tiles = []
        for t_oc in range(2):
            oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
            wo_t = ld_dyn0(w_o[:, oc_sl, wo_ic_sl], gdn_idx)
            wos_t = ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], gdn_idx)
            wo_tiles.append(_mm_nvfp4(o_gated, wo_t, wos_t, wos2, out_dtype=ax.fp32))
        wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)  # [T, 2048] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"gdn_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    return ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 3. Truly Batched T=8 Tiled Causal QSA Verify8 (Dense <=2048 + Exact Union Sparse >2048)
# ---------------------------------------------------------------------------

def _qsa_index_update_core0(
    index_k_raw,      # [T, 128] BF16 OCM
    qsa_index_cache,  # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,     # [P_max, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out,# [T, 10, 4, 128] BF16 DDR (per-row tail snapshot for host commit)
    layer_pages,      # [MAX_PAGES] INT32 OCM
    cache_location,   # [2] INT32 OCM: [start_logical_page, start_offset_in_page]
    index_cos,        # [4, 32] BF16 OCM
    index_sin,        # [4, 32] BF16 OCM
    cos_block_base,   # [1] INT32 OCM
    index_k_gain,     # [1, 128] FP32 OCM
    qsa_idx,          # [1] INT32 OCM
    valid_tokens,     # [1] INT32 OCM (1..T)
    rows=T,
):
    """Core 0 updates qsa_index_cache for newly completed 4-token blocks and writes
    per-row qsa_tail_rows_out snapshots while keeping qsa_raw_tail read-only.
    Matches dec_loop40 / pre_qsa / qwen4exp.cpp:5613 contract exactly.
    """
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
    # Load the starting page's 4-slot raw tail [4, 128] BF16
    slot0 = ax.dsl.index_select(layer_pages, p0, dim=0)
    tail_buf = ax.dsl.index_select(qsa_raw_tail, slot0, dim=0).reshape(QSA_COMPRESS, QSA_IDX_D)

    flat_idx_cache = qsa_index_cache.reshape(-1, QSA_IDX_D)
    flat_tail_out = qsa_tail_rows_out.reshape(rows * QSA_LAYERS * QSA_COMPRESS, QSA_IDX_D)
    ten = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    lanes4 = ax.dsl.from_numpy(np.arange(QSA_COMPRESS, dtype=np.int32))
    r_base_stride = ax.dsl.full((1,), ax.int32, QSA_LAYERS * QSA_COMPRESS)

    # Walk the T rows in OCM (T=8 -> tiny 8-step loop over [4, 128] = 1 KB!)
    for r in range(rows):
        r_i = ax.dsl.full((1,), ax.int32, r)
        # abs_off = off0 + r; global_pos = p0*256 + off0 + r
        abs_off = ax.dsl.add(off0, r_i, output_dtype=ax.int32)
        p_inc = ax.dsl.floor(ax.dsl.mul(abs_off, ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE), output_dtype=ax.fp32))
        in_page = ax.dsl.sub(abs_off, ax.dsl.mul(p_inc, page_sz, output_dtype=ax.int32), output_dtype=ax.int32)
        blk_in_page = ax.dsl.floor(ax.dsl.mul(in_page, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
        slot_in_blk = ax.dsl.sub(in_page, ax.dsl.mul(blk_in_page, four, output_dtype=ax.int32), output_dtype=ax.int32)

        # Write index_k_raw[r] into tail_buf[slot_in_blk] using 4-slot blend (zero partial-slice hazard!)
        k_r = index_k_raw[r : r + 1, :]  # [1, 128] BF16
        # Mask = 1 where lanes4 == slot_in_blk else 0
        diff = ax.dsl.sub(lanes4, slot_in_blk, output_dtype=ax.int32)
        is_hit = ax.dsl.sub(one, ax.dsl.clip(ax.dsl.mul(diff, diff, output_dtype=ax.int32), min=0, max=1), output_dtype=ax.int32)
        hit_f = ax.dsl.cast(is_hit, dtype=ax.bf16).reshape(QSA_COMPRESS, 1)
        keep_f = ax.dsl.sub(ax.dsl.full((1,), ax.bf16, 1.0), hit_f, output_dtype=ax.bf16)
        tail_buf = ax.dsl.add(ax.dsl.mul(tail_buf, keep_f, output_dtype=ax.bf16), ax.dsl.mul(k_r, hit_f, output_dtype=ax.bf16), output_dtype=ax.bf16)

        # Save tail snapshot for row r -> qsa_tail_rows_out[r, qsa_idx, :, :]
        dst_base = ax.dsl.add(
            ax.dsl.mul(r_i, r_base_stride, output_dtype=ax.int32),
            ax.dsl.mul(qsa_idx, four, output_dtype=ax.int32),
            output_dtype=ax.int32,
        )
        ax.dsl.select_scatter(tail_buf, ax.dsl.add(dst_base, lanes4, output_dtype=ax.int32), dim=0, r=flat_tail_out)

        # Branchless block pool & write (ZERO if_op -> Core 0 stays in same control-flow block as Cores 1..3!)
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
        old_val = ax.dsl.index_select(flat_idx_cache, row_id, dim=0)  # [1, 128] BF16
        blended = ax.dsl.add(ax.dsl.mul(rot, do_pool_f, output_dtype=ax.bf16), ax.dsl.mul(old_val, keep_pool_f, output_dtype=ax.bf16), output_dtype=ax.bf16)
        ax.dsl.select_scatter(blended, row_id, dim=0, r=flat_idx_cache)


def qsa_verify8_layer(
    x_mixed,           # [T, 2048] BF16 OCM
    qsa_idx,           # [1] INT32 (0..9)
    positions,         # [T] INT32 OCM (logical token positions c0..c0+T-1)
    kv_length,         # [1] INT32 OCM (c0 + valid_tokens, total length AFTER this verify block)
    valid_tokens,      # [1] INT32 OCM (1..T)
    cache_location,    # [2] INT32 OCM ([c0 // 256, c0 % 256])
    pages,             # [1024] INT32 OCM
    q_cos, q_sin,      # [T, 32] BF16 OCM
    index_cos, index_sin,  # [4, 32] BF16 OCM
    cos_block_base,    # [1] INT32 OCM
    # Paged QSA cache pool (shared with prefill/decode!)
    qsa_cache,         # [P_max, 2, 256, 2, 256] BF16 DDR
    qsa_index_cache,   # [P_max, 64, 128] BF16 DDR
    qsa_raw_tail,      # [P_max, 4, 128] BF16 DDR (READ-ONLY!)
    qsa_tail_rows_out, # [T, 10, 4, 128] BF16 DDR
    # QSA layer weight banks (MXFP8 + FP32 norms)
    w_q, w_q_s,        # [10, 8192, 2048] FP8 + [10, 8192, 64] E8M0
    w_k, w_k_s,        # [10, 512, 2048] FP8 + [10, 512, 64] E8M0
    w_v, w_v_s,        # [10, 512, 2048] FP8 + [10, 512, 64] E8M0
    w_o, w_o_s,        # [10, 2048, 4096] FP8 + [10, 2048, 128] E8M0
    w_index_qk, w_index_qk_s,  # [10, 640, 2048] FP8 + [10, 640, 64] E8M0
    q_norm, k_norm, index_q_norm, index_k_norm,  # [10, 256/128] FP32
    core,
    tag,
    rows=T,
    prefetched=None,
):
    """Truly batched T=8 tiled causal QSA Verify8 (dense <=2048 + exact nonzero-union sparse >2048).

    Returns: qsa_out [T, 2048] BF16 in core-private OCM (replicated on all 4 cores).
    """
    kv_head = core // 2
    q_sl = slice(core * 2048, (core + 1) * 2048)       # 4 heads * 2 (Q+gate) * 256
    kv_sl = slice(kv_head * QSA_D, (kv_head + 1) * QSA_D)  # 256
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    four_i = ax.dsl.full((1,), ax.int32, QSA_COMPRESS)
    page_i = ax.dsl.full((1,), ax.int32, QSA_PAGE)
    ten_i = ax.dsl.full((1,), ax.int32, QSA_LAYERS)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    neg_inf = ax.dsl.full((1,), ax.fp32, MASK_NEG_INF)
    scale_f = ax.dsl.full((1,), ax.fp32, QSA_D ** -0.5)

    layer_pages = ax.dsl.add(ax.dsl.mul(pages, ten_i, output_dtype=ax.int32), qsa_idx, output_dtype=ax.int32)
    q_cos_3d = q_cos.reshape(rows, 1, QSA_ROTARY // 2)
    q_sin_3d = q_sin.reshape(rows, 1, QSA_ROTARY // 2)

    # 1) Q + Gate projection (2 tiles of 1024 -> fits OCM; consumes prefetched tile 0 if supplied!)
    qg_tiles = []
    for t_oc in range(2):
        sl = slice(core * 2048 + t_oc * 1024, core * 2048 + (t_oc + 1) * 1024)
        if t_oc == 0 and prefetched is not None:
            wq_t, wqs_t = prefetched
        else:
            wq_t = ld_dyn0(w_q[:, sl, :], qsa_idx)
            wqs_t = ld_dyn0(w_q_s[:, sl, :], qsa_idx)
        qg_tiles.append(_mm_mxfp8(x_mixed, wq_t, wqs_t, out_dtype=ax.bf16))
    qg_loc = ax.dsl.concat(qg_tiles[0], qg_tiles[1], dim=-1).reshape(rows, QSA_HQ_PER_CORE, 2, QSA_D)
    q_raw = qg_loc[:, :, 0:1, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D)
    gate_raw = ax.dsl.create_tensor((rows, QSA_HQ_PER_CORE, QSA_D), ax.bf16)
    ax.dsl.move(qg_loc[:, :, 1:2, :].reshape(rows, QSA_HQ_PER_CORE, QSA_D), r=gate_raw)

    qn_g = ax.dsl.add(ld_dyn0(q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    q_rot = apply_partial_rope_neox(rmsnorm_fp32(q_raw, qn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)  # [T, 4, 256]
    # Flatten to [4*T=32, 256] for batched GEMMs!
    q_flat = ax.dsl.transpose(q_rot, perm=(1, 0, 2)).reshape(QSA_HQ_PER_CORE * rows, QSA_D)

    # 2) K & V projections (computed on ALL 4 cores for their own kv_head so current T=8 K/V attend IN-OCM!)
    wk_c = ld_dyn0(w_k[:, kv_sl, :], qsa_idx)
    wks_c = ld_dyn0(w_k_s[:, kv_sl, :], qsa_idx)
    wv_c = ld_dyn0(w_v[:, kv_sl, :], qsa_idx)
    wvs_c = ld_dyn0(w_v_s[:, kv_sl, :], qsa_idx)
    kn_g = ax.dsl.add(ld_dyn0(k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_D)
    k_cur = apply_partial_rope_neox(
        rmsnorm_fp32(_mm_mxfp8(x_mixed, wk_c, wks_c, out_dtype=ax.bf16).reshape(rows, 1, QSA_D), kn_g, eps=1e-6, out_dtype=ax.bf16),
        q_cos_3d, q_sin_3d,
    ).reshape(rows, QSA_D)
    v_cur = _mm_mxfp8(x_mixed, wv_c, wvs_c, out_dtype=ax.bf16).reshape(rows, QSA_D)

    # 3) Core 0 runs indexer Q/K projection & updates qsa_index_cache + qsa_tail_rows_out
    iq_sh = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"qsa_iq_{tag}")
    if core == 0:
        wiq = ld_dyn0(w_index_qk[:, 0:512, :], qsa_idx)
        wiqs = ld_dyn0(w_index_qk_s[:, 0:512, :], qsa_idx)
        wik = ld_dyn0(w_index_qk[:, 512:640, :], qsa_idx)
        wiks = ld_dyn0(w_index_qk_s[:, 512:640, :], qsa_idx)
        iqn_g = ax.dsl.add(ld_dyn0(index_q_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, 1, QSA_IDX_D)
        ikn_g = ax.dsl.add(ld_dyn0(index_k_norm, qsa_idx), one_f, output_dtype=ax.fp32).reshape(1, QSA_IDX_D)
        iq_raw = _mm_mxfp8(x_mixed, wiq, wiqs, out_dtype=ax.bf16).reshape(rows, QSA_IDX_H, QSA_IDX_D)
        iq_rot = apply_partial_rope_neox(rmsnorm_fp32(iq_raw, iqn_g, eps=1e-6, out_dtype=ax.bf16), q_cos_3d, q_sin_3d)
        ax.dsl.move(iq_rot, r=iq_sh)
        ik_raw = _mm_mxfp8(x_mixed, wik, wiks, out_dtype=ax.bf16).reshape(rows, QSA_IDX_D)
        _qsa_index_update_core0(
            ik_raw, qsa_index_cache, qsa_raw_tail, qsa_tail_rows_out,
            layer_pages, cache_location, index_cos, index_sin, cos_block_base,
            ikn_g, qsa_idx, valid_tokens, rows=rows,
        )
    # Sync iq_sh & qsa_index_cache before control-flow!
    kv_length = sync_before_cf((iq_sh, qsa_index_cache), kv_length)
    iq_loc = ax.dsl.create_tensor((rows, QSA_IDX_H, QSA_IDX_D), ax.bf16)
    ax.dsl.move(iq_sh, r=iq_loc)

    # 4) Historical attention (strictly pos_k < c0 -> qsa_cache is 100% READ-ONLY!)
    c0_pos = positions[0:1]  # [1] INT32 = starting logical pos of current verify block
    hist_pages = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(c0_pos, ax.dsl.full((1,), ax.int32, QSA_PAGE - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / QSA_PAGE),
            output_dtype=ax.fp32,
        )
    )  # ceil(c0 / 256): 0 when c0==0, 1 when 1..256, ..., 8 when 1793..2048
    # Choose dense (kv_length <= 2048 -> sparse_sel=0) vs sparse (kv_length > 2048 -> sparse_sel=1)
    sparse_sel = ax.dsl.clip(ax.dsl.sub(kv_length, ax.dsl.full((1,), ax.int32, QSA_TOPK_BLOCKS * QSA_COMPRESS), output_dtype=ax.int32), min=0, max=1)

    m_init = ax.dsl.full((QSA_HQ_PER_CORE * rows, 1), ax.fp32, MASK_NEG_INF)
    l_init = ax.dsl.zeros((QSA_HQ_PER_CORE * rows, 1), ax.fp32)
    o_init = ax.dsl.zeros((QSA_HQ_PER_CORE * rows, QSA_D), ax.fp32)

    q_pos_col = positions.reshape(rows, 1)  # [T, 1]
    page_lanes = ax.dsl.from_numpy(np.arange(QSA_PAGE, dtype=np.int32)).reshape(1, QSA_PAGE)
    two_i = ax.dsl.full((1,), ax.int32, 2)
    # Plane-major 4D view for contiguous 256 KB page loads: [P_max * 2, 256, 2, 256]
    cache_planes = qsa_cache.reshape(qsa_cache.shape[0] * 2, QSA_PAGE, QSA_HKV, QSA_D)
    # Block-major 4D view for 4 KB contiguous 4-token block loads: [P_max * 2 * 64, 4, 2, 256]
    block_cache = qsa_cache.reshape(qsa_cache.shape[0] * 2 * QSA_BLOCKS_PER_PAGE, QSA_COMPRESS, QSA_HKV, QSA_D)
    flat_cache = qsa_cache.reshape(-1, QSA_D)

    def _online_merge(q_f, kt, vt, mask_2d, m_cur, l_cur, o_cur):
        """mask_2d: [T, K] FP32 (0.0 valid, -1e30 masked)."""
        k_len = kt.shape[0]
        mask_exp = ax.dsl.expand(mask_2d.reshape(1, rows, k_len), shape=(QSA_HQ_PER_CORE, rows, k_len)).reshape(QSA_HQ_PER_CORE * rows, k_len)
        sc = ax.dsl.add(
            ax.dsl.mul(ax.dsl.matmul(q_f, kt, transposed=True, output_dtype=ax.fp32), scale_f, output_dtype=ax.fp32),
            mask_exp,
            output_dtype=ax.fp32,
        )
        m_new = ax.dsl.maximum(m_cur, ax.dsl.max(sc, dim=-1, keepdim=True))
        alpha = ax.dsl.exp(ax.dsl.sub(m_cur, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        p = ax.dsl.exp(ax.dsl.sub(sc, m_new, output_dtype=ax.fp32), output_dtype=ax.fp32)
        l_new = ax.dsl.add(ax.dsl.mul(l_cur, alpha, output_dtype=ax.fp32), ax.dsl.sum(p, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)
        pv = ax.dsl.matmul(ax.dsl.cast(p, dtype=ax.bf16), vt, output_dtype=ax.fp32)
        o_new = ax.dsl.add(ax.dsl.mul(o_cur, alpha, output_dtype=ax.fp32), pv, output_dtype=ax.fp32)
        return m_new, l_new, o_new

    # --- Branch 0: Dense Batched Tiled Causal (runs ONLY when sparse_sel == 0, else 0 iterations!) ---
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
        mask_2d = ax.dsl.expand(mask_1d, shape=(rows, QSA_PAGE))
        return _online_merge(q_flat, kt, vt, mask_2d, m_c, l_c, o_c)

    qsa_unroll = int(os.environ.get("AXDSL_V8_QSA_UNROLL", "2"))
    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, dense_trips, one_i,
        _dense_page_body, m_init, l_init, o_init, unroll_factor=qsa_unroll,
    )

    # --- Branch 1: 4-Core Parallel 256K Exact Sparse Branch (runs ONLY when sparse_sel == 1!) ---
    # 1) 4-core window-sharded indexer (32 pages = 2048 blocks/window -> 4x less DDR, 8x fewer topk/core!)
    # 2) Core 0 exact 65536-block bitmask deduplication via 8 collision-free index_add calls (ZERO >32K clipping!)
    # 3) 4-core split 4 KB contiguous block KV gather + SHARED_OCM exchange (2x less KV DDR, 8x larger burst!)
    hist_blocks = ax.dsl.floor(ax.dsl.mul(c0_pos, ax.dsl.full((1,), ax.fp32, 0.25), output_dtype=ax.fp32))
    idx_scale = ax.dsl.full((1,), ax.fp32, QSA_IDX_D ** -0.5)
    iq_flat = iq_loc.reshape(rows * QSA_IDX_H, QSA_IDX_D)  # [32, 128] BF16

    win_pages = QSA_INDEX_WIN_PAGES               # 32
    win_blocks = win_pages * QSA_BLOCKS_PER_PAGE  # 2048
    n_wins = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(hist_pages, ax.dsl.full((1,), ax.int32, win_pages - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / win_pages),
            output_dtype=ax.fp32,
        )
    )
    core_wins_raw = ax.dsl.maximum(
        ax.dsl.floor(
            ax.dsl.mul(
                ax.dsl.add(n_wins, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32),
                ax.dsl.full((1,), ax.fp32, 1.0 / CORES),
                output_dtype=ax.fp32,
            )
        ),
        zero_i,
    )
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
        phys_slots = ax.dsl.index_select(layer_pages, p_ids, dim=0)  # [32]
        k_win = ax.dsl.index_select(qsa_index_cache, phys_slots, dim=0).reshape(win_blocks, QSA_IDX_D)
        raw_s = ax.dsl.mul(ax.dsl.matmul(iq_flat, k_win, transposed=True, output_dtype=ax.fp32), idx_scale, output_dtype=ax.fp32)
        rect_s = ax.dsl.maximum(raw_s, ax.dsl.zeros((1,), ax.fp32), output_dtype=ax.fp32).reshape(rows, QSA_IDX_H, win_blocks)
        w_sc = ax.dsl.sum(rect_s, dim=1, keepdim=False, output_dtype=ax.fp32)  # [8, 2048] FP32

        b_base = ax.dsl.mul(w_idx, win_b_i, output_dtype=ax.int32)
        b_gids = ax.dsl.add(b_base, b_lanes_w, output_dtype=ax.int32)
        b_valid = ax.dsl.clip(ax.dsl.sub(hist_blocks, b_gids, output_dtype=ax.int32), min=0, max=1)
        b_mask = ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, b_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, win_blocks)
        w_sc = ax.dsl.add(w_sc, b_mask, output_dtype=ax.fp32)

        cat_sc = ax.dsl.concat(r_sc, w_sc, dim=-1)  # [8, 2560]
        new_sc, pick = ax.dsl.topk(cat_sc, k=QSA_TOPK_BLOCKS, dim=-1)  # [8, 512]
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

    # Top-level SHARED_OCM gather -> 4-core row-sharded final merge (2 rows/core, skipped in dense mode!)
    sc_sh = ax.dsl.create_tensor((CORES, rows, QSA_TOPK_BLOCKS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_sc_{tag}")
    id_sh = ax.dsl.create_tensor((CORES, rows, QSA_TOPK_BLOCKS), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_id_{tag}")
    ax.dsl.move(loc_sc.reshape(1, rows, QSA_TOPK_BLOCKS), r=sc_sh[core : core + 1, :, :])
    ax.dsl.move(loc_id.reshape(1, rows, QSA_TOPK_BLOCKS), r=id_sh[core : core + 1, :, :])
    axd.pub(sc_sh)
    axd.pub(id_sh)
    sc_sh = axd.sub(sc_sh)
    id_sh = axd.sub(id_sh)

    r_per_c = rows // CORES  # 2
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

    g_sc_c, g_id_c = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _merge_once, g_sc_init, g_id_init, unroll_factor=1,
    )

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

    # --- Step 4b: 4-Core Parallel Exact 65,536-Block Dedup (16,384 blocks/core, ZERO >32K Clipping!) ---
    # Hardware nonzero limit is < 8192*8 = 65536; sharding 65536 across 4 cores -> 16384/core (4x faster!).
    bank_blks = QSA_SPARSE_MAX_BLOCKS // CORES  # 16,384 blocks per core (64K tokens per core!)
    bank_base = core * bank_blks                # 0, 16384, 32768, 49152
    bk_u_sh = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_bku_{tag}")
    bk_b_sh = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_bkb_{tag}")
    bk_n_sh = ax.dsl.create_tensor((CORES,), ax.int32, ax.MemoryType.SHARED_OCM, name=f"qsa_bkn_{tag}")

    u_init = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ,), ax.int32)
    b_init = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ,), ax.fp32)
    nu_init = ax.dsl.zeros((1,), ax.int32)

    def _dedup_bank_once(_i, _u, _b, _nu):
        # 16,384 local blocks + 1 sentinel slot 16,384 for invalid / other-bank blocks
        b_bits = ax.dsl.zeros((bank_blks + 1,), ax.fp32)
        base_i = ax.dsl.full((1,), ax.int32, bank_base)
        blks_i = ax.dsl.full((1,), ax.int32, bank_blks)
        sent_i = ax.dsl.full((1,), ax.int32, bank_blks)
        thresh_f = ax.dsl.full((1,), ax.fp32, 1.0e20)
        for r in range(rows):
            sc_r = best_sc_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
            id_r = best_id_all[r : r + 1, :].reshape(QSA_TOPK_BLOCKS)
            rel_r = ax.dsl.sub(id_r, base_i, output_dtype=ax.int32)
            # In this core's bank iff 0 <= rel_r < 16384 AND sc_r > -1e20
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
        uniq_loc, n_u = ax.dsl.nonzero(ax.dsl.cast(real_bits, dtype=ax.int32))  # [16384], n_u <= 4096
        u4k_loc = uniq_loc[0:QSA_SPARSE_MAX_UNIQ]
        b4k_loc = ax.dsl.index_select(real_bits, ax.dsl.clip(u4k_loc, min=0, max=bank_blks - 1), dim=0)
        u4k_glob = ax.dsl.add(u4k_loc, base_i, output_dtype=ax.int32)
        return u4k_glob, b4k_loc, ax.dsl.cast(n_u, dtype=ax.int32)

    u_bk, b_bk, nu_bk = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _dedup_bank_once, u_init, b_init, nu_init, unroll_factor=1,
    )
    ax.dsl.move(u_bk.reshape(1, QSA_SPARSE_MAX_UNIQ), r=bk_u_sh[core : core + 1, :])
    ax.dsl.move(b_bk.reshape(1, QSA_SPARSE_MAX_UNIQ), r=bk_b_sh[core : core + 1, :])
    ax.dsl.move(nu_bk, r=bk_n_sh[core : core + 1])
    axd.pub(bk_u_sh)
    axd.pub(bk_b_sh)
    axd.pub(bk_n_sh)
    bk_u_sh = axd.sub(bk_u_sh)
    bk_b_sh = axd.sub(bk_b_sh)
    bk_n_sh = axd.sub(bk_n_sh)

    # All 4 cores identically pack the 4 disjoint segments [0..n0), [n0..n0+n1), ... into ONE contiguous [4096] list!
    # Eliminates 3 SHARED_OCM buffers + barriers and keeps all 4 cores 100% symmetric (0 trips in dense mode!).
    ns_loc = ax.dsl.create_tensor((CORES,), ax.int32)
    bku_loc = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.int32)
    bkb_loc = ax.dsl.create_tensor((CORES, QSA_SPARSE_MAX_UNIQ), ax.fp32)
    ax.dsl.move(bk_n_sh, r=ns_loc)
    ax.dsl.move(bk_u_sh, r=bku_loc)
    ax.dsl.move(bk_b_sh, r=bkb_loc)

    def _pack_once(_i, _u, _b, _nu):
        n0 = ns_loc[0:1]
        n1 = ns_loc[1:2]
        n2 = ns_loc[2:3]
        n3 = ns_loc[3:4]
        offs = [
            zero_i,
            n0,
            ax.dsl.add(n0, n1, output_dtype=ax.int32),
            ax.dsl.add(ax.dsl.add(n0, n1, output_dtype=ax.int32), n2, output_dtype=ax.int32),
        ]
        ns_l = [n0, n1, n2, n3]
        tot_n = ax.dsl.add(offs[3], n3, output_dtype=ax.int32)
        packed_u = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ + 1,), ax.int32)
        packed_b = ax.dsl.zeros((QSA_SPARSE_MAX_UNIQ + 1,), ax.fp32)
        lanes_4k = ax.dsl.from_numpy(np.arange(QSA_SPARSE_MAX_UNIQ, dtype=np.int32))
        sent_4k = ax.dsl.full((1,), ax.int32, QSA_SPARSE_MAX_UNIQ)
        for bk in range(CORES):
            ub_src = bku_loc[bk : bk + 1, :].reshape(QSA_SPARSE_MAX_UNIQ)
            bb_src = bkb_loc[bk : bk + 1, :].reshape(QSA_SPARSE_MAX_UNIQ)
            in_bk = ax.dsl.clip(ax.dsl.sub(ns_l[bk], lanes_4k, output_dtype=ax.int32), min=0, max=1)
            inv_in = ax.dsl.sub(one_i, in_bk, output_dtype=ax.int32)
            dst_pos = ax.dsl.clip(ax.dsl.add(offs[bk], lanes_4k, output_dtype=ax.int32), min=0, max=QSA_SPARSE_MAX_UNIQ - 1)
            dst_idx = ax.dsl.add(ax.dsl.mul(dst_pos, in_bk, output_dtype=ax.int32), ax.dsl.mul(sent_4k, inv_in, output_dtype=ax.int32), output_dtype=ax.int32)
            ax.dsl.scatter(ub_src, dst_idx, dim=0, r=packed_u)
            ax.dsl.scatter(bb_src, dst_idx, dim=0, r=packed_b)
        return packed_u[0:QSA_SPARSE_MAX_UNIQ], packed_b[0:QSA_SPARSE_MAX_UNIQ], tot_n

    uniq_b, uniq_bits, n_uniq_i = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _pack_once, u_init, b_init, nu_init, unroll_factor=1,
    )

    # 4-Core Split 4 KB Contiguous Block KV Gather + SHARED_OCM Exchange (0 trips when dense!)
    tb_sz = int(os.environ.get("AXDSL_V8_QSA_TB", "128"))  # 128 blocks -> 2x fewer trips & barriers!
    tb_half = tb_sz // 2            # 64 blocks per core (256 KB contiguous!)
    tb_tok = tb_sz * QSA_COMPRESS   # 512 tokens
    n_btiles_raw = ax.dsl.floor(
        ax.dsl.mul(
            ax.dsl.add(n_uniq_i, ax.dsl.full((1,), ax.int32, tb_sz - 1), output_dtype=ax.int32),
            ax.dsl.full((1,), ax.fp32, 1.0 / tb_sz),
            output_dtype=ax.fp32,
        )
    )
    n_btiles = ax.dsl.mul(sparse_sel, n_btiles_raw, output_dtype=ax.int32)
    tb_i = ax.dsl.full((1,), ax.int32, tb_sz)
    tb_lanes = ax.dsl.from_numpy(np.arange(tb_sz, dtype=np.int32))
    bpg_i = ax.dsl.full((1,), ax.int32, QSA_BLOCKS_PER_PAGE)
    bpg2_i = ax.dsl.full((1,), ax.int32, 2 * QSA_BLOCKS_PER_PAGE)
    inv_bpg_f = ax.dsl.full((1,), ax.fp32, 1.0 / QSA_BLOCKS_PER_PAGE)
    inv_p2_np = np.array([1.0 / (1 << r) for r in range(rows)], dtype=np.float32).reshape(rows, 1)
    inv_p2 = ax.dsl.from_numpy(inv_p2_np)
    half_f = ax.dsl.full((1,), ax.fp32, 0.5)
    two_f = ax.dsl.full((1,), ax.fp32, 2.0)
    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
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
        blk_idx = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(p_slot, bpg2_i, output_dtype=ax.int32), kv_plane_off_i, output_dtype=ax.int32),
            in_pg_b,
            output_dtype=ax.int32,
        )
        blk_data = ax.dsl.index_select(block_cache, blk_idx, dim=0)  # [32, 4, 2, 256] BF16 (128 KB!)
        ax.dsl.move(blk_data.reshape(1, tb_half, QSA_COMPRESS, QSA_HKV, QSA_D),
                    r=kv_sh[kv_plane_own : kv_plane_own + 1, blk_sl_own, :, :, :])
        kv_synced = pub_sub(kv_sh)
        kt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        vt_loc = ax.dsl.create_tensor((tb_sz, QSA_COMPRESS, 1, QSA_D), ax.bf16)
        ax.dsl.move(kv_synced[0:1, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=kt_loc)
        ax.dsl.move(kv_synced[1:2, :, :, kv_head : kv_head + 1, :].reshape(tb_sz, QSA_COMPRESS, 1, QSA_D), r=vt_loc)
        return _online_merge(q_flat, kt_loc.reshape(tb_tok, QSA_D), vt_loc.reshape(tb_tok, QSA_D), mask_2d, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, n_btiles, one_i,
        _btile_body, m_acc, l_acc, o_acc, unroll_factor=qsa_unroll,
    )

    # Incomplete historical tail tokens [hist_blocks*4 .. c0-1] (0..3 tokens, runs ONLY when sparse_sel == 1!)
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
        t_mask = ax.dsl.expand(
            ax.dsl.mul(ax.dsl.cast(ax.dsl.sub(one_i, t_valid, output_dtype=ax.int32), dtype=ax.fp32), neg_inf, output_dtype=ax.fp32).reshape(1, 4),
            shape=(rows, 4),
        )
        return _online_merge(q_flat, tkt, tvt, t_mask, m_c, l_c, o_c)

    m_acc, l_acc, o_acc = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, sparse_sel, one_i,
        _sparse_tail_once, m_acc, l_acc, o_acc, unroll_factor=1,
    )

    # 5) Final in-OCM causal attention over current T=8 tokens (k_cur [8, 256], v_cur [8, 256])!
    tri_mask_np = np.where(np.arange(rows)[:, None] >= np.arange(rows)[None, :], 0.0, MASK_NEG_INF).astype(np.float32)
    tri_mask = ax.dsl.from_numpy(tri_mask_np)
    m_acc, l_acc, o_acc = _online_merge(q_flat, k_cur, v_cur, tri_mask, m_acc, l_acc, o_acc)

    safe_l = ax.dsl.maximum(l_acc, ax.dsl.full((1,), ax.fp32, 1e-20))
    attn_loc = ax.dsl.div(o_acc, safe_l, output_dtype=ax.bf16).reshape(QSA_HQ_PER_CORE, rows, QSA_D)
    attn_loc = ax.dsl.transpose(attn_loc, perm=(1, 0, 2))  # [T, 4, 256] BF16
    gated = ax.dsl.mul(attn_loc, sigmoid_exp(gate_raw, dtype=ax.bf16), output_dtype=ax.bf16).reshape(rows, 1024)

    # 6) Row-parallel MXFP8 W_o (each core owns 1024 input channels of 4096)
    wo_ic_sl = slice(core * 1024, (core + 1) * 1024)
    wos_ic_sl = slice(core * 32, (core + 1) * 32)
    wo_tiles = []
    for t_oc in range(2):
        oc_sl = slice(t_oc * 1024, (t_oc + 1) * 1024)
        wo_t = ld_dyn0(w_o[:, oc_sl, wo_ic_sl], qsa_idx)
        wos_t = ld_dyn0(w_o_s[:, oc_sl, wos_ic_sl], qsa_idx)
        wo_tiles.append(_mm_mxfp8(gated, wo_t, wos_t, out_dtype=ax.fp32))
    wo_c = ax.dsl.concat(wo_tiles[0], wo_tiles[1], dim=-1)  # [T, 2048] FP32

    wo_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"qsa_o_{tag}")
    ax.dsl.move(wo_c.reshape(1, rows, HIDDEN), r=wo_sh[core : core + 1, :, :])
    wo_sh = pub_sub(wo_sh)
    wo_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(wo_sh, r=wo_all)
    qsa_out = ax.dsl.cast(ax.dsl.sum(wo_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)

    # 7) Deferred post-barrier scatter of current T=8 K/V into qsa_cache (Core 0 -> kv0, Core 2 -> kv1)!
    # Strictly ordered AFTER all 4 cores finished historical qsa_cache reads via zero_gate on qsa_out!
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
        pg_stride_i = ax.dsl.full((1,), ax.int32, 2 * QSA_PAGE * QSA_HKV)
        val_off_i = ax.dsl.full((1,), ax.int32, QSA_PAGE * QSA_HKV)
        kh_i = ax.dsl.full((1,), ax.int32, kv_head)
        k_idx = ax.dsl.add(
            ax.dsl.add(ax.dsl.mul(phys_r, pg_stride_i, output_dtype=ax.int32), ax.dsl.mul(in_pg, two_i, output_dtype=ax.int32), output_dtype=ax.int32),
            kh_i,
            output_dtype=ax.int32,
        )
        v_idx = ax.dsl.add(k_idx, val_off_i, output_dtype=ax.int32)
        ax.dsl.select_scatter(ks_w, k_idx, dim=0, r=flat_cache)
        ax.dsl.select_scatter(vs_w, v_idx, dim=0, r=flat_cache)

    return qsa_out


# ---------------------------------------------------------------------------
# 4. 100% Lossless EP-4 MoE Verify8 (ZERO cap16, dynamic verify_rows!)
# ---------------------------------------------------------------------------

def moe_verify8_layer(
    x_mixed,          # [T, 2048] BF16 OCM
    layer_idx,        # [1] INT32 (0..39)
    verify_rows,      # [1] INT32 (1..8 active verify rows; rows >= verify_rows masked out of routing!)
    # Router + shared expert banks
    w_route, w_route_s, w_route_s2,  # [40, 256, 2048] BF16, [40, 256] F32, [40, 1] F32
    w_sh_gate,                       # [40, 2048, 1] BF16
    w_sh_gp, w_sh_gp_s,              # [40, 512, 2048] FP8 + [40, 512, 64] E8M0
    w_sh_up, w_sh_up_s,              # [40, 512, 2048] FP8 + [40, 512, 64] E8M0
    w_sh_dn, w_sh_dn_s,              # [40, 2048, 512] FP8 + [40, 2048, 16] E8M0
    # Routed expert NVFP4 banks (>4 GiB!)
    w_exp_gu, w_exp_gu_s, w_exp_gu_s2,  # [40, 256, 1024, 1024] FP4, [40, 256, 1024, 128] FP8, [40, 256, 2] F32
    w_exp_dn, w_exp_dn_s, w_exp_dn_s2,  # [40, 256, 2048, 256] FP4, [40, 256, 2048, 32] FP8, [40, 256] F32
    core,
    tag,
    rows=T,
    prefetched=None,
):
    """100% Lossless EP-4 MoE + Zero-Barrier Shared Expert with combined Router+SharedGateUp barrier (-80 pub_sub)!

    Returns: ffn_out [T, 2048] BF16 in core-private OCM (replicated on all 4 cores).
    """
    e_per_core = MOE_EXPERTS // CORES  # 64
    e_sl = slice(core * e_per_core, (core + 1) * e_per_core)
    sh_sl = slice(core * (MOE_SH_INTER // CORES), (core + 1) * (MOE_SH_INTER // CORES))  # 128
    h_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))  # 512

    # 1) Compute BOTH Router [T, 64] AND Shared Gate/Up [T, 128] before ONE combined sync (-40 barriers)!
    if prefetched is not None:
        wr_c, sh_gp_w, sh_gp_s, sh_up_w, sh_up_s = prefetched
    else:
        wr_c = ld_dyn0(w_route[:, e_sl, :], layer_idx)
        sh_gp_w = ld_dyn0(w_sh_gp[:, sh_sl, :], layer_idx)
        sh_gp_s = ld_dyn0(w_sh_gp_s[:, sh_sl, :], layer_idx)
        sh_up_w = ld_dyn0(w_sh_up[:, sh_sl, :], layer_idx)
        sh_up_s = ld_dyn0(w_sh_up_s[:, sh_sl, :], layer_idx)

    wrs_c = ld_dyn0(w_route_s[:, e_sl], layer_idx)     # [64] FP32
    wrs2 = ld_dyn0(w_route_s2, layer_idx)              # [1] FP32
    r_sc = ax.dsl.mul(wrs_c, wrs2, output_dtype=ax.fp32).reshape(1, e_per_core)
    r_loc = ax.dsl.mul(ax.dsl.matmul(x_mixed, wr_c, transposed=True, output_dtype=ax.fp32), r_sc, output_dtype=ax.fp32)  # [T, 64]

    sh_act_c = ax.dsl.mul(
        ax.dsl.silu(_mm_mxfp8(x_mixed, sh_gp_w, sh_gp_s, out_dtype=ax.bf16), output_dtype=ax.bf16),
        _mm_mxfp8(x_mixed, sh_up_w, sh_up_s, out_dtype=ax.bf16),
        output_dtype=ax.bf16,
    )  # [T, 128] BF16

    r_sh = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_rt_{tag}")
    sh_act_sh = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"moe_sha_{tag}")
    ax.dsl.move(r_loc, r=r_sh[:, e_sl])
    ax.dsl.move(sh_act_c, r=sh_act_sh[:, sh_sl])
    axd.pub(r_sh)
    axd.pub(sh_act_sh)
    # Overlap Shared Down weight load (256 KB) with combined Router+SharedGateUp sync!
    sh_dn_w = ld_dyn0(w_sh_dn[:, h_sl, :], layer_idx)
    sh_dn_s = ld_dyn0(w_sh_dn_s[:, h_sl, :], layer_idx)
    sh_g_w = ld_dyn0(w_sh_gate, layer_idx)
    r_sh = axd.sub(r_sh)
    sh_act_sh = axd.sub(sh_act_sh)

    r_all = ax.dsl.create_tensor((rows, MOE_EXPERTS), ax.fp32)
    sh_act_full = ax.dsl.create_tensor((rows, MOE_SH_INTER), ax.bf16)
    ax.dsl.move(r_sh, r=r_all)
    ax.dsl.move(sh_act_sh, r=sh_act_full)

    # 2) Compute Zero-Barrier Shared Down (atomic SSA concat, -40 more barriers!) alongside Router Softmax/TopK/Nonzero!
    sh_out_c = _mm_mxfp8(sh_act_full, sh_dn_w, sh_dn_s, out_dtype=ax.fp32)  # [T, 512] FP32
    sh_gate = sigmoid_exp(ax.dsl.matmul(x_mixed, sh_g_w, transposed=False, output_dtype=ax.fp32), dtype=ax.fp32)  # [T, 1] FP32
    sh_out_c = ax.dsl.mul(sh_out_c, sh_gate, output_dtype=ax.fp32)
    z_slice = ax.dsl.zeros((rows, HIDDEN // CORES), ax.fp32)
    acc_init = ax.dsl.concat(*[sh_out_c if c == core else z_slice for c in range(CORES)], dim=-1)

    probs = ax.dsl.softmax(r_all, dim=-1, output_dtype=ax.fp32)  # [T, 256] FP32
    top_w, top_id = ax.dsl.topk(probs, k=MOE_TOPK, dim=-1)       # [T, 8] FP32, [T, 8] INT32
    top_w = ax.dsl.div(top_w, ax.dsl.sum(top_w, dim=-1, keepdim=True, output_dtype=ax.fp32), output_dtype=ax.fp32)

    # Mask inactive rows (r >= verify_rows) to 0 so unused rows add ZERO experts!
    row_idx_v = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32))
    row_active_i = ax.dsl.clip(ax.dsl.sub(verify_rows, row_idx_v, output_dtype=ax.int32), min=0, max=1)  # [T]
    row_active_f = ax.dsl.cast(row_active_i, dtype=ax.fp32).reshape(rows, 1)
    top_w_m = ax.dsl.mul(top_w, row_active_f, output_dtype=ax.fp32)  # [T, 8] FP32

    # Build [256, T] route weight table and [256] active presence vector -> ax.dsl.nonzero!
    t_i = ax.dsl.full((1,), ax.int32, rows)
    lin_e = ax.dsl.add(ax.dsl.mul(top_id, t_i, output_dtype=ax.int32), row_idx_v.reshape(rows, 1), output_dtype=ax.int32).reshape(rows * MOE_TOPK)
    w_table = ax.dsl.zeros((MOE_EXPERTS, rows), ax.fp32)
    ax.dsl.scatter(top_w_m.reshape(rows * MOE_TOPK), lin_e, dim=0, r=w_table.reshape(MOE_EXPERTS * rows))
    pres_u8 = ax.dsl.zeros((MOE_EXPERTS, rows), ax.uint8)
    pres_vals = ax.dsl.cast(ax.dsl.expand(row_active_i.reshape(rows, 1), shape=(rows, MOE_TOPK)).reshape(rows * MOE_TOPK), dtype=ax.uint8)
    ax.dsl.scatter(pres_vals, lin_e, dim=0, r=pres_u8.reshape(MOE_EXPERTS * rows))
    e_counts = ax.dsl.sum(ax.dsl.cast(pres_u8, dtype=ax.int32), dim=1, keepdim=False, output_dtype=ax.int32)  # [256]
    active_ids, active_cnt = ax.dsl.nonzero(e_counts)  # active_ids [<=256] INT32, active_cnt [1] UINT32
    active_cnt_i = ax.dsl.cast(active_cnt, dtype=ax.int32)

    # 3) Lossless EP-4 Round-Robin Expert Loop (idx = core, core+4, ... < active_cnt; ZERO barriers inside!)
    # Flatten [40, 256, ...] -> [10240, ...] for single 64-bit-safe index_select per expert!
    # Note: AX-DSL exposes logical unpacked width for float4_e2m1fn_x2 (HIDDEN=2048, MOE_INTER=512).
    n_le = w_exp_gu.shape[0] * MOE_EXPERTS
    gu_flat = w_exp_gu.reshape(n_le, 2 * MOE_INTER, HIDDEN)
    gus_flat = w_exp_gu_s.reshape(n_le, 2 * MOE_INTER, HIDDEN // 16)
    gus2_flat = w_exp_gu_s2.reshape(n_le, 2)
    dn_flat = w_exp_dn.reshape(n_le, HIDDEN, MOE_INTER)
    dns_flat = w_exp_dn_s.reshape(n_le, HIDDEN, MOE_INTER // 16)
    dns2_flat = w_exp_dn_s2.reshape(n_le, 1)

    e_stride = ax.dsl.full((1,), ax.int32, MOE_EXPERTS)
    layer_base = ax.dsl.mul(layer_idx, e_stride, output_dtype=ax.int32)
    unit_s2 = ax.dsl.full((1,), ax.fp32, 1.0)
    zero_i = ax.dsl.zeros((1,), ax.int32)
    one_i = ax.dsl.full((1,), ax.int32, 1)
    four_i = ax.dsl.full((1,), ax.int32, CORES)
    core_i = ax.dsl.full((1,), ax.int32, core)
    # Number of round-robin slots owned by this core: max(0, floor((active_cnt + 3 - core) / 4))
    core_trips = ax.dsl.maximum(
        ax.dsl.floor(
            ax.dsl.mul(
                ax.dsl.add(active_cnt_i, ax.dsl.full((1,), ax.int32, CORES - 1 - core), output_dtype=ax.int32),
                ax.dsl.full((1,), ax.fp32, 1.0 / CORES),
                output_dtype=ax.fp32,
            )
        ),
        zero_i,
    )

    def _ep4_body(k_idx, acc_cur):
        u_idx = ax.dsl.add(ax.dsl.mul(k_idx, four_i, output_dtype=ax.int32), core_i, output_dtype=ax.int32)
        e_id = ax.dsl.index_select(active_ids, u_idx, dim=0)  # [1] INT32
        le_id = ax.dsl.add(layer_base, e_id, output_dtype=ax.int32)

        # Stage 1: Load Gate+Up (1.13 MB) and immediately issue Gate+Up GEMM while Down loads!
        w_gu = ax.dsl.index_select(gu_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN)
        s_gu = ax.dsl.index_select(gus_flat, le_id, dim=0).reshape(2 * MOE_INTER, HIDDEN // 16)
        s2_gu = ax.dsl.index_select(gus2_flat, le_id, dim=0).reshape(2)
        gu_raw = _mm_nvfp4(x_mixed, w_gu, s_gu, unit_s2, out_dtype=ax.fp32).reshape(rows, 2, MOE_INTER)

        w_dn = ax.dsl.index_select(dn_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER)
        s_dn = ax.dsl.index_select(dns_flat, le_id, dim=0).reshape(HIDDEN, MOE_INTER // 16)
        s2_dn = ax.dsl.index_select(dns2_flat, le_id, dim=0).reshape(1)

        g_val = ax.dsl.mul(gu_raw[:, 0:1, :].reshape(rows, MOE_INTER), s2_gu[0:1], output_dtype=ax.bf16)
        u_val = ax.dsl.mul(gu_raw[:, 1:2, :].reshape(rows, MOE_INTER), s2_gu[1:2], output_dtype=ax.bf16)
        act = ax.dsl.mul(ax.dsl.silu(g_val, output_dtype=ax.bf16), u_val, output_dtype=ax.bf16)  # [8, 512] BF16

        # Down in ONE [8, 512] @ [2048, 512]^T NVFP4 GEMM!
        dn_val = _mm_nvfp4(act, w_dn, s_dn, s2_dn, out_dtype=ax.fp32)  # [8, 2048] FP32

        # Multiply by this expert's [8, 1] routing weights (0.0 for tokens that didn't pick e_id!)
        rw_e = ax.dsl.index_select(w_table, e_id, dim=0).reshape(rows, 1)  # [8, 1] FP32
        return (ax.dsl.add(acc_cur, ax.dsl.mul(dn_val, rw_e, output_dtype=ax.fp32), output_dtype=ax.fp32),)

    (acc_c,) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero_i, core_trips, one_i,
        _ep4_body, acc_init, unroll_factor=2,
    )

    # 4) Single 4-core reduction -> ffn_out [T, 2048] BF16
    out_sh = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"moe_out_{tag}")
    ax.dsl.move(acc_c.reshape(1, rows, HIDDEN), r=out_sh[core : core + 1, :, :])
    out_sh = pub_sub(out_sh)
    out_all = ax.dsl.create_tensor((CORES, rows, HIDDEN), ax.fp32)
    ax.dsl.move(out_sh, r=out_all)
    return ax.dsl.cast(ax.dsl.sum(out_all, dim=0, keepdim=False, output_dtype=ax.fp32), dtype=ax.bf16)


# ---------------------------------------------------------------------------
# 5. Fused Streaming NVFP4 LM Head + 4-Core Online Argmax (ZERO 8 MB logits DDR!)
# ---------------------------------------------------------------------------

def streaming_lm_head_argmax(
    h_final,          # [T, 2048] BF16 OCM (from final_hc_read_bp)
    lm_head_w,        # [V, 1024] NVFP4 packed DDR
    lm_head_s,        # [V, 128] FP8 E4M3 DDR
    lm_head_s2,       # [1] FP32 DDR
    core,
    argmax_ids_out,   # [T] INT32 DDR
    argmax_vals_out,  # [T] FP32 DDR
    rows=T,
    tile_n=1024,
    unroll_n=2,
):
    """4-core streaming NVFP4 LM Head + online exact argmax (writes only 64 bytes!)."""
    vocab = lm_head_w.shape[0]
    total_tiles = math.ceil(vocab / tile_n)
    total_groups = total_tiles // unroll_n
    s2 = ax.dsl.load(lm_head_s2)

    one_i = ax.dsl.full((1,), ax.int32, 1)
    run_v = ax.dsl.full((rows, 1), ax.fp32, MASK_NEG_INF)
    run_id = ax.dsl.zeros((rows, 1), ax.int32)

    def _merge(sc, col_start):
        cat_v = ax.dsl.concat(run_v, sc, dim=-1)  # [T, 1 + tn]
        new_v, pick = ax.dsl.topk(cat_v, k=1, dim=-1)  # [T, 1] FP32, [T, 1] INT32
        ax.dsl.move(new_v, r=run_v)
        is_new = ax.dsl.clip(pick, min=0, max=1)  # 0 if old won, 1 if tile won
        is_old = ax.dsl.sub(one_i, is_new, output_dtype=ax.int32)
        new_gid = ax.dsl.add(ax.dsl.sub(pick, one_i, output_dtype=ax.int32), ax.dsl.full((1,), ax.int32, col_start), output_dtype=ax.int32)
        merged = ax.dsl.add(ax.dsl.mul(run_id, is_old, output_dtype=ax.int32), ax.dsl.mul(new_gid, is_new, output_dtype=ax.int32), output_dtype=ax.int32)
        ax.dsl.move(merged, r=run_id)

    for g_idx in range(core, total_groups, CORES):
        base = g_idx * unroll_n * tile_n
        ws, ss, offs = [], [], []
        for u in range(unroll_n):
            off = base + u * tile_n
            end = min(vocab, off + tile_n)
            offs.append(off)
            ws.append(ax.dsl.load(lm_head_w[off:end, :]))
            ss.append(ax.dsl.load(lm_head_s[off:end, :]))
        for u in range(unroll_n):
            _merge(_mm_nvfp4(h_final, ws[u], ss[u], s2, out_dtype=ax.fp32), offs[u])

    for t_idx in range(total_groups * unroll_n, total_tiles):
        if t_idx % CORES != core:
            continue
        off = t_idx * tile_n
        end = min(vocab, off + tile_n)
        _merge(_mm_nvfp4(h_final, ax.dsl.load(lm_head_w[off:end, :]), ax.dsl.load(lm_head_s[off:end, :]), s2, out_dtype=ax.fp32), off)

    sh_v = ax.dsl.create_tensor((rows, CORES), ax.fp32, ax.MemoryType.SHARED_OCM, name="v8_lm_sh_v")
    sh_i = ax.dsl.create_tensor((rows, CORES), ax.int32, ax.MemoryType.SHARED_OCM, name="v8_lm_sh_i")
    ax.dsl.move(run_v, r=sh_v[:, core : core + 1])
    ax.dsl.move(run_id, r=sh_i[:, core : core + 1])
    sh_v = pub_sub(sh_v)
    sh_i = pub_sub(sh_i)
    if core == 0:
        all_v = ax.dsl.create_tensor((rows, CORES), ax.fp32)
        all_i = ax.dsl.create_tensor((rows, CORES), ax.int32)
        ax.dsl.move(sh_v, r=all_v)
        ax.dsl.move(sh_i, r=all_i)
        fin_v, fin_ord = ax.dsl.topk(all_v, k=1, dim=-1)
        fin_id = ax.dsl.gather(all_i, fin_ord, dim=-1)
        ax.dsl.store(fin_id.reshape(rows), r=argmax_ids_out)
        ax.dsl.store(fin_v.reshape(rows), r=argmax_vals_out)
