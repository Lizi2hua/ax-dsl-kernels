"""4-core Branch-Sharded 256-row PLE Prefill Kernel for Qwen4-35B-A3B on AX8860P (N0/N1 Pure Lossless).

100% drop-in ABI compatible with `ple` in kernels/manifest.json (12 inputs, 1 output).

Optimization over legacy row-sharded `ple.axmodel`:
  - Legacy `ple.axmodel`: 4 cores split 256 rows (64+9 history rows/core), EVERY core reloads ALL
    ple_key [8192, 2048] (16.8 MB) + ple_value [2048, 2048] (4.2 MB) = 84 MB weight DDR/page +
    27 recomputed history rows.
  - This kernel (Wenhao qwen38_ngram_ple branch/value sharding pattern):
      * Core c owns 1 branch (2048 cols of ple_key = 4.2 MB) + 512 cols of ple_value (1.05 MB).
      * Weight DDR drops 4.0x: 84 MB -> 21 MB per 256-token page!
      * ZERO history recomputation (each core runs all 256 rows sequentially for its own branch).
      * Only ONE 1.0 MiB SHARED_OCM exchange (val_sh [256, 2048] BF16) in the entire kernel!
      * Exact `valid_tokens` (1..256) tail masking and in-place `ple_state` [1, 9, 8192] update.
"""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import axnn.dsl as ax

_THIS_DIR = Path(__file__).resolve().parent
_Q4A35_DIR = _THIS_DIR.parent
_DFLASH2_KDIR = str(_Q4A35_DIR / "dflash2" / "kernels")
_TOOLS_DIR = str(_Q4A35_DIR / "tools")
for _p in (_DFLASH2_KDIR, _TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_verify8_ops import (  # noqa: E402
    CORES,
    HIDDEN,
    PLE_DIL,
    PLE_HIST,
    PLE_KERN,
    _mm_mxfp8,
    pub_sub,
    rmsnorm_fp32,
    sigmoid_exp,
)

ROWS = 256
TILE_R = 64


@ax.builder(run_mode="CRUN", enable_cache=False)
def ple_prefill_opt(
    # Exact 12 inputs + 1 output matching kernels/manifest.json["kernels"]["ple"]!
    res_in,           # [256, 4, 2048] FP32
    ple_embd,         # [1, 256, 2048] BF16
    valid_tokens,     # [1] INT32 (1..256)
    ple_conv,         # [8192, 1, 4] BF16
    ple_key,          # [8192, 2048] FP8 E4M3
    ple_key_scale,    # [8192, 64] E8M0
    ple_norm_conv,    # [8192] FP32
    ple_norm_key,     # [8192] FP32
    ple_norm_query,   # [8192] FP32
    ple_state,        # [1, 9, 8192] BF16 (MUTATED IN-PLACE!)
    ple_value,        # [2048, 2048] FP8 E4M3
    ple_value_scale,  # [2048, 64] E8M0
    res_out,          # [256, 4, 2048] FP32
):
    core = ax.program_id(0)
    col_sl = slice(core * HIDDEN, (core + 1) * HIDDEN)
    v_sl = slice(core * (HIDDEN // CORES), (core + 1) * (HIDDEN // CORES))

    vt_i = ax.dsl.load(valid_tokens)  # [1] INT32
    row_arange = ax.dsl.from_numpy(np.arange(ROWS, dtype=np.int32))
    valid_i = ax.dsl.clip(ax.dsl.sub(vt_i, row_arange, output_dtype=ax.int32), min=0, max=1)  # [256] INT32
    valid_f32 = ax.dsl.cast(valid_i, dtype=ax.fp32).reshape(ROWS, 1)

    # 1) Load 256-row ple_embd ONCE (1.0 MB) & run 4-core sharded ple_value ONCE (1.05 MB/core!)
    emb = ax.dsl.load(ple_embd.reshape(ROWS, HIDDEN))  # [256, 2048] BF16
    wv_c = ax.dsl.load(ple_value[v_sl, :])             # [512, 2048] FP8 (1.05 MB)
    wvs_c = ax.dsl.load(ple_value_scale[v_sl, :])      # [512, 64] E8M0 (32 KB)
    val_c = _mm_mxfp8(emb, wv_c, wvs_c, out_dtype=ax.bf16)  # [256, 512] BF16

    val_sh = ax.dsl.create_tensor((ROWS, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM, name="ple_opt_val_sh")
    ax.dsl.move(val_c, r=val_sh[:, v_sl])
    val_sh = pub_sub(val_sh)
    val_full = ax.dsl.create_tensor((ROWS, HIDDEN), ax.bf16)
    ax.dsl.move(val_sh, r=val_full)  # [256, 2048] BF16 (1.0 MB)

    # 2) Compute branch c's ple_key ONCE across all 256 rows (2 OC tiles of 1024 -> 2.1 MB each, ZERO weight reload!)
    half = HIDDEN // 2
    k_tiles = []
    for t in range(2):
        ksl = slice(core * HIDDEN + t * half, core * HIDDEN + (t + 1) * half)
        wk = ax.dsl.load(ple_key[ksl, :])
        wks = ax.dsl.load(ple_key_scale[ksl, :])
        k_tiles.append(_mm_mxfp8(emb, wk, wks, out_dtype=ax.bf16))  # [256, 1024] BF16
    key_all = ax.dsl.concat(k_tiles[0], k_tiles[1], dim=-1)  # [256, 2048] BF16 (1.0 MB)

    one_f = ax.dsl.full((1,), ax.fp32, 1.0)
    g_key = ax.dsl.add(ax.dsl.load(ple_norm_key[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_qry = ax.dsl.add(ax.dsl.load(ple_norm_query[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)
    g_cnv = ax.dsl.add(ax.dsl.load(ple_norm_conv[col_sl]), one_f, output_dtype=ax.fp32).reshape(1, HIDDEN)

    zero_b = ax.dsl.zeros((1,), ax.bf16)
    one_b = ax.dsl.full((1,), ax.bf16, 1.0)
    inv_sqrt_h = ax.dsl.full((1,), ax.bf16, HIDDEN ** -0.5)
    neg_one_b = ax.dsl.full((1,), ax.bf16, -1.0)
    floor_b = ax.dsl.full((1,), ax.bf16, 1e-6)

    # 3) Single-pass 4x64-row RMSNorm + Gate + Dilated Causal Conv + Residual Store (ZERO res_in reload!)
    hist_init = ax.dsl.load(ple_state[:, :, col_sl]).reshape(PLE_HIST, HIDDEN)  # [9, 2048] BF16 (36 KB)
    wc_t = ax.dsl.transpose(ax.dsl.load(ple_conv[col_sl, 0:1, :].reshape(HIDDEN, PLE_KERN)), perm=(1, 0))  # [4, 2048] BF16

    hist_cur = hist_init
    normed_tiles = []
    first_conv_probe = None
    for r0 in range(0, ROWS, TILE_R):
        r1 = r0 + TILE_R
        x_t = ax.dsl.load(res_in[r0:r1, core : core + 1, :]).reshape(TILE_R, HIDDEN)  # [64, 2048] FP32 (512 KB)
        key_n = rmsnorm_fp32(key_all[r0:r1, :], g_key, eps=1e-6, out_dtype=ax.bf16)
        qry_n = rmsnorm_fp32(x_t, g_qry, eps=1e-6, out_dtype=ax.bf16)

        # Match published ple.py _sign_sqrt bit-for-bit in BF16 (N0/N1 pure lossless!)
        dot = ax.dsl.sum(ax.dsl.mul(key_n, qry_n, output_dtype=ax.bf16), dim=-1, keepdim=True, output_dtype=ax.bf16)
        score = ax.dsl.mul(dot, inv_sqrt_h, output_dtype=ax.bf16)
        neg_sc = ax.dsl.mul(score, neg_one_b, output_dtype=ax.bf16)
        abs_sc = ax.dsl.maximum(ax.dsl.maximum(score, neg_sc, output_dtype=ax.bf16), floor_b, output_dtype=ax.bf16)
        root = ax.dsl.sqrt(abs_sc, output_dtype=ax.bf16)
        pos = ax.dsl.minimum(ax.dsl.maximum(score, zero_b, output_dtype=ax.bf16), one_b, output_dtype=ax.bf16)
        neg = ax.dsl.minimum(ax.dsl.maximum(neg_sc, zero_b, output_dtype=ax.bf16), one_b, output_dtype=ax.bf16)
        sgn = ax.dsl.sub(pos, neg, output_dtype=ax.bf16)
        gate_t = sigmoid_exp(ax.dsl.mul(root, sgn, output_dtype=ax.bf16), dtype=ax.bf16)  # [64, 1] BF16

        vm_t = valid_f32[r0:r1, :]
        gated_t = ax.dsl.mul(ax.dsl.mul(val_full[r0:r1, :], gate_t, output_dtype=ax.bf16), vm_t, output_dtype=ax.bf16)
        normed_t = ax.dsl.mul(rmsnorm_fp32(gated_t, g_cnv, eps=1e-6, out_dtype=ax.bf16), vm_t, output_dtype=ax.bf16)
        normed_tiles.append(normed_t)

        win_t = ax.dsl.concat(hist_cur, normed_t, dim=0)  # [73, 2048] BF16
        acc = ax.dsl.mul(win_t[0:TILE_R, :], wc_t[0:1, :], output_dtype=ax.fp32)
        for k in range(1, PLE_KERN):
            s0 = k * PLE_DIL
            acc = ax.dsl.add(acc, ax.dsl.mul(win_t[s0 : s0 + TILE_R, :], wc_t[k : k + 1, :], output_dtype=ax.fp32), output_dtype=ax.fp32)
        conv_out_t = ax.dsl.mul(ax.dsl.silu(acc, output_dtype=ax.bf16), vm_t, output_dtype=ax.bf16)
        if r0 == 0:
            # Always probe row 0 (valid_tokens >= 1), never invalid tail row 192!
            first_conv_probe = conv_out_t[0:1, 0:1]
        hist_cur = win_t[TILE_R : TILE_R + PLE_HIST, :]

        contrib_t = ax.dsl.add(gated_t, conv_out_t, output_dtype=ax.bf16)
        out_t = ax.dsl.add(x_t, ax.dsl.cast(contrib_t, dtype=ax.fp32), output_dtype=ax.fp32)
        ax.dsl.store(out_t.reshape(TILE_R, 1, HIDDEN), r=res_out[r0:r1, core : core + 1, :])

    # 4) Update ple_state in-place to [hist_init; normed_all][valid_tokens : valid_tokens + 9]
    conv_in = ax.dsl.concat(hist_init, *normed_tiles, dim=0)  # [265, 2048] BF16
    offs9 = ax.dsl.from_numpy(np.arange(PLE_HIST, dtype=np.int32))
    st_rows = ax.dsl.add(vt_i, offs9, output_dtype=ax.int32)
    zero_gate = ax.dsl.clip(ax.dsl.sub(first_conv_probe, first_conv_probe, output_dtype=ax.bf16), min=0.0, max=0.0)
    new_state_c = ax.dsl.add(ax.dsl.index_select(conv_in, st_rows, dim=0), zero_gate, output_dtype=ax.bf16)
    ax.dsl.store(new_state_c.reshape(1, PLE_HIST, HIDDEN), r=ple_state[:, :, col_sl])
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
    manifest = json.loads(args.manifest.read_text())["kernels"]["ple"]
    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(ple_prefill_opt.func)
    pos_args = []
    for pname in sig.parameters:
        assert pname in descs, f"Parameter {pname!r} missing from manifest ple!"
        pos_args.append(make_tensor(descs[pname], torch))

    print(f"=== Compiling ple_prefill_opt ({len(pos_args)} IOs) ===", flush=True)
    t0 = time.monotonic()
    built = Path(str(ple_prefill_opt[4, 4].compile(*pos_args)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size:,} bytes) in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
