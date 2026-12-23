"""Build and cmodel-verify P0/P1 optimized 4-core AX8860 DeepEncoder kernels for Unlimited-SVG.

Offloads all remaining host-CPU heavy ViT ops and window partition/unpartition copies onto AX8860 NPU:
  1. usvg_sam_patch.axmodel      : PatchEmbed [16384, 768] @ [768, 768]^T + bias + pos_128 (4 cores)
  2. usvg_sam_win_pack.axmodel   : On-NPU [128, 128, 768] -> [100, 16, 16, 768] zero-padded window pack (4 cores)
  3. usvg_sam_win_unpack.axmodel : On-NPU [100, 16, 16, 768] -> [128, 128, 768] window unpack (4 cores)
  4. usvg_sam_neck.axmodel       : Fused neck.0(1x1) + neck.1(LN) + neck.2(3x3) + neck.3(LN) + net_2(3x3 s2) + net_3(3x3 s2)
  5. usvg_clip_proj.axmodel      : Projector clip[1:1025] @ W1^T + sam[0:1024] @ W2^T + b -> [1024, 1280]
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear

CORES = 4
SAM_GH = 128
SAM_GW = 128
SAM_NTOK = SAM_GH * SAM_GW  # 16384
SAM_H = 768
SAM_EPS = 1e-6


def _layernorm(x, w, b, eps: float):
    """Row-wise LayerNorm on [1, M, C] BF16 -> BF16."""
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), ax.dsl.load(w).reshape(1, 1, x.shape[-1]), output_dtype=ax.fp32)
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, x.shape[-1]), output_dtype=ax.bf16)


def sam_patch_impl(patches, w_patch, b_patch, pos_128, out):
    core = ax.program_id(0)
    rc = SAM_NTOK // CORES  # 4096
    mt = 256
    w_l = ax.dsl.load(w_patch)
    b_l = ax.dsl.load(b_patch).reshape(1, 1, SAM_H)
    for t in range(rc // mt):
        r0 = core * rc + t * mt
        rows = slice(r0, r0 + mt)
        x_in = ax.dsl.load(patches[rows]).reshape(1, mt, SAM_H)
        y = ax.dsl.matmul(x_in, w_l, transposed=True, output_dtype=ax.fp32)
        y = ax.dsl.add(y, b_l, output_dtype=ax.fp32)
        p = ax.dsl.load(pos_128[rows]).reshape(1, mt, SAM_H)
        y = ax.dsl.add(y, p, output_dtype=ax.bf16)
        ax.dsl.store(y.reshape(mt, SAM_H), r=out[rows])
    return out


# =====================================================================
# 2. SAM Window Pack / Unpack on NPU (ZERO CPU copy / cache flush!)
# =====================================================================
def sam_win_pack_impl(x, win_out):
    # x: [128, 128, 768] BF16 -> win_out: [100, 16, 16, 768] BF16
    core = ax.program_id(0)
    for local_i in range(25):
        wi = core * 25 + local_i
        wy = wi // 10
        wx = wi % 10
        y0 = wy * 14
        x0 = wx * 14
        h = 2 if wy == 9 else 14
        w = 2 if wx == 9 else 14
        tile = ax.dsl.zeros((1, 16, 16, SAM_H), ax.bf16)
        src = ax.dsl.load(x[y0 : y0 + h, x0 : x0 + w, :]).reshape(1, h, w, SAM_H)
        ax.dsl.move(src, r=tile[:, 0:h, 0:w, :])
        ax.dsl.store(tile, r=win_out[wi : wi + 1])
    return win_out


def sam_win_unpack_impl(win_in, out):
    # win_in: [100, 16, 16, 768] BF16 -> out: [128, 128, 768] BF16
    core = ax.program_id(0)
    for local_i in range(25):
        wi = core * 25 + local_i
        wy = wi // 10
        wx = wi % 10
        y0 = wy * 14
        x0 = wx * 14
        h = 2 if wy == 9 else 14
        w = 2 if wx == 9 else 14
        src = ax.dsl.load(win_in[wi : wi + 1, 0:h, 0:w, :]).reshape(h, w, SAM_H)
        ax.dsl.store(src, r=out[y0 : y0 + h, x0 : x0 + w, :])
    return out


# =====================================================================
# 3. SAM Fused Neck + Downsample (neck.0 + LN + neck.2 + LN + net_2 + net_3)
# =====================================================================
def sam_neck_impl(x, w_n0, ln1_w, ln1_b, w_n2, ln3_w, ln3_b, w_net2, w_net3, n0_buf, n2_buf, d2_buf, out):
    # x:      [128, 128, 768] BF16
    # w_n0:   [256, 768] BF16
    # ln1_w/b:[256] BF16
    # w_n2:   [256, 256, 1, 3, 3] BF16
    # ln3_w/b:[256] BF16
    # w_net2: [512, 256, 1, 3, 3] BF16
    # w_net3: [1024, 512, 1, 3, 3] BF16
    # n0_buf: [1, 1, 128, 128, 256] BF16 (scratch)
    # n2_buf: [1, 1, 128, 128, 256] BF16 (scratch)
    # d2_buf: [1, 1, 64, 64, 512] BF16 (scratch)
    # out:    [1, 1, 32, 32, 1024] BF16
    core = ax.program_id(0)

    # Stage 1: neck.0 (1x1 768->256) + neck.1 (LN) -> n0_buf [1, 1, 128, 128, 256]
    # 32 rows/core in 4 tiles of 8 rows (8*128 = 1024 tokens/tile)
    w_n0_l = ax.dsl.load(w_n0)
    for t in range(4):
        r0 = core * 32 + t * 8
        xi = ax.dsl.load(x[r0 : r0 + 8]).reshape(1, 8 * 128, 768)
        y = ax.dsl.matmul(xi, w_n0_l, transposed=True, output_dtype=ax.bf16)
        y = _layernorm(y, ln1_w, ln1_b, SAM_EPS)
        ax.dsl.store(y.reshape(1, 1, 8, 128, 256), r=n0_buf[:, :, r0 : r0 + 8, :, :])
    axd.pub(n0_buf)
    axd.sub(n0_buf)

    # Stage 2: neck.2 (3x3 pad1 s1 256->256) + neck.3 (LN) -> n2_buf [1, 1, 128, 128, 256]
    # 32 rows/core in 4 tiles of 8 rows
    w_n2_l = ax.dsl.load(w_n2)
    for t in range(4):
        r0 = core * 32 + t * 8
        in_lo = max(0, r0 - 1)
        in_hi = min(128, r0 + 9)
        ptop = 1 if r0 == 0 else 0
        pbot = 1 if r0 + 8 == 128 else 0
        xi = ax.dsl.load(n0_buf[:, :, in_lo:in_hi, :, :])
        y = ax.dsl.conv(xi, w_n2_l, stride=[1, 1, 1], padding=[0, 0, ptop, pbot, 1, 1], layout="NDHWC", output_dtype=ax.bf16)
        y = _layernorm(y.reshape(1, 8 * 128, 256), ln3_w, ln3_b, SAM_EPS)
        ax.dsl.store(y.reshape(1, 1, 8, 128, 256), r=n2_buf[:, :, r0 : r0 + 8, :, :])
    axd.pub(n2_buf)
    axd.sub(n2_buf)

    # Stage 3: net_2 (3x3 pad1 s2 256->512) -> d2_buf [1, 1, 64, 64, 512]
    # 16 output rows/core in 2 tiles of 8 output rows
    w_net2_l = ax.dsl.load(w_net2)
    for t in range(2):
        oy0 = core * 16 + t * 8
        in_lo = max(0, 2 * oy0 - 1)
        in_hi = min(128, 2 * oy0 + 16)
        ptop = 1 if oy0 == 0 else 0
        xi = ax.dsl.load(n2_buf[:, :, in_lo:in_hi, :, :])
        y = ax.dsl.conv(xi, w_net2_l, stride=[1, 2, 2], padding=[0, 0, ptop, 0, 1, 1], layout="NDHWC", output_dtype=ax.bf16)
        ax.dsl.store(y, r=d2_buf[:, :, oy0 : oy0 + 8, :, :])
    axd.pub(d2_buf)
    axd.sub(d2_buf)

    # Stage 4: net_3 (3x3 pad1 s2 512->1024) -> out [1, 1, 32, 32, 1024]
    # 8 output rows/core; split OC=1024 into 4 chunks of 256 so each weight chunk is 2.36 MB (fits in OCM!)
    oy0 = core * 8
    in_lo = max(0, 2 * oy0 - 1)
    in_hi = min(64, 2 * oy0 + 16)
    ptop = 1 if oy0 == 0 else 0
    xi = ax.dsl.load(d2_buf[:, :, in_lo:in_hi, :, :])
    out_tile = ax.dsl.create_tensor((1, 1, 8, 32, 1024), ax.bf16)
    for oc_i in range(4):
        oc0 = oc_i * 256
        w_chunk = ax.dsl.load(w_net3[oc0 : oc0 + 256])
        yc = ax.dsl.conv(xi, w_chunk, stride=[1, 2, 2], padding=[0, 0, ptop, 0, 1, 1], layout="NDHWC", output_dtype=ax.bf16)
        ax.dsl.move(yc, r=out_tile[:, :, :, :, oc0 : oc0 + 256])
    ax.dsl.store(out_tile, r=out[:, :, oy0 : oy0 + 8, :, :])
    return out


# =====================================================================
# 4. CLIP+SAM Projector: clip[1:1025] @ W1^T + sam[0:1024] @ W2^T + b
# =====================================================================
def clip_proj_impl(clip_out, sam_out, w_clip, w_sam, b_proj, out):
    # clip_out: [1152, 1024] BF16 (uses rows 1..1024)
    # sam_out:  [1024, 1024] BF16
    # w_clip:   [1280, 1024] BF16
    # w_sam:    [1280, 1024] BF16
    # b_proj:   [1280] BF16
    # out:      [1024, 1280] BF16
    core = ax.program_id(0)
    rc = 1024 // CORES  # 256
    mt = 128
    wc_l = ax.dsl.load(w_clip)
    ws_l = ax.dsl.load(w_sam)
    bp_l = ax.dsl.load(b_proj).reshape(1, 1, 1280)
    for t in range(rc // mt):
        r0 = core * rc + t * mt
        ci = ax.dsl.load(clip_out[1 + r0 : 1 + r0 + mt]).reshape(1, mt, 1024)
        si = ax.dsl.load(sam_out[r0 : r0 + mt]).reshape(1, mt, 1024)
        y1 = ax.dsl.matmul(ci, wc_l, transposed=True, output_dtype=ax.fp32)
        y2 = ax.dsl.matmul(si, ws_l, transposed=True, output_dtype=ax.fp32)
        y = ax.dsl.add(ax.dsl.add(y1, y2, output_dtype=ax.fp32), bp_l, output_dtype=ax.bf16)
        ax.dsl.store(y.reshape(mt, 1280), r=out[r0 : r0 + mt])
    return out


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def _compile_or_run(fn, name: str, out: Path, args: tuple, verify: bool):
    t0 = time.time()
    cache_dir = out / f"cache_{name}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    builder = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True, cache_path=cache_dir, dump_path=out / f"art_{name}")(fn)
    print(f"[vit_opt/{name}] {'compiling+cmodel' if verify else 'compiling'} ...", flush=True)
    if verify:
        builder[4, 4](*args)
        cands = sorted(cache_dir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
        compiled = cands[-1]
    else:
        compiled = Path(builder[4, 4].compile(*args))
    dest = out / f"{name}.axmodel"
    shutil.copyfile(compiled, dest)
    print(f"[vit_opt/{name}] DONE {time.time() - t0:.1f}s -> {dest} ({dest.stat().st_size} bytes)", flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--target", choices=["patch", "repack", "neck", "proj", "all"], default="all")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(2026)

    if args.target in ("patch", "all"):
        patches = (torch.randn(SAM_NTOK, SAM_H, generator=rng) * 0.2).bfloat16()
        w_patch = (torch.randn(SAM_H, SAM_H, generator=rng) * 0.03).bfloat16()
        b_patch = (torch.randn(SAM_H, generator=rng) * 0.05).bfloat16()
        pos_128 = (torch.randn(SAM_NTOK, SAM_H, generator=rng) * 0.05).bfloat16()
        out_t = torch.zeros_like(patches)
        _compile_or_run(sam_patch_impl, "usvg_sam_patch", args.out, (patches, w_patch, b_patch, pos_128, out_t), args.verify)
        if args.verify:
            ref = patches.float() @ w_patch.float().T + b_patch.float() + pos_128.float()
            c = _cos(out_t, ref)
            print(f"[verify/sam_patch] cos={c:.6f}", flush=True)
            assert c > 0.999

    if args.target in ("repack", "all"):
        x = (torch.randn(SAM_GH, SAM_GW, SAM_H, generator=rng) * 0.2).bfloat16()
        win_out = torch.zeros(100, 16, 16, SAM_H, dtype=torch.bfloat16)
        _compile_or_run(sam_win_pack_impl, "usvg_sam_win_pack", args.out, (x, win_out), args.verify)
        out_back = torch.zeros_like(x)
        _compile_or_run(sam_win_unpack_impl, "usvg_sam_win_unpack", args.out, (win_out, out_back), args.verify)
        if args.verify:
            diff = (out_back.float() - x.float()).abs().max().item()
            pad_max = win_out[99, 2:, :, :].float().abs().max().item()
            print(f"[verify/sam_win_repack] roundtrip max_diff={diff} border_pad_max={pad_max}", flush=True)
            assert diff == 0.0 and pad_max == 0.0

    if args.target in ("neck", "all"):
        x = (torch.randn(SAM_GH, SAM_GW, SAM_H, generator=rng) * 0.2).bfloat16()
        w_n0 = (torch.randn(256, 768, generator=rng) * 0.03).bfloat16()
        ln1_w = (1.0 + 0.05 * torch.randn(256, generator=rng)).bfloat16()
        ln1_b = (0.05 * torch.randn(256, generator=rng)).bfloat16()
        w_n2 = (torch.randn(256, 256, 1, 3, 3, generator=rng) * 0.03).bfloat16()
        ln3_w = (1.0 + 0.05 * torch.randn(256, generator=rng)).bfloat16()
        ln3_b = (0.05 * torch.randn(256, generator=rng)).bfloat16()
        w_net2 = (torch.randn(512, 256, 1, 3, 3, generator=rng) * 0.03).bfloat16()
        w_net3 = (torch.randn(1024, 512, 1, 3, 3, generator=rng) * 0.03).bfloat16()
        n0_buf = torch.zeros(1, 1, 128, 128, 256, dtype=torch.bfloat16)
        n2_buf = torch.zeros(1, 1, 128, 128, 256, dtype=torch.bfloat16)
        d2_buf = torch.zeros(1, 1, 64, 64, 512, dtype=torch.bfloat16)
        out_t = torch.zeros(1, 1, 32, 32, 1024, dtype=torch.bfloat16)
        _compile_or_run(
            sam_neck_impl, "usvg_sam_neck", args.out,
            (x, w_n0, ln1_w, ln1_b, w_n2, ln3_w, ln3_b, w_net2, w_net3, n0_buf, n2_buf, d2_buf, out_t),
            args.verify,
        )
        if args.verify:
            r0 = F.layer_norm(x.float() @ w_n0.float().T, (256,), ln1_w.float(), ln1_b.float(), SAM_EPS)
            r0_nchw = r0.permute(2, 0, 1).unsqueeze(0)
            r2 = F.conv2d(r0_nchw, w_n2[:, :, 0].float(), stride=1, padding=1)[0].permute(1, 2, 0)
            r2 = F.layer_norm(r2, (256,), ln3_w.float(), ln3_b.float(), SAM_EPS)
            r2_nchw = r2.permute(2, 0, 1).unsqueeze(0)
            rd2 = F.conv2d(r2_nchw, w_net2[:, :, 0].float(), stride=2, padding=1)
            ref = F.conv2d(rd2, w_net3[:, :, 0].float(), stride=2, padding=1)[0].permute(1, 2, 0)
            c = _cos(out_t[0, 0], ref)
            print(f"[verify/sam_neck] cos={c:.6f}", flush=True)
            assert c > 0.998

    if args.target in ("proj", "all"):
        clip_out = (torch.randn(1152, 1024, generator=rng) * 0.2).bfloat16()
        sam_out = (torch.randn(1024, 1024, generator=rng) * 0.2).bfloat16()
        w_clip = (torch.randn(1280, 1024, generator=rng) * 0.03).bfloat16()
        w_sam = (torch.randn(1280, 1024, generator=rng) * 0.03).bfloat16()
        b_proj = (torch.randn(1280, generator=rng) * 0.05).bfloat16()
        out_t = torch.zeros(1024, 1280, dtype=torch.bfloat16)
        _compile_or_run(clip_proj_impl, "usvg_clip_proj", args.out, (clip_out, sam_out, w_clip, w_sam, b_proj, out_t), args.verify)
        if args.verify:
            ref = clip_out[1:1025].float() @ w_clip.float().T + sam_out.float() @ w_sam.float().T + b_proj.float()
            c = _cos(out_t, ref)
            print(f"[verify/clip_proj] cos={c:.6f}", flush=True)
            assert c > 0.999


if __name__ == "__main__":
    main()

