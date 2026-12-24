"""Build & cmodel-verify deterministic FP32-accumulated matmul-based usvg_sam_neck.axmodel.

Replaces ax.dsl.conv (which exhibits ~1800-elem non-deterministic jitter on AX8860 silicon)
with exact 9-tap shifted 1x1 FP32-accumulated ax.dsl.matmul for neck.2, net_2, and net_3.
Keeps exact same I/O signature as build_vit_opt.py::sam_neck_impl (drop-in replacement).
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import axnn.dsl as ax
from axnn.dsl import parallel as axd

CORES = 4
SAM_EPS = 1e-6


def _layernorm(x, w, b, eps: float):
    """Row-wise LayerNorm on [1, M, C] BF16 -> BF16 (exact FP32 stats)."""
    n = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=x.shape[-1])
    mean = ax.dsl.div(ax.dsl.sum(x, dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    xc = ax.dsl.sub(x, mean, output_dtype=ax.fp32)
    var = ax.dsl.div(ax.dsl.sum(ax.dsl.mul(xc, xc, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32), n)
    den = ax.dsl.sqrt(ax.dsl.add(var, ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)))
    y = ax.dsl.mul(ax.dsl.div(xc, den, output_dtype=ax.fp32), ax.dsl.load(w).reshape(1, 1, x.shape[-1]), output_dtype=ax.fp32)
    return ax.dsl.add(y, ax.dsl.load(b).reshape(1, 1, x.shape[-1]), output_dtype=ax.bf16)


def sam_neck_matmul_impl(x, w_n0, ln1_w, ln1_b, w_n2, ln3_w, ln3_b, w_net2, w_net3, n0_buf, n2_buf, d2_buf, out):
    # Exact same I/O shapes as build_vit_opt.py:
    #   x:      [128, 128, 768] BF16
    #   w_n0:   [256, 768] BF16
    #   ln1_w/b:[256] BF16
    #   w_n2:   [256, 256, 1, 3, 3] BF16
    #   ln3_w/b:[256] BF16
    #   w_net2: [512, 256, 1, 3, 3] BF16
    #   w_net3: [1024, 512, 1, 3, 3] BF16
    #   n0_buf: [1, 1, 128, 128, 256] BF16
    #   n2_buf: [1, 1, 128, 128, 256] BF16
    #   d2_buf: [1, 1, 64, 64, 512] BF16
    #   out:    [1, 1, 32, 32, 1024] BF16
    core = ax.program_id(0)

    # Stage 1: neck.0 (1x1 768->256, FP32 acc -> BF16) + neck.1 (LN) -> n0_buf
    w_n0_l = ax.dsl.load(w_n0)
    for t in range(4):
        r0 = core * 32 + t * 8
        xi = ax.dsl.load(x[r0 : r0 + 8]).reshape(1, 8 * 128, 768)
        y_f32 = ax.dsl.matmul(xi, w_n0_l, transposed=True, output_dtype=ax.fp32)
        y = _layernorm(ax.dsl.cast(y_f32, dtype=ax.bf16), ln1_w, ln1_b, SAM_EPS)
        ax.dsl.store(y.reshape(1, 1, 8, 128, 256), r=n0_buf[:, :, r0 : r0 + 8, :, :])
    axd.pub(n0_buf)
    axd.sub(n0_buf)

    # Stage 2: neck.2 (3x3 pad1 s1 256->256 via 9x FP32 matmul) + neck.3 (LN) -> n2_buf
    w_n2_l = ax.dsl.load(w_n2)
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
        for ky in range(3):
            for kx in range(3):
                xk = ax.dsl.create_tensor((8, 128, 256), ax.bf16)
                ax.dsl.move(x_pad[ky : ky + 8, kx : kx + 128, :], r=xk)
                wk = ax.dsl.create_tensor((256, 256, 1, 1, 1), ax.bf16)
                ax.dsl.move(w_n2_l[:, :, 0:1, ky : ky + 1, kx : kx + 1], r=wk)
                wk = wk.reshape(256, 256)
                pk = ax.dsl.matmul(xk.reshape(8 * 128, 256), wk, transposed=True, output_dtype=ax.fp32)
                ax.dsl.add(acc, pk, r=acc, output_dtype=ax.fp32)
        y = _layernorm(ax.dsl.cast(acc, dtype=ax.bf16).reshape(1, 8 * 128, 256), ln3_w, ln3_b, SAM_EPS)
        ax.dsl.store(y.reshape(1, 1, 8, 128, 256), r=n2_buf[:, :, r0 : r0 + 8, :, :])
    axd.pub(n2_buf)
    axd.sub(n2_buf)

    # Stage 3: net_2 (3x3 pad1 s2 256->512 via 9x FP32 matmul) -> d2_buf [1, 1, 64, 64, 512]
    w_net2_l = ax.dsl.load(w_net2)
    for t in range(2):
        oy0 = core * 16 + t * 8
        in_lo = max(0, 2 * oy0 - 1)
        in_hi = min(128, 2 * oy0 + 16)
        ptop = 1 if oy0 == 0 else 0
        h_in = in_hi - in_lo

        # 8 output rows with stride 2 need padded input rows 0..16 (max ky=2, 2*7+2=16 -> height 18 for slice ky:ky+16)
        x_pad = ax.dsl.zeros((18, 130, 256), ax.bf16)
        xi = ax.dsl.load(n2_buf[:, :, in_lo:in_hi, :, :]).reshape(h_in, 128, 256)
        ax.dsl.move(xi, r=x_pad[ptop : ptop + h_in, 1:129, :])

        acc = ax.dsl.zeros((8 * 64, 512), ax.fp32)
        for ky in range(3):
            for kx in range(3):
                # Extract stride-2 subgrid [8, 64, 256] from x_pad[ky:ky+16, kx:kx+128, :]
                x_sub = ax.dsl.create_tensor((16, 128, 256), ax.bf16)
                ax.dsl.move(x_pad[ky : ky + 16, kx : kx + 128, :], r=x_sub)
                xk = ax.dsl.create_tensor((8, 1, 64, 1, 256), ax.bf16)
                ax.dsl.move(x_sub.reshape(8, 2, 64, 2, 256)[:, 0:1, :, 0:1, :], r=xk)
                wk = ax.dsl.create_tensor((512, 256, 1, 1, 1), ax.bf16)
                ax.dsl.move(w_net2_l[:, :, 0:1, ky : ky + 1, kx : kx + 1], r=wk)
                wk = wk.reshape(512, 256)
                pk = ax.dsl.matmul(xk.reshape(8 * 64, 256), wk, transposed=True, output_dtype=ax.fp32)
                ax.dsl.add(acc, pk, r=acc, output_dtype=ax.fp32)
        y = ax.dsl.cast(acc, dtype=ax.bf16).reshape(1, 1, 8, 64, 512)
        ax.dsl.store(y, r=d2_buf[:, :, oy0 : oy0 + 8, :, :])
    axd.pub(d2_buf)
    axd.sub(d2_buf)

    # Stage 4: net_3 (3x3 pad1 s2 512->1024 via 9x FP32 matmul) -> out [1, 1, 32, 32, 1024]
    oy0 = core * 8
    in_lo = max(0, 2 * oy0 - 1)
    in_hi = min(64, 2 * oy0 + 16)
    ptop = 1 if oy0 == 0 else 0
    h_in = in_hi - in_lo

    x_pad = ax.dsl.zeros((18, 66, 512), ax.bf16)
    xi = ax.dsl.load(d2_buf[:, :, in_lo:in_hi, :, :]).reshape(h_in, 64, 512)
    ax.dsl.move(xi, r=x_pad[ptop : ptop + h_in, 1:65, :])

    out_tile = ax.dsl.create_tensor((8 * 32, 1024), ax.bf16)
    for oc_i in range(4):
        oc0 = oc_i * 256
        w_net3_c = ax.dsl.load(w_net3[oc0 : oc0 + 256])
        acc = ax.dsl.zeros((8 * 32, 256), ax.fp32)
        for ky in range(3):
            for kx in range(3):
                x_sub = ax.dsl.create_tensor((16, 64, 512), ax.bf16)
                ax.dsl.move(x_pad[ky : ky + 16, kx : kx + 64, :], r=x_sub)
                xk = ax.dsl.create_tensor((8, 1, 32, 1, 512), ax.bf16)
                ax.dsl.move(x_sub.reshape(8, 2, 32, 2, 512)[:, 0:1, :, 0:1, :], r=xk)
                wk = ax.dsl.create_tensor((256, 512, 1, 1, 1), ax.bf16)
                ax.dsl.move(w_net3_c[:, :, 0:1, ky : ky + 1, kx : kx + 1], r=wk)
                wk = wk.reshape(256, 512)
                pk = ax.dsl.matmul(xk.reshape(8 * 32, 512), wk, transposed=True, output_dtype=ax.fp32)
                ax.dsl.add(acc, pk, r=acc, output_dtype=ax.fp32)
        ax.dsl.move(ax.dsl.cast(acc, dtype=ax.bf16), r=out_tile[:, oc0 : oc0 + 256])
    ax.dsl.store(out_tile.reshape(1, 1, 8, 32, 1024), r=out[:, :, oy0 : oy0 + 8, :, :])
    return out


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out_sam_neck_fp32acc"
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    rng = torch.Generator().manual_seed(2026)
    x = (torch.randn(128, 128, 768, generator=rng) * 0.2).bfloat16()
    w_n0 = (torch.randn(256, 768, generator=rng) * 0.03).bfloat16()
    ln1_w = (torch.ones(256) + torch.randn(256, generator=rng) * 0.05).bfloat16()
    ln1_b = (torch.randn(256, generator=rng) * 0.05).bfloat16()
    w_n2 = (torch.randn(256, 256, 1, 3, 3, generator=rng) * 0.02).bfloat16()
    ln3_w = (torch.ones(256) + torch.randn(256, generator=rng) * 0.05).bfloat16()
    ln3_b = (torch.randn(256, generator=rng) * 0.05).bfloat16()
    w_net2 = (torch.randn(512, 256, 1, 3, 3, generator=rng) * 0.02).bfloat16()
    w_net3 = (torch.randn(1024, 512, 1, 3, 3, generator=rng) * 0.015).bfloat16()
    n0_buf = torch.zeros(1, 1, 128, 128, 256, dtype=torch.bfloat16)
    n2_buf = torch.zeros(1, 1, 128, 128, 256, dtype=torch.bfloat16)
    d2_buf = torch.zeros(1, 1, 64, 64, 512, dtype=torch.bfloat16)
    out = torch.zeros(1, 1, 32, 32, 1024, dtype=torch.bfloat16)

    t0 = time.time()
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out_dir / "art",
    )(sam_neck_matmul_impl)
    print("[sam_neck_fp32acc] compiling + cmodel verify...", flush=True)
    builder[4, 4](x, w_n0, ln1_w, ln1_b, w_n2, ln3_w, ln3_b, w_net2, w_net3, n0_buf, n2_buf, d2_buf, out)
    cands = sorted(cache_dir.glob("*.compiled.axmodel"), key=lambda p: p.stat().st_mtime)
    dest = out_dir / "usvg_sam_neck.axmodel"
    shutil.copyfile(cands[-1], dest)
    print(f"[sam_neck_fp32acc] DONE {time.time()-t0:.1f}s -> {dest} ({dest.stat().st_size} bytes)", flush=True)

    # PyTorch exact BF16 reference (matching deepencoder.py)
    def ln2d(t, w, b):
        # t: [1, C, H, W] BF16
        tf = t.float()
        u = tf.mean(1, keepdim=True)
        s = (tf - u).pow(2).mean(1, keepdim=True)
        y = (tf - u) / torch.sqrt(s + SAM_EPS)
        return (w.float()[:, None, None] * y + b.float()[:, None, None]).bfloat16()

    x_nchw = x.permute(2, 0, 1).unsqueeze(0)  # [1, 768, 128, 128]
    y0 = F.conv2d(x_nchw, w_n0[:, :, None, None])
    y1 = ln2d(y0, ln1_w, ln1_b)
    y2 = F.conv2d(y1, w_n2[:, :, 0, :, :], padding=1)
    y3 = ln2d(y2, ln3_w, ln3_b)
    y4 = F.conv2d(y3, w_net2[:, :, 0, :, :], stride=2, padding=1)
    ref = F.conv2d(y4, w_net3[:, :, 0, :, :], stride=2, padding=1)[0].permute(1, 2, 0).float()

    got = out[0, 0].float()
    diff = (got - ref).abs()
    cos = _cos(got, ref)
    rel = diff.norm().item() / (ref.norm().item() + 1e-12)
    print(f"[verify/sam_neck_fp32acc] cos={cos:.7f}, rel={rel:.6f}, max_abs={diff.max().item():.6f}, mean_abs={diff.mean().item():.6f}", flush=True)
    assert cos > 0.9999, f"cos too low: {cos}"


if __name__ == "__main__":
    main()