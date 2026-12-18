"""Unit tests for Round 17 + Qwen3.6-derived kernel optimizations."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import axnn.dsl as ax

from models.deepseek_v4_1_flash.kernels.attention_opt import dsv41_split_kv_lse_merge_c4
from models.deepseek_v4_1_flash.kernels.collectives_c4 import (
    simulate_dual_ring_all_reduce_bf16,
    simulate_dual_ring_all_reduce_fp8_bf16,
)
from models.deepseek_v4_1_flash.kernels.dspark_c4 import (
    dsv41_dspark_fused_step_c4,
    dsv41_dspark_fused_tail_c4,
)
from models.deepseek_v4_1_flash.kernels.weights_native import pack_mxfp8


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = a.double().reshape(-1), b.double().reshape(-1)
    return float((x @ y) / (x.norm() * y.norm()))


def test_r17_prefill_fp8_allreduce_accuracy_and_bandwidth():
    torch.manual_seed(17)
    partials = [(torch.randn((256, 5120)) * 0.4).bfloat16() for _ in range(4)]
    ref = simulate_dual_ring_all_reduce_bf16(partials)
    got, ratio = simulate_dual_ring_all_reduce_fp8_bf16(partials)
    assert ratio < 0.51
    for c in range(4):
        assert torch.equal(got[c], got[0])
        assert _cos(got[c], ref[0]) > 0.9990


def test_r17_split_kv_lse_merge_pyrun():
    torch.manual_seed(31)
    rows, heads, dim, n_pages, page_sz = 2, 8, 64, 16, 32
    q = (torch.randn((rows, heads, dim)) * 0.3).bfloat16()
    kp = (torch.randn((n_pages, page_sz, dim)) * 0.3).bfloat16()
    vp = (torch.randn((n_pages, page_sz, dim)) * 0.3).bfloat16()
    out = torch.empty_like(q)
    sc = dim**-0.5
    ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False)(dsv41_split_kv_lse_merge_c4.func)[4, 4](
        q_lat=q, k_pages=kp, v_pages=vp, out_attn=out, scale_f32=sc,
    )
    kf = kp.reshape(-1, dim).float()
    vf = vp.reshape(-1, dim).float()
    qf = q.reshape(-1, dim).float()
    ref = (F.softmax((qf @ kf.T) * sc, dim=-1) @ vf).reshape(rows, heads, dim).bfloat16()
    assert _cos(out, ref) > 0.9999


def test_r17_dspark_mxfp8_head_and_fused_tail_pyrun():
    torch.manual_seed(29)
    rows, hidden, v_shard = 4, 256, 512
    res = (torch.randn((rows, 4, hidden)) * 0.4).bfloat16()
    pre = torch.zeros((rows, 4), dtype=torch.float32)
    pre[:, 0] = 1.0
    nw = torch.ones((hidden,), dtype=torch.bfloat16)
    hw_bf16 = (torch.randn((v_shard, hidden)) * 0.2).bfloat16()
    hw_fp8, hs_e8m0 = pack_mxfp8(hw_bf16)

    out_v = torch.empty((rows, 8), dtype=torch.float32)
    out_i = torch.empty((rows, 8), dtype=torch.int32)
    ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False)(dsv41_dspark_fused_tail_c4.func)[4, 4](
        residual_draft=res,
        incoming_pre=pre,
        norm_w=nw,
        head_w=hw_fp8,
        head_scale=hs_e8m0,
        local_top2_val=out_v,
        local_top2_id=out_i,
        vocab_offset=0,
    )
    folded = (res.float() * pre[:, :, None]).sum(dim=1).bfloat16().float()
    hn = (folded * (folded.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * nw.float()).bfloat16().float()
    hw_deq = hw_fp8.float() * torch.exp2(hs_e8m0.view(torch.uint8).float() - 127.0).repeat_interleave(32, dim=-1)
    ref_top1 = (hn @ hw_deq.T).argmax(dim=-1)
    got_top1 = out_i.gather(1, out_v.argmax(dim=-1, keepdim=True)).squeeze(-1)
    assert torch.equal(got_top1, ref_top1)

    taps = (torch.randn((rows, 3, hidden)) * 0.3).bfloat16()
    sw = (torch.randn((hidden, 3 * hidden)) * 0.1).bfloat16()
    sv = torch.empty((rows, 8), dtype=torch.float32)
    si = torch.empty((rows, 8), dtype=torch.int32)
    ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False)(dsv41_dspark_fused_step_c4.func)[4, 4](
        taps_3l=taps,
        seed_proj_w=sw,
        norm_w=nw,
        head_w=hw_fp8,
        head_scale=hs_e8m0,
        local_top2_val=sv,
        local_top2_id=si,
        vocab_offset=0,
    )
    h_seed = (taps.reshape(rows, -1).float() @ sw.float().T).bfloat16().float()
    h_n = (h_seed * (h_seed.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * nw.float()).bfloat16().float()
    ref2 = (h_n @ hw_deq.T).argmax(dim=-1)
    got2 = si.gather(1, sv.argmax(dim=-1, keepdim=True)).squeeze(-1)
    assert torch.equal(got2, ref2)
