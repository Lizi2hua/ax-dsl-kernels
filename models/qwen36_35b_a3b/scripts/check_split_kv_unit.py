import os
#!/usr/bin/env python3
"""Fast unit PYRUN/CRUN check for paged_flash_attention_split_kv vs paged_flash_attention."""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["pyrun", "crun"], default="pyrun")
args = ap.parse_args()
os.environ["RUN_MODE"] = "PYRUN" if args.mode == "pyrun" else "CRUN"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import axnn.dsl as ax
from kernels.flash_attn_fp8 import paged_flash_attention, paged_flash_attention_split_kv
from ax_kernels.config import RUN_MODE

ax.init(chip_num=1)

@ax.builder(run_mode=RUN_MODE)
def test_ref(q_all, k_all, v_all, kv_cache, indices, page_start, hpages, vlen, out_all):
    cid = ax.program_id(0)
    kv_head = cid // 2
    q_local = ax.dsl.load(q_all[cid : cid + 1]).reshape(8, 4, 256)
    k_local = ax.dsl.load(k_all[kv_head : kv_head + 1]).reshape(8, 1, 256)
    v_local = ax.dsl.load(v_all[kv_head : kv_head + 1]).reshape(8, 1, 256)
    idx_ocm = ax.dsl.load(indices)
    ps_ocm = ax.dsl.load(page_start)
    hp_ocm = ax.dsl.load(hpages)
    vl_ocm = ax.dsl.load(vlen)
    res = paged_flash_attention(
        q_local, k_local, v_local, kv_cache, idx_ocm, ps_ocm, hp_ocm, kv_head,
        is_causal=True, valid_kv_len=vl_ocm,
    )
    ax.dsl.store(res.reshape(1, 8, 1024), r=out_all[cid : cid + 1])
    return out_all

@ax.builder(run_mode=RUN_MODE)
def test_split(q_all, k_all, v_all, kv_cache, indices, page_start, hpages, vlen, out_all):
    cid = ax.program_id(0)
    cnum = ax.num_programs(0)
    kv_head = cid // 2
    prank = cid % 2
    q_local = ax.dsl.load(q_all[cid : cid + 1]).reshape(8, 4, 256)
    k_local = ax.dsl.load(k_all[kv_head : kv_head + 1]).reshape(8, 1, 256)
    v_local = ax.dsl.load(v_all[kv_head : kv_head + 1]).reshape(8, 1, 256)
    idx_ocm = ax.dsl.load(indices)
    ps_ocm = ax.dsl.load(page_start)
    hp_ocm = ax.dsl.load(hpages)
    vl_ocm = ax.dsl.load(vlen)
    res = paged_flash_attention_split_kv(
        q_local, k_local, v_local, kv_cache, idx_ocm, ps_ocm, hp_ocm, kv_head,
        core_id=cid, core_count=cnum, pair_rank=prank, cores_per_kv=2,
        is_causal=True, valid_kv_len=vl_ocm, slot_tag="_t",
    )
    ax.dsl.store(res.reshape(1, 8, 1024), r=out_all[cid : cid + 1])
    return out_all

torch.manual_seed(7)
q_all = (torch.randn(4, 8, 4, 256) * 0.4).to(torch.bfloat16)
k_all = (torch.randn(2, 8, 1, 256) * 0.4).to(torch.bfloat16)
v_all = (torch.randn(2, 8, 1, 256) * 0.4).to(torch.bfloat16)
kv_cache = ((torch.rand(12, 2, 2, 256, 256) - 0.5) * 0.5).to(torch.float8_e4m3fn)
indices = torch.tensor([3, 7, 1, 9, 4, 0, 11, 2, 5, 8, 6, 10], dtype=torch.int32)

for hp, vl in [(0, 0), (1, 10), (1, 256), (2, 310), (3, 700), (5, 1150), (6, 1536)]:
    ps = torch.tensor([2], dtype=torch.int32)
    hpt = torch.tensor([hp], dtype=torch.int32)
    vlt = torch.tensor([vl], dtype=torch.int32)
    o_ref = torch.zeros(4, 8, 1024, dtype=torch.bfloat16)
    o_sp = torch.zeros(4, 8, 1024, dtype=torch.bfloat16)
    test_ref[4, 4](q_all, k_all, v_all, kv_cache, indices, ps, hpt, vlt, o_ref)
    test_split[4, 4](q_all, k_all, v_all, kv_cache, indices, ps, hpt, vlt, o_sp)
    diff = (o_sp.float() - o_ref.float()).abs().max().item()
    mean_diff = (o_sp.float() - o_ref.float()).abs().mean().item()
    print(f"{args.mode.upper()} Split-KV hp={hp} vl={vl}: max_diff={diff:.6f}, mean_diff={mean_diff:.6f}, ref_max={o_ref.float().abs().max().item():.4f}", flush=True)
    assert not torch.isnan(o_sp).any() and not torch.isinf(o_sp).any()
    assert diff <= 0.016, f"Too large diff {diff}"
print(f"UNIT_SPLIT_KV_{args.mode.upper()}_ALL_7_CASES_PASSED", flush=True)
