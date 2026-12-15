#!/usr/bin/env python3
"""4-core CRUN bit-exact unit test for compact [T+2, C] Conv1D snapshots (nprev=0,1,3,5,8)."""
import os, sys, torch, numpy as np
os.environ["RUN_MODE"] = "CRUN"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import axnn.dsl as ax
from ax_kernels.models.bank_access import load_tile, store_tile
from kernels.verify_dflash_1blk import _verify_conv1d_silu_ocm

@ax.builder(run_mode="CRUN")
def test_conv_snap(proj, w, st_in, snap_buf, nprev, out_y):
    cid = ax.program_id(0); cn = ax.num_programs(0)
    C = proj.shape[-1] // cn
    sl = slice(cid * C, (cid + 1) * C)
    snap_contig = len(snap_buf.shape) == 2
    s_sl = snap_buf[:, sl] if snap_contig else snap_buf[:, :, sl]
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    npv = ax.dsl.load(nprev)
    has_prev = ax.dsl.clip(npv, min=0, max=1)
    prev_row = ax.dsl.sub(ax.dsl.maximum(npv, one), one, output_dtype=ax.int32)
    cst = load_tile(st_in[:, :, sl])
    offs = ax.dsl.from_numpy(np.arange(3, dtype=np.int32)) if snap_contig else None
    def _rest(_, c):
        if snap_contig:
            idx3 = ax.dsl.add(prev_row, offs, output_dtype=ax.int32)
            r = ax.dsl.index_select(load_tile(s_sl), idx3, dim=0).reshape(1, 3, C)
        else:
            r = load_tile(s_sl, index=prev_row).reshape(1, 3, C)
        store_tile(r, r=st_in[:, :, sl])
        return (r,)
    (cst,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, has_prev, one, _rest, cst, unroll_factor=1)
    p_loc = load_tile(proj[:, :, sl])
    y = _verify_conv1d_silu_ocm(p_loc, w[sl, :], cst, s_sl, 4, "u_conv")
    store_tile(y, r=out_y[:, :, sl])
    return out_y

ax.init(chip_num=1)
torch.manual_seed(7)
T, C = 8, 2048
proj1 = (torch.randn((1, T, C)) * 0.5).to(torch.bfloat16)
proj2 = (torch.randn((1, T, C)) * 0.5).to(torch.bfloat16)
w = (torch.randn((C, 1, 4)) * 0.3).to(torch.bfloat16)
st0 = (torch.randn((1, 3, C)) * 0.5).to(torch.bfloat16)

def run_pair(contig):
    st = st0.clone()
    snap = torch.zeros((T + 2, C), dtype=torch.bfloat16) if contig else torch.zeros((T, 3, C), dtype=torch.bfloat16)
    y1 = torch.zeros_like(proj1)
    test_conv_snap[4, 4](proj1, w, st, snap, torch.tensor([0], dtype=torch.int32), y1)
    outs = [y1.clone()]; sts = []
    for npv in (1, 3, 5, 8):
        st_k = st0.clone()
        snap_k = snap.clone()
        yk = torch.zeros_like(proj2)
        test_conv_snap[4, 4](proj2, w, st_k, snap_k, torch.tensor([npv], dtype=torch.int32), yk)
        outs.append(yk.clone()); sts.append(st_k.clone())
    return outs, sts

o_old, s_old = run_pair(False)
o_new, s_new = run_pair(True)
max_o = max((a.float() - b.float()).abs().max().item() for a, b in zip(o_old, o_new))
max_s = max((a.float() - b.float()).abs().max().item() for a, b in zip(s_old, s_new))
print(f"COMPACT_CONV_SNAP CRUN (nprev=0,1,3,5,8): max_y_diff={max_o:.6f} max_st_diff={max_s:.6f}", flush=True)
assert max_o == 0.0 and max_s == 0.0
print("ALL_CONV_SNAP_CONTIG_CRUN_BITEXACT_PASS", flush=True)
