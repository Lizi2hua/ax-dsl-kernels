#!/usr/bin/env python3
"""4-core CRUN A/B equivalence check for batch_decode_b8 Batch-Hoisted Core-Pair Split-KV."""
import os, sys, subprocess, tempfile, torch

CHILD = r"""
import os, sys, torch
os.environ["RUN_MODE"] = "CRUN"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import axnn.dsl as ax
from kernels.mixed_batch_llama import flash_attn_batch_decode_impl

@ax.builder(run_mode="CRUN")
def test_bd_attn(
    x, position_ids, request_count, indptr, indices, valid_kv_len, cache_location,
    paged_kv_cache, w_norm_attn,
    w_q, w_scale_q, w_scale2_q, w_norm_q,
    w_k, w_scale_k, w_scale2_k, w_norm_k,
    w_v, w_scale_v, w_scale2_v,
    w_o, w_scale_o, w_scale2_o,
    cos_sin_cache, output,
):
    attn = dict(
        w_norm_attn=w_norm_attn,
        w_q=w_q, w_scale_q=w_scale_q, w_scale2_q=w_scale2_q, w_norm_q=w_norm_q,
        w_k=w_k, w_scale_k=w_scale_k, w_scale2_k=w_scale2_k, w_norm_k=w_norm_k,
        w_v=w_v, w_scale_v=w_scale_v, w_scale2_v=w_scale2_v,
        w_o=w_o, w_scale_o=w_scale_o, w_scale2_o=w_scale2_o,
        cos_sin_cache=cos_sin_cache,
    )
    flash_attn_batch_decode_impl(
        x.reshape(1, x.shape[0], x.shape[1]),
        position_ids=position_ids,
        request_count=request_count,
        indptr=indptr,
        indices=indices,
        valid_kv_len=valid_kv_len,
        cache_location=cache_location,
        paged_kv_cache=paged_kv_cache,
        attn=attn,
        output=output.reshape(1, x.shape[0], x.shape[1]),
        banks=None,
    )
    return output

ax.init(chip_num=1)
torch.manual_seed(42)
B, H, QH, KVH, HD, PAGES = 8, 2048, 16, 2, 256, 24
def nvfp4_w(r, c):
    w = torch.randint(0, 256, (r, c // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = (torch.rand(r, c // 16) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    s2 = torch.full((1,), 0.02, dtype=torch.float32)
    return w, s, s2

wq, wsq, ws2q = nvfp4_w(QH * 2 * HD, H)
wk, wsk, ws2k = nvfp4_w(KVH * HD, H)
wv, wsv, ws2v = nvfp4_w(KVH * HD, H)
wo, wso, ws2o = nvfp4_w(H, QH * HD)
kv = ((torch.rand((PAGES, 2, KVH, 256, HD)) - 0.5) * 0.5).to(torch.float8_e4m3fn)
cs = torch.randn((2048, HD // 4), dtype=torch.float32) * 0.5

# R=5 active slots: hist_lens = [0, 5, 255, 260, 513] -> 0, 1, 1, 2, 3 history pages!
R = 5
hist_lens = [0, 5, 255, 260, 513]
indptr = [0]; indices = []
vlen = torch.zeros((B,), dtype=torch.int32)
cloc = torch.zeros((B, 2), dtype=torch.int32)
cur_p = 0
for r in range(B):
    if r < R:
        hl = hist_lens[r]
        npages = (hl + 255) // 256
        for _ in range(npages):
            indices.append(cur_p); cur_p += 1
        indptr.append(len(indices))
        vlen[r] = hl
        cloc[r, 0] = cur_p; cloc[r, 1] = hl % 256
        cur_p += 1
    else:
        indptr.append(len(indices))
while len(indices) < PAGES: indices.append(0)

x = torch.randn((B, H), dtype=torch.bfloat16) * 0.5
pos = torch.zeros((3, B), dtype=torch.int32)
for r in range(R): pos[:, r] = hist_lens[r]
out = torch.zeros((B, H), dtype=torch.bfloat16)

test_bd_attn[4, 4](
    x, pos, torch.tensor([R], dtype=torch.int32),
    torch.tensor(indptr, dtype=torch.int32),
    torch.tensor(indices[:PAGES], dtype=torch.int32),
    vlen, cloc, kv,
    torch.ones((H,), dtype=torch.float32),
    wq, wsq, ws2q, torch.ones((HD,), dtype=torch.float32),
    wk, wsk, ws2k, torch.ones((HD,), dtype=torch.float32),
    wv, wsv, ws2v,
    wo, wso, ws2o,
    cs, out,
)
torch.save(dict(out=out[:R].clone(), kv=kv.clone()), sys.argv[1])
print("CRUN_SAVED", sys.argv[1], flush=True)
"""

with tempfile.TemporaryDirectory() as td:
    s = os.path.join(td, "child.py")
    open(s, "w").write(CHILD)
    f0, f1 = os.path.join(td, "c0.pt"), os.path.join(td, "c1.pt")
    subprocess.run(["python3", s, f0], env=dict(os.environ, AX_BDEC_SPLIT_KV="0"), check=True)
    subprocess.run(["python3", s, f1], env=dict(os.environ, AX_BDEC_SPLIT_KV="1"), check=True)
    a, b = torch.load(f0), torch.load(f1)
    hist_lens = [0, 5, 255, 260, 513]
    for r in range(5):
        xa, xb = a["out"][r].float(), b["out"][r].float()
        d = (xa - xb).abs()
        cos = torch.nn.functional.cosine_similarity(xa, xb, dim=0).item()
        print(f"[CRUN] req={r} (hist={hist_lens[r]:3d}): max_diff={d.max():.6f} mean_diff={d.mean():.6f} cos={cos:.8f} nan={torch.isnan(xb).any().item()}", flush=True)
        assert not torch.isnan(xb).any().item() and cos > 0.9999
    kv_d = (a["kv"].float() - b["kv"].float()).abs().max().item()
    print(f"[CRUN] kv_max_diff={kv_d:.6f}", flush=True)
    assert kv_d == 0.0
    print("ALL_BDEC_SPLIT_KV_CRUN_PASS", flush=True)
