#!/usr/bin/env python3
"""Fast 1-token (t=0) 40-layer PyTorch FP32 reference on REAL qwen4exp-banks.bin + gdn-nvfp4.bin
to immediately check whether dec_loop40_256k or qwen4_verify8_fused diverges (and where!)."""
import json, math, struct, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

P = Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels")
J = json.loads((P / "qwen4exp-banks.json").read_text())
FILES = {
    "qwen4exp-banks.bin": open(P / "qwen4exp-banks.bin", "rb"),
    "qwen4exp-gdn-nvfp4.bin": open(P / "qwen4exp-gdn-nvfp4.bin", "rb"),
}

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

def rd_raw(name, slice0=None):
    m = J["banks"][name]
    f = FILES[m["file"]]
    sh = m["shape"]
    dt = m["dtype"]
    if slice0 is None:
        f.seek(m["off"])
        buf = bytearray(f.read(m["bytes"]))
        out_sh = sh
    else:
        stride = m["bytes"] // sh[0]
        f.seek(m["off"] + slice0 * stride)
        buf = bytearray(f.read(stride))
        out_sh = sh[1:]
    if dt == "f32":
        return torch.frombuffer(buf, dtype=torch.float32).reshape(out_sh).clone()
    if dt == "bf16":
        return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(out_sh).float()
    if dt == "fp8":
        return torch.frombuffer(buf, dtype=torch.float8_e4m3fn).reshape(out_sh).clone()
    if dt == "e8m0":
        return torch.frombuffer(buf, dtype=torch.uint8).reshape(out_sh).clone()
    if dt == "fp4":
        return torch.frombuffer(buf, dtype=torch.uint8).reshape(out_sh).clone()
    raise ValueError(dt)

def deq_mxfp8(w_fp8, s_e8m0):
    wf = w_fp8.float()
    sf = torch.pow(2.0, s_e8m0.float() - 127.0)
    return (wf.reshape(*wf.shape[:-1], -1, 32) * sf.unsqueeze(-1)).reshape(wf.shape)

def deq_nvfp4(w_u8, s_fp8, s2):
    lo = FP4_LUT[(w_u8 & 0x0F).long()]
    hi = FP4_LUT[((w_u8 >> 4) & 0x0F).long()]
    unp = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sf = s_fp8.float()
    out = (unp.reshape(*unp.shape[:-1], -1, 16) * sf.unsqueeze(-1)).reshape(unp.shape)
    return out * s2.float()

def rmsnorm(x, g, eps=1e-6):
    inv = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return x * inv * g

def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

# Exact same RNG as verify8_vs_dec40_bench.cpp
rng = 0x123456789abcdef
def next_f():
    global rng
    rng = (rng * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    v = (rng >> 40) - (1 << 23)
    return float(v) * (0.06 / float(1 << 23))

tok_all = []
ple_all = []
for _ in range(16 * 2048):
    tok_all.append(next_f())
    ple_all.append(next_f())
tok0 = torch.tensor(tok_all[:2048], dtype=torch.bfloat16).float()
ple0 = torch.tensor(ple_all[:2048], dtype=torch.bfloat16).float()

def hc_read(res, li, is_ffn=False, final=False):
    if final:
        wn = rd_raw("final_hc_norm").reshape(4, 2048) + 1.0
        wd = deq_mxfp8(rd_raw("final_hc_down"), rd_raw("final_hc_down_scale"))
        wu = deq_mxfp8(rd_raw("final_hc_up"), rd_raw("final_hc_up_scale"))
        wi = None
    else:
        p = "hc_ffn" if is_ffn else "hc_attn"
        wn = rd_raw(f"{p}_norm", li).reshape(4, 2048) + 1.0
        wd = deq_mxfp8(rd_raw(f"{p}_down", li), rd_raw(f"{p}_down_scale", li))
        wu = deq_mxfp8(rd_raw(f"{p}_up", li), rd_raw(f"{p}_up_scale", li))
        wi = rd_raw(f"{p}_inject", li)
    xn = rmsnorm(res, wn)  # [4, 2048]
    flat = xn.reshape(1, 8192)
    lo = F.silu((flat @ wd.T) * 0.25)
    gate = torch.sigmoid(lo @ wu.T).reshape(4, 2048)
    mixed = (xn * gate).mean(dim=0, keepdim=True)  # [1, 2048]
    inj = (2.0 * torch.sigmoid((flat @ wi.T) * 0.25)).reshape(4, 1) if wi is not None else None
    return mixed, inj

res = tok0.unsqueeze(0).repeat(4, 1)  # [4, 2048]

for li in range(40):
    if li == 1:
        # PLE
        wk = deq_mxfp8(rd_raw("ple_key"), rd_raw("ple_key_scale"))
        wv = deq_mxfp8(rd_raw("ple_value"), rd_raw("ple_value_scale"))
        nk = rd_raw("ple_norm_key").reshape(4, 2048) + 1.0
        nq = rd_raw("ple_norm_query").reshape(4, 2048) + 1.0
        nc = rd_raw("ple_norm_conv").reshape(4, 2048) + 1.0
        wc = rd_raw("ple_conv").reshape(4, 2048, 4)
        k = rmsnorm((ple0.unsqueeze(0) @ wk.T).reshape(4, 2048), nk)
        q = rmsnorm(res, nq)
        v = (ple0.unsqueeze(0) @ wv.T).reshape(1, 2048)
        sc = (k * q).sum(dim=-1, keepdim=True) * (2048.0 ** -0.5)
        gt = torch.sigmoid(torch.sign(sc) * torch.sqrt(sc.abs().clamp(min=1e-6)))
        gated = v * gt  # [4, 2048]
        normed = rmsnorm(gated, nc)
        conv_out = F.silu(normed * wc[:, :, 3])  # t=0 -> hist=0, only tap 3!
        res = res + gated + conv_out

    mixed, inj = hc_read(res, li, is_ffn=False)
    if (li + 1) % 4 != 0:
        gi = li - (li // 4)
        wq = deq_nvfp4(rd_raw("gdn_w_q", gi), rd_raw("gdn_w_q_scale", gi), rd_raw("gdn_w_q_scale2", gi))
        wk = deq_nvfp4(rd_raw("gdn_w_k", gi), rd_raw("gdn_w_k_scale", gi), rd_raw("gdn_w_k_scale2", gi))
        wv = deq_nvfp4(rd_raw("gdn_w_v", gi), rd_raw("gdn_w_v_scale", gi), rd_raw("gdn_w_v_scale2", gi))
        wz = deq_nvfp4(rd_raw("gdn_w_z", gi), rd_raw("gdn_w_z_scale", gi), rd_raw("gdn_w_z_scale2", gi))
        wb = rd_raw("gdn_w_b", gi)
        wqc = rd_raw("gdn_w_q_conv", gi)[:, 0, 3]
        wkc = rd_raw("gdn_w_k_conv", gi)[:, 0, 3]
        wvc = rd_raw("gdn_w_v_conv", gi)[:, 0, 3]
        q = F.silu((mixed @ wq.T) * wqc).reshape(16, 128)
        k = F.silu((mixed @ wk.T) * wkc).reshape(16, 128)
        v = F.silu((mixed @ wv.T) * wvc).reshape(32, 128)
        z = (mixed @ wz.T).reshape(32, 128)
        beta = torch.sigmoid(mixed @ wb.T).reshape(32, 1)
        qn = (l2norm(q) * (128.0 ** -0.5)).repeat_interleave(2, dim=0)
        kn = l2norm(k).repeat_interleave(2, dim=0)
        o = (qn * kn).sum(dim=-1, keepdim=True) * (v * beta)
        on = rmsnorm(o, rd_raw("gdn_o_norm", gi).reshape(1, 128)) * torch.sigmoid(z)
        wo = deq_nvfp4(rd_raw("gdn_w_o", gi), rd_raw("gdn_w_o_scale", gi), rd_raw("gdn_w_o_scale2", gi))
        attn_out = on.reshape(1, 4096) @ wo.T
    else:
        qi = li // 4
        wq = deq_mxfp8(rd_raw("qsa_w_q", qi), rd_raw("qsa_w_q_scale", qi))
        wv = deq_mxfp8(rd_raw("qsa_w_v", qi), rd_raw("qsa_w_v_scale", qi))
        wo = deq_mxfp8(rd_raw("qsa_w_o", qi), rd_raw("qsa_w_o_scale", qi))
        qg = (mixed @ wq.T).reshape(16, 2, 256)
        gate = torch.sigmoid(qg[:, 1, :])
        v = (mixed @ wv.T).reshape(2, 256).repeat_interleave(8, dim=0)
        # t=0 single token -> softmax([0]) = 1 -> attn_out = v!
        attn_out = (v * gate).reshape(1, 4096) @ wo.T
    res = res + attn_out * inj

    mixed_f, inj_f = hc_read(res, li, is_ffn=True)
    wr = rd_raw("moe_route", li)
    wrs = rd_raw("moe_route_scale", li)
    wrs2 = rd_raw("moe_route_scale2", li)
    rlogits = (mixed_f @ wr.T) * (wrs * wrs2)
    probs = F.softmax(rlogits, dim=-1)
    topw, topi = torch.topk(probs, 8, dim=-1)
    topw = topw / topw.sum(dim=-1, keepdim=True)

    # Shared expert
    sh_gp = deq_mxfp8(rd_raw("moe_shared_gate_proj", li), rd_raw("moe_shared_gate_proj_scale", li))
    sh_up = deq_mxfp8(rd_raw("moe_shared_up_proj", li), rd_raw("moe_shared_up_proj_scale", li))
    sh_dn = deq_mxfp8(rd_raw("moe_shared_down_proj", li), rd_raw("moe_shared_down_proj_scale", li))
    sh_g = torch.sigmoid(mixed_f @ rd_raw("moe_shared_gate", li))
    ffn = (F.silu(mixed_f @ sh_gp.T) * (mixed_f @ sh_up.T)) @ sh_dn.T * sh_g

    # Read ONLY the 8 selected experts for layer li
    m_gu = J["banks"]["moe_expert_gate_up"]
    m_gus = J["banks"]["moe_expert_gate_up_scale"]
    m_gus2 = J["banks"]["moe_expert_gate_up_scale2"]
    m_dn = J["banks"]["moe_expert_down"]
    m_dns = J["banks"]["moe_expert_down_scale"]
    m_dns2 = J["banks"]["moe_expert_down_scale2"]
    fbin = FILES["qwen4exp-banks.bin"]
    for k_i in range(8):
        e = int(topi[0, k_i].item())
        w_e = float(topw[0, k_i].item())
        idx = li * 256 + e
        fbin.seek(m_gu["off"] + idx * 1024 * 1024); w_gu = torch.frombuffer(bytearray(fbin.read(1024*1024)), dtype=torch.uint8).reshape(1024, 1024)
        fbin.seek(m_gus["off"] + idx * 1024 * 128); s_gu = torch.frombuffer(bytearray(fbin.read(1024*128)), dtype=torch.float8_e4m3fn).reshape(1024, 128)
        fbin.seek(m_gus2["off"] + idx * 8); s2_gu = torch.frombuffer(bytearray(fbin.read(8)), dtype=torch.float32)
        fbin.seek(m_dn["off"] + idx * 2048 * 256); w_dn = torch.frombuffer(bytearray(fbin.read(2048*256)), dtype=torch.uint8).reshape(2048, 256)
        fbin.seek(m_dns["off"] + idx * 2048 * 32); s_dn = torch.frombuffer(bytearray(fbin.read(2048*32)), dtype=torch.float8_e4m3fn).reshape(2048, 32)
        fbin.seek(m_dns2["off"] + idx * 4); s2_dn = torch.frombuffer(bytearray(fbin.read(4)), dtype=torch.float32)
        g_w = deq_nvfp4(w_gu[:512], s_gu[:512], s2_gu[0])
        u_w = deq_nvfp4(w_gu[512:], s_gu[512:], s2_gu[1])
        d_w = deq_nvfp4(w_dn, s_dn, s2_dn[0])
        act = F.silu(mixed_f @ g_w.T) * (mixed_f @ u_w.T)
        ffn = ffn + (act @ d_w.T) * w_e
    res = res + ffn * inj_f

h_fin, _ = hc_read(res, -1, final=True)
lm_w = deq_mxfp8(rd_raw("lm_head"), rd_raw("lm_head_scale"))
logits = (h_fin @ lm_w.T).squeeze(0)
topv, topi = torch.topk(logits, 5)
print("PyTorch 40L t=0 h_fin[:8]:", h_fin[0, :8].tolist())
print("PyTorch 40L t=0 top5:", [(int(i), round(float(v), 3)) for i, v in zip(topi, topv)])
