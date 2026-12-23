"""Compile the 48-layer decoder and the reusable six-layer prefill graph."""
from pathlib import Path

import torch
import axnn.dsl as ax

from config import PAGES
from babelfish_text_kernel import (  # noqa: E402
    TOPK as CHUNK_TOP,
    TOPK_CHUNKS as CHUNK_N,
    create_babelfish_kernel,
    enable_nonzero_padding,
    prefixed_group_arguments,
)

# Qwen3-Omni Thinker dimensions
H = 2048
HQ = 32
KVH = 4
HD = 128
E = 128
MI = 768
TOPK_EXPERTS = 8
VOCAB = 152064
ROPE_THETA = 1000000.0
HEAD_ROWS_DECODE = 1
GROUPS = 8
GROUP_LAYERS = 6
ROT = HD

def rope_tables(rows: int):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
    ang = torch.arange(rows, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().contiguous(), ang.sin().contiguous()


def nv(n: int, k: int, rng: torch.Generator):
    q = torch.randint(0, 256, (n, k // 2), generator=rng, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = torch.randint(120, 126, (n, k // 16), generator=rng, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return q, s


def attn_weights(rng: torch.Generator):
    w = {
        "w_norm_attn": torch.ones(H, dtype=torch.float32),
        "w_norm_q": torch.ones(HD, dtype=torch.float32),
        "w_norm_k": torch.ones(HD, dtype=torch.float32),
    }
    for name, (n, k) in (("q", (HQ * HD, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, HQ * HD))):
        w["w_" + name], w["w_scale_" + name] = nv(n, k, rng)
        w["w_scale2_" + name] = torch.ones(1, dtype=torch.float32)
        w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
    return w


def moe_weights(rng: torch.Generator):
    w = {
        "input_norm_w": torch.ones(H, dtype=torch.float32),
        "add_residual": True,
        "shared_expert_gate": None,
        "w_shared_expert_mlp_gate": None,
        "w_scale_shared_expert_mlp_gate": None,
        "w_scale2_shared_expert_mlp_gate": None,
        "w_shared_expert_mlp_up": None,
        "w_scale_shared_expert_mlp_up": None,
        "w_scale2_shared_expert_mlp_up": None,
        "w_shared_expert_mlp_down": None,
        "w_scale_shared_expert_mlp_down": None,
        "w_scale2_shared_expert_mlp_down": None,
        "norm_eps": 1e-6,
        "top_k": TOPK_EXPERTS,
        "num_experts": E,
        "norm_topk_prob": True,
        "fused_gate_up": True,
        "w_route": torch.zeros((E, H), dtype=torch.bfloat16),
        "w_scale_route": torch.ones((E, 1), dtype=torch.float32),
        "w_scale2_route": torch.ones(1, dtype=torch.float32),
    }
    q, s = nv(E * 2 * MI, H, rng)
    q = q.reshape(E, 2 * MI, H // 2)
    s = s.reshape(E, 2 * MI, H // 16)
    s2 = torch.ones(E, 2, dtype=torch.float32)
    w["w_gate"], w["w_scale_gate"], w["w_scale2_gate"] = q, s, s2
    w["w_up"], w["w_scale_up"], w["w_scale2_up"] = q, s, s2
    q, s = nv(E * H, MI, rng)
    w["w_down"] = q.reshape(E, H, MI // 2)
    w["w_scale_down"] = s.reshape(E, H, MI // 16)
    w["w_scale2_down"] = torch.ones(E, dtype=torch.float32)
    return w


def head_weights(rng: torch.Generator):
    q, s = nv(VOCAB, H, rng)
    return {
        "head_norm": torch.ones(H, dtype=torch.float32),
        "head_w": q,
        "head_s": s,
        "head_s2": torch.ones(1, dtype=torch.float32),
    }


def make_layouts(group_count: int, pages: int, rng: torch.Generator):
    xs = []
    tensors = {}
    for gi in range(group_count):
        kv_dummy = torch.zeros((1, 1, HD), dtype=torch.bfloat16)
        layers = [(kv_dummy, attn_weights(rng), moe_weights(rng)) for _ in range(GROUP_LAYERS)]
        layout, weights = prefixed_group_arguments(layers, prefix=f"g{gi}_")
        for j in range(GROUP_LAYERS):
            weights[f"g{gi}_kv{j}"] = torch.empty((pages, 2, KVH, 256, HD), dtype=torch.bfloat16)
        xs.append(layout)
        tensors.update(weights)
        print(f"group {gi}: {GROUP_LAYERS} moe layers, {len(weights)} banks", flush=True)
    return tuple(xs), tensors


def compile_prefill(folder, rows, heads):
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    rng = torch.Generator().manual_seed(20261210)
    layouts, weights = make_layouts(1, PAGES, rng)
    weights.update(head_weights(rng))
    router = weights['g0_b0_moe_w_route']
    router.normal_(std=0.02, generator=rng)
    assert router.count_nonzero() > 0
    enable_nonzero_padding()
    cache = folder / 'cache'
    from omni_prefill import create_omni_kernel

    kernel = create_omni_kernel(sorted(weights), cache, 'omni_4k_prefill', cache_path=cache, dump_path=folder / 'graph')
    hidden = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    args = (
        hidden, torch.arange(rows, dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int32),
        torch.zeros(PAGES, dtype=torch.int32), torch.tensor([rows], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32), torch.empty_like(hidden),
        torch.empty((heads, H), dtype=torch.bfloat16), torch.arange(rows - heads, rows, dtype=torch.int32),
        torch.ones(1, dtype=torch.int32), torch.empty((heads, VOCAB)), torch.empty(heads, dtype=torch.int32),
        torch.empty((1, CHUNK_N * CHUNK_TOP)), torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32),
        torch.empty(1), torch.empty(1), *rope_tables(rows), layouts, torch.tensor([rows], dtype=torch.int32),
    )
    args += ((torch.randn(3, rows, H, generator=rng) * 0.03).bfloat16(),)
    binary = kernel[4, 4].compile(*args, **weights)
    return Path(binary)


def compile_decode(out):
    torch.set_num_threads(16)
    ax.init(chip_num=1)
    rows, pages, hr = 1, PAGES, HEAD_ROWS_DECODE
    rng = torch.Generator().manual_seed(20261210)
    lay, bank_weights = make_layouts(GROUPS, pages, rng)
    weights = dict(head_weights(rng))
    weights.update(bank_weights)
    cos, sin = rope_tables(rows)
    tag = "decode1"
    cache_dir = out / f"cache_{tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kernel = create_babelfish_kernel(
        sorted(weights.keys()),
        wrapper_dir=cache_dir,
        func_name=f"forward_babelfish_{tag}",
        run_mode=ax.RunMode.CRUN,
        enable_cache=True,
        cache_path=cache_dir,
        dump_path=out / f"artifacts_{tag}",
    )
    x = (torch.randn(rows, H, generator=rng) * 0.03).bfloat16()
    output = torch.empty_like(x)
    pos = torch.arange(rows, dtype=torch.int32)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.zeros(pages, dtype=torch.int32)
    last = torch.tensor([rows], dtype=torch.int32)
    loc = torch.tensor([0, 0], dtype=torch.int32)
    head_rows = torch.arange(hr, dtype=torch.int32)
    head_run = torch.ones((1,), dtype=torch.int32)
    head_x = torch.empty((hr, H), dtype=torch.bfloat16)
    head_logits = torch.empty((hr, VOCAB), dtype=torch.float32)
    head_ids = torch.empty((hr,), dtype=torch.int32)
    topk_v = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.float32)
    topk_i = torch.empty((1, CHUNK_N * CHUNK_TOP), dtype=torch.int32)
    vmax = torch.empty((1,), dtype=torch.float32)
    sumexp = torch.empty((1,), dtype=torch.float32)

    args = (
        x, pos, indptr, indices, last, loc, output,
        head_x, head_rows, head_run, head_logits, head_ids,
        topk_v, topk_i, vmax, sumexp, cos, sin, lay, None,
    )
    return Path(kernel[4, 4].compile(*args, **weights))
