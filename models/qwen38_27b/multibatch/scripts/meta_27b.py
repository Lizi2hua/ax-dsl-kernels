"""Metadata (the weight banks as the board binds them) of the Qwen3.8-27B multi-batch kernels.

``build_27b_256k_multislot_metadata`` builds random-shaped stand-ins for every bank of the shipped prefill kernel
and lets ``block_arguments`` (the same call the prefill uses) produce the layout, so the banks are byte-identical
with the shipped package's: the host binds the decode.batch / mixed.step kernels' weight inputs to the prefill
kernel's CMM views of the GGUF.

The GDN state pools are slot-major ``[MAX_SLOTS × 48 layers, 1, 48, 128, 128]``: request *r* of a batch uses slot
``mamba_slots[r]``, and a layer body addresses layer ``block × 3 + phase`` inside that slot's 48 layers.
``MAX_SLOTS = 8``: one IO of the runtime may be at most 2 GiB, and the state pool is 8 × 48 × 48 × 128 × 128 × 4 B
= 1.2 GiB (16 slots would not fit).
"""
from __future__ import annotations

import numpy as np
import torch

from ax_kernels.models.weights import block_arguments

H, I = 5120, 17408
KH, VH, KD, VD = 16, 48, 128, 128
QH, KVH, HD = 24, 4, 256
PAGE = 256


def _rng(seed):
    return np.random.default_rng(seed)


def meta_mxfp4(shape, rng, scale_lo=118, scale_hi=124):
    """E2M1 pairs + E8M0 group-32 scales of one ``[rows, k]`` MXFP4 bank (as the board loads them).

    The per-tensor ``scale2`` is one scalar shared by every block (``block_arguments`` then pads it to the
    32-byte-aligned ``[nb, 8]`` f32 bank the board manifest shows: ``[16, 8]``).
    """
    k = shape[-1]
    codes = rng.integers(0, 256, size=(*shape[:-1], k // 2), dtype=np.uint8)
    scale = rng.integers(scale_lo, scale_hi, size=(*shape[:-1], k // 32), dtype=np.uint8)
    return (torch.from_numpy(codes).view(torch.float4_e2m1fn_x2),
            torch.from_numpy(scale).contiguous().view(torch.float8_e8m0fnu),
            torch.ones(1, dtype=torch.float32))


def build_27b_256k_multislot_metadata(nb=16, max_slots=8, pages=1024, seed=1, scale=(118, 124)):
    """``(layout, bank_tensors)`` for the 27B multi-batch kernels: ``nb`` blocks of 3 GDN + 1 GQA layers."""
    rng = _rng(seed)
    gdn_layers = nb * 3  # 48
    ctx_len = pages * PAGE

    # slot-major pools: slot s owns rows [s * 48, (s + 1) * 48)
    state_pool = torch.zeros((max_slots * gdn_layers, 1, VH, KD, VD), dtype=torch.float32)
    q_conv_pool = torch.zeros((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    k_conv_pool = torch.zeros((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    v_conv_pool = torch.zeros((max_slots * gdn_layers, 1, 3, VH * VD), dtype=torch.bfloat16)

    def make_gdn():
        w = {}
        for name, (n, k) in (("w_q", (KH * KD, H)), ("w_k", (KH * KD, H)), ("w_v", (VH * VD, H)),
                             ("w_z", (VH * VD, H)), ("w_a", (VH, H)), ("w_b", (VH, H)), ("w_o", (H, VH * VD))):
            w[name], w[name + "_scale"], w[name + "_scale2"] = meta_mxfp4((nb, n, k), rng, *scale)
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q_conv=torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_k_conv=torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_v_conv=torch.zeros((nb, VH * VD, 1, 4), dtype=torch.bfloat16),
            a_log=torch.zeros((nb, VH), dtype=torch.float32),
            dt_bias=torch.zeros((nb, VH), dtype=torch.bfloat16),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            **w,
        )

    rot = int(HD * 0.25)
    ang = torch.arange(ctx_len, dtype=torch.float32)[:, None] / (
        1e7 ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))[None, :]

    def make_gqa():
        w = {}
        for name, (n, k) in (("q", (QH * HD * 2, H)), ("k", (KVH * HD, H)), ("v", (KVH * HD, H)), ("o", (H, QH * HD))):
            w["w_" + name], w["w_scale_" + name], w["w_scale2_" + name] = meta_mxfp4((nb, n, k), rng, *scale)
            w["w_zeropoint_" + name] = torch.zeros(1, dtype=torch.bfloat16)
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_norm_q=torch.ones((nb, HD), dtype=torch.float32) / HD ** 0.5,
            w_norm_k=torch.ones((nb, HD), dtype=torch.bfloat16),
            cos=ang.cos().contiguous(),
            sin=ang.sin().contiguous(),
            **w,
        )

    def make_mlp():
        r = {"w_norm": torch.ones((nb, H), dtype=torch.bfloat16),
             "input_permutation": torch.zeros(1, dtype=torch.int32)}
        for i, (n, k) in enumerate(((I, H), (I, H), (H, I)), 1):
            p, s, s2 = meta_mxfp4((nb, n, k), rng, *scale)
            r.update({f"w{i}": p, f"w_scale{i}": s, f"w_scale2_{i}": s2,
                      f"w_zp_scale{i}": torch.zeros(1, dtype=torch.bfloat16)})
        return r

    gdn_banks = [make_gdn() for _ in range(3)]
    gqa_bank = make_gqa()
    mlp_banks = [make_mlp() for _ in range(4)]

    layers = []
    for bi in range(nb):
        for phase in range(4):
            # the per-tensor scalars (scale2 / zp / permutation) are one [1] tensor every block shares; the rest
            # are per-block rows of their [nb, ...] bank
            mlp_i = {k: (v if v.ndim == 1 or k == "input_permutation" else v[bi]) for k, v in mlp_banks[phase].items()}
            if phase < 3:
                ord_gdn = bi * 3 + phase  # the GDN layer's row inside the pool
                attn_i = {k: (v if v.ndim == 1 else v[bi]) for k, v in gdn_banks[phase].items()}
                # views into the pools: block_arguments sees one storage and infers the per-layer stride 3
                attn_i["state_in"] = state_pool[ord_gdn]
                attn_i["q_conv_state_in"] = q_conv_pool[ord_gdn]
                attn_i["k_conv_state_in"] = k_conv_pool[ord_gdn]
                attn_i["v_conv_state_in"] = v_conv_pool[ord_gdn]
                layers.append((None, attn_i, mlp_i))
            else:
                attn_i = {k: (v if k in ("cos", "sin") or v.ndim == 1 else v[bi]) for k, v in gqa_bank.items()}
                layers.append((None, attn_i, mlp_i))

    layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=4)
    bank_tensors["b0_attn_state_in"] = state_pool  # the pools are passed whole
    bank_tensors["b0_attn_q_conv_state_in"] = q_conv_pool
    bank_tensors["b0_attn_k_conv_state_in"] = k_conv_pool
    bank_tensors["b0_attn_v_conv_state_in"] = v_conv_pool
    for name, pool in out_pools.items():
        bank_tensors[f"b0_attn_{name}"] = pool  # passed whole, like the live pools
    for j in range(nb):  # one FP8 pool per attention layer
        bank_tensors[f"b3_kv{j}"] = torch.zeros((pages, 2, PAGE, KVH, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return layout, bank_tensors


if __name__ == "__main__":
    # a quick dump of the layout the way the host reads it
    import pickle
    import sys
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    layout, banks = build_27b_256k_multislot_metadata(nb=nb, max_slots=8, pages=64)
    for phase, (kv, attn, mlp) in enumerate(pickle.loads(layout)):
        print(f"phase {phase}: kv={kv if not isinstance(kv, tuple) else (kv[0], kv[1], kv[2])}")
        for name in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in"):
            if name in attn:
                print(f"   {name}: {attn[name]}")
        print(f"   w_q: {attn['w_q']}  w_q_scale: {attn.get('w_q_scale') or attn.get('w_scale_q')}")
        print(f"   mlp w1: {mlp['w1']}")
    print(f"{len(banks)} bank tensors; state pool {tuple(banks['b0_attn_state_in'].shape)}")
    # the bank names must be the shipped prefill kernel's (the host binds them to its CMM views of the GGUF)
    skip = ("b3_kv",)
    names = sorted(n for n in banks if not n.startswith(skip))
    print(" ".join(names))
