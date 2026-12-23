"""Check four-core M17 kernels against independent dense PyTorch equations, using synthetic weights."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import axnn.dsl as ax
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile_one import arguments
from cp.predictor import cp_step
from m14.talker import decode, final_head
from verify import GRAPHS, HERE, checksums, contract, sha256


def norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


def dense(x, weight):
    # Recombine the two BF16 activation rows before a full-width FP32 projection.
    hi = x.bfloat16().float()
    return F.linear(hi + (x - hi).bfloat16().float(), weight.float())


def unstrip(matrix):
    return torch.cat(matrix.chunk(4, dim=0), dim=1)


def attention(x, qkv, scales, cs, past, pos):
    def rotate(y, scale):
        a, b = norm(y.reshape(-1, 128), scale).chunk(2, dim=-1)
        cos, sin = cs
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    q, k, v = (dense(x, weight) for weight in qkv)
    q, k = rotate(q, scales[0]), rotate(k, scales[1])
    v = v.reshape(-1, 128)
    # Slice out only valid history. This control never uses the DSL's padded mask.
    keys, values = (
        torch.cat((old.reshape(len(k), -1, 128)[:, :pos], new[:, None]), dim=1)
        for old, new in zip(past, (k, v), strict=True)
    )
    scores = q.reshape(len(k), -1, 128) @ keys.transpose(1, 2)
    output = (scores * (128**-0.5)).softmax(-1) @ values
    return output.reshape(1, 2048), k, v


def talker(t, pos):
    a, k, v = attention(norm(t.x, t.n1), (t.qw, t.kw, t.vw), (t.qn, t.kn), t.cs, (t.pk, t.pv), pos)
    x = t.x + dense(a, unstrip(t.ow))
    z = norm(x, t.n2)
    logits = dense(z, t.router)
    weights, indices = logits.softmax(-1).topk(6)
    weights /= weights.sum(-1, keepdim=True)
    coefficient = F.linear(z, t.shared_score).sigmoid()
    shared = F.silu(dense(z, t.sg)) * dense(z, t.su)
    mixed = coefficient * dense(shared, unstrip(t.sd))
    for idx, weight in zip(indices[0], weights[0], strict=True):
        gate, up = dense(z, t.gu[idx]).chunk(2, dim=-1)
        mixed += weight * dense(F.silu(gate) * up, unstrip(t.down[idx]))
    return x + mixed, k, v, indices.int(), weights, logits, coefficient


def semantic(t, pos):
    hidden = norm(t.x, t.norm)
    return hidden, dense(hidden, t.head)


def predictor(t, pos):
    x = t.x
    keys, values = [], []
    for i in range(5):
        qkv = [matrix.chunk(5)[i] for matrix in (t.wq, t.wk, t.wv)]
        past = (t.past_k.chunk(5)[i], t.past_v.chunk(5)[i])
        a, k, v = attention(norm(x, t.norm1[i]), qkv, (t.q_norm[i], t.k_norm[i]), t.cs, past, pos)
        keys.append(k)
        values.append(v)
        x = x + dense(a, unstrip(t.wo.chunk(5)[i]))
        z = norm(x, t.norm2[i])
        act = F.silu(dense(z, t.gate.chunk(5)[i])) * dense(z, t.up.chunk(5)[i])
        x = x + dense(act, unstrip(t.down.chunk(5)[i]))
    return torch.cat(keys), torch.cat(values), dense(norm(x, t.final_norm), t.head)


def compare(actual, expected):
    min_cos, max_rel = 1.0, 0.0
    for y, ref in zip(actual, expected, strict=True):
        if y.shape != ref.shape or y.dtype != ref.dtype:
            raise AssertionError(f"expected {ref.shape} {ref.dtype}, got {y.shape} {y.dtype}")
        if ref.dtype == torch.int32:
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
            continue
        cos = F.cosine_similarity(y, ref, dim=-1).min().item()
        rel = ((y - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)).max().item()
        if not (cos > 0.999 and rel < 0.05):
            raise AssertionError(f"shape {tuple(y.shape)}: cosine {cos}, relative L2 {rel}")
        min_cos, max_rel = min(min_cos, cos), max(max_rel, rel)
    return min_cos, max_rel


@torch.inference_mode()
def check(mode, role, kernel, reference, work):
    spec = contract()[role]
    args = arguments(kernel, spec)
    n = len(spec["inputs"])
    t = SimpleNamespace(**{rec["name"]: item for rec, item in zip(spec["inputs"], args[:n], strict=True)})
    rng = torch.Generator().manual_seed(1313)
    for name, item in vars(t).items():
        if item.dtype == torch.bfloat16 or name == "shared_score":
            item.uniform_(-0.04, 0.04, generator=rng)
        elif name in ("n1", "n2", "qn", "kn") or "norm" in name:
            item.uniform_(0.9, 1.1, generator=rng)
        else:
            item.normal_(generator=rng)
        if not torch.count_nonzero(item):
            raise AssertionError(f"zero fixture {name}")
    run = ax.builder(
        run_mode=mode,
        npu_mode="NPU4",
        enable_cache=mode == ax.RunMode.CRUN,
        cache_path=work / "cache",
        dump_path=work / "dump",
    )(kernel)
    slots = {"2048": 2047, "step": 15, "head": 0}[role]
    positions = [0, 1, 2, slots] if slots else [0]
    for pos in positions:
        if pos:
            t.x.normal_(generator=rng)
        if slots:
            angle = pos * 1_000_000.0 ** (-torch.arange(64) / 64)
            t.cs.copy_(torch.stack((angle.cos(), angle.sin())))
            mask = t.mask if role == "2048" else t.attention
            mask.zero_()[:, pos:-1] = -1e9
        for output in args[n:]:
            output.fill_(-1 if output.dtype == torch.int32 else float("nan"))
        expected = reference(t, pos)
        run[4, 4](*args)
        if mode == ax.RunMode.CRUN and pos == 0:
            # The first launch writes one fresh AXModel. Subsequent positions reuse it.
            (binary,) = (work / "cache").glob("*.compiled.axmodel")
            if sha256(binary) != checksums(HERE / "graph.sha256")[GRAPHS[role]]:
                raise AssertionError(f"{role}: CRUN compiled different M17 bytes")
        cos, rel = compare(args[n:], expected)
        print(f"PASS {mode.value} {role} pos={pos} min_cos={cos:.8f} max_rel={rel:.8g}", flush=True)
        if slots and pos < slots:
            # Feed back K/V for the next call. The boundary case keeps random rows in the intervening gap.
            offset = 1 if role == "2048" else 0
            for cache, update in zip(args[1:3], args[n + offset : n + offset + 2], strict=True):
                cache.view(-1, slots, 128)[:, pos].copy_(update)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PYRUN", "CRUN"))
    mode = ax.RunMode(parser.parse_args().mode)
    ax.init(chip_num=1)
    for role, kernel, reference in (
        ("head", final_head, semantic),
        ("2048", decode, talker),
        ("step", cp_step, predictor),
    ):
        with TemporaryDirectory(prefix="m17-") as folder:
            check(mode, role, kernel, reference, Path(folder))
