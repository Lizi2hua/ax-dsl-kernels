"""Check the four-core graph entry points against independent, seeded Torch references."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
B, CAP, G, MAX_SLOTS = 64, 2048, 32, 512
TAIL = 54


def gate(got, ref, *, wave=False):
    assert got.shape == ref.shape and torch.isfinite(got).all() and torch.isfinite(ref).all()
    a, b = (v.reshape(-1, v.shape[-1]) for v in (got, ref))
    if wave:
        a, b = a.double(), b.double()
        live = b.norm(dim=1) > 0
        torch.testing.assert_close(a[~live], b[~live], rtol=0, atol=0)
        a, b = a[live], b[live]
    relative = ((a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-12)).max().item()
    cosine = F.cosine_similarity(a, b, dim=1).min().item()
    assert relative < (1e-3 if wave else 0.05) and cosine > (0.99999 if wave else 0.999), (relative, cosine)
    return dict(max_relative=relative, min_cosine=cosine)


def rms(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


def rand(*shape, bf=False):
    x = torch.randn(shape) * (0.03 if bf else 0.3)
    if bf:
        x = x.bfloat16()
    assert torch.count_nonzero(x)
    return x


def output(*shape, ids=False):
    return torch.full(shape, -1, dtype=torch.int32) if ids else torch.full(shape, float("nan"))


def rotated(x, cs):
    c, s = cs[:, 0, None], cs[:, 1, None]
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def qkv(kernel):
    x = rand(B, 1024)
    phase = rand(B, 64)
    cs = torch.stack([phase.cos(), phase.sin()], dim=1)
    n1, qn, kn = [1 + rand(1, n) for n in (1024, 128, 128)]
    qw, kw, vw = [rand(n, 1024, bf=True) for n in (2048, 256, 256)]
    q = output(B, 2048)
    k0, k1, v0, v1 = [output(B, 128) for _ in range(4)]
    kernel(x, cs, n1, qn, kn, qw, kw, vw, q, k0, k1, v0, v1)
    z = rms(x, n1)
    refq = rotated(rms(F.linear(z, qw.float()).view(B, 16, 128), qn), cs)
    refk = rotated(rms(F.linear(z, kw.float()).view(B, 2, 128), kn), cs)
    refv = F.linear(z, vw.float()).view(B, 2, 128)
    return dict(
        q=gate(q.view(B, 16, 128), refq),
        k=gate(torch.stack([k0, k1], 1), refk),
        v=gate(torch.stack([v0, v1], 1), refv),
    )


def attention(kernel, w, mode):
    q = rand(B, 2048) * 3
    k0, k1, v0, v1 = [rand(w, 128) for _ in range(4)]
    start = w - B
    n = w - 7
    positions = torch.arange(start, w).clamp_max(n - 1)
    mask = torch.zeros(B, w).masked_fill_(torch.arange(w)[None, :] > positions[:, None], -1e9)
    assert mask.shape == (B, w)
    result = output(B, 2048)
    kernel(q, k0, k1, v0, v1, mask, result)
    ref = []
    for head in range(16):
        k, v = (k0, v0) if head < 8 else (k1, v1)
        weights = (q[:, head * 128 : (head + 1) * 128] @ k.T * 128**-0.5 + mask).softmax(-1)
        ref.append(weights @ v)
    report = gate(result.view(B, 16, 128), torch.stack(ref, dim=1))
    if mode == "PYRUN":
        # Neither masked future positions nor padded rows may influence earlier queries.
        old = result.clone()
        for v in (k0, k1, v0, v1):
            v[start + 17 :] = rand(w - start - 17, 128) * 3
        result.fill_(float("nan"))
        kernel(q, k0, k1, v0, v1, mask, result)
        torch.testing.assert_close(old[:17], result[:17], atol=0, rtol=0)
        assert not torch.equal(result[17 : n - start], old[17 : n - start])
    return report


def post(kernel):
    x, context = rand(B, 1024), rand(B, 2048)
    w = rand(1024, 2048, bf=True)
    n = 1 + rand(1, 1024)
    router = rand(128, 1024, bf=True)
    scalar = rand(1, 1024) * 0.1
    sg, su = [rand(768, 1024, bf=True) for _ in range(2)]
    sd = rand(1024, 768, bf=True)

    def strips(t):
        return t.reshape(1024, 4, -1).transpose(0, 1).contiguous().reshape(4096, -1)

    z, base = output(B, 1024), output(B, 1024)
    ids, prob, logits = output(B, 6, ids=True), output(B, 6), output(B, 128)
    kernel(x, context, n, strips(w), router, scalar, sg, su, strips(sd), z, base, ids, prob, logits)
    r = x + F.linear(context, w.float())
    refz = rms(r, n)
    scores = F.linear(refz, router.float())
    coeff = F.linear(refz, scalar).sigmoid()
    shared = F.linear(F.silu(F.linear(refz, sg.float())) * F.linear(refz, su.float()), sd.float())
    refprob, refids = scores.softmax(-1).topk(6, dim=-1)
    refprob = refprob / refprob.sum(dim=-1, keepdim=True)
    assert torch.equal(ids.sort(-1).values, refids.sort(-1).values)
    assert float((prob.sum(-1) - 1).abs().max()) < 1e-4
    return dict(
        z=gate(z, refz),
        base=gate(base, r + shared * coeff),
        logits=gate(logits, scores),
        prob=gate(prob.gather(1, ids.argsort()), refprob.gather(1, refids.argsort())),
    )


def expert(kernel):
    z = rand(CAP, 1024)
    tok = torch.randint(0, CAP, (4, G), dtype=torch.int32)
    tok[0, 0] = 0
    tok[3, -1] = CAP - 1
    gu = [rand(768, 1024, bf=True) for _ in range(4)]
    down = [rand(1024, 384, bf=True) for _ in range(4)]
    packed = [w.view(1024, 4, 96).transpose(0, 1).contiguous().reshape(4096, 96) for w in down]
    out = output(4 * G, 1024)
    kernel(z, tok, *gu, *packed, out)
    ref = []
    for i in range(4):
        g, u = F.linear(z[tok[i].long()], gu[i].float()).chunk(2, -1)
        ref.append(F.linear(F.silu(g) * u, down[i].float()))
    return gate(out, torch.cat(ref))


def combine(kernel):
    base = rand(B, 1024)
    pool = rand(MAX_SLOTS * G, 1024)
    loc = torch.randperm(len(pool))[: 6 * B].int().view(6, B).contiguous()
    loc[0, 0] = 0
    loc[5, -1] = len(pool) - 1
    scale = rand(B, 6).softmax(-1)
    out = output(B, 1024)
    kernel(base, loc, scale, pool, out)
    ref = base + torch.einsum("rth,tr->th", pool[loc.long()], scale)
    return gate(out, ref)


def target(x, d, p):
    a, b, w, u, c, e, v, r = p
    # Conv1d uses [out,in,tap]. The archive is oldest tap first, then channel.
    y = x + torch.sin(a * x).square() * b
    k = x.shape[1]
    y = F.conv1d(y[TAIL - 6 * d :].T[None], w.float().view(k, 7, k).transpose(1, 2), u, dilation=d)[0].T
    y = y + torch.sin(c * y).square() * e
    return x[TAIL:] + F.linear(y, v.float(), r)


def random_params(k):
    params = []
    for width in (k * 7, k):
        params.extend(
            [
                torch.rand(k) + 0.5,
                torch.rand(k) + 0.5,
                (torch.randn(k, width) * (0.25 / width**0.5)).bfloat16(),
                torch.randn(k) * 0.01,
            ]
        )
    return params


def waveform(kernel, key, spec):
    m, n = spec["outputs"][0]["shape"]
    if not key.startswith("res"):
        k = spec["inputs"][0]["shape"][1]
        w = (torch.randn(n, k) / k**0.5).bfloat16()
        assert torch.count_nonzero(w)
        x = torch.randn(m, k) * 0.24
        x[-1].zero_()
        ref = F.linear(x, w.float())
        out = output(m, n)
        kernel(x, w, out)
        return gate(out, ref, wave=True)

    results = {}
    for d in (1, 3, 9):
        params = random_params(n)
        assert all(torch.count_nonzero(v) for v in params)
        x = torch.randn(m + TAIL, n) * 0.16
        if d == 1:
            x[:TAIL].zero_()
        # Each core reads its own 54-row halo. Index all seven taps from oldest to newest.
        rows = torch.arange(m // 4, dtype=torch.int32)[:, None]
        idx = rows + TAIL - torch.arange(6, -1, -1, dtype=torch.int32) * d
        ref = target(x, d, params)
        out = output(m, n)
        kernel(x, idx.flatten(), *params, out)
        results[f"dilation{d}"] = gate(out, ref, wave=True)
    return results


@torch.inference_mode()
def main():
    layouts = {g: json.loads((HERE / g / "layout.json").read_bytes())["graphs"] for g in ("batch", "wave")}
    roles = [f"{g}/{key}" for g, specs in layouts.items() for key in specs]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PYRUN", "CRUN"))
    parser.add_argument("out", type=Path, help="new scratch and results directory")
    parser.add_argument("--role", choices=roles, help="single graph to exercise")
    args = parser.parse_args()
    if not __debug__ or sys.flags.hash_randomization or os.getenv("PYTHONHASHSEED") != "0":
        parser.error("enable assertions and set PYTHONHASHSEED=0 before starting Python")
    os.environ.update(RUN_MODE=args.mode, DISABLE_BF16_NMC="1", ENABLE_CROSS_BLOCK_IDMA_PREFETCH="1")
    import axnn.dsl as ax
    from compile_one import function

    args.out.mkdir(parents=True)
    ax.init(chip_num=1)
    for role in [args.role] if args.role else roles:
        group, key = role.split("/")
        folder = (args.out / role).resolve()
        folder.mkdir(parents=True)
        seed = (18000 if group == "batch" else 19000) + list(layouts[group]).index(key)
        torch.manual_seed(seed)
        print("BEGIN", args.mode, role, seed, flush=True)
        # Retain the simulated AXModel for offline byte comparisons. Every run starts empty.
        builder = ax.builder(
            run_mode=ax.RunMode(args.mode),
            enable_cache=args.mode == "CRUN",
            cache_path=folder / "cache",
            dump_path=folder / "dump",
        )
        kernel = builder(function(group, key))[4, 4]
        if group == "wave":
            scores = waveform(kernel, key, layouts[group][key])
        elif key.startswith("attention"):
            scores = attention(kernel, int(key.removeprefix("attention")), args.mode)
        else:
            scores = {"qkv": qkv, "post": post, "expert": expert, "combine": combine}[key](kernel)
        result = dict(role=role, mode=args.mode, seed=seed, scores=scores)
        (folder / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("PASS", args.mode, role, scores, flush=True)


if __name__ == "__main__":
    main()
