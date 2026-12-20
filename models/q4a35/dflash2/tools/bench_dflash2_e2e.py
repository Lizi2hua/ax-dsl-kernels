#!/usr/bin/env python3
"""Comprehensive DFlash2 / MTP / Base benchmark + full-text gibberish stress gate on AX8860P."""
import argparse
import json
import time
import urllib.request
from pathlib import Path

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def make_long_doc(approx_tokens: int) -> str:
    # Deterministic technical specification document (~35 tokens per paragraph)
    paras = []
    topics = [
        "LPDDR5X 256-bit memory controller scheduling and burst alignment across 4 NPU cores",
        "Gated DeltaNet recurrent state rank-1 delta updates and exponential decay stability in FP32",
        "Quantized Sparse Attention top-512 block selection with 4-token pooled indexer keys",
        "Mixture-of-Experts 256-expert top-8 routing with NVFP4 group-16 microscaling",
        "Block-diffusion speculative drafting with 2048-token sliding window KV ring buffers",
        "Hyper-Connection 4-branch residual mixing with per-layer dilated convolution embeddings",
    ]
    n_paras = max(1, approx_tokens // 38)
    for i in range(n_paras):
        t = topics[i % len(topics)]
        paras.append(
            f"Section {i+1:03d}: In architecture revision R{(i%7)+1}, module M{i:03d} configures {t}. "
            f"The measured DDR bandwidth target is {180 + (i % 25)}.{(i * 7) % 10} GB/s with threshold code K{1000 + i * 3}."
        )
    return "\n".join(paras)


def build_suite():
    doc_2k = make_long_doc(2000)
    doc_4k = make_long_doc(4000)
    doc_8k = make_long_doc(8000)
    return [
        # Core workloads (greedy temp=0.0)
        ("Code-Python", "Write a clean Python implementation of Red-Black Tree with insert, search, and in-order traversal.", 0.0, 256),
        ("Code-CPP",    "Write a thread-safe C++17 LRU cache template class with get, put, and capacity eviction using std::list and std::unordered_map.", 0.0, 256),
        ("Code-SQL",    "Write PostgreSQL queries to create an e-commerce schema (users, orders, order_items, products) and compute monthly top-5 products by revenue with window functions.", 0.0, 256),
        ("Math-GSM8K",  "Solve step by step: A bakery makes 48 croissants in the morning. They sell 3/4 of them before noon. In the afternoon, they bake twice as many croissants as they had left, and then sell 18 more. How many croissants remain at the end of the day?", 0.0, 256),
        ("Math-Alg",    "Solve step by step and verify: Find all real solutions to x^3 - 6x^2 + 11x - 6 = 0, then compute the sum of squares and sum of cubes of the roots.", 0.0, 256),
        ("SVG-Icon",    "Output a clean standalone SVG (viewBox 0 0 200 200) illustrating a minimalist rocket launching from a circular blue planet with stars and flame gradient.", 0.0, 256),
        ("Chat-CN",     "请用中文简明介绍一下中国古代四大发明及其对世界历史的影响。", 0.0, 256),
        ("Chat-EN",     "Explain how speculative decoding accelerates LLM inference without changing the output distribution.", 0.0, 256),
        # Long-context flat-latency tests (2K / 4K / 8K!)
        ("LongCtx-2K",  doc_2k + "\n\nBased on the specification above, write a structured Python dictionary summarizing Sections 001, 025, and 050 with their revision, bandwidth target, and threshold code.", 0.0, 200),
        ("LongCtx-4K",  doc_4k + "\n\nBased on the specification above, write a structured Python dictionary summarizing Sections 001, 050, and 100 with their revision, bandwidth target, and threshold code.", 0.0, 200),
        ("LongCtx-8K",  doc_8k + "\n\nBased on the specification above, write a structured Python dictionary summarizing Sections 001, 100, and 200 with their revision, bandwidth target, and threshold code.", 0.0, 200),
        # Non-greedy sampling (exercises 1.45ms NVFP4 lm_head8!)
        ("Sample-T0.7", "写一首关于深圳夜景的七言绝句，并简单赏析。", 0.7, 180),
    ]


def check_gibberish(text: str):
    """Return (max_char_run, has_bang_loop, periodic_hit), ignoring decorative borders/spaces."""
    if not text:
        return 0, False, None
    DECOR = set(" \t\r\n-=_─═│┃━+*#~`")
    max_run = 0
    cur = 0
    prev = ""
    for ch in text:
        if ch in DECOR:
            cur = 0
            prev = ""
            continue
        if ch == prev:
            cur += 1
        else:
            cur = 1
            prev = ch
        if cur > max_run:
            max_run = cur
    bang_loop = "!!!!!!!!" in text
    # Periodic substring loop check (period 8..200, >= 4 repeats at tail)
    tail = text[-2000:]
    periodic = None
    for p in range(8, min(200, len(tail) // 4) + 1):
        seg = tail[-p:]
        if not any(c not in DECOR for c in seg):
            continue
        reps = 1
        while (reps + 1) * p <= len(tail) and tail[-p * (reps + 1):-p * reps] == seg:
            reps += 1
            if reps >= 4:
                periodic = (p, reps, seg[:60])
                break
        if periodic:
            break
    return max_run, bang_loop, periodic


def query(url: str, prompt: str, temp: float, max_tok: int):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": max_tok,
    }
    if temp > 0:
        payload["top_p"] = 0.9
        payload["top_k"] = 40
        payload["seed"] = 42
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with opener.open(req, timeout=240) as resp:
        res = json.loads(resp.read().decode())
    wall = time.time() - t0
    tim = res.get("timings", {})
    txt = res["choices"][0]["message"]["content"]
    return txt, tim, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://10.126.35.209:8099/v1/chat/completions")
    ap.add_argument("--label", default="dflash2")
    ap.add_argument("--out", default="")
    ap.add_argument("--stress-reps", type=int, default=0, help="Run N consecutive gibberish stress reps")
    args = ap.parse_args()

    results = {"label": args.label, "cases": [], "stress": []}
    suite = build_suite()
    print(f"=== Benchmark [{args.label}] against {args.url} ===", flush=True)
    print(f"{'Case':<13} {'Prompt':>6} {'Gen':>5} {'PP t/s':>8} {'TG t/s':>8} {'AL':>5} {'StepMs':>7} {'Gib':>5}", flush=True)
    for name, prompt, temp, max_tok in suite:
        txt, tim, wall = query(args.url, prompt, temp, max_tok)
        pn = tim.get("prompt_n", 0)
        gn = tim.get("predicted_n", 0)
        pps = tim.get("prompt_per_second", 0.0)
        tps = tim.get("predicted_per_second", 0.0)
        pms = tim.get("predicted_ms", 0.0)
        dn = tim.get("draft_n", 0)
        da = tim.get("draft_n_accepted", 0)
        rounds = max(1, gn - da - 1) if dn > 0 else max(1, gn - 1)
        al = (gn - 1) / rounds if dn > 0 else 1.0
        step_ms = pms / rounds if rounds > 0 else 0.0
        max_run, bang, per = check_gibberish(txt)
        bad = bang or (per is not None) or (max_run >= 12) or (len(txt.strip()) < 20)
        print(f"{name:<13} {pn:>6} {gn:>5} {pps:>8.1f} {tps:>8.1f} {al:>5.2f} {step_ms:>7.2f} {'FAIL' if bad else 'OK':>5}", flush=True)
        if bad:
            print(f"  !! GIBBERISH DETAILS: max_run={max_run} bang={bang} periodic={per} tail={txt[-160:]!r}", flush=True)
        results["cases"].append({
            "name": name, "temp": temp, "prompt_n": pn, "gen_n": gn,
            "prompt_ms": tim.get("prompt_ms", 0.0), "prompt_tps": pps,
            "pred_ms": pms, "gen_tps": tps, "draft_n": dn, "draft_acc": da,
            "al": al, "step_ms": step_ms, "max_run": max_run, "bang": bang,
            "periodic": per, "bad": bad, "text": txt,
        })

    if args.stress_reps > 0:
        stress_prompts = [
            "Write a Python function implementing Dijkstra's shortest path algorithm with heapq and explain its complexity.",
            "请用中文详细解释操作系统的虚拟内存、页表和多级缓存机制。",
            "Derive the quadratic formula step by step and solve 3x^2 - 14x + 8 = 0.",
            "Write a clean C++20 coroutine-free ring buffer with atomic head/tail indices.",
        ]
        print(f"\n=== Full-Text Gibberish Stress Gate ({args.stress_reps} consecutive reps) ===", flush=True)
        fails = 0
        for rep in range(args.stress_reps):
            p = stress_prompts[rep % len(stress_prompts)]
            txt, tim, _ = query(args.url, p, 0.0, 220)
            max_run, bang, per = check_gibberish(txt)
            bad = bang or (per is not None) or (max_run >= 12) or (len(txt.strip()) < 30)
            if bad:
                fails += 1
            tps = tim.get("predicted_per_second", 0.0)
            print(f"  rep {rep+1:02d}/{args.stress_reps}: len={len(txt):4d} tps={tps:6.1f} max_run={max_run:2d} bang={int(bang)} per={per is not None} -> {'FAIL' if bad else 'PASS'}", flush=True)
            results["stress"].append({"rep": rep + 1, "tps": tps, "max_run": max_run, "bang": bang, "periodic": per, "bad": bad})
        print(f"STRESS GATE RESULT: {args.stress_reps - fails}/{args.stress_reps} PASSED (fails={fails})", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"Saved results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
