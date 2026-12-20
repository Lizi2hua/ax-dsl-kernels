#!/usr/bin/env python3
"""Comprehensive multi-user correctness & isolation verifier for Qwen3.8-Flash-Next on AX8860P."""
import argparse
import base64
import concurrent.futures
import json
import os
import sys
import time
import urllib.request

DISTINCT_PROMPTS = [
    (
        "math_27x43",
        "Compute 27 * 43 + 19 concisely in 2 lines and end with the exact final integer.",
        ["1180"],
    ),
    (
        "capital_jp",
        "What is the capital city of Japan and what is the capital city of France? Answer concisely.",
        ["Tokyo", "Paris"],
    ),
    (
        "py_fib",
        "Write a short Python function `fib(n)` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1) using iteration.",
        ["def fib", "return"],
    ),
    (
        "cn_poem",
        "请默写李白的《静夜思》全文四句，不要写多余内容。",
        ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"],
    ),
    (
        "chem_water",
        "What is the chemical formula of water and what is the chemical symbol for gold? Answer concisely.",
        ["H2O", "Au"],
    ),
    (
        "prime_list",
        "List the first 8 prime numbers separated by commas, nothing else.",
        ["2", "3", "5", "7", "11", "13", "17", "19"],
    ),
    (
        "cn_planets",
        "按距离太阳从近到远的顺序，写出太阳系八大行星的中文名称。",
        ["水星", "金星", "地球", "火星", "木星", "土星"],
    ),
    (
        "c_swap",
        "Write a 5-line C function `void swap_int(int *a, int *b)` that swaps two integers.",
        ["void swap_int", "*a", "*b"],
    ),
]


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_chat(base_url, messages, max_tokens=128, temperature=0.0, top_p=1.0, timeout=300):
    payload = {
        "model": "qwen3.8-flash-next",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    dt = time.perf_counter() - t0
    data = json.loads(raw)
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    return {
        "content": content,
        "wall_s": dt,
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "tg_tps": timings.get("predicted_per_second", 0.0),
        "pp_tps": timings.get("prompt_per_second", 0.0),
        "finish_reason": data["choices"][0].get("finish_reason", ""),
    }


def check_keywords(text, keywords):
    norm = (
        text.lower()
        .replace("₂", "2")
        .replace("\\text{", "")
        .replace("\\mathrm{", "")
        .replace("_{2}", "2")
        .replace("_2", "2")
        .replace("}", "")
        .replace("{", "")
    )
    missing = [k for k in keywords if k.lower() not in norm]
    return missing


def run_batch_distinct(base_url, n_users, max_tokens=128, temperature=0.0, top_p=1.0):
    cases = DISTINCT_PROMPTS[:n_users]
    t0 = time.perf_counter()
    results = [None] * n_users
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = {
            ex.submit(
                post_chat,
                base_url,
                [{"role": "user", "content": prompt}],
                max_tokens,
                temperature,
                top_p,
            ): (i, name, kws)
            for i, (name, prompt, kws) in enumerate(cases)
        }
        for fut in concurrent.futures.as_completed(futs):
            i, name, kws = futs[fut]
            res = fut.result()
            missing = check_keywords(res["content"], kws)
            results[i] = (name, res, missing)
    wall = time.perf_counter() - t0
    tot_tok = sum(r[1]["completion_tokens"] for r in results)
    ok = True
    print(f"\n=== batch_distinct (N={n_users}, temp={temperature}) wall={wall:.2f}s agg={tot_tok/wall:.2f} t/s ===")
    for i, (name, res, missing) in enumerate(results):
        status = "PASS" if (not missing and res["completion_tokens"] > 0) else f"FAIL(missing={missing})"
        if status != "PASS":
            ok = False
        snippet = res["content"].replace("\n", " ")[:90]
        print(f"  [{i}] {name:12s} {status:20s} n={res['completion_tokens']:3d} tg={res['tg_tps']:6.2f} t/s | {snippet}")
    return ok


def run_dynamic_1_4_1(base_url):
    print("\n=== dynamic_1_4_1 (1 -> 4 -> 1 transition) ===")
    r1 = post_chat(base_url, [{"role": "user", "content": DISTINCT_PROMPTS[0][1]}], max_tokens=96)
    ok1 = not check_keywords(r1["content"], DISTINCT_PROMPTS[0][2])
    print(f"  Phase 1 (1u): {'PASS' if ok1 else 'FAIL'} n={r1['completion_tokens']} tg={r1['tg_tps']:.2f} t/s")

    ok4 = run_batch_distinct(base_url, 4, max_tokens=96, temperature=0.0)

    r3 = post_chat(base_url, [{"role": "user", "content": DISTINCT_PROMPTS[2][1]}], max_tokens=96)
    ok3 = not check_keywords(r3["content"], DISTINCT_PROMPTS[2][2])
    print(f"  Phase 3 (1u): {'PASS' if ok3 else 'FAIL'} n={r3['completion_tokens']} tg={r3['tg_tps']:.2f} t/s")
    return ok1 and ok4 and ok3


def run_lcp_multiturn(base_url, n_users=4):
    print(f"\n=== lcp_multiturn (N={n_users}, 2-turn LCP + cache-ram eviction/restore) ===")
    secrets = [
        ("BLUE-TIGER-419", "Remember the secret code BLUE-TIGER-419. Reply with ONLY 'OK'."),
        ("RED-FALCON-827", "Remember the secret code RED-FALCON-827. Reply with ONLY 'OK'."),
        ("GREEN-OTTER-563", "Remember the secret code GREEN-OTTER-563. Reply with ONLY 'OK'."),
        ("GOLD-WHALE-904", "Remember the secret code GOLD-WHALE-904. Reply with ONLY 'OK'."),
    ][:n_users]

    # Turn 1: seed distinct secrets in 4 concurrent slots
    histories = [[{"role": "user", "content": p}] for _, p in secrets]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = [ex.submit(post_chat, base_url, h, 32, 0.0) for h in histories]
        for i, fut in enumerate(futs):
            r = fut.result()
            histories[i].append({"role": "assistant", "content": r["content"]})

    # Turn 2: ask each conversation to recall its secret (LCP hit!)
    for i in range(n_users):
        histories[i].append({"role": "user", "content": "What was the exact secret code I asked you to remember? Output ONLY the code."})
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = [ex.submit(post_chat, base_url, h, 32, 0.0) for h in histories]
        for i, fut in enumerate(futs):
            r = fut.result()
            want = secrets[i][0]
            hit = want in r["content"]
            if not hit:
                ok = False
            print(f"  Turn2 [{i}] want={want:16s} got={r['content'][:40]!r} {'PASS' if hit else 'FAIL'}")
            histories[i].append({"role": "assistant", "content": r["content"]})

    # Turn 3: overwrite all 4 slots with unrelated prompts to force --cache-ram save
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = [
            ex.submit(post_chat, base_url, [{"role": "user", "content": DISTINCT_PROMPTS[i][1]}], 48, 0.0)
            for i in range(n_users)
        ]
        for fut in futs:
            fut.result()

    # Turn 4: resume original 4 conversations (triggers --cache-ram restore!)
    for i in range(n_users):
        histories[i].append({"role": "user", "content": "Repeat that secret code one more time."})
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as ex:
        futs = [ex.submit(post_chat, base_url, h, 32, 0.0) for h in histories]
        for i, fut in enumerate(futs):
            r = fut.result()
            want = secrets[i][0]
            hit = want in r["content"]
            if not hit:
                ok = False
            print(f"  Turn4 [{i}] (post-restore) want={want:16s} got={r['content'][:40]!r} {'PASS' if hit else 'FAIL'}")
    return ok


def run_vision_plus_text(base_url, image_path):
    print(f"\n=== vision_plus_text (1 vision + 3 concurrent text, image={image_path}) ===")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    vision_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": "Describe the main vehicle and people visible in this photo in 2 sentences."},
            ],
        }
    ]
    tasks = [
        ("vision_bus", vision_msgs, ["bus"], 96),
        ("text_0", [{"role": "user", "content": DISTINCT_PROMPTS[0][1]}], DISTINCT_PROMPTS[0][2], 96),
        ("text_1", [{"role": "user", "content": DISTINCT_PROMPTS[1][1]}], DISTINCT_PROMPTS[1][2], 96),
        ("text_3", [{"role": "user", "content": DISTINCT_PROMPTS[3][1]}], DISTINCT_PROMPTS[3][2], 96),
    ]
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(post_chat, base_url, msgs, mt, 0.0): (name, kws) for name, msgs, kws, mt in tasks}
        for fut in concurrent.futures.as_completed(futs):
            name, kws = futs[fut]
            res = fut.result()
            missing = check_keywords(res["content"], kws)
            status = "PASS" if not missing else f"FAIL(missing={missing})"
            if status != "PASS":
                ok = False
            snippet = res["content"].replace("\n", " ")[:100]
            print(f"  {name:12s} {status:16s} pt={res['prompt_tokens']:4d} n={res['completion_tokens']:3d} tg={res['tg_tps']:6.2f} t/s | {snippet}")
    return ok


def run_needle_plus_text(base_url, target_tokens=60000):
    print(f"\n=== needle_{target_tokens//1000}k_plus_text (1 long needle + 2 concurrent text) ===")
    filler = (
        "In the quiet coastal town of Marisport, engineers maintained tide gauges, lighthouse lenses, "
        "and archival weather logs across decades of seasonal storms and calm autumn mornings. "
    )
    # ~30 tokens per filler sentence
    n_rep = max(100, target_tokens // 30)
    half = n_rep // 2
    passkey = "749281"
    needle = f" IMPORTANT ARCHIVE RECORD: The secret vault passkey for Project Hyperion is {passkey}. "
    long_prompt = (
        "Read the following long archive carefully.\n"
        + (filler * half)
        + needle
        + (filler * (n_rep - half))
        + "\nQuestion: What is the exact 6-digit secret vault passkey for Project Hyperion? Output ONLY the 6 digits."
    )
    tasks = [
        ("needle_60k", [{"role": "user", "content": long_prompt}], [passkey], 32),
        ("text_0", [{"role": "user", "content": DISTINCT_PROMPTS[0][1]}], DISTINCT_PROMPTS[0][2], 96),
        ("text_3", [{"role": "user", "content": DISTINCT_PROMPTS[3][1]}], DISTINCT_PROMPTS[3][2], 96),
    ]
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(post_chat, base_url, msgs, mt, 0.0, 1.0, 600): (name, kws) for name, msgs, kws, mt in tasks}
        for fut in concurrent.futures.as_completed(futs):
            name, kws = futs[fut]
            res = fut.result()
            missing = check_keywords(res["content"], kws)
            status = "PASS" if not missing else f"FAIL(missing={missing})"
            if status != "PASS":
                ok = False
            snippet = res["content"].replace("\n", " ")[:90]
            print(f"  {name:12s} {status:16s} pt={res['prompt_tokens']:6d} pp={res['pp_tps']:7.1f} n={res['completion_tokens']:3d} tg={res['tg_tps']:6.2f} | {snippet}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--suite", required=True, choices=["batch4", "batch8", "temp06_4", "temp06_8", "dyn141", "lcp4", "vision4", "needle60k"])
    ap.add_argument("--image", default="")
    args = ap.parse_args()

    if args.suite == "batch4":
        ok = run_batch_distinct(args.url, 4, max_tokens=128, temperature=0.0)
    elif args.suite == "batch8":
        ok = run_batch_distinct(args.url, 8, max_tokens=128, temperature=0.0)
    elif args.suite == "temp06_4":
        ok = run_batch_distinct(args.url, 4, max_tokens=128, temperature=0.6, top_p=0.95)
    elif args.suite == "temp06_8":
        ok = run_batch_distinct(args.url, 8, max_tokens=128, temperature=0.6, top_p=0.95)
    elif args.suite == "dyn141":
        ok = run_dynamic_1_4_1(args.url)
    elif args.suite == "lcp4":
        ok = run_lcp_multiturn(args.url, 4)
    elif args.suite == "vision4":
        ok = run_vision_plus_text(args.url, args.image)
    elif args.suite == "needle60k":
        ok = run_needle_plus_text(args.url, 60000)
    else:
        ok = False

    print(f"\nSUITE {args.suite}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
