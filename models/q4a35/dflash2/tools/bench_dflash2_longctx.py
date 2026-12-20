#!/usr/bin/env python3
"""Measure DFlash2 8K / 16K / 32K / 64K / 128K prefill + 1K output TPS on AX8860P."""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_gibberish(text: str):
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
    bang = "!!!!!!!!" in text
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
    return max_run, bang, periodic


def post_json(url: str, payload: dict, timeout: int = 600):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def count_tokens(base_url: str, text: str) -> int:
    res = post_json(f"{base_url}/tokenize", {"content": text, "add_special": False}, timeout=120)
    return len(res["tokens"])


def build_exact_prompt(base_url: str, corpus_body: str, target_tokens: int, tag: str, needle_code: str, mode: str = "code1k") -> str:
    header = (
        f"[BENCH-{tag}] Read the long technical manual below carefully.\n"
        f"IMPORTANT FACT: The observatory access code is {needle_code}. The summit name is Mount Solace.\n\n"
    )
    if mode == "code1k":
        footer = (
            "\n\n=== TASK ===\n"
            "Based on the governance, triage, and review manual above, write a single complete, self-contained "
            "Python 3.12 module `repo_gate.py` (at least 260 lines of code, no placeholders or ellipsis) that includes:\n"
            "1. Module docstring explicitly recording the observatory access code and summit name from the top of the archive.\n"
            "2. Dataclasses for Contributor, PullRequest, ReviewDecision, ReleaseChecklist, and AuditEvent.\n"
            "3. Full rule-engine methods checking triage labels, CODEOWNERS approvals, AI-disclosure policy, duplicate detection, and release readiness.\n"
            "4. A CLI entry point using `argparse` supporting `check-pr`, `check-release`, and `export-report` subcommands.\n"
            "5. Comprehensive unit tests at the bottom using `unittest`.\n"
            "Start directly with the Python code block and write out every function in full."
        )
    else:
        footer = (
            "\n\n=== END OF MANUAL ===\n"
            "Now produce a comprehensive, deeply detailed technical handbook response (at least 1,500 words) with:\n"
            "1. First line: state the exact observatory access code and summit name from the top of the manual.\n"
            "2. Detailed architectural summary of the contributor governance model, triage workflow, release checklist, and review policies described above.\n"
            "3. A complete, production-ready Python 3 module (with dataclasses, type hints, CLI argument parser, JSON/YAML config validator, unit-test functions, and docstrings) that implements an automated repository contributor & release-gate checker based on the manual.\n"
            "4. Step-by-step operational runbook covering edge cases, rollback procedures, and audit logging.\n"
            "Write thoroughly without abbreviating code or skipping sections."
        )
    # Chat template adds ~18 overhead tokens
    overhead = count_tokens(base_url, header + footer) + 20
    want_body = max(256, target_tokens - overhead)

    # Tile corpus_body with distinct chapter headers so every 32K slice is unique
    chunks = []
    chap = 1
    while len("".join(chunks)) < want_body * 5 + 4096:
        chunks.append(f"\n\n### Archive Volume {tag}-V{chap:02d}\n" + corpus_body)
        chap += 1
    big = "".join(chunks)

    # Binary search character length so exact token count hits target_tokens
    lo = 0
    hi = len(big)
    best_s = big[: min(len(big), want_body * 4)]
    for _ in range(14):
        mid = (lo + hi) // 2
        n = count_tokens(base_url, big[:mid])
        if abs(n - want_body) <= 24:
            best_s = big[:mid]
            break
        if n < want_body:
            lo = mid
            best_s = big[:mid]
        else:
            hi = mid
    return header + best_s + footer


def wait_health(base_url: str, timeout_s: int = 180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with opener.open(f"{base_url}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://10.126.35.209:8099")
    ap.add_argument("--corpus", default="/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/p32k.txt")
    ap.add_argument("--lengths", default="8192,16384,32768,65536,131072")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--label", default="dflash2")
    ap.add_argument("--out", default="/data/qtang/qwen4-work/dflash2/build/bench_dflash2_longctx.json")
    args = ap.parse_args()

    if not wait_health(args.base_url):
        print("ERROR: server never became healthy!", flush=True)
        sys.exit(1)

    raw = Path(args.corpus).read_text(encoding="utf-8", errors="replace")
    # Strip the original header/question lines from p32k.txt
    lines = raw.splitlines()
    body_start = 0
    for i, ln in enumerate(lines[:30]):
        if ln.startswith("### Section:"):
            body_start = i
            break
    body_end = len(lines)
    for i in range(len(lines) - 1, max(0, len(lines) - 30), -1):
        if "Question:" in lines[i] or "Answer:" in lines[i]:
            body_end = i
    corpus_body = "\n".join(lines[body_start:body_end]).strip()

    # Warmup 1 short call
    post_json(
        f"{args.base_url}/v1/chat/completions",
        {
            "model": "qwen4",
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "temperature": 0.0,
            "max_tokens": 32,
        },
        timeout=120,
    )

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    results = {"label": args.label, "max_tokens": args.max_tokens, "cases": []}

    print(f"=== Long-Context Benchmark [{args.label}] (max_tokens={args.max_tokens}) ===", flush=True)
    print(
        f"{'Target':<7} {'Prompt':>7} {'Cache':>5} {'PP_s':>7} {'PP_tps':>8} "
        f"{'Gen':>5} {'TG_s':>6} {'TG_tps':>7} {'AL':>5} {'StepMs':>7} {'Needle':>6} {'Gib':>4}",
        flush=True,
    )

    for idx, tgt in enumerate(lengths):
        tag = f"{tgt // 1024}K"
        needle = f"ORBIT-{4100 + idx * 111}"
        prompt = build_exact_prompt(args.base_url, corpus_body, tgt, tag, needle)
        t0 = time.time()
        res = post_json(
            f"{args.base_url}/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
            },
            timeout=900,
        )
        wall = time.time() - t0
        tim = res.get("timings", {})
        txt = res["choices"][0]["message"]["content"]
        pn = int(tim.get("prompt_n", 0))
        cn = int(tim.get("cache_n", 0))
        p_ms = float(tim.get("prompt_ms", 0.0))
        p_tps = float(tim.get("prompt_per_second", 0.0))
        gn = int(tim.get("predicted_n", 0))
        g_ms = float(tim.get("predicted_ms", 0.0))
        g_tps = float(tim.get("predicted_per_second", 0.0))
        dn = int(tim.get("draft_n", 0))
        da = int(tim.get("draft_n_accepted", 0))
        # Speculative rounds ≈ gn - da (each round yields 1 bonus + accepted drafts)
        rounds = max(1, gn - da) if dn > 0 else max(1, gn)
        al = gn / rounds if dn > 0 else 1.0
        step_ms = g_ms / rounds if rounds > 0 else 0.0

        max_run, bang, per = check_gibberish(txt)
        bad = bang or (per is not None) or (max_run >= 12)
        needle_ok = (needle in txt) and ("Mount Solace" in txt)

        print(
            f"{tag:<7} {pn:>7} {cn:>5} {p_ms/1000:>7.2f} {p_tps:>8.1f} "
            f"{gn:>5} {g_ms/1000:>6.2f} {g_tps:>7.1f} {al:>5.2f} {step_ms:>7.2f} "
            f"{'PASS' if needle_ok else 'FAIL':>6} {'BAD' if bad else 'OK':>4}",
            flush=True,
        )
        results["cases"].append({
            "tag": tag,
            "target_tokens": tgt,
            "prompt_n": pn,
            "cache_n": cn,
            "prompt_ms": p_ms,
            "prompt_tps": p_tps,
            "gen_n": gn,
            "pred_ms": g_ms,
            "gen_tps": g_tps,
            "draft_n": dn,
            "draft_acc": da,
            "al": al,
            "step_ms": step_ms,
            "wall_s": wall,
            "needle": needle,
            "needle_ok": needle_ok,
            "max_run": max_run,
            "bang": bang,
            "periodic": per,
            "bad": bad,
            "text_head": txt[:300],
            "text_tail": txt[-200:],
        })
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
