#!/usr/bin/env python3
"""Measure CMM + OS RAM consumption & 1K output TPS at 128K and 256K context with DFlash2 ON."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BOARD = "root@10.126.35.209"
BASE_URL = "http://10.126.35.209:8099"
CORPUS = Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/p32k.txt")
OUT_JSON = Path("/data/qtang/qwen4-work/dflash2/build/bench_mem_128k_256k.json")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ssh(cmd: str, timeout: int = 60) -> str:
    p = subprocess.run(
        ["sshpass", "-p", os.environ.get("BOARD_PASS", ""), "ssh", "-o", "StrictHostKeyChecking=no",
         "-o", "UserKnownHostsFile=/dev/null", BOARD, cmd],
        capture_output=True, text=True, timeout=timeout,
    )
    if p.returncode != 0:
        raise RuntimeError(f"ssh failed ({p.returncode}): {p.stderr.strip()}")
    return p.stdout


def sample_mem(pid: int | None = None) -> dict:
    cmd = "free -m; echo '---CMM---'; cat /proc/ax_proc/mem_cmm_info 2>/dev/null | tail -n 3"
    if pid is not None:
        cmd += f"; echo '---PROC---'; grep -E '^(VmSize|VmRSS|VmHWM|RssAnon|RssFile|RssShmem):' /proc/{pid}/status 2>/dev/null || true"
    out = ssh(cmd)
    info = {}
    # Parse free -m
    for ln in out.splitlines():
        if ln.startswith("Mem:"):
            parts = ln.split()
            info["os_total_mb"] = int(parts[1])
            info["os_used_mb"] = int(parts[2])
            info["os_free_mb"] = int(parts[3])
            info["os_shared_mb"] = int(parts[4])
            info["os_buff_cache_mb"] = int(parts[5])
            info["os_avail_mb"] = int(parts[6])
    # Parse CMM
    m = re.search(r"total size=(\d+)KB.*?used=(\d+)KB.*?remain=(\d+)KB", out)
    if m:
        info["cmm_total_mb"] = round(int(m.group(1)) / 1024.0, 1)
        info["cmm_used_mb"] = round(int(m.group(2)) / 1024.0, 1)
        info["cmm_remain_mb"] = round(int(m.group(3)) / 1024.0, 1)
    # Parse /proc/pid/status
    for key in ["VmSize", "VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"]:
        pm = re.search(rf"^{key}:\s+(\d+)\s+kB", out, re.MULTILINE)
        if pm:
            info[key.lower() + "_mb"] = round(int(pm.group(1)) / 1024.0, 1)
    return info


def stop_server():
    ssh("killall -9 llama-server 2>/dev/null || true; rm -f /tmp/df2_mem_bench.log")
    for _ in range(30):
        out = ssh("ps aux | grep llama-server | grep -v grep || true").strip()
        if not out:
            break
        time.sleep(1)
    time.sleep(1)


def start_server(ctx: int) -> int:
    stop_server()
    out = ssh(
        f"nohup env CTX={ctx} sh /mnt/ssd/qtang/Qwen4-35B-A3B-AX8860-llama.cpp/run.sh -s 8099 "
        f"> /tmp/df2_mem_bench.log 2>&1 </dev/null & sleep 1; pidof llama-server"
    ).strip()
    pid = int(out.split()[0])
    t0 = time.time()
    while time.time() - t0 < 240:
        try:
            with opener.open(f"{BASE_URL}/health", timeout=3) as r:
                if r.status == 200:
                    return pid
        except Exception:
            pass
        # Check alive
        alive = ssh(f"kill -0 {pid} 2>/dev/null && echo UP || echo DOWN").strip()
        if alive != "UP":
            log_tail = ssh("tail -n 30 /tmp/df2_mem_bench.log")
            raise RuntimeError(f"llama-server exited during load (CTX={ctx}):\n{log_tail}")
        time.sleep(1)
    raise RuntimeError(f"llama-server health timeout (CTX={ctx})")


def post_json(url: str, payload: dict, timeout: int = 1200) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def count_tokens(text: str) -> int:
    res = post_json(f"{BASE_URL}/tokenize", {"content": text, "add_special": False}, timeout=180)
    return len(res["tokens"])


def check_gibberish(text: str):
    if not text:
        return 0, False, None
    DECOR = set(" \t\r\n-=_─═│┃━+*#~`")
    max_run = cur = 0
    prev = ""
    for ch in text:
        if ch in DECOR:
            cur = 0
            prev = ""
            continue
        cur = cur + 1 if ch == prev else 1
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


def load_corpus_body() -> str:
    raw = CORPUS.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    b0 = next(i for i, l in enumerate(lines[:30]) if l.startswith("### Section:"))
    b1 = next((i for i in range(len(lines) - 1, max(0, len(lines) - 30), -1)
               if "Question:" in lines[i] or "Answer:" in lines[i]), len(lines))
    return "\n".join(lines[b0:b1]).strip()


def build_exact_code_prompt(body: str, target_tokens: int, tag: str, needle: str) -> str:
    header = (
        f"[MEM-{tag}] Technical Specification Archive.\n"
        f"IMPORTANT FACT: The observatory access code is {needle}. The summit name is Mount Solace.\n\n"
    )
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
    overhead = count_tokens(header + footer) + 20
    want = max(256, target_tokens - overhead)
    chunks, chap = [], 1
    # Roughly ~3.5 chars/token; overshoot comfortably
    while len("".join(chunks)) < want * 5 + 4096:
        chunks.append(f"\n\n### Archive Volume {tag}-V{chap:02d}\n" + body)
        chap += 1
    big = "".join(chunks)
    lo, hi = 0, len(big)
    best = big[: min(len(big), want * 4)]
    for _ in range(14):
        mid = (lo + hi) // 2
        n = count_tokens(big[:mid])
        if abs(n - want) <= 32:
            best = big[:mid]
            break
        if n < want:
            lo, best = mid, big[:mid]
        else:
            hi = mid
    return header + best + footer


def run_chat(prompt: str, max_tokens: int = 1024) -> dict:
    t0 = time.time()
    res = post_json(
        f"{BASE_URL}/v1/chat/completions",
        {
            "model": "qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        },
        timeout=1200,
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
    rounds = max(1, gn - da) if dn > 0 else max(1, gn)
    al = gn / rounds if dn > 0 else 1.0
    step_ms = g_ms / rounds if rounds > 0 else 0.0
    mr, bang, per = check_gibberish(txt)
    bad = bang or (per is not None) or (mr >= 12)
    return {
        "prompt_n": pn, "cache_n": cn, "prompt_ms": p_ms, "prompt_tps": p_tps,
        "gen_n": gn, "pred_ms": g_ms, "gen_tps": g_tps,
        "draft_n": dn, "draft_acc": da, "al": al, "step_ms": step_ms,
        "wall_s": wall, "bad": bad, "text_head": txt[:240], "text_tail": txt[-140:],
    }


def fmt_mem(m: dict) -> str:
    base = (f"CMM={m.get('cmm_used_mb',0):.1f}/{m.get('cmm_total_mb',0):.0f}MB "
            f"(free {m.get('cmm_remain_mb',0):.1f}MB) | "
            f"OS used={m.get('os_used_mb',0)}MB cache={m.get('os_buff_cache_mb',0)}MB avail={m.get('os_avail_mb',0)}MB")
    if "vmrss_mb" in m:
        base += (f" | Proc RSS={m['vmrss_mb']:.1f}MB (HWM={m.get('vmhwm_mb',0):.1f}MB, "
                 f"Anon={m.get('rssanon_mb',0):.1f}MB, File={m.get('rssfile_mb',0):.1f}MB)")
    return base


def main():
    body = load_corpus_body()
    stop_server()
    idle = sample_mem()
    print(f"[IDLE BOARD] {fmt_mem(idle)}", flush=True)
    report = {"idle": idle, "configs": []}

    # Test 128K (131072) and 256K (262144)
    specs = [
        ("128K", 131072, 129500, "ALPHA-128K"),
        ("256K", 262144, 260500, "OMEGA-256K"),
    ]
    short_prompt = (
        "Write a complete, production-ready Python 3.12 module `lru_store.py` (at least 240 lines, no abbreviations) "
        "implementing a thread-safe TTL-aware LRU cache with sharding, metrics counters, JSON snapshot persistence, "
        "CLI test runner, and unittest suite. Start directly with the Python code block."
    )

    try:
        for tag, ctx, full_tgt, needle in specs:
            print(f"\n================ {tag} (CTX={ctx}, DFlash2 ON) ================", flush=True)
            t_load0 = time.time()
            pid = start_server(ctx)
            load_s = time.time() - t_load0
            mem_loaded = sample_mem(pid)
            print(f"[{tag} LOADED in {load_s:.1f}s] {fmt_mem(mem_loaded)}", flush=True)

            # Stage B: Short prompt -> 1K output
            r_short = run_chat(short_prompt, max_tokens=1024)
            mem_short = sample_mem(pid)
            print(
                f"[{tag} SHORT+1K] pn={r_short['prompt_n']} pp={r_short['prompt_tps']:.1f}t/s | "
                f"gen={r_short['gen_n']} tg={r_short['gen_tps']:.1f}t/s AL={r_short['al']:.2f} "
                f"step={r_short['step_ms']:.2f}ms gib={'BAD' if r_short['bad'] else 'OK'}",
                flush=True,
            )
            print(f"[{tag} AFTER SHORT+1K] {fmt_mem(mem_short)}", flush=True)

            # Stage C: Full context (~129.5K / ~260.5K) -> 1K output
            full_prompt = build_exact_code_prompt(body, full_tgt, tag, needle)
            r_full = run_chat(full_prompt, max_tokens=1024)
            r_full["needle_ok"] = (needle in r_full["text_head"]) or (needle in r_full["text_tail"])
            mem_full = sample_mem(pid)
            print(
                f"[{tag} FULL+1K] pn={r_full['prompt_n']} cache={r_full['cache_n']} "
                f"pp={r_full['prompt_ms']/1000:.2f}s ({r_full['prompt_tps']:.1f}t/s) | "
                f"gen={r_full['gen_n']} tg={r_full['pred_ms']/1000:.2f}s ({r_full['gen_tps']:.1f}t/s) "
                f"AL={r_full['al']:.2f} step={r_full['step_ms']:.2f}ms "
                f"needle={'PASS' if r_full['needle_ok'] else 'FAIL'} gib={'BAD' if r_full['bad'] else 'OK'}",
                flush=True,
            )
            print(f"[{tag} AFTER FULL+1K] {fmt_mem(mem_full)}", flush=True)

            # Grab server log summary lines for state/KV allocations
            alloc_lines = ssh("grep -E 'decode state|paged QSA|dflash2: ready|prompt cache save' /tmp/df2_mem_bench.log || true")
            print(f"[{tag} LOG ALLOCS]\n{alloc_lines.strip()}", flush=True)

            report["configs"].append({
                "tag": tag, "ctx": ctx, "load_s": load_s,
                "mem_loaded": mem_loaded,
                "short_1k": r_short, "mem_after_short": mem_short,
                "full_1k": r_full, "mem_after_full": mem_full,
                "alloc_lines": alloc_lines.strip().splitlines(),
            })
            OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        stop_server()
        final_idle = sample_mem()
        print(f"\n[FINAL CLEAN IDLE] {fmt_mem(final_idle)}", flush=True)


if __name__ == "__main__":
    main()
