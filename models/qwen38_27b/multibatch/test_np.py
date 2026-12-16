#!/usr/bin/env python3
"""Multi-concurrency correctness + throughput of the Qwen3.8-27B package on an AX8860 board.

    python3 test_np.py <package dir> [--np 8] [--lanes 1,2,4,8] [--port 18150] [--tokens 128] [--images 4,8]

For every lane count N: N concurrent /completion requests against a server at -np NP.
  1. the same prompt on every lane, greedy  -> all N outputs must be byte-identical to the -np 1 reference
  2. a different prompt per lane, greedy    -> each must match its own -np 1 reference (no cross-slot contamination)
  3. the aggregate throughput (sum of predicted_per_second) and the per-step wall time
  4. with --images: N concurrent /v1/chat/completions requests with an image each (test_images.py)
The -np 1 references are taken once, from a -np 1 server started by this script.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MIN_PREFIX = 200

PROMPTS = [
    "The history of the Great Wall of China begins",
    "Photosynthesis is the process by which",
    "The Python programming language was created by",
    "In 1905, Albert Einstein published four papers that",
    "The Pacific Ocean is the largest ocean on Earth, covering",
    "A hash table is a data structure that",
    "The Roman Empire reached its greatest extent under",
    "Machine learning models are trained by",
]


def post(port, prompt, n, temperature=0.0):
    req = {"prompt": prompt, "n_predict": n, "temperature": temperature, "stream": False}
    data = json.dumps(req).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=data,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=1800) as resp:
        return json.loads(resp.read())


def wait_health(port, proc, timeout=400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"server exited with {proc.returncode} (see its log)")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if b"ok" in r.read():
                    return
        except Exception:
            time.sleep(1)
    raise SystemExit("server did not become healthy")




def start_server(pkg, np_, port, log, mmproj=False):
    env = dict(os.environ, LD_LIBRARY_PATH="/opt/lib", GGML_AXERA_KERNEL_DIR=f"{pkg}/kernels")
    ctx = 65536 if np_ > 1 else 16384
    extra = ["-np", str(np_), "--kv-unified", "--no-cache-prompt", "--slot-prompt-similarity", "0"] if np_ > 1 else ["-np", "1"]
    vision = []
    if mmproj:
        mp = f"{pkg}/mmproj-qwen3.8-27b-bf16.gguf"
        if os.path.exists(mp):
            vision = ["--mmproj", mp, "--image-max-tokens", "768", "--jinja",
                      "--chat-template-file", f"{pkg}/chat_template.jinja", "--reasoning", "off"]
    cmd = [f"{pkg}/bin/llama-server", "-m", f"{pkg}/qwen3.8-27b-mxfp4.gguf", "-ngl", "99", *vision,
           "-c", str(ctx), "-b", "4096", "-ub", "4096", *extra, "--cache-ram", "0",
           "--host", "127.0.0.1", "--port", str(port)]
    f = open(log, "w")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    wait_health(port, p)
    return p


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=20)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


def run_lanes(port, prompts, n):
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        rs = list(ex.map(lambda pr: post(port, pr, n), prompts))
    wall = time.time() - t0
    toks = sum(_n(r) for r in rs)
    tps = sum(_tps(r) for r in rs)
    dn, da = 0, 0
    for r in rs:
        n_, a_ = _accepted(r)
        dn += n_
        da += a_
    return [r["content"] for r in rs], toks, wall, tps, (da / dn if dn else 0.0)


def _n(r):
    return r.get("tokens_predicted") or r.get("timings", {}).get("predicted_n", 0)


def _tps(r):
    return r.get("predicted_per_second") or r.get("timings", {}).get("predicted_per_second", 0.0)


def _accepted(r):
    """the drafts a speculative response accepted (llama-server: draft_n / draft_n_accepted)."""
    t = r.get("timings", {})
    return int(r.get("draft_n", t.get("draft_n", 0)) or 0), int(r.get("draft_n_accepted", t.get("draft_n_accepted", 0)) or 0)


def common_prefix(a, b):
    """The characters a and b share from the start, and whether they are identical."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i, a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--lanes", default="1,2,4,8")
    ap.add_argument("--port", type=int, default=18150)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--min-prefix", type=int, default=200, help="chars a lane must share with its -np 1 reference")
    ap.add_argument("--refresh-refs", action="store_true")
    ap.add_argument("--images", default="", help="also N concurrent image requests per lane count, e.g. --images 4 "
                    "or --images 2,8 (test_images.py: each lane must name what is in its image)")
    a = ap.parse_args()
    global MIN_PREFIX
    MIN_PREFIX = a.min_prefix
    lanes = [int(x) for x in a.lanes.split(",") if x]
    os.makedirs(f"{a.pkg}/bench-logs", exist_ok=True)

    # the -np 1 references: each prompt alone, greedy (saved; reused on a rerun)
    ref_path = f"{a.pkg}/bench-logs/ref_np1_{a.tokens}.json"
    if os.path.exists(ref_path) and not a.refresh_refs:
        ref = json.load(open(ref_path))["contents"]
        ref_tps = json.load(open(ref_path))["decode_tok_s"]
        print(f"=== -np 1 references: reused ({ref_tps:.2f} tok/s) ===", flush=True)
    else:
        print("=== -np 1 references ===", flush=True)
        p = start_server(a.pkg, 1, a.port, f"{a.pkg}/bench-logs/ref_np1_server.log")
        post(a.port, PROMPTS[0], 8)  # warm-up
        ref = {}
        for pr in PROMPTS[:max(lanes)]:
            r = post(a.port, pr, a.tokens)
            ref[pr] = r["content"]
            print(f"  ref {PROMPTS.index(pr)}: {r['content'][:70]!r}", flush=True)
        ref_tps = _tps(post(a.port, PROMPTS[0], a.tokens))
        stop(p)
        json.dump({"contents": ref, "decode_tok_s": ref_tps}, open(ref_path, "w"))
        print(f"  -np 1 decode: {ref_tps:.2f} tok/s", flush=True)

    print(f"=== -np {a.np} ===", flush=True)
    p = start_server(a.pkg, a.np, a.port, f"{a.pkg}/bench-logs/test_np{a.np}_server.log", mmproj=bool(a.images))
    post(a.port, PROMPTS[0], 8)  # warm-up
    ok_all = True
    for N in lanes:
        # 1. same prompt on every lane: byte-identical to the reference
        outs, toks, wall, tps, acc = run_lanes(a.port, [PROMPTS[0]] * N, a.tokens)
        pre1 = [common_prefix(o, ref[PROMPTS[0]]) for o in outs]
        same = all(o == outs[0] for o in outs)  # the lanes with the same prompt agree with each other
        # 2. a different prompt per lane: each against its own reference
        outs2, toks2, wall2, tps2, acc2 = run_lanes(a.port, PROMPTS[:N], a.tokens)
        pre2 = [common_prefix(o, ref[PROMPTS[i]]) for i, o in enumerate(outs2)]
        min_pre = min([p[0] for p in pre1] + [p[0] for p in pre2])
        ok = same and min_pre >= MIN_PREFIX
        ok_all &= ok
        print(f"N={N}: lanes-with-one-prompt agree={same}; vs -np 1 references: common prefix "
              f"{min_pre}..{max(p[0] for p in pre1 + pre2)} chars of {len(ref[PROMPTS[0]])} "
              f"(identical: {sum(p[1] for p in pre1 + pre2)}/{2 * N});  "
              f"aggregate {tps:.2f} tok/s ({toks} tok, wall {wall:.1f}s, drafts accepted {acc * 100:.0f}%);  "
              f"mixed lanes {tps2:.2f} tok/s (accepted {acc2 * 100:.0f}%)  {'OK' if ok else 'MISMATCH'}", flush=True)
        for i, (n, ident) in enumerate(pre1):
            if not ident:
                print(f"   lane {i} (same prompt) diverges at char {n}: ...{outs[i][max(0, n - 40):n + 40]!r}", flush=True)
        for i, (n, ident) in enumerate(pre2):
            if not ident:
                print(f"   lane {i} ({PROMPTS[i][:28]!r}) diverges at char {n}: ...{outs2[i][max(0, n - 40):n + 40]!r}",
                      flush=True)
    if a.images:  # concurrent image requests on the same server (vision input at -np > 1)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import test_images
        log = f"{a.pkg}/bench-logs/test_np{a.np}_server.log"
        for N in [int(x) for x in a.images.split(",") if x]:
            ok, tps, lines = test_images.image_lanes(a.port, N, 40, a.pkg)
            errs = test_images.server_errors(log)
            ok_all &= ok and errs == 0
            for l in lines:
                print("   " + l, flush=True)
            print(f"N={N} images: {'OK' if ok and errs == 0 else 'FAIL'}  aggregate {tps:.2f} tok/s; "
                  f"server graph errors: {errs}", flush=True)
    stop(p)
    print(f"[{'PASS' if ok_all else 'FAIL'}] -np {a.np}, lanes {lanes}{', images ' + a.images if a.images else ''}",
          flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
