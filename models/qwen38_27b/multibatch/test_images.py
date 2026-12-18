#!/usr/bin/env python3
"""Concurrent image requests against the package's OpenAI-compatible server (-np N): multi-concurrency with
vision input.

    python3 test_images.py <package dir> [--np 8] [--lanes 1,2,4,8] [--port 18160] [--tokens 40]
    python3 test_np.py <package dir> --images 4        # the same check after the text lanes, on the same server

For every lane count N: N concurrent /v1/chat/completions requests, each with an image (base64 data URL) and a
question; the images cycle through ``test-images/`` (synthetic shapes / text, made with PIL) plus the package's
``bus.jpg`` when present. A lane passes when its answer is non-empty and names what is in its image (a keyword per
image); the run fails when a request errors, a lane's answer misses its keyword, or the server logged a graph
failure (``-np > 1`` with image input once returned ``compute status: -1``: the adapter read a token's KV cell from
its first M-RoPE axis, which is not the token index for image tokens).

The throughput is reported but not checked: an image prompt is ~800 tokens of prefill per request.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = [  # file, mime, question, keywords (any of them, case-insensitive, in the answer)
    ("bus.jpg", "image/jpeg", "What is in this picture? Answer in one short sentence.", ["bus"]),
    ("red_circle.png", "image/png", "What shape and color is this? Answer in a few words.", ["red", "circle"]),
    ("blue_square.png", "image/png", "What shape and color is this? Answer in a few words.", ["blue", "square"]),
    ("hello123.png", "image/png", "What text is written in this picture? Answer with the text only.", ["hello", "123"]),
]


def image_files(pkg):
    """the test images: test-images/ of the package (or of this script), then the package's own bus.jpg"""
    out = []
    for name, mime, q, kw in IMAGES:
        for d in (os.path.join(pkg, "test-images"), HERE, pkg):
            p = os.path.join(d, name)
            if os.path.exists(p):
                out.append((p, mime, q, kw))
                break
    return out


def ask(port, item, max_tokens):
    path, mime, q, kw = item
    data = base64.b64encode(open(path, "rb").read()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": q},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}]}],
        "max_tokens": max_tokens, "temperature": 0}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=1800) as resp:
        d = json.loads(resp.read())
    u = d.get("usage", {})
    ans = d["choices"][0]["message"]["content"]
    ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.S).strip()  # the chat template may think
    return os.path.basename(path), u.get("prompt_tokens"), u.get("completion_tokens"), time.time() - t0, ans, kw


def image_lanes(port, n, max_tokens, pkg):
    """N concurrent image requests: (every lane names its image?, aggregate tok/s, one line per lane)"""
    files = image_files(pkg)
    if not files:
        return False, 0.0, ["no test images found (test-images/ or the package's bus.jpg)"]
    with ThreadPoolExecutor(max_workers=n) as ex:
        res = list(ex.map(lambda i: ask(port, files[i % len(files)], max_tokens), range(n)))
    ok = True
    lines = []
    for i, (name, pt, ct, dt, ans, kw) in enumerate(res):
        hit = any(k in ans.lower() for k in kw)
        ok &= hit and bool(ans)
        lines.append(f"lane {i} [{name:16s}] prompt={pt} out={ct} {dt:5.1f}s {'ok  ' if hit else 'MISS'} {ans[:90]!r}")
    toks = sum((r[2] or 0) for r in res)
    wall = max(r[3] for r in res)
    return ok, (toks / wall if wall else 0.0), lines


def server_errors(log):
    try:
        s = open(log, errors="replace").read()
    except OSError:
        return 0
    return s.count("failed to compute graph") + s.count("GGML_ASSERT") + s.count("Aborted")


def main():
    sys.path.insert(0, HERE)
    import test_np
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("--np", type=int, default=8)
    ap.add_argument("--lanes", default="1,2,4,8")
    ap.add_argument("--port", type=int, default=18160)
    ap.add_argument("--tokens", type=int, default=40)
    a = ap.parse_args()
    lanes = [int(x) for x in a.lanes.split(",") if x]
    os.makedirs(f"{a.pkg}/bench-logs", exist_ok=True)
    log = f"{a.pkg}/bench-logs/test_images_np{a.np}_server.log"
    print(f"=== -np {a.np}, concurrent image requests ===", flush=True)
    p = test_np.start_server(a.pkg, a.np, a.port, log, mmproj=True)
    ok_all = True
    for N in lanes:
        ok, tps, lines = image_lanes(a.port, N, a.tokens, a.pkg)
        errs = server_errors(log)
        ok_all &= ok and errs == 0
        for l in lines:
            print("   " + l, flush=True)
        print(f"N={N}: {'OK' if ok and errs == 0 else 'FAIL'}  aggregate {tps:.2f} tok/s; server graph errors: {errs}",
              flush=True)
    test_np.stop(p)
    print(f"[{'PASS' if ok_all else 'FAIL'}] -np {a.np}, image lanes {lanes}", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
