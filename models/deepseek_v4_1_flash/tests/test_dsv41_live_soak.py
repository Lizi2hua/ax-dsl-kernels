#!/usr/bin/env python3
"""Live HTTP soak, edge-case, Prefix-KV parity, and CMM leak suite for DeepSeek-V4.1-Flash.

Usage (standalone CLI against a running server):
    python3 tests/test_dsv41_live_soak.py --base-url http://127.0.0.1:8000

Usage (via pytest):
    DSV41_LIVE_URL=http://127.0.0.1:8000 pytest -s tests/test_dsv41_live_soak.py

When `DSV41_LIVE_URL` is unset, pytest skips all live tests cleanly so CPU CI never
touches NPU hardware.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import pytest

LIVE_URL = os.environ.get("DSV41_LIVE_URL", "").strip()
SMI_BIN = os.environ.get("DSV41_SMI_BIN", "/usr/local/axhelix/bin/axcl-smi")


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> tuple[int, bytes, float]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, raw, time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), time.perf_counter() - t0


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Any = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any], float]:
    raw_in = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if raw_in is not None else {}
    code, raw_out, dt = _http_request(url, method=method, body=raw_in, headers=hdrs, timeout=timeout)
    data = json.loads(raw_out.decode("utf-8")) if raw_out else {}
    return code, data, dt


def _http_sse(
    url: str,
    *,
    payload: dict[str, Any],
    timeout: float = 180.0,
) -> tuple[int, list[dict[str, Any]], bool, float, float]:
    raw_in = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw_in,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events: list[dict[str, Any]] = []
    saw_done = False
    t0 = time.perf_counter()
    ttft: float | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[len("data:") :].strip()
            if body == "[DONE]":
                saw_done = True
                break
            ev = json.loads(body)
            if ttft is None:
                c0 = (ev.get("choices") or [{}])[0]
                if c0.get("text") or (c0.get("delta") or {}).get("content"):
                    ttft = time.perf_counter() - t0
            events.append(ev)
    total_s = time.perf_counter() - t0
    return status, events, saw_done, (ttft if ttft is not None else total_s), total_s


def _read_cmm_used_mib(smi_bin: str = SMI_BIN) -> list[int] | None:
    exe = smi_bin if os.path.isfile(smi_bin) and os.access(smi_bin, os.X_OK) else shutil.which("axcl-smi")
    if not exe:
        return None
    proc = subprocess.run([exe], capture_output=True, text=True, check=False, timeout=15)
    if proc.returncode != 0:
        return None
    vals = [int(m.group(1)) for m in re.finditer(r"(\d+)\s*MiB\s*/\s*\d+\s*MiB", proc.stdout)]
    return vals if vals else None


def _stream_delta_text(events: list[dict[str, Any]], *, is_chat: bool) -> tuple[str, int]:
    pieces: list[str] = []
    bad_ufffd = 0
    for ev in events:
        c0 = (ev.get("choices") or [{}])[0]
        piece = (c0.get("delta") or {}).get("content", "") if is_chat else c0.get("text", "")
        if piece:
            bad_ufffd += piece.count("\ufffd")
            pieces.append(piece)
    joined = "".join(pieces)
    bad_ufffd += joined.count("\ufffd")
    return joined, bad_ufffd


def run_edge_cases(base_url: str, *, timeout: float = 180.0) -> dict[str, Any]:
    base = base_url.rstrip("/")
    code, health, _ = _http_json(f"{base}/health", timeout=30.0)
    assert code == 200 and health.get("ready") is True, f"Server not ready: {code} {health}"
    model_id = str(health.get("model") or "deepseek-v4.1-flash")

    # 1. Empty and 1-char prompts
    for prompt in ("", "A"):
        code, res, _ = _http_json(
            f"{base}/v1/completions",
            method="POST",
            payload={"model": model_id, "prompt": prompt, "max_tokens": 8, "temperature": 0.0},
            timeout=timeout,
        )
        assert code == 200 and res.get("choices"), f"Edge prompt {prompt!r} failed: {code} {res}"

    # 2. Pure CJK + Emoji SSE streaming -> bad_ufffd == 0
    code, evs, done, ttft, _ = _http_sse(
        f"{base}/v1/chat/completions",
        payload={
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "请用中文回复并包含至少三个表情符号：🚀🎉🔥，介绍春天的景色。",
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
        },
        timeout=timeout,
    )
    assert code == 200 and done and len(evs) >= 2
    cjk_text, bad_ufffd = _stream_delta_text(evs, is_chat=True)
    assert bad_ufffd == 0, f"Detected U+FFFD replacement char in CJK/Emoji stream: {cjk_text!r}"
    assert len(cjk_text) > 0

    # 3. Long prompts (> 512 tokens and > 2048 tokens)
    long_512 = "The quick brown fox jumps over the lazy dog. " * 70  # ~630+ tokens
    code, res_512, _ = _http_json(
        f"{base}/v1/completions",
        method="POST",
        payload={"model": model_id, "prompt": long_512 + "\nSummary:", "max_tokens": 16, "temperature": 0.0},
        timeout=timeout,
    )
    assert code == 200 and res_512["usage"]["prompt_tokens"] > 512

    long_2048 = "In distributed systems, consensus requires fault tolerance and ordering. " * 220  # >2048 tokens
    code, res_2048, _ = _http_json(
        f"{base}/v1/completions",
        method="POST",
        payload={"model": model_id, "prompt": long_2048 + "\nConclusion:", "max_tokens": 16, "temperature": 0.0},
        timeout=timeout,
    )
    assert code == 200 and res_2048["usage"]["prompt_tokens"] > 2048

    # 4. max_tokens edge values: 1, 16, 4096 (short stop), null, 999999 (clamped)
    for mt in (1, 16, 4096, None, 999999):
        code, res_mt, _ = _http_json(
            f"{base}/v1/completions",
            method="POST",
            payload={
                "model": model_id,
                "prompt": "Answer with a single word: 1+1=",
                "max_tokens": mt,
                "temperature": 0.0,
                "stop": ["\n"],
            },
            timeout=timeout,
        )
        assert code == 200 and res_mt.get("choices"), f"max_tokens={mt} failed: {code} {res_mt}"
        if mt == 1:
            assert res_mt["usage"]["completion_tokens"] <= 1

    # 5. Stop sequence enforcement
    code, res_stop, _ = _http_json(
        f"{base}/v1/completions",
        method="POST",
        payload={
            "model": model_id,
            "prompt": "Count 1, 2, 3, 4, 5, 6, 7, 8, 9, 10:",
            "max_tokens": 48,
            "temperature": 0.0,
            "stop": ["5"],
        },
        timeout=timeout,
    )
    assert code == 200 and "5" not in res_stop["choices"][0]["text"]

    # 6. Malformed JSON & schema errors -> 4xx without crashing
    code_bad_json, _, _ = _http_request(
        f"{base}/v1/completions",
        method="POST",
        body=b"{invalid json",
        headers={"Content-Type": "application/json"},
        timeout=30.0,
    )
    assert 400 <= code_bad_json < 500, f"Expected 4xx on invalid JSON, got {code_bad_json}"

    for bad_payload in (
        {"messages": []},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": -1},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": "invalid"},
    ):
        c_err, _, _ = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload=bad_payload,
            timeout=30.0,
        )
        assert 400 <= c_err < 500, f"Expected 4xx for {bad_payload}, got {c_err}"

    # 7. Mid-stream client abort / disconnect -> server recovers cleanly
    parsed = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout)
    abort_body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Write a 500-word essay about prime numbers."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    conn.request("POST", "/v1/chat/completions", body=abort_body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200
    # Read only first 3 lines then abruptly drop TCP socket
    for _ in range(3):
        resp.readline()
    conn.close()
    time.sleep(0.5)

    # Confirm healthy recovery immediately after abort
    code_rec, res_rec, _ = _http_json(
        f"{base}/v1/completions",
        method="POST",
        payload={"model": model_id, "prompt": "The capital of Japan is", "max_tokens": 12, "temperature": 0.0},
        timeout=timeout,
    )
    assert code_rec == 200 and len(res_rec["choices"][0]["text"]) > 0

    return {
        "cjk_emoji_ufffd": bad_ufffd,
        "cjk_ttft_s": round(ttft, 3),
        "long_512_prompt_tokens": res_512["usage"]["prompt_tokens"],
        "long_2048_prompt_tokens": res_2048["usage"]["prompt_tokens"],
        "post_abort_ok": True,
    }


def run_prefix_cache_determinism_parity(base_url: str, *, timeout: float = 180.0) -> dict[str, Any]:
    """Verify multi-turn greedy outputs with Prefix Cache HIT match a cold full-RESET run bit-for-bit."""
    base = base_url.rstrip("/")
    _, health, _ = _http_json(f"{base}/health", timeout=30.0)
    model_id = str(health.get("model") or "deepseek-v4.1-flash")

    turn1_msgs = [
        {"role": "system", "content": "You are a precise software engineer. Answer concisely."},
        {"role": "user", "content": "Explain what a hash table collision is in two sentences."},
    ]
    code1, r1, _ = _http_json(
        f"{base}/v1/chat/completions",
        method="POST",
        payload={"model": model_id, "messages": turn1_msgs, "max_tokens": 48, "temperature": 0.0},
        timeout=timeout,
    )
    assert code1 == 200
    a1 = r1["choices"][0]["message"]["content"]

    turn2_msgs = turn1_msgs + [
        {"role": "assistant", "content": a1},
        {"role": "user", "content": "Now compare chaining vs open addressing in one sentence."},
    ]
    # Run Turn 2 immediately after Turn 1 -> triggers Prefix KV Cache HIT when enabled
    _, met_before, _ = _http_json(f"{base}/metrics", timeout=30.0)
    code2_warm, r2_warm, dt_warm = _http_json(
        f"{base}/v1/chat/completions",
        method="POST",
        payload={"model": model_id, "messages": turn2_msgs, "max_tokens": 48, "temperature": 0.0},
        timeout=timeout,
    )
    assert code2_warm == 200
    _, met_after, _ = _http_json(f"{base}/metrics", timeout=30.0)
    warm_text = r2_warm["choices"][0]["message"]["content"]

    # Evict prefix cache with an unrelated >200-token request so next Turn 2 runs a full cold RESET
    flush_prompt = "Unrelated cache eviction sentence for deterministic parity verification. " * 25
    code_fl, _, _ = _http_json(
        f"{base}/v1/completions",
        method="POST",
        payload={"model": model_id, "prompt": flush_prompt, "max_tokens": 4, "temperature": 0.0},
        timeout=timeout,
    )
    assert code_fl == 200

    # Cold Turn 2 (full RESET)
    code2_cold, r2_cold, dt_cold = _http_json(
        f"{base}/v1/chat/completions",
        method="POST",
        payload={"model": model_id, "messages": turn2_msgs, "max_tokens": 48, "temperature": 0.0},
        timeout=timeout,
    )
    assert code2_cold == 200
    cold_text = r2_cold["choices"][0]["message"]["content"]

    assert warm_text == cold_text, (
        f"Prefix-Cache parity mismatch!\n  warm={warm_text!r}\n  cold={cold_text!r}"
    )

    hits_before = (met_before.get("prefix_cache") or {}).get("hits", 0)
    hits_after = (met_after.get("prefix_cache") or {}).get("hits", 0)
    return {
        "parity_exact_match": True,
        "prefix_cache_enabled": bool((met_after.get("prefix_cache") or {}).get("enabled", False)),
        "hits_delta": hits_after - hits_before,
        "warm_s": round(dt_warm, 3),
        "cold_s": round(dt_cold, 3),
    }


def run_mixed_30_request_soak(
    base_url: str,
    *,
    n_requests: int = 30,
    max_tokens: int = 48,
    max_cmm_drift_mib: int = 64,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run a 30-request mixed soak (code + Chinese + English + math + multi-turn) + CMM leak check."""
    base = base_url.rstrip("/")
    _, health, _ = _http_json(f"{base}/health", timeout=30.0)
    model_id = str(health.get("model") or "deepseek-v4.1-flash")

    cmm_before = _read_cmm_used_mib()
    prompts: list[tuple[str, list[dict[str, str]]]] = [
        ("code", [{"role": "user", "content": "Write a Python function to check if a number is prime."}]),
        ("chinese", [{"role": "user", "content": "用两句话解释量子纠缠的基本概念。"}]),
        ("english", [{"role": "user", "content": "Summarize the causes of the Industrial Revolution in 2 sentences."}]),
        ("math", [{"role": "user", "content": "Solve 3x + 7 = 28 step by step."}]),
        ("code", [{"role": "user", "content": "Implement binary search in C++ with concise comments."}]),
        ("chinese", [{"role": "user", "content": "请列举三个中国古代四大发明并简述用途。"}]),
    ]

    multi_history: list[dict[str, str]] = [
        {"role": "system", "content": "Be concise and accurate."},
    ]
    total_tokens = 0
    total_ufffd = 0
    latencies: list[float] = []

    for i in range(n_requests):
        if i % 5 == 4:
            # Multi-turn follow-up round
            multi_history.append({"role": "user", "content": f"Turn {i}: Give one concise fact about number {i}."})
            msgs = list(multi_history[-7:])  # keep bounded window
        else:
            _, msgs = prompts[i % len(prompts)]

        stream = (i % 2 == 0)
        if stream:
            code, evs, done, _ttft, dt = _http_sse(
                f"{base}/v1/chat/completions",
                payload={
                    "model": model_id,
                    "messages": msgs,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                },
                timeout=timeout,
            )
            assert code == 200 and done, f"Soak req {i} SSE failed: code={code} done={done}"
            text, bad = _stream_delta_text(evs, is_chat=True)
            total_ufffd += bad
            total_tokens += max(1, len(evs) - 1)
        else:
            code, body, dt = _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                payload={
                    "model": model_id,
                    "messages": msgs,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=timeout,
            )
            assert code == 200 and body.get("choices"), f"Soak req {i} JSON failed: code={code} body={body}"
            text = body["choices"][0]["message"]["content"]
            total_ufffd += text.count("\ufffd")
            total_tokens += int((body.get("usage") or {}).get("completion_tokens", 0))

        assert len(text) > 0, f"Soak req {i} returned empty text"
        if i % 5 == 4:
            multi_history.append({"role": "assistant", "content": text})
        latencies.append(dt)

    assert total_ufffd == 0, f"Soak observed {total_ufffd} U+FFFD replacement chars"

    cmm_after = _read_cmm_used_mib()
    cmm_delta: list[int] | None = None
    if cmm_before is not None and cmm_after is not None and len(cmm_before) == len(cmm_after):
        cmm_delta = [a - b for a, b in zip(cmm_after, cmm_before)]
        max_drift = max(abs(d) for d in cmm_delta)
        assert max_drift <= max_cmm_drift_mib, (
            f"CMM leak detected! before={cmm_before} after={cmm_after} delta={cmm_delta}"
        )

    return {
        "n_requests": n_requests,
        "total_completion_tokens": total_tokens,
        "total_ufffd": total_ufffd,
        "avg_latency_s": round(sum(latencies) / max(len(latencies), 1), 3),
        "cmm_before_mib": cmm_before,
        "cmm_after_mib": cmm_after,
        "cmm_delta_mib": cmm_delta,
    }


@pytest.mark.skipif(not LIVE_URL, reason="Set DSV41_LIVE_URL to run live board soak tests")
def test_live_edge_cases() -> None:
    run_edge_cases(LIVE_URL)


@pytest.mark.skipif(not LIVE_URL, reason="Set DSV41_LIVE_URL to run live board soak tests")
def test_live_prefix_cache_parity() -> None:
    run_prefix_cache_determinism_parity(LIVE_URL)


@pytest.mark.skipif(not LIVE_URL, reason="Set DSV41_LIVE_URL to run live board soak tests")
def test_live_mixed_30_request_soak() -> None:
    run_mixed_30_request_soak(LIVE_URL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live soak & robustness suite for DeepSeek-V4.1-Flash")
    parser.add_argument("--base-url", type=str, default=LIVE_URL or "http://127.0.0.1:8000")
    parser.add_argument("--soak-requests", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    summary = {
        "edge_cases": run_edge_cases(args.base_url, timeout=args.timeout),
        "prefix_parity": run_prefix_cache_determinism_parity(args.base_url, timeout=args.timeout),
        "mixed_soak": run_mixed_30_request_soak(
            args.base_url,
            n_requests=args.soak_requests,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("ALL LIVE SOAK & ROBUSTNESS CHECKS PASSED!")


if __name__ == "__main__":
    main()
