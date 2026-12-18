#!/usr/bin/env python3
"""End-to-end HTTP & SSE smoke test for the DeepSeek-V4.1-Flash OpenAI-compatible server.

Exercises:
  1. GET  /health
  2. GET  /v1/models
  3. POST /v1/completions      (non-streaming JSON)
  4. POST /v1/completions      (SSE streaming)
  5. POST /v1/chat/completions (non-streaming JSON)
  6. POST /v1/chat/completions (SSE streaming)
  7. GET  /metrics

Uses only the Python standard library so it runs in any minimal board or host environment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def _http_json(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        elapsed = time.perf_counter() - t0
        return resp.status, json.loads(raw), elapsed


def _http_sse(url: str, *, payload: dict[str, Any], timeout: float = 120.0) -> tuple[int, list[dict[str, Any]], bool, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events: list[dict[str, Any]] = []
    saw_done = False
    t0 = time.perf_counter()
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
            events.append(json.loads(body))
    elapsed = time.perf_counter() - t0
    return status, events, saw_done, elapsed


def run_smoke_test(base_url: str, *, max_tokens: int = 16, timeout: float = 120.0) -> dict[str, Any]:
    base = base_url.rstrip("/")
    results: dict[str, Any] = {}

    # 1. /health
    code, health, dt = _http_json(f"{base}/health", timeout=timeout)
    assert code == 200 and health.get("ready") is True, f"/health failed: code={code} body={health}"
    results["health"] = {"status": code, "latency_ms": round(dt * 1e3, 2), "body": health}

    # 2. /v1/models
    code, models, dt = _http_json(f"{base}/v1/models", timeout=timeout)
    assert code == 200 and models.get("data"), f"/v1/models failed: code={code} body={models}"
    model_id = models["data"][0]["id"]
    results["models"] = {"status": code, "latency_ms": round(dt * 1e3, 2), "model_id": model_id}

    # 3. /v1/completions (non-streaming)
    code, cmpl, dt = _http_json(
        f"{base}/v1/completions",
        method="POST",
        payload={
            "model": model_id,
            "prompt": "The capital of France is",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=timeout,
    )
    assert code == 200 and cmpl.get("choices"), f"/v1/completions failed: {cmpl}"
    cmpl_text = cmpl["choices"][0]["text"]
    assert len(cmpl_text) > 0, "empty completion text"
    results["completions_sync"] = {
        "status": code,
        "latency_ms": round(dt * 1e3, 2),
        "usage": cmpl.get("usage"),
        "text_preview": cmpl_text[:80],
    }

    # 4. /v1/completions (SSE streaming)
    code, events, saw_done, dt = _http_sse(
        f"{base}/v1/completions",
        payload={
            "model": model_id,
            "prompt": "Count to five:",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
        timeout=timeout,
    )
    assert code == 200 and saw_done and len(events) > 0, f"SSE /v1/completions failed: done={saw_done} n={len(events)}"
    stream_text = "".join(ev["choices"][0].get("text", "") for ev in events)
    assert len(stream_text) > 0, "empty SSE completion text"
    results["completions_stream"] = {
        "status": code,
        "latency_ms": round(dt * 1e3, 2),
        "n_events": len(events),
        "saw_done": saw_done,
        "text_preview": stream_text[:80],
    }

    # 5. /v1/chat/completions (non-streaming)
    code, chat, dt = _http_json(
        f"{base}/v1/chat/completions",
        method="POST",
        payload={
            "model": model_id,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Say hello in one sentence."},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=timeout,
    )
    assert code == 200 and chat.get("choices"), f"/v1/chat/completions failed: {chat}"
    chat_text = chat["choices"][0]["message"]["content"]
    assert len(chat_text) > 0, "empty chat completion content"
    results["chat_sync"] = {
        "status": code,
        "latency_ms": round(dt * 1e3, 2),
        "usage": chat.get("usage"),
        "text_preview": chat_text[:80],
    }

    # 6. /v1/chat/completions (SSE streaming)
    code, chat_events, saw_done, dt = _http_sse(
        f"{base}/v1/chat/completions",
        payload={
            "model": model_id,
            "messages": [{"role": "user", "content": "Hello!"}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        },
        timeout=timeout,
    )
    assert code == 200 and saw_done and len(chat_events) >= 2, f"SSE /v1/chat/completions failed: n={len(chat_events)}"
    chat_stream_text = "".join(ev["choices"][0].get("delta", {}).get("content", "") for ev in chat_events)
    assert len(chat_stream_text) > 0, "empty SSE chat stream content"
    results["chat_stream"] = {
        "status": code,
        "latency_ms": round(dt * 1e3, 2),
        "n_events": len(chat_events),
        "saw_done": saw_done,
        "text_preview": chat_stream_text[:80],
    }

    # 7. /metrics
    code, metrics, dt = _http_json(f"{base}/metrics", timeout=timeout)
    assert code == 200 and metrics.get("total_requests", 0) >= 4, f"/metrics check failed: {metrics}"
    results["metrics"] = {"status": code, "latency_ms": round(dt * 1e3, 2), "body": metrics}

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test DeepSeek-V4.1-Flash OpenAI server")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--max-tokens", type=int, default=16, help="Max new tokens per smoke request")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    args = parser.parse_args()

    try:
        summary = run_smoke_test(args.base_url, max_tokens=args.max_tokens, timeout=args.timeout)
    except (AssertionError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("ALL DEPLOY SMOKE CHECKS PASSED!")


if __name__ == "__main__":
    main()
