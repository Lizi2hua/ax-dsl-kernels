#!/usr/bin/env python3
"""OpenAI-Compatible HTTP/SSE Serving Frontend for DeepSeek-V4.1-Flash (4xAX8860 Strict-AOT).

Endpoints:
  - GET  /health
  - GET  /metrics
  - GET  /v1/models
  - POST /v1/completions       (JSON & SSE streaming)
  - POST /v1/chat/completions  (JSON & SSE streaming; DeepSeek chat prompt template)

Primary runtime uses FastAPI + Uvicorn when installed; falls back cleanly to a
zero-dependency standard-library `ThreadingHTTPServer` with full SSE support in
minimal board Python environments where FastAPI/Uvicorn are not preinstalled.
"""

from __future__ import annotations

import argparse
import asyncio
import http.server
import json
import math
import os
import queue
import signal
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.deepseek_v4_1_flash.deploy.dsv41_4chip_engine import (
    DSV41EngineBase,
    add_engine_cli_args,
    build_engine,
    config_from_args,
)

try:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    _HAS_FASTAPI = True
except ImportError:
    FastAPI = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    CORSMiddleware = None  # type: ignore[assignment]
    HTMLResponse = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    StreamingResponse = None  # type: ignore[assignment]
    _HAS_FASTAPI = False


def format_deepseek_chat_prompt(messages: Sequence[dict[str, Any]]) -> str:
    """Format OpenAI chat messages into DeepSeek V3/V4 chat prompt format."""
    system_parts: list[str] = []
    dialogue_parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        text = str(content)
        if role == "system":
            if text:
                system_parts.append(text)
        elif role == "user":
            dialogue_parts.append(f"<｜User｜>{text}")
        elif role == "assistant":
            dialogue_parts.append(f"<｜Assistant｜></think>{text}<｜end▁of▁sentence｜>")
        else:
            dialogue_parts.append(f"<｜User｜>{text}")
    prefix = ("<｜System｜>" + "\n\n".join(system_parts)) if system_parts else ""
    return prefix + "".join(dialogue_parts) + "<｜Assistant｜></think>"


class RequestValidationError(ValueError):
    """Raised when an incoming OpenAI API request payload is malformed (HTTP 400)."""


def _parse_max_tokens(raw: Any, default: int = 4096, limit: int = 4096) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise RequestValidationError("`max_tokens` must be a positive integer or null")
    if raw < 1:
        raise RequestValidationError("`max_tokens` must be >= 1")
    return min(raw, limit)


def _parse_temperature(raw: Any) -> float:
    if raw is None:
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RequestValidationError("`temperature` must be a non-negative number")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise RequestValidationError("`temperature` must be finite and >= 0")
    return val


def _parse_stream_flag(raw: Any) -> bool:
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise RequestValidationError("`stream` must be a boolean")
    return raw


def _normalize_stop(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        if any(not isinstance(x, str) for x in raw_stop):
            raise RequestValidationError("`stop` list elements must be strings")
        return [x for x in raw_stop if x]
    raise RequestValidationError("`stop` must be a string, list of strings, or null")


def _validate_completion_payload(payload: Any) -> tuple[str, int, float, list[str], bool]:
    if not isinstance(payload, dict):
        raise RequestValidationError("Request body must be a JSON object")
    prompt_raw = payload.get("prompt", "")
    if prompt_raw is None:
        prompt = ""
    elif isinstance(prompt_raw, str):
        prompt = prompt_raw
    elif isinstance(prompt_raw, list):
        if any(not isinstance(x, str) for x in prompt_raw):
            raise RequestValidationError("`prompt` array elements must be strings")
        prompt = prompt_raw[0] if prompt_raw else ""
    else:
        raise RequestValidationError("`prompt` must be a string or list of strings")
    max_tokens = _parse_max_tokens(payload.get("max_tokens"))
    temperature = _parse_temperature(payload.get("temperature"))
    stop = _normalize_stop(payload.get("stop"))
    stream = _parse_stream_flag(payload.get("stream"))
    return prompt, max_tokens, temperature, stop, stream


def _validate_chat_payload(payload: Any) -> tuple[list[dict[str, Any]], int, float, list[str], bool]:
    if not isinstance(payload, dict):
        raise RequestValidationError("Request body must be a JSON object")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise RequestValidationError("`messages` must be a non-empty list")
    if any(not isinstance(m, dict) for m in messages):
        raise RequestValidationError("Each element in `messages` must be an object")
    max_tokens = _parse_max_tokens(payload.get("max_tokens"))
    temperature = _parse_temperature(payload.get("temperature"))
    stop = _normalize_stop(payload.get("stop"))
    stream = _parse_stream_flag(payload.get("stream"))
    return messages, max_tokens, temperature, stop, stream


@dataclass
class _ServerMetrics:
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_decode_s: float = 0.0
    decode_tokens_measured: int = 0


class OpenAIService:
    """Framework-agnostic OpenAI-compatible serving layer with serialized engine access."""

    def __init__(self, engine: DSV41EngineBase) -> None:
        self.engine = engine
        self._gen_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._metrics = _ServerMetrics()

    def _record_usage(self, prompt_tokens: int, completion_tokens: int, decode_s: float) -> None:
        with self._metrics_lock:
            self._metrics.total_requests += 1
            self._metrics.total_prompt_tokens += int(prompt_tokens)
            self._metrics.total_completion_tokens += int(completion_tokens)
            if completion_tokens > 0 and decode_s > 0.0:
                self._metrics.total_decode_s += float(decode_s)
                self._metrics.decode_tokens_measured += int(completion_tokens)

    def health(self) -> dict[str, Any]:
        return self.engine.health_info()

    def metrics(self) -> dict[str, Any]:
        with self._metrics_lock:
            avg_tok_s = (
                self._metrics.decode_tokens_measured / self._metrics.total_decode_s
                if self._metrics.total_decode_s > 0.0
                else 0.0
            )
            return {
                "total_requests": self._metrics.total_requests,
                "total_prompt_tokens": self._metrics.total_prompt_tokens,
                "total_completion_tokens": self._metrics.total_completion_tokens,
                "avg_decode_tok_s": round(avg_tok_s, 2),
                "active_bucket": self.engine.config.rows,
                "dspark": bool(self.engine.config.enable_dspark and self.engine.config.rows >= 8),
                "dspark_avg_accept_len": self.engine.dspark_avg_accept_len,
                "prefix_cache": self.engine.prefix_cache_stats,
                "spec_boost": getattr(self.engine, "spec_boost_stats", {}),
                "loaded_weights_s": round(self.engine.loaded_weights_s, 3),
            }

    def list_models(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.engine.config.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "axera-dsv41-aot",
                }
            ],
        }

    def complete_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt, max_tokens, temperature, stop, _ = _validate_completion_payload(payload)
        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        with self._gen_lock:
            res = self.engine.generate(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        self._record_usage(res.prompt_tokens, res.completion_tokens, max(res.decode_s, res.total_s))
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": str(payload.get("model") or self.engine.config.model_id),
            "choices": [
                {
                    "index": 0,
                    "text": res.text,
                    "logprobs": None,
                    "finish_reason": res.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
            },
        }

    def start_stream_queue(
        self,
        payload: dict[str, Any],
        *,
        is_chat: bool,
        cancel_event: threading.Event,
    ) -> "queue.Queue[bytes | None]":
        q: queue.Queue[bytes | None] = queue.Queue()
        if is_chat:
            messages, max_tokens, temperature, stop, _ = _validate_chat_payload(payload)
            prompt = format_deepseek_chat_prompt(messages)
            if "<｜end▁of▁sentence｜>" not in stop:
                stop.append("<｜end▁of▁sentence｜>")
            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        else:
            prompt, max_tokens, temperature, stop, _ = _validate_completion_payload(payload)
            req_id = f"cmpl-{uuid.uuid4().hex[:24]}"

        created = int(time.time())
        model_name = str(payload.get("model") or self.engine.config.model_id)

        if is_chat:
            role_event = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            q.put(f"data: {json.dumps(role_event, ensure_ascii=False)}\n\n".encode("utf-8"))

        def _produce() -> None:
            t0 = time.perf_counter()
            prompt_tokens = 0
            completion_tokens = 0
            try:
                if cancel_event.is_set():
                    return
                with self._gen_lock:
                    if cancel_event.is_set():
                        return
                    gen = self.engine.stream_generate(
                        prompt,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        stop=stop,
                    )
                    try:
                        for chunk in gen:
                            if cancel_event.is_set():
                                break
                            prompt_tokens = chunk.prompt_tokens
                            completion_tokens = chunk.completion_tokens
                            if not chunk.text and chunk.finish_reason is None:
                                continue
                            if is_chat:
                                delta_obj: dict[str, Any] = {}
                                if chunk.text:
                                    delta_obj["content"] = chunk.text
                                event = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": delta_obj,
                                            "finish_reason": chunk.finish_reason,
                                        }
                                    ],
                                }
                            else:
                                event = {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "text": chunk.text,
                                            "logprobs": None,
                                            "finish_reason": chunk.finish_reason,
                                        }
                                    ],
                                }
                            q.put(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8"))
                    finally:
                        try:
                            gen.close()
                        except Exception:
                            pass
                if not cancel_event.is_set():
                    elapsed = time.perf_counter() - t0
                    self._record_usage(prompt_tokens, completion_tokens, elapsed)
                    q.put(b"data: [DONE]\n\n")
            except Exception as exc:  # noqa: BLE001
                err_ev = {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error"}}
                q.put(f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                q.put(b"data: [DONE]\n\n")
            finally:
                q.put(None)

        threading.Thread(target=_produce, name=f"dsv41_sse_{req_id[-6:]}", daemon=True).start()
        return q

    def _drain_stream_queue(
        self,
        payload: dict[str, Any],
        *,
        is_chat: bool,
    ) -> Iterator[bytes]:
        cancel = threading.Event()
        q = self.start_stream_queue(payload, is_chat=is_chat, cancel_event=cancel)
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            cancel.set()

    def complete_stream(self, payload: dict[str, Any]) -> Iterator[bytes]:
        return self._drain_stream_queue(payload, is_chat=False)

    def chat_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        messages, max_tokens, temperature, stop, _ = _validate_chat_payload(payload)
        prompt = format_deepseek_chat_prompt(messages)
        if "<｜end▁of▁sentence｜>" not in stop:
            stop.append("<｜end▁of▁sentence｜>")
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        with self._gen_lock:
            res = self.engine.generate(
                prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
        self._record_usage(res.prompt_tokens, res.completion_tokens, max(res.decode_s, res.total_s))
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": str(payload.get("model") or self.engine.config.model_id),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": res.text,
                    },
                    "finish_reason": res.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.prompt_tokens + res.completion_tokens,
            },
        }

    def chat_stream(self, payload: dict[str, Any]) -> Iterator[bytes]:
        return self._drain_stream_queue(payload, is_chat=True)


# ---------------------------------------------------------------------------
# FastAPI Primary Application
# ---------------------------------------------------------------------------


def _has_fastapi() -> bool:
    return _HAS_FASTAPI


def create_app(engine: DSV41EngineBase, *, shutdown_on_exit: bool = True) -> Any:
    """Create a FastAPI app wrapping `engine` (raises ImportError if FastAPI is absent)."""
    if not _HAS_FASTAPI or FastAPI is None or JSONResponse is None or StreamingResponse is None:
        raise ImportError("fastapi is not installed in this Python environment")

    service = OpenAIService(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if shutdown_on_exit:
                engine.shutdown()

    app = FastAPI(
        title="DeepSeek-V4.1-Flash AX8860 Strict-AOT OpenAI Server",
        version="1.0.0",
        lifespan=lifespan,
    )
    if CORSMiddleware is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.state.service = service

    ui_path = Path(__file__).with_name("chat_ui.html")

    @app.get("/")
    @app.get("/ui")
    def get_ui():
        html = ui_path.read_text(encoding="utf-8") if ui_path.is_file() else "<h1>DeepSeek-V4.1-Flash</h1>"
        return HTMLResponse(content=html)

    @app.get("/health")
    def get_health() -> JSONResponse:
        return JSONResponse(service.health())

    @app.get("/metrics")
    def get_metrics() -> JSONResponse:
        return JSONResponse(service.metrics())

    @app.get("/v1/models")
    def get_models() -> JSONResponse:
        return JSONResponse(service.list_models())

    async def _async_sse(request: Request, payload: dict[str, Any], *, is_chat: bool):
        cancel = threading.Event()
        q = service.start_stream_queue(payload, is_chat=is_chat, cancel_event=cancel)
        try:
            while True:
                if await request.is_disconnected():
                    cancel.set()
                    break
                try:
                    item = await asyncio.to_thread(q.get, True, 0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                yield item
        finally:
            cancel.set()

    def _bad_request(message: str) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": message, "type": "invalid_request_error"}},
        )

    @app.post("/v1/completions")
    async def post_completions(request: Request):
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            return _bad_request(f"Invalid JSON: {exc}")
        try:
            _, _, _, _, is_stream = _validate_completion_payload(payload)
        except RequestValidationError as exc:
            return _bad_request(str(exc))
        if is_stream:
            return StreamingResponse(
                _async_sse(request, payload, is_chat=False),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(await asyncio.to_thread(service.complete_sync, payload))

    @app.post("/v1/chat/completions")
    async def post_chat_completions(request: Request):
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            return _bad_request(f"Invalid JSON: {exc}")
        try:
            _, _, _, _, is_stream = _validate_chat_payload(payload)
        except RequestValidationError as exc:
            return _bad_request(str(exc))
        if is_stream:
            return StreamingResponse(
                _async_sse(request, payload, is_chat=True),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(await asyncio.to_thread(service.chat_sync, payload))

    return app


# ---------------------------------------------------------------------------
# Zero-Dependency Stdlib HTTP/SSE Fallback Server & TestClient Helper
# ---------------------------------------------------------------------------


class _StdlibOpenAIServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], service: OpenAIService) -> None:
        self.service = service
        super().__init__(server_address, _OpenAIRequestHandler)


class _OpenAIRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _send_sse(self, stream_iter: Iterator[bytes]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        for chunk in stream_iter:
            self.wfile.write(chunk)
            self.wfile.flush()

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        svc: OpenAIService = self.server.service  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]
        if path in ("/", "/ui"):
            ui_path = Path(__file__).with_name("chat_ui.html")
            raw = (ui_path.read_text(encoding="utf-8") if ui_path.is_file() else "<h1>DeepSeek-V4.1-Flash</h1>").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        elif path == "/health":
            self._send_json(200, svc.health())
        elif path == "/metrics":
            self._send_json(200, svc.metrics())
        elif path == "/v1/models":
            self._send_json(200, svc.list_models())
        else:
            self._send_json(404, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        svc: OpenAIService = self.server.service  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
            return

        if path == "/v1/completions":
            try:
                _, _, _, _, is_stream = _validate_completion_payload(payload)
            except RequestValidationError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            if is_stream:
                self._send_sse(svc.complete_stream(payload))
            else:
                self._send_json(200, svc.complete_sync(payload))
        elif path == "/v1/chat/completions":
            try:
                _, _, _, _, is_stream = _validate_chat_payload(payload)
            except RequestValidationError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            if is_stream:
                self._send_sse(svc.chat_stream(payload))
            else:
                self._send_json(200, svc.chat_sync(payload))
        else:
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "not_found_error"}})


class _FallbackTestClient:
    """`fastapi.testclient.TestClient`-compatible context manager backed by `httpx`."""

    def __init__(self, engine: DSV41EngineBase) -> None:
        import httpx

        self._server = _StdlibOpenAIServer(("127.0.0.1", 0), OpenAIService(engine))
        port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30.0)

    def get(self, url: str, **kwargs: Any):
        return self._client.get(url, **kwargs)

    def post(self, url: str, **kwargs: Any):
        return self._client.post(url, **kwargs)

    def stream(self, method: str, url: str, **kwargs: Any):
        return self._client.stream(method, url, **kwargs)

    def close(self) -> None:
        self._client.close()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> "_FallbackTestClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def create_test_client(engine: DSV41EngineBase) -> Any:
    """Return `fastapi.testclient.TestClient` when FastAPI is installed, else HTTPX fallback."""
    if _has_fastapi():
        from fastapi.testclient import TestClient

        return TestClient(create_app(engine, shutdown_on_exit=False))
    return _FallbackTestClient(engine)


def run_server(engine: DSV41EngineBase, *, host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run the HTTP server with FastAPI+Uvicorn (preferred) or stdlib fallback + clean shutdown."""
    try:
        import uvicorn  # type: ignore[import-not-found]
        use_uvicorn = _has_fastapi()
    except ImportError:
        uvicorn = None
        use_uvicorn = False

    if use_uvicorn and uvicorn is not None:
        app = create_app(engine, shutdown_on_exit=True)
        try:
            uvicorn.run(app, host=host, port=port, log_level="info")
        finally:
            engine.shutdown()
        return

    server = _StdlibOpenAIServer((host, port), OpenAIService(engine))

    def _handle_sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    print(
        f"[dsv41_openai_server] Serving on http://{host}:{port} (stdlib HTTP/SSE backend; "
        f"model={engine.config.model_id}, strict_aot={engine.config.strict_aot})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeepSeek-V4.1-Flash 4-Chip AX8860 OpenAI-Compatible Server"
    )
    add_engine_cli_args(parser)
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("DSV41_HOST", "0.0.0.0"),
        help="Bind host (DSV41_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DSV41_PORT", "8000")),
        help="Bind port (DSV41_PORT)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = build_engine(config_from_args(args))
    run_server(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
