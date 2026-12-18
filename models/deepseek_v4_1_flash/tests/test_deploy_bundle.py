"""Unit tests for the DeepSeek-V4.1-Flash 4-chip AX8860 deployment & OpenAI serving bundle.

Covers:
  (a) mHC L00 identity pass-through, post-L39 residual math, and TP4 global argmax reduction.
  (b) Multi-step `step_metadata` + `commit_verified` KV advancement across prompt chunking
      and autoregressive decode steps (including invariant shape check & even-aligned pairing).
  (c) OpenAI HTTP/SSE endpoints (`/health`, `/metrics`, `/v1/models`, `/v1/completions`,
      `/v1/chat/completions` non-streaming & SSE streaming) via TestClient with mock engine.
  (d) Repository hygiene & sanitization audit on all `deploy/*` files (zero IPs, zero
      personal usernames/paths, zero secrets, valid shell script syntax).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import torch

from models.deepseek_v4_1_flash.deploy.dsv41_4chip_engine import (
    EngineConfig,
    MockDSV41Engine,
    MultiStepKVSchedule,
    StagedKVManager,
    apply_mhc_post,
    build_layer_step_metadata,
    init_l00_mhc_state,
    kv_capacity_for_layer,
    reduce_tp4_argmax,
)
from models.deepseek_v4_1_flash.deploy.dsv41_openai_server import (
    create_test_client,
    format_deepseek_chat_prompt,
)

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"


def test_mhc_l00_identity_post_l39_and_tp4_argmax() -> None:
    rows, streams, hidden = 4, 4, 64
    g = torch.Generator().manual_seed(2026)

    # 1. L00 with_prev=True identity pass-through
    residual = (torch.randn((rows, streams, hidden), generator=g) * 0.5).bfloat16()
    prev_branch, prev_post, prev_comb, incoming_pre = init_l00_mhc_state(rows, hidden)
    out_l00 = apply_mhc_post(residual, prev_branch, prev_post, prev_comb)
    assert out_l00.dtype == torch.bfloat16
    assert torch.equal(out_l00, residual), "L00 with_prev=True mHC must be a bit-exact identity"
    assert torch.equal(incoming_pre[:, 0], torch.ones((rows,), dtype=torch.float32))
    assert float(incoming_pre[:, 1:].abs().max().item()) == 0.0

    # 2. Post-L39 mHC residual update matches explicit loop formula
    ar_recv = (torch.randn((rows, hidden), generator=g) * 0.25).bfloat16()
    post = torch.rand((rows, streams), generator=g, dtype=torch.float32) * 2.0
    comb = torch.softmax(torch.randn((rows, streams, streams), generator=g, dtype=torch.float32), dim=-1)
    actual = apply_mhc_post(residual, ar_recv, post, comb)

    expected = torch.empty_like(actual)
    for s in range(rows):
        for i in range(streams):
            acc = torch.zeros((hidden,), dtype=torch.float32)
            for j in range(streams):
                acc = acc + comb[s, j, i] * residual[s, j].float()
            acc = acc + post[s, i] * ar_recv[s].float()
            expected[s, i] = acc.bfloat16()
    assert torch.equal(actual, expected), "Post-L39 apply_mhc_post diverged from reference"

    # 3. TP4 global argmax across 4 ranks x 4 cores (16 shards covering 129,280 vocab)
    rank_vals = [torch.full((rows, 4), -10.0, dtype=torch.float32) for _ in range(4)]
    rank_ids = [
        torch.arange(r * 32320, r * 32320 + 4, dtype=torch.int32).unsqueeze(0).repeat(rows, 1)
        for r in range(4)
    ]
    # Plant distinct global winners across different ranks & cores for each row
    winners = [(0, 2, 12345), (1, 3, 45678), (2, 0, 78901), (3, 1, 129279)]
    for row_i, (r, c, tok_id) in enumerate(winners):
        rank_vals[r][row_i, c] = 42.5
        rank_ids[r][row_i, c] = tok_id

    global_ids = reduce_tp4_argmax(rank_vals, rank_ids)
    assert global_ids.tolist() == [w[2] for w in winners]


def test_multistep_kv_metadata_schedule_and_commit_verified() -> None:
    rows = 4
    context_len = 4096

    # 1. Fixed-shape metadata invariance across even & odd prefixes for ratio in (0, 1, 2)
    for ratio in (0, 1, 2):
        cap = kv_capacity_for_layer(context_len, rows, ratio) if ratio > 0 else None
        base_meta = build_layer_step_metadata(0, rows, ratio, capacity=cap)
        for prefix in (0, 1, 2, 4, 7, 15, 64, 513, 2048):
            m = build_layer_step_metadata(prefix, rows, ratio, capacity=cap)
            assert m["positions"].tolist() == list(range(prefix, prefix + rows))
            for k in ("positions", "cos", "sin", "slots", "ends", "ccos", "csin", "valid_lengths", "block_counts"):
                if base_meta[k] is None:
                    assert m[k] is None
                else:
                    assert tuple(m[k].shape) == tuple(base_meta[k].shape), f"shape drift on {k} ratio={ratio} prefix={prefix}"
                    assert m[k].dtype == base_meta[k].dtype
            if ratio == 2 and prefix % 2 == 0:
                assert m["ends"].tolist() == [1, 3], "Even prefix with ratio=2 must avoid reading carry"

    # 2. Even-aligned MultiStepKVSchedule across arbitrary prompt lengths + decode steps
    for prompt_len in (1, 2, 3, 4, 5, 7, 8, 13):
        sched = MultiStepKVSchedule(rows=rows, context_len=context_len)
        prompt_ids = list(range(100, 100 + prompt_len))
        plans = sched.plan_prefill(prompt_ids)
        assert sum(p.valid_count for p in plans) == prompt_len
        for p in plans:
            assert p.prefix % 2 == 0, f"Prefill step prefix must be even, got {p.prefix}"
            assert len(p.token_ids) == rows
            assert p.read_row == p.valid_count - 1

        sched.apply_prefill_final(plans[-1], next_token=500)
        assert sched.base % 2 == 0

        # Run 6 decode steps and verify even-base invariant & monotonically growing token positions
        seen_positions: list[int] = []
        for step in range(6):
            dplan = sched.next_decode_plan()
            assert dplan.prefix % 2 == 0
            assert len(dplan.token_ids) == rows
            seen_positions.append(dplan.prefix + dplan.read_row)
            sched.apply_decode_step(dplan, next_token=501 + step)
        assert seen_positions == [prompt_len + i for i in range(6)]

    # 3. Staged verification-buffer commit via `step_metadata` + `verification_buffers` + `commit_verified`
    mgr = StagedKVManager(layer=2, rows=rows, context_len=context_len, hidden=5120)
    # Chunk 1: prefill 4 tokens (accepted = 4)
    mgr.prepare_step(0)
    for r in range(4):
        mgr.staged["verify_swa"][r].fill_(float(r + 1))
        mgr.staged["verify_swa_scale"][r].fill_(120 + r)
        mgr.staged["verify_carry"][r].fill_(float(r + 10))
    assert mgr.commit(4) == 4
    for r in range(4):
        assert int(mgr.state["swa_scale"][r, 0].item()) == 120 + r
    assert float(mgr.state["carry"][0, 0].item()) == 13.0

    # Chunk 2: partial prefill tail of 3 tokens (accepted = 3)
    mgr.prepare_step(4)
    for r in range(4):
        mgr.staged["verify_swa_scale"][r].fill_(130 + r)
        mgr.staged["verify_carry"][r].fill_(float(r + 20))
    assert mgr.commit(3) == 7
    assert int(mgr.state["swa_scale"][6, 0].item()) == 132
    assert int(mgr.state["swa_scale"][7, 0].item()) == 127  # uncommitted slot untouched
    assert float(mgr.state["carry"][0, 0].item()) == 22.0

    # Decode step: accepted = 1 at prefix = 7
    mgr.prepare_step(7)
    mgr.staged["verify_swa_scale"][0].fill_(145)
    mgr.staged["verify_carry"][0].fill_(99.0)
    assert mgr.commit(1) == 8
    assert int(mgr.state["swa_scale"][7, 0].item()) == 145
    assert float(mgr.state["carry"][0, 0].item()) == 99.0


def test_openai_server_endpoints_and_sse_streaming() -> None:
    cfg = EngineConfig(mock_engine=True, strict_aot=True, rows=4, model_id="deepseek-v4.1-flash")
    engine = MockDSV41Engine(cfg)

    formatted = format_deepseek_chat_prompt(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "How are you?"},
        ]
    )
    assert "Be brief." in formatted
    assert "<｜User｜>Hi" in formatted
    assert "<｜Assistant｜></think>Hello<｜end▁of▁sentence｜>" in formatted
    assert formatted.endswith("<｜Assistant｜></think>")

    with create_test_client(engine) as client:
        # 1. GET /health
        r = client.get("/health")
        assert r.status_code == 200
        h = r.json()
        assert h["status"] == "ok"
        assert h["ready"] is True
        assert h["world_size"] == 4
        assert h["strict_aot"] is True
        assert h["aot_models"] == 250
        assert h["model"] == "deepseek-v4.1-flash"
        assert isinstance(h["uptime_s"], (int, float))

        # 2. GET /v1/models
        r = client.get("/v1/models")
        assert r.status_code == 200
        m = r.json()
        assert m["object"] == "list"
        assert m["data"][0]["id"] == "deepseek-v4.1-flash"

        # 3. POST /v1/completions (non-streaming)
        r = client.post(
            "/v1/completions",
            json={"model": "deepseek-v4.1-flash", "prompt": "Hello world", "max_tokens": 8, "temperature": 0.0},
        )
        assert r.status_code == 200
        c = r.json()
        assert c["object"] == "text_completion"
        assert len(c["choices"][0]["text"]) > 0
        assert c["usage"]["completion_tokens"] == 8

        # 4. POST /v1/completions (SSE streaming)
        with client.stream(
            "POST",
            "/v1/completions",
            json={"model": "deepseek-v4.1-flash", "prompt": "Stream test", "max_tokens": 6, "stream": True},
        ) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln]
        data_lines = [ln for ln in lines if ln.startswith("data:")]
        assert data_lines[-1].strip() == "data: [DONE]"
        chunks = [json.loads(ln[len("data:") :].strip()) for ln in data_lines[:-1]]
        assert len(chunks) == 6
        assert "".join(ch["choices"][0]["text"] for ch in chunks) != ""

        # 5. POST /v1/chat/completions (non-streaming)
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-v4.1-flash",
                "messages": [{"role": "user", "content": "Explain AX8860"}],
                "max_tokens": 10,
                "stream": False,
            },
        )
        assert r.status_code == 200
        chat = r.json()
        assert chat["object"] == "chat.completion"
        assert chat["choices"][0]["message"]["role"] == "assistant"
        assert len(chat["choices"][0]["message"]["content"]) > 0
        assert chat["usage"]["completion_tokens"] == 10

        # 6. POST /v1/chat/completions (SSE streaming)
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "deepseek-v4.1-flash",
                "messages": [{"role": "user", "content": "Stream chat"}],
                "max_tokens": 5,
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            chat_lines = [ln for ln in resp.iter_lines() if ln and ln.startswith("data:")]
        assert chat_lines[-1].strip() == "data: [DONE]"
        chat_chunks = [json.loads(ln[len("data:") :].strip()) for ln in chat_lines[:-1]]
        assert chat_chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        streamed_content = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chat_chunks)
        assert len(streamed_content) > 0

        # 7. GET /metrics
        r = client.get("/metrics")
        assert r.status_code == 200
        met = r.json()
        assert met["total_requests"] == 4
        assert met["total_prompt_tokens"] >= 4
        assert met["total_completion_tokens"] == 8 + 6 + 10 + 5
        assert met["active_bucket"] == 4
        assert met["loaded_weights_s"] >= 0.0

    engine.shutdown()
    assert engine.ready is False


def test_deploy_bundle_sanitization_and_shell_syntax() -> None:
    assert DEPLOY_DIR.is_dir(), f"Deploy directory missing: {DEPLOY_DIR}"

    # Build forbidden hygiene patterns without embedding literal host paths in test source
    forbidden_patterns = [
        re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
        re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
        re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
        re.compile(r"/" + r"data/"),
        re.compile(r"/" + r"data2/"),
        re.compile(r"/" + r"mnt/" + r"ssd"),
        re.compile(r"/" + r"Users/[A-Za-z0-9._-]+"),
        re.compile(r"/" + r"home/[A-Za-z0-9._-]+"),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
    ]

    files = sorted(p for p in DEPLOY_DIR.iterdir() if p.is_file() and not p.name.endswith(".pyc"))
    expected_names = {
        "__init__.py",
        "audit_code_format.sh",
        "dsv41_4chip_engine.py",
        "dsv41_openai_server.py",
        "preflight_check.sh",
        "start_server.sh",
        "stop_server.sh",
        "smoke_test_deploy.py",
        "README.md",
    }
    assert expected_names.issubset({p.name for p in files}), f"Missing deploy files: {expected_names - {p.name for p in files}}"

    violations: list[str] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            match = pat.search(content)
            if match is not None:
                violations.append(f"{path.name}: matched `{match.group(0)}`")
        if path.suffix == ".sh":
            first_line = content.splitlines()[0] if content else ""
            shell_bin = "bash" if "bash" in first_line else "sh"
            proc = subprocess.run([shell_bin, "-n", str(path)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"{shell_bin} -n failed for {path.name}: {proc.stderr}"

    assert not violations, f"Sanitization violations found: {violations}"
