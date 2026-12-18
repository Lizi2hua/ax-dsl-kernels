"""CPU unit tests for MultiStepKVSchedule, Prefix KV Cache, DSpark prefill skip, and server robustness.

Runs 100% on CPU (zero NPU workloads). Covers:
  1. `MultiStepKVSchedule` across prompt lengths 1..4094 (odd/even, tri-bucket transitions, EOF clamping).
  2. Exact Prefix KV Cache invariants (`P_even`, SWA ring-256 non-overwrite `< 128`, monotonic
     `last_written_max_pos`, mid-prompt edit, `DSV41_PREFIX_CACHE=0` fallback, DSpark `mtp_win_val`
     invalidation range).
  3. Out-of-window DSpark prefill chunk skip boundary (`128`) and ring-buffer bit-equivalence.
  4. End-to-end `DSV41FourChipEngine` RPC trace with fake worker pipes (RESET vs PARTIAL_RESET,
     skipped `COMMIT_AND_DRAFT`, client mid-stream abort safety).
  5. `MockDSV41Engine` + OpenAI HTTP/SSE streaming (multi-byte CJK + 4-byte Emoji U+FFFD holdback,
     `max_tokens=1/16/4096/null/999999`, stop sequences, empty/1-char prompt, malformed OpenAI
     requests returning clean 4xx without crashing on both FastAPI and stdlib HTTP backends).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.deepseek_v4_1_flash.deploy.dsv41_4chip_engine import (
    DSPARK_WINDOW_SIZE,
    SWA_RING_SIZE,
    SWA_WINDOW_SIZE,
    DSV41FourChipEngine,
    EngineConfig,
    IncrementalTextDecoder,
    MockDSV41Engine,
    MultiStepKVSchedule,
    PrefixKVCacheState,
    TokenizerAdapter,
    should_update_dspark_prefill_chunk,
)
from models.deepseek_v4_1_flash.deploy.dsv41_openai_server import (
    _FallbackTestClient,
    create_test_client,
)

PROMPT_LENGTHS = (
    1,
    2,
    3,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    32,
    33,
    64,
    127,
    128,
    129,
    511,
    512,
    513,
    1024,
    4094,
)


# ---------------------------------------------------------------------------
# 1. MultiStepKVSchedule: All Prompt Lengths, Tri-Bucket Transitions & EOF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_multistep_schedule_prompt_lengths_and_transitions(prompt_len: int) -> None:
    context_len = 4096
    buckets = (8, 16, 32)
    sched = MultiStepKVSchedule(rows=32, buckets=buckets, context_len=context_len)
    prompt_ids = [100 + (i % 997) for i in range(prompt_len)]

    plans = sched.plan_prefill(prompt_ids)
    assert plans, "plan_prefill must return at least one plan"
    assert sum(p.valid_count for p in plans) == prompt_len

    expected_prefix = 0
    for pi, plan in enumerate(plans):
        assert plan.prefix == expected_prefix
        assert plan.prefix % 2 == 0, f"prefix must stay even: {plan.prefix}"
        assert plan.bucket_rows in buckets
        assert len(plan.token_ids) == plan.bucket_rows
        assert 1 <= plan.valid_count <= plan.bucket_rows
        assert plan.read_row == plan.valid_count - 1
        assert plan.commit_advance == (plan.valid_count // 2) * 2
        assert plan.prefix + plan.bucket_rows <= context_len
        assert plan.token_ids[: plan.valid_count] == prompt_ids[expected_prefix : expected_prefix + plan.valid_count]
        # Verify tightest bucket selection on the final chunk
        if pi == len(plans) - 1:
            if plan.valid_count <= 8:
                assert plan.bucket_rows == 8
            elif plan.valid_count <= 16:
                assert plan.bucket_rows == 16
            else:
                assert plan.bucket_rows == 32
        else:
            assert plan.valid_count == 32
            assert plan.bucket_rows == 32
        expected_prefix += plan.valid_count

    sched.apply_prefill_final(plans[-1], next_token=777)
    assert sched.base % 2 == 0
    assert sched.base == (prompt_len // 2) * 2
    assert len(sched.tail) == (1 if prompt_len % 2 == 0 else 2)

    if prompt_len == 4094:
        assert sched.base == 4094
        assert sched.can_decode_step() is False
        return

    assert sched.can_decode_step() is True
    # Verify 6 autoregressive decode steps advance positions monotonically and stay even-aligned
    decode_positions: list[int] = []
    for step in range(6):
        if not sched.can_decode_step():
            break
        dplan = sched.next_decode_plan()
        assert dplan.prefix % 2 == 0
        assert dplan.bucket_rows == 8
        assert dplan.prefix + dplan.bucket_rows <= context_len
        decode_positions.append(dplan.prefix + dplan.read_row)
        sched.apply_decode_step(dplan, next_token=800 + step)
        assert sched.base % 2 == 0
    assert decode_positions == [prompt_len + i for i in range(len(decode_positions))]


def test_multistep_schedule_verify_steps_and_near_eof_clamping() -> None:
    sched = MultiStepKVSchedule(rows=32, buckets=(8, 16, 32), context_len=4096)

    # Start near EOF via start_prefix=4070 with 24 suffix tokens -> must step down T=16 then T=8
    suffix = list(range(10, 34))
    plans = sched.plan_prefill(suffix, start_prefix=4070)
    assert [(p.prefix, p.valid_count, p.bucket_rows) for p in plans] == [
        (4070, 16, 16),
        (4086, 8, 8),
    ]
    assert all(p.prefix + p.bucket_rows <= 4096 for p in plans)
    sched.apply_prefill_final(plans[-1], next_token=99)
    assert sched.base == 4094
    assert sched.can_decode_step() is False

    # Verify speculative step bucket step-down near EOF (base=4084 -> T=16 doesn't fit, T=8 fits)
    sched.reset(base=4084)
    sched.tail = [11, 12]
    vplan, anchor_row, max_avail = sched.plan_verify_step([21, 22, 23, 24, 25, 26, 27, 28])
    assert vplan.bucket_rows == 8
    assert vplan.prefix + vplan.bucket_rows <= 4096
    assert anchor_row == 1
    assert max_avail == 6
    sched.apply_verify_step([21, 22, 23], bonus_token=24)
    # committed = [11, 12, 21, 22, 23] (5 tokens) -> commit=4, base=4088, tail=[23, 24]
    assert sched.base == 4088
    assert sched.tail == [23, 24]
    assert sched.can_decode_step() is True

    # Next step at base=4088 with 2 drafts -> commits to 4092 -> cannot fit 8 anymore
    sched.apply_verify_step([25, 26], bonus_token=27)
    assert sched.base == 4092
    assert sched.can_decode_step() is False

    # Reject odd start_prefix or overflow
    with pytest.raises(ValueError):
        sched.plan_prefill([1, 2], start_prefix=3)
    with pytest.raises(ValueError):
        sched.plan_prefill([1] * 4096)


# ---------------------------------------------------------------------------
# 2. Exact Prefix KV Cache Reuse Invariants & SWA Ring Safety
# ---------------------------------------------------------------------------


def test_prefix_kv_cache_hit_miss_and_swa_ring_boundary() -> None:
    cache = PrefixKVCacheState()
    turn1_prompt = list(range(100, 140))  # 40 tokens (even)

    # Cold start -> MISS
    m0 = cache.match(turn1_prompt, enabled=True)
    assert not m0.hit and m0.prefix_len == 0

    # Commit Turn 1: 40 prompt tokens + 10 generated tokens committed (base=50),
    # with rejected drafts writing swa up to pos 57 (50 + 8 - 1), mtp committed to 52.
    cache.record_committed_tokens(0, turn1_prompt + list(range(500, 510)))
    cache.record_step_write(50, 8)
    cache.record_mtp_commit(52)
    assert cache.last_written_max_pos == 57

    # Case A: Multi-turn append matching all 50 cached tokens -> exact HIT at P_even=50
    turn2_append = turn1_prompt + list(range(500, 510)) + [901, 902, 903]
    m1 = cache.match(turn2_append, enabled=True)
    assert m1.hit is True
    assert m1.prefix_len == 50
    assert m1.invalidate_mtp_lo == 50 and m1.invalidate_mtp_hi == 52

    # Case B: Exact same prompt repeated (len=50) -> P_even=48 (must leave >= 1 suffix token!)
    m_same = cache.match(turn1_prompt + list(range(500, 510)), enabled=True)
    assert m_same.hit is True
    assert m_same.prefix_len == 48
    assert m_same.prefix_len <= 50 - 1

    # Case C: Mid-prompt edit at index 25 -> LCP=25, P_even=24, last_written_max_pos - 24 = 33 < 128 -> HIT
    edited = list(turn1_prompt)
    edited[25] = 99999
    m_edit_near = cache.match(edited, enabled=True)
    assert m_edit_near.hit is True
    assert m_edit_near.prefix_len == 24
    assert m_edit_near.invalidate_mtp_lo == 24 and m_edit_near.invalidate_mtp_hi == 52

    # Case D: Exact SWA ring wrap boundary: last_written_max_pos - P_even == 127 (HIT) vs == 128 (MISS!)
    cache.reset_all()
    base_tokens = list(range(1000, 1300))  # 300 tokens
    cache.record_committed_tokens(0, base_tokens)
    cache.record_mtp_commit(300)

    # Set last_written_max_pos = 200 + 127 = 327 -> P_even=200 has diff=127 < 128 -> SAFE HIT
    cache.last_written_max_pos = 327
    p_boundary = base_tokens[:200] + [88888, 88889]
    m_127 = cache.match(p_boundary, enabled=True)
    assert m_127.hit is True and m_127.prefix_len == 200
    # Verify mathematically no slot in [P_even-127 .. P_even-1] % 256 collides with [P_even .. 327] % 256
    needed_slots = {pos % SWA_RING_SIZE for pos in range(200 - (SWA_WINDOW_SIZE - 1), 200)}
    written_after = {pos % SWA_RING_SIZE for pos in range(200, 328)}
    assert needed_slots.isdisjoint(written_after)

    # Set last_written_max_pos = 200 + 128 = 328 -> diff=128 >= 128 -> SAFE MISS (forces full RESET!)
    cache.last_written_max_pos = 328
    m_128 = cache.match(p_boundary, enabled=True)
    assert m_128.hit is False and m_128.prefix_len == 0

    # Case E: Chained multi-turn hits must NEVER shrink last_written_max_pos
    cache.reset_all()
    cache.record_committed_tokens(0, list(range(2000, 2300)))
    cache.last_written_max_pos = 310
    cache.record_mtp_commit(300)
    # Turn 2 hits at P_even=250 (310 - 250 = 60 < 128)
    t2_prompt = list(range(2000, 2250)) + [7001, 7002]
    m_t2 = cache.match(t2_prompt, enabled=True)
    assert m_t2.hit is True and m_t2.prefix_len == 250
    cache.apply_hit(250)
    assert cache.last_written_max_pos == 310  # monotonic!
    cache.record_step_write(250, 8)
    cache.record_committed_tokens(250, [7001, 7002])
    # Turn 3 tries to rewind further back to P_even=180 -> 310 - 180 = 130 >= 128 -> SAFE MISS!
    t3_prompt = list(range(2000, 2180)) + [7099, 7100]
    m_t3 = cache.match(t3_prompt, enabled=True)
    assert m_t3.hit is False and m_t3.prefix_len == 0

    # Case F: Toggle DSV41_PREFIX_CACHE=0 (enabled=False) ALWAYS forces full RESET
    m_off = cache.match(t2_prompt, enabled=False)
    assert m_off.hit is False and m_off.prefix_len == 0


# ---------------------------------------------------------------------------
# 3. Out-of-Window DSpark Prefill Skip Boundary (128)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prompt_len", (32, 127, 128, 129, 160, 256, 512, 1024))
def test_dspark_prefill_skip_window_equivalence(prompt_len: int) -> None:
    sched = MultiStepKVSchedule(rows=32, buckets=(8, 16, 32), context_len=4096)
    prompt_ids = [1000 + i for i in range(prompt_len)]
    plans = sched.plan_prefill(prompt_ids)

    # Simulate exact 128-slot ring buffer with skip_stale=False vs skip_stale=True
    def _simulate_ring(skip_stale: bool) -> tuple[list[int], list[int], int]:
        ring_tok = [-1] * DSPARK_WINDOW_SIZE
        ring_val = [0] * DSPARK_WINDOW_SIZE
        calls = 0
        for pi, plan in enumerate(plans):
            is_last = pi == len(plans) - 1
            if is_last or should_update_dspark_prefill_chunk(plan, prompt_len, skip_stale=skip_stale):
                calls += 1
                for i in range(plan.valid_count):
                    pos = plan.prefix + i
                    slot = pos % DSPARK_WINDOW_SIZE
                    ring_tok[slot] = plan.token_ids[i]
                    ring_val[slot] = 1
        return ring_tok, ring_val, calls

    ref_tok, ref_val, ref_calls = _simulate_ring(skip_stale=False)
    opt_tok, opt_val, opt_calls = _simulate_ring(skip_stale=True)

    # Final 128-slot DSpark ring buffer MUST be 100% bit-identical!
    assert opt_tok == ref_tok, f"Ring buffer diverged at prompt_len={prompt_len}"
    assert opt_val == ref_val, f"Ring valid flags diverged at prompt_len={prompt_len}"
    assert ref_calls == len(plans)
    if prompt_len <= DSPARK_WINDOW_SIZE:
        assert opt_calls == ref_calls
    elif prompt_len >= 160:
        assert opt_calls < ref_calls, f"Expected stale chunks skipped for prompt_len={prompt_len}"
        assert opt_calls <= 5  # At most ceil(128 / 32) + 1 chunks cover the final 128 tokens


# ---------------------------------------------------------------------------
# 4. End-to-End DSV41FourChipEngine Coordinator RPC Simulation (Zero NPU)
# ---------------------------------------------------------------------------


class _FakeWorkerConn:
    """In-memory mock worker pipe that records all RPCs and emits deterministic argmax winners."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.ops: list[tuple[Any, ...]] = []
        self._pending: dict[str, Any] | None = None

    def send(self, msg: tuple[Any, ...]) -> None:
        self.ops.append(msg)
        op = msg[0]
        if op in ("RESET", "PARTIAL_RESET", "SHUTDOWN"):
            self._pending = {"ok": True}
        elif op == "STEP":
            _, token_ids, prefix, _valid_count, bucket_rows = msg[:5]
            tail_mask = int(msg[5]) if len(msg) > 5 else 3
            need_lmh = (tail_mask & 1) != 0
            if need_lmh:
                vals = np.full((bucket_rows, 4), -10.0, dtype=np.float32)
                ids = np.zeros((bucket_rows, 4), dtype=np.int32)
                if self.rank == 0:
                    for r in range(bucket_rows):
                        # Deterministic next token derived from (prefix + r) in printable ASCII range
                        next_tid = 16 + ord("a") + ((prefix + r) % 26)
                        vals[r, 0] = 5.0
                        ids[r, 0] = next_tid
            else:
                vals = None
                ids = None
            self._pending = {"ok": True, "local_max_val": vals, "local_argmax": ids}
        elif op == "COMMIT_AND_DRAFT":
            _, _row_start, _accept_count, _accept_start_pos, anchor_tok, _anchor_pos, do_draft = msg
            if do_draft and self.rank == 0:
                # Draft 5 tokens: first 2 match pattern, next 3 mismatch to exercise rejected drafts
                self._pending = {"ok": True, "drafts": [anchor_tok, anchor_tok + 1, 99, 98, 97]}
            else:
                self._pending = {"ok": True}
        else:
            raise AssertionError(f"Unexpected worker op: {op}")

    def recv(self) -> dict[str, Any]:
        assert self._pending is not None
        out = self._pending
        self._pending = None
        return out

    def poll(self, _timeout: float = 0.0) -> bool:
        return False

    def close(self) -> None:
        return


def _make_fake_4chip_engine(
    *,
    prefix_cache: bool = True,
    skip_stale_dspark_prefill: bool = True,
    enable_dspark: bool = True,
) -> tuple[DSV41FourChipEngine, list[_FakeWorkerConn]]:
    cfg = EngineConfig(
        rows=32,
        buckets=(8, 16, 32),
        context_len=4096,
        enable_dspark=enable_dspark,
        prefix_cache=prefix_cache,
        skip_stale_dspark_prefill=skip_stale_dspark_prefill,
    )
    eng = object.__new__(DSV41FourChipEngine)
    eng.config = cfg
    eng.start_time = 0.0
    eng.loaded_weights_s = 0.0
    eng.aot_models = 54
    eng.ready = True
    eng.dspark_verify_steps = 0
    eng.dspark_emitted_tokens = 0
    eng._prefix_cache = PrefixKVCacheState()
    eng.tokenizer = TokenizerAdapter(None)
    eng._temp_dir_obj = None
    eng._schedule = MultiStepKVSchedule(rows=cfg.rows, buckets=cfg.buckets, context_len=cfg.context_len)
    eng._procs = []
    conns = [_FakeWorkerConn(r) for r in range(4)]
    eng._conns = conns
    eng._closed = False
    return eng, conns


def test_four_chip_engine_prefix_cache_and_dspark_skip_rpcs() -> None:
    # 1. Multi-turn prefix HIT + out-of-window DSpark prefill skip
    eng, conns = _make_fake_4chip_engine(prefix_cache=True, skip_stale_dspark_prefill=True, enable_dspark=True)
    long_p1 = "A" * 260  # 261 tokens with BOS -> 9 prefill chunks (8*32 + 5)
    r1 = eng.generate(long_p1, max_new_tokens=6)
    assert r1.completion_tokens == 6
    assert len(eng._prefix_cache.cached_tokens) == eng._schedule.base
    r0_ops = [m[0] for m in conns[0].ops]
    assert r0_ops[0] == "RESET"
    # Out-of-window prefill skip should skip early COMMIT_AND_DRAFT calls (prompt=261 -> 4 early chunks skipped)
    prefill_commits = [m for m in conns[0].ops if m[0] == "COMMIT_AND_DRAFT" and m[6] is False]
    assert len(prefill_commits) == 4  # chunks ending at 160, 192, 224, 256 > (261 - 128 = 133)

    # Turn 2: extend Turn 1 prompt + generated text -> MUST hit Prefix KV Cache (PARTIAL_RESET!)
    conns[0].ops.clear()
    turn2_prompt = long_p1 + r1.text + " next question"
    r2 = eng.generate(turn2_prompt, max_new_tokens=4)
    assert r2.completion_tokens == 4
    assert len(eng._prefix_cache.cached_tokens) == eng._schedule.base
    r0_ops_t2 = [m[0] for m in conns[0].ops]
    assert r0_ops_t2[0] == "PARTIAL_RESET"
    assert "RESET" not in r0_ops_t2
    first_step_t2 = next(m for m in conns[0].ops if m[0] == "STEP")
    assert first_step_t2[2] >= 260 and first_step_t2[2] % 2 == 0
    assert eng.prefix_cache_stats["hits"] == 1
    assert eng.prefix_cache_stats["reused_tokens"] >= 260

    # Turn 3: unrelated prompt -> MUST trigger full RESET
    conns[0].ops.clear()
    eng.generate("Completely different topic!", max_new_tokens=3)
    assert conns[0].ops[0][0] == "RESET"

    # Turn 4: early client abort (GeneratorExit) preserves exact cached_tokens == schedule.base invariant
    conns[0].ops.clear()
    gen = eng.stream_generate("Completely different topic! Follow up.", max_new_tokens=20)
    first_chunk = next(gen)
    assert first_chunk.token_id >= 0
    gen.close()
    assert len(eng._prefix_cache.cached_tokens) == eng._schedule.base

    # 2. Fallback toggle DSV41_PREFIX_CACHE=0 + DSV41_SKIP_STALE_DSPARK_PREFILL=0
    eng_off, conns_off = _make_fake_4chip_engine(
        prefix_cache=False, skip_stale_dspark_prefill=False, enable_dspark=True
    )
    eng_off.generate(long_p1, max_new_tokens=2)
    prefill_commits_off = [m for m in conns_off[0].ops if m[0] == "COMMIT_AND_DRAFT" and m[6] is False]
    assert len(prefill_commits_off) == 8  # ALL 8 non-final prefill chunks committed when skip=0
    conns_off[0].ops.clear()
    eng_off.generate(long_p1 + " more", max_new_tokens=2)
    assert conns_off[0].ops[0][0] == "RESET"
    assert eng_off.prefix_cache_stats["hits"] == 0


# ---------------------------------------------------------------------------
# 5. MockEngine End-to-End Streaming: UTF-8 CJK/Emoji Holdback, Edge Cases & 4xx
# ---------------------------------------------------------------------------


def test_incremental_utf8_cjk_and_emoji_holdback() -> None:
    tok = TokenizerAdapter(None)
    sample_text = "你好世界！DeepSeek-V4.1 🚀🎉🔥 测试完成"
    # Encode into 1-byte-per-token IDs so every 3-byte CJK and 4-byte Emoji splits across 3-4 tokens!
    byte_token_ids = tok.encode(sample_text, add_bos=False)
    assert len(byte_token_ids) > len(sample_text)

    dec = IncrementalTextDecoder(tok)
    pieces: list[str] = []
    for tid in byte_token_ids:
        delta, reason = dec.push(tid)
        assert reason is None
        assert "\ufffd" not in delta, f"Emitted garbled U+FFFD on token {tid}: {delta!r}"
        pieces.append(delta)
    assert "".join(pieces) == sample_text


@pytest.mark.parametrize("use_stdlib_fallback", (False, True))
def test_mock_server_streaming_edge_cases_and_malformed_4xx(use_stdlib_fallback: bool) -> None:
    tok = TokenizerAdapter(None)
    utf8_reply = "你好，AX8860 🚀🔥 完成STOP_HERE trailing"
    utf8_token_ids = tok.encode(utf8_reply, add_bos=False)

    cfg = EngineConfig(mock_engine=True, strict_aot=True, rows=16, model_id="deepseek-v4.1-flash")
    engine = MockDSV41Engine(cfg, mock_token_ids=utf8_token_ids)

    client_cm = _FallbackTestClient(engine) if use_stdlib_fallback else create_test_client(engine)
    with client_cm as client:
        # 1. Multi-byte CJK + 4-byte Emoji SSE streaming with stop sequence: ZERO U+FFFD!
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "deepseek-v4.1-flash",
                "messages": [{"role": "user", "content": "请输出中英文与Emoji"}],
                "max_tokens": 4096,
                "stop": ["STOP_HERE"],
                "stream": True,
            },
        ) as resp:
            assert resp.status_code == 200
            data_lines = [ln for ln in resp.iter_lines() if ln and ln.startswith("data:")]
        assert data_lines[-1].strip() == "data: [DONE]"
        chunks = [json.loads(ln[len("data:") :].strip()) for ln in data_lines[:-1]]
        deltas = [ch["choices"][0].get("delta", {}).get("content", "") for ch in chunks]
        for d in deltas:
            assert "\ufffd" not in d
        assert "".join(deltas) == "你好，AX8860 🚀🔥 完成"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # 2. max_tokens = 1, 16, 4096, null, 999999
        for mt in (1, 16, 4096, None, 999999):
            r = client.post(
                "/v1/completions",
                json={"model": "deepseek-v4.1-flash", "prompt": "hi", "max_tokens": mt},
            )
            assert r.status_code == 200, f"max_tokens={mt} failed: {r.text}"
            body = r.json()
            assert "\ufffd" not in body["choices"][0]["text"]
            if mt == 1:
                assert body["usage"]["completion_tokens"] == 1

        # 3. Empty prompt and 1-char prompt (completions + chat)
        for p in ("", "a"):
            r = client.post("/v1/completions", json={"prompt": p, "max_tokens": 16})
            assert r.status_code == 200
            rc = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": p}], "max_tokens": 16},
            )
            assert rc.status_code == 200

        # 4. Malformed OpenAI requests -> clean 4xx without crashing!
        # 4a. Invalid raw JSON
        r_bad_json = client.post(
            "/v1/completions",
            content=b"{not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert 400 <= r_bad_json.status_code < 500

        # 4b. Non-object JSON body
        for bad_body in (b"[1, 2, 3]", b'"just a string"', b"123"):
            r_bad = client.post(
                "/v1/chat/completions",
                content=bad_body,
                headers={"Content-Type": "application/json"},
            )
            assert 400 <= r_bad.status_code < 500

        # 4c. Schema/parameter errors on /v1/chat/completions
        bad_chat_payloads: list[dict[str, Any]] = [
            {},
            {"messages": []},
            {"messages": "not-a-list"},
            {"messages": ["not-a-dict"]},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": -10},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "sixteen"},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": True},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": "hot"},
            {"messages": [{"role": "user", "content": "hi"}], "stop": 123},
            {"messages": [{"role": "user", "content": "hi"}], "stop": [1, 2]},
            {"messages": [{"role": "user", "content": "hi"}], "stream": "yes"},
        ]
        for payload in bad_chat_payloads:
            r_err = client.post("/v1/chat/completions", json=payload)
            assert 400 <= r_err.status_code < 500, f"Expected 4xx for {payload}, got {r_err.status_code}"

        # 4d. Invalid prompt type on /v1/completions & unknown route 404
        assert 400 <= client.post("/v1/completions", json={"prompt": 12345}).status_code < 500
        assert client.get("/v1/nonexistent").status_code == 404

        # 5. Server MUST remain 100% healthy after all malformed requests
        r_ok = client.post(
            "/v1/completions",
            json={"prompt": "Still alive?", "max_tokens": 16, "stop": ["STOP_HERE"]},
        )
        assert r_ok.status_code == 200
        assert "AX8860" in r_ok.json()["choices"][0]["text"]
