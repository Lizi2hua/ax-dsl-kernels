"""Unit tests for Strict AOT bucket dispatch, manifest verification, and online-compile guard."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from models.deepseek_v4_1_flash.tools.aot_runtime import (
    DECODE_BUCKETS,
    PREFILL_BUCKETS,
    AOTManifest,
    StrictAOTCacheMissError,
    build_valid_mask,
    build_valid_pages_tensor,
    enforce_strict_aot,
    plan_prefill_chunks,
    select_decode_bucket,
    select_kv_capacity,
)


def test_bucket_selection_and_prefill_planning() -> None:
    assert select_decode_bucket(1) == 4
    assert select_decode_bucket(4) == 4
    assert select_decode_bucket(5) == 8
    assert select_decode_bucket(13) == 16
    assert select_decode_bucket(17) == 32
    assert select_decode_bucket(32) == 32

    for prompt_len in (1, 7, 137, 256, 530, 4097, 19800):
        plan = plan_prefill_chunks(prompt_len)
        assert sum(valid for _, valid in plan) == prompt_len
        for bucket, valid in plan:
            assert bucket in PREFILL_BUCKETS
            assert 1 <= valid <= bucket

    assert select_kv_capacity(1) == 4096
    assert select_kv_capacity(4096) == 4096
    assert select_kv_capacity(12345) == 16384
    assert select_kv_capacity(65536) == 65536
    assert select_kv_capacity(200000) == 262144

    m = build_valid_mask(16, 11)
    assert tuple(m.shape) == (16,) and int(m.sum().item()) == 11 and int(m[11:].sum().item()) == 0
    vp = build_valid_pages_tensor(19201, page_size=64, rows=4)
    assert tuple(vp.shape) == (4,) and all(int(x) == 301 for x in vp.tolist())


def test_manifest_and_strict_aot_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        f1 = d / "moe_opt.abc123.compiled.axmodel"
        f1.write_bytes(b"mock-axmodel-payload")

        m = AOTManifest(metadata={"precision": "native", "buckets": list(DECODE_BUCKETS)})
        k1 = AOTManifest.make_key("moe_opt", precision="native", rows=16, n_hot=32)
        m.record(k1, f1, cache_key="abc123")
        mp = d / "manifest.json"
        m.save(mp)

        loaded = AOTManifest.load(mp)
        assert loaded.lookup(k1, d) == f1
        assert loaded.verify_all_present(d, check_sha256=True) == []

        f1.write_bytes(b"corrupted")
        issues = loaded.verify_all_present(d, check_sha256=True)
        assert len(issues) == 1 and "sha256 mismatch" in issues[0]

        class _DummyBuilder:
            _cache_key = "miss_key"
            func = staticmethod(lambda: None)

            def _cache_file_path(self, ck: str) -> Path:
                return d / f"dummy.{ck}.compiled.axmodel"

            def _compile_graph(self) -> None:
                raise AssertionError("should never reach real compile!")

            def _load_axmodel(self, model_path, io, device, *, execute):
                return ("loaded", Path(model_path).name)

        b = _DummyBuilder()
        enforce_strict_aot(b, allowed_filenames=loaded.allowed_filenames())
        try:
            b._compile_graph()
            raise AssertionError("expected StrictAOTCacheMissError")
        except StrictAOTCacheMissError as exc:
            assert "online compilation forbidden" in str(exc)

        assert b._load_axmodel(f1, None, 0, execute=False) == ("loaded", f1.name)
        try:
            b._load_axmodel(d / "unlisted.compiled.axmodel", None, 0, execute=False)
            raise AssertionError("expected StrictAOTCacheMissError for unlisted model")
        except StrictAOTCacheMissError as exc:
            assert "not listed" in str(exc)


if __name__ == "__main__":
    test_bucket_selection_and_prefill_planning()
    test_manifest_and_strict_aot_guard()
    print("ALL AOT_RUNTIME UNIT TESTS PASSED!")
