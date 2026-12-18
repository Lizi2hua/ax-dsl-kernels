"""Ahead-of-Time (AOT) Bucket Dispatcher, Manifest Registry, and Strict-AOT Guard
for DeepSeek-V4.1-Flash on AX8860.

Eliminates online compilation latency (30-90s/kernel) for arbitrary user prompt lengths,
dynamic concurrency levels, and growing KV histories by combining:
  1. Fixed-shape bucket dispatch (Decode T in {4, 8, 16, 32}; Prefill chunks + tail buckets)
     with runtime `valid` / `valid_pages` masks.
  2. Deterministic `manifest.json` mapping logical kernel descriptors to precompiled
     `.compiled.axmodel` files (usable directly by pure C++ engines via axclrtEngineLoadFromFile).
  3. `enforce_strict_aot(...)` fail-fast guard that raises `StrictAOTCacheMissError` if any
     kernel misses the precompiled cache instead of silently triggering online compilation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import torch

DECODE_BUCKETS: tuple[int, ...] = (4, 8, 16, 32)
PREFILL_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
KV_CAPACITY_BUCKETS: tuple[int, ...] = (4096, 16384, 65536, 131072, 262144)


class StrictAOTCacheMissError(RuntimeError):
    """Raised when strict AOT mode encounters a missing precompiled `.compiled.axmodel`."""


def select_decode_bucket(active_tokens: int, buckets: tuple[int, ...] = DECODE_BUCKETS) -> int:
    """Select the smallest precompiled Decode token bucket >= `active_tokens`."""
    if active_tokens <= 0:
        raise ValueError(f"active_tokens must be positive, got {active_tokens}")
    for b in sorted(buckets):
        if active_tokens <= b:
            return b
    raise ValueError(f"active_tokens={active_tokens} exceeds max decode bucket {max(buckets)}")


def plan_prefill_chunks(
    prompt_len: int,
    *,
    main_chunk: int = 256,
    tail_buckets: tuple[int, ...] = PREFILL_BUCKETS,
) -> list[tuple[int, int]]:
    """Decompose an arbitrary prompt length into fixed precompiled `(bucket_rows, valid_rows)` steps.

    Example:
        prompt_len=530 -> [(256, 256), (256, 256), (32, 18)]
    """
    if prompt_len <= 0:
        raise ValueError(f"prompt_len must be positive, got {prompt_len}")
    plan: list[tuple[int, int]] = []
    full_chunks, rem = divmod(prompt_len, main_chunk)
    for _ in range(full_chunks):
        plan.append((main_chunk, main_chunk))
    if rem > 0:
        bucket = select_decode_bucket(rem, buckets=tail_buckets)
        plan.append((bucket, rem))
    return plan


def select_kv_capacity(seq_len: int, capacities: tuple[int, ...] = KV_CAPACITY_BUCKETS) -> int:
    """Select the smallest fixed KV pool capacity >= `seq_len` (zero shape churn per token)."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    for cap in sorted(capacities):
        if seq_len <= cap:
            return cap
    raise ValueError(f"seq_len={seq_len} exceeds max KV capacity bucket {max(capacities)}")


def build_valid_mask(bucket_rows: int, valid_rows: int, device: str | torch.device | None = None) -> torch.Tensor:
    """Create a `uint8[bucket_rows]` mask (1 for live rows, 0 for padded rows)."""
    if not (0 <= valid_rows <= bucket_rows):
        raise ValueError(f"valid_rows={valid_rows} must be within [0, {bucket_rows}]")
    mask = torch.zeros((bucket_rows,), dtype=torch.uint8)
    if valid_rows > 0:
        mask[:valid_rows] = 1
    return mask.to(device) if device is not None else mask


def build_valid_pages_tensor(
    seq_len: int,
    *,
    page_size: int = 64,
    rows: int = 1,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Create an `int32[rows]` tensor holding active page count `ceil(seq_len / page_size)`."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    n_valid = (seq_len + page_size - 1) // page_size
    t = torch.full((rows,), n_valid, dtype=torch.int32)
    return t.to(device) if device is not None else t


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AOTManifest:
    """Deterministic registry mapping logical kernel keys to precompiled `.compiled.axmodel` artifacts."""

    SCHEMA_VERSION = 1

    def __init__(self, entries: dict[str, dict] | None = None, metadata: dict | None = None) -> None:
        self.entries: dict[str, dict] = dict(entries or {})
        self.metadata: dict = dict(metadata or {})

    @staticmethod
    def make_key(
        kernel: str,
        *,
        precision: str,
        rows: int,
        mode: str = "",
        context_len: int = 0,
        n_hot: int = 0,
        c2f: bool = False,
        valid_pages_mask: bool = False,
        slab: int = 0,
    ) -> str:
        parts = [f"k={kernel}", f"prec={precision}", f"T={rows}"]
        if mode:
            parts.append(f"mode={mode}")
        if context_len > 0:
            parts.append(f"ctx={context_len}")
        if n_hot > 0:
            parts.append(f"hot={n_hot}")
        if c2f:
            parts.append("c2f=1")
        if valid_pages_mask:
            parts.append("vpmask=1")
        if slab > 0:
            parts.append(f"slab={slab}")
        return "|".join(parts)

    def record(self, logical_key: str, axmodel_path: Path, *, cache_key: str = "") -> dict:
        if not axmodel_path.is_file():
            raise FileNotFoundError(f"Precompiled axmodel missing: {axmodel_path}")
        entry = {
            "filename": axmodel_path.name,
            "cache_key": cache_key,
            "size_bytes": axmodel_path.stat().st_size,
            "sha256": _sha256_file(axmodel_path),
        }
        self.entries[logical_key] = entry
        return entry

    def lookup(self, logical_key: str, cache_dir: Path) -> Path:
        if logical_key not in self.entries:
            raise StrictAOTCacheMissError(f"Logical key missing from AOT manifest: {logical_key}")
        path = cache_dir / self.entries[logical_key]["filename"]
        if not path.is_file():
            raise StrictAOTCacheMissError(f"Manifest artifact missing on disk: {path} (key={logical_key})")
        return path

    def allowed_filenames(self) -> set[str]:
        return {e["filename"] for e in self.entries.values()}

    def verify_all_present(self, cache_dir: Path, *, check_sha256: bool = False) -> list[str]:
        missing: list[str] = []
        for k, e in self.entries.items():
            p = cache_dir / e["filename"]
            fname = e["filename"]
            if not p.is_file():
                missing.append(f"{k} -> {fname} (missing)")
            elif check_sha256 and _sha256_file(p) != e["sha256"]:
                missing.append(f"{k} -> {fname} (sha256 mismatch)")
        return missing

    def save(self, path: Path) -> None:
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "metadata": self.metadata,
            "count": len(self.entries),
            "entries": self.entries,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AOTManifest":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(entries=data.get("entries", {}), metadata=data.get("metadata", {}))


def enforce_strict_aot(
    builder_fn,
    *,
    allowed_filenames: Iterable[str] | None = None,
) -> object:
    """Attach a fail-fast strict-AOT guard to an `ax.builder` kernel wrapper.

    Guarantees ZERO online compilation at runtime: if a cache miss occurs and `_compile_graph`
    would be invoked, immediately raises `StrictAOTCacheMissError` with the expected cache path.
    """
    if getattr(builder_fn, "_strict_aot_guarded", False):
        return builder_fn

    allowed = set(allowed_filenames) if allowed_filenames is not None else None
    kernel_name = getattr(getattr(builder_fn, "func", None), "__name__", str(builder_fn))

    def _forbid_compile(*_args, **_kwargs):
        cache_key = getattr(builder_fn, "_cache_key", "<unknown>")
        expected = (
            str(builder_fn._cache_file_path(cache_key))
            if hasattr(builder_fn, "_cache_file_path") and cache_key != "<unknown>"
            else "<unknown>"
        )
        raise StrictAOTCacheMissError(
            f"Strict AOT violation: online compilation forbidden for kernel `{kernel_name}` "
            f"(cache_key={cache_key}, expected={expected}). Precompile offline first."
        )

    builder_fn._compile_graph = _forbid_compile

    if allowed is not None and hasattr(builder_fn, "_load_axmodel"):
        orig_load = builder_fn._load_axmodel

        def _checked_load(model_path, io, device, *, execute):
            fname = Path(model_path).name
            if fname not in allowed:
                raise StrictAOTCacheMissError(
                    f"Strict AOT manifest violation: `{fname}` for kernel `{kernel_name}` "
                    "is not listed in the approved AOT manifest."
                )
            return orig_load(model_path, io, device, execute=execute)

        builder_fn._load_axmodel = _checked_load

    builder_fn._strict_aot_guarded = True
    return builder_fn
