# SPDX-License-Identifier: Apache-2.0
"""Fast GC helpers for AX8860 ARM hosts with large resident Python graphs.

On AX8860 (Python 3.13 + torch/transformers/sglang/axnn), a full gen-2
``gc.collect()`` scans hundreds of thousands of immortal module/type objects
and stalls for ~2.55-2.75 s per call. Freezing resident objects after worker
startup and using gen-0 collection + ``malloc_trim(0)`` reduces each call to
<5 ms while preserving RSS bounds.

Controlled by ``H3_FAST_GC`` (default ``"1"``; set ``"0"`` to restore legacy
full-generation ``gc.collect()`` for A/B ablation).
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os

logger = logging.getLogger(__name__)

_FROZEN = False
_LIBC = None


def fast_gc_enabled() -> bool:
    return os.environ.get("H3_FAST_GC", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _malloc_trim() -> None:
    global _LIBC
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


def freeze_resident_objects() -> bool:
    """Move long-lived imported/initialized objects out of gen-2 GC scans."""
    global _FROZEN
    if _FROZEN or not fast_gc_enabled():
        return False
    gc.collect()
    if hasattr(gc, "freeze"):
        gc.freeze()
        _FROZEN = True
        logger.info(
            "[h3-fast-gc] Froze %d resident objects out of gen-2 GC scans",
            gc.get_freeze_count() if hasattr(gc, "get_freeze_count") else -1,
        )
        return True
    return False


def fast_gc_collect(*, trim_malloc: bool = False) -> int:
    """Run gen-0 GC when ``H3_FAST_GC=1`` (else legacy full ``gc.collect()``)."""
    if fast_gc_enabled():
        collected = gc.collect(0)
    else:
        collected = gc.collect()
    if trim_malloc:
        _malloc_trim()
    return collected
