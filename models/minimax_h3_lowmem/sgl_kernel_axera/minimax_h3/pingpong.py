# SPDX-License-Identifier: Apache-2.0
"""Arena-backed double-buffered (Ping-Pong) async SSD->CMM streamer for DiT blocks.

Form B of the MiniMax-H3 low-memory plan keeps DiT block norms/scales/LoRA
resident inside ``weight_arena`` (~1.9 GiB) and streams the 50 blocks' FP8
codes (~385 MiB each) through two fixed Ping-Pong slots (~0.77 GiB total)
carved from the same ``weight_arena``.

Why this replaces ``LayerwiseOffloadManager`` for staged Form B:
* zero torch caching-allocator large malloc/free during denoising (both slots
  live in the frozen ``weight_arena`` slab);
* a dedicated background I/O thread runs ``FileWeightGroup.read_into(...,
  sync_stream=False)`` into the idle slot while the NPU computes the active
  slot, hiding the ~0.35 s/block SSD read completely behind ~2.9 s (5 s) or
  ~12 s (15 s) of block compute.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
import threading
import time

import torch

logger = logging.getLogger(__name__)


class DitPingPongStreamer:
    """Two-slot Ping-Pong async block streamer inside a ``CmmArena``."""

    def __init__(
        self,
        groups: list,
        block_meta: list[list[tuple[str, str, int, tuple[int, ...]]]],
        arena,
        *,
        sync_fn=None,
    ) -> None:
        """
        Parameters
        ----------
        groups:
            Per-block ``FileWeightGroup`` objects (length = num_blocks).
        block_meta:
            Per-block list of ``(module_attr_path, group_key, offset, shape)``
            describing the four FP8 linear weights inside each block's flat slot.
        arena:
            ``CmmArena`` (weight arena) from which the two Ping-Pong slots are
            carved.
        sync_fn:
            Optional callable executed on the main thread to ensure the NPU has
            finished reading a slot before handing it back to the I/O thread.
            Defaults to ``torch.axera.synchronize`` on axera devices, no-op on
            CPU (for host unit tests).
        """
        if not groups:
            raise ValueError("DitPingPongStreamer requires at least one block group")
        if len(groups) != len(block_meta):
            raise ValueError(f"groups ({len(groups)}) != block_meta ({len(block_meta)})")
        self._groups = list(groups)
        self._block_meta = block_meta
        self._arena = arena
        self._max_size = max(g.size for g in self._groups)
        self._slots = [arena.alloc(self._max_size, align=128) for _ in range(2)]
        self._slot_pas = [
            arena.expected_pa_for(slot) if hasattr(arena, "expected_pa_for") else None for slot in self._slots
        ]
        if sync_fn is not None:
            self._sync_fn = sync_fn
        elif arena.device.type == "axera":
            self._sync_fn = torch.axera.synchronize
        else:
            self._sync_fn = lambda: None

        self._lock = threading.Lock()
        self._stop = False
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

        # Per-step state (re-initialized by start_step).
        self._slot_ready = [threading.Event(), threading.Event()]
        self._slot_free = [threading.Event(), threading.Event()]
        self._slot_block = [-1, -1]
        self._step_active = False

        # Profiling stats across the denoise stage.
        self.total_blocks_streamed = 0
        self.total_wait_s = 0.0
        self.total_io_s = 0.0

    @property
    def slot_bytes(self) -> int:
        return self._max_size * 2

    def start_step(self) -> None:
        """Start background prefetching from block 0 for a new denoise step."""
        self.finish_step()
        self._stop = False
        self._error = None
        self._slot_block = [-1, -1]
        for s in range(2):
            self._slot_ready[s].clear()
            self._slot_free[s].set()
        self._step_active = True
        self._thread = threading.Thread(
            target=self._io_loop,
            name="h3-dit-pingpong-io",
            daemon=True,
        )
        self._thread.start()

    def _io_loop(self) -> None:
        try:
            for block_idx, group in enumerate(self._groups):
                slot_idx = block_idx & 1
                while not self._slot_free[slot_idx].wait(timeout=0.05):
                    if self._stop:
                        return
                if self._stop:
                    return
                self._slot_free[slot_idx].clear()
                dest = self._slots[slot_idx].narrow(0, 0, group.size)
                t0 = time.perf_counter()
                if dest.device.type == "cpu":
                    dest.copy_(group.host)
                else:
                    from .cmm_weights import pingpong_io_threads

                    group.read_into(
                        dest,
                        expected_pa=self._slot_pas[slot_idx],
                        sync_stream=False,
                        threads=pingpong_io_threads(),
                    )
                self.total_io_s += time.perf_counter() - t0
                self.total_blocks_streamed += 1
                self._slot_block[slot_idx] = block_idx
                self._slot_ready[slot_idx].set()
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            self._error = exc
            for ev in self._slot_ready:
                ev.set()

    def _resolve_module(self, block, attr_path: str):
        mod = block
        for part in attr_path.split("."):
            mod = getattr(mod, part)
        return mod

    def _bind_block_slot(self, block_idx: int, block, slot_idx: int) -> None:
        slot = self._slots[slot_idx]
        for entry in self._block_meta[block_idx]:
            if len(entry) == 5:
                attr_path, _key, offset, shape, dtype = entry
                nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
                view = slot.narrow(0, offset, nbytes).view(dtype).view(shape)
            else:
                attr_path, _key, offset, shape = entry
                view = slot.narrow(0, offset, math.prod(shape)).view(shape)
            linear = self._resolve_module(block, attr_path)
            linear._parameters["weight"] = torch.nn.Parameter(view, requires_grad=False)

    def _unbind_block(self, block_idx: int, block) -> None:
        for entry in self._block_meta[block_idx]:
            attr_path = entry[0]
            linear = self._resolve_module(block, attr_path)
            linear._parameters["weight"] = None

    @contextmanager
    def use_block(self, block_idx: int, block):
        """Wait for ``block_idx`` in its Ping-Pong slot, bind views, yield,
        then synchronize compute and release the slot for ``block_idx + 2``."""
        slot_idx = block_idx & 1
        t0 = time.perf_counter()
        self._slot_ready[slot_idx].wait()
        self.total_wait_s += time.perf_counter() - t0
        if self._error is not None:
            raise RuntimeError(f"DiT Ping-Pong I/O thread failed at block {block_idx}") from self._error
        if self._slot_block[slot_idx] != block_idx:
            raise RuntimeError(
                f"DiT Ping-Pong slot {slot_idx} holds block {self._slot_block[slot_idx]}, " f"expected {block_idx}"
            )
        self._slot_ready[slot_idx].clear()
        self._bind_block_slot(block_idx, block, slot_idx)
        try:
            yield
        finally:
            # Ensure the NPU has finished reading this slot before handing it
            # back to the background I/O thread for block_idx + 2.
            self._sync_fn()
            self._unbind_block(block_idx, block)
            self._slot_free[slot_idx].set()

    def finish_step(self, *, timeout: float = 30.0) -> None:
        """Stop the current step's background I/O thread cleanly."""
        if not self._step_active and self._thread is None:
            return
        self._stop = True
        for ev in self._slot_free:
            ev.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise RuntimeError(
                    f"DiT Ping-Pong I/O thread did not terminate within {timeout:.1f}s; "
                    "refusing to release arena slots while background DMA may still be active"
                )
            self._thread = None
        self._step_active = False

    def close(self) -> None:
        self.finish_step()
        self._slots = []
        self._groups = []
