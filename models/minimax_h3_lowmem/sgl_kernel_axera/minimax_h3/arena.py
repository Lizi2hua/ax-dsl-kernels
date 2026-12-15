# SPDX-License-Identifier: Apache-2.0
"""Bump arenas over frozen CMM slabs for staged MiniMax-H3 serving.

The low-memory SKU (OS 4 GB / CMM 28 GB) cannot keep every module resident,
and the CMM has no compaction: interleaved malloc/free of multi-GiB tensors
leaves segments the torch caching allocator cannot return (measured: 12 of
16 GiB stuck after freeing the TE).  Staged serving therefore freezes the CMM
layout up front -- one slab for weights, one for activations -- and
sub-allocates inside them with a stack-style bump pointer:

* phases run strictly sequentially (concurrency 1), so at any time only one
  phase's allocations are live and a free list would degenerate to a stack;
* ``reset_to(mark)`` rewinds to a phase boundary; allocations never span
  slabs and never fall back to the caching allocator (fail loudly instead);
* a persistent head region (set once after creation) survives every reset;
* slabs are plain ``torch.empty`` tensors, so they are their own segments in
  the caching allocator, cannot be split while referenced, and interior
  views carry exact ``axclrtMemGetDevAddr`` ranges (probed on board), which
  lets ``cmm_weights.read_cmm`` drop file bytes straight into a slice.
"""

from __future__ import annotations

import ctypes
import logging
import os

import torch

_GIB = 1 << 30
_MIB = 1 << 20

logger = logging.getLogger(__name__)


class CmmArena:
    """Stack-style bump allocator over one (or a few) frozen device slabs."""

    def __init__(
        self,
        name: str,
        size_bytes: int,
        *,
        device: str | torch.device = "axera",
        slab_splits=None,
        min_slab_bytes: int = 0,
    ):
        self.name = str(name)
        self.device = torch.device(device)
        if size_bytes <= 0:
            raise ValueError(f"arena {self.name}: size must be positive, got {size_bytes}")
        if min_slab_bytes < 0:
            raise ValueError(f"arena {self.name}: min_slab_bytes must be >= 0, got {min_slab_bytes}")
        if min_slab_bytes > size_bytes:
            raise ValueError(f"arena {self.name}: min_slab_bytes {min_slab_bytes} exceeds size {size_bytes}")
        self.min_slab_bytes = int(min_slab_bytes)
        if slab_splits is None:
            self.slabs = self._allocate_slabs(size_bytes)
        else:
            sizes = [int(n) for n in slab_splits]
            if not sizes or any(n <= 0 for n in sizes):
                raise ValueError(f"arena {self.name}: slab_splits must be positive sizes")
            if sum(sizes) != size_bytes:
                raise ValueError(f"arena {self.name}: slab_splits sum {sum(sizes)} != size {size_bytes}")
            if self.min_slab_bytes and any(n < self.min_slab_bytes for n in sizes):
                raise ValueError(
                    f"arena {self.name}: slab_splits {sizes} violates min_slab_bytes {self.min_slab_bytes}"
                )
            self.slabs = [torch.empty(n, dtype=torch.uint8, device=self.device) for n in sizes]
        self._cursors = [0] * len(self.slabs)
        self._persistent = [0] * len(self.slabs)
        self._persist_slab: torch.Tensor | None = None
        self._persist_cursor: int = 0
        self._slab_pa_map: list[tuple[int, int, int]] = []

    def _allocate_slabs(self, size_bytes: int) -> list[torch.Tensor]:
        """One contiguous block when possible; progressively more, smaller
        blocks when a fragmented CMM cannot satisfy the single allocation."""
        try:
            return [torch.empty(size_bytes, dtype=torch.uint8, device=self.device)]
        except RuntimeError:
            pass
        # Halve until every piece lands; stop before pieces get smaller than
        # ``min_slab_bytes`` so the largest single allocation still fits.
        pieces = 2
        while pieces <= 16:
            head = size_bytes // pieces
            if self.min_slab_bytes and head < self.min_slab_bytes:
                break
            sizes = [head] * (pieces - 1) + [size_bytes - head * (pieces - 1)]
            try:
                return [torch.empty(n, dtype=torch.uint8, device=self.device) for n in sizes]
            except RuntimeError:
                pieces *= 2
        raise RuntimeError(
            f"arena {self.name}: could not place {size_bytes} bytes on {self.device} "
            f"(min_slab_bytes={self.min_slab_bytes}, tried up to {pieces // 2}-way split)"
        )

    # ---- bump allocation ----

    def alloc(self, nbytes: int, align: int = 128) -> torch.Tensor:
        """A uint8 slice view at the bump cursor; never spans slabs."""
        if nbytes < 0:
            raise ValueError(f"arena {self.name}: nbytes must be >= 0, got {nbytes}")
        if align < 1 or align & (align - 1):
            raise ValueError(f"arena {self.name}: align must be a power of two, got {align}")
        for index, slab in enumerate(self.slabs):
            offset = self._cursors[index]
            offset += -offset % align
            if offset + nbytes <= slab.numel():
                self._cursors[index] = offset + nbytes
                return slab.narrow(0, offset, nbytes)
        raise RuntimeError(
            f"arena {self.name} exhausted: need {nbytes} bytes with {align}-byte "
            f"alignment, largest free run {max(s.numel() - c for s, c in zip(self.slabs, self._cursors))}"
        )

    def alloc_tensor(self, shape, dtype: torch.dtype, align: int = 128) -> torch.Tensor:
        """A typed view over a fresh bump slice (activations path)."""
        dims = tuple(int(dim) for dim in shape)
        numel = 1
        for dim in dims:
            numel *= dim
        flat = self.alloc(numel * torch.empty((), dtype=dtype).element_size(), align)
        return flat.view(dtype).view(dims)

    # ---- phase marks ----

    def mark(self, label: str | None = None) -> tuple[int, ...]:
        """The current per-slab cursors; hand back to ``reset_to``."""
        if label:
            logger.debug("arena %s mark %s at %s", self.name, label, self._cursors)
        return tuple(self._cursors)

    @property
    def persistent_mark(self) -> tuple[int, ...]:
        return tuple(self._persistent)

    def set_persistent_mark(self) -> tuple[int, ...]:
        """Freeze the current cursors as the floor every reset respects."""
        self._persistent = list(self._cursors)
        return self.persistent_mark

    # ---- fixed persistent head slot (cross-phase tensors) ----

    def reserve_persistent(self, nbytes: int, align: int = 128) -> int:
        """Carve a fixed persistent slot at the head of slab 0 and freeze the
        persistent floor past it.

        Cross-phase tensors (refined embeds, latents) are produced at the *end*
        of a phase while large phase-local buffers still sit ahead of the bump
        cursor; stashing them into this pre-reserved head slot lets the phase
        region rewind cleanly without overwriting them.
        """
        if self._persist_slab is not None:
            raise RuntimeError(f"arena {self.name}: persistent slot already reserved")
        if nbytes <= 0:
            raise ValueError(f"arena {self.name}: persistent size must be positive, got {nbytes}")
        self._persist_slab = self.alloc(nbytes, align=align)
        self._persist_cursor = 0
        self.set_persistent_mark()
        return self._persist_slab.numel()

    @property
    def persistent_capacity_bytes(self) -> int:
        return 0 if self._persist_slab is None else self._persist_slab.numel()

    @property
    def persistent_used_bytes(self) -> int:
        return self._persist_cursor

    def stash(self, tensor: torch.Tensor, align: int = 128) -> torch.Tensor:
        """Copy ``tensor`` into the pre-reserved persistent slot and return the
        persistent view (survives ``reset`` / ``reset_to(persistent_mark)``)."""
        if self._persist_slab is None:
            raise RuntimeError(f"arena {self.name}: no persistent slot reserved")
        if align < 1 or align & (align - 1):
            raise ValueError(f"arena {self.name}: align must be a power of two, got {align}")
        src = tensor.detach().contiguous()
        nbytes = src.numel() * src.element_size()
        offset = self._persist_cursor
        offset += -offset % align
        if offset + nbytes > self._persist_slab.numel():
            raise RuntimeError(
                f"arena {self.name} persistent slot exhausted: need {nbytes} bytes "
                f"(used {self._persist_cursor} / {self._persist_slab.numel()})"
            )
        self._persist_cursor = offset + nbytes
        dst = self._persist_slab.narrow(0, offset, nbytes).view(src.dtype).view(src.shape)
        dst.copy_(src)
        return dst

    def clear_persistent(self) -> None:
        """Rewind the persistent head slot at request completion."""
        if self._persist_slab is None:
            return
        if self.device.type == "axera":
            torch.axera.synchronize()
        self._persist_cursor = 0

    def persistent_cursor(self) -> int:
        """Current byte offset inside the persistent head slot."""
        return self._persist_cursor

    def reset_persistent_to(self, cursor: int) -> None:
        """Rewind the persistent head slot to a prior checkpoint without
        disturbing earlier cross-stage tensors."""
        if self._persist_slab is None:
            return
        cursor = int(cursor)
        if not 0 <= cursor <= self._persist_slab.numel():
            raise ValueError(f"arena {self.name}: persistent cursor {cursor} out of [0, {self._persist_slab.numel()}]")
        if self.device.type == "axera":
            torch.axera.synchronize()
        self._persist_cursor = cursor

    def reset_to(self, mark) -> None:
        mark = tuple(int(m) for m in mark)
        if len(mark) != len(self._cursors):
            raise ValueError(f"arena {self.name}: mark arity {len(mark)} != slabs {len(self._cursors)}")
        if any(m < floor for m, floor in zip(mark, self._persistent)):
            raise ValueError(f"arena {self.name}: mark {mark} is below the persistent floor {self.persistent_mark}")
        if any(m > slab.numel() for m, slab in zip(mark, self.slabs)):
            raise ValueError(f"arena {self.name}: mark {mark} is beyond the slab bounds")
        # Device sync first: dropping Python references does not stop queued
        # axcl work from holding slab views (the freeing-order pitfall), and a
        # rewind under live writers would corrupt the next phase's layout.
        if self.device.type == "axera":
            torch.axera.synchronize()
        self._cursors = list(mark)

    def reset(self) -> None:
        self.reset_to(self.persistent_mark)

    # ---- accounting ----

    @property
    def used_bytes(self) -> int:
        return sum(self._cursors)

    @property
    def capacity_bytes(self) -> int:
        return sum(slab.numel() for slab in self.slabs)

    def verify_interior_pointers(self) -> bool:
        """Assert ``axclrtMemGetDevAddr`` reports exact linear PA ranges for
        every slab's interior views (near-head and near-tail probes), and cache
        each slab's ``(base_ptr, base_pa, nbytes)`` for runtime PA guards.

        Returns False on host arenas, where the check cannot run.
        """
        if self.device.type != "axera":
            return False
        from .cmm_weights import _Descriptor, _native

        runtime, _ = _native()
        pa_map: list[tuple[int, int, int]] = []
        for idx, slab in enumerate(self.slabs):
            nbytes = slab.numel()
            base_ptr = slab.data_ptr()
            base = _Descriptor()
            if runtime.axclrtMemGetDevAddr(ctypes.c_void_p(base_ptr), 64, ctypes.byref(base)):
                raise RuntimeError(f"arena {self.name}[{idx}]: GetDevAddr failed for the slab base")
            if base.device != 0 or not base.pa or base.size < 64:
                raise RuntimeError(
                    f"arena {self.name}[{idx}]: invalid base descriptor "
                    f"(device={base.device}, pa={base.pa:#x}, size={base.size})"
                )
            probes = sorted({min(_MIB, max(128, nbytes - 64)), max(128, nbytes - 64)})
            for offset in probes:
                if offset + 64 > nbytes:
                    continue
                interior = _Descriptor()
                if runtime.axclrtMemGetDevAddr(ctypes.c_void_p(base_ptr + offset), 64, ctypes.byref(interior)):
                    raise RuntimeError(f"arena {self.name}[{idx}]: GetDevAddr failed for interior probe +{offset}")
                if interior.device != 0 or interior.size < 64 or interior.pa - base.pa != offset:
                    raise RuntimeError(
                        f"arena {self.name}[{idx}]: interior pointer contract violated at +{offset} "
                        f"(pa delta {interior.pa - base.pa} != {offset}, size={interior.size}); "
                        "direct reads would corrupt the slab -- refusing to continue"
                    )
            pa_map.append((base_ptr, base.pa, nbytes))
        self._slab_pa_map = pa_map
        return True

    def expected_pa_for(self, tensor: torch.Tensor) -> int | None:
        """Expected physical address for an interior view when verified, else None."""
        if not self._slab_pa_map:
            return None
        ptr = tensor.data_ptr()
        nbytes = tensor.numel() * tensor.element_size()
        for base_ptr, base_pa, size in self._slab_pa_map:
            if base_ptr <= ptr and ptr + nbytes <= base_ptr + size:
                return base_pa + (ptr - base_ptr)
        raise RuntimeError(f"arena {self.name}: tensor ptr {ptr:#x} ({nbytes} B) lies outside verified slabs")


# ---- process-wide staged-serving context ----------------------------------
#
# One weight arena + one activation arena per process, installed before the
# first stage-in and never swapped afterwards.  SGLANG_AXERA_H3_STAGED=1
# gates the mode; every consumer below treats "staged but no arenas" the same
# as "not staged" only after ensure_h3_arenas() has run, so a misconfigured
# launch cannot silently fall back to allocator-resident weights.

_ARENAS: tuple[CmmArena, CmmArena] | None = None


def h3_staged() -> bool:
    return os.environ.get("SGLANG_AXERA_H3_STAGED") == "1"


def h3_two_stage() -> bool:
    return os.environ.get("SGLANG_AXERA_H3_TWO_STAGE") == "1"


def set_h3_arenas(weight_arena: CmmArena, activation_arena: CmmArena) -> None:
    """Install the process-wide slabs; the CMM layout is frozen from here on."""
    global _ARENAS
    if _ARENAS is not None:
        if all(new is old for new, old in zip((weight_arena, activation_arena), _ARENAS)):
            return
        raise RuntimeError("H3 arenas are already installed; the layout is frozen for the process lifetime")
    _ARENAS = (weight_arena, activation_arena)


def h3_weight_arena() -> CmmArena | None:
    return None if _ARENAS is None else _ARENAS[0]


def h3_activation_arena() -> CmmArena | None:
    return None if _ARENAS is None else _ARENAS[1]


def _arena_gib_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = float(raw)
    if not 0.0 < value <= 64.0:
        raise ValueError(f"{name} must be in (0, 64] GiB, got {raw!r}")
    return value


def _persist_bytes_for(act_bytes: int) -> int:
    raw = os.environ.get("H3_ARENA_PERSIST_MB")
    if raw is not None:
        mb = float(raw)
        if mb < 0:
            raise ValueError(f"H3_ARENA_PERSIST_MB must be >= 0, got {raw!r}")
        return int(mb * _MIB)
    # Default 128 MiB persistent head slot on production-sized arenas (>= 1 GiB);
    # tiny test arenas keep 0 unless explicitly requested.
    return 128 * _MIB if act_bytes >= _GIB else 0


def ensure_h3_arenas(*, device: str | torch.device = "axera") -> tuple[CmmArena | None, CmmArena | None]:
    """Create and install the slabs on first staged use (idempotent).

    Returns ``(weight_arena, activation_arena)``, or ``(None, None)`` when
    staged mode is off.  Sizes default to the 5 s form-A budget -- the weight
    slab sized to the largest phase (DiT ~19.9 GiB + headroom) and reused by
    every phase, the activation slab to the DiT-phase peak (~2.81 GiB +
    headroom) -- with ``H3_ARENA_WEIGHT_GB`` / ``H3_ARENA_ACT_GB`` overrides.
    """
    if _ARENAS is None:
        if not h3_staged():
            return None, None
        weight_bytes = int(_arena_gib_env("H3_ARENA_WEIGHT_GB", 20.3) * _GIB)
        act_bytes = int(_arena_gib_env("H3_ARENA_ACT_GB", 3.2) * _GIB)
        weight_min = 2 * _GIB if weight_bytes >= 2 * _GIB else 0
        if act_bytes >= 6 * _GIB:
            act_min = int(3.2 * _GIB)
        elif act_bytes >= 2 * _GIB:
            act_min = int(1.6 * _GIB)
        else:
            act_min = 0
        weight = CmmArena("h3-weight", weight_bytes, device=device, min_slab_bytes=weight_min)
        activation = CmmArena("h3-activation", act_bytes, device=device, min_slab_bytes=act_min)
        weight.verify_interior_pointers()
        from .cmm_weights import register_arena_slabs

        register_arena_slabs(weight, prefault=True)
        weight.set_persistent_mark()
        persist_bytes = _persist_bytes_for(act_bytes)
        if persist_bytes > 0:
            activation.reserve_persistent(persist_bytes)
        else:
            activation.set_persistent_mark()
        set_h3_arenas(weight, activation)
        logger.info(
            "H3 staged arenas: weight %.2f GiB (%d slab(s)), activation %.2f GiB (%d slab(s), persist %.0f MiB)",
            weight.capacity_bytes / _GIB,
            len(weight.slabs),
            activation.capacity_bytes / _GIB,
            len(activation.slabs),
            activation.persistent_capacity_bytes / _MIB,
        )
    return _ARENAS


def reset_h3_arenas_to_persistent() -> None:
    """Phase-exit rewind for both slabs (each resets behind a device sync),
    then return the small-transient segments to the OS pool."""
    if _ARENAS is None:
        return
    for arena in _ARENAS:
        arena.reset_to(arena.persistent_mark)
    if getattr(torch, "axera", None) is not None:
        torch.axera.empty_cache()


def validate_staged_artifacts() -> dict[str, int]:
    """Pure file-level startup integrity check for H3 staged serving (zero CMM).

    Replaces startup model/graph prewarm (v2 M4): verifies that the direct-read
    CMM weight pack, DiT FP8 payload blocks, and precompiled BRUN cache files
    are present on disk before allocating frozen slabs or accepting requests.
    """
    from pathlib import Path

    from .cmm_weights import pack_root

    root = pack_root("axera")
    if root is None:
        raise ValueError(
            "SGLANG_AXERA_H3_STAGED=1 requires direct CMM weight packs " "(set H3_CMM_DIRECT=1 and H3_CMM_WEIGHT_DIR)"
        )
    required_packs = [
        "vit.st",
        "refiner.st",
        *(f"te-{i}.st" for i in range(50)),
    ]
    video_dtype = os.environ.get("SGLANG_AXERA_H3_VIDEO_DECODER_DTYPE", "mxfp8").strip() or "mxfp8"
    audio_dtype = os.environ.get("SGLANG_AXERA_H3_AUDIO_DECODER_DTYPE", "bf16").strip() or "bf16"
    if os.environ.get("SGLANG_AXERA_H3_VIDEO_DECODER"):
        required_packs.append(f"video-{video_dtype}.st")
    if os.environ.get("SGLANG_AXERA_H3_AUDIO_DECODER"):
        required_packs.append(f"audio-{audio_dtype}.st")
    missing = [name for name in required_packs if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H3 staged weight pack under {root} is missing {len(missing)} file(s): {missing[:5]}")

    payload_env = os.environ.get("SGLANG_AXERA_DIT_FP8BLOCK", "").strip()
    dit_blocks = 0
    if payload_env:
        payload = Path(payload_env)
        if not (payload / "shared.pt").is_file():
            raise FileNotFoundError(f"H3 DiT payload missing shared.pt under {payload}")
        missing_blocks = [
            f"blocks/block{i}.pt" for i in range(50) if not (payload / "blocks" / f"block{i}.pt").is_file()
        ]
        if missing_blocks:
            raise FileNotFoundError(
                f"H3 DiT payload under {payload} is missing {len(missing_blocks)} block(s): {missing_blocks[:5]}"
            )
        dit_blocks = 50

    cache_env = os.environ.get("MINIMAX_H3_BRUN_CACHE", "").strip()
    compiled_count = 0
    if cache_env:
        cache_dir = Path(cache_env)
        if not cache_dir.is_dir():
            raise FileNotFoundError(f"MINIMAX_H3_BRUN_CACHE directory does not exist: {cache_dir}")
        compiled_count = sum(1 for _ in cache_dir.rglob("*.compiled.axmodel"))
        if compiled_count == 0:
            raise FileNotFoundError(f"MINIMAX_H3_BRUN_CACHE has no .compiled.axmodel files: {cache_dir}")

    summary = {
        "packs": len(required_packs),
        "dit_blocks": dit_blocks,
        "compiled_axmodels": compiled_count,
    }
    logger.info(
        "H3 staged file-level validation OK: %d packs, %d DiT blocks, %d precompiled axmodels (zero CMM)",
        summary["packs"],
        summary["dit_blocks"],
        summary["compiled_axmodels"],
    )
    return summary
