"""Prepared MiniMax-H3 inference weights for a local (not PCIe) AX8860 board."""

import atexit
import ctypes
import errno
import functools
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import torch

_DEFAULT_IO_THREADS = 12
_DEFAULT_PINGPONG_THREADS = 6
_DEFAULT_IO_CHUNK_KB = 1024
_MAX_IO_THREADS = 16
_FAST_IO_MIN_BYTES = 1 << 20  # 1 MiB threshold to use multi-threaded O_DIRECT pool


def _parse_int_env(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {raw!r}") from exc
    if not lo <= val <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {raw!r}")
    return val


def fast_io_threads() -> int:
    """Worker count for blocking CMM weight loads (env ``H3_CMM_IO_THREADS``)."""
    return _parse_int_env("H3_CMM_IO_THREADS", _DEFAULT_IO_THREADS, 1, _MAX_IO_THREADS)


def pingpong_io_threads() -> int:
    """Worker count for background Ping-Pong block prefetch (env ``H3_CMM_PINGPONG_THREADS``)."""
    return _parse_int_env("H3_CMM_PINGPONG_THREADS", _DEFAULT_PINGPONG_THREADS, 1, _MAX_IO_THREADS)


def _fast_io_chunk_bytes() -> int:
    kb = _parse_int_env("H3_CMM_IO_CHUNK_KB", _DEFAULT_IO_CHUNK_KB, 64, 4096)
    return (kb << 10) & ~4095


def _fast_io_enabled() -> bool:
    return os.environ.get("H3_CMM_FAST_IO", "1").strip() != "0"


@functools.lru_cache(1)
def _load_fast_io_lib():
    """Load (or compile once into cache) ``_fast_cmm_io.so`` for O_DIRECT + NEON CMM reads.

    Returns ``None`` cleanly when disabled, non-Linux, or compiler unavailable.
    """
    if not _fast_io_enabled() or os.name != "posix":
        return None
    here = Path(__file__).resolve().parent
    src = here / "_fast_cmm_io.c"
    prebuilt = here / "_fast_cmm_io.so"
    lib_path: Path | None = None
    if prebuilt.is_file():
        if not src.is_file() or prebuilt.stat().st_mtime >= src.stat().st_mtime:
            lib_path = prebuilt
    if lib_path is None:
        if not src.is_file():
            return None
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        cache_dir = Path(os.path.expanduser(os.environ.get("H3_CMM_FAST_IO_CACHE", "~/.cache/axdsl")))
        cached = cache_dir / f"libh3_fast_cmm_io_{digest}.so"
        if cached.is_file():
            lib_path = cached
        else:
            cc = shutil.which("gcc") or shutil.which("cc")
            if not cc:
                return None
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=".libh3_fast_cmm_io_", suffix=".so", dir=str(cache_dir))
                os.close(fd)
                tmp_path = Path(tmp_name)
                try:
                    subprocess.run(
                        [cc, "-O3", "-shared", "-fPIC", "-pthread", str(src), "-ldl", "-o", str(tmp_path)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    os.replace(str(tmp_path), str(cached))
                    lib_path = cached
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                logging.getLogger(__name__).warning("H3 fast CMM IO build skipped: %s", exc)
                return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.h3_cmm_read_single.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_size_t,
        ]
        lib.h3_cmm_read_single.restype = ctypes.c_int
        lib.h3_cmm_read_batch.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.c_size_t,
        ]
        lib.h3_cmm_read_batch.restype = ctypes.c_int
        lib.h3_cmm_register_slab.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        lib.h3_cmm_register_slab.restype = ctypes.c_int
        lib.h3_cmm_unregister_slab.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.h3_cmm_unregister_slab.restype = ctypes.c_int
        return lib
    except Exception as exc:
        logging.getLogger(__name__).warning("H3 fast CMM IO load skipped (%s): %s", lib_path, exc)
        return None


def _raise_c_io_error(rc: int, label) -> None:
    code = -rc if rc < 0 else rc
    if code == errno.ERANGE:
        raise ValueError(f"weight range outside {label}")
    if code == errno.EIO:
        raise OSError(code, f"CMM direct read failed for {label}")
    raise OSError(code, os.strerror(code), str(label))


def register_arena_slabs(arena, *, prefault: bool = True) -> int:
    """Persistently map (and optionally pre-fault) verified ``CmmArena`` slabs
    in the native fast-IO table so weight reads pay zero per-call ``AX_SYS_Mmap``
    or minor page-fault overhead. Safe no-op on CPU arenas or mocked runtimes.
    """
    if getattr(arena, "device", None) is None or arena.device.type != "axera":
        return 0
    slab_map = getattr(arena, "_slab_pa_map", None)
    if not slab_map:
        return 0
    fast = _load_fast_io_lib()
    if fast is None:
        return 0
    _, native = _native()
    if not isinstance(native, ctypes.CDLL):
        return 0
    _ensure_ax_sys_init(native)
    t0 = time.monotonic()
    registered = 0
    total_bytes = 0
    for _base_ptr, base_pa, nbytes in slab_map:
        rc = fast.h3_cmm_register_slab(int(base_pa), int(nbytes), 1 if prefault else 0)
        if rc == 0:
            registered += 1
            total_bytes += int(nbytes)
        else:
            logging.getLogger(__name__).warning(
                "H3 fast CMM IO: register_slab(pa=%#x, size=%d) failed rc=%d; falling back to per-call mmap",
                base_pa,
                nbytes,
                rc,
            )
    if registered:
        logging.getLogger(__name__).info(
            "H3 fast CMM IO: mapped %d weight slab(s) (%.2f GiB, prefault=%s) in %.2f s",
            registered,
            total_bytes / (1 << 30),
            prefault,
            time.monotonic() - t0,
        )
    return registered


def _local_read_stack_available() -> bool:
    """Deterministic local-board probe: the BSP mmap helper only exists on
    local (SoC-integrated) boards, never on x86 PCIe hosts.

    Replaces the old ``/proc/ax_proc/comm/info`` peers gate, which
    transiently misjudged idle local boards while another AXCL process was
    running.  An explicit ``H3_CMM_DIRECT`` always wins over this default.
    """
    return Path("/opt/lib/libax_sys.so").is_file()


def _direct_reads_requested() -> bool:
    """Direct CMM reads: forced by H3_CMM_DIRECT=1, opted out by =0, and by
    default on when the local-board BSP helper is present (x86 PCIe hosts do
    not ship it).  An explicit H3_CMM_WEIGHT_DIR counts as direct-read intent
    as well, matching the pre-gate behavior."""
    mode = os.environ.get("H3_CMM_DIRECT")
    if mode not in (None, "0", "1"):
        raise ValueError("H3_CMM_DIRECT must be 0 or 1")
    if mode == "1":
        return True
    if mode == "0":
        return False
    if os.environ.get("H3_CMM_WEIGHT_DIR"):
        return True
    return _local_read_stack_available()


def pack_root(device="axera") -> Path | None:
    """Default to direct reads on a local board, not during CPU preparation or PCIe serving."""
    if str(device).partition(":")[0] != "axera":
        return None
    if not _direct_reads_requested():
        return None
    override = os.environ.get("H3_CMM_WEIGHT_DIR")
    if override:
        root = Path(override)
    else:
        payload = os.environ.get("SGLANG_AXERA_DIT_FP8BLOCK")
        if not payload:
            raise ValueError("set H3_CMM_WEIGHT_DIR or SGLANG_AXERA_DIT_FP8BLOCK to locate the H3 CMM weight pack")
        root = Path(payload).parent / "cmm-weights"
    marker = root / "READY"
    if not marker.is_file() or marker.read_text().strip() != "1":
        raise ValueError(
            f"incomplete or incompatible H3 CMM weight pack: {root}; run prepare_cmm_weights.py or set H3_CMM_DIRECT=0"
        )
    return root


class _Descriptor(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("pa", ctypes.c_uint64),
        ("va", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


@functools.lru_cache(1)
def _native():
    # CDLL on the BSP helper is itself the fail-fast: H3_CMM_DIRECT=1 on a
    # host without it stops here instead of mid-request.
    native = ctypes.CDLL("/opt/lib/libax_sys.so")
    runtime = ctypes.CDLL("libaxcl_rt.so")
    pointer, size = ctypes.c_void_p, ctypes.c_uint64
    runtime.axclrtMemGetDevAddr.argtypes = [pointer, size, ctypes.POINTER(_Descriptor)]
    native.AX_SYS_Mmap.argtypes = [size, size]
    native.AX_SYS_Mmap.restype = pointer
    native.AX_SYS_Munmap.argtypes = [pointer, size]
    return runtime, native


_ax_sys_lock = threading.Lock()
_ax_sys_owner = None


def _deinit_ax_sys():
    global _ax_sys_owner
    with _ax_sys_lock:
        if _ax_sys_owner is not None:
            try:
                _ax_sys_owner.AX_SYS_Deinit()
            except Exception:
                pass
            _ax_sys_owner = None


atexit.register(_deinit_ax_sys)


def _ensure_ax_sys_init(native):
    """Initialize AX_SYS once per process (and re-init if a test swaps native)."""
    global _ax_sys_owner
    with _ax_sys_lock:
        if _ax_sys_owner is native:
            return
        if native.AX_SYS_Init():
            raise RuntimeError("AX_SYS_Init failed")
        _ax_sys_owner = native


def _resolve_cmm_pa(runtime, handle, length, expected_pa=None) -> int:
    desc = _Descriptor()
    result = runtime.axclrtMemGetDevAddr(handle, length, ctypes.byref(desc))
    if result or desc.device != 0 or desc.size < length or not desc.pa:
        raise RuntimeError(f"invalid local AXCL allocation (rc={result})")
    if expected_pa is not None and desc.pa != expected_pa:
        raise RuntimeError(
            f"CMM interior PA mismatch: got {desc.pa:#x}, expected {expected_pa:#x} "
            f"(length={length}); refusing direct read"
        )
    return int(desc.pa)


def read_cmm(path, offset, length, handle, *, expected_pa=None, threads=None):
    """Read into a live, quiescent, uncached AXCL allocation on local device 0."""
    if length == 0:
        return
    if offset < 0 or length < 0:
        raise ValueError(f"weight range outside {path}")
    runtime, native = _native()
    pa = _resolve_cmm_pa(runtime, handle, length, expected_pa=expected_pa)
    _ensure_ax_sys_init(native)

    # Fast native path: persistent O_DIRECT + NEON STNP worker pool.
    # Skipped when _native() is mocked in unit tests or for tiny reads (< 1 MiB).
    if isinstance(native, ctypes.CDLL) and length >= _FAST_IO_MIN_BYTES:
        fast = _load_fast_io_lib()
        if fast is not None:
            nt = fast_io_threads() if threads is None else max(1, min(int(threads), _MAX_IO_THREADS))
            rc = fast.h3_cmm_read_single(
                os.fsencode(os.fspath(path)),
                int(offset),
                int(length),
                pa,
                nt,
                _fast_io_chunk_bytes(),
            )
            if rc != 0:
                _raise_c_io_error(rc, path)
            return

    with open(path, "rb", buffering=0) as stream:
        if offset + length > os.fstat(stream.fileno()).st_size:
            raise ValueError(f"weight range outside {path}")
        delta = pa % os.sysconf("SC_PAGE_SIZE")
        addr = native.AX_SYS_Mmap(pa - delta, length + delta)
        if not addr or addr == ctypes.c_void_p(-1).value:
            raise RuntimeError("AX_SYS_Mmap failed")
        try:
            done = 0
            while done < length:
                chunk = (ctypes.c_ubyte * min(length - done, 8 << 20)).from_address(addr + delta + done)
                count = os.preadv(stream.fileno(), [chunk], offset + done)
                if not count:
                    raise EOFError(path)
                done += count
        finally:
            if native.AX_SYS_Munmap(addr, length + delta):
                raise RuntimeError("AX_SYS_Munmap failed")
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(stream.fileno(), offset, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass


def tensor_header(path):
    with open(path, "rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError(f"invalid safetensors header: {path}")
        return json.loads(stream.read(size)), 8 + size


class FileWeightGroup:
    """A contiguous set of U8 parameters from one block's safetensors data."""

    def __init__(self, path, header, start, names, *, lazy_host: bool = False):
        self.path = path
        self.offsets = {}
        entries = sorted((header[key]["data_offsets"], header[key], name) for name, key in names.items())
        first = entries[0][0][0]
        cursor = first
        for (begin, end), entry, name in entries:
            if (
                begin != cursor
                or entry["dtype"] != "U8"
                or end - begin != math.prod(entry["shape"])
                or (begin - first) % 32
            ):
                raise ValueError(f"incompatible FP8 group layout: {path}:{name}")
            self.offsets[name] = begin - first
            cursor = end
        self.offset = start + first
        self.size = cursor - first
        self._host = None
        if not lazy_host:
            self._host = self._map_host()

    def _map_host(self):
        return torch.from_file(
            str(self.path),
            shared=False,
            size=os.stat(self.path).st_size,
            dtype=torch.uint8,
        ).narrow(0, self.offset, self.size)

    @property
    def host(self):
        if self._host is None:
            self._host = self._map_host()
        return self._host

    def read_into(self, tensor, *, expected_pa=None, sync_stream: bool = True, threads: int | None = None):
        if tensor.nbytes != self.size:
            raise ValueError("incompatible destination for FP8 group")
        if sync_stream:
            torch.axera.current_stream().synchronize()
        kwargs = {}
        if expected_pa is not None:
            kwargs["expected_pa"] = expected_pa
        if threads is not None:
            kwargs["threads"] = threads
        read_cmm(
            self.path,
            self.offset,
            self.size,
            tensor.data_ptr(),
            **kwargs,
        )


def dit_block(path, index, device, layerwise, *, offline_adaln=False, arena=None, pingpong=False):
    from safetensors import safe_open

    header, start = tensor_header(path)
    names = {
        f"blocks.{index}.{module}.weight": key + ".codes"
        for module, key in [
            ("attn.qkv_proj", "qkv"),
            ("attn.out_proj", "out"),
            ("mlp.fc1", "fc1"),
            ("mlp.fc2", "fc2"),
        ]
    }
    group = FileWeightGroup(path, header, start, names, lazy_host=pingpong)
    weights = {}
    if not pingpong:
        codes = group.host
        if not layerwise:
            if arena is not None:
                codes = arena.alloc(group.size, align=64)
                expected_pa = arena.expected_pa_for(codes) if hasattr(arena, "expected_pa_for") else None
                group.read_into(codes, expected_pa=expected_pa)
            else:
                codes = torch.empty(group.size, dtype=torch.uint8, device=device)
                group.read_into(codes)
        weights = {
            key: codes.narrow(0, group.offsets[name], math.prod(header[key]["shape"])).view(header[key]["shape"])
            for name, key in names.items()
        }
    resident = [
        key
        for key in header
        if key in ("norm1", "norm2", "q_norm", "k_norm") or key.endswith((".scales", ".lora_A", ".lora_B"))
    ]
    begin = min(header[key]["data_offsets"][0] for key in resident)
    end = max(header[key]["data_offsets"][1] for key in resident)
    if arena is not None:
        flat = arena.alloc(end - begin, align=64)
        expected_pa = arena.expected_pa_for(flat) if hasattr(arena, "expected_pa_for") else None
        torch.axera.current_stream().synchronize()
        read_cmm(path, start + begin, end - begin, flat.data_ptr(), expected_pa=expected_pa)
    else:
        flat = torch.empty(end - begin, dtype=torch.uint8, device=device)
        torch.axera.current_stream().synchronize()
        read_cmm(path, start + begin, end - begin, flat.data_ptr())
    with safe_open(str(path), framework="pt") as source:
        for key in source.keys():
            if key in resident:
                entry = header[key]
                left, right = entry["data_offsets"]
                dtype = {
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "F16": torch.float16,
                }[entry["dtype"]]
                weights[key] = flat[left - begin : right - begin].view(dtype).view(entry["shape"])
            elif (
                key not in weights
                and not key.endswith(".codes")
                and not (offline_adaln and key in ("adaln_w", "adaln_b"))
            ):
                weights[key] = source.get_tensor(key)
    return weights, group


def air_io(source, name, parse):
    root = pack_root()
    if not root:
        blob = Path(source).read_bytes()
        return parse(blob), {"axmodel_bytes": blob}
    import numpy as np

    metadata = json.loads((root / f"{name}-air.json").read_text())
    if metadata["size"] != os.stat(source).st_size:
        raise ValueError(f"{name} AIR differs from prepared model")
    logging.getLogger(__name__).info("H3 CMM direct: %s AIR (%d bytes)", name, metadata["size"])
    specs = [[(key, tuple(shape), np.dtype(dtype)) for key, shape, dtype in group] for group in metadata["io"]]
    return specs, {"axmodel_path": source, "model_reader": read_cmm}


def write_pack(path, weights):
    """Serialize a prepared tensor tree without pickle, preserving packed dtypes."""
    from safetensors.torch import save_file

    parts = []
    cursor = 0

    def flatten(item):
        nonlocal cursor
        if isinstance(item, torch.Tensor):
            raw = item.detach().contiguous().reshape(-1).view(torch.uint8)
            padding = -cursor % 64
            if padding:
                parts.append(torch.zeros(padding, dtype=torch.uint8))
                cursor += padding
            begin = cursor
            parts.append(raw)
            cursor += raw.numel()
            return {
                "$tensor": [
                    str(item.dtype).removeprefix("torch."),
                    list(item.shape),
                    begin,
                    cursor,
                ]
            }
        if isinstance(item, dict):
            return {key: flatten(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [flatten(value) for value in item]
        if isinstance(item, (int, bool)):
            return item
        raise TypeError(type(item))

    layout = flatten(weights)
    save_file(
        {"data": torch.cat(parts)},
        str(path) + ".tmp",
        metadata={"h3_layout_v1": json.dumps(layout)},
    )
    os.replace(str(path) + ".tmp", path)


def _pack_data(path):
    """Validate the single-blob layout; returns (header, data_start, length)."""
    header, start = tensor_header(path)
    data = header["data"]
    (length,) = data["shape"]
    if data["dtype"] != "U8" or data["data_offsets"] != [0, length] or start + length != os.stat(path).st_size:
        raise ValueError(f"invalid H3 packed weight data: {path}")
    return header, start, length


def _fill_from_pack(path, start, length, flat, *, expected_pa=None, sync_stream=True, threads=None):
    """Land the pack bytes in ``flat``, a writable uint8 tensor on host or axera.

    ``sync_stream=False`` skips the pre-read device sync; a caller that reads
    several packs concurrently must quiesce the stream once before starting
    the readers instead.
    """
    if flat.device.type == "cpu":
        view = flat.numpy()
        with open(path, "rb", buffering=0) as stream:
            stream.seek(start)
            done = 0
            while done < length:
                got = stream.readinto(view[done:])
                if not got:
                    raise EOFError(path)
                done += got
    elif flat.device.type == "axera":
        if sync_stream:
            torch.axera.current_stream().synchronize()
        kwargs = {}
        if expected_pa is not None:
            kwargs["expected_pa"] = expected_pa
        if threads is not None:
            kwargs["threads"] = threads
        read_cmm(path, start, length, flat.data_ptr(), **kwargs)
        logging.getLogger(__name__).info("H3 CMM direct: %s (%d bytes)", Path(path).name, length)
    else:
        raise ValueError(f"unsupported H3 weight device {flat.device}")


def _restore_tree(flat, layout, length, path):
    def restore(item):
        if isinstance(item, dict) and "$tensor" in item:
            name, shape, begin, end = item["$tensor"]
            dtype = getattr(torch, name)
            if (
                not isinstance(dtype, torch.dtype)
                or any(dim < 0 for dim in shape)
                or not 0 <= begin <= end <= length
                or end - begin != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError(f"invalid {name} tensor in {path}")
            return flat[begin:end].view(dtype).view(shape)
        if isinstance(item, dict):
            return {key: restore(value) for key, value in item.items()}
        if isinstance(item, list):
            return [restore(value) for value in item]
        return item

    return restore(layout)


def load_pack(path, device="axera"):
    header, start, length = _pack_data(path)
    if torch.device(device).type == "cpu":
        from safetensors.torch import load_file

        flat = load_file(str(path))["data"]
    else:
        flat = torch.empty(length, dtype=torch.uint8, device=device)
        _fill_from_pack(path, start, length, flat)
    return _restore_tree(flat, json.loads(header["__metadata__"]["h3_layout_v1"]), length, path)


def arena_pack_slice(arena, path):
    """Allocate the pack's arena slice and build its view tree, without reading."""
    header, start, length = _pack_data(path)
    flat = arena.alloc(length, align=64)
    tree = _restore_tree(flat, json.loads(header["__metadata__"]["h3_layout_v1"]), length, path)
    return tree, flat


def fill_pack_slice(path, flat, *, expected_pa=None, sync_stream=True, threads=None):
    """Land one pack's bytes in the slice :func:`arena_pack_slice` returned."""
    _, start, length = _pack_data(path)
    if flat.nbytes != length:
        raise ValueError(f"pack slice for {path} is {flat.nbytes} bytes, expected {length}")
    _fill_from_pack(
        path,
        start,
        length,
        flat,
        expected_pa=expected_pa,
        sync_stream=sync_stream,
        threads=threads,
    )


def load_pack_into(arena, path):
    """Stage a pack straight into an arena slice at the bump cursor.

    One 64B-aligned slice per pack; the restored tree views point into it, so
    the tree is only valid until the arena rewinds past this allocation.
    """
    tree, flat = arena_pack_slice(arena, path)
    expected_pa = arena.expected_pa_for(flat) if hasattr(arena, "expected_pa_for") else None
    fill_pack_slice(path, flat, expected_pa=expected_pa)
    return tree


def load_packs_into(arena, paths, *, workers=None):
    """Stage several packs, allocating every slice before any read starts.

    On local AX8860 boards with the native fast-IO library available, reads the
    entire pack list in one continuous lock-free ``O_DIRECT`` + NEON ``STNP``
    batch across the persistent worker pool (zero OS page-cache churn, zero
    inter-file barrier stalls). Falls back cleanly to threaded Python fills on
    CPU arenas or when native fast-IO is disabled/mocked.
    """
    paths = [Path(p) for p in paths]
    nt = fast_io_threads() if workers is None else int(workers)
    if nt < 1:
        raise ValueError(f"workers must be at least 1, got {nt}")
    if not paths:
        return []

    trees = []
    flats = []
    starts = []
    lengths = []
    for path in paths:
        header, start, length = _pack_data(path)
        flat = arena.alloc(length, align=64)
        trees.append(_restore_tree(flat, json.loads(header["__metadata__"]["h3_layout_v1"]), length, path))
        flats.append(flat)
        starts.append(start)
        lengths.append(length)

    expected = [arena.expected_pa_for(flat) if hasattr(arena, "expected_pa_for") else None for flat in flats]
    started = time.monotonic()

    # Fast native batch path for axera arenas (single continuous O_DIRECT sweep).
    if flats[0].device.type == "axera":
        torch.axera.current_stream().synchronize()
        fast = _load_fast_io_lib()
        if fast is not None:
            runtime, native = _native()
            if isinstance(native, ctypes.CDLL):
                _ensure_ax_sys_init(native)
                pas = [
                    _resolve_cmm_pa(runtime, flat.data_ptr(), length, expected_pa=exp_pa)
                    for flat, length, exp_pa in zip(flats, lengths, expected)
                ]
                n = len(paths)
                c_paths = (ctypes.c_char_p * n)(*(os.fsencode(os.fspath(p)) for p in paths))
                c_offs = (ctypes.c_uint64 * n)(*starts)
                c_lens = (ctypes.c_uint64 * n)(*lengths)
                c_pas = (ctypes.c_uint64 * n)(*pas)
                use_threads = max(1, min(nt, _MAX_IO_THREADS))
                rc = fast.h3_cmm_read_batch(
                    n,
                    c_paths,
                    c_offs,
                    c_lens,
                    c_pas,
                    use_threads,
                    _fast_io_chunk_bytes(),
                )
                if rc != 0:
                    _raise_c_io_error(rc, f"{paths[0]}..({n} packs)")
                total = sum(lengths)
                elapsed = time.monotonic() - started
                logging.getLogger(__name__).info(
                    "H3 CMM direct: %d packs, %.2f GiB in %.2f s (%.2f GiB/s, %d thread(s), O_DIRECT)",
                    n,
                    total / (1 << 30),
                    elapsed,
                    total / elapsed / (1 << 30) if elapsed else 0.0,
                    use_threads,
                )
                return trees

    # Fallback: single-thread or Python worker-thread fill (CPU arenas, mocks, H3_CMM_FAST_IO=0).
    if nt == 1 or len(paths) == 1:
        for path, flat, exp_pa in zip(paths, flats, expected):
            fill_pack_slice(path, flat, expected_pa=exp_pa, sync_stream=False)
    else:
        cursor = 0
        failure: BaseException | None = None
        lock = threading.Lock()

        def fill_pending():
            nonlocal cursor, failure
            while True:
                with lock:
                    if failure is not None or cursor >= len(paths):
                        return
                    index = cursor
                    cursor += 1
                try:
                    fill_pack_slice(
                        paths[index],
                        flats[index],
                        expected_pa=expected[index],
                        sync_stream=False,
                    )
                except BaseException as exc:
                    with lock:
                        if failure is None:
                            failure = exc
                    return

        n_threads = min(nt, len(paths))
        readers = [
            threading.Thread(target=fill_pending, name=f"h3-pack-fill-{index}", daemon=True)
            for index in range(n_threads)
        ]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join()
        if failure is not None:
            raise failure

    total = sum(lengths)
    elapsed = time.monotonic() - started
    logging.getLogger(__name__).info(
        "H3 CMM direct: %d packs, %.2f GiB in %.2f s (%.2f GiB/s, %d thread(s))",
        len(paths),
        total / (1 << 30),
        elapsed,
        total / elapsed / (1 << 30) if elapsed else 0.0,
        min(nt, len(paths)),
    )
    return trees
