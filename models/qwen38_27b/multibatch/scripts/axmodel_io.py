#!/usr/bin/env python3
"""Dump an .axmodel's IO table as llama.cpp's manifest.json entries, through the engine's own AX_ENGINE_GetIOInfo.

    python3 axmodel_io.py <file.axmodel> [<file.axmodel> ...]              # one JSON per line
    python3 axmodel_io.py --update manifest.json role=file.axmodel ...     # the entries into the manifest

Runs on the board (LD_LIBRARY_PATH=/opt/lib): the runtime parses the model exactly as llama.cpp's manifest.cpp does
(AX_SYS_Init, AX_ENGINE_Init, AX_ENGINE_CreateHandle, AX_ENGINE_GetIOInfo), so the names, shapes, dtypes
(AX_ENGINE_DATA_TYPE_T codes: 1 u8, 3 f32, 6 s32, 9 bf16, 11 e4m3, ...) and byte sizes are the ones the host binds
against. No NPU run.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys


class NPUATTR(ctypes.Structure):
    _fields_ = [("eHardMode", ctypes.c_int), ("reserve", ctypes.c_uint32 * 8)]


class IOMETA(ctypes.Structure):
    _fields_ = [
        ("pName", ctypes.c_char_p),
        ("pShape", ctypes.POINTER(ctypes.c_int32)),
        ("nShapeSize", ctypes.c_uint8),
        ("eLayout", ctypes.c_int),
        ("eMemoryType", ctypes.c_int),
        ("eDataType", ctypes.c_int),
        ("pExtraMeta", ctypes.c_void_p),
        ("nSize", ctypes.c_uint32),
        ("nQuantizationValue", ctypes.c_uint32),
        ("pStride", ctypes.c_void_p),
        ("u64Reserved", ctypes.c_uint64 * 9),
    ]


class IOINFO(ctypes.Structure):
    _fields_ = [
        ("pInputs", ctypes.POINTER(IOMETA)),
        ("nInputSize", ctypes.c_uint32),
        ("pOutputs", ctypes.POINTER(IOMETA)),
        ("nOutputSize", ctypes.c_uint32),
        ("nMaxBatchSize", ctypes.c_uint32),
        ("bDynamicBatchSize", ctypes.c_int),
        ("u64Reserved", ctypes.c_uint64 * 11),
    ]


_LIB = None


def engine():
    """The engine library, the runtime initialized once per process (AX_SYS_Init, then AX_ENGINE_Init)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    syslib = ctypes.CDLL("libax_sys.so")
    syslib.AX_SYS_Init.argtypes = []
    syslib.AX_SYS_Init.restype = ctypes.c_int32
    rc = syslib.AX_SYS_Init()
    if rc != 0:
        raise SystemExit(f"AX_SYS_Init -> 0x{rc & 0xffffffff:08x}")
    lib = ctypes.CDLL("libax_engine.so")
    lib.AX_ENGINE_Init.argtypes = [ctypes.POINTER(NPUATTR)]
    lib.AX_ENGINE_Init.restype = ctypes.c_int32
    attr = NPUATTR(eHardMode=0)  # AX_ENGINE_VIRTUAL_NPU_DISABLE (runtime.cpp's init)
    rc = lib.AX_ENGINE_Init(ctypes.byref(attr))
    if rc != 0:
        raise SystemExit(f"AX_ENGINE_Init -> 0x{rc & 0xffffffff:08x}")
    lib.AX_ENGINE_CreateHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint32]
    lib.AX_ENGINE_CreateHandle.restype = ctypes.c_int32
    lib.AX_ENGINE_GetIOInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(IOINFO))]
    lib.AX_ENGINE_GetIOInfo.restype = ctypes.c_int32
    lib.AX_ENGINE_DestroyHandle.argtypes = [ctypes.c_void_p]
    lib.AX_ENGINE_DestroyHandle.restype = ctypes.c_int32
    _LIB = lib
    return lib


def io_table(path):
    lib = engine()
    data = open(path, "rb").read()
    buf = ctypes.create_string_buffer(data, len(data))
    handle = ctypes.c_void_p()
    rc = lib.AX_ENGINE_CreateHandle(ctypes.byref(handle), buf, len(data))
    if rc != 0:
        raise SystemExit(f"{path}: AX_ENGINE_CreateHandle -> 0x{rc & 0xffffffff:08x}")
    info = ctypes.POINTER(IOINFO)()
    rc = lib.AX_ENGINE_GetIOInfo(handle, ctypes.byref(info))
    if rc != 0:
        lib.AX_ENGINE_DestroyHandle(handle)
        raise SystemExit(f"{path}: AX_ENGINE_GetIOInfo -> 0x{rc & 0xffffffff:08x}")

    def entries(metas, n):
        out = []
        for i in range(n):
            m = metas[i]
            shape = [int(m.pShape[j]) for j in range(m.nShapeSize)]
            out.append({"name": m.pName.decode(), "bytes": int(m.nSize), "dtype": int(m.eDataType), "shape": shape})
        return out

    res = {
        "file": os.path.basename(path),
        "in": entries(info.contents.pInputs, info.contents.nInputSize),
        "out": entries(info.contents.pOutputs, info.contents.nOutputSize),
    }
    lib.AX_ENGINE_DestroyHandle(handle)
    return res


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    if args[0] == "--update":
        man_path, specs = args[1], args[2:]
        man = json.load(open(man_path))
        for spec in specs:
            role, _, path = spec.partition("=")
            if not path:
                raise SystemExit(f"bad spec {spec!r}: role=file.axmodel")
            entry = io_table(path)
            man["kernels"][role] = entry
            print(f"{role}: {entry['file']} ({len(entry['in'])} in / {len(entry['out'])} out)")
        with open(man_path, "w") as f:
            json.dump(man, f, indent=1)
        print(f"wrote {man_path}")
        return
    for path in args:
        print(json.dumps(io_table(path)))


if __name__ == "__main__":
    main()
