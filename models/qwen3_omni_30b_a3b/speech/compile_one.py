"""Compile one fixed four-core graph in a private working directory."""

import inspect
import os
from pathlib import Path
import sys

from verify import GRAPHS, check_graph, contract


def arguments(kernel, spec):
    import torch

    records = spec["inputs"] + spec["outputs"]
    if list(inspect.signature(kernel).parameters) != [entry["name"] for entry in records]:
        raise ValueError(f"{kernel.__name__}: parameters do not match the ordered M17 bindings")
    types = {"FLOAT": torch.float32, "BFLOAT16": torch.bfloat16, "INT32": torch.int32}
    tensors = []
    for entry in records:
        # Explicit compile reads tensor metadata only. No weights or inference inputs are loaded.
        tensor = torch.empty(entry["shape"], dtype=types[entry["dtype"]], device="cpu")
        if tensor.nbytes != entry["bytes"]:
            raise ValueError(f"invalid byte count for {entry['name']}")
        tensors.append(tensor)
    return tensors


def compile_one(role):
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization or not __debug__:
        raise RuntimeError("use build.sh to start a fresh Python process with PYTHONHASHSEED=0")
    spec = contract()[role]
    import axnn.dsl as ax
    from axnn.backend import BACKEND
    from cp.predictor import cp_step
    from m14.talker import decode, final_head

    kernel = {"2048": decode, "head": final_head, "step": cp_step}[role]
    args = arguments(kernel, spec)
    ax.init(chip_num=1)
    work = Path.cwd()
    cache = work / "cache"
    cache.mkdir()
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        backend=BACKEND.AX8860,
        npu_mode="NPU4",
        enable_cache=False,
        cache_path=cache,
        dump_path=work / "dump",
        use_mlir=False,
    )(kernel)
    binary = Path(builder[4, 4].compile(*args))
    check_graph(binary, spec)
    binary.rename(work / Path(GRAPHS[role]).name)


if __name__ == "__main__":
    compile_one(sys.argv[1])
