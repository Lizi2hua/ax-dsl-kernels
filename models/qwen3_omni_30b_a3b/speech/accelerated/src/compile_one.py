"""Compile a single fixed ABI from local graph sources and installed toolchain packages."""

import json
from pathlib import Path
import sys

import axnn.dsl as ax
import torch

import kernel18
import wave_kernel


def function(group, key):
    if group == "batch":
        return getattr(kernel18, "attention" if key.startswith("attention") else key)
    return wave_kernel.residual if key.startswith("res") else wave_kernel.dense


def compile_one(role, dest):
    group, key = role.split("/")
    layout = json.loads((Path(__file__).resolve().parents[1] / group / "layout.json").read_bytes())
    spec = layout["graphs"][key]
    types = {"FLOAT": torch.float32, "BFLOAT16": torch.bfloat16, "INT32": torch.int32}
    # Only shapes and dtypes enter the compiler. All learned parameters stay in runtime IO.
    tensors = [torch.empty(v["shape"], dtype=types[v["dtype"]]) for v in spec["inputs"] + spec["outputs"]]
    ax.init(chip_num=1)
    builder = ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        cache_path=Path.cwd() / "cache",
        dump_path=Path.cwd() / "dump",
    )
    kernel = builder(function(group, key))
    model = kernel[4, 4].compile(*tensors)
    Path(model).rename(dest)


if __name__ == "__main__":
    compile_one(sys.argv[1], Path(sys.argv[2]))
