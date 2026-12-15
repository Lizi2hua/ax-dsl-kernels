"""Driver to compile optimized pre_gdn variants using exact manifest.json ABI."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

NPU_DIR = Path("/data/qtang/qwen4-work/prefill_opt/npu_work")
TOOLS_DIR = Path("/data/qtang/qwen4-work/ax-dsl-kernels/models/q4a35/tools")
for p in (
    str(TOOLS_DIR),
    str(NPU_DIR / "r31_variants"),
    str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn"),
    str(NPU_DIR / "sgl-kernel-axera/python"),
    str(NPU_DIR / "ax-kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["Q38_V8G_DIR"] = str(NPU_DIR / "sgl-kernel-axera/python/sgl_kernel_axera/models/qwen38_fn")

import torch
torch.set_grad_enabled(False)
import axnn.dsl as ax

from build_q4a35 import install_mixed, make_tensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("/data/qtang/modelzoo-ax8860/models/Qwen4-35B-A3B-AX8860-llama.cpp/kernels/manifest.json"))
    args = ap.parse_args()

    ax.init(chip_num=1)
    install_mixed(NPU_DIR)

    mod = importlib.import_module("pre_gdn_fused")
    kernel = mod.pre_gdn_fused_kernel[4, 4]
    manifest = json.loads(args.manifest.read_text())["kernels"]["pre_gdn"]
    descs = {d["name"]: d for d in manifest["in"] + manifest["out"]}
    sig = inspect.signature(kernel.func)
    pos_args, kw_args = [], {}
    for pname, param in sig.parameters.items():
        if pname not in descs:
            continue
        t = make_tensor(descs[pname], torch)
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and param.default is inspect.Parameter.empty:
            pos_args.append(t)
        else:
            kw_args[pname] = t

    t0 = time.monotonic()
    built = Path(str(kernel.compile(*pos_args, **kw_args)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built, args.out)
    print(f"COMPILED {args.out} ({args.out.stat().st_size} B) in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
