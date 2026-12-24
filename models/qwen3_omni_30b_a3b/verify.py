"""Check the 16-graph Qwen3-Omni Thinker kernel set without starting the AX runtime."""

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifest.json").read_text())
# ONNX tensor element type -> (AX runtime dtype, bits per element).
TYPES = {1: (3, 32), 2: (1, 8), 6: (6, 32), 16: (9, 16), 17: (11, 8), 23: (15, 4)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entry(path):
    import onnx

    graph = onnx.load(path, load_external_data=False).graph

    def items(values):
        result = []
        for value in values:
            tensor = value.type.tensor_type
            shape = [int(dim.dim_value) for dim in tensor.shape.dim]
            dtype, bits = TYPES[tensor.elem_type]
            size = math.prod(shape) * bits
            if size <= 0 or size % 8:
                raise ValueError(f"invalid shape for {value.name}: {shape}")
            result.append(dict(name=value.name, bytes=size // 8, dtype=dtype, shape=shape))
        return result

    return {"file": path.name, "in": items(graph.input), "out": items(graph.output)}


def check_graph(path, role):
    actual = entry(path)
    expected = MANIFEST["kernels"][role]
    if actual != expected:
        raise ValueError(f"{role}: graph filename, tensor binding order, name, shape, size or dtype changed")
    print(f"PASS {role}  {len(actual['in'])} inputs  {len(actual['out'])} outputs")


def verify(folder, *, release=True):
    if json.loads((folder / "manifest.json").read_text()) != MANIFEST:
        raise ValueError("manifest does not match Qwen3-Omni Thinker manifest")
    names = {item["file"] for item in MANIFEST["kernels"].values()}
    if {p.name for p in folder.glob("*.axmodel")} != names:
        raise ValueError("missing or extra compiled graphs")
    if release:
        expected = {
            name: digest
            for digest, name in (line.split() for line in (HERE / "graph.sha256").read_text().splitlines())
        }
        if set(expected) != names | {"manifest.json"}:
            raise ValueError("incomplete reference checksum list")
        for name, digest in expected.items():
            if sha256(folder / name) != digest:
                raise ValueError(f"{name}: release SHA-256 mismatch")
    for role, item in MANIFEST["kernels"].items():
        check_graph(folder / item["file"], role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing manifest.json and 16 Thinker AXModels")
    parser.add_argument(
        "--abi-only", action="store_true", help="check a local rebuild without asserting release bytes"
    )
    args = parser.parse_args()
    verify(args.folder, release=not args.abi_only)
