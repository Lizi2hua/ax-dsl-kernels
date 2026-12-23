"""Verify the M17 Talker and Code Predictor without initializing the NPU runtime."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GRAPHS = {"2048": "m14/2048.axmodel", "head": "m14/head.axmodel", "step": "cp/step.axmodel"}
LAYOUTS = ("m14/layout.json", "cp/layout.json")
ITEMSIZE = {"FLOAT": 4, "BFLOAT16": 2, "INT32": 4}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checksums(path):
    expected = {}
    for line in path.read_text().splitlines():
        digest, name = line.split()
        if name in expected or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid checksum entry for {name}")
        expected[name] = digest
    if expected.keys() != set(GRAPHS.values()) | set(LAYOUTS):
        raise ValueError("expected exactly three graphs and two layouts in the checksum list")
    return expected


def contract():
    # The Talker layout also describes a 512-row probe. Only the fixed M17 set is built.
    expected = checksums(HERE / "graph.sha256")
    for name in LAYOUTS:
        if sha256(HERE / name) != expected[name]:
            raise ValueError(f"{name}: source layout SHA-256 mismatch")
    talker = json.loads((HERE / "m14/layout.json").read_text())
    predictor = json.loads((HERE / "cp/layout.json").read_text())
    if talker["version"] != 1 or predictor["version"] != 1 or predictor["model"] != GRAPHS["step"]:
        raise ValueError("unexpected M17 layout version or predictor path")
    return {"2048": talker["graphs"]["2048"], "head": talker["graphs"]["head"], "step": predictor["io"]}


def check_graph(path, spec):
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    for group, values in (("inputs", graph.input), ("outputs", graph.output)):
        if len(values) != len(spec[group]):
            raise ValueError(f"{path.name}: wrong number of {group}")
        for index, (value, expected) in enumerate(zip(values, spec[group], strict=True)):
            tensor = value.type.tensor_type
            shape = [dim.dim_value for dim in tensor.shape.dim]
            dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
            size = math.prod(shape) * ITEMSIZE.get(dtype, 0)
            actual = dict(name=value.name, dtype=dtype, shape=shape, bytes=size)
            if actual != expected:
                raise ValueError(f"{path.name} {group}[{index}]: expected {expected}, got {actual}")
    print(f"PASS {path.name}  {len(graph.input)} inputs  {len(graph.output)} outputs")


def verify(folder, *, abi_only=False, roles=GRAPHS):
    specs = contract()
    selected = {GRAPHS[role] for role in roles}
    found = {
        str(path.relative_to(folder))
        for group in ("m14", "cp")
        for path in (folder / group).rglob("*.axmodel")
    }
    if found != selected:
        raise ValueError(f"missing or extra M17 graphs: {sorted(found ^ selected)}")
    layouts = {str(Path(name).with_name("layout.json")) for name in selected}
    expected = checksums(HERE / "graph.sha256")
    for name in sorted(layouts if abi_only else layouts | selected):
        if sha256(folder / name) != expected[name]:
            raise ValueError(f"{name}: M17 SHA-256 mismatch")
    for role in roles:
        check_graph(folder / GRAPHS[role], specs[role])
    print("PASS M17 layouts and graph ABI" if abi_only else "PASS M17 layouts, graph ABI and release SHA-256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="speech directory containing m14/ and cp/")
    parser.add_argument(
        "--abi-only", action="store_true", help="allow rebuilt graph bytes, keep layouts pinned"
    )
    args = parser.parse_args()
    verify(args.folder, abi_only=args.abi_only)
