"""Verify the accelerated speech directories without a device or model weights."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYOUTS = {group: json.loads((HERE / group / "layout.json").read_bytes()) for group in ("batch", "wave")}
PROFILES = {
    f"{group}/{key}": spec for group, layout in LAYOUTS.items() for key, spec in layout["graphs"].items()
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def release_digests():
    lines = (HERE / "graph.sha256").read_text().splitlines()
    sums = {name: digest for digest, name in map(str.split, lines)}
    expected = {role + ".axmodel": spec["sha256"] for role, spec in PROFILES.items()}
    for group in LAYOUTS:
        name = f"{group}/layout.json"
        expected[name] = sha256(HERE / name)
    if len(lines) != 25 or sums != expected:
        raise ValueError("source layouts and original checksums disagree")
    return sums


def check_graph(path, spec):
    import onnx
    from google.protobuf.message import DecodeError

    if not 0 < path.stat().st_size < 1024**2:
        raise ValueError(f"{path.name} exceeds the runtime size limits")
    try:
        graph = onnx.load(path, load_external_data=False).graph
    except DecodeError as error:
        raise ValueError(f"{path.name} cannot decode AXModel") from error
    for side, values in (("inputs", graph.input), ("outputs", graph.output)):
        if len(values) != len(spec[side]):
            raise ValueError(f"{path.name} has the wrong number of {side}")
        for i, (value, expected) in enumerate(zip(values, spec[side], strict=True)):
            tensor = value.type.tensor_type
            shape = [dim.dim_value for dim in tensor.shape.dim]
            dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
            size = math.prod(shape) * {"FLOAT": 4, "BFLOAT16": 2, "INT32": 4}.get(dtype, 0)
            actual = dict(name=value.name, shape=shape, dtype=dtype, bytes=size)
            if actual != expected:
                raise ValueError(f"{path.name} {side}[{i}] expected {expected}, got {actual}")

    # AXNN stores one compiled program as an inline UINT8 initializer after the runtime inputs.
    if len(graph.node) != 1 or len(graph.initializer) != 1:
        raise ValueError(f"{path.name} requires a single NPU graph and embedded program")
    node, program = graph.node[0], graph.initializer[0]
    if (
        node.op_type != "neu mode"
        or list(node.input) != [value.name for value in graph.input] + ["npu_0_dot_neu"]
        or list(node.output) != [value.name for value in graph.output]
        or program.name != "npu_0_dot_neu"
        or program.data_type != onnx.TensorProto.UINT8
        or program.data_location == onnx.TensorProto.EXTERNAL
        or not program.raw_data
        or list(program.dims) != [len(program.raw_data)]
    ):
        raise ValueError(f"{path.name} invalid NPU bindings or embedded program")
    # The node repeats the output descriptor in AXNN's internal dtype spelling.
    names = {"FLOAT": "FP32", "INT32": "S32"}
    descriptors = {v["name"]: [names[v["dtype"]], v["shape"]] for v in spec["outputs"]}
    attrs = {attr.name: attr.s for attr in node.attribute}
    try:
        outputs = json.loads(attrs.get("outputs_info", b"null"))
    except ValueError as error:
        raise ValueError(f"{path.name} cannot decode output descriptors") from error
    if outputs != descriptors:
        raise ValueError(f"{path.name} NPU output descriptors disagree with the graph")


def local_layout(folder):
    """Keep the frozen ABI and bind it to the actual local artifact digests."""
    layout = deepcopy(LAYOUTS[folder.name])
    for key, spec in layout["graphs"].items():
        spec["sha256"] = sha256(folder / (key + ".axmodel"))
    return layout


def verify(speech, *, release=True):
    sums = release_digests()
    for group, layout in LAYOUTS.items():
        folder = speech / group
        expected = {key + ".axmodel" for key in layout["graphs"]}
        actual = {path.name for path in folder.glob("*.axmodel")}
        if actual != expected:
            raise ValueError(
                f"{group} missing {sorted(expected - actual)}, extra {sorted(actual - expected)}"
            )
        for key, spec in layout["graphs"].items():
            check_graph(folder / (key + ".axmodel"), spec)
        if json.loads((folder / "layout.json").read_bytes()) != local_layout(folder):
            raise ValueError(f"{group}/layout.json has incorrect geometry, bindings or graph hashes")
        print(f"PASS {group}  {len(expected)} AXModel interfaces and layout")
    if release:
        changed = [name for name, digest in sums.items() if sha256(speech / name) != digest]
        if changed:
            raise ValueError("original SHA-256 mismatch for " + ", ".join(changed))
        print("PASS original SHA-256 for 23 graphs and two layouts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speech", type=Path, help="directory containing batch/ and wave/")
    parser.add_argument(
        "--abi-only", action="store_true", help="allow local graph digests with matching layouts"
    )
    args = parser.parse_args()
    try:
        verify(args.speech, release=not args.abi_only)
    except (OSError, ValueError) as error:
        parser.exit(1, f"FAIL {error}\n")
