"""Generate manifest.json and kernels.md5 for Unlimited-SVG AX8860 kernels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx

ROLES = {
    "prefill": "unlimited_svg_prefill1024.axmodel",
    "prefill256": "unlimited_svg_prefill256.axmodel",
    "prefill64": "unlimited_svg_prefill64.axmodel",
    "verify8": "unlimited_svg_verify8.axmodel",
    "decode": "unlimited_svg_decode1.axmodel",
    "vit.sam_win": "usvg_sam_win.axmodel",
    "vit.sam_glb_pre": "usvg_sam_glb_pre.axmodel",
    "vit.sam_glb_attn": "usvg_sam_glb_attn.axmodel",
    "vit.sam_glb_post": "usvg_sam_glb_post.axmodel",
    "vit.clip_layer": "usvg_clip_layer.axmodel",
    "vit.sam_patch": "usvg_sam_patch.axmodel",
    "vit.sam_win_pack": "usvg_sam_win_pack.axmodel",
    "vit.sam_win_unpack": "usvg_sam_win_unpack.axmodel",
    "vit.sam_neck": "usvg_sam_neck.axmodel",
    "vit.clip_proj": "usvg_clip_proj.axmodel",
}

# ONNX TensorProto elem_type -> AX_ENGINE dtype id (matches babelfish/make_manifest.py & core/manifest.cpp)
DTYPE = {1: 3, 2: 1, 6: 6, 7: 7, 12: 5, 16: 9, 17: 11, 23: 15, 24: 1}
SIZE = {1: 1, 3: 4, 5: 4, 6: 4, 7: 8, 9: 2, 11: 1, 15: 0.5}


def entry(path: Path):
    graph = onnx.load(str(path), load_external_data=False).graph

    def items(values):
        out = []
        for value in values:
            shape = [int(d.dim_value) for d in value.type.tensor_type.shape.dim]
            et = value.type.tensor_type.elem_type
            if et not in DTYPE:
                raise KeyError(f"{path.name}:{value.name} unsupported ONNX elem_type={et}")
            dtype = DTYPE[et]
            count = 1
            for dim in shape:
                count *= dim
            out.append({
                "name": value.name,
                "bytes": int(count * SIZE[dtype]),
                "dtype": dtype,
                "shape": shape,
            })
        return out

    return {"file": path.name, "in": items(graph.input), "out": items(graph.output)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel_dir", type=Path)
    ap.add_argument("--context", type=int, default=32768)
    args = ap.parse_args()
    kernels = {}
    md5_lines = []
    for role, fname in ROLES.items():
        path = args.kernel_dir / fname
        if not path.exists():
            if role in ("prefill256", "prefill64", "verify8"):
                continue
            raise FileNotFoundError(path)
        kernels[role] = entry(path)
        h = hashlib.md5(path.read_bytes()).hexdigest()
        md5_lines.append(f"{h}  {fname}")
        print(f"  {role:18s} -> {fname:36s} in={len(kernels[role]['in']):3d} out={len(kernels[role]['out']):2d}")

    manifest = {
        "format": 1,
        "model": "unlimited_svg",
        "context": args.context,
        "cores": 4,
        "params": {},
        "kv_format": "bf16",
        "kv_scale": 1,
        "kernels": kernels,
    }
    mp = args.kernel_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=1) + "\n")
    md5_lines.append(f"{hashlib.md5(mp.read_bytes()).hexdigest()}  manifest.json")
    (args.kernel_dir / "kernels.md5").write_text("\n".join(md5_lines) + "\n")
    print(f"Wrote {mp} and kernels.md5")


if __name__ == "__main__":
    main()
