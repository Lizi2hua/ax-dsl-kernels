#!/usr/bin/env python3
"""Compile lossless optimized decode_qwen38_blocks for Qwen3.8-Flash-Next (256K, 100% bind.json ABI)."""
import argparse
import json
import os
from pathlib import Path

import onnx
import torch
import axnn.dsl as ax

from quantize_inputs import groups
from qwen38_nvfp4_layout import is_elementwise, scales_shape


def inputs_for_compile(abi, quantized):
    dtypes = {
        1: torch.float32,
        6: torch.int32,
        16: torch.bfloat16,
        17: torch.float8_e4m3fn,
        23: torch.float4_e2m1fn_x2,
    }
    inputs = {}
    for row in abi["inputs"]:
        shape = list(row["dims"])
        if row["dtype"] == 23:
            shape[-1] //= 2
        inputs[row["name"]] = torch.empty(shape, dtype=dtypes[row["dtype"]])
    inputs.update(
        output=torch.empty((8, 248320), dtype=torch.float32),
        next_token_ids=torch.empty((1,), dtype=torch.int32),
        page_capacity=1024,
        expert_topk=10,
        max_id=248319,
    )
    if quantized:
        for prefix, layers, specs in groups(abi):
            stack = (layers,) if prefix != "final_gr" else ()
            for name, output_shape in specs.items():
                shape = (*output_shape[:-1], output_shape[-1] // 2)
                dtype = torch.uint8 if is_elementwise(name) else torch.float4_e2m1fn_x2
                inputs[f"{prefix}_{name}"] = torch.empty((*stack, *shape), dtype=dtype)
                scale = scales_shape(name, output_shape)
                inputs[f"{prefix}_nvfp4_scale_{name}"] = torch.empty(
                    (*stack, *scale), dtype=torch.float8_e4m3fn
                )
            inputs[f"{prefix}_nvfp4_scales2"] = torch.empty((*stack, len(specs)), dtype=torch.float32)
    return inputs


def main(args):
    if os.environ.get("AX_DSL_NATIVE_DIR"): ax.__path__.insert(0, os.environ["AX_DSL_NATIVE_DIR"])
    import axnn.dsl.cache as _ax_cache
    import axnn.yamain.command.version as _ax_ver
    _ax_ver.version = lambda: "up1214-q38fn-opt"
    _ax_ver.commit = lambda: "1e41fafd7c"
    _ax_cache.version = lambda: "up1214-q38fn-opt"
    _ax_cache.commit = lambda: "1e41fafd7c"
    from ax_kernels.models.qwen38_decode import decode_qwen38_blocks
    from axnn.dsl.builder_ import KernelBuilder

    def publish_axmodel(directory, path):
        directory.mkdir(parents=True, exist_ok=True)
        graph = onnx.load(path).graph
        (directory / "onnx-io.json").write_text(
            json.dumps(
                {
                    "inputs": [
                        {
                            "name": item.name,
                            "dims": [d.dim_value for d in item.type.tensor_type.shape.dim],
                            "dtype": item.type.tensor_type.elem_type,
                        }
                        for item in graph.input
                    ],
                    "outputs": [item.name for item in graph.output],
                },
                indent=2,
            )
            + "\n"
        )
        (directory / "model-name").write_text(path.name + "\n")
        print("Exported", path, flush=True)
        return graph

    original_compile = KernelBuilder.compile_for_1_chip

    def compile_formal(self):
        self._gen_neusight = False
        original_compile(self)
        formal = args.build / "formal"
        formal.mkdir(parents=True, exist_ok=True)
        path = self.dump_compiled_axmodel(formal / "decode.axmodel")
        publish_axmodel(formal, path)

    KernelBuilder.compile_for_1_chip = compile_formal
    KernelBuilder.dump_compiler_artifacts = lambda self: None

    ax.init(chip_num=1)
    torch.set_num_threads(4)
    abi = json.loads(args.abi.read_text())
    inputs = inputs_for_compile(abi, quantized=True)
    if args.parallel_indexer:
        inputs["parallel_indexer"] = True
    if args.overlap_moe_shared:
        inputs["overlap_moe_shared"] = True
    if args.prefetch_gdn_panels:
        inputs["prefetch_gdn_panels"] = True
    if args.prefetch_vz:
        inputs["prefetch_gdn_vz_rows"] = True

    builder = decode_qwen38_blocks
    builder.cache_path = args.build / "cache"
    builder.dump_path = args.build / "dump"
    builder.cache_path.mkdir(parents=True, exist_ok=True)
    builder.dump_path.mkdir(parents=True, exist_ok=True)
    builder._vet_export = False
    builder._gen_neusight = False
    builder._dump_dsl_perf = False
    print(
        f"Compiling decode_qwen38_blocks: parallel_indexer={args.parallel_indexer} "
        f"overlap_moe_shared={args.overlap_moe_shared} prefetch_gdn_panels={args.prefetch_gdn_panels} "
        f"prefetch_vz={args.prefetch_vz}",
        flush=True,
    )
    builder[4, 4].compile(None, **inputs)
    print("DONE", args.build / "formal/decode.axmodel", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("abi", type=Path)
    p.add_argument("build", type=Path)
    p.add_argument("--parallel-indexer", action="store_true")
    p.add_argument("--overlap-moe-shared", action="store_true")
    p.add_argument("--prefetch-gdn-panels", action="store_true")
    p.add_argument("--prefetch-vz", action="store_true")
    main(p.parse_args())
