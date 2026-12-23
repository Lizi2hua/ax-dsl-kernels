"""Exercise the public M17 build, layout and release verification contracts offline."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compile_one import arguments
from verify import GRAPHS, HERE as SOURCE, LAYOUTS, check_graph, checksums, contract, verify


class SpeechPackage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="m17-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def launch(self, *args, python=sys.executable, source=SOURCE):
        return subprocess.run(
            ["bash", source / "build.sh", *args],
            env=dict(os.environ, PYTHON=python, PYTHONHASHSEED="17", PYTHONOPTIMIZE="1", PYTHONPATH="unused"),
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    def test_seed_is_fixed_before_python_starts(self):
        probe = self.root / "show-env"
        probe.write_text(
            "#!/bin/sh\nprintenv PYTHONHASHSEED DISABLE_BF16_NMC ENABLE_CROSS_BLOCK_IDMA_PREFETCH\n"
        )
        probe.chmod(0o700)
        result = self.launch("--dry-run", python=probe)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["0", "1", "1"])

    def test_dry_run_selects_only_shipped_graphs(self):
        result = self.launch("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["2048 m14/2048.axmodel 20 7", "head m14/head.axmodel 3 2", "step cp/step.axmodel 18 3"],
        )
        self.assertEqual(self.launch("--dry-run", "--role", "step").stdout, "step cp/step.axmodel 18 3\n")
        self.assertNotEqual(self.launch("--dry-run", "--role", "512").returncode, 0)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_output_is_never_reused(self):
        marker = self.root / "measured"
        marker.write_text("preserve")
        result = self.launch(self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FileExistsError", result.stderr)
        self.assertEqual(list(self.root.iterdir()), [marker])
        self.assertEqual(marker.read_text(), "preserve")

    def test_source_digests_require_exact_coverage(self):
        lines = (SOURCE / "graph.sha256").read_text().splitlines()
        path = self.root / "invalid.sha256"
        for rows in (lines[:-1], lines + lines[:1], ["0  wrong"] + lines[1:]):
            path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                checksums(path)

    def test_changed_source_layout_is_rejected_before_compilation(self):
        source = self.root / "source"
        for name in (*LAYOUTS, "graph.sha256", "verify.py", "build.sh", "build.py"):
            (source / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(SOURCE / name, source / name)
        layout = source / "cp/layout.json"
        data = json.loads(layout.read_text())
        data["members"]["heads"]["offset"] += 2
        layout.write_text(json.dumps(data))
        result = self.launch("--dry-run", source=source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("source layout SHA-256 mismatch", result.stderr)

    def test_worker_rejects_an_unpinned_interpreter(self):
        result = subprocess.run(
            [sys.executable, "-B", SOURCE / "compile_one.py", "head"],
            env=dict(os.environ, PYTHONHASHSEED="1"),
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PYTHONHASHSEED=0", result.stderr)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_layouts_match_the_runtime_banks(self):
        specs = contract()
        talker = json.loads((SOURCE / "m14/layout.json").read_text())
        block = sum(row["bytes"] for row in specs["2048"]["inputs"][5:])
        head = sum(row["bytes"] for row in specs["head"]["inputs"][1:])
        self.assertEqual(20 * block + head, talker["weight_bytes"])
        self.assertEqual(talker["weight_bytes"], 6334717952)
        cp = json.loads((SOURCE / "cp/layout.json").read_text())
        ends = {"cp/params.bin": 0, "cp/controls.bin": 0}
        for member in cp["members"].values():
            self.assertEqual(ends[member["file"]], member["offset"])
            size = {"FLOAT": 4, "BFLOAT16": 2}[member["dtype"]] * math.prod(member["shape"])
            self.assertEqual(size, member["bytes"])
            ends[member["file"]] += size
        self.assertEqual(ends, {"cp/params.bin": 283165696, "cp/controls.bin": 9216})
        for spec in specs["step"]["inputs"][5:-1]:
            member = cp["members"][spec["name"]]
            for key in ("shape", "dtype", "bytes"):
                self.assertEqual(spec[key], member[key])
        self.assertEqual(cp["members"]["heads"]["shape"], [15, *specs["step"]["inputs"][-1]["shape"]])

    def test_compile_arguments_follow_kernel_signatures(self):
        import torch
        from cp.predictor import cp_step
        from m14.talker import decode, final_head

        types = {"FLOAT": torch.float32, "BFLOAT16": torch.bfloat16, "INT32": torch.int32}
        specs = contract()
        for role, kernel in (("2048", decode), ("head", final_head), ("step", cp_step)):
            spec = specs[role]
            tensors = arguments(kernel, spec)
            for tensor, item in zip(tensors, spec["inputs"] + spec["outputs"], strict=True):
                self.assertEqual(list(tensor.shape), item["shape"])
                self.assertEqual(tensor.nbytes, item["bytes"])
                self.assertEqual(tensor.dtype, types[item["dtype"]])
                self.assertTrue(tensor.is_contiguous())
        bad = specs["head"]
        bad["outputs"][0]["bytes"] += 4
        with self.assertRaisesRegex(ValueError, "byte count"):
            arguments(final_head, bad)
        bad["inputs"].reverse()
        with self.assertRaisesRegex(ValueError, "parameters"):
            arguments(final_head, bad)

    def make_abi_fixtures(self):
        def values(records):
            return [
                helper.make_tensor_value_info(
                    t["name"], onnx.TensorProto.DataType.Value(t["dtype"]), t["shape"]
                )
                for t in records
            ]

        for name in LAYOUTS:
            (self.root / name).parent.mkdir()
            shutil.copyfile(SOURCE / name, self.root / name)
        for role, spec in contract().items():
            graph = helper.make_graph([], role, values(spec["inputs"]), values(spec["outputs"]))
            onnx.save(helper.make_model(graph), self.root / GRAPHS[role])

    def test_equal_size_does_not_hide_binding_drift(self):
        self.make_abi_fixtures()
        path = self.root / GRAPHS["2048"]
        spec = contract()["2048"]
        for mutation in ("order", "name", "shape", "dtype", "missing"):
            model = onnx.load(path)
            graph = model.graph
            if mutation == "order":
                # pk and pv have the same storage shape and dtype.
                graph.input[1].name, graph.input[2].name = "pv", "pk"
            elif mutation == "name":
                graph.output[0].name = "unknown"
            elif mutation == "shape":
                graph.input[0].CopyFrom(helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1024, 1]))
            elif mutation == "dtype":
                graph.output[3].type.tensor_type.elem_type = onnx.TensorProto.FLOAT
            else:
                del graph.output[-1]
            changed = self.root / "changed.axmodel"
            onnx.save(model, changed)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                check_graph(changed, spec)

    def test_abi_alone_cannot_identify_the_measured_release(self):
        self.make_abi_fixtures()
        verify(self.root, abi_only=True)
        # Even an adjacent checksum file cannot override the source reference.
        (self.root / "graph.sha256").write_text("")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify(self.root)
        layout = self.root / "cp/layout.json"
        layout.write_bytes(layout.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "layout.json.*SHA-256"):
            verify(self.root, abi_only=True)

    def test_missing_or_extra_graphs_fail(self):
        self.make_abi_fixtures()
        extra = self.root / "m14/512.axmodel"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "extra"):
            verify(self.root)
        extra.unlink()
        (self.root / "cp/step.axmodel").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            verify(self.root, abi_only=True)

    @unittest.skipUnless(os.environ.get("OMNI_SPEECH"), "set OMNI_SPEECH to check the measured model")
    def test_measured_model(self):
        verify(Path(os.environ["OMNI_SPEECH"]))

    @unittest.skipUnless(
        os.environ.get("OMNI_SPEECH_REBUILD") == "1", "set OMNI_SPEECH_REBUILD=1 for a cold build"
    )
    def test_cold_build(self):
        out = self.root / "new output"
        result = self.launch(out)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(checksums(out / "rebuild.sha256"), checksums(SOURCE / "graph.sha256"))
        verify(out / "speech")


if __name__ == "__main__":
    unittest.main()
