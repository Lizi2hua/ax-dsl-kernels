"""Exercise build selection, release identity and the embedded AXModel ABI offline."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
BATCH = "qkv post expert combine attention128 attention512 attention1024 attention2048".split()
WAVE = "attn expand shrink subpixel up down stem up8 up5 up4 up3 res1 res2 res3 res4".split()
MODELS = {f"{folder}/{key}.axmodel" for folder, keys in (("batch", BATCH), ("wave", WAVE)) for key in keys}


def build(*args):
    env = dict(os.environ, PYTHON=sys.executable, PYTHONHASHSEED="123")
    return subprocess.run(["bash", HERE / "build.sh", *args], env=env, capture_output=True, text=True)


class BuildTest(unittest.TestCase):
    def test_profiles_match_runtime_paths(self):
        result = build("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertCountEqual(result.stdout.splitlines(), MODELS)
        for name in ("batch/attention2048", "wave/res4"):
            self.assertEqual(build("--dry-run", "--role", name).stdout.splitlines(), [name + ".axmodel"])
        self.assertNotEqual(build("--dry-run", "--role", "batch/attention256").returncode, 0)

    def test_reject_existing_output_and_unpinned_wheels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "keep"
            marker.write_text("keep")
            existing = build("--wheels", root, root)
            self.assertNotEqual(existing.returncode, 0)
            self.assertIn("exists", existing.stderr)
            self.assertEqual(marker.read_text(), "keep")
            (root / "axnn-9.0-cp313-cp313-linux_x86_64.whl").write_bytes(b"wrong wheel")
            invalid = build("--wheels", root, root / "new")
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("wheel", invalid.stderr)
            self.assertFalse((root / "new").exists())

    @unittest.skipUnless(os.getenv("OMNI_WHEELS"), "set OMNI_WHEELS for two single-profile cold builds")
    def test_compile_one_role_per_family_in_fresh_directories(self):
        sums = {
            name: digest for digest, name in map(str.split, (HERE / "graph.sha256").read_text().splitlines())
        }
        with tempfile.TemporaryDirectory() as tmp:
            for role in ("batch/combine", "wave/up3"):
                with self.subTest(role=role):
                    dest = Path(tmp) / role
                    result = build("--wheels", os.environ["OMNI_WHEELS"], "--role", role, dest)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    name = role + ".axmodel"
                    graph = dest / "speech" / name
                    self.assertEqual(list((dest / "speech").glob("*/*")), [graph])
                    self.assertEqual(hashlib.sha256(graph.read_bytes()).hexdigest(), sums[name])
                    self.assertEqual((dest / "graph.sha256").read_text().split(), [sums[name], name])

    def test_frozen_layouts_cover_all_graphs(self):
        lines = (HERE / "graph.sha256").read_text().splitlines()
        sums = {path: digest for digest, path in map(str.split, lines)}
        self.assertEqual(len(lines), 25)
        self.assertEqual(set(sums), MODELS | {"batch/layout.json", "wave/layout.json"})
        for group in ("batch", "wave"):
            path = f"{group}/layout.json"
            data = (HERE / path).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sums[path])
            layout = json.loads(data)
            for key, spec in layout["graphs"].items():
                self.assertEqual(spec["sha256"], sums[f"{group}/{key}.axmodel"])
            if group == "wave":
                source = (HERE / "src/wave_kernel.py").read_bytes()
                self.assertEqual(hashlib.sha256(source).hexdigest(), layout["source_sha256"])


@unittest.skipUnless(os.getenv("OMNI_SPEECH"), "set OMNI_SPEECH to the original speech directory")
class VerificationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for group in ("batch", "wave"):
            shutil.copytree(Path(os.environ["OMNI_SPEECH"]) / group, self.root / group)

    def verify(self, *flags, valid=True):
        result = subprocess.run(
            [sys.executable, "-B", HERE / "verify.py", *flags, self.root], capture_output=True, text=True
        )
        self.assertEqual(result.returncode == 0, valid, result.stdout + result.stderr)
        return result.stderr

    def test_release_tolerates_other_speech_components(self):
        (self.root / "other").mkdir()
        self.verify()
        self.verify("--abi-only")

    def test_missing_extra_and_wrong_geometry(self):
        extra = self.root / "wave/extra.axmodel"
        extra.touch()
        self.verify("--abi-only", valid=False)
        extra.unlink()
        layout = self.root / "batch/layout.json"
        original = layout.read_bytes()
        layout.write_text(json.dumps(dict(json.loads(original), tile=32)))
        self.verify("--abi-only", valid=False)
        layout.write_bytes(original)
        (self.root / "wave/res4.axmodel").unlink()
        self.verify("--abi-only", valid=False)

    def test_reject_truncated_axmodel_with_filename(self):
        graph = self.root / "wave/attn.axmodel"
        graph.write_bytes(graph.read_bytes()[:19])
        self.assertIn("attn.axmodel", self.verify("--abi-only", valid=False))

    def replace_model(self, name, model, refresh=True):
        path = self.root / (name + ".axmodel")
        data = model.SerializeToString()
        path.write_bytes(data)
        if refresh:
            layout = path.with_name("layout.json")
            info = json.loads(layout.read_bytes())
            info["graphs"][path.stem]["sha256"] = hashlib.sha256(data).hexdigest()
            layout.write_text(json.dumps(info, indent=2) + "\n")

    def test_changed_bytes_require_matching_layout_and_explicit_abi_mode(self):
        import onnx

        model = onnx.load(self.root / "wave/stem.axmodel", load_external_data=False)
        model.doc_string = "local rebuild"
        self.replace_model("wave/stem", model, refresh=False)
        self.verify("--abi-only", valid=False)
        self.replace_model("wave/stem", model)
        self.verify("--abi-only")
        self.verify(valid=False)

    def test_embedded_bindings_cannot_be_relabelled_by_rehashing(self):
        import onnx

        original = (self.root / "batch/qkv.axmodel").read_bytes()
        for change in ("name", "order", "dtype", "shape", "node", "descriptor", "payload"):
            with self.subTest(change=change):
                model = onnx.load_from_string(original)
                graph = model.graph
                if change == "name":
                    graph.output[0].name = "renamed"
                elif change == "order":
                    graph.input.reverse()
                elif change == "dtype":
                    graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.INT32
                elif change == "shape":
                    graph.input[0].type.tensor_type.shape.dim.reverse()
                elif change == "node":
                    graph.node[0].input.reverse()
                elif change == "descriptor":
                    attr = next(a for a in graph.node[0].attribute if a.name == "outputs_info")
                    attr.s = b"{}"
                else:
                    graph.initializer[0].ClearField("raw_data")
                self.replace_model("batch/qkv", model)
                self.assertIn("qkv", self.verify("--abi-only", valid=False))


if __name__ == "__main__":
    unittest.main()
