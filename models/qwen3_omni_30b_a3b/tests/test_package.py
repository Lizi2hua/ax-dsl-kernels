"""Check build inputs, private operator changes and the ABI without NPU access."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import helper

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
sys.path.insert(0, str(MODEL / "src"))

from build import AX_KERNELS, PROFILES, check_toolchain, prepare
from config import check_config
from verify import MANIFEST, check_graph, sha256, verify


class TestKernelPackage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="omni-build-")
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_build_wrapper_fixes_python_hash_seed(self):
        # The Python command runs before compiler modules are imported.
        probe = self.folder / "python-probe"
        probe.write_text("#!/bin/sh\nprintenv PYTHONHASHSEED\n")
        probe.chmod(0o755)
        result = subprocess.run(
            ["bash", MODEL / "build.sh", "--dry-run"],
            env=dict(os.environ, PYTHON=str(probe), PYTHONHASHSEED="1"),
            cwd=self.folder,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.stdout.strip(), "0")

    def test_dry_run_lists_the_complete_graph_set(self):
        result = subprocess.run(
            ["bash", MODEL / "build.sh", "--dry-run"],
            cwd=self.folder,
            env=dict(os.environ, PYTHON=sys.executable),
            check=True,
            capture_output=True,
            text=True,
        )
        rows = [line.split() for line in result.stdout.splitlines()]
        self.assertEqual(len(rows), 16)
        self.assertEqual({r[0]: r[1] for r in rows}, {k: v["file"] for k, v in MANIFEST["kernels"].items()})
        self.assertFalse(list(self.folder.iterdir()))

    def test_expected_bindings_cover_deepstack_and_kv(self):
        profiles = {
            "prefill": (4096, 256),
            "prefill_tiny": (256, 1),
            "prefill_512": (512, 1),
            "prefill_small": (1024, 1),
            "prefill_1280": (1280, 1),
            "prefill_medium": (1536, 1),
            "prefill_2048": (2048, 1),
            "prefill_last": (4096, 1),
            "decode": (1, 1),
        }
        for role, (rows, heads) in profiles.items():
            with self.subTest(role=role):
                self.assertEqual(PROFILES[role][:2], (rows, heads))
                inputs = {x["name"]: x["shape"] for x in MANIFEST["kernels"][role]["in"]}
                self.assertEqual(inputs["x"], [rows, 2048])
                self.assertEqual(inputs["head_x"], [heads, 2048])
                self.assertEqual(inputs["g0_kv0"], [128, 2, 4, 256, 128])
                self.assertEqual(inputs["indices"], [128])
                if role != "decode":
                    self.assertEqual(inputs["deepstack"], [3, rows, 2048])
                else:
                    self.assertEqual(inputs["g7_kv5"], [128, 2, 4, 256, 128])
                    self.assertEqual(inputs["head_ids"], [1])
                    self.assertEqual(inputs["head_vmax"], [1])
                    self.assertEqual(inputs["head_logits"], [1, 152064])
        for role, batch in (("decode.batch4", 4), ("decode.batch", 8), ("decode.batch16", 16)):
            with self.subTest(role=role):
                self.assertEqual(PROFILES[role][:2], (batch, batch))
                inputs = {x["name"]: x["shape"] for x in MANIFEST["kernels"][role]["in"]}
                self.assertEqual(inputs["x"], [batch, 2048])
                self.assertEqual(inputs["indptr"], [batch + 1])
                self.assertEqual(inputs["valid_kv_len"], [batch])
                self.assertEqual(inputs["cache_location"], [batch, 2])
                self.assertEqual(inputs["head_ids"], [batch])
                self.assertEqual(inputs["head_top_vals"], [batch])
                self.assertEqual(inputs["head_logits"], [batch, 152064])
                self.assertEqual(inputs["g0_kv0"], [128, 2, 4, 256, 128])
                self.assertEqual(inputs["g7_kv5"], [128, 2, 4, 256, 128])
        for role, patches in (("vit_512", 512), ("vit_1024", 1024), ("vit", 1536)):
            with self.subTest(role=role):
                inputs = {x["name"]: x["shape"] for x in MANIFEST["kernels"][role]["in"]}
                self.assertEqual(inputs["px"], [patches, 768])
                self.assertEqual(inputs["cos"], [patches, 36])

    def test_mismatched_tower_shapes_are_rejected(self):
        for tower, field, value in [
            ("text_config", "num_experts", 16),
            ("vision_config", "depth", 22),
            ("vision_config", "deepstack_visual_indexes", [8, 16]),
            ("audio_config", "num_mel_bins", 80),
        ]:
            data = json.loads((MODEL / "cfg/config.json").read_text())
            check_config(data)
            data["thinker_config"][tower][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_config(data)

    def test_reject_bad_operator_wheel_before_extraction(self):
        wheel = self.folder / AX_KERNELS
        wheel.write_bytes(b"wrong release")
        dest = self.folder / "overlay"
        with self.assertRaises(ValueError):
            prepare(wheel, dest, "decode")
        self.assertFalse(dest.exists())

    def test_embedded_io_is_checked_even_when_names_and_byte_counts_match(self):
        # A metadata-only test graph is sufficient to exercise ONNX I/O extraction.
        spec = MANIFEST["kernels"]["prefill_tiny"]
        types = {3: 1, 6: 6, 9: 16, 11: 17, 15: 23}

        def values(direction):
            return [
                helper.make_tensor_value_info(v["name"], types[v["dtype"]], v["shape"])
                for v in spec[direction]
            ]

        path = self.folder / spec["file"]

        def save(inputs):
            onnx.save(helper.make_model(helper.make_graph([], "test", inputs, values("out"))), path)

        inputs = values("in")
        save(inputs)
        check_graph(path, "prefill_tiny")
        save([inputs[1], inputs[0], *inputs[2:]])
        with self.assertRaises(ValueError):
            check_graph(path, "prefill_tiny")
        inputs[0] = helper.make_tensor_value_info("x", 16, [2048, 256])
        save(inputs)
        with self.assertRaises(ValueError):
            check_graph(path, "prefill_tiny")

    def test_release_rejects_extra_or_damaged_graphs(self):
        shutil.copyfile(MODEL / "manifest.json", self.folder / "manifest.json")
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            verify(self.folder)
        for spec in MANIFEST["kernels"].values():
            (self.folder / spec["file"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(self.folder)
        (self.folder / "extra.axmodel").touch()
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            verify(self.folder)

    @unittest.skipUnless(os.environ.get("OMNI_WHEELS"), "set OMNI_WHEELS to check the private overlays")
    def test_operator_trees_match_the_compiled_variants(self):
        wheels = Path(os.environ["OMNI_WHEELS"])
        check_toolchain(wheels)
        attention = "5b54273afaf7f5f0bcdaf1810c9674662e40250da3548ced719dfaa17f231dbb"
        for role in PROFILES:
            dest = self.folder / role
            prepare(wheels / AX_KERNELS, dest, role)
            if role.startswith("prefill"):
                expected = (
                    "ab8ad585161d50a78ca041d740f7b1c47f3b4c87623415f7cd0af7e68250b8d7"
                    if role in ("prefill", "prefill_tiny")
                    else "b96d311237e24993686815bcaaab86714faaee9bf19569ec205e9bd948d47a75"
                )
                pair = (attention, expected)
            elif role.startswith("decode"):
                pair = (
                    "d599e2f1b4d2da34607abeeb776e9457455d355dc9986d770ebfb7e26b08f171",
                    "098c403f3674015a15491d4769f6004fd5b4e94b00bb1c68eefeb60112eae012",
                )
            else:
                pair = (
                    "0b3b01540123b926322e576300ab6175d15ff2de9c23a65d6bf2ed6292b19deb",
                    "390f41361c10ace165a76706a677c1166fdccc4d8dcadd918758131504673955",
                )
            self.assertEqual(sha256(dest / "ax_kernels/attention/flash_attn.py"), pair[0])
            self.assertEqual(sha256(dest / "ax_kernels/moe/m_qwen3.py"), pair[1])

    @unittest.skipUnless(
        os.environ.get("OMNI_KERNELS"), "set OMNI_KERNELS to verify the 16 shipped Thinker graphs"
    )
    def test_release_graphs(self):
        verify(Path(os.environ["OMNI_KERNELS"]))


if __name__ == "__main__":
    unittest.main()
