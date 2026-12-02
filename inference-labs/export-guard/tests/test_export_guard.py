import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch
from torch._dynamo.exc import UserError

from export_guard.bundle import BundleRunner, build_bundle, read_manifest
from export_guard.contract import ShapeContract
from export_guard.model import TinyDecoder, fixture, make_model


class ShapeSpecializedDecoder(TinyDecoder):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits = super().forward(input_ids)
        if input_ids.shape[1] > 32:
            return logits + 1
        return logits


class ExportGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        storage = tempfile.TemporaryDirectory()
        cls.addClassCleanup(storage.cleanup)
        cls.bundle = Path(storage.name) / "tiny-decoder.zip"
        cls.contract = ShapeContract()
        cls.manifest = build_bundle(make_model(), cls.contract, cls.bundle)
        cls.runner = BundleRunner(cls.bundle)

    def test_serialized_graph_reports_parity_and_dynamic_attention(self) -> None:
        manifest = read_manifest(self.bundle)
        self.assertEqual(manifest, self.manifest)
        self.assertIn("aten.scaled_dot_product_attention.default", manifest["graph"]["operators"])
        self.assertEqual(set(manifest["graph"]["range_constraints"].values()),
                         {"VR[2, 4]", "VR[4, 64]"})
        cases = manifest["parity"]["cases"]
        self.assertEqual([tuple(case["shape"]) for case in cases],
                         list(self.contract.verification_shapes()))

    def test_exported_and_fallback_agree_with_original_checkpoint(self) -> None:
        eager = make_model()
        for shape, expected_route in (((4, 64), "exported"),
                                      ((2, 29), "exported"),
                                      ((1, 40), "eager"),
                                      ((8, 96), "eager")):
            with self.subTest(shape=shape):
                inputs = fixture(*shape)
                route, actual = self.runner.run(inputs)
                self.assertEqual(route, expected_route)
                with torch.inference_mode():
                    torch.testing.assert_close(actual, eager(inputs), atol=1e-6, rtol=1e-5)

    def test_bad_shape_is_rejected_before_execution(self) -> None:
        for shape in ((9, 96), (2, 97), (0, 4)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "serving limits"):
                    self.runner.run(fixture(*shape))

    def test_tensor_contract_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "rank-2, int64"):
            self.runner.run(fixture(2, 4).to(torch.float32))
        with self.assertRaisesRegex(ValueError, "fixture vocabulary"):
            self.runner.run(torch.full((2, 4), -1, dtype=torch.int64))

    def test_invalid_contract_cannot_be_constructed(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid batch"):
            ShapeContract(batch_min=1)
        with self.assertRaisesRegex(ValueError, "invalid sequence"):
            ShapeContract(eager_sequence_max=63)

    def test_capture_constraint_failure_preserves_published_bundle(self) -> None:
        before = self.bundle.read_bytes()
        with self.assertRaisesRegex(UserError, "Constraints violated"):
            build_bundle(ShapeSpecializedDecoder().eval(), self.contract, self.bundle)
        self.assertEqual(self.bundle.read_bytes(), before)

    def test_corrupt_program_is_rejected_before_deserialization(self) -> None:
        corrupt_bundle = self.bundle.with_name("damaged.zip")
        with ZipFile(self.bundle) as original, ZipFile(corrupt_bundle, "w") as damaged:
            for name in original.namelist():
                blob = original.read(name)
                damaged.writestr(name, b"altered" if name == "program.pt2" else blob)
        with self.assertRaisesRegex(ValueError, "checksum mismatch for program.pt2"):
            BundleRunner(corrupt_bundle)

    def test_torch_version_mismatch_is_explicit(self) -> None:
        version_bundle = self.bundle.with_name("version-mismatch.zip")
        with ZipFile(self.bundle) as original, ZipFile(version_bundle, "w") as changed:
            for name in original.namelist():
                blob = original.read(name)
                if name == "manifest.json":
                    manifest = json.loads(blob)
                    manifest["torch_version"] = "0.0.0"
                    blob = json.dumps(manifest).encode()
                changed.writestr(name, blob)
        with self.assertRaisesRegex(ValueError, "requires the PyTorch version"):
            BundleRunner(version_bundle)
