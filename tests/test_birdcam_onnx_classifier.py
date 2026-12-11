"""Set BIRDCAM_ONNX_EXPORT_PYTHON to a torch ONNX exporter to run the real B0 test."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from birdcam.inference import load_backend
from birdcam.onnx_classifier import export_b0_onnx, normalized_batch
from birdcam.onnx_runtime import check_binding, open_cpu_session
from birdcam.packages import pack_package, read_labels, sha256, unpack_package


class BindingTests(unittest.TestCase):
    def test_rejects_dynamic_or_non_float_bindings(self):
        for dtype, shape in (("tensor(float)", [None, 21]), ("tensor(float16)", [1, 21])):
            with self.subTest(dtype=dtype, shape=shape), self.assertRaisesRegex(ValueError, "Expected fixed FLOAT"):
                check_binding(SimpleNamespace(name="logits", type=dtype, shape=shape),
                              "logits", [1, 21])

    def test_explicit_cuda_request_does_not_fall_back_to_cpu(self):
        with self.assertRaisesRegex(ValueError, "runtime.device"):
            open_cpu_session(Path("missing.onnx"), "cuda")


@unittest.skipUnless(os.getenv("BIRDCAM_ONNX_EXPORT_PYTHON"), "opt-in B0 ONNX exporter and CPU runtime")
class B0OnnxTests(unittest.TestCase):
    def test_package_fixture_and_ranked_cpu_output_against_training(self):
        import torch

        from src.tools.train_baseline import classification_tensor, prepare

        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vectors = root / "vectors"
            package = export_b0_onnx(root / "models", repository, os.environ["BIRDCAM_ONNX_EXPORT_PYTHON"], vectors)
            archive = io.BytesIO()
            pack_package(package, archive)
            restored = root / "download"
            manifest = unpack_package(archive, restored)
            self.assertEqual(manifest["model_file"], "model.onnx")
            self.assertTrue(manifest["private_noncommercial"])
            backend = load_backend(restored, "auto")
            backend.smoke_test()
            self.assertEqual(backend.session.get_providers(), ["CPUExecutionProvider"])
            fixture = json.loads((vectors / "parity.json").read_text(encoding="utf-8"))
            self.assertEqual(fixture["model_sha256"], sha256(restored / manifest["model_file"]))
            for case in fixture["cases"]:
                pixels = vectors / case["input"]
                logits = vectors / case["logits"]
                self.assertEqual(case["input_sha256"], sha256(pixels))
                self.assertEqual(case["logits_sha256"], sha256(logits))
                self.assertEqual(pixels.stat().st_size, 4 * np.prod(fixture["input_shape"]))
                self.assertEqual(logits.stat().st_size, 4 * np.prod(fixture["output_shape"]))
            rgb = np.random.default_rng(99).integers(0, 256, (139, 237, 3), dtype=np.uint8)
            reference_input = prepare(classification_tensor(Image.fromarray(rgb), manifest["preprocessing"])[None], "cpu")
            np.testing.assert_array_equal(normalized_batch(rgb, manifest["preprocessing"]), reference_input.numpy())
            lock = json.loads((repository / "bird_baseline/B0.lock.json").read_text(encoding="utf-8"))
            weights = repository / lock["model_package"] / "model.torchscript.pt"
            reference = torch.jit.load(str(weights), map_location="cpu").eval()
            with torch.inference_mode():
                scores = reference(reference_input)[0].softmax(0).numpy()
            ranked = backend.classify(rgb, len(scores))
            labels = read_labels(restored)
            self.assertEqual(ranked[0]["species_id"], labels[int(scores.argmax())]["species_id"])
            by_id = {r["species_id"]: r["confidence"] for r in ranked}
            np.testing.assert_allclose([by_id[lbl["species_id"]] for lbl in labels], scores,
                                       rtol=2e-4, atol=1e-6)
