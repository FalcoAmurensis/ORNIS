import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from birdcam.export import export_baseline, export_mock
from birdcam.inference import load_backend
from birdcam.packages import pack_package, read_labels, sha256, unpack_package, validate_package


class PackageTests(unittest.TestCase):
    def test_reexport_after_cross_platform_transfer(self):
        with tempfile.TemporaryDirectory() as root:
            _, package = export_mock(root)
            manifest_path = package / "manifest.json"
            manifest = validate_package(package)
            for name in manifest["files"]:
                file = package / name
                content = file.read_text(encoding="utf-8").replace("\n", "\r\n")
                file.write_bytes(content.encode("utf-8"))
                manifest["files"][name] = sha256(file)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            export_mock(root)
            self.assertEqual(validate_package(package), manifest)

    def test_archive_roundtrip_and_immutable_version(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, package = export_mock(root / "models")
            archive = io.BytesIO()
            pack_package(package, archive)
            target = root / "download"
            first = unpack_package(archive, target)
            self.assertEqual(unpack_package(archive, target), first)
            self.assertEqual(read_labels(package), read_labels(target))
            labels = package / "labels.json"
            labels.write_text(labels.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_package(package)
            changed = dict(first, files={**first["files"], labels.name: sha256(labels)})
            (package / "manifest.json").write_text(json.dumps(changed), encoding="utf-8")
            archive = io.BytesIO()
            pack_package(package, archive)
            with self.assertRaisesRegex(ValueError, "different contents"):
                unpack_package(archive, target)
            self.assertEqual(validate_package(target), first)

    def test_indices_do_not_define_observation_species(self):
        with tempfile.TemporaryDirectory() as temp:
            detector, classifier = export_mock(Path(temp))
            rgb = np.zeros((40, 60, 3), dtype=np.uint8)
            rgb[10:20, 20:33, 2] = 255
            self.assertEqual(load_backend(detector).detect(rgb, 0.5), [((20, 10, 33, 20), 0.98)])
            first = load_backend(classifier).classify(rgb, 10)
            self.assertEqual(len(first), 3)
            self.assertEqual(first[0], {"species_id": "birdcam:japanese_tit", "name": "박새", "confidence": 1.0})
            meta = validate_package(classifier)
            labels = read_labels(classifier)
            labels.reverse()
            for i, label in enumerate(labels):
                label["index"] = i
            for name, data in ((meta["labels_file"], labels),
                               (meta["model_file"], {"channel_indices": [2, 1, 0]})):
                path = classifier / name
                path.write_text(json.dumps(data), encoding="utf-8")
                meta["files"][name] = sha256(path)
            (classifier / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(load_backend(classifier).classify(rgb, 1), first[:1])

    def test_incompatible_backend_and_failed_unpack(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            detector, _ = export_mock(root)
            manifest = validate_package(detector)
            manifest["backend"] = "tensorrt"
            (detector / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported inference"):
                load_backend(detector)
            with self.assertRaisesRegex(ValueError, "archive"):
                unpack_package(io.BytesIO(b"truncated package"), root / "missing")
            self.assertFalse((root / "missing").exists())


@unittest.skipUnless(os.environ.get("BIRDCAM_REAL_DEVICE"), "set BIRDCAM_REAL_DEVICE=cpu or cuda")
class RealModelTests(unittest.TestCase):
    def test_pinned_models_and_reference_scores_on_generated_pixels(self):
        import torch
        from PIL import Image
        from src.tools.train_baseline import classification_tensor, prepare

        repository = Path(__file__).resolve().parents[1]
        device = os.environ["BIRDCAM_REAL_DEVICE"]
        source = repository / "bird_baseline/experiments/phase2/1200/test/model"
        rgb = np.random.default_rng(41).integers(0, 256, size=(143, 231, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            detector, classifier = export_baseline(temp, repository)
            pillow_open = Image.open
            hits = load_backend(detector, device).detect(rgb, 0.5)
            self.assertIs(Image.open, pillow_open)
            result = load_backend(classifier, device).classify(rgb, 99)
            meta = json.loads((source / "model.json").read_text(encoding="utf-8"))
            canonical = torch.jit.load(str(source / "model.torchscript.pt"), map_location=device).eval()
            pixels = classification_tensor(Image.fromarray(rgb), meta["preprocessing"])
            with torch.inference_mode():
                expected = canonical(prepare(pixels.unsqueeze(0), device)).softmax(1)[0].cpu().numpy()
            by_id = {row["species_id"]: row["confidence"] for row in result}
            scores = [by_id["birdcam:" + label["key"]] for label in meta["classes"]]
            np.testing.assert_allclose(scores, expected, rtol=2e-4, atol=1e-6)
            self.assertIsInstance(hits, list)
            print(f"{device}: detector_boxes={len(hits)}, classes={len(scores)}, "
                  f"max_abs_error={np.max(np.abs(expected - scores)):.8g}")


if __name__ == "__main__":
    unittest.main()
