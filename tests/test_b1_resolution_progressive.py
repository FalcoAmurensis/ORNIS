import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import b1_resolution_eval as ev
import b1_resolution_progressive as early


class ProgressiveScoringTest(unittest.TestCase):
    def test_partial_and_final_publications_verify_the_same_photos_and_weights(self):
        tag = ev.STUDENTS[0]
        entry = {
            "id": tag,
            "weights_sha256": "fixture-weights",
            "metrics_sha256": "fixture-training",
        }
        keys = ["a", "b"]
        examples = [
            {
                "class_index": i % 2,
                "photo_id": str(i),
                "group_id": f"g{i}",
                "sha256": f"sha{i}",
                "crop_status": ev.SLICES[i % 3],
            }
            for i in range(4)
        ]
        rows = {
            "train": examples,
            "val": examples,
            "test": examples,
            "field_detected": examples[:2],
            "external": examples[:3],
        }
        outputs, prior = {}, {}
        for split in ev.PANELS:
            n = len(rows[split])
            outputs[split] = (
                np.tile([[0.1, 0.9]], (n, 1)),
                np.ones((n, 3), dtype=np.float32),
            )
            prior[split] = {
                "knn_accuracy": 0.5,
                "knn_correct": 1,
                "knn_k": 5,
                "silhouette_score": 0.125,
            }
        args = SimpleNamespace(device="cpu", batch_size=32)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ev, "archived_outputs", return_value=(outputs, prior)),
        ):
            root = Path(tmp)
            folder = root / "evaluation/rolling" / tag
            folder.mkdir(parents=True)
            ev._json(folder / "selection.json", entry)
            ev.evaluate_cell(root, tag, entry, rows, keys, args, rolling=True)
            self.assertFalse((root / "selection.json").exists())
            self.assertFalse((folder / "metrics.json").exists())
            receipt = early.publish_summary(folder, tag, entry)
            self.assertEqual(
                ev._sha(folder / "metrics.json"), receipt["files"]["metrics.json"]
            )
            self.assertEqual(set(receipt["files"]), set(early.EVIDENCE))
            self.assertEqual(
                ev._read(folder / "metrics.json")["field_strict"]["detector_misses"], 2
            )
            with self.assertRaisesRegex(ValueError, "validation-selected cell"):
                early.publish_summary(
                    folder, tag, {**entry, "weights_sha256": "other-weights"}
                )
            ev._json(root / "selection.json", {"runs": [entry]})
            args.device = "cuda"  # The fixture supplies synthetic archived outputs on both routes.
            # Include one reproducible final prediction change to validate the paired comparison.
            outputs["test"][0][0] = np.array([2.0, 1.0])
            ev.evaluate_cell(root, tag, entry, rows, keys, args)
            with patch.object(early, "freeze", return_value=entry):
                early.compare_final(root, tag)
            result = ev._read(folder / "cpu-vs-final.json")
            self.assertEqual(result["panels"]["test"]["changed_top1"], 1)
            self.assertEqual(result["panels"]["test"]["changed_photo_ids"], ["0"])
            ev._json(folder / "selection.json", {**entry, "weights_sha256": "changed"})
            with self.assertRaisesRegex(ValueError, "validation-selected cell"):
                early.publish_summary(folder, tag, entry)

    def test_cpu_replay_records_numeric_disagreement_and_rejects_mismatched_ids(self):
        rows = [
            {"photo_id": "42", "group_id": "g", "sha256": "h", "training_label": "b"}
        ]
        saved = [
            {
                "photo_id": "42",
                "group_id": "g",
                "sha256": "h",
                "true_label": "b",
                "predicted_label": "a",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "val.json"
            ev._json(path, saved)
            report = ev.validation_replay(
                path, rows, ["a", "b"], [1], require_match=False
            )
            self.assertEqual(report["changed_photo_ids"], ["42"])
            with self.assertRaisesRegex(ValueError, "decisions changed"):
                ev.validation_replay(path, rows, ["a", "b"], [1], require_match=True)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                ev.validation_replay(
                    path,
                    [{**rows[0], "photo_id": "invalid"}],
                    ["a", "b"],
                    [0],
                    require_match=False,
                )


if __name__ == "__main__":
    unittest.main()
