import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import b1_resolution_eval as study


class ResolutionEvaluationTest(unittest.TestCase):
    def test_field_metrics_count_misses_and_reject_repeated_hits(self):
        rows = [{"photo_id": i, "class_index": y} for i, y in enumerate((0, 1, 1, 0))]
        hits = [rows[0], rows[2]]
        score = study.strict_scores(rows, hits, [0, 0], ["a", "b"])
        self.assertEqual(
            (score["n"], score["correct"], score["detector_misses"]), (4, 1, 2)
        )
        self.assertEqual(score["accuracy"], 0.25)
        self.assertEqual(score["confusion"], [[1, 0, 1], [1, 0, 1]])
        for wrong in (hits[::-1], [hits[0], hits[0]]):
            with self.assertRaisesRegex(ValueError, "once in fixed test order"):
                study.strict_scores(rows, wrong, [0, 0], ["a", "b"])

    def test_npz_validation_rejects_photo_reordering_and_roster_drift(self):
        expected = {
            "photo_id": np.array(["21", "12"]),
            "class_order": np.array(["a", "b"]),
        }
        actual = {
            "photo_id": np.array([21, 12]),
            "class_order": expected["class_order"],
        }
        study.check_identity(actual, expected, expected)
        for key in expected:
            with self.assertRaisesRegex(ValueError, key):
                study.check_identity(
                    {**actual, key: actual[key][::-1]}, expected, expected
                )

    def test_partial_selection_does_not_unlock_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = {
                "seed": 42,
                "manifest_sha256": study.MANIFEST_SHA,
                "class_order": ["a"],
                "runs": [],
            }
            (root / "selection.json").write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, "all eight"):
                study.selection(root, ["a"])

    def test_damaged_completed_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            artifact = dest / "test.npz"
            artifact.write_bytes(b"ok")
            receipt = {
                "binding": {"id": "birdtrace"},
                "files": {"test.npz": hashlib.sha256(b"ok").hexdigest()},
            }
            (dest / "receipt.json").write_text(json.dumps(receipt))
            study.check_receipt(dest, receipt["binding"], ["test.npz"])
            artifact.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                study.check_receipt(dest, receipt["binding"], ["test.npz"])


if __name__ == "__main__":
    unittest.main()
