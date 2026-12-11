"""Check the frozen Phase 1 artifacts, holdout inputs and reported test scores."""

import argparse
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "bird_baseline/phase1-baseline.lock.json"


def holdout(path):
    retained, counts = {}, Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            split = row["split"]
            counts[split, row["crop_status"] == "no_detection"] += 1
            if split in ("val", "test"):
                key = row["photo_id"]
                if key in retained:
                    raise ValueError(f"Repeated holdout photo {key} in {path}")
                retained[key] = (
                    split,
                    row["training_label"],
                    row["class_index"],
                    row["group_id"],
                    row["observation_id"],
                    row["source_sha256"],
                    row["sha256"],
                )
    return retained, counts


def check_scores(records, labels, field, expected):
    truth = Counter(row["true_label"] for row in records)
    predictions = Counter(row[field] for row in records)
    correct = Counter(row[field] for row in records if row[field] == row["true_label"])
    f1 = sum(2 * correct[k] / (truth[k] + predictions[k]) for k in labels) / len(labels)
    if (
        len(records) != expected["images"]
        or correct.total() != expected["correct"]
        or not isclose(f1, expected["macro_f1"], abs_tol=1e-12)
    ):
        raise ValueError(f"Baseline score mismatch for {field} ({len(records)} photos)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-manifest",
        type=Path,
        help="Also require identical validation and test inputs in a crop manifest",
    )
    args = parser.parse_args()
    lock = json.loads(LOCK.read_bytes())
    for relative, expected in lock["sha256"].items():
        with (ROOT / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {relative}")
    original, counts = holdout(ROOT / lock["object_manifest"])
    for split, sizes in lock["splits"].items():
        if (counts[split, False], counts[split, True]) != (
            sizes["cropped"],
            sizes["fallback"],
        ):
            raise ValueError(f"Unexpected crop / fallback counts for {split}")
    if args.candidate_manifest and holdout(args.candidate_manifest)[0] != original:
        raise ValueError(
            f"Holdout membership or model inputs differ in {args.candidate_manifest}"
        )

    labels = [
        c["key"]
        for c in json.loads((ROOT / lock["model_package"] / "model.json").read_bytes())[
            "classes"
        ]
    ]
    records = json.loads((ROOT / lock["test_predictions"]).read_bytes())
    test_ids = {key for key, identity in original.items() if identity[0] == "test"}
    if {row["photo_id"] for row in records} != test_ids or len(records) != len(
        test_ids
    ):
        raise ValueError(
            "Evaluation does not have one prediction for every frozen test photo"
        )
    for row in records:
        _, label, _, group, _, source_sha, crop_sha = original[row["photo_id"]]
        if (
            row["true_label"],
            row["group_id"],
            row["sha256"],
            row["offline_sha256"],
        ) != (
            label,
            group,
            source_sha,
            crop_sha,
        ):
            raise ValueError(f"Prediction identity mismatch for {row['photo_id']}")
    hits = [r for r in records if r["v0_boxes"]]
    check_scores(records, labels, "retrained_offline", lock["test"]["offline"])
    check_scores(hits, labels, "retrained_v0", lock["test"]["v0_hits_only"])
    check_scores(records, labels, "retrained_v0", lock["test"]["v0_miss_as_error"])
    print(
        f"{lock['id']}: {len(lock['sha256'])} hashes, {len(original)} holdout IDs, "
        f"{len(records)} test predictions, {len(hits)} v0 hits verified"
    )


if __name__ == "__main__":
    main()
