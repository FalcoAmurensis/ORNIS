"""Compare two classifiers on the frozen v2 test photos with a paired group bootstrap."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "bird_baseline/v2"
COSINE_RUN = V2 / "experiments/cosine-lr1e-3-e30"
BOOTSTRAP_SEED = 42
REPLICATES = 10_000


def read_json(path):
    return json.loads(path.read_bytes())


def index_by_hash(rows):
    indexed = {r["sha256"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Repeated image SHA-256")
    return indexed


def ranked_predictions(path, manifest, classes):
    indexed = index_by_hash(read_json(path))
    if indexed.keys() != manifest.keys():
        raise ValueError(f"{path}: predicted image IDs differ from the test split")
    ranked = []
    for sha, reference in manifest.items():
        row = indexed[sha]
        if row["true_label"] != reference["training_label"]:
            raise ValueError(f"{path}: label mismatch for {sha}")
        if "group_id" in row and row["group_id"] != reference["group_id"]:
            raise ValueError(f"{path}: group mismatch for {sha}")
        keys = [candidate["key"] for candidate in row["top3"]]
        if len(keys) != 3 or len(set(keys)) != 3:
            raise ValueError(f"{path}: expected three distinct predictions for {sha}")
        ranked.append([classes[key] for key in keys])
    return np.array(ranked, dtype=np.int64)


def classification_metrics(truth, ranked, classes):
    n = len(classes)
    cm = np.bincount(n * truth + ranked[:, 0], minlength=n * n).reshape(n, n)
    diagonal = np.diag(cm)
    support = cm.sum(1)
    predicted = cm.sum(0)
    if not support.all():
        raise ValueError("Missing test species")
    f1 = 2 * diagonal / (support + predicted)
    top3_ok = np.any(ranked == truth[:, None], axis=1)
    return {
        "images": int(truth.size),
        "correct": int(diagonal.sum()),
        "accuracy": float(diagonal.sum() / truth.size),
        "top3_correct": int(top3_ok.sum()),
        "top3_accuracy": float(top3_ok.mean()),
        "macro_f1": float(f1.mean()),
    }


def paired_counts(first, second):
    return {
        "images": int(first.size),
        "baseline_correct": int(first.sum()),
        "experiment_correct": int(second.sum()),
        "both_correct": int(np.count_nonzero(first & second)),
        "only_baseline_correct": int(np.count_nonzero(first & ~second)),
        "only_experiment_correct": int(np.count_nonzero(~first & second)),
        "neither_correct": int(np.count_nonzero(~first & ~second)),
        "difference_pp": float(100 * (second.mean() - first.mean())),
    }


def group_bootstrap(groups, first, second):
    # Keep both predictions and every photo in a selected group together.
    ids, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    differences = second.astype(np.int64) - first.astype(np.int64)
    sums = np.bincount(indices, weights=differences)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = np.empty(REPLICATES)
    for start in range(0, REPLICATES, 128):
        stop = min(start + 128, REPLICATES)
        draws = rng.integers(0, len(ids), size=(stop - start, len(ids)))
        bootstrap[start:stop] = 100 * sums[draws].sum(1) / sizes[draws].sum(1)
    return {
        "estimand": "Experiment minus baseline top-1 accuracy, percentage points per photo",
        "method": "Percentile interval; resample test group_id with replacement",
        "groups": len(ids),
        "largest_group_images": int(sizes.max()),
        "replicates": REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "ci95_pp": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def compare(experiment):
    baseline = V2 / "model"
    manifest_bytes = (V2 / "dataset/manifest.jsonl").read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    records = map(json.loads, manifest_bytes.splitlines())
    manifest = index_by_hash([r for r in records if r["split"] == "test"])
    classes = {
        r["key"]: i for i, r in enumerate(read_json(ROOT / "src/bird_data/seed.json"))
    }
    truth = np.array([classes[r["training_label"]] for r in manifest.values()])
    groups = [r["group_id"] for r in manifest.values()]
    first = ranked_predictions(baseline / "test_predictions.json", manifest, classes)
    second = ranked_predictions(experiment / "test_predictions.json", manifest, classes)
    baseline_metrics = classification_metrics(truth, first, classes)
    new_metrics = classification_metrics(truth, second, classes)
    for directory, measured in (
        (baseline, baseline_metrics),
        (experiment, new_metrics),
    ):
        recorded = read_json(directory / "metrics.json")
        if manifest_hash != recorded["manifest_sha256"]:
            raise ValueError(
                f"Frozen manifest differs from the training record: {directory}"
            )
        for key in ("correct", "images", "accuracy", "macro_f1", "top3_accuracy"):
            if not np.isclose(
                measured[key], recorded["metrics"]["test"][key], rtol=0, atol=1e-7
            ):
                raise ValueError(f"{directory}: reported test {key} does not match")
    first_ok = first[:, 0] == truth
    second_ok = second[:, 0] == truth
    frozen = np.array([r.get("v1_split") == "test" for r in manifest.values()])
    return {
        "manifest_sha256": manifest_hash,
        "baseline": baseline_metrics,
        "experiment": new_metrics,
        "paired": paired_counts(first_ok, second_ok),
        "group_bootstrap": group_bootstrap(groups, first_ok, second_ok),
        "subsets": {
            name: paired_counts(first_ok[mask], second_ok[mask])
            for name, mask in (("frozen_v1", frozen), ("new_only", ~frozen))
        },
        "per_species": {
            key: paired_counts(first_ok[truth == i], second_ok[truth == i])
            for key, i in classes.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=COSINE_RUN)
    args = parser.parse_args()
    result = compare(args.experiment)
    output = args.experiment / "paired_comparison.json"
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("baseline", "experiment", "paired", "group_bootstrap")
            }
        )
    )
