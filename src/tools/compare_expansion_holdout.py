"""Compare validation-selected students on matching old test images and the added species."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def selected_test(run, manifest):
    selection = json.loads((run / "selected.json").read_bytes())
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != selection["manifest_sha256"]:
        raise ValueError(f"Wrong input manifest for {run}")
    rows = {
        r["photo_id"]: r
        for r in map(json.loads, raw.splitlines())
        if r["split"] == "test"
    }
    records = json.loads((run / "postselection/predictions.json").read_bytes())
    tag = selection["validation_selected_kd"]
    field = tag if isinstance(records, dict) else tag + "_offline"
    records = records["test"] if isinstance(records, dict) else records
    preds = {r["photo_id"]: r for r in records}
    if rows.keys() != preds.keys() or len(records) != len(rows):
        raise ValueError(f"Test predictions and manifest differ for {run}")
    for pid, r in preds.items():
        if (
            rows[pid]["group_id"] != r["group_id"]
            or rows[pid]["training_label"] != r["true_label"]
            or ("sha256" in r and rows[pid]["sha256"] != r["sha256"])
        ):
            raise ValueError(f"Mismatched test photo {pid}")
    return tag, rows, {pid: p[field] for pid, p in preds.items()}


def compare(reference, reference_manifest, expanded, expanded_manifest):
    old_tag, old, before = selected_test(reference, reference_manifest)
    new_tag, new, after = selected_test(expanded, expanded_manifest)
    legacy_keys = {r["training_label"] for r in old.values()}
    matched = {pid for pid, r in new.items() if r["training_label"] in legacy_keys}
    if matched != old.keys():
        raise ValueError(
            "The previous species no longer have exactly the same test membership"
        )
    for pid in matched:
        for field in ("sha256", "source_sha256", "group_id", "training_label"):
            if old[pid][field] != new[pid][field]:
                raise ValueError(
                    f"Previous test input differed at photo {pid}, {field}"
                )
    counts, confusion = {}, Counter()
    repaired = regressed = 0
    for pid, row in new.items():
        target = row["training_label"]
        correct = after[pid] == target
        stats = counts.setdefault(target, Counter())
        stats.update(photos=1, correct=int(correct))
        if pid in old:
            previous = before[pid] == target
            stats.update(previous_correct=int(previous))
            repaired += int(correct and not previous)
            regressed += int(previous and not correct)
        if not correct:
            confusion[target, after[pid]] += 1
    totals = {}
    for label, keys in (
        ("previous_species", legacy_keys),
        ("added_species", counts.keys() - legacy_keys),
    ):
        summary = sum((counts[k] for k in keys), Counter())
        totals[label] = {
            **summary,
            "classes": len(keys),
            "accuracy": summary["correct"] / summary["photos"],
        }
    return {
        "reference_selected_kd": old_tag,
        "expanded_selected_kd": new_tag,
        **totals,
        "matched_images_repaired": repaired,
        "matched_images_regressed": regressed,
        "old_images_predicted_as_added_species": sum(
            after[pid] not in legacy_keys for pid in matched
        ),
        "source_crop_label_and_group_match": len(matched),
        "per_species": counts,
        "most_frequent_confusions": [
            {"true": target, "predicted": pred, "photos": n}
            for (target, pred), n in confusion.most_common(12)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "reference-manifest", "expanded", "expanded-manifest"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = compare(**vars(args))
    out = args.expanded / "postselection" / "holdout-comparison.json"
    tmp = out.with_suffix(".new")
    tmp.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    tmp.replace(out)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("per_species", "most_frequent_confusions")
            }
        )
    )
