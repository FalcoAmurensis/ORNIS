"""Evaluate the frozen bird detector and species model across validation thresholds."""

import json
from collections import Counter

import torch
import torchvision
from audit_detector_crop import (
    DETECTOR_SHA,
    MARGIN,
    OUT,
    SCORE,
    collect,
    load_validation_models,
    metrics,
    paired,
)
from train_baseline import write_json

THRESHOLDS = (0.50, 0.40, 0.30, 0.20, 0.10, 0.05)


def evaluate(records, keys):
    thresholds = {}
    prior = float("inf")
    for threshold in THRESHOLDS:
        scored = []
        hit_counts = Counter()
        new_count = new_roi = new_center = 0
        for r in records:
            is_hit = r["bird_score"] is not None and r["bird_score"] >= threshold
            roi = r["roi"] if is_hit else None
            if is_hit:
                hit_counts[r["true_label"]] += 1
                if r["bird_score"] < prior:
                    new_count += 1
                    new_roi += roi == r["true_label"]
                    new_center += r["center"] == r["true_label"]
            original = (
                r["roi"]
                if r["bird_score"] is not None and r["bird_score"] >= SCORE
                else None
            )
            scored.append(
                {
                    **r,
                    "roi": roi,
                    "roi_or_center": roi or r["center"],
                    "fallback_at_050": original or r["center"],
                }
            )
        total = len(scored)
        hits = sum(hit_counts.values())
        acc = metrics(scored, keys)
        thresholds[f"{threshold:.2f}"] = {
            "total": total,
            "hits": hits,
            "misses": total - hits,
            "coverage": hits / total,
            "conditional_accuracy": acc["roi"]["correct"] / hits if hits else None,
            "strict": acc["roi"],
            "fallback": acc["roi_or_center"],
            "center": acc["center"],
            "vs_center": paired(scored, "center", "roi_or_center"),
            "vs_fallback_at_050": paired(scored, "fallback_at_050", "roi_or_center"),
            "added_since_previous": {
                "photos": new_count,
                "roi_correct": new_roi,
                "center_correct": new_center,
            },
            "per_species": {
                k: {
                    "total": sum(r["true_label"] == k for r in scored),
                    "hits": hit_counts[k],
                    "strict_correct": sum(
                        r["true_label"] == k and r["roi"] == k for r in scored
                    ),
                    "fallback_correct": sum(
                        r["true_label"] == k and r["roi_or_center"] == k for r in scored
                    ),
                }
                for k in keys
            },
        }
        prior = threshold
    return thresholds


def main():
    package, rows, keys, classifier, detector, device = load_validation_models()
    records = collect(
        rows, classifier, detector, keys, device, score_threshold=min(THRESHOLDS)
    )
    archived = json.loads((OUT / "boxes-and-predictions.json").read_bytes())
    if len(records) != len(archived):
        raise ValueError("Archived validation size differs")
    compact = []
    for record, previous in zip(records, archived, strict=True):
        detections = record["bird_detections"]
        best = detections[0] if detections else None
        scored = {
            name: record[name]
            for name in (
                "photo_id",
                "sha256",
                "group_id",
                "true_label",
                "full",
                "center",
                "roi",
                "expanded_xyxy",
            )
        }
        scored["bird_score"] = best["score"] if best else None
        scored["bird_box"] = best["xyxy"] if best else None
        selected = best is not None and best["score"] >= SCORE
        if (
            any(
                record[name] != previous[name]
                for name in ("sha256", "group_id", "true_label", "full", "center")
            )
            or (best if selected else None)
            != next(iter(previous["bird_detections"]), None)
            or (record["roi"] if selected else None) != previous["roi"]
        ):
            raise ValueError(
                f"Archived 0.50 decision differs for photo {record['photo_id']}"
            )
        compact.append(scored)
    result = evaluate(compact, keys)
    write_json(OUT / "thresholds-predictions.json", compact)
    write_json(
        OUT / "thresholds.json",
        {
            "split": "val",
            "manifest_sha256": package["manifest_sha256"],
            "classifier_sha256": package["weights_sha256"],
            "detector_sha256": DETECTOR_SHA,
            "device": str(device),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "box_margin_on_each_side": MARGIN,
            "reproduced_all_archived_decisions_at_0.50": True,
            "thresholds": result,
        },
    )
    for th, row in result.items():
        print(
            th,
            row["hits"],
            row["strict"]["correct"],
            row["fallback"]["correct"],
            row["added_since_previous"],
            flush=True,
        )


if __name__ == "__main__":
    main()
