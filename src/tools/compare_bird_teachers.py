"""Compare frozen teacher predictions on the same test photos and detector hits."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from evaluate_crop_retraining import score
from plot_baseline_epochs import plt, select_korean_font
from summarize_bioclip_teacher import paired_summary, read_inputs
from train_baseline import ROOT, write_json

EXPERIMENTS = ROOT / "bird_baseline/experiments"
STUDENT = "MobileNetV2 Phase 3"


def merge(reference, candidates):
    base, mapping, dates, _ = read_inputs(reference)
    keys = [c["key"] for c in mapping]
    ids = {r["photo_id"] for r in base}
    policies = {
        policy: [
            {
                "photo_id": r["photo_id"],
                "group_id": r["group_id"],
                "true_label": r["true_label"],
                STUDENT: r[f"phase3_{policy}"],
            }
            for r in base
        ]
        for policy in ("offline", "field")
    }
    for name, folder in candidates.items():
        predictions = json.loads((folder / "predictions.json").read_bytes())
        by_id = {r["photo_id"]: r for r in predictions}
        if by_id.keys() != ids or len(predictions) != len(ids):
            raise ValueError(f"{name} test membership differs")
        with np.load(folder / "logits.npz", allow_pickle=False) as saved:
            order = saved["photo_id"].tolist()
            if (
                len(order) != len(ids)
                or set(order) != ids
                or saved["classes"].tolist() != keys
            ):
                raise ValueError(f"{name} logit identity or class order differs")
            for policy, rows in policies.items():
                values = saved[policy]
                if values.shape != (len(ids), len(keys)):
                    raise ValueError(f"{name} {policy} incorrect logit dimensions")
                for pid, logits in zip(order, values, strict=True):
                    label = by_id[pid][f"teacher_{policy}"]
                    if label is None:
                        if not np.isnan(logits).all():
                            raise ValueError(
                                f"{name} {pid} has scores for a missing box"
                            )
                    elif (
                        not np.isfinite(logits).all()
                        or keys[int(logits.argmax())] != label
                    ):
                        raise ValueError(
                            f"{name} {pid} scores disagree with prediction"
                        )
                for row in rows:
                    r = by_id[row["photo_id"]]
                    if any(r[k] != row[k] for k in ("group_id", "true_label")):
                        raise ValueError(f"{name} {r['photo_id']} mismatch")
                    prediction = r[f"teacher_{policy}"]
                    if (row[STUDENT] is None) != (prediction is None):
                        raise ValueError(f"{name} has different detector hits")
                    row[name] = prediction
    return policies, keys, dates


def chart(results, names, output):
    select_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, policy, title in zip(
        axes,
        ("offline", "field_detected"),
        ("데이터셋 크롭 · 1,903장", "운영 탐지 성공 · 1,428장"),
        strict=True,
    ):
        cohort = results[policy]
        positions = np.arange(len(names))
        pairs = [cohort["vs_student"][name] for name in names]
        left = [-p["student_only"] for p in pairs]
        right = [p["teacher_only"] for p in pairs]
        bars_left = ax.barh(positions, left, color="#ac542f", height=0.47)
        bars_right = ax.barh(positions, right, color="#197768", height=0.47)
        for bars, values in ((bars_left, left), (bars_right, right)):
            ax.bar_label(
                bars, labels=[str(abs(v)) for v in values], padding=3, fontsize=9
            )
        ax.set_yticks(positions, names, fontsize=9)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(lambda value, _: f"{abs(value):.0f}")
        ax.margins(x=0.14, y=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color="#424b52", linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("학생만 정답  ←  사진 수  →  교사만 정답", fontsize=10)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def compare(reference, candidates, output, overlap):
    policies, keys, dates = merge(reference, candidates)
    results = {}
    all_pairs = {}
    offline = policies["offline"]
    cohorts = {
        "offline": offline,
        "field_detected": [r for r in policies["field"] if r[STUDENT] is not None],
        "field_strict": policies["field"],
        "offline_observed_since_2026_02_11": [
            r for r, d in zip(offline, dates, strict=True) if d >= "2026-02-11"
        ],
    }
    if overlap is not None:
        audit = json.loads(overlap.read_bytes())
        matches = {r["photo_id"] for r in audit["match_rows"]}
        if (
            not matches <= {r["photo_id"] for r in offline}
            or len(matches) != audit["matched"]["count"]
        ):
            raise ValueError("Catalogue photo IDs differ from evaluated IDs")
        cohorts["offline_catalog_id_matched"] = [
            r for r in offline if r["photo_id"] in matches
        ]
        cohorts["offline_catalog_id_not_found"] = [
            r for r in offline if r["photo_id"] not in matches
        ]
        matched_groups = {r["group_id"] for r in cohorts["offline_catalog_id_matched"]}
        cohorts["offline_catalog_no_match_in_group"] = [
            r for r in offline if r["group_id"] not in matched_groups
        ]
    for policy, rows in cohorts.items():
        if not rows:
            continue
        present = {r["true_label"] for r in rows}
        metrics = {}
        for model in [STUDENT, *candidates]:
            full = score(rows, keys, model)
            metrics[model] = {
                k: full[k]
                for k in ("images", "correct", "accuracy", "macro_f1", "misses")
            }
            if len(present) != len(keys):
                del metrics[model]["macro_f1"]
        results[policy] = {
            "represented_classes": len(present),
            "models": metrics,
            "vs_student": {
                name: paired_summary(rows, STUDENT, name) for name in candidates
            },
        }
        if policy == "offline":
            all_pairs = [
                {
                    "first": a,
                    "second": b,
                    "second_minus_first": paired_summary(rows, a, b),
                }
                for a, b in combinations(candidates, 2)
            ]
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "comparison.json",
        {"policies": results, "teacher_pairs_offline": all_pairs},
    )
    chart(results, list(candidates), output / "teacher-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=EXPERIMENTS / "bioclip-v1-teacher"
    )
    parser.add_argument(
        "--candidate",
        action="append",
        nargs=2,
        metavar=("LABEL", "DIRECTORY"),
        required=True,
    )
    parser.add_argument(
        "--output", type=Path, default=EXPERIMENTS / "teacher-comparison"
    )
    parser.add_argument(
        "--overlap", type=Path, help="Optional exact photo-ID audit JSON"
    )
    args = parser.parse_args()
    folders = {label: Path(folder) for label, folder in args.candidate}
    if STUDENT in folders or len(folders) != len(args.candidate):
        parser.error("Every model must have a distinct label")
    compare(args.reference, folders, args.output, args.overlap)
