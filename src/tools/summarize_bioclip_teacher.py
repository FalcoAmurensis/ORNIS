"""Compare BioCLIP and both MobileNetV2 models on the fixed 21-species holdout."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_detector_crop import paired
from evaluate_crop_retraining import score, test_rows
from plot_baseline_epochs import plt, select_korean_font
from train_baseline import ROOT, digest, write_json


def read_inputs(folder):
    lock = json.loads((ROOT / "bird_baseline/phase1-baseline.lock.json").read_bytes())
    manifest = lock["object_manifest"]
    test = test_rows(ROOT / manifest, lock["sha256"][manifest])
    reference_raw = (ROOT / lock["test_predictions"]).read_bytes()
    if digest(reference_raw) != lock["sha256"][lock["test_predictions"]]:
        raise ValueError("Changed Phase 1 reference predictions")
    reference = {r["photo_id"]: r for r in json.loads(reference_raw)}
    package = json.loads((ROOT / lock["model_package"] / "model.json").read_bytes())
    classes = [c["key"] for c in package["classes"]]
    rows = json.loads((folder / "predictions.json").read_bytes())
    ids = [r["photo_id"] for r in rows]
    if len(ids) != len(test) or set(ids) != test.keys():
        raise ValueError("Frozen test membership mismatch")
    for r in rows:
        source, old = test[r["photo_id"]], reference[r["photo_id"]]
        if (
            source["training_label"] != r["true_label"]
            or source["group_id"] != r["group_id"]
            or old["retrained_offline"] != r["phase1_offline"]
            or old["retrained_v0"] != r["phase1_field"]
        ):
            raise ValueError(f"Reference mismatch at photo {r['photo_id']}")
        detected = bool(old["v0_boxes"])
        for model in ("teacher", "phase3", "phase1"):
            if r[f"{model}_offline"] not in classes or (
                r[f"{model}_field"] not in classes
                if detected
                else r[f"{model}_field"] is not None
            ):
                raise ValueError(
                    f"Unknown class or detection mismatch: {r['photo_id']}"
                )

    with np.load(folder / "logits.npz", allow_pickle=False) as saved:
        if saved["classes"].tolist() != classes:
            raise ValueError("Logit class map differs from Phase 1")
        saved_ids = saved["photo_id"].tolist()
        if len(saved_ids) != len(rows) or set(saved_ids) != set(ids):
            raise ValueError("Logit photo membership mismatch")
        position = {pid: i for i, pid in enumerate(saved_ids)}
        order = [position[pid] for pid in ids]
        logits = {}
        for name in ("offline", "field", "phase3_offline", "phase3_field"):
            values = saved[name]
            if values.shape != (len(rows), len(classes)):
                raise ValueError(
                    f"Unexpected logit dimensions for {name}: {values.shape}"
                )
            key = name if name.startswith("phase3_") else "teacher_" + name
            logits[key] = values[order].astype(np.float64)
            eligible = [i for i, r in enumerate(rows) if r[key] is not None]
            scored = logits[key][eligible]
            if not np.isfinite(scored).all():
                raise ValueError(f"Nonfinite logits on classified images in {name}")
            predicted = np.asarray(classes)[scored.argmax(axis=1)]
            if predicted.tolist() != [rows[i][key] for i in eligible]:
                raise ValueError(f"Saved predictions and logits disagree for {name}")
    dates = np.array([test[pid]["observed_on"] or "" for pid in ids])
    return rows, package["classes"], dates, logits


def paired_summary(rows, student, teacher):
    result = paired(rows, student, teacher)
    both = sum(r[student] == r[teacher] == r["true_label"] for r in rows)
    teacher_only, student_only = result["second_only"], result["first_only"]
    errors = len(rows) - both - student_only
    return {
        "both_correct": both,
        "student_only": student_only,
        "teacher_only": teacher_only,
        "both_wrong": errors - teacher_only,
        "fraction_student_errors_teacher_correct": teacher_only / errors
        if errors
        else None,
        "accuracy_delta_pp": result["gain_pp"],
        "group_bootstrap_ci95_pp": result["group_bootstrap_ci95_pp"],
        "groups": result["n_groups"],
    }


def summarize_policy(rows, classes, policy):
    metrics = {}
    for model in ("phase1", "phase3", "teacher"):
        full = score(rows, classes, f"{model}_{policy}")
        metrics[model] = {
            k: full[k] for k in ("images", "correct", "accuracy", "macro_f1", "misses")
        }
    return {
        "models": metrics,
        "teacher_minus": {
            model: paired_summary(rows, f"{model}_{policy}", f"teacher_{policy}")
            for model in ("phase1", "phase3")
        },
    }


def logit_summary(values, truth):
    if not len(truth):
        return {"images": 0}
    shifted = values - values.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    indices = np.arange(len(truth))
    order = np.argsort(-values, axis=1, kind="stable")
    rank = (order == truth[:, None]).argmax(axis=1) + 1
    confidence = np.exp(logp.max(axis=1))
    true_logp = logp[indices, truth]
    result = {
        "images": len(truth),
        "mean_top1_probability": float(confidence.mean()),
        "mean_true_probability": float(np.exp(true_logp).mean()),
        "mean_true_rank": float(rank.mean()),
        "median_true_rank": float(np.median(rank)),
        "nll": float(-true_logp.mean()),
        "top1": float((rank == 1).mean()),
        "top3": float((rank <= 3).mean()),
        "top5": float((rank <= 5).mean()),
    }
    high = confidence >= 0.9
    result["confidence_at_least_0.9"] = {
        "images": int(high.sum()),
        "correct": int((high & (rank == 1)).sum()),
        "accuracy": float((rank[high] == 1).mean()) if high.any() else None,
    }
    return result


def plot_per_class(rows, target):
    select_korean_font()
    rows = sorted(
        rows, key=lambda r: r["teacher_only"] - r["phase3_only"], reverse=True
    )
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, 8))
    left = ax.barh(
        y,
        [-r["phase3_only"] for r in rows],
        color="#566675",
        label="MobileNetV2만 정답",
    )
    right = ax.barh(
        y, [r["teacher_only"] for r in rows], color="#00796b", label="BioCLIP만 정답"
    )
    for bars, key in ((left, "phase3_only"), (right, "teacher_only")):
        ax.bar_label(
            bars,
            labels=[str(r[key]) if r[key] else "" for r in rows],
            padding=3,
            fontsize=8,
        )
    ax.axvline(0, color="#5d626a", lw=0.8)
    ax.set_yticks(y, [f"{r['ko']}  ({r['images']})" for r in rows])
    ax.invert_yaxis()
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(lambda x, pos: f"{abs(x):g}")
    ax.set_xlabel("한 모델만 맞힌 사진 수")
    ax.margins(x=0.11, y=0.02)
    ax.set_title(
        "종별로 어느 모델이 상대의 오답을 보완했나", loc="left", weight="bold", pad=32
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(target, dpi=155, bbox_inches="tight")
    plt.close(fig)


def summarize(folder):
    rows, mapping, dates, logits = read_inputs(folder)
    keys = [c["key"] for c in mapping]
    truth = np.array([keys.index(r["true_label"]) for r in rows])
    hits = np.array([r["phase3_field"] is not None for r in rows])
    full = np.ones(len(rows), dtype=bool)
    recent = dates >= "2024-01-01"
    cohorts = (
        ("offline", "offline", full),
        ("offline_observed_from_2024", "offline", recent),
        ("field_detected", "field", hits),
        ("field_strict", "field", full),
    )
    result = {
        "bootstrap": {
            "unit": "group_id",
            "draws": 10000,
            "seed": 42,
            "interval": "paired percentile",
        },
        "policies": {},
        "softmax_temperature": 1,
        "logit_metrics": {},
    }
    for name, policy, mask in cohorts:
        cohort = [rows[i] for i in np.flatnonzero(mask)]
        result["policies"][name] = summarize_policy(cohort, keys, policy)
        if name == "field_strict":
            continue  # A detector miss has no species logit.
        result["logit_metrics"][name] = {
            model: logit_summary(logits[f"{model}_{policy}"][mask], truth[mask])
            for model in ("phase3", "teacher")
        }
        student_wrong = mask & np.array(
            [r[f"phase3_{policy}"] != r["true_label"] for r in rows]
        )
        result["logit_metrics"][name]["teacher_on_phase3_errors"] = logit_summary(
            logits[f"teacher_{policy}"][student_wrong], truth[student_wrong]
        )

    per_class = []
    for c in mapping:
        cohort = [r for r in rows if r["true_label"] == c["key"]]
        phase3 = np.array([r["phase3_offline"] == c["key"] for r in cohort])
        teacher = np.array([r["teacher_offline"] == c["key"] for r in cohort])
        per_class.append(
            {
                "key": c["key"],
                "ko": c["ko"],
                "images": len(cohort),
                "phase3_correct": int(phase3.sum()),
                "teacher_correct": int(teacher.sum()),
                "phase3_only": int((phase3 & ~teacher).sum()),
                "teacher_only": int((~phase3 & teacher).sum()),
                "both_wrong": int((~phase3 & ~teacher).sum()),
            }
        )
    result["offline_per_class"] = per_class
    expected = result["policies"]["offline"]["teacher_minus"]["phase3"]
    for within, overall in (
        ("phase3_only", "student_only"),
        ("teacher_only", "teacher_only"),
        ("both_wrong", "both_wrong"),
    ):
        if sum(r[within] for r in per_class) != expected[overall]:
            raise ValueError("Per-class counts do not agree with total")
    plot_per_class(per_class, folder / "comparison.png")
    write_json(folder / "summary.json", result)
    print(
        f"Saved {folder / 'summary.json'} and {folder / 'comparison.png'}", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing predictions.json and logits.npz",
    )
    summarize(parser.parse_args().input)
