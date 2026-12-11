"""Audit the two-arm FT50/P7 extension against its paired FT30/P5 references."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_detector_crop import paired
from birdtrace_kd_cache import CACHE_ROOT, sha, write_json
from birdtrace_kd_taxonomy import ARTIFACT
from matplotlib.lines import Line2D
from PIL import Image, ImageOps
from plot_baseline_epochs import plt, select_korean_font
from summarize_birdtrace_kd import export_student, grouped_macro_f1, read
from train_baseline import ROOT, FramePredictor

BASE = ROOT / "bird_baseline/experiments"
REFERENCE = BASE / "b0-birdtrace-kd-ft30-p5"
CURRENT = BASE / "b0-birdtrace-kd-ft50-p7"
ARMS = ("KD02", "KD03")
FIXED = (
    "seed",
    "batch_size",
    "deterministic",
    "augmentation",
    "optimizer",
    "weight_decay",
    "backbone_lr",
    "head_ft_lr",
    "probe_lr",
    "class_order",
    "manifest_sha256",
    "b0_lock_sha256",
    "cache_metadata_sha256",
    "taxonomy_sha256",
    "split_images",
    "smoke",
    "test_used",
)


def validate_training(folder, reference):
    a, b = (read(p / "controls.json") for p in (reference, folder))
    if a["training_protocol"] != "ft30-p5" or b["training_protocol"] != "ft50-p7":
        raise ValueError("Expected FT30/P5 reference and FT50/P7 extension")
    if any(a[k] != b[k] for k in FIXED) or a["test_used"] or a["smoke"]:
        raise ValueError("Input, split or fixed optimization settings diverged")
    if b["reference_run_fingerprint"] != a["run_fingerprint"] or any(
        sha(reference / name) != expected
        for name, expected in b["source_files_sha256"].items()
    ):
        raise ValueError("The FT30 reference differs from the frozen FT50 inputs")
    cal_old, cal_new = (read(p / "calibration.json") for p in (reference, folder))
    if any(
        cal_old[k] != cal_new[k]
        for k in cal_old
        if k not in {"run_fingerprint", "reference_run_fingerprint", "source"}
    ):
        raise ValueError("Training-only calibration changed in the extension")
    lock = ROOT / "bird_baseline/B0.lock.json"
    paths = {
        "b0_lock_sha256": lock,
        "manifest_sha256": ROOT / read(lock)["object_manifest"],
        "cache_metadata_sha256": CACHE_ROOT / "full/cache.json",
        "taxonomy_sha256": ARTIFACT,
    }
    if any(sha(path) != b[k] for k, path in paths.items()):
        raise ValueError("Frozen data, cache or class mapping changed")
    chosen = read(folder / "selected.json")
    if (
        [c["variant"] for c in chosen["candidates"]] != list(ARMS)
        or chosen["run_fingerprint"] != b["run_fingerprint"]
        or chosen["manifest_sha256"] != b["manifest_sha256"]
    ):
        raise ValueError("Unexpected candidates or run identity")
    ordered = sorted(
        chosen["candidates"],
        key=lambda c: (
            -c["validation"]["macro_f1"],
            c["validation"]["loss"],
            c["variant"],
        ),
    )
    if (
        chosen["variant"] != ordered[0]["variant"]
        or chosen["validation_selected_kd"] != chosen["variant"]
    ):
        raise ValueError("Selection disagrees with frozen validation ranking")

    histories, summary = {}, {}
    for candidate in chosen["candidates"]:
        arm = candidate["variant"]
        old, new = (read(p / arm / "metrics.json") for p in (reference, folder))
        if (
            new["run_fingerprint"] != b["run_fingerprint"]
            or new["weights_sha256"] != candidate["weights_sha256"]
            or sha(folder / candidate["weights"]) != candidate["weights_sha256"]
            or new["coefficients"] != old["coefficients"]
            or new["learning_rates"] != old["learning_rates"]
            or new["selected_epoch"] != candidate["validation"]
        ):
            raise ValueError(f"Inconsistent {arm} objective, selection or checkpoint")
        old_h, new_h = old["history"], new["history"]
        replayed_state = new["prefix_replay"]["selected_reference_state_replay"]
        if (
            replayed_state["epoch"] != old["selected_epoch"]["epoch"]
            or replayed_state["unequal_tensors"] != 0
            or replayed_state["tensors"] == 0
            or replayed_state["reference_sha256"] != sha(reference / arm / "weights.pt")
        ):
            raise ValueError("The prior selected checkpoint did not replay exactly")
        old_ft = [r for r in old_h if r["stage"] == "full-uniform"]
        ft = [r for r in new_h if r["stage"] == "full-uniform"]
        if (
            len(old_h) != 24 + len(old_ft)
            or len(new_h) != 24 + len(ft)
            or len(ft) < len(old_ft)
            or not 1 <= len(ft) <= 50
            or [r["epoch"] for r in ft] != list(range(1, len(ft) + 1))
        ):
            raise ValueError("Unexpected head or fine-tune history")
        for prior, replay in zip(old_h, new_h[: len(old_h)], strict=True):
            # Numerical metrics, batch-level objectives, BN state and splits must replay.
            if {k: v for k, v in prior.items() if k != "elapsed_seconds"} != {
                k: v for k, v in replay.items() if k != "elapsed_seconds"
            }:
                raise ValueError(
                    f"{arm} replay changed at {prior['stage']} {prior['epoch']}"
                )
        peak, stale = -float("inf"), 0
        for row in ft:
            if row["macro_f1"] > peak:
                peak, stale = row["macro_f1"], 0
            else:
                stale += 1
            if stale == 7 and row["epoch"] < len(ft):
                raise ValueError(f"{arm} passed its patience stop")
        if stale != 7 and len(ft) != 50:
            raise ValueError(f"{arm} stopped before the configured limit and patience")
        best = min(new_h, key=lambda r: (-r["macro_f1"], r["loss"]))
        if (best["stage"], best["epoch"]) != (
            new["selected_epoch"]["stage"],
            new["selected_epoch"]["epoch"],
        ):
            raise ValueError(
                "Restored epoch disagrees with recorded validation ranking"
            )
        histories[arm] = (old_ft, ft)
        summary[arm] = {
            "matched_head_epochs": 24,
            "matched_ft_epochs": len(old_ft),
            "previous_best": old["selected_epoch"],
            "selected": new["selected_epoch"],
            "stopped_epoch": len(ft),
            "stop_reason": new["stop_reason"],
            "stale_at_stop": stale,
            "train_minus_val_accuracy_pp_at_best": 100
            * best["train_minus_val_accuracy"],
            "train_minus_val_accuracy_pp_at_stop": 100
            * ft[-1]["train_minus_val_accuracy"],
            "validation_macro_f1_at_stop": ft[-1]["macro_f1"],
            "prefix_replay": new.get("prefix_replay"),
        }
    return chosen, histories, summary, {k: b[k] for k in FIXED}


def plot(histories, arms, path):
    select_korean_font()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(
        2, 2, sharex=True, sharey="row", figsize=(10, 6.2), layout="constrained"
    )
    for col, (arm, (_, ft)) in enumerate(histories.items()):
        color = ("#A35930", "#00776B")[col]
        ep = np.asarray([r["epoch"] for r in ft])
        f1 = 100 * np.asarray([r["macro_f1"] for r in ft])
        gap = 100 * np.asarray([r["train_minus_val_accuracy"] for r in ft])
        a = arms[arm]
        first, best, stop = (
            a["previous_best"]["epoch"],
            a["selected"]["epoch"],
            a["stopped_epoch"],
        )
        ax = axs[0, col]
        ax.plot(ep, f1, color=color, lw=2, marker=".", ms=3)
        ax.scatter(
            first,
            f1[first - 1],
            marker="s",
            facecolor="white",
            edgecolor=color,
            s=65,
            zorder=3,
        )
        ax.scatter(best, f1[best - 1], marker="*", color=color, s=140, zorder=4)
        ax.scatter(stop, f1[stop - 1], marker="x", color="#333333", s=50, zorder=5)
        ax.set_title(f"{arm} · FT30 선택 {first} / FT50 선택 {best} / 종료 {stop}")
        axs[1, col].plot(ep, gap, color=color, lw=2)
        axs[1, col].set_xlabel("미세조정 에폭")
        for axis in axs[:, col]:
            axis.set_xlim(0, 51)
            axis.axvline(30, color="#9BA3AA", linewidth=1, ls=":")
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.2)
    axs[0, 0].set_ylabel("검증 Macro-F1 (%)")
    axs[1, 0].set_ylabel("학습 정확도 - 검증 정확도 (%p)")
    axs[1, 0].legend(
        handles=[
            Line2D(
                [],
                [],
                marker=m,
                color="#385267",
                ls="none",
                markerfacecolor="white" if m == "s" else "#385267",
                label=label,
                markersize=size,
            )
            for m, label, size in (
                ("s", "FT30/P5 선택", 6),
                ("*", "FT50/P7 선택", 9),
                ("x", "FT50/P7 종료", 6),
            )
        ],
        loc="best",
        fontsize=8,
        frameon=False,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def index_rows(rows, expected, key="photo_id"):
    index = {r[key]: r for r in rows}
    if len(index) != len(rows) or len(rows) != expected:
        raise ValueError("Unexpected cohort size or duplicate photos")
    return index


def validation_rows(sources, keys):
    joined = {}
    for name, (folder, arm) in sources.items():
        idx = index_rows(read(folder / arm / "val_predictions.json"), 1907)
        if joined and idx.keys() != joined.keys():
            raise ValueError("Different validation photos")
        for pid, src in idx.items():
            identity = {
                k: src[k] for k in ("photo_id", "group_id", "true_label", "sha256")
            }
            row = joined.setdefault(pid, identity.copy())
            if (
                any(row[k] != val for k, val in identity.items())
                or src["predicted_label"] not in keys
            ):
                raise ValueError("Validation image, class or grouping changed")
            row[name] = src["predicted_label"]
    return list(joined.values())


def heldout_rows(results, sources, policy):
    external = policy == "full_frame"
    member = "sha256" if external else "photo_id"
    merged = {}
    for model, (folder, arm) in sources.items():
        index = results[folder]["external" if external else "test"]
        if merged and merged.keys() != index.keys():
            raise ValueError("Different post-selection photos")
        for pid, item in index.items():
            identity = {k: item[k] for k in ("group_id", "true_label", member)}
            if not external:
                identity.update(
                    {k: item[k] for k in ("teacher_offline", "teacher_field")}
                )
            row = merged.setdefault(pid, identity.copy())
            if any(row[k] != val for k, val in identity.items()):
                raise ValueError(
                    f"Held-out identity or teacher reference differs: {pid}"
                )
            pred = item[f"{arm}_{policy}"]
            if not external and (pred is None) != (row[f"teacher_{policy}"] is None):
                raise ValueError("Student and teacher classify different photos")
            row[model] = pred
    return list(merged.values())


def comparisons(rows, pairs, keys, bootstrap):
    output = {}
    for reference, current in pairs:
        truth = np.asarray([r["true_label"] for r in rows])
        left = np.asarray([r[reference] == r["true_label"] for r in rows])
        right = np.asarray([r[current] == r["true_label"] for r in rows])
        result = {
            "reference": reference,
            "candidate": current,
            "images": len(rows),
            "reference_correct": int(left.sum()),
            "candidate_correct": int(right.sum()),
            "rescues": int((right & ~left).sum()),
            "regressions": int((left & ~right).sum()),
            "net_correct": int(right.sum() - left.sum()),
            "accuracy_delta_pp": 100 * float(right.mean() - left.mean()),
            "per_class": {
                key: {
                    "n": int((truth == key).sum()),
                    "reference_correct": int(left[truth == key].sum()),
                    "candidate_correct": int(right[truth == key].sum()),
                }
                for key in keys
                if (truth == key).any()
            },
        }
        if bootstrap:
            acc = paired(rows, reference, current)
            f1 = grouped_macro_f1(
                rows, keys, reference=reference, arms=(reference, current)
            )[current]
            if not np.isclose(result["accuracy_delta_pp"], acc["gain_pp"]):
                raise ValueError("Group bootstrap and paired count disagree")
            result.update(
                {
                    "accuracy_delta_ci95_pp": acc["group_bootstrap_ci95_pp"],
                    "candidate_macro_f1": f1["student_macro_f1"],
                    "macro_f1_delta": f1["delta_macro_f1"],
                    "macro_f1_delta_ci95": f1["ci95_delta_macro_f1"],
                    "groups": f1["groups"],
                }
            )
        output[f"{current}_vs_{reference}"] = result
    return output


def plot_pairs(stats, pairs, path):
    select_korean_font()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, layout="constrained")
    y = np.arange(len(pairs))
    for ax, (value, interval, factor, title) in zip(
        axes,
        (
            ("accuracy_delta_pp", "accuracy_delta_ci95_pp", 1, "정확도 차이 (%p)"),
            ("macro_f1_delta", "macro_f1_delta_ci95", 100, "Macro-F1 차이 (×100)"),
        ),
        strict=True,
    ):
        ax.axvline(0, color="#52616A", lw=1, ls="--")
        for split, label, offset, color in (
            ("val", "검증 1,907장", -0.20, "#5F7183"),
            ("test", "테스트 1,903장", 0, "#00776B"),
            ("field_detected", "현장 탐지 1,428장", 0.20, "#A35930"),
        ):
            data = [stats[split][f"{new}_vs_{old}"] for old, new in pairs]
            p = np.array([r[value] for r in data]) * factor
            lo, hi = np.array([r[interval] for r in data]).T * factor
            ax.hlines(y + offset, lo, hi, color=color, linewidth=2)
            ax.plot(p, y + offset, "o", ms=4, color=color, label=label)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(
        y,
        [
            f"{new.replace('_', ' ').upper()}\n대 {old.replace('_', ' ').upper()}"
            for old, new in pairs
        ],
        fontsize=8,
    )
    axes[0].invert_yaxis()
    fig.suptitle("같은 사진에서 비교한 변화 · 촬영 그룹 단위 95% 신뢰구간")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(path, dpi=180)
    plt.close(fig)


@torch.inference_mode()
def default_predict_check(folder, selected, records):
    lock = read(ROOT / "bird_baseline/B0.lock.json")
    sample = next(r for r in records if r["teacher_field"] is not None)
    manifest = ROOT / lock["raw_manifest"]
    if sha(manifest) != lock["sha256"][lock["raw_manifest"]]:
        raise ValueError("Raw verification manifest hash changed")
    raw = next(
        r
        for line in manifest.read_bytes().splitlines()
        if (r := json.loads(line))["photo_id"] == sample["photo_id"]
        and r["split"] == "test"
    )
    frame = ROOT / "bird_baseline/v2" / raw["relative_path"]
    if sha(frame) != raw["sha256"]:
        raise ValueError("Verification frame hash changed")
    package = folder / "selected-kd-model"
    predictor = FramePredictor(package, device="cpu")
    with Image.open(frame) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        result = predictor.predict_frame(rgb, topk=3)
        if result["detector"] != "bird-detect-v0" or not result["detections"]:
            raise ValueError(
                "Default detector did not replay the frozen positive example"
            )
        box = result["detections"][0]
        if (
            box["species"]
            != predictor.species_scores([rgb.crop(box["crop_xyxy"])], topk=3)[0]
        ):
            raise ValueError("Default detector returned different scores from its crop")
    expected = sample[selected + "_field"]
    observed = box["species"][0]["key"]
    if observed != expected:
        raise ValueError(
            f"Package default on frozen verification photo: {observed!r} vs {expected!r}"
        )
    return {
        "photo_id": raw["photo_id"],
        "original_sha256": raw["sha256"],
        "detector": result["detector"],
        "detections": len(result["detections"]),
        "top1": observed,
        "frozen_field_top1": expected,
        "top3": [s["key"] for s in box["species"]],
        "crop_xyxy": box["crop_xyxy"],
        "device": "cpu",
    }


def summarize(folder, reference):
    chosen, histories, summary, fixed = validate_training(folder, reference)
    previous = read(reference / "selected.json")
    keys = fixed["class_order"]
    models = {f"ft30_{arm}": (reference, arm) for arm in (*ARMS, previous["variant"])}
    models.update({f"ft50_{arm}": (folder, arm) for arm in ARMS})
    pairs = [(f"ft30_{arm}", f"ft50_{arm}") for arm in ARMS]
    pairs += [
        ("ft50_KD02", "ft50_KD03"),
        ("ft30_" + previous["variant"], "ft50_" + chosen["variant"]),
    ]
    provenance, results = {}, {}
    for path in (reference, folder):
        stage = path / "postselection"
        metrics = read(stage / "metrics.json")
        if (
            metrics["selection_sha256"] != sha(path / "selected.json")
            or metrics["manifest_sha256"] != fixed["manifest_sha256"]
        ):
            raise ValueError(
                "Post-selection metrics reference a different selection or dataset"
            )
        results[path] = {
            "test": index_rows(read(stage / "predictions.json"), 1903),
            "external": index_rows(
                read(stage / "external_predictions.json"), 13, "sha256"
            ),
        }
        provenance[path.name] = {
            k: sha(path / k)
            for k in (
                "controls.json",
                "selected.json",
                "postselection/predictions.json",
                "postselection/external_predictions.json",
                "postselection/metrics.json",
            )
        }
    val = validation_rows(models, keys)
    test = heldout_rows(results, models, "offline")
    fields = heldout_rows(results, models, "field")
    hits = [r for r in fields if r["teacher_field"] is not None]
    if len(hits) != 1428 or not {r["group_id"] for r in val}.isdisjoint(
        r["group_id"] for r in test
    ):
        raise ValueError("Held-out split overlap or changed frozen detector coverage")
    cohorts = {
        "val": val,
        "test": test,
        "field_detected": hits,
        "field_strict": fields,
        "external": heldout_rows(results, models, "full_frame"),
    }
    stats = {
        split: comparisons(rows, pairs, keys, split != "external")
        for split, rows in cohorts.items()
    }
    for path, schedule in ((reference, "ft30"), (folder, "ft50")):
        policies = read(path / "postselection/metrics.json")["policies"]
        for pair in stats["test"].values():
            for role in ("candidate", "reference"):
                prefix, arm = pair[role].split("_")
                if (
                    prefix == schedule
                    and pair[role + "_correct"]
                    != policies["offline"]["models"][arm]["correct"]
                ):
                    raise ValueError("Paired counts disagree with published evaluator")
    plot(histories, summary, folder / "validation-curves.png")
    plot_pairs(stats, pairs, folder / "paired-intervals.png")
    torch.set_num_threads(2)
    export_student(folder, chosen)
    verified = default_predict_check(
        folder, chosen["variant"], results[folder]["test"].values()
    )
    write_json(folder / "selected-kd-model/default-predict-verification.json", verified)
    write_json(
        folder / "schedule-comparison.json",
        {
            "selected": chosen["variant"],
            "ft30_validation_selected": previous["variant"],
            "inputs_and_optimization": fixed,
            "artifacts_sha256": provenance,
            "training": summary,
            "paired_group_bootstrap": {
                "draws": 10000,
                "seed": 42,
                "ci": "2.5 and 97.5 percentiles",
                "macro_f1": "21 project species; missed detections count as false negatives",
                "external": "Counts only: 13 full-frame images of 2 species",
            },
            "splits": stats,
            "export_validation": verified,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=CURRENT)
    cli.add_argument("--reference-run", type=Path, default=REFERENCE)
    args = cli.parse_args()
    summarize(args.run, args.reference_run)
