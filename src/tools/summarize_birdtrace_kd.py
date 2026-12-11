"""Summarize validation selection, objective sizes and paired post-selection tests."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from audit_confusion import draw
from audit_detector_crop import paired
from PIL import Image, ImageOps
from plot_baseline_epochs import plt, select_korean_font
from torchvision.models import mobilenet_v2
from train_baseline import (
    PREPROCESS,
    ROOT,
    FramePredictor,
    classification_tensor,
    digest,
    prepare,
    write_json,
)

DEFAULT = ROOT / "bird_baseline/experiments/b0-birdtrace-kd"
ARMS = ("KD00", "KD01", "KD02", "KD03")
NAMES = ("KD00 · CE", "KD01 · 로짓", "KD02 · 관계", "KD03 · 로짓+관계")
COLORS = ("#435462", "#2869a5", "#aa6330", "#00786b")


def read(path):
    return json.loads(path.read_bytes())


def grouped_macro_f1(rows, keys, suffix="", reference="KD00", arms=ARMS):
    """Resample complete groups with replacement and score the same resamples for each arm."""
    groups = {group: i for i, group in enumerate(sorted({r["group_id"] for r in rows}))}
    indices = {key: i for i, key in enumerate(keys)}
    # F1 = 2 TP / (true support + number predicted).
    counts = np.zeros((len(groups), len(arms), 2, len(keys)), dtype=np.float64)
    for r in rows:
        truth = indices[r["true_label"]]
        group = groups[r["group_id"]]
        for j, arm in enumerate(arms):
            counts[group, j, 1, truth] += 1
            label = r[arm + suffix]
            if label is None:  # Missed field detections contribute a false negative.
                continue
            pred = indices[label]
            counts[group, j, 0, truth] += 2 * (truth == pred)
            counts[group, j, 1, pred] += 1

    def scores(v):
        tp, denominator = v[..., 0, :], v[..., 1, :]
        return np.divide(
            tp, denominator, out=np.zeros_like(tp), where=denominator > 0
        ).mean(axis=-1)

    actual = scores(counts.sum(0))
    ref = arms.index(reference)
    rng = np.random.default_rng(42)
    dist = []
    for _ in range(100):
        weights = rng.multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=100
        )
        totals = weights @ counts.reshape(len(groups), -1)
        draws = scores(totals.reshape(100, len(arms), 2, len(keys)))
        dist.append(draws - draws[:, [ref]])
    ci = np.quantile(np.concatenate(dist), (0.025, 0.975), axis=0)
    return {
        arm: {
            "student_macro_f1": actual[j],
            "reference": reference,
            "delta_macro_f1": actual[j] - actual[ref],
            "ci95_delta_macro_f1": ci[:, j].tolist(),
            "groups": len(groups),
            "paired_group_bootstrap_draws": 10000,
        }
        for j, arm in enumerate(arms)
    }


def validation_pairs(folder):
    rows = read(folder / "KD00/val_predictions.json")
    joined = {r["photo_id"]: {**r, "KD00": r["predicted_label"]} for r in rows}
    if len(joined) != 1907:
        raise ValueError("Unexpected validation membership")
    for arm in ARMS[1:]:
        other = read(folder / arm / "val_predictions.json")
        if {r["photo_id"] for r in other} != joined.keys() or len(other) != len(joined):
            raise ValueError(f"Different validation IDs for {arm}")
        for r in other:
            dest = joined[r["photo_id"]]
            if any(dest[k] != r[k] for k in ("true_label", "group_id", "sha256")):
                raise ValueError("Validation labels or identities differ")
            dest[arm] = r["predicted_label"]
    paired_rows = list(joined.values())
    keys = [r["key"] for r in read(folder / "KD00/model.json")["classes"]]
    f1 = grouped_macro_f1(paired_rows, keys)
    vs_control = {
        arm: {**paired(paired_rows, "KD00", arm), **f1[arm]} for arm in ARMS[1:]
    }
    combined_vs_logit = {
        **paired(paired_rows, "KD01", "KD03"),
        **grouped_macro_f1(paired_rows, keys, reference="KD01")["KD03"],
    }
    return vs_control, combined_vs_logit


def compare_training_lengths(folder, reference):
    """Pair both schedules on exactly the same photos, reusing their locked validation choices."""
    current = read(folder / "selected.json")
    previous = read(reference / "selected.json")
    if (
        current.get("training_protocol") != "ft30-p5"
        or previous.get("training_protocol", "ft8") != "ft8"
        or current["manifest_sha256"] != previous["manifest_sha256"]
    ):
        raise ValueError(
            "Expected an ft30-p5 run and its ft8 reference on the same manifest"
        )
    result = {
        "reference_selection_sha256": digest(
            (reference / "selected.json").read_bytes()
        ),
        "long_selection_sha256": digest((folder / "selected.json").read_bytes()),
        "long_selected": current["variant"],
        "short_selected": previous["variant"],
        "arms": {},
    }
    keys = [c["key"] for c in read(folder / "KD00/model.json")["classes"]]
    test = [read(p / "postselection/predictions.json") for p in (reference, folder)]
    for arm in ARMS:
        val = [read(p / arm / "val_predictions.json") for p in (reference, folder)]
        by_split = {}
        for split, paired_lists, field in (
            ("val", val, "predicted_label"),
            ("test", test, arm + "_offline"),
        ):
            indices = [{r["photo_id"]: r for r in rows} for rows in paired_lists]
            if (
                any(
                    len(idx) != len(rows)
                    for idx, rows in zip(indices, paired_lists, strict=True)
                )
                or indices[0].keys() != indices[1].keys()
            ):
                raise ValueError(f"Different {split} photo membership for {arm}")
            rows = []
            for pid, a in indices[0].items():
                b = indices[1][pid]
                if (a["true_label"], a["group_id"]) != (b["true_label"], b["group_id"]):
                    raise ValueError(f"Different {split} identity for photo {pid}")
                rows.append(
                    {
                        "true_label": a["true_label"],
                        "group_id": a["group_id"],
                        "ft8": a[field],
                        "ft30-p5": b[field],
                    }
                )
            by_split[split] = {
                **paired(rows, "ft8", "ft30-p5"),
                **grouped_macro_f1(
                    rows, keys, reference="ft8", arms=("ft8", "ft30-p5")
                )["ft30-p5"],
            }
        result["arms"][arm] = by_split
    write_json(folder / "schedule-comparison.json", result)


def plot(metrics, path):
    select_korean_font()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4.0), layout="constrained")
    for (tag, arm), label, color in zip(metrics.items(), NAMES, COLORS, strict=True):
        for ax, stage, title in zip(
            axes[:2],
            ("linear_probe", "full-uniform"),
            ("헤드 학습 · 검증 1,907장", "전체 미세조정 · 검증 1,907장"),
            strict=True,
        ):
            h = [e for e in arm["history"] if e["stage"] == stage]
            ax.plot(
                [e["epoch"] for e in h],
                [e["macro_f1"] for e in h],
                color=color,
                label=label,
                lw=1.6,
                marker="." if stage == "full-uniform" else None,
            )
            ax.set(xlabel="단계 내 epoch", title=title, ylabel="Macro-F1")
            best = arm["selected_epoch"]
            if stage == best["stage"] and arm.get("training_protocol") == "ft30-p5":
                ax.scatter(
                    best["epoch"],
                    best["macro_f1"],
                    marker="*",
                    s=95,
                    color=color,
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=3,
                )
        ft = [e for e in arm["history"] if e["stage"] == "full-uniform"]
        axes[2].plot(
            [e["epoch"] for e in ft],
            [100 * e["train_minus_val_accuracy"] for e in ft],
            color=color,
            lw=1.6,
            marker=".",
        )
    axes[2].set(
        xlabel="전체 미세조정 epoch",
        ylabel="학습과 검증의 정확도 차이 (%p)",
        title="일반화 격차 · 25,200장 / 1,907장",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    axes[1].legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


@torch.inference_mode()
def export_student(folder, selection):
    """Publish the validation-selected distilled student using the existing frame package contract."""
    arm = selection["validation_selected_kd"]
    entry = next(c for c in selection["candidates"] if c["variant"] == arm)
    dest = folder / "selected-kd-model"
    if dest.exists():
        info = read(dest / "model.json")
        if (
            digest((dest / "weights.pt").read_bytes()) != entry["weights_sha256"]
            or digest((dest / "model.torchscript.pt").read_bytes())
            != info["torchscript_sha256"]
            or info["variant"] != arm
        ):
            raise ValueError("Existing selected package differs")
        return
    source = folder / entry["weights"]
    if digest(source.read_bytes()) != entry["weights_sha256"]:
        raise ValueError("Selected checkpoint hash differs")
    lock = read(ROOT / "bird_baseline/B0.lock.json")
    base = ROOT / lock["model_package"]
    metadata = read(folder / arm / "model.json")
    net = mobilenet_v2(weights=None, num_classes=len(metadata["classes"])).eval()
    net.load_state_dict(
        torch.load(source, map_location="cpu", weights_only=True), strict=True
    )
    manifest = ROOT / lock["object_manifest"]
    rows = [
        r
        for l in manifest.read_bytes().splitlines()
        if (r := json.loads(l))["split"] == "val"
    ]
    selected_rows = rows[:: max(1, len(rows) // 5)][:5]
    images = []
    for row in selected_rows:
        p = ROOT / lock["image_root"] / row["relative_path"]
        if digest(p.read_bytes()) != row["sha256"]:
            raise ValueError("Changed verification image")
        with Image.open(p) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGB"))
    x = prepare(
        torch.stack([classification_tensor(im, PREPROCESS) for im in images]), "cpu"
    )
    expected = net(x)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        package = Path(tmp) / "package"
        package.mkdir()
        trace = package / "model.torchscript.pt"
        torch.jit.trace(net, x[:1]).save(str(trace))
        actual = torch.jit.load(str(trace)).eval()(x)
        torch.testing.assert_close(actual, expected)
        sha = digest(trace.read_bytes())
        shutil.copyfile(source, package / "weights.pt")
        write_json(
            package / "model.json",
            {
                **metadata,
                "torchscript_sha256": sha,
                "variant": arm,
                "baseline": "B0",
                "teacher_used_in_training": "BirdTrace FastViT-MA36",
                "teacher_license": "CC BY-NC 4.0",
                "teacher_source": "https://huggingface.co/warden123/BirdTrace-FastViT-MA36-10K",
                "usage": "BirdCam private noncommercial research",
            },
        )
        write_json(
            package / "frame-pipeline.json",
            {**read(base / "frame-pipeline.json"), "torchscript_sha256": sha},
        )
        predictor = FramePredictor(package, detector="raw", device="cpu")
        tops = [predictor.predict_frame(im, topk=1)[0]["index"] for im in images]
        if tops != expected.argmax(1).tolist():
            raise ValueError(
                "FramePredictor disagrees with the selected native student"
            )
        write_json(
            package / "verification.json",
            {
                "validation_photo_ids": [r["photo_id"] for r in selected_rows],
                "native_vs_trace_max_abs": float((actual - expected).abs().max()),
                "FramePredictor_top1": tops,
                "parameters": sum(p.numel() for p in net.parameters()),
                "selection": "validation Macro-F1, then validation CE, among "
                + ", ".join(
                    c["variant"]
                    for c in selection["candidates"]
                    if c["variant"] != "KD00"
                ),
            },
        )
        package.rename(dest)


def summarize(folder):
    chosen = read(folder / "selected.json")
    if len(chosen["candidates"]) != 4:
        raise ValueError("Expected all four completed arms before summarizing")
    runs = {tag: read(folder / tag / "metrics.json") for tag in ARMS}
    vs_control, combined_vs_logit = validation_pairs(folder)
    result = {
        "selection": chosen,
        "validation_paired_vs_KD00": vs_control,
        "validation_KD03_vs_KD01": combined_vs_logit,
        "arms": {},
    }
    for tag, info in runs.items():
        h = info["history"]
        ft = [r for r in h if r["stage"] == "full-uniform"]
        if (
            [r["epoch"] for r in h if r["stage"] == "linear_probe"]
            != list(range(1, 25))
            or [r["epoch"] for r in ft] != list(range(1, len(ft) + 1))
            or len(h) != 24 + len(ft)
            or info["smoke"]
            or info["run_fingerprint"] != chosen["run_fingerprint"]
        ):
            raise ValueError(f"Incomplete or mismatched {tag}")
        if chosen.get("training_protocol", "ft8") == "ft30-p5":
            peak, stale = -float("inf"), 0
            for i, epoch_row in enumerate(ft, 1):
                if epoch_row["macro_f1"] > peak:
                    peak, stale = epoch_row["macro_f1"], 0
                else:
                    stale += 1
                if stale == 5 and i != len(ft):
                    raise ValueError(f"{tag} trained beyond the first patience=5 stop")
            if not (1 <= len(ft) <= 30 and (stale == 5 or len(ft) == 30)):
                raise ValueError(f"Incomplete ft30-p5 training for {tag}")
        elif chosen.get("training_protocol", "ft8") != "ft8" or len(ft) != 8:
            raise ValueError(f"Unexpected training schedule for {tag}")
        selected = info["selected_epoch"]
        e = next(
            row
            for row in h
            if (row["stage"], row["epoch"]) == (selected["stage"], selected["epoch"])
        )
        result["arms"][tag] = {
            "coefficients": info["coefficients"],
            "completed_finetune_epochs": len(ft),
            "selected_epoch": selected,
            "train_accuracy": e["train"]["accuracy"],
            "train_macro_f1": e["train"]["macro_f1"],
            "validation": {
                k: e["validation"][k]
                for k in ("accuracy", "macro_f1", "loss", "teacher_agreement")
            },
            "train_minus_val_accuracy_pp": e["train_minus_val_accuracy"] * 100,
            "selected_optimizer_batches": e["optimizer_batches"],
            "arm_wall_seconds": info["arm_elapsed_seconds"],
            "cuda_memory_bytes": info["cuda_memory_bytes"],
            "median_epoch_seconds": {
                stage: float(
                    np.median([r["elapsed_seconds"] for r in h if r["stage"] == stage])
                )
                for stage in ("linear_probe", "full-uniform")
            },
        }
    # Different arms share a partition and use the same B0 initial seed.
    scores = [runs[t]["validation"]["macro_f1"] for t in ARMS]
    result["macro_f1_factorial_interaction"] = float(np.dot(scores, [1, -1, -1, 1]))
    write_json(folder / "validation-summary.json", result)
    plot(runs, folder / "validation-curves.png")
    torch.set_num_threads(2)
    export_student(folder, chosen)
    final = folder / "postselection/metrics.json"
    if final.exists():
        assessed = read(final)["policies"]
        arm = chosen["validation_selected_kd"]
        classes = read(folder / arm / "model.json")["classes"]
        labels = [r["ko"] for r in classes]
        rows = read(final.parent / "predictions.json")
        keys = [r["key"] for r in classes]
        test_intervals = grouped_macro_f1(rows, keys, "_offline")
        for code, entry in test_intervals.items():
            if not np.isclose(
                entry["student_macro_f1"],
                assessed["offline"]["models"][code]["macro_f1"],
            ):
                raise ValueError("Grouped test F1 disagrees with evaluator")
        test_intervals["KD03_vs_KD01"] = grouped_macro_f1(
            rows, keys, "_offline", reference="KD01"
        )["KD03"]
        write_json(final.parent / "paired-macro-f1.json", test_intervals)
        for policy, title in (
            ("offline", "데이터셋 크롭"),
            ("field_strict", "운영 탐지 포함"),
        ):
            matrix = np.asarray(assessed[policy]["models"][arm]["confusion"])
            strict = policy == "field_strict"
            draw(
                matrix if strict else matrix[:, :-1],
                labels,
                f"{arm} · {title}",
                final.parent / f"confusion-{policy}.png",
                include_misses=strict,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT)
    parser.add_argument(
        "--reference-run",
        type=Path,
        help="Pair ft30-p5 with the original ft8 evaluation",
    )
    args = parser.parse_args()
    summarize(args.run)
    if args.reference_run:
        compare_training_lengths(args.run, args.reference_run)
