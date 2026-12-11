"""Tabulate and plot validation scores across data size and fine-tuning scope."""

import argparse
import json

from audit_detector_crop import paired
from plot_baseline_epochs import ROOT, plt, select_korean_font
from train_baseline import write_json

EXPERIMENTS = ROOT / "bird_baseline/experiments"
BASELINE = ROOT / "bird_baseline/v2-object-centric/model-v0-supplement"


def read(path):
    return json.loads(path.read_bytes())


def summary(name, scores, epoch, dataset):
    train = dataset["train"]
    counts = train["per_class_images"].values()
    return {
        "name": name,
        "train_images": train["images"],
        "train_groups": train["groups"],
        "per_class_range": [min(counts), max(counts)],
        "epoch": epoch,
        "accuracy": scores["accuracy"],
        "correct": scores["correct"],
        "macro_f1": scores["macro_f1"],
        "loss": scores["loss"],
        "val_images": scores["images"],
    }


def from_run(folder, variant):
    result = read(folder / variant / "metrics.json")
    shared = read(folder / "shared.json")
    return summary(
        variant,
        result["validation"],
        result["selected_epoch"]["epoch"],
        shared["dataset"],
    )


def compare_validation(reference, path):
    predictions = read(path)
    if len(reference) != len(predictions) or len(
        {r["photo_id"] for r in predictions}
    ) != len(reference):
        raise ValueError("Validation membership changed")
    rows = []
    for row in predictions:
        base = reference[row["photo_id"]]
        if any(row[k] != base[k] for k in ("group_id", "sha256", "true_label")):
            raise ValueError(f"Validation identity mismatch: {row['photo_id']}")
        rows.append({**row, "baseline": base["predicted_label"]})
    return paired(rows, "baseline", "predicted_label")


def summarize_test():
    paths = {
        "current_full": EXPERIMENTS / "phase3/test",
        "expanded_partial": EXPERIMENTS / "phase2/1200/test-partial",
        "expanded_selected": EXPERIMENTS / "phase2/1200/test",
    }
    # Every condition must refer to the same frozen observations and detector misses.
    by_photo = {}
    weights = {}
    for name, folder in paths.items():
        records = read(folder / "predictions.json")
        if len(records) != 1903 or len({r["photo_id"] for r in records}) != len(
            records
        ):
            raise ValueError(f"Test coverage changed in {folder}")
        weights[name] = read(folder / "results.json")["selection"]["weights_sha256"]
        for r in records:
            pid = r["photo_id"]
            identity = {
                key: r[key]
                for key in (
                    "group_id",
                    "true_label",
                    "baseline_field",
                    "baseline_offline",
                )
            }
            row = by_photo.setdefault(pid, dict(identity))
            if any(row[k] != v for k, v in identity.items()) or (
                r["candidate_field"] is None
            ) != (r["baseline_field"] is None):
                raise ValueError(f"Test identity or detection changed for {pid}")
            for key in ("offline", "field"):
                row[f"{name}_{key}"] = r[f"candidate_{key}"]
    records = list(by_photo.values())
    if len(records) != 1903:
        raise ValueError("Test memberships differ")
    effects = {}
    for first, second in (
        ("baseline", "current_full"),
        ("baseline", "expanded_partial"),
        ("baseline", "expanded_selected"),
        ("current_full", "expanded_selected"),
        ("expanded_partial", "expanded_selected"),
    ):
        effects[f"{first}_to_{second}"] = {
            p: paired(records, f"{first}_{p}", f"{second}_{p}")
            for p in ("offline", "field")
        }
    write_json(
        EXPERIMENTS / "paired-test-comparison.json",
        {"weights_sha256": weights, "effects": effects},
    )


def plot(scale, ft, dest):
    select_korean_font()
    plt.rcParams["axes.unicode_minus"] = False
    fig, (sizes, rates) = plt.subplots(1, 2, figsize=(11, 4.7), width_ratios=[1.1, 1])
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.77, wspace=0.27)
    fig.text(
        0.055,
        0.93,
        "데이터 규모와 미세조정에 따른 21종 분류 성능",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.055,
        0.85,
        "동일한 검증 사진 1,907장  ·  Macro-F1  ·  seed 42",
        fontsize=11,
        color="#4b5961",
    )
    color = "#00726d"
    positions = [s["train_images"] / 21 for s in scale]
    scores = [s["macro_f1"] for s in scale]
    sizes.plot(positions, scores, color=color, marker="o", lw=2)
    for x, y in zip(positions, scores, strict=True):
        sizes.annotate(
            f"{y:.4f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center"
        )
    sizes.set_xticks(positions, [f"{round(v):,}" for v in positions])
    sizes.set_xlabel("종당 평균 학습 사진 수 (장)")
    sizes.set_title("마지막 4개 블록 · 균일 학습률", fontsize=12, loc="left")
    for label, marker, tint, names in (
        ("균일 학습률", "o", "#4f6578", ["partial", "full-uniform"]),
        ("LLRD", "D", color, ["partial-llrd", "full-llrd"]),
    ):
        ys = [ft[v]["macro_f1"] for v in names]
        rates.plot([0, 1], ys, color=tint, marker=marker, label=label, lw=2)
        for x, y in enumerate(ys):
            rates.annotate(
                f"{y:.4f}",
                (x, y),
                xytext=(1, 8 if marker == "o" else -14),
                textcoords="offset points",
                ha="center",
                color=tint,
            )
    rates.set_xticks([0, 1], ["마지막 4개 블록", "전체 19개 블록"])
    rates.set_xlim(-0.32, 1.32)
    rates.set_title("기존 학습 사진 14,949장", fontsize=12, loc="left")
    rates.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    all_scores = scores + [r["macro_f1"] for r in ft.values()]
    for ax in (sizes, rates):
        ax.set_ylim(min(all_scores) - 0.012, max(all_scores) + 0.023)
        ax.grid(axis="y", color="#dde3e6")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(dest, dpi=175, facecolor="white")
    plt.close(fig)


def main(sizes):
    baseline = read(BASELINE / "metrics.json")
    base = summary(
        "baseline",
        baseline["metrics"]["val"],
        baseline["selected_epoch"]["epoch"],
        baseline["dataset"],
    )
    curve = [base]
    reference = {
        r["photo_id"]: r
        for r in read(EXPERIMENTS / "phase3/partial/val_predictions.json")
    }
    for size in sizes:
        folder = EXPERIMENTS / "phase2" / str(size)
        row = from_run(folder, "partial")
        if row["per_class_range"] != [size, size]:
            raise ValueError(f"Scale mismatch: {size}")
        row["paired_with_baseline"] = compare_validation(
            reference, folder / "partial/val_predictions.json"
        )
        curve.append(dict(row, name=f"balanced-{size}"))
    curve.sort(key=lambda s: s["train_images"])
    ft = {
        v: from_run(EXPERIMENTS / "phase3", v)
        for v in ("partial", "partial-llrd", "full-uniform", "full-llrd")
    }
    if ft["partial"]["macro_f1"] != base["macro_f1"]:
        raise ValueError("Partial fine-tune replay differs from the locked baseline")
    write_json(
        EXPERIMENTS / "validation-comparison.json", {"scale": curve, "finetuning": ft}
    )
    plot(curve, ft, EXPERIMENTS / "validation-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 900, 1200])
    parser.add_argument(
        "--test", action="store_true", help="Compare pre-selected test predictions"
    )
    args = parser.parse_args()
    if args.test:
        summarize_test()
    else:
        main(args.sizes)
