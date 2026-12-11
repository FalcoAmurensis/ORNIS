"""Rebuild test confusion matrices and class-balance statistics from ranked predictions."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations

import numpy as np
from compare_cosine_experiment import (
    COSINE_RUN,
    ROOT,
    V2,
    index_by_hash,
    ranked_predictions,
)
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from plot_baseline_epochs import plt, select_korean_font
from scipy.stats import spearmanr

OUTPUT = V2 / "diagnostics/checklist"


def summarize(matrix, train_counts, keys):
    support = matrix.sum(axis=1)
    recalls = matrix.diagonal() / support
    missed = int(matrix.sum() - matrix.trace())
    directional = sorted(
        (
            {"actual": keys[i], "predicted": keys[j], "count": int(matrix[i, j])}
            for i, j in zip(*matrix.nonzero())
            if i != j
        ),
        key=lambda row: -row["count"],
    )
    pairs = sorted(
        (
            {
                "first": keys[i],
                "second": keys[j],
                "first_to_second": int(matrix[i, j]),
                "second_to_first": int(matrix[j, i]),
                "count": int(matrix[i, j] + matrix[j, i]),
            }
            for i, j in combinations(range(len(keys)), 2)
            if matrix[i, j] + matrix[j, i]
        ),
        key=lambda row: -row["count"],
    )
    return {
        "correct": int(matrix.trace()),
        "errors": missed,
        "counts": matrix.tolist(),
        "row_percent": (100 * matrix / support[:, None]).tolist(),
        "per_class": [
            {
                "key": key,
                "train": train_counts[i],
                "test": int(support[i]),
                "correct": int(matrix[i, i]),
                "recall": float(recalls[i]),
            }
            for i, key in enumerate(keys)
        ],
        "train_count_vs_test_recall_spearman": float(
            spearmanr(train_counts, recalls).statistic
        ),
        "macro_recall": float(recalls.mean()),
        "directional_errors": directional,
        "bidirectional_errors": pairs,
        "top_five_pair_errors": sum(row["count"] for row in pairs[:5]),
        "top_ten_pair_errors": sum(row["count"] for row in pairs[:10]),
    }


def draw(matrix, labels, title, target, *, split="테스트", include_misses=False):
    support = matrix.sum(axis=1)
    shares = matrix / support[:, None]
    xlabels = [*labels, "미검출"] if include_misses else labels
    cmap = LinearSegmentedColormap.from_list(
        "bird_teal", ["#ffffff", "#edf5f4", "#a6d3ce", "#337e78", "#004840"]
    )
    norm = PowerNorm(0.5, vmin=0, vmax=1)
    fig = plt.figure(figsize=(14.3, 14.3))
    axis = fig.add_axes((0.15, 0.138, 0.792, 0.792))
    fig.text(0.15, 0.983, title, weight="bold", fontsize=22, color="#153833", va="top")
    fig.text(
        0.15,
        0.949,
        f"{split} {matrix.sum():,}장   ·   Top-1 정답 {matrix.trace():,}장 ({matrix.trace() / matrix.sum():.1%})"
        + (f"   ·   미검출 {matrix[:, -1].sum():,}장" if include_misses else "")
        + "   ·   각 칸은 사진 수와 실제 종 내 비율   ·   빈칸은 0장",
        fontsize=11.5,
        color="#374e4a",
    )
    axis.imshow(shares, norm=norm, cmap=cmap, interpolation="nearest")
    axis.set_yticks(
        range(len(labels)),
        [f"{name}  ({n})" for name, n in zip(labels, support)],
        fontsize=11,
    )
    axis.set_xticks(
        range(len(xlabels)),
        xlabels,
        fontsize=11,
        rotation=48,
        ha="right",
        rotation_mode="anchor",
    )
    axis.set_ylabel(f"실제 종   ({split} 장수)", fontsize=13, labelpad=11)
    axis.set_xlabel(
        "종 분류 결과" if include_misses else "예측 종", fontsize=13, labelpad=8
    )
    axis.set_xticks(np.arange(len(xlabels) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    if include_misses:
        axis.axvline(len(labels) - 0.5, color="#62493a", linewidth=1.8)
        axis.get_xticklabels()[-1].set_weight("bold")
    axis.grid(which="minor", color="#d6e1df", linewidth=0.6)
    axis.tick_params(which="both", length=0, pad=5)
    for spine in axis.spines.values():
        spine.set_color("#a1b9b3")
    for i, j in zip(*matrix.nonzero()):
        share = shares[i, j]
        dark = share >= 0.42
        axis.text(
            j,
            i - 0.14,
            str(matrix[i, j]),
            va="center",
            ha="center",
            fontsize=11.1,
            weight="bold" if i == j or share >= 0.08 else "normal",
            color="#ffffff" if dark else "#132e2b",
        )
        axis.text(
            j,
            i + 0.19,
            f"{100 * share:.1f}%",
            va="center",
            ha="center",
            fontsize=7.7,
            color="#e6f4f1" if dark else "#435d58",
        )
    fig.savefig(
        target, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.18
    )
    plt.close(fig)


def render_center_crop(test, keys, lookup, labels, train_counts, digest):
    geometry = json.loads((OUTPUT / "geometry-test.json").read_bytes())
    rows = index_by_hash(geometry["per_photo"])
    if rows.keys() != test.keys():
        raise ValueError("Center-crop evaluation differs from test manifest")
    first = ranked_predictions(V2 / "model/test_predictions.json", test, lookup)[:, 0]
    truth = []
    last = []
    for position, (sha, reference) in enumerate(test.items()):
        row = rows[sha]
        if (
            row["true_label"] != reference["training_label"]
            or row["photo_id"] != reference["photo_id"]
            or row["group_id"] != reference["group_id"]
            or lookup[row["letterbox_top1"]] != first[position]
        ):
            raise ValueError(f"Unmatched baseline record {sha}")
        truth.append(lookup[row["true_label"]])
        last.append(lookup[row["crop_top1"]])
    truth = np.array(truth)
    matrices = []
    for name, predictions in (
        ("project_letterbox", first),
        ("torchvision_center_crop", last),
    ):
        matrix = np.bincount(
            truth * len(keys) + predictions, minlength=len(keys) ** 2
        ).reshape(len(keys), len(keys))
        recorded = geometry["metrics"][name]["confusion_true_rows_predicted_columns"]
        if not np.array_equal(matrix, recorded):
            raise ValueError(f"{name}: per-photo records differ from aggregate")
        matrices.append(matrix)
    baseline, cropped = matrices
    delta = cropped - baseline
    errors = [
        {
            "actual": keys[i],
            "predicted": keys[j],
            "letterbox": int(baseline[i, j]),
            "center_crop": int(cropped[i, j]),
            "change": int(delta[i, j]),
        }
        for i, j in zip(*delta.nonzero())
        if i != j
    ]
    result = {
        "manifest_sha256": digest,
        "class_order": keys,
        "species_ko": labels,
        **summarize(cropped, train_counts, keys),
        "correct_changes_per_class": dict(zip(keys, delta.diagonal().tolist())),
        "directional_error_changes": sorted(errors, key=lambda item: item["change"]),
    }
    draw(
        cropped,
        labels,
        "21종 혼동행렬  ·  v2 중앙 크롭",
        OUTPUT / "confusion-v2-centercrop.png",
    )
    (OUTPUT / "confusion-v2-centercrop.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(center_crop=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seed = json.loads((ROOT / "src/bird_data/seed.json").read_bytes())
    keys = [row["key"] for row in seed]
    lookup = {key: i for i, key in enumerate(keys)}
    manifest_bytes = (V2 / "dataset/manifest.jsonl").read_bytes()
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = list(map(json.loads, manifest_bytes.splitlines()))
    train = Counter(
        row["training_label"] for row in manifest if row["split"] == "train"
    )
    test = index_by_hash([row for row in manifest if row["split"] == "test"])
    truth = np.array([lookup[row["training_label"]] for row in test.values()])
    output = {
        "manifest_sha256": digest,
        "class_order": keys,
        "species_ko": [r["ko"] for r in seed],
    }
    select_korean_font()
    if center_crop:
        render_center_crop(
            test,
            keys,
            lookup,
            output["species_ko"],
            [train[key] for key in keys],
            digest,
        )
        return
    for model, title, path in (
        ("v2", "기준 모델 v2", V2 / "model"),
        ("cosine", "코사인 30 epoch", COSINE_RUN),
    ):
        ranked = ranked_predictions(path / "test_predictions.json", test, lookup)
        matrix = np.bincount(
            truth * len(keys) + ranked[:, 0], minlength=len(keys) ** 2
        ).reshape(len(keys), len(keys))
        stored = json.loads((path / "metrics.json").read_bytes())
        if digest != stored["manifest_sha256"] or not np.array_equal(
            matrix, stored["metrics"]["test"]["confusion_true_rows_predicted_columns"]
        ):
            raise ValueError(
                f"Manifest or reconstructed test matrix differs for {model}"
            )
        output[model] = summarize(matrix, [train[key] for key in keys], keys)
        draw(
            matrix,
            output["species_ko"],
            f"21종 혼동행렬  ·  {title}",
            OUTPUT / f"confusion-{model}.png",
        )
    (OUTPUT / "confusion.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--center-crop",
        action="store_true",
        help="Render the paired v2 input-geometry audit",
    )
    main(parser.parse_args().center_crop)
