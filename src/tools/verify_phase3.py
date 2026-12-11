"""Verify the four FT controls and bootstrap their paired validation differences."""

import argparse
from pathlib import Path

import numpy as np
from plot_baseline_epochs import plt, select_korean_font
from train_baseline import ROOT, WEIGHTS, WEIGHTS_SHA256, digest, torch, write_json
from train_phase_experiments import BASELINE, VARIANTS, read


def load_state(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Unexpected weights: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def compared_states(actual, expected, keys):
    unequal, max_abs = [], 0.0
    for key in keys:
        if not torch.equal(expected[key], actual[key]):
            unequal.append(key)
            max_abs = max(max_abs, float((expected[key] - actual[key]).abs().max()))
    return {"tensors": len(keys), "unequal": unequal, "max_abs": max_abs}


def scores(stats, classes):
    actual, predicted, tp = np.split(stats, [classes, 2 * classes], axis=-1)
    total = actual.sum(axis=-1)
    denom = actual + predicted
    return np.stack(
        (
            tp.sum(axis=-1) / total,
            np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean(
                axis=-1
            ),
        ),
        axis=-1,
    )


def paired_results(values, groups, class_keys, output_metrics):
    group_keys, grp = np.unique(groups, return_inverse=True)
    num_groups, num_classes = len(group_keys), len(class_keys)
    cls = {k: i for i, k in enumerate(class_keys)}
    stats = np.zeros((num_groups, len(VARIANTS), 3, num_classes), dtype=np.float32)
    for v, key in enumerate(VARIANTS):
        truth, preds = ([cls[label] for label in labels] for labels in values[key])
        correct = np.equal(truth, preds)
        np.add.at(stats[:, v, 0, :], (grp, truth), 1)
        np.add.at(stats[:, v, 1, :], (grp, preds), 1)
        np.add.at(stats[:, v, 2, :], (grp[correct], np.array(truth)[correct]), 1)
    stats = stats.reshape(num_groups, len(VARIANTS) * 3 * num_classes)
    actual = scores(
        stats.sum(axis=0).reshape(len(VARIANTS), -1).astype(np.float64), num_classes
    )
    for index, key in enumerate(VARIANTS):
        np.testing.assert_allclose(
            actual[index],
            [output_metrics[key][s] for s in ("accuracy", "macro_f1")],
            rtol=1e-6,
            atol=1e-7,
        )
    rng = np.random.default_rng(42)
    bootstrap = []
    p = np.full(num_groups, 1.0 / num_groups)
    for _ in range(80):
        multiplicity = rng.multinomial(num_groups, p, size=125).astype(np.float32)
        totals = (multiplicity @ stats).reshape(-1, len(VARIANTS), 3 * num_classes)
        bootstrap.append(scores(totals.astype(np.float64), num_classes))
    bootstrap = np.concatenate(bootstrap)
    pairs = (
        ("partial", "full-uniform"),
        ("partial", "partial-llrd"),
        ("full-uniform", "full-llrd"),
        ("partial-llrd", "full-llrd"),
        ("partial", "full-llrd"),
    )
    results = []
    for old, new in pairs:
        i, j = VARIANTS.index(old), VARIANTS.index(new)
        lo, hi = np.quantile(bootstrap[:, j] - bootstrap[:, i], (0.025, 0.975), axis=0)
        diff = actual[j] - actual[i]
        results.append(
            {
                "from": old,
                "to": new,
                **{
                    name: {"difference": d, "ci95": [l, h]}
                    for name, d, l, h in zip(
                        ("accuracy", "macro_f1"), diff, lo, hi, strict=True
                    )
                },
            }
        )
    return {
        "groups": num_groups,
        "draws": len(bootstrap),
        "seed": 42,
        "method": "percentile paired validation group_id bootstrap, new minus old",
        "comparisons": results,
    }


def plot_history(root, probe, count):
    select_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.1))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.73, bottom=0.23, wspace=0.22)
    fig.text(
        0.075, 0.925, "학습 범위와 층별 학습률에 따른 검증 성능", size=18, weight="bold"
    )
    fig.text(
        0.075,
        0.86,
        f"검증 {count:,}장  ·  0은 공통 분류 헤드  ·  원으로 표시한 점은 각 조합의 선택 시점",
        size=10.5,
        color="#475569",
    )
    styles = {
        "partial": ("마지막 4개 · 균일", "#27716B", "-"),
        "partial-llrd": ("마지막 4개 · LLRD", "#27716B", "--"),
        "full-uniform": ("전체 19개 · 균일", "#B25024", "-"),
        "full-llrd": ("전체 19개 · LLRD", "#B25024", "--"),
    }
    for key, (label, color, line) in styles.items():
        report = read(root / key / "metrics.json")
        selected = report["selected_epoch"]
        rows = [dict(probe, epoch=0), *report["history"]]
        epoch = 0 if selected["stage"] == "linear_probe" else selected["epoch"]
        for axis, field in zip(axes, ("macro_f1", "loss"), strict=True):
            axis.plot(
                [r["epoch"] for r in rows],
                [r[field] for r in rows],
                label=label,
                color=color,
                linestyle=line,
                marker=".",
                markersize=6,
                lw=2,
            )
            axis.scatter(
                epoch,
                selected[field],
                s=73,
                color="none",
                edgecolor=color,
                lw=1.6,
                zorder=4,
            )
    for axis, name in zip(axes, ("Macro-F1", "교차 엔트로피"), strict=True):
        axis.set(title=name, xlabel="미세조정 epoch", xticks=list(range(9)))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DAE2E6", lw=0.7)
        axis.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.savefig(root / "validation-epochs.png", dpi=165, facecolor="white")
    plt.close(fig)


def run(root):
    torch.set_num_threads(2)
    package = read(BASELINE / "model.json")
    shared = read(root / "shared.json")
    if package["manifest_sha256"] != shared["manifest_sha256"]:
        raise ValueError("Different baseline dataset")
    baseline = load_state(BASELINE / "weights.pt", package["weights_sha256"])
    ref = read(BASELINE / "metrics.json")
    pretrained = (
        ROOT / "workspace/torch-cache/checkpoints" / WEIGHTS.url.rsplit("/", 1)[1]
    )
    imagenet = load_state(pretrained, WEIGHTS_SHA256)
    bn_keys = [
        k
        for k in baseline
        if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
    ]
    checks, image_preds, output_metrics = {}, {}, {}
    first_rows = None
    for key in VARIANTS:
        exp = root / key
        info = read(exp / "metrics.json")
        state = load_state(exp / "weights.pt", info["weights_sha256"])
        check = compared_states(state, imagenet, bn_keys)
        if check["unequal"]:
            raise ValueError(f"Unexpected batch norm statistics in {key}")
        if key == "partial":
            partial_check = compared_states(state, baseline, list(baseline))
            partial_epochs = max(
                abs(a[metric] - b[metric])
                for a, b in zip(
                    info["history"],
                    ref["validation_history"][-len(info["history"]) :],
                    strict=True,
                )
                for metric in ("accuracy", "macro_f1", "loss")
            )
        checks[key] = check
        output_metrics[key] = info["validation"]
        preds = read(exp / "val_predictions.json")
        rows = [
            (p["photo_id"], p["sha256"], p["group_id"], p["true_label"]) for p in preds
        ]
        if first_rows is None:
            first_rows = rows
        if first_rows != rows or len({row[0] for row in rows}) != len(rows):
            raise ValueError(f"Unpaired or duplicate validation photo in {key}")
        image_preds[key] = (
            [p["true_label"] for p in preds],
            [p["predicted_label"] for p in preds],
        )
    result = {
        "manifest_sha256": shared["manifest_sha256"],
        "paired_validation_photos": len(first_rows),
        "running_statistics_bn_layers": len(bn_keys) // 3,
        "batch_norm": checks,
        "partial_replay_vs_baseline_all_tensors": partial_check,
        "partial_epoch_max_abs_metric_difference": partial_epochs,
        "probe_epoch_max_abs_metric_difference": shared[
            "baseline_probe_max_abs_difference"
        ],
        "validation_uncertainty": paired_results(
            image_preds,
            [r[2] for r in first_rows],
            [c["key"] for c in package["classes"]],
            output_metrics,
        ),
    }
    write_json(root / "verification.json", result)
    plot_history(root, shared["selected_probe"], len(first_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT / "bird_baseline/experiments/phase3"
    )
    run(parser.parse_args().root)
