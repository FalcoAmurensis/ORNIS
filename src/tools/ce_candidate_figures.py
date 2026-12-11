"""Create the held-out accuracy, reliability and representation panels for the CE review."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ce_backbone_analysis import DISPLAY, EXTENDED_BACKBONES, SEEDS

PANELS = (
    (
        "Test classification",
        "Higher is better",
        "test",
        (
            ("accuracy", "Top-1 accuracy", True),
            ("balanced_accuracy", "Balanced accuracy", True),
            ("mcc", "Matthews correlation", False),
            ("top3_accuracy", "Top-3 accuracy", True),
            ("worst_class_recall", "Worst-class recall", True),
        ),
    ),
    (
        "Test probability quality",
        "Lower is better",
        "test",
        (
            ("nll", "Negative log-likelihood", False),
            ("ece", "Expected calibration error", False),
            ("brier", "Brier score", False),
            ("aurc", "Area under risk-coverage", False),
        ),
    ),
    (
        "Test representation",
        "Higher is better",
        "test",
        (
            ("silhouette_score", "Cosine silhouette", False),
            ("knn_accuracy", "Cosine 5-NN accuracy", True),
        ),
    ),
    (
        "External photographs",
        "Higher is better",
        "external",
        (
            ("accuracy", "Top-1 accuracy", True),
            ("balanced_accuracy", "Balanced accuracy", True),
        ),
    ),
)


def _collect(diagnostics, korean):
    keys = list(diagnostics["class_order"])
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Expected an ordered and unique species roster")
    labels = [f"{korean[k]} ({k})" for k in keys]
    runs = {}
    reference_support = None
    external_support = None
    matrices = {}
    for entry in diagnostics["runs"]:
        backbone, seed, metrics = entry["backbone"], entry["seed"], entry["metrics"]
        if (
            backbone not in EXTENDED_BACKBONES
            or seed not in SEEDS
            or (backbone, seed) in runs
        ):
            raise ValueError(f"Unexpected or duplicate CE run: {backbone}/{seed}")
        test = metrics["test"]
        matrix = np.asarray(test["confusion"])
        if (
            matrix.shape != (len(keys), len(keys))
            or matrix.dtype.kind not in "iu"
            or (matrix < 0).any()
            or int(matrix.sum()) != test["n"]
            or int(matrix.trace()) != test["correct"]
        ):
            raise ValueError(
                f"Invalid confusion matrix, sample count or correct count for {backbone}/{seed}"
            )
        if "class_order" in test and test["class_order"] not in (
            keys,
            list(range(len(keys))),
        ):
            raise ValueError(
                f"Test confusion column order differs for {backbone}/{seed}"
            )
        support = matrix.sum(axis=1)
        if reference_support is None:
            reference_support = support
        elif not np.array_equal(support, reference_support):
            raise ValueError(f"Test species support differs for {backbone}/{seed}")
        ext = metrics.get("external")
        ext_counts = (
            (int(ext["n"]), sum(cl["support"] > 0 for cl in ext["per_class"]))
            if ext
            else (0, 0)
        )
        if external_support is None:
            external_support = ext_counts
        elif external_support != ext_counts:
            raise ValueError("External sample or class counts differ across runs")
        runs[backbone, seed] = metrics
        if backbone not in matrices:
            matrices[backbone] = np.zeros_like(matrix, dtype=np.int64)
        matrices[backbone] += matrix
    expected = {(b, s) for b in EXTENDED_BACKBONES for s in SEEDS}
    if runs.keys() != expected:
        raise ValueError(
            f"Incomplete CE comparison, missing {sorted(expected - runs.keys())}"
        )
    for backbone, summed in matrices.items():
        if not np.array_equal(summed.sum(axis=1), len(SEEDS) * reference_support):
            raise ValueError(f"Three-seed confusion totals differ for {backbone}")
    return runs, matrices, labels, int(reference_support.sum()), external_support


def _draw_axis(ax, runs, split, key, title, percent, first, colors):
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    offsets = np.linspace(-0.11, 0.11, len(SEEDS))
    any_values = False
    for y, backbone in enumerate(EXTENDED_BACKBONES):
        raw = [(runs[backbone, s].get(split) or {}).get(key) for s in SEEDS]
        if all(v is None for v in raw):
            continue
        if any(v is None for v in raw) or not np.isfinite(raw).all():
            raise ValueError(
                f"Missing/non-finite seed metric for {backbone}/{split}/{key}"
            )
        values = np.asarray(raw) * (100 if percent else 1)
        color = colors[y]
        ax.hlines(y, values.min(), values.max(), color=color, linewidth=1.4, zorder=2)
        ax.scatter(
            values,
            y + offsets,
            s=17,
            facecolor="white",
            edgecolor=color,
            linewidth=0.9,
            zorder=3,
        )
        ax.scatter(
            values.mean(),
            y,
            marker="D",
            s=23,
            facecolor=color,
            edgecolor="white",
            linewidth=0.45,
            zorder=4,
        )
        any_values = True
    ax.set_title(
        title, fontsize=9.4, loc="left", pad=6, fontweight="medium", color="#1e293b"
    )
    ax.set_yticks(range(len(EXTENDED_BACKBONES)))
    ax.set_yticklabels(
        [DISPLAY[b] for b in EXTENDED_BACKBONES] if first else [], fontsize=8.3
    )
    ax.set_ylim(len(EXTENDED_BACKBONES) - 0.45, -0.55)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    if percent:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.tick_params(axis="both", labelsize=8, length=0, pad=4, colors="#475569")
    ax.margins(x=0.14)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if not any_values:
        ax.set_xticks([])
        ax.text(
            0.5,
            0.5,
            "Unavailable",
            transform=ax.transAxes,
            ha="center",
            color="#475569",
        )


def _render(path, runs, n_test, external):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    colors = ("#426078", "#097c79", "#956c18", "#af4f36", "#654d97")
    fig = Figure(figsize=(14, 10.6), facecolor="white")
    FigureCanvasAgg(fig)
    outer = fig.add_gridspec(
        4, 1, left=0.104, right=0.982, top=0.89, bottom=0.042, hspace=0.31
    )
    fig.text(
        0.035,
        0.964,
        "BirdCam  |  CE backbone comparison",
        fontsize=21,
        fontweight="bold",
        color="#172838",
    )
    fig.text(
        0.035,
        0.933,
        f"Offline test: {n_test:,} images.  Open circles: seeds 42, 43, 44.  "
        "Diamonds: three-seed means.  Lines: minimum to maximum.",
        fontsize=10,
        color="#455768",
    )
    for row, (heading, direction, split, specs) in enumerate(PANELS):
        inside = outer[row].subgridspec(
            2, len(specs), height_ratios=(0.18, 1), hspace=0.36, wspace=0.32
        )
        head = fig.add_subplot(inside[0, :])
        head.axis("off")
        qualifier = (
            f"   /   {external[0]:,} images, {external[1]} species"
            if split == "external"
            else ""
        )
        head.text(
            0,
            0.55,
            f"{heading}    /    {direction}{qualifier}",
            fontsize=11,
            fontweight="bold",
            color="#253d50",
            va="center",
        )
        for col, (key, title, percent) in enumerate(specs):
            ax = fig.add_subplot(inside[1, col])
            _draw_axis(ax, runs, split, key, title, percent, col == 0, colors)
    fig.savefig(path, format="png", dpi=160, facecolor="white")
    fig.clear()


def write_review_assets(output_dir: Path, diagnostics: dict, korean: dict) -> dict:
    """Write one diagnostic figure and true-by-predicted counts summed over the three paired seeds."""
    output_dir = Path(output_dir)
    runs, matrices, labels, n_test, external = _collect(diagnostics, korean)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "confusion").mkdir(exist_ok=True)
    figure = "metrics-comparison.png"
    paths = {b: f"confusion/{b}.csv" for b in EXTENDED_BACKBONES}
    with TemporaryDirectory(dir=output_dir) as scratch:
        staging = Path(scratch)
        (staging / "confusion").mkdir()
        _render(staging / figure, runs, n_test, external)
        for backbone, filename in paths.items():
            with (staging / filename).open(
                "w", encoding="utf-8-sig", newline=""
            ) as stream:
                writer = csv.writer(stream)
                writer.writerow(["실제 종 / 예측 종", *labels])
                for actual, counts in zip(labels, matrices[backbone], strict=True):
                    writer.writerow([actual, *counts.tolist()])
        for filename in [*paths.values(), figure]:
            (staging / filename).replace(output_dir / filename)
    return {"figure": figure, "confusion": paths}
