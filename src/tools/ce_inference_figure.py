"""Plot measured latency, throughput and peak GPU tensor memory for the frozen CE backbones."""

from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ce_backbone_analysis import DISPLAY, EXTENDED_BACKBONES
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def write_inference_figure(path: Path, benchmark: dict, accuracies: dict) -> None:
    """Render seed-42 inference measurements and three-seed mean test accuracies."""
    models = benchmark["models"]
    if set(models) != set(EXTENDED_BACKBONES) or set(accuracies) != set(models):
        raise ValueError("The inference figure requires all five measured CE backbones")
    latency = np.array([models[b]["batch1"]["median_ms"] for b in EXTENDED_BACKBONES])
    rate = np.array(
        [models[b]["batch32"]["throughput_images_s"] for b in EXTENDED_BACKBONES]
    )
    accuracy = 100 * np.array([accuracies[b] for b in EXTENDED_BACKBONES])
    memory = (
        np.array(
            [
                [models[b][batch]["peak_allocated_bytes"] for b in EXTENDED_BACKBONES]
                for batch in ("batch1", "batch32")
            ]
        )
        / 2**20
    )
    if (
        not np.isfinite([latency, rate, accuracy]).all()
        or (latency <= 0).any()
        or (rate <= 0).any()
        or ((accuracy < 0) | (accuracy > 100)).any()
        or not np.isfinite(memory).all()
        or (memory <= 0).any()
    ):
        raise ValueError(
            "Invalid latency, throughput, memory or accuracy in the inference figure"
        )

    colors = ("#426078", "#097c79", "#956c18", "#af4f36", "#654d97")
    names = [DISPLAY[b] for b in EXTENDED_BACKBONES]
    fig = Figure(figsize=(11.8, 7.6), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.28, 1),
        height_ratios=(1.05, 0.82),
        left=0.13,
        right=0.975,
        top=0.82,
        bottom=0.075,
        wspace=0.42,
        hspace=0.66,
    )
    scatter = fig.add_subplot(grid[0, 0])
    bars = fig.add_subplot(grid[0, 1])
    footprint = fig.add_subplot(grid[1, :])
    fig.text(
        0.035,
        0.936,
        "BirdCam classifier inference",
        fontsize=19,
        weight="bold",
        color="#172838",
    )
    fig.text(
        0.035,
        0.89,
        f"{benchmark['environment']['gpu']}   /   FP32, seed {benchmark['protocol']['seed']} for inference"
        "   /   Three-seed mean on 4,451 test photos for accuracy",
        fontsize=10,
        color="#455768",
    )

    x_span = max(float(np.ptp(latency)), 0.15 * float(latency.max()))
    y_span = max(float(np.ptp(accuracy)), 1)
    scatter.set_xlim(
        max(0, latency.min() - 0.12 * x_span), latency.max() + 0.50 * x_span
    )
    scatter.set_ylim(accuracy.min() - 0.15 * y_span, accuracy.max() + 0.16 * y_span)
    scatter.scatter(
        latency,
        accuracy,
        color=colors,
        s=48,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
    )
    # Nearby accuracies (notably B0 and B2) need separate text baselines.
    label_y = accuracy.copy()
    order = accuracy.argsort(kind="stable")
    for low, high in pairwise(order):
        label_y[high] = max(label_y[high], label_y[low] + 0.103 * y_span)
    for x, y, text_y, name, color in zip(
        latency, accuracy, label_y, names, colors, strict=True
    ):
        scatter.annotate(
            name,
            (x, y),
            (latency.max() + 0.068 * x_span, text_y),
            fontsize=8.8,
            va="center",
            color=color,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 0.65,
                "alpha": 0.55,
                "shrinkB": 4,
            },
        )
    scatter.set_title(
        "Single-photo latency and accuracy",
        loc="left",
        fontsize=11.5,
        weight="bold",
        color="#253d50",
        pad=10,
    )
    scatter.set_xlabel("Median latency (ms/photo)", labelpad=8)
    scatter.set_ylabel("Test Top-1 accuracy", labelpad=7)
    scatter.xaxis.set_major_locator(MaxNLocator(5))
    scatter.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    scatter.grid(color="#e2e8f0", linewidth=0.7)

    y = np.arange(len(names))
    bars.barh(y, rate, color=colors, height=0.47)
    bars.set_yticks(y, labels=names)
    bars.invert_yaxis()
    bars.set_xlim(0, rate.max() * 1.2)
    for row, value in enumerate(rate):
        bars.text(
            value + 0.018 * rate.max(),
            row,
            f"{value:,.1f}",
            va="center",
            fontsize=9,
            color="#243746",
        )
    bars.set_xlabel("Throughput (photos/s)", labelpad=8)
    bars.set_title(
        "Batch throughput · 32 photos",
        loc="left",
        fontsize=11.5,
        weight="bold",
        color="#253d50",
        pad=10,
    )
    bars.xaxis.set_major_locator(MaxNLocator(4))
    bars.grid(axis="x", color="#e2e8f0", linewidth=0.7)
    single, batch = memory
    footprint.hlines(y, single, batch, colors=colors, alpha=0.32, linewidth=1.5)
    footprint.scatter(
        single,
        y,
        s=42,
        facecolors="white",
        edgecolors=colors,
        linewidths=1.4,
        zorder=3,
        label="1 photo",
    )
    footprint.scatter(
        batch, y, s=40, marker="D", color=colors, zorder=3, label="32 photos"
    )
    for i, (one, many) in enumerate(zip(single, batch, strict=True)):
        footprint.annotate(
            f"{one:.1f}",
            (one, i),
            xytext=(-7, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            color="#243746",
        )
        footprint.annotate(
            f"{many:.1f}",
            (many, i),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#243746",
        )
    footprint.set_title(
        "Peak allocated GPU tensor memory",
        loc="left",
        fontsize=11.5,
        weight="bold",
        color="#253d50",
        pad=11,
    )
    footprint.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9,
        borderaxespad=0,
        columnspacing=1.2,
        handletextpad=0.25,
    )
    footprint.set_yticks(y, labels=names)
    footprint.set_ylim(len(y) - 0.55, -0.45)
    footprint.set_xlim(0, memory.max() * 1.09)
    footprint.set_xlabel("GPU tensor memory (MiB)", labelpad=6)
    footprint.xaxis.set_major_locator(MaxNLocator(7))
    footprint.grid(axis="x", color="#e2e8f0", linewidth=0.7)
    for ax in (scatter, bars, footprint):
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", labelsize=9, length=0, pad=4, colors="#475569")
        for spine in ax.spines.values():
            spine.set_visible(False)

    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / path.name
        fig.savefig(temp, format="png", dpi=160, facecolor="white")
        temp.replace(path)
    fig.clear()
