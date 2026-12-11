"""Figures for the fixed-seed ConvNeXt resolution and BirdTrace distillation review."""

from io import BytesIO

import numpy as np
from b1_resolution_eval import STUDENTS, TEACHER_ID
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

RECIPES = ("KD00", "KD01", "KD02", "KD03")
COLORS = ("#59636e", "#0072b2", "#cb6022", "#00826d")
DESCRIPTIONS = ("CE", "logit", "relation", "logit + relation")


def label(name):
    if name == TEACHER_ID:
        return "BirdTrace 384"
    _, size, arm, _ = name.split("-")
    return f"{arm} / {size}"


def png(fig):
    with BytesIO() as output:
        FigureCanvasAgg(fig).print_figure(output, format="png", dpi=145)
        return output.getvalue()


def interaction(metrics, n):
    fig = Figure(figsize=(7.3, 4.1), layout="constrained")
    ax = fig.subplots()
    for arm, color, desc in zip(RECIPES, COLORS, DESCRIPTIONS, strict=True):
        scores = [
            100 * metrics[f"B1-{s}-{arm}-s42"]["test"]["accuracy"] for s in (224, 384)
        ]
        ax.plot(
            [224, 384],
            scores,
            color=color,
            marker="o",
            linewidth=2,
            label=f"{arm}  {desc}",
        )
    ax.set(
        xlabel="Student input (pixels per side)",
        ylabel="Fixed-test Top-1 (%)",
        title=f"Resolution effect by distillation recipe  |  {n:,} photos",
    )
    ax.set_xticks([224, 384])
    ax.margins(x=0.18, y=0.18)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    return png(fig)


def accuracy_latency(names, metrics, benchmark, n):
    fig = Figure(figsize=(8.6, 4.5), layout="constrained")
    ax = fig.subplots()
    for name in names:
        teacher = name == TEACHER_ID
        if teacher:
            color, marker = "#784492", "*"
        else:
            _, size, arm, _ = name.split("-")
            color = COLORS[RECIPES.index(arm)]
            marker = "o" if size == "224" else "s"
        latency = benchmark[name]["batch1"]["median_ms"]
        score = 100 * metrics[name]["test"]["accuracy"]
        ax.scatter(
            latency,
            score,
            color=color,
            marker=marker,
            edgecolor="#20262d",
            linewidth=0.55,
            s=130 if teacher else 48,
            label=f"{label(name):<13} {latency:>5.2f} ms   {score:>5.2f}%",
        )
    ax.set(
        xlabel="Batch-1 classifier latency, p50 (ms)",
        ylabel="Fixed-test Top-1 (%)",
        title=f"Accuracy and inference latency  |  {n:,} test photos",
    )
    ax.grid(alpha=0.21)
    ax.margins(x=0.15, y=0.15)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        handletextpad=0.3,
        prop={"family": "monospace", "size": 8.5},
    )
    return png(fig)


def training_curves(history):
    fig = Figure(figsize=(12.0, 6.2), layout="constrained")
    axes = fig.subplots(2, 4, sharey=True, sharex=True)
    train_color, val_color = "#6094b7", "#ab4b24"
    for ax, name in zip(axes.flat, STUDENTS, strict=True):
        record = history[name]
        rows = record["history"]
        selected = record["selected_epoch"]
        selected_stage = (selected["stage"], selected["epoch"])
        locations = [(entry["stage"], entry["epoch"]) for entry in rows]
        selected_index = locations.index(selected_stage)
        if locations.count(selected_stage) != 1:
            raise ValueError(f"Ambiguous selected checkpoint in {name} history")
        for split, color in (("train", train_color), ("validation", val_color)):
            ax.plot(
                np.arange(1, len(rows) + 1),
                [r[split]["macro_f1"] for r in rows],
                color=color,
                linewidth=1.6,
            )
        ax.scatter(
            selected_index + 1,
            rows[selected_index]["validation"]["macro_f1"],
            marker="D",
            s=22,
            zorder=4,
            color=val_color,
            edgecolor="#20262d",
            linewidth=0.45,
        )
        for i in range(1, len(rows)):
            if rows[i - 1]["stage"] != rows[i]["stage"]:
                ax.axvline(i + 0.5, linestyle=":", color="#545961", linewidth=1.1)
        ax.set_title(label(name), fontsize=10)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Training and validation Macro-F1  |  seed 42")
    axes[0, 0].set_ylabel("Macro-F1")
    axes[1, 0].set_ylabel("Macro-F1")
    fig.supxlabel("Epoch since start of linear probe", fontsize=10)
    legend = [
        Line2D([], [], color=train_color, label="Train"),
        Line2D([], [], color=val_color, label="Validation"),
        Line2D([], [], ls="", marker="D", color=val_color, label="Selected"),
        Line2D([], [], color="#545961", ls=":", label="Fine-tuning starts"),
    ]
    fig.legend(
        handles=legend, loc="outside lower center", ncols=4, frameon=False, fontsize=9
    )
    return png(fig)


def confusion_matrices(names, metrics, n):
    fig = Figure(figsize=(9.3, 8.4), layout="constrained")
    axes = fig.subplots(3, 3, sharex=True, sharey=True)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)
    ticks = [0, 9, 19, 29, 39, 49]
    ref_counts = None
    for name, ax in zip(names, axes.flat, strict=True):
        test = metrics[name]["test"]
        matrix = np.asarray(test["confusion"])
        if (
            matrix.shape != (50, 50)
            or matrix.dtype.kind not in "iu"
            or np.any(matrix < 0)
            or matrix.sum() != n
            or matrix.trace() != test["correct"]
        ):
            raise ValueError(f"Confusion or test denominator mismatch for {name}")
        counts = matrix.sum(axis=1)
        if ref_counts is None:
            ref_counts = counts
        if np.any(counts == 0) or not np.array_equal(counts, ref_counts):
            raise ValueError("Test species support differs across confusion matrices")
        image = ax.imshow(
            matrix / counts[:, None], interpolation="nearest", cmap="Blues", norm=norm
        )
        ax.set_title(label(name), fontsize=10)
        ax.set_xticks(ticks, [str(i + 1) for i in ticks], fontsize=8)
        ax.set_yticks(ticks, [str(i + 1) for i in ticks], fontsize=8)
    scale = fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.78,
        pad=0.03,
        ticks=[0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
    )
    scale.set_label("Fraction of true class")
    fig.suptitle(f"Test confusion by model  |  {n:,} photos")
    fig.supxlabel("Predicted species (1–50 in roster order)", fontsize=10)
    fig.supylabel("True species (1–50 in roster order)", fontsize=10)
    return png(fig)


def make_figures(metrics, benchmark, history):
    """Return display titles mapped to PNG bytes for the standalone HTML/Markdown reports."""
    names = (*STUDENTS, TEACHER_ID)
    if (
        set(metrics) != set(names)
        or set(benchmark) != set(names)
        or set(history) != set(STUDENTS)
    ):
        raise ValueError(
            "Figures require all eight frozen B1 cells and the frozen teacher"
        )
    counts = {metrics[name]["test"]["n"] for name in names}
    if counts != {4451}:
        raise ValueError("Figures require all 4,451 fixed-test photos per model")
    n = counts.pop()
    return {
        "Resolution by KD recipe": interaction(metrics, n),
        "Accuracy and inference latency": accuracy_latency(
            names, metrics, benchmark, n
        ),
        "Training and validation curves": training_curves(history),
        "Test confusion matrices": confusion_matrices(names, metrics, n),
    }
