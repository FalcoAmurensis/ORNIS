"""Plot measured accuracy, cross-entropy and learning rates for the cosine run."""

import argparse
import json
from pathlib import Path

from matplotlib.ticker import MaxNLocator, PercentFormatter
from plot_baseline_epochs import ROOT, SERIES, plt, select_korean_font

EXPERIMENT = ROOT / "bird_baseline/v2/experiments/cosine-lr1e-3-e30"
BASELINE = ROOT / "bird_baseline/v2/model/metrics.json"


def plot(metrics, baseline, target):
    rows = metrics["epochs"]
    epochs = [r["epoch"] for r in rows]
    if epochs != list(range(1, 31)):
        raise ValueError("expected one measurement per epoch, from 1 through 30")
    if metrics["manifest_sha256"] != baseline["manifest_sha256"]:
        raise ValueError("cannot compare accuracies from different dataset manifests")
    selected = metrics["selected_epoch"]
    chosen = rows[epochs.index(selected)]
    select_korean_font()
    fig, axes = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(9.8, 7.7),
        gridspec_kw={"height_ratios": (2.2, 1.9, 1)},
    )
    fig.subplots_adjust(left=0.112, right=0.973, top=0.80, bottom=0.12, hspace=0.23)
    fig.text(
        0.112,
        0.943,
        "MobileNetV2  ·  30 epoch 코사인 학습률 실험",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.112,
        0.897,
        f"검증 Macro-F1로 선택한 epoch {selected}    |    "
        f"검증 정확도 {chosen['val']['accuracy']:.2%}    ·    "
        f"테스트 정확도 {chosen['test']['accuracy']:.2%}",
        fontsize=10.5,
        color="#394950",
    )
    sizes = metrics["dataset"]
    fig.text(
        0.112,
        0.853,
        f"학습 {sizes['train']['images']:,}장    검증 {sizes['val']['images']:,}장    테스트 {sizes['test']['images']:,}장",
        fontsize=9.5,
        color="#515E64",
    )
    for axis, metric in zip(axes[:2], ("accuracy", "loss")):
        for split, name, color, linestyle, marker in SERIES:
            axis.plot(
                epochs,
                [r[split][metric] for r in rows],
                label=name,
                color=color,
                ls=linestyle,
                marker=marker,
                ms=3.0,
                lw=1.7,
            )
    axes[2].plot(epochs, [1000 * r["lr"] for r in rows], color="#3D486D", lw=2.0)
    axes[0].set_ylabel("Top-1 정확도")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_ylabel("교차엔트로피")
    axes[2].set_ylabel("학습률\n(×0.001)")
    axes[2].set_ylim(-0.03, 1.06)
    axes[2].set_yticks([0.0, 0.5, 1.0])
    axes[2].set_xticks([1, 5, 10, 15, 20, 25, 30])
    axes[2].set_xlabel("Epoch")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.set_xlim(0.6, 30.4)
        ax.grid(axis="y", color="#E2E7E9", lw=0.8)
        ax.axvline(selected, color="#8A969D", ls=":", lw=1.25, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C1C9CC")
        ax.tick_params(length=0, pad=6)
    axes[1].yaxis.set_major_locator(MaxNLocator(5))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(0.984, 0.861),
        columnspacing=1.2,
    )
    fig.text(
        0.112,
        0.039,
        f"세로 점선은 선택한 epoch입니다. 기존 v2의 동일 테스트셋 정확도는 "
        f"{baseline['metrics']['test']['accuracy']:.2%}입니다.",
        fontsize=9.3,
        color="#465158",
    )
    fig.savefig(target, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXPERIMENT / "metrics.json")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "epoch-curves.png")
    args = parser.parse_args()
    plot(
        json.loads(args.input.read_text(encoding="utf-8")),
        json.loads(BASELINE.read_text(encoding="utf-8")),
        args.output,
    )
