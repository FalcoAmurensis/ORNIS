"""Plot train, validation and retrospective test measurements from the v2 replay."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTICS = ROOT / "bird_baseline/v2/diagnostics"
SERIES = (
    ("train", "학습", "#68717A", "--", "s"),
    ("val", "검증", "#007669", "-", "o"),
    ("test", "테스트", "#BD5B1F", "-.", "^"),
)


def select_korean_font():
    for path in (
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("/mnt/c/Windows/Fonts/malgun.ttf"),
    ):
        if path.exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=path
            ).get_name()
            return
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "sans-serif"]


def plot(history, target):
    select_korean_font()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.5, 6.65),
        sharex="col",
        sharey="row",
        gridspec_kw={"width_ratios": [2.45, 1.15]},
    )
    fig.subplots_adjust(
        left=0.088, right=0.974, bottom=0.159, top=0.788, hspace=0.22, wspace=0.075
    )
    fig.text(
        0.087,
        0.94,
        "BirdCam v2  |  32 epoch 동안의 정확도와 손실",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.088,
        0.885,
        "원본 방향의 학습 14,949장  ·  검증 1,907장  ·  테스트 1,903장",
        color="#465158",
    )

    stages = (
        ("linear_probe", 24, 9, "1단계   분류 헤드만 학습"),
        ("last_four_blocks", 8, 8, "2단계   마지막 네 블록 미세조정"),
    )
    for col, (stage, epochs, selected, title) in enumerate(stages):
        rows = sorted(
            (r for r in history if r["stage"] == stage), key=lambda r: r["epoch"]
        )
        x = [r["epoch"] for r in rows]
        if x != list(range(1, epochs + 1)):
            raise ValueError(f"incomplete epoch history for {stage}")
        for i, metric in enumerate(("accuracy", "loss")):
            ax = axes[i, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E1E5E8", lw=0.7)
            ax.axvline(selected, color="#A9B0B6", ls=":", lw=1.15, zorder=1)
            for split, name, color, ls, marker in SERIES:
                ax.plot(
                    x,
                    [r[split][metric] for r in rows],
                    color=color,
                    ls=ls,
                    marker=marker,
                    markersize=3.5,
                    lw=1.8,
                    label=name,
                    zorder=3,
                )
            ax.set_xlim(0.6, epochs + 0.42)
            ax.tick_params(length=0, pad=5, colors="#4E565C")
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#C5CCD0")
        axes[0, col].set_title(title, loc="left", fontsize=11, pad=9, weight="bold")
        axes[1, col].set_xlabel("Epoch", fontsize=10)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].yaxis.set_major_locator(MultipleLocator(0.10))
    axes[1, 0].yaxis.set_major_locator(MaxNLocator(6))
    axes[0, 0].set_ylabel("Top-1 정확도")
    axes[1, 0].set_ylabel("교차엔트로피")
    axes[1, 0].set_xticks([1, 4, 8, 9, 12, 16, 20, 24])
    axes[1, 1].set_xticks(range(1, 9))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.981, 0.91),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
    )
    fig.text(
        0.088,
        0.06,
        "점선은 1단계의 재시작 기준(9 epoch)과 최종 선택(미세조정 8 epoch)을 표시합니다.",
        fontsize=9,
        color="#465158",
    )
    fig.text(
        0.088,
        0.027,
        "세 곡선은 같은 평가 모드로 측정했습니다. 테스트 곡선은 가중치 선택을 마친 후 계산했습니다.",
        fontsize=9,
        color="#465158",
    )
    fig.savefig(target, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DIAGNOSTICS / "epoch_curves.json")
    parser.add_argument("--output", type=Path, default=DIAGNOSTICS / "epoch-curves.png")
    args = parser.parse_args()
    plot(json.loads(args.input.read_text(encoding="utf-8"))["epochs"], args.output)
