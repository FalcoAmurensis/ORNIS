"""Plot per-frame mean stage times and measured end-to-end p95 from latency runs."""

import argparse
import json
from pathlib import Path

from plot_baseline_epochs import plt, select_korean_font

OUT = (
    Path(__file__).resolve().parents[2]
    / "bird_baseline/v2/diagnostics/pipeline-latency"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare SSDLite and bird-detect-v0 on all frames",
    )
    args = parser.parse_args()
    select_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharex=True)
    colors = ["#317174", "#e7a53f", "#6987c1"]
    stage_labels = ["탐지·상자 선택", "자르기·224 입력 변환", "정규화·분류"]
    marks = []
    ssd = json.loads((OUT / "latency-cuda.json").read_bytes())["resolutions"]
    if args.compare:
        yolo = json.loads((OUT / "latency-bird-detect-v0-cuda.json").read_bytes())[
            "resolutions"
        ]
        series = [
            ("SSDLite 320", ssd, "all"),
            ("bird-detect-v0 640", yolo, "all"),
        ]
    else:
        series = [
            ("검출", ssd, "hit"),
            ("미검출", ssd, "miss"),
            ("분류 단독", ssd, "baseline"),
        ]
    for ax, resolution in zip(axes, ssd, strict=True):
        labels = []
        for label, report, group in series:
            summary = report[resolution]["summary"][
                "all" if group == "baseline" else group
            ]
            if group == "baseline":
                total = summary["baseline_total_ms"]
                values = [
                    0,
                    summary["baseline_prepare_ms"]["mean"],
                    summary["baseline_class_ms"]["mean"],
                ]
            else:
                total = summary["top_total_ms"]
                values = [
                    summary[k]["mean"]
                    for k in ("detect_ms", "top_roi_ms", "top_class_ms")
                ]
            y = len(labels)
            labels.append(f"{label}  ({total['n']}장)")
            left = 0
            current_marks = []
            for value, color in zip(values, colors, strict=True):
                bar = ax.barh(y, value, left=left, color=color, height=0.57)
                current_marks.append(bar)
                left += value
            (marker,) = ax.plot(total["p95"], y, "D", ms=4.7, color="#252d39")
            marks = [*current_marks, marker]
        ax.set(
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="프레임당 처리 시간 (ms)",
        )
        ax.invert_yaxis()
        ax.set_title(resolution.replace("x", " × "))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e5e9", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(
        "RTX 4070 SUPER  |  RGB 프레임에서 판정까지", fontsize=16, fontweight="bold"
    )
    fig.legend(
        marks,
        [*stage_labels, "전체 지연 p95"],
        ncol=4,
        loc="lower center",
        frameon=False,
    )
    fig.tight_layout(rect=(0.01, 0.1, 0.99, 0.92))
    filename = "detector-comparison.png" if args.compare else "stages.png"
    fig.savefig(OUT / filename, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
