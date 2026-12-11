"""Plot the paired classifier evaluation from saved measurements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "bird_baseline/v2-object-centric/evaluation-v0-supplement"


def main():
    plt.rcParams["axes.unicode_minus"] = False
    for font in ("C:/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgun.ttf"):
        if Path(font).exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(
                fname=font
            ).get_name()
            break
    data = json.loads((OUT / "metrics.json").read_bytes())["policies"]
    labels = {
        "full": "원본 전체 패딩",
        "offline": "데이터셋 제작용 크롭",
        "v0_hits_only": "운영 탐지 성공 사진만",
        "v0_miss_as_error": "운영 전체 · 미검출 포함",
        "v0_or_center": "미검출 중앙 크롭 보완 실험",
    }
    fig, (ax, gain) = plt.subplots(
        1, 2, figsize=(11, 5.1), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    fig.subplots_adjust(left=0.23, right=0.96, top=0.76, bottom=0.15, wspace=0.22)
    fig.text(
        0.035,
        0.93,
        "같은 테스트 사진에서 비교한 21종 분류 정확도",
        fontsize=18,
        weight="bold",
    )
    old_color, new_color, ink = "#587388", "#007367", "#243944"
    fig.text(0.037, 0.838, "●  기존 v2", color=old_color, fontsize=11)
    fig.text(0.16, 0.838, "◆  크롭 재학습", color=new_color, fontsize=11)
    gain.set_title(
        "재학습에 따른 정확도 차이 (%p)", fontsize=11, color=ink, loc="left", pad=12
    )
    ticks = []
    for y, (key, label) in enumerate(labels.items()):
        row = data[key]
        old, new = [100 * row[name]["accuracy"] for name in ("original", "retrained")]
        count = row["original"]["images"]
        ticks.append(f"{label}\n{count:,}장")
        ax.plot([old, new], [y, y], color="#BCC9CA", linewidth=2, zorder=2)
        ax.scatter(old, y, s=55, color=old_color, zorder=3)
        ax.scatter(new, y, s=55, marker="D", color=new_color, zorder=3)
        ax.annotate(
            f"{old:.1f}",
            (old, y),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            color=old_color,
            fontsize=9,
        )
        ax.annotate(
            f"{new:.1f}",
            (new, y),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color=new_color,
            fontsize=9,
        )
        value = row["paired"]["gain_pp"]
        lo, hi = row["paired"]["group_bootstrap_ci95_pp"]
        color = new_color if value > 0 else "#9A4834"
        gain.errorbar(
            value,
            y,
            xerr=[[value - lo], [hi - value]],
            fmt="o",
            color=color,
            capsize=4,
            linewidth=2,
            markersize=5,
        )
        gain.annotate(
            f"{value:+.2f}",
            (value, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=color,
            fontsize=9,
        )
    ax.set_yticks(range(len(labels)), ticks)
    ax.set_xlim(58, 94)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    gain.set_xlim(-9, 9)
    gain.set_yticks([])
    gain.axvline(0, color="#667D81", linewidth=0.9)
    for part in (ax, gain):
        part.set_ylim(len(labels) - 0.55, -0.6)
        part.grid(axis="x", color="#E0E6E5", linewidth=0.7)
        part.set_axisbelow(True)
        part.tick_params(axis="both", length=0, labelcolor=ink)
        for spine in part.spines.values():
            spine.set_visible(False)
    fig.text(
        0.035,
        0.035,
        "오차 막대는 동일 사진의 결과를 분할 그룹 단위로 재표집한 95% 구간입니다.",
        fontsize=9,
        color="#506569",
    )
    fig.savefig(OUT / "accuracy-comparison.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
