"""Plot measured epoch histories for the FT ablation and object-centric models."""

import argparse

from matplotlib.ticker import MaxNLocator, PercentFormatter
from plot_baseline_epochs import plt, select_korean_font
from train_baseline import FINE_TUNE_EPOCHS, PROBE_EPOCHS, ROOT, digest, write_json
from train_phase_experiments import BASELINE, read

EXPERIMENTS = ROOT / "bird_baseline/experiments"
REFERENCE = EXPERIMENTS / "phase1-replay"
EXPANDED = EXPERIMENTS / "phase2/1200"
TEAL = "#00766F"
ORANGE = "#AE4A1B"


def figure(title, caption, metrics):
    select_korean_font()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.2, 6.85),
        sharex="col",
        sharey="row",
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    fig.subplots_adjust(
        left=0.085, right=0.976, top=0.744, bottom=0.183, hspace=0.22, wspace=0.085
    )
    fig.text(0.082, 0.94, title, size=19, weight="bold")
    fig.text(0.083, 0.877, caption, size=10.4, color="#445762")
    stages = ("분류 헤드 학습", "선택한 헤드에서 미세조정")
    for c, stage in enumerate(stages):
        axes[0, c].set_title(stage, loc="left", fontsize=12, pad=10, weight="bold")
        axes[1, c].set_xlabel("단계 내 epoch")
        for j, name in enumerate(metrics):
            ax = axes[j, c]
            ax.grid(axis="y", color="#DEE5E7", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=4, colors="#45525C")
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.spines["bottom"].set_color("#BAC6CC")
            if c == 0:
                ax.set_ylabel(name, labelpad=10)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xticks([1, 4, 8, 12, 16, 20, 24] if c == 0 else range(1, 9))
    return fig, axes


def plot_series(ax, rows, metric, label, color, line, *, train=False):
    ax.plot(
        [r["epoch"] for r in rows],
        [(r["train"] if train else r)[metric] for r in rows],
        color=color,
        linestyle=line,
        marker=".",
        markersize=4.5,
        lw=1.8,
        label=label,
    )


def mark(ax, row, field, color):
    ax.scatter(
        row["epoch"],
        row[field],
        s=59,
        facecolor="none",
        edgecolor=color,
        lw=1.5,
        zorder=5,
    )


def save(fig, handles, path):
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        ncol=len(handles),
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.016),
    )
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def validation():
    root = EXPERIMENTS / "phase3"
    shared = read(root / "shared.json")
    fig, axes = figure(
        "미세조정 네 조합의 검증 곡선",
        "같은 검증 1,907장 · 분류 헤드 24 epoch 공유 · 원은 검증 Macro-F1으로 선택한 시점",
        ("Macro-F1", "교차 엔트로피"),
    )
    fields = ("macro_f1", "loss")
    for row, field in enumerate(fields):
        plot_series(
            axes[row, 0], shared["probe_history"], field, "공통 헤드", "#5B6973", "-"
        )
        mark(axes[row, 0], shared["selected_probe"], field, "#5B6973")
    for variant, label, color, line in (
        ("partial", "마지막 4개 · 균일", TEAL, "-"),
        ("partial-llrd", "마지막 4개 · LLRD", TEAL, "--"),
        ("full-uniform", "전체 19개 · 균일", ORANGE, "-"),
        ("full-llrd", "전체 19개 · LLRD", ORANGE, "--"),
    ):
        branch = read(root / variant / "metrics.json")
        for row, field in enumerate(fields):
            plot_series(axes[row, 1], branch["history"], field, label, color, line)
            if branch["selected_epoch"]["stage"] != "linear_probe":
                mark(axes[row, 1], branch["selected_epoch"], field, color)
    save(
        fig, [*axes[0, 0].lines, *axes[0, 1].lines], root / "validation-epochs-all.png"
    )


def load_tracked(folder):
    selected = read(folder / "selected.json")
    shared = read(folder / "shared.json")
    branch = read(folder / selected["variant"] / "metrics.json")
    weight = digest((folder / selected["weights"]).read_bytes())
    if weight != selected["weights_sha256"] or weight != branch["weights_sha256"]:
        raise ValueError(f"Selected weights changed in {folder}")
    if selected["manifest_sha256"] != shared["manifest_sha256"] or shared["seed"] != 42:
        raise ValueError(f"Unexpected training identity in {folder}")
    counts = shared["dataset"]
    phases = (shared["probe_history"], branch["history"])
    for history, length in zip(phases, (PROBE_EPOCHS, FINE_TUNE_EPOCHS), strict=True):
        if [r["epoch"] for r in history] != list(range(1, length + 1)) or any(
            r["train"]["images"] != counts["train"]["images"] for r in history
        ):
            raise ValueError(f"Incomplete per-epoch measurements in {folder}")
    return shared, branch, selected


def learning_curves(compare):
    runs = [("기준 모델", TEAL, *load_tracked(REFERENCE))]
    if compare:
        runs.append(("종당 1,200장", ORANGE, *load_tracked(EXPANDED)))
    ref_shared, ref_branch = runs[0][2:4]
    frozen = read(BASELINE / "metrics.json")
    original = read(BASELINE / "model.json")
    if ref_branch["weights_sha256"] != original["weights_sha256"]:
        raise ValueError("Selected reference weights changed")
    history = [*ref_shared["probe_history"], *ref_branch["history"]]
    val_delta = max(
        abs(a[k] - b[k])
        for a, b in zip(history, frozen["validation_history"], strict=True)
        for k in ("loss", "accuracy", "macro_f1")
    )
    selected_epoch = ref_branch["selected_epoch"]["epoch"]
    selected_train = ref_branch["history"][selected_epoch - 1]["train"]
    train_delta = max(
        abs(selected_train[k] - frozen["metrics"]["train"][k])
        for k in ("loss", "accuracy", "macro_f1")
    )
    if val_delta != 0.0 or train_delta > 1e-6:
        raise ValueError("Tracked baseline differs from the frozen training result")
    checks = {
        "baseline_weights_sha256": original["weights_sha256"],
        "baseline_validation_history_max_abs_difference": val_delta,
        "baseline_selected_train_max_abs_difference": train_delta,
        "epoch_evaluation": ref_shared["epoch_metrics"],
        "runs": {},
    }
    caption = "검증 1,907장 · 각 epoch 종료 후 원본 방향의 학습·검증 세트 전체 평가 · 원은 검증 Macro-F1으로 선택한 시점"
    title = (
        "기준 모델의 학습·검증 곡선"
        if not compare
        else "기준 모델과 종당 1,200장 모델의 학습·검증 곡선"
    )
    fig, axes = figure(title, caption, ("Top-1 정확도", "교차 엔트로피"))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for name, color, shared, branch, selected in runs:
        chosen = branch["selected_epoch"]
        path = (
            shared["probe_history"]
            if chosen["stage"] == "linear_probe"
            else branch["history"]
        )
        checks["runs"][name] = {
            "manifest_sha256": selected["manifest_sha256"],
            "weights_sha256": selected["weights_sha256"],
            "variant": selected["variant"],
            "selected_epoch": selected["validation"],
            "selected_train": path[chosen["epoch"] - 1]["train"],
            "training_photos": shared["dataset"]["train"]["images"],
            "validation_photos": shared["dataset"]["val"]["images"],
        }
        for col, (rows, choice) in enumerate(
            (
                (shared["probe_history"], shared["selected_probe"]),
                (branch["history"], branch["selected_epoch"]),
            )
        ):
            for row, field in enumerate(("accuracy", "loss")):
                ax = axes[row, col]
                plot_series(ax, rows, field, f"{name} · 학습", color, "-", train=True)
                plot_series(ax, rows, field, f"{name} · 검증", color, "--")
                if col == 0 or choice["stage"] != "linear_probe":
                    mark(ax, choice, field, color)
    target = EXPERIMENTS / (
        "training-curves-comparison.png" if compare else "training-curves-phase1.png"
    )
    save(fig, list(axes[0, 0].lines), target)
    write_json(target.with_suffix(".json"), checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validation", "baseline", "compare"))
    mode = parser.parse_args().mode
    if mode == "validation":
        validation()
    else:
        learning_curves(compare=mode == "compare")
