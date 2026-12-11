"""Score validation-selected Atto checkpoints, benchmark the host CPU and publish results."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import b1_resolution_train as b1
import ce_backbone_train as ce
import matplotlib.pyplot as plt
import numpy as np
import torch
from atto_study import CELLS, SCRATCH, STUDY, TINY, TINY_SHA, TINY_WEIGHTS, Atto
from b1_resolution_benchmark import CE_BENCHMARK, archived_logits
from b1_resolution_data import pixels_at_size
from b1_resolution_effects import group_means
from b1_resolution_eval import identity
from birdtrace_kd_cache import OFFICIAL_SHA, PACKAGE
from ce_backbone_data import MANIFEST_SHA, ROSTER, locked_rows
from filelock import FileLock
from train_baseline import ROOT, evaluate
from train_birdtrace_kd import atomic_json
from train_phase_experiments import predictions, rank, read

NAMES = (*CELLS, TINY, "birdtrace")
OUT = STUDY / "evaluation"


def frozen_scores(rows, keys, selection):
    if (
        selection["manifest"] != MANIFEST_SHA
        or selection["class_order"] != keys
        or set(selection["runs"]) != set(CELLS)
        or selection["winner"]
        != max(CELLS, key=lambda c: rank(selection["runs"][c]["selected_epoch"]))
    ):
        raise ValueError("Invalid validation selection")
    scores, logits, weights = {}, {}, {}
    labels = torch.tensor([r["class_index"] for r in rows])
    images = pixels_at_size(rows, 384, SCRATCH / "pixels")
    ids = identity(rows, keys, "test")
    for name in NAMES:
        if name in CELLS:
            path = STUDY / name / "weights.pt"
            meta = read(STUDY / name / "metrics.json")
            if (
                ce._file_digest(path) != selection["runs"][name]["weights_sha256"]
                or meta["selected_epoch"] != selection["runs"][name]["selected_epoch"]
            ):
                raise ValueError(f"Selected {name} checkpoint changed")
            model = Atto().eval()
            model.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu")
            )
            values = ce._forward_in_batches(
                model.cuda(), images, 32, "cuda", pixels=True
            )
            if not torch.isfinite(values).all():
                raise ValueError(f"Nonfinite test logits for {name}")
        else:
            path = TINY_WEIGHTS if name == TINY else PACKAGE / "model.onnx"
            digest = TINY_SHA if name == TINY else OFFICIAL_SHA
            if ce._file_digest(path) != digest:
                raise ValueError(f"Teacher checkpoint changed for {name}")
            values, _ = archived_logits(
                b1.STUDY,
                name,
                {"weights_sha256": digest},
                ce._file_digest(b1.STUDY / "selection.json"),
                keys,
                rows,
                slice(None),
                MANIFEST_SHA,
            )
            values = torch.from_numpy(values)
        weights[name] = path
        scores[name] = evaluate(values, labels, keys)
        logits[name] = values.numpy()
        np.savez_compressed(OUT / (name + ".npz"), logits=logits[name], **ids)
        atomic_json(OUT / (name + "-predictions.json"), predictions(values, rows, keys))
    return scores, logits, weights


def paired(rows, logits, winner):
    labels = np.array([r["class_index"] for r in rows])
    correct = np.column_stack([logits[name].argmax(1) == labels for name in NAMES])
    draws = group_means(
        correct,
        [r["group_id"] for r in rows],
        [np.ones(len(rows), dtype=bool)],
        10000,
        42,
    )[:, 0]
    comparisons = []
    for new, old in [("Z01", "Z00"), ("Z02", "Z00"), ("Z02", "Z01"), (winner, TINY)]:
        i, j = NAMES.index(new), NAMES.index(old)
        delta = correct[:, i].astype(int) - correct[:, j]
        ci = np.percentile(100 * (draws[:, i] - draws[:, j]), [2.5, 97.5])
        comparisons.append(
            {
                "new": new,
                "old": old,
                "delta_pp": 100 * delta.mean(),
                "ci95": ci.tolist(),
                "fixed": int((delta == 1).sum()),
                "introduced": int((delta == -1).sum()),
            }
        )
    return comparisons


def cpu_benchmarks(rows, weights, logits):
    fixture = read(CE_BENCHMARK)
    samples = fixture["protocol"]["samples"]
    indices = [s["test_index"] for s in samples]
    if fixture["manifest_sha256"] != MANIFEST_SHA or len(set(indices)) != 256:
        raise ValueError("Invalid historical benchmark sample")
    sources = []
    for sample, i in zip(samples, indices):
        row = rows[i]
        path = ROOT / row["relative_path"]
        if (
            sample["photo_id"] != str(row["photo_id"])
            or sample["class_index"] != row["class_index"]
            or ce._file_digest(path) != row["sha256"]
        ):
            raise ValueError("Benchmark photo changed")
        sources.append({"path": str(path), "photo_id": sample["photo_id"]})
    slots = [r["native_index"] for r in read(ROSTER)["classes"]]
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "inputs.json"
        for name in NAMES:
            atomic_json(
                spec,
                {
                    "name": name,
                    "samples": sources,
                    "weights": str(weights[name]),
                    "slots": slots,
                    "expected": logits[name][indices].tolist(),
                },
            )
            worker = Path(__file__).with_name("atto_cpu_benchmark.py")
            output = subprocess.check_output(
                [sys.executable, "-B", worker, spec], env=env, text=True
            )
            results[name] = json.loads(output)
            print(f"{name} CPU benchmark passed", flush=True)
    atomic_json(OUT / "cpu.json", {"samples": samples, "models": results})
    return results


def publish(scores, comparisons, benchmarks, winner):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for name in CELLS:
        history = read(STUDY / name / "metrics.json")["history"]
        axes[0].plot(
            range(1, len(history) + 1),
            [100 * r["macro_f1"] for r in history],
            label=name,
        )
    axes[0].axvline(24.5, color="grey", ls=":")
    axes[0].set(
        xlabel="Epoch (fine-tuning starts at 25)", ylabel="Validation macro-F1 (%)"
    )
    axes[0].legend()
    short = [*CELLS, "Tiny", "BirdTrace"]
    for name, label in zip(NAMES, short):
        accuracy = 100 * scores[name]["accuracy"]
        axes[1].plot(label, accuracy, "o", color="steelblue")
        axes[1].annotate(
            f"{accuracy:.2f}",
            (label, accuracy),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
        )
        b = benchmarks[name]
        axes[2].bar(label, b["preprocess"]["median_ms"], color="silver")
        axes[2].bar(
            label,
            b["inference"]["median_ms"],
            bottom=b["preprocess"]["median_ms"],
            color="steelblue",
        )
    accuracies = [100 * score["accuracy"] for score in scores.values()]
    axes[1].set(
        ylabel="Test top-1 (%)", ylim=(min(accuracies) - 1, max(accuracies) + 1.5)
    )
    axes[2].set(
        ylabel="Median stage latency (ms)",
        title="Decode + preprocess (grey), inference (blue)",
    )
    for ax in axes[1:]:
        ax.tick_params(axis="x", rotation=30)
    fig.savefig(OUT / "comparison.png", dpi=160)
    plt.close(fig)
    lines = [
        "# ConvNeXt V2 Atto 384 · 조류 50종",
        "",
        f"검증 Macro-F1 기준 대표 학생은 **{winner}**이다. 고정 테스트 4,451장의 결과는 다음과 같다.",
        "",
        (
            "Z00은 정답 CE, Z01은 BirdTrace 로짓 증류, Z02는 B1-384-KD01-s42 로짓 증류다. "
            "두 증류 셀은 CE에 0.5 × T² × KL(교사 ‖ 학생)을 더했고 T=2를 사용했다."
        ),
        "",
        "| Atto | 선택 단계 | 선택 epoch | 검증 Top-1 | 검증 Macro-F1 | 검증 CE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in CELLS:
        best = read(STUDY / name / "metrics.json")["selected_epoch"]
        lines.append(
            f"| {name} | {best['stage']} | {best['epoch']} | {100 * best['accuracy']:.2f}% | "
            f"{100 * best['macro_f1']:.2f}% | {best['loss']:.4f} |"
        )
    lines.extend(
        [
            "",
            "| 모델 | Top-1 | Macro-F1 |",
            "|---|---:|---:|",
        ]
    )
    for n, s in scores.items():
        lines.append(
            f"| {n} | {s['correct']:,}/4,451 ({100 * s['accuracy']:.2f}%) | {100 * s['macro_f1']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "| 비교 | 정확도 차이 (%p) | 촬영 그룹 95% CI | 개선 | 악화 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for c in comparisons:
        lo, hi = c["ci95"]
        lines.append(
            f"| {c['new']} − {c['old']} | {c['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {c['fixed']} | {c['introduced']} |"
        )
    lines.extend(
        [
            "",
            "신뢰구간은 seed 42에서 촬영 그룹을 10,000회 복원추출해 계산했다.",
            "",
            "## 호스트 CPU 단일 스레드 · 배치 1",
            "",
            f"{benchmarks[winner]['cpu']}. 각 모델을 독립 프로세스에서 16회 워밍업 후 동일한 256장으로 측정했다. 전처리는 메모리에 읽은 사진의 디코딩부터 모델 입력 생성까지다. 최대 RSS에는 런타임이 포함된다.",
            "",
            "| 모델 | 런타임 | 전처리 p50/p95 ms | 추론 p50/p95 ms | 추론 장/s | 전체 장/s | 최대 RSS MiB | 가중치 MiB |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for n, b in benchmarks.items():
        p, f = b["preprocess"], b["inference"]
        lines.append(
            f"| {n} | {b['engine']} | {p['median_ms']:.2f}/{p['p95_ms']:.2f} | {f['median_ms']:.2f}/{f['p95_ms']:.2f} | {f['photos_per_second']:.1f} | {b['combined']['photos_per_second']:.1f} | {b['peak_rss_bytes'] / 2**20:.1f} | {b['weights_bytes'] / 2**20:.1f} |"
        )
    student, tiny = benchmarks[winner], benchmarks[TINY]
    saved = scores[winner]["correct"] - scores["Z00"]["correct"]
    original_gap = scores[TINY]["correct"] - scores["Z00"]["correct"]
    lines.extend(
        [
            "",
            "## 후속 판단",
            "",
            (
                f"{winner}는 CE 학생과 Tiny 사이의 정답 수 차이 {original_gap}장 중 {saved}장을 회복했다. "
                f"호스트 추론 중앙값은 Tiny의 {100 * student['inference']['median_ms'] / tiny['inference']['median_ms']:.1f}%, "
                f"가중치 파일 크기는 {100 * student['weights_bytes'] / tiny['weights_bytes']:.1f}%다. "
                f"현재 PyTorch 프로세스의 최대 RSS는 {student['peak_rss_bytes'] / 2**20:.1f} MiB다. "
                "Atto를 후속 증류 후보로 유지하고, Pi Zero 채택 여부는 경량 런타임으로 변환한 뒤 "
                "실기기에서 지연시간과 메모리를 측정해 판단하는 것이 적절하다."
            ),
            "",
            (
                f"[선택 가중치](../{winner}/weights.pt) · [사진별 예측]({winner}-predictions.json) · "
                "[전체 정확도 데이터](accuracy.json) · [CPU 측정값](cpu.json)"
            ),
            "",
            "![학습 곡선과 CPU 비교](comparison.png)",
            "",
            "## 종별 재현율",
            "",
            "| 종 | 표본 수 | " + " | ".join(NAMES) + " |",
            "|---|---:|" + "---:|" * len(NAMES),
        ]
    )
    for key, cls in scores[winner]["per_class"].items():
        recalls = [f"{100 * scores[n]['per_class'][key]['recall']:.1f}%" for n in NAMES]
        lines.append(f"| {key} | {cls['support']} | " + " | ".join(recalls) + " |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ce.configure_runtime()
    keys, splits = locked_rows()
    selection = read(STUDY / "selection.json")
    rows = splits["test"]
    OUT.mkdir(exist_ok=True)
    with FileLock(str(OUT / ".lock"), timeout=0):
        scores, logits, weights = frozen_scores(rows, keys, selection)
        comparisons = paired(rows, logits, selection["winner"])
        atomic_json(
            OUT / "accuracy.json",
            {"selection": selection, "scores": scores, "comparisons": comparisons},
        )
        benchmarks = cpu_benchmarks(rows, weights, logits)
        publish(scores, comparisons, benchmarks, selection["winner"])


if __name__ == "__main__":
    main()
