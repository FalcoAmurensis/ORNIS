"""Render the recorded BirdCam classification and representation metrics as Markdown."""

import argparse
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def write_report(directory, teacher_file=None):
    data = read(directory / "metrics.json")
    models = dict(data["models"])
    classes = data["classes"]
    teacher_file = teacher_file or directory / "teacher/metrics.json"
    if teacher_file.is_file():
        teacher = read(teacher_file)
        if teacher["class_keys"] != data["class_order"]:
            raise ValueError("Teacher metrics use a different class order")
        controls = directory.parent / "controls.json"
        if (
            controls.exists()
            and read(controls)["cache_metadata_sha256"]
            != teacher["full_cache_metadata_sha256"]
        ):
            raise ValueError("Teacher metrics belong to a different teacher cache")
        models.update(teacher["models"])
    sections = (
        ("test", "고정 테스트 크롭"),
        ("val", "검증 크롭"),
        ("field_detected", "운영 탐지 성공 크롭"),
        ("external", "외부 사진 원본"),
    )
    lines = [
        "# BirdCam 분류·신뢰도·표현 평가",
        "",
        "모델별로 동일한 평가 사진을 사용했다. NLL, ECE, Brier, AURC는 낮을수록 좋다. 나머지 점수는 높을수록 좋다. Balanced Accuracy, 표에 표시한 Macro-F1과 최저 Recall은 정답 사진이 있는 종에서 계산했다.",
        "",
    ]
    for split, title in sections:
        available = {
            name: arm["splits"][split]
            for name, arm in models.items()
            if split in arm["splits"]
        }
        if not available:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| 모델 | 정답 / 사진 | Accuracy | Balanced Accuracy | MCC | Top-3 | Macro-F1 | 최저 Recall과 해당 종 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, v in available.items():
            worst = []
            for index in v["worst_class_indices"]:
                row = v["per_class"][index]
                worst.append(
                    f"{classes[index]['ko']} {row['correct']}/{row['support']}"
                )
            lines.append(
                f"| {name} | {v['correct']:,} / {v['n']:,} | {v['accuracy']:.2%} | {v['balanced_accuracy']:.2%} | "
                f"{v['mcc']:.4f} | {v['top3_accuracy']:.2%} | {v['macro_f1_observed_classes']:.4f} | "
                f"{v['worst_class_recall']:.2%} ({', '.join(worst)}) |"
            )
        lines.extend(
            [
                "",
                "| 모델 | NLL | ECE | Brier | AURC | Silhouette | 5-NN Accuracy |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, v in available.items():
            silhouette = v["silhouette_score"]
            silhouette_text = "정의 불가" if silhouette is None else f"{silhouette:.4f}"
            lines.append(
                f"| {name} | {v['nll']:.4f} | {v['ece']:.4f} | {v['brier']:.4f} | "
                f"{v['aurc']:.4f} | {silhouette_text} | {v['knn_accuracy']:.2%} |"
            )
        lines.append("")
    lines.append(
        "JSON에는 클래스 순서, 각 종의 표본 수와 재현율, 최저 재현율에 해당하는 모든 종, 행이 정답이고 열이 예측인 혼동행렬이 들어 있다. [학생 전체 지표](metrics.json)"
    )
    if teacher_file.is_file():
        teacher_link = Path(os.path.relpath(teacher_file, directory)).as_posix()
        lines[-1] += f" · [교사 전체 지표]({teacher_link})"
    target = directory / "report.md"
    temporary = target.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--teacher-metrics", type=Path)
    args = parser.parse_args()
    print(write_report(args.directory, args.teacher_metrics))
