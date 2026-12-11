"""Build the readable metric and training appendices of the offline CE candidate review."""

import csv
import json
from itertools import chain

from report_ce_candidates import NAMES, link, pct, sha, table

PANELS = {
    "val": "검증",
    "test": "고정 테스트",
    "field_detected": "운영 탐지 성공",
    "field_strict": "운영 전체",
    "external": "외부 원본",
    "detected_single": "고정 테스트 · 단일 검출 크롭",
    "detected_multiple": "고정 테스트 · 복수 검출 크롭",
    "no_detection": "고정 테스트 · 미검출 원본",
}


def _details(title, *parts):
    return "\n\n".join([f"<details><summary>{title}</summary>", *parts, "</details>"])


def _number(value):
    return "—" if value is None else f"{value:.4f}"


def _classification_panel(records, species, korean):
    classification, probability, representation, support = [], [], [], []
    for name, seed, m in records:
        label = [NAMES[name], seed]
        classification.append(
            [
                *label,
                m["correct"],
                m["n"],
                pct(m["accuracy"]),
                pct(m["balanced_accuracy"]),
                _number(m["mcc"]),
                pct(m["top3_accuracy"]),
                _number(m["macro_f1_observed_classes"]),
                _number(m["macro_f1"]),
            ]
        )
        probability.append(
            [*label, *[_number(m[key]) for key in ("nll", "ece", "brier", "aurc")]]
        )
        if "knn_accuracy" in m:
            representation.append(
                [
                    *label,
                    _number(m["silhouette_score"]),
                    m["knn_k"],
                    m["knn_correct"],
                    pct(m["knn_accuracy"]),
                    m["knn_tie_count"],
                ]
            )
        support.append(
            [
                *label,
                m["num_classes"],
                m["min_class_support"],
                pct(m["worst_class_recall"]),
                " · ".join(korean[species[i]] for i in m["worst_class_indices"]),
                m["worst_class_min_support"],
            ]
        )
    columns = ["백본", "시드"]
    parts = [
        table(
            [
                *columns,
                "정답",
                "사진",
                "Top-1",
                "Balanced Accuracy",
                "MCC",
                "Top-3",
                "Macro-F1 (정답 종)",
                "Macro-F1 (정답·예측 종)",
            ],
            classification,
        ),
        table([*columns, "NLL", "ECE", "Brier", "AURC"], probability),
        table(
            [
                *columns,
                "출력 종 수",
                "정답 종 최소 표본",
                "최저 Recall",
                "해당 종",
                "해당 종 최소 표본",
            ],
            support,
        ),
    ]
    if representation:
        parts.append(
            table(
                [
                    *columns,
                    "Silhouette",
                    "k",
                    "k-NN 정답",
                    "k-NN 정확도",
                    "이웃 최다 득표 동률 사진",
                ],
                representation,
            )
        )
    return parts


def _strict_panel(records):
    rows = []
    for name, seed, m in records:
        rows.append(
            [
                NAMES[name],
                seed,
                m["correct"],
                m["n"],
                m["detector_misses"],
                m["represented_classes"],
                pct(m["accuracy"]),
                *[
                    _number(m[key])
                    for key in (
                        "macro_precision",
                        "macro_recall",
                        "macro_f1",
                        "weighted_f1",
                        "worst_class_f1",
                    )
                ],
            ]
        )
    return table(
        [
            "백본",
            "시드",
            "정답",
            "사진",
            "미검출",
            "정답 종 수",
            "Top-1",
            "Macro precision",
            "Macro recall",
            "Macro-F1",
            "가중 F1",
            "최저 종 F1",
        ],
        rows,
    )


def _class_rows(records, species, korean, strict):
    for name, seed, m in records:
        for i, (key, counts) in enumerate(zip(species, m["per_class"], strict=True)):
            if i != counts["index"]:
                raise ValueError(f"Per-species metric order differs for {name}/{seed}")
            hits, pred = counts["correct"], counts["predicted"]
            precision = counts.get("precision", hits / pred if pred else None)
            yield [
                korean[key],
                key,
                seed,
                counts["support"],
                pred,
                hits,
                _number(precision),
                _number(counts["recall"]),
                _number(counts["f1"]),
                *([m["confusion"][i][-1]] if strict else []),
            ]


def _calibration_rows(records):
    for _, seed, m in records:
        for bucket in m["calibration_bins"]:
            yield [
                seed,
                f"{bucket['lower']:.4f}",
                f"{bucket['upper']:.4f}",
                bucket["n"],
                _number(bucket["accuracy"]),
                _number(bucket["mean_confidence"]),
            ]


def _panel_sections(panels, species, korean):
    parts = [
        '<a id="detail-seed-metrics"></a>',
        "## 시드별 평가 지표",
        (
            "각 표에서 모델·시드별 정답 수와 분모를 함께 확인할 수 있다. Macro-F1의 ‘정답 종’은 "
            "평가 사진에 정답으로 등장한 종, ‘정답·예측 종’은 정답 또는 예측에 한 번이라도 등장한 종의 평균이다. "
            "표에서 —는 분모가 없거나 정의할 수 없는 값을 가리킨다."
        ),
    ]
    for panel, title in PANELS.items():
        records = panels[panel]
        if not records:
            parts.append(f"{title}의 측정 가능한 표본이 없어 지표가 비어 있다.")
            continue
        tables = (
            [_strict_panel(records)]
            if panel == "field_strict"
            else _classification_panel(records, species, korean)
        )
        parts.append(
            _details(f"{title} · 시드별 지표 ({records[0][2]['n']:,}장)", *tables)
        )

    parts += [
        "### 종별 표본과 신뢰도 구간",
        (
            "종별 표의 표본은 정답 사진 수, 예측은 해당 종으로 분류한 사진 수다. 운영 전체에는 미검출 수를 함께 적었다. "
            "보정 표는 최대 예측 확률을 15개 등폭 구간으로 나누어 구간별 사진 수, 정확도, 평균 확률을 표시한다."
        ),
    ]
    for panel, title in PANELS.items():
        if not panels[panel]:
            continue
        parts.append(f"#### {title}")
        strict = panel == "field_strict"
        for name in NAMES:
            records = [r for r in panels[panel] if r[0] == name]
            headers = [
                "종",
                "클래스 키",
                "시드",
                "표본",
                "예측",
                "정답",
                "Precision",
                "Recall",
                "F1",
            ]
            if strict:
                headers.append("미검출")
            parts.append(
                _details(
                    f"{NAMES[name]} · 종별 지표",
                    table(headers, _class_rows(records, species, korean, strict)),
                )
            )
            if not strict:
                parts.append(
                    _details(
                        f"{NAMES[name]} · 확률 보정 구간",
                        table(
                            [
                                "시드",
                                "구간 하한",
                                "구간 상한",
                                "사진",
                                "정확도",
                                "평균 확률",
                            ],
                            _calibration_rows(records),
                        ),
                    )
                )
    return parts


def _confusion_sections(output, panels, species, korean):
    parts = [
        "## 고정 테스트 혼동행렬",
        (
            "행은 정답 종, 열은 예측 종이며 숫자는 세 시드의 예측 건수 합계다. "
            "대각선은 정답 수이고, 각 행의 합은 그 종의 테스트 표본 수에 시드 수를 곱한 값이다."
        ),
    ]
    keys = [korean[k] for k in species]
    expected = [f"{korean[k]} ({k})" for k in species]
    for name in NAMES:
        records = [m["confusion"] for a, _, m in panels["test"] if a == name]
        path = output / "diagnostics" / "confusion" / f"{name}.csv"
        with path.open(encoding="utf-8-sig", newline="") as file:
            header, *body = csv.reader(file)
        if header[1:] != expected or [r[0] for r in body] != expected:
            raise ValueError(f"Confusion CSV species order differs for {name}")
        rows = []
        for i, row in enumerate(body):
            sums = [sum(v) for v in zip(*(mat[i] for mat in records), strict=True)]
            if sums != [int(v) for v in row[1:]]:
                raise ValueError(f"Confusion CSV counts differ for {name}/{species[i]}")
            rows.append([keys[i], *sums])
        parts.append(
            _details(
                f"{NAMES[name]} · 50×50 혼동행렬",
                f'<a id="detail-confusion-{name}"></a>',
                table(["정답 종 / 예측 종", *keys], rows),
            )
        )
    return parts


def _checked_json(path, expected_hash):
    if sha(path) != expected_hash:
        raise ValueError(f"Metric source changed: {path}")
    return json.loads(path.read_bytes())


def _paired_species(comparison, korean):
    parts = [
        '<a id="detail-species-change"></a>',
        "### 기준 모델과 비교한 종별 변화",
        (
            "같은 사진에서 MobileNetV2의 오답을 후보가 맞힌 횟수와 그 반대의 횟수를 세 시드에 걸쳐 합산했다. "
            "표본 수는 시드 하나의 사진 수, 재현율 차이는 세 시드의 평균이다."
        ),
    ]
    for name, comp in comparison["comparisons"].items():
        rows = [
            [
                korean[r["class_key"]],
                r["n"],
                r["corrected_across_seeds"],
                r["regressed_across_seeds"],
                f"{r['mean_recall_delta_pp']:+.2f}",
            ]
            for r in comp["per_class"]
        ]
        parts.append(
            _details(
                f"{NAMES[name]}와 MobileNetV2 · 50종",
                table(
                    ["정답 종", "사진/시드", "복구", "퇴행", "재현율 차이 (%p)"], rows
                ),
            )
        )
    return parts


def _training_sections(study, selection, training):
    output = study / "evaluation"
    parts = [
        '<a id="detail-training"></a>',
        "## 체크포인트 선택과 학습 곡선",
        "헤드 단계와 전체 미세조정 단계의 epoch 번호는 각각 1부터 시작한다. ‘종료 F1 변화’는 마지막 두 미세조정 epoch의 검증 Macro-F1 차이다.",
        "!"
        + link(
            "같은 사진을 사용한 후보별 Top-1 차이와 촬영 그룹 95% 구간",
            output / "paired-top1.png",
        ),
        "!"
        + link("백본별 학습과 검증 Top-1, Macro-F1 및 CE 곡선", output / "curves.png"),
    ]
    summary = []
    for r in training:
        summary.append(
            [
                NAMES[r["backbone"]],
                r["seed"],
                r["head_best_epoch"],
                pct(r["head_validation_top1"]),
                r["selected_epoch"],
                pct(r["selected_train_top1"]),
                pct(r["selected_validation_top1"]),
                _number(r["selected_validation_macro_f1"]),
                _number(r["selected_validation_ce"]),
                r["last_ft_epoch"],
                _number(r["last_validation_macro_f1"]),
                f"{r['last_minus_previous_val_macro_f1']:+.4f}",
                f"{r['total_training_seconds'] / 3600:.2f}",
                f"{r['peak_vram_bytes'] / 2**30:.2f}",
            ]
        )
    parts.append(
        table(
            [
                "백본",
                "시드",
                "헤드 선택 epoch",
                "헤드 검증 Top-1",
                "최종 선택 epoch",
                "선택 학습 Top-1",
                "선택 검증 Top-1",
                "선택 검증 F1",
                "선택 검증 CE",
                "종료 epoch",
                "종료 검증 F1",
                "종료 F1 변화",
                "학습 시간 (h)",
                "피크 GPU (GiB)",
            ],
            summary,
        )
    )
    for entry in selection["runs"]:
        source = _checked_json(
            study / entry["run_dir"] / "metrics.json", entry["metrics_sha256"]
        )
        name, seed = entry["backbone"], entry["seed"]
        rows = []
        for r in source["history"]:
            scores = [
                [
                    p["correct"],
                    p["images"],
                    pct(p["accuracy"]),
                    pct(p["top3_accuracy"]),
                    _number(p["macro_f1"]),
                    _number(p["loss"]),
                ]
                for p in [r["train"], r["validation"]]
            ]
            opt = r["optimizer_batches"]
            rows.append(
                [
                    "헤드" if r["stage"] == "linear_probe" else "전체 미세조정",
                    r["epoch"],
                    *chain.from_iterable(scores),
                    opt["samples"],
                    opt["steps"],
                    _number(opt["mean_ce"]),
                    r["trainable_parameters"],
                    f"{r['elapsed_seconds']:.2f}",
                    f"{r['peak_vram_bytes'] / 2**20:.1f}",
                ]
            )
        stats = ("정답", "사진", "Top-1", "Top-3", "Macro-F1", "CE")
        parts.append(
            _details(
                f"{NAMES[name]} · 시드 {seed} · {len(rows)}개 epoch",
                table(
                    [
                        "단계",
                        "epoch",
                        *[f"{s} {m}" for s in ("학습", "검증") for m in stats],
                        "최적화 표본",
                        "스텝",
                        "배치 평균 CE",
                        "학습 파라미터",
                        "시간 (초)",
                        "피크 GPU (MiB)",
                    ],
                    rows,
                ),
            )
        )
    return parts


def review_detail_sections(study, diagnostic, comparison, korean):
    """Return Markdown tables for every panel and the two additional CE figures."""
    species = diagnostic["class_order"]
    output = study / "evaluation"
    selection = _checked_json(
        study / "selection-15.json", diagnostic["selection_sha256"]
    )
    panels = {k: [] for k in PANELS}
    for run in diagnostic["runs"]:
        name, seed = run["backbone"], run["seed"]
        raw = output / "runs" / f"{name}-s{seed}"
        receipt = json.loads((raw / "receipt.json").read_bytes())
        if receipt["weights_sha256"] != run["weights_sha256"]:
            raise ValueError(
                f"Crop metrics use a different checkpoint for {name}/{seed}"
            )
        crops = _checked_json(raw / "metrics.json", receipt["metrics_sha256"])["crops"]
        combined = {**run["metrics"], **crops}
        for panel, records in panels.items():
            if combined[panel] is not None:
                records.append((name, seed, combined[panel]))
    if any(
        records and len(records) != len(diagnostic["runs"])
        for records in panels.values()
    ):
        raise ValueError(
            "Some checkpoints lack measurements on an otherwise available panel"
        )
    parts = _panel_sections(panels, species, korean)
    parts.extend(_paired_species(comparison, korean))
    parts.extend(_confusion_sections(output, panels, species, korean))
    parts.extend(_training_sections(study, selection, comparison["training"]))
    return "\n\n".join(parts)
