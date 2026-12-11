"""Publish the five-backbone review using the 14 measures in the BirdCam reference."""

from study_documents import study_document


import argparse
import os
import statistics
import tempfile
import time
from pathlib import Path

from run_ce_backbones import MANIFEST, ROOT, SEEDS, STUDY, read, sha, write_json

REPORT = ROOT / "doc/b2-candidate-review.md"
REFERENCE = ROOT / "doc/bird-classification-metrics.md"
HISTORICAL = (
    ROOT
    / "bird_baseline/experiments/expansion-50-birdtrace-kd/postselection/metrics.json"
)
NAMES = {
    "mobilenet_v2": "MobileNetV2",
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnet_b2": "EfficientNet-B2",
    "efficientnet_b3": "EfficientNet-B3",
    "convnext_tiny": "ConvNeXt-Tiny",
}
CONTROL = "mobilenet_v2"
ELIGIBLE = tuple(name for name in NAMES if name != "convnext_tiny")


def link(label, path):
    return f"[{label}]({Path(os.path.relpath(path, REPORT.parent)).as_posix()})"


def table(headers, rows):
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(out)


def cells(diagnostics):
    runs = {(r["backbone"], r["seed"]): r for r in diagnostics["runs"]}
    if (
        set(runs) != {(arch, s) for arch in NAMES for s in SEEDS}
        or len(diagnostics["runs"]) != 15
    ):
        raise ValueError("The candidate report requires all fifteen frozen checkpoints")
    return runs


def mean_score(runs, arch, split, key):
    return statistics.mean(runs[arch, s]["metrics"][split][key] for s in SEEDS)


def pct(x):
    return f"{x:.2%}"


def split_tables(runs, split):
    quality, probability = [], []
    for arch, display in NAMES.items():
        per_seed = [runs[arch, s]["metrics"][split] for s in SEEDS]
        if any(v is None for v in per_seed):
            raise ValueError(f"Incomplete panel: {split}/{arch}")
        sizes = {x["n"] for x in per_seed}
        if len(sizes) != 1:
            raise ValueError("Different photo counts across seeds")

        def avg(key, records=per_seed):
            return statistics.mean(x[key] for x in records)

        quality.append(
            [
                display,
                " / ".join(f"{x['correct']:,}" for x in per_seed),
                f"{per_seed[0]['n']:,}",
                pct(avg("accuracy")),
                pct(avg("balanced_accuracy")),
                f"{avg('mcc'):.4f}",
                pct(avg("top3_accuracy")),
                f"{avg('macro_f1_observed_classes'):.4f}",
                pct(avg("worst_class_recall")),
            ]
        )
        probability.append(
            [
                display,
                *[
                    f"{avg(k):.4f}"
                    for k in ("nll", "ece", "brier", "aurc", "silhouette_score")
                ],
                pct(avg("knn_accuracy")),
            ]
        )
    return "\n\n".join(
        (
            table(
                [
                    "백본",
                    "시드 42 / 43 / 44 정답 수",
                    "사진/시드",
                    "Top-1",
                    "Balanced Accuracy",
                    "MCC",
                    "Top-3",
                    "Macro-F1",
                    "최저 종 Recall¹",
                ],
                quality,
            ),
            table(
                [
                    "백본",
                    "NLL ↓",
                    "ECE ↓",
                    "Brier ↓",
                    "AURC ↓",
                    "Silhouette ↑",
                    "5-NN ↑",
                ],
                probability,
            ),
        )
    )


def worst_cases(runs, keys, korean):
    rows = []
    for arch, display in NAMES.items():
        values = []
        for seed in SEEDS:
            score = runs[arch, seed]["metrics"]["test"]
            rates = []
            for i in score["worst_class_indices"]:
                sp = score["per_class"][i]
                rates.append(f"{korean[keys[i]]} {sp['correct']}/{sp['support']}")
            values.append(", ".join(rates))
        rows.append([display, *values])
    return table(["백본", "시드 42", "시드 43", "시드 44"], rows)


def error_tables(runs, korean, keys, base_path):
    import numpy as np

    rows = []
    for arch, display in NAMES.items():
        matrix = np.sum(
            [runs[arch, s]["metrics"]["test"]["confusion"] for s in SEEDS], axis=0
        )
        np.fill_diagonal(matrix, 0)
        entries = []
        for index in np.argsort(-matrix.ravel(), kind="stable")[:3]:
            i, j = divmod(int(index), len(keys))
            if matrix[i, j]:
                entries.append(
                    f"{korean[keys[i]]} → {korean[keys[j]]} ({matrix[i, j]}건)"
                )
        rows.append(
            [
                display,
                " · ".join(entries) or "0건",
                link("50×50 CSV", base_path / "confusion" / f"{arch}.csv"),
            ]
        )
    return table(["백본", "가장 자주 반복된 혼동 3쌍", "전체 행렬"], rows)


def efficientnet_pairs(study):
    """Compare all three eligible EfficientNets directly on matched photos and seeds."""
    import numpy as np
    from ce_backbone_analysis import paired_top1

    names = ("efficientnet_b0", "efficientnet_b2", "efficientnet_b3")
    reference = None
    correct = {}
    for name in names:
        values = []
        for seed in SEEDS:
            path = study / "evaluation/runs" / f"{name}-s{seed}" / "predictions.npz"
            if read(path.parent / "receipt.json")["predictions_sha256"] != sha(path):
                raise ValueError(f"Test predictions changed for {name}/{seed}")
            with np.load(path, allow_pickle=False) as data:
                identity = tuple(
                    data[k]
                    for k in (
                        "photo_id",
                        "group_id",
                        "labels",
                        "input_sha256",
                        "class_order",
                    )
                )
                if reference is None:
                    reference = identity
                elif any(
                    not np.array_equal(a, b)
                    for a, b in zip(reference, identity, strict=True)
                ):
                    raise ValueError(
                        "Pairwise candidates have different fixed-test inputs"
                    )
                values.append(data["offline_logits"].argmax(1) == data["labels"])
        correct[name] = np.stack(values)
    pairs = {}
    for i, baseline in enumerate(names[:-1]):
        others = names[i + 1 :]
        group = np.stack([correct[k] for k in (baseline, *others)])
        deltas = paired_top1(group, reference[1], draws=10000)
        for candidate, result in zip(others, deltas, strict=True):
            pairs[(baseline, candidate)] = result
    return pairs


def pair_table(pairs):
    rows = []
    for (baseline, candidate), result in pairs.items():
        lo, hi = result["group_ci95_pp"]
        rows.append(
            [
                f"{NAMES[candidate]} − {NAMES[baseline]}",
                *[f"{s['net']:+d}" for s in result["seeds"]],
                f"{result['mean_delta_pp']:+.2f}",
                f"{lo:+.2f} ~ {hi:+.2f}",
            ]
        )
    return table(
        [
            "같은 사진의 차이",
            "시드 42 순정답",
            "시드 43",
            "시드 44",
            "평균 차이 (%p)",
            "촬영 그룹 95% 구간 (%p)",
        ],
        rows,
    )


def replay_notes(study, diagnostics):
    rows = []
    for run in diagnostics["runs"]:
        verification = run.get("replay", {})
        if verification.get("status", "strict") == "strict":
            continue
        path = study / verification["evidence_path"]
        if sha(path) != verification["evidence_sha256"]:
            raise ValueError("Changed diagnostic replay evidence")
        panels = verification["splits"]
        evidence = read(path)
        first = evidence.get("initial_diagnostic_verification", evidence)["splits"]
        rows.append(
            [
                f"{NAMES[run['backbone']]} · {run['seed']}",
                f"{first['test']['rows_outside_tolerance']}장 / {first['field_detected']['rows_outside_tolerance']}장",
                *[
                    f"{panels[s]['changed_rows']}장 / {panels[s]['max_abs_logit_difference']:.6g}"
                    for s in ("test", "field_detected")
                ],
                link("재실행 기록", path),
            ]
        )
    if not rows:
        return []
    return [
        "### 체크포인트 재실행 검증",
        (
            "아래 실행에서는 같은 체크포인트와 입력을 다시 계산했을 때 일부 사진의 원시 로짓이 저장값과 달랐다. "
            "고정 테스트·운영 분류 지표는 최초 평가에서 저장한 로짓으로 계산했다. "
            "표현 지표는 동일한 가중치의 헤드 직전 특징에서 계산했다. "
            "첫 재계산과 최종 확인 결과를 최초 저장값과 비교했다. 최종 열에는 허용 오차를 넘은 사진 수와 로짓의 최대 절대 차이를 표시했다. "
            "각 사진의 Top-1과 Top-3 종은 일치했다. 수치 차이의 원인은 확인되지 않았다."
        ),
        table(
            [
                "백본 · 시드",
                "첫 재계산 차이 (테스트 / 운영 검출)",
                "최종 고정 테스트",
                "최종 운영 탐지 성공",
                "근거",
            ],
            rows,
        ),
    ]


def inference_section(study, benchmark, scores):
    models = benchmark["models"]
    protocol = benchmark["protocol"]
    single_rows, batch_rows, resources = [], [], []
    for arch, name in NAMES.items():
        model = models[arch]
        single, batch = model["batch1"], model["batch32"]
        single_rows.append(
            [
                name,
                pct(scores[arch]["offline"]["mean_accuracy"]),
                f"{single['median_ms']:.2f}",
                f"{single['p95_ms']:.2f}",
                f"{single['peak_allocated_bytes'] / 2**20:.1f}",
            ]
        )
        batch_rows.append(
            [
                name,
                f"{batch['median_ms']:.2f}",
                f"{batch['p95_ms']:.2f}",
                f"{batch['throughput_images_s']:,.1f}",
                f"{batch['peak_allocated_bytes'] / 2**20:.1f}",
            ]
        )
        resources.append(
            [
                name,
                f"{model['parameters'] / 1e6:.2f}",
                f"{model['macs_per_image'] / 1e9:.3f}",
                f"{model['checkpoint_bytes'] / 2**20:.1f}",
                f"{1e6 / (60 * single['throughput_images_s']):.1f}",
                f"{1e6 / (60 * batch['throughput_images_s']):.1f}",
            ]
        )
    b3, b2 = models["efficientnet_b3"], models["efficientnet_b2"]
    accuracy_gap = 100 * (
        scores["efficientnet_b3"]["offline"]["mean_accuracy"]
        - scores["efficientnet_b2"]["offline"]["mean_accuracy"]
    )
    fastest = min(NAMES, key=lambda a: models[a]["batch1"]["median_ms"])
    batch_best = max(NAMES, key=lambda a: models[a]["batch32"]["throughput_images_s"])
    output = study / "evaluation"
    return [
        "## 추론 시간과 GPU 메모리",
        (
            f"한 장씩 분류할 때 중앙 지연 시간이 가장 짧은 모델은 {NAMES[fastest]}"
            f"({models[fastest]['batch1']['median_ms']:.2f} ms)였다. 32장씩 처리할 때는 "
            f"{NAMES[batch_best]}가 초당 {models[batch_best]['batch32']['throughput_images_s']:,.1f}장으로 가장 빨랐다."
        ),
        (
            f"EfficientNet-B3의 테스트 Top-1은 EfficientNet-B2보다 {accuracy_gap:+.2f}%p였다. "
            f"B3는 B2에 비해 사진 한 장의 중앙 지연 시간이 {b3['batch1']['median_ms'] - b2['batch1']['median_ms']:.2f} ms 길었다. "
            f"배치 32에서는 같은 수의 사진을 처리하는 시간이 {b2['batch32']['throughput_images_s'] / b3['batch32']['throughput_images_s']:.2f}배였고, "
            f"피크 GPU 메모리는 {b2['batch32']['peak_allocated_bytes'] / 2**20:.1f} MiB에서 "
            f"{b3['batch32']['peak_allocated_bytes'] / 2**20:.1f} MiB로 늘었다."
        ),
        (
            f"측정 장비는 {benchmark['environment']['gpu']}, 실행 환경은 WSL2의 PyTorch {benchmark['environment']['torch']}다. "
            f"입력과 가중치는 {benchmark['environment']['dtype']}이고 TF32 허용 설정은 "
            f"cuDNN 합성곱 {'켜짐' if benchmark['environment']['cudnn_allow_tf32'] else '꺼짐'}, "
            f"CUDA 행렬곱 {'켜짐' if benchmark['environment']['cuda_matmul_allow_tf32'] else '꺼짐'}이다. "
            f"각 백본의 시드 42 선정 체크포인트에 테스트 50종에서 뽑은 같은 사진 {protocol['n_unique']:,}장을 사용했다. "
            f"전처리한 224×224 입력을 GPU에 올리고 예열한 뒤 모델 순서를 바꿔 {protocol['rounds']}회 측정했다. "
            "저장된 테스트 예측과 배치 1·32에서 가장 높은 점수를 받은 종이 모든 표본에서 일치했다. "
            "각 호출의 CPU 시작부터 GPU의 50종 로짓 계산 완료까지 동기화해 잰 경과 시간이다. "
            "카메라 입력, 디코딩, 탐지·크롭, 메모리 전송 및 모델 로딩은 측정 범위 밖이다. "
            "정확도 열은 같은 테스트 4,451장에서 얻은 세 시드 평균이다. Jetson 실기 지연 시간은 별도 측정이 필요하다."
        ),
        (
            f"모델·배치별 각 측정 구간은 최소 {protocol['min_block_seconds']:g}초였다. "
            f"모델당 총 호출 수는 한 장씩 {min(m['batch1']['calls'] for m in models.values()):,}~"
            f"{max(m['batch1']['calls'] for m in models.values()):,}회, 32장씩 {min(m['batch32']['calls'] for m in models.values()):,}~"
            f"{max(m['batch32']['calls'] for m in models.values()):,}회다. p50은 중앙값이고, p95는 호출 95%가 끝난 시간이다."
        ),
        "### 사진 한 장의 응답 시간과 메모리",
        table(
            [
                "백본",
                "테스트 Top-1",
                "1장 p50 (ms)",
                "1장 p95 (ms)",
                "피크 GPU 메모리 (MiB)",
            ],
            single_rows,
        ),
        "### 배치 32의 처리 시간과 메모리",
        table(
            [
                "백본",
                "32장 p50 (ms/배치)",
                "32장 p95 (ms/배치)",
                "처리량 (장/초)",
                "피크 GPU 메모리 (MiB)",
            ],
            batch_rows,
        ),
        (
            "두 표의 피크 GPU 메모리는 한 모델을 GPU에 올리고 예열한 뒤, 해당 배치의 입력·중간 특징·출력을 포함해 "
            "PyTorch 텐서에 동시에 할당된 최대 용량이다. CUDA 드라이버와 할당기가 예약해 둔 여유 공간은 집계에서 제외했다."
        ),
        "!"
        + link(
            "백본별 정확도, 추론 지연 시간, 배치 처리량과 피크 GPU 메모리",
            output / "inference-comparison.png",
        ),
        "### 모델 크기·연산량과 100만 장 처리 시간",
        table(
            [
                "백본",
                "파라미터 (백만 개)",
                "연산량 (GMAC/장)",
                "체크포인트 (MiB)",
                "1장씩 처리 (분)",
                "32장씩 처리 (분)",
            ],
            resources,
        ),
        (
            "MAC은 곱셈과 누산 한 쌍이다. 224×224 한 장의 합성곱과 선형층을 집계했으며 정규화·활성화 등은 제외했다. "
            "100만 장 처리 시간은 배치별 실측 처리량(장/초)으로 환산한 연속 실행 시간이다. "
            "환경 설정, 체크포인트·사진 식별자, 호출별 시간과 배치별 피크 메모리를 원자료에 기록했다. "
            + link("추론 벤치마크 원자료", output / "inference-benchmark.json")
        ),
    ]


def teacher_inference_section(benchmark, scores, timing, memory):
    models = {"birdtrace": timing, **benchmark["models"]}
    display = {"birdtrace": "BirdTrace FastViT-MA36 (교사)", **NAMES}
    rows = []
    for arch, name in display.items():
        single, batch = models[arch]["batch1"], models[arch]["batch32"]
        usage = memory["models"][arch]
        accuracy = (
            timing["test_correct"] / timing["test_n"]
            if arch == "birdtrace"
            else scores[arch]["offline"]["mean_accuracy"]
        )
        rows.append(
            [
                name,
                "384×384" if arch == "birdtrace" else "224×224",
                pct(accuracy),
                f"{single['median_ms']:.2f} / {single['p95_ms']:.2f}",
                f"{batch['median_ms']:.2f}",
                f"{batch['throughput_images_s']:,.1f}",
                f"{usage['batch1']['observed_peak_increment_bytes'] / 2**20:,.1f}",
                f"{usage['batch32']['observed_peak_increment_bytes'] / 2**20:,.1f}",
            ]
        )
    b3 = models["efficientnet_b3"]
    graph = timing["complexity"]
    return [
        '<a id="teacher-inference"></a>',
        "## BirdTrace 교사와 학생의 추론 비교",
        (
            f"BirdTrace는 고정 테스트 {timing['test_n']:,}장에서 {timing['test_correct']:,}장을 맞혔다"
            f"({pct(timing['test_correct'] / timing['test_n'])}). 한 장 추론의 중앙값은 "
            f"{timing['batch1']['median_ms']:.2f} ms로 EfficientNet-B3의 "
            f"{timing['batch1']['median_ms'] / b3['batch1']['median_ms']:.2f}배였다. "
            f"배치 32로 같은 사진 수를 처리하는 데 걸리는 시간은 "
            f"{b3['batch32']['throughput_images_s'] / timing['batch32']['throughput_images_s']:.2f}배였다. "
            "학생의 테스트 Top-1은 시드 42·43·44의 평균이고, 학생의 시간과 메모리는 시드 42 체크포인트에서 쟀다."
        ),
        table(
            [
                "모델",
                "입력",
                "테스트 Top-1",
                "1장 p50 / p95 (ms)",
                "32장 p50 (ms/배치)",
                "배치 32 (장/초)",
                "1장 GPU 메모리 증가 (MiB)",
                "32장 GPU 메모리 증가 (MiB)",
            ],
            rows,
        ),
        (
            f"384×384 사진 한 장에서 교사의 합성곱·선형층은 {graph['conv_linear_macs'] / 1e9:.3f} GMAC으로, "
            f"같은 방식으로 센 EfficientNet-B3({b3['macs_per_image'] / 1e9:.3f} GMAC)의 "
            f"{graph['conv_linear_macs'] / b3['macs_per_image']:.1f}배다. "
            f"교사의 어텐션 행렬곱까지 합하면 {graph['total_macs'] / 1e9:.3f} GMAC이다. "
            f"배포 그래프의 파라미터는 {graph['deployed_parameters'] / 1e6:.2f}백만 개, "
            f"ONNX 파일은 {timing['checkpoint_bytes'] / 2**20:.1f} MiB다."
        ),
        (
            f"시간 비교에는 같은 RTX 4070 SUPER와 같은 사진 {benchmark['protocol']['n_unique']}장을 사용했다. "
            "입력은 GPU에 올린 상태에서 원본 방향으로 한 번 분류하고 GPU 계산이 끝날 때까지 쟀다. "
            "학생은 PyTorch의 224×224 입력과 50종 헤드, 교사는 ONNX Runtime CUDA의 384×384 입력과 "
            "10,480종 헤드를 사용했다. 둘 다 FP32이며 학생의 cuDNN 합성곱에는 TF32를 허용했고 교사는 TF32를 껐다. "
            "교사 배치 1은 공식 그래프, 배치 32는 같은 가중치를 쓰는 동적 배치 그래프다. "
            "교사는 GPU에 미리 할당한 출력 버퍼에 로짓을 기록했다. 교사 정확도는 이 출력에서 실험 대상 50종을 골라 산출했다. "
            "측정 차이에는 해상도, 연산 그래프와 실행 엔진의 차이가 함께 들어 있다."
        ),
        (
            "메모리 두 열은 모든 모델에 같은 CUDA 측정 방법을 적용한 값이다. "
            "새 프로세스에서 모델을 올리기 전을 기준으로, 추론 후 동기화 지점에서 장치 전체 사용량의 증가분을 관측했다. "
            "표는 독립 실행 세 번에서 각각 관측한 최대 증가분의 중앙값이다. "
            "여기에는 가중치, 입출력, 실행 엔진이 확보한 버퍼가 포함되며, 관측 시점 사이의 순간 최대치는 달라질 수 있다. "
            "앞 절의 학생 메모리 표는 PyTorch가 텐서에 직접 할당한 피크를 보여 준다."
        ),
        "[교사 추론과 공통 메모리 측정 원자료](#source-teacher-inference)",
    ]


def training_recipe_section(study_spec):
    """Describe the two-stage CE protocol used by the fifteen reviewed runs."""
    counts = study_spec["counts"]
    classes = len(study_spec["class_order"])
    image = study_spec["preprocess"]
    size = image["size"]
    seeds = "·".join(map(str, study_spec["seeds"]))
    batch = study_spec["batch_size"]
    rows = [
        [
            "1. 분류 헤드 학습 (linear probe)",
            "백본 고정, 분류 헤드만 갱신",
            f"헤드 {study_spec['probe_lr']:g}",
            f"{study_spec['probe_epochs']} epoch",
            f"원본과 좌우 반전의 특징을 미리 계산해 매 epoch 모두 사용 ({2 * counts['train']:,}개)",
        ],
        [
            "2. 전체 미세조정",
            "백본과 분류 헤드 갱신",
            f"백본 {study_spec['ft_backbone_lr']:.5f} / 헤드 {study_spec['ft_head_lr']:g}",
            f"최대 {study_spec['ft_epochs']} epoch",
            f"매 epoch 사진당 한 번 사용 ({counts['train']:,}장), 좌우 반전 확률 0.5",
        ],
    ]
    weights = study_spec["initializations"]
    return "\n\n".join(
        [
            '<a id="training-recipe"></a>',
            "## 학습 레시피와 하이퍼파라미터",
            table(
                ["공통 설정", "적용한 값"],
                [
                    [
                        "데이터 분할",
                        f"{classes}종 · 학습 {counts['train']:,}장 · 검증 {counts['val']:,}장 · "
                        f"고정 테스트 {counts['test']:,}장",
                    ],
                    ["반복", f"백본 {len(study_spec['backbones'])}개 × 시드 {seeds}"],
                    [
                        "입력",
                        f"EXIF 방향 보정 → {image['color']} → 종횡비를 유지한 양선형 리사이즈 → "
                        f"{size}×{size} 중앙 패딩 (RGB {', '.join(map(str, image['padding_rgb']))})",
                    ],
                    [
                        "정규화",
                        f"픽셀값을 {image['scale']:g}로 나눈 뒤 채널별 평균 {tuple(image['mean'])}, "
                        f"표준편차 {tuple(image['std'])}로 정규화",
                    ],
                    [
                        "분류 헤드",
                        f"전역 평균 풀링 → Dropout {study_spec['head_dropout']:g} → 선형층 ({classes}종). "
                        "ConvNeXt-Tiny는 풀링 뒤 원래의 LayerNorm을 적용",
                    ],
                    [
                        "손실",
                        "정답 레이블의 교차 엔트로피(CE). 클래스 가중치는 학습 장수 ÷ (종 수 × 해당 종 장수)로 "
                        "계산해 이번 실험에서는 모든 종이 1.0",
                    ],
                    [
                        "최적화",
                        f"{study_spec['optimizer']}, 배치 크기 {batch}, weight decay {study_spec['weight_decay']:g}. "
                        "단계 안에서는 학습률 고정",
                    ],
                    [
                        "연산 정밀도",
                        "FP32 (AMP 비활성), 결정적 알고리즘 사용. TF32는 cuDNN에서 허용하고 행렬 곱에서는 비활성",
                    ],
                    [
                        "학습 환경",
                        f"{study_spec['device']}, Python {study_spec['python']}, PyTorch {study_spec['torch']}, "
                        f"torchvision {study_spec['torchvision']}",
                    ],
                ],
            ),
            table(["단계", "학습 대상", "학습률", "학습 기간", "데이터 증강"], rows),
            (
                "헤드 단계에서 검증 성적이 가장 좋은 가중치를 복원하고 새 AdamW로 전체 미세조정을 시작했다. "
                "두 단계 모두 백본은 평가 모드로 두어 BatchNorm 통계와 백본의 확률적 층을 고정하고, "
                "분류 헤드의 Dropout은 학습 중에 활성화했다."
            ),
            (
                f"전체 미세조정에서는 검증 Macro-F1 최고값을 연속 {study_spec['patience']} epoch 동안 "
                "갱신하지 못하면 종료했다. 최종 가중치는 두 단계 전체에서 검증 Macro-F1이 가장 높은 "
                "epoch를 선택했고, 동률이면 검증 CE가 더 낮은 쪽을 택했다. "
                "[시드별 선택·종료 epoch와 학습 곡선](#detail-training)"
            ),
            table(
                ["백본", "torchvision 사전학습 가중치", "초기 가중치 파일"],
                [
                    [
                        NAMES[arch],
                        f"`{weights[arch]['weights_enum']}`",
                        f"`{weights[arch]['file']}`",
                    ]
                    for arch in study_spec["backbones"]
                ],
            ),
            "초기 가중치의 SHA-256과 전체 설정은 실험 명세에 기록돼 있다. "
            "[실험 명세 원문](#source-study) · [학습 기록과 원자료 ZIP](#source-data)",
        ]
    )


def render_review(
    study,
    diagnostics,
    comparison,
    korean,
    historical,
    direct_pairs=None,
    benchmark=None,
    teacher_evidence=None,
    *,
    study_spec=None,
):
    data_dir = study / "evaluation" / "diagnostics"
    runs, keys = cells(diagnostics), diagnostics["class_order"]
    if diagnostics["train_reference_n"] != 60000 or diagnostics["seeds"] != list(SEEDS):
        raise ValueError("Unexpected k-NN reference count or seed list")
    if (
        historical["manifest_sha256"] != diagnostics["manifest_sha256"]
        or historical["class_order"] != keys
    ):
        raise ValueError(
            "The historical 50-class B0 reference differs in dataset or roster"
        )
    for split, expected in (
        ("val", 4455),
        ("test", 4451),
        ("field_detected", comparison["field_detector"]["detected"]),
    ):
        for record in runs.values():
            if record["metrics"][split]["n"] != expected:
                raise ValueError(f"Unexpected {split} size")
    offline = comparison["scores"]
    ranked = sorted(
        ELIGIBLE,
        key=lambda a: (
            -sum(offline[a]["offline"]["correct_per_seed"]),
            -mean_score(runs, a, "val", "macro_f1_observed_classes"),
            mean_score(runs, a, "val", "nll"),
            ELIGIBLE.index(a),
        ),
    )
    first, second = ranked[:2]
    all_best = max(NAMES, key=lambda a: offline[a]["offline"]["mean_accuracy"])
    gain = comparison["comparisons"].get(first)
    gap = 100 * (
        offline[first]["offline"]["mean_accuracy"]
        - offline[second]["offline"]["mean_accuracy"]
    )
    avg = lambda a, k: mean_score(runs, a, "test", k)
    ece = min(NAMES, key=lambda a: avg(a, "ece"))
    knn = max(NAMES, key=lambda a: avg(a, "knn_accuracy"))
    eligible_ece = min(ELIGIBLE, key=lambda a: avg(a, "ece"))
    eligible_knn = max(ELIGIBLE, key=lambda a: avg(a, "knn_accuracy"))
    parts = [
        "# BirdCam 50종 CE 백본 후보 비교",
        (
            f"**B2 선정 대상 네 백본 중 고정 테스트 Top-1 평균이 가장 높은 후보는 {NAMES[first]} "
            f"({pct(avg(first, 'accuracy'))})다.** 다음 후보 {NAMES[second]}와의 차이는 {gap:.2f}%p다. "
            f"ConvNeXt-Tiny를 포함한 다섯 모델 전체의 최고값은 {NAMES[all_best]}의 "
            f"{pct(avg(all_best, 'accuracy'))}다. 이 문서는 B2 확정 전 사용자 검토를 위한 측정 결과다."
        ),
        (
            f"신뢰도와 표현에서는 ECE가 가장 낮은 모델이 {NAMES[ece]}({avg(ece, 'ece'):.4f}), "
            f"학습 사진을 참조한 5-NN 정확도가 가장 높은 모델이 {NAMES[knn]}({pct(avg(knn, 'knn_accuracy'))})였다. "
            "선정용 Top-1은 각 시드의 최고 검증 Macro-F1 체크포인트를 고정한 뒤 동일한 테스트 사진으로 산출했다."
        ),
        (
            f"B2 선정 대상에서는 {NAMES[eligible_ece]}의 평균 ECE가 {avg(eligible_ece, 'ece'):.4f}로 가장 낮았고, "
            f"5-NN 정확도는 {NAMES[eligible_knn]}가 {pct(avg(eligible_knn, 'knn_accuracy'))}로 가장 높았다. "
            f"Top-1 1위인 {NAMES[first]}의 값은 각각 {avg(first, 'ece'):.4f}, {pct(avg(first, 'knn_accuracy'))}였다."
        ),
        "50종·60,000장·224×224·CE를 고정하고 시드 42·43·44에서 반복했다. 표의 점수는 세 시드의 산술평균이다. "
        "각 시드에서 같은 테스트 사진 4,451장을 사용했다. 고정 테스트를 B2 후보의 순위 결정에도 사용하므로, "
        "순위가 가장 높은 후보의 점수에는 이 테스트에서 후보를 선택한 영향이 포함된다. "
        + link("B0의 공통 14개 지표 정의", REFERENCE)
        + " · "
        + link("선정 체크포인트 15개", study / "selection-15.json"),
        *([training_recipe_section(study_spec)] if study_spec is not None else []),
        "## 같은 사진에서 바뀐 정답",
        (
            "각 후보를 동일 시드의 MobileNetV2와 비교했다. 차이는 %p이며, 95% 구간은 같은 촬영 그룹 "
            "3,248개를 모든 백본·시드에 공통으로 10,000회 대응 재표집해 계산했다. 구간은 세 학습 시드를 고정한 사진 표집 변동이다."
        ),
    ]
    pairs = []
    for arch, display in NAMES.items():
        if arch == CONTROL:
            continue
        d = comparison["comparisons"][arch]
        ci = d["group_ci95_pp"]
        pairs.append(
            [
                display,
                *[f"{s['corrected']} / {s['regressed']}" for s in d["seeds"]],
                f"{d['mean_delta_pp']:+.2f}",
                f"{d['paired_seed_sd_pp']:.2f}",
                f"{ci[0]:+.2f} ~ {ci[1]:+.2f}",
            ]
        )
    parts.append(
        table(
            [
                "후보",
                "시드 42 복구 / 퇴행",
                "시드 43",
                "시드 44",
                "평균 차이",
                "시드 SD",
                "촬영 그룹 95% 구간",
            ],
            pairs,
        )
    )
    if gain is not None:
        lo, hi = gain["group_ci95_pp"]
        parts.append(
            f"{NAMES[first]}의 MobileNetV2 대비 평균 차이는 {gain['mean_delta_pp']:+.2f}%p"
            f"(95% 구간 {lo:+.2f} ~ {hi:+.2f}%p)다. 이 비교의 효과 범위는 지정한 학습량과 해상도에서 "
            "공개 사전학습 가중치를 포함한 백본을 교체했을 때의 차이다."
        )
    if (
        gain
        and gain["group_ci95_pp"][0] > 0
        and all(s["corrected"] > s["regressed"] for s in gain["seeds"])
    ):
        parts.append(
            f"{NAMES[first]}는 세 시드 모두 같은 사진에서 새로 맞힌 수가 새로 틀린 수보다 많았다. "
            "60,000장에서도 백본 교체로 테스트 오답이 줄었다는 관찰은 기존 백본 선택이 정확도 정체에 기여했다는 근거다. "
            "학습 규모를 바꿨을 때의 효과와 파라미터 수만의 효과는 이 비교로 구분할 수 없다."
        )
    if direct_pairs:
        parts += [
            "### EfficientNet 후보끼리의 대응 비교",
            pair_table(direct_pairs),
            (
                "순정답은 같은 시드·사진에서 추가로 맞힌 수에서 새로 틀린 수를 뺀 값이다. "
                "세 구간은 각각의 비교에서 계산했으며 구간에 0이 포함되면 이 표본에서는 차이의 방향이 불확실하다."
            ),
        ]
    parts += [
        "## 고정 테스트 · 4,451장",
        split_tables(runs, "test"),
        (
            "¹ 최저 종 Recall은 시드별로 가장 낮은 종의 Recall을 구한 뒤 세 점수를 평균했다. "
            "정답 종이 있는 클래스에서 Balanced Accuracy와 이 표의 Macro-F1을 계산한다. "
            "NLL·Brier·AURC·ECE는 작을수록 좋다. ECE 0.05는 평균 보정 오차 5%p다."
        ),
        "!"
        + link(
            "고정 테스트 지표별 세 시드 점수와 평균",
            data_dir / "metrics-comparison.png",
        ),
        "### 가장 어려웠던 종과 혼동",
        worst_cases(runs, keys, korean),
        "혼동 건수는 세 시드의 합이며, 같은 사진을 세 번 예측한 횟수다. CSV의 행은 정답 종, 열은 예측 종이다.",
        error_tables(runs, korean, keys, data_dir),
    ]
    parts += ["## 검증 · 4,455장", split_tables(runs, "val")]
    hits = comparison["field_detector"]["detected"]
    misses = comparison["field_detector"]["misses"]
    parts += [
        f"## 운영 탐지 성공 · {hits:,}장",
        split_tables(runs, "field_detected"),
        (
            f"같은 운영 탐지 상자를 모든 모델이 공유했다. 미검출 {misses:,}장은 분류 확률과 특징이 없으므로 "
            "종단 정확도에 오답으로 포함하고, 확률·표현 지표는 검출에 성공한 사진에서 계산했다."
        ),
    ]
    parts.append(
        table(
            ["백본", "운영 검출 성공 Top-1", "미검출 포함 종단 Top-1", "종단 Macro-F1"],
            [
                [
                    NAMES[a],
                    pct(offline[a]["field_detected"]["mean_accuracy"]),
                    pct(offline[a]["field_strict"]["mean_accuracy"]),
                    f"{offline[a]['field_strict']['mean_macro_f1']:.4f}",
                ]
                for a in NAMES
            ],
        )
    )
    parts += [
        "### 데이터셋 제작 크롭별 테스트 Top-1",
        table(
            ["입력", "사진/시드", *NAMES.values()],
            [
                [
                    label,
                    offline[CONTROL][s]["n"],
                    *[pct(offline[a][s]["mean_accuracy"]) for a in NAMES],
                ]
                for s, label in (
                    ("detected_single", "단일 검출"),
                    ("detected_multiple", "복수 검출 중 선택"),
                    ("no_detection", "미검출 원본"),
                )
            ],
        ),
    ]
    overall, misses = offline[first]["offline"], offline[first]["no_detection"]
    all_predictions = len(SEEDS) * overall["n"]
    all_errors = all_predictions - sum(overall["correct_per_seed"])
    miss_errors = len(SEEDS) * misses["n"] - sum(misses["correct_per_seed"])
    if all_errors > 0:
        parts.append(
            f"데이터셋 제작 때 미검출된 원본은 고정 테스트의 {pct(misses['n'] / overall['n'])}다. "
            f"{NAMES[first]}의 세 시드 전체 오답 {all_errors:,}건 가운데 이 원본에서 {miss_errors:,}건"
            f"({pct(miss_errors / all_errors)})이 발생했다. "
            "백본 교체로 전체 정확도가 오른 뒤에도 새를 찾아내기 어려운 사진에 오답이 집중됐다."
        )
    ext = diagnostics["external"]["rows"]
    parts += ["## 외부 원본"]
    if ext:
        from collections import Counter

        counts = Counter(r["training_label"] for r in ext)
        desc = ", ".join(f"{korean[k]} {n}장" for k, n in counts.items())
        parts += [
            (
                f"중복 검사를 통과한 {len(ext)}장({desc})이다. 외부 Balanced Accuracy는 이 {len(counts)}종의 Recall 평균이다. "
                "한 장 차이의 영향이 커서 외부 패널을 50종 전체의 일반화 성능으로 확대 해석하기 어렵다."
            ),
            split_tables(runs, "external"),
        ]
    else:
        parts += [
            "중복 검사를 통과해 실제로 이용 가능한 외부 사진이 없어 외부 지표는 N/A다."
        ]
    if benchmark is not None:
        parts.extend(inference_section(study, benchmark, offline))
        if teacher_evidence is not None:
            parts.extend(
                teacher_inference_section(benchmark, offline, *teacher_evidence)
            )
    parts += ["## 학습 비용과 과거 B0 대조"]
    cost = []
    for arch, display in NAMES.items():
        records = [r for r in comparison["training"] if r["backbone"] == arch]
        best = statistics.mean(
            r["selected_train_top1"] - r["selected_validation_top1"] for r in records
        )
        cost.append(
            [
                display,
                ", ".join(
                    str(r["selected_epoch"])
                    for r in sorted(records, key=lambda x: x["seed"])
                ),
                f"{100 * best:.2f}%p",
                f"{statistics.mean(r['total_training_seconds'] for r in records) / 60:.1f}",
                f"{max(r['peak_vram_bytes'] for r in records) / (1 << 30):.2f}",
            ]
        )
    parts.append(
        table(
            [
                "백본",
                "선택 epoch (42,43,44)",
                "선택 시점 학습−검증 Top-1",
                "평균 학습 시간(분)",
                "최대 GPU 메모리(GiB)",
            ],
            cost,
        )
    )
    old = historical["arms"]["KD00"]["test"]
    parts += [
        f"과거 50종 CE 기준선 KD00은 동일 고정 테스트에서 {old['correct']:,}/{old['n']:,}장"
        f"({pct(old['accuracy'])}), NLL {old['nll']:.4f}, ECE {old['ece']:.4f}, "
        f"5-NN {pct(old['knn_accuracy'])}였다. 위 세 시드 대응 비교의 대조군은 이번 실험에서 다시 학습한 MobileNetV2다. "
        + link("과거 50종 원시 지표", HISTORICAL),
        "참고 문서의 과거 21종 실험은 학습 사진 25,200장과 테스트 1,903장을 사용했다. "
        "이번 비교에서 확률과 Brier는 50종 전체로 계산했다. 모든 확률은 온도 1, ECE는 15개 등폭 구간으로 계산했다. 실루엣은 평가 사진의 분류 헤드 직전 특징과 "
        "코사인 거리로 계산했다. 5-NN은 **각 체크포인트**가 추출한 정방향 학습 사진 60,000장의 특징을 참조한다. "
        "온전한 클래스별 혼동, 외부 패널, 시드별 점수와 재현 자료를 함께 보관했다. "
        + link("15개 실행의 B0 공통 지표", data_dir / "metrics.json")
        + " · "
        + link("CE 실험 결과와 학습 곡선", study_document(study / "evaluation/report.md")),
    ]
    parts.extend(replay_notes(study, diagnostics))
    return "\n\n".join(parts) + "\n"


def publish(study, diagnostic, comparison):
    from ce_candidate_figures import write_review_assets
    from ce_review_bundle import assemble_review
    from ce_review_html import render_html

    output = study / "evaluation"
    diag_dir = output / "diagnostics"
    spec_sha = sha(study / "study-15.json")
    selection_sha = sha(study / "selection-15.json")
    results_sha = sha(output / "study-results.json")
    diagnostics_sha = sha(diag_dir / "metrics.json")
    if (
        diagnostic["study_sha256"] != spec_sha
        or diagnostic["selection_sha256"] != selection_sha
        or diagnostic["ce_results_sha256"] != results_sha
        or comparison["selection_sha256"] != selection_sha
        or read(diag_dir / "metrics.json") != diagnostic
    ):
        raise ValueError("Review inputs differ from the frozen 15-cell experiment")
    previous = output / "metrics-review.json"
    browser_report = REPORT.with_suffix(".html")
    benchmark_path = output / "inference-benchmark.json"
    teacher_timing = output / "teacher-inference-benchmark.json"
    teacher_memory = output / "teacher-inference-memory.json"
    teacher_evaluation = HISTORICAL.with_name("teacher-test.json")
    if previous.exists():
        recorded = read(previous)
        if not REPORT.exists() or sha(REPORT) != recorded["report_sha256"]:
            raise ValueError(
                "The published report has changed; preserve the reviewed version"
            )
        if browser_report.exists() and sha(browser_report) != recorded.get(
            "html_sha256"
        ):
            raise ValueError(
                "The HTML report has independent edits; preserve the reviewed version"
            )
        if "inference_sha256" in recorded and not benchmark_path.is_file():
            raise FileNotFoundError(
                "Missing inference benchmark from the published review"
            )
        if "teacher_inference_sha256" in recorded and not teacher_timing.is_file():
            raise FileNotFoundError("Missing published teacher inference benchmark")
    roster = read(ROOT / "configs/species-50.json")["classes"]
    korean = {r["key"]: r["ko"] for r in roster}
    if list(korean) != diagnostic["class_order"]:
        raise ValueError("Diagnostic classes are not in the locked 50-species order")
    benchmark = None
    teacher_evidence = None
    teacher_sources = {}
    figure = output / "inference-comparison.png"
    if benchmark_path.is_file():
        from ce_inference_figure import write_inference_figure

        benchmark = read(benchmark_path)
        seed = benchmark["protocol"]["seed"]
        checkpoint_hashes = {
            r["backbone"]: r["weights_sha256"]
            for r in diagnostic["runs"]
            if r["seed"] == seed
        }
        if (
            seed != 42
            or benchmark["selection_sha256"] != selection_sha
            or benchmark["study_sha256"] != spec_sha
            or benchmark["manifest_sha256"] != diagnostic["manifest_sha256"]
            or set(benchmark["models"]) != set(NAMES)
            or any(
                m["parity"][f"batch{batch}_top1_matches"]
                != benchmark["protocol"]["n_unique"]
                for m in benchmark["models"].values()
                for batch in (1, 32)
            )
            or {a: m["weights_sha256"] for a, m in benchmark["models"].items()}
            != checkpoint_hashes
        ):
            raise ValueError(
                "Inference benchmark differs from the reviewed CE checkpoints"
            )
        accuracies = {
            a: comparison["scores"][a]["offline"]["mean_accuracy"] for a in NAMES
        }
        write_inference_figure(figure, benchmark, accuracies)
    if teacher_timing.is_file() or teacher_memory.is_file():
        if (
            benchmark is None
            or not teacher_timing.is_file()
            or not teacher_memory.is_file()
        ):
            raise FileNotFoundError(
                "Both teacher measurements and the student benchmark are required"
            )
        timing, memory, teacher_scores = map(
            read, (teacher_timing, teacher_memory, teacher_evaluation)
        )
        student_sha = sha(benchmark_path)
        if (
            timing["student_benchmark_sha256"] != student_sha
            or memory["student_benchmark_sha256"] != student_sha
            or timing["weights_sha256"] != teacher_scores["teacher_sha256"]
            or memory["teacher_sha256"] != timing["weights_sha256"]
            or timing["teacher_evaluation_sha256"] != sha(teacher_evaluation)
            or timing["manifest_sha256"] != diagnostic["manifest_sha256"]
            or timing["selection_sha256"] != selection_sha
            or timing["environment"]["gpu"] != benchmark["environment"]["gpu"]
            or timing["protocol"]["samples"] != benchmark["protocol"]["samples"]
            or any(
                timing[f"batch{b}"]["parity"]["top1_matches"]
                != benchmark["protocol"]["n_unique"]
                for b in (1, 32)
            )
            or teacher_scores["class_order"] != diagnostic["class_order"]
            or teacher_scores["manifest_sha256"] != diagnostic["manifest_sha256"]
            or (timing["test_correct"], timing["test_n"])
            != (teacher_scores["test"]["correct"], teacher_scores["test"]["n"])
            or set(memory["models"]) != {"birdtrace", *NAMES}
            or memory["environment"]["gpu"] != benchmark["environment"]["gpu"]
            or any(
                source["environment"]["driver"] != benchmark["environment"]["driver"]
                for source in (timing, memory)
            )
            or memory["protocol"]["photo_ids"]
            != [s["photo_id"] for s in benchmark["protocol"]["samples"][:32]]
        ):
            raise ValueError(
                "Teacher inference measurements differ from the comparison's frozen inputs"
            )
        teacher_evidence = timing, memory
        teacher_sources = {
            teacher_timing: "BirdTrace 추론 시간 · 사진, 호출별 시간과 예측 검증",
            teacher_memory: "교사·학생 GPU 메모리 · 실행별 기준 사용량과 측정값",
            teacher_evaluation: "BirdTrace 고정 테스트 · 50종 분류 결과와 체크포인트 기록",
        }
    assets = write_review_assets(diag_dir, diagnostic, korean)
    rendered = render_review(
        study,
        diagnostic,
        comparison,
        korean,
        read(HISTORICAL),
        efficientnet_pairs(study),
        benchmark,
        teacher_evidence,
        study_spec=read(study / "study-15.json"),
    )
    rendered = assemble_review(
        rendered,
        report=REPORT,
        study=study,
        diagnostic=diagnostic,
        comparison=comparison,
        korean=korean,
        names=NAMES,
        reference=REFERENCE,
        historical=HISTORICAL,
        benchmark=benchmark,
        teacher_sources=teacher_sources,
    )
    with tempfile.TemporaryDirectory(dir=REPORT.parent) as stage:
        staged_md = Path(stage) / REPORT.name
        staged_html = Path(stage) / browser_report.name
        staged_md.write_bytes(rendered.encode("utf-8"))
        staged_html.write_bytes(render_html(rendered).encode("utf-8"))
        staged_html.replace(browser_report)
        staged_md.replace(REPORT)
    provenance = {
        "schema_version": 1,
        "status": "complete",
        "report_path": REPORT.relative_to(ROOT).as_posix(),
        "report_sha256": sha(REPORT),
        "html_path": browser_report.relative_to(ROOT).as_posix(),
        "html_sha256": sha(browser_report),
        "reference_path": REFERENCE.relative_to(ROOT).as_posix(),
        "reference_sha256": sha(REFERENCE),
        "study_sha256": spec_sha,
        "selection_sha256": selection_sha,
        "results_sha256": results_sha,
        "diagnostics_sha256": diagnostics_sha,
        "assets_sha256": {
            s: sha(diag_dir / s)
            for s in (assets["figure"], *assets["confusion"].values())
        },
    }
    if benchmark is not None:
        provenance.update(
            inference_sha256=sha(benchmark_path), inference_figure_sha256=sha(figure)
        )
    if teacher_evidence is not None:
        provenance.update(
            teacher_inference_sha256=sha(teacher_timing),
            teacher_memory_sha256=sha(teacher_memory),
        )
    write_json(previous, provenance)
    print(f"Published B2 candidate review: {REPORT}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-ce", action="store_true")
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Regenerate the review from verified completed diagnostics",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--allow-independent-artifacts",
        action="store_true",
        help="Use a repeated, separately verified representation measurement when archived CE logits differ on replay",
    )
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50",
    )
    args = parser.parse_args()
    from filelock import FileLock

    with FileLock(STUDY / ".review-writer.lock", timeout=0):
        expected = {"stage": "complete", "checkpoints": 15}
        while (
            not (STUDY / "progress.json").exists()
            or read(STUDY / "progress.json") != expected
        ):
            if not args.wait_for_ce:
                raise ValueError(
                    "The 15-cell CE experiment has not yet finished evaluation"
                )
            time.sleep(30)
        if args.render_only:
            output = STUDY / "evaluation"
            diag = read(output / "diagnostics/metrics.json")
            for entry in diag["runs"]:
                if sha(STUDY / entry["receipt_path"]) != entry["receipt_sha256"]:
                    raise ValueError(
                        "Diagnostic evidence differs from its saved receipt"
                    )
            publish(STUDY, diag, read(output / "study-results.json"))
            return
        import torch
        from ce_backbone_b3 import register_b3
        from ce_backbone_diagnostics import run_diagnostics
        from ce_backbone_train import build_model, configure_runtime

        configure_runtime()
        register_b3()
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for candidate diagnostics")
        frozen = read(STUDY / "selection-15.json")

        def load_model(entry):
            model = build_model(
                entry["backbone"], len(frozen["class_order"]), seed=entry["seed"]
            )
            state = torch.load(
                STUDY / entry["run_dir"] / entry["weights"],
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state, strict=True)
            return model.to(device).eval()

        print(
            "Evaluating B0 reference metrics on the fifteen selected checkpoints.",
            flush=True,
        )
        diagnostics = run_diagnostics(
            STUDY,
            MANIFEST,
            ROOT,
            frozen,
            load_model,
            device,
            batch_size=32,
            cache_dir=args.scratch / "pixels",
            allow_independent_artifacts=args.allow_independent_artifacts,
        )
        publish(STUDY, diagnostics, read(STUDY / "evaluation/study-results.json"))


if __name__ == "__main__":
    main()
