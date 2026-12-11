"""Build the offline 50-species Advanced KD review from finished RunPod exports."""

import csv
import hashlib
import io
import itertools
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from b1_resolution_effects import group_means
from b1_resolution_figures import png
from bird_classification_metrics import classification_metrics
from ce_review_bundle import data_uri
from ce_review_html import render_html
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "bird_baseline/experiments/runpod-advanced-kd-50-s42"
EVAL = STUDY / "evaluation"
B1 = STUDY.parent / "b1-kd-resolution-factorial/evaluation"
MASKS = [f"{i:04b}" for i in range(16)]
STUDENTS = ["ce", *MASKS]
MODELS = [*STUDENTS, "teacher"]
FACTORS = ["SDD", "CTKD", "LS", "EA-KD"]
STEM = "advanced-kd-50-review"
METRICS = (
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "mcc",
    "top3_accuracy",
    "nll",
    "ece",
    "brier",
    "aurc",
    "worst_class_recall",
)


def read(path):
    return json.loads(path.read_bytes())


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source digest mismatch: {path}")
    return raw


def unit(mask):
    if mask == "teacher":
        return "BirdTrace"
    return "KD00000" if mask == "ce" else "KD" + mask + "1"


def recipe(mask):
    if mask in ("ce", "0000", "teacher"):
        return {"ce": "CE", "0000": "Vanilla", "teacher": "BirdTrace"}[mask]
    return " + ".join(f for f, b in zip(FACTORS, mask) if b == "1")


def table(headers, rows):
    def line(fields):
        return "| " + " | ".join(str(v) for v in fields) + " |"

    return "\n".join(
        [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)]
    )


def details(title, body):
    return f"<details><summary>{title}</summary>\n\n{body}\n\n</details>"


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def percent(v):
    return f"{100 * v:.2f}%"


def load_inputs():
    result = read(EVAL / "results.json")
    manifest = read(STUDY / "manifest.json")
    selection = read(STUDY / "selection.json")
    teacher = B1 / "birdtrace-native"
    receipt = read(teacher / "receipt.json")
    for field, key in [
        ("dataset_sha256", "manifest_sha256"),
        ("roster_sha256", "taxonomy_sha256"),
        ("teacher_sha256", "weights_sha256"),
    ]:
        if manifest[field] != receipt["binding"][key]:
            raise ValueError(f"Teacher provenance differs: {field}")
    if set(result["cells"]) != set(STUDENTS) or result["seed"] != 42:
        raise ValueError("Unexpected study population")
    anchors, predictions, scores, runs = {}, {}, {}, {}
    for mask in MODELS:
        if mask == "teacher":
            raw = checked_bytes(teacher / "test.npz", receipt["files"]["test.npz"])
        else:
            stats = read(EVAL / f"{mask}.json")
            raw = checked_bytes(EVAL / f"{mask}.npz", stats["predictions_sha256"])
            run = STUDY / "runs" / f"{mask}-s42"
            runs[mask] = json.loads(
                checked_bytes(run / "metrics.json", stats["source"]["metrics_sha256"])
            )
            index = read(STUDY / "exports" / f"{unit(mask)}.json")
            weights = next(
                x for x in index["files"] if x["path"].endswith("/weights.pt")
            )
            if (
                weights["sha256"] != stats["source"]["weights_sha256"]
                or weights["sha256"] != runs[mask]["weights_sha256"]
            ):
                raise ValueError(f"Checkpoint identity mismatch: {mask}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            for key in ("photo_id", "group_id", "labels", "class_order"):
                values = arrays[key].astype(str) if key != "labels" else arrays[key]
                if key in anchors and not np.array_equal(values, anchors[key]):
                    raise ValueError(f"Unpaired data in {mask}: {key}")
                anchors[key] = values
            if mask == "teacher":
                anchors["crop_status"] = arrays["crop_status"]
            logits = arrays["logits"]
            predictions[mask] = logits.argmax(axis=1)
            scores[mask] = classification_metrics(logits, anchors["labels"])
        if mask != "teacher":
            for key in METRICS:
                if not np.isclose(
                    scores[mask][key], stats["scores"][key], atol=1e-9, rtol=0
                ):
                    raise ValueError(f"Metric mismatch: {mask} {key}")
            for key in ("accuracy", "macro_f1"):
                if not np.isclose(scores[mask][key], result["cells"][mask][key]):
                    raise ValueError(f"Inconsistent result table: {mask} {key}")
            if scores[mask]["confusion"] != stats["scores"]["confusion"]:
                raise ValueError(f"Confusion mismatch: {mask}")
    if (
        len(set(anchors["photo_id"])) != 4451
        or len(anchors["labels"]) != 4451
        or list(anchors["class_order"]) != selection["class_order"]
    ):
        raise ValueError("Unexpected fixed test cohort")
    return result, anchors, predictions, scores, runs


def plot(title, fig):
    return f"![{title}]({data_uri(png(fig), 'image/png')})"


def crop_figure(groups, models, hit):
    fig = Figure(figsize=(8.6, 3.5), layout="constrained")
    ax = fig.subplots()
    styles = [
        ("o", "#5b6770"),
        ("s", "#bc6a21"),
        ("D", "#147772"),
        ("^", "#415f9b"),
        ("X", "#7b5086"),
    ]
    for offset, model, (marker, color) in zip(
        np.linspace(-0.18, 0.18, len(models)), models, styles
    ):
        positions = np.arange(len(groups)) + offset
        ax.scatter(
            [100 * hit[model][indices].mean() for indices in groups],
            positions,
            color=color,
            marker=marker,
            label=recipe(model),
            s=40,
        )
    ax.set_yticks(range(3), ["Single detection", "Multiple detections", "No detection"])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(40, 100)
    ax.set_xlabel("Fixed test Top-1 (%)")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5, fontsize=8)
    return plot("크롭 유형별 CE·Vanilla·SDD+CTKD·CTKD·교사의 테스트 정확도", fig)


def figures(scores, runs, effects, chosen, peak):
    order = sorted(STUDENTS, key=lambda m: scores[m]["accuracy"])
    fig = Figure(figsize=(8.6, 5.5), layout="constrained")
    ax = fig.subplots()
    y = np.arange(len(order))
    for i, m in enumerate(order):
        a, b = [scores[m][k] * 100 for k in ("accuracy", "macro_f1")]
        ax.plot([a, b], [i, i], color="#a1afad")
    for k, marker, color, label in [
        ("accuracy", "o", "#13576b", "Test Top-1"),
        ("macro_f1", "s", "#cc693b", "Test Macro-F1"),
    ]:
        ax.scatter(
            [scores[m][k] * 100 for m in order],
            y,
            marker=marker,
            color=color,
            label=label,
        )
    ax.axvline(
        100 * scores["teacher"]["accuracy"],
        ls=":",
        color="#547d59",
        label="Teacher Top-1",
    )
    ax.set_yticks(y, [f"{unit(m)}    {recipe(m)}" for m in order], fontsize=8)
    ax.set_xlabel("Fixed test score (%)")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)
    first = plot("17개 학생의 테스트 Top-1과 Macro-F1", fig)

    fig = Figure(figsize=(8.8, 5), layout="constrained")
    ax = fig.subplots()
    for i, (term, acc, f1) in enumerate(effects):
        ax.barh(i, acc, height=0.64, color="#277d7b" if acc >= 0 else "#c87755")
        ax.plot(f1, i, "D", ms=4, color="#1b2933", label="Macro-F1" if i == 0 else None)
    ax.set_yticks(
        range(len(effects)), [e[0].replace("×", "x") for e in effects], fontsize=8
    )
    ax.axvline(0, lw=1, color="#44545d")
    ax.invert_yaxis()
    ax.set_xlabel("Factorial contrast (percentage points); bars = Top-1")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)
    second = plot("정확도와 Macro-F1의 15개 요인 효과", fig)

    fig = Figure(figsize=(9, 3.9), layout="constrained")
    axes = fig.subplots(1, 2)
    colors = {"ce": "#5b6770", "0000": "#bd7028", chosen: "#147772", peak: "#4365a0"}
    for phase, ax in zip(("head", "finetune"), axes):
        for m in sorted(STUDENTS, key=lambda k: k in colors):
            records = [r for r in runs[m]["history"] if r["phase"] == phase]
            ax.plot(
                [r["epoch"] for r in records],
                [100 * r["macro_f1"] for r in records],
                color=colors.get(m, "#cbd3d6"),
                lw=1.6 if m in colors else 0.7,
                label=recipe(m) if m in colors else None,
            )
        ax.set_title("Frozen head" if phase == "head" else "Fine-tuning")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Validation Macro-F1 (%)")
    axes[1].legend(fontsize=8)
    return first, second, plot("단계별 검증 Macro-F1 학습 곡선", fig)


def build():
    result, a, pred, scores, runs = load_inputs()
    cells = result["cells"]
    chosen = max(
        STUDENTS, key=lambda m: (cells[m]["val_macro_f1"], -cells[m]["val_ce"])
    )
    peak = max(STUDENTS, key=lambda m: scores[m]["accuracy"])
    order = sorted(
        STUDENTS, key=lambda m: (-cells[m]["val_macro_f1"], cells[m]["val_ce"])
    )
    labels = a["labels"]
    hit = {m: pred[m] == labels for m in MODELS}
    n = len(labels)
    bootstrap = group_means(
        np.column_stack([hit[m] for m in MODELS]),
        a["group_id"],
        [np.ones(n, dtype=bool)],
        10000,
        42,
    )[:, 0, :]

    def paired(m, base):
        diffs = (bootstrap[:, MODELS.index(m)] - bootstrap[:, MODELS.index(base)]) * 100
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        recovered = int((hit[m] & ~hit[base]).sum())
        lost = int((~hit[m] & hit[base]).sum())
        return recovered, lost, (recovered - lost) * 100 / n, lo, hi

    effects = []
    effect_intervals = []
    factorial_sample = bootstrap[:, [MODELS.index(mask) for mask in MASKS]]
    for degree in range(1, 5):
        for ix in itertools.combinations(range(4), degree):
            term = " × ".join(FACTORS[i] for i in ix)
            signs = [np.prod([1 if m[i] == "1" else -1 for i in ix]) for m in MASKS]
            vals = []
            for k in ("accuracy", "macro_f1"):
                diff = np.dot(signs, [scores[m][k] for m in MASKS]) / 8
                if not np.isclose(diff, result["effects"][k][term]):
                    raise ValueError("Contrast mismatch: " + term)
                vals.append(diff * 100)
            effects.append((term, *vals))
            effect_intervals.append(
                np.quantile(factorial_sample @ signs * (100 / 8), [0.025, 0.975])
            )
    rank_plot, effect_plot, history_plot = figures(scores, runs, effects, chosen, peak)
    roster = read(ROOT / "configs/species-50.json")["classes"]
    if [c["key"] for c in roster] != list(a["class_order"]):
        raise ValueError("Species order mismatch")
    ko = [c["ko"] for c in roster]
    sections = []
    files = {}
    add = sections.append
    add("# BirdCam 50종 Advanced KD · 네 가지 증류 기법의 조합 비교")
    add(
        f"검증 Macro-F1으로 선택한 학생은 **{unit(chosen)} ({recipe(chosen)})**다. "
        f"검증 Macro-F1은 **{percent(cells[chosen]['val_macro_f1'])}**, 고정 테스트 Top-1은 "
        f"**{scores[chosen]['correct']:,}/{n:,} ({percent(scores[chosen]['accuracy'])})**였다. "
        f"Vanilla보다 {scores[chosen]['correct'] - scores['0000']['correct']}장을 더 맞혔고 "
        f"BirdTrace 교사와는 {scores['teacher']['correct'] - scores[chosen]['correct']}장 차이였다."
    )
    add(
        f"테스트 정답 수가 가장 많았던 학생은 **{unit(peak)} ({recipe(peak)})**로 "
        f"**{scores[peak]['correct']:,}/{n:,} ({percent(scores[peak]['accuracy'])})**를 기록했다. "
        f"교사보다 {scores[peak]['correct'] - scores['teacher']['correct']}장을 더 맞혔다. "
        "체크포인트와 대표 학생은 검증 점수로 선택했고, 테스트 순위는 선택을 마친 뒤 비교했다."
    )
    wins = sum(scores[m]["correct"] > scores["0000"]["correct"] for m in MASKS[1:])
    add(
        f"추가 기법을 적용한 15개 조합 중 Vanilla의 테스트 정답 수를 넘긴 조합은 **{wins}개**였다. "
        f"네 기법을 모두 켠 조합은 Vanilla보다 {scores['0000']['correct'] - scores['1111']['correct']}장을 적게 맞혔다."
    )
    add("## 실험 설계와 학습 레시피")
    add(
        "같은 50종에 대해 학습 60,000장, 검증 4,455장, 고정 테스트 4,451장을 사용했다. "
        "CE 대조군 1개와 Vanilla를 포함한 2⁴ 요인 설계 16개를 seed 42로 학습했다. "
        "기존 B1의 CE와 Vanilla 가중치로 검증 선정 결과를 재현하지 못해 두 대조군도 RunPod에서 다시 학습했다. "
        "아래 비교의 기준은 이번 실행의 CE·Vanilla다."
    )
    add(
        table(
            ["항목", "이번 실행 조건"],
            [
                [
                    "학생 / 교사",
                    "ImageNet 초기화 ConvNeXt-Tiny 384×384 / BirdTrace-FastViT-MA36의 대응 50종 로짓",
                ],
                [
                    "입력",
                    "EXIF 방향 보정, RGB, bilinear 비율 유지 리사이즈와 중앙 패딩, ImageNet 평균·표준편차",
                ],
                [
                    "헤드 학습",
                    "백본 고정 24 epoch. 원본과 좌우 반전을 모두 사용. AdamW, 학습률 0.003",
                ],
                [
                    "미세조정",
                    "최대 30 epoch, 좌우 반전 확률 0.5. 백본 학습률 3×10⁻⁵, 분류기 3×10⁻⁴",
                ],
                [
                    "공통 조건",
                    "배치 32, weight decay 0.01, FP32, AMP 꺼짐. 행렬곱 TF32 꺼짐, cuDNN TF32 허용. 활성화 체크포인팅, 결정적 연산",
                ],
                [
                    "선정·종료",
                    "검증 Macro-F1 최대, 동률이면 검증 CE 최소. 미세조정 Macro-F1이 5 epoch 연속 개선되지 않으면 종료",
                ],
            ],
        )
    )
    add(
        "모든 학생은 정답 라벨의 클래스 가중 CE를 사용한다. Vanilla는 CE에 **0.5 × T² × KL(교사 ∥ 학생)**을 더한다. "
        "T=2로 나눈 로짓을 softmax로 바꿔 교사의 클래스 확률분포를 맞추고, T²로 손실 척도를 보정한다. "
        "관계 손실은 전 셀에서 비활성이다. 실험 ID의 네 비트는 차례로 SDD, CTKD, LS, EA-KD를 나타낸다."
    )
    add(
        table(
            ["요인", "활성 시 Vanilla에서 달라지는 부분"],
            [
                [
                    "SDD",
                    "전역과 2×2·4×4의 20개 지역 로짓을 함께 증류한다. 전역·지역 교사의 정답 여부가 다르면 해당 지역 항에 가중치 2를 준다.",
                ],
                [
                    "CTKD",
                    "T=2 대신 범위 1~21의 온도를 학습한다. 온도 파라미터에는 진행률에 따른 역방향 그래디언트와 학습률 0.001을 적용한다.",
                ],
                [
                    "LS",
                    "KL 계산 전에 교사·학생 로짓을 각각 클래스 축에서 평균 0으로 중심화하고 표본 표준편차+10⁻⁷로 나눈다.",
                ],
                [
                    "EA-KD",
                    "원시 전역 로짓(T=3)의 엔트로피 H로 각 사진의 KD 항에 0.5 × H교사 × (1 + H학생 / ln 50)을 곱한다.",
                ],
            ],
        )
    )
    add("## 17개 학생과 교사의 고정 테스트 비교")
    add(
        "학생은 검증 Macro-F1 순으로 정렬했다. Δ는 동일 사진에서 얻은 테스트 Top-1의 퍼센트포인트 차이다."
    )
    rows = []
    for m in order + ["teacher"]:
        sc = scores[m]
        rows.append(
            [
                unit(m),
                recipe(m),
                percent(cells[m]["val_macro_f1"]) if m in cells else "—",
                f"{sc['correct']:,}",
                percent(sc["accuracy"]),
                percent(sc["macro_f1"]),
                f"{100 * (sc['accuracy'] - scores['ce']['accuracy']):+.2f}",
                f"{paired(m, '0000')[2]:+.2f}",
            ]
        )
    add(
        table(
            [
                "ID",
                "추가 기법 / 기준",
                "검증 Macro-F1",
                "정답/4,451",
                "테스트 Top-1",
                "테스트 Macro-F1",
                "Δ CE (%p)",
                "Δ Vanilla (%p)",
            ],
            rows,
        )
    )
    add(rank_plot)
    add("## 같은 사진의 정답 변화")
    add(
        f"각 학생과 Vanilla·교사의 사진 ID, 정답, 그룹 ID, 50종 순서를 대조했다. "
        f"95% 구간은 테스트 사진의 {len(set(a['group_id'])):,}개 그룹을 복원추출한 대응 부트스트랩 10,000회에서 얻었다. "
        "구간은 같은 학습 가중치에서 테스트 그룹 구성이 달라질 때의 변동을 나타낸다. 학습 시드 간 분산과 유의확률은 산출하지 않았다."
    )
    pairs = []
    for m in order:
        recovered, lost, delta, lo, hi = paired(m, "0000")
        _, _, gap, gl, gh = paired("teacher", m)
        pairs.append(
            [
                unit(m),
                recovered,
                lost,
                f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                f"{gap:+.2f} [{gl:+.2f}, {gh:+.2f}]",
            ]
        )
    add(
        table(
            [
                "학생",
                "Vanilla 오답 복구(장)",
                "새 오답(장)",
                "학생−Vanilla (%p) [95%]",
                "교사−학생 (%p) [95%]",
            ],
            pairs,
        )
    )
    add(
        "CTKD 단독은 Vanilla의 오답 95장을 복구하고 정답 62장을 놓쳐 순증 33장이었다. "
        "SDD+CTKD는 94장을 복구하고 75장을 놓쳐 순증 19장이었다. "
        "네 기법을 모두 적용한 셀은 76장을 복구했지만 130장의 새 오답이 생겼다."
    )
    _, _, gap, low, high = paired(peak, "teacher")
    add(
        f"CTKD 단독과 교사의 Top-1 차이는 {gap:+.2f}%p였고 그룹별 95% 구간은 "
        f"[{low:+.2f}, {high:+.2f}]%p였다. 관측된 12장 차이에는 테스트 그룹 구성에 따른 불확실성이 있다."
    )
    add("## 네 가지 요인의 주효과와 상호작용")
    add(
        "CTKD의 평균 Top-1 효과는 +0.24%p, LS는 −0.62%p였다. "
        "Vanilla에서 CTKD만 켜면 +0.74%p지만, SDD를 켠 상태에서 CTKD를 추가하면 "
        f"{100 * (scores['1100']['accuracy'] - scores['1000']['accuracy']):+.2f}%p다. "
        "이 두 값은 LS와 EA-KD를 끈 조건의 비교이며 전체 요인표는 모든 조합을 사용한다."
    )
    add(
        "각 요인을 꺼짐 −1, 켜짐 +1로 코딩했다. 주효과는 켜진 8개 셀 평균에서 꺼진 8개 평균을 뺀 값이다. "
        "상호작용은 해당 요인 부호의 곱이 +1인 8개와 −1인 8개의 평균 차이다. 따라서 2요인 효과는 다른 조건을 평균한 차이의 차이의 절반이다. CE 대조군은 이 계산에서 제외했다."
    )
    add(
        table(
            [
                "요인",
                "테스트 Top-1 효과 (%p)",
                "Top-1 그룹 부트스트랩 95% 구간 (%p)",
                "테스트 Macro-F1 효과 (%p)",
            ],
            [
                [term, f"{acc:+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{f1:+.3f}"]
                for (term, acc, f1), (lo, hi) in zip(effects, effect_intervals)
            ],
        )
    )
    add(effect_plot)
    files["factorial-effects.csv"] = csv_bytes(
        [
            ["term", "accuracy_pp", "macro_f1_pp", "top1_low_pp", "top1_high_pp"],
            *([*row, *ci] for row, ci in zip(effects, effect_intervals)),
        ]
    )

    add("## 확률 품질과 종별 오류")
    add(
        "Balanced Acc.는 50종 재현율의 평균, MCC는 다중 클래스 상관계수다. "
        "NLL은 정답의 음의 로그확률, ECE는 신뢰도 15개 등폭 구간의 보정 오차, Brier는 클래스 확률 제곱오차의 합, "
        "AURC는 신뢰도 높은 사진부터 채택할 때의 평균 오류율이다. 네 확률·위험 지표는 낮을수록 좋다."
    )
    add(
        table(
            [
                "ID",
                "Balanced Acc.",
                "Top-3",
                "MCC",
                "NLL ↓",
                "ECE ↓",
                "Brier ↓",
                "AURC ↓",
                "최저 종 Recall",
            ],
            [
                [
                    unit(m),
                    percent(scores[m]["balanced_accuracy"]),
                    percent(scores[m]["top3_accuracy"]),
                    *(
                        f"{scores[m][k]:.4f}"
                        for k in ("mcc", "nll", "ece", "brier", "aurc")
                    ),
                    percent(scores[m]["worst_class_recall"]),
                ]
                for m in order + ["teacher"]
            ],
        )
    )
    add(
        f"Vanilla의 ECE는 {scores['0000']['ece']:.4f}였다. 정답 수가 더 많았던 SDD+CTKD와 CTKD 단독에서는 "
        f"각각 {scores[chosen]['ece']:.4f}, {scores[peak]['ece']:.4f}로 예측 신뢰도와 정확도의 간격이 커졌다."
    )
    cm = np.array(scores[chosen]["confusion"])
    baseline_cm = np.array(scores["0000"]["confusion"])
    counts = cm.sum(axis=1)
    diffs = cm.diagonal() - baseline_cm.diagonal()
    species_rows = [
        [
            ko[i],
            int(counts[i]),
            int(baseline_cm[i, i]),
            int(cm[i, i]),
            f"{diffs[i]:+d}",
            percent(cm[i, i] / counts[i]),
        ]
        for i in np.argsort(diffs, kind="stable")
    ]
    weak = np.argsort(cm.diagonal() / counts, kind="stable")[:3]
    add(
        "검증 선정 모델에서 재현율이 가장 낮은 세 종은 "
        + ", ".join(
            f"{ko[i]} {cm[i, i]}/{counts[i]}장({percent(cm[i, i] / counts[i])})"
            for i in weak
        )
        + "이다."
    )
    errors = [(int(cm[i, j]), i, j) for i, j in zip(*np.nonzero(cm)) if i != j]
    add(
        table(
            [
                "오답 방향 · 정답 → 예측",
                "SDD+CTKD (장)",
                "Vanilla (장)",
                "CTKD (장)",
                "교사 (장)",
            ],
            [
                [
                    f"{ko[i]} → {ko[j]}",
                    v,
                    baseline_cm[i, j],
                    scores[peak]["confusion"][i][j],
                    scores["teacher"]["confusion"][i][j],
                ]
                for v, i, j in sorted(errors, key=lambda x: (-x[0], x[1], x[2]))[:8]
            ],
        )
    )
    add(
        details(
            "검증 선정 모델 · 50종별 Vanilla 대비 변화",
            table(
                [
                    "종",
                    "테스트 장수",
                    "Vanilla 정답",
                    "선정 모델 정답",
                    "변화(장)",
                    "선정 모델 Recall",
                ],
                species_rows,
            ),
        )
    )
    add(
        "아래는 데이터셋 제작 시 기록한 크롭 유형별 Top-1이다. 미검출 사진에도 원본을 입력해 분류했다. "
        "실제 운영 탐지기의 미검출을 실패로 계산하는 종단 성능은 별도 평가 항목이다."
    )
    crop_rows, crop_indices = [], []
    crop_models = ["ce", "0000", chosen, peak, "teacher"]
    for tag, label in [
        ("detected_single", "단일 검출 크롭"),
        ("detected_multiple", "복수 검출 크롭"),
        ("no_detection", "미검출 원본"),
    ]:
        idx = a["crop_status"] == tag
        crop_indices.append(idx)
        crop_rows.append(
            [label, int(idx.sum()), *(percent(hit[m][idx].mean()) for m in crop_models)]
        )
    if not np.all(np.sum(crop_indices, axis=0) == 1):
        raise ValueError("Crop groups do not partition the fixed test")
    add(
        table(
            [
                "제작 크롭",
                "장수",
                "CE",
                "Vanilla",
                recipe(chosen),
                recipe(peak),
                "교사",
            ],
            crop_rows,
        )
    )
    detected = crop_indices[0] | crop_indices[1]
    missed = crop_indices[2]
    add(
        f"CTKD 단독은 검출 크롭 {detected.sum():,}장에서 Vanilla보다 "
        f"{hit[peak][detected].sum() - hit['0000'][detected].sum()}장을 더 맞혔다. "
        f"미검출 원본 {missed.sum()}장에서 맞힌 수는 Vanilla {hit['0000'][missed].sum()}장, CTKD 단독 "
        f"{hit[peak][missed].sum()}장, 교사 {hit['teacher'][missed].sum()}장이었다."
    )
    add(crop_figure(crop_indices, crop_models, hit))
    for m in order + ["teacher"]:
        matrix = scores[m]["confusion"]
        add(
            details(
                f"{unit(m)} · {recipe(m)} · 50종 혼동행렬 (행은 정답, 열은 예측)",
                table(
                    ["정답 / 예측", *ko],
                    [[name, *vals] for name, vals in zip(ko, matrix)],
                ),
            )
        )

    add("## 체크포인트 선정과 학습 시간")
    add(history_plot)
    add(
        "헤드와 미세조정 epoch은 각각 1부터 센다. 학습 시간은 셀별 기록이며 여러 셀이 GPU를 공유한 구간이 있다. "
        "마지막 두 셀은 RTX 5090에서 저장한 체크포인트를 RTX PRO 4500 Blackwell에서 이어 학습했다."
    )
    train_rows, history_csv = (
        [],
        [
            [
                "id",
                "phase",
                "epoch",
                "train_accuracy",
                "val_accuracy",
                "val_macro_f1",
                "val_ce",
                "seconds",
                "device",
            ]
        ],
    )
    for m in order:
        run = runs[m]
        hist = run["history"]
        best = run["selected_epoch"]
        phases = Counter(h["phase"] for h in hist)
        dev = Counter(h["device"] for h in hist)
        train_rows.append(
            [
                unit(m),
                phases["head"],
                phases["finetune"],
                best["stage"] + " " + str(best["epoch"]),
                f"{best['loss']:.4f}",
                f"{cells[m]['hours']:.2f}",
                " / ".join(
                    f"{name.replace('NVIDIA ', '').replace('GeForce ', '')} {n}회"
                    for name, n in dev.items()
                ),
            ]
        )
        history_csv.extend(
            [
                unit(m),
                h["phase"],
                h["epoch"],
                h["train"]["accuracy"],
                h["accuracy"],
                h["macro_f1"],
                h["loss"],
                h["seconds"],
                h["device"],
            ]
            for h in hist
        )
    add(
        table(
            [
                "ID",
                "헤드",
                "미세조정",
                "선정 단계·epoch",
                "선정 검증 CE",
                "학습 시간(h)",
                "GPU별 epoch",
            ],
            train_rows,
        )
    )
    files["epoch-history.csv"] = csv_bytes(history_csv)
    add("## 추론 비용과 적용 범위")
    bench = read(B1 / "inference-benchmark.json")["models"]
    add(
        "네 증류 기법은 학습 손실에만 쓰인다. 배포하는 학생은 모두 같은 ConvNeXt-Tiny 384 구조다. "
        "참고값은 B1 연구에서 RTX 4070 SUPER, FP32, 동일한 256장으로 측정한 GPU 입력→로짓 시간이다. "
        "이번 17개 체크포인트의 개별 속도, 현장 원본·외부 사진에서의 정확도, Jetson에서의 처리량은 이번 export에 측정값이 없다."
    )
    bench_rows = []
    for k, name in [
        ("B1-384-KD01-s42", "ConvNeXt-Tiny 384 · PyTorch"),
        ("birdtrace", "BirdTrace 384 · ONNX Runtime"),
    ]:
        b = bench[k]
        for batch in ("batch1", "batch32"):
            z = b[batch]
            bench_rows.append(
                [
                    name,
                    z["batch_size"],
                    f"{b['parameters'] / 1e6:.2f}",
                    f"{b['macs_including_attention_per_image'] / 1e9:.3f}",
                    f"{z['median_ms']:.2f} / {z['p95_ms']:.2f}",
                    f"{z['throughput_images_s']:.1f}",
                    f"{z['observed_peak_increment_bytes'] / 2**20:,.0f}",
                ]
            )
    add(
        table(
            [
                "B1 실측 모델",
                "배치",
                "파라미터(M)",
                "GMAC/장",
                "p50 / p95 (ms/배치)",
                "장/s",
                "GPU 메모리 증가(MiB)",
            ],
            bench_rows,
        )
    )

    add("## 원자료와 재현")
    add(
        "RunPod 원본은 프로젝트의 <code>bird_baseline/experiments/runpod-advanced-kd-50-s42/</code>에 있다. "
        "<code>evaluation/</code>의 셀별 NPZ는 사진 ID·그룹·정답·50차원 로짓을 담는다. "
        "<code>runs/&lt;mask&gt;-s42/weights.pt</code>는 검증으로 선택한 가중치, <code>resume.pt</code>는 마지막 epoch의 재개 상태다. "
        "분석 생성기는 <code>src/tools/report_advanced_kd_review.py</code>다. 아래 ZIP은 인터넷 연결 없이 내려받을 수 있다."
    )
    files["test-predictions.csv"] = csv_bytes(
        [
            [
                "photo_id",
                "group_id",
                "true_class",
                "crop_status",
                *(unit(m) for m in MODELS),
            ],
            *(
                [
                    p,
                    g,
                    a["class_order"][y],
                    tag,
                    *(a["class_order"][pred[m][i]] for m in MODELS),
                ]
                for i, (p, g, y, tag) in enumerate(
                    zip(a["photo_id"], a["group_id"], labels, a["crop_status"])
                )
            ),
        ]
    )
    files["model-comparison.csv"] = csv_bytes(
        [
            [
                "id",
                "recipe",
                "correct",
                "n",
                *METRICS,
                "val_macro_f1",
                "hours",
                "fixed_vs_vanilla",
                "lost_vs_vanilla",
                "delta_pp",
                "paired_low_pp",
                "paired_high_pp",
            ],
            *(
                [
                    unit(m),
                    recipe(m),
                    scores[m]["correct"],
                    n,
                    *(scores[m][k] for k in METRICS),
                    cells[m]["val_macro_f1"] if m in cells else "",
                    cells[m]["hours"] if m in cells else "",
                    *paired(m, "0000"),
                ]
                for m in MODELS
            ),
        ]
    )
    files["per-species.csv"] = csv_bytes(
        [
            ["id", "species", "key", "support", "correct", "predicted", "recall", "f1"],
            *(
                [
                    unit(m),
                    ko[i],
                    a["class_order"][i],
                    *(
                        row[key]
                        for key in ("support", "correct", "predicted", "recall", "f1")
                    ),
                ]
                for m in MODELS
                for i, row in enumerate(scores[m]["per_class"])
            ),
        ]
    )
    for path in [
        STUDY / "manifest.json",
        STUDY / "selection.json",
        EVAL / "results.json",
        *(EVAL / f"{m}.json" for m in STUDENTS),
        *(STUDY / "runs" / f"{m}-s42" / "recipe.json" for m in STUDENTS),
        *sorted((STUDY / "exports").glob("*.json")),
    ]:
        files[path.relative_to(STUDY).as_posix()] = path.read_bytes()
    files["reference/birdtrace-test-metrics.json"] = json.dumps(
        scores["teacher"]
    ).encode()
    files["reference/birdtrace-receipt.json"] = (
        B1 / "birdtrace-native/receipt.json"
    ).read_bytes()
    files["reference/inference-benchmark.json"] = (
        B1 / "inference-benchmark.json"
    ).read_bytes()
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    add(
        f'<a download="{STEM}-data.zip" href="{data_uri(buf.getvalue(), "application/zip")}">비교표·요인 효과·사진별 예측·학습 곡선·평가 기록 ZIP 내려받기</a>'
    )
    md = "\n\n".join(sections) + "\n"
    (ROOT / "doc" / (STEM + ".md")).write_text(md, encoding="utf-8")
    (ROOT / "doc" / (STEM + ".html")).write_text(render_html(md), encoding="utf-8")
    print(
        f"{STEM}: {len(STUDENTS)} students, {len(effects)} effects, {n} paired photos, {len(files)} archive entries"
    )


if __name__ == "__main__":
    build()
