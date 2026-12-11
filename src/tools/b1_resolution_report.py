"""Render the matched ConvNeXt and BirdTrace review from photo-level evidence."""

import argparse
import base64
import csv
import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout
from b1_resolution_effects import MODELS, analyze
from bird_classification_metrics import classification_metrics
from ce_backbone_analysis import _atomic
from ce_review_html import render_html
from run_b1_resolution import ARCHIVE, MANIFEST, ROOT, STUDY, freeze, read, sha

DOC = ROOT / "doc/b1-kd-resolution-review.md"
HISTORICAL = ARCHIVE.parent / "expansion-50-birdtrace-kd/postselection"
TEACHER = "birdtrace"


def label(tag):
    if tag == TEACHER:
        return "BirdTrace 384"
    _, size, arm, _ = tag.split("-")
    return f"B1 {size} {arm}" + (" · 원본" if tag == MODELS[0] else "")


def table(headers, records):
    def row(fields):
        return "| " + " | ".join(str(x) for x in fields) + " |"

    return "\n".join(
        (row(headers), row(["---"] * len(headers)), *(row(r) for r in records))
    )


def rate(x):
    return f"{x * 100:.2f}%"


def count(panel):
    return f"{panel['correct']:,}/{panel['n']:,} ({rate(panel['accuracy'])})"


def hyperlink(text, path, doc):
    return f"[{text}]({Path(os.path.relpath(path, doc.parent)).as_posix()})"


def save_docs(doc, parts):
    md = "\n\n".join(parts) + "\n"
    doc.parent.mkdir(parents=True, exist_ok=True)
    _atomic(doc.with_suffix(".html"), render_html(md).encode())
    _atomic(doc, md.encode())


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def confusion_details(metrics, classes):
    content = ["행은 정답 종, 열은 예측 종이다. 각 수는 고정 테스트 사진 장수다."]
    for tag, panels in metrics.items():
        matrix = panels["test"]["confusion"]
        records = [
            [name, *values] for name, values in zip(classes, matrix, strict=True)
        ]
        content.append(
            f"<details><summary>{label(tag)} · 50종 혼동행렬</summary>\n\n"
            + table(["정답 / 예측", *classes], records)
            + "\n\n</details>"
        )
    return "\n\n".join(content)


def _panel_valid(panel, n):
    if not isinstance(panel, dict) or panel.get("n") != n:
        return False
    correct = panel.get("correct")
    return (
        type(correct) is int
        and 0 <= correct <= n
        and abs(panel.get("accuracy", -1) - correct / n) <= 1e-6
    )


def _progress_scores(
    study, name, weights, train_metrics, global_selection, manifest_sha
):
    """Prefer final native scoring, then the independently completed full or offline scores."""
    evaluation = study / "evaluation"
    rolling = evaluation / "rolling" / name
    final = evaluation / "runs" / name
    stale = False
    for path, receipt_path, selection_path, selection_key, final_scores in (
        (
            final / "metrics.json",
            final / "receipt.json",
            global_selection,
            "selection_sha256",
            True,
        ),
        (
            rolling / "metrics.json",
            rolling / "full/receipt.json",
            rolling / "selection.json",
            "individual_selection_sha256",
            False,
        ),
    ):
        if not path.is_file() or not receipt_path.is_file():
            continue
        receipt = read(receipt_path)
        binding = receipt.get("binding", {})
        if (
            not selection_path.is_file()
            or binding.get("id") != name
            or binding.get("manifest_sha256") != manifest_sha
            or binding.get("weights_sha256") != weights
            or binding.get(selection_key) != sha(selection_path)
            or receipt.get("files", {}).get("metrics.json") != sha(path)
        ):
            stale = True
            continue
        panels = read(path)
        sizes = {
            "val": 4455,
            "test": 4451,
            "field_detected": 3257,
            "field_strict": 4451,
            "external": 13,
        }
        if not all(_panel_valid(panels.get(split), n) for split, n in sizes.items()):
            stale = True
            continue
        status = (
            "최종 평가 완료"
            if final_scores
            else f"{binding['device'].upper()} 전체 지표 채점 완료"
        )
        return panels, status, [("전체 지표", path), ("측정 기록", receipt_path)], stale
    offline = rolling / "offline.json"
    if offline.is_file() and train_metrics and train_metrics.is_file():
        result = read(offline)
        selection_path, prediction_path = (
            rolling / "selection.json",
            rolling / "offline.npz",
        )
        if (
            result.get("id") == name
            and result.get("weights_sha256") == weights
            and result.get("metrics_sha256") == sha(train_metrics)
            and selection_path.is_file()
            and result.get("selection_sha256") == sha(selection_path)
            and prediction_path.is_file()
            and result.get("predictions_sha256") == sha(prediction_path)
            and _panel_valid(result.get("test"), 4451)
        ):
            return (
                {"test": result["test"]},
                f"{result['device'].upper()} 고정 테스트 채점 완료",
                [("테스트 점수", offline), ("예측", prediction_path)],
                stale,
            )
        stale = True
    return {}, None, [], stale


def progress_report(study, doc):
    """Publish each validation-frozen checkpoint's scores as its measurements arrive."""
    if (study / "evaluation/review-receipt.json").is_file():
        raise ValueError("A verified final review is already published")
    record = read(study / "progress.json")
    source = ARCHIVE / "evaluation/diagnostics/runs/convnext_tiny-s42/metrics.json"
    base = read(source)
    teacher = read(HISTORICAL / "teacher-test.json")
    manifest_sha = read(study / "study.json")["manifest_sha256"]
    global_selection = study / "selection.json"
    baseline_accuracy = base["test"]["accuracy"]
    rows = []
    new_scored = 0
    ready = 0
    for name in MODELS:
        folder = study / "runs" / name
        checkpoints = folder / "metrics.json"
        val, weights = None, None
        scores, sources = {}, []
        if name == MODELS[0]:
            scores, status, sources = base, "기존 실측", [("기존 전체 지표", source)]
            weights = read(source.parent / "receipt.json")["binding"]["weights_sha256"]
            val = base["val"]
        elif name == TEACHER:
            scores, status = teacher, "기존 실측"
            sources = [("기존 측정", HISTORICAL / "teacher-test.json")]
            weights = teacher["teacher_sha256"]
        elif checkpoints.is_file():
            trained = read(checkpoints)
            if trained.get("status") != "completed":
                raise ValueError(f"Invalid completed training record for {name}")
            weights, val = trained["weights_sha256"], trained["validation"]
            sources = [("선정 검증", checkpoints)]
            status = "체크포인트 선정 완료 · 채점 대기"
            ready += 1
        elif (folder / "progress.json").is_file():
            last = read(folder / "progress.json")
            status = f"{last['stage']} epoch {last['epoch']} 완료"
            if last["stage"] == "full-uniform" and (folder / "resume.pt").exists():
                import torch

                try:
                    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
                except FileNotFoundError:
                    state = None  # The trainer atomically finished the cell while rendering.
                if state and (state["stage"], state["epoch"]) == (last["stage"], last["epoch"]):
                    patience = read(folder / "recipe.json")["patience"]
                    status += (f" · early stop {state['stale']}/{patience}"
                               f" · 최고 검증 F1 {state['highest_ft']:.4f}")
                del state
        else:
            status = (
                "실행 설정 준비됨" if (folder / "recipe.json").is_file() else "대기"
            )
        if weights:
            measured, phase, evidence, stale = _progress_scores(
                study, name, weights, checkpoints, global_selection, manifest_sha
            )
            if measured:
                scores, status = measured, phase
                sources.extend(evidence)
                if name not in (MODELS[0], TEACHER):
                    new_scored += 1
            if stale:
                status += " · 일치하지 않는 측정 기록 확인 필요"
        test = scores.get("test")
        val = scores.get("val", val)
        rows.append(
            [
                label(name),
                status,
                rate(val["accuracy"]) if val else "—",
                count(test) if test else "평가 대기",
                f"{100 * (test['accuracy'] - baseline_accuracy):+.2f}" if test else "—",
                f"{test['macro_f1']:.4f}" if test and "macro_f1" in test else "—",
                *(
                    count(scores[k]) if k in scores else "—"
                    for k in ("field_detected", "field_strict", "external")
                ),
                " · ".join(hyperlink(text, path, doc) for text, path in sources) or "—",
            ]
        )
    links = [
        hyperlink("실행 상태", study / "progress.json", doc),
        hyperlink("실행 로그", study / "execution.log", doc),
        hyperlink("원본 B1 측정", source, doc),
        hyperlink("BirdTrace 측정", HISTORICAL / "teacher-test.json", doc),
    ]
    sections = [
        "# B1 ConvNeXt-Tiny 증류 × 해상도 비교 · 중간 현황",
        (
            f"시드 42 · {datetime.now(timezone(timedelta(hours=9))):%Y-%m-%d %H:%M:%S KST} 갱신. "
            f"신규 7개 조건 중 검증으로 선정한 체크포인트는 {ready}개이고, 고정 테스트 점수를 확인한 조건은 {new_scored}개다. "
            f"실행기가 마지막으로 기록한 단계는 `{record['stage']}`이다."
        ),
        table(
            [
                "모델",
                "측정 상태",
                "선정 검증 Top-1",
                "고정 테스트",
                "원본 대비 %p",
                "테스트 Macro-F1",
                "운영 탐지 성공",
                "전체 운영 경로",
                "외부",
                "원자료",
            ],
            rows,
        ),
        (
            "고정 테스트는 같은 4,451장이다. 체크포인트별 CPU 측정값은 채점이 끝나는 대로 표시하고, 최종 평가가 끝나면 해당 행을 갱신한다. "
            "운영 탐지 성공은 3,257장, 전체 운영 경로는 미검출을 포함한 4,451장, 외부 평가는 13장이다."
        ),
        " · ".join(links),
    ]
    smoke_path = study / "smoke/B1-384-KD03-s42.json"
    if smoke_path.is_file():
        smoke = read(smoke_path)
        sections.insert(
            -1,
            f"실제 384 학습 배치 32에서 KD03 역전파와 AdamW 갱신을 확인했다. 피크 GPU 할당량은 {smoke['peak_vram_bytes'] / 2**30:.2f} GiB였다. "
            + hyperlink("검증 기록", smoke_path, doc),
        )
    with FileLock(str(study / ".report-publication.lock")):
        if (study / "evaluation/review-receipt.json").exists() or read(
            study / "progress.json"
        )["stage"] in ("report", "complete"):
            return
        save_docs(doc, sections)


def watch(study, doc):
    last = None
    while True:
        record = read(study / "progress.json")
        stage = record["stage"]
        if stage == "complete" or (study / "evaluation/review-receipt.json").exists():
            return
        tracked = [study / "progress.json"]
        for pattern in (
            "runs/*/recipe.json",
            "runs/*/progress.json",
            "runs/*/metrics.json",
            "selection.json",
            "evaluation/rolling/*/offline.json",
            "evaluation/rolling/*/selection.json",
            "evaluation/rolling/*/full/receipt.json",
            "evaluation/rolling/*/metrics.json",
            "evaluation/runs/*/receipt.json",
        ):
            tracked.extend(study.glob(pattern))
        stamp = tuple((p, p.stat().st_mtime_ns) for p in sorted(tracked))
        if stage != "report" and stamp != last:
            progress_report(study, doc)
            last = stamp
        time.sleep(30)


def inputs(study):
    from b1_resolution_eval import PANELS, check_receipt

    freeze(study)
    selected = read(study / "selection.json")
    weights = {e["id"]: e["weights_sha256"] for e in selected["runs"]}
    weights[TEACHER] = read(HISTORICAL / "teacher-test.json")["teacher_sha256"]
    selection_sha = sha(study / "selection.json")
    evaluation = study / "evaluation"
    bench = read(evaluation / "inference-benchmark.json")
    if (
        bench["selection_sha256"] != selection_sha
        or set(bench["models"]) != set(MODELS)
        or bench["manifest_sha256"] != selected["manifest_sha256"]
    ):
        raise ValueError("Benchmark differs from selected study")
    with MANIFEST.open(encoding="utf8") as f:
        rows = [r for line in f if (r := json.loads(line))["split"] == "test"]
    ids = [str(r["photo_id"]) for r in rows]
    groups = [str(r["group_id"]) for r in rows]
    y = [r["class_index"] for r in rows]
    edges = [max(r["width"], r["height"]) for r in rows]
    if len(set(ids)) != 4451 or len(set(groups)) != 3248:
        raise ValueError("Unexpected test photos or capture groups")
    correctness, metrics, early_comparisons = [], {}, {}
    for tag in MODELS:
        target = evaluation / "runs" / tag
        receipt = read(target / "receipt.json")
        binding = receipt["binding"]
        if (
            binding["id"] != tag
            or binding["selection_sha256"] != selection_sha
            or binding["weights_sha256"] != weights[tag]
            or bench["models"][tag]["weights_sha256"] != weights[tag]
            or bench["models"][tag]["predictions_sha256"] != sha(target / "test.npz")
        ):
            raise ValueError(f"Evaluation or benchmark checkpoint mismatch for {tag}")
        check_receipt(target, binding, ["metrics.json", *(s + ".npz" for s in PANELS)])
        metrics[tag] = read(target / "metrics.json")
        with np.load(target / "test.npz", allow_pickle=False) as panel:
            if (
                panel["photo_id"].astype(str).tolist() != ids
                or panel["group_id"].astype(str).tolist() != groups
                or panel["labels"].tolist() != y
                or panel["class_order"].tolist() != selected["class_order"]
            ):
                raise ValueError(f"Test rows differ for {tag}")
            raw = classification_metrics(panel["logits"], panel["labels"])
            test = metrics[tag]["test"]
            if any(
                raw[k] != test[k]
                for k in (
                    "correct",
                    "confusion",
                    "nll",
                    "ece",
                    "macro_f1",
                    "top3_accuracy",
                )
            ):
                raise ValueError(f"Archived metrics do not reproduce for {tag}")
            correctness.append(panel["logits"].argmax(1) == y)
            early_dir = evaluation / "rolling" / tag
            if (early_dir / "offline.json").exists():
                early = read(early_dir / "offline.json")
                if (
                    early["weights_sha256"] != weights[tag]
                    or early["selection_sha256"] != sha(early_dir / "selection.json")
                    or early["predictions_sha256"] != sha(early_dir / "offline.npz")
                ):
                    raise ValueError(f"Rolling offline reference differs for {tag}")
                with np.load(early_dir / "offline.npz", allow_pickle=False) as original:
                    for field in ("photo_id", "group_id", "class_order", "labels"):
                        if not np.array_equal(original[field], panel[field]):
                            raise ValueError(
                                f"Rolling and final {field} differ for {tag}"
                            )
                    old = original["logits"].argmax(1)
                    final = panel["logits"].argmax(1)
                    early_comparisons[tag] = {
                        "weights_sha256": weights[tag],
                        "early_device": early["device"],
                        "n": len(final),
                        "early_correct": int((old == y).sum()),
                        "final_correct": test["correct"],
                        "changed_photo_ids": panel["photo_id"][old != final].tolist(),
                    }
        sizes = tuple(
            metrics[tag][p]["n"]
            for p in ("val", "test", "field_detected", "field_strict", "external")
        )
        if sizes != (4455, 4451, 3257, 4451, 13):
            raise ValueError(f"Wrong denominators for {tag}: {sizes}")
    if correctness[0].sum() != 3940 or correctness[-1].sum() != 4115:
        raise ValueError("Seed-42 B1 or native BirdTrace failed historical parity")
    _atomic(
        evaluation / "offline-cuda-parity.json",
        json.dumps(early_comparisons, indent=2).encode(),
    )
    history = {e["id"]: read(ROOT / e["metrics_path"]) for e in selected["runs"]}
    return (
        metrics,
        bench,
        history,
        np.column_stack(correctness),
        groups,
        edges,
        selected,
    )


def build(study, doc):
    from b1_resolution_figures import make_figures
    from threadpoolctl import threadpool_limits

    metrics, benchmark, history, correct, groups, edges, selected = inputs(study)
    with threadpool_limits(limits=1):
        effects = analyze(correct, groups, edges)
    evaluation = study / "evaluation"
    effects_file = evaluation / "factorial-effects.csv"
    _atomic(effects_file, csv_bytes(effects))
    lookup = {e["term"]: e for e in effects if e["sample"] == "all"}
    summaries, performance, paired, generalization = [], [], [], []
    bench = benchmark["models"]
    for i, tag in enumerate(MODELS):
        panels, b = metrics[tag], bench[tag]
        t, x = panels["test"], panels["external"]
        f, s = panels["field_detected"], panels["field_strict"]
        delta, gap = lookup["baseline/" + tag], lookup["teacher_gap/" + tag]
        plus = int((correct[:, i] & ~correct[:, 0]).sum())
        minus = int((~correct[:, i] & correct[:, 0]).sum())
        paired.append(
            [label(tag), count(t), plus, minus, interval(delta), interval(gap)]
        )
        summaries.append(
            {
                "model": tag,
                "correct": t["correct"],
                "n": t["n"],
                "accuracy": t["accuracy"],
                "balanced_accuracy": t["balanced_accuracy"],
                "mcc": t["mcc"],
                "top3": t["top3_accuracy"],
                "macro_f1": t["macro_f1_observed_classes"],
                "nll": t["nll"],
                "ece": t["ece"],
                "brier": t["brier"],
                "aurc": t["aurc"],
                "silhouette": t["silhouette_score"],
                "knn5": t["knn_accuracy"],
                "external_accuracy": x["accuracy"],
                "external_balanced_accuracy": x["balanced_accuracy"],
                "worst_recall": t["worst_class_recall"],
                "confusion": f"runs/{tag}/metrics.json",
                "strict_top1": s["accuracy"],
                "detector_hit_top1": f["accuracy"],
                "fixed": plus,
                "regressed": minus,
                "baseline_delta_pp": delta["delta_pp"],
                "teacher_gap_pp": gap["delta_pp"],
            }
        )
        speed = [b[f"batch{n}"] for n in (1, 32)]
        performance.append(
            [
                label(tag),
                f"{b['parameters'] / 1e6:.2f}",
                f"{b['checkpoint_bytes'] / 2**20:.1f}",
                f"{b['macs_including_attention_per_image'] / 1e9:.3f}",
                *[
                    f"{v['median_ms']:.2f} / {v['p95_ms']:.2f} · {v['throughput_images_s']:,.1f} · {v['observed_peak_increment_bytes'] / 2**20:.0f}"
                    for v in speed
                ],
            ]
        )
        lowest = ", ".join(selected["class_order"][j] for j in t["worst_class_indices"])
        generalization.append(
            [
                label(tag),
                count(f),
                count(s),
                count(x),
                rate(x["balanced_accuracy"]),
                rate(t["worst_class_recall"]),
                lowest,
            ]
        )
    _atomic(evaluation / "comparison.csv", csv_bytes(summaries))
    figures = make_figures(metrics, bench, history)

    def image(figure):
        data = base64.b64encode(figures[figure]).decode("ascii")
        return f"![{figure}](data:image/png;base64,{data})"

    student = max(
        MODELS[:-1],
        key=lambda tag: (
            history[tag]["selected_epoch"]["macro_f1"],
            -history[tag]["selected_epoch"]["loss"],
        ),
    )
    run_command = "/home/thkim0/vpython/bin/python -Bu src/tools/run_b1_resolution.py run"
    if any(h.get("activation_checkpointing") for h in history.values()):
        run_command += " --checkpoint-384"
    parts = [
        "# B1 ConvNeXt-Tiny 증류 × 해상도 종합 비교",
        f"검증 Macro-F1 기준 최고 학생은 **{label(student)}**이다. 이 체크포인트의 고정 테스트 Top-1은 **{count(metrics[student]['test'])}**, 원본 B1 대비 차이는 **{interval(lookup['baseline/' + student])} %p**다. BirdTrace와의 격차(교사−학생)는 **{interval(lookup['teacher_gap/' + student])} %p**다.",
        "50종, 학습 60,000장, 검증 4,455장, 고정 테스트 4,451장, 학습 시드 42. 각 조건에서 검증 Macro-F1이 가장 높은 체크포인트를 선택하고 동률이면 검증 CE가 낮은 쪽을 사용했다. 원본 B1의 기존 세 시드 평균은 88.45%다. 이 보고서의 원본 행은 동일 시드 42의 88.52%다.",
        "## 같은 사진의 Top-1 비교",
        table(
            [
                "모델",
                "정답/전체",
                "원본 오답 복구",
                "새 오답",
                "원본 대비 %p [95% 구간]",
                "교사−모델 %p [95% 구간]",
            ],
            paired,
        ),
        "## 224에서 384로 바꿀 때의 효과",
        f"해상도(384−224)의 평균 효과는 {interval(lookup['factor/resolution'])} %p, 로짓 증류의 평균 효과는 {interval(lookup['factor/logit'])} %p, 관계 증류의 평균 효과는 {interval(lookup['factor/relation'])} %p다. 대괄호는 95% 구간이다.",
        f"같은 해상도의 CE 학생과 비교한 KD01의 개선폭은 224에서 {interval(lookup['kd/224/KD01'])} %p, 384에서 {interval(lookup['kd/384/KD01'])} %p다. 두 개선폭의 차이(384−224)는 {interval(lookup['interaction/KD01'])} %p다.",
        image("Resolution by KD recipe"),
        "로짓·관계 증류는 각각 on/off, 해상도는 224/384다. KD00은 CE, KD01은 CE + 0.5 × T² KL(T=2), KD02는 CE + 10 × 배치 내 특징 코사인 유사도 행렬 MSE, KD03은 세 항의 합이다. 같은 원본 크롭과 반전 방향을 사용하고 BirdTrace 입력은 384로 고정했다.",
        "BirdTrace는 학습 사진 60,000장의 정방향과 좌우 반전 방향을 한 번씩 추론했다. 각 배치에서는 사진 ID와 반전 방향으로 캐시에서 50종 로짓과 분류기 직전 특징을 읽는다. 관계 증류에 쓰는 32×32 코사인 유사도 행렬은 그 배치의 특징으로 매번 계산한다.",
        "7개 요인 효과는 각 항의 부호 곱이 +인 네 조건의 평균에서 −인 네 조건의 평균을 뺀 값이다. interaction/KD는 해당 KD의 CE 대비 개선폭이 224에서 384로 바뀐 양이다. 구간은 촬영 그룹 3,248개를 모든 모델에 공통으로 10,000회 재표집한 백분위 구간이다. 학습 시드는 고정했다.",
        table(
            ["분석", "평가 표본", "사진 수", "Top-1 차이 %p [95% 구간]"],
            [
                [e["term"], e["sample"], e["n"], interval(e)]
                for e in effects
                if not e["term"].startswith(("baseline/", "teacher_gap/"))
            ],
        ),
        "## 분류·확률·표현 지표",
        table(
            [
                "모델",
                "Balanced Acc.",
                "MCC",
                "Top-3",
                "Macro-F1",
                "NLL ↓",
                "ECE ↓",
                "Brier ↓",
                "AURC ↓",
                "Silhouette",
                "5-NN",
            ],
            [
                [
                    label(a["model"]),
                    rate(a["balanced_accuracy"]),
                    f"{a['mcc']:.4f}",
                    rate(a["top3"]),
                    *[
                        f"{a[k]:.4f}"
                        for k in (
                            "macro_f1",
                            "nll",
                            "ece",
                            "brier",
                            "aurc",
                            "silhouette",
                        )
                    ],
                    rate(a["knn5"]),
                ]
                for a in summaries
            ],
        ),
        "확률은 대응 50종 로짓에 온도 1을 적용했다. ECE는 15개 등폭 구간이며 5-NN의 참조는 각 모델이 추출한 정방향 학습 사진 60,000장의 특징이다.",
        "## 운영·외부 평가와 종별 혼동",
        table(
            [
                "모델",
                "탐지 성공",
                "미검출 포함",
                "외부 정답",
                "외부 Balanced Acc.",
                "최저 Recall",
                "해당 종",
            ],
            generalization,
        ),
        "모든 모델이 운영 탐지 박스를 공유한다. 탐지 성공은 3,257장, 전체 운영 경로는 미검출 1,194장을 오답으로 센 4,451장이다. 외부 13장은 2종이다.",
        image("Test confusion matrices"),
        confusion_details(metrics, selected["class_order"]),
        "## 추론 연산 부담",
        table(
            [
                "모델",
                "파라미터 M",
                "파일 MiB",
                "GMAC/장",
                "1장 p50 / p95 ms · 장/s · MiB",
                "32장 p50 / p95 ms · 장/s · MiB",
            ],
            performance,
        ),
        f"{benchmark['environment']['gpu']}, FP32, 동일한 층화 표본 256장, 배치 1·32, 예열 후 5회 교차 측정. 시간은 GPU 입력부터 로짓 출력까지다. 메모리는 독립 프로세스의 CUDA 사용량 증가분이다. 학생은 PyTorch, BirdTrace는 ONNX Runtime으로 실행했다. 표의 GMAC에는 합성곱·선형층과 어텐션 행렬곱을 포함했다. BirdTrace의 합성곱·선형층 소계는 {bench[TEACHER]['macs_per_image'] / 1e9:.3f} GMAC/장이다.",
        image("Accuracy and inference latency"),
        "## 학습 시간과 검증 곡선",
        "학습 시간은 고정 백본 특징을 생성하거나 캐시에서 읽은 시간과 각 epoch의 최적화·검증 시간을 합산했다. 원본 B1은 기존 CE 실행 시간이다. 신규 7개 조건은 공통 학습기에서 비활성 증류 항도 진단용으로 기록한다. 캐시 사용 여부와 조기 종료 epoch가 총시간에 영향을 준다. 384 네 조건은 같은 배치 32에서 활성값 재계산을 사용했는지 각 학습 기록에 남긴다.",
        table(
            [
                "학생",
                "선정 단계",
                "선정 epoch",
                "검증 Macro-F1",
                "학습 시간",
                "피크 VRAM",
            ],
            [
                [
                    label(tag),
                    h["selected_epoch"]["stage"],
                    h["selected_epoch"]["epoch"],
                    f"{h['selected_epoch']['macro_f1']:.4f}",
                    f"{h['resources']['total_training_seconds'] / 3600:.2f} h",
                    f"{h['resources']['peak_vram_bytes'] / 2**30:.2f} GiB",
                ]
                for tag, h in history.items()
            ],
        ),
        image("Training and validation curves"),
        "## 재현과 원자료",
        " · ".join(
            hyperlink(name, path, doc)
            for name, path in (
                ("9개 모델 비교 CSV", evaluation / "comparison.csv"),
                (
                    "개별 채점과 최종 CUDA 예측 대조",
                    evaluation / "offline-cuda-parity.json",
                ),
                ("요인 효과 CSV", effects_file),
                ("시드 42 선정 체크포인트", study / "selection.json"),
                ("추론 원자료", evaluation / "inference-benchmark.json"),
                ("실험 설정", study / "study.json"),
            )
        ),
        table(
            [
                "모델",
                "16개 지표·혼동행렬",
                "고정 테스트 사진별 로짓·특징",
                "운영 탐지 성공",
                "외부",
            ],
            [
                [label(tag)]
                + [
                    hyperlink(name, evaluation / "runs" / tag / path, doc)
                    for name, path in (
                        ("JSON", "metrics.json"),
                        ("테스트 NPZ", "test.npz"),
                        ("운영 NPZ", "field_detected.npz"),
                        ("외부 NPZ", "external.npz"),
                    )
                ]
                for tag in MODELS
            ],
        ),
        f"```bash\n{run_command}\n/home/thkim0/vpython/bin/python -Bu src/tools/b1_resolution_report.py\n```",
    ]
    with FileLock(str(study / ".report-publication.lock")):
        save_docs(doc, parts)
        receipt = {
            "status": "complete",
            "checkpoints": 8,
            "models": 9,
            "metrics": 16,
            "factorial_effects": 7,
            "html_sha256": sha(doc.with_suffix(".html")),
            "markdown_sha256": sha(doc),
            "selection_sha256": sha(study / "selection.json"),
            "effects_sha256": sha(effects_file),
            "comparison_sha256": sha(evaluation / "comparison.csv"),
            "benchmark_sha256": sha(evaluation / "inference-benchmark.json"),
        }
        _atomic(evaluation / "review-receipt.json", json.dumps(receipt, indent=2).encode())


def interval(e):
    return f"{e['delta_pp']:+.2f} [{e['low_pp']:+.2f}, {e['high_pp']:+.2f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--doc", type=Path, default=DOC)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--progress-only", action="store_true")
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Refresh the interim review when training or scoring advances.",
    )
    args = parser.parse_args()
    if args.watch:
        lock = FileLock(str(args.study.resolve() / ".report-watcher.lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return
        try:
            watch(args.study.resolve(), args.doc.resolve())
        finally:
            lock.release()
        return
    action = progress_report if args.progress_only else build
    action(args.study.resolve(), args.doc.resolve())


if __name__ == "__main__":
    main()
