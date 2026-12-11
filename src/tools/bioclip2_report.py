"""Build the Korean report directly from the saved batch-1 evaluation artifacts."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from evaluate_bioclip2_50 import (
    ASSETS,
    CE,
    FP,
    INT,
    KD,
    MODELS,
    ROSTER,
    TEACHER,
    read,
    save,
    table,
)


def report(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bird_classification_metrics import classification_metrics

    out = Path(out)
    models = (*MODELS, *CE)
    info = read(out / "inputs.json")
    classes = info["keys"]
    taxonomy = read(out / "taxonomy.json")
    roster = read(ROSTER)
    measured = {name: read(out / name / "runtime.json") for name in MODELS}
    for key in ("input_sha256", "text_sha256"):
        if measured[FP][key] != measured[INT][key]:
            raise ValueError(f"BioCLIP inputs disagree: {key}")
    metrics, pred = {}, {}
    for name in models:
        with np.load(out / name / "scores.npz") as data:
            labels = data["labels"]
            np.testing.assert_array_equal(
                labels, [r["class_index"] for r in info["rows"]]
            )
            np.testing.assert_array_equal(
                data["photo_id"], [str(r["photo_id"]) for r in info["rows"]]
            )
            np.testing.assert_array_equal(data["class_order"], classes)
            logits = data["logits"]
            if name in (FP, INT):
                np.testing.assert_array_equal(logits, 100 * data["cosine"])
            metrics[name] = classification_metrics(logits, labels)
            pred[name] = logits.argmax(axis=1)
        saved = read(out / name / "metrics.json")
        np.testing.assert_array_equal(metrics[name]["confusion"], saved["confusion"])
        for metric in ("accuracy", "macro_f1", "top3_accuracy"):
            np.testing.assert_allclose(
                metrics[name][metric], saved[metric], rtol=0, atol=1e-14
            )
        matrix = np.array(metrics[name]["confusion"])
        fig, ax = plt.subplots(figsize=(15, 13), layout="constrained")
        im = ax.imshow(
            matrix / matrix.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues"
        )
        ax.set(
            xticks=range(50),
            yticks=range(50),
            xlabel="Predicted class",
            ylabel="True class",
            title=name,
        )
        ax.set_xticklabels(classes, rotation=90, fontsize=7)
        ax.set_yticklabels(classes, fontsize=7)
        fig.colorbar(im, ax=ax, label="Fraction of true class")
        fig.savefig(out / name / "confusion.png", dpi=125)
        plt.close(fig)

    a, b = pred[FP], pred[INT]
    delta = {
        key: float(100 * (metrics[INT][key] - metrics[FP][key]))
        for key in ("accuracy", "macro_f1", "top3_accuracy")
    }
    paired = {
        "changed": int(sum(a != b)),
        "recovered": int(sum((a != labels) & (b == labels))),
        "lost": int(sum((a == labels) & (b != labels))),
        "changed_between_errors": int(sum((a != b) & (a != labels) & (b != labels))),
        "delta_pp": delta,
    }
    save(out / "paired.json", paired)
    recall = []
    for i, c in enumerate(taxonomy):
        species = roster["classes"][i]
        rec = {n: metrics[n]["per_class"][i]["recall"] for n in models}
        recall.append(
            dict(
                key=c["key"],
                ko=species["ko"],
                ebird_concept=species["ebird_concept"],
                ebird_species=species["ebird_species"],
                scientific=c["scientific"],
                ebird=c["ebird"],
                relation=c["relation"],
                n=metrics[FP]["per_class"][i]["support"],
                **rec,
                delta_pp=100 * (rec[INT] - rec[FP]),
            )
        )
    table(out / "recall.csv", recall)
    timing_data = {}
    expected_ids = [str(info["rows"][i]["photo_id"]) for i in info["benchmark_indices"]]
    for n in MODELS:
        with (out / n / "timings.csv").open(newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        np.testing.assert_array_equal([r["photo_id"] for r in records], expected_ids)
        timing_data[n] = {
            k: np.array([float(r[k]) for r in records]) for k in measured[n]["times_ms"]
        }
        for k, times in timing_data[n].items():
            stored = measured[n]["times_ms"][k]
            np.testing.assert_allclose(
                np.percentile(times, [50, 95]), [stored["p50"], stored["p95"]]
            )
        np.testing.assert_allclose(
            1000 / timing_data[n]["total_ms"].mean(), measured[n]["throughput"]
        )
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    left = np.zeros(len(MODELS))
    for stage, label in (
        ("preprocess_ms", "Read + preprocess"),
        ("inference_ms", "Inference"),
        ("score_ms", "Scoring"),
    ):
        means = [timing_data[n][stage].mean() for n in MODELS]
        ax.barh(MODELS, means, left=left, label=label)
        left += means
    ax.invert_yaxis()
    ax.set(
        xlabel="Mean latency (ms/image)",
        title="Batch 1 · same 256 test crops per model",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.savefig(out / "latency.png", dpi=150)
    plt.close(fig)
    lines = [
        "# BirdCam 50종 외부 분류 모델 비교",
        "",
        (
            f"고정 테스트 crop 4,451장에서 BioCLIP 2 FP32는 {metrics[FP]['correct']:,}장, INT8은 "
            f"{metrics[INT]['correct']:,}장의 종을 맞혔다. INT8−FP32 Accuracy 차이는 **{delta['accuracy']:+.2f}%p**다."
        ),
        "",
        "| 모델 | 정답/4,451 | Accuracy | Macro F1 | Top-3 | 혼동행렬 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for n in models:
        m = metrics[n]
        lines.append(
            f"| [{n}]({n}/predictions.csv) | {m['correct']:,} | {m['accuracy']:.2%} | "
            f"{m['macro_f1']:.2%} | {m['top3_accuracy']:.2%} | [그림]({n}/confusion.png) · [건수]({n}/confusion.csv) |"
        )
    lines += [
        "",
        (
            "BioCLIP 두 행은 zero-shot 분류다. BirdTrace는 기존 384 입력에서 교사의 출력을 50종으로 제한했다. "
            "B1은 같은 50종으로 학습한 ConvNeXt-Tiny 학생이다. KD00은 CE, KD01은 로짓 증류이며 시드는 42다. "
            "기존 비교군의 정확도는 고정된 체크포인트에 연결된 테스트 아카이브에서 재집계했다."
        ),
        "",
        "## 같은 사진에서 바뀐 예측",
        "",
        (
            f"INT8에서 Top-1이 바뀐 사진은 {paired['changed']:,}장이다. FP32 정답이 오답이 된 경우는 "
            f"{paired['lost']}장, 오답을 복구한 경우는 {paired['recovered']}장, 다른 오답으로 바뀐 경우는 "
            f"{paired['changed_between_errors']}장이다. Macro F1 차이는 {delta['macro_f1']:+.2f}%p, "
            f"Top-3 차이는 {delta['top3_accuracy']:+.2f}%p다. 이 차이에는 ONNX 변환과 런타임의 수치 차이도 포함된다."
        ),
        "",
        "| Recall 변화 절댓값 상위 5종 | 표본 | FP32 | INT8 | 차이(%p) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sorted(recall, key=lambda r: -abs(r["delta_pp"]))[:5]:
        lines.append(
            f"| {r['ko']} ({r['scientific']}) | {r['n']} | {r[FP]:.2%} | {r[INT]:.2%} | {r['delta_pp']:+.2f} |"
        )
    lines += [
        "",
        "## 추론 비용",
        "",
        "![모델별 평균 지연시간과 단계별 구성](latency.png)",
        "",
        (
            "동일 RTX 4070 SUPER 호스트에서 독립 프로세스로 배치 1, 워밍업 16회 후 동일한 층화 표본 256장을 "
            "같은 순서로 측정했다. 전처리 시간에 파일 읽기·무결성 확인·디코딩·입력 변환을 포함했다. "
            "추론은 호스트 입력에서 CPU 출력 수신까지, 점수 계산은 임베딩 정규화·50종 내적 또는 클래스 선택까지다. "
            "처리량은 256장을 처리한 단계별 총시간 기준이다. 실행 시점의 다른 GPU 작업도 지연시간에 영향을 줄 수 있다."
        ),
        "",
        "| 모델 | 실제 provider | 전처리 ms | 추론 ms | 점수 ms | 전체 ms | 장/초 | peak RSS MiB | peak VRAM MiB | 가중치 MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, s in measured.items():
        timing = " | ".join(
            f"{s['times_ms'][k]['p50']:.3f} / {s['times_ms'][k]['p95']:.3f}"
            for k in ("preprocess_ms", "inference_ms", "score_ms", "total_ms")
        )
        mem = s["peak_vram_bytes"]
        vram = f"{mem / 2**20:.1f}" if mem is not None else "미측정"
        lines.append(
            f"| [{n}]({n}/runtime.json) | {s['provider']} | {timing} | {s['throughput']:.1f} | "
            f"{s['peak_rss_bytes'] / 2**20:.1f} | {vram} | {s['model_bytes'] / 2**20:.1f} |"
        )
    shared = sum(
        (ASSETS / ("bioclip2_ebird_" + suffix)).stat().st_size
        for suffix in ("names.json", "text.npy")
    )
    lines += [
        "",
        (
            f"시간은 중앙값 / p95다. RSS는 모델 로딩을 포함한 Linux 프로세스의 최대 상주 메모리, "
            "PyTorch VRAM은 CUDA allocator의 최대 텐서 할당량이다. WSL/WDDM에서 ORT의 프로세스별 peak VRAM을 "
            "확인할 수 없어 미측정으로 표시했다. FP32 파일은 양쪽 인코더를 포함하고 추론에는 시각 인코더만 올렸다. "
            f"INT8 ONNX는 시각 인코더다. 공통 eBird 자산은 {shared:,}바이트다."
        ),
        "",
    ]
    for n in (INT, TEACHER):
        s = measured[n]
        events = read(out / n / s["profile"])
        cpu_ops = Counter(
            e["args"]["op_name"]
            for e in events
            if e.get("args", {}).get("provider") == "CPUExecutionProvider"
        )
        placement = ", ".join(
            f"{p.replace('ExecutionProvider', '')} {v:,}개"
            for p, v in s["nodes"].items()
        )
        cpu = ", ".join(f"{op} {count}개" for op, count in cpu_ops.most_common())
        lines.append(
            f"- {n}의 단일 추론 커널 이벤트는 {placement}였다. "
            + (f"CPU에서 실행된 연산은 {cpu}였다. " if cpu else "")
            + f"[실제 노드 배치]({n}/{s['profile']})"
        )
    if (out / "strict-ort-probe.json").exists():
        probe = read(out / "strict-ort-probe.json")
        if "error" in probe["probes"]["CUDAExecutionProvider"]:
            lines += [
                "",
                (
                    "원본 INT8 ONNX에서 CPU fallback을 금지하자 CUDA 세션 초기화가 실패했다. "
                    "[CUDA 단독 실행 검사](strict-ort-probe.json)"
                ),
            ]
    if (out / "directml-probe.json").exists():
        probe = read(out / "directml-probe.json")
        if probe.get("executed") == {"DmlExecutionProvider": 4}:
            times = probe["times_s"][1:]
            lines += [
                "",
                (
                    f"Windows DirectML에서는 {probe['dxgi_adapter']}에서 CPU fallback을 금지한 채 "
                    f"동일한 INT8 파일로 GPU 단독 추론에 성공했다. 합성 입력 1장의 반복 3회 추론은 "
                    f"{min(times):.2f}~{max(times):.2f}초였다. 이 확인용 측정은 위의 실사진 벤치마크와 별개다. "
                    "[DirectML 장치·배치·시간 기록](directml-probe.json)"
                ),
            ]
    lines += [
        "",
        "## 입력과 분류 체계",
        "",
        "공식 FP32 리비전 `"
        + info["fp_revision"]
        + "`과 Birdbrain 릴리스 bioclip2-v1을 사용했다. "
        "두 모델 모두 동일 crop의 짧은 변을 OpenCV bicubic으로 224에 맞춘 뒤 224 중앙 crop과 CLIP 정규화를 적용했다. "
        "배포 프롬프트 `a photo of {scientific} with common name {common}.`의 텍스트 벡터를 공유했다. "
        "로짓은 이미지·텍스트의 FP32 cosine × 100이다. 지역 보정과 신뢰도 문턱 없이 전 사진을 분류했다. "
        "[FP32 배포본](https://huggingface.co/imageomics/bioclip-2) · "
        "[Birdbrain 릴리스](https://github.com/jurassic73/birdbrain/releases/tag/bioclip2-v1)",
        "",
        (
            "44종은 원래 학명과 일치했고 4종은 속명이 변경됐다. 박새와 집비둘기는 기존 평가의 상위 종 대응을 사용했다. "
            "박새와 집비둘기의 Recall은 이 대응을 전제로 해석한다. [매핑 50행](taxonomy.json) · [종 코드 및 전체 모델별 Recall](recall.csv) · "
            f"[기존 클래스 대응표의 eBird 분류 출처]({roster['ebird_source_url']})"
        ),
        "",
        "| 클래스 | 표본 | FP32 Recall | INT8 Recall | BirdTrace | B1 KD01 | 분류 대응 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in recall:
        rel = "동일 학명"
        if r["relation"].startswith("genus"):
            rel = f"속명 변경 → {r['ebird']}"
        elif r["relation"].startswith("broader"):
            rel = f"상위 종 대응 → {r['ebird']}"
        lines.append(
            f"| {r['ko']} ({r['scientific']}) | {r['n']} | {r[FP]:.2%} | {r[INT]:.2%} | {r[TEACHER]:.2%} | {r[KD]:.2%} | {rel} |"
        )
    lines += [
        "",
        "## 재현과 원자료",
        "",
        (
            "동일 환경에서 `/home/thkim0/vpython/bin/python -Bu src/tools/evaluate_bioclip2_50.py --out <새_실험_폴더>`로 실행한다. "
            "모델 폴더는 `workspace/models/bioclip2-comparison`이다. 파일별 고정 해시, 체크포인트 계보, "
            "사진 ID와 벤치마크 표본 순서는 [입력 명세](inputs.json)에 있다. "
            "각 모델 폴더의 `scores.npz`에 정답·사진 ID·클래스 순서·logits, BioCLIP에는 cosine도 저장했다. "
            "저장한 배열로 지표를 다시 계산하고 두 BioCLIP의 입력 SHA-256과 텍스트 행렬 해시를 대조했다."
        ),
        "",
        " · ".join(f"[{n} 점수]({n}/scores.npz)" for n in models),
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
