"""Keep the review's sources and plots usable when the document is moved by itself."""

from study_documents import study_document


import base64
import hashlib
import html
import io
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def data_uri(raw, media_type):
    return f"data:{media_type};base64," + base64.b64encode(raw).decode("ascii")


def source_archive(files, root):
    """Store original bytes at their project-relative paths in a reproducible archive."""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for path in sorted(files):
            member = ZipInfo(path.relative_to(root).as_posix())
            member.compress_type = ZIP_DEFLATED
            archive.writestr(member, path.read_bytes())
    return buffer.getvalue()


def embed_links(body, directory, anchors, images):
    """Resolve report-authored links before appending raw, unparsed source data."""

    def replace(match):
        marker, label, target = match.groups()
        if target.startswith("#"):
            return match[0]
        path = (directory / target).resolve()
        if marker and path in images:
            return f"![{label}]({data_uri(path.read_bytes(), 'image/png')})"
        if not marker and path in anchors:
            if path.suffix == ".csv" and label == "50×50 CSV":
                label = "50×50 혼동행렬"
            return f"[{label}](#{anchors[path]})"
        raise ValueError(f"Unbundled review dependency: {target}")

    return re.sub(r"(!?)\[([^\]\n]+)\]\(([^)\n]+)\)", replace, body)


def raw_details(path, title):
    return (
        f"<details><summary>{html.escape(title)}</summary>\n\n"
        f"<pre>{html.escape(path.read_text(encoding='utf-8-sig'), quote=False)}</pre>\n\n</details>"
    )


def inference_appendix(path, benchmark, names):
    import numpy as np

    lines = [
        '<a id="source-inference"></a>',
        "## 추론 시간·처리량·메모리 측정 원자료",
        (
            "각 회차의 p50·p95는 배치 한 번을 호출해 GPU 계산이 끝날 때까지 측정한 시간의 중앙값과 "
            "95백분위수다. 회차별 처리량은 해당 구간의 총 사진 수를 경과 시간으로 나눈 값이다. "
            "GPU 피크 메모리는 모델과 입력 배치 하나를 올려 별도로 측정했다. "
            "FP32 입력 텐서(3×224×224)는 배치 1에서 0.57 MiB, 배치 32에서 18.38 MiB다."
        ),
    ]
    for arch, name in names.items():
        model = benchmark["models"][arch]
        rows = []
        for size in (1, 32):
            for block in model[f"batch{size}"]["rounds"]:
                calls = len(block["call_ms"])
                images = size * calls
                seconds = block["wall_ms"] / 1000
                p50, p95 = np.percentile(block["call_ms"], (50, 95))
                rows.append(
                    f"| {size} | {block['round']} | {calls:,} | {images:,} | "
                    f"{seconds:.4f} | {p50:.2f} | {p95:.2f} | {images / seconds:,.1f} |"
                )
        lines.append(
            f"<details><summary>{name} · 배치별 측정 구간</summary>\n\n"
            f"FP32 파라미터 {model['parameters']:,}개의 크기는 {4 * model['parameters'] / 2**20:.2f} MiB다. "
            f"추론 중 전체 GPU 텐서의 피크 할당량은 배치 1에서 {model['batch1']['peak_allocated_bytes'] / 2**20:.1f} MiB, "
            f"배치 32에서 {model['batch32']['peak_allocated_bytes'] / 2**20:.1f} MiB였다.\n\n"
            "| 배치 | 회차 | 호출 수 | 사진 수 | 경과 시간 (초) | p50 (ms/호출) | p95 (ms/호출) | 처리량 (장/초) |\n"
            "|---:|---:|---:|---:|---:|---:|---:|---:|\n"
            + "\n".join(rows)
            + "\n\n</details>"
        )
    lines.append(
        raw_details(
            path, "추론 벤치마크 JSON 전체 · 환경, 표본, 호출별 시간, 피크 메모리"
        )
    )
    return "\n\n".join(lines)


def assemble_review(
    body,
    *,
    report,
    study,
    diagnostic,
    comparison,
    korean,
    names,
    reference,
    historical,
    benchmark,
    teacher_sources=None,
):
    from ce_review_tables import review_detail_sections

    root = report.parent.parent
    out = study / "evaluation"
    diag = out / "diagnostics"
    selection = study / "selection-15.json"
    selected = json.loads(selection.read_bytes())
    figures = {
        out / "paired-top1.png",
        out / "curves.png",
        diag / "metrics-comparison.png",
    }
    anchors = {
        selection: "source-selection",
        reference: "source-definitions",
        historical: "source-historical",
        diag / "metrics.json": "detail-seed-metrics",
        study_document(out / "report.md"): "detail-training",
    }
    sources = set(anchors) | {out / "study-results.json", study / "study-15.json"}
    for arch in names:
        path = diag / "confusion" / f"{arch}.csv"
        sources.add(path)
        anchors[path] = f"detail-confusion-{arch}"

    for entry in selected["runs"]:
        training = study / entry["run_dir"] / "metrics.json"
        test = out / "runs" / f"{entry['backbone']}-s{entry['seed']}"
        receipt = test / "receipt.json"
        for path, digest in (
            (training, entry["metrics_sha256"]),
            (test / "metrics.json", json.loads(receipt.read_bytes())["metrics_sha256"]),
        ):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed model metrics: {path}")
            sources.add(path)
        sources.add(receipt)
    proof_sections = []
    for run in diagnostic["runs"]:
        source = study / run["receipt_path"]
        proof = study / run["replay"]["evidence_path"]
        sources.update((source, proof))
        if run["replay"]["status"] != "strict":
            anchor = f"source-replay-{run['backbone']}-{run['seed']}"
            anchors[proof] = anchor
            proof_sections.extend(
                [
                    f'<a id="{anchor}"></a>',
                    raw_details(
                        proof,
                        f"{names[run['backbone']]} · 시드 {run['seed']} 재검증 기록",
                    ),
                ]
            )

    inference = out / "inference-benchmark.json"
    if benchmark:
        figures.add(out / "inference-comparison.png")
        anchors[inference] = "source-inference"
        sources.add(inference)
    if teacher_sources:
        sources.update(teacher_sources)
    sources.update(figures)

    ref = reference.read_text(encoding="utf-8-sig")
    definitions = next(x for x in ref.split("\n\n") if x.startswith("| 구분 | 지표 |"))
    definitions = definitions.replace("21종 확률", "50종 확률").replace(
        "25,200장", "60,000장"
    )
    details = review_detail_sections(study, diagnostic, comparison, korean)
    inline_body = embed_links(
        body.rstrip() + "\n\n" + details, report.parent, anchors, figures
    )
    title, rest = inline_body.split("\n\n", 1)
    navigation = [
        "[학습 레시피](#training-recipe)",
        "[시드별 지표](#detail-seed-metrics)",
        "[학습 곡선](#detail-training)",
    ]
    if benchmark:
        rest = rest.replace(
            "\n## 추론 시간과 GPU 메모리\n",
            '\n<a id="review-inference"></a>\n\n## 추론 시간과 GPU 메모리\n',
            1,
        )
        navigation.extend(
            [
                "[추론 시간과 GPU 메모리](#review-inference)",
                "[추론 측정 원자료](#source-inference)",
            ]
        )
    if teacher_sources:
        navigation.append("[교사·학생 추론 비교](#teacher-inference)")
    navigation.append("[측정 원본 내려받기](#source-data)")
    archive = source_archive(sources, root)
    sections = [
        title,
        " · ".join(navigation),
        rest,
        '<a id="source-definitions"></a>',
        "## 평가 지표 정의",
        "B0의 공통 정의를 이번 50종·학습 60,000장에 적용했다.",
        definitions,
    ]
    if benchmark:
        sections.append(inference_appendix(inference, benchmark, names))
    if teacher_sources:
        sections.extend(
            ['<a id="source-teacher-inference"></a>', "## 교사·학생 추론 비교 원자료"]
        )
        sections.extend(
            raw_details(path, label) for path, label in teacher_sources.items()
        )
    sections.extend(
        [
            "## 선정 기록과 측정 원본",
            '<a id="source-study"></a>',
            raw_details(
                study / "study-15.json",
                "학습 명세 · 데이터, 하이퍼파라미터, 초기 가중치와 실행 환경",
            ),
            '<a id="source-selection"></a>',
            raw_details(
                selection, "15개 선정 체크포인트 · 시드, 선택 epoch, 가중치와 지표 해시"
            ),
            '<a id="source-historical"></a>',
            raw_details(historical, "과거 50종 실험의 원시 지표 · KD00 대조값 포함"),
            *proof_sections,
            '<a id="source-data"></a>',
            (
                f"내장 ZIP에는 원래의 경로와 바이트를 보존한 {len(sources)}개 파일이 들어 있다. "
                "15회 학습의 epoch 기록, 크롭 유형별 평가, 최종 진단, 종별 혼동행렬, 재검증 기록과 그림을 함께 보관했다."
            ),
            (
                f'<a download="b2-review-data.zip" href="{data_uri(archive, "application/zip")}">'
                "측정 원자료와 그림 내려받기 (ZIP)</a>"
            ),
        ]
    )
    return "\n\n".join(sections) + "\n"
