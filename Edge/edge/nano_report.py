"""Offline comparison of independently recorded Nano measurement phases."""
import csv
import html
import json

import numpy as np


def _validate(records):
    expected = {}

    def same(name, value):
        if expected.setdefault(name, value) != value:
            raise ValueError(f"Mismatched comparison inputs: {name}")

    for (cell, phase), result in records.items():
        if result["status"] != "complete":
            continue
        for key in ("board", "manifest_sha256", "power_mode", "sample_fps"):
            same(key, result[key])
        same(result["profile"] + " runtime", result["runtime"])
        same(result["profile"] + " workspace", result["workspace_mib"])
        if phase == "replay":
            same("ordered frame manifest", result["inputs"])
        if phase == "classifier":
            for key in ("dataset_sha256", "order_sha256"):
                same(key, result["classifier"][key])
        for role, item in result["model_pair"].items():
            same(f"{cell} {role} engine", item["execution"]["engine_sha256"])


def _decision_changes(reference, candidate):
    """An unconfirmed crop is recorded with no assigned species, even if Top-1 changed."""
    accepted = candidate["confidence"] >= .7
    baseline = reference["confidence"] >= .7
    changed = np.where(accepted, candidate["top1"], -1) != np.where(baseline, reference["top1"], -1)
    error = np.max(np.abs(candidate["logits"] - reference["logits"]), axis=1)
    warning = error > .1
    return {
        "top1_changes_vs_A": int(np.count_nonzero(candidate["top1"] != reference["top1"])),
        "threshold_changes_vs_A": int(np.count_nonzero(accepted != baseline)),
        "assignment_changes_vs_A": int(changed.sum()),
        "max_abs_logits_vs_A": float(error.max()),
        "logit_warnings_vs_A": int(warning.sum()),
        "warnings_without_assignment_change": int((warning & ~changed).sum()),
        "assignment_changes_without_warning": int((~warning & changed).sum()),
    }


def _predictions(root, records):
    data = {}
    for (cell, phase), result in records.items():
        if phase == "classifier" and result["status"] == "complete":
            with np.load(root / cell / phase / "predictions.npz", allow_pickle=False) as archive:
                data[cell] = dict(archive)
    if not data:
        return
    first = next(iter(data.values()))
    for cell, item in data.items():
        if any(not np.array_equal(item[k], first[k]) for k in ("photo_ids", "labels")):
            raise ValueError("Photo IDs or labels differ across comparison cells")
        item["top1"] = item["logits"].argmax(axis=1)
        if "A" in data:
            ref = data["A"]
            result = records[cell, "classifier"]["classifier"]
            result.update(_decision_changes(ref, item))
    with (root / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["photo_id", "label", *[f"{cell}_{k}" for cell in data for k in ("top1", "confidence")]])
        for i, photo in enumerate(first["photo_ids"]):
            writer.writerow([photo, first["labels"][i], *[item[k][i] for item in data.values()
                                                        for k in ("top1", "confidence")]])


def _row(record):
    cell, phase = record["cell"], record["phase"]
    row = {"cell": cell, "phase": phase, "status": record["status"], "error": record.get("error")}
    if record["status"] != "complete":
        return row
    resources = record["resources"]["phases"]
    overall = resources["all"]
    row.update(requested_workspace_mib=record["workspace_mib"], startup_ms=record["model_startup_ms"],
               min_available_kib=overall.get("min_available_kib"),
               peak_rss_kib=record["resources"]["after"].get("hwm_kib") or overall.get("max_rss_kib"),
               peak_swap_growth_kib=overall.get("peak_swap_growth_kib"), swap_delta_kib=overall.get("swap_delta_kib"))
    for role, item in record["model_pair"].items():
        for info in record["qualification"].values():
            if info["engine_sha256"] == item["execution"]["engine_sha256"]:
                row[f"{role}_workspace_mib"] = info["workspace_mib"]
                row[f"{role}_build_ms"] = info["engine_build_ms"]
                row[f"{role}_warnings"] = sum("warning" in case for case in info["cases"])
    if phase == "classifier":
        classifier = record["classifier"]
        for key in ("n", "correct", "top1", "macro_f1", "images_per_s", "top1_changes_vs_A",
                    "threshold_changes_vs_A", "assignment_changes_vs_A", "max_abs_logits_vs_A",
                    "logit_warnings_vs_A", "warnings_without_assignment_change", "assignment_changes_without_warning"):
            row[key] = classifier.get(key)
        row.update({f"crop_{key}": value for key, value in classifier["stages"]["total"].items()})
    if phase in ("replay", "soak"):
        available = resources["steady"].get("min_available_kib")
        stats = record["stages"]["frame_processing"]
        row.update({f"frame_{key}": value for key, value in stats.items()})
        row.update(steady_min_available_kib=available, processed_fps=record["processed_fps"],
                   fps=record["sample_fps"], frame_budget_met=stats["p95_ms"] <= record["frame_budget_ms"],
                   memory_budget_met=available >= 128 * 1024 if available is not None else None,
                   over_budget=record["processing_over_budget"], events=record["saved_events"],
                   crops=record["stages"]["classify_crop"]["count"], latest_drops=record["latest_frame_drops"])
    return row


PHASE_LABELS = {"cold": "최초 빌드", "replay": "고정 프레임", "classifier": "분류", "soak": "카메라 30분"}
MEMORY = {
    "available_kib": ("시스템 MemAvailable", "#14796b"),
    "rss_kib": ("Python RSS", "#4053a4"),
    "swap_used_kib": ("시스템 스왑 사용량", "#bd5515"),
}


def _memory_series(path, buckets=100):
    """Retain first, lowest, highest and last point per time bin per metric."""
    with path.open(encoding="utf-8", newline="") as stream:
        end = 0.
        count = 0
        for row in csv.DictReader(stream):
            if row.get("elapsed_s") and row.get("hwm_kib") is not None:
                end = float(row["elapsed_s"])
                count += 1
        stream.seek(0)
        bins = {field: {} for field in MEMORY}
        for row in csv.DictReader(stream):
            if not row.get("elapsed_s") or row.get("hwm_kib") is None:
                continue
            t = float(row["elapsed_s"])
            index = min(buckets - 1, int(t * buckets / (end or 1)))
            for field, groups in bins.items():
                if not row.get(field):
                    continue
                point = t, int(row[field]) / 1024
                group = groups.setdefault(index, [point] * 4)
                if point[1] < group[1][1]:
                    group[1] = point
                if point[1] > group[2][1]:
                    group[2] = point
                group[3] = point
    return count, end, {field: sorted({p for group in groups.values() for p in group})
                        for field, groups in bins.items() if groups}


def _memory_chart(path, title):
    if not path.is_file():
        return ""
    count, end, series = _memory_series(path)
    if not series:
        return ""
    maximum = max(value for points in series.values() for _, value in points) or 1
    svg = ['<svg role="img" aria-label="시간별 메모리 사용량" viewBox="0 0 500 225" width="100%">']
    for tick in (0, .5, 1):
        y = 188 - 160 * tick
        svg.append(f'<path d="M58 {y}H484" stroke="#d8e5e1"/>'
                   f'<text x="51" y="{y+5}" text-anchor="end">{tick * maximum:.0f}</text>')
    svg.append(f'<text x="58" y="215">0초</text><text x="484" y="215" text-anchor="end">{end:.1f}초</text>')
    legend = []
    for field, points in series.items():
        label, color = MEMORY[field]
        coords = " ".join(f"{58+426*t/(end or 1):.2f},{188-160*v/maximum:.2f}" for t, v in points)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.3" points="{coords}"/>')
        values = [v for _, v in points]
        legend.append(f'<small style="color:{color}">● {label} · {min(values):.1f}–{max(values):.1f} MiB</small>')
    return (f'<article><h3>{title} · n={count:,}</h3>{"".join(svg)}</svg>'
            f'{"<br>".join(legend)}</article>')


def _stage_chart(title, record):
    stages = record.get("classifier", record)["stages"]
    maximum = max((s["mean_ms"] for s in stages.values() if s["count"]), default=0) or 1
    labels = {"wait_for_frame": "입력 대기", "frame_processing": "프레임 처리", "frame_end_to_end": "대기 포함 전체",
              "detect": "프레임 탐지", "classify_crop": "개별 크롭 분류", "save_event": "관측 저장",
              "decode": "이미지 디코딩", "preprocess": "전처리", "infer": "추론", "postprocess": "후처리", "total": "크롭 전체"}
    bars = []
    for name, stage in stages.items():
        if stage["count"]:
            role, _, key = name.rpartition(".")
            label = {"detector": "탐지기 ", "classifier": "분류기 "}.get(role, "") + labels.get(key, key)
            bars.append(f'<small>{html.escape(label)} · n={stage["count"]:,}</small><div>'
                        f'<span><i style="width:{100*stage["mean_ms"]/maximum:.3f}%"></i></span>'
                        f'<strong>{stage["mean_ms"]:.2f} ms</strong></div>')
    return f'<article><h3>{title}</h3>{"".join(bars)}</article>'


def _write_html(path, rows, records):
    def chart(title, phase, key, multiplier=1):
        values = [(r["cell"], r[key] * multiplier) for r in rows if r["phase"] == phase and r.get(key) is not None]
        if not values:
            return ""
        maximum = max(value for _, value in values) or 1
        bars = "".join(f'<div><b>{label}</b><span><i style="width:{value / maximum * 100:.3f}%"></i></span>'
                       f'<strong>{value:,.3f}</strong></div>' for label, value in values)
        return f"<article><h3>{title}</h3>{bars}</article>"

    content = ['''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>ORNIS | Jetson Nano</title>
<style>body{margin:3vw auto;padding:0 4vw;max-width:1080px;background:#f2f6f4;color:#133b35;font:15px/1.55 system-ui}
main{display:grid;gap:15px;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}
article,section{border:1px solid #dfe9e5;border-radius:13px;background:white;padding:16px}
h3{margin:0 0 12px}div{display:flex;align-items:center;gap:10px}span{flex:1;background:#edf4f2}
i{display:block;height:14px;background:#1a7a73}strong{min-width:85px;text-align:right}
section{margin:12px 0;overflow:auto}table{border-collapse:collapse;white-space:nowrap}td,th{padding:5px 12px;
text-align:right;border-bottom:1px solid #e2ebe7}td:first-child,th:first-child{text-align:left}
p{overflow-wrap:anywhere}small{color:#425e5a}</style><body><h1>ORNIS · Jetson Nano 2GB 비교</h1>
<p>A와 B는 기존 실행 경로, C와 D는 최적화 경로입니다. 탐지기는 모두 FP32이며 분류기는 A만 FP32입니다.
D는 TensorRT 내부 전술만 사용합니다. 각 단계의 실행 성공과 성능 목표 충족 여부를 구분합니다.</p>
<p>프레임 예산은 2 Hz에서 500 ms, 1 Hz에서 1,000 ms입니다. 카메라 대기를 제외한 처리시간 p95와
관측 중 시스템 가용 메모리 최저치 128 MiB를 확인합니다. 분류 정확도는 별도 고정 테스트 기준입니다.</p><main>''']
    content.extend([chart("최초 모델 시작 · 초", "cold", "startup_ms", .001),
                    chart("고정 입력 처리 p95 · ms", "replay", "frame_p95_ms"),
                    chart("고정 입력 중 가용 메모리 최저치 · MiB", "replay", "steady_min_available_kib", 1/1024),
                    chart("분류 Top-1 · %", "classifier", "top1", 100),
                    chart("분류 처리 p95 · ms", "classifier", "crop_p95_ms"),
                    chart("분류 처리량 · 장/초", "classifier", "images_per_s"),
                    chart("카메라 30분 처리 p95 · ms", "soak", "frame_p95_ms"),
                    chart("카메라 30분 가용 메모리 최저치 · MiB", "soak", "steady_min_available_kib", 1/1024)])
    content.append("</main><h2>시간별 메모리 · MiB</h2><p>실행 시작부터 경과한 시간과 표본 수입니다. "
                   "각 시간 구간의 최솟값과 최댓값을 보존합니다.</p><main>")
    for cell, phase in records:
        content.append(_memory_chart(path.parent / cell / phase / "memory.csv", f"{cell} · {PHASE_LABELS[phase]}"))
    content.append("</main><h2>단계별 평균 처리시간</h2><p>n은 단계별 실행 횟수입니다. "
                   "크롭 분류는 256장 × 3회이며 준비 실행은 제외했습니다. 전체 시간에는 하위 단계가 포함됩니다.</p><main>")
    for (cell, phase), record in records.items():
        if record["status"] == "complete" and phase != "cold":
            content.append(_stage_chart(f"{cell} · {PHASE_LABELS[phase]}", record))
    content.append("</main><h2>단계별 측정 결과</h2>")
    for phase, title in PHASE_LABELS.items():
        items = [row for row in rows if row["phase"] == phase]
        keys = list(dict.fromkeys(k for item in items for k in item if k not in ("phase", "error")))
        content.append(f"<section><h3>{title}</h3><table><tr>" + "".join(f"<th>{k}</th>" for k in keys) + "</tr>")
        for row in items:
            content.append("<tr>")
            for key in keys:
                value = row.get(key)
                text = f"{value:.5f}" if isinstance(value, float) else str(value if value is not None else "—")
                content.append(f"<td>{html.escape(text)}</td>")
            content.append("</tr>")
        content.append("</table>")
        for row in items:
            if row["error"]:
                content.append(f'<p>{row["cell"]} · {html.escape(row["error"])}</p>')
        content.append("</section>")
    content.append("<p>A 대비 분류 판정 변화는 크롭별 신뢰도 0.7에서 확정 종 또는 미확정 상태가 달라진 수입니다. "
                   "로짓 차이 0.1 초과 경고와 별도로 집계합니다. 추적·방문 단위 결과는 포함하지 않습니다.</p>")
    content.append("<h2>세부 처리시간</h2><section><table><tr><th>조건</th><th>단계</th><th>수</th>"
                   "<th>평균 ms</th><th>p50 ms</th><th>p95 ms</th></tr>")
    for (cell, phase), record in records.items():
        if record["status"] != "complete" or phase == "cold":
            continue
        for key, stage in record.get("classifier", record)["stages"].items():
            if stage["count"]:
                content.append(f'<tr><td>{cell} · {phase}</td><td>{html.escape(key)}</td><td>{stage["count"]}</td>'
                               f'<td>{stage["mean_ms"]:.2f}</td><td>{stage["p50_ms"]:.2f}</td>'
                               f'<td>{stage["p95_ms"]:.2f}</td></tr>')
    content.append("</table></section><small>RSS는 Python 프로세스만, 가용 메모리 및 스왑은 시스템 전체를 측정합니다. "
                   "대시 기호는 미측정입니다. 재생 처리량은 카메라 FPS와 별도로 해석합니다.</small></body></html>")
    path.write_text("\n".join(content), encoding="utf-8")


def generate(root, cells, phases):
    records = {}
    for cell in cells:
        for phase in phases:
            path = root / cell / phase / "result.json"
            record = json.loads(path.read_bytes()) if path.is_file() else {"cell": cell, "phase": phase, "status": "missing"}
            if (record["cell"], record["phase"]) != (cell, phase):
                raise ValueError(f"Cell and phase do not match {path}")
            records[cell, phase] = record
    if all(record["status"] == "missing" for record in records.values()):
        raise ValueError("No comparison records found")
    _validate(records)
    _predictions(root, records)
    rows = [_row(record) for record in records.values()]
    (root / "comparison.json").write_text(json.dumps({"summary": rows, "runs": list(records.values())},
                                                     ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    path = root / "comparison.html"
    _write_html(path, rows, records)
    return path
