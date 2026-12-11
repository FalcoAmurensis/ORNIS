"""Regenerate metrics, paired-seed factorial contrasts and a study report without training."""

import argparse
import csv
import io
import itertools
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from birdcam_factorial_registry import (
    ARMS,
    IDS,
    MANIFEST,
    ROOT,
    STUDY,
    file_sha,
    fingerprint,
)

FACTORS = "SCLEB"
SCORES = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "worst_class_f1",
    "nll",
    "ece",
    "top3_accuracy",
    "balanced_accuracy",
    "mcc",
    "brier",
    "aurc",
    "knn_accuracy",
    "silhouette_score",
    "worst_class_recall",
)
METRIC_FIELDS = (
    "protocol",
    "split",
    "metric",
    "experiment_id",
    "statistic",
    "seed",
    "run_id",
    "stage",
    "epoch",
    "value",
    "mean",
    "sample_sd",
    "n_seeds",
    "seeds",
)
EFFECT_FIELDS = (
    "protocol",
    "split",
    "metric",
    "family",
    "scope",
    "term",
    "statistic",
    "seed",
    "value",
    "mean",
    "sample_sd",
    "n_seeds",
    "seeds",
    "required_cells",
    "missing_cells",
)


def load_runs(study, registry=None):
    runs = []
    cells, initials, datasets, populations, sources = {}, {}, {}, {}, {}
    spatial_caches = {}
    for path in sorted((study / "runs").glob("*/attempt-*/result.json")):
        run = json.loads(path.read_bytes())
        if run["status"] != "completed":
            continue
        eid, seed, protocol = run["experiment_id"], run["seed"], run["protocol_sha256"]
        if (
            eid not in IDS
            or type(seed) is not int
            or run["run_id"] != path.parents[1].name
        ):
            raise ValueError(f"Invalid completed run identity in {path}")
        for field in (
            "protocol_sha256",
            "manifest_sha256",
            "initialization_sha256",
            "weights_sha256",
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", run[field]):
                raise ValueError(f"Invalid {field} in {path}")
        identity = run["protocol"]
        if (
            fingerprint(identity) != protocol
            or identity["study_controls"]["manifest_sha256"] != run["manifest_sha256"]
        ):
            raise ValueError(f"Dataset or protocol fingerprint mismatch in {path}")
        base = run["baseline"]
        selector = "B" + eid[-1]
        source = base["source_experiment"]
        if (
            base["selector"] != selector
            or base["mode"] != "training_recipe"
            or base["status"] != "frozen"
            or source
            not in (("KD00",) if selector == "B0" else ("KD01", "KD02", "KD03"))
            or sources.setdefault((protocol, selector), source) != source
        ):
            raise ValueError(f"Invalid or inconsistent baseline recipe in {path}")
        if registry and source != registry["baselines"][selector]["source_experiment"]:
            raise ValueError(
                f"Baseline recipe differs from this study registry in {path}"
            )
        local = run["sdd_cache_sha256"]
        if eid[2] == "1":
            if (
                not isinstance(local, str)
                or not re.fullmatch(r"[0-9a-f]{64}", local)
                or spatial_caches.setdefault(protocol, local) != local
            ):
                raise ValueError(
                    f"Invalid or mismatched SDD regional teacher cache in {path}"
                )
        elif local is not None:
            raise ValueError(
                f"SDD-disabled run declares a regional teacher cache in {path}"
            )
        key = (protocol, eid, seed)
        if key in cells:
            raise ValueError(
                f"Duplicate completed cell and seed: {cells[key]} and {path}"
            )
        cells[key] = path
        if (
            initials.setdefault((protocol, seed), run["initialization_sha256"])
            != run["initialization_sha256"]
        ):
            raise ValueError(f"Student initialization differs within a seed in {path}")
        roster = run["class_order"]
        if len(roster) != 50 or len(set(roster)) != 50:
            raise ValueError(f"Expected the ordered 50-species roster in {path}")
        dataset = (run["manifest_sha256"], tuple(roster))
        if datasets.setdefault(protocol, dataset) != dataset:
            raise ValueError(
                f"Dataset or class ordering differs within protocol in {path}"
            )
        scores = run["metrics"]
        if "val" not in scores or "test" not in scores:
            raise ValueError(
                f"Missing selected-checkpoint validation or test metrics in {path}"
            )
        for split, data in scores.items():
            if (
                data.get("class_order") != roster
                or type(data["n"]) is not int
                or data["n"] < 1
                or not re.fullmatch(r"[0-9a-f]{64}", data["membership_sha256"])
            ):
                raise ValueError(
                    f"Invalid evaluation roster or population for {split} in {path}"
                )
            signature = (
                data["n"],
                data["membership_sha256"],
                data.get("field_boxes_sha256"),
            )
            if populations.setdefault((protocol, split), signature) != signature:
                raise ValueError(f"Unequal evaluation population for {split} in {path}")
        weight_path = (path.parent / run["weights"]).resolve()
        if (
            not weight_path.is_relative_to(path.parent.resolve())
            or file_sha(weight_path) != run["weights_sha256"]
        ):
            raise ValueError(f"Selected checkpoint integrity failure in {path}")
        runs.append(run)
    return runs


def designs():
    """Conventional two-level factorial effects use mean(+) minus mean(-) at every order."""
    for scope, ids, factors in [
        ("all", IDS, FACTORS),
        ("B0", IDS[::2], FACTORS[:4]),
        ("B1", IDS[1::2], FACTORS[:4]),
    ]:
        for order in range(1, len(factors) + 1):
            for term in itertools.combinations(factors, order):
                indices = [2 + FACTORS.index(factor) for factor in term]
                weights = {
                    eid: math.prod(1 if eid[i] == "1" else -1 for i in indices)
                    * 2
                    / len(ids)
                    for eid in ids
                }
                yield "factorial_effect", scope, "*".join(term), weights
    for low, high in zip(IDS[::2], IDS[1::2], strict=True):
        yield (
            "matched_baseline_difference",
            "all",
            high + " - " + low,
            {high: 1, low: -1},
        )
        if low == "KD00000":
            continue
        for eid, base in ((low, "KD00000"), (high, "KD00001")):
            yield (
                "within_baseline_gain",
                "B" + eid[-1],
                eid + " - " + base,
                {eid: 1, base: -1},
            )
        yield (
            "difference_in_gains",
            "all",
            high[2:6],
            {high: 1, "KD00001": -1, low: -1, "KD00000": 1},
        )


def summary(by_seed):
    observed = sorted(by_seed)
    values = [by_seed[s] for s in observed]
    return {
        "statistic": "summary",
        "mean": statistics.mean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "n_seeds": len(values),
        "seeds": " ".join(str(s) for s in observed),
    }


def metric_tables(runs):
    metric_rows = []
    series = defaultdict(lambda: defaultdict(dict))
    seeds = defaultdict(set)
    population = defaultdict(set)
    for run in runs:
        protocol, seed, eid = run["protocol_sha256"], run["seed"], run["experiment_id"]
        seeds[protocol].add(seed)
        for epoch in run.get("history", []):
            epochs = {
                "optimizer_batches": epoch["optimizer_batches"],
                "train": epoch["train"],
                "val": epoch["validation"],
                "resource": {
                    key: epoch[key]
                    for key in (
                        "elapsed_seconds",
                        "peak_vram_bytes",
                        "trainable_parameters",
                    )
                },
            }
            for split, values in epochs.items():
                for metric, value in values.items():
                    if value is not None and type(value) not in (int, float):
                        continue
                    if value is not None and not math.isfinite(value):
                        raise ValueError(
                            f"Nonfinite history metric {run['run_id']}/{split}/{metric}"
                        )
                    metric_rows.append(
                        {
                            "protocol": protocol,
                            "experiment_id": eid,
                            "run_id": run["run_id"],
                            "seed": seed,
                            "statistic": "epoch",
                            "stage": epoch["stage"],
                            "epoch": epoch["epoch"],
                            "split": split,
                            "metric": metric,
                            "value": value,
                        }
                    )
        split_metrics = {**run["metrics"], "resource": run["resources"]}
        for split, metrics in split_metrics.items():
            for metric, value in metrics.items():
                if split != "resource" and metric not in (
                    *SCORES,
                    "n",
                    "correct",
                    "represented_classes",
                    "misses",
                ):
                    continue
                if value is not None and (
                    type(value) not in (int, float) or not math.isfinite(value)
                ):
                    raise ValueError(
                        f"Invalid scalar metric {run['run_id']}/{split}/{metric}"
                    )
                row = {
                    "protocol": protocol,
                    "split": split,
                    "metric": metric,
                    "experiment_id": eid,
                }
                metric_rows.append(
                    dict(
                        row,
                        statistic="seed",
                        seed=seed,
                        run_id=run["run_id"],
                        value=value,
                    )
                )
                population[protocol, split, metric].add(eid)
                if value is not None:
                    series[protocol, split, metric][seed][eid] = value

    effect_rows = []
    contrasts = list(designs())
    for (protocol, split, metric), eids in sorted(population.items()):
        values = series[protocol, split, metric]
        header = {"protocol": protocol, "split": split, "metric": metric}
        for eid in sorted(eids):
            by_seed = {s: cells[eid] for s, cells in values.items() if eid in cells}
            metric_rows.append(dict(header, experiment_id=eid, **summary(by_seed)))
        if split == "resource" or metric not in SCORES:
            continue
        for family, scope, term, weights in contrasts:
            row = dict(
                header,
                family=family,
                scope=scope,
                term=term,
                required_cells=len(weights),
            )
            estimates = {}
            for seed in sorted(seeds[protocol]):
                cells = values.get(seed, {})
                missing = sorted(weights.keys() - cells.keys())
                if not missing:
                    estimates[seed] = math.fsum(
                        weight * cells[eid] for eid, weight in weights.items()
                    )
                effect_rows.append(
                    dict(
                        row,
                        statistic="seed",
                        seed=seed,
                        value=estimates.get(seed),
                        missing_cells=" ".join(missing),
                    )
                )
            effect_rows.append(dict(row, **summary(estimates)))
    return metric_rows, effect_rows


def legacy_postselection(baseline):
    """Open held-out reference data only after B1 has been selected on validation."""
    if (
        not baseline.get("source_directory")
        or baseline["baselines"]["B1"]["status"] != "frozen"
    ):
        return {}
    source = ROOT / baseline["source_directory"]
    path = source / "postselection" / "metrics.json"
    if not path.exists():
        return {}
    post = json.loads(path.read_bytes())
    selection = json.loads((source / "selected.json").read_bytes())
    controls = baseline["controls"]
    for key in ("run_fingerprint", "manifest_sha256"):
        if post[key] != controls[key] or selection[key] != controls[key]:
            raise ValueError(
                "Historical post-selection scores do not match the registered data and recipe"
            )
    if post["class_order"] != controls["class_order"]:
        raise ValueError("Historical post-selection class ordering changed")
    expected = {
        key: candidate["weights_sha256"]
        for key, candidate in baseline["candidates"].items()
    }
    actual = {c["variant"]: c["weights_sha256"] for c in selection["candidates"]}
    if (
        actual != expected
        or selection["validation_selected_kd"]
        != baseline["baselines"]["B1"]["source_experiment"]
    ):
        raise ValueError(
            "Historical results reference a different checkpoint selection"
        )
    return post["arms"]


def historical_references(baseline, runs, metrics, effects):
    """Legacy scores remain historical, including when seed and dataset match."""
    references = ["KD01"]
    if baseline.get("baselines", {}).get("B1", {}).get("source_experiment") == "KD02":
        references.append("KD03")
    controls = baseline.get("controls", {})
    notes = []
    post = legacy_postselection(baseline)
    for tag in references:
        candidate = baseline.get("candidates", {}).get(tag, {})
        validation = candidate.get("validation") or {}
        if candidate.get("status") != "complete" or not validation:
            notes.append(f"{tag}의 완료된 50종 검증 결과를 기다리는 중이다.")
            continue
        notes.append(f"{tag}의 기존 검증 Macro-F1은 {validation['macro_f1']:.6f}이다.")
        references_by_split = {"val": validation}
        if tag in post:
            references_by_split = {s: post[tag][s] for s in ("val", "test")}
        for split, values in references_by_split.items():
            size = values.get("n", values.get("images"))
            for name in SCORES:
                if values.get(name) is None:
                    continue
                ref = values[name]
                metrics.append(
                    {
                        "protocol": "legacy_50",
                        "split": split,
                        "metric": name,
                        "experiment_id": tag,
                        "statistic": "historical",
                        "seed": controls.get("seed"),
                        "value": ref,
                    }
                )
                for run in runs:
                    current = run["metrics"][split]
                    if (
                        run["manifest_sha256"] != controls.get("manifest_sha256")
                        or run["class_order"] != controls.get("class_order")
                        or current.get(name) is None
                        or (size is not None and current["n"] != size)
                    ):
                        continue
                    effects.append(
                        {
                            "protocol": run["protocol_sha256"],
                            "split": split,
                            "metric": name,
                            "family": "historical_reference_difference",
                            "scope": "historical_50",
                            "term": f"{run['experiment_id']} - {tag}",
                            "statistic": "seed",
                            "seed": run["seed"],
                            "value": current[name] - ref,
                        }
                    )
    return notes


def csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", restval="")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "N/A" if v is None else v for k, v in row.items()})
    return stream.getvalue()


def format_score(value):
    return "N/A" if value is None else f"{value:.6f}"


def source_link(output, path):
    target = path.resolve()
    try:
        return "<" + Path(os.path.relpath(target, output.resolve())).as_posix() + ">"
    except ValueError:
        # A Windows report written to another drive cannot represent a relative path.
        return "<" + target.as_uri() + ">"


def baseline_summary(baseline, study, output):
    if not baseline:
        return ["기준 레시피 명세를 찾지 못했다.", ""]
    controls = baseline["controls"]
    winner = baseline["baselines"]["B1"]["source_experiment"]
    policy = baseline["selection_policy"]
    lines = [
        "## 기존 50종 기준 레시피",
        "",
        (
            f"원 실험의 시드는 {controls['seed']}이다. KD00은 B0로 고정하고 KD01~KD03은 "
            f"완료된 검증 체크포인트를 사용해 비교한다. 선정 순서는 `{policy}`이며 두 값이 모두 같으면 "
            "기존 후보 순서(KD01, KD02, KD03)를 유지한다. 테스트는 선정 뒤에 평가한다."
        ),
        "",
        "| 기존 실험 | 역할과 상태 | 선정 단계·epoch | 검증 CE | 검증 Macro-F1 | 검증 정확도 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for tag in ARMS:
        candidate = baseline["candidates"][tag]
        scores = candidate.get("validation", {})
        selected = candidate.get("selected_epoch")
        epoch = f"{selected['stage']} {selected['epoch']}" if selected else "N/A"
        if tag == "KD00":
            status = "B0 고정"
        elif tag == winner:
            status = "B1 선정"
        elif candidate["status"] != "complete":
            status = "B1 후보 · 결과 대기"
        else:
            status = "B1 후보 · 평가 완료"
        label = tag
        if "metrics" in candidate:
            label = f"[{tag}]({source_link(output, ROOT / candidate['metrics'])})"
        lines.append(
            f"| {label} | {status} | {epoch} | {format_score(scores.get('loss'))} |"
            f" {format_score(scores.get('macro_f1'))} | {format_score(scores.get('accuracy'))} |"
        )
    lines += [
        "",
        (
            f"학습·검증·테스트 분할 명세의 SHA-256은 `{controls['manifest_sha256']}`이다. "
            f"[50종 분할 명세]({source_link(output, MANIFEST)}) · "
            f"[선정 근거·체크포인트 해시]({source_link(output, study / 'baseline_manifest.json')})"
        ),
        "",
    ]
    return lines


def report_text(runs, baseline, metrics, effects, notes, study, output):
    b1 = baseline.get("baselines", {}).get("B1", {}).get("source_experiment")
    lines = [
        "# BirdCam 50종 증류 조합 분석",
        "",
        f"완료한 신규 run은 {len(runs)}개다. B1 선정 결과는 {b1 or '대기 중'}이다.",
        *notes,
        "",
        *baseline_summary(baseline, study, output),
        "## 검증·테스트 Macro-F1",
        "",
        "| 프로토콜 | 실험 | 분할 | 시드 수 | 평균 | 표본 표준편차 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in metrics:
        if (
            row["statistic"] == "summary"
            and row["metric"] == "macro_f1"
            and row["split"] in ("val", "test")
        ):
            lines.append(
                f"| {row['protocol'][:12]} | {row['experiment_id']} | {row['split']} |"
                f" {row['n_seeds']} | {format_score(row['mean'])} | {format_score(row['sample_sd'])} |"
            )
    if not runs:
        lines.append("| — | 미실행 | — | 0 | N/A | N/A |")
    lines += ["", "## 조합과 효과", ""]
    for protocol in sorted({r["protocol_sha256"] for r in runs}):
        for seed in sorted(
            {r["seed"] for r in runs if r["protocol_sha256"] == protocol}
        ):
            complete = sum(
                r["seed"] == seed and r["protocol_sha256"] == protocol for r in runs
            )
            lines.append(
                f"- 프로토콜 `{protocol[:12]}`, 시드 {seed}에서 {complete}/32개 셀을 완료했다."
            )
    main = [
        r
        for r in effects
        if r["family"] == "factorial_effect"
        and r["statistic"] == "summary"
        and r["metric"] == "macro_f1"
        and r["split"] == "val"
        and len(r["term"]) == 1
        and r["n_seeds"]
    ]
    if main:
        lines += [
            "",
            "| 프로토콜 | 범위 | 요인 | 시드 수 | 평균 효과 | 표본 표준편차 |",
            "|---|---|---|---:|---:|---:|",
        ]
        for row in main:
            lines.append(
                f"| {row['protocol'][:12]} | {row['scope']} | {row['term']} | {row['n_seeds']} |"
                f" {format_score(row['mean'])} | {format_score(row['sample_sd'])} |"
            )
    lines += [
        "",
        (
            "각 효과는 같은 시드와 프로토콜에서 계산한다. S, C, L, E, B는 순서대로 SDD, CTKD, LS, EA-KD, 기준 레시피다. "
            "각 요인을 꺼짐 −1, 켜짐 +1로 코딩하고, 항에 속한 요인 부호의 곱이 양수인 셀 평균에서 음수인 셀 평균을 뺀다. "
            "B0·B1 내부는 각 16셀, 전체 5요인 분석은 32셀이 모두 있어야 한다. "
            "두 셀의 직접 차이와 기준 대비 개선 폭의 차이는 해당 셀만 완료되어도 계산한다. "
            "CSV의 seeds와 missing_cells에서 사용한 시드와 누락 셀을 확인할 수 있다."
        ),
        "",
        (
            "로짓 증류가 없는 레시피에서 첫 모듈을 켜면 vanilla KD도 함께 활성화된다. "
            "이 조건의 효과에는 두 변화가 함께 반영된다. historical_reference_difference는 같은 50종 데이터에서 측정한 "
            "기존 결과와의 단순 차이다. 기존 테스트 지표는 B1 선정을 고정하고 보관된 체크포인트와 "
            "분할 식별자가 일치할 때 읽는다. 시드마다 짝지은 요인 추정에는 신규 run만 포함한다."
        ),
        "",
        (
            "수치는 원래 지표의 단위를 따른다. 표준편차는 둘 이상의 시드에서 자유도 1 보정을 사용한다. "
            "단일 시드 결과는 기술통계이며 유의성 검정을 수행하지 않는다."
        ),
        "",
        (
            "metrics.csv의 epoch 행에서 학습 단계별 소요 시간, 손실, 기울기, 증류 온도와 가중치를 확인할 수 있다. "
            "비활성 지표는 N/A다. 가중치 파일의 지표는 seed 행, 시드 간 평균과 표본 표준편차는 summary 행에 담았다."
        ),
        "",
        (
            "외부 사진의 Macro-F1과 Macro Precision은 정답 또는 예측이 있는 클래스에 대해 계산한다. "
            "Macro Recall과 Worst-class F1은 정답 표본이 있는 클래스에 대해 계산한다. "
            "field_strict는 미검출을 오답으로 센다. 미검출에는 확률이 없어 이 분할의 NLL과 ECE는 N/A다."
        ),
        "",
        (
            "[시드별 지표와 평균](metrics.csv) · [요인 효과와 기준 대비 변화](factorial_effects.csv) · "
            f"[모듈 설계·변경 파일·검증 결과·실행 명령]({source_link(output, ROOT / 'doc/birdcam-kd-factorial.md')})"
        ),
        "",
    ]
    return "\n".join(lines)


def write_atomic(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text.encode("utf-8"))
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def analyze(study, output):
    baseline_path = study / "baseline_manifest.json"
    baseline = json.loads(baseline_path.read_bytes()) if baseline_path.is_file() else {}
    runs = load_runs(study, baseline)
    metrics, effects = metric_tables(runs)
    notes = historical_references(baseline, runs, metrics, effects)
    output.mkdir(parents=True, exist_ok=True)
    write_atomic(output / "metrics.csv", csv_text(metrics, METRIC_FIELDS))
    write_atomic(output / "factorial_effects.csv", csv_text(effects, EFFECT_FIELDS))
    write_atomic(
        output / "report.md",
        report_text(runs, baseline, metrics, effects, notes, study, output),
    )
    return len(runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, help="Defaults to STUDY/analysis.")
    args = parser.parse_args()
    output = args.output or args.study / "analysis"
    print(
        f"{analyze(args.study, output)} completed run(s), report at {output / 'report.md'}"
    )
