"""Publish a Korean four-arm result and a verified local BirdCam registry archive."""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from bird_classification_metrics import classification_metrics
from expanded_kd_cache import open_cache
from filelock import FileLock
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from birdcam.export import export_classifier
from birdcam.inference import load_backend
from birdcam.packages import (
    check_name,
    pack_package,
    read_labels,
    sha256,
    unpack_package,
    validate_package,
)


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, text):
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_text(text, encoding="utf8", newline="\n")
    tmp.replace(path)


def registry_export(
    run, model_id, version, roster, winner, results, val_rows, image_root
):
    source = run / "selected-kd-model"
    meta = read(source / "model.json")
    expected = [{k: r[k] for k in ("index", "key", "ko")} for r in roster]
    check(
        meta["variant"] == winner and meta["classes"] == expected,
        "Selected package class/arm mismatch",
    )
    registry = run / "registry"
    evaluation = {}
    for name, split in (
        ("offline", "test"),
        ("field", "field_strict"),
        ("detected", "field_detected"),
        ("external", "external"),
    ):
        if split in results:
            r = results[split]
            evaluation[name] = {
                "images": r.get("images", r.get("n")),
                "correct": r["correct"],
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
                "misses": r.get("misses", 0),
            }
    package = export_classifier(source, registry, model_id, version, evaluation)
    archived = registry / f"{model_id}-{version}.zip"
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=registry) as temporary:
        temp = Path(temporary)
        built = temp / archived.name
        pack_package(package, built, reproducible=True)
        if archived.exists():
            check(
                sha256(archived) == sha256(built),
                "Existing archive differs from published model version",
            )
            verify_target = archived
        else:
            verify_target = built
        extracted = temp / "roundtrip"
        unpack_package(verify_target, extracted)
        manifest = validate_package(extracted)
        check(
            manifest == validate_package(package), "Archive round trip changed manifest"
        )
        labels = read_labels(extracted)
        check(
            [r["species_id"] for r in labels]
            == ["birdcam:" + r["key"] for r in roster],
            "Registry label mismatch",
        )
        adapter = load_backend(extracted, device="cpu")
        examples = {str(r["photo_id"]): r for r in val_rows}
        sample_ids = read(source / "verification.json")["validation_photo_ids"]
        with np.load(
            run / "postselection" / f"{winner}-val.npz", allow_pickle=False
        ) as saved:
            check(
                saved["class_order"].tolist() == [r["key"] for r in roster],
                "Validation score class order differs",
            )
            predictions = {
                str(pid): int(i)
                for pid, i in zip(
                    saved["photo_id"], saved["logits"].argmax(1), strict=True
                )
            }
        verified = []
        for pid in sample_ids:
            row = examples[str(pid)]
            path = (image_root / row["relative_path"]).resolve()
            check(
                path.is_relative_to(image_root) and sha256(path) == row["sha256"],
                "Validation input changed",
            )
            with Image.open(path) as im:
                pixel = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            prediction = adapter.classify(pixel, 1)[0]["species_id"]
            check(
                prediction == labels[predictions[str(pid)]]["species_id"],
                f"Registry inference mismatch: {pid}",
            )
            verified.append({"photo_id": pid, "species_id": prediction})
        if verify_target == built:
            built.replace(archived)
    receipt = {
        "archive": archived.relative_to(run).as_posix(),
        "archive_sha256": sha256(archived),
        "package": package.relative_to(run).as_posix(),
        "model_id": model_id,
        "version": version,
        "variant": winner,
        "class_count": len(labels),
        "weights_sha256": meta["weights_sha256"],
        "torchscript_sha256": sha256(source / "model.torchscript.pt"),
        "cpu_backend_validation_predictions": verified,
    }
    save(
        registry / "verification.json",
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
    )
    return receipt


def detection_breakdown(run, rows, metrics):
    predictions = read(run / "postselection/predictions.json")
    arms = metrics["arms"]

    def counts(records, tag):
        n = len(records)
        correct = sum(r[tag] == r["true_label"] for r in records)
        return {"n": n, "correct": correct, "accuracy": correct / n if n else None}

    output = {}
    for split in ("val", "test"):
        manifest = {
            (r["photo_id"], r["sha256"]): r for r in rows if r["split"] == split
        }
        predicted = predictions[split]
        check(
            len(predicted) == len(manifest)
            and {(r["photo_id"], r["sha256"]) for r in predicted} == manifest.keys(),
            f"{split} prediction identities differ from manifest",
        )
        detected, fallback = [], []
        for row in predicted:
            src = manifest[row["photo_id"], row["sha256"]]
            check(
                row["true_label"] == src["training_label"]
                and row["group_id"] == src["group_id"],
                "Mismatched prediction label or group",
            )
            if src["crop_status"] == "no_detection":
                check(
                    not src["detector"] and src["sha256"] == src["source_sha256"],
                    "Fallback differs from source photo",
                )
                fallback.append(row)
            else:
                check(
                    src["crop_status"] in {"detected_single", "detected_multiple"}
                    and src["detector"]
                    and src["crop_xyxy"],
                    "Unrecognized dataset crop policy",
                )
                detected.append(row)
        output[split] = {}
        for tag, scores in arms.items():
            crop, original = counts(detected, tag), counts(fallback, tag)
            check(
                crop["correct"] + original["correct"] == scores[split]["correct"],
                f"{tag} count differs from {split} evaluation",
            )
            output[split][tag] = {
                "cascade_detected": crop,
                "cascade_fallback_raw": original,
            }
    field = predictions.get("field_detected", [])
    field_by_id = {(r["photo_id"], r["sha256"]): r for r in field}
    check(
        len(field_by_id) == len(field) == metrics["field_detector"]["detected"],
        "Field detection coverage differs",
    )
    for tag, scores in arms.items():
        for r in predictions["test"]:
            hit = field_by_id.get((r["photo_id"], r["sha256"]))
            check(
                r[tag + "_field"] == (hit[tag] if hit else None),
                f"{tag} field prediction mismatch",
            )
        hits, strict = counts(field, tag), counts(predictions["test"], tag + "_field")
        check(
            hits["correct"] == strict["correct"] == scores["field_strict"]["correct"],
            "Strict evaluation count mismatch",
        )
        output["test"][tag].update(
            bird_detect_v0_detected=hits, bird_detect_v0_all=strict
        )
    data = {
        "manifest_sha256": metrics["manifest_sha256"],
        "run_fingerprint": metrics["run_fingerprint"],
        "prediction_file_sha256": sha256(run / "postselection/predictions.json"),
        "field_detector": metrics["field_detector"],
        "splits": output,
    }
    save(
        run / "postselection/detection-breakdown.json",
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
    )
    return output


def teacher_scores(cache, run, rows, keys, taxonomy, controls, results, detection):
    if cache is None:
        candidates = (ROOT / "workspace/birdtrace-kd-cache").rglob("cache.json")
        cache = next(
            (
                f.parent
                for f in candidates
                if sha256(f) == controls["cache_metadata_sha256"]
            ),
            None,
        )
    check(
        cache is not None
        and sha256(cache / "cache.json") == controls["cache_metadata_sha256"],
        "Could not locate the matching teacher cache",
    )
    val = [r for r in rows if r["split"] == "val"]
    verified = open_cache(
        cache, "val", val, keys, controls["manifest_sha256"], taxonomy_path=taxonomy
    )
    logits = verified.logits[:, 0]
    labels = np.array([r["class_index"] for r in val])
    detected = np.array([r["crop_status"] != "no_detection" for r in val])
    scores = {}
    for name, eligible in (
        ("all", np.ones(len(val), dtype=bool)),
        ("cascade_detected", detected),
        ("fallback", ~detected),
    ):
        if eligible.any():
            r = classification_metrics(logits[eligible], labels[eligible])
            scores[name] = {
                k: r[k]
                for k in ("n", "correct", "accuracy", "macro_f1", "top3_accuracy")
            }
        else:
            scores[name] = {"n": 0, "correct": 0, "accuracy": None}
    check(
        all(results["teacher_validation"][k] == x for k, x in scores["all"].items()),
        "Teacher validation differs from post-selection evaluation",
    )
    result = {
        "class_order": keys,
        "manifest_sha256": controls["manifest_sha256"],
        "taxonomy_sha256": controls["taxonomy_sha256"],
        "validation_cache_sha256": controls["cache_metadata_sha256"],
        "val": scores,
    }
    file = run / "postselection/teacher-test.json"
    if file.is_file():
        test = read(file)
        check(
            test["manifest_sha256"] == controls["manifest_sha256"],
            "Teacher test uses a different photo manifest",
        )
        check(
            test.get("taxonomy_sha256") == controls["taxonomy_sha256"]
            or test.get("class_order") == keys,
            "Teacher test roster differs",
        )
        ref = detection["test"]["KD00"]
        count_by_scope = {
            "test": results["arms"]["KD00"]["test"]["n"],
            "cascade_detected": ref["cascade_detected"]["n"],
            "fallback": ref["cascade_fallback_raw"]["n"],
            "field_detected": ref["bird_detect_v0_detected"]["n"],
            "field_strict": ref["bird_detect_v0_all"]["n"],
        }
        result["test"] = {}
        for scope, n in count_by_scope.items():
            score = test[scope]
            check(
                score["n"] == n and 0 <= score["correct"] <= n,
                f"Invalid teacher {scope} test count",
            )
            if n:
                check(
                    np.isclose(score["correct"] / n, score["accuracy"]),
                    f"Inconsistent teacher {scope} accuracy",
                )
            result["test"][scope] = {
                k: score[k]
                for k in ("n", "correct", "accuracy", "macro_f1", "top3_accuracy")
                if k in score
            }
        check(
            test["test"]["correct"]
            == test["cascade_detected"]["correct"] + test["fallback"]["correct"],
            "Teacher crop and fallback totals differ",
        )
        check(
            test["field_detected"]["correct"] == test["field_strict"]["correct"],
            "Teacher strict totals differ",
        )
        result["test_result_sha256"] = sha256(file)
    save(
        run / "postselection/teacher-comparison.json",
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    return result


def report(args):
    run, dataset, taxonomy = (
        p.resolve() for p in (args.experiment, args.dataset, args.taxonomy)
    )
    source = (args.source_manifest or dataset / "source-manifest.jsonl").resolve()
    inputs = dataset / "manifest.jsonl"
    summary = read(source.with_suffix(".summary.json"))
    crop = read(dataset / "crop-report.json")
    roster = read(taxonomy)["classes"]
    selected, controls, calibration = [
        read(run / f"{name}.json") for name in ("selected", "controls", "calibration")
    ]
    results = read(run / "postselection/metrics.json")
    model = read(run / "selected-kd-model/model.json")
    manifest_hash = sha256(inputs)
    keys = [r["key"] for r in roster]
    check(
        controls["taxonomy_sha256"] == sha256(taxonomy),
        "Taxonomy changed after training",
    )
    check(
        results["class_order"] == controls["class_order"] == keys,
        "Run and roster class orders differ",
    )
    check(
        sha256(source) == crop["source_manifest_sha256"] == summary["manifest_sha256"],
        "Source manifest differs",
    )
    check(
        all(
            r["manifest_sha256"] == manifest_hash
            for r in (crop, selected, controls, results, model)
        ),
        "Dataset provenance differs",
    )
    check(
        all(
            r["run_fingerprint"] == controls["run_fingerprint"]
            for r in (selected, results, calibration)
        ),
        "Different training runs",
    )
    rows = [json.loads(line) for line in inputs.read_bytes().splitlines()]
    detection = detection_breakdown(run, rows, results)
    teacher = teacher_scores(
        args.cache, run, rows, keys, taxonomy, controls, results, detection
    )
    counts = Counter(r["split"] for r in rows)
    source_counts = Counter((r["training_label"], r["split"]) for r in rows)
    check(
        set(keys) == set(summary["counts"])
        and all(
            source_counts[key, s] == summary["counts"][key][s]
            for key in keys
            for s in counts
        ),
        "Data counts differ from source summary",
    )
    licenses = Counter(r["photo_license"] for r in rows)
    train_obs = {
        (r["source"], r["observation_id"]) for r in rows if r["split"] == "train"
    }
    alternate = sum(
        max(0, count - 1)
        for count in Counter(
            (r["source"], r["observation_id"]) for r in rows if r["split"] == "train"
        ).values()
    )
    names = {"KD00": "정답 CE", "KD01": "로짓", "KD02": "관계", "KD03": "로짓+관계"}
    check(
        [c["variant"] for c in selected["candidates"]] == list(names),
        "Expected four comparison arms",
    )
    ordering = lambda c: (c["validation"]["macro_f1"], -c["validation"]["loss"])
    best = max(selected["candidates"], key=ordering)["variant"]
    chosen = max(selected["candidates"][1:], key=ordering)["variant"]
    check(
        (selected["variant"], selected["validation_selected_kd"]) == (best, chosen),
        "Validation selection mismatch",
    )
    for c in selected["candidates"]:
        check(
            sha256(run / c["weights"]) == c["weights_sha256"],
            "Selected checkpoint changed",
        )
    check(
        model["weights_sha256"]
        == next(
            c["weights_sha256"]
            for c in selected["candidates"]
            if c["variant"] == chosen
        ),
        "Exported weights differ from selected KD arm",
    )
    check(
        model["torchscript_sha256"]
        == sha256(run / "selected-kd-model/model.torchscript.pt"),
        "Selected student trace changed",
    )
    receipt = registry_export(
        run,
        check_name(args.model_id or run.name),
        check_name(args.version),
        roster,
        chosen,
        results["arms"][chosen],
        [r for r in rows if r["split"] == "val"],
        args.image_root.resolve(),
    )

    def link(path):
        return Path(os.path.relpath(path, run)).as_posix()

    def frac(r):
        n = r.get("n", r.get("images"))
        return f"{r['correct']:,}/{n:,} ({r['accuracy']:.2%})" if n else "표본 없음"

    def policy_counts(key):
        return " · ".join(f"{name} {n:,}장" for name, n in sorted(key.items()))

    phase = (
        "단기 동작 검증"
        if (controls["probe_epochs"], controls["max_ft_epochs"]) == (1, 1)
        else "학습 실험"
    )
    if best == chosen:
        selection_sentence = f"검증 Macro-F1이 네 조건 중 가장 높은 **{chosen} ({names[chosen]})**을 학생 모델로 선정했다."
    else:
        selection_sentence = f"네 조건 중 검증 Macro-F1이 가장 높은 모델은 **{best}**이다. 증류 조건 중에서는 **{chosen} ({names[chosen]})**을 학생 모델로 선정했다."
    chosen_test = results["arms"][chosen]["test"]
    lines = [
        f"# 조류 {len(keys)}종 BirdTrace KD {phase}",
        "",
        (
            f"{selection_sentence} 이 학생은 고정 테스트 {chosen_test['n']:,}장 중 "
            f"{chosen_test['correct']:,}장({chosen_test['accuracy']:.2%})을 맞혔다. "
            f"[선정 기록](selected.json) · [등록용 ZIP]({receipt['archive']})"
        ),
        "",
        "| 조건 | 선정 단계·epoch | 검증 정답 | 검증 Macro-F1 | 고정 테스트 정답 | 테스트 Macro-F1 | 탐지 포함 정답 | 외부 원본 정답 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in selected["candidates"]:
        tag, v = c["variant"], c["validation"]
        r = results["arms"][tag]
        stage = "헤드" if v["stage"] == "linear_probe" else "전체"
        ext = frac(r["external"]) if r.get("external") else "표본 없음"
        lines.append(
            f"| {tag} {names[tag]} | {stage} {v['epoch']} | {frac(r['val'])} | {r['val']['macro_f1']:.4f} | {frac(r['test'])} | {r['test']['macro_f1']:.4f} | {frac(r['field_strict'])} | {ext} |"
        )
    det = results["field_detector"]
    pair = results["paired_vs_KD00"]["test"][chosen]
    lo, hi = pair["group_bootstrap_ci95_pp"]
    flo, fhi = pair["ci95_delta_macro_f1"]
    ext_classes = len({r["training_label"] for r in results["external_records"]})
    detection_table = [
        "",
        "## 탐지 성공 사진의 분류 정확도",
        "",
        (
            "데이터셋을 만들 때 세 탐지기를 순서대로 적용해 새가 검출되면 박스 크롭을 사용하고, 세 탐지기가 모두 놓치면 원본을 분류했다. "
            f"운영 경로에서는 bird-detect-v0 한 개가 테스트 원본 {det['total']:,}장 중 {det['detected']:,}장에서 새를 검출했다({det['detected'] / det['total']:.2%}). "
            "아래 표는 각 입력에서 맞힌 사진 수와 그 입력에 해당하는 사진 수를 보여준다. "
            "[사진 ID·해시 대조 결과](postselection/detection-breakdown.json)"
        ),
        "",
        "| 조건 | 검증 크롭 | 검증 원본 대체 | 테스트 크롭 | 테스트 원본 대체 | 운영 탐지 성공 | 운영 전체 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in names:
        v, t = detection["val"][tag], detection["test"][tag]
        values = (
            v["cascade_detected"],
            v["cascade_fallback_raw"],
            t["cascade_detected"],
            t["cascade_fallback_raw"],
            t["bird_detect_v0_detected"],
            t["bird_detect_v0_all"],
        )
        detection_table.append(
            f"| {tag} | " + " | ".join(frac(x) for x in values) + " |"
        )
    teacher_table = [
        "",
        "## 같은 사진에서 교사와 학생 비교",
        "",
        (
            f"BirdTrace의 원래 출력 10,480개 중 학생과 대응하는 {len(keys)}개 로짓만 추려 1위를 계산했다. "
            f"검증 사진 전체에서 교사의 Macro-F1은 {teacher['val']['all']['macro_f1']:.4f}, "
            f"Top-3 정확도는 {teacher['val']['all']['top3_accuracy']:.2%}였다. "
            "[교사 평가 수치](postselection/teacher-comparison.json)"
        ),
        "",
        f"| 평가 입력 | BirdTrace 교사 | KD00 기준선 | {chosen} 선정 학생 |",
        "|---|---:|---:|---:|",
    ]
    for split, labels_for_split in (
        (
            "val",
            (("전체", "all"), ("크롭", "cascade_detected"), ("원본 대체", "fallback")),
        ),
        (
            "test",
            (
                ("전체", "test"),
                ("크롭", "cascade_detected"),
                ("원본 대체", "fallback"),
                ("운영 탐지 성공", "field_detected"),
                ("운영 전체", "field_strict"),
            ),
        ),
    ):
        if split not in teacher:
            continue
        for label, policy in labels_for_split:
            students = []
            for tag in ("KD00", chosen):
                if policy in ("all", "test"):
                    students.append(results["arms"][tag][split])
                else:
                    field = {
                        "cascade_detected": "cascade_detected",
                        "fallback": "cascade_fallback_raw",
                        "field_detected": "bird_detect_v0_detected",
                        "field_strict": "bird_detect_v0_all",
                    }[policy]
                    students.append(detection[split][tag][field])
            kind = "검증" if split == "val" else "고정 테스트"
            teacher_table.append(
                f"| {kind} {label} | "
                + " | ".join(frac(r) for r in (teacher[split][policy], *students))
                + " |"
            )
    lines += [
        "",
        (
            f"{chosen}과 KD00의 고정 테스트 정확도 차이는 **{pair['gain_pp']:+.2f}%p**였다. "
            f"동일 촬영 그룹을 짝지어 재표집한 95% 신뢰구간은 {lo:+.2f}~{hi:+.2f}%p였다. "
            f"Macro-F1 차이의 추정값은 {pair['delta_macro_f1']:+.4f}이고 95% 신뢰구간은 {flo:+.4f}~{fhi:+.4f}이다. 학습 시드는 하나다. "
            f"탐지기는 원본 {det['total']:,}장 중 {det['detected']:,}장을 찾아냈으며 미검출 {det['misses']:,}장은 오답으로 집계했다. "
            f"외부 평가는 {ext_classes}종 {len(results['external_records']):,}장이다. [전체 지표](postselection/metrics.json)"
        ),
        "",
        "![네 조건의 검증 곡선과 고정 테스트 성능](kd-comparison.png)",
        *detection_table,
        *teacher_table,
        "",
        "## 데이터와 학습 조건",
        "",
        (
            f"학습 {counts['train']:,}장, 검증 {counts['val']:,}장, 고정 테스트 {counts['test']:,}장을 사용했다. "
            f"학습 원본은 서로 다른 관찰 {len(train_obs):,}건에서 왔고, 같은 관찰의 추가 사진은 {alternate:,}장이다. "
            f"교사 캐시는 각 학습 사진의 정방향과 좌우 반전 총 {2 * counts['train']:,}뷰 및 검증 정방향 {counts['val']:,}뷰로 구성했다. "
            f"[종별 수량]({link(source.with_suffix('.summary.json'))}) · [종 목록]({link(taxonomy)})"
        ),
        "",
        (
            f"사진 출처는 {policy_counts(summary['sources'])}이다. 사진별 라이선스 수량은 {policy_counts(licenses)}이다. "
            "교사 가중치의 이용 조건은 CC BY-NC 4.0이고 학생 패키지에 개인 비영리 연구 범위를 기록했다. "
            f"[사진별 출처·이용 조건]({link(inputs)}) · [BirdTrace 가중치](https://huggingface.co/warden123/BirdTrace-FastViT-MA36-10K)"
        ),
        "",
        (
            f"MobileNetV2 학생과 BirdTrace 교사로 시드 {controls['seed']}, 배치 {controls['batch_size']}의 네 조건을 비교했다. "
            f"분류 헤드 {controls['probe_epochs']} epoch 뒤 전체 미세조정을 최대 {controls['max_ft_epochs']} epoch, patience {controls['patience']}로 설정했다. "
            f"학습 데이터에서 선택한 증류 온도는 {calibration['temperature']}, 로짓 계수는 {calibration['alpha']}, 관계 계수는 {calibration['beta']}이다. "
            f"[학습 설정](controls.json) · [계수 선정](calibration.json) · [크롭 검증]({link(dataset / 'crop-report.json')})"
        ),
        "",
        "## 분류 모델",
        "",
        (
            f"BirdCam 등록용 PyTorch ZIP의 ID는 `{receipt['model_id']}`, 버전은 `{receipt['version']}`이다. "
            f"ZIP을 다시 풀어 레지스트리 해시와 클래스 순서를 검증하고 CPU 분류 경로에서 검증 사진 {len(receipt['cpu_backend_validation_predictions'])}장의 1위 예측을 대조했다. "
            f"[등록용 ZIP]({receipt['archive']}) · [학생 TorchScript](selected-kd-model/model.torchscript.pt) · [패키지 검증](registry/verification.json)"
        ),
        "",
        f"- 사진 명세 SHA-256 `{manifest_hash}`",
        f"- 학습 가중치 SHA-256 `{receipt['weights_sha256']}`",
        f"- 등록용 ZIP SHA-256 `{receipt['archive_sha256']}`",
        "",
    ]
    save(run / "report.md", "\n".join(lines))
    print(f"Verified {receipt['archive']} and {run / 'report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("experiment", "dataset", "taxonomy"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--image-root", type=Path, default=ROOT)
    parser.add_argument(
        "--cache",
        type=Path,
        help="Teacher cache, auto-matched by its pinned metadata hash when omitted",
    )
    parser.add_argument("--model-id")
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()
    with FileLock(str(args.experiment / ".report.lock"), timeout=0):
        report(args)
