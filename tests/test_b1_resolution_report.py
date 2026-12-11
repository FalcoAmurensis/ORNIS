"""Exercise the final B1 Markdown/HTML build on isolated, synthetic photo-level inputs."""

import base64
import csv
import io
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import b1_resolution_report as report
import run_b1_resolution as runner
from bird_classification_metrics import classification_metrics

N = 4451
GROUPS = 3248
CORRECT = [3940, 3920, 3960, 3970, 3950, 3990, 4000, 4100, 4115]
PANEL_SIZES = {"val": 4455, "test": N, "field_detected": 3257, "external": 13}


class ReviewHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.images = []
        self.links = []
        self.ids = set()
        self.cell = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "img":
            self.images.append(attrs)
        elif tag == "a":
            self.links.append(attrs["href"])
        elif tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self.tables[-1].append([])
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, value):
        if self.cell is not None:
            self.cell.append(value)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.tables[-1][-1].append("".join(self.cell))
            self.cell = None


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    runner.write_json(path, data)


def create_study(root, patch):
    study = root / "study"
    archive = root / "original"
    keys = [f"species_{i:02d}" for i in range(50)]
    manifest = root / "manifest.jsonl"
    with manifest.open("w", encoding="utf8") as out:
        for i in range(N):
            out.write(
                json.dumps(
                    {
                        "split": "test",
                        "photo_id": str(i),
                        "group_id": str(i % GROUPS),
                        "class_index": i % 50,
                        "width": (224, 300, 384)[i % 3],
                        "height": 180,
                    }
                )
                + "\n"
            )
    patch.setattr(report, "ROOT", root)
    patch.setattr(report, "MANIFEST", manifest)
    patch.setattr(report, "HISTORICAL", root / "teacher")
    write(root / "teacher/teacher-test.json", {"teacher_sha256": "fixture-teacher"})
    write(study / "study.json", {"seed": 42, "class_order": keys})
    entries = []
    for index, (size, arm) in enumerate(runner.CELLS):
        name = runner.identifier(size, arm)
        folder = archive / "run" if index == 0 else study / "runs" / name
        folder.mkdir(parents=True)
        (folder / "weights.pt").write_bytes(name.encode())
        # The validation winner is deliberately different from the best test student.
        best = 0.97 if index == 2 else 0.8 + index / 100
        history = [
            {
                "stage": stage,
                "epoch": 1,
                "macro_f1": f1,
                "loss": 1 - f1,
                "train": {"macro_f1": f1 + 0.01},
                "validation": {"macro_f1": f1},
            }
            for stage, f1 in (("linear_probe", 0.7), ("full-uniform", best))
        ]
        row = {
            "status": "completed",
            "seed": 42,
            "arm": arm,
            "size": size,
            "activation_checkpointing": size == 384,
            "backbone": "convnext_tiny",
            "class_order": keys,
            "weights_sha256": runner.sha(folder / "weights.pt"),
            "history": history,
            "selected_epoch": history[-1],
            "resources": {"total_training_seconds": 120, "peak_vram_bytes": 2**30},
        }
        write(folder / "metrics.json", row)
        entries.append(
            {
                "id": name,
                "size": size,
                "arm": arm,
                "seed": 42,
                "selected_epoch": history[-1],
                "weights_path": (folder / "weights.pt").relative_to(root).as_posix(),
                "weights_sha256": row["weights_sha256"],
                "metrics_path": (folder / "metrics.json").relative_to(root).as_posix(),
                "metrics_sha256": runner.sha(folder / "metrics.json"),
            }
        )
    selected = study / "selection.json"
    write(
        selected,
        {
            "schema_version": 1,
            "seed": 42,
            "class_order": keys,
            "runs": entries,
            "study_sha256": runner.sha(study / "study.json"),
            "manifest_sha256": runner.sha(manifest),
        },
    )
    expected_selection = runner.sha(selected)

    # Training's original-checkpoint and GPU-smoke gates have separate coverage.
    # The review starts with this immutable, already-selected fixture.
    def frozen_fixture(directory):
        assert directory == study and runner.sha(selected) == expected_selection
        for entry in entries:
            for key in ("metrics", "weights"):
                assert runner.sha(root / entry[key + "_path"]) == entry[key + "_sha256"]

    patch.setattr(report, "freeze", frozen_fixture)
    return study


def create_evaluation(study):
    evaluation = study / "evaluation"
    selection = runner.read(study / "selection.json")
    models = {}
    correctness = []
    for i, name in enumerate(report.MODELS):
        folder = evaluation / "runs" / name
        folder.mkdir(parents=True)
        metrics = {}
        for panel, n in PANEL_SIZES.items():
            indices = np.arange(n)
            labels = indices % (2 if panel == "external" else 50)
            matches = np.roll(
                indices < (CORRECT[i] if panel == "test" else n - n // 10), i * 29
            )
            predicted = np.where(matches, labels, (labels + 1) % 50)
            logits = np.zeros((n, 50), dtype=np.float32)
            logits[indices, predicted] = 3
            np.savez_compressed(
                folder / f"{panel}.npz",
                photo_id=indices.astype(str),
                group_id=(indices % GROUPS).astype(str),
                labels=labels,
                logits=logits,
                class_order=selection["class_order"],
                features=logits[:, :2],
                input_sha256=indices.astype(str),
            )
            metrics[panel] = classification_metrics(logits, labels)
            metrics[panel].update(silhouette_score=0.25, knn_accuracy=0.76)
            if panel == "test":
                correctness.append(matches)
        hits = metrics["field_detected"]["correct"]
        metrics["field_strict"] = {"n": N, "correct": hits, "accuracy": hits / N}
        write(folder / "metrics.json", metrics)
        weights_sha = (
            selection["runs"][i]["weights_sha256"] if i < 8 else "fixture-teacher"
        )
        binding = {
            "id": name,
            "selection_sha256": runner.sha(study / "selection.json"),
            "weights_sha256": weights_sha,
            "class_order": selection["class_order"],
            "manifest_sha256": selection["manifest_sha256"],
        }
        write(
            folder / "receipt.json",
            {
                "binding": binding,
                "files": {path.name: runner.sha(path) for path in folder.iterdir()},
            },
        )
        batch = {
            "median_ms": 4 + i / 10,
            "p95_ms": 6 + i / 10,
            "throughput_images_s": 200,
            "observed_peak_increment_bytes": 2**27,
        }
        models[name] = {
            "parameters": 1000,
            "checkpoint_bytes": 4096,
            "macs_per_image": 3_000_000,
            "macs_including_attention_per_image": 3_000_000,
            "batch1": batch,
            "batch32": batch,
            "weights_sha256": weights_sha,
            "predictions_sha256": runner.sha(folder / "test.npz"),
        }
    write(
        evaluation / "inference-benchmark.json",
        {
            "models": models,
            "selection_sha256": runner.sha(study / "selection.json"),
            "manifest_sha256": selection["manifest_sha256"],
            "environment": {"gpu": "fixture-device"},
        },
    )
    return np.asarray(correctness)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_final_review_from_frozen_files(tmp_path, monkeypatch):
    study = create_study(tmp_path, monkeypatch)
    correct = create_evaluation(study)
    doc = tmp_path / "doc/review.md"
    report.build(study, doc)
    html = doc.with_suffix(".html")
    view = ReviewHTML()
    view.feed(html.read_text(encoding="utf8"))
    md = doc.read_text(encoding="utf8")
    assert f"**{report.label(report.MODELS[2])}**" in md.splitlines()[2]
    assert "fixture-device" in md
    assert "src/tools/run_b1_resolution.py run --checkpoint-384" in md
    assert len(view.images) == 4 and len({im["alt"] for im in view.images}) == 4
    for image in view.images:
        assert f"![{image['alt']}]({image['src']})" in md
        header, encoded = image["src"].split(",", 1)
        assert header == "data:image/png;base64"
        with Image.open(
            io.BytesIO(base64.b64decode(encoded, validate=True))
        ) as decoded:
            assert decoded.format == "PNG" and min(decoded.size) > 400
            decoded.verify()
    for link in view.links:
        if link.startswith("#"):
            assert link[1:] in view.ids
        else:
            target = (doc.parent / link).resolve()
            assert target.is_relative_to(tmp_path) and target.is_file(), link
    evaluation = study / "evaluation"
    summary = records(evaluation / "comparison.csv")
    effects = records(evaluation / "factorial-effects.csv")
    assert [r["model"] for r in summary] == report.MODELS
    assert len([e for e in effects if e["term"].startswith("factor/")]) == 7
    assert len([e for e in effects if e["sample"] != "all"]) == 12
    tables = {rowset[0][1]: rowset[1:] for rowset in view.tables if len(rowset[0]) >= 2}
    paired = tables["정답/전체"]
    assert len(paired) == len(tables["Balanced Acc."]) == len(tables["파라미터 M"]) == 9
    assert len(tables["선정 단계"]) == 8
    matrices = [table for table in view.tables if table[0][0] == "정답 / 예측"]
    roster = runner.read(study / "selection.json")["class_order"]
    assert len(matrices) == 9
    for name, table in zip(report.MODELS, matrices, strict=True):
        assert table[0][1:] == roster
        assert [row[0] for row in table[1:]] == roster
        numbers = [[int(v) for v in row[1:]] for row in table[1:]]
        assert (
            numbers
            == runner.read(evaluation / "runs" / name / "metrics.json")["test"][
                "confusion"
            ]
        )
    for i, (row, item) in enumerate(zip(paired, summary, strict=True)):
        assert row[0] == report.label(report.MODELS[i])
        assert row[1] == f"{CORRECT[i]:,}/{N:,} ({CORRECT[i] / N:.2%})"
        fixed = int((correct[i] & ~correct[0]).sum())
        regressed = int((~correct[i] & correct[0]).sum())
        assert (int(row[2]), int(row[3])) == (fixed, regressed)
        assert (int(item["correct"]), int(item["n"])) == (CORRECT[i], N)
        assert float(item["baseline_delta_pp"]) == pytest.approx(
            (fixed - regressed) * 100 / N
        )
        assert float(item["teacher_gap_pp"]) == pytest.approx(
            (4115 - CORRECT[i]) * 100 / N
        )
        assert (evaluation / item["confusion"]).is_file()
    receipt = runner.read(evaluation / "review-receipt.json")
    assert receipt["status"] == "complete"
    assert (receipt["models"], receipt["metrics"], receipt["factorial_effects"]) == (
        9,
        16,
        7,
    )
    for field, source in (
        ("markdown", doc),
        ("html", html),
        ("selection", study / "selection.json"),
        ("comparison", evaluation / "comparison.csv"),
        ("effects", evaluation / "factorial-effects.csv"),
        ("benchmark", evaluation / "inference-benchmark.json"),
    ):
        assert receipt[field + "_sha256"] == runner.sha(source)
    (evaluation / "runs" / report.MODELS[0] / "external.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        report.inputs(study)


def test_live_review_uses_available_scores_and_checks_checkpoint_identity(
    tmp_path, monkeypatch
):
    study, doc = tmp_path / "study", tmp_path / "doc/review.md"
    archive, historical = tmp_path / "archive", tmp_path / "historical"
    monkeypatch.setattr(report, "ARCHIVE", archive)
    monkeypatch.setattr(report, "HISTORICAL", historical)

    def panel(correct, n):
        return {"correct": correct, "n": n, "accuracy": correct / n, "macro_f1": 0.89}

    def panels(test_correct):
        return {
            "val": panel(3900, 4455),
            "test": panel(test_correct, N),
            "field_detected": panel(3010, 3257),
            "field_strict": panel(3010, N),
            "external": panel(11, 13),
        }

    original = archive / "evaluation/diagnostics/runs/convnext_tiny-s42"
    write(original / "metrics.json", panels(3940))
    write(original / "receipt.json", {"binding": {"weights_sha256": "original"}})
    write(
        historical / "teacher-test.json", {**panels(4115), "teacher_sha256": "teacher"}
    )
    name = report.MODELS[1]
    write(
        study / "progress.json",
        {"stage": f"train-{report.MODELS[3]}", "updated_utc": "2000-01-01"},
    )
    write(study / "study.json", {"manifest_sha256": "manifest"})
    write(
        study / "runs" / report.MODELS[3] / "progress.json",
        {"stage": "full-uniform", "epoch": 3},
    )
    trained = study / "runs" / name / "metrics.json"
    write(
        trained,
        {
            "status": "completed",
            "weights_sha256": "weights",
            "validation": panel(3950, 4455),
        },
    )
    rolling = study / "evaluation/rolling" / name
    write(rolling / "selection.json", {"fixture": "single"})
    np.savez(rolling / "offline.npz", logits=np.asarray([[0.4, 0.6]]))
    offline = {
        "id": name,
        "weights_sha256": "stale",
        "metrics_sha256": runner.sha(trained),
        "selection_sha256": runner.sha(rolling / "selection.json"),
        "predictions_sha256": runner.sha(rolling / "offline.npz"),
        "device": "cpu",
        "test": panel(4001, N),
    }
    write(rolling / "offline.json", offline)

    def score_row():
        report.progress_report(study, doc)
        parser = ReviewHTML()
        parser.feed(doc.with_suffix(".html").read_text(encoding="utf8"))
        return next(row for row in parser.tables[0] if row[0] == report.label(name))

    row = score_row()
    assert "확인 필요" in row[1] and row[3] == "평가 대기"
    write(rolling / "offline.json", {**offline, "weights_sha256": "weights"})
    row = score_row()
    assert row[1] == "CPU 고정 테스트 채점 완료" and row[3] == report.count(
        offline["test"]
    )
    assert row[6:9] == ["—"] * 3 and "테스트 점수" in row[9]
    text = doc.read_text(encoding="utf8")
    assert (
        "2000-01-01" not in text
        and "KST" in text
        and "full-uniform epoch 3 완료" in text
    )
    assert "고정 테스트 점수를 확인한 조건은 1개" in text
    write(rolling / "metrics.json", panels(4002))
    receipt = {
        "binding": {
            "id": name,
            "weights_sha256": "weights",
            "manifest_sha256": "manifest",
            "individual_selection_sha256": runner.sha(rolling / "selection.json"),
            "device": "cpu",
        },
        "files": {"metrics.json": runner.sha(rolling / "metrics.json")},
    }
    # A top-level metrics file in transit does not supersede the verified offline score.
    assert score_row()[3] == report.count(offline["test"])
    write(rolling / "full/receipt.json", receipt)
    row = score_row()
    assert "CPU 전체 지표" in row[1] and row[3] == report.count(panels(4002)["test"])
    assert row[8] == report.count(panels(4002)["external"]) and "전체 지표" in row[9]
    final = study / "evaluation/runs" / name
    write(study / "selection.json", {"fixture": "final"})
    write(final / "metrics.json", panels(4003))
    receipt["binding"]["selection_sha256"] = runner.sha(study / "selection.json")
    receipt["files"]["metrics.json"] = runner.sha(final / "metrics.json")
    write(final / "receipt.json", receipt)
    row = score_row()
    assert row[1] == "최종 평가 완료" and row[3] == report.count(panels(4003)["test"])


def test_watcher_refreshes_when_only_a_score_arrives(tmp_path, monkeypatch):
    stage = tmp_path / "progress.json"
    write(stage, {"stage": "train", "updated_utc": "unchanged"})
    renders = []
    monkeypatch.setattr(
        report, "progress_report", lambda *_: renders.append("rendered")
    )
    sleeps = []

    def cycle(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            write(tmp_path / "evaluation/rolling/B1-224-KD01-s42/offline.json", {})
        else:
            write(stage, {"stage": "complete", "updated_utc": "finished"})

    monkeypatch.setattr(report.time, "sleep", cycle)
    report.watch(tmp_path, tmp_path / "fixture.md")
    assert len(renders) == 2
