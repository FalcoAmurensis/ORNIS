"""Check the pre-registration report and its B0-compatible aggregation."""

import base64
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import report_ce_candidates as review
from ce_review_bundle import embed_links, source_archive


def fixtures():
    keys = ["bird", "other"]
    candidates, scores, contrasts, history = [], {}, {}, []
    for i, name in enumerate(review.NAMES):
        splits = {}
        for split, n in (
            ("val", 4455),
            ("test", 4451),
            ("field_detected", 3257),
            ("external", 13),
        ):
            correct = min(n, int(0.75 * n) + i)
            splits[split] = {
                "accuracy": correct / n,
                "balanced_accuracy": 0.75,
                "n": n,
                "correct": correct,
                "mcc": 0.5,
                "top3_accuracy": 1.0,
                "macro_f1_observed_classes": 0.72,
                "worst_class_recall": 0.7,
                "worst_class_indices": [0],
                "per_class": [
                    {"correct": 7, "support": 10},
                    {"correct": 9, "support": 10},
                ],
                "confusion": [[7, 3], [1, 9]],
                "nll": 0.5,
                "ece": 0.09,
                "brier": 0.12,
                "aurc": 0.02,
                "silhouette_score": 0.15,
                "knn_accuracy": 0.81,
            }
        scores[name] = {
            split: {
                "mean_accuracy": splits["test"]["accuracy"],
                "mean_macro_f1": 0.72,
                "correct_per_seed": [splits["test"]["correct"]] * 3,
                "n": 20,
            }
            for split in (
                "offline",
                "field_detected",
                "field_strict",
                "detected_single",
                "detected_multiple",
                "no_detection",
            )
        }
        for seed in review.SEEDS:
            candidates.append({"backbone": name, "seed": seed, "metrics": splits})
            history.append(
                {
                    "backbone": name,
                    "seed": seed,
                    "selected_epoch": 1,
                    "selected_train_top1": 0.98,
                    "selected_validation_top1": 0.82,
                    "total_training_seconds": 900,
                    "peak_vram_bytes": 2**30,
                }
            )
        if name != review.CONTROL:
            contrasts[name] = {
                "seeds": [{"corrected": i, "regressed": 0}] * 3,
                "mean_delta_pp": 0.5,
                "paired_seed_sd_pp": 0.15,
                "group_ci95_pp": [0.0, 1.0],
            }
    diagnostics = {
        "runs": candidates,
        "class_order": keys,
        "train_reference_n": 60000,
        "seeds": list(review.SEEDS),
        "manifest_sha256": "manifest",
        "external": {"rows": [{"training_label": "bird"}] * 13},
    }
    comparison = {
        "scores": scores,
        "training": history,
        "field_detector": {"detected": 3257, "misses": 1194},
        "comparisons": contrasts,
    }
    old = {
        "class_order": keys,
        "manifest_sha256": "manifest",
        "arms": {"KD00": {"test": candidates[0]["metrics"]["test"]}},
    }
    return diagnostics, comparison, old


def test_portable_links_and_original_source_bytes(tmp_path):
    raw = tmp_path / "evidence.json"
    raw.write_bytes(b'{"cost": 271}\r\n')
    figure = tmp_path / "test.png"
    figure.write_bytes(b"figure")
    bundle = source_archive([raw, figure], tmp_path)
    assert bundle == source_archive([figure, raw], tmp_path)
    with ZipFile(io.BytesIO(bundle)) as original:
        assert original.read("evidence.json") == raw.read_bytes()
    body = embed_links(
        "[비용](evidence.json)\n![지표](test.png)", tmp_path, {raw: "cost"}, {figure}
    )
    assert "[비용](#cost)" in body
    assert base64.b64decode(body.split("base64,")[1][:-1]) == figure.read_bytes()
    with pytest.raises(ValueError, match="Unbundled review dependency"):
        embed_links("![그림](missing.png)", tmp_path, {}, {figure})


def test_all_fourteen_metrics_and_separate_eligible_ranking(tmp_path):
    diag, comparison, old = fixtures()
    result = review.render_review(
        tmp_path,
        diag,
        comparison,
        {"bird": "새", "other": "기타"},
        old,
        {
            ("efficientnet_b2", "efficientnet_b3"): {
                "group_ci95_pp": [-0.1, 0.8],
                "mean_delta_pp": 0.4,
                "seeds": [{"net": 60}, {"net": 1}, {"net": -8}],
            }
        },
    )
    assert (
        "| EfficientNet-B3 − EfficientNet-B2 | +60 | +1 | -8 | +0.40 | -0.10 ~ +0.80 |"
        in result
    )
    assert "가장 높은 후보는 EfficientNet-B3" in result
    assert "전체의 최고값은 ConvNeXt-Tiny" in result
    for target in (
        "Balanced Accuracy",
        "MCC",
        "Top-3",
        "NLL",
        "ECE",
        "Brier",
        "AURC",
        "Silhouette",
        "5-NN",
        "Recall",
        "외부 원본",
        "혼동",
        "13장",
        "60,000",
        "4,451",
        "4,455",
        "3,257",
        "1,194",
    ):
        assert target in result
    assert result.count("50×50 CSV") == 5
    assert "B2 확정 전" in result
    diag["runs"].pop()
    with pytest.raises(ValueError, match="fifteen"):
        review.render_review(
            tmp_path, diag, comparison, {"bird": "새", "other": "기타"}, old
        )


def test_report_renders_stage_settings_and_model_initializations(tmp_path):
    diag, comparison, old = fixtures()
    spec = review.read(Path(__file__).parent / "fixtures/ce-render-recipe.json")
    # Distinct values expose copied defaults and accidental mixing of the stages.
    spec.update(probe_lr=0.007, ft_backbone_lr=0.0002, ft_head_lr=0.0009)
    spec["initializations"]["efficientnet_b2"]["weights_enum"] = "B2_TEST_WEIGHTS"
    body = review.render_review(
        tmp_path, diag, comparison, {"bird": "새", "other": "기타"}, old, study_spec=spec
    )
    recipe = body.split("## 학습 레시피와 하이퍼파라미터\n", 1)[1].split("\n## ", 1)[0]
    assert "| 헤드 0.007 | 24 epoch |" in recipe
    assert "| 백본 0.00020 / 헤드 0.0009 | 최대 30 epoch |" in recipe
    assert "AdamW, 배치 크기 32, weight decay 0.01" in recipe
    for target in ("#source-study", "#detail-training", "#source-data"):
        assert f"]({target})" in recipe
    for arch, name in review.NAMES.items():
        assert any(
            name in line and spec["initializations"][arch]["weights_enum"] in line
            for line in recipe.splitlines()
        )


def test_report_binds_and_discloses_independent_replay(tmp_path):
    evidence = tmp_path / "measured.json"
    evidence.write_text(
        '{"splits": {"test": {"rows_outside_tolerance": 2}, "field_detected": {"rows_outside_tolerance": 1}}}',
        encoding="utf-8",
    )
    splits = {
        "test": {"changed_rows": 0, "max_abs_logit_difference": 0.0},
        "field_detected": {"changed_rows": 1, "max_abs_logit_difference": 0.0084},
    }
    run = {
        "backbone": "efficientnet_b3",
        "seed": 42,
        "replay": {
            "status": "independent",
            "evidence_path": evidence.name,
            "evidence_sha256": review.sha(evidence),
            "splits": splits,
        },
    }
    diagnostic = {"runs": [run]}
    report = "\n".join(review.replay_notes(tmp_path, diagnostic))
    assert "EfficientNet-B3 · 42" in report and "1장 / 0.0084" in report
    evidence.write_text("edited", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed diagnostic replay evidence"):
        review.replay_notes(tmp_path, diagnostic)


def test_inference_compares_latency_throughput_and_allocated_memory(tmp_path):
    model = {
        "parameters": 1_000_000,
        "macs_per_image": 500_000_000,
        "checkpoint_bytes": 2**20,
        "batch1": {
            "calls": 1280,
            "median_ms": 2,
            "p95_ms": 3,
            "throughput_images_s": 250,
            "peak_allocated_bytes": 2**20,
        },
        "batch32": {
            "calls": 160,
            "median_ms": 8,
            "p95_ms": 10,
            "throughput_images_s": 1000,
            "peak_allocated_bytes": 2**21,
        },
    }
    benchmark = {
        "models": dict.fromkeys(review.NAMES, model),
        "protocol": {"n_unique": 256, "rounds": 5, "min_block_seconds": 3},
        "environment": {
            "gpu": "test",
            "torch": "test",
            "dtype": "float32",
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
        },
    }
    scores = {a: {"offline": {"mean_accuracy": 0.8}} for a in review.NAMES}
    summary = "\n".join(review.inference_section(tmp_path, benchmark, scores))
    assert "| MobileNetV2 | 80.00% | 2.00 | 3.00 | 1.0 |" in summary
    assert "| MobileNetV2 | 8.00 | 10.00 | 1,000.0 | 2.0 |" in summary
    assert "| MobileNetV2 | 1.00 | 0.500 | 1.0 | 66.7 | 16.7 |" in summary
    assert all(word not in summary for word in ("임대료", "전기료", "kWh"))


def test_teacher_table_uses_common_memory_measurement_for_every_backend():
    singles = {"median_ms": 2, "p95_ms": 3}
    batches = {"median_ms": 20, "throughput_images_s": 1500}
    students = {
        key: {"batch1": singles, "batch32": batches, "macs_per_image": 10**9}
        for key in review.NAMES
    }
    benchmark = {"protocol": {"n_unique": 256}, "models": students}
    scores = {k: {"offline": {"mean_accuracy": 0.8}} for k in students}
    memory = {
        "models": {
            k: {
                "batch1": {"observed_peak_increment_bytes": i * 2**20},
                "batch32": {"observed_peak_increment_bytes": i * 2**21},
            }
            for i, k in enumerate(["birdtrace", *students], start=1)
        }
    }
    timing = {
        "batch1": {"median_ms": 4, "p95_ms": 5},
        "batch32": {"median_ms": 40, "throughput_images_s": 750},
        "test_correct": 18,
        "test_n": 20,
        "complexity": {
            "conv_linear_macs": 10**9,
            "total_macs": 2 * 10**9,
            "deployed_parameters": 10**6,
        },
        "checkpoint_bytes": 4 * 2**20,
    }
    body = "\n".join(
        review.teacher_inference_section(benchmark, scores, timing, memory)
    )
    assert (
        "| BirdTrace FastViT-MA36 (교사) | 384×384 | 90.00% | 4.00 / 5.00 | 40.00 | 750.0 | 1.0 | 2.0 |"
        in body
    )
    assert (
        "| MobileNetV2 | 224×224 | 80.00% | 2.00 / 3.00 | 20.00 | 1,500.0 | 2.0 | 4.0 |"
        in body
    )
