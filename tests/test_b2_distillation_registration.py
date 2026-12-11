"""Exercise the B2 registration and CE completion gate without accessing the real holdout."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_analysis as ce
import run_b2_distillation as kd


def publish_review(ce_path, report):
    """Simulate the final report producer, which publishes its bound receipt last."""
    out = ce_path / "evaluation"
    (out / "diagnostics").mkdir(exist_ok=True, parents=True)
    hashes = {
        "study_sha256": kd.sha(ce_path / kd.CE_STUDY_FILE),
        "selection_sha256": kd.sha(ce_path / kd.CE_SELECTION_FILE),
        "results_sha256": kd.sha(out / "study-results.json"),
    }
    diagnostics = out / "diagnostics/metrics.json"
    kd.write_json(
        diagnostics,
        {
            "study_sha256": hashes["study_sha256"],
            "selection_sha256": hashes["selection_sha256"],
            "ce_results_sha256": hashes["results_sha256"],
        },
    )
    report.write_text("Final per-backbone diagnostics.", encoding="utf8")
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "report_path": kd.location(report),
        "report_sha256": kd.sha(report),
        "diagnostics_sha256": kd.sha(diagnostics),
        **hashes,
    }
    kd.write_json(ce_path / kd.METRICS_RECEIPT, receipt)


def test_eligibility_integer_counts_and_tiebreaks():
    a, b, c, d = kd.ELIGIBLE
    candidates = {
        name: {
            "test_correct_total": 12000,
            "mean_validation_macro_f1": 0.84,
            "mean_validation_ce": 0.7,
        }
        for name in kd.BACKBONES
    }
    candidates["convnext_tiny"]["test_correct_total"] = 13000
    assert kd.choose(candidates) == a
    candidates[b]["mean_validation_ce"] = 0.69
    assert kd.choose(candidates) == b
    candidates[c]["mean_validation_macro_f1"] = 0.85
    assert kd.choose(candidates) == c
    candidates[a]["test_correct_total"] += 1
    assert kd.choose(candidates) == a
    candidates[d]["test_correct_total"] += 2
    assert kd.choose(candidates) == "efficientnet_b3"


def test_wait_has_no_registration_or_training_side_effect(tmp_path, monkeypatch):
    ce_path, study = tmp_path / "ce", tmp_path / "kd"
    ce_path.mkdir()
    study.mkdir()
    report = tmp_path / "b2-candidate-review.md"
    with pytest.raises(RuntimeError, match="not completed"):
        kd.wait_for_ce(study, ce_path, False, kd.DEFAULT_METRIC, [42])
    kd.write_json(ce_path / "progress.json", {"stage": "complete", "checkpoints": 12})
    with pytest.raises(RuntimeError, match="not completed"):
        kd.wait_for_ce(study, ce_path, False, kd.DEFAULT_METRIC, [42])
    with pytest.raises(ValueError, match="15-checkpoint"):
        kd.registration(ce_path)

    observed = []

    def finish(seconds):
        assert seconds == 60
        receipt = kd.read(study / "progress.json")
        observed.append(receipt["stage"])
        assert receipt["required_ce_checkpoints"] == 15
        assert not (study / "B2.lock.json").exists()
        assert not (study / "runs").exists()
        if receipt["stage"] == "waiting-for-ce":
            kd.write_json(
                ce_path / "progress.json", {"stage": "complete", "checkpoints": 15}
            )
        else:
            assert receipt["stage"] == "waiting-for-metrics-review"
            for path in (ce_path / kd.CE_STUDY_FILE, ce_path / kd.CE_SELECTION_FILE):
                kd.write_json(path, {})
            (ce_path / "evaluation").mkdir()
            kd.write_json(ce_path / "evaluation/study-results.json", {})
            publish_review(ce_path, report)

    monkeypatch.setattr(kd.time, "sleep", finish)
    kd.wait_for_ce(study, ce_path, True, kd.DEFAULT_METRIC, [42], report)
    assert observed == ["waiting-for-ce", "waiting-for-metrics-review"]
    kd.write_json(ce_path / "progress.json", {"stage": "complete", "checkpoints": 11})
    with pytest.raises(ValueError, match="15 checkpoints"):
        kd.wait_for_ce(study, ce_path, True, kd.DEFAULT_METRIC, [42])


def test_registration_recomputes_three_seed_test_and_preserves_real_seed42_checkpoint(
    tmp_path, monkeypatch
):
    ce_path = tmp_path / "ce"
    ce_path.mkdir()
    out = ce_path / "evaluation"
    out.mkdir()
    (out / "report.md").write_text("Completed fixture.", encoding="utf8")
    kd.write_json(ce_path / "progress.json", {"stage": "complete", "checkpoints": 15})
    keys = ["bird-a", "bird-b"]
    rows = [{"class_index": i % 2, "photo_id": i} for i in range(6)]
    labels = np.array([r["class_index"] for r in rows])
    kd.write_json(ce_path / kd.CE_STUDY_FILE, {"backbones": list(kd.BACKBONES)})
    frozen = {
        "class_order": keys,
        "manifest_sha256": kd.PINNED_MANIFEST,
        "study_sha256": kd.sha(ce_path / kd.CE_STUDY_FILE),
    }
    kd.write_json(ce_path / kd.CE_SELECTION_FILE, frozen)
    metrics, cells, summary = {}, {}, {}
    totals = {
        "mobilenet_v2": 2,
        "efficientnet_b0": 3,
        "efficientnet_b2": 4,
        "efficientnet_b3": 5,
        "convnext_tiny": 6,
    }
    for name in kd.BACKBONES:
        correct = totals[name]
        summary[name] = {
            "offline": {
                "correct_per_seed": [correct] * 3,
                "n": len(rows),
                "mean_accuracy": correct / len(rows),
            }
        }
        for seed in kd.SEEDS:
            run_dir = f"runs/{name}_seed{seed}"
            run = ce_path / run_dir
            run.mkdir(parents=True)
            (run / "weights.pt").write_bytes(f"fixture-{name}-{seed}".encode())
            digest = kd.sha(run / "weights.pt")
            cells[name, seed] = {
                "weights": "weights.pt",
                "weights_sha256": digest,
                "run_dir": run_dir,
                "seed": seed,
            }
            metrics[name, seed] = {
                "validation": {
                    "images": 4455,
                    "correct": 3550,
                    "macro_f1": 0.8,
                    "loss": 0.88,
                }
            }
            dest = out / "runs" / f"{name}-s{seed}"
            dest.mkdir(parents=True)
            predicted = labels.copy()
            predicted[correct:] = 1 - labels[correct:]
            np.savez(
                dest / "predictions.npz",
                photo_id=[str(r["photo_id"]) for r in rows],
                class_order=keys,
                labels=labels,
                offline_logits=np.eye(2)[predicted],
            )
            kd.write_json(
                dest / "metrics.json", {"offline": {"n": len(rows), "correct": correct}}
            )
            kd.write_json(
                dest / "receipt.json",
                {
                    "backbone": name,
                    "seed": seed,
                    "class_order": keys,
                    "weights_sha256": digest,
                    "manifest_sha256": kd.PINNED_MANIFEST,
                    "field_boxes_sha256": ce.FIELD_BOXES_SHA,
                    "metrics_sha256": kd.sha(dest / "metrics.json"),
                    "predictions_sha256": kd.sha(dest / "predictions.npz"),
                },
            )
    kd.write_json(
        out / "study-results.json",
        {
            "manifest_sha256": kd.PINNED_MANIFEST,
            "study_sha256": frozen["study_sha256"],
            "selection_sha256": kd.sha(ce_path / kd.CE_SELECTION_FILE),
            "class_order": keys,
            "seeds": list(kd.SEEDS),
            "test_photos": len(rows),
            "field_detector": {"boxes_sha256": ce.FIELD_BOXES_SHA},
            "scores": summary,
        },
    )
    monkeypatch.setattr(ce, "_check_inputs", lambda *_: (cells, rows, metrics))
    report = tmp_path / "b2-candidate-review.md"
    with pytest.raises(FileNotFoundError, match="publication receipt"):
        kd.registration(ce_path, report)
    publish_review(ce_path, report)
    lock = kd.registration(ce_path, report)
    assert lock["candidate_review"]["report_sha256"] == kd.sha(report)
    assert lock["backbone"] == "efficientnet_b3"
    assert not lock["candidates"]["convnext_tiny"]["eligible"]
    assert lock["candidates"]["efficientnet_b3"]["test_correct_total"] == 15
    assert lock["ce_study_file"] == "study-15.json"
    assert lock["ce_selection_file"] == "selection-15.json"
    assert lock["canonical_seed"] == 42 and lock["test_used_for_b2_selection"]
    assert lock["weights_sha256"] == cells["efficientnet_b3", 42]["weights_sha256"]
    assert len({ref["weights_sha256"] for ref in lock["ce_references"].values()}) == 3
    study = tmp_path / "kd"
    study.mkdir()
    permanent = tmp_path / "registered.json"
    kd.publish_registration(study, permanent, lock)
    kd.publish_registration(study, permanent, kd.registration(ce_path, report))
    assert kd.sha(permanent) == kd.sha(study / "B2.lock.json")
    with pytest.raises(ValueError, match="differs"):
        kd.publish_registration(study, permanent, dict(lock, backbone="convnext_tiny"))
    assert kd.read(permanent) == lock
    missing = cells.pop(("efficientnet_b3", 44))
    with pytest.raises(ValueError, match="all three CE seeds"):
        kd.registration(ce_path, report)
    cells["efficientnet_b3", 44] = missing
    result_path = out / "study-results.json"
    full_result = kd.read(result_path)
    kd.write_json(
        result_path, dict(full_result, selection_sha256="old-12-cell-selection")
    )
    with pytest.raises(ValueError, match="Published candidate review"):
        kd.registration(ce_path, report)
    publish_review(ce_path, report)
    with pytest.raises(ValueError, match="locked study"):
        kd.registration(ce_path, report)
    kd.write_json(result_path, full_result)
    publish_review(ce_path, report)
    (out / "runs" / "efficientnet_b3-s42" / "metrics.json").write_text(
        "{}", encoding="utf8"
    )
    with pytest.raises(ValueError, match="receipts changed"):
        kd.registration(ce_path, report)


@pytest.mark.parametrize(
    "target", ["markdown", "receipt", "selection", "diagnostics", "results"]
)
def test_changed_review_blocks_before_ranking(tmp_path, monkeypatch, target):
    ce_path = tmp_path / "ce"
    out = ce_path / "evaluation"
    out.mkdir(parents=True)
    report = tmp_path / "review.md"
    kd.write_json(ce_path / "progress.json", {"stage": "complete", "checkpoints": 15})
    for path in (
        ce_path / kd.CE_STUDY_FILE,
        ce_path / kd.CE_SELECTION_FILE,
        out / "study-results.json",
    ):
        kd.write_json(path, {})
    publish_review(ce_path, report)
    if target == "markdown":
        report.write_text("Changed result", encoding="utf8")
    elif target == "receipt":
        path = ce_path / kd.METRICS_RECEIPT
        kd.write_json(path, dict(kd.read(path), status="draft"))
    else:
        path = {
            "selection": ce_path / kd.CE_SELECTION_FILE,
            "diagnostics": out / "diagnostics/metrics.json",
            "results": out / "study-results.json",
        }[target]
        kd.write_json(path, {"tampered": True})

    def premature(*args):
        pytest.fail("Attempted to inspect CE rankings before review verification")

    monkeypatch.setattr(ce, "_check_inputs", premature)
    with pytest.raises(ValueError, match="Published candidate review"):
        kd.registration(ce_path, report)


def test_user_hold_survives_ce_and_report_publication_and_explicit_release_is_hash_bound(
    tmp_path, monkeypatch
):
    ce_path, study = tmp_path / "ce", tmp_path / "kd"
    evaluation = ce_path / "evaluation"
    evaluation.mkdir(parents=True)
    study.mkdir()
    registration = tmp_path / "alias.json"
    report = tmp_path / "review.md"
    marker = kd.hold_marker(study, registration)
    kd.set_review_state("hold-for-review", study, ce_path, registration, report, {})
    assert kd.read(marker)["status"] == "waiting-for-user"

    def reject(*args):
        pytest.fail("Attempted to read rankable CE evidence while on hold")

    monkeypatch.setattr(ce, "_check_inputs", reject)
    with pytest.raises(kd.ReviewPending):
        kd.wait_for_ce(study, ce_path, True, kd.DEFAULT_METRIC, [42], report, marker)
    kd.write_json(ce_path / "progress.json", {"stage": "complete", "checkpoints": 15})
    for path in (
        ce_path / kd.CE_STUDY_FILE,
        ce_path / kd.CE_SELECTION_FILE,
        evaluation / "study-results.json",
    ):
        kd.write_json(path, {})
    publish_review(ce_path, report)
    review = kd.verified_metrics_review(ce_path, report)
    with pytest.raises(kd.ReviewPending):
        kd.registration(ce_path, report, marker)
    with pytest.raises(kd.ReviewPending):
        kd.publish_registration(study, registration, {"candidate_review": review})
    digests = kd.review_approval(review)
    with pytest.raises(ValueError, match="Explicit release"):
        kd.set_review_state(
            "release-review",
            study,
            ce_path,
            registration,
            report,
            dict(digests, report_sha256="wrong"),
        )
    assert kd.read(marker)["status"] == "waiting-for-user"
    kd.set_review_state("release-review", study, ce_path, registration, report, digests)
    assert kd.read(marker)["approved"] == digests
    kd.check_hold(marker, review)
    assert not registration.exists() and not (study / "runs").exists()
    # Publication of an amended review invalidates the release without launching any work.
    report.write_text("Amended review", encoding="utf8")
    receipt_path = ce_path / kd.METRICS_RECEIPT
    kd.write_json(
        receipt_path, dict(kd.read(receipt_path), report_sha256=kd.sha(report))
    )
    with pytest.raises(kd.ReviewPending, match="changed"):
        kd.registration(ce_path, report, marker)
