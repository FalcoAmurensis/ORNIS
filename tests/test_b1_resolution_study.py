"""CPU-only verification of B1's registered contrasts, capture-group CIs and checkpoint selection."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import b1_resolution_effects as effects
import run_b1_resolution as runner


def test_factorial_contrasts_and_teacher_gap_have_the_registered_direction_and_scale():
    scores = np.array([0.50, 0.54, 0.51, 0.52, 0.55, 0.60, 0.56, 0.70, 0.90])
    weights = effects.contrasts()
    expected = {
        "factor/resolution": 0.085, "factor/logit": 0.06, "factor/relation": 0.025,
        "factor/resolution*logit": 0.035, "factor/resolution*relation": 0.03,
        "factor/logit*relation": 0.015, "factor/resolution*logit*relation": 0.03,
        "resolution/KD03": 0.18, "kd/224/KD03": 0.02, "kd/384/KD03": 0.15,
        "interaction/KD03": 0.13,
        "baseline/B1-384-KD03-s42": 0.20, "teacher_gap/B1-384-KD03-s42": 0.20,
        "baseline/birdtrace": 0.40, "teacher_gap/birdtrace": 0.0,
    }
    for term, expected_difference in expected.items():
        assert scores @ weights[term] == pytest.approx(expected_difference), term
    factorial = [weight for term, weight in weights.items() if term.startswith("factor/")]
    assert len(factorial) == 7
    assert all(w[-1] == 0 for w in factorial)
    np.testing.assert_allclose(np.array(factorial) @ np.array(factorial).T, np.eye(7) / 2)
    assert all(w.sum() == 0 for w in weights.values())


def test_group_resampling_preserves_every_photo_of_each_draw_for_all_models_and_slices():
    # Groups differ in size and intersect different slices. Drawing one group twice repeats every member.
    groups = np.array(["z", "a", "z", "z", "c", "c"])
    edges = np.array([224, 225, 383, 384, 224, 384])
    masks = [np.ones(len(edges), bool), edges <= 224, (224 < edges) & (edges < 384), edges >= 384]
    correct = np.array([[1, 0], [0, 1], [1, 1], [1, 1], [0, 0], [0, 1]])
    draws, seed = 133, 16
    observed = effects.group_means(correct, groups, masks, draws, seed)
    ref = np.full((draws, len(masks), 2), np.nan)
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    for rep in range(draws):
        selected = unique[rng.integers(len(unique), size=len(unique))]
        indices = np.concatenate([np.flatnonzero(groups == g) for g in selected])
        for j, mask in enumerate(masks):
            members = indices[mask[indices]]
            if len(members):
                ref[rep, j] = correct[members].mean(0)
    np.testing.assert_allclose(observed, ref, equal_nan=True)
    assert np.isnan(observed[:, 2]).any()


def test_effect_summary_uses_photo_denominators_and_inclusive_native_size_boundaries():
    groups = ["z", "a", "z", "z", "c", "c"]
    edges = [224, 225, 383, 384, 224, 384]
    correct = np.zeros((6, 9), dtype=bool)
    correct[:, 0] = [0, 0, 1, 1, 1, 0]
    correct[:, 4] = [1, 0, 0, 1, 1, 1]
    correct[:, 8] = correct[:, 4]
    table = {(r["term"], r["sample"]): r for r in effects.analyze(correct, groups, edges, draws=300)}
    for sample, n, ng, difference in [
        ("all", 6, 3, 100/6), ("edge<=224", 2, 2, 50),
        ("225<=edge<=383", 2, 2, -50), ("edge>=384", 2, 2, 50),
    ]:
        row = table["resolution/KD00", sample]
        assert (row["n"], row["groups"]) == (n, ng)
        assert row["delta_pp"] == pytest.approx(difference)
    # Identical per-photo responses have exactly zero paired uncertainty despite variable marginals.
    identical = table["teacher_gap/B1-384-KD00-s42", "all"]
    assert (identical["low_pp"], identical["high_pp"]) == pytest.approx((0, 0))
    assert not any(term.startswith("factor/") and sample != "all" for term, sample in table)


@pytest.fixture
def complete_study(tmp_path, monkeypatch):
    from run_b2_distillation import PINNED_CACHE, PINNED_CALIBRATION

    study, archive = tmp_path / "new", tmp_path / "original"
    study.mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "ARCHIVE", archive)
    spec = {
        "class_order": ["a", "b"], "backbone": "convnext_tiny", "seed": 42,
        "batch": 32, "temperature": 2, "logit_coefficient": .5, "relation_coefficient": 10,
        "probe_epochs": 1, "finetune_max_epochs": 2, "patience": 5, "taxonomy_sha256": "roster",
    }
    monkeypatch.setattr(runner, "definition", lambda: spec.copy())
    runner.write_json(study / "study.json", spec)
    history = [
        {"stage": "linear_probe", "epoch": 1, "macro_f1": .6, "loss": .2, "test_accuracy": .95},
        {"stage": "full-uniform", "epoch": 1, "macro_f1": .7, "loss": .9, "test_accuracy": .85},
        {"stage": "full-uniform", "epoch": 2, "macro_f1": .7, "loss": .8, "test_accuracy": .65},
    ]
    smoke_path = study / "smoke" / (runner.identifier(384, "KD03") + ".json")
    smoke_path.parent.mkdir()
    runner.write_json(smoke_path, {
        "cell": runner.identifier(384, "KD03"), "status": "passed", "size": 384, "arm": "KD03",
        "seed": 42, "device": "cuda", "batch_size": 32, "manifest_sha256": runner.MANIFEST_SHA,
        "teacher_cache_sha256": PINNED_CACHE, "activation_checkpointing": True,
        "checkpoint_gradient_parity": {"verified_parameter_tensors": 182},
        "photo_ids": list(range(32)), "flipped": [False]*32,
        "objectives": {"samples": 32, "optimizer_steps": 1, "total": 2.7},
    })
    validation = json.dumps([{
        "photo_id": i, "group_id": i//3, "sha256": str(i), "true_label": "a", "predicted_label": "b"
    } for i in range(4455)])
    for size, arm in runner.CELLS:
        name = runner.identifier(size, arm)
        original = (size, arm) == (224, "KD00")
        folder = archive / "runs/seed42" if original else study / "runs" / name
        folder.mkdir(parents=True)
        weights, val, metrics = [folder / f for f in ("weights.pt", "val_predictions.json", "metrics.json")]
        weights.write_bytes(name.encode())
        val.write_text(validation)
        record = {
            "status": "completed", "seed": 42, "arm": arm, "size": size,
            "backbone": spec["backbone"], "class_order": spec["class_order"],
            "weights_sha256": runner.sha(weights), "val_predictions_sha256": runner.sha(val),
            "history": history, "selected_epoch": history[-1],
            "cell": name, "manifest_sha256": runner.MANIFEST_SHA, "roster_sha256": "roster",
            "pretrained_sha256": "upstream", "rows_sha256": "rows", "batch_size": 32,
            "probe_epochs": 1, "ft_epochs": 2, "patience": 5, "activation_checkpointing": size==384,
            "preprocess": {"size":size}, "calibration_sha256": PINNED_CALIBRATION,
            "teacher_cache_sha256": PINNED_CACHE, "coefficients": {
                "temperature": 2, "alpha": .5 if arm in ("KD01","KD03") else 0,
                "beta": 10 if arm in ("KD02","KD03") else 0,
            },
            "validation": {"images":4455,"loss":.8,"macro_f1":.7},
            "stopped_epoch": 2, "stop_reason": "epoch_limit",
        }
        runner.write_json(metrics, record)
        if original:
            runner.write_json(archive / "study-15.json", {"preprocess": {"size": 224}})
            runner.write_json(archive / "selection-15.json", {"runs": [{
                "backbone": spec["backbone"], "seed": 42, "run_dir": "runs/seed42",
                "weights_sha256": runner.sha(weights), "metrics_sha256": runner.sha(metrics),
            }]})
            selection_sha = runner.sha(archive / "selection-15.json")
            monkeypatch.setattr(runner, "ORIGINAL_SELECTION_SHA", selection_sha)
            runner.write_json(study / "archive-parity.json", {
                "status": "passed", "size": 224, "arm": "KD00", "seed": 42, "source": "archived",
                "run_dir": "original/runs/seed42", "validation_photos_replayed": 4455,
                "matched_predictions": 4455, "test_photos_decoded": 0, "selection_sha256": selection_sha,
                "weights_sha256": runner.sha(weights), "metrics_sha256": runner.sha(metrics),
                "val_predictions_sha256": runner.sha(val), "validation_macro_f1": .7, "validation_ce": .8,
            })
    return study


def test_publish_finished_cell_while_another_is_training(complete_study):
    study = complete_study
    other = study / "runs/B1-384-KD03-s42/metrics.json"
    pending = other.with_name("pending.json")
    other.rename(pending)
    entry = runner.freeze(study, cell_id="B1-224-KD01-s42")
    assert not (study / "selection.json").exists()
    lock = study / "evaluation/rolling/B1-224-KD01-s42/selection.json"
    assert runner.read(lock)["entry"] == entry
    pending.rename(other)
    runner.freeze(study)
    assert entry in runner.read(study / "selection.json")["runs"]
    damaged = runner.read(lock)
    damaged["entry"]["weights_sha256"] = "changed"
    runner.write_json(lock, damaged)
    with pytest.raises(ValueError, match="already evaluated"):
        runner.freeze(study)


def test_freeze_is_idempotent_selects_from_validation_and_references_original_weights(complete_study):
    study = complete_study
    runner.freeze(study)
    path = study / "selection.json"
    initial = path.read_bytes()
    runner.freeze(study)
    assert path.read_bytes() == initial
    selection = json.loads(initial)
    assert [r["id"] for r in selection["runs"]] == effects.MODELS[:-1]
    assert selection["runs"][0]["weights_path"] == "original/runs/seed42/weights.pt"
    assert all(r["selected_epoch"]["epoch"] == 2 for r in selection["runs"])
    proof = runner.read(study / "selection-verification.json")
    assert proof["selection_sha256"] == runner.sha(path)
    assert proof["archive_parity_sha256"] == runner.sha(study / "archive-parity.json")
    assert proof["smoke_sha256"] == runner.sha(study / "smoke/B1-384-KD03-s42.json")
    assert "smoke_sha256" not in selection


@pytest.mark.parametrize("damage,expected", [
    ("checkpoint", "Invalid selection evidence"), ("wrong arm", "wrong cell"),
    ("select by test", "best validation checkpoint"), ("original", "original selection"),
])
def test_freeze_rejects_corrupt_or_misattributed_checkpoint_before_publishing(complete_study, damage, expected):
    study = complete_study
    directory = study / "runs" / runner.identifier(384, "KD02")
    if damage == "checkpoint":
        (directory / "weights.pt").write_bytes(b"wrong")
    else:
        if damage == "original":
            directory = runner.ARCHIVE / "runs/seed42"
        path = directory / "metrics.json"
        record = runner.read(path)
        if damage == "wrong arm":
            record["arm"] = "KD01"
        elif damage == "select by test":
            record["selected_epoch"] = record["history"][0]
        else:
            record["modified"] = True
        runner.write_json(path, record)
    with pytest.raises(ValueError, match=expected):
        runner.freeze(study)
    assert not (study / "selection.json").exists()


@pytest.mark.parametrize("file,key,value,expected", [
    ("archive-parity.json", "matched_predictions", 4454, "original B1 validation replay"),
    ("smoke/B1-384-KD03-s42.json", "checkpoint_gradient_parity", None, "smoke receipt"),
    ("runs/B1-384-KD02-s42/metrics.json", "coefficients", {"temperature": 2, "alpha": 0, "beta": 0}, "training recipe"),
    ("runs/B1-224-KD01-s42/metrics.json", "manifest_sha256", "different", "training recipe"),
    ("runs/B1-224-KD01-s42/metrics.json", "ft_epochs", 3, "training recipe"),
    ("runs/B1-224-KD01-s42/metrics.json", "stop_reason", "patience", "stopping condition"),
])
def test_finish_revalidates_training_recipe_and_preflight(complete_study, file, key, value, expected):
    path = complete_study / file
    payload = runner.read(path)
    payload[key] = value
    runner.write_json(path, payload)
    with pytest.raises(ValueError, match=expected):
        runner.freeze(complete_study)
    assert not (complete_study / "selection.json").exists()


def test_runner_records_failure_and_stops_before_postselection(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "definition", lambda: {})
    commands = []
    def fail(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=17)
    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(runner.subprocess.CalledProcessError):
        runner.run(SimpleNamespace(action="run", study=tmp_path, scratch=tmp_path, checkpoint_384=False))
    assert len(commands) == 1 and commands[0][3] == "train"
    assert runner.read(tmp_path / "progress.json")["stage"] == "failed"
    assert not (tmp_path / "selection.json").exists()


def test_transient_cuda_loss_retries_checkpoint_but_integrity_failure_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "definition", lambda: {})
    folder = tmp_path / "runs" / runner.identifier(224, "KD00")
    folder.mkdir(parents=True)
    (folder / "resume.pt").write_bytes(b"fixture")
    runner.write_json(folder / "progress.json", {"stage": "full-uniform", "epoch": 7})
    failures = iter(("CUDA error: unknown error", "weights checksum mismatch"))
    def fail(command, **kwargs):
        print(next(failures), file=kwargs["stdout"], flush=True)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(runner.subprocess.CalledProcessError):
        runner.run(SimpleNamespace(action="run", study=tmp_path, scratch=tmp_path, checkpoint_384=False))
    recovery = runner.read(tmp_path / "recoveries.jsonl")
    assert (recovery["resume_epoch"], recovery["next_attempt"]) == (7, 2)
    assert runner.read(tmp_path / "progress.json")["stage"] == "failed"
