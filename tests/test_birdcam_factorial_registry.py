import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import run_birdcam_factorial as runner
from birdcam_factorial_registry import (
    ARMS,
    IDS,
    choose_b1,
    config_id,
    file_sha,
    make_config,
    method_profile,
    parse_id,
    read_json,
    reconcile_registry,
    replay_validation,
    validate_config,
    write_json,
)


def registry(source=None):
    return {
        "baselines": {
            "B0": {"source_experiment": "KD00", "status": "frozen"},
            "B1": {
                "source_experiment": source,
                "status": "frozen" if source else "pending",
            },
        },
        "candidates": {k: {"status": "pending"} for k in ARMS},
        "study_controls": {},
        "controls_sha256": "sample",
        "calibration_sha256": "sample",
    }


def test_full_matrix_groups_roundtrip():
    for source in ARMS[1:]:
        for eid in IDS:
            cfg = make_config(eid, registry(source))
            assert config_id(cfg) == eid
            validate_config(cfg)
            flags, base = parse_id(eid)
            inherited = source if base == "B1" else "KD00"
            assert cfg["distillation"]["logit_enabled"] == (
                any(flags.values()) or inherited in ("KD01", "KD03")
            )
            assert cfg["distillation"]["relation_loss"]["enabled"] == (
                inherited in ("KD02", "KD03")
            )
    for low, high in (("B0", "B1"), ("sdd-off", "sdd-on")):
        a, b = (set(runner.select(i)) for i in (low, high))
        assert len(a) == len(b) == 16 and not a & b and a | b == set(IDS)
    for invalid in ("KD01", "KD000000", "KD0102B", "KD11111_seed42"):
        with pytest.raises(ValueError):
            parse_id(invalid)


def test_wait_for_all_candidates_and_rank_validation_only():
    candidates = registry()["candidates"]
    for arm in ("KD01", "KD02", "KD00"):
        candidates[arm] = {
            "status": "complete",
            "selected_epoch": {"macro_f1": 0.8, "loss": 0.6},
        }
    candidates["KD00"]["selected_epoch"]["macro_f1"] = 0.99
    assert choose_b1(candidates) is None
    candidates["KD03"] = {
        "status": "complete",
        "selected_epoch": {"macro_f1": 0.79, "loss": 0.1},
        "test": {"macro_f1": 1.0},
    }
    assert choose_b1(candidates) == "KD01"
    candidates["KD02"]["selected_epoch"]["loss"] = 0.5
    assert choose_b1(candidates) == "KD02"
    candidates["KD03"]["selected_epoch"]["macro_f1"] = 0.81
    assert choose_b1(candidates) == "KD03"


def test_validation_replay_rejects_reordered_rows_and_inaccurate_scores(tmp_path):
    identities = [(1, "group1", "hash1", "a"), (2, "group2", "hash2", "b")]
    rows = [
        dict(
            zip(
                ("photo_id", "group_id", "sha256", "true_label"), identity, strict=True
            ),
            predicted_label="a",
        )
        for identity in identities
    ]
    path = tmp_path / "val_predictions.json"
    scores = {
        "correct": 1,
        "accuracy": 0.5,
        "macro_f1": 1 / 3,
        "images": 2,
        "confusion_true_rows_predicted_columns": [[1, 0], [1, 0]],
    }
    write_json(path, rows)
    assert replay_validation(path, identities, ["a", "b"], scores)["macro_f1"] == 1 / 3
    for key in ("macro_f1", "accuracy"):
        with pytest.raises(ValueError, match="archived scores"):
            replay_validation(path, identities, ["a", "b"], {**scores, key: 0.1})
    write_json(path, list(reversed(rows)))
    with pytest.raises(ValueError, match="row 0"):
        replay_validation(path, identities, ["a", "b"], scores)


def test_inconsistent_id_recipe_seed_and_pending():
    for eid in IDS[1::2]:
        with pytest.raises(ValueError, match="frozen"):
            validate_config(make_config(eid, registry()))
    cfg = make_config("KD00000", registry())
    cfg["distillation"]["eakd"]["enabled"] = True
    with pytest.raises(ValueError, match="disagree"):
        validate_config(cfg)
    with pytest.raises(ValueError, match="seed|Seed"):
        validate_config(make_config("KD00000", registry(), seed=-1))
    changed = method_profile({"ctkd": {"lr": 0.002}})
    cfg = make_config("KD01011", registry("KD03"), 71, changed)
    validate_config(cfg)
    assert cfg["experiment"]["run_id"] != "KD01011_seed71"
    cfg["distillation"]["relation_loss"]["enabled"] = False
    with pytest.raises(ValueError, match="Loss"):
        validate_config(cfg)


def test_publish_pending_then_freeze_and_detect_drift(tmp_path, monkeypatch):
    current = registry()
    monkeypatch.setattr(runner, "scan_baselines", lambda: current)
    runner.prepare(tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        runner.read_plan(tmp_path, IDS, [42])
    assert len(runner.read_plan(tmp_path, IDS[::2], [42, 43])) == 32
    current = registry("KD03")
    runner.prepare(tmp_path)
    assert len(runner.read_plan(tmp_path, IDS, [42, 43])) == 64
    with pytest.raises(ValueError, match="Frozen"):
        reconcile_registry(current, registry("KD01"))
    path = tmp_path / "configs/KD11111.json"
    corrupt = read_json(path)
    corrupt["distillation"]["logit_weight"] = 17
    write_json(path, corrupt)
    with pytest.raises(ValueError, match="configuration"):
        runner.prepare(tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        runner.read_plan(tmp_path, ["KD11111"], [42])
    changed = copy.deepcopy(current)
    changed["controls_sha256"] = "changed"
    with pytest.raises(ValueError, match="evidence"):
        reconcile_registry(current, changed)


def test_retry_resume_completion_and_preservation(tmp_path):
    cfg = make_config("KD00010", registry(), 7)
    attempts = []

    def interrupted(config, path, **kwargs):
        attempts.append(path)
        (path / "resume.pt").write_bytes(b"partial")
        raise RuntimeError("interrupted")

    def finish(config, path, *, device, resume):
        assert resume and path == attempts[-1]
        weights = path / "weights.pt"
        weights.write_bytes(b"selected")
        exp = config["experiment"]
        write_json(
            path / "result.json",
            {
                "status": "completed",
                "experiment_id": exp["id"],
                "seed": exp["seed"],
                "run_id": exp["run_id"],
                "weights_sha256": file_sha(weights),
            },
        )

    for retry in (False, True):
        with pytest.raises(RuntimeError, match="interrupted"):
            runner.run_one(tmp_path, cfg, "cpu", False, retry, interrupted)
    assert attempts[0] != attempts[1] and (attempts[0] / "resume.pt").exists()
    last = runner.run_one(tmp_path, cfg, "cpu", True, False, finish)
    assert runner.run_one(tmp_path, cfg, "cpu", False, True, interrupted) == last
    assert read_json(last / "status.json")["status"] == "complete"
    (last / "weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Invalid completed"):
        runner.run_one(tmp_path, cfg, "cpu", False, False, finish)
