"""The fixed test set can be opened only after all twelve selected weights agree."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import run_ce_backbones as study


def populate(root):
    spec = {"class_order": ["a", "b"], "manifest_sha256": "manifest"}
    study.write_json(root / "study.json", spec)
    for backbone, seed, folder in study.cells():
        run = root / folder
        run.mkdir(parents=True)
        (run / "weights.pt").write_bytes(f"{backbone}/{seed}".encode())
        study.write_json(
            run / "metrics.json",
            {
                "class_order": spec["class_order"],
                "study_fingerprint": study.sha(root / "study.json"),
                "seed": seed,
                "backbone": backbone,
                "weights_sha256": study.sha(run / "weights.pt"),
                "selected_epoch": {"stage": "full-uniform", "epoch": 11},
            },
        )
    return spec


def test_freeze_complete_and_immutable(tmp_path):
    spec = populate(tmp_path)
    frozen = study.freeze(tmp_path, spec)
    assert len(frozen["runs"]) == 12
    assert len({(r["backbone"], r["seed"]) for r in frozen["runs"]}) == 12
    assert frozen == study.freeze(tmp_path, spec)
    (tmp_path / "runs/convnext_tiny_seed44/weights.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="hash mismatch"):
        study.freeze(tmp_path, spec)
    assert json.loads((tmp_path / "selection.json").read_bytes()) == frozen


def test_missing_or_incompatible_member_blocks_test(tmp_path):
    spec = populate(tmp_path)
    path = tmp_path / "runs/efficientnet_b2_seed43/metrics.json"
    record = study.read(path)
    study.write_json(path, dict(record, study_fingerprint="wrong"))
    with pytest.raises(ValueError, match="different study"):
        study.freeze(tmp_path, spec)
    path.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        study.freeze(tmp_path, spec)
    assert not (tmp_path / "selection.json").exists()


def test_extending_reuses_twelve_original_checkpoints_and_requires_three_b3_runs(
    tmp_path,
):
    base = populate(tmp_path)
    base_sha = study.sha(tmp_path / "study.json")
    extended = dict(base, base_study_sha256=base_sha, backbones=list(study.EXPANDED))
    study.write_json(tmp_path / study.EXTENSION, extended)
    assert len(study.status(tmp_path)["runs"]) == 15
    extended_sha = study.sha(tmp_path / study.EXTENSION)
    for seed in study.SEEDS:
        with pytest.raises(ValueError, match="incomplete"):
            study.freeze(tmp_path, extended)
        folder = tmp_path / f"runs/efficientnet_b3_seed{seed}"
        folder.mkdir()
        (folder / "weights.pt").write_bytes(f"B3/{seed}".encode())
        study.write_json(
            folder / "metrics.json",
            {
                "backbone": study.B3,
                "seed": seed,
                "class_order": extended["class_order"],
                "study_fingerprint": extended_sha,
                "weights_sha256": study.sha(folder / "weights.pt"),
                "selected_epoch": {"stage": "full-uniform", "epoch": 6},
            },
        )
    frozen = study.freeze(tmp_path, extended)
    assert len(frozen["runs"]) == 15
    assert frozen["study_file"] == study.EXTENSION
    assert frozen["selection_file"] == "selection-15.json"
    for entry in frozen["runs"]:
        assert entry["study_fingerprint"] == (
            extended_sha if entry["backbone"] == study.B3 else base_sha
        )
    assert study.sha(tmp_path / "study.json") == base_sha
