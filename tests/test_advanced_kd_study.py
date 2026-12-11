import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))

import advanced_kd_report as reporting
import run_advanced_kd as study
from birdcam_factorial_registry import make_config, write_json
from run_ce_backbones import sha


def test_selection_waits_for_all_eight_and_uses_validation():
    runs = [
        {"id": study.identifier(s, a), "selected_epoch": {"macro_f1": 0.7, "loss": 0.5}}
        for s, a in study.CELLS
    ]
    source = {"seed": 42, "manifest_sha256": study.MANIFEST_SHA, "runs": runs[:-1]}
    with pytest.raises(ValueError, match="eight"):
        study.choose(source)
    source["runs"] = list(reversed(runs))
    assert study.choose(source) == runs[0]
    runs[6]["selected_epoch"]["loss"] = 0.3
    assert study.choose(source) == runs[6]
    runs[4]["selected_epoch"]["macro_f1"] = 0.8
    assert study.choose(source) == runs[4]


def test_evaluation_requires_matching_cells_before_opening_test_images(tmp_path):
    selection = {
        "seed": 42,
        "backbone": "convnext_tiny",
        "size": 384,
        "arm": "KD03",
        "manifest_sha256": study.MANIFEST_SHA,
        "activation_checkpointing": True,
    }
    write_json(tmp_path / "selection.json", selection)
    row = {
        "photo_id": 1,
        "group_id": "g",
        "training_label": "sparrow",
        "sha256": "digest",
    }
    keys = ["sparrow"]
    for mask in study.MASKS:
        folder = tmp_path / "runs" / f"{mask}-s42"
        folder.mkdir(parents=True)
        prediction_path = folder / "val_predictions.json"
        write_json(
            prediction_path,
            [{**row, "true_label": "sparrow", "predicted_label": "sparrow"}],
        )
        weights = folder / "weights.pt"
        weights.write_bytes(mask.encode())
        best = {"stage": "linear_probe", "epoch": 1, "macro_f1": 1.0, "loss": 0.1}
        history = [
            dict(best, stage=stage, epoch=i + 1)
            for stage, n in (("linear_probe", 24), ("full-uniform", 6))
            for i in range(n)
        ]
        metrics = dict(
            selection,
            mask=mask,
            status="completed",
            class_order=keys,
            batch_size=32,
            selection_sha256=sha(tmp_path / "selection.json"),
            teacher_cache_sha256="t",
            pretrained_sha256="p",
            source_hashes={"trainer": "s"},
            roster_sha256="r",
            limits={},
            preprocess={},
            patience=5,
            sdd_cache_sha256="sdd" if mask[0] == "1" else None,
            history=history,
            selected_epoch=best,
            elapsed_seconds=12.5,
            weights_sha256=sha(weights),
            val_predictions_sha256=sha(prediction_path),
        )
        base = {
            "baselines": {"B1": {"source_experiment": "KD03"}},
            "study_controls": {},
        }
        metrics["distillation"] = make_config("KD" + mask + "1", base, 42)[
            "distillation"
        ]
        metrics["runtime"] = {
            "device": "4070 SUPER" if mask == "0000" else "4090",
            "dtype": "float32",
            "amp": False,
            "matmul_tf32": False,
            "cudnn_tf32": True,
            "deterministic_algorithms": True,
            "torch": "2.12",
            "torchvision": "0.27",
            "cudnn_version": 91900 if mask == "0000" else 92000,
        }
        write_json(folder / "metrics.json", metrics)

    runs = reporting.validated_runs(tmp_path, selection, [row], keys)
    assert [r["mask"] for r in runs] == list(study.MASKS)
    assert {r["runtime"]["device"] for r in runs} == {"4070 SUPER", "4090"}
    dest = tmp_path / "runs/1111-s42/metrics.json"
    changed = json.loads(dest.read_bytes())
    changed["runtime"]["amp"] = True
    write_json(dest, changed)
    with pytest.raises(ValueError, match="unmatched study inputs"):
        reporting.validated_runs(tmp_path, selection, [row], keys)
    changed["runtime"]["amp"] = False
    changed["distillation"]["sdd"]["enabled"] = False
    write_json(dest, changed)
    with pytest.raises(ValueError, match="distillation objective"):
        reporting.validated_runs(tmp_path, selection, [row], keys)
    changed["distillation"]["sdd"]["enabled"] = True
    changed["sdd_cache_sha256"] = "other"
    write_json(dest, changed)
    with pytest.raises(ValueError, match="regional teacher"):
        reporting.validated_runs(tmp_path, selection, [row], keys)


def test_native_scoring_writes_and_reuses_matched_predictions(tmp_path):
    import numpy as np
    import torch
    from ce_backbone_train import build_model

    torch.set_num_threads(1)
    out = tmp_path / "evaluation"
    out.mkdir()
    selection = {"backbone": "convnext_tiny"}
    write_json(tmp_path / "selection.json", selection)
    directory = tmp_path / "runs/0000-s42"
    directory.mkdir(parents=True)
    weights = directory / "weights.pt"
    torch.save(build_model("convnext_tiny", 2).state_dict(), weights)
    run = {
        "mask": "0000",
        "weights_sha256": sha(weights),
        "metrics_sha256": "unit-fixture",
    }
    rows = [{"photo_id": i, "group_id": str(i), "class_index": i} for i in range(2)]
    args = (tmp_path, out, run, selection, ["zero", "one"], rows)
    result = reporting.score(
        *args, torch.zeros((2, 3, 32, 32), dtype=torch.uint8), torch.device("cpu")
    )
    assert result["n"] == 2
    with np.load(out / "0000.npz") as archive:
        assert archive["photo_id"].tolist() == [0, 1]
        assert archive["logits"].shape == (2, 2)
    assert reporting.score(*args, None, None) == result


def test_resuming_supervisor_reuses_verified_sdd_transfer(tmp_path, monkeypatch):
    import advanced_kd_bundle as bundle

    targets = tmp_path / "train-local.npy"
    targets.write_bytes(b"fixture")
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(bundle, "ROOT", tmp_path)
    monkeypatch.setattr(bundle, "sdd_files", lambda: [(targets, sha(targets))])
    study.publish_sdd(tmp_path)
    receipt = (tmp_path / "sdd-transfer.json").read_bytes()
    study.publish_sdd(tmp_path)
    assert (tmp_path / "sdd-transfer.json").read_bytes() == receipt
    targets.write_bytes(b"different-targets")
    with pytest.raises(ValueError, match="differs"):
        study.publish_sdd(tmp_path)
