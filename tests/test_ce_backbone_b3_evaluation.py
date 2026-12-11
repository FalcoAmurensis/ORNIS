"""The B3 extension keeps the original 12 checkpoints and adds three before test access."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_analysis as audit


def test_extension_refuses_original_selection_before_manifest_or_pixels(tmp_path):
    (tmp_path / "study-15.json").write_text("{}")
    original = {
        "runs": [
            {"seed": seed, "backbone": arch}
            for arch in audit.BACKBONES
            for seed in audit.SEEDS
        ]
    }
    with pytest.raises(ValueError, match="15 cells"):
        audit._check_inputs(tmp_path, tmp_path / "absent.jsonl", original)


def test_extension_checks_origin_of_each_frozen_checkpoint(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value), encoding="utf8")
        return audit._sha(path)

    keys = [f"bird{i}" for i in range(50)]
    manifest = tmp_path / "fixture-manifest.jsonl"
    with manifest.open("w", encoding="utf8") as stream:
        for i in range(4451):
            stream.write(
                json.dumps(
                    {
                        "split": "test",
                        "group_id": f"g{i % 3248}",
                        "class_index": i % 50,
                        "training_label": keys[i % 50],
                        "crop_status": audit.SLICES[i % 3],
                        "photo_id": i,
                    }
                )
                + "\n"
            )
    base = write("study.json", {"training": "original"})
    spec = {
        "manifest_sha256": audit._sha(manifest),
        "class_order": keys,
        "seeds": list(audit.SEEDS),
        "base_study_sha256": base,
        "backbones": list(audit.EXTENDED_BACKBONES),
    }
    ext = write("study-15.json", spec)
    frozen = {
        **spec,
        "study_file": "study-15.json",
        "selection_file": "selection-15.json",
        "study_sha256": ext,
        "runs": [],
    }
    for arch in audit.EXTENDED_BACKBONES:
        for seed in audit.SEEDS:
            folder = f"{arch}-s{seed}"
            (tmp_path / folder).mkdir()
            origin = ext if arch == "efficientnet_b3" else base
            weights = write(f"{folder}/weights.pt", folder)
            entry = {
                "backbone": arch,
                "seed": seed,
                "selected_epoch": {"epoch": 2},
                "weights_sha256": weights,
                "study_fingerprint": origin,
            }
            metrics = write(
                f"{folder}/metrics.json",
                {**entry, "class_order": keys, "status": "completed"},
            )
            frozen["runs"].append(
                {**entry, "metrics_sha256": metrics, "run_dir": folder}
            )
    write("selection-15.json", frozen)
    cells, rows, _ = audit._check_inputs(tmp_path, manifest, frozen)
    assert len(cells) == 15 and len(rows) == 4451
    new_cell = next(r for r in frozen["runs"] if r["backbone"] == "efficientnet_b3")
    new_cell["study_fingerprint"] = base
    write("selection-15.json", frozen)
    with pytest.raises(ValueError, match="wrong study"):
        audit._check_inputs(tmp_path, manifest, frozen)


def test_b3_not_swapped_with_convnext_in_stats_and_figures(tmp_path):
    backbones = audit.EXTENDED_BACKBONES
    labels = np.array([0, 0, 1, 1])
    groups = ["g1", "g1", "g2", "g3"]
    guesses = np.tile(labels, (len(backbones), 3, 1))
    guesses[0, :, 0] = 1
    guesses[-1, :, 1] = 1
    metric = {"n": 4, "correct": 3, "accuracy": 0.75, "macro_f1": 0.7}
    panels = {k: metric for k in ("offline", "field_detected", "field_strict")}
    panels["crops"] = {k: metric for k in audit.SLICES}
    runs = {(b, s): panels for b in backbones for s in audit.SEEDS}
    contrasts, scores = audit._summarize(
        runs, guesses, labels, ["a", "b"], groups, backbones
    )
    assert tuple(scores) == backbones
    assert tuple(contrasts) == backbones[1:]
    assert contrasts["efficientnet_b3"]["mean_delta_pp"] == 25
    assert contrasts["convnext_tiny"]["mean_delta_pp"] == 0
    point = {"accuracy": 0.75, "loss": 0.6, "macro_f1": 0.7}
    history = [
        {"stage": stage, "epoch": i, "train": point, "validation": point}
        for stage in ("linear_probe", "full-uniform")
        for i in (1, 2)
    ]
    audit._plots(tmp_path, {cell: {"history": history} for cell in runs}, contrasts)
    report = audit._report(
        {
            "scores": scores,
            "comparisons": contrasts,
            "training": [],
            "field_detector": {"detected": 3, "misses": 1},
            "test_photos": 4,
            "test_groups": 3,
        }
    )
    assert "EfficientNet-B3" in report and "ConvNeXt-Tiny" in report
    assert (
        "| 입력 | 사진 수 | MobileNetV2 | EfficientNet-B0 | EfficientNet-B2 | EfficientNet-B3 | ConvNeXt-Tiny |"
        in report
    )
    for name in ("curves.png", "paired-top1.png"):
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
