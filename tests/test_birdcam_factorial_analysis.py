import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from analyze_birdcam_factorial import (
    IDS,
    analyze,
    designs,
    historical_references,
    legacy_postselection,
    load_runs,
    metric_tables,
)
from birdcam_factorial_registry import fingerprint
from evaluate_birdcam_factorial import class_scores, evaluate_student, score_logits


def record(eid, seed=42, protocol="a" * 64):
    identity = {"code": protocol, "study_controls": {"manifest_sha256": "b" * 64}}
    s, c, l, e, b = (2 * int(bit) - 1 for bit in eid[2:])
    # Independent main, pair, higher-order terms; seed-specific S effect.
    acc = (
        0.4
        + 0.02 * s
        + seed * 0.0001 * s
        + 0.025 * s * c
        + 0.01 * l * e * b
        + 0.015 * s * c * l * e * b
    )
    roster = [str(i) for i in range(50)]
    scores = {
        "n": 9,
        "class_order": roster,
        "membership_sha256": "f" * 64,
        "macro_f1": acc,
        "accuracy": acc,
    }
    return {
        "status": "completed",
        "experiment_id": eid,
        "run_id": f"{eid}_seed{seed}",
        "seed": seed,
        "protocol_sha256": fingerprint(identity),
        "protocol": identity,
        "sdd_cache_sha256": "7" * 64 if eid[2] == "1" else None,
        "baseline": {
            "selector": "B" + eid[-1],
            "mode": "training_recipe",
            "status": "frozen",
            "source_experiment": "KD00" if eid[-1] == "0" else "KD02",
        },
        "manifest_sha256": "b" * 64,
        "initialization_sha256": f"{seed:064x}",
        "class_order": roster,
        "weights": "weights.pt",
        "weights_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
        "metrics": {"val": scores, "test": scores},
        "resources": {"peak_vram_bytes": None},
    }


def test_all_contrasts_and_pairing():
    runs = [record(e, seed) for seed in (41, 43) for e in IDS]
    _, effects = metric_tables(runs)
    table = {
        (r["family"], r["scope"], r["term"]): r
        for r in effects
        if r["split"] == "val"
        and r["metric"] == "macro_f1"
        and r["statistic"] == "summary"
    }
    totals = {k: v for k, v in table.items() if k[:2] == ("factorial_effect", "all")}
    assert len(totals) == 31
    assert len([r for r in designs() if r[:2] == ("factorial_effect", "B0")]) == 15
    s = totals["factorial_effect", "all", "S"]
    assert s["mean"] == pytest.approx(0.0484)
    assert s["sample_sd"] == pytest.approx(np.std([0.0482, 0.0486], ddof=1))
    assert totals["factorial_effect", "all", "S*C"]["mean"] == pytest.approx(0.05)
    assert totals["factorial_effect", "all", "L*E*B"]["mean"] == pytest.approx(0.02)
    assert totals["factorial_effect", "all", "S*C*L*E*B"]["mean"] == pytest.approx(0.03)
    assert table["factorial_effect", "B0", "S*C*L*E"]["mean"] == pytest.approx(-0.03)
    gain0 = table["within_baseline_gain", "B0", "KD11110 - KD00000"]["mean"]
    gain1 = table["within_baseline_gain", "B1", "KD11111 - KD00001"]["mean"]
    assert table["difference_in_gains", "all", "1111"]["mean"] == pytest.approx(
        gain1 - gain0
    )
    assert s["n_seeds"] == 2


def test_epoch_diagnostics_export_without_collapsing_unequal_training_lengths():
    run = record("KD00000")
    run["history"] = [
        {
            "stage": "linear_probe",
            "epoch": 1,
            "optimizer_batches": {"ctkd_temperature": None, "ce_loss": 0.8},
            "elapsed_seconds": 1.2,
            "peak_vram_bytes": None,
            "trainable_parameters": 30,
            "train": {"accuracy": 0.5},
            "validation": {"accuracy": 0.75},
        },
    ]
    metrics, _ = metric_tables([run])
    rows = {
        r["metric"]: r
        for r in metrics
        if r["statistic"] == "epoch" and r["split"] == "optimizer_batches"
    }
    assert rows["ctkd_temperature"]["value"] is None
    assert (
        rows["ce_loss"]["value"] == 0.8 and rows["ce_loss"]["stage"] == "linear_probe"
    )
    assert all(
        r["statistic"] == "epoch" for r in metrics if r["metric"] == "ctkd_temperature"
    )


def test_incomplete_seeds_cannot_be_pooled_to_fill_a_missing_cell():
    runs = [record(e, i + 100) for i in range(2) for e in IDS if i != int(e[-1])]
    _, effects = metric_tables(runs)
    all_seeds = [r for r in effects if r["scope"] == "all" and r["term"] == "S"]
    for row in all_seeds:
        if row["statistic"] == "summary":
            assert row["mean"] is None and row["n_seeds"] == 0
        else:
            assert len(row["missing_cells"].split()) == 16
    within = [
        r
        for r in effects
        if r["scope"] == "B1" and r["term"] == "S" and r["statistic"] == "summary"
    ]
    assert all(r["seeds"] == "100" and r["sample_sd"] is None for r in within)


def save(study, run, attempt=1):
    dest = study / "runs" / run["run_id"] / f"attempt-{attempt:03d}"
    dest.mkdir(parents=True)
    (dest / "weights.pt").write_bytes(b"checkpoint")
    (dest / "result.json").write_text(json.dumps(run), encoding="utf8")


def test_regenerating_tables_is_stable_and_rejects_ambiguous_completions(tmp_path):
    run = record("KD00000")
    save(tmp_path, run)
    dest = tmp_path / "analysis"
    assert analyze(tmp_path, dest) == 1
    original = {f.name: f.read_bytes() for f in dest.iterdir()}
    assert analyze(tmp_path, dest) == 1
    assert original == {f.name: f.read_bytes() for f in dest.iterdir()}
    save(tmp_path, run, attempt=2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_runs(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("initialization_sha256", "d" * 64, "initialization"),
        ("manifest_sha256", "d" * 64, "Dataset"),
        ("weights_sha256", "d" * 64, "integrity"),
    ],
)
def test_comparability_and_integrity(tmp_path, field, value, error):
    save(tmp_path, record("KD00000"))
    other = record("KD11111")
    other[field] = value
    save(tmp_path, other)
    with pytest.raises(ValueError, match=error):
        load_runs(tmp_path)


def test_no_cross_dataset_or_factorial_use_of_historical_references():
    r = record("KD00001")
    ref = {"status": "complete", "validation": {"accuracy": 0.7, "macro_f1": 0.69}}
    baseline = {
        "candidates": {"KD01": ref, "KD03": ref},
        "baselines": {"B1": {"source_experiment": "KD02"}},
        "controls": {
            "seed": 42,
            "manifest_sha256": "d" * 64,
            "class_order": r["class_order"],
        },
    }
    metrics, effects = [], []
    historical_references(baseline, [r], metrics, effects)
    assert not effects
    assert {row["experiment_id"] for row in metrics} == {"KD01", "KD03"}
    baseline["controls"]["manifest_sha256"] = r["manifest_sha256"]
    historical_references(baseline, [r], [], effects)
    assert {row["family"] for row in effects} == {"historical_reference_difference"}
    assert len(effects) == 4


def test_spatial_cache_and_baseline_cannot_drift(tmp_path):
    first, second = record("KD10001"), record("KD11111")
    save(tmp_path, first)
    second["sdd_cache_sha256"] = "8" * 64
    save(tmp_path, second)
    with pytest.raises(ValueError, match="regional teacher cache"):
        load_runs(tmp_path)
    registry = {"baselines": {"B1": {"source_experiment": "KD03"}}}
    with pytest.raises(ValueError, match="registry"):
        load_runs(tmp_path, registry)


def test_historical_test_metrics_require_frozen_matching_validation_selection(tmp_path):
    controls = {
        "class_order": ["bird"],
        "run_fingerprint": "a" * 64,
        "manifest_sha256": "b" * 64,
    }
    baseline = {
        "source_directory": str(tmp_path),
        "controls": controls,
        "baselines": {"B1": {"source_experiment": "KD01", "status": "pending"}},
        "candidates": {"KD01": {"weights_sha256": "d" * 64}},
    }
    folder = tmp_path / "postselection"
    folder.mkdir()
    path = folder / "metrics.json"
    path.write_text("this must never be inspected while the selection is open")
    assert not legacy_postselection(baseline)
    baseline["baselines"]["B1"]["status"] = "frozen"
    rows = {"KD01": {"test": {"accuracy": 0.8}}}
    path.write_text(json.dumps({**controls, "arms": rows}))
    selection = {
        **controls,
        "validation_selected_kd": "KD01",
        "candidates": [{"variant": "KD01", "weights_sha256": "d" * 64}],
    }
    (tmp_path / "selected.json").write_text(json.dumps(selection))
    assert legacy_postselection(baseline) == rows
    baseline["candidates"]["KD01"]["weights_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="checkpoint selection"):
        legacy_postselection(baseline)


def test_per_class_and_strict_detector_miss_column():
    keys = ["a", "b", "c"]
    scores = score_logits(np.array([[4, 0, 0], [4, 0, 0], [0, 4, 0]]), [0, 1, 1], keys)
    assert scores["class_order"] == keys
    assert scores["macro_precision"] == pytest.approx(0.75)
    assert scores["macro_recall"] == pytest.approx(0.75)
    assert scores["weighted_f1"] == scores["worst_class_f1"] == pytest.approx(2 / 3)
    assert (
        scores["per_class"][2]["f1"] is None and scores["nll"] > 0 and scores["ece"] > 0
    )
    strict = class_scores([[0, 0, 0, 2], [0, 1, 0, 1], [0, 0, 0, 0]], keys)
    assert strict["weighted_f1"] == pytest.approx(1 / 3)
    assert strict["worst_class_f1"] == 0


def test_postselection_writes_aligned_outputs_and_counts_detector_misses(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    import evaluate_expanded_kd
    import expanded_field_inputs

    keys = ["a", "b", "c"]
    rows, pixels, labels = {}, {}, {}
    for split, n in (("train", 6), ("val", 6), ("test", 6)):
        rows[split] = [
            {
                "photo_id": f"{split}-{i}",
                "group_id": f"group-{split}-{i}",
                "sha256": hashlib.sha256(f"{split}-{i}".encode()).hexdigest(),
                "class_index": i % 3,
                "training_label": keys[i % 3],
            }
            for i in range(n)
        ]
        labels[split] = torch.arange(n) % 3
        pixels[split] = torch.randint(
            0,
            255,
            (n, 3, 8, 8),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(10 + len(rows)),
        )
    # The real detector and external files are replaced by known tiny inputs.
    monkeypatch.setattr(
        evaluate_expanded_kd,
        "external_examples",
        lambda *args: (
            [
                dict(r, photo_id="external-" + str(i))
                for i, r in enumerate(rows["val"][:3])
            ],
            pixels["val"][:3],
            {"eligible": 3},
        ),
    )
    monkeypatch.setattr(
        expanded_field_inputs,
        "field_crops",
        lambda *args: (
            pixels["test"][:4],
            rows["test"][:4],
            {"boxes_sha256": "e" * 64},
        ),
    )
    model = torch.nn.Module()
    model.features = torch.nn.Sequential(torch.nn.Conv2d(3, 6, 1), torch.nn.Softplus())
    model.classifier = torch.nn.Linear(6, len(keys))
    scores = evaluate_student(
        model, rows, pixels, labels, keys, tmp_path, tmp_path, torch.device("cpu")
    )
    assert {k: v["n"] for k, v in scores.items()} == {
        "val": 6,
        "test": 6,
        "external": 3,
        "field_detected": 4,
        "field_strict": 6,
    }
    assert scores["field_strict"]["misses"] == 2
    assert scores["field_strict"]["correct"] == scores["field_detected"]["correct"]
    assert (
        scores["field_strict"]["nll"] is None and scores["field_strict"]["ece"] is None
    )
    for split in ("val", "test", "external", "field_detected"):
        with np.load(tmp_path / "evaluation" / (split + ".npz")) as archived:
            replay = score_logits(archived["logits"], archived["labels"], keys)
            assert replay["confusion"] == scores[split]["confusion"]
            assert replay["nll"] == scores[split]["nll"]
            assert archived["class_order"].tolist() == keys
    assert not json.loads((tmp_path / "evaluation/inputs.json").read_bytes())[
        "unavailable_splits"
    ]
