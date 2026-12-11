"""Verify B0's full-fine-tuning package and recompute its scores from saved predictions."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

from verify_phase1_baseline import ROOT, check_scores, holdout

LOCK = ROOT / "bird_baseline/B0.lock.json"
BOXES = Path(
    "bird_baseline/v2-object-centric/evaluation-v0-supplement/predictions.json"
)
FROZEN = Path("bird_baseline/v2-object-centric/supplement-v0/manifest-with-v0.jsonl")


def same(actual, expected, name):
    if actual != expected:
        raise ValueError(f"B0 mismatch: {name}")


def read(path):
    return json.loads((ROOT / path).read_bytes())


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def check_prediction_scores(rows, labels, field, expected):
    check_scores(rows, labels, field, expected)
    if not isclose(expected["accuracy"], expected["correct"] / len(rows), abs_tol=1e-7):
        raise ValueError(f"B0 accuracy mismatch: {field}")


def verify(path):
    lock = read(path)
    same(lock["id"], "B0", "baseline ID")
    hashes = lock["sha256"]
    for relative, expected in hashes.items():
        same(file_sha256(ROOT / relative), expected, relative)
    archive = lock["source_archive"]
    if archive not in hashes:
        raise ValueError(f"Missing source archive pin: {archive}")
    with ZipFile(ROOT / archive) as sources:
        same(
            sorted(sources.namelist()),
            sorted(lock["source_sha256"]),
            "archived source list",
        )
        for name, expected in lock["source_sha256"].items():
            same(hashlib.sha256(sources.read(name)).hexdigest(), expected, name)

    run, pkg = Path(lock["run"]), Path(lock["model_package"])
    manifest = lock["object_manifest"]
    branch = run / "full-uniform"
    predictions = Path(lock["test_predictions"])
    files = [
        run / "shared.json",
        run / "selected.json",
        branch / "metrics.json",
        branch / "weights.pt",
        branch / "val_predictions.json",
        pkg / "model.json",
        pkg / "weights.pt",
        pkg / "model.torchscript.pt",
        pkg / "frame-pipeline.json",
        predictions,
        predictions.parent / "results.json",
        Path(manifest),
        FROZEN,
        BOXES,
    ]
    for item in files:
        if item.as_posix() not in hashes:
            raise ValueError(f"Missing file pin: {item}")

    model, pipeline = read(pkg / "model.json"), read(pkg / "frame-pipeline.json")
    selected, shared = read(run / "selected.json"), read(run / "shared.json")
    fit = read(branch / "metrics.json")
    evaluation = read(predictions.parent / "results.json")
    same(selected, evaluation["selection"], "test evaluation selection")
    training = lock["training"]
    same(selected["variant"], "full-uniform", "selected variant")
    same(selected["variant"], training["variant"], "recorded variant")
    same(selected["weights"], "full-uniform/weights.pt", "selected checkpoint path")
    for record in (selected, fit, model):
        same(record["manifest_sha256"], hashes[manifest], "training manifest")
        same(
            record["weights_sha256"],
            hashes[(pkg / "weights.pt").as_posix()],
            "packaged weights",
        )
    same(
        hashes[(branch / "weights.pt").as_posix()],
        selected["weights_sha256"],
        "training checkpoint",
    )
    for record in (pipeline, model):
        same(
            record["torchscript_sha256"],
            hashes[(pkg / "model.torchscript.pt").as_posix()],
            "TorchScript",
        )
    same(pipeline["default_detector"], "bird-detect-v0", "default frame detector")
    same(
        pipeline["detector_sha256"],
        hashes[lock["detector"]["weights"]],
        "detector",
    )
    same(model["preprocessing"], lock["preprocessing"], "input preprocessing")
    same(evaluation["classes"], model["classes"], "evaluation class order")
    same(evaluation["box_records_sha256"], hashes[BOXES.as_posix()], "frozen v0 boxes")

    same(fit["selected_epoch"], training["selected_epoch"], "fine-tuning epoch")
    for key in (
        "seed",
        "batch_size",
        "script_sha256",
        "pretrained_sha256",
        "selection_rule",
        "track_train",
    ):
        same(training[key], shared[key], key)
    same(
        shared["script_sha256"],
        lock["source_sha256"]["src/tools/train_phase_experiments.py"],
        "recorded trainer source",
    )
    same(
        selected["validation"], fit["selected_epoch"], "selected validation checkpoint"
    )
    same(shared["selected_probe"], training["selected_probe"], "probe epoch")
    fine_tuning = training["fine_tuning"]
    same(
        fit["learning_rates"],
        fine_tuning["lr_by_module"],
        "full-uniform learning rates",
    )
    same(
        len(fit["learning_rates"]) - 1,
        fine_tuning["backbone_blocks"],
        "trainable blocks",
    )
    same(
        fit["trainable_parameters"],
        fine_tuning["trainable_parameters"],
        "trainable parameters",
    )
    same(len(shared["probe_history"]), training["head"]["epochs"], "head epochs")
    same(len(fit["history"]), fine_tuning["epochs"], "fine-tuning epochs")
    labels = [c["key"] for c in model["classes"]]
    same(
        shared["dataset"]["train"]["per_class_images"],
        dict.fromkeys(labels, 1200),
        "per-species training counts",
    )
    same(len(labels), 21, "number of species")
    epoch = fit["history"][selected["validation"]["epoch"] - 1]
    for key, value in lock["metrics"]["train"].items():
        same(epoch["train"][key], value, f"train {key}")
    for key, value in lock["metrics"]["val"].items():
        same(fit["validation"][key], value, f"validation {key}")

    frozen, counts = holdout(ROOT / manifest)
    same(frozen, holdout(ROOT / FROZEN)[0], "frozen holdout identities and crop hashes")
    for split, sizes in lock["splits"].items():
        same(
            (counts[split, False], counts[split, True]),
            (sizes["cropped"], sizes["fallback"]),
            f"{split} crops/fallbacks",
        )
        for key in ("images", "groups", "observations"):
            same(shared["dataset"][split][key], sizes[key], f"{split} {key}")
    validation = read(branch / "val_predictions.json")
    test = read(predictions)
    for split, rows in (("val", validation), ("test", test)):
        ids = {key for key, value in frozen.items() if value[0] == split}
        same(len(rows), len(ids), f"{split} prediction count")
        same({r["photo_id"] for r in rows}, ids, f"{split} prediction membership")
        for r in rows:
            _, label, _, group, _, _, crop = frozen[r["photo_id"]]
            same(
                (r["true_label"], r["group_id"]),
                (label, group),
                f"{split} prediction identity",
            )
            if split == "val":
                same(r["sha256"], crop, "validation crop hash")
    check_prediction_scores(
        validation, labels, "predicted_label", lock["metrics"]["val"]
    )
    boxes = {r["photo_id"]: r for r in read(BOXES)}
    hits = []
    for r in test:
        source = boxes[r["photo_id"]]
        _, _, _, _, _, raw_sha, crop_sha = frozen[r["photo_id"]]
        same(
            (source["sha256"], source["offline_sha256"]),
            (raw_sha, crop_sha),
            "test input identity",
        )
        detected = bool(source["v0_boxes"])
        same(r["candidate_field"] is not None, detected, "frozen test detection")
        if detected:
            hits.append(r)
    for name, rows, field in (
        ("offline", test, "candidate_offline"),
        ("field", test, "candidate_field"),
        ("detected", hits, "candidate_field"),
    ):
        expected = lock["test"][name]
        check_prediction_scores(rows, labels, field, expected)
        for key in ("images", "correct", "accuracy", "macro_f1"):
            same(
                evaluation["policies"][name]["candidate"][key],
                expected[key],
                f"{name} {key}",
            )
    print(
        f"B0 verified: {len(hashes)} file hashes, {len(validation)} validation photos, {len(test)} test photos, {len(hits)} v0 hits."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK)
    verify(parser.parse_args().lock)
