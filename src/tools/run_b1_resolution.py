"""Run and resume the eight seed-42 ConvNeXt-Tiny study cells and publish the review."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from run_ce_backbones import ROOT, assert_or_write, read, sha, write_json

STUDY = ROOT / "bird_baseline/experiments/b1-kd-resolution-factorial"
ARCHIVE = STUDY.parent / "expansion-50-ce-backbones"
MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
MANIFEST_SHA = "03540ab9b01f9e2efc2c404facd33e0cd4b27add3f48e9963dba8d127599c5b7"
ROSTER = ROOT / "configs/species-50.json"
SEED = 42
ARMS = ("KD00", "KD01", "KD02", "KD03")
SIZES = (224, 384)
CELLS = [(size, arm) for size in SIZES for arm in ARMS]
DEFAULT_SCRATCH = Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50"


def identifier(size, arm):
    return f"B1-{size}-{arm}-s42"


def definition():
    if sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("50-species manifest differs from the CE control")
    return {
        "schema_version": 1,
        "seed": SEED,
        "backbone": "convnext_tiny",
        "manifest_sha256": MANIFEST_SHA,
        "taxonomy_sha256": sha(ROSTER),
        "class_order": [c["key"] for c in read(ROSTER)["classes"]],
        "cells": [
            {
                "id": identifier(size, arm),
                "size": size,
                "arm": arm,
                "logit": arm in ("KD01", "KD03"),
                "relation": arm in ("KD02", "KD03"),
            }
            for size, arm in CELLS
        ],
        "reference": "birdtrace",
        "teacher_size": 384,
        "batch": 32,
        "temperature": 2,
        "logit_coefficient": 0.5,
        "relation_coefficient": 10,
        "probe_epochs": 24,
        "finetune_max_epochs": 30,
        "patience": 5,
        "selection": ["validation macro_f1 descending", "validation CE ascending"],
        "primary": "offline test Top-1 paired by photo_id",
        "bootstrap": {"unit": "capture group", "draws": 10000, "seed": 42},
    }


ORIGINAL_SELECTION_SHA = (
    "de3a62601af30b40da9edb0eaa1343be2aaeb1d676f5d5a4d9f1f44cc2cea3dc"
)


def freeze(study, *, cell_id=None):
    from math import isclose, isfinite

    from run_b2_distillation import PINNED_CACHE, PINNED_CALIBRATION

    spec = read(study / "study.json")
    if spec != definition():
        raise ValueError("Registered study differs from current inputs")
    archive_lock = ARCHIVE / "selection-15.json"
    if sha(archive_lock) != ORIGINAL_SELECTION_SHA:
        raise ValueError("Original B1 selection changed")
    (baseline,) = (
        r
        for r in read(archive_lock)["runs"]
        if (r["backbone"], r["seed"]) == ("convnext_tiny", SEED)
    )
    original = read(ARCHIVE / baseline["run_dir"] / "metrics.json")
    replay_path = study / "archive-parity.json"
    replay = read(replay_path)
    replay_expected = {
        "status": "passed",
        "source": "archived",
        "size": 224,
        "arm": "KD00",
        "seed": SEED,
        "validation_photos_replayed": 4455,
        "matched_predictions": 4455,
        "test_photos_decoded": 0,
        "run_dir": (ARCHIVE / baseline["run_dir"]).relative_to(ROOT).as_posix(),
        "selection_sha256": ORIGINAL_SELECTION_SHA,
        "weights_sha256": baseline["weights_sha256"],
        "metrics_sha256": baseline["metrics_sha256"],
        "val_predictions_sha256": original["val_predictions_sha256"],
    }
    if (
        any(replay.get(key) != value for key, value in replay_expected.items())
        or replay["validation_macro_f1"] != original["selected_epoch"]["macro_f1"]
        or not isclose(
            replay["validation_ce"],
            original["selected_epoch"]["loss"],
            rel_tol=1e-5,
            abs_tol=2e-6,
        )
    ):
        raise ValueError("Invalid original B1 validation replay")
    smoke_path = study / "smoke" / (identifier(384, "KD03") + ".json")
    smoke = read(smoke_path)
    smoke_expected = {
        "status": "passed",
        "device": "cuda",
        "size": 384,
        "arm": "KD03",
        "seed": SEED,
        "cell": identifier(384, "KD03"),
        "manifest_sha256": MANIFEST_SHA,
        "teacher_cache_sha256": PINNED_CACHE,
        "batch_size": spec["batch"],
    }
    mode = smoke.get("activation_checkpointing")
    smoke_objective = smoke.get("objectives", {})
    if (
        any(smoke.get(k) != v for k, v in smoke_expected.items())
        or type(mode) is not bool
        or len(set(smoke["photo_ids"])) != spec["batch"]
        or len(smoke["photo_ids"]) != spec["batch"]
        or len(smoke["flipped"]) != spec["batch"]
        or any(type(f) is not bool for f in smoke["flipped"])
        or smoke_objective.get("samples") != spec["batch"]
        or smoke_objective.get("optimizer_steps") != 1
        or not isfinite(smoke_objective.get("total", float("nan")))
        or (
            mode
            and (smoke.get("checkpoint_gradient_parity") or {}).get(
                "verified_parameter_tensors", 0
            )
            <= 0
        )
    ):
        raise ValueError("Invalid B1 native-384 KD03 smoke receipt")
    native_policy = read(ARCHIVE / "study-15.json")["preprocess"]
    validation_members = None
    records = []
    if cell_id is not None and cell_id not in {
        identifier(size, arm) for size, arm in CELLS
    }:
        raise ValueError(f"Unknown B1 study cell: {cell_id}")
    for size, arm in CELLS:
        cell = identifier(size, arm)
        archived = (size, arm) == (224, "KD00")
        if cell_id is not None and cell != cell_id and not archived:
            continue
        folder = ARCHIVE / baseline["run_dir"] if archived else study / "runs" / cell
        weights, metrics = folder / "weights.pt", folder / "metrics.json"
        report = read(metrics)
        weights_sha, metrics_sha = sha(weights), sha(metrics)
        if (
            report["status"] != "completed"
            or report["weights_sha256"] != weights_sha
            or report["seed"] != SEED
            or report["class_order"] != spec["class_order"]
            or report["backbone"] != spec["backbone"]
            or report["val_predictions_sha256"] != sha(folder / "val_predictions.json")
        ):
            raise ValueError(f"Invalid selection evidence for {cell}")
        if archived:
            if (weights_sha, metrics_sha) != (
                baseline["weights_sha256"],
                baseline["metrics_sha256"],
            ):
                raise ValueError("B1 CE control differs from its original selection")
        elif report["arm"] != arm or report["size"] != size:
            raise ValueError(f"Checkpoint assigned to wrong cell: {cell}")
        if not archived:
            expected = {
                "cell": cell,
                "manifest_sha256": MANIFEST_SHA,
                "roster_sha256": spec["taxonomy_sha256"],
                "pretrained_sha256": original["pretrained_sha256"],
                "rows_sha256": original["rows_sha256"],
                "batch_size": spec["batch"],
                "probe_epochs": spec["probe_epochs"],
                "ft_epochs": spec["finetune_max_epochs"],
                "patience": spec["patience"],
                "activation_checkpointing": (size == 384 and mode),
                "preprocess": dict(native_policy, size=size),
                "calibration_sha256": PINNED_CALIBRATION,
                "teacher_cache_sha256": PINNED_CACHE,
                "coefficients": {
                    "temperature": spec["temperature"],
                    "alpha": spec["logit_coefficient"]
                    if arm in ("KD01", "KD03")
                    else 0,
                    "beta": spec["relation_coefficient"]
                    if arm in ("KD02", "KD03")
                    else 0,
                },
            }
            mismatches = [k for k, v in expected.items() if report.get(k) != v]
            if mismatches:
                raise ValueError(
                    f"Unregistered B1 training recipe for {cell}: {mismatches}"
                )
        val_predictions = read(folder / "val_predictions.json")
        members = [
            (r["photo_id"], r["group_id"], r["sha256"], r["true_label"])
            for r in val_predictions
        ]
        if archived:
            validation_members = members
        if (
            len(members) != 4455
            or len({r[0] for r in members}) != len(members)
            or members != validation_members
            or any(
                r["predicted_label"] not in spec["class_order"] for r in val_predictions
            )
        ):
            raise ValueError(
                f"Validation photo membership or predictions differ for {cell}"
            )
        history = report["history"]
        ft_count = report["stopped_epoch"]
        epochs = [("linear_probe", i + 1) for i in range(spec["probe_epochs"])] + [
            ("full-uniform", i + 1) for i in range(ft_count)
        ]
        if (
            not 1 <= ft_count <= spec["finetune_max_epochs"]
            or [(e["stage"], e["epoch"]) for e in history] != epochs
            or any(
                not (isfinite(e["macro_f1"]) and isfinite(e["loss"])) for e in history
            )
        ):
            raise ValueError(f"Incomplete validation epoch history for {cell}")
        highest_f1, stale = -float("inf"), 0
        for record in history[spec["probe_epochs"] :]:
            if stale >= spec["patience"]:
                raise ValueError(f"Continued beyond validation patience for {cell}")
            f1 = record["macro_f1"]
            stale = 0 if f1 > highest_f1 else stale + 1
            highest_f1 = max(highest_f1, f1)
        reason = "patience" if stale == spec["patience"] else "epoch_limit"
        if report["stop_reason"] != reason or (
            reason == "epoch_limit" and ft_count != spec["finetune_max_epochs"]
        ):
            raise ValueError(f"Incomplete validation stopping condition for {cell}")
        best = report["selected_epoch"]
        top = max(history, key=lambda e: (e["macro_f1"], -e["loss"]))
        validation = report["validation"]
        if (
            any(best[k] != top[k] for k in ("stage", "epoch", "macro_f1", "loss"))
            or validation["images"] != len(members)
            or validation["macro_f1"] != top["macro_f1"]
            or not isclose(validation["loss"], top["loss"], rel_tol=1e-5, abs_tol=2e-6)
        ):
            raise ValueError(f"{cell} did not select the best validation checkpoint")
        records.append(
            {
                "id": cell,
                "arm": arm,
                "size": size,
                "seed": SEED,
                "selected_epoch": best,
                "weights_path": weights.relative_to(ROOT).as_posix(),
                "weights_sha256": weights_sha,
                "metrics_path": metrics.relative_to(ROOT).as_posix(),
                "metrics_sha256": metrics_sha,
            }
        )
    if cell_id is not None:
        from filelock import FileLock

        entry = next(r for r in records if r["id"] == cell_id)
        folder = study / "evaluation/rolling" / cell_id
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(str(folder / ".selection.lock")):
            assert_or_write(
                folder / "selection.json",
                {
                    "schema_version": 1,
                    "manifest_sha256": MANIFEST_SHA,
                    "study_sha256": sha(study / "study.json"),
                    "entry": entry,
                },
            )
        return entry
    for entry in records:
        early = study / "evaluation/rolling" / entry["id"] / "selection.json"
        if early.exists() and read(early)["entry"] != entry:
            raise ValueError(
                f"Selection differs from the checkpoint already evaluated for {entry['id']}"
            )
    assert_or_write(
        study / "selection.json",
        {
            "schema_version": 1,
            "manifest_sha256": MANIFEST_SHA,
            "seed": SEED,
            "study_sha256": sha(study / "study.json"),
            "class_order": spec["class_order"],
            "runs": records,
        },
    )
    assert_or_write(
        study / "selection-verification.json",
        {
            "schema_version": 1,
            "selection_sha256": sha(study / "selection.json"),
            "archive_parity_sha256": sha(replay_path),
            "smoke_sha256": sha(smoke_path),
        },
    )


def progress(study, stage, **details):
    record = dict(
        stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details
    )
    write_json(study / "progress.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def teacher_runtime():
    libs = ROOT / "workspace/models/birdtrace-fastvit-ma36"
    cuda = Path(
        os.environ.get(
            "BIRDCAM_CUDA_LIBS",
            "/home/thkim0/vpython/lib/python3.10/site-packages/nvidia",
        )
    )
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(
            str(libs / p) for p in ("ort-cu13-py312", "kd-graph-py312")
        ),
    )
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(
            None,
            (
                str(cuda / "cu13/lib"),
                str(cuda / "cudnn/lib"),
                "/usr/lib/wsl/lib",
                env.get("LD_LIBRARY_PATH"),
            ),
        )
    )
    return os.environ.get("BIRDCAM_TEACHER_PYTHON", "/usr/bin/python3"), env


def run(args):
    from filelock import FileLock

    study = args.study.resolve()
    study.mkdir(parents=True, exist_ok=True)
    with FileLock(str(study / ".runner.lock"), timeout=0):
        spec = definition()
        assert_or_write(study / "study.json", spec)
        train_options = [
            "--study",
            str(study),
            "--scratch",
            str(args.scratch),
            "--device",
            "cuda",
        ]

        def invoke(stage, script, options, teacher=False):
            python, env = (
                teacher_runtime() if teacher else (sys.executable, os.environ.copy())
            )
            cmd = [python, "-Bu", str(ROOT / "src/tools" / script), *options]
            log_path = study / "execution.log"
            for attempt in range(1, 4):
                progress(study, stage, command=cmd, attempt=attempt)
                with log_path.open("a", encoding="utf8", buffering=1) as log:
                    print(f"\n{datetime.now(timezone.utc).isoformat()} {cmd}", file=log, flush=True)
                    start = log.tell()
                    result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                                            stderr=subprocess.STDOUT, check=False)
                if result.returncode == 0:
                    return
                cell = stage.removeprefix("train-")
                folder = study / "runs" / cell
                with log_path.open("rb") as raw:
                    raw.seek(max(start, log_path.stat().st_size - 8192))
                    lost_device = b"CUDA error: unknown error" in raw.read()
                if (not stage.startswith("train-B1-") or not lost_device or attempt == 3
                        or not (folder / "resume.pt").exists()):
                    progress(study, "failed", task=stage, exit_code=result.returncode)
                    raise subprocess.CalledProcessError(result.returncode, cmd)
                last = read(folder / "progress.json")
                with (study / "recoveries.jsonl").open("a", encoding="utf8") as incidents:
                    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "cell": cell,
                                      "error": "CUDA error: unknown error", "resume_stage": last["stage"],
                                      "resume_epoch": last["epoch"], "next_attempt": attempt + 1}), file=incidents)

        def train_cmd(action, size, arm, extra=()):
            invoke(
                f"{action}-{identifier(size, arm)}",
                "b1_resolution_train.py",
                [action, "--size", str(size), "--arm", arm, *train_options, *extra],
            )

        if args.action in ("run", "train"):
            train_cmd("train", 224, "KD00")
            receipt = study / "smoke" / f"{identifier(384, 'KD03')}.json"
            if not receipt.exists() or (
                args.checkpoint_384 and not read(receipt)["activation_checkpointing"]
            ):
                train_cmd(
                    "smoke",
                    384,
                    "KD03",
                    ["--activation-checkpointing"] if args.checkpoint_384 else [],
                )
            smoke = read(receipt)
            if args.action == "run":
                # Roll each selected checkpoint into the interim review without occupying the training GPU.
                workers = [
                    [
                        "b1_resolution_queue.py",
                        mode,
                        "--study",
                        str(study),
                        "--scratch",
                        str(args.scratch),
                        "--threads",
                        str(threads),
                    ]
                    for mode, threads in (("offline", 4), ("full", 2))
                ]
                workers.append(
                    ["b1_resolution_report.py", "--study", str(study), "--watch"]
                )
                with (study / "publication.log").open("a", encoding="utf8") as log:
                    for script, *options in workers:
                        subprocess.Popen(
                            [
                                sys.executable,
                                "-Bu",
                                str(ROOT / "src/tools" / script),
                                *options,
                            ],
                            cwd=ROOT,
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
            for size, arm in CELLS[1:]:
                extra = (
                    ["--activation-checkpointing"]
                    if size == 384 and smoke["activation_checkpointing"]
                    else []
                )
                train_cmd("train", size, arm, extra)
        freeze(study)
        if args.action in ("run", "finish"):
            ev = ["--root", str(study)]
            invoke(
                "teacher-features",
                "b1_resolution_eval.py",
                ["teacher-extract", *ev],
                teacher=True,
            )
            invoke(
                "evaluate",
                "b1_resolution_eval.py",
                ["evaluate", *ev, "--device", "cuda"],
            )
            invoke("benchmark", "b1_resolution_benchmark.py", ["--study", str(study)])
            invoke("report", "b1_resolution_report.py", ["--study", str(study)])
            progress(study, "complete", checkpoints=8, models=9)
        else:
            progress(study, "selection-frozen", checkpoints=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("run", "train", "finish", "status", "prepare-384")
    )
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument(
        "--checkpoint-384",
        action="store_true",
        help="Verify and use activation recomputation at 384 to fit available VRAM.",
    )
    args = parser.parse_args()
    if args.action == "status":
        path = args.study / "progress.json"
        print(
            json.dumps(read(path) if path.exists() else {"stage": "pending"}, indent=2)
        )
    elif args.action == "prepare-384":
        from b1_resolution_data import pixels_at_size
        from ce_backbone_data import locked_rows

        _, rows = locked_rows()
        for split in ("train", "val"):
            pixels_at_size(rows[split], 384, args.scratch / "pixels")
    else:
        run(args)


if __name__ == "__main__":
    main()
