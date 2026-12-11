"""Freeze the completed B1 validation selection, dispatch locally and score the 50-species study."""

import argparse
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from birdcam_factorial_registry import write_json
from filelock import FileLock
from run_b1_resolution import (
    CELLS,
    DEFAULT_SCRATCH,
    MANIFEST_SHA,
    definition,
    freeze,
    identifier,
    teacher_runtime,
)
from run_b1_resolution import STUDY as SOURCE
from run_ce_backbones import ROOT, assert_or_write, read, sha

STUDY = SOURCE.with_name("advanced-kd-50")
MASKS = tuple(format(i, "04b") for i in range(16))


def choose(source):
    if source["manifest_sha256"] != MANIFEST_SHA or source["seed"] != 42:
        raise ValueError("Unexpected B1 study identity")
    by_id = {r["id"]: r for r in source["runs"]}
    ids = [identifier(size, arm) for size, arm in CELLS]
    if set(by_id) != set(ids) or len(source["runs"]) != len(ids):
        raise ValueError("Selection requires all eight validated B1 cells")
    ordered = [by_id[tag] for tag in ids]
    for row in ordered:
        scores = row["selected_epoch"]
        if not all(math.isfinite(scores[k]) for k in ("macro_f1", "loss")):
            raise ValueError("Non-finite validation scores")
    # Preserve registered size/arm order only for an exact tie on both metrics.
    return max(
        ordered,
        key=lambda r: (r["selected_epoch"]["macro_f1"], -r["selected_epoch"]["loss"]),
    )


def select(study):
    state = read(SOURCE / "progress.json")["stage"]
    if state not in ("complete", "selection-frozen"):
        raise RuntimeError(f"B1 still in stage {state}")
    # Revalidate checkpoints, membership, metrics, patience and immutable B1 selection.
    freeze(SOURCE)
    path = SOURCE / "selection.json"
    source = read(path)
    winner = choose(source)
    study.mkdir(parents=True, exist_ok=True)
    selection = {
        "backbone": definition()["backbone"],
        "size": winner["size"],
        "arm": winner["arm"],
        "seed": 42,
        "manifest_sha256": MANIFEST_SHA,
        "class_order": source["class_order"],
        "source_selection_sha256": sha(path),
        "source_control": winner,
        "activation_checkpointing": bool(
            winner["size"] == 384
            and read(SOURCE / "smoke/B1-384-KD03-s42.json")["activation_checkpointing"]
        ),
    }
    with FileLock(str(study / ".selection.lock")):
        assert_or_write(study / "selection.json", selection)
    return selection


def completed(study):
    return [
        m for m in MASKS if (study / "runs" / f"{m}-s42" / "metrics.json").is_file()
    ]


def status(study):
    cache = ROOT / "workspace/birdtrace-kd-cache/expansion-50"
    ready = cache / "sdd/cache.json"
    partial = cache / ".sdd-building/progress.json"
    images = 0
    if ready.exists():
        images = read(ready)["identity"]["rows"]
    elif partial.exists():
        try:
            saved = read(partial)
        except FileNotFoundError:
            # The producer renames the completed directory atomically.
            images = read(ready)["identity"]["rows"]
        else:
            total = saved["identity"]["rows"]
            images = sum(min(256, total - int(start)) for start in saved["blocks"])
    masks = completed(study)
    return {
        "first_stage": read(SOURCE / "progress.json")["stage"],
        "selection": read(study / "selection.json")
        if (study / "selection.json").exists()
        else None,
        "sdd_cached_train_photos": images,
        "completed_experiments": sum(m != "0000" for m in masks),
        "completed_masks": masks,
        "local": read(study / "local.json")
        if (study / "local.json").exists()
        else None,
    }


def publish_sdd(study):
    from advanced_kd_bundle import pack, sdd_files

    bundle = ROOT / "build/advanced-kd-50-sdd"
    if bundle.exists():
        index = bundle / "index.json"
        contents = {}
        for shard in read(index)["shards"]:
            path = bundle / shard["name"]
            if sha(path) != shard["sha256"]:
                raise ValueError(f"Damaged SDD transfer shard: {path}")
            with tarfile.open(path) as archive:
                contents.update(
                    {m.name: m.pax_headers["birdcam.sha256"] for m in archive}
                )
        if contents != {
            p.relative_to(ROOT).as_posix(): digest for p, digest in sdd_files()
        }:
            raise ValueError("SDD transfer bundle differs from local targets")
        digest = sha(index)
    else:
        digest = pack(bundle, sdd_files())
    write_json(
        study / "sdd-transfer.json",
        {"bundle": bundle.relative_to(ROOT).as_posix(), "index_sha256": digest},
    )


def run_local(study, scratch, wait):
    study.mkdir(parents=True, exist_ok=True)
    statefile = study / "local.json"
    with FileLock(str(study / ".local-supervisor.lock"), timeout=0):
        try:
            while True:
                stage = read(SOURCE / "progress.json")["stage"]
                if stage in ("complete", "selection-frozen"):
                    break
                if not wait:
                    raise RuntimeError(f"B1 stage: {stage}")
                write_json(
                    statefile,
                    {"stage": "waiting-for-b1", "upstream": stage, "pid": os.getpid()},
                )
                time.sleep(60)
            select(study)
            write_json(statefile, {"stage": "preparing-sdd-cache", "pid": os.getpid()})
            python, env = teacher_runtime()
            parent = ROOT / "workspace/birdtrace-kd-cache/expansion-50"
            partial = parent / ".sdd-building/progress.json"
            device = read(partial)["device"] if partial.exists() else "cuda"
            # A CPU prebuild may still own the cache lock. Wait for publication, or
            # resume the same producer after interruption rather than mixing outputs.
            from run_birdcam_factorial import exclusive

            while True:
                try:
                    with exclusive(parent / ".sdd-cache.lock"):
                        pass
                    break
                except BlockingIOError:
                    time.sleep(30)
            subprocess.run(
                [python, "-Bu", "src/tools/factorial_local_cache.py", "--device", device],
                cwd=ROOT,
                env=env,
                check=True,
            )
            publish_sdd(study)
            write_json(statefile, {"stage": "local-training", "pid": os.getpid()})
            subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    "src/tools/advanced_kd_worker.py",
                    "run",
                    "--study",
                    str(study),
                    "--role",
                    "local",
                    "--scratch",
                    str(scratch),
                ],
                cwd=ROOT,
                check=True,
            )
            write_json(
                statefile,
                {"stage": "local-complete", "completed_masks": completed(study)},
            )
        except Exception as exc:
            write_json(statefile, {"stage": "failed", "error": str(exc)})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "status", "local", "report"))
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument(
        "--wait", action="store_true", help="Wait for B1 before dispatching local work"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Test evaluation device",
    )
    args = parser.parse_args()
    study, scratch = args.study.resolve(), args.scratch.resolve()
    if args.action == "select":
        print(json.dumps(select(study), indent=2))
    elif args.action == "status":
        print(json.dumps(status(study), indent=2))
    elif args.action == "local":
        parser.error("Advanced KD training now starts from the RunPod image entrypoint")
    else:
        from advanced_kd_report import report

        report(study, scratch, args.device)


if __name__ == "__main__":
    main()
