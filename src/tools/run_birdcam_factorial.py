"""Prepare, inspect or explicitly train the 50-species BirdCam factorial design."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

from birdcam_factorial_registry import (
    IDS,
    LEGACY,
    STUDY,
    file_sha,
    fingerprint,
    make_config,
    method_profile,
    parse_id,
    read_json,
    reconcile_registry,
    scan_baselines,
    validate_config,
    write_json,
)


@contextmanager
def exclusive(path):
    """Process-owned, nonblocking, released by the OS on interruption."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(study, overrides=None):
    if study.resolve().is_relative_to(LEGACY) or study.resolve() == LEGACY.parent:
        raise ValueError("Choose a dedicated factorial study directory")
    study.mkdir(parents=True, exist_ok=True)
    with exclusive(study / ".prepare.lock"):
        registry = scan_baselines()
        path = study / "baseline_manifest.json"
        previous = read_json(path) if path.exists() else None
        if previous:
            reconcile_registry(previous, registry)
        experiment_path = study / "experiment_manifest.json"
        old = read_json(experiment_path) if experiment_path.exists() else None
        if old and overrides is None:
            profile = old["method_profile"]
        else:
            profile = method_profile(overrides)
        if old and old["method_profile"] != profile:
            raise ValueError(
                "Use a separate study directory for a changed method profile"
            )
        configs = {}
        for cell in IDS:
            target = study / "configs" / f"{cell}.json"
            config = make_config(cell, registry, profile=profile)
            if target.exists():
                prior = read_json(target)
                expected_prior = make_config(
                    cell, previous or registry, profile=profile
                )
                if prior not in (expected_prior, config):
                    raise ValueError(
                        f"Saved configuration differs from its registry: {target}"
                    )
            configs[cell] = config
        # Validate all previous files before writing. A rerun also recovers an
        # interrupted pending -> frozen transition between individual publications.
        index = {}
        for cell, config in configs.items():
            target = study / "configs" / f"{cell}.json"
            if not target.exists() or read_json(target) != config:
                write_json(target, config)
            index[cell] = {
                "config": target.relative_to(study).as_posix(),
                "sha256": file_sha(target),
                "baseline_status": config["baseline"]["status"],
            }
        if previous != registry:
            write_json(path, registry)
        design = {
            "schema_version": 1,
            "factor_order": ["SDD", "CTKD", "LS", "EA-KD", "B"],
            "planned_configurations": len(index),
            "method_profile": profile,
            "default_seed": 42,
            "baseline_manifest_sha256": file_sha(path),
            "configurations": index,
        }
        if old != design:
            write_json(experiment_path, design)
        return registry, design


def select(group, cell=None):
    if cell is not None:
        parse_id(cell)
        return [cell]
    return [
        i
        for i in IDS
        if (
            group == "all"
            or group == "B" + i[-1]
            or group == ("sdd-on" if i[2] == "1" else "sdd-off")
        )
    ]


def read_plan(study, cells, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one or more distinct seeds")
    with exclusive(study / ".prepare.lock"):
        manifest = read_json(study / "experiment_manifest.json")
        registry_path = study / "baseline_manifest.json"
        if file_sha(registry_path) != manifest["baseline_manifest_sha256"]:
            raise ValueError(
                "The experiment and baseline manifests disagree; rerun prepare"
            )
        registry = read_json(registry_path)
        plan = []
        for cell in cells:
            record = manifest["configurations"][cell]
            path = study / "configs" / f"{cell}.json"
            original = read_json(path)
            profile = manifest["method_profile"]
            if record["sha256"] != file_sha(path) or original != make_config(
                cell, registry, profile=profile
            ):
                raise ValueError(f"Invalid or mismatched configuration for {cell}")
            for seed in seeds:
                cfg = make_config(cell, registry, seed, profile)
                validate_config(cfg)
                plan.append(cfg)
        return plan


def run_one(study, cfg, device, resume, retry, worker=None):
    from datetime import datetime, timezone

    def stamp():
        return datetime.now(timezone.utc).isoformat()

    def verify_completion(path):
        result = read_json(path / "result.json")
        if (
            result["run_id"] != run_id
            or result["experiment_id"] != cfg["experiment"]["id"]
            or result["seed"] != cfg["experiment"]["seed"]
            or result["status"] != "completed"
            or file_sha(path / "weights.pt") != result["weights_sha256"]
        ):
            raise ValueError(f"Invalid completed run: {path}")

    validate_config(cfg)
    run_id = cfg["experiment"]["run_id"]
    run = study / "runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    with exclusive(run / ".run.lock"):
        attempts = sorted(
            (p for p in run.glob("attempt-*") if p.is_dir()),
            key=lambda p: int(p.name.split("-")[1]),
        )
        for path in attempts:
            if read_json(path / "config.json") != cfg:
                raise ValueError(
                    f"Run ID already belongs to different settings: {run_id}"
                )
            if (path / "result.json").exists():
                verify_completion(path)
                status_path = path / "status.json"
                status = read_json(status_path)
                if status["status"] != "complete":
                    write_json(
                        status_path,
                        dict(status, status="complete", finished_at=stamp()),
                    )
                print(f"Already complete: {path}", flush=True)
                return path
        if attempts and not (resume or retry):
            raise ValueError(f"Unfinished {run_id}. Choose --resume or --retry-failed")
        from_checkpoint = bool(attempts and resume)
        if from_checkpoint:
            path = attempts[-1]
            if not (path / "resume.pt").is_file():
                raise ValueError(f"No epoch checkpoint for {path}. Use --retry-failed")
        else:
            number = 1 + (int(attempts[-1].name.split("-")[1]) if attempts else 0)
            path = run / f"attempt-{number:03d}"
            # Make the attempt and its configuration visible together.
            import tempfile

            with tempfile.TemporaryDirectory(dir=run) as tmp:
                staged = Path(tmp) / path.name
                staged.mkdir()
                write_json(staged / "config.json", cfg)
                staged.rename(path)
        status = {
            "run_id": run_id,
            "config_sha256": fingerprint(cfg),
            "started_at": stamp(),
            "resumed": from_checkpoint,
            "status": "running",
        }
        write_json(path / "status.json", status)
        try:
            if worker is None:
                from train_birdcam_factorial import train as worker
            worker(cfg, path, device=device, resume=from_checkpoint)
            if not (path / "result.json").exists():
                raise RuntimeError("Worker returned without a completion record")
            verify_completion(path)
        except BaseException as exc:
            write_json(
                path / "status.json",
                dict(
                    status,
                    status="failed",
                    finished_at=stamp(),
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
            raise
        write_json(
            path / "status.json", dict(status, status="complete", finished_at=stamp())
        )
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser(
        "prepare",
        help="verify legacy sources, freeze eligible recipes, generate all 32 configs",
    )
    prep.add_argument("--study", type=Path, default=STUDY)
    prep.add_argument(
        "--profile",
        type=Path,
        help="JSON module/parameter overrides for a separate follow-up study",
    )
    for command in ("plan", "run"):
        p = sub.add_parser(
            command,
            help="list the selected run IDs"
            if command == "plan"
            else "start the selected training runs",
        )
        p.add_argument("--study", type=Path, default=STUDY)
        group = p.add_mutually_exclusive_group()
        group.add_argument("--id", choices=IDS)
        group.add_argument(
            "--group", choices=("all", "B0", "B1", "sdd-off", "sdd-on"), default="all"
        )
        p.add_argument("--seeds", type=int, nargs="+", default=[42])
        if command == "run":
            p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
            mode = p.add_mutually_exclusive_group()
            mode.add_argument(
                "--resume",
                action="store_true",
                help="continue the last attempt at an epoch boundary",
            )
            mode.add_argument(
                "--retry-failed",
                action="store_true",
                help="start a new numbered attempt for unfinished runs",
            )
    args = parser.parse_args()
    if args.command == "prepare":
        reg, design = prepare(
            args.study, read_json(args.profile) if args.profile else None
        )
        print(
            f"{len(design['configurations'])} configurations. B1: {reg['baselines']['B1']}"
        )
        return
    cells = select(args.group, args.id)
    if args.command == "plan":
        manifest = read_json(args.study / "experiment_manifest.json")
        registry = read_json(args.study / "baseline_manifest.json")
        for cell in cells:
            for seed in args.seeds:
                cfg = make_config(cell, registry, seed, manifest["method_profile"])
                print(cfg["experiment"]["run_id"], cfg["baseline"]["status"])
        return
    configs = read_plan(args.study, cells, args.seeds)
    # Resolve all cells before starting any long job, including prerequisites for SDD.
    if any(cfg["distillation"]["sdd"]["enabled"] for cfg in configs):
        from factorial_local_cache import LOCAL

        if not (LOCAL / "cache.json").is_file():
            raise ValueError(
                "Build the SDD train-view cache with src/tools/factorial_local_cache.py first"
            )
    for cfg in configs:
        run_one(args.study, cfg, args.device, args.resume, args.retry_failed)


if __name__ == "__main__":
    main()
