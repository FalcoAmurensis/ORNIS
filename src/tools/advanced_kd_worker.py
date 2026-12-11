"""Schedule the frozen 50-class factorial runs on a local GPU and/or a 4090 Pod."""

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from birdcam_factorial_registry import file_sha, read_json, write_json
from run_birdcam_factorial import exclusive

HERE = Path(__file__).resolve()
TRAINER = HERE.with_name("advanced_kd_train.py")
MASKS = tuple(f"{i:04b}" for i in range(16))
LOCAL = ("0000", "0010", "0100", "1001", "1010", "1100")
PILOTS = ("1000", "0001")
PHASES = ("head", "finetune")
POLL_SECONDS = 2


def assignments(role, layout):
    if layout == "pod-only":
        return MASKS if role == "pod" else ()
    return LOCAL if role == "local" else tuple(m for m in MASKS if m not in LOCAL)


def progress(study, mask):
    path = study / "runs" / f"{mask}-s42" / "progress.json"
    if path.exists():
        return read_json(path)
    return {"phase": "head", "phase_epoch": 0, "epochs": []}


def phase_groups(masks, slots):
    """Only mix an SDD cell with a non-SDD cell, as measured on the Pod."""
    remaining = list(masks)
    while remaining:
        first = remaining.pop(0)
        pair = next((m for m in remaining if m[0] != first[0]), None)
        if slots == 2 and pair is not None:
            remaining.remove(pair)
            yield (first, pair)
        else:
            yield (first,)


def measure_gpu():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    )
    lines = result.strip().splitlines()
    if len(lines) != 1:
        raise RuntimeError("Run the Pod worker on one visible physical GPU")
    gpu, used, total, util = [s.strip() for s in lines[0].split(",")]
    return {
        "gpu": gpu,
        "used_mib": int(used),
        "total_mib": int(total),
        "util_pct": int(util),
    }


def train_args(args, mask, phase=None, limit=None):
    command = [
        "--study",
        str(args.study),
        "--scratch",
        str(args.scratch),
        "--mask",
        mask,
        "--seed",
        "42",
        "--device",
        "cuda",
    ]
    if phase:
        command += ["--phase", phase]
    if limit:
        command += ["--max-epochs", str(limit)]
    return command


def launch(args, group, phase, limit=None, sample_gpu=False):
    """Each trainer owns its cell lock even if its scheduling process exits."""
    logs = args.study / "worker" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    with ExitStack() as streams:
        barrier = None
        env = dict(os.environ)
        env.pop("BIRDCAM_KD_PILOT_BARRIER", None)
        if sample_gpu and len(group) == 2:
            barrier = Path(streams.enter_context(TemporaryDirectory(prefix="kd-pilot-")))
            env["BIRDCAM_KD_PILOT_BARRIER"] = str(barrier)
        try:
            for mask in group:
                path = logs / f"{mask}-{phase}-{time.time_ns()}.log"
                out = streams.enter_context(path.open("wb"))
                cmd = [
                    sys.executable,
                    "-Bu",
                    str(TRAINER),
                    *train_args(args, mask, phase, limit),
                ]
                jobs.append(
                    (subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env), path)
                )
            telemetry = []
            while any(job.poll() is None for job, _ in jobs):
                if barrier and any(job.poll() is not None for job, _ in jobs):
                    (barrier / "peer-exited").touch()
                if sample_gpu:
                    telemetry.append(measure_gpu())
                time.sleep(POLL_SECONDS)
        except BaseException:
            for job, _ in jobs:
                if job.poll() is None:
                    job.terminate()
            for job, _ in jobs:
                job.wait()
            raise
    failed = []
    for proc, path in jobs:
        if proc.returncode:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 24_576))
                tail = stream.read().decode(errors="replace").lower()
            if (
                "cuda out of memory" not in tail
                and "cuda error: out of memory" not in tail
            ):
                raise RuntimeError(f"Training exited {proc.returncode}. Inspect {path}")
            failed.append(path.name)
    return {
        "oom_logs": failed,
        "logs": [str(p.relative_to(args.study)) for _, p in jobs],
        "peak_used_mib": max((r["used_mib"] for r in telemetry), default=None),
        "peak_util_pct": max((r["util_pct"] for r in telemetry), default=None),
    }


def phase_run(args, group, phase, slots):
    """Run to the next phase, downgrading concurrency after a real OOM."""
    todo = [m for m in group if progress(args.study, m)["phase"] == phase]
    while todo:
        batch = next(phase_groups(todo, slots))
        result = launch(args, batch, phase)
        if result["oom_logs"]:
            if len(batch) == 1:
                raise RuntimeError(f"Single-process CUDA OOM: {result['oom_logs']}")
            slots = 1
            print(
                f"{phase}: switched to one process after {result['oom_logs']}",
                flush=True,
            )
        elif any(progress(args.study, m)["phase"] == phase for m in batch):
            raise RuntimeError(f"Trainer returned before completing {phase}: {batch}")
        todo = [m for m in todo if progress(args.study, m)["phase"] == phase]
    return slots


def epoch_count(study, mask, phase):
    return sum(e["phase"] == phase for e in progress(study, mask)["epochs"])


def benchmark_policy(trials):
    if any(t.get("unmeasured") or t.get("oom_logs") for t in trials.values()):
        return {"slots": 1, "reason": "incomplete or out-of-memory matched pair"}
    solo = [trials[m]["epochs"][m] for m in PILOTS]
    dual = [trials["dual"]["epochs"][m] for m in PILOTS]
    if any(
        a["samples"] != b["samples"] or a["samples"] <= 0 for a, b in zip(solo, dual)
    ):
        raise ValueError("Benchmark arms processed different sample counts")
    overlap = min(e["finished_at"] for e in dual) - max(e["started_at"] for e in dual)
    single_s = sum(e["seconds"] for e in solo)
    dual_s = max(e["finished_at"] for e in dual) - min(e["started_at"] for e in dual)
    if min(single_s, dual_s) <= 0:
        raise ValueError("Invalid benchmark duration")
    speedup = single_s / dual_s
    return {
        "slots": 2 if overlap > 0 and speedup > 1 else 1,
        "solo_seconds": single_s,
        "dual_seconds": dual_s,
        "overlap_seconds": max(0, overlap),
        "speedup": speedup,
    }


def benchmark(args, path, state):
    for phase in PHASES:
        if phase in state["policy"]:
            continue
        trials = state["trials"].setdefault(phase, {})
        for label, masks in [(m, (m,)) for m in PILOTS] + [("dual", PILOTS)]:
            if label in trials and not trials[label].get("pending"):
                continue
            before = {m: epoch_count(args.study, m, phase) for m in masks}
            pending = trials.get(label)
            if (pending and before != pending["before"]) or any(
                progress(args.study, m)["phase"] != phase for m in masks
            ):
                # A killed controller may leave an already committed epoch. Keep it.
                # Its missing overlap measurement cannot justify extra concurrency.
                trials[label] = {
                    "unmeasured": True,
                    "reason": "retained prior checkpoint",
                }
            else:
                trials[label] = {"pending": True, "before": before}
                write_json(path, state)
                result = launch(args, masks, phase, limit=1, sample_gpu=True)
                if result["oom_logs"] and len(masks) == 1:
                    raise RuntimeError(
                        f"Single-worker pilot CUDA OOM: {result['oom_logs']}"
                    )
                records = {}
                if not result["oom_logs"]:
                    for m in masks:
                        epochs = [
                            e
                            for e in progress(args.study, m)["epochs"]
                            if e["phase"] == phase
                        ]
                        if len(epochs) != before[m] + 1:
                            raise RuntimeError(
                                f"Expected one committed pilot epoch for {m}"
                            )
                        records[m] = epochs[-1]
                trials[label] = dict(result, epochs=records)
            write_json(path, state)
        state["policy"][phase] = benchmark_policy(trials)
        write_json(path, state)
        print(phase, state["policy"][phase], flush=True)
        if phase == "head":
            # Advance these same two runs to the full-backbone benchmark.
            slots = phase_run(args, PILOTS, phase, state["policy"][phase]["slots"])
            state["policy"][phase]["slots"] = slots
            write_json(path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "run", "status"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument(
        "--scratch", type=Path, default=Path("/tmp/birdcam-advanced-kd")
    )
    parser.add_argument("--role", choices=("pod", "local"), default="pod")
    parser.add_argument("--layout", choices=("hybrid", "pod-only"), default="hybrid")
    args = parser.parse_args()
    masks = assignments(args.role, args.layout)
    if args.action == "status":
        print(
            json.dumps({m: progress(args.study, m)["phase"] for m in masks}, indent=2)
        )
        return
    if not masks or (args.action == "pilot" and args.role != "pod"):
        parser.error("Pilot runs on the Pod, and pod-only layout has no local runs")
    identity = {
        "selection_sha256": file_sha(args.study / "selection.json"),
        "layout": args.layout,
    }
    folder = args.study / "worker"
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder / ".layout.lock"):
        path = folder / "layout.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError("Selection or layout changed for this study")
        if not path.exists():
            write_json(path, identity)
    with exclusive(folder / f".{args.role}.lock"):
        prepare_mask = next(m for m in masks if m.startswith("1"))
        subprocess.run(
            [
                sys.executable,
                "-Bu",
                str(TRAINER),
                *train_args(args, prepare_mask),
                "--prepare-only",
            ],
            check=True,
        )
        slots = {p: 1 for p in PHASES}
        if args.role == "pod":
            gpu = measure_gpu()
            path = folder / "pod-pilot.json"
            hardware = {k: gpu[k] for k in ("gpu", "total_mib")}
            state = (
                read_json(path)
                if path.exists()
                else {
                    "study": identity,
                    "hardware": hardware,
                    "policy": {},
                    "trials": {},
                }
            )
            if state["study"] != identity or state["hardware"] != hardware:
                raise ValueError(
                    "Pilot was measured with different study or GPU hardware"
                )
            # A restart may occur after deciding head concurrency, before finishing heads.
            if "head" in state["policy"] and "finetune" not in state["policy"]:
                state["policy"]["head"]["slots"] = phase_run(
                    args, PILOTS, "head", state["policy"]["head"]["slots"]
                )
                write_json(path, state)
            benchmark(args, path, state)
            slots = {p: state["policy"][p]["slots"] for p in PHASES}
        if args.action == "run":
            for phase in PHASES:
                final_slots = phase_run(args, masks, phase, slots[phase])
                if args.role == "pod" and final_slots != slots[phase]:
                    state["policy"][phase].update(
                        slots=final_slots, fallback="pair OOM"
                    )
                    write_json(path, state)
            if any(progress(args.study, m)["phase"] != "complete" for m in masks):
                raise RuntimeError("Worker stopped with incomplete assigned cells")


if __name__ == "__main__":
    main()
