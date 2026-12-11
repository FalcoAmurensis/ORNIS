"""Persistent RunPod student queue and single-seed factorial contrasts."""

import itertools
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from birdcam_factorial_registry import ROOT, read_json, write_json

MASKS = tuple(f"{n:04b}" for n in range(16))
CELLS = ("ce", *MASKS)
FACTORS = ("SDD", "CTKD", "LS", "EA-KD")


def experiment(mask):
    return "KD00000" if mask == "ce" else "KD" + mask + "1"


def decide_cells(audit):
    cells = {m: {"origin": "train", "experiment": experiment(m)} for m in CELLS}
    for mask in ("ce", "0000"):
        try:
            cells[mask].update(audit(mask))
        except (FileNotFoundError, ValueError, KeyError, AssertionError) as exc:
            cells[mask]["reason"] = str(exc)
    return cells


def contrasts(values):
    if set(values) != set(MASKS):
        raise ValueError("All 16 factorial cells are required")
    effects = {}
    for degree in range(1, 5):
        for indices in itertools.combinations(range(4), degree):
            term = " × ".join(FACTORS[i] for i in indices)
            effects[term] = (
                sum(
                    value * math.prod(1 if mask[i] == "1" else -1 for i in indices)
                    for mask, value in values.items()
                )
                / 8
            )
    return effects


def choose(pending, running, solo, slots=2):
    if not pending or len(running) >= slots or any(m in solo for m in running):
        return None
    if not running:
        return next((m for m in pending if m in solo), pending[0])
    if any(m in solo for m in pending):
        return None  # Drain active slots before an exclusive retry.
    spatial = sum(m.startswith("1") for m in running)
    prefer_spatial = spatial < len(running) - spatial
    return next((m for m in pending if m.startswith("1") == prefer_spatial), pending[0])


def launch(study, scratch, mask, log):
    args = [
        sys.executable,
        "-u",
        str(ROOT / "src/tools/advanced_kd_train.py"),
        "--study",
        str(study),
        "--scratch",
        str(scratch),
        "--mask",
        mask,
        "--device",
        "cuda",
    ]
    with log.open("wb") as stream:
        return subprocess.Popen(
            args, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )


def cgroup_oom_kills():
    try:
        events = Path("/sys/fs/cgroup/memory.events").read_text().splitlines()
    except OSError:
        return 0
    return int(dict(line.split() for line in events).get("oom_kill", 0))


def schedule(
    study,
    scratch,
    masks,
    completed,
    publish,
    spawn=launch,
    interval=2,
    slots=2,
    active=None,
):
    if slots not in (1, 2, 3, 4):
        raise ValueError("Expected one to four student slots")
    journal = study / "queue.json"
    states = read_json(journal) if journal.exists() else {}
    active = dict(active or {})
    if any(
        m not in masks or states.get(m, {}).get("status") != "running" for m in active
    ):
        raise ValueError("Active workers do not match the queue")
    limit = min([slots] + [s.get("oom_slot_limit", slots) for s in states.values()])
    logs = study / "logs"
    logs.mkdir(exist_ok=True)
    pending = []
    for m in masks:
        state = states.setdefault(m, {"failures": 0, "launches": 0, "solo": False})
        if m in active:
            continue
        if completed(m):
            state["status"] = "complete"
        elif state["failures"] < 3:
            state["status"] = "pending"
            pending.append(m)
        else:
            state["status"] = "failed"
    running = dict(active)
    kills_at_launch = {m: cgroup_oom_kills() for m in active}
    write_json(journal, states)
    try:
        while pending or running:
            for m, proc in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del running[m]
                s = states[m]
                if rc == 0:
                    try:
                        publish(m)
                    except (ValueError, KeyError, OSError) as exc:
                        s["receipt_error"] = str(exc)
                        rc = 1
                    else:
                        s["status"] = "complete"
                if rc:
                    with (study / s["log"]).open("rb") as fh:
                        fh.seek(max(0, os.fstat(fh.fileno()).st_size - 32768))
                        tail = fh.read().lower()
                    host_oom = rc == -9 and cgroup_oom_kills() > kills_at_launch[m]
                    oom = (
                        host_oom
                        or b"out of memory" in tail
                        or b"outofmemoryerror" in tail
                    )
                    s["solo"] |= oom
                    if oom and len(running) and slots > 2:
                        limit = min(limit, len(running))
                        s["oom_slot_limit"] = limit
                    s["failures"] += 1
                    s["exit_code"] = rc
                    s["status"] = "pending" if s["failures"] < 3 else "failed"
                    if s["status"] == "pending":
                        pending.append(m)
                write_json(journal, states)
            solo = {m for m in masks if states[m]["solo"]}
            while (m := choose(pending, running, solo, limit)) is not None:
                s = states[m]
                s["launches"] += 1
                s.update(
                    status="running",
                    log=f"logs/{m}-{s['launches']}.log",
                    slot_limit=limit,
                )
                write_json(journal, states)
                kills_at_launch[m] = cgroup_oom_kills()
                running[m] = spawn(study, scratch, m, study / s["log"])
                pending.remove(m)
            if running:
                time.sleep(interval)
        if any(s["status"] != "complete" for s in states.values()):
            raise RuntimeError("Experiment retry budget exhausted; see queue.json")
    finally:
        owned = [proc for m, proc in running.items() if proc is not active.get(m)]
        for proc in owned:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in owned:
            proc.wait()
