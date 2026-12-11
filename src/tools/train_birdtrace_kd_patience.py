"""Repeat the frozen four-arm BirdTrace experiment with up to 30 FT epochs and patience 5."""

import argparse
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from birdtrace_kd_cache import open_cache
from train_birdtrace_kd import (
    ARMS,
    CONFIG,
    LOCK,
    ROOT,
    atomic_json,
    build_model,
    canonical_teacher,
    completed,
    digest,
    epoch_metrics,
    epoch_result,
    finetune,
    head_epochs,
    predictions,
    rank,
    read,
    restore_rng,
    rng_state,
    run_chunks,
    snapshot,
    train_val_pixels,
    write_json,
)

PROTOCOL = "ft30-p5"
LIMIT = 30
PATIENCE = 5
BASE = ROOT / "bird_baseline/experiments/b0-birdtrace-kd"
OUTPUT = BASE.parent / (BASE.name + "-" + PROTOCOL)
REPLAY_KEYS = (
    "stage",
    "epoch",
    "loss",
    "accuracy",
    "macro_f1",
    "train",
    "validation",
    "optimizer_batches",
)


class PatienceReached(Exception):
    """Terminate the original epoch loop immediately after recording its metrics."""


class CheckpointMonitor:
    def __init__(self, probe):
        self.best, self.state, _ = probe
        self.highest_ft_f1 = float("-inf")
        self.highest_ft_epoch = None
        self.stale = 0

    def observe(self, model, record):
        if rank(record) > rank(self.best):
            self.best = epoch_result(record, record["stage"], record["epoch"])
            self.state = snapshot(model)
        if record["macro_f1"] > self.highest_ft_f1:
            self.highest_ft_f1 = record["macro_f1"]
            self.highest_ft_epoch = record["epoch"]
            self.stale = 0
        else:
            self.stale += 1
        return self.stale >= PATIENCE

    def restore(self, model):
        model.load_state_dict(self.state)


def compare_epoch(actual, reference):
    differences = [k for k in REPLAY_KEYS if actual[k] != reference[k]]
    if differences:
        raise ValueError(
            f"Historical replay diverged at {actual['stage']} {actual['epoch']}: {differences}"
        )


def source_fingerprint(cfg, cache, old):
    paths = (
        CONFIG,
        LOCK,
        Path(__file__).with_name("train_birdtrace_kd.py"),
        Path(__file__).with_name("birdtrace_kd_loss.py"),
        cache / "cache.json",
        ROOT / "bird_baseline/birdtrace-kd-taxonomy.json",
    )
    sha = hashlib.sha256()
    for path in paths:
        sha.update(path.read_bytes())
    sha.update(b"False")
    if (
        sha.hexdigest() != old["run_fingerprint"]
        or cfg["training"]["probe_epochs"] != 24
    ):
        raise ValueError(
            "Source data, trainer or configuration differs from the original four-arm run"
        )
    sha.update(Path(__file__).read_bytes())
    sha.update((BASE / "selected.json").read_bytes())
    sha.update((BASE / "calibration.json").read_bytes())
    for arm in ARMS:
        sha.update((BASE / arm / "metrics.json").read_bytes())
    return sha.hexdigest()


def resume_or_train_probe(
    group,
    model,
    frozen,
    labels,
    cache,
    ce,
    keys,
    device,
    teachers,
    knobs,
    initial,
    schedule,
    output,
    fingerprint,
):
    folder = output / "shared-probes"
    folder.mkdir(exist_ok=True)
    path = folder / f"{group}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Shared probe belongs to a different experiment")
        return saved
    model.load_state_dict(initial)
    restore_rng(schedule, device)
    old = read(BASE / group / "metrics.json")

    def record(r):
        compare_epoch(r, old["history"][r["epoch"] - 1])
        if r["epoch"] == 1 or r["epoch"] % 4 == 0:
            print(f"{group} reproduced head epoch {r['epoch']}/24", flush=True)

    best, state, history = head_epochs(
        model, frozen, labels, cache, ce, keys, device, 24, teachers, knobs, record
    )
    if best != old["selected_probe"]:
        raise ValueError("Historical validation-selected probe did not reproduce")
    saved = {
        "fingerprint": fingerprint,
        "group": group,
        "best": best,
        "state": state,
        "post_probe_rng": rng_state(device),
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in history),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(saved, tmp)
    tmp.replace(path)
    return saved


def train_arm(
    model,
    shared,
    tag,
    old,
    images,
    labels,
    rows,
    keys,
    cache,
    teachers,
    ce,
    device,
    output,
    fingerprint,
    selection,
):
    knobs = old["coefficients"]
    head_history = old["history"][:24]
    probe = (shared["best"], shared["state"], head_history)
    if probe[0] != old["selected_probe"]:
        raise ValueError(f"Shared probe selection differs for {tag}")
    # On a frozen backbone the relational term is constant w.r.t. head weights.
    # Check the historical class predictions and CE/KL/rel diagnostics for every
    # head epoch before sharing the actual selected head and post-epoch-24 RNG.
    group_history = read(BASE / shared["group"] / "metrics.json")["history"]
    for same, r in zip(group_history[:24], head_history, strict=True):
        for k in ("train", "validation", "loss", "macro_f1", "accuracy"):
            if same[k] != r[k]:
                raise ValueError(
                    f"These arms cannot share their probe: {tag} {r['epoch']}"
                )
        for k in ("kl_raw", "relation_raw", "ce"):
            if same["optimizer_batches"][k] != r["optimizer_batches"][k]:
                raise ValueError(f"Shared-probe raw objective mismatch for {tag}")
    restore_rng(shared["post_probe_rng"], device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    ft = []
    monitor = CheckpointMonitor(probe)
    ref_sha = selection["weights_sha256"]
    ref_path = BASE / selection["weights"]
    if digest(ref_path.read_bytes()) != ref_sha:
        raise ValueError(f"Changed eight-epoch {tag} reference checkpoint")
    matched_state = None

    def after_epoch(r):
        nonlocal matched_state
        e = r["epoch"]
        if e <= 8:
            compare_epoch(r, old["history"][24 + e - 1])
        if e == old["selected_epoch"]["epoch"]:
            expected = torch.load(ref_path, map_location="cpu", weights_only=True)
            changed = [
                k
                for k, t in model.state_dict().items()
                if not torch.equal(t.cpu(), expected[k])
            ]
            if changed:
                raise ValueError(
                    f"{tag} epoch {e} tensors differ from reference: {changed[:5]}"
                )
            matched_state = {
                "epoch": e,
                "tensors": len(expected),
                "unequal_tensors": 0,
                "reference_sha256": ref_sha,
            }
        ft.append(r)
        stop = monitor.observe(model, r)
        progress = {
            **epoch_result(r, "full-uniform", e),
            "variant": tag,
            "stale_epochs": monitor.stale,
            "best_checkpoint_epoch": monitor.best["epoch"],
            "elapsed_seconds": r["elapsed_seconds"],
        }
        atomic_json(output / "progress.json", progress)
        print(json.dumps(progress), flush=True)
        if stop:
            raise PatienceReached

    # The original trainer owns every optimizer/augmentation step. The callback
    # owns stopping and restoration, including equal-F1, lower-CE checkpoints.
    try:
        finetune(
            model,
            probe,
            images,
            labels,
            cache,
            ce,
            keys,
            device,
            LIMIT,
            teachers,
            knobs,
            after_epoch,
        )
    except PatienceReached:
        pass
    monitor.restore(model)
    logits = run_chunks(model, images["val"], device)
    val = epoch_metrics(logits, labels["val"], keys, teachers["val"])
    if rank(val) != rank(monitor.best):
        raise ValueError(
            "Restored checkpoint did not reproduce its selected validation metrics"
        )
    report = {
        **{
            k: old[k]
            for k in (
                "variant",
                "manifest_sha256",
                "coefficients",
                "learning_rates",
                "student_only",
                "smoke",
            )
        },
        "training_protocol": PROTOCOL,
        "run_fingerprint": fingerprint,
        "selected_epoch": monitor.best,
        "selected_probe": probe[0],
        "history": [*head_history, *ft],
        "validation": val,
        "probe_epochs": 24,
        "fine_tune_epochs": len(ft),
        "stopped_epoch": len(ft),
        "max_ft_epochs": LIMIT,
        "patience": PATIENCE,
        "min_delta": 0.0,
        "stop_reason": "patience" if monitor.stale >= PATIENCE else "epoch_limit",
        "best_monitor_epoch": monitor.highest_ft_epoch,
        "stale_epochs_at_stop": monitor.stale,
        "shared_probe": shared["group"],
        "shared_probe_wall_seconds": shared["elapsed_seconds"],
        "probe_history_source": "Original matching 24-epoch arm. Shared probe replay checks full train/validation metrics and raw losses.",
        "prefix_replay": {
            "head_epochs": 24,
            "ft_epochs": min(8, len(ft)),
            "numeric_epoch_metrics_exact": True,
            "selected_reference_state_replay": matched_state,
            "reference_run_fingerprint": old["run_fingerprint"],
        },
        "arm_elapsed_seconds": time.monotonic() - started,
        "cuda_memory_bytes": {
            "allocated": torch.cuda.memory_allocated(device),
            "reserved": torch.cuda.memory_reserved(device),
            "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device),
        }
        if device.type == "cuda"
        else None,
    }
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / tag
        stage.mkdir()
        torch.save(monitor.state, stage / "weights.pt")
        report["weights_sha256"] = digest((stage / "weights.pt").read_bytes())
        write_json(stage / "metrics.json", report)
        old_pkg = read(BASE / tag / "model.json")
        write_json(
            stage / "model.json",
            {**old_pkg, "weights_sha256": report["weights_sha256"]},
        )
        write_json(
            stage / "val_predictions.json", predictions(logits, rows["val"], keys)
        )
        np.savez_compressed(
            stage / "val_logits.npz",
            photo_id=[r["photo_id"] for r in rows["val"]],
            classes=keys,
            logits=logits.numpy(),
        )
        stage.rename(output / tag)
    return report


def run(output, device):
    output = output.resolve()
    if output == BASE or output.is_relative_to(BASE):
        raise ValueError("Use a separate destination for the extended experiment")
    cfg = read(CONFIG)
    lock = read(LOCK)
    original = read(BASE / "controls.json")
    calibration = read(BASE / "calibration.json")
    selected = read(BASE / "selected.json")
    cache_dir = ROOT / cfg["cache"]
    fp = source_fingerprint(cfg, cache_dir, original)
    if calibration["run_fingerprint"] != original["run_fingerprint"] or (
        calibration["temperature"],
        calibration["alpha"],
        calibration["beta"],
    ) != (4, 0.1, 10):
        raise ValueError("Original training-only calibration changed")
    output.mkdir(parents=True, exist_ok=True)
    reports = {tag: completed(output, tag, fp) for tag in ARMS}
    if not all(reports.values()):
        atomic_json(
            output / "controls.json",
            {
                **original,
                "training_protocol": PROTOCOL,
                "run_fingerprint": fp,
                "reference_run_fingerprint": original["run_fingerprint"],
                "epochs": [24, LIMIT],
                "patience": PATIENCE,
                "min_delta": 0.0,
                "monitor": "FT validation macro-F1, strict improvement",
                "checkpoint_selection": "highest validation macro-F1, then lowest validation CE",
            },
        )
        atomic_json(
            output / "calibration.json",
            {
                **calibration,
                "reference_run_fingerprint": original["run_fingerprint"],
                "run_fingerprint": fp,
                "source": "Frozen original training-only calibration",
            },
        )
        random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        keys = original["class_order"]
        with tempfile.TemporaryDirectory(prefix="birds-ft30-") as tmp:
            rows, images, labels = train_val_pixels(
                ROOT / cfg["manifest"], lock, Path(tmp), keys, False
            )
            caches = {
                s: open_cache(cache_dir, s, rows[s], keys, original["manifest_sha256"])
                for s in rows
            }
            teachers = {s: canonical_teacher(caches[s], len(rows[s])) for s in rows}
            model = build_model(keys, device, lock)
            initial = snapshot(model)
            y = labels["train"].to(device)
            ce = torch.nn.CrossEntropyLoss(
                weight=len(y) / (len(keys) * y.bincount(minlength=len(keys)).float())
            )
            x = torch.cat(
                [
                    run_chunks(
                        model.features, images["train"], device, features=True, flip=f
                    )
                    for f in (False, True)
                ]
            ).to(device)
            vx = run_chunks(model.features, images["val"], device, features=True).to(
                device
            )
            schedule = rng_state(device)
            candidates = {r["variant"]: r for r in selected["candidates"]}
            for tag in ARMS:
                if reports[tag] is not None:
                    continue
                old = read(BASE / tag / "metrics.json")
                group = "KD01" if cfg["arms"][tag]["logit"] else "KD00"
                lead = read(BASE / group / "metrics.json")
                shared = resume_or_train_probe(
                    group,
                    model,
                    (x, vx),
                    labels,
                    caches["train"],
                    ce,
                    keys,
                    device,
                    teachers,
                    lead["coefficients"],
                    initial,
                    schedule,
                    output,
                    fp,
                )
                reports[tag] = train_arm(
                    model,
                    shared,
                    tag,
                    old,
                    images,
                    labels,
                    rows,
                    keys,
                    caches["train"],
                    teachers,
                    ce,
                    device,
                    output,
                    fp,
                    candidates[tag],
                )
    items = [
        {
            "variant": tag,
            "weights": f"{tag}/weights.pt",
            "weights_sha256": r["weights_sha256"],
            "validation": r["selected_epoch"],
        }
        for tag, r in reports.items()
    ]
    winner = max(items, key=lambda r: rank(r["validation"]))
    kd = max(items[1:], key=lambda r: rank(r["validation"]))
    atomic_json(
        output / "selected.json",
        {
            **winner,
            "validation_selected_kd": kd["variant"],
            "run_fingerprint": fp,
            "training_protocol": PROTOCOL,
            "manifest_sha256": original["manifest_sha256"],
            "candidates": items,
        },
    )
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.output, torch.device(args.device))
