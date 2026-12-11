"""Extend KD02/KD03 from their pinned probe with 50 FT epochs and patience seven."""

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from birdtrace_kd_cache import open_cache
from torch.optim.optimizer import register_optimizer_step_pre_hook
from train_birdtrace_kd import (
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
from train_birdtrace_kd_patience import (
    BASE,
    CheckpointMonitor,
    PatienceReached,
    source_fingerprint,
)
from train_birdtrace_kd_patience import OUTPUT as SOURCE

ARMS = ("KD02", "KD03")
PROTOCOL, LIMIT, PATIENCE = "ft50-p7", 50, 7
OUTPUT = BASE.parent / (BASE.name + "-" + PROTOCOL)
PINNED = {
    "selected.json": "7053208b6564d4330c370a787e0aad32df05ec3ccbb73158650f0c6f8858a049",
    "controls.json": "133fddd1694d08a112d717978f528a1b360a64710d58a5a1b57e8865290e7af3",
    "calibration.json": "27583c4116800d25a24e8374f99b051050df48b0a9c6474f5b018f5508f84261",
    "shared-probes/KD00.pt": "930fbb0e7fb6d3bf97f47be20601edba4cbb3fe46afda3f06699bba9a90f0961",
    "shared-probes/KD01.pt": "2238926fe9522961229f9d394b02181d02d75108c6f2133010607647acc65286",
    "KD02/metrics.json": "04e9810b9716514084f0fb820f36d7707447777538aafb9b9a26925326f0978e",
    "KD03/metrics.json": "6b4bcc229b5228c98a4569e30d2e2e3a8c338a7a813b8991cb44e34429227492",
}


class SevenEpochMonitor(CheckpointMonitor):
    def observe(self, model, record):
        super().observe(model, record)
        return self.stale >= PATIENCE


class OptimizerCheckpoint:
    """Capture the native FT optimizer and optionally restore it before its first update."""

    def __init__(self, initial=None):
        self.initial = initial
        self.optimizer = None

    def __enter__(self):
        self.hook = register_optimizer_step_pre_hook(self.first_step)
        return self

    def first_step(self, opt, args, kwargs):
        if self.optimizer is None:
            if self.initial is not None:
                opt.load_state_dict(self.initial)
                self.initial = None
            self.optimizer = opt
        elif self.optimizer is not opt:
            raise RuntimeError(
                "More than one optimizer inside the native fine-tuning stage"
            )

    def __exit__(self, *_):
        self.hook.remove()


def verify_sources(cfg):
    for name, expected in PINNED.items():
        if digest((SOURCE / name).read_bytes()) != expected:
            raise ValueError(f"FT30 reference digest mismatch: {name}")
    controls = read(SOURCE / "controls.json")
    if (
        source_fingerprint(cfg, ROOT / cfg["cache"], read(BASE / "controls.json"))
        != controls["run_fingerprint"]
    ):
        raise ValueError("FT30/FT8 recipe or original data changed")
    selected = read(SOURCE / "selected.json")
    for candidate in selected["candidates"]:
        if (
            candidate["variant"] in ARMS
            and digest((SOURCE / candidate["weights"]).read_bytes())
            != candidate["weights_sha256"]
        ):
            raise ValueError(
                f"FT30 selected weights changed for {candidate['variant']}"
            )
    sha = hashlib.sha256(Path(__file__).read_bytes())
    sha.update(controls["run_fingerprint"].encode())
    sha.update(json.dumps(PINNED, sort_keys=True).encode())
    return sha.hexdigest(), controls


def atomic_torch_save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def run_arm(
    tag, model, rows, images, labels, keys, cache, teachers, ce, device, output, fp
):
    reference = read(SOURCE / tag / "metrics.json")
    group = reference["shared_probe"]
    head_file = f"shared-probes/{group}.pt"
    head = torch.load(SOURCE / head_file, map_location="cpu", weights_only=True)
    if (
        head["fingerprint"] != reference["run_fingerprint"]
        or head["best"] != reference["selected_probe"]
        or head["group"] != group
        or reference["fine_tune_epochs"] != 30
    ):
        raise ValueError("FT30 selected probe or training trajectory inconsistent")
    probe_history = reference["history"][:24]
    probe = (head["best"], head["state"], probe_history)
    monitor = SevenEpochMonitor(probe)
    checkpoint = output / "resume" / f"{tag}.pt"
    journal = output / "progress" / tag
    journal.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(exist_ok=True)
    ft, matched = [], None
    last_model, initial_adam, initial_rng = head["state"], None, head["post_probe_rng"]
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["run_fingerprint"] != fp or saved["variant"] != tag:
            raise ValueError("Incompatible FT continuation checkpoint")
        ft, matched = saved["ft"], saved["matched"]
        for field, value in saved["monitor"].items():
            setattr(monitor, field, value)
        last_model, initial_adam, initial_rng = (
            saved["last_model"],
            saved["optimizer"],
            saved["rng"],
        )
        print(f"{tag} resuming after epoch {len(ft)}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    restore_rng(initial_rng, device)
    start = len(ft)
    reference_weights = SOURCE / tag / "weights.pt"

    def record(entry):
        nonlocal matched
        record = dict(entry, epoch=start + entry["epoch"])
        epoch = record["epoch"]
        if epoch <= 30:
            old = reference["history"][24 + epoch - 1]
            different = [
                k for k in record if k != "elapsed_seconds" and record[k] != old[k]
            ]
            if different or set(old) != set(record):
                raise ValueError(f"FT30 {tag} epoch {epoch} diverged: {different}")
        if epoch == reference["selected_epoch"]["epoch"]:
            expected = torch.load(
                reference_weights, map_location="cpu", weights_only=True
            )
            actual = model.state_dict()
            if actual.keys() != expected.keys() or any(
                not torch.equal(t.cpu(), expected[k]) for k, t in actual.items()
            ):
                raise ValueError(
                    f"{tag} differs from FT30 selected weights at epoch {epoch}"
                )
            matched = {
                "epoch": epoch,
                "tensors": len(expected),
                "unequal_tensors": 0,
                "reference_sha256": reference["weights_sha256"],
            }
        ft.append(record)
        stop = monitor.observe(model, record)
        atomic_torch_save(
            checkpoint,
            {
                "variant": tag,
                "training_protocol": PROTOCOL,
                "run_fingerprint": fp,
                "ft": ft,
                "matched": matched,
                "last_model": snapshot(model),
                "optimizer": capture.optimizer.state_dict(),
                "rng": rng_state(device),
                "monitor": vars(monitor),
            },
        )
        progress = {
            **epoch_result(record, "full-uniform", epoch),
            "variant": tag,
            "stale_epochs": monitor.stale,
            "best_checkpoint_epoch": monitor.best["epoch"],
            "elapsed_seconds": record["elapsed_seconds"],
            "reference_epochs_replayed": min(30, epoch),
        }
        atomic_json(journal / f"epoch-{epoch:02d}.json", record)
        atomic_json(output / "progress.json", progress)
        print(json.dumps(progress), flush=True)
        if stop:
            raise PatienceReached

    # Keep the native mini-batch loop, optimizer, dropout and augmentations intact.
    # Full state plus CPU/CUDA RNG permits interruption after any complete FT epoch.
    for saved_record in ft:
        saved_path = journal / f"epoch-{saved_record['epoch']:02d}.json"
        if not saved_path.exists():
            atomic_json(saved_path, saved_record)
    if start < LIMIT and monitor.stale < PATIENCE:
        with OptimizerCheckpoint(initial_adam) as capture:
            try:
                finetune(
                    model,
                    (monitor.best, last_model, []),
                    images,
                    labels,
                    cache,
                    ce,
                    keys,
                    device,
                    LIMIT - start,
                    teachers,
                    reference["coefficients"],
                    record,
                )
            except PatienceReached:
                pass
    monitor.restore(model)
    logits = run_chunks(model, images["val"], device)
    val = epoch_metrics(logits, labels["val"], keys, teachers["val"])
    if rank(val) != rank(monitor.best) or matched is None:
        raise ValueError(
            "Restored validation result or FT30 selected checkpoint did not reproduce"
        )
    report = {
        **{
            k: reference[k]
            for k in (
                "variant",
                "manifest_sha256",
                "coefficients",
                "learning_rates",
                "student_only",
                "smoke",
                "selected_probe",
            )
        },
        "training_protocol": PROTOCOL,
        "run_fingerprint": fp,
        "selected_epoch": monitor.best,
        "validation": val,
        "history": [*probe_history, *ft],
        "probe_epochs": 24,
        "fine_tune_epochs": len(ft),
        "stopped_epoch": len(ft),
        "max_ft_epochs": LIMIT,
        "patience": PATIENCE,
        "min_delta": 0.0,
        "stop_reason": "patience" if monitor.stale >= PATIENCE else "epoch_limit",
        "best_monitor_epoch": monitor.highest_ft_epoch,
        "stale_epochs_at_stop": monitor.stale,
        "shared_probe": group,
        "shared_probe_sha256": PINNED[head_file],
        "shared_probe_wall_seconds": 0.0,
        "probe_history_source": str((SOURCE / tag / "metrics.json").relative_to(ROOT)),
        "prefix_replay": {
            "head_epochs": 24,
            "ft_epochs": min(30, len(ft)),
            "numeric_epoch_metrics_exact": True,
            "selected_reference_state_replay": matched,
            "reference_run_fingerprint": reference["run_fingerprint"],
        },
        "arm_elapsed_seconds": sum(e["elapsed_seconds"] for e in ft),
        "cuda_memory_bytes": {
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
        write_json(
            stage / "model.json",
            {
                **read(SOURCE / tag / "model.json"),
                "weights_sha256": report["weights_sha256"],
            },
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


def run(device):
    cfg, lock = read(CONFIG), read(LOCK)
    fp, previous = verify_sources(cfg)
    calibration = read(SOURCE / "calibration.json")
    if (calibration["temperature"], calibration["alpha"], calibration["beta"]) != (
        4,
        0.1,
        10,
    ):
        raise ValueError("Calibration coefficients changed")
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    if (output / "controls.json").exists() and read(output / "controls.json")[
        "run_fingerprint"
    ] != fp:
        raise ValueError("FT50 output belongs to a different run")
    reports = {tag: completed(output, tag, fp) for tag in ARMS}
    if not all(reports.values()):
        atomic_json(
            output / "controls.json",
            {
                **previous,
                "training_protocol": PROTOCOL,
                "run_fingerprint": fp,
                "reference_run_fingerprint": previous["run_fingerprint"],
                "epochs": [24, LIMIT],
                "patience": PATIENCE,
                "arms": list(ARMS),
                "source_files_sha256": PINNED,
            },
        )
        atomic_json(
            output / "calibration.json",
            {
                **calibration,
                "run_fingerprint": fp,
                "reference_run_fingerprint": previous["run_fingerprint"],
                "source": "FT30 frozen training-only calibration",
            },
        )
        random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        keys = previous["class_order"]
        with tempfile.TemporaryDirectory(prefix="birds-ft50-") as tmp:
            rows, images, labels = train_val_pixels(
                ROOT / cfg["manifest"], lock, Path(tmp), keys, False
            )
            caches = {
                s: open_cache(
                    ROOT / cfg["cache"], s, rows[s], keys, previous["manifest_sha256"]
                )
                for s in rows
            }
            teachers = {s: canonical_teacher(caches[s], len(rows[s])) for s in rows}
            model = build_model(keys, device, lock)
            y = labels["train"].to(device)
            ce = torch.nn.CrossEntropyLoss(
                weight=len(y) / (len(keys) * y.bincount(minlength=len(keys)).float())
            )
            for tag in ARMS:
                if not reports[tag]:
                    reports[tag] = run_arm(
                        tag,
                        model,
                        rows,
                        images,
                        labels,
                        keys,
                        caches["train"],
                        teachers,
                        ce,
                        device,
                        output,
                        fp,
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
    atomic_json(
        output / "selected.json",
        {
            **winner,
            "validation_selected_kd": winner["variant"],
            "run_fingerprint": fp,
            "training_protocol": PROTOCOL,
            "manifest_sha256": previous["manifest_sha256"],
            "candidates": items,
        },
    )
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(torch.device(args.device))
