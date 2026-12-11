"""Train four matched BirdTrace KD arms with a new ordered class roster and dataset."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from birdtrace_kd_loss import calibrate
from filelock import FileLock
from train_baseline import BATCH_SIZE, PREPROCESS, PROBE_EPOCHS, read_rgb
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
    write_json,
)
from train_birdtrace_kd_ft50 import OptimizerCheckpoint, atomic_torch_save
from train_birdtrace_kd_patience import CheckpointMonitor, PatienceReached


def manifest_rows(raw, keys):
    rows = {s: [] for s in ("train", "val", "test")}
    groups, observations = {}, {}
    photos, files, originals = set(), set(), set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s, i = r["split"], r["class_index"]
        if s not in rows or not 0 <= i < len(keys) or r["training_label"] != keys[i]:
            raise ValueError(f"Invalid split or class for photo {r['photo_id']}")
        if not r["group_id"] or groups.setdefault(r["group_id"], s) != s:
            raise ValueError(f"Group crosses splits: {r['group_id']}")
        obs = r.get("observation_id")
        if obs is not None:
            identity = (r["source"], str(obs))
            if observations.setdefault(identity, s) != s:
                raise ValueError(f"Observation crosses splits: {identity}")
        for seen, value in (
            (photos, str(r["photo_id"])),
            (files, r["sha256"]),
            (originals, r.get("source_sha256") or r["sha256"]),
        ):
            if not value or value in seen:
                raise ValueError(f"Duplicate photo or asset: {r['photo_id']}")
            seen.add(value)
        rows[s].append(r)
    for s, group in rows.items():
        if {r["training_label"] for r in group} != set(keys):
            raise ValueError(f"{s} must contain examples of each requested class")
    return rows


def decode_split(rows, root, scratch, name):
    root = root.resolve()

    def decode(r):
        path = (root / r["relative_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Image outside data root: {path}")
        raw = path.read_bytes()
        if digest(raw) != r["sha256"]:
            raise ValueError(f"Image SHA-256 mismatch: {path}")
        return read_rgb(raw, PREPROCESS).numpy()

    pixels = np.memmap(
        scratch / (name + ".uint8"),
        mode="w+",
        dtype=np.uint8,
        shape=(len(rows), 3, PREPROCESS["size"], PREPROCESS["size"]),
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), 128):
            for index, img in enumerate(
                pool.map(decode, rows[start : start + 128]), start
            ):
                pixels[index] = img
    pixels.flush()
    print(f"Verified {name} pixels: {len(rows)}", flush=True)
    return torch.from_numpy(pixels)


def epoch_summary(record):
    summary = record.copy()
    for s in ("train", "validation"):
        summary[s] = {
            k: v
            for k, v in record[s].items()
            if k not in ("confusion_true_rows_predicted_columns", "per_class")
        }
    return summary


def train_arm(
    args,
    arm,
    fp,
    model,
    initial,
    frozen,
    start_rng,
    rows,
    images,
    labels,
    keys,
    ce,
    caches,
    teachers,
    knobs,
):
    path = args.output / "resume" / (arm + ".pt")
    path.parent.mkdir(exist_ok=True)
    start = read(args.output / "controls.json")
    model.load_state_dict(initial)
    restore_rng(start_rng, args.device)

    def log(record):
        result = dict(
            epoch_result(record, record["stage"], record["epoch"]), variant=arm
        )
        atomic_json(args.output / "progress.json", result)
        print(json.dumps(result), flush=True)

    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fp or saved["variant"] != arm:
            raise ValueError(f"Incompatible continuation {path}")
        probe = (saved["selected_probe"], initial, saved["probe_history"])
        monitor = CheckpointMonitor(probe)
        vars(monitor).update(saved["monitor"])
        ft = saved["ft"]
        last_model, adam = saved["last_model"], saved["optimizer"]
        restore_rng(saved["rng"], args.device)
        print(f"{arm} resuming after FT epoch {len(ft)}", flush=True)
    else:
        probe = head_epochs(
            model,
            frozen,
            labels,
            caches["train"],
            ce,
            keys,
            args.device,
            args.probe_epochs,
            teachers,
            knobs,
            log,
        )
        probe = (probe[0], probe[1], [epoch_summary(r) for r in probe[2]])
        monitor = CheckpointMonitor(probe)
        ft, last_model, adam = [], probe[1], None
    offset = len(ft)

    def after_epoch(record):
        entry = dict(epoch_summary(record), epoch=offset + record["epoch"])
        ft.append(entry)
        monitor.observe(model, entry)
        atomic_torch_save(
            path,
            {
                "fingerprint": fp,
                "variant": arm,
                "selected_probe": probe[0],
                "probe_history": probe[2],
                "last_model": snapshot(model),
                "optimizer": capture.optimizer.state_dict(),
                "rng": rng_state(args.device),
                "monitor": vars(monitor),
                "ft": ft,
            },
        )
        log(entry)
        if monitor.stale >= args.patience:
            raise PatienceReached

    if offset < args.ft_epochs and monitor.stale < args.patience:
        with OptimizerCheckpoint(adam) as capture:
            try:
                finetune(
                    model,
                    (monitor.best, last_model, []),
                    images,
                    labels,
                    caches["train"],
                    ce,
                    keys,
                    args.device,
                    args.ft_epochs - offset,
                    teachers,
                    knobs,
                    after_epoch,
                )
            except PatienceReached:
                pass
    monitor.restore(model)
    from train_birdtrace_kd import epoch_metrics

    val_logits = run_chunks(model, images["val"], args.device)
    val = epoch_metrics(val_logits, labels["val"], keys, teachers["val"])
    if val["macro_f1"] != monitor.best["macro_f1"] or not np.isclose(
        val["loss"], monitor.best["loss"], atol=2e-6, rtol=1e-5
    ):
        raise ValueError(f"Selected {arm} validation score did not replay")
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        d = Path(tmp) / arm
        d.mkdir()
        torch.save(monitor.state, d / "weights.pt")
        sha = digest((d / "weights.pt").read_bytes())
        report = {
            "variant": arm,
            "run_fingerprint": fp,
            "manifest_sha256": start["manifest_sha256"],
            "weights_sha256": sha,
            "coefficients": knobs,
            "selected_epoch": monitor.best,
            "selected_probe": probe[0],
            "validation": val,
            "history": probe[2] + ft,
            "stopped_epoch": len(ft),
            "stop_reason": "patience"
            if monitor.stale >= args.patience
            else "epoch_limit",
            "arm_elapsed_seconds": sum(r["elapsed_seconds"] for r in probe[2] + ft),
        }
        write_json(d / "metrics.json", report)
        write_json(
            d / "val_predictions.json", predictions(val_logits, rows["val"], keys)
        )
        d.rename(args.output / arm)
    path.unlink(missing_ok=True)
    return report


def run(args):
    from evaluate_expanded_kd import evaluate_selection
    from expanded_kd_cache import open_cache

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if min(args.probe_epochs, args.ft_epochs, args.patience) < 1:
        raise ValueError("Epoch counts and patience must be positive")
    args.device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    classes = read(args.taxonomy)["classes"]
    keys = [r["key"] for r in classes]
    if len(set(keys)) != len(keys) or [r["index"] for r in classes] != list(
        range(len(keys))
    ):
        raise ValueError("Roster class keys and indices must be unique and ordered")
    raw = args.manifest.read_bytes()
    manifest_sha = digest(raw)
    rows = manifest_rows(raw, keys)
    labels = {s: torch.tensor([r["class_index"] for r in rs]) for s, rs in rows.items()}
    sha = hashlib.sha256()
    for path in (
        args.manifest,
        args.taxonomy,
        args.cache / "cache.json",
        CONFIG,
        LOCK,
        Path(__file__),
        *(
            Path(__file__).with_name(n + ".py")
            for n in (
                "train_birdtrace_kd",
                "birdtrace_kd_loss",
                "train_baseline",
                "train_large_baseline",
                "train_phase_experiments",
                "train_birdtrace_kd_patience",
                "train_birdtrace_kd_ft50",
            )
        ),
    ):
        sha.update(path.read_bytes())
    sha.update(
        f"{args.probe_epochs}:{args.ft_epochs}:{args.patience}:{args.device}:{torch.__version__}".encode()
    )
    fp = sha.hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    controls = args.output / "controls.json"
    if controls.exists() and read(controls)["run_fingerprint"] != fp:
        raise ValueError(
            f"Existing output uses another recipe or dataset: {args.output}"
        )
    split_counts = {
        s: dict(Counter(r["training_label"] for r in rs)) for s, rs in rows.items()
    }
    atomic_json(
        controls,
        {
            "run_fingerprint": fp,
            "manifest_sha256": manifest_sha,
            "taxonomy_sha256": digest(args.taxonomy.read_bytes()),
            "cache_metadata_sha256": digest((args.cache / "cache.json").read_bytes()),
            "seed": 42,
            "batch_size": BATCH_SIZE,
            "probe_epochs": args.probe_epochs,
            "max_ft_epochs": args.ft_epochs,
            "patience": args.patience,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(args.device)
            if args.device.type == "cuda"
            else str(args.device),
            "optimizer": "AdamW",
            "probe_lr": 0.003,
            "backbone_lr": 3e-5,
            "head_ft_lr": 3e-4,
            "weight_decay": 0.01,
            "class_order": keys,
            "split_images_by_class": split_counts,
            "test_used_for_selection": False,
            "selection": "maximum validation macro-F1 then minimum validation CE",
        },
    )
    reports = {t: completed(args.output, t, fp) for t in ARMS}
    with tempfile.TemporaryDirectory(prefix="birds-expanded-pixels-") as tmp:
        scratch = Path(tmp)
        images = {
            s: decode_split(rows[s], args.image_root, scratch, s)
            for s in ("train", "val")
        }
        caches = {
            s: open_cache(
                args.cache, s, rows[s], keys, manifest_sha, taxonomy_path=args.taxonomy
            )
            for s in images
        }
        if not all(reports.values()):
            teachers = {s: canonical_teacher(caches[s], len(rows[s])) for s in images}
            cfg = read(CONFIG)
            model = build_model(keys, args.device, read(LOCK))
            initial = snapshot(model)
            frozen = (
                torch.cat(
                    [
                        run_chunks(
                            model.features,
                            images["train"],
                            args.device,
                            features=True,
                            flip=f,
                        )
                        for f in (False, True)
                    ]
                ).to(args.device),
                run_chunks(
                    model.features, images["val"], args.device, features=True
                ).to(args.device),
            )
            start_rng = rng_state(args.device)
            y = labels["train"].to(args.device)
            ce = torch.nn.CrossEntropyLoss(
                weight=len(y) / (len(keys) * y.bincount().float())
            )
            calibration_file = args.output / "calibration.json"
            if calibration_file.is_file():
                calibration = read(calibration_file)
                if calibration["run_fingerprint"] != fp:
                    raise ValueError("Calibration inputs changed")
            else:
                anchor, _, _ = head_epochs(
                    model,
                    frozen,
                    labels,
                    None,
                    ce,
                    keys,
                    args.device,
                    args.probe_epochs,
                )
                calibration = calibrate(
                    model,
                    images["train"],
                    labels["train"],
                    caches["train"],
                    ce,
                    args.device,
                    cfg,
                )
                calibration.update(run_fingerprint=fp, anchor=anchor)
                atomic_json(calibration_file, calibration)
            for arm in ARMS:
                if reports[arm] is None:
                    knobs = {
                        "temperature": calibration["temperature"],
                        "alpha": calibration["alpha"]
                        if cfg["arms"][arm]["logit"]
                        else 0.0,
                        "beta": calibration["beta"]
                        if cfg["arms"][arm]["relational"]
                        else 0.0,
                    }
                    reports[arm] = train_arm(
                        args,
                        arm,
                        fp,
                        model,
                        initial,
                        frozen,
                        start_rng,
                        rows,
                        images,
                        labels,
                        keys,
                        ce,
                        caches,
                        teachers,
                        knobs,
                    )
            del frozen, model, teachers
        candidates = [
            {
                "variant": t,
                "validation": r["selected_epoch"],
                "weights": f"{t}/weights.pt",
                "weights_sha256": r["weights_sha256"],
            }
            for t, r in reports.items()
        ]
        best = max(candidates, key=lambda c: rank(c["validation"]))
        best_kd = max(candidates[1:], key=lambda c: rank(c["validation"]))
        selection = dict(
            best,
            validation_selected_kd=best_kd["variant"],
            candidates=candidates,
            run_fingerprint=fp,
            manifest_sha256=manifest_sha,
        )
        atomic_json(args.output / "selected.json", selection)
        images["test"] = decode_split(rows["test"], args.image_root, scratch, "test")
        evaluate_selection(args, rows, images, labels, caches, classes, selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--probe-epochs", type=int, default=PROBE_EPOCHS)
    parser.add_argument("--ft-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".training.lock"), timeout=0):
        run(args)
