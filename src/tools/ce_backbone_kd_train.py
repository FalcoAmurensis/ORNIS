"""Apply the three original 50-species BirdTrace objectives to the selected CE backbone."""

import json
import math
import time
from pathlib import Path

import ce_backbone_b3 as b3
import ce_backbone_train as ce_study
import torch
import torchvision
from ce_backbone_data import MANIFEST_SHA, ROSTER
from expanded_kd_cache import open_cache
from filelock import FileLock
from train_baseline import PREPROCESS, ROOT, evaluate, prepare
from train_birdtrace_kd import (
    atomic_json,
    batch_summary,
    canonical_teacher,
    distill_batch,
    restore_rng,
    rng_state,
)
from train_birdtrace_kd_ft50 import atomic_torch_save
from train_phase_experiments import epoch_result, predictions, rank, read, snapshot

DEFAULT_TEACHER_CACHE = ROOT / "workspace/birdtrace-kd-cache/expansion-50/full"
CALIBRATION = (
    ROOT / "bird_baseline/experiments/expansion-50-birdtrace-kd/calibration.json"
)
CALIBRATION_SHA = "cc6c59b791b0b5bf06c2806568053a66b061073e28113534c8a1487eca775e44"
TEACHER_CACHE_SHA = "201fb259f5f75db0d80caba20391aff12fca69f272b92e3156cbce9b2c44fa0b"
ARMS = ("KD01B2", "KD02B2", "KD03B2")
BACKBONES = ("mobilenet_v2", "efficientnet_b0", "efficientnet_b2", b3.BACKBONE)


def coefficients(arm):
    """Use the training-only calibration archived with the original 50-way experiment."""
    if arm not in ARMS:
        raise ValueError(f"Unknown distillation arm: {arm}")
    if ce_study._file_digest(CALIBRATION) != CALIBRATION_SHA:
        raise ValueError("Archived 50-species calibration hash differs")
    archived = read(CALIBRATION)
    if archived["split"] != "train":
        raise ValueError("Expected the archived training-split calibration")
    return {
        "temperature": archived["temperature"],
        "alpha": archived["alpha"] if arm in ("KD01B2", "KD03B2") else 0.0,
        "beta": archived["beta"] if arm in ("KD02B2", "KD03B2") else 0.0,
    }


def _open_targets(path, rows, keys):
    return {
        s: open_cache(path, s, rows[s], keys, MANIFEST_SHA, taxonomy_path=ROSTER)
        for s in ("train", "val")
    }


def _kd_epoch(
    model,
    stage,
    epoch,
    seed,
    pixels,
    labels,
    frozen,
    opt,
    ce,
    batch_size,
    device,
    targets,
    knobs,
):
    # The per-seed permutations and transform flags are exactly those of the concurrent CE control.
    model.eval()
    model.classifier.train()
    n = len(labels)
    order, flips = ce_study._schedule(seed, stage, epoch, n)
    sums = torch.zeros(7, dtype=torch.float64, device=device)
    for ids in order.split(batch_size):
        opt.zero_grad(set_to_none=True)
        if stage == ce_study.PROBE:
            source_ids, views = ids % n, ids >= n
            features = frozen["train"][ids].to(device)
        else:
            source_ids, views = ids, flips[ids]
            batch = pixels[ids]
            batch[views] = batch[views].flip(-1)
            features = model.pooled_features(prepare(batch, device))
        logits = model.classify(features)
        loss = distill_batch(
            logits,
            features,
            labels[source_ids].to(device),
            source_ids,
            views,
            targets,
            ce,
            knobs,
            sums,
        )
        loss.backward()
        opt.step()
    summary = batch_summary(sums, len(order))
    # The archived summary assumes batch 32. Keep reduced test runs' accounting exact too.
    steps = math.ceil(len(order) / batch_size)
    summary.update(
        optimizer_steps=steps,
        steps=steps,
        last_batch_size=(len(order) - 1) % batch_size + 1,
        mean_ce=summary["ce"],
    )
    return summary


def _identities(backbone, rows, weights_path, device, batch_size):
    row_sha = ce_study._digest(
        {
            s: [
                (r["photo_id"], r["sha256"], r["class_index"], r["group_id"])
                for r in rows[s]
            ]
            for s in ("train", "val")
        }
    )
    runtime = {
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "cudnn_version": torch.backends.cudnn.version(),
        "matmul_tf32": False,
        "cudnn_tf32": True,
        "dtype": "float32",
        "amp": False,
        "deterministic_algorithms": True,
    }
    pretrained_sha = ce_study._file_digest(weights_path)
    if backbone == b3.BACKBONE and pretrained_sha != b3.WEIGHTS_SHA256:
        raise ValueError("EfficientNet-B3 ImageNet1K V1 initialization hash differs")
    ce_source_sha = ce_study._file_digest(ce_study.__file__)
    # Same feature key as the frozen CE experiment, so the very same ImageNet embeddings can be reused.
    feature_key = ce_study._digest(
        [
            ce_source_sha,
            row_sha,
            backbone,
            pretrained_sha,
            batch_size,
            runtime,
            PREPROCESS,
        ]
    )
    here = Path(__file__)
    source_hashes = {
        name: ce_study._file_digest(here.with_name(name + ".py"))
        for name in (
            "ce_backbone_kd_train",
            "birdtrace_kd_loss",
            "train_birdtrace_kd",
            "expanded_kd_cache",
        )
    }
    if backbone == b3.BACKBONE:
        source_hashes["ce_backbone_b3"] = ce_study._file_digest(b3.__file__)
    return feature_key, {
        "rows_sha256": row_sha,
        "runtime": runtime,
        "pretrained_sha256": pretrained_sha,
        "ce_source_sha256": ce_source_sha,
        "source_sha256": source_hashes["ce_backbone_kd_train"],
        "source_hashes": source_hashes,
        "teacher_cache_sha256": TEACHER_CACHE_SHA,
        "calibration_sha256": CALIBRATION_SHA,
    }


def _fit(
    model,
    labels,
    images,
    keys,
    targets,
    knobs,
    *,
    arm,
    seed,
    device,
    batch_size,
    limits,
    patience,
    output,
    state,
    fingerprint,
    cache_dir,
    feature_key,
):
    y = labels["train"].to(device)
    ce = torch.nn.CrossEntropyLoss(weight=len(y) / (len(keys) * y.bincount().float()))
    history = state.get("history", [])
    best, best_state = state.get("best"), state.get("best_state")
    stale, highest_ft = state.get("stale", 0), state.get("highest_ft", -math.inf)
    feature_info, setup_seconds = (
        state.get("feature_cache"),
        state.get("setup_seconds", 0.0),
    )
    peak = state.get("peak_vram_bytes")
    for stage, limit in limits:
        start_epoch = 1 + sum(r["stage"] == stage for r in history)
        if start_epoch > limit or (stage == ce_study.FT and stale >= patience):
            continue
        frozen = None
        if stage == ce_study.PROBE:
            frozen, feature_info = ce_study._features(
                model, images, batch_size, device, cache_dir, feature_key
            )
            setup_seconds += feature_info["elapsed_seconds"]
        opt = ce_study._optimizer(model, stage)
        if state.get("stage") == stage:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            restore_rng(state["rng"], device)
            state = {}
        elif stage == ce_study.FT:
            model.load_state_dict(best_state)
            if state:
                restore_rng(state["rng"], device)
                state = {}
        trainable = sum(
            p.numel() for group in opt.param_groups for p in group["params"]
        )
        for epoch in range(start_epoch, limit + 1):
            started = time.monotonic()
            training = _kd_epoch(
                model,
                stage,
                epoch,
                seed,
                images["train"],
                labels["train"],
                frozen,
                opt,
                ce,
                batch_size,
                device,
                targets["train"],
                knobs,
            )
            scores = ce_study._stage_scores(
                model, stage, images, frozen, labels, keys, batch_size, device
            )
            if not all(math.isfinite(s["loss"]) for s in scores.values()):
                raise FloatingPointError(f"Nonfinite evaluation at {stage}/{epoch}")
            entry = epoch_result(scores["val"], stage, epoch)
            if best is None or rank(entry) > rank(best):
                best, best_state = entry, snapshot(model)
            if stage == ce_study.FT:
                stale = 0 if entry["macro_f1"] > highest_ft else stale + 1
                highest_ft = max(highest_ft, entry["macro_f1"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = max(peak or 0, torch.cuda.max_memory_allocated(device))
            record = dict(
                entry,
                arm=arm,
                train=scores["train"],
                validation=scores["val"],
                optimizer_batches=training,
                trainable_parameters=trainable,
                elapsed_seconds=time.monotonic() - started,
                peak_vram_bytes=peak,
            )
            history.append(record)
            atomic_torch_save(
                output / "resume.pt",
                {
                    "stage": stage,
                    "epoch": epoch,
                    "fingerprint": fingerprint,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": rng_state(device),
                    "history": history,
                    "best": best,
                    "best_state": best_state,
                    "stale": stale,
                    "highest_ft": highest_ft,
                    "feature_cache": feature_info,
                    "setup_seconds": setup_seconds,
                    "peak_vram_bytes": peak,
                },
            )
            atomic_json(output / "progress.json", record)
            print(json.dumps(dict(arm=arm, seed=seed, **entry)), flush=True)
            if stage == ce_study.FT and stale >= patience:
                break
        del opt, frozen
    model.load_state_dict(best_state)
    model.eval()
    epoch_seconds = sum(r["elapsed_seconds"] for r in history)
    resources = {
        "total_training_seconds": setup_seconds + epoch_seconds,
        "probe_feature_seconds": setup_seconds,
        "feature_cache": feature_info,
        "epoch_seconds": epoch_seconds,
        "peak_vram_bytes": peak,
        "inference_parameters": sum(p.numel() for p in model.parameters()),
    }
    return (
        best,
        best_state,
        history,
        resources,
        "patience" if stale >= patience else "epoch_limit",
    )


def train_kd_run(
    *,
    arm,
    backbone,
    seed,
    rows,
    keys,
    images,
    output,
    weights_path,
    device="cuda",
    probe_epochs=24,
    ft_epochs=30,
    patience=5,
    batch_size=32,
    cache_dir=None,
    fingerprint=None,
    teacher_cache=DEFAULT_TEACHER_CACHE,
    resume=True,
):
    """Train from ImageNet on train+val only; the study driver freezes the eligible CE winner."""
    if (
        backbone not in BACKBONES
        or min(probe_epochs, ft_epochs, patience, batch_size) < 1
    ):
        raise ValueError("Invalid backbone or training limits")
    if backbone == b3.BACKBONE:
        b3.register_b3()
    knobs = coefficients(arm)
    if ce_study._file_digest(Path(teacher_cache) / "cache.json") != TEACHER_CACHE_SHA:
        raise ValueError("Teacher cache differs from the archived 50-species cache")
    ce_study.configure_runtime()
    device, output = torch.device(device), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".kd-training.lock"), timeout=0):
        feature_key, identity = _identities(
            backbone, rows, weights_path, device, batch_size
        )
        run_fp = ce_study._digest(
            [
                feature_key,
                identity,
                fingerprint,
                keys,
                arm,
                knobs,
                seed,
                probe_epochs,
                ft_epochs,
                patience,
            ]
        )
        result_path, weights, val_path = (
            output / "metrics.json",
            output / "weights.pt",
            output / "val_predictions.json",
        )
        if result_path.is_file():
            report = read(result_path)
            if (
                report["fingerprint"] != run_fp
                or ce_study._file_digest(weights) != report["weights_sha256"]
                or ce_study._file_digest(val_path) != report["val_predictions_sha256"]
            ):
                raise ValueError(
                    f"Completed run differs from its inputs or recorded outputs: {output}"
                )
            return report
        state, checkpoint = {}, output / "resume.pt"
        if checkpoint.is_file():
            if not resume:
                raise FileExistsError(checkpoint)
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if state["fingerprint"] != run_fp:
                raise ValueError(f"Refusing incompatible KD continuation: {checkpoint}")
        targets = _open_targets(Path(teacher_cache), rows, keys)
        labels = {
            s: torch.tensor([r["class_index"] for r in rows[s]], dtype=torch.long)
            for s in ("train", "val")
        }
        for s, y in labels.items():
            x = images[s]
            if (
                x.dtype != torch.uint8
                or tuple(x.shape) != (len(y), 3, PREPROCESS["size"], PREPROCESS["size"])
                or set(y.tolist()) != set(range(len(keys)))
            ):
                raise ValueError(f"Unexpected {s} pixels or class membership")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(seed)
        model = ce_study.build_model(
            backbone, len(keys), weights_path=weights_path, seed=seed
        ).to(device)
        best, best_state, history, resources, reason = _fit(
            model,
            labels,
            images,
            keys,
            targets,
            knobs,
            arm=arm,
            seed=seed,
            device=device,
            batch_size=batch_size,
            limits=((ce_study.PROBE, probe_epochs), (ce_study.FT, ft_epochs)),
            patience=patience,
            output=output,
            state=state,
            fingerprint=run_fp,
            cache_dir=cache_dir,
            feature_key=feature_key,
        )
        logits = ce_study._forward_in_batches(
            model, images["val"], batch_size, device, pixels=True
        )
        validation = evaluate(logits, labels["val"], keys)
        validation["teacher_agreement"] = float(
            (logits.argmax(1) == canonical_teacher(targets["val"], len(logits)))
            .double()
            .mean()
        )
        if validation["macro_f1"] != best["macro_f1"] or not math.isclose(
            validation["loss"], best["loss"], abs_tol=2e-6, rel_tol=1e-5
        ):
            raise RuntimeError(
                "KD checkpoint does not reproduce its validation selection"
            )
        atomic_torch_save(weights, best_state)
        atomic_json(val_path, predictions(logits, rows["val"], keys))
        report = {
            "status": "completed",
            "study_fingerprint": fingerprint,
            "fingerprint": run_fp,
            "seed": seed,
            "arm": arm,
            "variant": arm,
            "backbone": backbone,
            "class_order": keys,
            **identity,
            "coefficients": knobs,
            "selected_epoch": best,
            "validation": validation,
            "history": history,
            "stop_reason": reason,
            "stopped_epoch": sum(r["stage"] == ce_study.FT for r in history),
            "weights_sha256": ce_study._file_digest(weights),
            "val_predictions_sha256": ce_study._file_digest(val_path),
            "resources": resources,
        }
        atomic_json(result_path, report)
        checkpoint.unlink(missing_ok=True)
        return report
