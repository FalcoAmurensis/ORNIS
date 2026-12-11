"""Train a CE-only student on fixed train and validation inputs."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
import torchvision
from filelock import FileLock
from torch import nn
from torchvision import models
from train_baseline import PREPROCESS, evaluate, prepare
from train_birdtrace_kd import atomic_json, restore_rng, rng_state
from train_birdtrace_kd_ft50 import atomic_torch_save
from train_phase_experiments import epoch_result, predictions, rank, read, snapshot

ARCHITECTURES = {
    "mobilenet_v2": models.mobilenet_v2,
    "efficientnet_b0": models.efficientnet_b0,
    "efficientnet_b2": models.efficientnet_b2,
    "convnext_tiny": models.convnext_tiny,
}
PROBE = "linear_probe"
FT = "full-uniform"


def _file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def configure_runtime():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


class Student(nn.Module):
    """Expose the pretrained feature through the architecture's native pre-logit norm."""

    def __init__(self, native, num_classes, backbone):
        super().__init__()
        self.features = native.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_norm = (
            native.classifier[0] if backbone == "convnext_tiny" else nn.Identity()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2), nn.Linear(native.classifier[-1].in_features, num_classes)
        )

    def pooled_features(self, normalized):
        return self.pool_norm(self.pool(self.features(normalized))).flatten(1)

    def classify(self, features):
        return self.classifier(features)

    def forward(self, normalized):
        return self.classify(self.pooled_features(normalized))


def build_model(backbone, num_classes, *, weights_path=None, seed=42):
    """Pass the upstream 1000-way state for training or None to load a student state later."""
    if backbone not in ARCHITECTURES or num_classes < 1:
        raise ValueError(
            f"Invalid architecture or class count: {backbone}/{num_classes}"
        )
    with torch.random.fork_rng(devices=[]):
        # Construct on CPU without consuming or resetting the caller's CUDA RNG.
        torch.default_generator.manual_seed(seed)
        native = ARCHITECTURES[backbone](weights=None)
        if weights_path is not None:
            native.load_state_dict(
                torch.load(weights_path, weights_only=True, map_location="cpu")
            )
        return Student(native, num_classes, backbone)


def _optimizer(model, stage):
    train_backbone = stage == FT
    model.features.requires_grad_(train_backbone)
    model.pool_norm.requires_grad_(train_backbone)
    if train_backbone:
        groups = [
            {
                "params": list(model.features.parameters())
                + list(model.pool_norm.parameters()),
                "lr": 3e-5,
            },
            {"params": model.classifier.parameters(), "lr": 3e-4},
        ]
        return torch.optim.AdamW(groups, weight_decay=0.01)
    return torch.optim.AdamW(model.classifier.parameters(), lr=0.003, weight_decay=0.01)


def _check_frozen_buffers(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.named_buffers()
        if key.endswith(("running_mean", "running_var", "num_batches_tracked"))
    }


def smoke_batch(
    backbone, num_classes, weights_path, pixels, targets, *, device="cpu", seed=42
):
    """Check head/feature boundaries and actual optimizer updates with a real normalized input."""
    configure_runtime()
    device = torch.device(device)
    model = (
        build_model(backbone, num_classes, weights_path=weights_path, seed=seed)
        .to(device)
        .eval()
    )
    targets = torch.as_tensor(targets, dtype=torch.long, device=device)
    if len(targets) != len(pixels) or len(targets) < 1:
        raise ValueError("Smoke needs one matching input and target per sample")
    x = prepare(pixels, device)
    before_buffers = _check_frozen_buffers(model)
    # Exercise torchvision's own model.forward independently of the split training path.
    native = ARCHITECTURES[backbone](weights=None)
    native.features = model.features
    native.classifier[-1] = model.classifier[-1]
    if backbone == "convnext_tiny":
        native.classifier[0] = model.pool_norm
    native.to(device).eval()
    with torch.no_grad():
        features = model.pooled_features(x)
        logits = model(x)
        replay = model.classify(features)
        native_logits = native(x)
        if (
            logits.shape != (len(pixels), num_classes)
            or not torch.isfinite(logits).all()
        ):
            raise ValueError(f"Invalid smoke output: {logits.shape}")
        torch.testing.assert_close(replay, logits)
        torch.testing.assert_close(native_logits, logits)
    del native
    result = {
        "images": len(x),
        "logit_shape": list(logits.shape),
        "feature_shape": list(features.shape),
        "cached_direct_max_abs": float((logits - replay).abs().max()),
        "torchvision_direct_max_abs": float((native_logits - logits).abs().max()),
    }
    backbone_weight = next(p for p in model.features.parameters() if p.ndim >= 2)
    head_weight = model.classifier[-1].weight
    for stage in (PROBE, FT):
        opt = _optimizer(model, stage)
        model.eval()
        model.classifier.train()
        before = [p.detach().clone() for p in (backbone_weight, head_weight)]
        opt.zero_grad(set_to_none=True)
        logits = model.classify(features) if stage == PROBE else model(x)
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()
        trainable = [p for g in opt.param_groups for p in g["params"]]
        if any(p.grad is None for p in trainable):
            raise RuntimeError(f"{backbone}/{stage}: disconnected parameter")
        grad = torch.stack([p.grad.norm() for p in trainable]).norm()
        if not bool(torch.isfinite(loss) & torch.isfinite(grad) & (grad > 0)):
            raise FloatingPointError(
                f"Invalid smoke loss or gradient for {backbone}/{stage}"
            )
        if stage == PROBE and any(
            p.grad is not None
            for p in (*model.features.parameters(), *model.pool_norm.parameters())
        ):
            raise RuntimeError("The probe updated the frozen backbone")
        opt.step()
        changes = [
            float((p.detach() - v).abs().max())
            for p, v in zip((backbone_weight, head_weight), before)
        ]
        if changes[1] == 0 or ((changes[0] > 0) != (stage == FT)):
            raise RuntimeError(
                f"{backbone}/{stage}: failed parameter update checks: {changes}"
            )
        result[stage] = {
            "ce": float(loss.detach()),
            "gradient_norm": float(grad),
            "backbone_max_update": changes[0],
            "head_max_update": changes[1],
        }
    for key, value in _check_frozen_buffers(model).items():
        if not torch.equal(before_buffers[key], value):
            raise RuntimeError(f"BatchNorm statistic changed: {key}")
    result["unchanged_bn_buffers"] = len(before_buffers)
    return result


def _schedule(seed, stage, epoch, n):
    # Augmentation and example order must agree across architectures irrespective of head shape/dropout RNG.
    gen = torch.Generator().manual_seed(int(_digest([seed, stage, epoch])[:15], 16))
    order = torch.randperm(n * 2 if stage == PROBE else n, generator=gen)
    flips = torch.rand(n, generator=gen) < 0.5 if stage == FT else None
    return order, flips


@torch.no_grad()
def _forward_in_batches(fn, tensor, batch_size, device, *, pixels=False, flip=False):
    values = []
    for batch in tensor.split(batch_size):
        if pixels:
            batch = prepare(batch.flip(-1) if flip else batch, device)
        else:
            batch = batch.to(device)
        values.append(fn(batch).detach().cpu())
    return torch.cat(values)


@torch.no_grad()
def _build_features(model, images, batch_size, device):
    model.eval()

    def compute(split, flip=False):
        return _forward_in_batches(
            model.pooled_features,
            images[split],
            batch_size,
            device,
            pixels=True,
            flip=flip,
        )

    return {
        "train": torch.cat([compute("train"), compute("train", True)]),
        "val": compute("val"),
    }


def _features(model, images, batch_size, device, cache_dir, key):
    start = time.monotonic()
    if cache_dir is None:
        data = _build_features(model, images, batch_size, device)
        duration = time.monotonic() - start
        return data, {
            "hit": False,
            "elapsed_seconds": duration,
            "generation_seconds": duration,
        }
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path, receipt = cache_dir / (key + ".pt"), cache_dir / (key + ".json")
    with FileLock(str(path) + ".lock"):
        hit = receipt.exists()
        if hit:
            meta = read(receipt)
            if meta["key"] != key or _file_digest(path) != meta["sha256"]:
                raise ValueError(f"Invalid cached embeddings: {path}")
        else:
            generation = time.monotonic()
            data = _build_features(model, images, batch_size, device)
            gen_time = time.monotonic() - generation
            atomic_torch_save(path, data)
            meta = {
                "key": key,
                "sha256": _file_digest(path),
                "generation_seconds": gen_time,
            }
            atomic_json(receipt, meta)
            del data
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return data, {
        "hit": hit,
        "elapsed_seconds": time.monotonic() - start,
        "generation_seconds": meta["generation_seconds"],
        "key": key,
    }


def _stage_scores(model, stage, images, frozen, labels, keys, batch_size, device):
    model.eval()
    scores = {}
    for split in ("train", "val"):
        if stage == PROBE:
            logits = _forward_in_batches(
                model.classify, frozen[split][: len(labels[split])], batch_size, device
            )
        else:
            logits = _forward_in_batches(
                model, images[split], batch_size, device, pixels=True
            )
        measured = evaluate(logits, labels[split], keys)
        scores[split] = {
            k: measured[k]
            for k in (
                "images",
                "correct",
                "accuracy",
                "top3_accuracy",
                "macro_f1",
                "loss",
            )
        }
    return scores


def _epoch(
    model, stage, epoch, seed, train_images, labels, frozen, opt, ce, batch_size, device
):
    model.eval()  # Retain the archive's fixed backbone BatchNorm and stochastic-layer behavior throughout FT.
    model.classifier.train()
    order, flips = _schedule(seed, stage, epoch, len(labels))
    n, loss_sum = len(labels), torch.zeros((), device=device)
    for ids in order.split(batch_size):
        opt.zero_grad(set_to_none=True)
        if stage == PROBE:
            logits = model.classify(frozen["train"][ids].to(device))
            targets = labels[ids % n]
        else:
            batch = train_images[ids]
            flip = flips[ids]
            batch[flip] = batch[flip].flip(-1)
            logits = model(prepare(batch, device))
            targets = labels[ids]
        loss = ce(logits, targets.to(device))
        loss.backward()
        opt.step()
        loss_sum += loss.detach() * len(ids)
    avg = float(loss_sum) / len(order)
    if not math.isfinite(avg):
        raise FloatingPointError(f"Non-finite training loss in {stage}/{epoch}")
    return {
        "samples": len(order),
        "steps": math.ceil(len(order) / batch_size),
        "mean_ce": avg,
    }


def train_run(
    *,
    backbone,
    seed,
    rows,
    keys,
    image_root,
    output,
    weights_path,
    device="cuda",
    probe_epochs=24,
    ft_epochs=30,
    patience=5,
    batch_size=32,
    resume=True,
    cache_dir=None,
    fingerprint=None,
    images=None,
):
    """Run only train and validation; complete epochs and final weights are written atomically."""
    if min(probe_epochs, ft_epochs, patience, batch_size) < 1 or weights_path is None:
        raise ValueError(
            "Training requires pretrained weights, positive epoch limits, patience and batch size"
        )
    configure_runtime()
    device = torch.device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".ce-training.lock"), timeout=0):
        row_digest = _digest(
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
        source_hash = _file_digest(__file__)
        init_sha = _file_digest(weights_path)
        feature_key = _digest(
            [
                source_hash,
                row_digest,
                backbone,
                init_sha,
                batch_size,
                runtime,
                PREPROCESS,
            ]
        )
        run_fp = _digest(
            [feature_key, fingerprint, seed, keys, probe_epochs, ft_epochs, patience]
        )
        report_path, resume_path, weights = (
            output / "metrics.json",
            output / "resume.pt",
            output / "weights.pt",
        )
        if report_path.exists():
            report = read(report_path)
            if (
                report["fingerprint"] != run_fp
                or _file_digest(weights) != report["weights_sha256"]
                or _file_digest(output / "val_predictions.json")
                != report["val_predictions_sha256"]
            ):
                raise ValueError(f"Incompatible or corrupted completed run: {output}")
            return report
        state = {}
        if resume_path.exists():
            if not resume:
                raise FileExistsError(f"Checkpoint exists at {resume_path}")
            state = torch.load(resume_path, weights_only=True, map_location="cpu")
            if state["fingerprint"] != run_fp:
                raise ValueError(
                    f"Refusing incompatible resume checkpoint: {resume_path}"
                )
        if images is None:
            from ce_backbone_data import DEFAULT_CACHE, cached_pixels

            images = {
                s: cached_pixels(rows[s], image_root, DEFAULT_CACHE)
                for s in ("train", "val")
            }
        labels = {
            s: torch.tensor([r["class_index"] for r in rows[s]], dtype=torch.long)
            for s in ("train", "val")
        }
        for s, y in labels.items():
            pixels = images[s]
            if pixels.dtype != torch.uint8 or tuple(pixels.shape) != (
                len(y),
                3,
                PREPROCESS["size"],
                PREPROCESS["size"],
            ):
                raise ValueError(f"Unexpected {s} pixels or membership")
            if set(y.tolist()) != set(range(len(keys))):
                raise ValueError(f"Missing or unknown classes in {s}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(seed)
        model = build_model(
            backbone, len(keys), weights_path=weights_path, seed=seed
        ).to(device)
        y = labels["train"].to(device)
        ce = nn.CrossEntropyLoss(weight=len(y) / (len(keys) * y.bincount().float()))
        history, best, best_state = (
            state.get("history", []),
            state.get("best"),
            state.get("best_state"),
        )
        highest_ft, stale = (
            state.get("highest_ft", -float("inf")),
            state.get("stale", 0),
        )
        setup_seconds, peak = (
            state.get("setup_seconds", 0.0),
            state.get("peak_vram_bytes"),
        )
        feature_info = state.get("feature_cache")
        for stage, limit in ((PROBE, probe_epochs), (FT, ft_epochs)):
            start_epoch = sum(r["stage"] == stage for r in history) + 1
            if start_epoch > limit or (stage == FT and stale >= patience):
                continue
            frozen = None
            if stage == PROBE:
                frozen, feature_info = _features(
                    model, images, batch_size, device, cache_dir, feature_key
                )
                setup_seconds += feature_info["elapsed_seconds"]
            opt = _optimizer(model, stage)
            if state.get("stage") == stage:
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                restore_rng(state["rng"], device)
                state = {}
            elif stage == FT:
                model.load_state_dict(best_state)
                if state.get("stage") == PROBE:
                    restore_rng(state["rng"], device)
                    state = {}
            trainable = sum(
                p.numel() for group in opt.param_groups for p in group["params"]
            )
            for epoch in range(start_epoch, limit + 1):
                start = time.monotonic()
                batches = _epoch(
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
                )
                scores = _stage_scores(
                    model, stage, images, frozen, labels, keys, batch_size, device
                )
                if not all(math.isfinite(s["loss"]) for s in scores.values()):
                    raise FloatingPointError(f"Nonfinite evaluation in {stage}/{epoch}")
                entry = epoch_result(scores["val"], stage, epoch)
                if best is None or rank(entry) > rank(best):
                    best, best_state = entry, snapshot(model)
                if stage == FT:
                    stale = 0 if entry["macro_f1"] > highest_ft else stale + 1
                    highest_ft = max(highest_ft, entry["macro_f1"])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak = max(peak or 0, torch.cuda.max_memory_allocated(device))
                record = dict(
                    entry,
                    train=scores["train"],
                    validation=scores["val"],
                    optimizer_batches=batches,
                    elapsed_seconds=time.monotonic() - start,
                    trainable_parameters=trainable,
                    peak_vram_bytes=peak,
                )
                history.append(record)
                atomic_torch_save(
                    resume_path,
                    {
                        "fingerprint": run_fp,
                        "stage": stage,
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "rng": rng_state(device),
                        "history": history,
                        "best": best,
                        "best_state": best_state,
                        "highest_ft": highest_ft,
                        "stale": stale,
                        "setup_seconds": setup_seconds,
                        "feature_cache": feature_info,
                        "peak_vram_bytes": peak,
                    },
                )
                atomic_json(output / "progress.json", record)
                print(
                    json.dumps(dict(backbone=backbone, seed=seed, **entry)), flush=True
                )
                if stage == FT and stale >= patience:
                    break
            del frozen, opt
        model.load_state_dict(best_state)
        model.eval()
        logits = _forward_in_batches(
            model, images["val"], batch_size, device, pixels=True
        )
        validation = evaluate(logits, labels["val"], keys)
        if validation["macro_f1"] != best["macro_f1"] or not math.isclose(
            validation["loss"], best["loss"], abs_tol=2e-6, rel_tol=1e-5
        ):
            raise RuntimeError(
                "Selected checkpoint did not reproduce its validation metrics"
            )
        atomic_torch_save(weights, best_state)
        val_path = output / "val_predictions.json"
        atomic_json(val_path, predictions(logits, rows["val"], keys))
        epoch_seconds = sum(r["elapsed_seconds"] for r in history)
        resources = {
            "total_training_seconds": setup_seconds + epoch_seconds,
            "probe_feature_seconds": setup_seconds,
            "epoch_seconds": epoch_seconds,
            "peak_vram_bytes": peak,
            "feature_cache": feature_info,
            "inference_parameters": sum(p.numel() for p in model.parameters()),
        }
        report = {
            "status": "completed",
            "fingerprint": run_fp,
            "study_fingerprint": fingerprint,
            "backbone": backbone,
            "seed": seed,
            "class_order": keys,
            "source_sha256": source_hash,
            "pretrained_sha256": init_sha,
            "rows_sha256": row_digest,
            "runtime": runtime,
            "selected_epoch": best,
            "validation": validation,
            "weights_sha256": _file_digest(weights),
            "val_predictions_sha256": _file_digest(val_path),
            "stopped_epoch": sum(r["stage"] == FT for r in history),
            "stop_reason": "patience" if stale >= patience else "epoch_limit",
            "resources": resources,
            "history": history,
        }
        atomic_json(report_path, report)
        resume_path.unlink(missing_ok=True)
        return report
