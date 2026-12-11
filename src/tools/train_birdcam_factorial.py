"""Train one resolved BirdCam factorial recipe on the locked 50-species split.

The experiment runner owns the run directory lock and attempt status. The student
uses the existing two-stage MobileNetV2 recipe and validation ranking. Checkpoints
carry the training-only module and optimizer separately from the deployable weights.
"""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from birdtrace_kd_cache import sha
from expanded_kd_cache import open_cache, read_roster
from train_baseline import BATCH_SIZE, ROOT, prepare
from train_birdtrace_kd import (
    LOCK,
    atomic_json,
    build_model,
    canonical_teacher,
    epoch_metrics,
    epoch_result,
    optimizer,
    rank,
    read,
    restore_rng,
    rng_state,
    run_chunks,
    snapshot,
)
from train_birdtrace_kd_ft50 import atomic_torch_save
from train_expanded_kd import decode_split, manifest_rows

MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
TAXONOMY = ROOT / "configs/species-50.json"
CACHE = ROOT / "workspace/birdtrace-kd-cache/expansion-50/full"
LOCAL_CACHE = CACHE.parent / "sdd"
PROBE = "linear_probe"
FT = "full-uniform"
OPTIONAL_DIAGNOSTICS = (
    "raw_kd_loss",
    "weighted_kd_loss",
    "relation_loss",
    "effective_temperature",
    "teacher_effective_temperature",
    "student_effective_temperature",
    "ctkd_temperature",
    "ctkd_gradient_scale",
    "eakd_weight_mean",
    "eakd_weight_std",
    "eakd_weight_min",
    "eakd_weight_max",
    *(f"eakd_weight_bin_{i}_fraction" for i in range(8)),
    "sdd_global_loss",
    "sdd_local_loss",
    "sdd_consistent_loss",
    "sdd_complementary_loss",
)


def json_digest(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def initialization_digest(model):
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        h.update(key.encode() + b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def execution_identity(controls, device):
    # A source or runtime change between subsets must not silently enter a contrast.
    names = (
        "train_birdcam_factorial",
        "birdcam_factorial_losses",
        "birdcam_factorial_teacher",
        "factorial_local_cache",
        "evaluate_birdcam_factorial",
        "train_baseline",
        "train_birdtrace_kd",
        "train_large_baseline",
        "train_expanded_kd",
        "train_phase_experiments",
        "expanded_kd_cache",
        "birdtrace_kd_loss",
        "bird_classification_metrics",
        "evaluate_expanded_kd",
        "expanded_field_inputs",
    )
    import PIL
    import torchvision

    return {
        "study_controls": controls,
        "code_sha256": {k: sha(Path(__file__).with_name(k + ".py")) for k in names},
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": str(np.__version__),
        "pillow": PIL.__version__,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
    }


def open_inputs(config):
    controls = config["study_controls"]
    raw = MANIFEST.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != controls["manifest_sha256"]
        or sha(TAXONOMY) != controls["taxonomy_sha256"]
        or sha(CACHE / "cache.json") != controls["cache_metadata_sha256"]
    ):
        raise ValueError(
            "The 50-species split, roster, or global teacher cache changed"
        )
    keys, _ = read_roster(TAXONOMY)
    if len(keys) != 50 or BATCH_SIZE != controls["batch_size"]:
        raise ValueError("Expected the 50-species roster and locked batch size")
    rows = manifest_rows(raw, keys)
    caches = {
        split: open_cache(
            CACHE,
            split,
            rows[split],
            keys,
            controls["manifest_sha256"],
            taxonomy_path=TAXONOMY,
        )
        for split in ("train", "val")
    }
    sdd = config["distillation"]["sdd"]
    local = None
    if sdd["enabled"]:
        from factorial_local_cache import open_local_cache

        local = open_local_cache(
            LOCAL_CACHE,
            rows["train"],
            manifest_sha256=controls["manifest_sha256"],
            taxonomy_path=TAXONOMY,
            global_cache=CACHE,
            scales=sdd["scales"],
        )
    return keys, rows, caches, local


def make_optimizer(model, objective, stage, config):
    if stage == PROBE:
        model.features.requires_grad_(False)
        opt = torch.optim.AdamW(
            model.classifier.parameters(), lr=0.003, weight_decay=0.01
        )
    else:
        opt, _ = optimizer(model, FT)
    auxiliary = list(objective.parameters())
    if auxiliary:
        opt.add_param_group(
            {
                "params": auxiliary,
                "lr": config["distillation"]["ctkd"]["lr"],
                "weight_decay": 0.0,
            }
        )
    return opt


def augmented(images, ids, flips, device):
    pixels = images[ids]
    pixels[flips] = pixels[flips].flip(-1)
    return prepare(pixels, device)


def add_batch_metrics(sums, metrics, count):
    for name, value in metrics.items():
        if value is None:
            sums.setdefault(name, None)
            continue
        v = value.detach().double()
        if name.endswith("_min"):
            sums[name] = torch.minimum(sums.get(name, v), v)
        elif name.endswith("_max"):
            sums[name] = torch.maximum(sums.get(name, v), v)
        elif name == "eakd_weight_std":
            # Accumulate the population second moment including between-batch variation.
            mean = metrics["eakd_weight_mean"].detach().double()
            sums[name] = sums.get(name, 0) + (v.square() + mean.square()) * count
        else:
            sums[name] = sums.get(name, 0) + v * count


def summarize_batches(sums, count):
    out = dict.fromkeys(OPTIONAL_DIAGNOSTICS)
    for name, v in sums.items():
        if v is None:
            out[name] = None
            continue
        val = v if name.endswith(("_min", "_max")) else v / count
        if name == "eakd_weight_std":
            val = (
                (val - (sums["eakd_weight_mean"] / count).square()).clamp_min(0).sqrt()
            )
        out[name] = val.item()
        if not np.isfinite(out[name]):
            raise FloatingPointError(f"Nonfinite epoch diagnostic {name}")
    return out


def train_epoch(
    stage, model, objective, opt, x, y, frozen, cache, local, ce, progress, device
):
    from birdcam_factorial_losses import student_local_logits

    model.features.eval()
    model.classifier.train()
    n = len(y)
    count = 2 * n if stage == PROBE else n
    sums = {}
    for idx in torch.randperm(count).split(BATCH_SIZE):
        ids = idx % n if stage == PROBE else idx
        flips = idx >= n if stage == PROBE else torch.rand(len(idx)) < 0.5
        opt.zero_grad(set_to_none=True)
        region_logits = teacher_regions = None
        if stage == FT or local is not None:
            # eval-mode backbone uses frozen BN statistics in both training stages.
            spatial = model.features(augmented(x, ids, flips, device))
            if local is not None:
                region_logits = student_local_logits(spatial, model.classifier)
                teacher_regions = torch.from_numpy(
                    local[ids.numpy(), flips.long().numpy()]
                ).to(device)
        if stage == PROBE:
            features = frozen[idx]
        else:
            features = torch.nn.functional.adaptive_avg_pool2d(spatial, (1, 1)).flatten(
                1
            )
        logits = model.classifier(features)
        t_logits, t_features = cache.gather(ids, flips)
        loss, metrics = objective(
            logits,
            features,
            y[ids],
            t_logits.to(device),
            t_features.to(device),
            ce,
            student_local=region_logits,
            teacher_local=teacher_regions,
            progress=progress,
        )
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        gradients = [
            p.grad.detach().norm()
            for g in opt.param_groups
            for p in g["params"]
            if p.grad is not None
        ]
        grad_norm = torch.stack(gradients).norm()
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Nonfinite gradient before optimizer step")
        opt.step()
        add_batch_metrics(sums, dict(metrics, gradient_norm=grad_norm), len(idx))
    return dict(
        summarize_batches(sums, count),
        samples=count,
        optimizer_steps=(count + BATCH_SIZE - 1) // BATCH_SIZE,
    )


@torch.no_grad()
def frozen_features(model, images, device):
    x = torch.cat(
        [
            run_chunks(model.features, images["train"], device, features=True, flip=f)
            for f in (False, True)
        ]
    )
    vx = run_chunks(model.features, images["val"], device, features=True)
    return x.to(device), vx.to(device)


@torch.no_grad()
def stage_metrics(model, stage, images, frozen, labels, keys, teachers, device):
    model.eval()
    results = {}
    for split in ("train", "val"):
        if stage == PROBE:
            features = (
                frozen[0][: len(labels[split])] if split == "train" else frozen[1]
            )
            logits = (
                model.classifier(features).cpu()
                if split == "val"
                else torch.cat(
                    [model.classifier(f).cpu() for f in features.split(BATCH_SIZE)]
                )
            )
        else:
            logits = run_chunks(model, images[split], device)
        scores = epoch_metrics(logits, labels[split], keys, teachers[split])
        results[split] = {
            k: v
            for k, v in scores.items()
            if k not in ("confusion_true_rows_predicted_columns", "per_class")
        }
    return results


def fit(
    config,
    run_dir,
    model,
    objective,
    images,
    labels,
    caches,
    local,
    keys,
    device,
    fingerprint,
):
    controls = config["study_controls"]
    n_probe, n_ft = controls["probe_epochs"], controls["max_ft_epochs"]
    y = labels["train"].to(device)
    ce = torch.nn.CrossEntropyLoss(weight=len(y) / (len(keys) * y.bincount().float()))
    teachers = {s: canonical_teacher(caches[s], len(labels[s])) for s in caches}
    path = run_dir / "resume.pt"
    previous = (
        torch.load(path, map_location="cpu", weights_only=True)
        if path.is_file()
        else {}
    )
    if previous and previous["fingerprint"] != fingerprint:
        raise ValueError(
            "Resume checkpoint belongs to a different run, input, or implementation"
        )
    history = previous.get("history", [])
    best = previous.get("best")
    best_student = previous.get("best_student")
    best_objective = previous.get("best_objective")
    highest_ft = previous.get("highest_ft", -float("inf"))
    stale = previous.get("stale", 0)
    previous_stage = previous.get("stage")
    peak_bytes = previous.get("peak_vram_bytes")
    setup_seconds = previous.get("probe_feature_seconds", 0.0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for stage, epochs in ((PROBE, n_probe), (FT, n_ft)):
        if stage == PROBE and previous_stage == FT:
            continue
        done = previous["epoch"] if previous_stage == stage else 0
        if done >= epochs or (stage == FT and stale >= controls["patience"]):
            continue
        # The frozen probe features are always built from the seeded ImageNet model.
        # At the transition to FT, recover both student and temperature selected at probe.
        frozen = None
        if stage == PROBE:
            start = time.monotonic()
            frozen = frozen_features(model, images, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            setup_seconds += time.monotonic() - start
        opt = make_optimizer(model, objective, stage, config)
        if previous_stage == stage:
            model.load_state_dict(previous["model"])
            objective.load_state_dict(previous["objective"])
            opt.load_state_dict(previous["optimizer"])
            restore_rng(previous["rng"], device)
        elif stage == FT:
            model.load_state_dict(best_student)
            objective.load_state_dict(best_objective)
            if previous_stage == PROBE and previous["epoch"] == n_probe:
                restore_rng(previous["rng"], device)
        for epoch in range(done + 1, epochs + 1):
            start = time.monotonic()
            position = epoch - 1 + (n_probe if stage == FT else 0)
            batches = train_epoch(
                stage,
                model,
                objective,
                opt,
                images["train"],
                y,
                frozen[0] if frozen else None,
                caches["train"],
                local,
                ce,
                position / max(n_probe + n_ft - 1, 1),
                device,
            )
            scores = stage_metrics(
                model, stage, images, frozen, labels, keys, teachers, device
            )
            validation = scores["val"]
            current = epoch_result(validation, stage, epoch)
            if best is None or rank(current) > rank(best):
                best, best_student, best_objective = (
                    current,
                    snapshot(model),
                    snapshot(objective),
                )
            if stage == FT:
                improved = validation["macro_f1"] > highest_ft
                stale = 0 if improved else stale + 1
                highest_ft = max(highest_ft, validation["macro_f1"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_bytes = max(
                    peak_bytes or 0, torch.cuda.max_memory_allocated(device)
                )
            record = dict(
                current,
                train=scores["train"],
                validation=validation,
                optimizer_batches=batches,
                elapsed_seconds=time.monotonic() - start,
                trainable_parameters=sum(
                    p.numel() for g in opt.param_groups for p in g["params"]
                ),
                peak_vram_bytes=peak_bytes,
            )
            history.append(record)
            state = {
                "fingerprint": fingerprint,
                "stage": stage,
                "epoch": epoch,
                "history": history,
                "best": best,
                "best_student": best_student,
                "best_objective": best_objective,
                "highest_ft": highest_ft,
                "stale": stale,
                "model": model.state_dict(),
                "objective": objective.state_dict(),
                "optimizer": opt.state_dict(),
                "rng": rng_state(device),
                "peak_vram_bytes": peak_bytes,
                "probe_feature_seconds": setup_seconds,
            }
            atomic_torch_save(path, state)
            atomic_json(run_dir / "progress.json", record)
            print(json.dumps(current), flush=True)
            if stage == FT and stale >= controls["patience"]:
                break
        del opt, frozen
    model.load_state_dict(best_student)
    objective.load_state_dict(best_objective)
    return best, history, peak_bytes, setup_seconds


def train(config, run_dir, *, device="cuda", resume=False):
    """Run under the factorial runner's exclusive per-run lock."""
    from birdcam_factorial_losses import FactorialLoss
    from birdcam_factorial_registry import validate_config
    from evaluate_birdcam_factorial import evaluate_student

    validate_config(config)
    run_dir = Path(run_dir)
    result_path = run_dir / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Completed run at {result_path}")
    if (run_dir / "resume.pt").exists() and not resume:
        raise FileExistsError("Checkpoint exists; request resume to continue this run")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    device = torch.device(device)
    controls, exp = config["study_controls"], config["experiment"]
    torch.manual_seed(exp["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    identity = execution_identity(controls, device)
    protocol = json_digest(identity)
    keys, rows, caches, local = open_inputs(config)
    local_sha = sha(LOCAL_CACHE / "cache.json") if local is not None else None
    fingerprint = json_digest([protocol, config, local_sha])
    model = build_model(keys, device, read(LOCK))
    initial_hash = initialization_digest(model)
    start_rng = rng_state(device)
    objective = FactorialLoss(config).to(device)
    restore_rng(start_rng, device)
    labels = {k: torch.tensor([r["class_index"] for r in v]) for k, v in rows.items()}
    with tempfile.TemporaryDirectory(prefix="birdcam-factorial-pixels-") as scratch:
        images = {
            s: decode_split(rows[s], ROOT, Path(scratch), s) for s in ("train", "val")
        }
        best, history, peak, setup_seconds = fit(
            config,
            run_dir,
            model,
            objective,
            images,
            labels,
            caches,
            local,
            keys,
            device,
            fingerprint,
        )
        validation = epoch_metrics(
            run_chunks(model, images["val"], device),
            labels["val"],
            keys,
            canonical_teacher(caches["val"], len(rows["val"])),
        )
        if validation["macro_f1"] != best["macro_f1"] or not np.isclose(
            validation["loss"], best["loss"], atol=2e-6, rtol=1e-5
        ):
            raise ValueError(
                "Validation-selected checkpoint did not reproduce its score"
            )
        atomic_torch_save(run_dir / "weights.pt", snapshot(model))
        images["test"] = decode_split(rows["test"], ROOT, Path(scratch), "test")
        metrics = evaluate_student(
            model, rows, images, labels, keys, ROOT, run_dir, device
        )
        images.clear()
    epoch_seconds = sum(r["elapsed_seconds"] for r in history)
    resources = {
        "total_training_seconds": setup_seconds + epoch_seconds,
        "probe_feature_seconds": setup_seconds,
        "mean_epoch_seconds": epoch_seconds / len(history),
        "peak_vram_bytes": peak,
        "trainable_parameters": max(r["trainable_parameters"] for r in history),
        "inference_parameters": sum(p.numel() for p in model.parameters()),
    }
    result = {
        "status": "completed",
        "experiment_id": exp["id"],
        "run_id": exp["run_id"],
        "seed": exp["seed"],
        "protocol_sha256": protocol,
        "protocol": identity,
        "manifest_sha256": controls["manifest_sha256"],
        "sdd_cache_sha256": local_sha,
        "initialization_sha256": initial_hash,
        "weights": "weights.pt",
        "weights_sha256": sha(run_dir / "weights.pt"),
        "class_order": keys,
        "baseline": config["baseline"],
        "selected_epoch": best,
        "metrics": metrics,
        "resources": resources,
        "history": history,
    }
    atomic_json(result_path, result)
    return result
