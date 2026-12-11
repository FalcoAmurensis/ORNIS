"""Train and validate the four BirdTrace distillation arms on the locked B0 inputs."""

import argparse
import copy
import hashlib
import json
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_baseline import (
    BATCH_SIZE,
    FINE_TUNE_EPOCHS,
    PREPROCESS,
    PROBE_EPOCHS,
    ROOT,
    WEIGHTS,
    digest,
    evaluate,
    mobilenet_v2,
    nn,
    prepare,
    read_rgb,
    torch,
    write_json,
)
from train_large_baseline import run_chunks
from train_phase_experiments import (
    epoch_result,
    optimizer,
    predictions,
    rank,
    read,
    snapshot,
)

ARMS = ("KD00", "KD01", "KD02", "KD03")
LOCK = ROOT / "bird_baseline/B0.lock.json"
CONFIG = ROOT / "bird_baseline/kd-birdtrace-config.json"


def atomic_json(path, obj):
    temporary = path.with_suffix(".tmp")
    write_json(temporary, obj)
    os.replace(temporary, path)


def train_val_pixels(manifest, lock, scratch, keys, smoke):
    from birdtrace_kd_cache import select_rows

    body = manifest.read_bytes()
    if digest(body) != lock["sha256"][lock["object_manifest"]]:
        raise ValueError("B0 student manifest SHA-256 mismatch")
    rows = {"train": [], "val": []}
    for line in body.splitlines():
        r = json.loads(line)
        if r["split"] in rows:
            rows[r["split"]].append(r)
    root = (ROOT / lock["image_root"]).resolve()
    images, labels = {}, {}

    def decode(row):
        path = (root / row["relative_path"]).resolve()
        if (
            not path.is_relative_to(root)
            or keys[row["class_index"]] != row["training_label"]
        ):
            raise ValueError(f"Bad B0 image path or class index: {row['photo_id']}")
        data = path.read_bytes()
        if digest(data) != row["sha256"]:
            raise ValueError(f"B0 pixels changed: {row['photo_id']}")
        return read_rgb(data, PREPROCESS).numpy()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for split, members in rows.items():
            if smoke:
                members = select_rows(members, split, True)
                rows[split] = members
            mmap = np.memmap(
                scratch / (split + ".uint8"),
                mode="w+",
                dtype=np.uint8,
                shape=(len(members), 3, 224, 224),
            )
            for start in range(0, len(members), 128):
                for idx, pixels in enumerate(
                    pool.map(decode, members[start : start + 128]), start
                ):
                    mmap[idx] = pixels
            mmap.flush()
            images[split] = torch.from_numpy(mmap)
            labels[split] = torch.tensor([r["class_index"] for r in members])
            print(f"Verified student {split} pixels: {len(members)}", flush=True)
    return rows, images, labels


def rng_state(device):
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def build_model(keys, device, lock):
    pretrained = (
        ROOT / "workspace/torch-cache/checkpoints" / WEIGHTS.url.rsplit("/", 1)[-1]
    )
    if (
        digest(pretrained.read_bytes())
        != lock["sha256"][pretrained.relative_to(ROOT).as_posix()]
    ):
        raise ValueError("B0 ImageNet initialization mismatch")
    model = mobilenet_v2(weights=None)
    model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    model.classifier[1] = nn.Linear(model.last_channel, len(keys))
    return model.to(device)


def canonical_teacher(cache, count):
    return torch.cat(
        [
            cache.gather(idx, False)[0].argmax(1)
            for idx in torch.arange(count).split(256)
        ]
    )


def epoch_metrics(logits, labels, keys, teacher):
    metrics = evaluate(logits, labels, keys)
    metrics["teacher_agreement"] = float((logits.argmax(1) == teacher).double().mean())
    return metrics


def distill_batch(logits, features, targets, ids, flips, cache, ce, knobs, sums):
    from birdtrace_kd_loss import kd_terms

    teacher_logits, teacher_features = cache.gather(ids, flips)
    teacher_logits = teacher_logits.to(logits.device)
    teacher_features = teacher_features.to(features.device)
    total, ce_raw, kl, rel = kd_terms(
        logits, features, targets, teacher_logits, teacher_features, ce, **knobs
    )
    with torch.no_grad():
        n = len(targets)
        sums += (
            torch.stack(
                (
                    total,
                    ce_raw,
                    kl,
                    rel,
                    knobs["alpha"] * kl,
                    knobs["beta"] * rel,
                    (logits.argmax(1) == teacher_logits.argmax(1)).float().mean(),
                )
            ).double()
            * n
        )
    return total


def batch_summary(sums, count):
    values = (sums / count).tolist()
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite training objectives")
    return dict(
        zip(
            (
                "total",
                "ce",
                "kl_raw",
                "relation_raw",
                "kl_weighted",
                "relation_weighted",
                "student_teacher_agreement",
            ),
            values,
            strict=True,
        ),
        samples=count,
        optimizer_steps=(count + BATCH_SIZE - 1) // BATCH_SIZE,
        last_batch_size=(count - 1) % BATCH_SIZE + 1,
        gradient_accumulation_steps=1,
    )


def epoch_record(stage, epoch, train, val, sums, samples, started, model, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    bn = [m for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)]
    return {
        **epoch_result(val, stage, epoch),
        "train": train,
        "validation": val,
        "optimizer_batches": batch_summary(sums, samples),
        "elapsed_seconds": time.monotonic() - started,
        "val_minus_train_ce": val["loss"] - train["loss"],
        "train_minus_val_accuracy": train["accuracy"] - val["accuracy"],
        "train_minus_val_macro_f1": train["macro_f1"] - val["macro_f1"],
        "bn_count": len(bn),
        "bn_running_stats_in_training_mode": sum(m.training for m in bn),
        "bn_trainable_affines": sum(m.weight.requires_grad for m in bn),
    }


def smoke_gradient_checks(model, images, labels, cache, ce, device):
    """Test actual frozen features, teacher targets, and an AdamW update on real photos."""
    from birdtrace_kd_loss import kd_terms

    ids = torch.arange(BATCH_SIZE)
    flips = ids % 2 == 1
    pixels = images[ids].clone()
    pixels[flips] = pixels[flips].flip(-1)
    x = prepare(pixels, device)
    y = labels[ids].to(device)
    targets = tuple(t.to(device) for t in cache.gather(ids, flips))
    off = {"temperature": 2, "alpha": 0.0, "beta": 0.0}
    on = {"temperature": 2, "alpha": 1.0, "beta": 1.0}
    saved_rng = rng_state(device)

    def forward(branch):
        feat = nn.functional.adaptive_avg_pool2d(branch.features(x), (1, 1)).flatten(1)
        return feat, branch.classifier(feat)

    def norm(grads):
        values = [g.detach().norm() for g in grads if g is not None]
        return torch.stack(values).norm().item() if values else 0.0

    branch = copy.deepcopy(model)
    branch.features.eval().requires_grad_(False)
    branch.classifier.train()
    feat, logits = forward(branch)
    _, ce_raw, kl, rel = kd_terms(logits, feat, y, *targets, ce, **on)
    head = tuple(branch.classifier.parameters())
    result = {
        "batch_size": len(ids),
        "flipped_views": int(flips.sum()),
        "frozen_probe_relation_requires_grad": rel.requires_grad,
        "frozen_probe_ce_head_gradient_norm": norm(
            torch.autograd.grad(ce_raw, head, retain_graph=True)
        ),
        "frozen_probe_kl_head_gradient_norm": norm(torch.autograd.grad(kl, head)),
    }
    train_opt, _ = optimizer(branch, "full-uniform")
    feat, logits = forward(branch)
    _, _, _, rel = kd_terms(logits, feat, y, *targets, ce, **on)
    backbone = tuple(branch.features.parameters())
    grads = torch.autograd.grad(rel, backbone + head, allow_unused=True)
    result.update(
        full_ft_relation_backbone_gradient_norm=norm(grads[: len(backbone)]),
        full_ft_relation_head_gradient_norm=norm(grads[len(backbone) :]),
    )
    # Reproduce the B0 native model(x) and weighted CE, including stochastic dropout.
    reference = copy.deepcopy(branch)
    ref_opt, _ = optimizer(reference, "full-uniform")
    step_rng = rng_state(device)
    ref_logits = reference(x)
    ref_opt.zero_grad(set_to_none=True)
    ref_loss = ce(ref_logits, y)
    ref_loss.backward()
    ref_opt.step()
    restore_rng(step_rng, device)
    feat, logits = forward(branch)
    train_opt.zero_grad(set_to_none=True)
    total, *_ = kd_terms(logits, feat, y, *targets, ce, **off)
    total.backward()
    train_opt.step()
    mismatches = [
        k
        for k, t in branch.state_dict().items()
        if not torch.equal(t, reference.state_dict()[k])
    ]
    result.update(
        native_forward_exact=torch.equal(logits, ref_logits),
        native_ce_exact=torch.equal(total, ref_loss),
        native_ce_update_state_tensors=len(branch.state_dict()),
        native_ce_update_unequal_tensors=mismatches,
    )
    restore_rng(saved_rng, device)
    if (
        rel.requires_grad is False
        or result["frozen_probe_relation_requires_grad"]
        or min(
            result[k]
            for k in (
                "frozen_probe_ce_head_gradient_norm",
                "frozen_probe_kl_head_gradient_norm",
                "full_ft_relation_backbone_gradient_norm",
            )
        )
        <= 0
        or result["full_ft_relation_head_gradient_norm"] != 0
        or not result["native_forward_exact"]
        or not result["native_ce_exact"]
        or mismatches
    ):
        raise AssertionError(result)
    return result


def head_epochs(
    model,
    frozen,
    labels,
    cache,
    ce,
    keys,
    device,
    epochs,
    teacher_preds=None,
    knobs=None,
    on_epoch=None,
):
    """A cache-free CE prepass is used only to restore the fixed calibration anchor."""
    x, vx = frozen
    y = labels["train"].to(device).repeat(2)
    n = len(labels["train"])
    model.features.eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=0.003, weight_decay=0.01)
    best = state = None
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        sums = torch.zeros(7, device=device, dtype=torch.float64)
        model.classifier.train()
        for idx in torch.randperm(len(x)).split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            features = x[idx]
            logits = model.classifier(features)
            if cache is None:
                total = ce(logits, y[idx])
            else:
                total = distill_batch(
                    logits, features, y[idx], idx % n, idx >= n, cache, ce, knobs, sums
                )
            total.backward()
            opt.step()
        with torch.no_grad():
            val_logits = model.classifier.eval()(vx).cpu()
            if cache is None:
                val = evaluate(val_logits, labels["val"], keys)
            else:
                train_logits = torch.cat(
                    [model.classifier(b).cpu() for b in x[:n].split(BATCH_SIZE)]
                )
                train = epoch_metrics(
                    train_logits, labels["train"], keys, teacher_preds["train"]
                )
                val = epoch_metrics(
                    val_logits, labels["val"], keys, teacher_preds["val"]
                )
                report = epoch_record(
                    "linear_probe",
                    epoch,
                    train,
                    val,
                    sums,
                    len(x),
                    start,
                    model,
                    device,
                )
                history.append(report)
                on_epoch(report)
        if best is None or rank(val) > rank(best):
            best = epoch_result(val, "linear_probe", epoch)
            state = snapshot(model)
    model.load_state_dict(state)
    return best, state, history


def finetune(
    model,
    probe,
    images,
    labels,
    cache,
    ce,
    keys,
    device,
    epochs,
    teacher_preds,
    knobs,
    on_epoch,
):
    best, state, _ = probe
    model.load_state_dict(state)
    opt, rates = optimizer(model, "full-uniform")
    y = labels["train"].to(device)
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        sums = torch.zeros(7, device=device, dtype=torch.float64)
        model.features.eval()
        model.classifier.train()
        for idx in torch.randperm(len(y)).split(BATCH_SIZE):
            batch = images["train"][idx]
            flips = torch.rand(len(idx)) < 0.5
            batch[flips] = batch[flips].flip(-1)
            opt.zero_grad(set_to_none=True)
            feats = model.features(prepare(batch, device))
            features = nn.functional.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
            logits = model.classifier(features)
            distill_batch(
                logits, features, y[idx], idx, flips, cache, ce, knobs, sums
            ).backward()
            opt.step()
        val = epoch_metrics(
            run_chunks(model, images["val"], device),
            labels["val"],
            keys,
            teacher_preds["val"],
        )
        train = epoch_metrics(
            run_chunks(model, images["train"], device),
            labels["train"],
            keys,
            teacher_preds["train"],
        )
        report = epoch_record(
            "full-uniform", epoch, train, val, sums, len(y), start, model, device
        )
        history.append(report)
        on_epoch(report)
        if rank(val) > rank(best):
            best, state = epoch_result(val, "full-uniform", epoch), snapshot(model)
    model.load_state_dict(state)
    return best, state, history, rates


def parity(model, val_rows, report, history, lock):
    base = ROOT / lock["run"]
    reference = read(base / "full-uniform/metrics.json")
    expected = torch.load(
        base / "full-uniform/weights.pt", map_location="cpu", weights_only=True
    )
    differing = [
        k
        for k, t in model.state_dict().items()
        if not torch.equal(t.cpu(), expected[k])
    ]
    known_rows = read(base / "full-uniform/val_predictions.json")
    expected_history = (
        read(base / "shared.json")["probe_history"] + reference["history"]
    )
    differences = {
        k: max(abs(a[k] - b[k]) for a, b in zip(history, expected_history, strict=True))
        for k in ("loss", "accuracy", "macro_f1")
    }
    train_differences = {
        k: max(
            abs(a["train"][k] - b["train"][k])
            for a, b in zip(history, expected_history, strict=True)
        )
        for k in ("loss", "accuracy", "macro_f1")
    }
    same = val_rows == known_rows
    if (
        differing
        or not same
        or report["selected_epoch"] != reference["selected_epoch"]
        or max((*differences.values(), *train_differences.values())) > 1e-6
    ):
        raise ValueError(
            f"KD00 differs from B0: tensors={differing[:6]}, same predictions={same}, history deltas={differences}"
        )
    return {
        "state_tensors_compared": len(expected),
        "unequal_tensors": differing,
        "identical_val_predictions": len(val_rows),
        "canonical_weights_sha256": reference["weights_sha256"],
        "epoch_max_abs_val_difference": differences,
        "epoch_max_abs_train_difference": train_differences,
        "all_epoch_metrics_exact": not any(
            (*differences.values(), *train_differences.values())
        ),
    }


def write_arm(
    output,
    tag,
    model,
    pkg,
    rows,
    labels,
    keys,
    images,
    ce,
    caches,
    teachers,
    knobs,
    device,
    epochs,
    frozen,
    lock,
    fingerprint,
    smoke,
):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start_arm = time.monotonic()

    def on_epoch(record):
        summary = {
            k: record[k]
            for k in (
                "stage",
                "epoch",
                "loss",
                "accuracy",
                "macro_f1",
                "elapsed_seconds",
            )
        }
        atomic_json(output / "progress.json", {"variant": tag, **summary})
        print(json.dumps({"variant": tag, **summary}), flush=True)

    probe = head_epochs(
        model,
        frozen,
        labels,
        caches["train"],
        ce,
        keys,
        device,
        epochs[0],
        teachers,
        knobs,
        on_epoch,
    )
    best, state, ft_history, rates = finetune(
        model,
        probe,
        images,
        labels,
        caches["train"],
        ce,
        keys,
        device,
        epochs[1],
        teachers,
        knobs,
        on_epoch,
    )
    history = probe[2] + ft_history
    val_logits = run_chunks(model, images["val"], device)
    val = epoch_metrics(val_logits, labels["val"], keys, teachers["val"])
    if rank(val) != rank(best) and best["stage"] != "linear_probe":
        raise ValueError("Selected checkpoint failed validation replay")
    val_rows = predictions(val_logits, rows["val"], keys)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / tag
        stage.mkdir()
        torch.save(state, stage / "weights.pt")
        sha = digest((stage / "weights.pt").read_bytes())
        report = {
            "variant": tag,
            "manifest_sha256": lock["sha256"][lock["object_manifest"]],
            "run_fingerprint": fingerprint,
            "selected_epoch": best,
            "selected_probe": probe[0],
            "validation": val,
            "history": history,
            "weights_sha256": sha,
            "coefficients": knobs,
            "learning_rates": rates,
            "probe_epochs": epochs[0],
            "fine_tune_epochs": epochs[1],
            "student_only": True,
            "smoke": smoke,
            "arm_elapsed_seconds": time.monotonic() - start_arm,
            "cuda_memory_bytes": {
                "allocated": torch.cuda.memory_allocated(device),
                "reserved": torch.cuda.memory_reserved(device),
                "peak_allocated": torch.cuda.max_memory_allocated(device),
                "peak_reserved": torch.cuda.max_memory_reserved(device),
            }
            if device.type == "cuda"
            else None,
        }
        if tag == "KD00" and not smoke:
            report["ce_parity"] = parity(model, val_rows, report, history, lock)
            report["ce_parity"]["identical_checkpoint_file"] = (
                sha == report["ce_parity"]["canonical_weights_sha256"]
            )
        write_json(stage / "metrics.json", report)
        write_json(stage / "val_predictions.json", val_rows)
        write_json(
            stage / "model.json",
            {
                **{
                    k: pkg[k]
                    for k in (
                        "architecture",
                        "task",
                        "classes",
                        "preprocessing",
                        "output",
                        "private_noncommercial",
                    )
                },
                "manifest_sha256": report["manifest_sha256"],
                "weights_sha256": sha,
            },
        )
        np.savez_compressed(
            stage / "val_logits.npz",
            photo_id=[r["photo_id"] for r in rows["val"]],
            classes=keys,
            logits=val_logits.numpy(),
        )
        stage.rename(output / tag)
    return report


def completed(output, tag, fingerprint):
    folder = output / tag
    if not folder.exists():
        return None
    info = read(folder / "metrics.json")
    if (
        info["run_fingerprint"] != fingerprint
        or digest((folder / "weights.pt").read_bytes()) != info["weights_sha256"]
    ):
        raise ValueError(f"Incompatible completed arm {folder}")
    return info


def run(args):
    from birdtrace_kd_cache import open_cache
    from birdtrace_kd_loss import calibrate

    cfg = read(args.config)
    lock = read(LOCK)
    pinned_training = {
        "seed": 42,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": 1,
        "probe_epochs": PROBE_EPOCHS,
        "fine_tune_epochs": FINE_TUNE_EPOCHS,
        "schedule": "constant within B0 stages",
        "cache_views": ["original", "horizontal_flip"],
    }
    if cfg["training"] != pinned_training or cfg["baseline"] != lock["id"]:
        raise ValueError(
            "Distillation controls differ from the supported frozen B0 recipe"
        )
    manifest = ROOT / cfg["manifest"]
    output = args.output or ROOT / cfg["output"]
    cache_path = args.cache or ROOT / cfg["cache"]
    if args.smoke:
        if args.output is None:
            output = output.parent / (output.name + "-smoke")
        if args.cache is None:
            cache_path = cache_path.parent / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    epochs = (1, 1) if args.smoke else (PROBE_EPOCHS, FINE_TUNE_EPOCHS)
    fingerprint = hashlib.sha256()
    taxonomy = ROOT / "bird_baseline/birdtrace-kd-taxonomy.json"
    cache_meta = cache_path / "cache.json"
    for path in (
        args.config,
        LOCK,
        Path(__file__),
        Path(__file__).with_name("birdtrace_kd_loss.py"),
        cache_meta,
        taxonomy,
    ):
        fingerprint.update(path.read_bytes())
    fingerprint.update(str(args.smoke).encode())
    fingerprint = fingerprint.hexdigest()
    device = torch.device(args.device)
    reports = {tag: completed(output, tag, fingerprint) for tag in ARMS}
    todo = [tag for tag in ARMS if tag in args.arms and reports[tag] is None]
    if todo:
        random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        pkg = read(ROOT / lock["model_package"] / "model.json")
        keys = [c["key"] for c in pkg["classes"]]
        with tempfile.TemporaryDirectory(prefix="bird-kd-pixels-") as tmp:
            rows, images, labels = train_val_pixels(
                manifest, lock, Path(tmp), keys, args.smoke
            )
            manifest_sha = lock["sha256"][lock["object_manifest"]]
            caches = {
                s: open_cache(cache_path, s, rows[s], keys, manifest_sha)
                for s in ("train", "val")
            }
            teachers = {s: canonical_teacher(caches[s], len(rows[s])) for s in caches}
            model = build_model(keys, device, lock)
            if args.smoke:
                checks = smoke_gradient_checks(
                    model,
                    images["train"],
                    labels["train"],
                    caches["train"],
                    ce=nn.CrossEntropyLoss(weight=torch.ones(len(keys), device=device)),
                    device=device,
                )
                atomic_json(output / "smoke-gradient-checks.json", checks)
            initial = snapshot(model)
            y = labels["train"].to(device)
            ce = nn.CrossEntropyLoss(
                weight=len(y) / (len(keys) * y.bincount(minlength=len(keys)).float())
            )
            features = torch.cat(
                [
                    run_chunks(
                        model.features, images["train"], device, features=True, flip=f
                    )
                    for f in (False, True)
                ]
            ).to(device)
            frozen = (
                features,
                run_chunks(model.features, images["val"], device, features=True).to(
                    device
                ),
            )
            schedule = rng_state(device)
            calibration_path = output / "calibration.json"
            if calibration_path.is_file():
                calibration = read(calibration_path)
                if calibration["run_fingerprint"] != fingerprint:
                    raise ValueError("Saved calibration fingerprint differs")
            else:
                anchor, _, _ = head_epochs(
                    model, frozen, labels, None, ce, keys, device, epochs[0]
                )
                if (
                    not args.smoke
                    and anchor
                    != read(ROOT / lock["run"] / "shared.json")["selected_probe"]
                ):
                    raise ValueError(f"Calibration probe failed B0 replay: {anchor}")
                # Match the first fine-tune state when measuring gradients.
                optimizer(model, "full-uniform")
                model.features.eval()
                model.classifier.train()
                config = dict(cfg, calibration=dict(cfg["calibration"]))
                if args.smoke:
                    config["calibration"]["batches"] = 2
                calibration = calibrate(
                    model,
                    images["train"],
                    labels["train"],
                    caches["train"],
                    ce,
                    device,
                    config,
                )
                calibration = dict(
                    calibration, run_fingerprint=fingerprint, anchor=anchor
                )
                atomic_json(calibration_path, calibration)
            atomic_json(
                output / "controls.json",
                {
                    "run_fingerprint": fingerprint,
                    "config_sha256": digest(args.config.read_bytes()),
                    "b0_lock_sha256": digest(LOCK.read_bytes()),
                    "cache_metadata_sha256": digest(cache_meta.read_bytes()),
                    "taxonomy_sha256": digest(taxonomy.read_bytes()),
                    "torch": str(torch.__version__),
                    "device": str(device),
                    "seed": 42,
                    "batch_size": BATCH_SIZE,
                    "deterministic": True,
                    "augmentation": "Head concatenates canonical/flipped features; FT Bernoulli .5 per photo",
                    "optimizer": "AdamW",
                    "weight_decay": 0.01,
                    "backbone_lr": 0.00003,
                    "head_ft_lr": 0.0003,
                    "probe_lr": 0.003,
                    "epochs": epochs,
                    "smoke": args.smoke,
                    "class_order": keys,
                    "manifest_sha256": manifest_sha,
                    "split_images": {s: len(m) for s, m in rows.items()},
                    "test_used": False,
                },
            )
            for tag in todo:
                model.load_state_dict(initial)
                restore_rng(schedule, device)
                knobs = {
                    "temperature": calibration["temperature"],
                    "alpha": calibration["alpha"] if cfg["arms"][tag]["logit"] else 0.0,
                    "beta": calibration["beta"]
                    if cfg["arms"][tag]["relational"]
                    else 0.0,
                }
                reports[tag] = write_arm(
                    output,
                    tag,
                    model,
                    pkg,
                    rows,
                    labels,
                    keys,
                    images,
                    ce,
                    caches,
                    teachers,
                    knobs,
                    device,
                    epochs,
                    frozen,
                    lock,
                    fingerprint,
                    args.smoke,
                )
    if all(reports.values()):
        candidates = [
            {
                "variant": tag,
                "weights": f"{tag}/weights.pt",
                "weights_sha256": r["weights_sha256"],
                "validation": r["selected_epoch"],
            }
            for tag, r in reports.items()
        ]
        selected = max(candidates, key=lambda c: rank(c["validation"]))
        kd = max(candidates[1:], key=lambda c: rank(c["validation"]))
        atomic_json(
            output / "selected.json",
            {
                **selected,
                "validation_selected_kd": kd["variant"],
                "manifest_sha256": reports["KD00"]["manifest_sha256"],
                "run_fingerprint": fingerprint,
                "candidates": candidates,
            },
        )
    print(f"Completed arms: {[tag for tag, r in reports.items() if r]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
