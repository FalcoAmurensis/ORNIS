"""Measure calibrated KD losses at the untrained B0 head on one real CPU replay batch."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from birdtrace_kd_cache import B0_SHA, open_cache
from birdtrace_kd_loss import kd_terms
from train_baseline import BATCH_SIZE, PREPROCESS, ROOT, prepare, read_rgb
from train_birdtrace_kd import LOCK, atomic_json, build_model


def diagnose(run, cache):
    calibration = json.loads((run / "calibration.json").read_bytes())
    knobs = {k: calibration[k] for k in ("temperature", "alpha", "beta")}
    lock = json.loads(LOCK.read_bytes())
    package = json.loads((ROOT / lock["model_package"] / "model.json").read_bytes())
    keys = [c["key"] for c in package["classes"]]
    manifest = (ROOT / lock["object_manifest"]).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != B0_SHA:
        raise ValueError("Changed B0 manifest")
    train = [
        r
        for line in manifest.splitlines()
        if (r := json.loads(line))["split"] == "train"
    ]
    targets = open_cache(cache, "train", train, keys, B0_SHA)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    model = build_model(keys, torch.device("cpu"), lock)
    model.features.eval().requires_grad_(False)
    model.classifier.train()
    # Same B0 raw head creation and first CPU randperm for the 2*N-view linear probe.
    indices = torch.randperm(2 * len(train))[:BATCH_SIZE]
    ids, flips = indices % len(train), indices >= len(train)
    teacher_logits, teacher_features = targets.gather(ids, flips)
    batch = []
    for i, flip in zip(ids.tolist(), flips.tolist(), strict=True):
        row = train[i]
        raw = (ROOT / lock["image_root"] / row["relative_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed raw pixels: {row['photo_id']}")
        img = read_rgb(raw, PREPROCESS)
        batch.append(img.flip(-1) if flip else img)
    labels = torch.tensor([r["class_index"] for r in train])
    ce_func = torch.nn.CrossEntropyLoss(
        weight=len(train) / (len(keys) * labels.bincount(minlength=len(keys)).float())
    )
    with torch.no_grad():
        features = model.features(prepare(torch.stack(batch), "cpu")).mean((2, 3))
    dropout_state = hashlib.sha256(
        torch.random.get_rng_state().numpy().tobytes()
    ).hexdigest()
    logits = model.classifier(features)
    total, ce, kl, rel = kd_terms(
        logits,
        features,
        labels[ids],
        teacher_logits,
        teacher_features,
        ce_func,
        **knobs,
    )

    def grads(loss):
        g = torch.autograd.grad(
            loss, tuple(model.classifier.parameters()), retain_graph=True
        )
        return torch.cat([p.flatten() for p in g])

    ce_grad, kl_grad, total_grad = (grads(loss) for loss in (ce, kl, total))
    if (
        rel.requires_grad
        or features.requires_grad
        or any(p.grad is not None for p in model.parameters())
    ):
        raise ValueError("Unexpected gradient path or mutation")
    torch.testing.assert_close(total_grad, ce_grad + knobs["alpha"] * kl_grad)
    ce_norm, kl_norm = float(ce_grad.norm()), float(kl_grad.norm())
    result = {
        "device": "CPU",
        "torch": str(torch.__version__),
        "seed": 42,
        "batch_size": len(ids),
        "description": "Independent CPU replay of first B0 randperm batch with raw ImageNet backbone, fresh 21-way head, training dropout. CUDA uses a separate dropout RNG.",
        "full_run_fingerprint": calibration["run_fingerprint"],
        "calibration_sha256": hashlib.sha256(
            (run / "calibration.json").read_bytes()
        ).hexdigest(),
        "initial_head_weight_sha256": hashlib.sha256(
            model.classifier[1].weight.detach().numpy().tobytes()
        ).hexdigest(),
        "cpu_rng_sha256_before_dropout": dropout_state,
        "dropout_probability": model.classifier[0].p,
        "knobs": knobs,
        "split": "train",
        "photo_ids": [train[i]["photo_id"] for i in ids.tolist()],
        "indices": ids.tolist(),
        "flips": flips.tolist(),
        "ce": float(ce.detach()),
        "kl_raw": float(kl.detach()),
        "kl_weighted": float((knobs["alpha"] * kl).detach()),
        "relation_raw": float(rel.detach()),
        "relation_weighted": float((knobs["beta"] * rel).detach()),
        "total": float(total.detach()),
        "head_grad_norm_ce": ce_norm,
        "head_grad_norm_kl_raw": kl_norm,
        "head_grad_norm_kl_weighted": knobs["alpha"] * kl_norm,
        "head_grad_norm_weighted_total": float(total_grad.norm()),
        "raw_kl_to_ce_gradient_ratio": kl_norm / ce_norm,
        "weighted_kl_to_ce_gradient_ratio": knobs["alpha"] * kl_norm / ce_norm,
        "ce_kl_gradient_cosine": float(
            torch.nn.functional.cosine_similarity(ce_grad, kl_grad, dim=0)
        ),
        "frozen_relation_requires_grad": rel.requires_grad,
        "head_grad_norm_frozen_relation": 0.0,
        "optimizer_steps_taken": 0,
        "trainer_rng_or_weights_modified": False,
    }
    atomic_json(run / "initial-head-gradients.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "knobs",
                    "ce",
                    "kl_raw",
                    "relation_raw",
                    "weighted_kl_to_ce_gradient_ratio",
                    "ce_kl_gradient_cosine",
                    "frozen_relation_requires_grad",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=ROOT / "bird_baseline/experiments/b0-birdtrace-kd"
    )
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "workspace/birdtrace-kd-cache/full"
    )
    args = parser.parse_args()
    diagnose(args.run, args.cache)
