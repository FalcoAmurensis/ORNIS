"""Exercise the factorial loss and real student on three paired training photos."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from birdcam_factorial_losses import FactorialLoss, student_local_logits
from birdcam_factorial_registry import (
    ARMS,
    CACHE,
    IDS,
    MANIFEST,
    ROOT,
    STUDY,
    TAXONOMY,
    file_sha,
    make_config,
    read_json,
    validate_config,
    write_json,
)
from expanded_kd_cache import open_cache, read_roster
from train_baseline import PREPROCESS, prepare, read_rgb
from train_birdcam_factorial import initialization_digest
from train_birdtrace_kd import LOCK, build_model, read, restore_rng, rng_state


def load_views(sample_path, registry):
    controls = registry["study_controls"]
    with MANIFEST.open(encoding="utf8") as handle:
        train = [r for line in handle if (r := json.loads(line))["split"] == "train"]
    keys, _ = read_roster(TAXONOMY)
    manifest_sha = file_sha(MANIFEST)
    cache = open_cache(
        CACHE, "train", train, keys, manifest_sha, taxonomy_path=TAXONOMY
    )
    if file_sha(CACHE / "cache.json") != controls["cache_metadata_sha256"]:
        raise ValueError("Teacher cache differs from the controlled study")
    hashes = {
        "manifest_sha256": manifest_sha,
        "taxonomy_sha256": file_sha(TAXONOMY),
        "teacher_sha256": read_json(CACHE / "cache.json")["identity"]["teacher_sha256"],
    }
    with np.load(sample_path, allow_pickle=False) as archive:
        for key, digest in hashes.items():
            if str(archive[key].item()) != digest or controls[key] != digest:
                raise ValueError(f"Teacher sample has a different {key}")
        ids = [0, len(train) // 2, len(train) - 1]
        if archive["indices"].tolist() != ids:
            raise ValueError("Unexpected training sample indices")
        rows = [train[i] for i in ids]
        photo_ids = [r["photo_id"] for r in rows]
        if archive["photo_ids"].tolist() != photo_ids:
            raise ValueError("Teacher sample and training row order differ")
        local = archive["local"]
        global_logits = archive["global_logits"]
        if local.shape != (3, 2, 20, 50) or global_logits.shape != (3, 2, 50):
            raise ValueError("Unexpected sample roster, orientations or region count")
        np.testing.assert_array_equal(global_logits, cache.logits[ids])
        differences = []
        for group in (local[:, :, :4], local[:, :, 4:]):
            reconstruct = group.mean(axis=2)
            np.testing.assert_allclose(reconstruct, global_logits, rtol=2e-4, atol=5e-4)
            differences.append(float(np.max(np.abs(reconstruct - global_logits))))
        provenance = {
            **hashes,
            "photo_ids": photo_ids,
            "train_indices": ids,
            "views": ["canonical", "horizontal_flip"],
            "max_abs_teacher_global_vs_original_cache": float(
                archive["max_abs_vs_cached_global"]
            ),
            "max_abs_local_grid_mean_vs_cached_global": differences,
        }
    views, labels = [], []
    for row in rows:
        path = (ROOT / row["relative_path"]).resolve()
        if not path.is_relative_to(ROOT) or file_sha(path) != row["sha256"]:
            raise ValueError("Selected crop does not match the training manifest")
        canonical = read_rgb(path.read_bytes(), PREPROCESS)
        views.extend((canonical, canonical.flip(-1)))
        labels.extend((row["class_index"],) * 2)
    counts = torch.tensor(
        [registry["controls"]["split_images_by_class"]["train"][key] for key in keys]
    )
    ce = torch.nn.CrossEntropyLoss(weight=len(train) / (len(keys) * counts.float()))
    return (
        keys,
        prepare(torch.stack(views), "cpu"),
        torch.tensor(labels),
        torch.from_numpy(global_logits.reshape(-1, 50)),
        torch.from_numpy(np.asarray(cache.features[ids]).reshape(len(labels), -1)),
        torch.from_numpy(local.reshape(-1, 20, 50)),
        ce,
        provenance,
    )


def check_cell(cfg, model, start_rng, x, labels, teacher, features, local, ce):
    validate_config(cfg)
    objective = FactorialLoss(cfg).to(x.device)
    model.zero_grad(set_to_none=True)
    restore_rng(start_rng, x.device)
    spatial = model.features(x)
    pooled = spatial.mean((-2, -1))
    logits = model.classifier(pooled)
    student_local = (
        student_local_logits(spatial, model.classifier) if objective.sdd else None
    )
    loss, metrics = objective(
        logits,
        pooled,
        labels,
        teacher,
        features,
        ce,
        student_local=student_local,
        teacher_local=local if objective.sdd else None,
        progress=0.5,
    )
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None for g in grads):
        raise RuntimeError("Missing student gradients")
    norm = torch.stack([g.norm() for g in grads]).norm()
    if (
        not torch.isfinite(norm)
        or norm <= 0
        or not all(torch.isfinite(v) for v in metrics.values())
    ):
        raise FloatingPointError("Nonfinite diagnostics or invalid student gradient")
    record = {
        "experiment_id": cfg["experiment"]["id"],
        "recipe": cfg["baseline"]["source_experiment"],
        "total_loss": loss.item(),
        "student_gradient_norm": norm.item(),
    }
    if objective.ctkd is not None:
        grad = objective.ctkd.raw.grad
        if grad is None or not torch.isfinite(grad) or grad == 0:
            raise FloatingPointError("Invalid temperature gradient")
        record["ctkd_gradient"] = grad.item()
    return record


def run(sample_path, study, device="cpu"):
    device = torch.device(device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    registry = read_json(study / "baseline_manifest.json")
    keys, x, labels, teacher, features, local, ce, source = load_views(
        sample_path, registry
    )
    x, labels, teacher, features, local, ce = (
        value.to(device) for value in (x, labels, teacher, features, local, ce)
    )
    model = build_model(keys, device, read(LOCK))
    model.features.eval()
    model.classifier.train()
    digest = initialization_digest(model)
    start_rng = rng_state(device)
    method_profile = read_json(study / "experiment_manifest.json")["method_profile"]
    records = []
    b1 = registry["baselines"]["B1"]["source_experiment"]
    for eid in IDS:
        if eid.endswith("0"):
            recipes = ("KD00",)
        else:
            recipes = (b1,) if b1 is not None else ARMS[1:]
        for recipe in recipes:
            smoke_registry = deepcopy(registry)
            if eid.endswith("1") and b1 is None:
                # Only the in-memory fixture is resolved; the operational registry stays pending.
                smoke_registry["baselines"]["B1"] = {
                    "status": "frozen",
                    "source_experiment": recipe,
                }
            cfg = make_config(eid, smoke_registry, profile=method_profile)
            records.append(
                check_cell(
                    cfg, model, start_rng, x, labels, teacher, features, local, ce
                )
            )
    if initialization_digest(model) != digest:
        raise RuntimeError(
            "Smoke pass unexpectedly changed student weights or BN state"
        )
    result = {
        "device": device.type,
        "seed": 42,
        "torch": str(torch.__version__),
        "optimizer_steps": 0,
        "student_initialization_sha256": digest,
        "source": source,
        "b1_selected_recipe": b1,
        "b1_candidate_fixtures": list(ARMS[1:]) if b1 is None else [],
        "distinct_configurations": len({r["experiment_id"] for r in records}),
        "forward_backward_checks": len(records),
        "results": records,
    }
    suffix = f"_{b1}_{device.type}" if b1 else ("" if device.type == "cpu" else "_cuda")
    destination = study / "verification" / f"real_smoke{suffix}.json"
    write_json(destination, result)
    print(
        f"{len(records)} real-input passes over {result['distinct_configurations']} IDs at {destination}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        required=True,
        type=Path,
        help="NPZ from factorial_local_cache.py --verify-sample --sample-output",
    )
    parser.add_argument("--study", default=STUDY, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.sample, args.study, args.device)
