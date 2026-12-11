"""Verify the production ConvNeXt paths on three locked photos and both teacher views."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from advanced_kd_train import optimizer, recipe, region_features
from b1_resolution_data import decode_row
from b1_resolution_train import build_student, verified_targets
from birdcam_factorial_losses import FactorialLoss
from birdcam_factorial_registry import write_json
from birdtrace_kd_loss import kd_terms
from ce_backbone_data import MANIFEST_SHA, ROSTER_SHA, locked_rows
from ce_backbone_train import FT, configure_runtime
from train_baseline import prepare


def verify(sample, size, device):
    configure_runtime()
    keys, rows = locked_rows()
    teacher = verified_targets(rows, keys)["train"]
    with np.load(sample, allow_pickle=False) as archive:
        indices = archive["indices"].tolist()
        matched = [rows["train"][i] for i in indices]
        if (
            len(indices) != 3
            or archive["photo_ids"].tolist() != [r["photo_id"] for r in matched]
            or str(archive["manifest_sha256"]) != MANIFEST_SHA
            or str(archive["taxonomy_sha256"]) != ROSTER_SHA
        ):
            raise ValueError(
                "SDD verification sample does not match locked training rows"
            )
        np.testing.assert_array_equal(archive["global_logits"], teacher.logits[indices])
        local = torch.as_tensor(archive["local"].reshape(6, 20, 50), device=device)
    teacher_logits = torch.as_tensor(
        teacher.logits[indices].reshape(6, 50), device=device
    )
    teacher_feats = torch.as_tensor(
        teacher.features[indices].reshape(6, -1), device=device
    )
    pixels = torch.stack([decode_row(r, size) for r in matched])
    x = prepare(torch.stack((pixels, pixels.flip(-1)), dim=1).flatten(0, 1), device)
    labels = torch.tensor(
        [r["class_index"] for r in matched for _ in range(2)], device=device
    )
    model = build_student(50, 42, device, size == 384)
    model.eval()
    base = {"backbone": "convnext_tiny", "arm": "KD03", "seed": 42, "size": size}
    spec = recipe(base, "1111", 42)
    objective = FactorialLoss(spec).to(device)
    opt = optimizer(model, objective, FT, spec)
    with torch.no_grad():
        expected = model(x)
    spatial = model.features(x)
    width = spatial.shape[-1]
    features = model.pool_norm(model.pool(spatial)).flatten(1)
    logits = model.classify(features)
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-6)
    regions = model.classifier[-1](region_features(model, spatial))
    # Independently reconstruct the 4x4 row-major windows and their four 2x2 quadrants.
    # Pool the 4x4 grid before applying LayerNorm even for overlapping windows at 224.
    fine = [
        [
            spatial[
                :,
                :,
                r * width // 4 : math.ceil((r + 1) * width / 4),
                c * width // 4 : math.ceil((c + 1) * width / 4),
            ].mean((-1, -2))
            for c in range(4)
        ]
        for r in range(4)
    ]
    coarse = [
        torch.stack(
            [fine[2 * r + i][2 * c + j] for i in range(2) for j in range(2)]
        ).mean(0)
        for r in range(2)
        for c in range(2)
    ]
    with torch.no_grad():
        reference = torch.stack(
            [
                model.classifier[-1](model.pool_norm(v[:, :, None, None]).flatten(1))
                for v in coarse + [v for row in fine for v in row]
            ],
            dim=1,
        )
        torch.testing.assert_close(regions, reference, rtol=1e-4, atol=1e-5)
    criterion = torch.nn.CrossEntropyLoss()
    params = (model.classifier[-1].weight, spatial)
    for arm in ("KD00", "KD01", "KD02", "KD03"):
        control = FactorialLoss(recipe(dict(base, arm=arm), "0000", 42))
        loss, _ = control(
            logits, features, labels, teacher_logits, teacher_feats, criterion
        )
        historical = kd_terms(
            logits,
            features,
            labels,
            teacher_logits,
            teacher_feats,
            criterion,
            temperature=2,
            alpha=0.5 if arm in ("KD01", "KD03") else 0,
            beta=10 if arm in ("KD02", "KD03") else 0,
        )[0]
        torch.testing.assert_close(loss, historical, rtol=0, atol=0)
        for a, b in zip(
            torch.autograd.grad(loss, params, retain_graph=True),
            torch.autograd.grad(historical, params, retain_graph=True),
            strict=True,
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    model.classifier.train()
    total, stats = objective(
        model.classify(features),
        features,
        labels,
        teacher_logits,
        teacher_feats,
        criterion,
        student_local=regions,
        teacher_local=local,
        progress=0.5,
    )
    total.backward()
    norms = [p.grad.norm() for g in opt.param_groups for p in g["params"]]
    if not torch.isfinite(torch.stack(norms)).all() or max(norms) <= 0:
        raise FloatingPointError("Nonfinite or missing fine-tuning gradient")
    previous = model.classifier[-1].weight.detach().clone()
    opt.step()
    if torch.equal(previous, model.classifier[-1].weight):
        raise ValueError("AdamW step did not update the native head")
    return {
        "status": "passed",
        "size": size,
        "device": str(device),
        "photo_ids": [r["photo_id"] for r in matched],
        "views": 6,
        "spatial_grid": list(spatial.shape[-2:]),
        "region_logits": list(regions.shape),
        "global_max_abs": float((logits.detach() - expected).abs().max()),
        "region_max_abs": float((regions.detach() - reference).abs().max()),
        "all_off_gradient_parity": ["KD00", "KD01", "KD02", "KD03"],
        "all_on_total": float(stats["total_loss"]),
        "updated_parameter_tensors": len(norms),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        type=Path,
        required=True,
        help="NPZ from factorial_local_cache --verify-sample",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--size", type=int, choices=(224, 384), default=384)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.sample, args.size, torch.device(args.device))
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result))
