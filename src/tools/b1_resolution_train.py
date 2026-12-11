"""Run a single matched ConvNeXt-Tiny resolution × BirdTrace objective study cell."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import b1_resolution_data as data
import ce_backbone_kd_train as kd
import ce_backbone_train as ce
import torch
from ce_backbone_data import MANIFEST_SHA, locked_rows
from run_ce_backbones import INITIAL, ROOT, WEIGHTS
from torch.utils.checkpoint import checkpoint_sequential
from train_baseline import prepare
from train_birdtrace_kd import atomic_json, batch_summary, distill_batch, restore_rng, rng_state

BACKBONE = "convnext_tiny"
ARMS = ("KD00", "KD01", "KD02", "KD03")
STUDY = ROOT / "bird_baseline/experiments/b1-kd-resolution-factorial"
BATCH = 32
DEFAULT_SCRATCH = Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50"


def cell_id(size, arm, seed):
    return f"B1-{size}-{arm}-s{seed}"


def objective(arm):
    if arm == "KD00":
        return {"temperature": 2, "alpha": 0.0, "beta": 0.0}
    return kd.coefficients(arm + "B2")


class CheckpointedFeatures(torch.nn.Sequential):
    """Retain the same native state keys and logical batch across memory-saving recomputations."""

    def forward(self, x):
        if torch.is_grad_enabled():
            return checkpoint_sequential(self, len(self), x, use_reentrant=False)
        return super().forward(x)


def build_student(n_classes, seed, device, checkpointing):
    filename, expected = INITIAL[BACKBONE]
    path = WEIGHTS / filename
    if ce._file_digest(path) != expected:
        raise ValueError(f"ConvNeXt-Tiny initialization changed: {path}")
    torch.manual_seed(seed)
    model = ce.build_model(BACKBONE, n_classes, weights_path=path, seed=seed)
    if checkpointing:
        model.features = CheckpointedFeatures(*model.features.children())
    return model.to(device)


def verified_targets(rows, keys):
    if ce._file_digest(kd.DEFAULT_TEACHER_CACHE / "cache.json") != kd.TEACHER_CACHE_SHA:
        raise ValueError("Teacher cache identity changed")
    return kd._open_targets(kd.DEFAULT_TEACHER_CACHE, rows, keys)


def checkpoint_parity(x, labels, ids, views, target, knobs, seed, device, n_classes):
    """Check every gradient and the native logits on the same real subset and dropout draw."""
    model = build_student(n_classes, seed, device, False).eval()
    model.classifier.train()
    state = rng_state(device)
    expected_grads = {}
    for recompute in (False, True):
        if recompute:
            model.features = CheckpointedFeatures(*model.features.children())
            restore_rng(state, device)
        model.zero_grad(set_to_none=True)
        f = model.pooled_features(prepare(x, device))
        logits = model.classify(f)
        loss = distill_batch(
            logits, f, labels, ids, views, target, torch.nn.CrossEntropyLoss(), knobs,
            torch.zeros(7, dtype=torch.float64, device=device),
        )
        loss.backward()
        if recompute:
            torch.testing.assert_close(logits.detach().cpu(), expected_logits, atol=1e-6, rtol=1e-5)
            for name, p in model.named_parameters():
                torch.testing.assert_close(p.grad.cpu(), expected_grads[name], atol=1e-6, rtol=1e-5)
        else:
            expected_logits = logits.detach().cpu().clone()
            expected_grads = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()}
    return {"photos": len(x), "verified_parameter_tensors": len(expected_grads), "atol": 1e-6, "rtol": 1e-5}


def smoke(args, rows, keys):
    """One real full fine-tuning optimizer step, with the same targets/augmentations as epoch 1."""
    targets = verified_targets(rows, keys)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    order, flags = ce._schedule(args.seed, ce.FT, 1, len(rows["train"]))
    ids = order[:BATCH]
    views = flags[ids]
    selected = [rows["train"][i] for i in ids.tolist()]
    pixels = torch.stack([data.decode_row(r, args.size) for r in selected])
    pixels[views] = pixels[views].flip(-1)
    labels = torch.tensor([r["class_index"] for r in selected], device=device)
    parity = None
    if args.activation_checkpointing:
        parity = checkpoint_parity(
            pixels[:2], labels[:2], ids[:2], views[:2], targets["train"], objective(args.arm),
            args.seed, device, len(keys),
        )
    model = build_student(len(keys), args.seed, device, args.activation_checkpointing)
    model.eval()
    model.classifier.train()
    opt = ce._optimizer(model, ce.FT)
    features = model.pooled_features(prepare(pixels, device))
    logits = model.classify(features)
    if logits.shape != (BATCH, len(keys)) or features.shape != (BATCH, 768):
        raise ValueError(f"Unexpected B1 smoke shapes: {features.shape} {logits.shape}")
    sums = torch.zeros(7, dtype=torch.float64, device=device)
    loss = distill_batch(
        logits, features, labels, ids, views, targets["train"],
        torch.nn.CrossEntropyLoss(), objective(args.arm), sums,
    )
    loss.backward()
    norms = torch.stack([p.grad.norm() for p in model.parameters() if p.requires_grad])
    if not bool(torch.isfinite(norms).all() and norms.max() > 0):
        raise ValueError("Invalid full-finetuning gradients")
    opt.step()
    summary = batch_summary(sums, BATCH)
    peak = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
    result = {
        "status": "passed", "cell": cell_id(args.size, args.arm, args.seed),
        "size": args.size, "seed": args.seed, "arm": args.arm, "batch_size": BATCH,
        "activation_checkpointing": args.activation_checkpointing, "device": str(device),
        "checkpoint_gradient_parity": parity,
        "manifest_sha256": MANIFEST_SHA, "teacher_cache_sha256": kd.TEACHER_CACHE_SHA,
        "photo_ids": [r["photo_id"] for r in selected], "flipped": views.tolist(),
        "peak_vram_bytes": peak, "objectives": summary,
    }
    output = args.study / "smoke" / (result["cell"] + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train"))
    parser.add_argument("--size", type=int, choices=(224, 384), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--activation-checkpointing", action="store_true")
    args = parser.parse_args()
    ce.configure_runtime()
    keys, all_rows = locked_rows()
    rows = {split: all_rows.pop(split) for split in ("train", "val")}
    del all_rows
    if args.action == "smoke":
        try:
            result = smoke(args, rows, keys)
        except torch.OutOfMemoryError:
            if args.device != "cuda" or args.size != 384 or args.activation_checkpointing:
                raise
            result = None
        if result is None:
            gc.collect()
            torch.cuda.empty_cache()
            args.activation_checkpointing = True
            print("Retrying 384px logical batch 32 with activation checkpointing.", flush=True)
            result = smoke(args, rows, keys)
    else:
        from b1_resolution_fit import train

        result = train(args, rows, keys)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
