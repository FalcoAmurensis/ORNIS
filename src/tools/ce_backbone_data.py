"""Locked 50-species pixels and the validation replay for the CE backbone study."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from evaluate_birdcam_factorial import membership
from filelock import FileLock
from torchvision.models import mobilenet_v2
from train_baseline import PREPROCESS, ROOT, digest, evaluate
from train_birdtrace_kd import atomic_json, predictions, run_chunks
from train_expanded_kd import decode_split, manifest_rows

MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
ROSTER = ROOT / "configs/species-50.json"
ARCHIVE = ROOT / "bird_baseline/experiments/expansion-50-birdtrace-kd/KD00"
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50" / "pixels"
MANIFEST_SHA = "03540ab9b01f9e2efc2c404facd33e0cd4b27add3f48e9963dba8d127599c5b7"
ROSTER_SHA = "18142ad46f41f43c6c6ba1bc0ac48bcd4ad26a58703f4859cd6653311d8763a3"
WEIGHTS_SHA = "9f5597760846b4e4a43d593cefb29fd41b0e29d10f8d7027887bd46ae45457cb"
PREDICTIONS_SHA = "7b68382d796f932843e2d62a3c9bebcf4c40b86a26008b432c2ccb20794b430a"
METRICS_SHA = "e265157ff1be17282728a6ce036d8aa9ea1447f5eafd43fb67a6882f8e48ebbe"


def file_sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def locked_rows():
    """Check the locked three-way membership without opening any test photographs."""
    raw = MANIFEST.read_bytes()
    roster = ROSTER.read_bytes()
    if digest(raw) != MANIFEST_SHA or digest(roster) != ROSTER_SHA:
        raise ValueError("The locked 50-species manifest or class roster changed")
    entries = json.loads(roster)["classes"]
    keys = [r["key"] for r in entries]
    if [r["index"] for r in entries] != list(range(50)) or len(set(keys)) != 50:
        raise ValueError("Invalid class order in the 50-species roster")
    rows = manifest_rows(raw, keys)
    if {s: len(rs) for s, rs in rows.items()} != {
        "train": 60000,
        "val": 4455,
        "test": 4451,
    }:
        raise ValueError("Unexpected locked split counts")
    return keys, rows


def cached_pixels(rows, image_root=ROOT, cache_dir=DEFAULT_CACHE):
    """Open one split in manifest order as a private-copy uint8 tensor over a verified file."""
    splits = {r["split"] for r in rows}
    if len(splits) != 1:
        raise ValueError("A pixel cache must contain exactly one nonempty split")
    split = splits.pop()
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split {split}")
    shape = (len(rows), 3, PREPROCESS["size"], PREPROCESS["size"])
    policy = {
        "version": 1,
        "membership_sha256": membership(rows),
        "preprocess": PREPROCESS,
        "pillow": PIL.__version__,
        "torchvision": str(torchvision.__version__),
        "shape": list(shape),
    }
    fingerprint = digest(json.dumps(policy, sort_keys=True).encode())
    cache = Path(cache_dir) / f"{split}-{fingerprint}"
    cache.mkdir(parents=True, exist_ok=True)
    data = cache / "pixels.uint8"
    receipt = cache / "pixels.json"
    with FileLock(str(cache / ".lock")):
        if receipt.is_file():
            saved = json.loads(receipt.read_bytes())
            if (
                saved["policy"] != policy
                or not data.is_file()
                or data.stat().st_size != int(np.prod(shape))
                or file_sha(data) != saved["sha256"]
            ):
                raise ValueError(
                    f"Verified pixel cache no longer matches its receipt: {data}"
                )
        else:
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                work = Path(scratch)
                decoded = decode_split(rows, Path(image_root), work, "pixels")
                del decoded
                staged = work / "pixels.uint8"
                checksum = file_sha(staged)
                os.replace(staged, data)
                atomic_json(receipt, {"sha256": checksum, "policy": policy})
    return torch.from_numpy(np.memmap(data, mode="c", dtype=np.uint8, shape=shape))


@torch.inference_mode()
def verify_archived_kd00(rows, pixels, keys, device):
    """Require all 4,455 validation identities and predictions to replay before training."""
    if len(rows) != 4455 or {r["split"] for r in rows} != {"val"}:
        raise ValueError("KD00 parity requires all locked validation rows")
    if tuple(pixels.shape) != (4455, 3, 224, 224) or pixels.dtype != torch.uint8:
        raise ValueError("KD00 parity requires locked uint8 224x224 validation inputs")
    for name, expected in (
        ("weights.pt", WEIGHTS_SHA),
        ("metrics.json", METRICS_SHA),
        ("val_predictions.json", PREDICTIONS_SHA),
    ):
        if file_sha(ARCHIVE / name) != expected:
            raise ValueError(f"Historical KD00 artifact changed: {name}")
    archived = json.loads((ARCHIVE / "val_predictions.json").read_bytes())
    reference = json.loads((ARCHIVE / "metrics.json").read_bytes())["validation"]
    device = torch.device(device)
    model = mobilenet_v2(weights=None, num_classes=len(keys)).to(device).eval()
    model.load_state_dict(
        torch.load(ARCHIVE / "weights.pt", map_location="cpu", weights_only=True)
    )
    logits = run_chunks(model, pixels, device)
    actual = predictions(logits, rows, keys)
    mismatches = [
        r["photo_id"] for r, old in zip(actual, archived, strict=True) if r != old
    ]
    if mismatches:
        raise ValueError(
            f"Historical KD00 replay differs on {len(mismatches)} rows: {mismatches[:10]}"
        )
    target = torch.tensor([r["class_index"] for r in rows])
    metrics = evaluate(logits, target, keys)
    for key in ("correct", "accuracy", "macro_f1", "top3_accuracy"):
        if metrics[key] != reference[key]:
            raise ValueError(
                f"Historical KD00 replay differs in {key}: {metrics[key]} vs {reference[key]}"
            )
    if not np.isclose(metrics["loss"], reference["loss"], atol=2e-6, rtol=1e-5):
        raise ValueError(
            f"Historical KD00 validation CE differs: {metrics['loss']} vs {reference['loss']}"
        )
    return {
        "passed": True,
        "manifest_sha256": MANIFEST_SHA,
        "validation_membership_sha256": membership(rows),
        "weights_sha256": WEIGHTS_SHA,
        "archived_predictions_sha256": PREDICTIONS_SHA,
        "images": len(rows),
        "matched_predictions": len(rows),
        "mismatches": 0,
        "correct": metrics["correct"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "ce": metrics["loss"],
        "archived_ce": reference["loss"],
        "test_images_decoded": 0,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--prepare-train", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    keys, rows = locked_rows()
    pixels = cached_pixels(rows["val"], ROOT, args.cache)
    report = verify_archived_kd00(rows["val"], pixels, keys, args.device)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.report, report)
    print(json.dumps(report, indent=2), flush=True)
    if args.prepare_train:
        cached_pixels(rows["train"], ROOT, args.cache)


if __name__ == "__main__":
    main()
