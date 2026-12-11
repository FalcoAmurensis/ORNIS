"""Render locked B1 study inputs directly from each manifest asset at its study size."""

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from ce_backbone_data import cached_pixels, file_sha
from evaluate_birdcam_factorial import membership
from filelock import FileLock
from train_baseline import PREPROCESS, ROOT, digest, read_rgb
from train_birdtrace_kd import atomic_json


def policy(size):
    if size not in (224, 384):
        raise ValueError(f"Unknown B1 resolution: {size}")
    return dict(PREPROCESS, size=size)


def decode_row(row, size, image_root=ROOT):
    root = Path(image_root).resolve()
    path = (root / row["relative_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image outside study root: {path}")
    raw = path.read_bytes()
    if digest(raw) != row["sha256"]:
        raise ValueError(f"B1 source changed: {path}")
    return read_rgb(raw, policy(size))


def pixels_at_size(rows, size, cache_dir, image_root=ROOT):
    """Return verified, ordered, file-backed uint8 NCHW. The original 224 cache is compatible."""
    preprocess = policy(size)
    if size == 224:
        return cached_pixels(rows, image_root, cache_dir)
    splits = {r["split"] for r in rows}
    if len(splits) != 1 or not splits <= {"train", "val", "test"}:
        raise ValueError("B1 pixel cache requires one non-empty manifest split")
    split = splits.pop()
    shape = (len(rows), 3, size, size)
    specification = {
        "version": 1,
        "membership_sha256": membership(rows),
        "preprocess": preprocess,
        "pillow": PIL.__version__,
        "torchvision": str(torchvision.__version__),
        "shape": list(shape),
    }
    fingerprint = digest(json.dumps(specification, sort_keys=True).encode())
    cache = Path(cache_dir) / f"{split}-{fingerprint}"
    cache.mkdir(parents=True, exist_ok=True)
    receipt, data = cache / "pixels.json", cache / "pixels.uint8"
    with FileLock(str(cache / ".lock")):
        if receipt.exists():
            record = json.loads(receipt.read_bytes())
            if (
                record["policy"] != specification
                or data.stat().st_size != int(np.prod(shape))
                or file_sha(data) != record["sha256"]
            ):
                raise ValueError(f"B1 pixel cache verification failed: {data}")
        else:
            with tempfile.TemporaryDirectory(dir=cache) as directory:
                staged = Path(directory) / "pixels.uint8"
                dest = np.memmap(staged, mode="w+", dtype=np.uint8, shape=shape)
                with ThreadPoolExecutor(max_workers=8) as pool:
                    def render(row):
                        return decode_row(row, size, image_root).numpy()

                    for i in range(0, len(rows), 128):
                        for j, image in enumerate(pool.map(render, rows[i : i + 128]), i):
                            dest[j] = image
                dest.flush()
                del dest
                checksum = file_sha(staged)
                os.replace(staged, data)
                atomic_json(receipt, {"sha256": checksum, "policy": specification})
            print(f"Verified {split} native images at {size}px: {len(rows)}", flush=True)
    return torch.from_numpy(np.memmap(data, mode="c", dtype=np.uint8, shape=shape))
