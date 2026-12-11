"""Frozen ConvNeXt region descriptors for the probe. Fine-tuning computes them live."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from birdcam_factorial_losses import pooled_regions
from birdcam_factorial_registry import file_sha, read_json, write_json
from birdcam_factorial_teacher import REGION_COUNT
from filelock import FileLock
from train_baseline import prepare


def region_features(model, spatial):
    # ConvNeXt applies LayerNorm after pooling; each region is its own pooled vector.
    pooled = pooled_regions(spatial)
    count, regions, width = pooled.shape
    return model.pool_norm(pooled.reshape(-1, width, 1, 1)).reshape(
        count, regions, width
    )


@torch.no_grad()
def frozen_regions(model, pixels, device, batch_size, cache_dir, key):
    folder = Path(cache_dir) / ("regions-" + key)
    folder.mkdir(parents=True, exist_ok=True)
    array = folder / "regions.npy"
    receipt = folder / "receipt.json"
    width = model.classifier[-1].in_features
    shape = (2 * len(pixels), REGION_COUNT, width)
    with FileLock(str(folder / ".lock")):
        if not receipt.exists():
            started = time.monotonic()
            model.eval()
            with tempfile.TemporaryDirectory(dir=folder) as temporary:
                staged = Path(temporary) / array.name
                dest = np.lib.format.open_memmap(
                    staged, mode="w+", dtype=np.float32, shape=shape
                )
                for view in (0, 1):
                    offset = view * len(pixels)
                    for start in range(0, len(pixels), batch_size):
                        batch = pixels[start : start + batch_size]
                        prepared = prepare(batch.flip(-1) if view else batch, device)
                        values = region_features(model, model.features(prepared))
                        dest[offset + start : offset + start + len(batch)] = (
                            values.cpu().numpy()
                        )
                dest.flush()
                del dest
                checksum = file_sha(staged)
                os.replace(staged, array)
                write_json(
                    receipt,
                    {
                        "key": key,
                        "sha256": checksum,
                        "seconds": time.monotonic() - started,
                    },
                )
        record = read_json(receipt)
        if record["key"] != key or record["sha256"] != file_sha(array):
            raise ValueError("Frozen student SDD features changed")
        mapped = np.load(array, mmap_mode="c", allow_pickle=False)
        if mapped.shape != shape or mapped.dtype != np.float32:
            raise ValueError("Unexpected frozen SDD feature layout")
        return torch.from_numpy(mapped)
