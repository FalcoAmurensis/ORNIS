"""Score a finished validation-selected B1 checkpoint on the fixed offline panel."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from b1_resolution_data import pixels_at_size
from bird_classification_metrics import classification_metrics
from ce_backbone_analysis import _json
from ce_backbone_data import locked_rows
from ce_backbone_train import _forward_in_batches, build_model
from filelock import FileLock
from run_b1_resolution import (
    CELLS,
    DEFAULT_SCRATCH,
    ROOT,
    STUDY,
    freeze,
    identifier,
    read,
    sha,
)


def offline(study, tag, scratch, device):
    folder = study / "evaluation/rolling" / tag
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".offline.lock")):
        entry = freeze(study, cell_id=tag)
        lock = sha(folder / "selection.json")
        dest = folder / "offline.json"
        archive = folder / "offline.npz"
        if dest.is_file():
            previous = read(dest)
            if previous["selection_sha256"] != lock or previous[
                "predictions_sha256"
            ] != sha(archive):
                raise ValueError(f"Early evaluation changed for {tag}")
            return previous
        keys, splits = locked_rows()
        rows = splits["test"]
        pixels = pixels_at_size(rows, entry["size"], scratch / "pixels")
        net = build_model("convnext_tiny", len(keys))
        net.load_state_dict(
            torch.load(
                ROOT / entry["weights_path"], map_location="cpu", weights_only=True
            )
        )
        net.to(device).eval()
        logits = _forward_in_batches(net, pixels, 32, device, pixels=True).numpy()
        labels = np.array([r["class_index"] for r in rows])
        metrics = classification_metrics(logits, labels)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            scratch_npz = Path(tmp) / "offline.npz"
            np.savez_compressed(
                scratch_npz,
                photo_id=[str(r["photo_id"]) for r in rows],
                group_id=[r["group_id"] for r in rows],
                class_order=keys,
                labels=labels,
                logits=logits,
            )
            os.replace(scratch_npz, archive)
        report = {
            "id": tag,
            "weights_sha256": entry["weights_sha256"],
            "metrics_sha256": entry["metrics_sha256"],
            "selection_sha256": lock,
            "device": str(device),
            "dtype": "float32",
            "predictions_sha256": sha(archive),
            "test": metrics,
        }
        _json(dest, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument(
        "--cells", nargs="+", choices=[identifier(*x) for x in CELLS], required=True
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    for cell in args.cells:
        v = offline(args.study.resolve(), cell, args.scratch, torch.device(args.device))
        print(
            json.dumps(
                {k: v["test"][k] for k in ("correct", "n", "accuracy", "macro_f1")}
                | {"id": cell}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
