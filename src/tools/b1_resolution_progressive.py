"""Score completed B1 students against all four panels while other cells train."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from b1_resolution_eval import (
    DEFAULT_ROOT,
    MANIFEST_SHA,
    PANELS,
    STUDENTS,
    check_identity,
    check_receipt,
    evaluate_cell,
    fixed_inputs,
)
from ce_backbone_analysis import _atomic, _json, _read, _sha
from run_b1_resolution import freeze

EVIDENCE = ("metrics.json", *(s + ".npz" for s in PANELS))


def publish_summary(folder, tag, entry):
    """Publish only after every staged artifact and its per-cell lock are verified."""
    full = folder / "full"
    receipt = _read(full / "receipt.json")
    expected = {
        "id": tag,
        "device": "cpu",
        "weights_sha256": entry["weights_sha256"],
        "metrics_sha256": entry["metrics_sha256"],
        "manifest_sha256": MANIFEST_SHA,
        "individual_selection_sha256": _sha(folder / "selection.json"),
    }
    if any(receipt["binding"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"Rolling result differs from validation-selected cell {tag}")
    check_receipt(full, receipt["binding"], EVIDENCE)
    summary = folder / "metrics.json"
    if summary.exists():
        if _sha(summary) != receipt["files"]["metrics.json"]:
            raise ValueError(f"Published rolling summary changed: {tag}")
    else:
        _atomic(summary, (full / "metrics.json").read_bytes())
    return receipt


def compare_final(root, tag):
    """Compare fresh CUDA results with the independent CPU observations, photo by photo."""
    rolling = root / "evaluation/rolling" / tag
    canonical = root / "evaluation/runs" / tag
    chosen = freeze(root, cell_id=tag)
    frozen = _read(root / "selection.json")
    if chosen != next(r for r in frozen["runs"] if r["id"] == tag):
        raise ValueError(f"Per-cell and full-study selections differ: {tag}")
    early = publish_summary(rolling, tag, chosen)
    verified = _read(canonical / "receipt.json")
    binding = verified["binding"]
    matching = (
        "id",
        "weights_sha256",
        "manifest_sha256",
        "field_boxes_sha256",
        "class_order",
        "training_reference_n",
        "external_receipt_sha256",
    )
    if (
        binding["device"] != "cuda"
        or binding["selection_sha256"] != _sha(root / "selection.json")
        or any(binding[k] != early["binding"][k] for k in matching)
    ):
        raise ValueError(f"CPU and CUDA provenance differ: {tag}")
    check_receipt(canonical, binding, EVIDENCE)
    comparison = {}
    for split in PANELS:
        name = split + ".npz"
        with (
            np.load(rolling / "full" / name, allow_pickle=False) as cpu,
            np.load(canonical / name, allow_pickle=False) as cuda,
        ):
            fields = ("labels", "class_order", "photo_id", "group_id", "input_sha256")
            check_identity(
                cpu, cuda, (*fields, "crop_status") if split == "test" else fields
            )
            a, b = cpu["logits"], cuda["logits"]
            if a.shape != b.shape:
                raise ValueError(f"CPU and CUDA logit dimensions differ: {split}")
            early_pred, final_pred = a.argmax(1), b.argmax(1)
            changed = early_pred != final_pred
            truth = cuda["labels"]
            comparison[split] = {
                "photos": len(truth),
                "changed_top1": int(changed.sum()),
                "changed_photo_ids": cuda["photo_id"][changed].tolist(),
                "cpu_correct": int((early_pred == truth).sum()),
                "cuda_correct": int((final_pred == truth).sum()),
                "max_abs_logit_delta": float(np.abs(a - b).max()),
            }
    _json(
        rolling / "cpu-vs-final.json",
        {
            "id": tag,
            "weights_sha256": chosen["weights_sha256"],
            "individual_selection_sha256": early["binding"][
                "individual_selection_sha256"
            ],
            "selection_sha256": binding["selection_sha256"],
            "cpu_receipt_sha256": _sha(rolling / "full/receipt.json"),
            "cuda_receipt_sha256": _sha(canonical / "receipt.json"),
            "panels": comparison,
        },
    )


def run(args):
    import torch
    from b1_resolution_data import pixels_at_size
    from ce_backbone_train import configure_runtime
    from filelock import FileLock

    root = args.root.resolve()
    folder = root / "evaluation/rolling"
    folder.mkdir(parents=True, exist_ok=True)
    configure_runtime()
    torch.set_num_threads(args.threads)
    verified_pixels = {}

    def load_pixels(rows, size, cache):
        # All cells below share the same row objects from the pinned manifest. Reuse the
        # file-backed tensor after its first full hash verification at each resolution.
        key = (id(rows), size)
        if key not in verified_pixels:
            verified_pixels[key] = pixels_at_size(rows, size, cache)
        return verified_pixels[key]

    # One CPU evaluation at a time to bound contention with the GPU training loader.
    with FileLock(str(folder / ".full-cpu.lock")):
        inputs = None
        for tag in args.cell:
            entry = freeze(root, cell_id=tag)
            target = folder / tag
            if not (target / "full").is_dir():
                if inputs is None:
                    inputs = fixed_inputs()
                keys, rows = inputs
                evaluate_cell(
                    root,
                    tag,
                    entry,
                    rows,
                    keys,
                    args,
                    rolling=True,
                    pixel_loader=load_pixels,
                )
            publish_summary(target, tag, entry)
            final = root / "evaluation/runs" / tag / "receipt.json"
            if final.is_file() and _read(final)["binding"].get("device") == "cuda":
                compare_final(root, tag)
            print(
                f"Full CPU diagnostic verified: {target / 'metrics.json'}", flush=True
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cell", choices=STUDENTS, action="append", required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50/pixels",
    )
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("threads and batch-size must be positive")
    run(args)


if __name__ == "__main__":
    main()
