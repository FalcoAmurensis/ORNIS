"""Run a higher-resolution COCO detector on every SSDLite miss in the fixed v2 split."""

import argparse
import hashlib
import json
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import torch
import torchvision
from audit_detector_crop import DATA, DETECTOR_SHA, OUT, ROOT, SCORE, decode
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.transforms.functional import pil_to_tensor

WEIGHTS = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
WEIGHT_SHA = "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"
FILES = {
    "train": "train-bird-boxes.jsonl",
    "val": "boxes-and-predictions.json",
    "test": "test-bird-boxes.jsonl",
}


def read_inputs():
    manifest = (DATA / "dataset/manifest.jsonl").read_bytes()
    manifest_sha = hashlib.sha256(manifest).hexdigest()
    if (
        manifest_sha
        != json.loads((DATA / "model/model.json").read_bytes())["manifest_sha256"]
    ):
        raise ValueError("Source manifest differs from v2 model")
    rows = [json.loads(line) for line in manifest.splitlines()]
    by_id = {r["photo_id"]: r for r in rows}
    if len(by_id) != len(rows) or len(rows) != 18759:
        raise ValueError("Unexpected v2 image inventory")
    misses, hashes = set(), {}
    for split, filename in FILES.items():
        raw = (OUT / filename).read_bytes()
        hashes[filename] = hashlib.sha256(raw).hexdigest()
        report_file = "validation.json" if split == "val" else f"{split}-yield.json"
        report = json.loads((OUT / report_file).read_bytes())
        if (
            report["manifest_sha256"] != manifest_sha
            or report["detector_sha256"] != DETECTOR_SHA
            or report.get("score_threshold", report.get("threshold")) != SCORE
            or (split != "val" and report["per_photo"]["sha256"] != hashes[filename])
        ):
            raise ValueError(f"Primary detector provenance mismatch in {report_file}")
        items = json.loads(raw) if split == "val" else map(json.loads, raw.splitlines())
        seen = set()
        for item in items:
            pid = item["photo_id"]
            source = by_id[pid]
            if (
                pid in seen
                or source["split"] != split
                or source["sha256"] != item["sha256"]
            ):
                raise ValueError(f"Primary cache mismatch for {filename} {pid}")
            seen.add(pid)
            if not item["bird_detections" if split == "val" else "boxes"]:
                misses.add(pid)
        if seen != {r["photo_id"] for r in rows if r["split"] == split}:
            raise ValueError(f"Incomplete primary cache {filename}")
    return [r for r in rows if r["photo_id"] in misses], manifest_sha, hashes


def collect(cache, rows, weights_file, batch_size):
    done = {pid for (pid,) in cache.execute("SELECT photo_id FROM boxes")}
    if not done.issubset({r["photo_id"] for r in rows}):
        raise ValueError(
            "Recovery checkpoint contains an image outside the primary misses"
        )
    todo = [r for r in rows if r["photo_id"] not in done]
    if not todo:
        return
    # Similar aspect ratios need less internal padding at the detector's 800 / 1333 resize.
    todo.sort(key=lambda r: (r["width"] / r["height"], r["photo_id"]))
    detector = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    detector.load_state_dict(
        torch.load(weights_file, map_location="cpu", weights_only=True)
    )
    detector.eval().to("cuda")
    bird = WEIGHTS.meta["categories"].index("bird")
    start_time = time.monotonic()
    print(
        f"Starting with {len(done)} of {len(rows)} rows already committed", flush=True
    )
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            images = list(pool.map(decode, batch))
            tensors = [
                pil_to_tensor(im).to("cuda", dtype=torch.float32).div_(255)
                for im in images
            ]
            outputs = detector(tensors)
            pending = []
            for row, output, image in zip(batch, outputs, images, strict=True):
                keep = (output["labels"] == bird) & (output["scores"] >= SCORE)
                boxes = []
                for score, xyxy in zip(
                    output["scores"][keep].tolist(),
                    output["boxes"][keep].tolist(),
                    strict=True,
                ):
                    x0, y0, x1, y1 = xyxy
                    if not (
                        0 <= x0 < x1 <= image.width + 0.001
                        and 0 <= y0 < y1 <= image.height + 0.001
                        and SCORE <= score <= 1
                    ):
                        raise ValueError(
                            f"Invalid detector output for {row['photo_id']}"
                        )
                    # Restoring coordinates after the detector resize can round the far edge up.
                    boxes.append(
                        {
                            "score": score,
                            "xyxy": [
                                x0,
                                y0,
                                min(x1, image.width),
                                min(y1, image.height),
                            ],
                        }
                    )
                boxes.sort(key=lambda b: -b["score"])
                pending.append(
                    (row["photo_id"], json.dumps(boxes, separators=(",", ":")))
                )
            with cache:
                cache.executemany("INSERT INTO boxes VALUES (?, ?)", pending)
            n_new = i + len(batch)
            if i // 128 != n_new // 128 or n_new == len(todo):
                rate = n_new / (time.monotonic() - start_time)
                print(
                    f"{len(done) + n_new}/{len(rows)} recovery images, {rate:.1f} images/s",
                    flush=True,
                )


def export(cache, rows, config):
    path = OUT / "recovery-bird-boxes.jsonl"
    temp = path.with_suffix(".jsonl.partial")
    stored = {
        pid: json.loads(boxes) for pid, boxes in cache.execute("SELECT * FROM boxes")
    }
    if stored.keys() != {r["photo_id"] for r in rows}:
        raise ValueError("Incomplete recovery results")
    splits, species = defaultdict(Counter), defaultdict(Counter)
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            boxes = stored[r["photo_id"]]
            record = {"photo_id": r["photo_id"], "sha256": r["sha256"], "boxes": boxes}
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
            for counts in (splits[r["split"]], species[r["training_label"]]):
                counts["examined"] += 1
                counts["recovered"] += bool(boxes)
                counts["still_missing"] += not boxes
                counts["multiple"] += len(boxes) > 1
    temp.replace(path)
    summary = {
        **config,
        "box_coordinates": "Post-NMS xyxy in EXIF-oriented source pixels, before margins",
        "device": torch.cuda.get_device_name(0),
        "per_photo": {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        "totals": sum(splits.values(), Counter()),
        "per_split": splits,
        "per_species": species,
    }
    summary_path = OUT / "recovery-summary.json"
    partial = summary_path.with_suffix(".json.partial")
    partial.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    partial.replace(summary_path)
    print(json.dumps(summary["totals"]), flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--batch-size", type=int, default=4)
    batch_size = args.parse_args().batch_size
    if batch_size < 1:
        args.error("--batch-size must be positive")
    torch.set_num_threads(2)
    # Fixed for all batches, including resumed work. No AMP or changed detection thresholds.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    weights_file = ROOT / "workspace/torch-cache/checkpoints" / Path(WEIGHTS.url).name
    if hashlib.sha256(weights_file.read_bytes()).hexdigest() != WEIGHT_SHA:
        raise ValueError("Recovery detector SHA256 mismatch")
    rows, manifest_sha, hashes = read_inputs()
    config = {
        "detector": "torchvision fasterrcnn_resnet50_fpn_v2 COCO_V1",
        "detector_url": WEIGHTS.url,
        "detector_sha256": WEIGHT_SHA,
        "score_threshold": SCORE,
        "primary_detector_sha256": DETECTOR_SHA,
        "primary_files_sha256": hashes,
        "manifest_sha256": manifest_sha,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "precision": "float32 with TF32 permitted for CUDA matmul and cuDNN convolution",
        "cudnn_benchmark": False,
        "preprocessing": "Torchvision defaults, short edge 800 / long edge capped at 1333",
    }
    checkpoint = ROOT / "workspace" / "bird-box-recovery.sqlite"
    with closing(sqlite3.connect(checkpoint, timeout=0)) as cache:
        # The SQLite exclusive connection lock is released on crash. Each committed batch survives.
        cache.execute("PRAGMA locking_mode=EXCLUSIVE")
        cache.execute("BEGIN EXCLUSIVE")
        cache.execute(
            "CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL)"
        )
        cache.execute(
            "CREATE TABLE IF NOT EXISTS boxes (photo_id INTEGER PRIMARY KEY, boxes TEXT NOT NULL)"
        )
        identity = json.dumps(config, sort_keys=True)
        cache.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (identity,))
        if (
            cache.execute("SELECT value FROM config WHERE id=1").fetchone()[0]
            != identity
        ):
            raise ValueError(
                f"Different input or detector configuration in {checkpoint}"
            )
        cache.commit()
        collect(cache, rows, weights_file, batch_size)
        export(cache, rows, config)


if __name__ == "__main__":
    main()
