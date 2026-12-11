"""Count photo coverage of the fixed COCO bird detector on a v2 split."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import torch
import torchvision
from audit_detector_crop import COCO, DATA, DETECTOR_SHA, OUT, ROOT, SCORE, decode
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms import functional as tf
from train_baseline import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    split = parser.parse_args().split
    package = json.loads((DATA / "model/model.json").read_bytes())
    manifest = (DATA / "dataset/manifest.jsonl").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != package["manifest_sha256"]:
        raise ValueError("Published v2 manifest hash mismatch")
    rows = [
        r for line in manifest.splitlines() if (r := json.loads(line))["split"] == split
    ]
    if len(rows) != {"train": 14949, "test": 1903}[split] or any(
        len({r[field] for r in rows}) != len(rows)
        for field in ("photo_id", "sha256", "observation_id")
    ):
        raise ValueError(f"Unexpected {split} size or repeated image/observation")
    keys = [entry["key"] for entry in package["classes"]]
    fields = ("zero", "single", "multiple")
    per_species = {k: dict.fromkeys(fields, 0) for k in keys}
    cache = ROOT / "workspace/torch-cache/checkpoints" / COCO.url.split("/")[-1]
    if hashlib.sha256(cache.read_bytes()).hexdigest() != DETECTOR_SHA:
        raise ValueError("Cached detector hash mismatch")
    torch.set_num_threads(2)
    device = "cuda"
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    detector.load_state_dict(torch.load(cache, weights_only=True, map_location="cpu"))
    detector.to(device).eval()
    bird = COCO.meta["categories"].index("bird")
    OUT.mkdir(exist_ok=True, parents=True)
    box_path = OUT / f"{split}-bird-boxes.jsonl"
    temp = box_path.with_suffix(".tmp")
    with (
        temp.open("w", encoding="utf-8", newline="\n") as stream,
        ThreadPoolExecutor(max_workers=6) as pool,
        torch.inference_mode(),
    ):
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            images = list(pool.map(decode, batch))
            outputs = detector(
                [
                    tf.pil_to_tensor(rgb).to(device, dtype=torch.float32) / 255
                    for rgb in images
                ]
            )
            for row, det in zip(batch, outputs, strict=True):
                mask = (det["labels"] == bird) & (det["scores"] >= SCORE)
                scores, boxes = (
                    det["scores"][mask].tolist(),
                    det["boxes"][mask].tolist(),
                )
                per_species[row["training_label"]][fields[min(len(boxes), 2)]] += 1
                stream.write(
                    json.dumps(
                        {
                            "photo_id": row["photo_id"],
                            "sha256": row["sha256"],
                            "boxes": [
                                {"score": s, "xyxy": box}
                                for s, box in zip(scores, boxes, strict=True)
                            ],
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            if (start + 16) % 1600 == 0:
                print(f"{start + 16}/{len(rows)} {split} photos checked", flush=True)
    temp.replace(box_path)
    for stats in per_species.values():
        stats["total"] = sum(stats.values())
        stats["at_least_one"] = stats["single"] + stats["multiple"]
    totals = {
        k: sum(stats[k] for stats in per_species.values())
        for k in (*fields, "at_least_one", "total")
    }
    assert totals["total"] == len(rows)
    report = {
        "split": split,
        "manifest_sha256": package["manifest_sha256"],
        "detector_sha256": DETECTOR_SHA,
        "detector_url": COCO.url,
        "threshold": SCORE,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": torch.cuda.get_device_name(0),
        "policy": "Post-NMS COCO bird detections with score >= threshold. Counts refer to unique photos and observations, irrespective of species-label correctness or crop quality.",
        "per_photo": {
            "path": box_path.name,
            "sha256": hashlib.sha256(box_path.read_bytes()).hexdigest(),
            "box_format": "Post-NMS xyxy, EXIF-oriented source pixels before margin",
        },
        "totals": totals,
        "per_species": per_species,
        "species_reaching_500": {
            k: sum(stats[k] >= 500 for stats in per_species.values())
            for k in ("at_least_one", "single")
        },
    }
    write_json(OUT / f"{split}-yield.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
