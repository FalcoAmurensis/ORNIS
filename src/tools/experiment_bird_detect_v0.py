"""Compare bird-detect-v0 with the fixed BirdCam detectors on the same validation photos."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from audit_detector_crop import DATA, OUT, SCORE, decode, expand, letterbox, paired
from load_bird_detect_v0 import REVISION, SHA256, load_detector
from torchvision.models import mobilenet_v2
from train_baseline import prepare, write_json

DEST = DATA / "diagnostics/bird-detect-v0"
METHODS = ("ssdlite", "cascade", "bird_detect_v0")


def intersection_over_union(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area - overlap)


def collect_inputs():
    package = json.loads((DATA / "model/model.json").read_bytes())
    rows_raw = (DATA / "dataset/manifest.jsonl").read_bytes()
    if hashlib.sha256(rows_raw).hexdigest() != package["manifest_sha256"]:
        raise ValueError("Source manifest hash mismatch")
    rows = [
        row
        for line in rows_raw.splitlines()
        if (row := json.loads(line))["split"] == "val"
    ]
    prior = {
        r["photo_id"]: r
        for r in json.loads((OUT / "boxes-and-predictions.json").read_bytes())
    }
    recovery = {
        r["photo_id"]: r
        for line in (OUT / "recovery-bird-boxes.jsonl").read_bytes().splitlines()
        if (r := json.loads(line))["photo_id"] in prior
    }
    if (
        len(rows) != 1907
        or {r["photo_id"] for r in rows} != prior.keys()
        or recovery.keys()
        != {pid for pid, r in prior.items() if not r["bird_detections"]}
    ):
        raise ValueError("Validation references are incomplete")
    return package, rows, prior, recovery


def compare(rows, method):
    categories = Counter()
    ious = []
    for r in rows:
        old, new = r[f"{method}_boxes"], r["bird_detect_v0_boxes"]
        side = (
            "both"
            if old and new
            else "prior_only"
            if old
            else "v0_only"
            if new
            else "neither"
        )
        categories[side] += 1
        if old and new:
            ious.append(intersection_over_union(old[0]["xyxy"], new[0]["xyxy"]))
    return {
        "coverage_pairs": categories,
        "common_top_box_iou_median": float(np.median(ious)) if ious else None,
        "common_top_box_iou_at_least_half": sum(i >= 0.5 for i in ious),
        "classification_with_center_on_miss": paired(
            rows, method + "_or_center", "bird_detect_v0_or_center"
        ),
        "classification_with_miss_counted_as_error": paired(
            rows, method, "bird_detect_v0"
        ),
    }


def stats(rows, method):
    hits = [r for r in rows if r[method + "_boxes"]]
    correct = sum(r[method] == r["true_label"] for r in hits)
    return {
        "photos": len(rows),
        "box_found": len(hits),
        "multiple": sum(len(r[method + "_boxes"]) > 1 for r in hits),
        "crop_species_correct": correct,
        "crop_accuracy_on_hits": correct / len(hits) if hits else None,
        "species_correct_all_miss_as_error": correct / len(rows),
        "correct_with_center_fallback": sum(
            r[method + "_or_center"] == r["true_label"] for r in rows
        ),
    }


def predict_boxes(detector, images):
    results = detector.predict(source=images, imgsz=640, conf=SCORE, iou=.70,
                               rect=False, half=False, device=0, verbose=False)
    for image, result in zip(images, results, strict=True):
        if result.orig_shape != (image.height, image.width):
            raise ValueError("Detection and source dimensions differ")
        boxes = []
        for x0, y0, x1, y1, score, cls in result.boxes.data.cpu().tolist():
            if cls != 0 or not (SCORE <= score <= 1 and 0 <= x0 < x1 <= image.width
                                 and 0 <= y0 < y1 <= image.height):
                raise ValueError("Invalid restored v0 detection")
            boxes.append({"score":score, "xyxy":[x0,y0,x1,y1]})
        yield sorted(boxes, key=lambda hit: -hit["score"])


def remaining(detector):
    root = DATA.parent / "v2-object-centric"
    full = (root / "dataset/manifest.jsonl").read_bytes()
    verification = json.loads((root / "verification.json").read_bytes())
    if hashlib.sha256(full).hexdigest() != verification["derived_manifest_sha256"]:
        raise ValueError("Published crop manifest changed")
    rows = []
    for line in full.splitlines():
        record = json.loads(line)
        if record["crop_status"] == "no_detection":
            rows.append({"photo_id":record["photo_id"],"relative_path":record["source_relative_path"],
                         "sha256":record["source_sha256"],"split":record["split"]})
    validation = {r["photo_id"]:r for r in json.loads((DEST / "predictions.json").read_bytes())}
    out = DEST / "remaining-predictions.jsonl"
    temp = out.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as writer, ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 16):
            batch = rows[start:start+16]
            images = list(pool.map(decode, batch))
            for row, boxes in zip(batch, predict_boxes(detector,images), strict=True):
                if row["split"] == "val" and bool(boxes) != bool(validation[row["photo_id"]]["bird_detect_v0_boxes"]):
                    raise ValueError("Validation hit outcome changed")
                writer.write(json.dumps({"photo_id":row["photo_id"],"sha256":row["sha256"],"boxes":boxes},
                                        separators=(",", ":"))+"\n")
    temp.replace(out)
    print(f"Completed bird-detect-v0 on all {len(rows)} double misses", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remaining", action="store_true", help="Detect all remaining double misses")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    detector = load_detector()
    import ultralytics

    if detector.names != {0: "bird"}:
        raise ValueError(f"Unexpected detector classes {detector.names}")
    if args.remaining:
        remaining(detector)
        return
    package, rows, prior, recovery = collect_inputs()
    keys = [c["key"] for c in package["classes"]]
    classifier = mobilenet_v2(weights=None, num_classes=len(keys))
    weights = DATA / "model/weights.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != package["weights_sha256"]:
        raise ValueError("Classifier hash mismatch")
    classifier.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True)
    )
    classifier.eval().to("cuda")
    classified = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            images = list(pool.map(decode, batch))
            preds = predict_boxes(detector, images)
            crops, jobs = [], []
            for r, im, yolo in zip(batch, images, preds, strict=True):
                pid = r["photo_id"]
                old = prior[pid]
                if (
                    old["sha256"] != r["sha256"]
                    or old["true_label"] != r["training_label"]
                    or (pid in recovery and recovery[pid]["sha256"] != r["sha256"])
                ):
                    raise ValueError(f"Validation photo mismatch: {pid}")
                original_boxes = old["bird_detections"]
                combined = original_boxes or recovery[pid]["boxes"]
                result = {
                    "photo_id": pid,
                    "sha256": r["sha256"],
                    "true_label": r["training_label"],
                    "group_id": r["group_id"],
                    "center": old["center"],
                    "ssdlite": old["roi"],
                    "ssdlite_boxes": original_boxes,
                    "cascade": old["roi"],
                    "cascade_boxes": combined,
                    "bird_detect_v0": None,
                    "bird_detect_v0_boxes": yolo,
                }
                classified.append(result)
                for name, hits in (
                    ("cascade", combined if not original_boxes else []),
                    ("bird_detect_v0", yolo),
                ):
                    if hits:
                        crops.append(
                            letterbox(im.crop(expand(hits[0]["xyxy"], im.size)))
                        )
                        jobs.append((result, name))
            if crops:
                guesses = (
                    classifier(prepare(torch.stack(crops), "cuda")).argmax(1).tolist()
                )
                for (result, name), guess in zip(jobs, guesses, strict=True):
                    result[name] = keys[guess]
            if (start + 16) % 320 == 0:
                print(f"Validated {start + len(batch)}/{len(rows)} photos", flush=True)
    for r in classified:
        for name in METHODS:
            r[name + "_or_center"] = r[name] or r["center"]
    report = {
        "checkpoint": "synthet/bird-detect-v0/bird_detect_v0.pt",
        "revision": REVISION,
        "detector_sha256": SHA256,
        "classifier_sha256": package["weights_sha256"],
        "source_manifest_sha256": package["manifest_sha256"],
        "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__,
        "device": torch.cuda.get_device_name(),
        "policy": {
            "conf": SCORE,
            "iou_nms": 0.7,
            "imgsz": 640,
            "rect": False,
            "half": False,
            "batch": 16,
            "roi": "highest score, 20% per side, clipped, aspect padded to 224",
        },
        "split": "val",
        "photos": len(classified),
        "center_correct": sum(r["center"] == r["true_label"] for r in classified),
        "metrics": {name: stats(classified, name) for name in METHODS},
        "paired": {name: compare(classified, name) for name in ("ssdlite", "cascade")},
        "per_species": {
            key: {
                name: stats([r for r in classified if r["true_label"] == key], name)
                for name in METHODS
            }
            for key in keys
        },
    }
    DEST.mkdir(parents=True, exist_ok=True)
    write_json(DEST / "predictions.json", classified)
    write_json(DEST / "validation.json", report)
    print(json.dumps(report["metrics"]), flush=True)


if __name__ == "__main__":
    main()
