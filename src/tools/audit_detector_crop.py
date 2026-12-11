"""Evaluate a fixed COCO bird detector and frozen v2 classifier on validation photos."""

import hashlib
import io
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.models import mobilenet_v2
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms import functional as tf
from train_baseline import PREPROCESS, ROOT, WEIGHTS, prepare, write_json

DATA = ROOT / "bird_baseline/v2"
OUT = DATA / "diagnostics/object-crop"
COCO = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
DETECTOR_SHA = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
SCORE = 0.50
MARGIN = 0.20


def decode(row):
    raw = (DATA / row["relative_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed photo {row['photo_id']}")
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def letterbox(rgb):
    size = PREPROCESS["size"]
    return tf.pil_to_tensor(
        ImageOps.pad(
            rgb,
            (size, size),
            method=Image.Resampling.BILINEAR,
            color=tuple(PREPROCESS["padding_rgb"]),
            centering=(0.5, 0.5),
        )
    )


def expand(box, size):
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
    return (
        max(0, math.floor(x0 - dx)),
        max(0, math.floor(y0 - dy)),
        min(size[0], math.ceil(x1 + dx)),
        min(size[1], math.ceil(y1 + dy)),
    )


def collect(rows, classifier, detector, keys, device, score_threshold=SCORE):
    bird = COCO.meta["categories"].index("bird")
    center = WEIGHTS.transforms()
    recording = []
    with ThreadPoolExecutor(max_workers=6) as pool, torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            images = list(pool.map(decode, batch))
            tensors = [
                tf.pil_to_tensor(rgb).to(device, dtype=torch.float32) / 255
                for rgb in images
            ]
            detections = detector(tensors)
            centered = (
                classifier(torch.stack([center(im) for im in images]).to(device))
                .argmax(1)
                .tolist()
            )
            full = (
                classifier(
                    prepare(torch.stack([letterbox(im) for im in images]), device)
                )
                .argmax(1)
                .tolist()
            )
            crop_tensors = []
            batch_records = []
            for row, im, det, c, f in zip(
                batch, images, detections, centered, full, strict=True
            ):
                keep = (det["labels"] == bird) & (det["scores"] >= score_threshold)
                scores = det["scores"][keep].tolist()
                boxes = det["boxes"][keep].tolist()
                hits = sorted(zip(scores, boxes), key=lambda pair: -pair[0])
                roi = None
                if hits:
                    roi = expand(hits[0][1], im.size)
                    crop_tensors.append(letterbox(im.crop(roi)))
                batch_records.append(
                    {
                        "photo_id": row["photo_id"],
                        "sha256": row["sha256"],
                        "group_id": row["group_id"],
                        "true_label": row["training_label"],
                        "image_size": im.size,
                        "bird_detections": [
                            {"score": float(score), "xyxy": box} for score, box in hits
                        ],
                        "expanded_xyxy": roi,
                        "full": keys[f],
                        "center": keys[c],
                        "roi": None,
                    }
                )
            if crop_tensors:
                preds = (
                    classifier(prepare(torch.stack(crop_tensors), device))
                    .argmax(1)
                    .tolist()
                )
                for record, pred in zip(
                    (r for r in batch_records if r["expanded_xyxy"]), preds, strict=True
                ):
                    record["roi"] = keys[pred]
            for r in batch_records:
                r["roi_or_center"] = r["roi"] or r["center"]
            recording.extend(batch_records)
            if start % 320 == 0:
                print(f"{start + len(batch)}/{len(rows)} validation images", flush=True)
    return recording


def metrics(rows, keys):
    result = {"images": len(rows)}
    for method in ("full", "center", "roi", "roi_or_center"):
        matched = sum(r[method] == r["true_label"] for r in rows)
        f1 = []
        for k in keys:
            true = sum(r["true_label"] == k for r in rows)
            if true:
                pred = sum(r[method] == k for r in rows)
                corr = sum(r[method] == k and r["true_label"] == k for r in rows)
                f1.append(2 * corr / (true + pred))
        result[method] = {
            "correct": matched,
            "accuracy": matched / len(rows),
            "macro_f1": float(np.mean(f1)),
        }
    return result


def paired(rows, first, second):
    clusters = defaultdict(lambda: [0, 0])
    first_only = second_only = 0
    for r in rows:
        left, right = r[first] == r["true_label"], r[second] == r["true_label"]
        first_only += left and not right
        second_only += right and not left
        grp = clusters[r["group_id"]]
        grp[0] += right - left
        grp[1] += 1
    array = np.array(list(clusters.values()), dtype=int)
    rng = np.random.default_rng(42)
    values = []
    for _ in range(100):
        draw = rng.integers(len(array), size=(100, len(array)))
        gain, n = array[draw].sum(axis=1).T
        values.extend(100 * gain / n)
    return {
        "first_only": first_only,
        "second_only": second_only,
        "gain_pp": (second_only - first_only) * 100 / len(rows),
        "group_bootstrap_ci95_pp": np.quantile(values, (0.025, 0.975)).tolist(),
        "n_groups": len(clusters),
    }


def load_validation_models():
    manifest = DATA / "dataset/manifest.jsonl"
    package = json.loads((DATA / "model/model.json").read_bytes())
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != package["manifest_sha256"]:
        raise ValueError("v2 manifest hash mismatch")
    rows = [r for line in raw.splitlines() if (r := json.loads(line))["split"] == "val"]
    keys = [c["key"] for c in package["classes"]]
    path = DATA / "model/weights.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != package["weights_sha256"]:
        raise ValueError("Classifier hash mismatch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    classifier = mobilenet_v2(weights=None, num_classes=len(keys)).eval()
    classifier.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    torch.hub.set_dir(str(ROOT / "workspace/torch-cache"))
    detector.load_state_dict(COCO.get_state_dict(progress=True, check_hash=True))
    cached = Path(torch.hub.get_dir()) / "checkpoints" / COCO.url.split("/")[-1]
    if hashlib.sha256(cached.read_bytes()).hexdigest() != DETECTOR_SHA:
        raise ValueError("Detector hash mismatch")
    return (
        package,
        rows,
        keys,
        classifier.to(device),
        detector.to(device).eval(),
        device,
    )


def main():
    package, rows, keys, classifier, detector, device = load_validation_models()
    records = collect(rows, classifier, detector, keys, device)
    hits = [r for r in records if r["expanded_xyxy"]]
    misses = [r for r in records if not r["expanded_xyxy"]]
    multi = [r for r in hits if len(r["bird_detections"]) > 1]
    ratios = [
        (
            (r["expanded_xyxy"][2] - r["expanded_xyxy"][0])
            * (r["expanded_xyxy"][3] - r["expanded_xyxy"][1])
        )
        / (r["image_size"][0] * r["image_size"][1])
        for r in hits
    ]
    report = {
        "split": "val",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "versions": {
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
        },
        "manifest_sha256": package["manifest_sha256"],
        "classifier_sha256": package["weights_sha256"],
        "detector_url": COCO.url,
        "detector_sha256": DETECTOR_SHA,
        "score_threshold": SCORE,
        "box_margin_on_each_side": MARGIN,
        "policy": "COCO bird only, highest score per image, expand box by 20% on every side, clip, aspect-fit pad to 224. roi=None counts as incorrect; roi_or_center falls back to official center crop.",
        "box_coordinates": "xyxy pixels in EXIF-oriented stored image; expanded upper edges exclusive",
        "all": metrics(records, keys),
        "hit": metrics(hits, keys),
        "miss": metrics(misses, keys),
        "multiple_boxes": metrics(multi, keys) if multi else {"images": 0},
        "expanded_crop_to_original_area_p10_p50_p90": np.quantile(
            ratios, [0.1, 0.5, 0.9]
        ).tolist(),
        "paired_detection_plus_fallback": {
            name: paired(records, name, "roi_or_center") for name in ("full", "center")
        },
        "per_species": {},
    }
    for k in keys:
        group = [r for r in records if r["true_label"] == k]
        report["per_species"][k] = {
            "total": len(group),
            "hit": sum(r["roi"] is not None for r in group),
            **{
                name: sum(r[name] == k for r in group)
                for name in ("full", "center", "roi", "roi_or_center")
            },
        }
    by_area = defaultdict(list)
    for r in hits:
        x0, y0, x1, y1 = r["bird_detections"][0]["xyxy"]
        w, h = r["image_size"]
        fraction = (x1 - x0) * (y1 - y0) / (w * h)
        size_group = (
            "under_10pct"
            if fraction < 0.1
            else ("10_to_under_25pct" if fraction < 0.25 else "25pct_or_larger")
        )
        by_area[size_group].append(r)
    report["unexpanded_box_area_among_hits"] = {
        k: metrics(v, keys) for k, v in by_area.items()
    }
    baseline = json.loads((DATA / "model/metrics.json").read_bytes())["metrics"]["val"]
    if baseline["correct"] != report["all"]["full"]["correct"]:
        raise ValueError("Frozen classifier baseline did not reproduce")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "validation.json", report)
    write_json(OUT / "boxes-and-predictions.json", records)
    print(json.dumps(report["all"]), flush=True)


if __name__ == "__main__":
    main()
