"""Time the BirdCam detector and classifier on one in-memory RGB frame at a time."""

import argparse
import hashlib
import json
import platform
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from audit_detector_crop import (
    COCO,
    DATA,
    DETECTOR_SHA,
    SCORE,
    decode,
    expand,
    letterbox,
)
from PIL import Image, ImageOps
from torchvision.models import mobilenet_v2
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import pil_to_tensor
from train_baseline import ROOT, FramePredictor, prepare, write_json

OUT = DATA / "diagnostics/pipeline-latency"
SEED = 614125
WARMUP = 12
SIZES = ((1280, 720), (1920, 1080))
BIRD = COCO.meta["categories"].index("bird")


def checked_bytes(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Hash mismatch: {path}")
    return data


def choose_samples(package, n):
    raw = checked_bytes(DATA / "dataset/manifest.jsonl", package["manifest_sha256"])
    by_species = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        if row["split"] == "val":
            by_species[row["training_label"]].append(row)
    rng = random.Random(SEED)
    rows = []
    for species in sorted(by_species):
        rows.extend(rng.sample(by_species[species], n))
    rng.shuffle(rows)
    return rows


def load_ssdlite(device):
    detector_path = ROOT / "workspace/torch-cache/checkpoints" / COCO.url.split("/")[-1]
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    checked_bytes(detector_path, DETECTOR_SHA)
    detector.load_state_dict(
        torch.load(detector_path, map_location="cpu", weights_only=True)
    )
    detector.to(device).eval()

    def bird_boxes(rgb):
        pixels = pil_to_tensor(rgb).to(device=device, dtype=torch.float32) / 255
        det = detector([pixels])[0]
        keep = (det["labels"] == BIRD) & (det["scores"] >= SCORE)
        return det["boxes"][keep].cpu().tolist()

    return bird_boxes, {
        "detector": "ssdlite320_mobilenet_v3_large",
        "detector_sha256": DETECTOR_SHA,
        "detector_params": sum(p.numel() for p in detector.parameters()),
        "detector_input_size": 320,
    }


def load_classifier(package, device):
    path = DATA / "model/weights.pt"
    checked_bytes(path, package["weights_sha256"])
    classifier = mobilenet_v2(weights=None, num_classes=len(package["classes"]))
    classifier.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return classifier.to(device).eval()


def load_bird_detect(device):
    from load_bird_detect_v0 import REVISION, SHA256, load_detector

    model = load_detector()
    params = sum(p.numel() for p in model.model.parameters())

    def bird_boxes(rgb):
        result = model.predict(
            source=[rgb],
            imgsz=640,
            conf=SCORE,
            iou=0.70,
            rect=False,
            half=False,
            device=0 if device == "cuda" else "cpu",
            verbose=False,
        )[0]
        # Explicitly select by score to keep the same crop choice as validation.
        boxes = result.boxes.data.cpu()
        return boxes[boxes[:, 4].argsort(descending=True), :4].tolist()

    import ultralytics

    return bird_boxes, {
        "detector": "synthet/bird-detect-v0/bird_detect_v0.pt",
        "detector_sha256": SHA256,
        "detector_revision": REVISION,
        "detector_params": params,
        "detector_input_size": 640,
        "detector_rect": False,
        "detector_iou": 0.70,
        "ultralytics": ultralytics.__version__,
    }


def classify(rgb, classifier, device, roi=None):
    start = perf_counter()
    if roi is not None:
        rgb = rgb.crop(expand(roi, rgb.size))
    pixels = letterbox(rgb)
    cropped = perf_counter()
    output = classifier(prepare(pixels.unsqueeze(0), device)).argmax(1).item()
    end = perf_counter()
    return output, (cropped - start) * 1000, (end - cropped) * 1000


def detect_and_classify(rgb, detector, classifier, device):
    start = perf_counter()
    # The detector returns descending-score boxes in host coordinates.
    # Host transfer and the classifier's .item() complete queued CUDA work.
    boxes = detector(rgb)
    detection_ms = (perf_counter() - start) * 1000
    labels = []
    roi_ms = classification_ms = 0.0
    top_ms = detection_ms
    for box in boxes:
        label, roi, classification = classify(rgb, classifier, device, box)
        labels.append(label)
        if len(labels) == 1:
            roi_ms, classification_ms = roi, classification
            top_ms = (perf_counter() - start) * 1000
    return {
        "box_count": len(boxes),
        "class_indices": labels,
        "detect_ms": detection_ms,
        "top_roi_ms": roi_ms,
        "top_class_ms": classification_ms,
        "top_total_ms": top_ms,
        "all_boxes_total_ms": (perf_counter() - start) * 1000,
    }


def run_size(size, rows, detector, classifier, device):
    records = []
    sequence = rows[:WARMUP] + rows
    for index, row in enumerate(sequence):
        # Preserve the contents while producing a full camera-size RGB buffer.
        rgb = ImageOps.pad(
            decode(row), size, Image.Resampling.BILINEAR, color=(124, 116, 104)
        )
        if index == WARMUP and device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        if index % 2 == 0:
            baseline = classify(rgb, classifier, device)
        record = detect_and_classify(rgb, detector, classifier, device)
        if index % 2 == 1:
            baseline = classify(rgb, classifier, device)
        if index >= WARMUP:
            label, preprocessing_ms, inference_ms = baseline
            records.append(
                {
                    "photo_id": row["photo_id"],
                    **record,
                    "baseline_class_index": label,
                    "baseline_prepare_ms": preprocessing_ms,
                    "baseline_class_ms": inference_ms,
                    "baseline_total_ms": preprocessing_ms + inference_ms,
                }
            )
    memory = {}
    if device == "cuda":
        memory = {
            "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
    return {"samples": records, "summary": summarize(records), **memory}


def stats(data):
    return {
        "n": len(data),
        "mean": float(np.mean(data)),
        "p50": float(np.median(data)),
        "p95": float(np.quantile(data, 0.95)),
    }


def summarize(rows):
    groups = {
        "all": rows,
        "hit": [r for r in rows if r["box_count"]],
        "miss": [r for r in rows if not r["box_count"]],
        "multi": [r for r in rows if r["box_count"] > 1],
    }
    metrics = [k for k in rows[0] if k.endswith("_ms")]
    return {
        group: {key: stats([row[key] for row in rs]) for key in metrics}
        for group, rs in groups.items()
        if rs
    }


def measure_runtime(package, device, rows, output):
    """Exercise the actual frame API with its packaged TorchScript classifier and all boxes."""
    from load_bird_detect_v0 import REVISION, SHA256

    cfg = json.loads((package / "model.json").read_bytes())
    predictor = FramePredictor(package, detector="bird-detect-v0", device=device)
    report = {
        "entry_point": "train_baseline.FramePredictor.predict_frame(frame, topk=3)",
        "classifier_torchscript_sha256": cfg["torchscript_sha256"],
        "classifier_training_manifest_sha256": cfg["manifest_sha256"],
        "detector_revision": REVISION,
        "detector_sha256": SHA256,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "precision": "FP32 with TF32 disabled",
        "sample_seed": SEED,
        "torch_threads": torch.get_num_threads(),
        "warmup_per_resolution": WARMUP,
        "frame_input": "Original v2 validation photos EXIF-oriented to RGB, bilinear aspect-fit padded to frame size with (124,116,104).",
        "timing": "One resident detector and classifier, one frame per call. After 12 warmups per size, time predict_frame once for each photo including all per-box species top-3 results, synchronized before and after each call on CUDA. Decode, frame construction, disk and camera acquisition excluded.",
        "sample_columns": ["photo_id", "box_count", "latency_ms"],
        "resolutions": {},
    }
    for size in SIZES:
        samples = []
        for i, row in enumerate(rows[:WARMUP] + rows):
            frame = ImageOps.pad(
                decode(row), size, Image.Resampling.BILINEAR, color=(124, 116, 104)
            )
            if device == "cuda":
                torch.cuda.synchronize()
                if i == WARMUP:
                    torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            detections = predictor.predict_frame(frame, topk=3)["detections"]
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            if any(len(box["species"]) != 3 for box in detections):
                raise ValueError(
                    "A detection did not receive its three species predictions"
                )
            if i >= WARMUP:
                samples.append([row["photo_id"], len(detections), round(elapsed, 6)])
        groups = {
            "all": samples,
            "detected": [s for s in samples if s[1]],
            "no_detection": [s for s in samples if not s[1]],
            "multiple": [s for s in samples if s[1] > 1],
        }
        result = {
            "summary_ms": {
                k: stats([s[2] for s in grp]) for k, grp in groups.items() if grp
            },
            "total_boxes": sum(s[1] for s in samples),
            "samples": samples,
        }
        if device == "cuda":
            result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        report["resolutions"][f"{size[0]}x{size[1]}"] = result
        print(size, result["summary_ms"], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument(
        "--detector", choices=("ssdlite", "bird-detect-v0"), default="ssdlite"
    )
    parser.add_argument("--per-species", type=int, default=4)
    parser.add_argument(
        "--frame-package",
        type=Path,
        help="Benchmark FramePredictor with this classifier package",
    )
    parser.add_argument(
        "--frame-report", type=Path, help="JSON result for --frame-package"
    )
    args = parser.parse_args()
    if args.per_species < 1:
        parser.error("--per-species must be positive")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    package = json.loads((DATA / "model/model.json").read_bytes())
    rows = choose_samples(package, args.per_species)
    if args.frame_package or args.frame_report:
        if not (
            args.frame_package
            and args.frame_report
            and args.detector == "bird-detect-v0"
        ):
            parser.error(
                "use --frame-package and --frame-report with --detector bird-detect-v0"
            )
        measure_runtime(args.frame_package, args.device, rows, args.frame_report)
        return
    load_detector = load_ssdlite if args.detector == "ssdlite" else load_bird_detect
    detector, detector_info = load_detector(args.device)
    classifier = load_classifier(package, args.device)
    cpuinfo = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if cpuinfo.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    report = {
        "platform": platform.platform(),
        "cpu": cpu,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else cpu,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "precision": "float32; TF32 disabled",
        "batch": 1,
        "torch_cpu_threads": torch.get_num_threads(),
        "warmup_per_size": WARMUP,
        "sample_per_species": args.per_species,
        "sample_seed": SEED,
        "detector_score_threshold": SCORE,
        "manifest_sha256": package["manifest_sha256"],
        "classifier_sha256": package["weights_sha256"],
        **detector_info,
        "classifier_params": sum(p.numel() for p in classifier.parameters()),
        "resolutions": {},
    }
    with torch.inference_mode():
        for size in SIZES:
            key = f"{size[0]}x{size[1]}"
            result = run_size(size, rows, detector, classifier, args.device)
            report["resolutions"][key] = result
            print(f"{key}: {result['summary']['all']['top_total_ms']}", flush=True)
    status = Path("/proc/self/status")
    if status.exists():
        hwm = next(
            line
            for line in status.read_text().splitlines()
            if line.startswith("VmHWM:")
        )
        report["host_process_peak_rss_mib"] = int(hwm.split()[1]) / 1024
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.detector == "ssdlite" else f"{args.detector}-"
    write_json(OUT / f"latency-{tag}{args.device}.json", report)


if __name__ == "__main__":
    main()
