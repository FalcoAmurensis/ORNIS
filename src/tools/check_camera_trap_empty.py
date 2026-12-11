"""Compare two BirdCam detectors on 24 explicitly empty Caltech camera-trap scenes."""

import hashlib
import io
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen

import torch
from audit_detector_crop import COCO, DATA, DETECTOR_SHA, ROOT, SCORE
from load_bird_detect_v0 import SHA256, load_detector
from PIL import Image, ImageOps
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import pil_to_tensor

CACHE = ROOT / "workspace/caltech-empty"
LABELS = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip"
IMAGES = (
    "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/"
)


def download(path, url):
    if not path.exists():
        with urlopen(url, timeout=20) as response:
            raw = response.read()
        path.write_bytes(raw)
    return path.read_bytes()


def select_images():
    raw = download(CACHE / "labels.zip", LABELS)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        data = json.loads(archive.read("caltech_images_20210113.json"))
    empty = next(c["id"] for c in data["categories"] if c["name"] == "empty")
    labels = defaultdict(set)
    for a in data["annotations"]:
        labels[a["image_id"]].add(a["category_id"])
    ordered = sorted(
        data["images"], key=lambda r: hashlib.sha256(r["id"].encode()).digest()
    )
    locations, sequences, selected = set(), set(), []
    for r in ordered:
        if (
            labels[r["id"]] != {empty}
            or r["location"] in locations
            or r["seq_id"] in sequences
        ):
            continue
        selected.append(r)
        locations.add(r["location"])
        sequences.add(r["seq_id"])
        if len(selected) == 24:
            break
    return selected, hashlib.sha256(raw).hexdigest()


def fetch_image(row):
    url = IMAGES + quote(row["file_name"])
    raw = download(CACHE / (row["id"] + ".jpg"), url)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    return rgb, {
        **row,
        "url": url,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "label": "empty",
    }


def main():
    CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    rows, labels_sha = select_images()
    v0 = load_detector()
    weight = ROOT / "workspace/torch-cache/checkpoints" / COCO.url.split("/")[-1]
    if hashlib.sha256(weight.read_bytes()).hexdigest() != DETECTOR_SHA:
        raise ValueError("SSDLite weights differ from v2 detector")
    ssd = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    ssd.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    ssd.eval()
    bird = COCO.meta["categories"].index("bird")
    observed = []
    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        for rgb, row in pool.map(fetch_image, rows):
            out = ssd([pil_to_tensor(rgb).float().div_(255)])[0]
            keep = (out["labels"] == bird) & (out["scores"] >= SCORE)
            row["ssdlite_boxes"] = list(
                zip(
                    out["scores"][keep].tolist(),
                    out["boxes"][keep].tolist(),
                    strict=True,
                )
            )
            pred = v0.predict(
                [rgb],
                imgsz=640,
                conf=SCORE,
                iou=0.7,
                rect=False,
                half=False,
                device="cpu",
                verbose=False,
            )[0]
            row["bird_detect_v0_boxes"] = list(
                zip(pred.boxes.conf.tolist(), pred.boxes.xyxy.tolist(), strict=True)
            )
            observed.append(row)
    report = {
        "dataset": "Caltech Camera Traps, southwestern USA",
        "citation": "Sara Beery, Grant Van Horn, Pietro Perona. Recognition in Terra Incognita. ECCV 2018.",
        "landing_page": "https://lila.science/datasets/caltech-camera-traps",
        "license": "Community Data License Agreement, permissive variant",
        "metadata_url": LABELS,
        "metadata_sha256": labels_sha,
        "selection": "Sort all image IDs by SHA256. Accept first 24 with only the official empty annotation and distinct locations and sequences.",
        "interpretation": "Per-frame bird false alarms on 24 official empty-labeled US camera-trap frames. The empty class can include people. Hourly false triggers and the Seoul birdbath require continuous local footage.",
        "device": "cpu",
        "threshold": SCORE,
        "ssdlite_sha256": DETECTOR_SHA,
        "bird_detect_v0_sha256": SHA256,
        "empty_frames": len(observed),
        "locations": len({r["location"] for r in observed}),
        "ssdlite_flagged": sum(bool(r["ssdlite_boxes"]) for r in observed),
        "bird_detect_v0_flagged": sum(
            bool(r["bird_detect_v0_boxes"]) for r in observed
        ),
        "frames": observed,
    }
    dest = DATA / "diagnostics/bird-detect-v0/caltech-empty.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        {
            k: v
            for k, v in report.items()
            if k
            in (
                "empty_frames",
                "locations",
                "ssdlite_flagged",
                "bird_detect_v0_flagged",
            )
        }
    )


if __name__ == "__main__":
    main()
