"""Build the v2 object-centric derivative from completed, photo-keyed detector runs."""

import argparse
import hashlib
import io
import json
import math
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[2] / "bird_baseline"
V2 = BASE / "v2"
BOXES = V2 / "diagnostics/object-crop"
PRIMARY = "ssdlite320_mobilenet_v3_large"
RECOVERY = "fasterrcnn_resnet50_fpn_v2"
MARGIN = 0.20
SCORE = 0.50
SOURCE_FIELDS = (
    "relative_path",
    "sha256",
    "byte_size",
    "width",
    "height",
    "phash",
    "blur",
    "exposure",
    "media_qc",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_boxes(path, members, field):
    raw = path.read_bytes()
    entries = (
        json.loads(raw)
        if path.suffix == ".json"
        else (json.loads(line) for line in raw.splitlines())
    )
    expected = {r["photo_id"]: r["sha256"] for r in members}
    records = {}
    for entry in entries:
        pid = entry["photo_id"]
        if expected.get(pid) != entry["sha256"] or pid in records:
            raise ValueError(f"Unexpected or duplicate photo {pid} in {path}")
        records[pid] = sorted(entry[field], key=lambda box: -box["score"])
    if records.keys() != expected.keys():
        raise ValueError(f"Missing detections in {path}")
    return records, digest(raw)


def checked_roi(hits, size):
    width, height = size
    for hit in hits:
        x0, y0, x1, y1 = hit["xyxy"]
        if not (
            0 <= x0 < x1 <= width
            and 0 <= y0 < y1 <= height
            and SCORE <= hit["score"] <= 1
        ):
            raise ValueError(f"Invalid box {hit} for {size}")
    x0, y0, x1, y1 = hits[0]["xyxy"]
    dx, dy = (x1 - x0) * MARGIN, (y1 - y0) * MARGIN
    return [
        max(0, math.floor(x0 - dx)),
        max(0, math.floor(y0 - dy)),
        min(width, math.ceil(x1 + dx)),
        min(height, math.ceil(y1 + dy)),
    ]


def make_image(root, source, detector, hits, *, source_root=V2):
    path = (source_root / source["relative_path"]).resolve()
    if not path.is_relative_to(source_root):
        raise ValueError(f"Source outside dataset: {path}")
    raw = path.read_bytes()
    pid = source["photo_id"]
    if len(raw) != source["byte_size"] or digest(raw) != source["sha256"]:
        raise ValueError(f"Source hash mismatch: {pid}")
    row = dict(source)
    for key in SOURCE_FIELDS:
        if key in row:
            row[f"source_{key}"] = row.pop(key)

    with Image.open(io.BytesIO(raw)) as image:
        stored_size = image.size
        if stored_size != (source["width"], source["height"]):
            raise ValueError(f"Source dimensions changed: {pid}")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    roi = None
    if hits:
        roi = checked_roi(hits, rgb.size)
        crop = rgb.crop(roi)
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG", compress_level=2)
        data, size = buffer.getvalue(), crop.size
        directory, suffix = "crops", ".png"
        status = "detected_single" if len(hits) == 1 else "detected_multiple"
    else:
        data, size = raw, stored_size
        directory, suffix, status = "fallback", path.suffix, "no_detection"

    if (
        row["split"] not in {"train", "val", "test"}
        or not row["training_label"].isidentifier()
        or not isinstance(pid, int)
    ):
        raise ValueError(f"Invalid output path components for {pid}")
    rel = Path(directory, row["split"], row["training_label"], f"{pid}{suffix}")
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    row.update(
        relative_path=rel.as_posix(),
        sha256=digest(data),
        byte_size=len(data),
        width=size[0],
        height=size[1],
        detector=detector,
        crop_status=status,
        crop_xyxy=roi,
        bird_detections=hits,
    )
    return row


def build(output):
    if output.exists():
        raise FileExistsError(f"Choose a new derivative root: {output}")
    source_raw = (V2 / "dataset/manifest.jsonl").read_bytes()
    source_sha = digest(source_raw)
    if (
        source_sha
        != json.loads((V2 / "model/model.json").read_bytes())["manifest_sha256"]
    ):
        raise ValueError("The v2 model and source manifest do not match")
    sources = [json.loads(line) for line in source_raw.splitlines()]
    if len({s["photo_id"] for s in sources}) != len(sources):
        raise ValueError("Duplicate source photo")
    files = {
        "train": "train-bird-boxes.jsonl",
        "val": "boxes-and-predictions.json",
        "test": "test-bird-boxes.jsonl",
    }
    selected, hashes = {}, {}
    for split, filename in files.items():
        members = [row for row in sources if row["split"] == split]
        field = "bird_detections" if split == "val" else "boxes"
        boxes, hashes[filename] = load_boxes(BOXES / filename, members, field)
        selected.update({pid: (PRIMARY, hits) for pid, hits in boxes.items()})
    misses = [row for row in sources if not selected[row["photo_id"]][1]]
    filename = "recovery-bird-boxes.jsonl"
    recovery, recovery_sha = load_boxes(BOXES / filename, misses, "boxes")
    run = json.loads((BOXES / "recovery-summary.json").read_bytes())
    if (
        run["manifest_sha256"] != source_sha
        or run["primary_files_sha256"] != hashes
        or run["per_photo"]["sha256"] != recovery_sha
        or run["score_threshold"] != SCORE
    ):
        raise ValueError("The recovery run does not match the input detections")
    hashes[filename] = recovery_sha
    selected.update(
        {pid: (RECOVERY if hits else None, hits) for pid, hits in recovery.items()}
    )

    stats = defaultdict(Counter)
    by_species = defaultdict(lambda: defaultdict(Counter))
    output_bytes = 0
    seen_hashes = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".object-crops-") as tmp:
        stage = Path(tmp).resolve() / "data"
        index = stage / "dataset"
        index.mkdir(parents=True)
        full_path, hit_path = (
            index / "manifest.jsonl",
            index / "manifest-detected.jsonl",
        )
        with (
            full_path.open("wb") as full,
            hit_path.open("wb") as detected,
            ThreadPoolExecutor(max_workers=8) as pool,
        ):

            def process(source):
                return make_image(stage, source, *selected[source["photo_id"]])

            for start in range(0, len(sources), 256):
                for row in pool.map(process, sources[start : start + 256]):
                    sha = row["sha256"]
                    if sha in seen_hashes:
                        raise ValueError(
                            f"Duplicate derived content: {row['photo_id']}"
                        )
                    seen_hashes.add(sha)
                    line = (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                    full.write(line)
                    if row["detector"]:
                        detected.write(line)
                    for counts in (
                        stats[row["split"]],
                        by_species[row["split"]][row["training_label"]],
                    ):
                        counts["total"] += 1
                        counts[row["crop_status"]] += 1
                        if row["detector"]:
                            counts[row["detector"]] += 1
                    output_bytes += row["byte_size"]
                if (start // 256 + 1) % 8 == 0:
                    print(f"Materialized {start + 256}/{len(sources)}", flush=True)
        summary = {
            "source_manifest_sha256": source_sha,
            "input_box_file_sha256": hashes,
            "manifest_sha256": digest(full_path.read_bytes()),
            "detected_manifest_sha256": digest(hit_path.read_bytes()),
            "source_photos": len(sources),
            "output_image_bytes": output_bytes,
            "detectors_in_order": [PRIMARY, RECOVERY],
            "detector_weight_sha256": {
                PRIMARY: run["primary_detector_sha256"],
                RECOVERY: run["detector_sha256"],
            },
            "score_threshold": SCORE,
            "margin_per_side": MARGIN,
            "splits": stats,
            "per_species": by_species,
            "policy": "Select the highest-scoring COCO bird in the first stage with a hit. Crop from EXIF-oriented RGB with no resizing. Fall back to original bytes on a double miss. Species and review provenance describe the source observation/photo.",
        }
        (index / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "v2-object-centric")
    build(parser.parse_args().output.resolve())
