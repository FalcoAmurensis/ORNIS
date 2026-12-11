"""Verify every v2 object crop against its source pixels and both detection caches."""

import argparse
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "bird_baseline/v2"
OUT = PROJECT / "bird_baseline/v2-object-centric"
CACHE = DATA / "diagnostics/object-crop"
PRIMARY = "ssdlite320_mobilenet_v3_large"
SECONDARY = "fasterrcnn_resnet50_fpn_v2"
ORIGINAL_FILE_FIELDS = ("relative_path", "sha256", "byte_size", "width", "height")
ORIGINAL_QC_FIELDS = ("phash", "blur", "exposure", "media_qc")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def load_records(path):
    data = path.read_bytes()
    rows = (
        json.loads(data)
        if path.suffix == ".json"
        else [json.loads(line) for line in data.splitlines() if line.strip()]
    )
    by_id = {r["photo_id"]: r for r in rows}
    require(len(rows) == len(by_id), f"duplicate photo ID in {path}")
    return by_id, digest(data)


def read_caches(folder, sources):
    caches, fingerprints = {}, {}
    for split, name in (
        ("train", "train-bird-boxes.jsonl"),
        ("val", "boxes-and-predictions.json"),
        ("test", "test-bird-boxes.jsonl"),
    ):
        rows, fingerprints[name] = load_records(folder / name)
        expected_ids = {p for p, row in sources.items() if row["split"] == split}
        require(rows.keys() == expected_ids, f"primary {split} detection coverage")
        caches.update(rows)
    primary = {}
    for pid, record in caches.items():
        require(record["sha256"] == sources[pid]["sha256"], f"primary SHA {pid}")
        primary[pid] = record.get("boxes", record.get("bird_detections"))
        require(isinstance(primary[pid], list), f"missing primary detections {pid}")

    name = "recovery-bird-boxes.jsonl"
    secondary_rows, fingerprints[name] = load_records(folder / name)
    misses = {pid for pid, boxes in primary.items() if not boxes}
    require(secondary_rows.keys() == misses, "secondary coverage of primary misses")
    secondary = {}
    for pid, record in secondary_rows.items():
        require(record["sha256"] == sources[pid]["sha256"], f"secondary SHA {pid}")
        secondary[pid] = record["boxes"]
    return primary, secondary, fingerprints


def verify_photo(source, result, primary, secondary):
    pid = source["photo_id"]
    for field, value in source.items():
        name = (
            "source_" + field
            if field in ORIGINAL_FILE_FIELDS or field in ORIGINAL_QC_FIELDS
            else field
        )
        require(name in result and result[name] == value, f"{pid}: changed {name}")

    detector = PRIMARY if primary else SECONDARY if secondary else None
    boxes = sorted(primary or secondary, key=lambda b: -b["score"])
    status = (
        "no_detection"
        if not boxes
        else "detected_single"
        if len(boxes) == 1
        else "detected_multiple"
    )
    require(result["detector"] == detector, f"{pid}: wrong detector")
    require(result["crop_status"] == status, f"{pid}: wrong status")
    require(result["bird_detections"] == boxes, f"{pid}: detections differ from cache")

    original_path = DATA / source["relative_path"]
    kind = "crops" if boxes else "fallback"
    suffix = ".png" if boxes else original_path.suffix
    path = Path(kind, source["split"], source["training_label"], f"{pid}{suffix}")
    require(path.as_posix() == result["relative_path"], f"{pid}: derivative path")
    original = original_path.read_bytes()
    actual = (OUT / path).read_bytes()
    require(digest(original) == source["sha256"], f"{pid}: source file SHA")
    require(len(original) == source["byte_size"], f"{pid}: source bytes")
    require(digest(actual) == result["sha256"], f"{pid}: output file SHA")
    require(len(actual) == result["byte_size"], f"{pid}: output bytes")
    with Image.open(io.BytesIO(original)) as image:
        require(
            image.size == (source["width"], source["height"]), f"{pid}: source size"
        )
        if not boxes:
            require(
                result["crop_xyxy"] is None and actual == original, f"{pid}: fallback"
            )
            require(
                image.size == (result["width"], result["height"]),
                f"{pid}: fallback size",
            )
            image.load()
            return
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    for box in boxes:
        x0, y0, x1, y1 = box["xyxy"]
        require(
            0.5 <= box["score"] <= 1
            and -1e-3 <= x0 < x1 <= w + 1e-3
            and -1e-3 <= y0 < y1 <= h + 1e-3,
            f"{pid}: invalid detector bounds or score",
        )
    x0, y0, x1, y1 = boxes[0]["xyxy"]
    dx, dy = (x1 - x0) * 0.2, (y1 - y0) * 0.2
    expected = (
        max(0, math.floor(x0 - dx)),
        max(0, math.floor(y0 - dy)),
        min(w, math.ceil(x1 + dx)),
        min(h, math.ceil(y1 + dy)),
    )
    require(expected == tuple(result["crop_xyxy"]), f"{pid}: expanded box")
    region = rgb.crop(expected)
    with Image.open(io.BytesIO(actual)) as crop:
        require(crop.format == "PNG" and crop.mode == "RGB", f"{pid}: crop format")
        require(
            crop.size == region.size == (result["width"], result["height"]),
            f"{pid}: crop dimensions",
        )
        require(
            ImageChops.difference(crop, region).getbbox() is None,
            f"{pid}: pixel mismatch",
        )


def verify(workers):
    source_path = DATA / "dataset/manifest.jsonl"
    sources, source_hash = load_records(source_path)
    model = json.loads((DATA / "model/model.json").read_bytes())
    require(
        source_hash == model["manifest_sha256"], "source no longer matches frozen v2"
    )
    result_dir = OUT / "dataset"
    outputs, current_hash = load_records(result_dir / "manifest.jsonl")
    require(sources.keys() == outputs.keys(), "derived manifest coverage")
    hits, hits_hash = load_records(result_dir / "manifest-detected.jsonl")
    require(
        hits
        == {
            p: row for p, row in outputs.items() if row["crop_status"] != "no_detection"
        },
        "detected-only manifest differs from the full manifest",
    )
    classes = [c["key"] for c in model["classes"]]
    group_splits = {}
    for source in sources.values():
        group, split = source["group_id"], source["split"]
        require(
            group_splits.setdefault(group, split) == split,
            f"group crosses splits: {group}",
        )
        require(
            classes[source["class_index"]] == source["training_label"],
            "class index mismatch",
        )
    for field in ("sha256", "observation_id", "relative_path"):
        require(
            len({r[field] for r in sources.values()}) == len(sources),
            f"duplicate source {field}",
        )
    digest_splits = defaultdict(set)
    for row in outputs.values():
        digest_splits[row["sha256"]].add(row["split"])
    require(
        all(len(splits) == 1 for splits in digest_splits.values()),
        "identical derivative bytes cross splits",
    )
    expected_paths = {OUT / r["relative_path"] for r in outputs.values()}
    existing_paths = {
        p
        for folder in ("crops", "fallback")
        for p in (OUT / folder).rglob("*")
        if p.is_file()
    }
    require(
        len(expected_paths) == len(outputs) and existing_paths == expected_paths,
        "image inventory mismatch",
    )
    primary, secondary, fingerprints = read_caches(CACHE, sources)

    def verify_one(pid):
        verify_photo(sources[pid], outputs[pid], primary[pid], secondary.get(pid, []))

    ids = list(sources)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(ids), 250):
            batch = ids[start : start + 250]
            list(pool.map(verify_one, batch))
            n = start + len(batch)
            if n % 2000 == 0 or n == len(ids):
                print(f"Verified {n}/{len(ids)} photos", flush=True)
    counts = defaultdict(Counter)
    species = defaultdict(lambda: defaultdict(Counter))
    for row in outputs.values():
        for group in (
            counts[row["split"]],
            species[row["split"]][row["training_label"]],
        ):
            group["total"] += 1
            group[row["crop_status"]] += 1
            if row["detector"]:
                group[row["detector"]] += 1
    output_bytes = sum(r["byte_size"] for r in outputs.values())
    summary = json.loads((result_dir / "summary.json").read_bytes())
    expected_summary = {
        "source_manifest_sha256": source_hash,
        "manifest_sha256": current_hash,
        "detected_manifest_sha256": hits_hash,
        "input_box_file_sha256": fingerprints,
        "source_photos": len(sources),
        "output_image_bytes": output_bytes,
        "splits": counts,
        "per_species": species,
    }
    for key, expected in expected_summary.items():
        require(summary[key] == expected, f"summary mismatch: {key}")
    return {
        "verified": True,
        "source_manifest_sha256": source_hash,
        "derived_manifest_sha256": current_hash,
        "detected_only_manifest_sha256": hits_hash,
        "detection_cache_sha256": fingerprints,
        "original_files_sha256_verified": len(sources),
        "derivative_files_sha256_verified": len(outputs),
        "derivative_image_bytes": output_bytes,
        "unique_derivative_sha256": len(digest_splits),
        "derivative_hashes_crossing_splits": 0,
        "crops_compared_pixel_for_pixel": len(hits),
        "fallbacks_compared_byte_for_byte": len(outputs) - len(hits),
        "status_by_split": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = verify(args.workers)
    content = json.dumps(report, indent=2) + "\n"
    target = OUT / "verification.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(target)
    print(content)
