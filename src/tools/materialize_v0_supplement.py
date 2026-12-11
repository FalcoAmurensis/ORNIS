"""Publish optional bird-detect-v0 crops from the frozen v2 cascade's misses."""

import io
import json
import math
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from materialize_bird_crops import BASE, V2, digest, load_boxes, make_image
from PIL import Image, ImageChops, ImageOps
from verify_object_crop_dataset import load_records, require

DERIVED = BASE / "v2-object-centric"
BASE_SHA = "a89306e09faffdf9eed9acdcf4d6117c77b6d4c35abc4b6e2751f08cce400207"
EXPERIMENT = V2 / "diagnostics/bird-detect-v0"
SUPPLEMENT = "supplement-v0"
DETECTOR = "bird_detect_v0"


def write_manifest(path, rows):
    with path.open("wb") as stream:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            stream.write(line.encode("utf-8"))
    return digest(path.read_bytes())


def verify_png(stage, source_bytes, result, hits):
    pid = result["photo_id"]
    raw = (stage / result["relative_path"]).read_bytes()
    require(
        digest(raw) == result["sha256"] and len(raw) == result["byte_size"],
        f"{pid}: PNG integrity",
    )
    with Image.open(io.BytesIO(source_bytes)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    left, top, right, bottom = hits[0]["xyxy"]
    dx, dy = (right - left) / 5, (bottom - top) / 5
    box = [
        max(0, math.floor(left - dx)),
        max(0, math.floor(top - dy)),
        min(rgb.width, math.ceil(right + dx)),
        min(rgb.height, math.ceil(bottom + dy)),
    ]
    require(
        result["crop_xyxy"] == box and result["bird_detections"] == hits,
        f"{pid}: ROI mismatch",
    )
    expected = rgb.crop(box)
    with Image.open(io.BytesIO(raw)) as actual:
        require(actual.format == "PNG" and actual.mode == "RGB", f"{pid}: PNG format")
        require(
            actual.size == expected.size == (result["width"], result["height"]),
            f"{pid}: dimensions",
        )
        require(
            ImageChops.difference(expected, actual).getbbox() is None,
            f"{pid}: crop pixels",
        )


def build():
    dest = DERIVED / SUPPLEMENT
    if dest.exists():
        raise FileExistsError(f"Supplement already exists: {dest}")
    sources, source_hash = load_records(V2 / "dataset/manifest.jsonl")
    base, base_hash = load_records(DERIVED / "dataset/manifest.jsonl")
    qa_raw = (DERIVED / "verification.json").read_bytes()
    qa = json.loads(qa_raw)
    model = json.loads((V2 / "model/model.json").read_bytes())
    require(
        model["manifest_sha256"] == source_hash == qa["source_manifest_sha256"],
        "v2 source manifest changed",
    )
    require(
        base_hash == BASE_SHA == qa["derived_manifest_sha256"] and qa["verified"],
        "frozen base verification failed",
    )
    require(
        list(sources) == list(base), "source membership or order differs from the base"
    )
    require(
        qa["derivative_files_sha256_verified"] == len(base),
        "base image verification incomplete",
    )
    misses = [
        sources[pid]
        for pid, row in base.items()
        if row["crop_status"] == "no_detection"
    ]
    require(
        len(misses) == qa["fallbacks_compared_byte_for_byte"],
        "base fallback coverage mismatch",
    )
    predictions, prediction_hash = load_boxes(
        EXPERIMENT / "remaining-predictions.jsonl", misses, "boxes"
    )
    by_split = defaultdict(Counter)
    by_species = defaultdict(lambda: defaultdict(Counter))
    with tempfile.TemporaryDirectory(prefix=".supplement-v0-", dir=DERIVED) as tmp:
        stage = Path(tmp).resolve() / SUPPLEMENT
        stage.mkdir()

        def recover(source):
            pid = source["photo_id"]
            before = base[pid]
            original = (V2 / source["relative_path"]).read_bytes()
            fallback = (DERIVED / before["relative_path"]).read_bytes()
            require(
                source["sha256"]
                == before["source_sha256"]
                == before["sha256"]
                == digest(original)
                and fallback == original,
                f"{pid}: base fallback differs from original",
            )
            hits = predictions[pid]
            if not hits:
                return pid, before
            after = make_image(stage, source, DETECTOR, hits)
            verify_png(stage, original, after, hits)
            after["relative_path"] = SUPPLEMENT + "/" + after["relative_path"]
            return pid, after

        with ThreadPoolExecutor(max_workers=8) as pool:
            recovered = dict(pool.map(recover, misses))
        merged = [recovered.get(pid, row) for pid, row in base.items()]
        additional = [row for row in merged if row["detector"] == DETECTOR]
        require(
            len({r["sha256"] for r in merged}) == len(merged),
            "duplicate final file content",
        )
        require(
            len({r["relative_path"] for r in merged}) == len(merged),
            "duplicate final path",
        )
        staged = {
            p.relative_to(stage).as_posix() for p in (stage / "crops").rglob("*.png")
        }
        require(
            staged
            == {r["relative_path"].removeprefix(SUPPLEMENT + "/") for r in additional},
            "supplement file inventory",
        )
        for row in merged:
            previously_missing = row["photo_id"] in predictions
            for counts in (
                by_split[row["split"]],
                by_species[row["split"]][row["training_label"]],
            ):
                counts["total"] += 1
                counts["base_crops"] += int(not previously_missing)
                counts["base_misses"] += int(previously_missing)
                counts["v0_additional"] += int(row["detector"] == DETECTOR)
                counts["final_crops"] += int(row["detector"] is not None)
                counts["remaining_fallbacks"] += int(row["detector"] is None)
        train_detected = {
            key: counts["final_crops"] for key, counts in by_species["train"].items()
        }
        additional_hash = write_manifest(
            stage / "manifest-additional.jsonl", additional
        )
        merged_hash = write_manifest(stage / "manifest-with-v0.jsonl", merged)
        report = {
            "detector": DETECTOR,
            "policy": "Only original SSDLite + Faster R-CNN double misses were attempted. On a new hit, use the highest confidence box with the same score threshold 0.50, 20% margin per side, original-resolution PNG. Other rows retain the base manifest entry. Both supplemental manifests resolve image paths relative to bird_baseline/v2-object-centric.",
            "source_manifest_sha256": source_hash,
            "frozen_base_manifest_sha256": base_hash,
            "base_verification_sha256": digest(qa_raw),
            "remaining_predictions_sha256": prediction_hash,
            "additional_manifest_sha256": additional_hash,
            "merged_manifest_sha256": merged_hash,
            "unique_photos": len(merged),
            "base_fallbacks_verified_against_original_bytes": len(misses),
            "new_crops_verified_pixel_for_pixel": len(additional),
            "remaining_fallbacks_verified_byte_for_byte": len(misses) - len(additional),
            "new_png_bytes": sum(r["byte_size"] for r in additional),
            "train_species_with_at_least_500_detected": sum(
                n >= 500 for n in train_detected.values()
            ),
            "train_species_under_500_detected": {
                k: n for k, n in sorted(train_detected.items()) if n < 500
            },
            "splits": by_split,
            "per_species": by_species,
        }
        (stage / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(dest)
    print(json.dumps({k: v for k, v in report.items() if k != "per_species"}, indent=2))


if __name__ == "__main__":
    build()
