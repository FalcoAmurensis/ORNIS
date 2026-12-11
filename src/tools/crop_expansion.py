"""Apply the B0 crop cascade to new images and keep the original 21-species derivatives."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from crop_phase2_scale import PRIMARY, PROJECT, RECOVERY, YOLO, read_cache, run
from filelock import FileLock
from materialize_bird_crops import digest, make_image
from PIL import Image, ImageChops, ImageOps


def check_file(row):
    path = (PROJECT / row["relative_path"]).resolve()
    if not path.is_relative_to(PROJECT) or digest(path.read_bytes()) != row["sha256"]:
        raise ValueError(f"File verification failed for {row['photo_id']} at {path}")
    return path


def publish(source_manifest):
    dataset = source_manifest.resolve().parent
    if not dataset.is_relative_to(PROJECT):
        raise ValueError("Dataset directory must be in the BirdCam workspace")
    source = source_manifest.read_bytes()
    source_digest = digest(source)
    final = dataset / "manifest.jsonl"
    report = dataset / "crop-report.json"
    if final.exists() and report.exists():
        receipt = json.loads(report.read_bytes())
        if receipt["source_manifest_sha256"] != source_digest or receipt[
            "manifest_sha256"
        ] != digest(final.read_bytes()):
            raise ValueError("Published expansion differs from the source or receipt")
        print(f"Verified manifest {final}", flush=True)
        return
    rows = [json.loads(line) for line in source.splitlines()]
    if len({r["photo_id"] for r in rows}) != len(rows) or not rows:
        raise ValueError("Empty manifest or duplicate photo IDs")
    new = [r for r in rows if r.get("crop_status") is None]
    pending = new
    hits = {}
    detector_meta = {}
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    for name, batch in ((PRIMARY, 16), (RECOVERY, 2), (YOLO, 8)):
        torch.backends.cuda.matmul.allow_tf32 = name == RECOVERY
        torch.backends.cudnn.allow_tf32 = name != YOLO
        pending = run(
            name, pending, batch, source_digest, image_root=PROJECT, output_root=dataset
        )
        file = dataset / "detections" / f"{name}.jsonl"
        detector_meta[name] = {
            "boxes_sha256": digest(file.read_bytes()),
            "policy": json.loads(file.with_suffix(".run.json").read_bytes())["policy"],
        }
        for pid, prediction in read_cache(file).items():
            if prediction["boxes"]:
                hits[pid] = (name, prediction["boxes"])
    print(
        f"Writing {len(new)} source derivatives ({len(pending)} raw fallbacks)",
        flush=True,
    )

    def materialize(row):
        if row.get("crop_status") is not None:
            check_file(row)
            return row
        name, boxes = hits.get(row["photo_id"], (None, []))
        output = make_image(dataset, row, name, boxes, source_root=PROJECT)
        path = dataset / output["relative_path"]
        output["relative_path"] = path.relative_to(PROJECT).as_posix()
        check_file(output)
        if boxes:
            with (
                Image.open(PROJECT / row["relative_path"]) as image,
                Image.open(path) as crop,
            ):
                area = (
                    ImageOps.exif_transpose(image)
                    .convert("RGB")
                    .crop(output["crop_xyxy"])
                )
                if (
                    crop.size != area.size
                    or ImageChops.difference(area, crop).getbbox() is not None
                ):
                    raise ValueError(f"Published crop differs for {row['photo_id']}")
        elif output["sha256"] != row["sha256"]:
            raise ValueError(f"Fallback differs from original for {row['photo_id']}")
        return output

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(materialize, rows))
    counts = defaultdict(Counter)
    for key in ("relative_path", "sha256"):
        if len({r[key] for r in out}) != len(out):
            raise ValueError(f"Duplicate {key} in output")
    groups, observations = {}, {}
    for row in out:
        split = row["split"]
        if groups.setdefault(row["group_id"], split) != split:
            raise ValueError(f"Shooting group spans splits: {row['group_id']}")
        obs = (row["source"], row["observation_id"])
        if obs in observations and (
            split != "train" or observations[obs] != (split, row["group_id"])
        ):
            raise ValueError(
                f"Repeated observation outside a single training group: {obs}"
            )
        observations[obs] = split, row["group_id"]
        counts[split][row["detector"] or "no_detection"] += 1
    tmp = final.with_suffix(".new")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for row in out:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)
    receipt = {
        "source_manifest_sha256": source_digest,
        "manifest_sha256": digest(tmp.read_bytes()),
        "legacy_files_checked": len(out) - len(new),
        "new_files_checked": len(new),
        "new_crop_pixels_checked": len(hits),
        "new_fallbacks_byte_identical": len(pending),
        "split_detector_counts": counts,
        "detectors": detector_meta,
    }
    tmp.replace(final)
    tmp = report.with_suffix(".new")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    tmp.replace(report)
    print(json.dumps(receipt["split_detector_counts"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    args = parser.parse_args()
    with FileLock(str(args.source_manifest.parent / ".expansion-crop.lock"), timeout=0):
        publish(args.source_manifest)
