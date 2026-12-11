"""Read a published crop cohort as the immutable prefix of a larger species roster."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire_baseline import REPO


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_crop_base(path, classes, *, verify_images=False):
    path = path.resolve()
    receipt_path = path.with_name("crop-report.json")
    receipt_data = receipt_path.read_bytes()
    receipt = json.loads(receipt_data)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["manifest_sha256"]:
        raise ValueError(f"Base crop manifest differs from its receipt: {path}")
    source = path.with_name("source-manifest.jsonl")
    if source.is_file() and sha256_file(source) != receipt["source_manifest_sha256"]:
        raise ValueError(
            f"Base source manifest differs from its crop receipt: {source}"
        )

    rows = [json.loads(line) for line in raw.splitlines()]
    del raw
    if (
        not rows
        or len(rows) != receipt["legacy_files_checked"] + receipt["new_files_checked"]
    ):
        raise ValueError("Base crop receipt has an incorrect image count")
    if len({r["photo_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate photo ID in the base crop manifest")
    prefix = {(r["class_index"], r["training_label"]) for r in rows}
    if prefix != {(c["index"], c["key"]) for c in classes[: len(prefix)]} or {
        i for i, _ in prefix
    } != set(range(len(prefix))):
        raise ValueError(
            "Inherited species and class indices must be the unchanged roster prefix"
        )
    if any(
        r.get("crop_status")
        not in {"detected_single", "detected_multiple", "no_detection"}
        for r in rows
    ):
        raise ValueError("Unmaterialized input in the base crop manifest")

    def verify_image(row):
        rel = Path(row["relative_path"])
        img = (REPO / rel).resolve()
        if (
            rel.is_absolute()
            or not img.is_relative_to(REPO)
            or img.stat().st_size != row["byte_size"]
        ):
            raise ValueError(f"Invalid inherited crop for photo {row['photo_id']}")
        if sha256_file(img) != row["sha256"]:
            raise ValueError(
                f"Inherited crop hash mismatch for photo {row['photo_id']}"
            )

    if verify_images:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(rows), 512):
                list(pool.map(verify_image, rows[start : start + 512]))
    lineage = {
        "manifest": (
            path.relative_to(REPO) if path.is_relative_to(REPO) else path
        ).as_posix(),
        "manifest_sha256": receipt["manifest_sha256"],
        "crop_report_sha256": hashlib.sha256(receipt_data).hexdigest(),
        "source_manifest_sha256": receipt["source_manifest_sha256"],
        "classes": len(prefix),
        "images": len(rows),
    }
    return rows, lineage
