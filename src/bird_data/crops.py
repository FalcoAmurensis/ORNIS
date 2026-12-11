"""Per-source detector evidence and immutable, content-addressed bird crop files."""

import io
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from .bird_detect_v0 import expanded_box
from .core import (
    Invalid,
    Verification,
    digest,
    encode,
    file_hash,
    fingerprint,
    one,
    safe,
    transaction,
)
from .detector import POLICY, POLICY_ID, create_predictor

POOL = "derived/bird-crops"


def crop_path(sha):
    return f"{POOL}/{sha[:2]}/{sha}.png"


def unpack(row):
    record = dict(row)
    evidence = record.pop("evidence_sha256")
    try:
        record["boxes"] = json.loads(record["boxes"])
        record["crop_xyxy"] = json.loads(record["crop_xyxy"]) if record["crop_xyxy"] else None
        if (
            fingerprint(record) != evidence
            or record["id"] != fingerprint([record["asset"], record["policy_id"]])
            or (record["path"] and record["path"] != crop_path(record["sha256"]))
        ):
            raise ValueError("detector record integrity mismatch")
    except (TypeError, ValueError) as exc:
        raise Verification(f"damaged detector evidence for {record['asset']}") from exc
    return record


def fetch(db, asset_id, policy_id=POLICY_ID):
    row = db.execute(
        "SELECT * FROM bird_crops WHERE asset=? AND policy_id=?", (asset_id, policy_id)
    ).fetchone()
    return unpack(row) if row else None


def checked_boxes(output, size):
    w, h = size
    hits = []
    if not isinstance(output, (list, tuple)):
        raise Invalid("detector output must be a sequence of boxes per image")
    for item in output:
        try:
            score = float(item["score"])
            x0, y0, x1, y1 = map(float, item["xyxy"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise Invalid("invalid detector box or score") from exc
        if not (POLICY["score_threshold"] <= score <= 1 and 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise Invalid("detector score or coordinates outside fixed policy")
        hits.append({"score": score, "xyxy": [x0, y0, x1, y1]})
    return sorted(hits, key=lambda hit: -hit["score"])


def png_bytes(rgb, box):
    stream = io.BytesIO()
    crop = rgb.crop(box)
    crop.info.clear()
    crop.save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def oriented(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def raw_bytes(root, db, aid):
    asset = one(db, "SELECT path,size FROM assets WHERE id=?", (aid,))
    path = safe(root, asset["path"])
    if not path.is_file():
        raise Verification(f"missing raw asset: {asset['path']}")
    raw = path.read_bytes()
    if len(raw) != asset["size"] or digest(raw) != aid:
        raise Verification(f"damaged raw asset: {asset['path']}")
    return raw


def publish(root, stage, record, data):
    """A crash can only leave a complete, unreferenced PNG which a retry can reuse."""
    dest = safe(root, record["path"])
    if dest.exists():
        if not dest.is_file() or file_hash(dest) != record["sha256"]:
            raise Verification(f"damaged derived crop: {record['path']}")
        return
    if digest(data) != record["sha256"]:
        raise Verification(f"cannot reproduce cached crop: {record['path']}")
    part = stage / (record["sha256"] + ".png")
    part.write_bytes(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part.replace(dest)


def check_cached(root, stage, record, raw):
    if record["path"] is None:
        return
    path = safe(root, record["path"])
    if path.is_file():
        if file_hash(path) != record["sha256"]:
            raise Verification(f"damaged derived crop: {record['path']}")
        return
    publish(root, stage, record, png_bytes(oriented(raw), record["crop_xyxy"]))


def make_record(aid, rgb, output):
    hits = checked_boxes(output, rgb.size)
    roi = expanded_box(hits[0]["xyxy"], rgb.size) if hits else None
    data = png_bytes(rgb, roi) if hits else None
    sha = digest(data) if data else None
    record = {
        "id": fingerprint([aid, POLICY_ID]),
        "asset": aid,
        "policy_id": POLICY_ID,
        "status": ("no_detection", "detected_single", "detected_multiple")[min(len(hits), 2)],
        "boxes": hits,
        "crop_xyxy": roi,
        "path": crop_path(sha) if sha else None,
        "sha256": sha,
    }
    return record, data


def ensure(root, db, cfg, asset_ids):
    ids = list(dict.fromkeys(asset_ids))
    if not ids:
        return {}
    batch_size = cfg.get("detector", {}).get("batch_size", 8)
    if type(batch_size) is not int or batch_size < 1:
        raise Invalid("detector batch_size must be a positive integer")
    results = {}
    predictor = None
    with tempfile.TemporaryDirectory(dir=safe(root, "staging"), prefix="bird-crops-") as tmp:
        stage = Path(tmp)
        for start in range(0, len(ids), batch_size):
            missing, images = [], []
            for aid in ids[start : start + batch_size]:
                raw = raw_bytes(root, db, aid)
                cached = fetch(db, aid)
                if cached:
                    check_cached(root, stage, cached, raw)
                    results[aid] = cached
                else:
                    missing.append(aid)
                    images.append(oriented(raw))
            if not missing:
                continue
            if predictor is None:
                predictor = create_predictor(root, cfg)
            predictions = predictor(images)
            if len(predictions) != len(missing):
                raise Invalid("detector output count differs from the number of images")
            pending = [
                make_record(aid, image, boxes)
                for aid, image, boxes in zip(missing, images, predictions, strict=True)
            ]
            with transaction(db):
                files = []
                for record, data in pending:
                    aid = record["asset"]
                    cached = fetch(db, aid)
                    if cached:
                        check_cached(root, stage, cached, raw_bytes(root, db, aid))
                        results[aid] = cached
                        continue
                    params = dict(
                        record,
                        boxes=encode(record["boxes"]),
                        crop_xyxy=encode(record["crop_xyxy"]) if data else None,
                        evidence_sha256=fingerprint(record),
                    )
                    db.execute(
                        "INSERT INTO bird_crops(id,asset,policy_id,status,boxes,crop_xyxy,path,sha256,evidence_sha256)"
                        " VALUES(:id,:asset,:policy_id,:status,:boxes,:crop_xyxy,:path,:sha256,:evidence_sha256)",
                        params,
                    )
                    if data:
                        files.append((record, data))
                    results[aid] = record
                for record, data in files:
                    publish(root, stage, record, data)
    return results


def audit(root, db, issue):
    expected = set()
    for row in db.execute("SELECT * FROM bird_crops"):
        try:
            record = unpack(row)
        except Verification:
            issue("corrupt_detector_record", root / "registry.sqlite")
            # Retain possibly referenced evidence for investigation.
            if row["path"]:
                expected.add(row["path"])
            continue
        if record["path"]:
            expected.add(record["path"])
            try:
                path = safe(root, record["path"])
            except Verification:
                issue("unsafe_crop_path", root / record["path"])
                continue
            if not path.is_file() or file_hash(path) != record["sha256"]:
                issue("missing_or_corrupt_crop", path, path.is_file())
    try:
        pool = safe(root, POOL)
    except Verification:
        issue("unsafe_crop_pool", root / POOL)
        return
    for path in sorted(pool.rglob("*")):
        if path.is_file() and path.relative_to(root).as_posix() not in expected:
            issue("orphan_crop", path, True)
