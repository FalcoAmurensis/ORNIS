"""Build nested, train-only extensions of the frozen 21-species crop benchmark."""

import argparse
import hashlib
import json
import sys
import time
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire_baseline import REPO, TAXA, read_rows
from discover_expanded import scopes, source_photos, write_json, write_rows
from download_baseline_v2 import MediaClient, download
from materialize_bird_crops import PRIMARY, RECOVERY, digest, make_image
from PIL import Image, ImageChops, ImageOps

sys.path.insert(0, str(REPO))
from bird_data.inat import INaturalist
from bird_data.pool import inspect_image

V1 = REPO / "bird_baseline/v1"
V2 = REPO / "bird_baseline/v2"
DERIVED = REPO / "bird_baseline/v2-object-centric"
FROZEN = DERIVED / "supplement-v0/manifest-with-v0.jsonl"
ROOT = DERIVED / "phase2-scale"


def load_frozen():
    payload = FROZEN.read_bytes()
    expected = json.loads((DERIVED / "model-v0-supplement/model.json").read_bytes())
    if hashlib.sha256(payload).hexdigest() != expected["manifest_sha256"]:
        raise ValueError("Baseline manifest SHA mismatch")
    return [json.loads(line) for line in payload.splitlines()]


def train_rank(row):
    return hashlib.sha256(f"phase2-scale-42|{row['photo_id']}".encode()).digest()


def membership(rows, size, additions=()):
    target = ROOT / "manifests" / f"{size}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    chosen = set()
    for key in TAXA:
        original = [
            r for r in rows if r["split"] == "train" and r["training_label"] == key
        ]
        new = [r for r in additions if r["training_label"] == key]
        ranked = sorted(original, key=train_rank) + sorted(new, key=train_rank)
        if len(ranked) < size:
            raise ValueError(f"{key}: only {len(ranked)} available for {size}")
        chosen.update(r["photo_id"] for r in ranked[:size])
    # Retain original record text and order, including every validation/test record.
    with target.with_suffix(".partial").open("wb") as out:
        for line in FROZEN.read_bytes().splitlines(keepends=True):
            row = json.loads(line)
            if row["split"] != "train" or row["photo_id"] in chosen:
                out.write(line)
        for row in additions:
            if row["photo_id"] in chosen:
                out.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
    staged = target.with_suffix(".partial")
    if target.is_file():
        if digest(target.read_bytes()) != digest(staged.read_bytes()):
            raise ValueError(
                f"Existing comparison cohort differs from this selection: {target}"
            )
        staged.unlink()
    else:
        staged.replace(target)
    return target


def config():
    cfg = tomllib.loads((REPO / "src/bird_data/defaults.toml").read_text(encoding="utf-8"))
    cfg["license"]["photo"] = ["cc0", "cc-by", "cc-by-nc"]
    cfg["http"]["interval"] = 1.35
    return cfg


def owner_day(row):
    owner = (row.get("photographer") or "").strip().casefold()
    date = (row.get("observed_on") or "")[:10]
    if owner and owner != "no rights reserved" and date:
        return owner, date
    return None


def prior_media():
    return [r for key in TAXA for r in read_rows(V2 / "media" / f"{key}.jsonl")]


def discover():
    rows = load_frozen()
    old = prior_media() + read_rows(V1 / "dataset/candidates.jsonl")
    excluded = {r["observation_id"] for r in old}
    excluded.update(r["observation_id"] for r in rows)
    held_days = {owner_day(r) for r in rows if r["split"] != "train"} - {None}
    counts = Counter(r["training_label"] for r in rows if r["split"] == "train")
    folder = ROOT / "discovery"
    folder.mkdir(exist_ok=True, parents=True)
    cfg = config()
    api = INaturalist(cfg)
    for key in TAXA:
        # Small reserve covers downstream technical-QC and pHash rejections.
        target = 1200 - counts[key] + 52
        path = folder / f"{key}.jsonl"
        records = read_rows(path)
        known = {r["observation_id"] for r in records}
        if len(known) >= target:
            continue
        cached = read_rows(V2 / "discovery-state" / f"{key}.jsonl")
        for row in cached:
            oid = row["observation_id"]
            if (
                oid not in known
                and oid not in excluded
                and owner_day(row) not in held_days
            ):
                known.add(oid)
                records.append(row)
        for licenses in (["cc0", "cc-by"], ["cc-by-nc"]):
            cfg["license"]["photo"] = licenses
            for region, query, taxon in scopes(api, key):
                if len(records) >= target:
                    break
                state = json.loads(
                    (V2 / "discovery-state" / f"{key}.json").read_bytes()
                )
                last = (
                    state.get("regions", {}).get(region, {})
                    if "cc0" in licenses
                    else {}
                )
                if last.get("complete"):
                    continue
                for _, batch in source_photos(
                    api,
                    cfg,
                    key,
                    region,
                    taxon,
                    query,
                    last.get("cursor", 0),
                    excluded,
                    set(known),
                    10**9,
                ):
                    for group in batch:
                        row = group[0]
                        oid = row["observation_id"]
                        if oid not in known and owner_day(row) not in held_days:
                            records.append(row)
                            known.add(oid)
                            if len(records) >= target:
                                break
                    write_rows(path, records)
                    if len(records) >= target:
                        break
        write_rows(path, records)
        print(key, len(records), "/", target, flush=True)
        if len(records) < target - 52:
            raise ValueError(f"insufficient new independent observations for {key}")
    write_json(folder / "complete.json", {"complete": True})


def fetch():
    media = ROOT / "media"
    media.mkdir(parents=True, exist_ok=True)
    cfg = config()
    client = MediaClient(cfg["http"])
    finished = set()

    def get(row):
        try:
            return download(row, ROOT, cfg, client), None
        except (OSError, ValueError) as exc:
            return None, {"photo_id": row["photo_id"], "reason": str(exc)}

    with ThreadPoolExecutor(max_workers=20) as pool:
        while True:
            for key in TAXA:
                path = ROOT / "discovery" / f"{key}.jsonl"
                if not path.exists():
                    continue
                stamp = (key, path.stat().st_mtime_ns)
                if stamp in finished:
                    continue
                accepted = read_rows(media / f"{key}.jsonl")
                errors = read_rows(media / f"{key}-errors.jsonl")
                known = {r["photo_id"] for r in accepted + errors}
                pending = [r for r in read_rows(path) if r["photo_id"] not in known]

                for start in range(0, len(pending), 96):
                    for result, error in pool.map(get, pending[start : start + 96]):
                        if error:
                            errors.append(error)
                        else:
                            accepted.append(result)
                    write_rows(media / f"{key}.jsonl", accepted)
                    write_rows(media / f"{key}-errors.jsonl", errors)
                if pending:
                    print(key, len(accepted), "ok,", len(errors), "failed", flush=True)
                finished.add(stamp)
            if (ROOT / "discovery/complete.json").is_file() and all(
                (key, (ROOT / "discovery" / f"{key}.jsonl").stat().st_mtime_ns)
                in finished
                for key in TAXA
            ):
                break
            time.sleep(2)


class NearIndex:
    def __init__(self):
        self.buckets = defaultdict(set)

    @staticmethod
    def bands(bits):
        return ((start, (bits >> start) & 8191) for start in range(0, 64, 13))

    def add(self, bits):
        for band in self.bands(bits):
            self.buckets[band].add(bits)

    def matches(self, bits):
        return any(
            (bits ^ candidate).bit_count() <= 4
            for band in self.bands(bits)
            for candidate in self.buckets[band]
        )


def select():
    rows = load_frozen()
    by_day = {owner_day(r): r for r in rows if owner_day(r)}
    observed = {r["observation_id"] for r in rows}
    ids = {r["photo_id"] for r in rows}
    shas = {r["source_sha256"] for r in rows}
    near = NearIndex()
    for row in rows:
        near.add(int(row["source_phash"], 16))
    for row in prior_media() + read_rows(V1 / "dataset/candidates.jsonl"):
        observed.add(row["observation_id"])
        ids.add(row["photo_id"])
        shas.add(row["sha256"])
        phash = (
            row.get("phash") or inspect_image(V1 / row["relative_path"], 32000000)[3]
        )
        near.add(int(phash, 16))
    for row in json.loads((V2 / "research/external_review.json").read_bytes())[
        "records"
    ]:
        if row.get("phash"):
            near.add(int(row["phash"], 16))
        shas.add(row["sha"])
        if row.get("author") and row.get("date"):
            by_day[(row["author"].strip().casefold(), row["date"][:10])] = {
                "split": "external"
            }
    index = {r["training_label"]: r["class_index"] for r in rows}
    counts = Counter(r["training_label"] for r in rows if r["split"] == "train")
    licenses = set(config()["license"]["photo"])
    decisions = {
        r["photo_id"]: r["decision"] for r in read_rows(ROOT / "visual-audit.jsonl")
    }
    held = {
        pid for pid, decision in decisions.items() if decision in {"hold", "reject"}
    }
    for key in TAXA:
        for row in read_rows(ROOT / "media" / f"{key}.jsonl"):
            if row["photo_id"] in held:
                near.add(int(row["phash"], 16))
                observed.add(row["observation_id"])
    selected = []
    rejected = []
    for key in TAXA:
        media = sorted(read_rows(ROOT / "media" / f"{key}.jsonl"), key=train_rank)
        for row in media:
            if counts[key] >= 1200:
                break
            bits = int(row["phash"], 16)
            owner = owner_day(row)
            existing = by_day.get(owner)
            if row["photo_id"] in held:
                reason = "visual_hold"
            elif row["observation_id"] in observed or row["photo_id"] in ids:
                reason = "seen_photo_or_observation"
            elif row["sha256"] in shas:
                reason = "identical_source_bytes"
            elif near.matches(bits):
                reason = "source_phash_distance_at_most_4"
            elif existing and existing["split"] != "train":
                reason = "evaluation_photographer_and_day"
            else:
                reason = None
            if reason:
                rejected.append({"photo_id": row["photo_id"], "reason": reason})
                continue
            if not (
                row["quality_grade"] == "research"
                and row["media_qc"]["species_eligible"]
                and row["photo_license"] in licenses
                and row["attribution"]
            ):
                raise ValueError(f"Unverified source/QC for {row['photo_id']}")
            group = existing["group_id"] if existing else row["sha256"]
            row.update(
                split="train",
                class_index=index[key],
                group_id=group,
                label_basis="source_community_qc",
            )
            if row["photo_id"] in decisions:
                row["phase2_visual_decision"] = decisions[row["photo_id"]]
            if owner:
                by_day[owner] = row
            selected.append(row)
            observed.add(row["observation_id"])
            ids.add(row["photo_id"])
            shas.add(row["sha256"])
            near.add(bits)
            counts[key] += 1
    if set(counts.values()) != {1200}:
        raise ValueError(
            f"Required independent photo counts not yet available: {counts}"
        )
    write_rows(ROOT / "selected-sources.jsonl", selected)
    write_rows(ROOT / "dedup-excluded.jsonl", rejected)
    print(f"{len(selected)} additional train; {len(rejected)} rejected")


def publish():
    rows = load_frozen()
    added = read_rows(ROOT / "selected-sources.jsonl")
    if not added:
        raise ValueError("Run source selection first")
    counts = Counter(r["training_label"] for r in rows if r["split"] == "train")
    counts.update(r["training_label"] for r in added)
    if set(counts) != set(TAXA) or set(counts.values()) != {1200}:
        raise ValueError("Incomplete source selection")
    source_sha = {r["photo_id"]: r["sha256"] for r in added}
    pending = set(source_sha)
    detections = {}
    detection_files = {}
    detector_folder = ROOT / "detections"
    run_report = json.loads((detector_folder / "summary.json").read_bytes())
    expected_weights = {
        PRIMARY: "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
        RECOVERY: "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf",
        "bird_detect_v0": "e493c11f6799789eddeec46f394361d6831bb6d9e927a43c0f135b81f668e739",
    }
    selection_digest = digest((ROOT / "selected-sources.jsonl").read_bytes())
    if (
        run_report["selected_sources_sha256"] != selection_digest
        or run_report["weight_sha256"] != expected_weights
    ):
        raise ValueError(
            "Detector report does not match selected inputs and phase 1 weights"
        )
    for detector in (PRIMARY, RECOVERY, "bird_detect_v0"):
        path = detector_folder / f"{detector}.jsonl"
        stage = json.loads(path.with_suffix(".run.json").read_bytes())["policy"]
        if not (
            stage["weights_sha256"] == expected_weights[detector]
            and stage["source_selection_sha256"] == selection_digest
            and stage["score_threshold"] == 0.5
            and stage["matmul_tf32"] == (detector == RECOVERY)
            and stage["cudnn_tf32"] == (detector != "bird_detect_v0")
        ):
            raise ValueError(f"Unexpected detector settings at {detector}")
        outputs = read_rows(path)
        if len(outputs) != len(pending) or {r["photo_id"] for r in outputs} != pending:
            raise ValueError(f"Incomplete or repeated predictions at stage {detector}")
        for row in outputs:
            pid = row["photo_id"]
            if row["sha256"] != source_sha[pid]:
                raise ValueError(f"Detector source hash mismatch at {pid}")
            if row["boxes"]:
                detections[pid] = detector, row["boxes"]
                pending.remove(pid)
        detection_files[detector] = digest(path.read_bytes())
    if len(pending) != run_report["final_misses"]:
        raise ValueError("Detection summary fallback count mismatch")

    def materialize(source):
        pid = source["photo_id"]
        name, boxes = detections.get(pid, (None, []))
        result = make_image(ROOT, source, name, boxes, source_root=ROOT)
        path = ROOT / result["relative_path"]
        if digest(path.read_bytes()) != result["sha256"]:
            raise ValueError(f"Stored file hash mismatch {pid}")
        if boxes:
            with (
                Image.open(ROOT / source["relative_path"]) as original,
                Image.open(path) as crop,
            ):
                region = (
                    ImageOps.exif_transpose(original)
                    .convert("RGB")
                    .crop(result["crop_xyxy"])
                )
                if ImageChops.difference(region, crop).getbbox() is not None:
                    raise ValueError(f"Stored crop pixels differ {pid}")
        elif result["sha256"] != result["source_sha256"]:
            raise ValueError(f"Fallback source bytes differ {pid}")
        result["source_dataset"] = "v2-object-centric/phase2-scale"
        result["relative_path"] = (
            Path("phase2-scale") / result["relative_path"]
        ).as_posix()
        return result

    with ThreadPoolExecutor(max_workers=8) as pool:
        derived = list(pool.map(materialize, added))
    if len({r["sha256"] for r in rows + derived}) != len(rows) + len(derived):
        raise ValueError("Duplicated derived bytes")
    write_rows(ROOT / "additional-train-crops.jsonl", derived)
    audit = read_rows(ROOT / "visual-audit.jsonl")
    rejections = read_rows(ROOT / "dedup-excluded.jsonl")
    if {r["photo_id"] for r in audit if r["decision"] in {"hold", "reject"}} & set(
        source_sha
    ):
        raise ValueError("A visually held candidate appears in the final cohort")
    sizes = {}
    previous = set()
    for size in (500, 900, 1200):
        path = membership(rows, size, derived)
        selected = read_rows(path)
        train = [r for r in selected if r["split"] == "train"]
        ids = {r["photo_id"] for r in train}
        if not previous.issubset(ids) or len(ids) != len(TAXA) * size:
            raise ValueError(f"Invalid nested training cohort at {size}")
        previous = ids
        sizes[size] = {
            "manifest_sha256": digest(path.read_bytes()),
            "train_photos": len(train),
            "train_species": dict(Counter(r["training_label"] for r in train)),
            "train_crops": sum(r["crop_status"] != "no_detection" for r in train),
            "train_per_species_crops": dict(
                Counter(
                    r["training_label"]
                    for r in train
                    if r["crop_status"] != "no_detection"
                )
            ),
        }
    write_json(
        ROOT / "data-summary.json",
        {
            "frozen_manifest_sha256": digest(FROZEN.read_bytes()),
            "manifest_image_root": "bird_baseline/v2-object-centric",
            "original_photo_roots": {
                "frozen": "bird_baseline/v2",
                "additions": "bird_baseline/v2-object-centric/phase2-scale",
            },
            "selection": (
                "Retain all original val/test rows byte-for-byte. Keep the full original train "
                "when extending. Rank originals and additions separately by SHA-256 of "
                "'phase2-scale-42|<photo_id>'. One source observation/photo/byte hash, exclude "
                "source pHash within 4 bits of any prior/evaluation/held or selected photo, "
                "exclude known evaluation photographer+day. Three-detector cascade, retain raw "
                "on a miss. Personal noncommercial research scope includes CC BY-NC."
            ),
            "validation_photos": sum(r["split"] == "val" for r in rows),
            "test_photos": sum(r["split"] == "test" for r in rows),
            "new_candidate_counts": {
                s: len(read_rows(ROOT / "discovery" / f"{s}.jsonl")) for s in TAXA
            },
            "media_accepted_counts": {
                s: len(read_rows(ROOT / "media" / f"{s}.jsonl")) for s in TAXA
            },
            "media_failure_counts": {
                s: len(read_rows(ROOT / "media" / f"{s}-errors.jsonl")) for s in TAXA
            },
            "selected_sources_sha256": digest(
                (ROOT / "selected-sources.jsonl").read_bytes()
            ),
            "new_unique_observations": len({r["observation_id"] for r in added}),
            "dedup_excluded_before_target": len(rejections),
            "exclusions_by_reason_before_target": dict(
                Counter(r["reason"] for r in rejections)
            ),
            "visual_audit": dict(Counter(r["decision"] for r in audit)),
            "visual_audit_in_selected_sources": dict(
                Counter(r["decision"] for r in audit if r["photo_id"] in source_sha)
            ),
            "detections_sha256": detection_files,
            "new_input_status": dict(
                Counter(r["detector"] or "original_fallback" for r in derived)
            ),
            "new_licenses": dict(Counter(r["photo_license"] for r in derived)),
            "new_regions": dict(Counter(r["region"] for r in derived)),
            "new_observations_without_known_photographer_day": sum(
                owner_day(r) is None for r in added
            ),
            "new_crops_verified_by_pixel_and_fallbacks_verified_by_hash": len(derived),
            "sizes": sizes,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("500", "discover", "fetch", "select", "publish")
    )
    args = parser.parse_args()
    if args.command == "500":
        print(membership(load_frozen(), 500))
    elif args.command == "discover":
        discover()
    elif args.command == "fetch":
        fetch()
    elif args.command == "select":
        select()
    else:
        publish()
