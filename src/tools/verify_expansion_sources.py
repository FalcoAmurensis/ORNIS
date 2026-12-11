"""Verify files, source-level leakage and frozen membership before expansion training."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire_baseline import REPO, read_rows
from discover_expanded import write_json
from expansion_crop_base import read_crop_base
from prepare_phase2_scale import NearIndex
from prepare_species_expansion import legacy_rows, owners


def fingerprint(row):
    return (row["split"], row["training_label"], row["group_id"], row["source_sha256"])


def verify(args):
    rows = read_rows(args.manifest)
    roster = json.loads(args.roster.read_bytes())["classes"]
    index = {c["key"]: c["index"] for c in roster}
    by_id = {r["photo_id"]: r for r in rows}
    if not rows or len(by_id) != len(rows):
        raise ValueError("Empty manifest or duplicate photo IDs")
    exclusions = set()
    if args.exclude_training:
        exclusions = {
            r["photo_id"]
            for r in json.loads(args.exclude_training.read_bytes())["exclusions"]
        }
    if by_id.keys() & exclusions:
        raise ValueError("Reviewed exclusion is still present")
    stage = read_rows(args.anchor) if args.anchor else []
    for row in stage:
        if row["photo_id"] not in exclusions and fingerprint(
            by_id[row["photo_id"]]
        ) != fingerprint(row):
            raise ValueError(f"Anchor changed: {row['photo_id']}")
    base_keys = set()
    lineage = None
    if args.base_crops:
        base, lineage = read_crop_base(args.base_crops, roster, verify_images=True)
        for row in base:
            if by_id.get(row["photo_id"]) != row:
                raise ValueError(
                    f"Inherited crop metadata or membership changed: {row['photo_id']}"
                )
        base_keys = {r["training_label"] for r in base}
        if sum(r["training_label"] in base_keys for r in rows) != len(base):
            raise ValueError("The inherited roster prefix has new members")
        legacy = [r for r in base if r["split"] != "train"]
    else:
        legacy = [r for r in legacy_rows(index) if r["split"] != "train"]
    for row in legacy:
        selected = by_id[row["photo_id"]]
        if (
            fingerprint(selected) != fingerprint(row)
            or selected["sha256"] != row["sha256"]
        ):
            raise ValueError(f"Legacy held-out photo changed: {row['photo_id']}")
    identity = defaultdict(dict)
    near = {s: NearIndex() for s in ("train", "val", "test")}
    counts = defaultdict(Counter)
    by_species_groups = defaultdict(lambda: defaultdict(set))
    for row in rows:
        key, split, pid = row["training_label"], row["split"], row["photo_id"]
        if row["class_index"] != index[key]:
            raise ValueError(f"Class order disagreement for {pid}")
        counts[key][split] += 1
        by_species_groups[key][split].add(row["group_id"])
        for kind, value in (
            ("source observation", (row["source"], row["observation_id"])),
            ("source SHA", row["source_sha256"]),
            ("group", row["group_id"]),
            *(("owner-day", item) for item in owners(row)),
        ):
            if identity[kind].setdefault(value, split) != split:
                raise ValueError(f"Cross-split {kind}: {pid}")
        bits = int(row["source_phash"], 16)
        if any(table.matches(bits) for other, table in near.items() if other != split):
            raise ValueError(f"Cross-split source pHash within four bits: {pid}")
        near[split].add(bits)
        if primary_id := row.get("primary_photo_id"):
            primary = by_id[primary_id]
            if (
                split != "train"
                or primary["split"] != split
                or any(
                    row[k] != primary[k]
                    for k in ("source", "observation_id", "group_id", "training_label")
                )
            ):
                raise ValueError(f"Alternate view lacks its train-only parent: {pid}")
    if set(counts) != set(index) or any(
        c["train"] != args.train for k, c in counts.items() if k not in base_keys
    ):
        raise ValueError("Incorrect training counts")

    def verify_bytes(row):
        path = (REPO / row["source_relative_path"]).resolve()
        if not path.is_relative_to(REPO):
            raise ValueError(f"Source path escaped the workspace: {path}")
        data = path.read_bytes()
        if (
            len(data) != row["source_byte_size"]
            or hashlib.sha256(data).hexdigest() != row["source_sha256"]
        ):
            raise ValueError(f"Source file changed: {row['photo_id']}")
        return len(data)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        total_bytes = sum(pool.map(verify_bytes, rows))
    report = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "source_files_sha256_verified": len(rows),
        "source_bytes_verified": total_bytes,
        "stage_rows_preserved": sum(r["photo_id"] not in exclusions for r in stage),
        **({"base_crops": lineage} if lineage else {}),
        "excluded_stage_training_ids": sorted(exclusions),
        "unchanged_legacy_evaluation": len(legacy),
        "cross_split_collisions": {
            **{k: 0 for k in identity},
            "source pHash distance <=4": 0,
        },
        "counts": counts,
        "independent_groups_by_species": {
            k: {s: len(g) for s, g in v.items()} for k, v in by_species_groups.items()
        },
    }
    write_json(args.output, report)
    print(f"Verified {len(rows)} source files / {total_bytes} bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--anchor", type=Path)
    p.add_argument(
        "--base-crops",
        type=Path,
        help="Verify inherited crops and splits from the previous published cohort.",
    )
    p.add_argument("--exclude-training", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train", type=int, default=1200)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if not args.anchor and not args.base_crops:
        p.error("Supply --anchor or --base-crops to verify frozen membership")
    verify(args)
