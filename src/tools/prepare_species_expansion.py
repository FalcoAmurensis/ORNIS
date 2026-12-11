"""Freeze a balanced expansion cohort, preserving the original B0 split assignments."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

from acquire_baseline import REPO, read_rows
from discover_expanded import write_json, write_rows
from expansion_crop_base import read_crop_base
from prepare_phase2_scale import NearIndex, owner_day


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rank(row):
    return digest(f"expansion-42|{row['photo_id']}".encode())


def owners(row):
    values = set()
    day = owner_day(row)
    if day:
        values.add(("photographer", *day))
    observer = (row.get("observer_login") or "").casefold().strip()
    date = (row.get("observed_on") or "")[:10]
    if observer and date:
        values.add(("observer", row["source"], observer, date))
    return values


def legacy_rows(index):
    lock = json.loads((REPO / "bird_baseline/B0.lock.json").read_bytes())
    path = lock["object_manifest"]
    raw = (REPO / path).read_bytes()
    if digest(raw) != lock["sha256"][path]:
        raise ValueError("B0 object manifest differs from lock")
    for line in raw.splitlines():
        row = json.loads(line)
        if row["training_label"] not in index:
            continue
        root = Path(lock["image_root"])
        src_root = (
            root / "phase2-scale"
            if row.get("source_dataset")
            else Path("bird_baseline/v2")
        )
        row.update(
            class_index=index[row["training_label"]],
            relative_path=(root / row["relative_path"]).as_posix(),
            source_relative_path=(src_root / row["source_relative_path"]).as_posix(),
        )
        yield row


def source_rows(root, key, *, alternatives=False):
    if alternatives:
        root = root / "alternate-views"
    for row in read_rows(root / "media" / f"{key}.jsonl"):
        path = (root / row["relative_path"]).relative_to(REPO).as_posix()
        row["relative_path"] = path
        for field in (
            "relative_path",
            "sha256",
            "phash",
            "byte_size",
            "width",
            "height",
            "media_qc",
            "blur",
            "exposure",
        ):
            row["source_" + field] = row[field]
        yield row
    # Secondary providers supply the same technical-QC fields and repo-relative source paths.
    yield from read_rows(root / "external-media" / f"{key}.jsonl")


def select(args):
    root = args.root.resolve()
    classes = json.loads(args.roster.read_bytes())["classes"]
    index = {c["key"]: c["index"] for c in classes}
    if len(index) != len(classes) or list(index.values()) != list(range(len(classes))):
        raise ValueError("Invalid class indices")
    splits = ("train", "val", "test")
    defaults = dict(zip(splits, args.counts, strict=True))
    targets = {key: dict(defaults) for key in index}
    for key, size in args.held_out:
        size = int(size)
        if key not in index or size < 1:
            raise ValueError(f"Invalid held-out class or count: {key}, {size}")
        targets[key].update(val=size, test=size)
    lineage = None
    if args.base_crops:
        if args.output.resolve() in (
            args.base_crops.resolve(),
            args.base_crops.resolve().with_name("source-manifest.jsonl"),
        ):
            raise ValueError("Choose a new output for the expanded cohort")
        old, lineage = read_crop_base(args.base_crops, classes, verify_images=True)
    else:
        old = list(legacy_rows(index))
    old_keys = {r["training_label"] for r in old}
    inherited = {r["photo_id"]: r for r in old} if lineage else {}
    counts, reasons = defaultdict(Counter), defaultdict(Counter)
    accepted = []
    observations, ids, shas = {}, set(), set()
    group_by_owner = defaultdict(set)
    near = NearIndex()
    exclusions = {}
    seen_exclusions = set()
    if args.exclude_training:
        review = json.loads(args.exclude_training.read_bytes())
        if (
            digest((REPO / review["evidence"]).read_bytes())
            != review["evidence_sha256"]
        ):
            raise ValueError("Training review evidence differs from the ledger")
        exclusions = {r["photo_id"]: r for r in review["exclusions"]}
        if inherited.keys() & exclusions.keys():
            raise ValueError(
                "A review ledger cannot remove a photo from a frozen crop base"
            )
    if lineage and old_keys.intersection(key for key, _ in args.held_out):
        raise ValueError("Held-out overrides apply only to newly appended classes")

    def register(r):
        ids.add(r["photo_id"])
        obs = (r["source"], r["observation_id"])
        observations.setdefault(
            obs, (r["training_label"], r["split"], r["group_id"], r["photo_id"])
        )
        shas.add(r["source_sha256"])
        near.add(int(r["source_phash"], 16))
        for o in owners(r):
            group_by_owner[o].add((r["split"], r["group_id"]))

    def keep(r):
        accepted.append(r)
        counts[r["training_label"]][r["split"]] += 1

    def excluded_training(r):
        decision = exclusions.get(r["photo_id"])
        if decision is None:
            return False
        if (
            r["split"] != "train"
            or r["source_sha256"] != decision["source_sha256"]
            or r["training_label"] != decision["training_label"]
        ):
            raise ValueError(
                f"Review exclusion differs from training source: {r['photo_id']}"
            )
        seen_exclusions.add(r["photo_id"])
        # Block all views from this observation. Preserve the original owner/day
        # assignment, so removing a training item never frees an evaluation group.
        observations[(r["source"], r["observation_id"])] = (
            r["training_label"],
            "excluded",
            r["group_id"],
            r["photo_id"],
        )
        return True

    for r in sorted(old, key=rank):
        register(r)  # Anchor every frozen group, even when sampling a smaller pilot.
        if lineage:
            keep(r)
            continue
        if excluded_training(r):
            continue
        split = r["split"]
        if (split != "train" and args.keep_legacy_eval) or counts[r["training_label"]][
            split
        ] < targets[r["training_label"]][split]:
            keep(r)

    if args.anchor and args.anchor.is_file():
        for r in read_rows(args.anchor):
            if r["training_label"] in old_keys:
                if lineage:
                    base = inherited.get(r["photo_id"])
                    fields = [
                        "training_label",
                        "class_index",
                        "group_id",
                        "split",
                        "source_sha256",
                    ]
                    if r.get("crop_status") is not None:
                        fields.extend(("sha256", "relative_path"))
                    if base is None or any(base[field] != r[field] for field in fields):
                        raise ValueError(
                            f"Pilot anchor disagrees with inherited base for {r['photo_id']}"
                        )
                continue
            if (
                r["training_label"] not in index
                or r["class_index"] != index[r["training_label"]]
            ):
                raise ValueError("Anchor roster changed")
            register(r)
            if excluded_training(r):
                continue
            keep(r)
            if (
                counts[r["training_label"]][r["split"]]
                > targets[r["training_label"]][r["split"]]
            ):
                raise ValueError("Anchor exceeds requested counts")

    if seen_exclusions != exclusions.keys():
        raise ValueError(
            f"Missing reviewed source IDs: {exclusions.keys() - seen_exclusions}"
        )

    for key, class_index in index.items():
        if lineage and key in old_keys:
            continue
        if key in old_keys and counts[key]["train"] >= targets[key]["train"]:
            continue
        target = dict(targets[key])
        if key in old_keys:
            target.update(val=counts[key]["val"], test=counts[key]["test"])
        first_views = sorted(source_rows(root, key), key=rank)
        extra_views = sorted(
            source_rows(root, key, alternatives=True),
            key=lambda r: (r["view_number"], rank(r)),
        )
        if key in args.single_view_eval:
            # Prefer sole-view observations for the *additional* held-out groups
            # in a scarce class, without using predictions or inspecting pixels.
            multiple = {(r["source"], r["observation_id"]) for r in extra_views}
            first_views.sort(
                key=lambda r: (r["source"], r["observation_id"]) in multiple
            )
        for r in chain(first_views, extra_views):
            if all(counts[key][s] >= target[s] for s in splits):
                break
            source = r["source"]
            if (
                r["training_label"] != key
                or not r["source_media_qc"]["species_eligible"]
                or r["photo_license"] not in {"cc-by", "cc0", "cc-by-nc"}
                or not r["attribution"]
            ):
                raise ValueError(
                    f"Invalid media identity, rights or QC for {key}: {r['photo_id']}"
                )
            if source == "inaturalist" and r["quality_grade"] != "research":
                raise ValueError("Unverified iNaturalist label")
            observation = observations.get((source, r["observation_id"]))
            extra = r.get("alternate_within_observation", False)
            if r["photo_id"] in ids or (observation and not extra):
                reasons[key]["already_recorded"] += 1
                continue
            if extra and (
                not observation
                or observation[:2] != (key, "train")
                or any(counts[key][s] < target[s] for s in ("val", "test"))
            ):
                reasons[key]["extra_view_without_train_only_anchor"] += 1
                continue
            if r["source_sha256"] in shas or near.matches(int(r["source_phash"], 16)):
                reasons[key]["identical_or_near_source"] += 1
                continue
            anchors = set().union(*(group_by_owner[o] for o in owners(r)))
            if extra:
                anchors.add(("train", observation[2]))
                r["primary_photo_id"] = observation[3]
            if len(anchors) > 1:
                reasons[key]["conflicting_known_groups"] += 1
                continue
            if anchors:
                split, group = anchors.pop()
                if counts[key][split] >= target[split]:
                    reasons[key]["anchored_split_full"] += 1
                    continue
            else:
                # Reserve independent evaluation observations before filling training.
                held = [s for s in ("val", "test") if counts[key][s] < target[s]]
                split = (
                    min(held, key=lambda s: counts[key][s] / target[s])
                    if held
                    else "train"
                )
                group = r["source_sha256"]
            r.update(
                class_index=class_index,
                split=split,
                group_id=group,
                label_basis=r.get("label_basis", "source_community_qc"),
            )
            register(r)
            keep(r)

    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    missing = {
        key: {
            s: targets[key][s] - counts[key][s]
            for s in splits
            if counts[key][s] < targets[key][s]
            and not (args.keep_legacy_eval and key in old_keys and s != "train")
        }
        for key in index
        if not (lineage and key in old_keys)
    }
    report = {
        "roster": args.roster.relative_to(REPO).as_posix(),
        **({"base_crops": lineage} if lineage else {}),
        "requested": defaults,
        "training_review": {
            "exclusions": sorted(seen_exclusions),
            "ledger_sha256": digest(args.exclude_training.read_bytes())
            if args.exclude_training
            else None,
        },
        "evaluation_target_exceptions": {
            k: t for k, t in targets.items() if t != defaults
        },
        "prefer_single_view_evaluation": args.single_view_eval,
        "keep_all_legacy_evaluation": args.keep_legacy_eval,
        "counts": {k: dict(counts[k]) for k in index},
        "deficits": {k: v for k, v in missing.items() if v},
        "rejected": reasons,
        "images": len(accepted),
        "licenses": dict(Counter(r["photo_license"] for r in accepted)),
        "sources": dict(Counter(r["source"] for r in accepted)),
        "unique_training_observations": {
            key: len(
                {
                    (r["source"], r["observation_id"])
                    for r in accepted
                    if r["training_label"] == key and r["split"] == "train"
                }
            )
            for key in index
        },
        "additional_training_views": dict(
            Counter(r["training_label"] for r in accepted if r.get("primary_photo_id"))
        ),
    }
    if report["deficits"]:
        write_json(out.with_suffix(".progress.json"), report)
        raise SystemExit(f"Source deficit: {report['deficits']}")
    groups = defaultdict(set)
    grouped_by_split = defaultdict(lambda: defaultdict(set))
    observations_by_split = defaultdict(set)
    for r in accepted:
        groups[r["group_id"]].add(r["split"])
        grouped_by_split[r["training_label"]][r["split"]].add(r["group_id"])
        observations_by_split[(r["source"], r["observation_id"])].add(r["split"])
    if any(len(s) > 1 for s in observations_by_split.values()):
        raise ValueError("Source observation crosses a split")
    if any(len(s) != 1 for s in groups.values()) or len(
        {r["photo_id"] for r in accepted}
    ) != len(accepted):
        raise ValueError("Duplicate photo or cross-split group")
    rows = sorted(
        accepted, key=lambda r: (r["class_index"], splits.index(r["split"]), rank(r))
    )
    if out.exists():
        if read_rows(out) != rows:
            raise ValueError(f"Existing frozen cohort would change: {out}")
    else:
        write_rows(out, rows)
    report.update(
        groups=len(groups),
        manifest_sha256=digest(out.read_bytes()),
        independent_groups={
            key: {s: len(g) for s, g in split.items()}
            for key, split in grouped_by_split.items()
        },
    )
    write_json(out.with_suffix(".summary.json"), report)
    if out.with_suffix(".progress.json").exists():
        write_json(
            out.with_suffix(".progress.json"),
            {
                "state": "complete",
                "summary": out.with_suffix(".summary.json").name,
                "manifest_sha256": report["manifest_sha256"],
            },
        )
    print(out, len(rows), report["manifest_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, default=REPO / "configs/species-50.json")
    parser.add_argument(
        "--root", type=Path, default=REPO / "bird_baseline/expansion-50"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs=3, default=[1200, 90, 90])
    parser.add_argument("--keep-legacy-eval", action="store_true")
    parser.add_argument(
        "--held-out",
        action="append",
        nargs=2,
        default=[],
        metavar=("KEY", "COUNT"),
        help="Set both held-out counts for a scarce species.",
    )
    parser.add_argument(
        "--single-view-eval",
        nargs="*",
        default=[],
        help="Classes where added evaluation observations should prefer a single photo.",
    )
    parser.add_argument("--anchor", type=Path)
    parser.add_argument(
        "--base-crops",
        type=Path,
        help="Keep every previous crop, class index and split; apply counts only to appended classes.",
    )
    parser.add_argument(
        "--exclude-training",
        type=Path,
        help="Apply a hash-locked visual review ledger to the new training split.",
    )
    args = parser.parse_args()
    if min(args.counts) < 1:
        parser.error("All splits must be positive")
    if args.anchor and not args.anchor.is_file():
        parser.error("Requested anchor manifest does not exist")
    args.roster = args.roster.resolve()
    select(args)


if __name__ == "__main__":
    main()
