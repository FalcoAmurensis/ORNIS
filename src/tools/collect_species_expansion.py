"""Collect and technically validate additional iNaturalist classes in resumable passes."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire_baseline import REPO, TAXA, read_rows
from discover_expanded import source_photos, write_json, write_rows
from download_baseline_v2 import MediaClient, PermanentFailure, download
from expansion_crop_base import read_crop_base
from prepare_phase2_scale import config

from bird_data.core import writer
from bird_data.inat import INaturalist, Network


def resolve(api, species, root):
    path = root / "taxa" / f"{species['key']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    query = species["inat_query"]
    if path.exists():
        match = json.loads(path.read_bytes())
        if match["query"] != query:
            raise ValueError(f"Taxon query changed for {species['key']}: {query}")
        return match["id"]
    matches = [
        taxon
        for taxon in api.resolve_taxon(query)
        if taxon["is_active"]
        and taxon["iconic_taxon_name"] == "Aves"
        and taxon["rank"] in {"species", "subspecies"}
        and taxon["name"].casefold() == query.casefold()
    ]
    if len(matches) != 1:
        raise ValueError(f"No unique active exact taxon for {query}: {matches}")
    write_json(path, {"query": query, **matches[0]})
    return matches[0]["id"]


def fetch_class(root, api, cfg, client, pool, species, target, alternatives=False):
    key = species["key"]
    taxon = resolve(api, species, root)
    media_path = root / "media" / f"{key}.jsonl"
    discovery = root / "discovery" / f"{key}.jsonl"
    state_path = root / "discovery" / f"{key}.json"
    error_path = root / "media" / f"{key}-errors.jsonl"
    for path in (media_path, discovery):
        path.parent.mkdir(parents=True, exist_ok=True)
    accepted = read_rows(media_path)
    permanent = read_rows(error_path)
    done = {r["photo_id"] for r in accepted + permanent}
    candidates = read_rows(discovery)
    observations = {r["observation_id"] for r in candidates}
    state = json.loads(state_path.read_bytes()) if state_path.exists() else {}
    temporary = set()

    def fetch_one(row):
        try:
            return download(row, root, cfg, client), None
        except (OSError, ValueError) as exc:
            return None, {
                "photo_id": row["photo_id"],
                "reason": str(exc),
                "permanent": isinstance(exc, PermanentFailure),
            }

    def fetch_pending(pending):
        for start in range(0, len(pending), 96):
            need = target - len(accepted)
            if need <= 0:
                break
            batch = pending[start : start + min(96, need)]
            for row, error in pool.map(fetch_one, batch):
                if row:
                    accepted.append(row)
                    done.add(row["photo_id"])
                elif error["permanent"]:
                    permanent.append(error)
                    done.add(error["photo_id"])
                else:
                    temporary.add(error["photo_id"])
            write_rows(media_path, accepted)
            write_rows(error_path, permanent)

    def pending():
        seen = done | temporary
        return [r for r in candidates if r["photo_id"] not in seen]

    # Always consume an incompletely downloaded page before requesting more metadata.
    while len(accepted) < target and (batch := pending()):
        fetch_pending(batch)
    for region in ("world",) if alternatives else ("kr", "east-asia", "world"):
        if len(accepted) >= target:
            break
        previous = state.get(region, {})
        if previous.get("exhausted"):
            continue
        pages = source_photos(
            api,
            cfg,
            key,
            region,
            taxon,
            api.region(region),
            previous.get("cursor", 0),
            set(),
            observations,
            float("inf"),
            source_taxon=taxon,
        )
        for cursor, groups in pages:
            if alternatives:
                for photos in groups:
                    candidates.extend(
                        dict(photo, alternate_within_observation=True, view_number=i)
                        for i, photo in enumerate(photos[1:], start=2)
                    )
            else:
                candidates.extend(g[0] for g in groups)
            write_rows(discovery, candidates)
            state[region] = {"cursor": cursor, "exhausted": False}
            write_json(state_path, state)
            while len(accepted) < target and (batch := pending()):
                fetch_pending(batch)
            if len(accepted) >= target:
                break
        else:
            state.setdefault(region, {})["exhausted"] = True
            write_json(state_path, state)
    return len(accepted), len(permanent), len(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, default=REPO / "configs/species-50.json")
    parser.add_argument(
        "--root", type=Path, default=REPO / "bird_baseline/expansion-50"
    )
    parser.add_argument("--passes", nargs="+", type=int, default=[220, 1540])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--only", nargs="+", help="Process just these new roster keys.")
    parser.add_argument(
        "--base-crops",
        type=Path,
        help="Skip all species in this published crop cohort.",
    )
    parser.add_argument(
        "--alternatives",
        action="store_true",
        help="Collect additional licensed views for scarce classes in a separate directory.",
    )
    args = parser.parse_args()
    if min(args.passes) < 1 or args.workers < 1:
        parser.error("Pass sizes and workers must be positive")
    classes = json.loads(args.roster.read_bytes())["classes"]
    inherited = set(TAXA)
    if args.base_crops:
        base_rows, _ = read_crop_base(args.base_crops, classes)
        inherited = {r["training_label"] for r in base_rows}
        del base_rows
        if args.only and inherited.intersection(args.only):
            parser.error("--only contains an already inherited species")
    new = [
        c
        for c in classes
        if c["key"] not in inherited and (not args.only or c["key"] in args.only)
    ]
    if args.base_crops and not new and not args.only:
        print("Every roster class is already in the published base.")
        return
    if not new or (args.only and set(args.only) - {c["key"] for c in new}):
        parser.error("No such new roster class")
    cfg = config()  # Same photo-level rights and media QC as the B0 collection.
    api, client = INaturalist(cfg), MediaClient(cfg["http"])
    root = args.root.resolve()
    if args.alternatives:
        if not args.only:
            parser.error("Specify the scarce class keys with --only")
        root = root / "alternate-views"
    root.mkdir(parents=True, exist_ok=True)
    with writer(root), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for target in args.passes:
            errors = {}
            results = {}
            for species in new:
                started = time.monotonic()
                key = species["key"]
                try:
                    counts = fetch_class(
                        root, api, cfg, client, pool, species, target, args.alternatives
                    )
                    results[key] = dict(
                        zip(
                            ("accepted", "permanent_errors", "retryable_errors"),
                            counts,
                            strict=True,
                        )
                    )
                    print(
                        key,
                        target,
                        counts,
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
                except (Network, ValueError, OSError) as exc:
                    errors[key] = repr(exc)
                    print(key, "failed", repr(exc), flush=True)
            keys = [c["key"] for c in new]
            cohort = hashlib.sha256("\n".join(keys).encode()).hexdigest()[:12]
            write_json(
                root / f"collection-pass-{target}-{cohort}.json",
                {
                    "classes": keys,
                    "results": results,
                    "errors": errors,
                    "target": target,
                },
            )
            if errors:
                raise SystemExit(
                    f"{len(errors)} class errors; rerun this pass after recovery"
                )


if __name__ == "__main__":
    main()
