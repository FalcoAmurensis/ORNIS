"""Stream the eligible iNaturalist metadata used by the 21-species expansion."""

import argparse
import json
import os
import sys
import tempfile
import time
import tomllib
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

from acquire_baseline import REPO, TAXA, photographer, read_rows

sys.path.insert(0, str(REPO))
from bird_data.core import Invalid, now
from bird_data.inat import INaturalist, Network, media_url
from bird_data.pool import allowed

SCARCE = ("yellow_throated_bunting", "vinous_throated_parrotbill")
PRIORITY = (
    *SCARCE,
    "japanese_pygmy_woodpecker",
    "oriental_magpie",
    "varied_tit",
    "japanese_tit",
)


def scopes(api, key):
    if key == "japanese_tit":
        # eBird's minor group covers Korea and the Japanese main islands. Exclude
        # central / southern Ryukyu groups; never use species-level global results.
        return [
            ("kr", api.region("kr"), TAXA[key]),
            (
                "jp-main-islands",
                {
                    "place_id": 6737,
                    "swlat": 31.0,
                    "swlng": 129.0,
                    "nelat": 46.0,
                    "nelng": 146.0,
                },
                TAXA[key],
            ),
            ("minor-subspecies", {}, 1583985),
        ]
    return [(r, api.region(r), TAXA[key]) for r in ("kr", "east-asia", "world")]


def v2_observations(api, params):
    url = "https://api.inaturalist.org/v2/observations?" + urlencode(params)

    def fetch():
        with api.http.open(url, {"api.inaturalist.org"}) as response:
            body = response.read(8 * 1024 * 1024 + 1)
        if len(body) > 8 * 1024 * 1024:
            raise Network("metadata page too large")
        data = json.loads(body)
        if not isinstance(data.get("results"), list):
            raise Network("malformed observation response")
        return data["results"]

    return api.http.retry(fetch)


def source_photos(
    api,
    cfg,
    key,
    region,
    taxon,
    query,
    cursor,
    exclusion,
    already,
    target,
    *,
    source_taxon=None,
):
    per_page = 200
    while True:
        params = {
            **query,
            "taxon_id": taxon,
            "photo_license": ",".join(cfg["license"]["photo"]),
            "photos": "true",
            "quality_grade": "research",
            "order_by": "id",
            "order": "asc",
            "id_above": cursor,
            "per_page": per_page,
            "fields": "id,observed_on,quality_grade,taxon.id,taxon.name,taxon.ancestor_ids,"
            "photos.id,photos.url,photos.license_code,photos.attribution"
            + (",user.login" if source_taxon is not None else ""),
        }
        try:
            page = v2_observations(api, params)
        except Network as exc:
            if "metadata page too large" in str(exc) and per_page > 10:
                per_page //= 2
                continue
            raise
        if not page:
            break
        batch = []
        checked = now()
        for ob in page:
            oid = ob["id"]
            if oid <= cursor:
                raise ValueError(f"nonadvancing observation cursor {cursor}/{oid}")
            cursor = oid
            if oid in exclusion or oid in already:
                continue
            if ob.get("quality_grade") != "research":
                continue
            label = ob.get("taxon") or {}
            if label.get("id") != taxon and taxon not in (
                label.get("ancestor_ids") or []
            ):
                continue
            photos = []
            for photo in ob["photos"]:
                license_code = (photo.get("license_code") or "").lower()
                rights = photo.get("attribution") or ""
                if not allowed(cfg, "inaturalist", license_code, rights):
                    continue
                try:
                    media = media_url(photo["url"], "medium")
                except (Invalid, ValueError, KeyError):
                    continue
                pid = photo["id"]
                photos.append(
                    {
                        "training_label": key,
                        "photo_id": pid,
                        "observation_id": oid,
                        "group_id": f"inat-observation-{oid}",
                        "taxon_id": TAXA[key] if source_taxon is None else source_taxon,
                        "query_taxon_id": taxon,
                        "observed_taxon_id": label["id"],
                        "observed_taxon_name": label["name"],
                        "observed_on": ob.get("observed_on"),
                        "region": region,
                        "photo_license": license_code,
                        "attribution": rights,
                        "photographer": photographer(rights),
                        "source": "inaturalist",
                        "source_page": f"https://www.inaturalist.org/observations/{oid}",
                        "photo_page": f"https://www.inaturalist.org/photos/{pid}",
                        "media_url": media,
                        "quality_grade": "research",
                        "review_status": "candidate",
                        "metadata_checked_at": checked,
                        **(
                            {"observer_login": (ob.get("user") or {}).get("login")}
                            if source_taxon is not None
                            else {}
                        ),
                    }
                )
            if photos:
                batch.append(photos)
                already.add(oid)
        yield cursor, batch
        if len(page) < per_page or len(already) >= target:
            break


def atomic_text(path, lines):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as handle:
        tmp = Path(handle.name)
        handle.writelines(lines)
    try:
        for attempt in range(80):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 79:
                    raise
                time.sleep(min(0.03 * (attempt + 1), 0.4))
    finally:
        tmp.unlink(missing_ok=True)


def write_rows(path, rows):
    atomic_text(path, (json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def write_json(path, value):
    atomic_text(path, [json.dumps(value, ensure_ascii=False, indent=2) + "\n"])


def audit(args):
    output = args.root / "discovery"
    old = read_rows(REPO / "bird_baseline/v1/dataset/candidates.jsonl")
    frozen_ids = {r["observation_id"] for r in old}
    all_photos = Counter()
    observations = set()
    species = {}
    license_counts = Counter()
    region_counts = Counter()
    time_range = []
    for key in TAXA:
        rows = read_rows(output / f"{key}.jsonl")
        obs = {r["observation_id"] for r in rows}
        authors = Counter(r["photographer"] for r in rows if r["photographer"])
        licenses = Counter(r["photo_license"] for r in rows)
        regions = Counter(r["region"] for r in rows)
        dates = sorted(r["observed_on"] for r in rows if r["observed_on"])
        for r in rows:
            if (
                r["training_label"] != key
                or r["photo_license"] not in {"cc0", "cc-by", "cc-by-nc"}
                or r["quality_grade"] != "research"
                or not all(
                    r[x]
                    for x in ("attribution", "source_page", "photo_page", "media_url")
                )
            ):
                raise ValueError(f"Invalid discovery provenance: {r['photo_id']}")
        all_photos.update(r["photo_id"] for r in rows)
        observations.update(obs)
        license_counts.update(licenses)
        region_counts.update(regions)
        time_range.extend(r["metadata_checked_at"] for r in rows)
        species[key] = {
            "photos": len(rows),
            "observations": len(obs),
            "named_photographers": len(authors),
            "largest_named_photographer_photo_count": max(authors.values(), default=0),
            "photos_without_named_photographer": sum(
                not r["photographer"] for r in rows
            ),
            "query_regions": dict(regions),
            "photo_licenses": dict(licenses),
            "observed_date_range": [dates[0], dates[-1]] if dates else [],
            "source_taxon_names": dict(Counter(r["observed_taxon_name"] for r in rows)),
        }
    inventory = {
        "audited_at": now(),
        "source": "https://api.inaturalist.org/v2/observations",
        "stage": "candidate_discovery",
        "ordering": "CC0/BY by region, ascending observation ID, then scarce classes supplemented with CC BY-NC.",
        "photo_count": all_photos.total(),
        "unique_photo_ids": len(all_photos),
        "unique_observations": len(observations),
        "v1_observations_checked": len(frozen_ids),
        "v1_observation_overlap": len(frozen_ids & observations),
        "metadata_checked_utc": [min(time_range), max(time_range)]
        if time_range
        else [],
        "photo_licenses": dict(license_counts),
        "query_regions": dict(region_counts),
        "by_species": species,
        "east_asia_query_bounds": {"south": 18, "west": 73, "north": 54, "east": 146},
        "japanese_tit_query": {
            "taxon_id": TAXA["japanese_tit"],
            "korea": "South Korea country place",
            "japan": {
                "place_id": 6737,
                "south": 31,
                "west": 129,
                "north": 46,
                "east": 146,
            },
            "global_named_subspecies_only": 1583985,
            "range_reference": "https://science.ebird.org/en/use-ebird-data/the-ebird-taxonomy/2024-ebird-taxonomy-update",
        },
    }
    write_json(args.root / "discovery-state" / "candidate-audit.json", inventory)
    return inventory


def verify_japanese_range(args):
    """Check the public place and taxon again by ID; save aggregate evidence only."""
    cfg = tomllib.loads((REPO / "src/bird_data/defaults.toml").read_text(encoding="utf-8"))
    cfg["http"]["interval"] = 2
    api = INaturalist(cfg)
    rows = read_rows(args.root / "discovery/japanese_tit.jsonl")
    by_id = {r["observation_id"]: r for r in rows}
    if not by_id:
        raise ValueError("No Japanese Tit candidates")
    ids = list(by_id)
    verified = Counter()
    issues = {}
    for start in range(0, len(ids), 100):
        chunk = ids[start : start + 100]
        page = v2_observations(
            api,
            {
                "id": ",".join(map(str, chunk)),
                "per_page": len(chunk),
                "fields": "id,location,place_ids,taxon.id,taxon.name",
            },
        )
        if {ob["id"] for ob in page} != set(chunk):
            raise ValueError(
                f"Missing or unexpected observation in range audit batch {start}"
            )
        for ob in page:
            row = by_id[ob["id"]]
            region = row["region"]
            place_ids = ob.get("place_ids") or []
            if ob["taxon"]["id"] != row["observed_taxon_id"]:
                issues[ob["id"]] = "source taxon changed"
            elif region == "kr" and 6891 in place_ids:
                verified[region] += 1
            elif (
                region == "jp-main-islands" and 6737 in place_ids and ob.get("location")
            ):
                lat, lon = map(float, ob["location"].split(","))
                if 31 <= lat <= 46 and 129 <= lon <= 146:
                    verified[region] += 1
                else:
                    issues[ob["id"]] = "public point outside collection bounds"
            elif region == "minor-subspecies" and ob["taxon"]["id"] == 1583985:
                verified[region] += 1
            else:
                issues[ob["id"]] = "public country or locality unavailable/mismatched"
    write_json(
        args.root / "discovery-state/japanese-range-audit.json",
        {
            "checked_at": now(),
            "source": "https://api.inaturalist.org/v2/observations",
            "observations": len(by_id),
            "verified": dict(verified),
            "issues": issues,
            "source_taxon_names": dict(
                Counter(r["observed_taxon_name"] for r in by_id.values())
            ),
        },
    )
    if issues:
        raise SystemExit(
            f"Geographic or taxon exceptions in {len(issues)} observation(s)"
        )


def discover(args):
    output = args.root / "discovery"
    cache = args.root / "discovery-state"
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    cfg = tomllib.loads((REPO / "src/bird_data/defaults.toml").read_text(encoding="utf-8"))
    cfg["http"]["interval"] = 1.35
    api = INaturalist(cfg)
    old = read_rows(REPO / "bird_baseline/v1/dataset/candidates.jsonl")
    excluded = {r["observation_id"] for r in old}
    keys = args.species or list(dict.fromkeys((*PRIORITY, *TAXA)))
    for key in keys:
        state_path = cache / f"{key}.json"
        state = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else {}
        )
        if state.get("complete") and state.get("target") == args.target:
            continue
        # Cached pages include other licensed photos in each observation for
        # groups with too few distinct observations to meet the requested count.
        page_file = cache / f"{key}.jsonl"
        raws = read_rows(page_file)
        groups = {}
        for r in raws:
            groups.setdefault(r["observation_id"], {})[r["photo_id"]] = r
        seen = set(groups)
        output_file = output / f"{key}.jsonl"

        def publish(include_extra=False, groups=groups, output_file=output_file):
            selected = [
                dict(next(iter(g.values())), alternate_within_observation=False)
                for g in groups.values()
            ]
            used = {r["photo_id"] for r in selected}
            if include_extra and len(selected) < args.target:
                for level in range(
                    1, max((len(g) for g in groups.values()), default=1)
                ):
                    for g in groups.values():
                        items = list(g.values())
                        if len(items) > level and items[level]["photo_id"] not in used:
                            selected.append(
                                dict(items[level], alternate_within_observation=True)
                            )
                            used.add(items[level]["photo_id"])
                        if len(selected) >= args.target:
                            break
                    if len(selected) >= args.target:
                        break
            selected = selected[: args.target]
            write_rows(output_file, selected)
            return selected

        done = state.get("regions", {})
        for region, query, taxon in scopes(api, key):
            if len(groups) >= args.target:
                break
            if done.get(region, {}).get("complete"):
                continue
            cursor = done.get(region, {}).get("cursor", 0)
            start_cursor = cursor
            for cursor, batch in source_photos(
                api,
                cfg,
                key,
                region,
                taxon,
                query,
                start_cursor,
                excluded,
                seen,
                args.target,
            ):
                for group in batch:
                    groups[group[0]["observation_id"]] = {
                        r["photo_id"]: r for r in group
                    }
                write_rows(
                    page_file, [r for group in groups.values() for r in group.values()]
                )
                done[region] = {"cursor": cursor, "complete": False}
                write_json(state_path, {"target": args.target, "regions": done})
                selected = publish()
                print(key, region, len(selected), "observations", flush=True)
            done[region] = {"cursor": cursor, "complete": len(groups) < args.target}
            write_json(state_path, {"target": args.target, "regions": done})
        result = publish(True)
        write_json(
            state_path,
            {
                "target": args.target,
                "regions": done,
                "complete": True,
                "observations": len({r["observation_id"] for r in result}),
                "photos": len(result),
                "checked_at": now(),
            },
        )
        print(
            "FINISHED",
            key,
            len(result),
            "photos",
            len(groups),
            "observations",
            flush=True,
        )
    if not args.species:
        counts = {k: len(read_rows(output / f"{k}.jsonl")) for k in TAXA}
        write_json(
            cache / "inaturalist-complete.json",
            {"completed": True, "counts": counts, "checked_at": now()},
        )


def supplement(args):
    """Append CC BY-NC on consent, only to pools below the requested size."""
    output = args.root / "discovery"
    cache = args.root / "discovery-state"
    cfg = tomllib.loads((REPO / "src/bird_data/defaults.toml").read_text(encoding="utf-8"))
    cfg["license"]["photo"] = ["cc-by-nc"]
    # Up to 10 requests/minute in addition to the independent <=45/minute
    # CC0/BY discovery process. Both respect Retry-After.
    cfg["http"]["interval"] = 6
    api = INaturalist(cfg)
    old = read_rows(REPO / "bird_baseline/v1/dataset/candidates.jsonl")
    excluded = {r["observation_id"] for r in old}
    keys = args.species or list(dict.fromkeys((*PRIORITY, *TAXA)))
    for key in keys:
        state_path = cache / f"{key}.json"
        while not (
            state_path.exists()
            and json.loads(state_path.read_text(encoding="utf-8")).get("complete")
        ):
            time.sleep(2)
        pool_path = output / f"{key}.jsonl"
        source = read_rows(pool_path)
        indices = set()
        seen_photos = set()
        for r in source:
            r["alternate_within_observation"] = r["observation_id"] in indices
            indices.add(r["observation_id"])
            seen_photos.add(r["photo_id"])
        result = list(source)
        for region, query, taxon in scopes(api, key):
            if len(result) >= args.target:
                break
            for _, batch in source_photos(
                api, cfg, key, region, taxon, query, 0, excluded, indices, args.target
            ):
                for group in batch:
                    row = group[0]
                    if row["photo_id"] not in seen_photos and len(result) < args.target:
                        row["alternate_within_observation"] = False
                        result.append(row)
                        seen_photos.add(row["photo_id"])
                write_rows(pool_path, result)
                print("PRIVATE-NC", key, region, len(result), flush=True)
                if len(result) >= args.target:
                    break
        write_rows(pool_path, result)
        write_json(
            cache / (key + "-licensed.json"),
            {
                "complete": True,
                "photos": len(result),
                "target": args.target,
                "observation_count": len({r["observation_id"] for r in result}),
                "cc_by_nc_count": sum(r["photo_license"] == "cc-by-nc" for r in result),
                "checked_at": now(),
            },
        )
    if not args.species:
        counts = {k: len(read_rows(output / f"{k}.jsonl")) for k in TAXA}
        audit(args)
        write_json(
            output / "complete.json",
            {
                "completed": True,
                "counts": counts,
                "target": args.target,
                "photo_licenses": ["cc0", "cc-by", "cc-by-nc"],
                "checked_at": now(),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "bird_baseline/v2")
    parser.add_argument("--target", type=int, default=900)
    parser.add_argument("--species", nargs="+", choices=TAXA)
    parser.add_argument("--noncommercial-supplement", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--verify-japanese-range", action="store_true")
    args = parser.parse_args()
    if args.target < 1:
        parser.error("--target must be positive")
    if args.verify_japanese_range:
        verify_japanese_range(args)
    elif args.audit:
        audit(args)
    elif (args.root / "dataset" / "manifest.jsonl").exists():
        parser.error("Dataset is frozen. Use --audit or select a new --root.")
    elif args.noncommercial_supplement:
        supplement(args)
    else:
        discover(args)
