"""Collect a small, reproducible iNaturalist candidate set for visual review."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bird_data.core import file_hash, now
from bird_data.inat import HTTP, MEDIA, INaturalist, Network, media_url
from bird_data.pool import allowed

# Source concepts. For the Korean Japanese Tit concept, only Korean
# observations can enter the review queue even though the source taxon is wider.
TAXA = {
    "tree_sparrow": 13851,
    "brown_eared_bulbul": 144910,
    "japanese_tit": 339691,
    "oriental_magpie": 827401,
    "oriental_turtle_dove": 2927,
    "feral_pigeon": 122767,
    "daurian_redstart": 12993,
    "varied_tit": 518169,
    "marsh_tit": 144809,
    "azure_winged_magpie": 72785,
    "vinous_throated_parrotbill": 1505899,
    "long_tailed_tit": 7278,
    "large_billed_crow": 8026,
    "eurasian_nuthatch": 14824,
    "oriental_greenfinch": 145361,
    "coal_tit": 144823,
    "japanese_pygmy_woodpecker": 792952,
    "eurasian_jay": 8088,
    "brambling": 10069,
    "yellow_throated_bunting": 1720326,
    "warbling_white_eye": 980262,
}


def read_rows(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def photographer(attribution):
    # Keep the source attribution unmodified in a separate field.
    name = re.split(
        r", (?:some rights reserved|all rights reserved|no rights reserved)",
        attribution,
        flags=re.IGNORECASE,
    )[0]
    name = re.sub(r"^\s*(?:\(c\)|©)\s*", "", name, flags=re.IGNORECASE).strip()
    if re.fullmatch(
        r"(?:no|some|all) rights reserved(?:\s*\([^()]*\))?", name, re.IGNORECASE
    ):
        return ""
    return name


def discover(api, cfg, key, taxon, region, excluded, max_pages):
    preferred = {}
    query = {
        "taxon_id": taxon,
        "species_id": taxon,
        "licenses": cfg["license"]["photo"],
        "size": "medium",
    }
    for page, (candidates, _) in enumerate(
        api.iter_candidates(query, region, 0), start=1
    ):
        for item in candidates:
            oid = int(item.observation)
            if oid in excluded or oid in preferred:
                continue
            if not allowed(cfg, item.source, item.license, item.author):
                continue
            try:
                url = media_url(item.media, "medium")
            except ValueError:
                continue
            preferred[oid] = {
                "training_label": key,
                "photo_id": int(item.external_id),
                "observation_id": oid,
                "group_id": f"inat-observation-{oid}",
                "taxon_id": taxon,
                "observed_taxon_id": item.metadata["taxon_id"],
                "observed_taxon_name": item.label,
                "observed_on": item.observed,
                "region": region,
                "quality_grade": "research",
                "photo_license": item.license,
                "attribution": item.author,
                "photographer": photographer(item.author),
                "source_page": item.url,
                "photo_page": f"https://www.inaturalist.org/photos/{item.external_id}",
                "media_url": url,
                "source": "inaturalist",
                "review_status": "candidate",
                "metadata_checked_at": now(),
            }
        if page >= max_pages:
            break
    return list(preferred.values())


def diversity_order(pool, prior):
    authors = Counter(row["photographer"] for row in prior)
    dates = Counter(row["observed_on"] for row in prior)
    order = []
    pool = sorted(
        pool,
        key=lambda r: hashlib.sha256(f"42:{r['observation_id']}".encode()).digest(),
    )
    while pool:
        index = min(
            range(len(pool)),
            key=lambda i: (
                authors[pool[i]["photographer"]],
                dates[pool[i]["observed_on"]],
            ),
        )
        row = pool.pop(index)
        authors[row["photographer"]] += 1
        dates[row["observed_on"]] += 1
        order.append(row)
    return order


def download_image(config, url):
    http = HTTP(config)

    def download():
        with http.open(url, MEDIA) as stream:
            raw = stream.read(config["max_bytes"] + 1)
            if len(raw) > config["max_bytes"]:
                raise ValueError("image exceeds transfer limit")
            return raw

    return http.retry(download)


def fetch(root, cfg, row):
    directory = root / "photos" / row["training_label"]
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("jpg", "png"):
        path = directory / f"{row['photo_id']}.{extension}"
        if path.is_file():
            raw = path.read_bytes()
            break
    else:
        raw = download_image(cfg["http"], row["media_url"])
    with Image.open(io.BytesIO(raw)) as image:
        if (
            image.format not in {"JPEG", "PNG"}
            or min(image.size) < 96
            or image.width * image.height > cfg["quality"]["max_pixels"]
        ):
            raise ValueError(
                f"unusable source dimensions or format: {image.format} {image.size}"
            )
        image.load()
        width, height = image.size
        extension = "jpg" if image.format == "JPEG" else "png"
    path = directory / f"{row['photo_id']}.{extension}"
    if not path.exists():
        temp = path.with_suffix(".part")
        temp.write_bytes(raw)
        os.replace(temp, path)
    return dict(
        row,
        relative_path=path.relative_to(root).as_posix(),
        width=width,
        height=height,
        sha256=hashlib.sha256(raw).hexdigest(),
        byte_size=len(raw),
    )


def collect(args):
    root = args.root.resolve()
    data = root / "dataset"
    cfg = tomllib.loads((REPO / "src/bird_data/defaults.toml").read_text(encoding="utf-8"))
    api = INaturalist(cfg)
    keys = [
        r["key"]
        for r in json.loads((REPO / "src/bird_data/seed.json").read_text(encoding="utf-8"))
    ]
    if set(keys) != set(TAXA):
        raise ValueError(
            "review the baseline mapping against the current 21 seed species"
        )
    by_key = {k: read_rows(data / "by_species" / f"{k}.jsonl") for k in keys}
    seen_obs, seen_hash = set(), set()
    for rows in by_key.values():
        for row in rows:
            if file_hash(root / row["relative_path"]) != row["sha256"]:
                raise ValueError(f"changed image: {row['relative_path']}")
            if row["observation_id"] in seen_obs or row["sha256"] in seen_hash:
                raise ValueError("duplicate group or content in saved candidates")
            seen_obs.add(row["observation_id"])
            seen_hash.add(row["sha256"])

    pending = {k for k in args.species or keys if len(by_key[k]) < args.target}
    aggregate = data / "candidates.jsonl"
    recorded = [row for k in keys for row in by_key[k]]
    if not pending and aggregate.exists() and read_rows(aggregate) == recorded:
        print(
            f"Verified {len(recorded)} existing candidates; requested target already met"
        )
        return

    def require_unpublished():
        if (data / "manifest.jsonl").exists():
            raise SystemExit(
                "dataset version already published; use a new --root for changes"
            )

    require_unpublished()

    def publish(key):
        require_unpublished()
        write_rows(data / "by_species" / f"{key}.jsonl", by_key[key])
        write_rows(aggregate, [r for k in keys for r in by_key[k]])

    with ThreadPoolExecutor(max_workers=4) as executor:
        for key in keys:
            if args.species and key not in args.species:
                continue
            saved = by_key[key]
            if len(saved) >= args.target:
                continue
            regions = ("kr",) if key == "japanese_tit" else ("kr", "east-asia")
            for region in regions:
                pool = discover(
                    api,
                    cfg,
                    key,
                    TAXA[key],
                    region,
                    seen_obs,
                    max_pages=4 if region == "kr" else 2,
                )
                pool = diversity_order(pool, saved)
                while pool and len(saved) < args.target:
                    size = min(8, args.target - len(saved))
                    batch, pool = pool[:size], pool[size:]
                    futures = [executor.submit(fetch, root, cfg, row) for row in batch]
                    for item, future in zip(batch, futures):
                        try:
                            result = future.result()
                        except (
                            Network,
                            OSError,
                            ValueError,
                            Image.DecompressionBombError,
                        ) as error:
                            print(
                                key,
                                item["photo_id"],
                                type(error).__name__,
                                str(error),
                                flush=True,
                            )
                            continue
                        if (
                            result["sha256"] in seen_hash
                            or result["observation_id"] in seen_obs
                        ):
                            continue
                        seen_hash.add(result["sha256"])
                        seen_obs.add(result["observation_id"])
                        saved.append(result)
                if len(saved) >= args.target:
                    break
            publish(key)
            print(
                f"{key} {len(saved)}/{args.target}: {dict(Counter(r['region'] for r in saved))}",
                flush=True,
            )
    if not pending:
        write_rows(aggregate, recorded)
    short = {
        k: len(by_key[k]) for k in args.species or keys if len(by_key[k]) < args.target
    }
    if short:
        raise SystemExit(f"Candidate shortfalls: {short}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "bird_baseline/v1")
    parser.add_argument("--target", type=int, default=24)
    parser.add_argument("--species", nargs="+", choices=TAXA)
    arguments = parser.parse_args()
    if arguments.target < 1:
        parser.error("--target must be positive")
    collect(arguments)
