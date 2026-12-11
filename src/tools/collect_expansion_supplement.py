"""Supplement a species roster with attributed wild-bird photographs from other sources."""

import argparse
import hashlib
import html
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from acquire_baseline import REPO
from download_baseline_v2 import replace_rows, write_status
from prepare_phase2_scale import config

from bird_data.core import now
from bird_data.pool import inspect_image, quality

GBIF = "https://api.gbif.org/v1/"
GBIF_PROVIDERS = {
    "8a863029-f435-446a-821e-275f4f641165": ("observation_org", "Approved"),
    "b124e1e0-4755-430f-9eab-894f25a9b59c": (
        "norwegian_species_observations",
        "validated",
    ),
}
FORMATS = {"image/jpeg", "image/png"}
HOSTS = {
    "observation.org",
    "cdn.waarneming.nl",
    "waarneming.nl",
    "waarnemingen.be",
    "upload.wikimedia.org",
    "thumb.wikimedia.org",
    "live.staticflickr.com",
    "www.artsobservasjoner.no",
}
LOCAL_NAMES = {
    "Zoothera aurea": ("トラツグミ", "虎斑地鶇", "虎斑地鸫"),
    "Phylloscopus coronatus": ("センダイムシクイ", "冠羽柳鶯", "東方冕柳鶯", "冕柳莺"),
}


def fetch(url, limit=16_000_000):
    for attempt in range(4):
        request = Request(
            url, headers={"User-Agent": "BirdCam bird species dataset research/1.0"}
        )
        try:
            with urlopen(request, timeout=30) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Response exceeds byte limit")
                return data
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(min(60, int(exc.headers.get("Retry-After", "0")) or 2**attempt))


def query(endpoint, **params):
    return json.loads(fetch(endpoint + "?" + urlencode(params)))


def license_code(url):
    parts = urlsplit(url or "")
    if parts.hostname not in {"creativecommons.org", "www.creativecommons.org"}:
        return None
    match = re.fullmatch(
        r"/(licenses/by(?:-nc)?|publicdomain/zero)/[\d.]+(?:/deed(?:\.[\w-]+)?)?/?",
        parts.path,
    )
    if match:
        return {
            "licenses/by": "cc-by",
            "licenses/by-nc": "cc-by-nc",
            "publicdomain/zero": "cc0",
        }[match[1]]


def plain(value):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def gbif(species, audit):
    match = query(
        GBIF + "species/match",
        name=species["scientific"],
        kingdom="Animalia",
        **{"class": "Aves"},
    )
    if match.get("matchType") != "EXACT" or match.get("rank") != "SPECIES":
        raise ValueError(f"Non-exact GBIF match: {match}")
    key = match["speciesKey"]
    base = {
        "taxonKey": key,
        "basisOfRecord": "HUMAN_OBSERVATION",
        "mediaType": "StillImage",
        "occurrenceStatus": "PRESENT",
    }
    facets = query(
        GBIF + "occurrence/search", **base, limit=0, facet="datasetKey", facetLimit=100
    )
    audit["gbif_datasets"] = facets["facets"][0]["counts"]
    result = []
    for dataset in audit["gbif_datasets"]:
        if dataset["name"] not in GBIF_PROVIDERS:
            continue
        source, approval = GBIF_PROVIDERS[dataset["name"]]
        records = []
        for offset in range(0, dataset["count"], 300):
            page = query(
                GBIF + "occurrence/search",
                **base,
                datasetKey=dataset["name"],
                limit=300,
                offset=offset,
            )
            records.extend(page["results"])
            if page["endOfRecords"]:
                break
        for record in records:
            status = record.get("identificationVerificationStatus") or ""
            if record.get("speciesKey") != key or approval not in status:
                continue
            for asset in record.get("media", []):
                rights = asset.get("license")
                creator = asset.get("creator") or asset.get("rightsHolder")
                if not (
                    asset.get("type") == "StillImage"
                    and asset.get("format") in FORMATS
                    and license_code(rights)
                    and creator
                ):
                    continue
                record_url = (
                    record.get("references")
                    or f"https://www.gbif.org/occurrence/{record['key']}"
                )
                if record["occurrenceID"].startswith("https://"):
                    record_url = record["occurrenceID"]
                result.append(
                    {
                        "source": source,
                        "observation_id": record["occurrenceID"],
                        "source_page": record_url,
                        "photo_page": asset["identifier"],
                        "media_url": asset["identifier"],
                        "license_url": rights,
                        "photographer": creator,
                        "observed_on": record.get("eventDate", "")[:10],
                        "label_basis": status,
                        "provider_record": str(record["key"]),
                    }
                )
    return result


def commons(species, audit):
    category = "Category:" + species["scientific"]
    endpoint = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "generator": "categorymembers",
        "gcmtitle": category,
        "gcmtype": "file",
        "gcmlimit": 50,
        "prop": "imageinfo",
        "iiprop": "url|mime|extmetadata",
        "iiurlwidth": 960,
    }
    result = []
    while True:
        page = query(endpoint, **params)
        for item in page.get("query", {}).get("pages", []):
            info = item.get("imageinfo", [{}])[0]
            meta = {k: v["value"] for k, v in info.get("extmetadata", {}).items()}
            title = item["title"]
            desc = plain(meta.get("ImageDescription", ""))
            credit = plain(meta.get("Credit", ""))
            author = plain(meta.get("Artist", ""))
            date = re.search(
                r"\b(\d{4}-\d{2}-\d{2})\b", meta.get("DateTimeOriginal", "")
            )
            material = (title + " " + desc + " " + credit).lower()
            if info.get("mime") not in FORMATS or not date or not author:
                continue
            if not license_code(meta.get("LicenseUrl")) or credit.lower() != "own work":
                continue
            if re.search(
                r"inaturalist|taxiderm|specimen|illustration|mounted|map of|dead bird|skeleton|\beggs?\b",
                material,
            ):
                continue
            result.append(
                {
                    "source": "wikimedia",
                    "observation_id": f"commons-{item['pageid']}",
                    "source_page": info["descriptionurl"],
                    "photo_page": info["descriptionurl"],
                    "media_url": info.get("thumburl") or info["url"],
                    "license_url": meta["LicenseUrl"],
                    "photographer": author,
                    "observed_on": date[1],
                    "label_basis": category,
                    "provider_record": str(item["pageid"]),
                    "description": desc,
                }
            )
        if "continue" not in page:
            break
        params.update(page["continue"])
    audit["commons_exact_category"] = category
    return result


def flickr(species, audit):
    """Search Openverse and recheck each source photograph's licence and original capture day."""
    names = [
        species["scientific"],
        species["teacher_common"],
        species["ko"],
        *LOCAL_NAMES.get(species["scientific"], ()),
    ]
    seen = set()
    result = []
    hits = {}
    for name in names:
        params = {
            "q": f'"{name}"',
            "license": "by,by-nc,cc0",
            "source": "flickr",
            "page_size": 20,
        }
        endpoint = "https://api.openverse.org/v1/images/"
        page = query(endpoint, **params)
        hits[name] = page["result_count"]
        entries = list(page["results"])
        for number in range(2, page.get("page_count", 1) + 1):
            entries.extend(query(endpoint, **params, page=number)["results"])
        for entry in entries:
            url = entry["foreign_landing_url"]
            if url in seen or urlsplit(url).hostname != "www.flickr.com":
                continue
            seen.add(url)
            terms = [
                entry.get("title") or "",
                *(t["name"] for t in entry.get("tags") or []),
            ]

            def normalize(text):
                return "".join(c for c in text.casefold() if c.isalpha())

            if not any(
                normalize(n) in normalize(term) for n in names for term in terms
            ):
                continue
            material = " ".join(terms).casefold()
            if any(
                token in material
                for token in (
                    "specimen",
                    "inaturalist",
                    "mounted",
                    "illustration",
                    "taxiderm",
                )
            ):
                continue
            try:
                page_html = fetch(url).decode("utf-8")
            except HTTPError as exc:
                if exc.code in (403, 404, 410):
                    continue
                raise
            rights = re.search(
                r'"license"\s*:\s*"(https://creativecommons.org/[^"]+)"', page_html
            )
            date = re.search(r'"dateTaken"\s*:\s*"(\d{4}-\d{2}-\d{2})', page_html)
            if (
                not rights
                or not date
                or not license_code(rights[1])
                or not entry.get("creator")
            ):
                continue
            result.append(
                {
                    "source": "flickr",
                    "observation_id": "flickr-" + url.split("/")[-1],
                    "source_page": url,
                    "photo_page": url,
                    "media_url": entry["url"],
                    "license_url": rights[1],
                    "photographer": entry["creator"],
                    "observed_on": date[1],
                    "label_basis": f"Photographer title/tags: {entry['title']}",
                    "provider_record": entry["id"],
                    "description": entry["title"],
                }
            )
    audit["openverse_exact_phrase_flickr"] = hits
    return result


def flickr_direct(species, audit):
    """Find additional public photos, checking the structured rights on the original photo page."""
    names = [
        species["scientific"],
        species["teacher_common"],
        species["ko"],
        *LOCAL_NAMES.get(species["scientific"], ()),
    ]
    direct_ids = set()
    audit["searches"] = {}
    for name in names:
        url = "https://www.flickr.com/search/?" + urlencode(
            {"text": name, "license": "2,4,9,11,14", "page": 1}
        )
        body = fetch(url).decode("utf-8")
        hits = set(re.findall(r'"id":"(\d{10,13})"', body))
        direct_ids.update(hits)
        audit["searches"][name] = {"url": url, "first_page_ids": sorted(hits)}
        time.sleep(0.4)
    result = []
    normalized = ["".join(c for c in name.casefold() if c.isalpha()) for name in names]
    for photo_id in sorted(direct_ids):
        url = "https://www.flickr.com/photo.gne?" + urlencode({"id": photo_id})
        try:
            body = fetch(url).decode("utf-8")
        except HTTPError as exc:
            if exc.code in (403, 404, 410):
                continue
            raise
        graphs = []
        for script in re.findall(
            r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>',
            body,
            re.DOTALL | re.IGNORECASE,
        ):
            graphs.extend(json.loads(script).get("@graph", []))
        for item in graphs:
            if item.get("@type") != "ImageObject" or not license_code(
                item.get("license")
            ):
                continue
            photo_url = item.get("acquireLicensePage", "")
            if urlsplit(photo_url).path.rstrip("/").split("/")[-1] != photo_id:
                continue
            titles = [
                crumb["item"]["name"]
                for group in graphs
                if group.get("@type") == "BreadcrumbList"
                for crumb in group["itemListElement"]
                if crumb["item"].get("@id") == photo_url
            ]
            date = re.search(r'"dateTaken"\s*:\s*"(\d{4}-\d{2}-\d{2})', body)
            creator = item.get("creator", {}).get("name")
            if not date or not titles or not creator:
                continue
            title = titles[0]
            normal_title = "".join(c for c in title.casefold() if c.isalpha())
            if (
                not any(n in normal_title for n in normalized)
                or "inaturalist" in title.lower()
            ):
                continue
            result.append(
                {
                    "source": "flickr",
                    "observation_id": "flickr-" + photo_id,
                    "source_page": photo_url,
                    "photo_page": photo_url,
                    "media_url": item["contentUrl"],
                    "license_url": item["license"],
                    "photographer": creator,
                    "observed_on": date[1],
                    "label_basis": f"Photographer title: {title}",
                    "provider_record": photo_id,
                    "description": title,
                }
            )
        time.sleep(0.4)
    return result


def materialize(root, species, row, cfg):
    key = species["key"]
    parts = urlsplit(row["media_url"])
    if parts.scheme != "https" or parts.hostname not in HOSTS:
        raise ValueError("Unknown media host")
    pid = -int(
        hashlib.sha256((row["source"] + ":" + row["media_url"]).encode()).hexdigest()[
            :13
        ],
        16,
    )
    path = root / "external-photos" / key / f"{pid}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        path.read_bytes()
        if path.exists()
        else fetch(row["media_url"], cfg["http"]["max_bytes"])
    )
    temp = path.with_suffix(".part")
    try:
        temp.write_bytes(data)
        fmt, width, height, phash, blur, exposure = inspect_image(
            temp, cfg["quality"]["max_pixels"]
        )
        fields = {
            "width": width,
            "height": height,
            "phash": phash,
            "blur": blur,
            "exposure": exposure,
        }
        qc = quality(fields, cfg)
        if not qc["species_eligible"]:
            raise ValueError("Quality: " + ", ".join(qc["flags"]))
        path = path.with_suffix(".jpg" if fmt == "JPEG" else ".png")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    fields.update(
        sha256=hashlib.sha256(data).hexdigest(),
        byte_size=len(data),
        relative_path=path.relative_to(REPO).as_posix(),
        media_qc=qc,
    )
    code = license_code(row["license_url"])
    return dict(
        **row,
        **fields,
        **{"source_" + k: v for k, v in fields.items()},
        group_id=f"{row['source']}:{row['observation_id']}",
        training_label=key,
        photo_id=pid,
        photo_license=code,
        attribution=f"{row.get('source_photographer', row['photographer'])} ({row['license_url']})",
        review_status="source_identification",
        media_checked_at=now(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--only", nargs="+", required=True)
    p.add_argument(
        "--refresh",
        action="store_true",
        help="Recheck current photo metadata and rights",
    )
    p.add_argument(
        "--alternatives",
        action="store_true",
        help="Stage additional views from the same field event as a reviewed primary photo",
    )
    p.add_argument(
        "--publish-reviewed",
        action="store_true",
        help="Export current QC records approved in the per-class visual review",
    )
    args = p.parse_args()
    cfg = config()
    root = args.root.resolve()
    evidence = root / "external-candidates"
    evidence.mkdir(parents=True, exist_ok=True)
    classes = {sp["key"]: sp for sp in json.loads(args.roster.read_bytes())["classes"]}
    for key in args.only:
        species = classes[key]
        stem = key + ("-alternates" if args.alternatives else "")
        media_root = root / "alternate-views" if args.alternatives else root
        if args.publish_reviewed:
            review = json.loads((evidence / f"{stem}-review.json").read_bytes())
            approved = set(review["accepted_ids"])
            rows = [
                json.loads(line)
                for line in (evidence / f"{stem}-qc.jsonl").read_bytes().splitlines()
            ]
            if approved | set(map(int, review["excluded"])) != {
                r["photo_id"] for r in rows
            }:
                raise ValueError(
                    f"Visual review differs from the candidate list for {key}"
                )
            if approved.intersection(map(int, review["excluded"])):
                raise ValueError(f"Conflicting review for {key}")
            selected = [
                dict(row, review_status="bird_visible_source_identified")
                for row in rows
                if row["photo_id"] in approved
            ]
            replace_rows(media_root / "external-media" / f"{key}.jsonl", selected)
            print(key, "published", len(selected), flush=True)
            continue
        audit = {"checked_at": now(), "sources": {}}
        candidates = []
        for provider in (gbif, commons, flickr, flickr_direct):
            cache = evidence / f"{key}-{provider.__name__}.json"
            if cache.exists() and not args.refresh:
                state = json.loads(cache.read_bytes())
            else:
                details = {}
                rows = provider(species, details)
                state = {"query": details, "candidates": rows}
                write_status(cache, state)
            candidates.extend(state["candidates"])
            audit["sources"][provider.__name__] = len(state["candidates"])
        # Openverse stores the Flickr username while the original page uses the
        # display name. Reconcile aliases shared by the exact same published photo.
        author_by_flickr_id = {}
        aliases = {}
        for row in candidates:
            if row["source"] == "flickr":
                canonical = author_by_flickr_id.setdefault(
                    row["observation_id"], row["photographer"]
                )
                if canonical != row["photographer"]:
                    aliases[urlsplit(row["source_page"]).path.split("/")[2]] = canonical
        for row in candidates:
            if row["source"] == "flickr":
                row["source_photographer"] = row["photographer"]
                account = urlsplit(row["source_page"]).path.split("/")[2]
                row["photographer"] = aliases.get(account, row["photographer"])
        accepted = []
        rejects = []
        days, observations, hashes = set(), set(), set()
        primary_by_day = {}
        native_seen = set()
        view_numbers = Counter()
        if args.alternatives:
            primaries = [
                json.loads(line)
                for line in (root / "external-media" / f"{key}.jsonl")
                .read_bytes()
                .splitlines()
            ]
            primary_by_day = {
                (r["source"], r["photographer"], r["observed_on"]): r for r in primaries
            }
            hashes.update(r["sha256"] for r in primaries)
        for row in candidates:
            day = (row["photographer"].strip().casefold(), row["observed_on"])
            observation = (row["source"], row["observation_id"])
            if not row["observed_on"]:
                continue
            if args.alternatives:
                primary = primary_by_day.get(
                    (row["source"], row["photographer"], row["observed_on"])
                )
                if primary is None or primary["media_url"] == row["media_url"]:
                    continue
                if row["source"] == "flickr":
                    if (
                        row["observation_id"] == primary["observation_id"]
                        or observation in native_seen
                    ):
                        continue
                    if row.get("description") != primary.get("description"):
                        continue
                    relation = (
                        "same photographer, capture day and titled field location"
                    )
                    native_seen.add(observation)
                elif row["observation_id"] == primary["observation_id"]:
                    relation = "same provider observation"
                else:
                    continue
                row.update(
                    provider_photo_observation_id=row["observation_id"],
                    observation_id=primary["observation_id"],
                    alternate_within_observation=True,
                    primary_photo_id=primary["photo_id"],
                    event_link=relation,
                    view_number=view_numbers[primary["photo_id"]] + 2,
                )
            elif day in days or observation in observations:
                continue
            try:
                image = materialize(root, species, row, cfg)
            except (ValueError, OSError) as exc:
                rejects.append({"url": row["media_url"], "reason": str(exc)})
                continue
            if image["sha256"] in hashes:
                continue
            days.add(day)
            observations.add(observation)
            hashes.add(image["sha256"])
            if args.alternatives:
                view_numbers[image["primary_photo_id"]] += 1
            accepted.append(image)
        replace_rows(evidence / f"{stem}-qc.jsonl", accepted)
        audit["qc_photos"] = dict(Counter(r["source"] for r in accepted))
        audit["errors"] = rejects
        write_status(evidence / f"{stem}-audit.json", audit)
        print(key, audit["qc_photos"], len(rejects), flush=True)


if __name__ == "__main__":
    main()
