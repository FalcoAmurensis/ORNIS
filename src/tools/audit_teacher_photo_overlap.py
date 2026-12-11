"""Cross-check project photo IDs against selected columns of the published ToL catalogue."""

import json
import re
import struct
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CAT = ROOT / "bird_baseline/v2/research/capacity_treeoflife"
sys.path.insert(0, str(CAT))
from count_catalog import (
    BASE,
    FOLDER,
    NAMES,
    REVISION,
    ColumnReader,
    get_range,
    overlaps,
)

OUTPUT = ROOT / "bird_baseline/experiments/teacher-comparison/overlap.json"
RANGES = {"eol": (16, 24), "gbif": (150, 300)}
PHOTO_ID = re.compile(r"(?:^|/)photos/(\d+)(?:[./]|$)")


def scan(file, source, target_ids, species):
    url = f"{BASE}/resolve/{REVISION}/{file['path']}"
    size = file["size"]
    tail = get_range(url, size - 65536, size - 1)
    n = struct.unpack("<I", tail[-8:-4])[0]
    if tail[-4:] != b"PAR1" or n + 8 > len(tail):
        raise ValueError(f"Unexpected footer {file['path']}")
    meta = pq.read_metadata(pa.BufferReader(b"PAR1" + tail[-n - 8 :]))
    cols = {k: i for i, k in enumerate(meta.schema.names)}
    reader = pq.ParquetFile(ColumnReader(url, size), metadata=meta, pre_buffer=False)
    counts = Counter()
    identified = Counter()
    matches = []
    groups_read = 0
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        filters = {
            "source_dataset": {source},
            "kingdom": {"Animalia"},
            "phylum": {"Chordata"},
            "class": {"Aves"},
            "genus": {s.split()[0] for s in NAMES},
            "scientific_name": NAMES,
        }
        if not all(overlaps(group, cols, k, vals) for k, vals in filters.items()):
            continue
        names = reader.read_row_group(
            i, columns=["scientific_name"], use_threads=False
        ).column(0)
        mask = pc.is_in(names, value_set=species)
        indices = pc.indices_nonzero(mask).to_pylist()
        if not indices:
            continue
        groups_read += 1
        taxa = names.filter(mask).to_pylist()
        counts.update(taxa)
        urls = (
            reader.read_row_group(i, columns=["identifier"], use_threads=False)
            .column(0)
            .filter(mask)
        )
        for index, name, raw_url in zip(indices, taxa, urls.to_pylist(), strict=True):
            if not raw_url or "inaturalist" not in raw_url.lower():
                continue
            source_url = urlsplit(raw_url)
            host = (source_url.hostname or "").lower()
            if not (
                host == "inaturalist.org"
                or host.endswith(".inaturalist.org")
                or host == "inaturalist-open-data.s3.amazonaws.com"
            ):
                continue
            match = PHOTO_ID.search(source_url.path)
            if not match:
                continue
            pid = int(match[1])
            identified[name] += 1
            if pid in target_ids:
                matches.append(
                    {
                        "photo_id": pid,
                        "catalog_taxon": name,
                        "source": source,
                        "shard": file["path"],
                        "row_group": i,
                        "index_within_row_group": index,
                        "url": raw_url,
                    }
                )
    return counts, identified, matches, groups_read


def main():
    prior = json.loads((CAT / "label_counts.json").read_bytes())
    api = BASE.replace("/datasets/", "/api/datasets/")
    with urlopen(f"{api}/tree/{REVISION}/{FOLDER}?limit=1000", timeout=30) as response:
        files = json.load(response)
    pred_root = ROOT / "bird_baseline/experiments/bioclip-2.5-huge-teacher"
    preds = {
        r["photo_id"]: r
        for r in json.loads((pred_root / "predictions.json").read_bytes())
    }
    manifest = ROOT / "bird_baseline/v2/dataset/manifest.jsonl"
    dates = {
        r["photo_id"]: r["observed_on"]
        for l in manifest.read_bytes().splitlines()
        if (r := json.loads(l))["split"] == "test"
    }
    if preds.keys() != dates.keys() or len(preds) != 1903 or len(files) != 666:
        raise ValueError("Unexpected test membership or shard index")
    species = pa.array(sorted(NAMES))
    matches, groups_read = [], 0
    totals, known_ids = {s: Counter() for s in RANGES}, {s: Counter() for s in RANGES}
    with ThreadPoolExecutor(max_workers=14) as pool:
        jobs = {
            pool.submit(scan, files[i], source, set(preds), species): (source, i)
            for source, (left, right) in RANGES.items()
            for i in range(left, right + 1)
        }
        for completed, job in enumerate(as_completed(jobs), 1):
            source, _shard = jobs[job]
            counts, known, hits, groups = job.result()
            matches.extend(hits)
            totals[source].update(counts)
            known_ids[source].update(known)
            groups_read += groups
            if (
                completed % 15 == 0
                or (hits and len(matches) == len(hits))
                or completed == len(jobs)
            ):
                print(
                    f"Scanned {completed}/{len(jobs)} shards; {len({r['photo_id'] for r in matches})} unique photo IDs matched",
                    flush=True,
                )
    if totals != {s: Counter(v) for s, v in prior["counts_by_source"].items()}:
        raise ValueError(
            "Source/taxon counts differ from the previous pinned catalogue audit"
        )
    matches.sort(
        key=lambda r: (
            r["photo_id"],
            r["source"],
            r["shard"],
            r["row_group"],
            r["index_within_row_group"],
        )
    )
    hit = {r["photo_id"] for r in matches}

    def analyze(ids):
        records = [preds[i] for i in ids]
        return {
            "count": len(records),
            "teachers_offline_correct": {
                m: sum(r[k] == r["true_label"] for r in records)
                for m, k in (
                    ("BioCLIP 2.5", "teacher_offline"),
                    ("Phase 3", "phase3_offline"),
                    ("BioCLIP v1", "v1_offline"),
                )
            },
            "class_counts": dict(Counter(r["true_label"] for r in records)),
        }

    post = {i for i, d in dates.items() if d >= "2026-02-11"}
    data = {
        "catalog_url": BASE,
        "revision": REVISION,
        "source_catalog_revision": prior["catalog_revision"],
        "config": FOLDER,
        "shard_brackets_inclusive": RANGES,
        "taxon_synonyms": NAMES,
        "shards_read": len(jobs),
        "matching_row_groups": groups_read,
        "named_rows": totals,
        "inat_photo_id_rows": known_ids,
        "match_rule": "Exact integer iNaturalist photo ID parsed locally from an iNaturalist image URL; catalog ID matching is independent of the project's true species.",
        "scope": "EOL and GBIF row groups in the published taxonomic brackets, filtered to listed names. An unresolved URL, a different source, a taxon outside the list or a re-upload can conceal matches. This catalog is shared between public 2 and 2.5 embeddings. BioCLIP 2.5 training additionally used 19M images and content filtering; membership in its final batches is unverified.",
        "test": analyze(set(preds)),
        "matched": analyze(hit),
        "not_matched_in_checked_rows": analyze(set(preds) - hit),
        "post_release_observed_from_2026-02-11": analyze(post),
        "post_release_matched": analyze(post & hit),
        "pre_release_unmatched": analyze(set(preds) - hit - post),
        "match_rows": matches,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
