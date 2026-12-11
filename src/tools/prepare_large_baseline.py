"""Build v2 while retaining v1 memberships and an actual 500-photo train floor."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from prepare_baseline import KEYS, PROJECT, SPLITS, write_json

from bird_data.core import encode, file_hash, safe
from bird_data.pool import inspect_image

MIN_TRAIN = 500
FROZEN_MANIFEST = "1c155a07e5e4fac8494660d14408b7748c18a9669c1208064425e3218d0fa8a1"


def json_lines(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


class Components:
    def __init__(self, keys):
        self.parents = {key: key for key in keys}

    def root(self, key):
        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key

    def join(self, left, right):
        a, b = self.root(left), self.root(right)
        self.parents[max(a, b)] = min(a, b)


def grouping(rows):
    connected = Components([r["sha256"] for r in rows])
    near = Components([r["sha256"] for r in rows])
    first, bits = {}, {}
    buckets = defaultdict(list)
    for row in rows:
        sha = row["sha256"]
        keys = [("obs", str(row["observation_id"]))]
        owner = (row.get("photographer") or "").strip().casefold()
        date = (row.get("observed_on") or "")[:10]
        if owner and owner != "no rights reserved" and date:
            keys.append(("owner+day", owner, date))
        if row.get("v1_group"):
            keys.append(("frozen_group", row["v1_group"]))
        for key in keys:
            connected.join(sha, first.setdefault(key, sha))
        phash = int(row["phash"], 16)
        # Within Hamming distance four, at least one of five disjoint bands matches exactly.
        bands = [
            (start, (phash >> start) & ((1 << min(13, 64 - start)) - 1))
            for start in range(0, 64, 13)
        ]
        neighbors = {other for band in bands for other in buckets[band]}
        for other in neighbors:
            if (phash ^ bits[other]).bit_count() <= 4:
                near.join(sha, other)
                connected.join(sha, other)
        bits[sha] = phash
        for band in bands:
            buckets[band].append(sha)
    result = defaultdict(list)
    for row in rows:
        result[connected.root(row["sha256"])].append(row)
    return result, near


def load_candidates(root, v1):
    excluded = Counter()
    audits = {}
    audit_rows = json_lines(root / "dataset/visual_audit.jsonl")
    for audit in audit_rows:
        decision = audit["decision"]
        if decision not in {"approve", "approved", "hold", "reject", "rejected"}:
            raise ValueError(f"unsupported visual audit decision {decision}")
        pid = str(audit["photo_id"])
        if audits.setdefault(pid, decision) != decision:
            raise ValueError(f"conflicting visual audit decisions: {pid}")
    v1_rows = json_lines(v1 / "dataset/manifest.jsonl")
    if file_hash(v1 / "dataset/manifest.jsonl") != FROZEN_MANIFEST:
        raise ValueError("v1 reference manifest changed")
    seen_ids, v1_obs, seen_sha = set(), set(), set()
    approved_v1 = {r["sha256"] for r in v1_rows}
    held_hashes = set()
    for row in json_lines(v1 / "dataset/candidates.jsonl"):
        seen_ids.add(str(row["photo_id"]))
        v1_obs.add(str(row["observation_id"]))
        seen_sha.add(row["sha256"])
        if row["sha256"] not in approved_v1:
            held_hashes.add(
                int(inspect_image(safe(v1, row["relative_path"]), 32000000)[3], 16)
            )
    rows = []
    for row in v1_rows:
        source = safe(v1, row["relative_path"])
        if file_hash(source) != row["sha256"]:
            raise ValueError(f"damaged v1 photo {source}")
        rows.append(
            dict(
                row,
                phash=inspect_image(source, 32000000)[3],
                v1_split=row["split"],
                v1_group=row["group_id"],
                label_basis="v1_visual",
            )
        )
    media = {key: json_lines(root / "media" / f"{key}.jsonl") for key in KEYS}
    media_by_id = {
        str(r["photo_id"]): r for candidates in media.values() for r in candidates
    }
    for audit in audit_rows:
        source = media_by_id.get(str(audit["photo_id"]))
        if source is None or any(
            audit.get(field) and audit[field] != source[field]
            for field in ("sha256", "training_label")
        ):
            raise ValueError(
                f"visual audit does not match downloaded source: {audit['photo_id']}"
            )
    held_ids = {
        pid
        for pid, decision in audits.items()
        if decision in {"hold", "reject", "rejected"}
    }
    for candidates in media.values():
        for row in candidates:
            if str(row["photo_id"]) in held_ids:
                held_hashes.add(int(row["phash"], 16))
    for key, candidates in media.items():
        for row in candidates:
            pid, oid, sha = (
                str(row["photo_id"]),
                str(row["observation_id"]),
                row["sha256"],
            )
            if pid in seen_ids or oid in v1_obs or sha in seen_sha:
                excluded[
                    "duplicate_observation_id_photo_id_or_sha_including_v1_holds"
                ] += 1
                continue
            if pid in held_ids:
                excluded["visual_hold"] += 1
                continue
            if not row.get("media_qc", {}).get("species_eligible"):
                excluded["failed_species_media_qc"] += 1
                continue
            if (
                row.get("source") == "inaturalist"
                and row.get("quality_grade") != "research"
            ):
                excluded["missing_research_grade"] += 1
                continue
            if row.get("training_label") != key or row.get("photo_license") not in {
                "cc0",
                "cc-by",
                "cc-by-nc",
            }:
                raise ValueError(f"invalid label or rights: {pid}")
            if not row.get("source_page") or (
                row["photo_license"] != "cc0" and not row.get("attribution")
            ):
                raise ValueError(f"missing provenance: {pid}")
            if not row.get("phash") or len(row["phash"]) != 16:
                raise ValueError(f"missing media pHash: {pid}")
            phash = int(row["phash"], 16)
            if any((phash ^ held).bit_count() <= 4 for held in held_hashes):
                excluded["perceptually_equivalent_to_visual_hold"] += 1
                continue
            seen_ids.add(pid)
            seen_sha.add(sha)
            visually_approved = audits.get(pid) in {"approve", "approved"}
            rows.append(
                dict(
                    row,
                    label_basis="v2_visual"
                    if visually_approved
                    else "source_community_qc",
                )
            )
    return rows, excluded


def clean_groups(rows, excluded):
    groups, near = grouping(rows)
    duplicates = defaultdict(list)
    for row in rows:
        duplicates[near.root(row["sha256"])].append(row)
    omit = set()
    for similar in duplicates.values():
        if len(similar) < 2:
            continue
        new = [r for r in similar if not r.get("v1_split")]
        if (
            len(new) == len(similar)
            and len({r["training_label"] for r in similar}) == 1
        ):
            new.sort(key=lambda r: (r["label_basis"] != "v2_visual", r["sha256"]))
            new = new[1:]
        omit.update(r["sha256"] for r in new)
    excluded["new_near_duplicate_or_conflicting_label"] += len(omit)
    # Once enough independent observations survive, prefer one photo per observation.
    by_species = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["sha256"] not in omit:
            by_species[r["training_label"]][r["observation_id"]].append(r)
    for observations in by_species.values():
        if len(observations) < 625:
            continue
        for photos in observations.values():
            if len(photos) > 1:
                photos.sort(
                    key=lambda r: (
                        not r.get("v1_split"),
                        r["label_basis"] != "v2_visual",
                        str(r["photo_id"]),
                    )
                )
                extra = {r["sha256"] for r in photos[1:] if not r.get("v1_split")}
                excluded[
                    "extra_photo_of_observation_with_sufficient_independent_support"
                ] += len(extra)
                omit.update(extra)
    # A new duplicate or session may bridge formerly independent frozen splits. Remove
    # all new members of that component and preserve the original benchmark membership.
    for members in groups.values():
        frozen = {r["v1_split"] for r in members if r.get("v1_split")}
        if len(frozen) > 1:
            additions = {r["sha256"] for r in members if not r.get("v1_split")} - omit
            excluded["linked_incompatible_v1_splits"] += len(additions)
            omit.update(additions)
    if omit:
        groups, _ = grouping([r for r in rows if r["sha256"] not in omit])
    return groups


def assign_groups(groups):
    weights = {
        gid: Counter(r["training_label"] for r in members)
        for gid, members in groups.items()
    }
    counts = {split: Counter() for split in SPLITS}
    assignment = {}
    movable = []
    for gid, members in groups.items():
        pins = {r["v1_split"] for r in members if r.get("v1_split")}
        if len(pins) > 1:
            raise ValueError("contradictory v1 split after bridge exclusion")
        split = next(iter(pins)) if pins else "train"
        assignment[gid] = split
        counts[split].update(weights[gid])
        if not pins:
            movable.append(gid)
    total = sum(counts.values(), Counter())
    target = {
        k: max(0, min(round(total[k] * 0.10), (total[k] - MIN_TRAIN) // 2))
        for k in KEYS
    }
    movable.sort(key=lambda gid: hashlib.sha256(f"42:{gid}".encode()).digest())
    for gid in movable:
        weight = weights[gid]
        if any(counts["train"][k] - n < MIN_TRAIN for k, n in weight.items()):
            continue

        def improvement(split, weight=weight):
            return sum(
                2 * n * (target[k] - counts[split][k]) - n * n
                for k, n in weight.items()
            )

        best = max(("val", "test"), key=improvement)
        if improvement(best) > 0:
            counts["train"].subtract(weight)
            counts[best].update(weight)
            assignment[gid] = best
    return assignment, counts


def link_frozen(root, v1, row):
    src = safe(v1, row["relative_path"])
    path = safe(root, row["relative_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        shutil.copy2(src, path)
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"v1 mirror hash mismatch: {path}")


def build(root, v1, publish):
    rows, excluded = load_candidates(root, v1)
    groups = clean_groups(rows, excluded)
    assignment, counts = assign_groups(groups)
    short = {
        k: MIN_TRAIN - counts["train"][k]
        for k in KEYS
        if counts["train"][k] < MIN_TRAIN
    }
    result = {
        "required_unique_train_per_species": MIN_TRAIN,
        "counts": counts,
        "shortfalls": short,
        "excluded": excluded,
        "independent_groups": len(groups),
        "v1_manifest_sha256": file_hash(v1 / "dataset/manifest.jsonl"),
        "split_policy": "v1 groups pinned. Observation ID, photographer-day, SHA and 64-bit pHash <=4 protected. New near-duplicates removed; nominal 10% val/test subject to train floor.",
    }
    print(
        json.dumps(
            {
                "counts": {split: sum(v.values()) for split, v in counts.items()},
                "shortfalls": short,
                "excluded": excluded,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not publish or short:
        if not (root / "dataset/manifest.jsonl").exists():
            write_json(root / "dataset/readiness.json", result)
        if publish:
            raise ValueError("training minimum not met")
        return
    if not json_lines(root / "dataset/visual_audit.jsonl"):
        raise ValueError("no visual audit ledger")
    final = []
    for gid, members in groups.items():
        for row in members:
            if row.get("v1_split"):
                link_frozen(root, v1, row)
            final.append(
                dict(
                    row,
                    group_id=gid,
                    split=assignment[gid],
                    class_index=KEYS.index(row["training_label"]),
                )
            )
    final.sort(key=lambda r: (r["class_index"], r["sha256"]))
    content = "".join(encode(r) + "\n" for r in final).encode()
    dest = root / "dataset/manifest.jsonl"
    if dest.exists() and dest.read_bytes() != content:
        raise ValueError("immutable v2 snapshot differs, select a new version")
    by_license = {
        k: {
            s: Counter(
                r["photo_license"]
                for r in final
                if r["training_label"] == k and r["split"] == s
            )
            for s in SPLITS
        }
        for k in KEYS
    }
    noncommercial = [r for r in final if r["photo_license"] == "cc-by-nc"]
    credits = [
        {
            k: r.get(k)
            for k in (
                "photo_id",
                "observation_id",
                "training_label",
                "split",
                "source",
                "photo_license",
                "attribution",
                "source_page",
                "photo_page",
                "relative_path",
                "sha256",
            )
        }
        for r in noncommercial
    ]
    write_json(root / "dataset/noncommercial_attribution.json", credits)
    result.update(
        manifest_sha256=hashlib.sha256(content).hexdigest(),
        members=len(final),
        label_basis=Counter(r["label_basis"] for r in final),
        visual_audit_sha256=file_hash(root / "dataset/visual_audit.jsonl"),
        observations_by_species_and_split={
            k: {
                s: len(
                    {
                        r["observation_id"]
                        for r in final
                        if r["training_label"] == k and r["split"] == s
                    }
                )
                for s in SPLITS
            }
            for k in KEYS
        },
        regions_by_split={
            s: Counter(r.get("region", "unknown") for r in final if r["split"] == s)
            for s in SPLITS
        },
        label_basis_by_split={
            s: Counter(r["label_basis"] for r in final if r["split"] == s)
            for s in SPLITS
        },
        missing_photographer_or_date=sum(
            not r.get("observed_on")
            or (r.get("photographer") or "").strip().casefold()
            in {"", "no rights reserved"}
            for r in final
        ),
        license_by_species_and_split=by_license,
        private_noncommercial=bool(noncommercial),
    )
    write_json(root / "dataset/split_stats.json", result)
    write_json(root / "dataset/readiness.json", result)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(content)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / "bird_baseline/v2")
    parser.add_argument("--v1", type=Path, default=PROJECT / "bird_baseline/v1")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    build(args.root.resolve(), args.v1.resolve(), args.publish)
