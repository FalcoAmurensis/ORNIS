"""Make numbered review sheets, record visual judgments, then publish a grouped manifest."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from bird_data.core import digest, encode, file_hash, fingerprint, safe
from bird_data.dataset import SPLITS, assign
from bird_data.pool import inspect_image

SEED = json.loads((PROJECT / "src/bird_data/seed.json").read_text(encoding="utf-8"))
KEYS = [item["key"] for item in SEED]
RATIOS = (0.65, 0.15, 0.20)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    stage.replace(path)


def candidates(root, key):
    path = root / "dataset/by_species" / (key + ".jsonl")
    rows = [
        json.loads(s)
        for s in path.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if not rows or any(row["training_label"] != key for row in rows):
        raise ValueError(f"missing or mislabeled candidate batch: {key}")
    if len({row["photo_id"] for row in rows}) != len(rows):
        raise ValueError(f"repeated photo ID in {key}")
    return sorted(
        rows, key=lambda row: (int(row["observation_id"]), int(row["photo_id"]))
    )


def identity(rows):
    return [{"photo_id": r["photo_id"], "sha256": r["sha256"]} for r in rows]


def sheet(root, key):
    rows = candidates(root, key)
    folder = root / "dataset/sheets"
    folder.mkdir(parents=True, exist_ok=True)
    width, height, label = 300, 228, 29
    grid = Image.new(
        "RGB", (4 * width, math.ceil(len(rows) / 4) * (height + label)), "#252525"
    )
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=18)
    for n, row in enumerate(rows):
        x, y = (n % 4) * width, (n // 4) * (height + label)
        path = safe(root, row["relative_path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"image checksum changed: {path}")
        with Image.open(path) as im:
            preview = ImageOps.exif_transpose(im).convert("RGB")
            preview.thumbnail((width - 4, height), Image.Resampling.LANCZOS)
            grid.paste(
                preview,
                (x + (width - preview.width) // 2, y + (height - preview.height) // 2),
            )
        draw.text(
            (x + 6, y + height + 3), f"{n + 1:02d}   photo {row['photo_id']}", font=font
        )
    grid.save(folder / (key + ".jpg"), quality=90, subsampling=0)
    write_json(folder / (key + ".json"), identity(rows))
    print(f"{key}: {len(rows)} photographs")


def indexes(spec):
    numbers = []
    for token in spec.split(",") if spec else []:
        start, sep, end = token.partition("-")
        first = int(start)
        last = int(end) if sep else first
        if first < 1 or last < first:
            raise ValueError(f"invalid sheet range: {token}")
        numbers.extend(range(first, last + 1))
    return numbers


def review(root, args):
    rows = candidates(root, args.key)
    index = json.loads(
        (root / "dataset/sheets" / (args.key + ".json")).read_text(encoding="utf-8")
    )
    if index != identity(rows):
        raise ValueError("candidate list no longer matches reviewed sheet")
    decisions = {}
    entries = [
        (args.approve, "approved", "검수 화면에서 공급원 라벨과 일치하는 조류를 확인함")
    ]
    entries += [(spec, "hold", reason) for spec, reason in args.hold]
    for spec, verdict, reason in entries:
        if not reason.strip():
            raise ValueError("missing review reason")
        for n in indexes(spec):
            if n in decisions:
                raise ValueError(f"multiple decisions for sheet item {n}")
            decisions[n] = (verdict, reason)
    if set(decisions) != set(range(1, len(rows) + 1)):
        raise ValueError("record exactly one decision for every item on the sheet")
    result = [
        dict(item, sheet_index=n, decision=decisions[n][0], reason=decisions[n][1])
        for n, item in enumerate(index, 1)
    ]
    document = {
        "training_label": args.key,
        "reviewer": args.reviewer,
        "method": "AI-assisted visual inspection",
        "items": result,
    }
    path = root / "dataset/reviews" / (args.key + ".json")
    if (root / "dataset/manifest.jsonl").exists() and (
        not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != document
    ):
        raise ValueError("decision would change a published version")
    write_json(path, document)
    print(args.key, dict(Counter(item["decision"] for item in result)))


def leakage_groups(root, rows):
    # Union all evidence transitively: one photographer-day can link multiple observations or taxa.
    parents = {r["sha256"]: r["sha256"] for r in rows}

    def component(node):
        while node != parents[node]:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def join(a, b):
        a, b = component(a), component(b)
        parents[max(a, b)] = min(a, b)

    first = {}
    phashes = {}
    for row in rows:
        aid = row["sha256"]
        path = safe(root, row["relative_path"])
        if file_hash(path) != aid:
            raise ValueError(f"image checksum changed: {path}")
        obs = str(row["observation_id"])
        owner = str(row.get("photographer") or "").casefold().strip()
        day = (row.get("observed_on") or "")[:10]
        keys = [("observation", obs)]
        if owner and day:
            keys.append(("photographer_day", owner, day))
        for key in keys:
            join(aid, first.setdefault(key, aid))
        phash = int(inspect_image(path, 32000000)[3], 16)
        for other, prev in phashes.items():
            if (phash ^ prev).bit_count() <= 4:
                join(aid, other)
        phashes[aid] = phash
    groups = defaultdict(list)
    for row in rows:
        groups[component(row["sha256"])].append(row)
    return groups


def choose_splits(groups):
    labels = {
        gid: {r["training_label"] for r in members} for gid, members in groups.items()
    }
    totals = Counter(key for keys in labels.values() for key in keys)
    missing = [key for key in KEYS if totals[key] < 3]
    if missing:
        raise ValueError(
            f"at least three independent groups per class are required: {missing}"
        )
    minimum = {
        key: {
            "train": 1,
            "val": 2 if totals[key] >= 5 else 1,
            "test": 2 if totals[key] >= 5 else 1,
        }
        for key in KEYS
    }
    for seed in range(42, 142):
        assignment = assign(groups, {}, RATIOS, seed)
        supports = {key: Counter() for key in KEYS}
        for gid, split in assignment.items():
            for key in labels[gid]:
                supports[key][split] += 1
        # Tiny classes can round to one evaluation group. Move whole groups while keeping
        # every other class in the group above its own minimum in the donor split.
        while True:
            needed = {
                (key, split)
                for key in KEYS
                for split in SPLITS
                if supports[key][split] < minimum[key][split]
            }
            if not needed:
                return assignment, supports, seed
            moves = []
            for gid, src in assignment.items():
                keys = labels[gid]
                if any(supports[key][src] <= minimum[key][src] for key in keys):
                    continue
                for dst in SPLITS:
                    gain = sum((key, dst) in needed for key in keys)
                    if gain:
                        moves.append((-gain, len(groups[gid]), gid, src, dst))
            if not moves:
                break
            _, _, gid, src, dst = min(moves)
            assignment[gid] = dst
            for key in labels[gid]:
                supports[key][src] -= 1
                supports[key][dst] += 1
    raise ValueError(
        f"cannot satisfy per-class coverage with the observed leakage groups: {supports}"
    )


def finalize(root):
    folder = root / "dataset"
    approved = []
    review_counts = {}
    source_index = {}
    seen_ids = set()
    for number, key in enumerate(KEYS):
        rows = candidates(root, key)
        source_index[key] = fingerprint(rows)
        record = json.loads(
            (folder / "reviews" / (key + ".json")).read_text(encoding="utf-8")
        )
        if record["training_label"] != key or identity(rows) != identity(
            record["items"]
        ):
            raise ValueError(f"changed review inputs: {key}")
        review_counts[key] = dict(Counter(item["decision"] for item in record["items"]))
        for row, item in zip(rows, record["items"], strict=True):
            if item["decision"] == "hold":
                continue
            if item["decision"] != "approved" or not item["reason"].strip():
                raise ValueError(f"invalid review decision: {item}")
            if (
                row["photo_license"] not in ("cc0", "cc-by")
                or not row["source_page"]
                or not row["attribution"]
            ):
                raise ValueError(f"incomplete photo rights: {row['photo_id']}")
            if row["photo_id"] in seen_ids:
                raise ValueError(f"multiple approved uses of photo {row['photo_id']}")
            seen_ids.add(row["photo_id"])
            approved.append(
                dict(
                    row,
                    class_index=number,
                    reviewed_by=record["reviewer"],
                    source_review_status=row.get("review_status"),
                    review_status="approved",
                    review_decision="approved",
                    review_reason=item["reason"],
                )
            )
    # Conflicting labels for identical bytes need another visual decision before publishing.
    unique = {}
    duplicate_bytes = []
    for row in approved:
        old = unique.setdefault(row["sha256"], row)
        if old is not row:
            if old["training_label"] != row["training_label"]:
                raise ValueError(
                    f"conflicting labels for identical bytes: {row['sha256']}"
                )
            duplicate_bytes.append(row["photo_id"])
    # Include grouped aliases in the graph to preserve source-side linkage even when exact bytes repeat.
    all_groups = leakage_groups(root, approved)
    groups = {
        gid: [r for r in items if unique[r["sha256"]] is r]
        for gid, items in all_groups.items()
    }
    assignment, supports, seed = choose_splits(groups)
    rows = []
    counts = {key: Counter() for key in KEYS}
    for gid, members in groups.items():
        for r in members:
            split = assignment[gid]
            counts[r["training_label"]][split] += 1
            rows.append(
                dict(r, group_id=gid, observation_group=r["group_id"], split=split)
            )
    rows.sort(key=lambda r: (r["class_index"], r["photo_id"]))
    content = "".join(encode(r) + "\n" for r in rows).encode("utf-8")
    path = folder / "manifest.jsonl"
    if path.exists() and path.read_bytes() != content:
        raise ValueError(
            "manifest differs from frozen output; select a new version directory"
        )
    stats = {
        "class_order": KEYS,
        "source_batch_fingerprints": source_index,
        "reviews": review_counts,
        "exact_duplicate_photos_excluded": duplicate_bytes,
        "split_seed": seed,
        "split_ratios": dict(zip(SPLITS, RATIOS, strict=True)),
        "split_counts": dict(Counter(r["split"] for r in rows)),
        "class_split_counts": counts,
        "class_split_group_counts": supports,
        "group_policy": "Transitive observation ID, SHA-256, photographer + day, and 64-bit pHash distance <= 4",
        "independent_groups": len(groups),
        "members": len(rows),
        "manifest_sha256": digest(content),
    }
    write_json(folder / "split_stats.json", stats)
    stage = path.with_suffix(".jsonl.tmp")
    stage.write_bytes(content)
    stage.replace(path)
    print(
        f"{len(rows)} approved photos, {len(groups)} groups, {stats['split_counts']}, sha256={digest(content)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / "bird_baseline/v1")
    commands = parser.add_subparsers(dest="command", required=True)
    sheets = commands.add_parser("sheets")
    sheets.add_argument("keys", nargs="*")
    record = commands.add_parser("review")
    record.add_argument("key", choices=KEYS)
    record.add_argument(
        "--approve", default="", help="explicit sheet indexes, e.g. 1-6,9,11-20"
    )
    record.add_argument(
        "--hold", nargs=2, action="append", default=[], metavar=("INDEXES", "REASON")
    )
    record.add_argument("--reviewer", default="Codex")
    commands.add_parser("finalize")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "sheets":
        for key in args.keys or KEYS:
            if key not in KEYS:
                parser.error(f"unknown class: {key}")
            sheet(root, key)
    elif args.command == "review":
        review(root, args)
    else:
        finalize(root)


if __name__ == "__main__":
    main()
