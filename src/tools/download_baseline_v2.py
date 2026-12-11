"""Download rights-eligible source photos and publish resumable technical-QC manifests."""

import argparse
import hashlib
import http.client
import json
import socket
import ssl
import sys
import threading
import time
import tomllib
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from ipaddress import ip_address
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from bird_data.core import now, writer
from bird_data.inat import MEDIA, media_url, retry_seconds, validated_url
from bird_data.pool import allowed, inspect_image, quality


def load_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def publish_stage(stage, path):
    # A Windows reader can briefly hold the destination without FILE_SHARE_DELETE.
    for attempt in range(7):
        try:
            stage.replace(path)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.1 * (attempt + 1))


def replace_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(".jsonl.tmp")
    with stage.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            print(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=stream
            )
    publish_stage(stage, path)


def write_status(path, doc):
    stage = path.with_suffix(".json.tmp")
    stage.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    publish_stage(stage, path)


class PermanentFailure(ValueError):
    pass


class MediaClient:
    """Reuse TLS sessions for the official image hosts. Metadata uses a separate rate-limited client."""

    def __init__(self, limits):
        self.limits = limits
        self.local = threading.local()
        self.context = ssl.create_default_context()
        self.verified_hosts = set()
        self.lock = threading.Lock()
        self.cooldown = 0.0

    def get(self, url, photo_id):
        parts = validated_url(media_url(url, "medium"), MEDIA)
        if not parts.path.startswith(f"/photos/{int(photo_id)}/") or parts.query:
            raise PermanentFailure("photo ID or canonical media URL mismatch")
        host = parts.hostname
        with self.lock:
            if host not in self.verified_hosts:
                addrs = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
                if not addrs or any(not ip_address(a[4][0]).is_global for a in addrs):
                    raise PermanentFailure("invalid public image host")
                self.verified_hosts.add(host)
        if not hasattr(self.local, "connections"):
            self.local.connections = {}
        pool = self.local.connections
        for attempt in range(self.limits["attempts"] + 1):
            delay = self.cooldown - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            conn = pool.get(host)
            if conn is None:
                conn = http.client.HTTPSConnection(
                    host, timeout=self.limits["timeout"], context=self.context
                )
                pool[host] = conn
            try:
                conn.request(
                    "GET",
                    parts.path,
                    headers={"User-Agent": "bird-data-engine/0.1 image-dataset"},
                )
                with conn.getresponse() as resp:
                    if resp.status != 200:
                        if resp.status in (429, 500, 502, 503, 504):
                            pause = retry_seconds(resp.getheader("Retry-After")) or min(
                                8, 2**attempt
                            )
                            with self.lock:
                                self.cooldown = max(
                                    self.cooldown, time.monotonic() + pause
                                )
                            raise OSError(f"transient HTTP {resp.status}")
                        raise PermanentFailure(f"HTTP {resp.status}")
                    data = resp.read(self.limits["max_bytes"] + 1)
                    if len(data) > self.limits["max_bytes"]:
                        raise PermanentFailure("file exceeds HTTP byte limit")
                    expected = resp.getheader("Content-Length")
                    if expected is not None and int(expected) != len(data):
                        raise OSError("incomplete transfer")
                    return data
            except (OSError, http.client.HTTPException):
                conn.close()
                pool.pop(host, None)
                if attempt >= self.limits["attempts"]:
                    raise
                time.sleep(min(4, 2**attempt))
            except Exception:
                conn.close()
                pool.pop(host, None)
                raise


def download(row, root, cfg, client):
    key = row["training_label"]
    pid = int(row["photo_id"])
    if not allowed(cfg, "inaturalist", row["photo_license"], row["attribution"]):
        raise PermanentFailure("photo rights or attribution")
    if (
        row.get("quality_grade") != "research"
        or row.get("source", "inaturalist") != "inaturalist"
    ):
        raise PermanentFailure("not an iNaturalist research-grade observation")
    folder = root / "photos" / key
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ("jpg", "png"):
        image_file = folder / f"{pid}.{ext}"
        if image_file.is_file():
            break
    else:
        image_file = folder / f"{pid}.part"
        data = client.get(row["media_url"], pid)
        image_file.write_bytes(data)
    try:
        fmt, width, height, phash, blur, exposure = inspect_image(
            image_file, cfg["quality"]["max_pixels"]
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
            raise PermanentFailure("QC: " + ",".join(qc["flags"]))
        content = image_file.read_bytes()
        final = folder / f"{pid}.{'jpg' if fmt == 'JPEG' else 'png'}"
        if image_file != final:
            image_file.replace(final)
        return dict(
            row,
            **fields,
            sha256=hashlib.sha256(content).hexdigest(),
            byte_size=len(content),
            relative_path=final.relative_to(root).as_posix(),
            review_status="source_community_identified",
            media_qc=qc,
            media_checked_at=now(),
        )
    finally:
        if image_file.suffix == ".part":
            image_file.unlink(missing_ok=True)


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with writer(root):
        work(root, args)


def work(root, args):
    cfg = tomllib.loads(
        (PROJECT / "src/bird_data/defaults.toml").read_text(encoding="utf-8")
    )
    # The v2 private noncommercial run has a separate, explicitly authorized photo policy.
    cfg["license"]["photo"] = ["cc0", "cc-by", "cc-by-nc"]
    keys = [
        s["key"]
        for s in json.loads(
            (PROJECT / "src/bird_data/seed.json").read_text(encoding="utf-8")
        )
    ]
    source = root / "discovery"
    out = root / "media"
    rejected = root / "media_errors"
    out.mkdir(exist_ok=True, parents=True)
    rows = {key: load_rows(out / f"{key}.jsonl") for key in keys}
    failures = {key: load_rows(rejected / f"{key}.jsonl") for key in keys}
    v1 = load_rows(PROJECT / "bird_baseline/v1/dataset/candidates.jsonl")
    originals = {int(r["observation_id"]) for r in v1}
    unique_sha = {r["sha256"] for batch in rows.values() for r in batch}
    unique_sha.update(r["sha256"] for r in v1)
    known = {int(r["photo_id"]) for batch in rows.values() for r in batch}
    known.update(int(r["photo_id"]) for r in v1)
    for key in keys:
        # Early v2 runs discarded extra pictures of a visit. The dataset now groups such
        # pictures before splitting, so a distinct photo from a scarce taxon is eligible.
        failures[key] = [
            r
            for r in failures[key]
            if not r["retryable"] and r["reason"] != "duplicate content or observation"
        ]
        known.update(int(r["photo_id"]) for r in failures[key])
    client = MediaClient(cfg["http"])
    files_seen = {}
    pending = {key: deque() for key in keys}
    seen_queue = set(known)
    inflight = {}
    reserved = defaultdict(int)
    initial = sum(map(len, rows.values()))
    start = time.monotonic()
    published_at = start
    scanned_at = 0.0
    dirty = set()

    def publish(final=False):
        nonlocal published_at
        for key in dirty:
            replace_rows(out / f"{key}.jsonl", rows[key])
            replace_rows(rejected / f"{key}.jsonl", failures[key])
        dirty.clear()
        published_at = time.monotonic()
        counts = {key: len(batch) for key, batch in rows.items()}
        n = sum(counts.values())
        rate = (n - initial) / max(1, published_at - start)
        doc = {
            "updated_at": now(),
            "target": args.target,
            "counts": counts,
            "total": n,
            "failures": sum(map(len, failures.values())),
            "recent_run_rate_per_second": round(rate, 2),
            "workers": args.workers,
            "finished": final,
        }
        write_status(root / "media_progress.json", doc)
        print(
            f"{doc['updated_at']} | photos={n} failed={doc['failures']} rate={rate:.1f}/s active={len(inflight)}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while True:
            if time.monotonic() - scanned_at > 2:
                for key in keys:
                    path = source / f"{key}.jsonl"
                    if not path.is_file() or len(rows[key]) >= args.target:
                        continue
                    stamp = path.stat().st_mtime_ns
                    if files_seen.get(key) == stamp:
                        continue
                    for row in load_rows(path):
                        pid = int(row["photo_id"])
                        oid = int(row["observation_id"])
                        if row["training_label"] != key:
                            raise ValueError(f"wrong species metadata file: {path}")
                        if pid not in seen_queue and oid not in originals:
                            pending[key].append(row)
                            seen_queue.add(pid)
                    files_seen[key] = stamp
                scanned_at = time.monotonic()
            for key in keys:
                while (
                    pending[key]
                    and len(inflight) < args.workers * 2
                    and len(rows[key]) + reserved[key] < args.target
                ):
                    row = pending[key].popleft()
                    future = executor.submit(download, row, root, cfg, client)
                    inflight[future] = (key, row)
                    reserved[key] += 1
            if inflight:
                done, _ = wait(inflight, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    key, row = inflight.pop(future)
                    reserved[key] -= 1
                    try:
                        result = future.result()
                        if result["sha256"] in unique_sha:
                            raise PermanentFailure("duplicate content SHA-256")
                        unique_sha.add(result["sha256"])
                        rows[key].append(result)
                    except (OSError, http.client.HTTPException, ValueError) as exc:
                        failures[key].append(
                            {
                                "photo_id": row["photo_id"],
                                "observation_id": row["observation_id"],
                                "reason": str(exc),
                                "retryable": isinstance(
                                    exc, (OSError, http.client.HTTPException)
                                ),
                            }
                        )
                    dirty.add(key)
            elif (
                all(len(rows[k]) >= args.target for k in keys)
                or not args.watch
                or (source / "complete.json").exists()
            ):
                # Make a final pass if the discovery marker arrived between polling cycles.
                if (source / "complete.json").exists() and any(
                    (source / f"{k}.jsonl").exists()
                    and len(rows[k]) < args.target
                    and files_seen.get(k) != (source / f"{k}.jsonl").stat().st_mtime_ns
                    for k in keys
                ):
                    scanned_at = 0
                    continue
                break
            else:
                time.sleep(1)
            if time.monotonic() - published_at >= 10:
                publish()
    publish(final=True)


def verify(root):
    """Independently reread the published local bytes and validate the source ledger."""
    v1 = load_rows(PROJECT / "bird_baseline/v1/dataset/candidates.jsonl")
    prior_photo = {r["photo_id"] for r in v1}
    prior_sha = {r["sha256"] for r in v1}
    prior_observation = {r["observation_id"] for r in v1}
    photos, hashes, observations = set(), set(), set()
    issues = []
    classes = {}
    licenses, regions, rejection_reasons = Counter(), Counter(), Counter()
    no_named_photographer = Counter()
    total_bytes = 0
    seed = json.loads((PROJECT / "src/bird_data/seed.json").read_text(encoding="utf-8"))
    for species in seed:
        name = species["key"]
        rows = load_rows(root / "media" / f"{name}.jsonl")
        class_obs = {r["observation_id"] for r in rows}
        class_dates = sorted(r["observed_on"] for r in rows if r["observed_on"])
        credits = Counter(r["photographer"] for r in rows if r["photographer"])
        classes[name] = {
            "photos": len(rows),
            "observations": len(class_obs),
            "licenses": dict(Counter(r["photo_license"] for r in rows)),
            "discovery_regions": dict(Counter(r["region"] for r in rows)),
            "observation_date_range": [class_dates[0], class_dates[-1]]
            if class_dates
            else [],
            "named_photographers": len(credits),
            "largest_named_photographer_photo_count": max(credits.values(), default=0),
        }
        if not rows:
            issues.append({"species": name, "reason": "empty class"})
        observations.update(class_obs)
        for row in rows:
            pid, oid, sha = row["photo_id"], row["observation_id"], row["sha256"]
            if pid in photos or sha in hashes:
                issues.append(
                    {"photo_id": pid, "reason": "duplicate ID or SHA within v2"}
                )
            if pid in prior_photo or sha in prior_sha or oid in prior_observation:
                issues.append(
                    {"photo_id": pid, "reason": "overlap with frozen v1 candidate"}
                )
            licenses[row["photo_license"]] += 1
            regions[row["region"]] += 1
            if not row["photographer"]:
                no_named_photographer[row["photo_license"]] += 1
            photos.add(pid)
            hashes.add(sha)
            if not (
                row["training_label"] == name
                and row["group_id"] == f"inat-observation-{oid}"
                and row["source"] == "inaturalist"
                and row["photo_license"] in {"cc-by", "cc-by-nc", "cc0"}
                and row["attribution"]
                and (row["photographer"] or row["photo_license"] == "cc0")
                and row["photo_page"] == f"https://www.inaturalist.org/photos/{pid}"
                and row["source_page"]
                == f"https://www.inaturalist.org/observations/{oid}"
                and row["quality_grade"] == "research"
                and row["review_status"] == "source_community_identified"
                and row["media_qc"]["species_eligible"]
                and len(row["phash"]) == 16
            ):
                issues.append(
                    {"photo_id": pid, "reason": "metadata, attribution, or QC"}
                )
            if row["relative_path"] not in (
                f"photos/{name}/{pid}.jpg",
                f"photos/{name}/{pid}.png",
            ):
                issues.append({"photo_id": pid, "reason": "noncanonical file path"})
                continue
            try:
                data = (root / row["relative_path"]).read_bytes()
            except OSError as exc:
                issues.append({"photo_id": pid, "reason": str(exc)})
                continue
            total_bytes += len(data)
            if len(data) != row["byte_size"] or hashlib.sha256(data).hexdigest() != sha:
                issues.append({"photo_id": pid, "reason": "byte size or SHA mismatch"})
        failures = load_rows(root / "media_errors" / f"{name}.jsonl")
        for failure in failures:
            reason = failure["reason"]
            if reason.startswith("invalid image:"):
                reason = "invalid image"
            rejection_reasons[reason] += 1
    out = {
        "verified_at": now(),
        "scope": "Local v2 media manifests, SHA-256 against every referenced payload and v1 candidate exclusion",
        "photos": sum(c["photos"] for c in classes.values()),
        "distinct_observations": len(observations),
        "distinct_photo_ids": len(photos),
        "distinct_sha256": len(hashes),
        "bytes_verified": total_bytes,
        "licenses": dict(licenses),
        "photographer_name_absent_by_license": dict(no_named_photographer),
        "discovery_regions": dict(regions),
        "per_species": classes,
        "excluded_media_reasons": dict(rejection_reasons),
        "issues": issues,
    }
    write_status(root / "media_audit.json", out)
    print(
        f"{out['photos']} photos, {len(observations)} observations, {total_bytes} bytes, {len(issues)} issues"
    )
    return not issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / "bird_baseline/v2")
    parser.add_argument("--target", type=int, default=950)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read and audit all local media without networking",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 64 or args.target < 1:
        parser.error("workers must be in 1..64 and target must be positive")
    if args.verify:
        sys.exit(0 if verify(args.root.resolve()) else 1)
    run(args)
