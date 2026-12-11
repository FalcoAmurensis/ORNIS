from __future__ import annotations

import csv
import hashlib
import os
import shutil
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .core import (
    Invalid,
    Verification,
    encode,
    file_hash,
    fingerprint,
    now,
    one,
    rows,
    safe,
    species,
    transaction,
)


@dataclass(frozen=True)
class Candidate:
    source: str
    external_id: str
    observation: str | None
    label: str
    species_id: int | None
    scene: str
    license: str
    author: str
    url: str
    domain: str
    region: str | None = None
    observed: str | None = None
    media: str = ""
    metadata: dict | None = None

    @property
    def pid(self):
        return fingerprint([self.source, self.external_id])


def allowed(cfg, source, license, author=""):
    options = cfg["license"]["local" if source == "local" else "photo"]
    return bool(license and license in options and (not license.startswith("cc-by") or author.strip()))


def blocked_source(db, c, detail):
    db.execute(
        "INSERT INTO rights_events(source,external_id,detail,created) VALUES(?,?,?,?)",
        (c.source, c.external_id, encode({"reason": detail, "candidate": asdict(c)}), now()),
    )
    p = db.execute("SELECT * FROM provenance WHERE id=? AND blocked=0", (c.pid,)).fetchone()
    if p:
        revision(
            db,
            p["asset"],
            p["species_id"],
            p["scene"],
            "needs_review",
            "rights policy",
            detail,
            None,
            "policy",
        )
    db.execute("UPDATE provenance SET blocked=1 WHERE id=?", (c.pid,))
    db.execute(
        "UPDATE datasets SET status='revoked',updated=? WHERE id IN "
        "(SELECT dataset FROM members WHERE provenance_id=?)",
        (now(), c.pid),
    )


def insert_source(db, c, aid, blocked=False):
    db.execute(
        "INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            c.pid,
            aid,
            c.source,
            c.external_id,
            c.observation,
            c.label,
            c.species_id,
            c.scene,
            c.license,
            c.author,
            c.url,
            c.observed,
            c.region,
            encode(c.metadata or {}),
            c.domain,
            now(),
            int(blocked),
        ),
    )


def metadata_only(db, c, reason, known_hash=None):
    with transaction(db):
        if (
            known_hash
            and db.execute("SELECT 1 FROM assets WHERE id=?", (known_hash,)).fetchone()
            and not db.execute("SELECT 1 FROM provenance WHERE id=?", (c.pid,)).fetchone()
        ):
            insert_source(db, c, known_hash)
            bind_observation(db, c, known_hash)
        blocked_source(db, c, reason)
    return {"status": "metadata_only", "external_id": c.external_id, "reason": reason}


def inspect_image(path, max_pixels):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path, formats=("PNG", "JPEG")) as im:
                w, h = im.size
                fmt = im.format
                if w * h > max_pixels or getattr(im, "n_frames", 1) != 1:
                    raise Invalid("oversize or animated image")
                im.verify()
            with Image.open(path) as im:
                im.load()
                gray = im.convert("L")
                tiny = np.array(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
                gray.thumbnail((768, 768))
                sample = np.asarray(gray, dtype=float)
    except (
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
    ) as exc:
        raise Invalid(f"invalid image: {exc}") from exc
    # Lowest-frequency 8x8 DCT coefficients of a 32x32 luminance thumbnail.
    basis = np.cos(np.pi / 32 * (np.arange(32) + 0.5) * np.arange(8)[:, None])
    basis[0] /= np.sqrt(2)
    freq = (basis @ tiny @ basis.T).ravel()
    bits = np.packbits(freq > np.median(freq[1:])).tobytes().hex()
    lap = (
        sample[1:-1, :-2]
        + sample[1:-1, 2:]
        + sample[:-2, 1:-1]
        + sample[2:, 1:-1]
        - 4 * sample[1:-1, 1:-1]
    )
    return fmt, w, h, bits, float(lap.var()) if lap.size else 0.0, float(sample.mean() / 255)


def quality(asset, cfg):
    q = cfg["quality"]
    flags = []
    if min(asset["width"], asset["height"]) < q["min_side"]:
        flags.append("low_resolution")
    if asset["blur"] < q["min_blur"]:
        flags.append("blur")
    if not q["min_exposure"] <= asset["exposure"] <= q["max_exposure"]:
        flags.append("exposure")
    return {
        "flags": flags,
        "species_eligible": not flags,
        "presence_eligible": "exposure" not in flags,
        "policy_version": q["version"],
    }


@contextmanager
def staged(root, stream, cfg):
    limit = cfg["http"]["max_bytes"]
    stage = safe(root, "staging")
    if shutil.disk_usage(stage).free < limit:
        raise Invalid("insufficient free disk space")
    fd, name = tempfile.mkstemp(prefix="asset-", dir=stage)
    path = Path(name)
    try:
        sha = hashlib.sha256()
        size = 0
        with os.fdopen(fd, "wb") as f:
            while chunk := stream.read(65536):
                size += len(chunk)
                if size > limit:
                    raise Invalid("asset exceeds configured byte limit")
                f.write(chunk)
                sha.update(chunk)
            f.flush()
            os.fsync(f.fileno())
        yield path, sha.hexdigest(), size, inspect_image(path, cfg["quality"]["max_pixels"])
    finally:
        path.unlink(missing_ok=True)


def join(db, a, b, reason):
    ga = one(db, "SELECT gid FROM groups WHERE asset=?", (a,))["gid"]
    gb = one(db, "SELECT gid FROM groups WHERE asset=?", (b,))["gid"]
    if a != b:
        db.execute("INSERT OR IGNORE INTO links VALUES(?,?,?,?)", (*sorted((a, b)), reason, now()))
    if ga != gb:
        db.execute("UPDATE groups SET gid=? WHERE gid=?", (min(ga, gb), max(ga, gb)))


def group_history(db, lineage):
    history = {}
    sql = """SELECT g.gid,m.split FROM members m JOIN groups g ON g.asset=m.asset
             JOIN datasets d ON d.id=m.dataset WHERE d.lineage=?
             UNION SELECT g.gid,h.split FROM holdouts h JOIN groups g ON g.asset=h.asset WHERE h.lineage=?"""
    for gid, split in db.execute(sql, (lineage, lineage)):
        history.setdefault(gid, set()).add(split)
    return history


def bind_observation(db, c, aid):
    if c.observation:
        db.execute("INSERT OR IGNORE INTO observations VALUES(?,?,?)", (c.source, c.observation, aid))
        for (peer,) in db.execute(
            "SELECT asset FROM observations WHERE source=? AND observation=?", (c.source, c.observation)
        ):
            join(db, aid, peer, "shared observation/session")


def compare(db, a, b, confirm, reason):
    if not reason.strip() or a == b:
        raise Invalid("two distinct assets and a reason required")
    a, b = sorted((a, b))
    with transaction(db):
        if confirm:
            join(db, a, b, reason)
        else:
            pair = one(db, "SELECT * FROM similar WHERE a=? AND b=?", (a, b))
            if pair["status"] == "confirmed":
                raise Invalid("confirmed grouping already exists")
        db.execute(
            "UPDATE similar SET status=? WHERE a=? AND b=?",
            ("confirmed" if confirm else "distinct", a, b),
        )
    conflicts = {}
    if confirm:
        gid = one(db, "SELECT gid FROM groups WHERE asset=?", (a,))["gid"]
        for (lineage,) in db.execute("SELECT lineage FROM datasets UNION SELECT lineage FROM holdouts"):
            splits = group_history(db, lineage).get(gid, set())
            if len(splits) > 1:
                conflicts[lineage] = sorted(splits)
    return {
        "assets": [a, b],
        "status": "confirmed" if confirm else "distinct",
        "split_conflicts": conflicts,
    }


def refresh_similar(db, aid, phash, threshold):
    db.execute(
        "DELETE FROM similar WHERE (a=? OR b=?) AND distance>? AND status='pending'",
        (aid, aid, threshold),
    )
    for other, other_hash in db.execute("SELECT id,phash FROM assets WHERE id<>?", (aid,)):
        distance = (int(phash, 16) ^ int(other_hash, 16)).bit_count()
        a, b = sorted((aid, other))
        if distance <= threshold:
            db.execute("INSERT OR IGNORE INTO similar(a,b,distance) VALUES(?,?,?)", (a, b, distance))


def revision(db, asset, sid, scene, status, reviewer, reason, pid, origin):
    parent = db.execute("SELECT annotation FROM heads WHERE asset=?", (asset,)).fetchone()
    presence = {
        "bird": "bird",
        "mixed": "bird",
        "empty": "no_bird",
        "non_bird": "no_bird",
        "uncertain": "uncertain",
    }[scene]
    cur = db.execute(
        "INSERT INTO annotations(asset,parent,species_id,presence,scene,status,origin,reviewer,reason,"
        "provenance_id,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (
            asset,
            parent[0] if parent else None,
            sid,
            presence,
            scene,
            status,
            origin,
            reviewer,
            reason,
            pid,
            now(),
        ),
    )
    db.execute(
        "INSERT INTO heads VALUES(?,?) ON CONFLICT(asset) DO UPDATE SET annotation=excluded.annotation",
        (asset, cur.lastrowid),
    )
    return cur.lastrowid


def ingest(root, db, cfg, c, stream):
    if not allowed(cfg, c.source, c.license, c.author):
        return metadata_only(db, c, "photo rights or attribution")
    with staged(root, stream, cfg) as (tmp, aid, size, metrics):
        fmt, w, h, phash, blur, exp = metrics
        rel = f"raw/{aid[:2]}/{aid}.{'jpg' if fmt == 'JPEG' else 'png'}"
        dest = safe(root, rel)
        old = db.execute("SELECT * FROM provenance WHERE id=?", (c.pid,)).fetchone()
        if old and (old["asset"] != aid or old["license"] != c.license or old["label"] != c.label):
            return metadata_only(db, c, "external ID changed content, original label or rights")
        with transaction(db):
            new = not db.execute("SELECT 1 FROM assets WHERE id=?", (aid,)).fetchone()
            if dest.exists() and file_hash(dest) != aid:
                raise Verification(f"damaged raw object: {rel}")
            if not dest.exists():
                dest.parent.mkdir(mode=0o700, exist_ok=True)
                os.replace(tmp, dest)
            if new:
                db.execute(
                    "INSERT INTO assets VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (aid, rel, size, fmt, w, h, phash, blur, exp, now()),
                )
                db.execute("INSERT INTO groups VALUES(?,?)", (aid, aid))
                refresh_similar(db, aid, phash, cfg["quality"]["phash_distance"])
            bind_observation(db, c, aid)
            if old:
                return {
                    "asset": aid,
                    "status": "metadata_only" if old["blocked"] else "existing",
                    "provenance_id": c.pid,
                }
            others = rows(db, "SELECT * FROM provenance WHERE asset=?", (aid,))
            insert_source(db, c, aid)
            conflict = any(
                (p["species_id"], p["scene"], p["license"], p["label"])
                != (c.species_id, c.scene, c.license, c.label)
                for p in others
            )
            if new or conflict:
                revision(
                    db,
                    aid,
                    c.species_id,
                    c.scene,
                    "needs_review" if conflict else "pending",
                    c.source,
                    "conflicting provenance" if conflict else "source label",
                    None if conflict else c.pid,
                    "source",
                )
    return {"status": "stored" if new else "linked", "asset": aid, "provenance_id": c.pid}


def local_import(root, db, cfg, path, stable, scene, session, rights, author, origin, domain):
    path = Path(path).absolute()
    sid = species(db, stable)["id"] if stable else None
    scene = scene or ("bird" if sid else "uncertain")
    if sid and scene != "bird":
        raise Invalid("a species requires a bird scene")
    if path.is_symlink() or not path.exists():
        raise Invalid("missing or symlink import path")
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    records = []
    for file in files:
        if not file.is_file() or file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if file.resolve() != file or any(
            file.is_relative_to(root / folder) for folder in ("raw", "derived")
        ):
            raise Invalid("symlink or managed image pool is not a local input")
        rel = file.relative_to(path).as_posix() if path.is_dir() else file.name
        # The default identity distinguishes equal filenames in different input folders.
        namespace = origin or fingerprint(str(path if path.is_dir() else path.parent))
        ext = fingerprint([namespace, session, rel])
        c = Candidate(
            "local",
            ext,
            session,
            stable or scene,
            sid,
            scene,
            rights,
            author,
            origin or f"local:{rel}",
            domain,
            metadata={"filename": rel, "rights_assertion": rights},
        )
        try:
            if not allowed(cfg, c.source, c.license, c.author):
                known = file_hash(file) if file.stat().st_size <= cfg["http"]["max_bytes"] else None
                records.append(metadata_only(db, c, "local rights not authorized", known))
                continue
            with file.open("rb") as f:
                records.append(ingest(root, db, cfg, c, f))
        except (Invalid, OSError) as exc:
            records.append({"file": rel, "status": "error", "error": str(exc)})
    if not records:
        raise Invalid("no JPEG/PNG inputs")
    return records


def review(db, cfg, asset, action, reason, reviewer, stable=None, scene=None, pid=None):
    if not reason.strip() or not reviewer.strip():
        raise Invalid("reviewer and reason required")
    a = one(db, "SELECT * FROM assets WHERE id=?", (asset,))
    old = one(
        db, "SELECT n.* FROM heads h JOIN annotations n ON n.id=h.annotation WHERE h.asset=?", (asset,)
    )
    sid = species(db, stable)["id"] if stable else old["species_id"]
    scene = scene or ("bird" if stable else old["scene"])
    if scene not in ("bird", "mixed", "non_bird", "empty", "uncertain") or (stable and scene != "bird"):
        raise Invalid("inconsistent scene/species")
    if scene != "bird" or stable == "":
        sid = None
    status = {
        "approve": "approved",
        "relabel": "approved",
        "reject": "rejected",
        "hold": "needs_review",
    }[action]
    pid = pid or old["provenance_id"]
    if pid:
        p = one(db, "SELECT * FROM provenance WHERE id=? AND asset=?", (pid, asset))
    if status == "approved":
        if not pid:
            raise Invalid("select an explicit provenance_id for conflicting sources")
        if p["blocked"] or not allowed(cfg, p["source"], p["license"], p["author"]):
            raise Invalid("ineligible provenance")
        if scene == "uncertain" or not quality(a, cfg)["presence_eligible"]:
            raise Invalid("uncertain presence or ineligible image")
    n = revision(db, asset, sid, scene, status, reviewer, reason, pid, "human_verified")
    if status == "approved" and sid is not None:
        db.execute(
            """INSERT OR IGNORE INTO holdouts(lineage,asset,split,reason,version,created)
                   SELECT h.lineage,?,'openset',h.reason,'species-reservation',? FROM holdout_species h
                   JOIN species s ON s.id=h.species_id WHERE s.id=? AND s.state!='active'""",
            (asset, now(), sid),
        )
    return {"asset": asset, "annotation_id": n, "status": status}


def review_list(db, cfg, status=None):
    query = """SELECT a.*,n.status,n.scene,n.species_id,n.reason,n.id AS annotation_id FROM assets a
               JOIN heads h ON h.asset=a.id JOIN annotations n ON n.id=h.annotation"""
    found = rows(
        db,
        query + (" WHERE n.status=?" if status else "") + " ORDER BY a.id",
        (status,) if status else (),
    )
    for a in found:
        a["quality"] = quality(a, cfg)
        a["sources"] = rows(db, "SELECT * FROM provenance WHERE asset=? ORDER BY id", (a["id"],))
        a["duplicates"] = rows(db, "SELECT * FROM similar WHERE a=? OR b=?", (a["id"], a["id"]))
    return found


def batch_review(db, cfg, path, reviewer):
    with open(path, encoding="utf-8-sig", newline="") as f, transaction(db):
        result = []
        for record in csv.DictReader(f):
            action = record["action"]
            if action not in {"approve", "relabel", "reject", "hold"}:
                raise Invalid("invalid review action")
            result.append(
                review(
                    db,
                    cfg,
                    record["asset"],
                    action,
                    record["reason"],
                    reviewer,
                    record.get("species") or None,
                    record.get("scene") or None,
                    record.get("provenance_id") or None,
                )
            )
    return result
