from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tomllib
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

PACKAGE = Path(__file__).parent
AUX = ("other_bird", "empty", "non_bird")


class Invalid(ValueError):
    pass


class Incomplete(Invalid):
    pass


class Verification(Invalid):
    pass


def now():
    return datetime.now(UTC).isoformat()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return digest(encode(obj).encode())


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise Invalid(f"invalid identifier: {value!r}")
    return value


def safe(root, relative):
    p = Path(relative)
    if p.is_absolute() or PureWindowsPath(relative).drive or ".." in p.parts or "\\" in str(relative):
        raise Verification(f"unsafe relative path: {relative}")
    candidate = root / p
    if candidate.resolve() != candidate or not candidate.is_relative_to(root):
        raise Verification(f"path leaves workspace or traverses symlink: {relative}")
    return candidate


@contextmanager
def writer(root, init=False):
    if init:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir():
        raise Invalid("workspace missing; run init")
    with safe(root, ".writer.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Invalid("workspace is busy") from exc
        yield


@contextmanager
def transaction(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def rows(db, sql, args=()):
    return [dict(row) for row in db.execute(sql, args)]


def one(db, sql, args=()):
    row = db.execute(sql, args).fetchone()
    if row is None:
        raise Invalid("record not found: " + str(args))
    return dict(row)


def connect(root, init=False):
    path = safe(root, "registry.sqlite")
    if not init and not path.is_file():
        raise Invalid("run init first")
    db = sqlite3.connect(path, isolation_level=None, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version not in (1, 2) and not (version == 0 and init):
        db.close()
        raise Invalid(f"unsupported schema version {version}")
    try:
        for next_version in range(version + 1, 3):
            db.executescript(
                "BEGIN IMMEDIATE;\n"
                + (PACKAGE / f"{next_version:03}.sql").read_text("utf-8")
                + f"\nPRAGMA user_version={next_version}; COMMIT;"
            )
    except BaseException:
        db.close()
        raise
    if init:
        for directory in ("raw", "quarantine", "staging", "manifests", "reports", "logs"):
            safe(root, directory).mkdir(mode=0o700, exist_ok=True)
        policy = safe(root, "config.toml")
        if not policy.exists():
            policy.write_bytes((PACKAGE / "defaults.toml").read_bytes())
        with transaction(db):
            for s in json.loads((PACKAGE / "seed.json").read_text("utf-8")):
                db.execute(
                    "INSERT INTO species(stable_key,ko,scientific,state,created,updated) "
                    "VALUES(?,?,?,'active',?,?) ON CONFLICT(stable_key) DO NOTHING",
                    (s["key"], s["ko"], s["scientific"], now(), now()),
                )
    return db


def config(root):
    cfg = tomllib.loads(safe(root, "config.toml").read_text("utf-8"))
    h, q = cfg["http"], cfg["quality"]
    if (
        not 1 <= h["attempts"] <= 10
        or h["timeout"] <= 0
        or h["interval"] < 1
        or h["size"] not in ("large", "medium")
        or min(h["max_bytes"], q["max_pixels"], q["min_side"]) < 1
        or not 0 <= q["phash_distance"] <= 64
        or not 0 <= q["min_exposure"] < q["max_exposure"] <= 1
    ):
        raise Invalid("invalid HTTP or quality configuration")
    return cfg


def species(db, stable):
    return one(db, "SELECT * FROM species WHERE stable_key=?", (stable,))


def register(db, stable, ko, scientific, english="", aliases=()):
    key(stable)
    if stable in (*AUX, "unknown_bird", "bird", "no_bird", "known", "unknown", "active"):
        raise Invalid("reserved label")
    alias_json = encode(sorted(set(aliases)))
    with transaction(db):
        db.execute(
            "INSERT INTO species(stable_key,ko,scientific,english,aliases,state,created,updated) "
            "VALUES(?,?,?,?,?,'draft',?,?) ON CONFLICT(stable_key) DO NOTHING",
            (stable, ko, scientific, english, alias_json, now(), now()),
        )
        item = species(db, stable)
        if (item["ko"], item["scientific"], item["english"], item["aliases"]) != (
            ko,
            scientific,
            english,
            alias_json,
        ):
            raise Invalid("stable key already registered with different names")
    return item


def resolve(db, stable, candidates, selected=None, reason=None):
    s = species(db, stable)
    valid = [
        c
        for c in candidates
        if c.get("is_active") is True
        and c.get("rank") in ("species", "subspecies", "variety", "form")
        and c.get("iconic_taxon_name") == "Aves"
    ]
    match = None
    if selected is not None:
        if not reason or not reason.strip():
            raise Invalid("explicit selection needs evidence")
        match = next((c for c in valid if c["id"] == selected), None)
        if not match:
            raise Invalid("selected ID must be an active bird taxon among the search results")
    elif (
        len(candidates) == len(valid) == 1
        and stable != "feral_pigeon"
        and valid[0]["name"].casefold() == s["scientific"].casefold()
        and valid[0]["rank"] == "species"
    ):
        match = valid[0]
    if match is None:
        return {"status": "needs_review", "candidates": candidates}
    with transaction(db):
        old = db.execute("SELECT taxon_id FROM mappings WHERE species_id=?", (s["id"],)).fetchone()
        if old and old[0] != match["id"]:
            raise Invalid("existing mapping differs; review taxonomy before collection")
        db.execute(
            "INSERT OR IGNORE INTO mappings VALUES(?,?,?,?,?)",
            (
                s["id"],
                match["id"],
                match["name"],
                encode(
                    {
                        "source": "inaturalist/v1",
                        "reason": reason or "unique exact scientific name",
                        "candidate": match,
                    }
                ),
                now(),
            ),
        )
        if not db.execute("SELECT 1 FROM mappings WHERE species_id=?", (s["id"],)).fetchone():
            raise Invalid("taxon ID is already assigned to another species")
        db.execute(
            "UPDATE species SET state='resolved',updated=? WHERE id=? AND state='draft'",
            (now(), s["id"]),
        )
    return {"status": "resolved", "taxon_id": match["id"]}


def set_state(db, stable, state):
    s = species(db, stable)
    if state == "active" and s["state"] != "active":
        one(db, "SELECT * FROM mappings WHERE species_id=?", (s["id"],))
    db.execute(
        "UPDATE species SET state=?,updated=? WHERE id=? AND state!=?", (state, now(), s["id"], state)
    )
    return species(db, stable)
