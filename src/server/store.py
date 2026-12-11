"""SQLite metadata and recoverable filesystem publication for BirdCam."""

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

from .schemas import utc_now


SCHEMA = """
CREATE TABLE IF NOT EXISTS devices(
 device_id TEXT PRIMARY KEY, last_heartbeat TEXT, heartbeat TEXT,
 revision INTEGER NOT NULL DEFAULT 0, desired TEXT, actual TEXT
);
CREATE TABLE IF NOT EXISTS device_settings(
 device_id TEXT PRIMARY KEY REFERENCES devices, revision INTEGER NOT NULL DEFAULT 0, desired TEXT, report TEXT
);
CREATE TABLE IF NOT EXISTS species(species_id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS observations(
 observation_id TEXT PRIMARY KEY, device_id TEXT NOT NULL REFERENCES devices,
 started_at TEXT NOT NULL, predicted_species_id TEXT, confidence REAL NOT NULL,
 metadata TEXT NOT NULL, image_path TEXT NOT NULL, image_sha256 TEXT NOT NULL,
 review_status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS obs_date ON observations(started_at DESC, observation_id);
CREATE INDEX IF NOT EXISTS obs_species ON observations(predicted_species_id);
CREATE INDEX IF NOT EXISTS obs_review ON observations(review_status);
CREATE TABLE IF NOT EXISTS reviews(
 id INTEGER PRIMARY KEY, observation_id TEXT NOT NULL REFERENCES observations,
 status TEXT NOT NULL, species_id TEXT, note TEXT, reviewed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS review_history ON reviews(observation_id,id DESC);
"""


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def register_species(con, labels):
    for label in labels:
        species_id, name = label["species_id"], label.get("name")
        con.execute(
            """INSERT INTO species VALUES(?,?) ON CONFLICT(species_id) DO UPDATE
               SET name=excluded.name WHERE species.name=species.species_id""",
            (species_id, name or species_id),
        )


def ensure_device(con, device_id):
    con.execute("INSERT OR IGNORE INTO devices(device_id) VALUES(?)", (device_id,))


def desired_state(row):
    if row is None or row["desired"] is None:
        return {"revision": 0, "detector": None, "classifier": None}
    return {"revision": row["revision"], **json.loads(row["desired"])}


def device_info(row, offline_after_sec):
    last = row["last_heartbeat"]
    online = False
    if last:
        seen = datetime.fromisoformat(last.replace("Z", "+00:00"))
        online = (datetime.now(timezone.utc) - seen).total_seconds() <= offline_after_sec
    actual = json.loads(row["actual"]) if row["actual"] else None
    desired = desired_state(row)
    status = actual["status"] if actual else None
    if desired["revision"] > (actual["revision"] if actual else 0):
        status = "pending"
    return {
        "device_id": row["device_id"], "last_heartbeat": last, "online": online,
        "pending_count": None, "detector_id": None, "detector_version": None,
        "classifier_id": None, "classifier_version": None, "metrics": {},
        **(json.loads(row["heartbeat"]) if row["heartbeat"] else {}),
        "actual_state": actual, "desired_state": desired, "deployment_status": status,
    }


def describe(row):
    item = json.loads(row["metadata"])
    item["image_url"] = f'/api/v1/observations/{item["observation_id"]}/image'
    item["review_status"] = row["review_status"]
    item["review"] = None if row["reviewed_at"] is None else {
        "status": row["review_status"], "species_id": row["corrected_species_id"],
        "reviewed_at": row["reviewed_at"], "note": row["note"],
    }
    return item


DETAIL_QUERY = """
SELECT o.*, r.species_id AS corrected_species_id, r.reviewed_at, r.note
FROM observations o LEFT JOIN reviews r ON r.id=(
 SELECT id FROM reviews WHERE observation_id=o.observation_id ORDER BY id DESC LIMIT 1
)
"""


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = self.root / "registry"
        self.registry.mkdir(exist_ok=True)
        self.database = self.root / "birdcam.db"
        with self.connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)

    @contextmanager
    def connect(self, *, write=False):
        con = sqlite3.connect(self.database, timeout=15)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA foreign_keys=ON")
            if write:
                con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    def persist(self, item, jpeg):
        uid = item["observation_id"]
        relative = Path("images", item["device_id"], item["started_at"][:10], uid + ".jpg")
        dest = self.root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(jpeg).hexdigest()
        metadata = encode(item)
        with self.connect(write=True) as con:
            row = con.execute("SELECT * FROM observations WHERE observation_id=?", (uid,)).fetchone()
            if row and (digest != row["image_sha256"] or metadata != row["metadata"]):
                raise HTTPException(409, "observation_id already belongs to different content")
            # If interrupted between rename and commit, replay rewrites the orphan. If the
            # committed image is missing/damaged, replay with its original bytes repairs it.
            if not row or not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
                    stage = Path(tmp.name)
                try:
                    with stage.open("wb") as out:
                        out.write(jpeg)
                        out.flush()
                        os.fsync(out.fileno())
                    os.replace(stage, dest)
                finally:
                    stage.unlink(missing_ok=True)
            if not row:
                ensure_device(con, item["device_id"])
                register_species(con, item["top_k_predictions"])
                con.execute(
                    """INSERT INTO observations
                       (observation_id,device_id,started_at,predicted_species_id,confidence,
                        metadata,image_path,image_sha256) VALUES(?,?,?,?,?,?,?,?)""",
                    (uid, item["device_id"], item["started_at"], item["predicted_species_id"],
                     item["confidence"], metadata, relative.as_posix(), digest),
                )
        return {"observation_id": uid, "stored": True}

    def detail(self, con, uid):
        row = con.execute(DETAIL_QUERY + " WHERE o.observation_id=?", (str(uid),)).fetchone()
        if row is None:
            raise HTTPException(404, "observation not found")
        return describe(row)

    def review(self, uid, review):
        with self.connect(write=True) as con:
            self.detail(con, uid)
            if review.species_id is not None:
                register_species(con, [{"species_id": review.species_id}])
            con.execute(
                "INSERT INTO reviews(observation_id,status,species_id,note,reviewed_at) VALUES(?,?,?,?,?)",
                (str(uid), review.status, review.species_id, review.note, utc_now()),
            )
            con.execute("UPDATE observations SET review_status=? WHERE observation_id=?", (review.status, str(uid)))
            return self.detail(con, uid)
