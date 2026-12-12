import json
import os
import sqlite3
import tempfile
import time
import weakref
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

UPLOAD_PAGE = 32


def utc(epoch=None):
    value = time.time() if epoch is None else epoch
    stamp = datetime.fromtimestamp(value, timezone.utc)  # noqa: UP017 - WSL smoke runtime supports Python 3.10.
    return stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class StagedImage:
    """A track's private JPEG until its observation is committed or discarded."""

    nbytes = 0  # No retained pixel buffer.

    def __init__(self, path):
        self.path = path
        self.discard = weakref.finalize(self, path.unlink, missing_ok=True)

    def commit(self, destination):
        os.replace(self.path, destination)
        self.discard.detach()


class EdgeStore:
    def __init__(self, database, images):
        self.database = Path(database)
        self.images = Path(images)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.images.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS observations (
                    observation_id TEXT PRIMARY KEY, device_id TEXT NOT NULL,
                    started_at TEXT NOT NULL, ended_at TEXT NOT NULL, predicted_species_id TEXT,
                    confidence REAL NOT NULL, top_k_predictions TEXT NOT NULL, image_path TEXT NOT NULL,
                    detector_id TEXT NOT NULL, detector_version TEXT NOT NULL, classifier_id TEXT NOT NULL,
                    classifier_version TEXT NOT NULL, frame_count INTEGER NOT NULL, created_at TEXT NOT NULL,
                    sync_status TEXT NOT NULL DEFAULT 'pending', last_attempt REAL NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, inference_runtime TEXT
                );
                CREATE INDEX IF NOT EXISTS pending_order ON observations(last_attempt,created_at,observation_id)
                    WHERE sync_status='pending';
                CREATE INDEX IF NOT EXISTS pending_replay ON observations(sync_status) WHERE sync_status='pending';
                CREATE TABLE IF NOT EXISTS deployment_state (device_id TEXT PRIMARY KEY, state TEXT NOT NULL);
            """)
            # A sync-only process can open the same offline backlog during an upgrade.
            db.execute("BEGIN IMMEDIATE")
            if "inference_runtime" not in {row[1] for row in db.execute("PRAGMA table_info(observations)")}:
                db.execute("ALTER TABLE observations ADD COLUMN inference_runtime TEXT")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def stage_image(self, rgb, *, directory=None):
        from PIL import Image

        with tempfile.NamedTemporaryFile(dir=directory or self.images, suffix=".tmp", delete=False) as tmp:
            stage = StagedImage(Path(tmp.name))
        try:
            with stage.path.open("wb") as f:
                # Pillow's encoder can retain a reference until cyclic GC runs.
                # Free its native pixel storage before staging the next bird.
                with closing(Image.fromarray(rgb)) as image:
                    image.save(f, format="JPEG", quality=90)
                f.flush()
                os.fsync(f.fileno())
        except BaseException:
            stage.discard()
            raise
        return stage

    def save(self, meta, rgb):
        relative = Path(meta["started_at"][:10], meta["observation_id"] + ".jpg")
        dest = self.images / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = rgb if isinstance(rgb, StagedImage) else self.stage_image(rgb, directory=dest.parent)
        try:
            # The image is durable before the pending row becomes visible to uploaders.
            with self.connection() as db:
                db.execute(
                    """INSERT INTO observations (
                    observation_id,device_id,started_at,ended_at,predicted_species_id,confidence,
                    top_k_predictions,image_path,detector_id,detector_version,classifier_id,
                    classifier_version,frame_count,created_at,inference_runtime
                ) VALUES (:observation_id,:device_id,:started_at,:ended_at,:predicted_species_id,
                    :confidence,:predictions,:image,:detector_id,:detector_version,:classifier_id,
                    :classifier_version,:frame_count,:created_at,:runtime)""",
                    {
                        **meta,
                        "predictions": json.dumps(meta["top_k_predictions"], ensure_ascii=False),
                        "runtime": json.dumps(meta["inference_runtime"]) if meta.get("inference_runtime") else None,
                        "image": relative.as_posix(),
                    },
                )
                stage.commit(dest)
        finally:
            # On insert failure, a spilled track still owns its JPEG for retry.
            if stage is not rgb:
                stage.discard()

    def pending(self, limit=32):
        """Return retry order in bounded pages, including for a complete backlog."""
        if limit is None or limit < 0 or limit > UPLOAD_PAGE:
            yield from self._pending_pages(-1 if limit is None else limit)
            return
        with self.connection() as db:
            rows = db.execute(
                """SELECT * FROM observations INDEXED BY pending_order WHERE sync_status='pending'
                ORDER BY last_attempt, created_at, observation_id LIMIT ?""",
                (limit,),
            ).fetchall()
        yield from self._upload_items(rows)

    def _pending_pages(self, limit):
        # Upload attempts mutate the sort key. Snapshot just the ordered IDs in
        # SQLite's file-backed temp store so failed rows cannot re-enter a page.
        with self.connection() as db:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA temp.cache_size=-256")
            db.execute("""CREATE TEMP TABLE retry_order AS
                       SELECT rowid AS item FROM observations INDEXED BY pending_order WHERE sync_status='pending'
                       ORDER BY last_attempt, created_at, observation_id LIMIT ?""", (limit,))
            db.commit()
            after = 0
            while True:
                rows = db.execute(
                    """SELECT retry_order.rowid AS position, observations.*
                       FROM retry_order CROSS JOIN observations ON observations.rowid=retry_order.item
                       WHERE retry_order.rowid>? AND sync_status='pending'
                       ORDER BY retry_order.rowid LIMIT ?""",
                    (after, UPLOAD_PAGE),
                ).fetchall()
                if not rows:
                    return
                after = rows[-1]["position"]
                # fetchall closes this statement before a slow HTTP upload.
                yield from self._upload_items(rows)

    def replay(self, batch_size):
        """Page through the startup backlog once without a read transaction spanning HTTP uploads."""
        batch_size = min(batch_size, UPLOAD_PAGE) if batch_size is not None and batch_size >= 0 else UPLOAD_PAGE
        with self.connection() as db:
            last = db.execute("SELECT MAX(rowid) FROM observations WHERE sync_status='pending'").fetchone()[0]
        after = 0
        while last is not None and after < last:
            with self.connection() as db:
                rows = db.execute(
                    """SELECT rowid AS position, * FROM observations
                       WHERE sync_status='pending' AND rowid>? AND rowid<=?
                       ORDER BY rowid LIMIT ?""",
                    (after, last, batch_size),
                ).fetchall()
            if not rows:
                return
            after = rows[-1]["position"]
            yield from self._upload_items(rows)

    def _upload_items(self, rows):
        for row in rows:
            meta = dict(row)
            meta.pop("position", None)
            path = self.images / meta.pop("image_path")
            for key in ("sync_status", "last_attempt", "last_error", "attempts"):
                del meta[key]
            meta["top_k_predictions"] = json.loads(meta["top_k_predictions"])
            runtime = meta.pop("inference_runtime")
            if runtime is not None:
                meta["inference_runtime"] = json.loads(runtime)
            yield meta, path

    def attempted(self, event_id, error=None):
        with self.connection() as db:
            db.execute(
                """UPDATE observations SET attempts=attempts+1,last_attempt=?,last_error=?,sync_status=?
                WHERE observation_id=? AND sync_status='pending'""",
                (
                    time.time(),
                    error,
                    "synced" if error is None else "pending",
                    event_id,
                ),
            )

    def pending_count(self):
        with self.connection() as db:
            return db.execute("SELECT COUNT(*) FROM observations WHERE sync_status='pending'").fetchone()[0]

    def load_state(self, device):
        with self.connection() as db:
            row = db.execute("SELECT state FROM deployment_state WHERE device_id=?", (device,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_state(self, device, state):
        with self.connection() as db:
            db.execute(
                """INSERT INTO deployment_state VALUES (?,?)
                ON CONFLICT(device_id) DO UPDATE SET state=excluded.state""",
                (device, json.dumps(state, ensure_ascii=False)),
            )
