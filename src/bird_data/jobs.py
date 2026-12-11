from __future__ import annotations

import json
import time
import uuid
from dataclasses import replace
from datetime import date

from .core import Invalid, encode, file_hash, now, one, safe, species, transaction
from .inat import REGIONS, Network
from .pool import (
    Candidate,
    allowed,
    bind_observation,
    blocked_source,
    ingest,
    metadata_only,
)


def query(db, cfg, stable, target, region=None, d1=None, d2=None):
    if target < 1:
        raise Invalid("target must be positive")
    start = date.fromisoformat(d1) if d1 else None
    end = date.fromisoformat(d2) if d2 else None
    if start and end and start > end:
        raise Invalid("start date is after end date")
    s = species(db, stable)
    if s["state"] not in ("resolved", "active"):
        raise Invalid("taxon must be resolved before discovery")
    mapping = one(db, "SELECT taxon_id FROM mappings WHERE species_id=?", (s["id"],))
    return {
        "species": stable,
        "species_id": s["id"],
        "taxon_id": mapping["taxon_id"],
        "target": target,
        "regions": [region] if region else list(REGIONS),
        "licenses": cfg["license"]["photo"],
        "size": cfg["http"]["size"],
        "d1": d1,
        "d2": d2,
    }


def create(db, q):
    jid = uuid.uuid4().hex
    db.execute(
        "INSERT INTO jobs VALUES(?,?,?,'pending',NULL,?,?)",
        (jid, encode(q), encode([0, 0]), now(), now()),
    )
    return jid


def summary(db, jid):
    job = one(db, "SELECT * FROM jobs WHERE id=?", (jid,))
    job["query"] = json.loads(job["query"])
    job["items"] = dict(
        db.execute("SELECT status,COUNT(*) FROM items WHERE job=? GROUP BY status", (jid,))
    )
    job["unique_assets"] = db.execute(
        "SELECT COUNT(DISTINCT asset) FROM items WHERE job=? AND status='ok'", (jid,)
    ).fetchone()[0]
    job["approved"] = db.execute(
        "SELECT COUNT(DISTINCT i.asset) FROM items i JOIN heads h ON h.asset=i.asset "
        "JOIN annotations a ON a.id=h.annotation WHERE i.job=? AND i.status='ok' AND a.status='approved'",
        (jid,),
    ).fetchone()[0]
    return job


def process(root, db, cfg, adapter, c):
    if not allowed(cfg, c.source, c.license, c.author):
        return metadata_only(db, c, "photo license or attribution")
    prev = db.execute(
        "SELECT p.*,a.path FROM provenance p JOIN assets a ON p.asset=a.id WHERE p.id=?", (c.pid,)
    ).fetchone()
    if prev:
        if prev["blocked"] or prev["license"] != c.license or prev["label"] != c.label:
            return metadata_only(db, c, "conflicting or withdrawn provenance")
        path = safe(root, prev["path"])
        if path.is_file() and file_hash(path) == prev["asset"]:
            with transaction(db):
                bind_observation(db, c, prev["asset"])
            return {"status": "existing", "asset": prev["asset"]}

    def fetch():
        with adapter.open_asset(c) as stream:
            return ingest(root, db, cfg, c, stream)

    return adapter.http.retry(fetch)


def resume(root, db, cfg, adapter, jid):
    state = summary(db, jid)
    q = state["query"]
    if state["status"] in ("complete", "partial"):
        return state
    old_error = json.loads(state["error"]) if state["error"] else {}
    if state["status"] == "error":
        raise Network(old_error.get("message", "permanent discovery failure"))
    if old_error.get("retry_at", 0) > time.time():
        raise Network("Retry-After is still active", True, old_error["retry_at"])
    current = query(db, cfg, q["species"], q["target"])
    if q["taxon_id"] != current["taxon_id"]:
        raise Invalid("taxonomy mapping changed")
    db.execute("UPDATE jobs SET status='running',error=NULL,updated=? WHERE id=?", (now(), jid))
    count = state["unique_assets"]
    known = {
        r[0] for r in db.execute("SELECT DISTINCT asset FROM items WHERE job=? AND status='ok'", (jid,))
    }
    cursor = json.loads(state["cursor"])
    try:
        while count < q["target"]:
            item = db.execute(
                "SELECT * FROM items WHERE job=? AND status IN ('pending','retry') "
                "ORDER BY rowid LIMIT 1",
                (jid,),
            ).fetchone()
            if item:
                c = Candidate(**json.loads(item["candidate"]))
                db.execute(
                    "UPDATE items SET attempts=attempts+1 WHERE job=? AND external_id=?",
                    (jid, c.external_id),
                )
                try:
                    result = process(root, db, cfg, adapter, c)
                    aid = result.get("asset")
                    status = "ok" if result["status"] in ("stored", "existing", "linked") else "denied"
                    err = result.get("reason")
                except Network as exc:
                    if exc.retryable:
                        db.execute(
                            "UPDATE items SET status='retry',error=? WHERE job=? AND external_id=?",
                            (str(exc), jid, c.external_id),
                        )
                        raise
                    status, err, aid = "failed", str(exc), None
                except Invalid as exc:
                    status, err, aid = "failed", str(exc), None
                with transaction(db):
                    if status == "ok":
                        for (obs,) in db.execute(
                            "SELECT observation FROM job_observations WHERE job=? AND external_id=?",
                            (jid, c.external_id),
                        ):
                            bind_observation(db, replace(c, observation=obs), aid)
                    db.execute(
                        "UPDATE items SET status=?,error=?,asset=? WHERE job=? AND external_id=?",
                        (status, err, aid, jid, c.external_id),
                    )
                if status == "ok" and aid not in known:
                    known.add(aid)
                    count += 1
                continue
            region, after = cursor
            if region >= len(q["regions"]):
                break
            page = next(adapter.iter_candidates(q, q["regions"][region], after), None)
            with transaction(db):
                if page is None:
                    cursor = [region + 1, 0]
                else:
                    candidates, next_id = page
                    if next_id <= after:
                        raise Network("non-advancing page cursor")
                    for c in candidates:
                        prev = db.execute(
                            "SELECT asset,status,candidate FROM items WHERE job=? AND external_id=?",
                            (jid, c.external_id),
                        ).fetchone()
                        if prev and prev["asset"]:
                            bind_observation(db, c, prev["asset"])
                        if prev and prev["status"] != "denied":
                            previous = json.loads(prev["candidate"])
                            if (previous["license"], previous["label"]) != (c.license, c.label):
                                reason = "conflicting photo metadata in overlapping discovery pages"
                                blocked_source(db, c, reason)
                                db.execute(
                                    "UPDATE items SET status='denied',error=? WHERE job=? AND external_id=?",
                                    (reason, jid, c.external_id),
                                )
                                if (
                                    prev["asset"]
                                    and not db.execute(
                                        "SELECT 1 FROM items WHERE job=? AND asset=? AND status='ok'",
                                        (jid, prev["asset"]),
                                    ).fetchone()
                                ):
                                    known.discard(prev["asset"])
                                    count = len(known)
                        db.execute(
                            "INSERT INTO items(job,external_id,candidate,status) VALUES(?,?,?,'pending') "
                            "ON CONFLICT(job,external_id) DO NOTHING",
                            (jid, c.external_id, encode(vars(c))),
                        )
                        if c.observation:
                            db.execute(
                                "INSERT OR IGNORE INTO job_observations VALUES(?,?,?)",
                                (jid, c.external_id, c.observation),
                            )
                    cursor = [region, next_id]
                db.execute(
                    "UPDATE jobs SET cursor=?,updated=? WHERE id=?", (encode(cursor), now(), jid)
                )
        db.execute(
            "UPDATE jobs SET status=?,updated=? WHERE id=?",
            ("complete" if count >= q["target"] else "partial", now(), jid),
        )
    except Network as exc:
        db.execute(
            "UPDATE jobs SET status=?,error=?,updated=? WHERE id=?",
            (
                "retry" if exc.retryable else "error",
                encode({"message": str(exc), "retry_at": exc.retry_at}),
                now(),
                jid,
            ),
        )
        raise
    return summary(db, jid)
