"""Local Atlas HTTP interface and browser-independent daily clock."""

import json
import logging
import sqlite3
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs

from .world_config import DEFAULT, SCHEMA
from .world_store import SPECIES

KST = timezone(timedelta(hours=9))
EPOCH = date(1970, 1, 1).toordinal()
MAX_WORLD_BODY = 4_000_000


def _birdcam_time(stamp):
    if not isinstance(stamp, str):
        raise TypeError("관측 시간 오류")
    if len(stamp) in (8, 10):
        # A calendar date carries no information about the time of day.
        return date.fromisoformat(stamp).toordinal(), None
    instant = datetime.fromisoformat(stamp)
    return instant.astimezone(KST).date().toordinal(), round(instant.timestamp() * 1000)


def sync_birdcam(store, path):
    """Import committed rows by insertion order, including records delivered late."""
    info = store.info()
    if not info:
        return
    with store.db(True) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS feeds(path TEXT PRIMARY KEY, cursor INTEGER)"
        )
        source = str(path.resolve())
        row = db.execute("SELECT cursor FROM feeds WHERE path=?", (source,)).fetchone()
    cursor = row[0] if row else 0
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        while True:
            batch = con.execute(
                """SELECT o.rowid,o.observation_id,o.started_at,
                CASE WHEN o.review_status='corrected' THEN (SELECT species_id FROM reviews
                WHERE observation_id=o.observation_id ORDER BY id DESC LIMIT 1) ELSE o.predicted_species_id END,
                o.review_status,o.metadata FROM observations o WHERE o.rowid>? ORDER BY o.rowid LIMIT 500""",
                (cursor,),
            ).fetchall()
            if not batch:
                break
            visits = []
            for _, ident, stamp, key, review, metadata in batch:
                if review in ("non_bird", "misclassified") or not key:
                    continue
                day, start = _birdcam_time(stamp)
                key = key.removeprefix("birdcam:")
                if key in SPECIES and day >= info["first"]:
                    details = json.loads(metadata or "{}")
                    if details is not None and not isinstance(details, dict):
                        raise ValueError("관측 메타데이터 오류")
                    ended = (details or {}).get("ended_at")
                    end = None if ended in (None, "") else _birdcam_time(ended)[1]
                    visits.append(
                        {"id": ident, "day": day, "species": key, "start": start, "end": end}
                    )
            store.observe(visits)
            cursor = batch[-1][0]
            with store.db(True) as db:
                db.execute("INSERT OR REPLACE INTO feeds VALUES(?,?)", (source, cursor))
    finally:
        con.close()


def enable_tree_cycle(store):
    """Upgrade a live 2.5 world once. A recorded change keeps past ticks replayable."""
    if not store.info():
        return
    state = store.state()
    if "stream" not in state:
        return
    missing = {
        key: DEFAULT[key]
        for key in ("tree_site_ratio", "tree_max_days")
        if key not in state["config"]
    }
    if missing:
        store.change("config", missing)


def worker(store, stop, birdcam=None):
    check_settings = True
    while not stop.is_set():
        try:
            if birdcam:
                sync_birdcam(store, birdcam)
        except (OSError, sqlite3.Error, ValueError):
            logging.exception("Atlas observation feed unavailable")
        try:
            if check_settings:
                enable_tree_cycle(store)
                check_settings = False
            store.advance(datetime.now(KST).date().toordinal() - 1)
        except Exception:
            logging.exception("Atlas daily update failed")
        stop.wait(30)


def world_request(handler, url, post):
    host = handler.headers.get("Host", "")
    if (
        host
        not in {
            f"127.0.0.1:{handler.server.server_port}",
            f"localhost:{handler.server.server_port}",
        }
        or handler.headers.get("Origin", f"http://{host}") != f"http://{host}"
        or handler.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none")
    ):
        handler.send_error(403)
        return
    body = None
    if post:
        try:
            size = int(handler.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if handler.headers.get_content_type() == "application/json" and 0 < size <= MAX_WORLD_BODY:
            body = handler.rfile.read(size)
    if post and body is None:
        code, value = 400, {"error": "JSON 요청 크기 또는 형식 오류"}
    else:
        action = url.path.removeprefix("/api/world/")
        code, value = world_action(handler.server.world, action, url.query, body)
    if code == 404:
        handler.send_error(code)
        return
    handler.reply(
        code,
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(),
        "application/json; charset=utf-8",
    )


def world_action(store, action, query, body=None):
    try:
        if body is not None:
            data = json.loads(body)
            if action == "create":
                store.create(
                    data["seed"],
                    datetime.now(KST).date().toordinal(),
                    data.get("legacy"),
                )
            elif action in ("config", "manual", "object"):
                now = datetime.now(KST)
                store.schedule(action, data, now.date().toordinal(), now.isoformat())
            elif action == "observations":
                return 200, {"added": store.observe(data)}
            elif action == "conditions":
                store.conditions(data["day"], data.get("coverage"), data.get("weather"))
            else:
                return 404, {"error": "월드 경로를 찾을 수 없습니다."}
            return 200, store.info()
        q = parse_qs(query)
        if action == "info":
            result = store.info()
        elif action == "settings":
            result = SCHEMA
        elif action == "base":
            with store.db() as db:
                grid = store._grid(db)
                result = dict(
                    columns=[
                        "x",
                        "y",
                        "hydrology",
                        "moisture",
                        "base",
                        "elevation",
                        "protected",
                        "legacy_floor",
                        "legacy_habitat",
                    ],
                    rows=grid.rows,
                    slope=grid.slope,
                )
        elif action == "state":
            day = int(q["day"][0]) if "day" in q else None
            result = (
                store.past_frame(day)
                if day is not None and day < store.info().get("day", 0)
                else store.frame(day)
            )
        elif action == "events":
            result = store.history(
                int(q.get("after", [0])[0]), int(q.get("limit", [250])[0])
            )
        elif action == "visits":
            with store.db() as db:
                result = [
                    dict(id=i, species=k, day=d, effective=e, start=a, end=b)
                    for i, k, d, e, a, b in db.execute(
                        "SELECT visits.*,start,end FROM visits LEFT JOIN visit_times USING(id) ORDER BY observed,id"
                    )
                ]
        else:
            return 404, {"error": "월드 경로를 찾을 수 없습니다."}
        return 200, result
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as err:
        return 400, {"error": str(err)}
