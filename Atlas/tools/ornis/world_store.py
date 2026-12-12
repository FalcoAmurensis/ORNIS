"""SQLite journal. Every writer obtains its lock before reading the current revision."""

import hashlib
import json
import sqlite3
import zlib
from contextlib import contextmanager
from datetime import date
from functools import lru_cache
from pathlib import Path

from .world_config import validate
from .world_engine import (
    ASSET_DATA,
    CURRENT_ART,
    HABITATS,
    VERSION,
    Grid,
    artifact,
    colony,
    empty,
    evolve,
    plant_native,
    river,
    stream_points,
    terrain,
)

SPECIES = HABITATS["species"]
LAYERS = {"species", "territory", "habitat", "artifacts"}
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS materials(palette BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS world(id TEXT PRIMARY KEY, seed INTEGER, first INTEGER, base BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, day INTEGER, type TEXT, species TEXT,
    entity TEXT, delta BLOB, cause TEXT, config INTEGER, version INTEGER);
CREATE INDEX IF NOT EXISTS events_by_day ON events(day,id);
CREATE TABLE IF NOT EXISTS snapshots(day INTEGER PRIMARY KEY, offset INTEGER, state BLOB);
CREATE TABLE IF NOT EXISTS head(singleton INTEGER PRIMARY KEY CHECK(singleton=1), day INTEGER, state BLOB);
CREATE TABLE IF NOT EXISTS commands(id INTEGER PRIMARY KEY, day INTEGER, kind TEXT, value BLOB, stamp TEXT);
CREATE TABLE IF NOT EXISTS visits(id TEXT PRIMARY KEY, species TEXT, observed INTEGER, effective INTEGER);
CREATE TABLE IF NOT EXISTS visit_times(id TEXT PRIMARY KEY, start INTEGER, end INTEGER);
CREATE INDEX IF NOT EXISTS effective_visits ON visits(effective);
CREATE TABLE IF NOT EXISTS conditions(day INTEGER PRIMARY KEY, coverage TEXT, weather TEXT);
"""


def pack(value):
    return zlib.compress(
        json.dumps(
            value, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode(),
        3,
    )


def unpack(blob):
    return json.loads(zlib.decompress(blob))


def _save_visit_times(db, visit):
    start, end = visit.get("start"), visit.get("end")
    if (start is not None and (type(start) is not int or start < 0)) or (
        end is not None and (type(end) is not int or start is None or end < start)
    ):
        raise ValueError("관측 시간 오류")
    if "start" not in visit and "end" not in visit:
        return
    # A later import may complete a partial visit. Keep all known times.
    db.execute(
        """INSERT INTO visit_times VALUES(?,?,?)
        ON CONFLICT(id) DO UPDATE SET start=excluded.start,end=excluded.end
        WHERE visit_times.start IS NULL
           OR (visit_times.start=excluded.start AND visit_times.end IS NULL)""",
        (visit["id"], start, end),
    )


def manual(value, seed, assets=CURRENT_ART):
    if not isinstance(value, dict) or value.get("seed") != seed:
        raise ValueError("기존 월드의 시드를 확인하세요.")
    overrides = value.get("overrides", {})
    if not isinstance(overrides, dict) or any(
        k not in SPECIES or v not in HABITATS["types"] for k, v in overrides.items()
    ):
        raise ValueError("서식지 지정 오류")
    marks = value.get("stamps", [])
    if not isinstance(marks, list) or len(marks) > 12000:
        raise ValueError("배치 목록 오류")
    for p in marks:
        if (
            not isinstance(p, dict)
            or p.get("key") not in assets
            or type(p.get("x")) is not int
            or type(p.get("y")) is not int
            or not (0 <= p["x"] < 1000 and 0 <= p["y"] < 720)
        ):
            raise ValueError("배치 좌표 오류")
    result = {"seed": seed, "overrides": overrides, "stamps": marks}
    zones = value.get("zones", {})
    if not isinstance(zones, dict) or len(zones) > 12000:
        raise ValueError("수동 영역 오류")
    for pos, kind in zones.items():
        coords = pos.split(",")
        if len(coords) != 2 or not all(n.isdecimal() for n in coords):
            raise ValueError("영역 좌표 오류")
        x, y = map(int, coords)
        if not (
            0 < x < 1000
            and 0 < y < 720
            and x % 8 == 0
            and y % 8 == 0
            and pos == f"{x},{y}"
        ):
            raise ValueError("8px 격자 좌표를 입력하세요.")
        if kind != "locked" and kind not in HABITATS["types"]:
            raise ValueError("영역 유형 오류")
    if zones:
        result["zones"] = zones
    return result


def diff(old, new):
    patch = {}
    for k, v in new.items():
        if old.get(k) == v:
            continue
        patch[k] = (
            {i: w for i, w in v.items() if old[k].get(i) != w} if k in LAYERS else v
        )
    return patch


def apply(state, patch):
    for k, v in patch.items():
        if k in LAYERS:
            state[k].update(v)
        else:
            state[k] = v


class WorldStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.grid = None
        self.past_frame = lru_cache(maxsize=12)(self.frame)
        with self.db() as db:
            db.commit()
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA_SQL)

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        finally:
            db.close()

    def _grid(self, db):
        if self.grid is None:
            row = db.execute("SELECT seed,base FROM world").fetchone()
            if not row:
                raise ValueError("월드를 먼저 생성하세요.")
            materials = unpack(
                db.execute("SELECT palette FROM materials").fetchone()[0]
            )
            self.grid = Grid(unpack(row[1]), row[0], materials)
        return self.grid

    @staticmethod
    def _event(db, s, kind, key, delta, cause, entity=None):
        return db.execute(
            "INSERT INTO events(day,type,species,entity,delta,cause,config,version) VALUES(?,?,?,?,?,?,?,?)",
            (
                s["day"],
                kind,
                key,
                entity,
                pack(delta),
                cause,
                s["config_version"],
                s["version"],
            ),
        ).lastrowid

    @staticmethod
    def _save(db, s, offset, snapshot):
        blob = pack(s)
        db.execute("INSERT OR REPLACE INTO head VALUES(1,?,?)", (s["day"], blob))
        if snapshot:
            db.execute(
                "INSERT OR REPLACE INTO snapshots VALUES(?,?,?)",
                (s["day"], offset, blob),
            )

    @staticmethod
    def _head(db):
        row = db.execute("SELECT state FROM head").fetchone()
        if not row:
            raise ValueError("월드를 먼저 생성하세요.")
        s = unpack(row[0])
        if s["version"] != VERSION:
            raise ValueError("월드 생성기 버전을 확인하세요.")
        return s

    def create(self, seed, day, legacy=None):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("시드 범위 오류")
        date.fromordinal(day)
        with self.db(True) as db:
            if db.execute("SELECT 1 FROM world").fetchone():
                raise ValueError("이미 월드가 존재합니다.")
            points = stream_points(seed) if legacy is None else None
            rows = terrain(seed, river if legacy is not None else None, points=points)
            g = Grid(rows, seed)
            s = empty(seed, day)
            if legacy is None:
                s["stream"] = {"points": points}
                plant_native(s, g)
            else:
                s["manual"] = manual(legacy["manual"], seed, ASSET_DATA)
                cells = legacy["cells"]
                if len(cells) != len(rows):
                    raise ValueError("지도 크기가 다릅니다.")
                for i, ((x, y, key, h, floor), r) in enumerate(zip(cells, rows)):
                    if (
                        [x, y] != r[:2]
                        or (key is not None and key not in SPECIES)
                        or h not in {*HABITATS["types"], "neutral"}
                        or floor not in ASSET_DATA
                    ):
                        raise ValueError("이관할 타일 오류")
                    if floor in (
                        "open_water",
                        "shallow_water",
                        "water_edge",
                        "wet_mud",
                    ):
                        r[2:4] = [floor, 1.0]
                    elif r[2]:
                        r[2] = ""
                        r[3] = 0.3
                    r.extend([floor, h])
                    s["habitat"][str(i)] = h
                    if key:
                        s["territory"][str(i)] = [key, day, None]
                        st = s["species"].setdefault(key, colony(i))
                        st["actual"] += 1
                for key, st in s["species"].items():
                    land = [int(i) for i, v in s["territory"].items() if v[0] == key]
                    center = [sum(rows[i][d] for i in land) / len(land) for d in (0, 1)]
                    i = min(
                        land,
                        key=lambda j: (
                            (rows[j][0] - center[0]) ** 2
                            + (rows[j][1] - center[1]) ** 2
                        ),
                    )
                    power = legacy.get("power", {}).get(key, 0)
                    if type(power) not in (float, int) or not 0 <= power <= 1e9:
                        raise ValueError("방문 점수 오류")
                    st.update(
                        origin_centroid=i,
                        adaptive_centroid=i,
                        geometric_centroid=center,
                        settled=True,
                        preferred_angle=g.angle[i],
                        power=power,
                        target=len(land),
                    )
                s["migration_source"] = legacy.get("source", "legacy")
                for v in legacy.get("visits", []):
                    if (
                        v["species"] not in SPECIES
                        or type(v["id"]) is not str
                        or not v["id"]
                        or type(v["day"]) is not int
                    ):
                        raise ValueError("이관할 방문 기록 오류")
                    date.fromordinal(v["day"])
                    db.execute(
                        "INSERT INTO visits VALUES(?,?,?,?)",
                        (v["id"], v["species"], v["day"], day),
                    )
                    _save_visit_times(db, v)
                for p in legacy["props"]:
                    i = g.at[(p["x"], p["y"])]
                    if p["key"] not in ASSET_DATA:
                        raise ValueError("에셋 오류")
                    obj = artifact(
                        s,
                        i,
                        p["key"],
                        s["territory"].get(str(i), [None])[0],
                        day,
                        "migration",
                    )
                    obj["accessory"] = p.get("accessory")
                    obj["v"] = p.get("v", 0.5)
                    s["artifacts"][obj["artifact_id"]] = obj
            wid = hashlib.sha256(pack([seed, day, rows])).hexdigest()[:20]
            db.execute("INSERT INTO materials VALUES(?)", (pack(g.materials),))
            s.update(world_id=wid, base_ref=wid, rng="coordinate-hash-v1")
            db.execute(
                "INSERT INTO world VALUES(?,?,?,?)", (wid, seed, day, pack(rows))
            )
            offset = self._event(
                db,
                s,
                "WORLD_CREATED",
                None,
                {"world_id": wid},
                "migration" if legacy else "initial generation",
            )
            self._save(db, s, offset, True)
        self.grid = g

    def info(self):
        with self.db() as db:
            row = db.execute("SELECT id,first,head.day FROM world,head").fetchone()
            return dict(world_id=row[0], first=row[1], day=row[2]) if row else {}

    def observe(self, visits):
        with self.db(True) as db:
            head = self._head(db)["day"]
            added = 0
            for v in visits:
                key = v["species"]
                day = v["day"]
                ident = v["id"]
                if (
                    key not in SPECIES
                    or not isinstance(ident, str)
                    or not 0 < len(ident) <= 512
                    or type(day) is not int
                ):
                    raise ValueError("관측 형식 오류")
                date.fromordinal(day)
                existing = db.execute(
                    "SELECT species,observed FROM visits WHERE id=?", (ident,)
                ).fetchone()
                if existing and existing != (key, day):
                    raise ValueError("같은 관측 ID의 내용이 다릅니다.")
                _save_visit_times(db, v)
                if not existing:
                    db.execute(
                        "INSERT INTO visits VALUES(?,?,?,?)",
                        (ident, key, day, max(head + 1, day)),
                    )
                    added += 1
            return added

    def conditions(self, day, coverage, weather):
        if (
            (coverage is None and weather is None)
            or coverage not in (None, "online", "offline", "unknown")
            or (weather is not None and not isinstance(weather, dict))
        ):
            raise ValueError("관측 상태 오류")
        if len(pack(weather)) > 4096:
            raise ValueError("환경 기록 크기 오류")
        with self.db(True) as db:
            if day < self._head(db)["day"] + 1:
                raise ValueError("이미 확정된 날짜입니다.")
            previous = db.execute(
                "SELECT coverage,weather FROM conditions WHERE day=?", (day,)
            ).fetchone() or ("unknown", "{}")
            saved = json.loads(previous[1])
            if weather is not None and weather.get("observedAt", 0) >= saved.get(
                "observedAt", 0
            ):
                saved = weather
            db.execute(
                "INSERT OR REPLACE INTO conditions VALUES(?,?,?)",
                (day, coverage or previous[0], json.dumps(saved, allow_nan=False)),
            )

    @staticmethod
    def _command(s, kind, value):
        if kind == "config":
            config = s["config"] | validate(value)
            if config == s["config"]:
                return {}
            s["config_version"] += 1
            s["config"] = config
            patch = {"config": config, "config_version": s["config_version"]}
        elif kind == "object":
            obj = s["artifacts"][value["id"]]
            overrides = value["overrides"]
            validate({obj["artifact_type"] + "." + k: v for k, v in overrides.items()})
            obj["overrides"] = overrides
            patch = {"artifacts": {obj["artifact_id"]: obj}}
        else:
            edit = manual(
                value, s["seed"], CURRENT_ART if "stream" in s else ASSET_DATA
            )
            if edit == s["manual"]:
                return {}
            s["manual"] = edit
            patch = {"manual": edit}
        return patch

    def schedule(self, kind, value, day, stamp):
        with self.db(True) as db:
            s = self._head(db)
            day = max(day, s["day"] + 1)
            for k, v in db.execute(
                "SELECT kind,value FROM commands WHERE day<=? ORDER BY day,id", (day,)
            ):
                self._command(s, k, unpack(v))
            if self._command(s, kind, value):
                db.execute(
                    "INSERT INTO commands(day,kind,value,stamp) VALUES(?,?,?,?)",
                    (day, kind, pack(value), stamp),
                )

    def change(self, kind, value):
        with self.db(True) as db:
            s = self._head(db)
            patch = self._command(s, kind, value)
            if not patch:
                return
            offset = self._event(
                db,
                s,
                "CONFIG_CHANGED" if kind == "config" else "MANUAL_EDIT_APPLIED",
                None,
                patch,
                "operator",
            )
            self._save(db, s, offset, False)

    def advance(self, until):
        while True:
            with self.db(True) as db:
                row = db.execute("SELECT day FROM head").fetchone()
                if not row or row[0] >= until:
                    return
                day = row[0] + 1
                old = self._head(db)
                s = {
                    **old,
                    **{
                        k: {
                            i: (v.copy() if isinstance(v, dict) else v)
                            for i, v in old[k].items()
                        }
                        for k in LAYERS
                    },
                }
                for ident, kind, blob, stamp in db.execute(
                    "SELECT id,kind,value,stamp FROM commands WHERE day=? ORDER BY id",
                    (day,),
                ).fetchall():
                    patch = self._command(s, kind, unpack(blob))
                    if patch:
                        self._event(
                            db,
                            {**s, "day": day},
                            "CONFIG_CHANGED"
                            if kind == "config"
                            else "MANUAL_EDIT_APPLIED",
                            None,
                            patch,
                            "operator " + stamp,
                        )
                    db.execute("DELETE FROM commands WHERE id=?", (ident,))
                g = self._grid(db)
                counts = dict(
                    db.execute(
                        "SELECT species,count(*) FROM visits WHERE effective=? GROUP BY species",
                        (day,),
                    )
                )
                coverage, weather = db.execute(
                    "SELECT coverage,weather FROM conditions WHERE day=?", (day,)
                ).fetchone() or ("unknown", "{}")

                def emit(kind, key, data):
                    entity = (
                        data
                        if isinstance(data, str)
                        else data[0]
                        if kind.startswith("ARTIFACT")
                        else key
                    )
                    self._event(
                        db,
                        s,
                        kind,
                        key,
                        data,
                        "environment"
                        if kind.startswith(("CENTROID", "ARTIFACT", "HABITAT"))
                        else "daily allocation",
                        entity,
                    )

                evolve(s, g, day, counts, coverage, json.loads(weather), emit)
                offset = self._event(
                    db, s, "SIMULATION_TICK", None, diff(old, s), "daily close"
                )
                self._save(
                    db,
                    s,
                    offset,
                    (day - s["first"]) % s["config"]["snapshot_interval"] == 0,
                )

    def state(self, day=None, offset=None):
        with self.db() as db:
            if day is None:
                return self._head(db)
            head = db.execute("SELECT day FROM head").fetchone()
            if not head or day > head[0]:
                raise ValueError("기록 범위 밖입니다.")
            bound = offset if offset is not None else 2**63 - 1
            row = db.execute(
                "SELECT offset,state FROM snapshots WHERE day<=? AND offset<=? ORDER BY day DESC LIMIT 1",
                (day, bound),
            ).fetchone()
            if not row:
                raise ValueError("기록 범위 밖입니다.")
            state = unpack(row[1])
            for (blob,) in db.execute(
                "SELECT delta FROM events WHERE id>? AND day<=? AND id<=? AND type IN ('SIMULATION_TICK','MANUAL_EDIT_APPLIED','CONFIG_CHANGED') ORDER BY id",
                (row[0], day, bound),
            ):
                apply(state, unpack(blob))
            return state

    def frame(self, day=None, offset=None):
        s = self.state(day, offset) if day is not None else None
        with self.db() as db:
            if s is None:
                s = self._head(db)
            grid = self._grid(db)
            if day is None:
                for kind, blob in db.execute(
                    "SELECT kind,value FROM commands ORDER BY day,id"
                ):
                    self._command(s, kind, unpack(blob))
            recent = list(
                db.execute(
                    "SELECT day,type,species FROM events WHERE day<=? AND type NOT IN ('SIMULATION_TICK','RADIAL_PREFERENCE_CHANGED') ORDER BY id DESC LIMIT 15",
                    (s["day"],),
                )
            )
        milestones = [
            dict(
                day=date.fromordinal(d).isoformat(),
                type=t,
                key=k,
                text=" ".join(filter(None, [k, t])),
            )
            for d, t, k in reversed(recent)
        ]
        floors = []
        habitats = []
        for i, r in enumerate(grid.rows):
            h = s["habitat"].get(str(i), r[4])
            zone = s["manual"].get("zones", {}).get(f"{r[0]},{r[1]}")
            if zone and zone != "locked":
                h = zone
            habitats.append(h)
            floors.append(grid.floor(i, h))
        return {**s, "milestones": milestones, "floors": floors, "habitats": habitats}

    def history(self, after=0, limit=250):
        with self.db() as db:
            wid = db.execute("SELECT id FROM world").fetchone()
            rows = db.execute(
                "SELECT * FROM events WHERE id>? ORDER BY id LIMIT ?",
                (after, min(1000, max(1, limit))),
            )
            events = []
            for i, day, t, k, e, d, c, cv, gv in rows:
                data = unpack(d)
                spatial = None
                if t in (
                    "CENTROID_CREATED",
                    "SPECIES_FIRST_OBSERVED",
                    "SPECIES_RECOLONIZED",
                    "TERRITORY_ABANDONED",
                ):
                    spatial = [data]
                elif t.startswith("TERRITORY_") or t == "HABITAT_TRANSITIONED":
                    spatial = [v[0] for v in data]
                elif t == "CENTROID_MOVED":
                    spatial = data[:2]
                elif t == "CENTROID_RELOCATED":
                    spatial = list(data.values())
                elif t.startswith("ARTIFACT_"):
                    spatial = [int(e.split(":")[-1])]
                events.append(
                    dict(
                        event_id=i,
                        world_id=wid[0],
                        timestamp=c.removeprefix("operator ")
                        if c.startswith("operator ")
                        else date.fromordinal(day).isoformat() + "T23:59:59+09:00",
                        tick_id=day,
                        event_type=t,
                        species_id=k,
                        entity_id=e,
                        spatial_reference=spatial,
                        delta=data,
                        cause=c,
                        configuration_version=cv,
                        generator_version=gv,
                    )
                )
            return events
