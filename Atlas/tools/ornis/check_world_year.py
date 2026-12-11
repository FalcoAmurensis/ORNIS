"""Run with python -m Atlas.tools.ornis.check_world_year [output-directory]. Synthetic only."""

import hashlib
import json
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

from .world_store import SPECIES, WorldStore, pack

START = date(2025, 1, 1).toordinal()
KEYS = list(SPECIES)
KING = "common_kingfisher"


def visits(n):
    counts = {}
    if 2 <= n <= 24 or 215 <= n <= 250:
        counts[KING] = 8
    if 6 <= n <= 180:
        counts[KEYS[0]] = 30 if 25 <= n <= 50 else 2
    if 12 <= n <= 270:
        counts[KEYS[2]] = 4
    if n >= 310:
        counts.update({key: 3 for key in KEYS})
    return [
        dict(id=f"{n}:{key}:{i}", species=key, day=START + n)
        for key, v in counts.items()
        for i in range(v)
    ]


def components(g, land):
    remaining = set(land)
    sizes = []
    while remaining:
        stack = [remaining.pop()]
        size = 0
        while stack:
            size += 1
            for j in g.near[stack.pop()]:
                if j in remaining:
                    remaining.remove(j)
                    stack.append(j)
        sizes.append(size)
    return sizes


def run(args):
    import psutil
    from PIL import Image, ImageDraw

    bias, out, repeat = args
    with tempfile.TemporaryDirectory() as tmp:
        store = WorldStore(Path(tmp) / "year.sqlite")
        store.create(802, START)
        store.change("config", {"radial_bias": bias, "snapshot_interval": 7})
        g = store.grid
        store.change(
            "manual",
            {
                "seed": 802,
                "overrides": {},
                "stamps": [{"key": "crevice_rock", "x": 760, "y": 380}],
            },
        )
        inputs = [v for n in range(1, 366) for v in visits(n)]
        assert store.observe(inputs) == len(inputs) and store.observe(inputs) == 0
        for n in range(1, 366):
            store.conditions(
                START + n,
                "offline"
                if 100 <= n <= 124
                else "unknown"
                if 125 <= n <= 135
                else "online",
                {},
            )
        times = []
        changed = []
        peak = 0
        frames = []
        digests = []
        series = hashlib.sha256()
        prior = {}
        errors = {}
        wet_transfers = 0
        oldest = set()
        for n in range(1, 366):
            if n == 190:
                store.change("config", {"transition_rate": 0.17})
            t = time.perf_counter()
            store.advance(START + n)
            times.append((time.perf_counter() - t) * 1000)
            s = store.state()
            series.update(hashlib.sha256(pack(s)).digest())
            changed.append(sum(prior.get(i) != v for i, v in s["territory"].items()))
            wet_transfers += sum(
                bool(
                    g.rows[int(i)][2]
                    and v[0]
                    and v[2]
                    and v[0] != v[2]
                    and prior.get(i) != v
                )
                for i, v in s["territory"].items()
            )
            prior = s["territory"]
            assert changed[-1] <= s["config"]["change_budget"]
            if n == 1:
                assert not s["species"]
            if n == 99:
                frozen = {k: v["power"] for k, v in s["species"].items()}
            if 100 <= n <= 135:
                assert s["species"][KING]["power"] == frozen[KING]
            if n == 90:
                oldest = {
                    k
                    for k, v in s["artifacts"].items()
                    if v["lifecycle_state"] != "removed"
                }
            if n in (1, 7, 30, 90, 365):
                assert store.state(START + n) == s
                digests.append(hashlib.sha256(pack(s)).hexdigest())
                img = Image.new("RGB", (500, 360), "#24372d")
                d = ImageDraw.Draw(img)
                for i, (x, y, water, _, base, *_) in enumerate(g.rows):
                    key = s["territory"].get(str(i), [None])[0]
                    color = (
                        "#9caa83"
                        if not key
                        else tuple(
                            70 + v % 148
                            for v in hashlib.sha256(key.encode()).digest()[:3]
                        )
                    )
                    if water in ("open_water", "shallow_water"):
                        color = "#638d9b"
                    d.rectangle(
                        (x // 2 - 2, y // 2 - 2, x // 2 + 1, y // 2 + 1), fill=color
                    )
                for st in s["species"].values():
                    x, y = g.rows[st["adaptive_centroid"]][:2]
                    d.ellipse(
                        (x // 2 - 2, y // 2 - 2, x // 2 + 2, y // 2 + 2), fill="white"
                    )
                d.text((6, 6), f"day {n}   radial bias {bias}", fill="white")
                frames.append(img)
            peak = max(peak, psutil.Process().memory_info().rss)
        store.advance(START + 365)
        assert s == WorldStore(store.path).state(START + 365)
        assert len(s["species"]) == 50 and s["manual"]["stamps"]
        radial = []
        sizes = []
        perimeter = 0
        occupied = 0
        for key, st in s["species"].items():
            land = {int(i) for i, v in s["territory"].items() if v[0] == key}
            assert len(land) == st["actual"]
            errors[key] = st["area_error"]
            sizes += components(g, land)
            for i in land:
                from math import cos

                radial.append(cos(g.angle[i] - st["preferred_angle"]))
                perimeter += 4 - sum(j in land for j in g.near[i])
                occupied += 1
        with store.db() as db:
            counts = dict(db.execute("SELECT type,count(*) FROM events GROUP BY type"))
            blobs = list(db.execute("SELECT length(state) FROM snapshots"))
            log = db.execute("SELECT sum(length(delta)) FROM events").fetchone()[0]
            from .world_store import unpack

            movements = [
                unpack(row[0])
                for row in db.execute(
                    "SELECT delta FROM events WHERE type='CENTROID_MOVED'"
                )
            ]
        t = time.perf_counter()
        for n in (1, 7, 30, 90, 190, 365):
            store.state(START + n)
        replay = (time.perf_counter() - t) * 1000 / 6
        assert [
            hashlib.sha256(pack(store.state(START + n))).hexdigest()
            for n in (1, 7, 30, 90, 365)
        ] == digests
        if not repeat:
            sheet = Image.new("RGB", (1500, 720), "#24372d")
            for i, img in enumerate(frames):
                sheet.paste(img, (i % 3 * 500, i // 3 * 360))
            sheet.save(Path(out) / f"world-{bias:.2f}.png")
        return dict(
            bias=bias,
            ms_mean=statistics.mean(times),
            ms_p95=sorted(times)[346],
            rss_peak_bytes=peak,
            snapshot_mean_bytes=statistics.mean(x[0] for x in blobs),
            log_delta_bytes=log,
            replay_ms=replay,
            area_errors=errors,
            components=len(sizes),
            isolated=sizes.count(1),
            radial_cosine=statistics.mean(radial),
            perimeter_per_tile=perimeter / occupied,
            changed_mean=statistics.mean(changed),
            changed_max=max(changed),
            events=counts,
            river_owner_changes=wet_transfers,
            centroid_distance_tiles=sum(g.distance(a, b) for a, b, _ in movements),
            mean_improvement=statistics.mean(m[2] for m in movements)
            if movements
            else 0,
            day90_artifact_retention=sum(
                s["artifacts"][k]["lifecycle_state"] != "removed" for k in oldest
            )
            / max(1, len(oldest)),
            digests=digests,
            all_days_digest=series.hexdigest(),
        )


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "doc/world-year")
    out.mkdir(parents=True, exist_ok=True)
    args = [(v, str(out), False) for v in (0, 0.25, 0.5, 0.75, 1)] + [
        (0.5, str(out), True)
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run, args))
    assert results[2]["all_days_digest"] == results[-1]["all_days_digest"]
    (out / "metrics.json").write_text(
        json.dumps({"deterministic": True, "runs": results[:-1]}, indent=2), "utf8"
    )
    print("365 days x 6 OK", flush=True)
