"""Regression tests for Atlas transaction boundaries and ecological invariants."""

import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from Atlas.tools.ornis.world_admin import resimulate
from Atlas.tools.ornis.world_engine import angle_delta, terrain
from Atlas.tools.ornis.world_service import sync_birdcam
from Atlas.tools.ornis.world_store import SPECIES, WorldStore

DAY = date(2025, 1, 1).toordinal()


class PersistentWorldTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "world.sqlite"
        self.store = WorldStore(self.path)

    def test_first_fifty_and_concurrent_catchup(self):
        store = self.store
        store.create(802, DAY)
        store.observe([dict(id=k, day=DAY + 1, species=k) for k in SPECIES])
        store.conditions(DAY + 1, "online", {})
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(store.advance, [DAY + 1, DAY + 1]))
        s = store.state()
        self.assertEqual(len(s["species"]), 50)
        self.assertEqual(sum(v["settled"] for v in s["species"].values()), 50)
        self.assertLessEqual(sum(v["actual"] for v in s["species"].values()), 64)
        self.assertTrue(all(not store.grid.rows[int(i)][6] for i in s["territory"]))
        for k in ("SPECIES_FIRST_OBSERVED", "CENTROID_CREATED"):
            self.assertEqual(
                sum(v["event_type"] == k for v in store.history(limit=1000)), 50
            )
        self.assertEqual(
            sum(
                v["event_type"] == "SIMULATION_TICK" for v in store.history(limit=1000)
            ),
            1,
        )
        self.assertAlmostEqual(angle_delta(0.01, 6.28), 0.013185307, places=6)

    def test_readonly_birdcam_feed_and_locked_land(self):
        s = self.store
        s.create(802, DAY)
        path = self.path.with_name("camera.sqlite")
        with sqlite3.connect(path) as con:
            con.executescript("""
                CREATE TABLE observations(observation_id TEXT,started_at TEXT,predicted_species_id TEXT,review_status TEXT,metadata TEXT);
                CREATE TABLE reviews(id INTEGER,observation_id TEXT,species_id TEXT);
                INSERT INTO observations VALUES('camera','2025-01-01T16:00:00Z','birdcam:japanese_tit','corrected','{"ended_at":"2025-01-01T16:00:02Z"}');
                INSERT INTO reviews VALUES(1,'camera','birdcam:tree_sparrow');
            """)
        con.close()
        before = path.read_bytes()
        sync_birdcam(s, path)
        sync_birdcam(s, path)
        self.assertEqual(path.read_bytes(), before)
        zones = {f"{x},{y}": "locked" for x, y, *_ in s.grid.rows}
        s.change("manual", {"seed": 802, "overrides": {}, "zones": zones})
        s.advance(DAY + 1)
        self.assertIsNone(s.state()["species"]["tree_sparrow"]["origin_centroid"])
        self.assertFalse(s.state()["territory"])
        s.change("manual", {"seed": 802, "overrides": {}})
        s.conditions(DAY + 2, "online", {})
        s.advance(DAY + 2)
        self.assertGreater(s.state()["species"]["tree_sparrow"]["actual"], 0)
        with s.db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM visits").fetchone()[0], 1)
            a, b = db.execute("SELECT start,end FROM visit_times").fetchone()
            self.assertEqual(b - a, 2000)

    def test_weather_and_coverage_have_independent_clocks(self):
        s = self.store
        s.create(802, DAY)
        s.conditions(DAY + 1, None, {"kind": "snow", "observedAt": 20})
        s.conditions(DAY + 1, "offline", None)
        s.conditions(DAY + 1, None, {"kind": "dry", "observedAt": 10})
        s.advance(DAY + 1)
        self.assertEqual(s.state()["coverage"], "offline")
        self.assertEqual(s.state()["environment"]["kind"], "snow")
        past = s.frame(DAY)
        self.assertTrue(all(past["floors"]))
        self.assertEqual(past["floors"], WorldStore(self.path).frame(DAY)["floors"])

    def test_killed_writer_restarts_once(self):
        self.store.create(802, DAY)
        self.store.observe([dict(id="one", species="tree_sparrow", day=DAY + 1)])
        script = (
            "import sys,os;from Atlas.tools.ornis.world_store import WorldStore;"
            "s=WorldStore(sys.argv[1]);s._save=lambda *args:os._exit(11);s.advance(int(sys.argv[2]))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script, str(self.path), str(DAY + 1)], check=False
        )
        self.assertEqual(proc.returncode, 11)
        store = WorldStore(self.path)
        self.assertEqual(store.info()["day"], DAY)
        self.assertEqual(len(store.history()), 1)
        store.advance(DAY + 1)
        self.assertEqual(store.state()["species"]["tree_sparrow"]["power"], 1)
        self.assertEqual(
            store.observe([dict(id="one", species="tree_sparrow", day=DAY + 1)]), 0
        )

    def test_late_data_pending_edits_and_replay(self):
        s = self.store
        s.create(802, DAY)
        s.change("config", {"snapshot_interval": 9})
        s.advance(DAY + 2)
        past = s.state(DAY + 2)
        s.observe([dict(id="late", species="common_kingfisher", day=DAY + 1)])
        s.schedule("config", {"radial_bias": 1}, DAY + 3, "2025-01-04T10:00:00+09:00")
        edit = {
            "seed": 802,
            "stamps": [{"key": "crevice_rock", "x": 800, "y": 320}],
            "overrides": {},
        }
        s.schedule("manual", edit, DAY + 3, "2025-01-04T10:01:00+09:00")
        self.assertEqual(s.frame()["manual"], edit)
        self.assertEqual(s.state(DAY + 2), past)
        s.advance(DAY + 5)
        self.assertEqual(s.state(DAY + 2), past)
        st = s.state(DAY + 3)
        self.assertEqual(st["species"]["common_kingfisher"]["power"], 1)
        self.assertEqual(st["manual"], edit)
        with self.assertRaises(ValueError):
            s.change("config", {"radial_bias": 1.001})
        replica = WorldStore(self.path.with_name("replay.sqlite"))
        resimulate(self.path, replica)
        for d in range(6):
            self.assertEqual(s.state(DAY + d), replica.state(DAY + d))

    def test_migration_decay_recovery_and_environment(self):
        rows = terrain(802)
        points = [
            i for i, r in enumerate(rows) if not r[6] and r[5] > 0.25 and not r[2]
        ][::50][:4]
        keys = ["broadleaf_tree", "tall_grass", "crevice_rock", "stick_nest"]
        legacy = dict(
            cells=[[x, y, None, "meadow", "short_grass"] for x, y, *_ in rows],
            props=[
                dict(x=rows[i][0], y=rows[i][1], key=k) for i, k in zip(points, keys)
            ],
            manual=dict(seed=802, overrides={}, stamps=[]),
        )
        s = self.store
        s.create(802, DAY, legacy)
        initial = s.state()
        self.assertEqual(len(s.history()), 1)
        self.assertEqual(len(initial["artifacts"]), 4)
        self.assertTrue(all(x == "short_grass" for x in s.frame()["floors"]))
        with self.assertRaises(ValueError):
            s.state(DAY - 1)
        protected = {
            "seed": 802,
            "overrides": {},
            "stamps": [
                {"key": "stick_nest", "x": rows[points[3]][0], "y": rows[points[3]][1]}
            ],
        }
        s.change("manual", protected)
        for obj in initial["artifacts"].values():
            s.change(
                "object",
                dict(id=obj["artifact_id"], overrides={"suitability": 1, "grace": 0}),
            )
        for d in range(1, 9):
            s.conditions(
                DAY + d,
                "offline" if d == 3 else "online",
                {"kind": "snow"} if d == 4 else {},
            )
            s.advance(DAY + d)

        def obj(day, n):
            return s.state(DAY + day)["artifacts"][f"{DAY}:{points[n]}"]

        self.assertLess(obj(8, 1)["condition"], obj(8, 0)["condition"])
        self.assertEqual(obj(8, 2)["condition"], 1)
        self.assertEqual(obj(8, 3)["condition"], 1)
        self.assertEqual(obj(3, 1)["condition"], obj(2, 1)["condition"])
        self.assertEqual(s.state(DAY + 4)["environment"], {"kind": "snow"})
        s.change(
            "object", dict(id=obj(8, 1)["artifact_id"], overrides={"suitability": 0})
        )
        s.advance(DAY + 9)
        self.assertEqual(obj(9, 1)["lifecycle_state"], "recovering")
        self.assertGreater(obj(9, 1)["condition"], obj(8, 1)["condition"])
        self.assertTrue(
            any(e["event_type"] == "ARTIFACT_RECOVERED" for e in s.history())
        )
        self.assertEqual(s.state()["manual"], protected)
