import json
import shutil
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("requests")

from birdcam.edge.capture import frames
from birdcam.edge.config import prepare_config
from birdcam.edge.deployment import ModelManager
from birdcam.edge.observation import Observations
from birdcam.edge.remote import upload_queue
from birdcam.edge.storage import EdgeStore
from birdcam.packages import pack_package

ROOT = Path(__file__).resolve().parents[1] / "Model/examples" / "birdcam-models"


def config(tmp_path):
    return prepare_config(
        {
            "device": {"id": "test-edge"},
            "capture": {"source": "synthetic", "frame_count": 18, "sample_fps": 2},
            "detector": {"model_package": ROOT / "detector/mock-detector/1.0.0"},
            "classifier": {
                "model_package": ROOT / "classifier/mock-classifier/1.0.0",
                "confidence_threshold": 0.8,
            },
            "observation": {"lost_timeout_sec": 2},
            "deployment": {"enabled": False},
            "sync": {"enabled": False},
        },
        tmp_path,
    )


def pipeline(cfg):
    store = EdgeStore(**cfg["storage"])
    return store, ModelManager(cfg, store, Observations(cfg, store))


def test_edge_opens_pre_provenance_backlog_and_preserves_replay(tmp_path):
    import concurrent.futures

    database = tmp_path / "observations.db"
    with sqlite3.connect(database) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""CREATE TABLE observations (
            observation_id TEXT PRIMARY KEY, device_id TEXT NOT NULL, started_at TEXT NOT NULL,
            ended_at TEXT NOT NULL, predicted_species_id TEXT, confidence REAL NOT NULL,
            top_k_predictions TEXT NOT NULL, image_path TEXT NOT NULL, detector_id TEXT NOT NULL,
            detector_version TEXT NOT NULL, classifier_id TEXT NOT NULL, classifier_version TEXT NOT NULL,
            frame_count INTEGER NOT NULL, created_at TEXT NOT NULL, sync_status TEXT NOT NULL DEFAULT 'pending',
            last_attempt REAL NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT)""")
        db.execute("""INSERT INTO observations VALUES ('old','edge','2026-12-01','2026-12-01',NULL,
            .1,'[]','old.jpg','det','1','cls','1',1,'2026-12-01','pending',0,2,'lost ACK')""")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        stores = list(pool.map(lambda _: EdgeStore(database, tmp_path / "images"), range(2)))
    for store in stores:
        (old, _), = store.replay(1)
        assert old["observation_id"] == "old" and "inference_runtime" not in old
        with store.connection() as db:
            row = db.execute("SELECT inference_runtime, attempts, last_error FROM observations").fetchone()
        assert tuple(row) == (None, 2, "lost ACK")


def test_temporal_events_durable_images_and_uncertain(tmp_path):
    cfg = config(tmp_path)
    store, manager = pipeline(cfg)
    for when, rgb in frames(cfg["capture"], threading.Event()):
        manager.process(when, rgb)
    manager.flush()
    rows = sorted(store.pending(), key=lambda row: row[0]["started_at"])
    assert [r[0]["frame_count"] for r in rows] == [4, 4]
    assert rows[0][0]["predicted_species_id"] != rows[1][0]["predicted_species_id"]
    for meta, image in rows:
        assert meta["created_at"] >= meta["ended_at"]
        assert meta["detector_id"] == "mock-detector"
        assert meta["classifier_version"] == "1.0.0"
        assert "inference_runtime" not in meta
        with Image.open(image) as saved:
            assert saved.format == "JPEG" and saved.width < 160
    gray = np.full((18, 20, 3), 210, dtype=np.uint8)
    for tick in (100, 100.5, 101):
        manager.process(tick, gray)
    manager.flush()
    uncertain = next(m for m, _ in store.pending() if m["predicted_species_id"] is None)
    assert len(uncertain["top_k_predictions"]) == 3
    assert uncertain["confidence"] == pytest.approx(1 / 3)


def test_single_frame_assignment_for_overlapping_birds(tmp_path):
    cfg = config(tmp_path)
    store, manager = pipeline(cfg)
    detector = manager.models["detector"]
    detector.detect = lambda image, threshold: [((0, 0, 9, 9), 0.9), ((7, 0, 17, 9), 0.8)]
    for tick in (0, 1, 2):
        manager.process(tick, np.full((10, 20, 3), 255, dtype=np.uint8))
    manager.flush()
    assert sorted(meta["frame_count"] for meta, _ in store.pending()) == [3, 3]


def test_queue_restart_and_retry(tmp_path):
    cfg = config(tmp_path)
    store, manager = pipeline(cfg)
    for when, rgb in frames(cfg["capture"], threading.Event()):
        manager.process(when, rgb)
    manager.flush()

    class Receiver:
        def __init__(self):
            self.ids = set()
            self.ack = False

        def upload(self, meta, image):
            assert image.is_file()
            self.ids.add(meta["observation_id"])
            if not self.ack:
                raise ValueError("ACK lost")

    remote = Receiver()
    upload_queue(store, remote, 100)
    assert store.pending_count() == 2
    restarted = EdgeStore(**cfg["storage"])
    remote.ack = True
    upload_queue(restarted, remote, 100)
    assert len(remote.ids) == 2 and restarted.pending_count() == 0
    with restarted.connection() as db:
        assert [r[0] for r in db.execute("SELECT attempts FROM observations")] == [2, 2]


def test_deployment_boundary_rollback_and_offline_restore(tmp_path):
    cfg = config(tmp_path)
    store, manager = pipeline(cfg)
    stop = threading.Event()
    rgb = np.full((18, 20, 3), [210, 0, 0], dtype=np.uint8)

    class Control:
        revision = 1

        def __init__(self):
            self.reports = []

        def desired(self):
            return {
                "revision": self.revision,
                "detector": None,
                "classifier": f"mock-classifier@1.0.{self.revision}",
            }

        def report(self, state):
            self.reports.append(state)

        def manifest(self, key):
            source = cfg["classifier"]["model_package"]
            manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
            manifest["version"] = key.split("@")[1]
            if self.revision == 2:
                manifest["architecture"] = "unimplemented-fixture"
            return manifest

        def download(self, key, path, stop):
            stage = tmp_path / key
            shutil.copytree(cfg["classifier"]["model_package"], stage)
            (stage / "manifest.json").write_text(json.dumps(self.manifest(key)), encoding="utf-8")
            pack_package(stage, path)

    remote = Control()
    manager.process(10, rgb)
    manager.poll(remote, stop)
    manager.process(11, rgb)
    manager.process(12, rgb)
    manager.flush()
    rows = sorted((m["classifier_version"], m["frame_count"]) for m, _ in store.pending())
    assert rows == [("1.0.0", 1), ("1.0.1", 2)]
    assert [r["status"] for r in remote.reports] == ["downloading", "validating", "activating", "active"]
    remote.revision = 2
    manager.poll(remote, stop)
    final = manager.actual()
    assert final["status"] == "rolled_back" and final["classifier"] == "mock-classifier@1.0.1"
    assert final["error"] and final["detector"] == "mock-detector@1.0.0"
    _, restarted = pipeline(cfg)
    assert restarted.actual() == final
    # A damaged local activation also falls back to the previous durable pair.
    (Path(manager.state["bindings"]["classifier"]["path"]) / "model.json").write_text("{}", encoding="utf-8")
    _, recovered = pipeline(cfg)
    assert recovered.actual()["classifier"] == "mock-classifier@1.0.0"
    assert recovered.actual()["status"] == "rolled_back"


def test_bootstrap_cache_and_registry_conflict(tmp_path):
    cfg = config(tmp_path)
    _, manager = pipeline(cfg)
    for role in ("detector", "classifier"):
        cfg[role]["model_package"] = tmp_path / "removed-external-mount"
    _, restarted = pipeline(cfg)
    assert restarted.actual() == manager.actual()

    class Collision:
        def desired(self):
            return {"revision": 1, "classifier": "mock-classifier@1.0.0", "detector": None}

        def manifest(self, key):
            return dict(manager.models["classifier"].manifest, architecture="different-runtime")

        def report(self, state):
            assert state["status"] == "failed"

    restarted.poll(Collision(), threading.Event())
    assert "identity conflict" in restarted.actual()["error"]
    assert restarted.actual()["classifier"] == "mock-classifier@1.0.0"


def test_missing_token_continues_locally(tmp_path, monkeypatch):
    from birdcam.edge.__main__ import run

    cfg = config(tmp_path)
    cfg["sync"]["enabled"] = True
    cfg["deployment"]["enabled"] = True
    monkeypatch.delenv("BIRDCAM_API_TOKEN", raising=False)
    assert run(cfg)["pending"] == 2
    with pytest.raises(ValueError, match="BIRDCAM_API_TOKEN"):
        run(cfg, sync_once=True)


def test_camera_retry_then_resume_and_release(tmp_path, monkeypatch):
    calls = []
    releases = []

    class Camera:
        def __init__(self, index):
            calls.append(index)

        def isOpened(self):
            return len(calls) == 2

        def read(self):
            return True, np.zeros((15, 20, 3), dtype=np.uint8)

        def release(self):
            releases.append(True)

    fake = SimpleNamespace(
        VideoCapture=Camera,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        COLOR_BGR2RGB=1,
        cvtColor=lambda rgb, _: rgb,
    )
    monkeypatch.setitem(sys.modules, "cv2", fake)
    cfg = dict(config(tmp_path)["capture"], source="webcam:0", retry_interval_sec=0.001)
    stream = frames(cfg, threading.Event())
    assert next(stream)[1] is None
    assert next(stream)[1].shape == (15, 20, 3)
    stream.close()
    assert calls == [0, 0] and len(releases) == 2


def test_image_and_generated_video_sampling(tmp_path):
    from birdcam.edge.__main__ import run

    cv2 = pytest.importorskip("cv2")
    cfg = config(tmp_path)["capture"]
    stop = threading.Event()
    rgb = np.full((24, 32, 3), [240, 32, 24], dtype=np.uint8)
    folder = tmp_path / "stills"
    folder.mkdir()
    for i in range(3):
        Image.fromarray(rgb).save(folder / f"{i}.png")
    stills = list(frames({**cfg, "source": str(folder)}, stop))
    assert len(stills) == 3 and stills[-1][0] - stills[0][0] == 1
    video = tmp_path / "procedural.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 8, (32, 24))
    assert writer.isOpened()
    try:
        for _ in range(16):
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    sampled = list(frames({**cfg, "source": str(video)}, stop))
    assert len(sampled) == 4 and sampled[-1][0] - sampled[0][0] == 1.5
    assert sampled[0][1][:, :, 0].mean() > 220
    local = config(tmp_path)
    local["capture"]["source"] = str(video)
    result = run(local)
    assert (result["frames"], result["pending"]) == (4, 1)
    (metadata, image), = EdgeStore(**local["storage"]).pending()
    assert metadata["frame_count"] == 4 and image.is_file()
