"""Edge resource policies exercised with local SQLite and deterministic model packages."""

import threading
import weakref
from pathlib import Path

import numpy as np
import pytest

requests = pytest.importorskip("requests")

from test_birdcam_edge import config, pipeline

from birdcam.edge.deployment import ModelRecoveryError
from birdcam.edge.remote import Remote, upload_queue
from birdcam.export import export_mock
from birdcam.packages import pack_package, validate_package


class Registry:
    def __init__(self, packages):
        self.target = {"revision": 1, "detector": None, "classifier": None}
        self.packages = {}
        self.reports = []
        for path in packages:
            manifest = validate_package(path)
            key = f"{manifest['model_id']}@{manifest['version']}"
            self.target[manifest["role"]] = key
            self.packages[key] = path

    def desired(self):
        return self.target

    def manifest(self, key):
        return validate_package(self.packages[key])

    def download(self, key, path, stop):
        pack_package(self.packages[key], path)

    def report(self, state):
        self.reports.append(state)


def test_managed_bindings_recover_under_unchanged_role_executor_pins(tmp_path):
    cfg = config(tmp_path)
    cfg["deployment"]["enabled"] = True
    for role in ("detector", "classifier"):
        cfg[role]["backend"] = "mock"
    store, manager = pipeline(cfg)
    initial = manager.actual()
    manager.poll(Registry(export_mock(tmp_path / "registry", "2.0.0")), threading.Event())
    bindings = manager.state["bindings"]
    assert manager.actual()["classifier"] == "mock-classifier@2.0.0"
    manager.close()
    (Path(bindings["classifier"]["path"]) / "model.json").write_bytes(b"damaged")
    persisted = store.load_state(cfg["device"]["id"])
    # A changed execution policy must get an explicit startup error and leave
    # the last active pair in the database for recovery.
    cfg["classifier"]["backend"] = "onnxruntime"
    with pytest.raises(ValueError):
        pipeline(cfg)
    assert store.load_state(cfg["device"]["id"]) == persisted
    cfg["classifier"]["backend"] = "mock"
    _, recovered = pipeline(cfg)
    assert recovered.actual()["status"] == "rolled_back"
    for role in ("detector", "classifier"):
        assert recovered.actual()[role] == initial[role]
    recovered.close()


def test_unload_first_keeps_only_the_live_pair(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg["deployment"]["activation_mode"] = "unload_first"
    store, manager = pipeline(cfg)
    live = weakref.WeakSet(manager.models.values())
    versions = []
    original_load = manager.load

    def load(*args, **kwargs):
        model = original_load(*args, **kwargs)
        live.add(model)
        versions.append((args[0], model.manifest["version"], len(live)))
        return model

    monkeypatch.setattr(manager, "load", load)
    remote = Registry(export_mock(tmp_path / "registry", "2.0.0"))
    stop = threading.Event()
    red = np.full((24, 24, 3), [211, 10, 0], dtype=np.uint8)
    manager.process(40, red)
    manager.poll(remote, stop)
    manager.process(42, red)
    manager.process(43, red)
    manager.flush()
    assert versions == [("detector", "2.0.0", 1), ("classifier", "2.0.0", 2)]
    assert remote.reports[-1]["status"] == "active"
    assert sorted(
        (m["detector_version"], m["classifier_version"], m["frame_count"]) for m, _ in store.pending()
    ) == [("1.0.0", "1.0.0", 1), ("2.0.0", "2.0.0", 2)]

    # Replace just the classifier while retaining the working detector object.
    detector = manager.models["detector"]
    _, classifier = export_mock(tmp_path / "registry", "3.0.0")
    second = Registry([classifier])
    second.target["revision"] = 2
    manager.poll(second, stop)
    assert versions[-1] == ("classifier", "3.0.0", 2)
    assert manager.models["detector"] is detector
    assert manager.actual()["classifier"] == "mock-classifier@3.0.0"


@pytest.mark.parametrize("restore_fails", [False, True])
def test_unload_first_reload_or_stop(tmp_path, monkeypatch, restore_fails):
    cfg = config(tmp_path)
    cfg["deployment"]["activation_mode"] = "unload_first"
    store, manager = pipeline(cfg)
    old = dict(manager.state["bindings"])
    current = weakref.WeakSet(manager.models.values())
    peaks = []
    original_load = manager.load

    def load(role, path, *args, **kwargs):
        model = original_load(role, path, *args, **kwargs)
        current.add(model)
        peaks.append(len(current))
        if role == "classifier" and (model.manifest["version"] == "2.0.0" or restore_fails):
            raise RuntimeError(f"simulated load failure of {role}")
        return model

    monkeypatch.setattr(manager, "load", load)
    remote = Registry(export_mock(tmp_path / "registry", "2.0.0"))
    stop = threading.Event()
    manager.poll(remote, stop)
    assert max(peaks) == 2
    assert store.load_state(cfg["device"]["id"])["bindings"] == old
    actual = remote.reports[-1]
    if restore_fails:
        assert stop.is_set() and actual["status"] == "failed"
        assert actual["detector"] is None and actual["classifier"] is None
        with pytest.raises(ModelRecoveryError, match="could not be restored"):
            manager.process(41, np.zeros((3, 3, 3), dtype=np.uint8))
    else:
        assert not stop.is_set() and actual["status"] == "rolled_back"
        assert {role: actual[role] for role in old} == {role: item["key"] for role, item in old.items()}
    _, offline = pipeline(cfg)
    assert len(offline.models) == 2 and offline.actual()["classifier"] == old["classifier"]["key"]


def test_unload_first_rejects_damaged_rollback_before_eviction(tmp_path):
    cfg = config(tmp_path)
    cfg["deployment"]["activation_mode"] = "unload_first"
    _, manager = pipeline(cfg)
    live = manager.models["classifier"]
    path = Path(manager.state["bindings"]["classifier"]["path"])
    manifest = validate_package(path)
    (path / manifest["model_file"]).write_text("{}", encoding="utf-8")
    _, classifier = export_mock(tmp_path / "registry", "2.0.0")
    remote = Registry([classifier])
    manager.poll(remote, threading.Event())
    assert remote.reports[-1]["status"] == "rolled_back"
    assert manager.models["classifier"] is live and manager.fatal_error is None


def test_rejected_activation_leaves_original_models_resident(tmp_path):
    cfg = config(tmp_path)
    cfg["deployment"]["activation_mode"] = "unload_first"
    _, manager = pipeline(cfg)
    originals = manager.models.copy()

    class Superseded(Registry):
        def report(self, state):
            if state["status"] == "activating":
                raise requests.HTTPError("superseded")
            super().report(state)

    manager.poll(Superseded(export_mock(tmp_path / "registry", "2.0.0")), threading.Event())
    assert manager.models == originals


@pytest.mark.parametrize("mode", ["staged", "unload_first"])
def test_native_backend_resources_close_exactly_once(tmp_path, monkeypatch, mode):
    from birdcam.edge import deployment

    cfg = config(tmp_path)
    cfg["deployment"]["activation_mode"] = mode
    original_factory = deployment.load_backend
    closed = []

    def load_tracked(*args):
        backend = original_factory(*args)
        record = {"version": backend.manifest["version"], "closed": 0}
        closed.append(record)

        def close():
            record["closed"] += 1

        def fail_smoke():
            raise RuntimeError("native smoke failure")

        backend.close = close
        if backend.manifest["role"] == "classifier" and record["version"] == "2.0.0":
            backend.smoke_test = fail_smoke
        return backend

    monkeypatch.setattr(deployment, "load_backend", load_tracked)
    _, manager = pipeline(cfg)
    bad = Registry(export_mock(tmp_path / "registry", "2.0.0"))
    manager.poll(bad, threading.Event())
    assert bad.reports[-1]["status"] == "rolled_back"
    assert all(row["closed"] == 1 for row in closed if row["version"] == "2.0.0")
    good = Registry(export_mock(tmp_path / "registry", "3.0.0"))
    good.target["revision"] = 2
    manager.poll(good, threading.Event())
    assert good.reports[-1]["status"] == "active"
    assert [r["version"] for r in closed if not r["closed"]] == ["3.0.0", "3.0.0"]
    manager.close()
    manager.close()
    assert all(r["closed"] == 1 for r in closed)


def test_server_url_environment_precedence(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    cfg["sync"]["server_url"] = "http://127.0.0.1:8000"
    monkeypatch.setenv("BIRDCAM_API_TOKEN", "test")
    monkeypatch.setenv("BIRDCAM_SERVER_URL", "http://host.example:8100/")
    assert Remote(cfg).url == "http://host.example:8100/api/v1"
    monkeypatch.delenv("BIRDCAM_SERVER_URL")
    assert Remote(cfg).url == "http://127.0.0.1:8000/api/v1"


def test_paged_replay_attempts_each_starting_row_once(tmp_path, monkeypatch):
    store, _ = pipeline(config(tmp_path))

    # Metadata-only SQL fixtures isolate page size and ordering from JPEG encoding.
    def insert(ids):
        with store.connection() as db:
            db.executemany(
                """INSERT INTO observations (
                observation_id, device_id, started_at, ended_at, predicted_species_id, confidence,
                top_k_predictions, image_path, detector_id, detector_version, classifier_id,
                classifier_version, frame_count, created_at) VALUES (
                ?, 'board', 't', 't', NULL, 0.1, '[]', 'placeholder.jpg',
                'det', '1', 'cls', '1', 1, 't')""",
                [(i,) for i in ids],
            )

    original = [f"visit-{n}" for n in range(70)]
    insert(original)
    pages = []
    decoder = store._upload_items

    def batches(rows):
        pages.append(len(rows))
        yield from decoder(rows)

    monkeypatch.setattr(store, "_upload_items", batches)

    class Receiver:
        def __init__(self):
            self.attempts = []

        def upload(self, meta, path):
            assert "position" not in meta
            self.attempts.append(meta["observation_id"])
            if len(self.attempts) == 2:
                insert(["created-during-upload"])
                response = requests.Response()
                response.status_code = 409
                raise requests.HTTPError(response=response)

    receiver = Receiver()
    upload_queue(store, receiver, 8, replay=True)
    assert pages == [8] * 8 + [6] and receiver.attempts == original
    assert {m["observation_id"] for m, _ in store.pending()} == {
        original[1],
        "created-during-upload",
    }
