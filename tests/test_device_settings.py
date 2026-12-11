import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from birdcam.common.device_settings import current
from birdcam.edge.config import load_config
from birdcam.edge.settings import Settings
from birdcam.server import create_app


def config(tmp):
    cfg = load_config(Path(__file__).resolve().parents[1] / "Edge/configs/jetson-trt.toml")
    cfg["storage"]["database"] = tmp / "edge.db"
    return cfg


def test_offline_request_conflict_and_reconnect(tmp_path):
    client = TestClient(create_app(tmp_path / "management", "test-token"))
    auth = {"Authorization": "Bearer test-token"}
    path = "/api/v1/devices/test/settings"
    vals = current(config(tmp_path))
    assert client.get(path).status_code == 401
    client.post("/api/v1/devices/heartbeat", headers=auth, json={"device_id":"test","pending_count":3}).raise_for_status()
    assert client.get(path, headers=auth).json()["report"] is None
    initial = {"revision":0, "values":vals, "sources":["synthetic","csi"], "status":"active"}
    client.put(path+"/report", headers=auth, json=initial).raise_for_status()
    candidate = vals | {"capture.source":"csi:0"}
    bad = candidate | {"sync.batch_size":0}
    assert client.put(path,headers=auth,json={"revision":0,"values":bad}).status_code == 422
    assert client.put(path,headers=auth,json={"revision":0,"values":candidate}).json()["revision"] == 1
    assert client.put(path,headers=auth,json={"revision":0,"values":vals}).status_code == 409
    # A reconnect with the last applied revision retrieves the saved request.
    repeated = client.put(path+"/report",headers=auth,json=initial).json()
    assert repeated == {"revision":1,"values":candidate}
    client.put(path+"/report",headers=auth,json=initial | repeated).raise_for_status()
    assert client.get(path, headers=auth).json()["report"]["values"] == candidate


def test_failed_camera_reopens_previous_and_restores_settings(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    settings = Settings(cfg)
    opened = []
    def stream(capture, stop):
        opened.append(capture["source"])
        if capture["source"] == "csi:1":
            raise OSError("capture.source: missing CSI camera")
        while not stop.is_set():
            yield 100, object()
    monkeypatch.setattr("birdcam.edge.settings.managed_frames",stream)
    closed = []
    manager = SimpleNamespace(lock=threading.Lock(), observations=SimpleNamespace(flush=lambda **kw:closed.append(kw)))
    stop = threading.Event()
    live = settings.observe(manager,SimpleNamespace(timeout=5),stop)
    next(live)
    values = current(cfg) | {"sync.batch_size":9}
    settings.request = {"revision":1,"values":values}
    next(live)
    assert opened == ["synthetic"] and not closed
    settings.request = {"revision":2,"values":values | {"capture.source":"csi:1"}}
    next(live)
    assert opened == ["synthetic","csi:1","synthetic"]
    assert closed == [{"preserve":True}]
    assert "missing CSI" in settings.error
    restored = Settings(config(tmp_path))
    assert restored.revision == 2 and current(restored.cfg) == values
    stop.set()
    with pytest.raises(StopIteration):
        next(live)
