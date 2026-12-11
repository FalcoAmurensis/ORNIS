"""Provision an empty Edge through its real HTTP client, then restart from disk."""

import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

requests = pytest.importorskip("requests")
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")

from birdcam.edge.__main__ import run
from birdcam.edge.config import prepare_config
from birdcam.edge.storage import EdgeStore
from birdcam.export import export_mock
from birdcam.packages import pack_package
from birdcam.server import create_app


@pytest.mark.parametrize("real", [
    False, pytest.param(True, marks=pytest.mark.skipif(
        os.getenv("BIRDCAM_REGISTRY_ONNX_TEST") != "1", reason="requires release ONNX bundles and CPU runtime")),
    pytest.param("v2", marks=pytest.mark.skipif(
        os.getenv("BIRDCAM_REGISTRY_V2_TEST") != "1", reason="requires real v2 packages and Torch/ORT")),
], ids=["mock", "release-onnx", "v2-mixed"])
def test_empty_device_joins_downloads_and_restarts_offline(tmp_path, monkeypatch, real):
    token = "local-registry-join"
    monkeypatch.setenv("BIRDCAM_API_TOKEN", token)
    monkeypatch.delenv("BIRDCAM_SERVER_URL", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    headers = {"Authorization": "Bearer " + token}
    if real:
        import numpy as np
        from PIL import Image

        models = Path(__file__).resolve().parents[1] / "models"
        archives = [models / "bird-detect-v0-onnx-0.1.1.zip", models / "birdcam-b0-onnx-1.0.1.zip"]
        if real == "v2":
            archives = []
            for name in ("detector/bird-detect-v0/2.0.0", "classifier/birdcam-b0/2.0.0",
                         "classifier/efficientnet-b2-ce-s42/1.0.0"):
                archive = tmp_path / ((models / name).parent.name + ".zip")
                pack_package(models / name, archive)
                archives.append(archive)
        source = tmp_path / "noise.png"
        Image.fromarray(np.random.default_rng(41).integers(0, 256, (179, 317, 3), dtype=np.uint8)).save(source)
    else:
        archives = []
        for folder in export_mock(tmp_path / "server-input"):
            archive = tmp_path / (folder.parent.name + ".zip")
            pack_package(folder, archive)
            archives.append(archive)
        source = "synthetic"

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    base = f"http://127.0.0.1:{listener.getsockname()[1]}"
    api = base + "/api/v1"
    app = create_app(tmp_path / "server-data", token)
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    stop = threading.Event()
    cfg = prepare_config({
        "device": {"id": "empty-board"}, "capture": {"source": str(source), "frame_count": 5},
        "detector": {"confidence_threshold": .000065 if real else .5},
        "classifier": {"confidence_threshold": .7, "top_k": 3}, "observation": {"min_duration_sec": 0},
        "runtime": {"device": "cpu"},
        "sync": {"server_url": base, "heartbeat_interval_sec": .1, "timeout_sec": 1},
        "deployment": {"bootstrap": "registry", "activation_mode": "unload_first", "poll_interval_sec": .1},
    }, tmp_path / "edge")
    if real == "v2":
        cfg["detector"]["backend"] = "onnxruntime"
        cfg["classifier"]["backend"] = "pytorch"

    def wait(check):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if check():
                return
            time.sleep(.05)
        pytest.fail("Timed out waiting for registry or deployment state")

    def device_status():
        rows = requests.get(api + "/devices", timeout=2).json()["items"]
        return rows[0].get("deployment_status") if rows else None

    target = {}
    try:
        wait(lambda: server.started)
        for role, archive in zip(("detector", "classifier"), archives):
            with archive.open("rb") as f:
                result = requests.post(api + "/models", headers=headers, files={"package": (archive.name, f)}, timeout=10)
            result.raise_for_status()
            target[role] = result.json()["key"]
        with ThreadPoolExecutor(max_workers=1) as worker:
            running = worker.submit(run, cfg, stop=stop)
            try:
                wait(lambda: device_status() == "pending")
                url = api + "/devices/empty-board/desired-state"
                requests.put(url, headers=headers, json={**target, "classifier": None}, timeout=2).raise_for_status()
                wait(lambda: device_status() == "failed")
                assert not cfg["deployment"]["cache"].exists()
                requests.put(url, headers=headers, json=target, timeout=2).raise_for_status()
                online = running.result(timeout=35)
            finally:
                stop.set()
        assert online["actual"]["status"] == device_status() == "active"
        assert online["pending"] == 0
        page = requests.get(api + "/observations", timeout=3).json()
        assert page["total"] > 0
        if real:
            detail = requests.get(api + "/observations/" + page["items"][0]["observation_id"], timeout=2).json()
            assert detail["inference_runtime"]["detector"]["provider"] == "CPUExecutionProvider"
            expected_versions = ("2.0.0", "2.0.0") if real == "v2" else ("0.1.1", "1.0.1")
            assert (detail["detector_version"], detail["classifier_version"]) == expected_versions
            assert detail["predicted_species_id"] is None
        if real == "v2":
            from birdcam.edge.deployment import ModelManager
            from birdcam.edge.observation import Observations
            from birdcam.edge.remote import Remote

            with archives[2].open("rb") as stream:
                response = requests.post(api + "/models", headers=headers,
                                         files={"package": (archives[2].name, stream)}, timeout=30)
            response.raise_for_status()
            target["classifier"] = response.json()["key"]
            response = requests.put(url, headers=headers,
                                    json={"detector": None, "classifier": target["classifier"]}, timeout=2)
            response.raise_for_status()
            store = EdgeStore(**cfg["storage"])
            manager = ModelManager(cfg, store, Observations(cfg, store))
            try:
                detector = manager.models["detector"]
                manager.poll(Remote(cfg), threading.Event())
                assert manager.models["detector"] is detector
                assert manager.actual()["status"] == "active"
                assert manager.actual()["classifier"] == target["classifier"]
            finally:
                manager.close()
    finally:
        stop.set()
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()

    monkeypatch.delenv("BIRDCAM_API_TOKEN")
    offline = run(cfg)
    assert offline["pending"] > 0
    assert all(offline["actual"][role] == target[role] for role in target)
    assert EdgeStore(**cfg["storage"]).pending_count() == offline["pending"]
    if real == "v2":
        records = list(EdgeStore(**cfg["storage"]).pending())
        assert all(row["classifier_id"] == "efficientnet-b2-ce-s42" and image.is_file() for row, image in records)
        runtime = {"detector": {"executor": "onnxruntime", "provider": "CPUExecutionProvider"},
                   "classifier": {"executor": "pytorch", "device": "cpu", "precision": "fp32"}}
        assert detail["inference_runtime"] == runtime
        assert all(row["inference_runtime"] == runtime for row, _ in records)
        print(f"HTTP v2 provisioning + classifier-only switch + offline restart: {target}, pending={len(records)}")
