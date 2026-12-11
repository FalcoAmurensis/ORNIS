"""Management behavior using generated JPEGs, ZIPs, and isolated SQLite databases."""

import io
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from PIL import Image


def client_for(tmp_path):
    # Training workflows may install only the project's base dependencies.
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from birdcam.server import create_app
    return TestClient(create_app(tmp_path, "test-key"))


API = "/api/v1"
AUTH = {"Authorization": "Bearer test-key"}


def test_observation_replay_filters_images_and_review(tmp_path):
    client = client_for(tmp_path)
    uid = str(uuid4())
    rgb = io.BytesIO()
    Image.new("RGB", (12, 8), "blue").save(rgb, "JPEG")
    item = {
        "observation_id": uid, "device_id": "edge-1",
        "started_at": "2026-12-02T08:01:23+09:00", "ended_at": "2026-12-02T08:01:26+09:00",
        "created_at": "2026-12-01T23:01:30Z", "frame_count": 4,
        "confidence": .45, "predicted_species_id": None,
        "top_k_predictions": [{"species_id": "birdcam:tree_sparrow", "name": "참새", "confidence": .45}],
        "detector_id": "det", "detector_version": "1", "classifier_id": "cls", "classifier_version": "2",
    }
    url = API + "/observations"

    def send(headers=AUTH, meta=None, jpeg=None):
        return client.post(url, data={"metadata": json.dumps(item if meta is None else meta)},
                           files={"image": ("edge.jpg", rgb.getvalue() if jpeg is None else jpeg, "image/jpeg")},
                           headers=headers)

    assert send({}).status_code == 401
    assert send(jpeg=b"broken").status_code == 422
    assert send(meta={**item, "device_id": "../outside"}).status_code == 422
    assert send(meta={**item, "started_at": "2026-12-01T12:00:00"}).status_code == 422
    assert send(meta={**item, "confidence": .9}).status_code == 422
    assert send(meta={**item, "predicted_species_id": "birdcam:wrong"}).status_code == 422
    assert send(meta={**item, "top_k_predictions": item["top_k_predictions"] * 2}).status_code == 422
    assert send(meta={**item, "top_k_predictions": [*item["top_k_predictions"],
                                                    {"species_id": "another", "confidence": .9}]}).status_code == 422
    with ThreadPoolExecutor(max_workers=3) as pool:
        for response in pool.map(lambda _: send(), range(3)):
            assert response.json() == {"observation_id": uid, "stored": True}
    assert send(meta={**item, "frame_count": 9}).status_code == 409
    entry = client.get(f"{url}/{uid}").json()
    assert "inference_runtime" not in entry
    # A row committed under the previous wire format must still match a repeated upload.
    legacy = dict(item, started_at="2026-12-01T23:01:23.000000Z", ended_at="2026-12-01T23:01:26.000000Z",
                  created_at="2026-12-01T23:01:30.000000Z")
    with sqlite3.connect(tmp_path / "birdcam.db") as db:
        stored = db.execute("SELECT metadata FROM observations WHERE observation_id=?", (uid,)).fetchone()[0]
    assert stored == json.dumps(legacy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    assert send(meta={**item, "inference_runtime": None}).json() == {"stored": True, "observation_id": uid}
    assert entry["started_at"] == "2026-12-01T23:01:23.000000Z"
    assert entry["review_status"] == "pending" and entry["predicted_species_id"] is None
    assert client.get(entry["image_url"]).content == rgb.getvalue()
    saved = tmp_path / "images" / "edge-1" / "2026-12-01" / (uid + ".jpg")
    saved.unlink()
    assert client.get(entry["image_url"]).status_code == 503
    assert send().status_code == 200 and saved.read_bytes() == rgb.getvalue()
    stat = client.get(API + "/statistics").json()
    assert (stat["observations"], stat["species"], stat["pending"]) == (1, 0, 1)
    assert stat["by_hour"] == [{"hour": "2026-12-01T23:00:00Z", "count": 1}]
    assert client.get(url, params={"started_from": "2026-12-02T00:00:00Z"}).json()["total"] == 0
    assert client.get(url, params={"min_confidence": .46}).json()["total"] == 0
    assert client.get(url, params={"device_id": "edge-1", "review_status": "pending", "max_confidence": .45,
                                   "limit": 1, "offset": 0}).json()["total"] == 1
    assert client.get(url, params={"offset": 1}).json()["items"] == []
    assert client.patch(f"{url}/{uid}/review", json={"status": "approved"}).status_code == 401
    for review in ({"status": "approved"}, {"status": "corrected", "species_id": "birdcam:another"}):
        updated = client.patch(f"{url}/{uid}/review", headers=AUTH, json=review).json()
        assert updated["review_status"] == review["status"]
        assert updated["predicted_species_id"] is None and updated["top_k_predictions"] == entry["top_k_predictions"]
    assert send().status_code == 200
    assert client.get(API + "/statistics").json()["pending"] == 0
    with sqlite3.connect(tmp_path / "birdcam.db") as con:
        assert con.execute("SELECT count(*) FROM reviews").fetchone()[0] == 2
        assert con.execute("SELECT count(*) FROM observations").fetchone()[0] == 1
    assert client_for(tmp_path).get(f"{url}/{uid}").json()["review"]["species_id"] == "birdcam:another"

    # Both start at exactly the local-day boundary. UUID breaks timestamp ties for stable paging.
    species_id = item["top_k_predictions"][0]["species_id"]
    new_ids = sorted([str(uuid4()), str(uuid4())])
    for new_id in new_ids:
        result = send(meta={**item, "observation_id": new_id, "predicted_species_id": species_id,
                            "started_at": "2026-12-02T09:00:00+09:00", "ended_at": "2026-12-02T09:00:01+09:00",
                            "created_at": "2026-12-02T00:00:02Z"})
        assert result.status_code == 200
    day = {"started_from": "2026-12-02T00:00:00Z", "started_to": "2026-12-03T00:00:00Z"}
    bounded = client.get(API + "/statistics", params=day).json()
    assert bounded == {"observations": 2, "species": 1, "pending": 2,
                       "by_hour": [{"hour": "2026-12-02T00:00:00Z", "count": 2}],
                       "by_species": [{"species_id": species_id, "name": "참새", "count": 2}]}
    assert client.get(url, params={"started_to": day["started_from"]}).json()["total"] == 1
    for i, new_id in enumerate(new_ids):
        page = client.get(url, params={**day, "species_id": species_id, "review_status": "pending",
                                       "limit": 1, "offset": i}).json()
        assert page["total"] == 2 and [row["observation_id"] for row in page["items"]] == [new_id]

    new_id = str(uuid4())
    cpu = {"executor": "onnxruntime", "provider": "CPUExecutionProvider"}
    trt = {"executor": "tensorrt", "engine_sha256": "c" * 64, "requested_precision": "fp16"}
    runtime = {"classifier": cpu, "detector": trt}
    meta = {**item, "observation_id": new_id, "inference_runtime": runtime}
    for _ in range(2):
        assert send(meta=meta).json() == {"stored": True, "observation_id": new_id}
    assert client.get(f"{url}/{new_id}").json()["inference_runtime"] == runtime
    pytorch = {"executor": "pytorch", "device": "cuda:0", "precision": "fp32"}
    mixed_id = str(uuid4())
    mixed = {**meta, "observation_id": mixed_id, "inference_runtime": {"classifier": pytorch, "detector": cpu}}
    for _ in range(2):
        assert send(meta=mixed).json() == {"stored": True, "observation_id": mixed_id}
    assert client.get(f"{url}/{mixed_id}").json()["inference_runtime"] == mixed["inference_runtime"]
    assert send(meta={**meta, "inference_runtime": {"detector": cpu}}).status_code == 409
    assert send(meta={**item, "inference_runtime": runtime}).status_code == 409
    for bad in ({}, {"detector": {"executor": "tensorrt"}}, {"extra": cpu},
                {"detector": {**trt, "engine_sha256": "invalid"}}):
        assert send(meta={**meta, "inference_runtime": bad}).status_code == 422


def test_registry_deployment_and_device_state(tmp_path):
    from birdcam.export import export_mock
    from birdcam.packages import pack_package

    root = tmp_path / "srv"
    client = client_for(root)
    paths = export_mock(tmp_path / "mock")
    keys = []
    for path in paths:
        archive = io.BytesIO()
        pack_package(path, archive)
        upload = {"package": ("model.zip", archive.getvalue(), "application/zip")}
        resp = client.post(API + "/models", files=upload, headers=AUTH)
        assert resp.status_code == 200, resp.text
        record = resp.json()
        keys.append(record["key"])
        assert client.post(API + "/models", files=upload, headers=AUTH).json() == record
        url = API + "/models/" + record["key"]
        assert client.get(url).json() == record
        assert client.get(url + "/manifest").json()["files"] == record["files"]
        assert client.get(url + "/download").status_code == 401
        assert client.get(url + "/download", headers=AUTH).content == archive.getvalue()
    assert len(client.get(API + "/models").json()["items"]) == 2
    assert len(client.get(API + "/species").json()["items"]) == 3
    assert client.post(API + "/models", headers=AUTH, files={"package": ("x", b"broken")}).status_code == 422
    assert client.get(API + "/models/" + keys[0].upper()).status_code == 404
    # Role and spelling remain consistent for all versions of an immutable model ID.
    classifier_manifest = paths[1] / "manifest.json"
    original = json.loads(classifier_manifest.read_text(encoding="utf-8"))
    for model_id in (original["model_id"].upper(), keys[0].split("@")[0]):
        classifier_manifest.write_text(json.dumps({**original, "model_id": model_id, "version": "1.1.0"}),
                                       encoding="utf-8")
        conflict = io.BytesIO()
        pack_package(paths[1], conflict)
        assert client.post(API + "/models", headers=AUTH,
                           files={"package": ("archive.zip", conflict.getvalue())}).status_code == 409
    assert len(client.get(API + "/models").json()["items"]) == 2
    dev = API + "/devices"
    target = dev + "/edge-1/desired-state"
    state = dev + "/edge-1/actual-state"
    assert client.get(target, headers=AUTH).json()["revision"] == 0
    heartbeat = {"device_id": "edge-1", "pending_count": 5, "metrics": {"cpu_percent": 1.0}}
    assert client.post(dev + "/heartbeat", headers=AUTH, json=heartbeat).status_code == 200
    assert client.put(target, headers=AUTH, json={"detector": keys[1], "classifier": None}).status_code == 422
    assert client.put(target, headers=AUTH, json={"detector": keys[0].upper(), "classifier": None}).status_code == 404
    first = client.put(target, headers=AUTH, json={"detector": keys[0], "classifier": keys[1]}).json()
    assert first["revision"] == 1
    assert client.get(dev).json()["items"][0]["deployment_status"] == "pending"
    active = {**first, "status": "active"}
    assert client.put(state, headers=AUTH, json={**active, "classifier": None}).status_code == 422
    assert client.put(state, headers=AUTH, json={**active, "status": "failed", "error": " "}).status_code == 422
    assert client.put(state, headers=AUTH, json=active).status_code == 200
    next_request = client.put(target, headers=AUTH, json={"detector": None, "classifier": keys[1]}).json()
    assert next_request["revision"] == 2 and client.put(state, headers=AUTH, json=active).status_code == 409
    rollback = {**active, "revision": 2, "status": "rolled_back", "error": "test candidate failed validation"}
    assert client.put(state, headers=AUTH, json=rollback).status_code == 200
    device = client_for(root).get(dev).json()["items"][0]
    assert device["online"] and device["metrics"] == heartbeat["metrics"] and device["pending_count"] == 5
    assert device["actual_state"]["classifier"] == keys[1] and device["deployment_status"] == "rolled_back"
    with sqlite3.connect(root / "birdcam.db") as con:
        con.execute("UPDATE devices SET last_heartbeat='2020-01-01T00:00:00.000000Z'")
    assert not client.get(dev).json()["items"][0]["online"]
