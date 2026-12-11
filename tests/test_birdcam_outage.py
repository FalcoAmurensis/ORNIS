"""Run the production CLI processes against each other through a real localhost outage."""

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import pytest


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        # A Windows venv launcher may own a separate interpreter process.
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False,
                       capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


@contextmanager
def process_at(module, arguments, env, log):
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", module, *arguments], stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, env=env, cwd=Path(__file__).resolve().parents[1],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            yield process
        finally:
            stop_process(process)


def test_edge_recovers_after_server_and_edge_restart(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    pytest.importorskip("python_multipart")
    requests = pytest.importorskip("requests")
    from birdcam.export import export_mock
    from birdcam.server.schemas import Observation

    with closing(socket.socket()) as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    obs_url = base + "/api/v1/observations"
    env = {**os.environ, "BIRDCAM_SERVER_DATA": str(tmp_path / "server_data"),
           "BIRDCAM_API_TOKEN": "generated-outage-test", "NO_PROXY": "127.0.0.1,localhost"}
    headers = {"Authorization": "Bearer " + env["BIRDCAM_API_TOKEN"]}
    db_path = tmp_path / "edge_data" / "observations.db"
    detector, classifier = export_mock(tmp_path / "models")
    config = tmp_path / "edge.toml"
    config.write_text(f"""
[device]
id = "outage-edge"
[capture]
source = "synthetic"
frame_count = 10
sample_fps = 20
eof = "loop"
[detector]
model_package = "{detector.relative_to(tmp_path).as_posix()}"
[classifier]
model_package = "{classifier.relative_to(tmp_path).as_posix()}"
[observation]
min_duration_sec = 0.05
lost_timeout_sec = 0.15
[sync]
server_url = "{base}"
retry_interval_sec = 0.15
heartbeat_interval_sec = 0.4
timeout_sec = 0.5
[deployment]
poll_interval_sec = 0.5
""", encoding="utf-8")

    def rows():
        if not db_path.is_file():
            return {}
        with closing(sqlite3.connect(db_path)) as con:
            try:
                return dict(con.execute("SELECT observation_id,sync_status FROM observations"))
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc):
                    return {}
                raise

    def wait_for(description, check, *processes):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if any(proc.poll() is not None for proc in processes):
                break
            try:
                value = check()
                if value:
                    return value
            except requests.RequestException:
                pass
            time.sleep(.08)
        logs = [f"{p.name}: {p.read_text(errors='replace')[-1400:]}" for p in tmp_path.glob("*.log")]
        pytest.fail(f"{description} did not complete. " + "\n".join(logs))

    server_args = ["birdcam.server:create_app", "--factory", "--host", "127.0.0.1", "--port", str(port)]
    edge_args = ["--config", str(config)]
    started = time.monotonic()
    with ExitStack() as stack, requests.Session() as http:
        http.trust_env = False

        def launch(module, arguments, name):
            return stack.enter_context(process_at(module, arguments, env, tmp_path / (name + ".log")))

        def healthy():
            return http.get(base + "/health", timeout=.5).status_code == 200

        server = launch("uvicorn", server_args, "server-1")
        wait_for("initial server startup", healthy, server)
        edge = launch("birdcam.edge", edge_args, "edge-1")
        online_ids = wait_for("online upload", lambda: {k for k, v in rows().items() if v == "synced"}, edge, server)
        reviewed_id = sorted(online_ids)[0]
        detail = http.get(f"{obs_url}/{reviewed_id}", timeout=2).json()
        metadata = {key: detail[key] for key in Observation.model_fields if key in detail}
        photo = http.get(base + detail["image_url"], timeout=2).content
        correction = {"status": "corrected", "species_id": "birdcam:brown_eared_bulbul"}
        review_url = f"{obs_url}/{reviewed_id}/review"
        assert http.patch(review_url, json=correction, headers=headers, timeout=2).status_code == 200
        stop_process(server)
        went_offline = time.monotonic()
        before = set(rows())
        offline = wait_for("new visits during server outage", lambda: (
            new if len(new := {k for k, v in rows().items() if v == "pending"} - before) >= 2 else None
        ), edge)
        stop_process(edge)
        old_ids = set(rows())

        # Same DB/model cache and a fresh Edge process. After one additional visit it
        # keeps its background workers alive while the server is still unavailable.
        edge = launch("birdcam.edge", [*edge_args, "--max-frames", "10", "--watch"], "edge-2")
        restarted = wait_for("new offline visit after edge restart", lambda: set(rows()) - old_ids, edge)
        assert offline <= {k for k, v in rows().items() if v == "pending"}
        recovery_started = time.monotonic()
        server = launch("uvicorn", server_args, "server-2")
        wait_for("restored server startup", healthy, server, edge)
        wait_for("automatic queue drain", lambda: set(rows().values()) == {"synced"}, server, edge)
        drained = time.monotonic()
        # Repeat an acknowledged multipart request as if the network lost its ACK.
        duplicate = http.post(obs_url, headers=headers, data={"metadata": json.dumps(metadata)},
                              files={"image": ("observation.jpg", photo, "image/jpeg")}, timeout=2)
        assert duplicate.json() == {"observation_id": reviewed_id, "stored": True}
        page = http.get(obs_url, timeout=2).json()
        assert {row["observation_id"] for row in page["items"]} == set(rows())
        assert page["total"] == len(rows()) and offline | restarted <= set(rows())
        final = http.get(f"{obs_url}/{reviewed_id}", timeout=2).json()
        assert final["predicted_species_id"] == detail["predicted_species_id"]
        assert final["review"]["species_id"] == correction["species_id"] and final["review_status"] == "corrected"
        assert http.get(base + final["image_url"], timeout=2).content == photo
        print(f"online_synced={len(online_ids)} created_during_outage={len(offline)} "
              f"created_after_edge_restart={len(restarted)} server_total={page['total']} final_pending=0 "
              f"initial_s={went_offline-started:.2f} offline_s={recovery_started-went_offline:.2f} "
              f"recovery_s={drained-recovery_started:.2f}")
