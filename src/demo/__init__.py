"""Run the local BirdCam dashboard and a continuously observing synthetic Edge."""

import argparse
import io
import os
import signal
import socket
import threading
import time
from pathlib import Path
from importlib.resources import files

import requests
import uvicorn

from birdcam.edge.__main__ import run
from birdcam.edge.config import load_config
from birdcam.export import export_mock
from birdcam.packages import pack_package, unpack_package
from birdcam.server import create_app


def demo_models(data, cfg, examples):
    local_models = data / "models"
    packages = []
    for role in ("detector", "classifier"):
        source = examples / role / f"mock-{role}" / "1.0.0"
        archive = io.BytesIO()
        pack_package(source, archive)
        archive.seek(0)
        destination = local_models / role / source.parent.name / source.name
        unpack_package(archive, destination)
        cfg[role]["model_package"] = destination
        packages.append(destination)
    return [*packages, *export_mock(local_models, "1.1.0")]


def serve_demo(port, data, token):
    cfg = load_config(files("birdcam.configs") / "development.toml")
    address = f"http://127.0.0.1:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
            listener.listen()
        except OSError as exc:
            raise RuntimeError(f"Cannot use 127.0.0.1:{port}. Choose a free port with --port. {exc}") from exc

        packages = demo_models(data, cfg, files("birdcam.examples") / "birdcam-models")
        edge_dir = data / "edge_data"
        cfg["storage"] = {"database": edge_dir / "observations.db", "images": edge_dir / "images"}
        cfg["deployment"]["cache"] = edge_dir / "model_cache"
        cfg["sync"].update(enabled=True, server_url=address)
        cfg["deployment"]["enabled"] = True
        cfg["capture"].update(source="synthetic", eof="loop", realtime=True, frame_count=30)

        app = create_app(data / "server_data", token)
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, timeout_graceful_shutdown=5))
        stop = threading.Event()

        def run_server():
            try:
                server.run(sockets=[listener])
            finally:
                stop.set()

        def request_stop(_sig, _frame):
            stop.set()

        signals = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGBREAK"):
            signals.append(signal.SIGBREAK)
        original = {sig: signal.signal(sig, request_stop) for sig in signals}
        thread = threading.Thread(target=run_server, name="birdcam-demo-uvicorn")
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("The local management server did not start.")
                if stop.wait(.05):
                    return
            with requests.Session() as session:
                session.trust_env = False
                session.headers["Authorization"] = "Bearer " + token
                for package in packages:
                    archive = io.BytesIO()
                    pack_package(package, archive)
                    archive.seek(0)
                    with session.post(address + "/api/v1/models", files={"package": ("model.zip", archive)},
                                      timeout=10, allow_redirects=False) as response:
                        response.raise_for_status()
            print(f"BirdCam dashboard  {address}\nData  {data}\n"
                  "Mock 1.0.0 and 1.1.0 use the same inference behavior for version-switch tests.\n"
                  "Press Ctrl+C to stop.", flush=True)
            run(cfg, stop=stop)
        finally:
            stop.set()
            server.should_exit = True
            thread.join()
            for sig, handler in original.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("build/birdcam-demo"), help="persistent demo directory")
    parser.add_argument("--port", type=int, default=8000, help="dashboard port on 127.0.0.1")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    token = os.getenv("BIRDCAM_API_TOKEN")
    if not token:
        parser.error("set BIRDCAM_API_TOKEN before starting the demo")
    if not token.isascii() or not token.isprintable():
        parser.error("BIRDCAM_API_TOKEN must be usable in an HTTP authorization header")
    # The Edge uses the normal requests transport. Keep its local credentials on
    # loopback even when a shell has configured an outbound proxy for all URLs.
    exclusions = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
    os.environ["no_proxy"] = ",".join(filter(None, (exclusions, "127.0.0.1", "localhost")))
    # The demo owns a loopback server. A deployment URL for a separate edge CLI
    # must not send these generated visits or credentials to another service.
    os.environ.pop("BIRDCAM_SERVER_URL", None)
    try:
        serve_demo(args.port, args.data.resolve(), token)
    except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
        parser.exit(1, f"BirdCam demo failed. {exc}\n")
