"""Run with python -m birdcam.edge --config Edge/configs/development.toml."""

import argparse
import json
import logging
import os
import signal
import threading

import requests

from .config import load_config
from .deployment import ModelManager, ModelRecoveryError
from .remote import Remote, send_heartbeat, sync_loop, upload_queue
from .storage import EdgeStore

LOG = logging.getLogger(__name__)


def run(cfg, *, max_frames=None, watch=False, sync_once=False, stop=None):
    stop = stop or threading.Event()
    store = EdgeStore(**cfg["storage"])
    connected = cfg["deployment"]["enabled"] or cfg["sync"]["enabled"] or sync_once
    if connected and not sync_once and not os.getenv("BIRDCAM_API_TOKEN"):
        LOG.warning("No BIRDCAM_API_TOKEN; observing locally with synchronization and deployment offline")
        connected = False
    remote = Remote(cfg) if connected else None
    if sync_once:
        upload_queue(store, remote, cfg["sync"]["batch_size"], stop, replay=True)
        return {"pending": store.pending_count()}
    try:
        if cfg["runtime"].get("profile") == "nano_2gb":
            from .nano import NanoManager
            manager = NanoManager(cfg, store, remote, stop, max_frames)
        else:
            from .observation import Observations
            manager = ModelManager(cfg, store, Observations(cfg, store))
    except Exception as exc:
        if remote:
            try:
                remote.heartbeat({"device_id": cfg["device"]["id"], "pending_count": store.pending_count()})
                revision = remote.desired()["revision"]
                remote.report(
                    {
                        "revision": revision,
                        "status": "failed",
                        "detector": None,
                        "classifier": None,
                        "error": f"Edge startup: {exc}"[:500],
                    }
                )
            except (KeyError, OSError, ValueError, requests.RequestException) as report_error:
                LOG.warning("Could not report model startup failure: %s", report_error)
        raise
    try:
        if not manager.ready.is_set() and remote is None:
            raise ValueError("Initial registry deployment requires BIRDCAM_API_TOKEN and the management server")
        return observe(cfg, store, remote, manager, stop, max_frames, watch)
    finally:
        manager.close()


def observe(cfg, store, remote, manager, stop, max_frames, watch):
    tasks = []
    if remote:
        tasks.append(
            threading.Thread(
                target=sync_loop, args=(cfg, store, manager, remote, stop), name="birdcam-upload-heartbeat"
            )
        )
    if remote and cfg["deployment"]["enabled"]:
        tasks.append(
            threading.Thread(target=manager.control_loop, args=(remote, stop), name="birdcam-deployment")
        )
    settings = None
    source = cfg["capture"]["source"]
    if not manager.whole_pair and remote and max_frames is None and (
        (source == "synthetic" and cfg["capture"]["eof"] == "loop")
        or source.startswith(("csi:", "v4l2:", "webcam:"))
    ):
        from .settings import Settings
        settings = Settings(cfg)
        remote.timeout = cfg["sync"]["timeout_sec"]
        tasks.append(threading.Thread(target=settings.exchange, args=(remote, stop), name="device-settings"))
    for task in tasks:
        task.start()
    count = 0
    interrupted = False
    try:
        if not manager.ready.is_set():
            LOG.info("Waiting for the first detector and classifier selection from the registry")
            while not manager.ready.wait(.25):
                if stop.is_set():
                    return {"frames": 0, "pending": store.pending_count(), "actual": manager.actual()}
        if manager.whole_pair:
            count = manager.wait_for_capture()
        else:
            from .capture import frames
            stream = settings.observe(manager, remote, stop) if settings else frames(cfg["capture"], stop)
            try:
                for timestamp, rgb in stream:
                    manager.process(timestamp, rgb)
                    if rgb is None:
                        continue
                    count += 1
                    if max_frames is not None and count >= max_frames:
                        break
            finally:
                stream.close()
                manager.flush()
        if watch:
            stop.wait()
        interrupted = stop.is_set()
    finally:
        stop.set()
        for task in tasks:
            task.join()
    if manager.fatal_error:
        raise ModelRecoveryError(manager.fatal_error)
    if remote and cfg["sync"]["enabled"] and not interrupted:
        upload_queue(store, remote, cfg["sync"]["batch_size"], replay=True)
        if store.pending_count() == 0:
            send_heartbeat(cfg, store, manager, remote)
    return {"frames": count, "pending": store.pending_count(), "actual": manager.actual()}


def main():
    parser = argparse.ArgumentParser(description="BirdCam edge runtime")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--watch", action="store_true", help="Keep syncing and polling after input ends")
    parser.add_argument("--sync-once", action="store_true", help="Attempt queued uploads and exit")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = threading.Event()

    def request_stop(_sig, _frame):
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    result = run(
        load_config(args.config),
        max_frames=args.max_frames,
        watch=args.watch,
        sync_once=args.sync_once,
        stop=stop,
    )
    print(json.dumps(result, ensure_ascii=False))
    return int(args.sync_once and result["pending"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
