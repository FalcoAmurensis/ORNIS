"""Apply camera and observation changes at frame boundaries."""
import json
import logging
import os
import threading
import time
from pathlib import Path

import requests
from birdcam.common.device_settings import apply, current, validate

from . import argus
from .capture import frames
from .config import validate_nano_capture

LOG = logging.getLogger(__name__)


class Settings:
    def __init__(self, cfg):
        self.cfg = cfg
        self.path = cfg["storage"]["database"].with_name("settings-" + cfg["device"]["id"] + ".json")
        self.sources = ["synthetic"]
        if argus.available():
            self.sources.append("csi")
        if any(Path("/dev").glob("video[0-9]*")) or os.name == "nt":
            self.sources.extend(["webcam", "v4l2"] if os.name != "nt" else ["webcam"])
        self.revision = 0
        self.error = None
        self.last = None
        self.capture_error = None
        self.request = None
        self.lock = threading.Lock()
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            self.revision = saved["revision"]
            self.error = saved.get("error")
            try:
                values = validate(saved["values"])
                validate_nano_capture(cfg, values)
            except ValueError as exc:
                self.error = str(exc)
                LOG.warning("Using configured settings instead of saved values: %s", exc)
            else:
                apply(cfg, values)

    def persist(self, revision, error):
        values = current(self.cfg)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({"revision": revision, "values": values, "error": error}))
        os.replace(temp, self.path)
        self.revision, self.error = revision, error

    def exchange(self, remote, stop):
        path = remote.device_url + "/settings/report"
        while not stop.is_set():
            with self.lock:
                error = self.capture_error or self.error
                body = {"revision": self.revision, "values": current(self.cfg), "sources": self.sources,
                        "last_frame": self.last, "status": "failed" if error else "active", "error": error}
            try:
                with remote.request("PUT", path, json=body) as response:
                    desired = response.json()
                with self.lock:
                    if desired["revision"] > self.revision:
                        self.request = desired
            except (KeyError, OSError, ValueError, requests.RequestException) as exc:
                LOG.debug("Device settings exchange: %s", exc)
            stop.wait(2)

    def observe(self, manager, remote, stop):
        cfg = self.cfg
        stream = None
        while not stop.is_set():
            with self.lock:
                wanted, self.request = self.request, None
            if wanted and wanted["revision"] > self.revision:
                old = current(cfg)
                capture_changed = False
                try:
                    candidate = validate(wanted["values"])
                    validate_nano_capture(cfg, candidate)
                    changes = {key for key in candidate if candidate[key] != old[key]}
                    capture_changed = any(k.startswith("capture.") for k in changes)
                    if any(not k.startswith("sync.") for k in changes):
                        with manager.lock:
                            manager.observations.flush(preserve=True)
                    if capture_changed:
                        if stream is not None:
                            stream.close()
                        stream = None
                        trial = dict(cfg["capture"])
                        trial.update({k.split(".")[1]: v for k,v in candidate.items() if k.startswith("capture.")})
                        trial["max_retries"] = 0
                        stream = managed_frames(trial, stop)
                        ts, rgb = next(stream)
                        if rgb is None:
                            raise OSError("capture.source: no frame")
                    with self.lock:
                        apply(cfg, candidate)
                        self.persist(wanted["revision"], None)
                        remote.timeout = cfg["sync"]["timeout_sec"]
                    if capture_changed:
                        yield ts, rgb
                        del rgb
                except (OSError, ValueError, RuntimeError, StopIteration) as exc:
                    if capture_changed and stream is not None:
                        stream.close()
                        stream = None
                    with self.lock:
                        apply(cfg, old)
                        self.persist(wanted["revision"], str(exc)[:500] or "capture.source: no frame")
            if stream is None:
                stream = managed_frames(dict(cfg["capture"]), stop)
            try:
                ts, rgb = next(stream)
            except (OSError, RuntimeError, StopIteration) as exc:
                stream.close()
                stream = None
                if not stop.is_set():
                    with self.lock:
                        self.capture_error = str(exc)[:500] or "Camera stopped"
                    yield time.time(), None
                    stop.wait(cfg["capture"]["retry_interval_sec"])
                continue
            yield ts, rgb
            with self.lock:
                if rgb is not None:
                    self.last = ts
                    self.capture_error = None
                else:
                    self.capture_error = "capture.source: waiting for a frame"
            del rgb
        if stream is not None:
            stream.close()


def usb_worker(cfg, conn):
    try:
        for ts, rgb in frames(cfg, threading.Event()):
            conn.send((ts, rgb))
    finally:
        conn.close()


def managed_frames(cfg, stop):
    if not cfg["source"].startswith(("v4l2:", "webcam:")):
        yield from frames(cfg, stop)
        return
    # Some USB drivers block indefinitely in read(); isolate that call so a
    # disconnected camera cannot prevent rollback or shutdown.
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=usb_worker, args=(cfg, tx), daemon=True)
    proc.start()
    tx.close()
    try:
        while not stop.is_set():
            if not rx.poll(max(12, 2 / cfg["sample_fps"])):
                raise OSError("USB frame timeout")
            try:
                yield rx.recv()
            except EOFError as exc:
                raise OSError("USB camera stopped") from exc
    finally:
        proc.terminate()
        proc.join(2)
        if proc.is_alive():
            proc.kill()
            proc.join()
        rx.close()
