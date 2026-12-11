import json
import logging
import os
import sys
import time
from urllib.parse import quote

import requests

from birdcam.packages import MAX_PACKAGE_BYTES
from .tegra_metrics import linux_resource_metrics, tegra_metrics

LOG = logging.getLogger(__name__)


class Remote:
    def __init__(self, cfg):
        server_url = os.getenv("BIRDCAM_SERVER_URL") or cfg["sync"]["server_url"]
        self.url = server_url.rstrip("/") + "/api/v1"
        self.timeout = cfg["sync"]["timeout_sec"]
        self.device_url = "/devices/" + quote(cfg["device"]["id"], safe="")
        self.token = os.getenv("BIRDCAM_API_TOKEN")
        if not self.token:
            raise ValueError("Set BIRDCAM_API_TOKEN to use the management server")

    def request(self, method, path, **kwargs):
        response = requests.request(
            method,
            self.url + path,
            headers={"Authorization": "Bearer " + self.token},
            timeout=self.timeout,
            allow_redirects=False,
            **kwargs,
        )
        try:
            if not response.ok or response.is_redirect:
                raise requests.HTTPError(
                    f"Management API {path} returned HTTP {response.status_code}",
                    response=response,
                )
            return response
        except BaseException:
            response.close()
            raise

    def upload(self, metadata, path):
        with (
            path.open("rb") as image,
            self.request(
                "POST",
                "/observations",
                data={"metadata": json.dumps(metadata)},
                files={"image": (path.name, image, "image/jpeg")},
            ) as response,
        ):
            ack = response.json()
            if ack.get("observation_id") != metadata["observation_id"] or ack.get("stored") is not True:
                raise ValueError("Server did not acknowledge durable storage of this observation")

    def desired(self):
        with self.request("GET", self.device_url + "/desired-state") as response:
            return response.json()

    def manifest(self, key):
        with self.request("GET", "/models/" + quote(key, safe="") + "/manifest") as response:
            return response.json()

    def report(self, actual):
        with self.request("PUT", self.device_url + "/actual-state", json=actual):
            pass

    def heartbeat(self, payload):
        with self.request("POST", "/devices/heartbeat", json=payload):
            pass

    def download(self, key, dest, stop):
        path = "/models/" + quote(key, safe="") + "/download"
        with (
            self.request("GET", path, stream=True) as response,
            dest.open("wb") as file,
        ):
            total = 0
            for chunk in response.iter_content(256 * 1024):
                if stop.is_set():
                    raise InterruptedError("Deployment interrupted")
                total += len(chunk)
                if total > MAX_PACKAGE_BYTES + 4 * 1024 * 1024:
                    raise ValueError("Archive exceeds BirdCam package limit")
                file.write(chunk)


def upload_queue(store, remote, limit, stop=None, *, replay=False):
    items = store.replay(limit) if replay else store.pending(limit)
    for meta, image in items:
        if stop and stop.is_set():
            break
        try:
            remote.upload(meta, image)
        except (OSError, ValueError, requests.RequestException) as exc:
            reason = (str(exc) or type(exc).__name__)[:500]
            LOG.warning("Observation %s pending: %s", meta["observation_id"], reason)
            store.attempted(meta["observation_id"], reason)
            item_error = (
                isinstance(exc, requests.HTTPError)
                and exc.response is not None
                and (exc.response.status_code in {400, 409, 413, 415, 422})
            )
            if isinstance(exc, requests.RequestException) and not item_error:
                # A server outage should cost a single timeout per retry interval.
                break
        else:
            store.attempted(meta["observation_id"])


def metrics(device):
    measured = tegra_metrics() if sys.platform == "linux" else {}
    try:
        import psutil

        measured["memory_percent"] = psutil.virtual_memory().percent
        measured["cpu_percent"] = psutil.cpu_percent(interval=0.05)
    except (ImportError, OSError, NotImplementedError):
        if sys.platform == "linux":
            measured.update(linux_resource_metrics())
    torch = sys.modules.get("torch")
    if torch is not None and device not in ("cpu", "tensorrt") and "gpu_percent" not in measured:
        try:
            if torch.cuda.is_available():
                gpu = torch.device("cuda" if device == "auto" else device)
                measured["gpu_percent"] = float(torch.cuda.utilization(gpu))
        except Exception as exc:  # noqa: BLE001 - NVML/driver failures must not drop uploads or heartbeats.
            LOG.debug("GPU utilization unavailable: %s", exc)
    return measured


def send_heartbeat(cfg, store, manager, remote):
    try:
        payload = manager.heartbeat()
        payload["pending_count"] = store.pending_count()
        payload["metrics"] = metrics(cfg["runtime"]["device"])
        remote.heartbeat(payload)
    except (OSError, ValueError, requests.RequestException) as exc:
        LOG.warning("Heartbeat failed: %s", exc)


def sync_loop(cfg, store, manager, remote, stop):
    next_upload = next_heartbeat = 0
    while not stop.is_set():
        now = time.monotonic()
        if now >= next_heartbeat:
            send_heartbeat(cfg, store, manager, remote)
            next_heartbeat = time.monotonic() + cfg["sync"]["heartbeat_interval_sec"]
        if cfg["sync"]["enabled"] and now >= next_upload:
            upload_queue(store, remote, cfg["sync"]["batch_size"], stop)
        if now >= next_upload:
            next_upload = time.monotonic() + cfg["sync"]["retry_interval_sec"]
        stop.wait(max(0, min(next_heartbeat, next_upload) - time.monotonic()))
