import json
import logging
import os
import sys
import time
from urllib.parse import quote
from uuid import uuid4

import requests
from birdcam.packages import MAX_JSON_BYTES, MAX_PACKAGE_BYTES, TRANSFER_CHUNK_BYTES

from .tegra_metrics import linux_resource_metrics, tegra_metrics

LOG = logging.getLogger(__name__)


class _ObservationBody:
    """A length-delimited multipart stream. requests' files= would copy the entire JPEG twice."""

    def __init__(self, metadata, image, filename):
        self.image = image
        self.size = os.fstat(image.fileno()).st_size
        boundary = uuid4().hex
        self.content_type = f"multipart/form-data; boundary={boundary}"
        self.prefix = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n'
            f'{json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{quote(filename, safe="")}"\r\n'
            'Content-Type: image/jpeg\r\n\r\n'
        ).encode()
        self.suffix = f"\r\n--{boundary}--\r\n".encode("ascii")

    def __len__(self):
        # requests uses this value for Content-Length instead of chunked framing.
        return len(self.prefix) + self.size + len(self.suffix)

    def __iter__(self):
        yield self.prefix
        remaining = self.size
        while remaining:
            chunk = self.image.read(min(remaining, TRANSFER_CHUNK_BYTES))
            if not chunk:
                raise OSError("Observation JPEG changed during upload")
            remaining -= len(chunk)
            yield chunk
        yield self.suffix


def _read_json(response):
    data = bytearray()
    for chunk in response.iter_content(TRANSFER_CHUNK_BYTES):
        if len(data) + len(chunk) > MAX_JSON_BYTES:
            raise ValueError("Oversized management API JSON response")
        data.extend(chunk)
    return json.loads(data)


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
        kwargs.setdefault("stream", True)
        response = requests.request(
            method,
            self.url + path,
            headers={**kwargs.pop("headers", {}), "Authorization": "Bearer " + self.token},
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
        with path.open("rb") as image:
            body = _ObservationBody(metadata, image, path.name)
            with self.request("POST", "/observations", data=body,
                              headers={"Content-Type": body.content_type}) as response:
                ack = _read_json(response)
        if (not isinstance(ack, dict) or ack.get("observation_id") != metadata["observation_id"]
                or ack.get("stored") is not True):
            raise ValueError("Server did not acknowledge durable storage of this observation")

    def desired(self):
        with self.request("GET", self.device_url + "/desired-state") as response:
            return _read_json(response)

    def manifest(self, key):
        with self.request("GET", "/models/" + quote(key, safe="") + "/manifest") as response:
            return _read_json(response)

    def report(self, actual):
        with self.request("PUT", self.device_url + "/actual-state", json=actual):
            pass

    def heartbeat(self, payload):
        with self.request("POST", "/devices/heartbeat", json=payload):
            pass

    def download(self, key, dest, stop):
        path = "/models/" + quote(key, safe="") + "/download"
        limit = MAX_PACKAGE_BYTES + 4 * 1024 * 1024
        with self.request("GET", path, stream=True, headers={"Accept-Encoding": "identity"}) as response:
            if int(response.headers.get("Content-Length", 0)) > limit:
                raise ValueError("Archive exceeds BirdCam package limit")
            total = 0
            with dest.open("wb") as file:
                for chunk in response.iter_content(TRANSFER_CHUNK_BYTES):
                    if stop.is_set():
                        raise InterruptedError("Deployment interrupted")
                    total += len(chunk)
                    if total > limit:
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
            limit = cfg["sync"]["batch_size"]
            if hasattr(manager, "upload_limit"):
                limit = manager.upload_limit(limit)
            if limit > 0:
                upload_queue(store, remote, limit, stop)
        if now >= next_upload:
            next_upload = time.monotonic() + cfg["sync"]["retry_interval_sec"]
        stop.wait(max(0, min(next_heartbeat, next_upload) - time.monotonic()))
