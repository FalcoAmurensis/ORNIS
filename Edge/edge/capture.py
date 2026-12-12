"""Sampled RGB frames with UTC epoch seconds. File clocks are replay clocks."""

import logging
import math
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LOG = logging.getLogger(__name__)
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def synthetic_frames(cfg):
    width, height = cfg.get("width", 160), cfg.get("height", 120)
    for index in range(cfg["frame_count"]):
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        phase = index % 10
        if phase < 4:
            x = width // 4 + phase * max(1, width // 100)
            rgb[height // 4 : 3 * height // 4, x : x + max(1, width // 3), (index // 10) % 3] = 230
        yield index / cfg["sample_fps"], rgb


def image_frames(paths, fps):
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        yield index / fps, rgb
        del rgb


def video_frames(path, cfg):
    import cv2

    stream = cv2.VideoCapture(str(path))
    try:
        if not stream.isOpened():
            raise OSError(f"Could not open video {path}")
        fps = stream.get(cv2.CAP_PROP_FPS)
        index = 0
        next_sample = 0
        while True:
            ok, pixels = stream.read()
            if not ok:
                if index == 0:
                    raise OSError(f"Could not decode video {path}")
                break
            # For constant-rate sources the frame index also works with codecs
            # that always report zero for POS_MSEC.
            offset = (
                index / fps if math.isfinite(fps) and fps > 0 else stream.get(cv2.CAP_PROP_POS_MSEC) / 1000
            )
            if not math.isfinite(offset) or (index and offset <= 0):
                raise ValueError("No usable video timeline")
            index += 1
            if offset + 1e-6 >= next_sample:
                next_sample = (math.floor((offset + 1e-6) * cfg["sample_fps"]) + 1) / cfg["sample_fps"]
                pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                yield offset, pixels
            del pixels
    finally:
        stream.release()


def csi_pipeline(cfg):
    sensor = int(cfg["source"].partition(":")[2])
    size = ""
    if "width" in cfg:
        size = f',width=(int){cfg["width"]},height=(int){cfg["height"]}'
    return (
        f"nvarguscamerasrc sensor-id={sensor} ! video/x-raw(memory:NVMM),format=(string)NV12 ! "
        "queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
        f"nvvidconv ! video/x-raw,format=(string)BGRx{size} ! videoconvert ! "
        "video/x-raw,format=(string)BGR ! appsink max-buffers=1 drop=true sync=false"
    )


def camera_frames(cfg, stop):
    import cv2

    kind, _, index = cfg["source"].partition(":")
    if kind == "csi":
        registry = getattr(cv2, "videoio_registry", None)
        available = (registry.hasBackend(cv2.CAP_GSTREAMER) if hasattr(registry, "hasBackend")
                     else re.search(r"GStreamer:\s+YES", cv2.getBuildInformation(), re.IGNORECASE))
        if not available:
            raise RuntimeError("CSI capture requires OpenCV with the GStreamer backend and Jetson Argus plugins")
    failures = 0
    while not stop.is_set():
        if kind == "csi":
            stream = cv2.VideoCapture(csi_pipeline(cfg), cv2.CAP_GSTREAMER)
        elif kind == "v4l2":
            stream = cv2.VideoCapture(int(index), cv2.CAP_V4L2)
        else:
            stream = cv2.VideoCapture(int(index))
        try:
            if kind != "csi":
                for key, prop in (("width", cv2.CAP_PROP_FRAME_WIDTH), ("height", cv2.CAP_PROP_FRAME_HEIGHT)):
                    if key in cfg:
                        stream.set(prop, cfg[key])
            if kind == "v4l2":
                stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            next_sample = time.monotonic()
            while stream.isOpened() and not stop.is_set():
                # Argus runs continuously. Its single-slot appsink keeps the newest
                # frame while inference or the sampling interval consumes time.
                if kind == "csi" and stop.wait(max(0, next_sample - time.monotonic())):
                    return
                ok, pixels = stream.read()
                if not ok:
                    break
                failures = 0
                now = time.monotonic()
                if now >= next_sample:
                    next_sample = now + 1 / cfg["sample_fps"]
                    captured = time.time()
                    # Release the decoder's BGR buffer before running inference.
                    pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                    yield captured, pixels
                del pixels
        finally:
            stream.release()
        if stop.is_set():
            return
        # Reconnect attempts advance the observation expiry clock even when
        # the camera supplies no more images.
        yield time.time(), None
        failures += 1
        if cfg["max_retries"] >= 0 and failures > cfg["max_retries"]:
            raise OSError(f"Camera {index} unavailable after {failures} attempts")
        LOG.warning("Camera %s disconnected, retrying in %ss", index, cfg["retry_interval_sec"])
        stop.wait(cfg["retry_interval_sec"])


def frames(cfg, stop):
    source = cfg["source"]
    if source.startswith("csi:"):
        from . import argus
        if argus.available():
            yield from argus.frames(cfg, stop)
            return
    if source.startswith(("webcam:", "v4l2:", "csi:")):
        yield from camera_frames(cfg, stop)
        return
    count = None
    rate = cfg["sample_fps"]
    if source == "synthetic":
        count = cfg["frame_count"]

        def make():
            return synthetic_frames(cfg)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_dir() or path.suffix.lower() in IMAGE_TYPES:
            paths = [path]
            if path.is_dir():
                paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
            if not paths:
                raise ValueError(f"No supported images in {path}")
            count = len(paths)

            def make():
                return image_frames(paths, cfg["sample_fps"])
        else:
            import cv2

            probe = cv2.VideoCapture(str(path))
            try:
                count = probe.get(cv2.CAP_PROP_FRAME_COUNT)
                rate = probe.get(cv2.CAP_PROP_FPS)
            finally:
                probe.release()

            def make():
                return video_frames(path, cfg)

    # Replay without a source UTC clock. Fast, finite replays represent a visit
    # ending now; paced and looping inputs follow the current wall clock.
    paced = (
        cfg["realtime"]
        or cfg["eof"] == "loop"
        or not (math.isfinite(count) and count >= 1 and math.isfinite(rate) and rate > 0)
    )
    origin = time.time()
    if not paced:
        origin -= (count - 1) / rate
    tick = time.monotonic()
    while not stop.is_set():
        last_offset = 0
        for offset, rgb in make():
            last_offset = offset
            if stop.is_set() or (paced and stop.wait(max(0, tick + offset - time.monotonic()))):
                return
            yield origin + offset, rgb
        if cfg["eof"] == "stop":
            break
        origin += last_offset + 1 / cfg["sample_fps"]
        tick += last_offset + 1 / cfg["sample_fps"]
