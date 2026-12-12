"""Read packed RGBA frames from JetPack GStreamer on a dedicated binary FD."""
import logging
import os
import select
import shutil
import subprocess
import threading
import time
from fractions import Fraction

import numpy as np

LOG = logging.getLogger(__name__)


def available():
    return bool(shutil.which("gst-launch-1.0") and os.path.exists("/tmp/argus_socket"))


def _rgba_frames(pipe, cfg, stop, cancelled):
    """Borrow one fixed RGBA buffer. Its contents change on the next read."""
    rgba = np.empty((cfg["height"], cfg["width"], 4), dtype=np.uint8)
    data = memoryview(rgba).cast("B")
    deadline = time.monotonic() + 12
    offset = 0
    while not stop.is_set() and not cancelled.is_set():
        if time.monotonic() >= deadline:
            raise TimeoutError("CSI frame timeout")
        if not select.select([pipe], [], [], 0.2)[0]:
            continue
        count = pipe.readinto(data[offset:])
        if not count:
            raise OSError("CSI pipeline ended before the next frame")
        offset += count
        if offset == len(data):
            yield time.time(), rgba
            offset = 0
            deadline = time.monotonic() + max(12, 2 / cfg["sample_fps"])


def _latest(source, stop, cancelled, on_drop):
    """Drain the pipe during inference, keeping only the newest complete frame."""
    import cv2

    ready = threading.Condition()
    pending = error = None
    ended = False

    def read():
        nonlocal pending, error, ended
        try:
            for timestamp, rgba in source:
                with ready:
                    # Once the consumer takes the slot it owns that array. Only
                    # an unconsumed image may be overwritten in place.
                    dst = pending[1] if pending is not None else None
                    pending = timestamp, cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB, dst=dst)
                    ready.notify()
                replaced = dst is not None
                del dst
                if replaced and on_drop is not None:
                    on_drop(1)
        except Exception as exc:  # noqa: BLE001 - propagate reader failures to the capture thread.
            with ready:
                if isinstance(exc, TimeoutError):
                    pending = None
                # A reader traceback can pin the old RGBA and RGB buffers
                # through every retry until the next cyclic garbage collection.
                error = exc.with_traceback(None)
        finally:
            with ready:
                ended = True
                ready.notify()

    worker = threading.Thread(target=read, name="birdcam-csi-reader")
    worker.start()
    try:
        while not stop.is_set():
            with ready:
                if pending is None:
                    if ended:
                        if error is not None:
                            raise error
                        return
                    ready.wait(0.2)
                    continue
                frame, pending = pending, None
            yield frame
            del frame
    finally:
        cancelled.set()
        worker.join()
        error = pending = None


def frames(cfg, stop):
    caps = "video/x-raw(memory:NVMM),format=NV12"
    if cfg.get("_nano_2gb") and (cfg["width"], cfg["height"]) == (1280, 720):
        # Limit NVMM surfaces before conversion, not only the CPU-side RGBA.
        # Some camera drivers can only negotiate their sensor's default mode.
        received = False
        try:
            for item in _stream(cfg, stop, caps + ",width=1280,height=720"):
                received = True
                yield item
                del item
            return
        except OSError:
            if received or stop.is_set():
                raise
            LOG.warning("No frame with 720p NVMM caps, retrying with automatic sensor mode")
    yield from _stream(cfg, stop, caps)


def _stream(cfg, stop, caps):
    width, height = cfg["width"], cfg["height"]
    read_fd, write_fd = os.pipe()
    fps = Fraction(str(cfg["sample_fps"])).limit_denominator(1000)
    args = ["gst-launch-1.0", "-q", "nvarguscamerasrc", "sensor-id=" + cfg["source"].split(":")[1],
            "!", caps, "!", "nvvidconv", "!",
            f"video/x-raw,format=RGBA,width={width},height={height}", "!", "videorate", "drop-only=true",
            "!", f"video/x-raw,framerate={fps.numerator}/{fps.denominator}",
            "!", "fdsink", f"fd={write_fd}", "sync=false"]
    try:
        proc = subprocess.Popen(args, pass_fds=(write_fd,), stdout=subprocess.DEVNULL)
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    try:
        cancelled = threading.Event()
        with os.fdopen(read_fd, "rb", buffering=0, closefd=False) as pipe:
            source = _rgba_frames(pipe, cfg, stop, cancelled)
            if cfg.get("_nano_2gb"):
                yield from _latest(source, stop, cancelled, cfg.get("_on_frame_drop"))
            else:
                for timestamp, rgba in source:
                    yield timestamp, rgba[:, :, :3].copy()
    finally:
        os.close(read_fd)
        proc.terminate()
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
