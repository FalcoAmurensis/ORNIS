"""Read packed RGBA frames from JetPack GStreamer on a dedicated binary FD."""
from fractions import Fraction
import os
import select
import shutil
import subprocess
import time

import numpy as np


def available():
    return bool(shutil.which("gst-launch-1.0") and os.path.exists("/tmp/argus_socket"))


def frames(cfg, stop):
    width, height = cfg["width"], cfg["height"]
    size = width * height * 4
    read_fd, write_fd = os.pipe()
    fps = Fraction(str(cfg["sample_fps"])).limit_denominator(1000)
    args = ["gst-launch-1.0", "-q", "nvarguscamerasrc", "sensor-id=" + cfg["source"].split(":")[1],
            "!", "video/x-raw(memory:NVMM),format=NV12", "!", "nvvidconv", "!",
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
        deadline = time.monotonic() + 12
        data = bytearray()
        while not stop.is_set():
            if time.monotonic() >= deadline:
                raise OSError("CSI frame timeout")
            if not select.select([read_fd], [], [], 0.2)[0]:
                continue
            chunk = os.read(read_fd, min(size-len(data), 262144))
            if not chunk:
                raise OSError("CSI pipeline ended before the next frame")
            data.extend(chunk)
            if len(data) == size:
                yield time.time(), np.frombuffer(data, np.uint8).reshape(height, width, 4)[:, :, :3].copy()
                data = bytearray()
                deadline = time.monotonic() + max(12, 2 / cfg["sample_fps"])
    finally:
        os.close(read_fd)
        proc.terminate()
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
