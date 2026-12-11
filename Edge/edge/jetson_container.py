"""Probe the host-mounted JetPack 4 toolchain from inside the running image."""
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

from birdcam.jetson_board import inspect_board
from birdcam.trt82 import _library


def check():
    board = inspect_board()
    packages = board["packages"]
    trt = packages.get("libnvinfer8") or ""
    if board["machine"] != "aarch64" or not board["family"]:
        raise ValueError("Expected a Nano/TX2 device tree and ARM64 userspace")
    if not (board["l4t_release"] and (packages.get("nvidia-l4t-core") or "").startswith("32.7.")):
        raise ValueError("Expected host L4T R32.7.x release file and package inventory")
    if (not trt.startswith("8.2.1-") or not all(
            packages.get(name) == trt for name in ("libnvinfer-plugin8", "libnvonnxparsers8"))):
        raise ValueError("Expected matching host TensorRT 8.2.1 runtime, plugin and ONNX parser packages")
    path = Path(os.environ.get("BIRDCAM_TRT_LIBRARY", ""))
    if not (path.is_absolute() and path.is_file()):
        raise ValueError("Set BIRDCAM_TRT_LIBRARY to the mounted ARM64 adapter file")
    if not board["trtexec"]:
        raise ValueError("Missing host trtexec; check BIRDCAM_HOST_TRTEXEC")
    probe = subprocess.run([board["trtexec"], "--help"], capture_output=True, text=True, timeout=30)
    if probe.returncode:
        raise ValueError("trtexec could not start: " + (probe.stderr or probe.stdout)[-900:].strip())
    adapter = _library(path, 8201)
    ct.CDLL("libnvonnxparser.so.8")
    cuda = ct.CDLL("libcudart.so.10.2")
    count = ct.c_int()
    cuda.cudaGetDeviceCount.argtypes = [ct.POINTER(ct.c_int)]
    cuda.cudaGetDeviceCount.restype = ct.c_int
    code = cuda.cudaGetDeviceCount(ct.byref(count))
    if code or count.value < 1:
        raise ValueError(f"No usable GPU in the container (cudaGetDeviceCount={code}, count={count.value})")
    return {"board": board, "gpu_count": count.value, "loaded_tensorrt": adapter.bc_loaded_trt(),
            "loaded_cuda": adapter.bc_loaded_cuda(), "adapter": str(path), "preflight": "passed"}


if __name__ == "__main__":
    try:
        print(json.dumps(check(), ensure_ascii=False, indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"Jetson container preflight: {exc}")
