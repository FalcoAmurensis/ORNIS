"""Execute a board-qualified local TensorRT 8.2 plan through the BirdCam C ABI."""

import ctypes as ct
import hashlib
import json
import mmap
import os
import platform
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .packages import sha256
from .jetson_board import board_identity, validate_report


def current_board():
    if platform.system() != "Linux" or platform.machine() != "aarch64":
        raise ValueError("TensorRT 8.2 execution requires an aarch64 Jetson Nano or TX2")
    return board_identity()


def _local_path(key, package, value=None):
    if value is None:
        value = os.getenv(key)
    if not value or not Path(value).is_absolute():
        raise ValueError(f"{key} must identify an absolute local path")
    path = Path(value).resolve()
    if path.is_relative_to(package.resolve()):
        raise ValueError(f"{key} must be outside the distributed model package")
    return path


def _library(path, expected_trt):
    lib = ct.CDLL(str(path))
    pointer = ct.c_void_p
    sizes = ct.c_size_t
    signatures = {
        "bc_abi": (ct.c_int, []), "bc_compiled_trt": (ct.c_int, []),
        "bc_loaded_trt": (ct.c_int, []), "bc_loaded_cuda": (ct.c_int, []),
        "bc_error": (ct.c_char_p, []), "bc_open": (pointer, [pointer, sizes]),
        "bc_binding": (ct.c_int, [pointer, ct.c_int, ct.c_char_p, sizes, ct.POINTER(ct.c_int32)]),
        "bc_run": (ct.c_int, [pointer, pointer, sizes, pointer, sizes]),
        "bc_close": (None, [pointer]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, args
    if (lib.bc_abi() != 1 or lib.bc_compiled_trt() != expected_trt
            or lib.bc_loaded_trt() != expected_trt or lib.bc_loaded_cuda() != 10020):
        raise ValueError("Local adapter, loaded TensorRT/CUDA and qualified runtime versions differ")
    return lib


class TensorRTSession:
    def __init__(self, model_path, *, trt_build=None):
        model_path = Path(model_path)
        board = current_board()
        graph_hash = sha256(model_path)
        settings = trt_build if trt_build is not None else {"tensorrt_build_on_load": False}
        plans = _local_path("BIRDCAM_TRT_PLANS", model_path.parent, settings.get("tensorrt_cache_dir"))
        library = _local_path("BIRDCAM_TRT_LIBRARY", model_path.parent)
        if not library.is_file():
            raise ValueError("Missing local TensorRT adapter library")
        from .trt_build import resolve_plan
        folder, build_ms = resolve_plan(model_path, graph_hash, plans, board, settings)
        self.engine_build_ms = build_ms or 0.0
        plan, report_file = folder / "model.plan", folder / "report.json"
        if (folder.is_symlink() or plan.is_symlink() or report_file.is_symlink()
                or not plan.is_file() or not report_file.is_file() or not library.is_file()):
            raise ValueError("Missing local TensorRT library, regular qualified plan, or report")
        report = json.loads(report_file.read_text(encoding="utf-8"))
        version = validate_report(report, board, model_path, graph_hash)
        self._lock = threading.RLock()
        self._lib = _library(library, version)
        with plan.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
            if hashlib.sha256(mapped).hexdigest() != report["engine_sha256"]:
                raise ValueError("Local TensorRT plan SHA-256 differs from its qualification")
            first_byte = ct.c_ubyte.from_buffer(mapped)
            try:
                handle = self._lib.bc_open(ct.byref(first_byte), len(mapped))
            finally:
                del first_byte
        if not handle:
            raise RuntimeError(self._error())
        self._handle = handle
        self._release = weakref.finalize(self, self._lib.bc_close, handle)
        self._release.atexit = False
        self.provenance = {"executor": "tensorrt", "requested_precision": report["precision_requested"],
                           "engine_sha256": report["engine_sha256"]}
        self._qualified_folder = folder
        try:
            self._input = self._binding(True)
            self._output = self._binding(False)
        except BaseException:
            self.close()
            raise

    def _error(self):
        return (self._lib.bc_error() or b"TensorRT operation failed").decode("utf-8", errors="replace")

    def verify_rollback(self, model_path):
        plan, record = self._qualified_folder / "model.plan", self._qualified_folder / "report.json"
        if self._qualified_folder.is_symlink() or plan.is_symlink() or record.is_symlink():
            raise ValueError("Active TensorRT rollback files changed")
        report = json.loads(record.read_text(encoding="utf-8"))
        validate_report(report, current_board(), model_path, sha256(model_path))
        if report["engine_sha256"] != self.provenance["engine_sha256"] or sha256(plan) != report["engine_sha256"]:
            raise ValueError("Active TensorRT rollback plan changed")

    def _binding(self, is_input):
        name = ct.create_string_buffer(512)
        shape = (ct.c_int32 * 4)()
        rank = self._lib.bc_binding(self._handle, int(is_input), name, len(name), shape)
        if not 1 <= rank <= len(shape):
            raise ValueError(self._error())
        dims = list(shape[:rank])
        if min(dims) <= 0:
            raise ValueError("Expected positive static binding dimensions")
        return SimpleNamespace(name=name.value.decode("ascii"), shape=dims, type="tensor(float)")

    def get_inputs(self):
        return [self._input]

    def get_outputs(self):
        return [self._output]

    def run(self, output_names, inputs):
        if output_names != [self._output.name] or set(inputs) != {self._input.name}:
            raise ValueError("Requested tensor names differ from the qualified plan")
        src = inputs[self._input.name]
        if (not isinstance(src, np.ndarray) or src.dtype != np.float32
                or list(src.shape) != self._input.shape or not src.flags.c_contiguous):
            raise ValueError("TensorRT requires a contiguous, fixed-shape FP32 input")
        with self._lock:
            if self._handle is None:
                raise RuntimeError("TensorRT execution session is closed")
            dst = np.empty(self._output.shape, dtype=np.float32)
            if self._lib.bc_run(self._handle, src.ctypes.data, src.size, dst.ctypes.data, dst.size):
                raise RuntimeError(self._error())
        return [dst]

    def close(self):
        with self._lock:
            self._release()
            self._handle = None
