"""Execute a board-qualified local TensorRT 8.2 plan through the BirdCam C ABI."""

import ctypes as ct
import hashlib
import json
import mmap
import os
import platform
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from .jetson_board import board_identity, digest as sha256, member, tensor_count, validate_report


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


def _resolve(model_path, settings, board, graph_hash):
    from .trt_build import resolve_plan

    plans = _local_path("BIRDCAM_TRT_PLANS", model_path.parent, settings.get("tensorrt_cache_dir"))
    return resolve_plan(model_path, graph_hash, plans, board, settings)


def prepare_plan(model_path, trt_build):
    """Qualify or reuse a plan without loading the adapter or opening a CUDA session."""
    model_path = Path(model_path)
    return _resolve(model_path, trt_build, current_board(), sha256(model_path))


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
    # Existing ABI v1 adapters remain usable for all other profiles.
    if hasattr(lib, "bc_open_shared"):
        signatures["bc_open_shared"] = signatures["bc_open"]
    for name, (result, args) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, args
    if (lib.bc_abi() != 1 or lib.bc_compiled_trt() != expected_trt
            or lib.bc_loaded_trt() != expected_trt or lib.bc_loaded_cuda() != 10020):
        raise ValueError("Local adapter, loaded TensorRT/CUDA and qualified runtime versions differ")
    return lib


@contextmanager
def _mapped_bytes(path, expected_hash):
    """Expose verified file-backed bytes only for the synchronous operation."""
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
        if hasattr(mapped, "madvise") and hasattr(mmap, "MADV_SEQUENTIAL"):
            mapped.madvise(mmap.MADV_SEQUENTIAL)
        if hashlib.sha256(mapped).hexdigest() != expected_hash:
            raise ValueError(f"Local TensorRT {path.name} SHA-256 differs from its qualification")
        yield ct.addressof(ct.c_ubyte.from_buffer(mapped)), len(mapped)


def _error(lib):
    return (lib.bc_error() or b"TensorRT operation failed").decode("utf-8", errors="replace")


def _open_plan(lib, plan, engine_hash, shared):
    if shared and not hasattr(lib, "bc_open_shared"):
        raise ValueError("nano_2gb requires an updated TensorRT adapter with bc_open_shared")
    open_engine = lib.bc_open_shared if shared else lib.bc_open
    with _mapped_bytes(plan, engine_hash) as (address, size):
        handle = open_engine(address, size)
    if not handle:
        raise RuntimeError(_error(lib))
    return handle


def _binding(lib, handle, is_input):
    name = ct.create_string_buffer(512)
    shape = (ct.c_int32 * 4)()
    rank = lib.bc_binding(handle, int(is_input), name, len(name), shape)
    if not 1 <= rank <= len(shape):
        raise ValueError(_error(lib))
    dims = list(shape[:rank])
    if min(dims) <= 0:
        raise ValueError("Expected positive static binding dimensions")
    return SimpleNamespace(name=name.value.decode("ascii"), shape=dims, type="tensor(float)")


def _verify_candidate(folder, package, fixtures, version):
    """One short-lived process, one adapter session and no NumPy for all Nano fixtures."""
    record = json.loads(member(folder, "report.json").read_text(encoding="utf-8"))
    parity = member(fixtures, "parity.json").read_bytes()
    if (record["status"] != "validating" or hashlib.sha256(parity).hexdigest() != record["parity_sha256"]
            or sha256(member(package, "manifest.json")) != record["manifest_sha256"]):
        raise ValueError("Candidate qualification files changed")
    checks = json.loads(parity)
    lib = _library(_local_path("BIRDCAM_TRT_LIBRARY", package), version)
    handle = _open_plan(lib, member(folder, "candidate.plan"), record["engine_sha256"], True)
    try:
        for key in ("input", "output"):
            binding = _binding(lib, handle, key == "input")
            if binding.name != checks[key + "_name"] or binding.shape != checks[key + "_shape"]:
                raise ValueError("Candidate binding differs from the model package")
        count = tensor_count(checks["input_shape"])
        result = (ct.c_float * tensor_count(checks["output_shape"]))()
        for index, case in enumerate(checks["cases"]):
            with _mapped_bytes(member(fixtures, case["input"]), case["input_sha256"]) as (address, size):
                if size != count * ct.sizeof(ct.c_float):
                    raise ValueError("Invalid fixture input size")
                if lib.bc_run(handle, address, count, result, len(result)):
                    raise RuntimeError(_error(lib))
            with (folder / f"output-{index}.f32").open("xb") as stream:
                stream.write(result)
    finally:
        lib.bc_close(handle)


class TensorRTSession:
    def __init__(self, model_path, *, trt_build=None):
        model_path = Path(model_path)
        board = current_board()
        graph_hash = sha256(model_path)
        settings = trt_build if trt_build is not None else {"tensorrt_build_on_load": False}
        library = _local_path("BIRDCAM_TRT_LIBRARY", model_path.parent)
        if not library.is_file():
            raise ValueError("Missing local TensorRT adapter library")
        folder, build_ms = _resolve(model_path, settings, board, graph_hash)
        self.engine_build_ms = build_ms or 0.0
        plan, report_file = folder / "model.plan", folder / "report.json"
        if (folder.is_symlink() or plan.is_symlink() or report_file.is_symlink()
                or not plan.is_file() or not report_file.is_file() or not library.is_file()):
            raise ValueError("Missing local TensorRT library, regular qualified plan, or report")
        report = json.loads(report_file.read_text(encoding="utf-8"))
        version = validate_report(report, board, model_path, graph_hash)
        self._lock = threading.RLock()
        self._lib = _library(library, version)
        shared = settings.get("profile") == "nano_2gb"
        handle = _open_plan(self._lib, plan, report["engine_sha256"], shared)
        self._handle = handle
        self._release = weakref.finalize(self, self._lib.bc_close, handle)
        self._release.atexit = False
        self.provenance = {"executor": "tensorrt", "requested_precision": report["precision_requested"],
                           "engine_sha256": report["engine_sha256"]}
        self._qualified_folder = folder
        try:
            self._input = _binding(self._lib, handle, True)
            self._output = _binding(self._lib, handle, False)
        except BaseException:
            self.close()
            raise

    def verify_rollback(self, model_path):
        plan, record = self._qualified_folder / "model.plan", self._qualified_folder / "report.json"
        if self._qualified_folder.is_symlink() or plan.is_symlink() or record.is_symlink():
            raise ValueError("Active TensorRT rollback files changed")
        report = json.loads(record.read_text(encoding="utf-8"))
        validate_report(report, current_board(), model_path, sha256(model_path))
        if report["engine_sha256"] != self.provenance["engine_sha256"] or sha256(plan) != report["engine_sha256"]:
            raise ValueError("Active TensorRT rollback plan changed")

    def get_inputs(self):
        return [self._input]

    def get_outputs(self):
        return [self._output]

    def run(self, output_names, inputs):
        # The registry/build supervisor prepares plans but runs no inference.
        import numpy as np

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
                raise RuntimeError(_error(self._lib))
        return [dst]

    def close(self):
        with self._lock:
            self._release()
            self._handle = None


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 6 or sys.argv[1] != "--verify-candidate":
        raise SystemExit("Internal TensorRT qualification worker")
    _verify_candidate(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]))
