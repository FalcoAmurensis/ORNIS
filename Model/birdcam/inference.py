"""Edge inference adapters consume oriented HWC RGB uint8 arrays."""

from __future__ import annotations

import json
import math
import tempfile
import threading
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from .packages import read_labels, resolve_artifact, validate_package
from .sessions import InferenceSession, TorchSession


class InferenceBackend(Protocol):
    manifest: dict

    def smoke_test(self) -> None: ...
    def close(self) -> None: ...
    def get_runtime_info(self) -> dict: ...


class DetectorBackend(InferenceBackend, Protocol):
    def detect(self, rgb: np.ndarray, threshold: float) -> list[tuple[tuple[float, float, float, float], float]]:
        """Return source-image xyxy boxes with detection confidences."""
        ...


class ClassifierBackend(InferenceBackend, Protocol):
    def classify(self, rgb: np.ndarray, top_k: int) -> list[dict]:
        """Return ranked species_id, name and confidence for an RGB crop."""
        ...


def _rgb(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) == 0):
        raise ValueError("Expected a nonempty HWC RGB uint8 array")
    return image


def _rank(scores, labels, top_k):
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be positive")
    scores = np.asarray(scores, dtype=np.float64)
    if (scores.shape != (len(labels),) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError("Invalid classifier probability vector")
    return [{"species_id": labels[i]["species_id"], "name": labels[i]["name"],
             "confidence": float(scores[i])}
            for i in np.argsort(-scores, kind="stable")[:top_k]]


class _Backend:
    def __init__(self, manifest):
        self.manifest = manifest
        self._observer = None

    def set_stage_observer(self, observer):
        self._observer = observer
        session = getattr(self, "session", None)
        if hasattr(session, "set_stage_observer"):
            session.set_stage_observer(observer)

    def _stage(self, name, operation, *args):
        if self._observer is None:
            return operation(*args)
        start = perf_counter()
        try:
            return operation(*args)
        finally:
            self._observer(name, (perf_counter() - start) * 1000)

    def get_runtime_info(self):
        return dict(getattr(self, "runtime_provenance", {"executor": "mock"}))

    def close(self):
        session = getattr(self, "session", None)
        if session is not None:
            close = getattr(session, "close", None)
            if close is not None:
                close()
            self.session = None

    def smoke_test(self):
        pixels = np.full((48, 72, 3), [180, 32, 10], dtype=np.uint8)
        if self.manifest["role"] == "detector":
            self.detect(pixels, self.manifest.get("confidence_threshold") or 0.5)
        else:
            self.classify(pixels, 1)


class _MockDetector(_Backend):
    def __init__(self, manifest, data):
        super().__init__(manifest)
        self.brightness = data.get("min_brightness")
        self.score = data.get("confidence")
        if (type(self.brightness) is not int or not 0 <= self.brightness <= 255
                or type(self.score) not in (int, float) or not 0 <= self.score <= 1):
            raise ValueError("Invalid bright-region parameters")

    def detect(self, rgb, threshold):
        y, x = np.nonzero(_rgb(rgb).max(axis=2) >= self.brightness)
        if not x.size or self.score < threshold:
            return []
        return [((int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1), self.score)]


class _MockClassifier(_Backend):
    def __init__(self, manifest, data, labels):
        super().__init__(manifest)
        self.labels = labels
        self.indices = data.get("channel_indices")
        if (not isinstance(self.indices, list) or len(self.indices) != 3
                or any(type(i) is not int or not 0 <= i < len(labels) for i in self.indices)):
            raise ValueError("Invalid RGB fixture class indices")

    def classify(self, rgb, top_k):
        channels = _rgb(rgb).mean(axis=(0, 1))
        scores = np.zeros(len(self.labels))
        np.add.at(scores, self.indices, channels)
        total = scores.sum()
        scores = scores / total if total else np.full(len(scores), 1 / len(scores))
        return _rank(scores, self.labels, top_k)


def classifier_policy(manifest):
    policy = manifest["preprocessing"]
    supported = {"resize": "fit_inside_and_center_pad", "resampling": "bilinear",
                 "exif_orientation": True, "color": "RGB", "layout": "NCHW"}
    size = policy.get("size")
    if (any(policy.get(k) != v for k, v in supported.items())
            or [size, size] != manifest["input_resolution"] or manifest.get("output") != "logits"):
        raise ValueError("Unsupported classifier input or output contract")
    for key in ("mean", "std", "padding_rgb"):
        values = policy.get(key)
        if (not isinstance(values, list) or len(values) != 3
                or not all(type(x) in (int, float) and math.isfinite(x) for x in values)):
            raise ValueError(f"Expected three finite {key} values")
    scale = policy.get("scale")
    if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
            or min(policy["std"]) <= 0
            or any(type(x) is not int or not 0 <= x <= 255 for x in policy["padding_rgb"])):
        raise ValueError("Invalid classifier normalization or padding")
    return policy


def classifier_square(rgb, policy):
    from PIL import Image, ImageOps

    return ImageOps.pad(Image.fromarray(_rgb(rgb)), (policy["size"], policy["size"]),
                        method=Image.Resampling.BILINEAR, color=tuple(policy["padding_rgb"]),
                        centering=(0.5, 0.5))


def normalized_batch(rgb, policy, *, legacy_cuda_scaling=False):
    square = classifier_square(rgb, policy)
    # Cast straight into the final contiguous tensor. Each call owns its result.
    pixels = np.ascontiguousarray(np.asarray(square).transpose(2, 0, 1)[None], dtype=np.float32)
    scale = np.float32(policy["scale"])
    if legacy_cuda_scaling:
        # Original v1 Torch GPU preprocessing divides by a Python scalar.
        # Its CUDA kernel multiplies by a rounded float32 reciprocal.
        pixels *= np.float32(1.0) / scale
    else:
        pixels /= scale
    pixels -= np.asarray(policy["mean"], dtype=np.float32)[:, None, None]
    pixels /= np.asarray(policy["std"], dtype=np.float32)[:, None, None]
    return pixels


class ClassifierTask(_Backend):
    session: InferenceSession

    def __init__(self, manifest, labels):
        super().__init__(manifest)
        self.policy = classifier_policy(manifest)
        self.labels = labels
        self.legacy_cuda_scaling = False

    def preprocess(self, rgb):
        return normalized_batch(rgb, self.policy, legacy_cuda_scaling=self.legacy_cuda_scaling)

    def infer_logits(self, batch):
        if self.session is None:
            raise RuntimeError("Classifier session is closed")
        return self.session.infer(batch)

    def rank_logits(self, logits, top_k):
        if logits.shape != (1, len(self.labels)) or not np.isfinite(logits).all():
            raise ValueError("Invalid classifier logits")
        exp = np.exp(logits[0] - logits.max())
        return _rank(exp / exp.sum(), self.labels, top_k)

    def classify(self, rgb, top_k):
        batch = self._stage("preprocess", self.preprocess, rgb)
        logits = self._stage("infer", self.infer_logits, batch)
        return self._stage("postprocess", self.rank_logits, logits, top_k)


class DetectorTask(_Backend):
    session: InferenceSession

    def __init__(self, manifest):
        super().__init__(manifest)
        self._input_lock = threading.Lock()
        self._batch = None

    def detect(self, rgb, threshold):
        from .onnx_detector import _detector_input, decode_predictions

        # The session borrows its input until infer returns. Only the returned
        # output is caller-owned and can be decoded outside the lock.
        with self._input_lock:
            if self.session is None:
                raise RuntimeError("Detector session is closed")
            self._batch, geometry = self._stage("preprocess", _detector_input, rgb, self._batch)
            raw = self._stage("infer", self.session.infer, self._batch)
        return self._stage("postprocess", decode_predictions, raw, geometry, threshold)

    def close(self):
        with self._input_lock:
            self._batch = None
            super().close()


class _TorchClassifier(ClassifierTask):
    def __init__(self, package, manifest, device, labels):
        import torch
        from torchvision.models import efficientnet_b2, mobilenet_v2

        super().__init__(manifest, labels)
        self.legacy_cuda_scaling = manifest["schema_version"] == 1 and device.type == "cuda"
        factories = {"torchvision.mobilenet_v2": mobilenet_v2, "torchvision.efficientnet_b2": efficientnet_b2}
        factory = factories.get(manifest["architecture"])
        if factory is None:
            raise ValueError(f"Unsupported PyTorch classifier architecture: {manifest['architecture']}")
        model = factory(weights=None, num_classes=len(labels))
        state = torch.load(package / manifest["model_file"], map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        size = self.policy["size"]
        self.session = TorchSession(model, device, (1, 3, size, size), (1, len(labels)))
        self.runtime_provenance = self.session.get_runtime_info()


class _TorchDetector(DetectorTask):
    def __init__(self, package, manifest, device, labels):
        from bird_data.bird_detect_v0 import load_model
        from PIL import Image
        from .onnx_detector import INPUT_SHAPE, OUTPUT, OUTPUT_SHAPE, POLICY

        super().__init__(manifest)
        if manifest["schema_version"] == 2:
            if (tuple(manifest["input_spec"]["shape"]) != INPUT_SHAPE
                    or tuple(manifest["output_spec"]["shape"]) != OUTPUT_SHAPE or manifest.get("output") != OUTPUT):
                raise ValueError("Unexpected PyTorch detector input/output tensor contract")
        original_contract = {"color": "RGB", "resize": "ultralytics_letterbox", "rect": False,
                             "scale": 255.0, "precision": "float32"}
        if (manifest["input_resolution"] != [640, 640] or manifest["preprocessing"] not in (original_contract, POLICY)
                or manifest.get("nms_iou") != 0.70
                or [row["species_id"] for row in labels] != ["group:bird"]):
            raise ValueError("Unexpected bird-detect-v0 inference contract")
        original_open = Image.open
        try:
            wrapper = load_model(package / manifest["model_file"], Path(tempfile.gettempdir()) / "birdcam-ultralytics")
        finally:
            if getattr(Image.open, "__module__", None) == "ultralytics.utils.patches":
                Image.open = original_open
        self.session = TorchSession(wrapper.model, device, INPUT_SHAPE, OUTPUT_SHAPE, detector_head=True)
        self.runtime_provenance = self.session.get_runtime_info()


def torch_device(device):
    import torch

    target = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    if (target.type not in {"cpu", "cuda"}
            or (target.type == "cuda" and (not torch.cuda.is_available()
                or (target.index is not None and target.index >= torch.cuda.device_count())))):
        raise ValueError(f"Unavailable inference device: {device}")
    return target


def check_backend_available(backend, device="auto"):
    """Check selected runtime prerequisites without building or loading a model.

    Session initialization additionally verifies artifact bindings and for TRT the
    local adapter ABI, host libraries and board-qualified engine identity.
    """
    if backend == "mock" and device in ("auto", "cpu"):
        return
    if backend == "pytorch":
        torch_device(device)
        return
    if backend == "onnxruntime" and device in ("auto", "cpu"):
        import onnxruntime

        if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
            raise ValueError("ONNX Runtime CPUExecutionProvider is unavailable")
        return
    if backend == "tensorrt" and device in ("auto", "tensorrt", "cuda", "cuda:0"):
        import os
        from .trt82 import current_board

        board = current_board()
        if board.get("family") not in {"Jetson Nano", "Jetson TX2"}:
            raise ValueError("TensorRT backend requires a supported Jetson board")
        library = Path(os.environ.get("BIRDCAM_TRT_LIBRARY", ""))
        if not library.is_absolute() or not library.is_file():
            raise ValueError("BIRDCAM_TRT_LIBRARY must identify the installed native adapter")
        return
    raise ValueError(f"Unsupported inference backend/device: {backend}/{device}")


def load_backend(path, device="auto", *, backend=None, precision=None, trt_build=None) -> DetectorBackend | ClassifierBackend:
    package = Path(path)
    raw = validate_package(package)
    executor = backend or ("tensorrt" if device == "tensorrt" else raw.get("preferred_backend") or raw.get("backend"))
    if executor == "tensorrt" and device not in ("auto", "tensorrt", "cuda", "cuda:0"):
        raise ValueError(f"TensorRT requires the board GPU, got {device!r}")
    if executor != "tensorrt" and device == "tensorrt":
        raise ValueError(f"Backend {executor!r} conflicts with runtime.device=tensorrt")
    if precision not in (None, "fp32") and not (executor == "tensorrt" and precision == "fp16"):
        raise ValueError(f"Unsupported precision {precision!r} for {executor!r}")
    try:
        manifest = resolve_artifact(raw, executor)
    except ValueError as error:
        if executor == "tensorrt":
            raise ValueError("Unsupported inference: TensorRT execution requires a qualified ONNX package") from error
        raise
    if executor == "tensorrt":
        device = "tensorrt"
        if precision:
            trt_build = {"tensorrt_build_on_load": False, "tensorrt_workspace_mib": 256,
                         **(trt_build or {}), "tensorrt_precision": precision}
    model = _load_selected(package, manifest, device, read_labels(package), trt_build)
    # Persist fingerprints and wire identity from the complete immutable package.
    model.manifest = raw
    return model


def _load_selected(package, manifest, device, labels, trt_build):
    role, architecture = manifest["role"], manifest["architecture"]
    if device == "tensorrt" and (manifest["backend"], manifest["format"]) != ("onnxruntime", "onnx"):
        raise ValueError("Unsupported inference: TensorRT execution requires a qualified ONNX model package")
    if manifest["backend"] == "onnxruntime" and manifest["format"] == "onnx":
        if role == "classifier":
            from .onnx_classifier import OnnxClassifier
            return OnnxClassifier(package, manifest, device, labels, trt_build=trt_build)
        if role == "detector":
            from .onnx_detector import OnnxDetector
            return OnnxDetector(package, manifest, device, labels, trt_build=trt_build)
    if manifest["backend"] == "mock" and manifest["format"] == "json":
        options = json.loads((package / manifest["model_file"]).read_text(encoding="utf-8"))
        if not isinstance(options, dict):
            raise ValueError("Invalid mock parameters")
        if (role, architecture) == ("detector", "bright-region"):
            return _MockDetector(manifest, options)
        if (role, architecture) == ("classifier", "rgb-channel"):
            return _MockClassifier(manifest, options, labels)
    if manifest["backend"] == "pytorch":
        import torch

        target = torch_device(device)
        if target.type == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        kind = (role, architecture, manifest["format"])
        if role == "classifier" and manifest["format"] == "state_dict":
            return _TorchClassifier(package, manifest, target, labels)
        if kind == ("detector", "ultralytics.yolo11n", "bird-detect-v0"):
            return _TorchDetector(package, manifest, target, labels)
    raise ValueError(f"Unsupported inference backend: {manifest['backend']} / {architecture} / {role}")
