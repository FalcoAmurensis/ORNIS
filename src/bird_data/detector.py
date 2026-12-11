"""Workspace registration and runtime for the pinned single-class bird detector."""

import importlib.util
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.request import urlopen

from .bird_detect_v0 import (
    REVISION,
    SHA256,
    ULTRALYTICS_VERSION,
    infer_boxes,
    load_model,
)
from .core import Invalid, Verification, file_hash, fingerprint, safe

NAME = "bird-detect-v0"
MODEL = "models/bird_detect_v0.pt"
URL = f"https://huggingface.co/synthet/bird-detect-v0/resolve/{REVISION}/bird_detect_v0.pt"
POLICY = {
    "model": "synthet/bird-detect-v0",
    "revision": REVISION,
    "weights_sha256": SHA256,
    "ultralytics": ULTRALYTICS_VERSION,
    "class": "bird",
    "imgsz": 640,
    "score_threshold": 0.50,
    "nms_iou": 0.70,
    "rect": False,
    "precision": "float32",
    "margin_per_side": 0.20,
    "selection": "highest_score",
    "coordinates": "exif_oriented_xyxy",
    "format": "lossless_rgb_png",
    "miss": "use_source",
}
POLICY_ID = fingerprint(POLICY)


def image_input(root, cfg, kind):
    choice = cfg["dataset"].get("image_input", "auto")
    if choice not in {"auto", "raw", NAME}:
        raise Invalid("image_input must be auto, raw or bird-detect-v0")
    if kind not in {"species", "unified"}:
        if choice == NAME:
            raise Invalid("bird-detect-v0 crops support species and unified datasets")
        return "raw"
    if choice == "auto":
        weights = safe(root, MODEL)
        if not weights.is_file():
            return "raw"
        if file_hash(weights) != SHA256:
            raise Verification("Registered bird-detect-v0 weights have changed")
        return NAME
    return choice


def status(root):
    weights = safe(root, MODEL)
    present = weights.is_file()
    try:
        runtime = version("ultralytics")
    except PackageNotFoundError:
        runtime = None
    return {
        "model": NAME,
        "policy_id": POLICY_ID,
        "relative_path": MODEL,
        "installed": present,
        "weights_verified": present and file_hash(weights) == SHA256,
        "ultralytics_version": runtime,
        "runtime_available": runtime == ULTRALYTICS_VERSION and all(
            importlib.util.find_spec(p) is not None for p in ("torch", "torchvision", "ultralytics")
        ),
    }


def install(root, local=None):
    destination = safe(root, MODEL)
    if destination.exists():
        if file_hash(destination) != SHA256:
            raise Verification(f"Different weights already exist at {destination}")
        return status(root)
    destination.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=safe(root, "staging"), delete=False) as output:
        stage = Path(output.name)
    try:
        with (
            Path(local).open("rb") if local else urlopen(URL, timeout=60) as source,
            stage.open("wb") as stream,
        ):
            shutil.copyfileobj(source, stream)
        if file_hash(stage) != SHA256:
            raise Verification("bird-detect-v0 checkpoint SHA-256 mismatch")
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)
    return status(root)


def create_predictor(root, cfg):
    weights = safe(root, MODEL)
    if not weights.is_file():
        raise Invalid("Run bird-data detector install to register the pinned v0 weights")
    device = str(cfg.get("detector", {}).get("device", "auto"))
    try:
        import torch

        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 4))
        with redirect_stdout(sys.stderr):
            model = load_model(weights, safe(root, "models/runtime-config"))
    except ImportError as exc:
        raise Invalid("Install the bird-data-engine[detector] optional dependencies") from exc

    def predict(images):
        try:
            with redirect_stdout(sys.stderr), torch.inference_mode():
                return infer_boxes(model, images, device)
        except RuntimeError as exc:
            raise Invalid(f"bird-detect-v0 failed on device {device}: {exc}") from exc

    return predict
