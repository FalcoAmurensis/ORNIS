"""Load the exact synthet/bird-detect-v0 tensor weights into packaged YOLO11n."""

import hashlib
import io
import math
import os
from pathlib import Path

REVISION = "9658a46dcb8490a951b1d92ba27fb4ace7d5c857"
SHA256 = "e493c11f6799789eddeec46f394361d6831bb6d9e927a43c0f135b81f668e739"
ULTRALYTICS_VERSION = "8.4.67"


def load_model(weights: Path, config_dir: Path):
    """Restore verified tensors into the installed Ultralytics architecture."""
    import torch
    from torch import nn

    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn.modules.block import (
        C2PSA,
        DFL,
        SPPF,
        Attention,
        Bottleneck,
        C3k,
        C3k2,
        PSABlock,
    )
    from ultralytics.nn.modules.conv import Concat, Conv, DWConv
    from ultralytics.nn.modules.head import Detect
    from ultralytics.nn.tasks import DetectionModel

    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise ValueError("Use the model's recorded Ultralytics version 8.4.67")
    raw = weights.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Checkpoint differs from the pinned Hugging Face v0 LFS object")
    classes = [
        nn.SiLU,
        nn.BatchNorm2d,
        nn.ModuleList,
        nn.Sequential,
        nn.Conv2d,
        nn.Identity,
        nn.MaxPool2d,
        nn.Upsample,
        Attention,
        Bottleneck,
        C2PSA,
        C3k,
        C3k2,
        Concat,
        Conv,
        Detect,
        DFL,
        DWConv,
        PSABlock,
        SPPF,
        DetectionModel,
    ]
    allowed = {f"{c.__module__}.{c.__qualname__}" for c in classes}
    globals_used = torch.serialization.get_unsafe_globals_in_checkpoint(io.BytesIO(raw))
    if set(globals_used) - allowed:
        raise ValueError(f"Unrecognized checkpoint classes: {set(globals_used) - allowed}")
    with torch.serialization.safe_globals(classes):
        ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    source = ckpt.get("ema") or ckpt["model"]
    if type(source) is not DetectionModel or source.names != {0: "bird"}:
        raise ValueError("Unexpected v0 architecture or class names")
    if ckpt["version"] != ULTRALYTICS_VERSION:
        raise ValueError("Unexpected training version")
    # Build from the official package YAML; copy tensors only, using strict key/shape matching.
    wrapper = YOLO("yolo11n.yaml", task="detect", verbose=False)
    network = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
    network.load_state_dict(source.state_dict(), strict=True)
    network.names = {0: "bird"}
    network.args = wrapper.model.args
    network.task = "detect"
    wrapper.model = network.eval()
    return wrapper


def expanded_box(xyxy, size):
    x0, y0, x1, y1 = xyxy
    dx, dy = (x1 - x0) * 0.20, (y1 - y0) * 0.20
    return [
        max(0, math.floor(x0 - dx)),
        max(0, math.floor(y0 - dy)),
        min(size[0], math.ceil(x1 + dx)),
        min(size[1], math.ceil(y1 + dy)),
    ]


def infer_boxes(model, images, device):
    """Return score-sorted bird boxes in EXIF-oriented source pixel coordinates."""
    results = model.predict(
        source=images,
        imgsz=640,
        conf=0.50,
        iou=0.70,
        rect=False,
        half=False,
        device=device,
        verbose=False,
    )
    batch = []
    for image, result in zip(images, results, strict=True):
        if result.orig_shape != (image.height, image.width):
            raise ValueError("Detector and source dimensions differ")
        boxes = []
        for x0, y0, x1, y1, score, label in result.boxes.data.cpu().tolist():
            if label != 0 or not (
                0.50 <= score <= 1 and 0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height
            ):
                raise ValueError("Invalid bird-detect-v0 box")
            boxes.append({"score": score, "xyxy": [x0, y0, x1, y1]})
        batch.append(sorted(boxes, key=lambda box: -box["score"]))
    return batch
