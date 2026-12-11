"""Editable device parameters shared by the API and the capture process."""
import math
import re

# None selects the calibrated threshold in the active model.
FIELDS = {
    "capture.source": (str, None, None),
    "capture.width": (int, 1, 4096), "capture.height": (int, 1, 4096),
    "capture.sample_fps": (float, 0.1, 120),
    "detector.confidence_threshold": (float, 0, 1),
    "classifier.confidence_threshold": (float, 0, 1),
    "classifier.top_k": (int, 1, 200),
    "observation.min_duration_sec": (float, 0, 3600),
    "observation.lost_timeout_sec": (float, 0.1, 3600),
    "observation.iou_threshold": (float, 0, 1),
    "sync.retry_interval_sec": (float, 0.1, 3600),
    "sync.timeout_sec": (float, 0.1, 120),
    "sync.batch_size": (int, 1, 1024),
}

def validate(values):
    if not isinstance(values, dict) or set(values) != set(FIELDS):
        raise ValueError("Incomplete or unexpected device settings")
    for key, (kind, low, high) in FIELDS.items():
        v = values[key]
        if key.endswith("confidence_threshold") and v is None:
            continue
        if kind is str:
            if not isinstance(v, str) or not re.fullmatch(r"synthetic|(?:csi|v4l2|webcam):[0-9]{1,3}", v):
                raise ValueError(key)
        elif (type(v) not in ((int,) if kind is int else (float, int))
              or not math.isfinite(v) or not low <= v <= high):
            raise ValueError(f"{key} must be between {low} and {high}")
    return values

def current(cfg):
    return {key: cfg[section].get(name) for key in FIELDS
            for section, name in [key.split(".")]}

def apply(cfg, values):
    for key, value in values.items():
        group, name = key.split(".")
        if value is None:
            cfg[group].pop(name, None)
        else:
            cfg[group][name] = value
