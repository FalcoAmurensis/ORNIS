import math
import os
import re
from pathlib import Path

from birdcam.packages import check_name

try:
    import tomllib
except ModuleNotFoundError:  # Isolated WSL model environment uses Python 3.10.
    import tomli as tomllib


def validate_nano_capture(cfg, values):
    """Apply the same budget before opening a camera from TOML, disk or dashboard."""
    if cfg["runtime"].get("profile") != "nano_2gb":
        return
    for key, limit in (("width", 1280), ("height", 720), ("sample_fps", 2)):
        value = values.get("capture." + key)
        if value is None or not 0 < value <= limit:
            raise ValueError(f"nano_2gb requires capture.{key} between 0 (exclusive) and {limit}")


def load_config(path):
    path = Path(path).resolve()
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    if os.getenv("BIRDCAM_DEVICE_ID"):
        cfg["device"]["id"] = os.environ["BIRDCAM_DEVICE_ID"]
    return prepare_config(cfg, path.parent)


def prepare_config(cfg, base):
    """Resolve files against the TOML location, including when started by Compose."""
    defaults = {
        "capture": {
            "sample_fps": 2,
            "eof": "stop",
            "realtime": False,
            "frame_count": 18,
            "retry_interval_sec": 2,
            "max_retries": -1,
        },
        "detector": {},
        "classifier": {"top_k": 5},
        "inference": {"warmup_iterations": 1, "batch_size": 1, "allow_fallback": False},
        "observation": {"min_duration_sec": 1, "lost_timeout_sec": 5, "iou_threshold": 0.3},
        "storage": {"database": "edge_data/observations.db", "images": "edge_data/images"},
        "sync": {
            "enabled": True,
            "batch_size": 32,
            "server_url": "http://localhost:8000",
            "retry_interval_sec": 10,
            "timeout_sec": 10,
            "heartbeat_interval_sec": 10,
        },
        "deployment": {"enabled": True, "poll_interval_sec": 10, "activation_mode": "staged", "bootstrap": "local"},
        "runtime": {"device": "auto", "tensorrt_build_on_load": False,
                    "tensorrt_precision": "fp16", "tensorrt_workspace_mib": 256},
    }
    for section, values in defaults.items():
        cfg[section] = values | cfg.get(section, {})
    device_id = cfg["device"]["id"]
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", device_id)
        or device_id.endswith(".")
        or re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", device_id.split(".")[0])
    ):
        raise ValueError("device.id must be a path-safe device name")
    bootstrap = cfg["deployment"]["bootstrap"]
    if bootstrap not in {"local", "registry"} or (bootstrap == "registry" and not cfg["deployment"]["enabled"]):
        raise ValueError("deployment.bootstrap must be local or use registry with deployment enabled")
    if "root" in cfg.get("registry", {}):
        cfg["registry"]["root"] = (base / cfg["registry"]["root"]).resolve()
    for role in ("detector", "classifier"):
        selection = cfg[role]
        if "model_id" in selection or "version" in selection:
            check_name(selection.get("model_id"))
            check_name(selection.get("version"))
            if "model_package" in selection or "root" not in cfg.get("registry", {}):
                raise ValueError(f"Set registry.root and choose either {role}.model_id/version or model_package")
            if cfg["deployment"]["enabled"] or bootstrap != "local":
                raise ValueError("Local model_id/version selection requires deployment.enabled=false and bootstrap=local")
        elif bootstrap == "local" and "model_package" not in selection:
            raise ValueError(f"Missing {role}.model_package or local model_id/version")
        if "backend" in selection and selection["backend"] not in ("mock", "pytorch", "onnxruntime", "tensorrt"):
            raise ValueError(f"Unknown {role}.backend")
        if "precision" in selection and selection["precision"] not in ("fp16", "fp32"):
            raise ValueError(f"Unknown {role}.precision")
    inference = cfg["inference"]
    if type(inference["warmup_iterations"]) is not int or inference["warmup_iterations"] < 1:
        raise ValueError("inference.warmup_iterations must be a positive integer")
    if type(inference["batch_size"]) is not int or inference["batch_size"] != 1:
        raise ValueError("The current inference contracts require batch_size=1")
    if inference["allow_fallback"] is not False:
        raise ValueError("This runtime requires explicit backend selection (allow_fallback=false)")
    for section, key in (
        ("storage", "database"),
        ("storage", "images"),
        ("detector", "model_package"),
        ("classifier", "model_package"),
    ):
        if key == "model_package" and key not in cfg[section]:
            continue
        cfg[section][key] = (base / cfg[section][key]).resolve()
    cache = cfg["deployment"].get("cache", cfg["storage"]["database"].parent / "model_cache")
    cfg["deployment"]["cache"] = (base / cache).resolve()
    capture = cfg["capture"]
    source = str(capture["source"])
    if source.startswith(("webcam:", "v4l2:", "csi:")):
        index = source.partition(":")[2]
        if not re.fullmatch(r"[0-9]+", index):
            raise ValueError("capture.source camera index must be a non-negative integer")
        if source.startswith("csi:") and ("width" in capture) != ("height" in capture):
            raise ValueError("CSI output width and height must be configured together")
    elif source != "synthetic":
        source = str((base / source).resolve())
    capture["source"] = source
    if capture["eof"] not in {"stop", "loop"}:
        raise ValueError("capture.eof must be stop or loop")
    for section, keys in {
        "capture": ["sample_fps", "retry_interval_sec"],
        "sync": ["retry_interval_sec", "timeout_sec", "heartbeat_interval_sec"],
        "deployment": ["poll_interval_sec"],
        "observation": ["lost_timeout_sec"],
    }.items():
        for key in keys:
            value = cfg[section][key]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section}.{key} must be positive")
    if (
        not math.isfinite(cfg["observation"]["min_duration_sec"])
        or cfg["observation"]["min_duration_sec"] < 0
    ):
        raise ValueError("observation.min_duration_sec must be non-negative")
    for section, key in (
        ("detector", "confidence_threshold"),
        ("classifier", "confidence_threshold"),
        ("observation", "iou_threshold"),
    ):
        if key in cfg[section] and not 0 <= cfg[section][key] <= 1:
            raise ValueError(f"{section}.{key} must be between 0 and 1")
    for section, key in (
        ("capture", "width"),
        ("capture", "height"),
        ("capture", "frame_count"),
        ("classifier", "top_k"),
    ):
        if key in cfg[section] and (type(cfg[section][key]) is not int or cfg[section][key] < 1):
            raise ValueError(f"{section}.{key} must be a positive integer")
    if type(capture["max_retries"]) is not int or capture["max_retries"] < -1:
        raise ValueError("capture.max_retries must be -1 or a non-negative integer")
    if type(cfg["sync"]["batch_size"]) is not int or cfg["sync"]["batch_size"] < 1:
        raise ValueError("sync.batch_size must be a positive integer")
    if cfg["deployment"]["activation_mode"] not in {"staged", "unload_first"}:
        raise ValueError("deployment.activation_mode must be staged or unload_first")
    runtime = cfg["runtime"]
    if runtime.get("profile", "default") not in ("default", "nano_2gb"):
        raise ValueError("Unsupported runtime.profile")
    nano = runtime.get("profile") == "nano_2gb"
    tactics = runtime.get("tensorrt_tactic_sources", "default")
    if tactics not in ("default", "internal") and not (nano and tactics == "auto"):
        raise ValueError("Expected default or internal TensorRT tactic sources")
    if nano:
        if runtime["device"] != "tensorrt" or any(
            cfg[role].get("backend", "tensorrt") != "tensorrt"
            or cfg[role].get("device", "tensorrt") not in ("auto", "tensorrt")
            for role in ("detector", "classifier")
        ):
            raise ValueError("nano_2gb requires the TensorRT backend for both roles")
        validate_nano_capture(cfg, {"capture." + key: v for key, v in capture.items()})
        capture["_nano_2gb"] = True
    if "tensorrt_cache_dir" in runtime:
        runtime["tensorrt_cache_dir"] = (base / runtime["tensorrt_cache_dir"]).resolve()
    for options in (runtime, cfg["detector"], cfg["classifier"]):
        device = options.get("device", "auto")
        if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|tensorrt|cuda(?::[0-9]+)?", device):
            raise ValueError(f"Unknown inference device {device!r}")
    if type(runtime["tensorrt_build_on_load"]) is not bool:
        raise ValueError("runtime.tensorrt_build_on_load must be a boolean")
    if runtime["tensorrt_precision"] not in ("fp16", "fp32"):
        raise ValueError("runtime.tensorrt_precision must be fp16 or fp32")
    if type(runtime["tensorrt_workspace_mib"]) is not int or runtime["tensorrt_workspace_mib"] <= 0:
        raise ValueError("runtime.tensorrt_workspace_mib must be a positive integer")
    return cfg
