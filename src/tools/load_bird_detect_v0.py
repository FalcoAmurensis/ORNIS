"""Load the packaged Bird Data Engine detector from the experiment's local cache."""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bird_data.bird_detect_v0 import REVISION, SHA256, load_model

__all__ = ["REVISION", "SHA256", "load_detector"]


def load_detector():
    workspace = Path(os.environ.get("BIRD_DATA_WORKSPACE", ROOT / "workspace")).resolve()
    isolated = ROOT / "workspace/bird-detect-v0-libs"
    if importlib.util.find_spec("ultralytics") is None and isolated.is_dir():
        sys.path.insert(0, str(isolated))
    weights = workspace / "models/bird_detect_v0.pt"
    if not weights.is_file() and "BIRD_DATA_WORKSPACE" not in os.environ:
        weights = workspace / "torch-cache/checkpoints/bird_detect_v0.pt"
    return load_model(weights, workspace / "ultralytics-config")
