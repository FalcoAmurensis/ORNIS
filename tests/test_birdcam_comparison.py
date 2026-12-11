import json

import numpy as np
import pytest

from birdcam.compare import classifier_metrics, detector_metrics
from birdcam.edge.benchmark import benchmark
from birdcam.edge.config import load_config
from birdcam.edge.storage import EdgeStore
from pathlib import Path


def test_parity_rejects_different_pixels_and_counts_class_errors():
    left = [(b"a", [0, 2]), (b"b", [3, 1])]
    right = [(b"a", [2, 0]), (b"b", [3, 1])]
    result = classifier_metrics(left, right, ["x", "y"], ["y", "x"], 5)
    assert result["top1_agreement"] == .5 and result["topk_set_agreement"] == 1
    assert result["reference"]["accuracy"] == 1 and result["candidate"]["accuracy"] == .5
    assert np.isclose(result["candidate"]["macro_f1_all_package_classes"], 1/3)
    with pytest.raises(ValueError, match="preprocessing"):
        classifier_metrics(left, [right[0], (b"c", [3, 1])], ["x", "y"], ["y", "x"], 1)


def test_detector_comparison_counts_missed_empty_and_extra_frames():
    box = (0, 0, 10, 10)
    bird = [(box, .85)]
    cases = [(None, None, None, boxes) for boxes in ([box], [box], [])]
    result = detector_metrics([bird, bird, []], [bird, [], bird], cases)
    assert result["matched"] == result["candidate_only"] == result["reference_only"] == 1
    assert result["ground_truth"]["candidate"] == {"tp": 1, "fn": 1, "fp": 1}


@pytest.mark.parametrize("bootstrap", ["registry", "local"])
def test_benchmark_managed_bindings_use_an_isolated_database(tmp_path, bootstrap):
    from birdcam.edge.deployment import ModelManager
    from birdcam.edge.observation import Observations

    cfg = load_config(Path(__file__).resolve().parents[1] / "Edge/configs/development.toml")
    cfg["storage"] = {"database": tmp_path/"live.db", "images": tmp_path/"live-images"}
    cfg["deployment"]["cache"] = tmp_path/"live-cache"
    live = EdgeStore(**cfg["storage"])
    manager = ModelManager(cfg, live, Observations(cfg, live))
    manager.close()
    state = live.load_state(cfg["device"]["id"])
    cfg["deployment"]["bootstrap"] = bootstrap
    for role in ("detector", "classifier"):
        cfg[role]["model_package"] = tmp_path/"removed-bootstrap-mount"
    work = tmp_path/"benchmark"
    work.mkdir()
    result = benchmark(cfg, 5, work)
    assert result["stages"]["detect"]["count"] == 5
    assert result["stages"]["classify_crop"]["count"] > 0
    assert result["error"] is None and not any(result["inference_failures"].values())
    assert state == live.load_state(cfg["device"]["id"]) and live.pending_count() == 0
    json.dumps(result)
