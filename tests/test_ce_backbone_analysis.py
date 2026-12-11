"""Matched photo corrections, group sampling, and the strict detector denominator."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_analysis as analysis


def test_cluster_draws_share_models_and_do_not_count_seeds_as_photos():
    # The first two photos share one group. The second candidate has exactly the
    # opposite paired change from the first, on every seed and photo.
    base = np.array([[0, 0, 1], [1, 1, 0]], dtype=bool)
    better_a = np.array([[1, 1, 0], [1, 1, 0]], dtype=bool)
    better_b = np.array([[0, 0, 1], [0, 0, 1]], dtype=bool)
    first, second = analysis.paired_top1(
        np.stack((base, better_a, better_b)), np.array(["g", "g", "h"]), draws=1024
    )
    assert [s["corrected"] for s in first["seeds"]] == [2, 0]
    assert [s["regressed"] for s in first["seeds"]] == [1, 0]
    assert first["mean_delta_pp"] == pytest.approx(100 / 6)
    assert second["mean_delta_pp"] == pytest.approx(-100 / 6)
    # All-g or all-h draws have gain +/- 0.5 when averaged over the two seeds.
    assert first["group_ci95_pp"] == pytest.approx([-50, 50])
    assert first["group_ci95_pp"] == pytest.approx(
        -np.array(second["group_ci95_pp"])[::-1]
    )
    assert first["paired_seed_sd_pp"] == pytest.approx(np.std([100 / 3, 0], ddof=1))


def test_strict_misses_use_all_photos():
    result = analysis._strict(
        np.array([0, 1, 1, 0]), np.array([0, -1, 1, 1]), ["a", "b"]
    )
    assert result["n"] == 4
    assert result["correct"] == 2
    assert result["detector_misses"] == 1
    assert result["accuracy"] == 0.5
    assert result["confusion"] == [[1, 1, 0], [0, 1, 1]]


def test_partial_selection_rejected_before_any_input_is_opened(tmp_path):
    frozen = {"runs": [{"seed": 42, "backbone": "mobilenet_v2"}]}
    with pytest.raises(ValueError, match="12 cells"):
        analysis._check_inputs(tmp_path, tmp_path / "absent-manifest", frozen)
