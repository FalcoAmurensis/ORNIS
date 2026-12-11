"""Analytic references for the common probability and class-decision diagnostics."""

import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from bird_classification_metrics import classification_metrics


def test_uniform_four_way_including_class_and_confidence_ties():
    raw = np.zeros((4, 4))
    result = classification_metrics(raw, np.arange(4))
    assert result["correct"] == 1
    assert result["accuracy"] == result["balanced_accuracy"] == 0.25
    assert result["top3_accuracy"] == 0.75
    assert result["mcc"] == result["ece"] == 0.0
    assert result["nll"] == pytest.approx(np.log(4))
    assert result["brier"] == result["aurc"] == 0.75
    assert result["macro_f1"] == pytest.approx(0.1)
    assert result["worst_class_indices"] == [1, 2, 3]
    assert result["worst_class_recall"] == 0.0
    assert result["min_class_support"] == result["worst_class_min_support"] == 1
    assert result["calibration_bins"][3]["n"] == 4
    assert result["calibration_bins"][3]["mean_confidence"] == 0.25
    assert result["calibration_bins"][2]["accuracy"] is None
    assert np.array_equal(raw, np.zeros((4, 4)))
    json.dumps(result, allow_nan=False)


def test_imbalanced_confusion_absent_support_and_defined_macro_classes():
    truth = np.array([0, 0, 0, 1, 1, 2], dtype=np.uint32)
    predicted = np.array([0, 0, 1, 1, 2, 1])
    probs = np.full((6, 4), 0.05)
    probs[np.arange(6), predicted] = 0.85
    result = classification_metrics(np.log(probs), truth)
    assert result["confusion"] == [[2, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0] * 4]
    assert result["accuracy"] == 0.5
    assert result["balanced_accuracy"] == pytest.approx(7 / 18)
    assert result["mcc"] == pytest.approx(5 / 22)
    assert result["macro_f1"] == pytest.approx((0.8 + 0.4) / 3)
    assert result["worst_class_indices"] == [2]
    assert result["per_class"][3] == {
        "index": 3,
        "support": 0,
        "predicted": 0,
        "correct": 0,
        "recall": None,
        "f1": None,
    }
    assert result["nll"] == pytest.approx(-np.log(probs[np.arange(6), truth]).mean())
    assert result["brier"] == pytest.approx(
        np.square(probs - np.eye(4)[truth]).sum(1).mean()
    )
    assert result["ece"] == pytest.approx(0.35)

    # A predicted-only class contributes a zero F1, but does not have a recall.
    other = classification_metrics([[0, 2, 1], [2, 0, 1]], [0, 0])
    assert other["macro_f1"] == pytest.approx(1 / 3)
    assert other["macro_f1_observed_classes"] == pytest.approx(2 / 3)
    assert other["balanced_accuracy"] == 0.5 and other["mcc"] == 0
    assert other["per_class"][1]["recall"] is None
    assert other["per_class"][1]["f1"] == 0


def test_aurc_equals_average_over_all_tie_orderings_and_is_row_invariant():
    p = np.array([[0.99, 0.01], [0.8, 0.2], [0.2, 0.8], [0.6, 0.4]])
    y = np.array([1, 0, 0, 0])
    refs = []
    for tied in permutations((1, 2)):
        idx = [0, *tied, 3]
        errors = p[idx].argmax(1) != y[idx]
        refs.append(np.mean(np.cumsum(errors) / np.arange(1, 5)))
    expected = np.mean(refs)
    assert expected == pytest.approx(35 / 48)
    for order in permutations(range(4)):
        ix = list(order)
        result = classification_metrics(np.log(p[ix]), y[ix])
        assert result["aurc"] == pytest.approx(expected)
    easiest_first = classification_metrics(np.log([[0.99, 0.01], [0.55, 0.45]]), [0, 1])
    hardest_first = classification_metrics(np.log([[0.99, 0.01], [0.55, 0.45]]), [1, 0])
    assert easiest_first["aurc"] == 0.25 and hardest_first["aurc"] == 0.75


def test_ece_sums_absolute_gaps_per_bin_and_includes_endpoint_one():
    p = [[0.6, 0.4], [0.6, 0.4], [0.99, 0.01], [0.99, 0.01]]
    # Low-confidence pair has 100% accuracy, high-confidence pair has 50%.
    r = classification_metrics(np.log(p), [0, 0, 0, 1])
    assert r["ece"] == pytest.approx((0.4 + 0.49) / 2)
    assert (
        len(r["calibration_bins"]) == 15
        and sum(b["n"] for b in r["calibration_bins"]) == 4
    )
    wrong = classification_metrics([[1000, -1000]], [1])
    assert wrong["nll"] == 2000.0 and wrong["brier"] == 2.0
    assert wrong["aurc"] == wrong["ece"] == 1.0
    assert wrong["calibration_bins"][-1]["mean_confidence"] == 1.0
    assert wrong["top3_accuracy"] == 1.0


def test_metrics_invariant_to_row_logit_shifts_and_perfect_prediction_aurc():
    x = np.array([[7.0, 2.0, -1.0, 0.0], [-2.0, 4.0, 1.0, 0.0]])
    y = np.array([0, 1])
    base = classification_metrics(x, y)
    shifted = classification_metrics(x + np.array([[10000], [-5000]]), y)
    assert base["aurc"] == 0.0 and base["mcc"] == 1.0
    for key in (
        "accuracy",
        "top3_accuracy",
        "mcc",
        "balanced_accuracy",
        "nll",
        "ece",
        "brier",
        "aurc",
    ):
        assert shifted[key] == pytest.approx(base[key])
    singleton = classification_metrics([[12]], [0])
    assert singleton["top3_accuracy"] == singleton["accuracy"] == 1.0
    assert (
        singleton["mcc"]
        == singleton["ece"]
        == singleton["brier"]
        == singleton["aurc"]
        == 0.0
    )


@pytest.mark.parametrize(
    ("logits", "labels"),
    [
        (np.ones((0, 2)), []),
        (np.ones((2, 0)), [0, 0]),
        ([1.0, 2.0], [1]),
        ([[0.0, np.nan]], [0]),
        ([[0.0, np.inf]], [0]),
        ([[0.0, 0.0]], [-1]),
        ([[0.0, 0.0]], [2]),
        ([[0.0, 0.0]], [0.5]),
        ([[0.0, 0.0]], [True]),
        ([[0.0, 0.0]], [[0]]),
        ([[0.0, 0.0], [1.0, 1.0]], [1]),
        ([["1", "2"]], [1]),
    ],
)
def test_invalid_inputs(logits, labels):
    with pytest.raises(ValueError):
        classification_metrics(logits, labels)
