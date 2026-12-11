"""Independent CPU references for the held-out bird representation diagnostics."""

import sys
from pathlib import Path

import numpy as np
import pytest

cdist = pytest.importorskip("scipy.spatial.distance").cdist
silhouette_score = pytest.importorskip("sklearn.metrics").silhouette_score
pytest.importorskip("torchvision")
pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from evaluate_bird_diagnostics import representation_metrics


def test_cosine_reference_including_tied_votes_and_singleton():
    reference = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1]])
    train = np.array([0, 0, 1, 1, 2])
    query = np.array([[1, 0], [1, 0.1], [0, 1], [0.2, 1], [1, 1]])
    truth = np.array([0, 0, 1, 1, 2])
    predictions, ties = [], 0
    for distances in cdist(query, reference, metric="cosine"):
        nearby = sorted(range(len(train)), key=lambda i: (distances[i], i))[:5]
        votes = {}
        for i in nearby:
            votes.setdefault(train[i], []).append(1 - distances[i])
        scores = {label: (len(v), sum(v), -label) for label, v in votes.items()}
        winner = max(scores, key=scores.get)
        ties += sum(len(v) == len(votes[winner]) for v in votes.values()) > 1
        predictions.append(winner)
    obs = representation_metrics(reference, train, query, truth, device="cpu")
    assert obs["knn_correct"] == sum(predictions == truth)
    assert obs["knn_tie_count"] == ties > 0
    assert obs["silhouette_score"] == pytest.approx(
        silhouette_score(
            cdist(query, query, metric="cosine").clip(0, 2).round(12),
            truth,
            metric="precomputed",
        )
    )


def test_reference_order_and_class_order_for_exact_ties():
    features = np.ones((6, 2), dtype=np.float32)
    # Sixth reference shares the boundary distance. First five vote 2/2/1.
    obs = representation_metrics(
        features, [1, 1, 0, 0, 2, 1], features[:1], [0], device="cpu"
    )
    assert obs["knn_correct"] == obs["knn_tie_count"] == 1
    assert obs["silhouette_score"] is None
