"""Closed-set diagnostics from unscaled classifier logits and class-index labels."""

import numpy as np


def _calibration(confidence, correct):
    # Bins are left-closed; the final bin includes 1. Empty bins contribute zero.
    edges = np.linspace(0.0, 1.0, 16)
    which = np.searchsorted(edges[1:-1], confidence, side="right")
    count = np.bincount(which, minlength=15)
    hits = np.bincount(which, weights=correct, minlength=15)
    conf_sum = np.bincount(which, weights=confidence, minlength=15)
    bins = [
        {
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "n": int(n),
            "accuracy": float(hits[i] / n) if n else None,
            "mean_confidence": float(conf_sum[i] / n) if n else None,
        }
        for i, n in enumerate(count)
    ]
    return float(np.abs(hits - conf_sum).sum() / len(correct)), bins


def _aurc(confidence, correct):
    """Mean prefix risk at coverage k/N, k=1..N, averaged over all tie orderings."""
    order = np.argsort(-confidence, kind="stable")
    descending = confidence[order]
    starts = np.flatnonzero(np.r_[True, descending[1:] != descending[:-1]])
    n = len(order)
    sizes = np.diff(np.r_[starts, n])
    errors = np.add.reduceat((~correct[order]).astype(np.int64), starts)
    # At position j inside a confidence tie the expected number of errors from
    # that tie is j * errors_in_tie / size; errors from earlier ties are fixed.
    earlier = np.cumsum(errors) - errors
    k = np.arange(1, n + 1)
    j = k - np.repeat(starts, sizes)
    expected_errors = np.repeat(earlier, sizes) + j * np.repeat(errors / sizes, sizes)
    return float(np.mean(expected_errors / k))


def classification_metrics(logits, labels):
    """Return JSON-compatible diagnostics, with one row per classified example.

    `logits[i, j]` is the original pre-softmax logit for class index j. All
    probabilities use temperature 1. Pass detected rows for detector-conditional
    evaluation. An unclassified image has no probability vector.

    Top-1 and top-min(3,C) break equal logits in ascending class index order.
    Balanced accuracy and worst recall include only represented true classes.
    Macro-F1 includes the union of observed true and predicted classes. The
    observed-class variant averages F1 only for represented true classes. If MCC
    has zero denominator it is 0. Brier is the mean sum of squared errors over
    classes (range 0..2). ECE uses 15 equal-width maximum-confidence bins.
    AURC is mean error among the k most confident examples for every k=1..N,
    taking the expected prefix error across permutations of tied confidences.
    """
    raw = np.asarray(logits)
    y = np.asarray(labels)
    if raw.ndim != 2 or min(raw.shape) == 0 or raw.dtype.kind not in "iuf":
        raise ValueError("logits must be a nonempty numeric matrix [examples, classes]")
    scores = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("logits must be finite")
    n, c = scores.shape
    if y.shape != (n,) or y.dtype.kind not in "iu" or np.any(y >= c) or np.any(y < 0):
        raise ValueError(
            "labels must be one integer class index in [0, classes) per row"
        )
    y = y.astype(np.intp, copy=False)
    ranking = np.argsort(-scores, axis=1, kind="stable")
    pred = ranking[:, 0]
    idx = np.arange(n)
    correct = pred == y
    accuracy = float(correct.mean())
    row_max = scores[idx, pred]
    target_logit = scores[idx, y]
    with np.errstate(over="ignore", under="ignore"):
        prob = np.exp(scores - row_max[:, None])
    # Sum in class-rank order: permutations of the same logits then have exactly
    # equal confidence, independent of the order of the class columns.
    denominator = np.take_along_axis(prob, ranking, axis=1).sum(axis=1)
    confidence = 1.0 / denominator
    prob /= denominator[:, None]
    prob[idx, y] -= 1.0
    brier = float(np.square(prob).sum(axis=1).mean())
    # Halving before subtracting also handles opposite, very large finite logits.
    half_gap = row_max * 0.5 - target_logit * 0.5
    nll = 2.0 * float((half_gap / n).sum()) + float(np.log(denominator).mean())
    if not np.isfinite(nll):
        raise OverflowError("Mean negative log-likelihood exceeds the float64 range")

    confusion = np.bincount(y * c + pred, minlength=c * c).reshape(c, c)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    tp = confusion.diagonal()
    present = support > 0
    active = support + predicted > 0
    recall = np.divide(tp, support, out=np.zeros(c), where=present)
    f1 = np.divide(2.0 * tp, support + predicted, out=np.zeros(c), where=active)
    worst = float(recall[present].min())
    worst_indices = np.flatnonzero(present & (recall == worst))
    t = support.astype(np.float64)
    p = predicted.astype(np.float64)
    mcc_denom = np.sqrt(max(float(n * n - p @ p), 0.0) * max(float(n * n - t @ t), 0.0))
    mcc = float((int(correct.sum()) * n - t @ p) / mcc_denom) if mcc_denom else 0.0
    ece, bins = _calibration(confidence, correct)

    return {
        "n": n,
        "num_classes": c,
        "class_order": list(range(c)),
        "correct": int(correct.sum()),
        "accuracy": accuracy,
        "balanced_accuracy": float(recall[present].mean()),
        "mcc": mcc,
        "top3_accuracy": float(
            (ranking[:, : min(3, c)] == y[:, None]).any(axis=1).mean()
        ),
        "nll": nll,
        "ece": ece,
        "brier": brier,
        "aurc": _aurc(confidence, correct),
        "macro_f1": float(f1[active].mean()),
        "macro_f1_observed_classes": float(f1[present].mean()),
        "worst_class_recall": worst,
        "worst_class_indices": worst_indices.tolist(),
        "min_class_support": int(support[present].min()),
        "worst_class_min_support": int(support[worst_indices].min()),
        "confusion": confusion.tolist(),
        "per_class": [
            {
                "index": i,
                "support": int(support[i]),
                "predicted": int(predicted[i]),
                "correct": int(tp[i]),
                "recall": float(recall[i]) if present[i] else None,
                "f1": float(f1[i]) if active[i] else None,
            }
            for i in range(c)
        ],
        "calibration_bins": bins,
    }
