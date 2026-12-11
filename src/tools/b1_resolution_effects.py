"""Paired photo accuracy contrasts for the preregistered 2 x 2 x 2 design."""

from itertools import combinations

import numpy as np
from run_b1_resolution import ARMS, CELLS, identifier

MODELS = [identifier(size, arm) for size, arm in CELLS] + ["birdtrace"]
FACTORS = ("resolution", "logit", "relation")


def contrasts():
    # Each effect is the mean of positive-sign cells minus the mean of negative-sign cells.
    signs = np.array(
        [
            [
                1 if size == 384 else -1,
                1 if arm in ("KD01", "KD03") else -1,
                1 if arm in ("KD02", "KD03") else -1,
            ]
            for size, arm in CELLS
        ]
    )
    unit = np.eye(len(MODELS))
    out = {}
    for degree in (1, 2, 3):
        for indices in combinations(range(3), degree):
            weights = np.prod(signs[:, indices], axis=1) / 4
            out["factor/" + "*".join(FACTORS[i] for i in indices)] = np.r_[weights, 0]
    for i, arm in enumerate(ARMS):
        out[f"resolution/{arm}"] = unit[4 + i] - unit[i]
        if i:
            for start, size in ((0, 224), (4, 384)):
                out[f"kd/{size}/{arm}"] = unit[start + i] - unit[start]
            out[f"interaction/{arm}"] = unit[4 + i] - unit[4] - unit[i] + unit[0]
    for i, model in enumerate(MODELS):
        out[f"baseline/{model}"] = unit[i] - unit[0]
        out[f"teacher_gap/{model}"] = unit[-1] - unit[i]
    return out


def group_means(correct, groups, masks, draws, seed):
    """Use one group sample for every model and slice, weighting each photo equally."""
    correct = np.asarray(correct, dtype=float)
    _, inverse = np.unique(groups, return_inverse=True)
    ng = int(inverse.max()) + 1
    n, m = correct.shape
    ones = np.column_stack((correct, np.ones(n)))
    sums = np.zeros((ng, len(masks), m + 1))
    for i, mask in enumerate(masks):
        np.add.at(sums[:, i], inverse[mask], ones[mask])
    samples = np.empty((draws, len(masks), m))
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 128):
        batch = min(128, draws - start)
        chosen = rng.integers(ng, size=(batch, ng))
        offset = ng * np.arange(batch)[:, None]
        freq = np.bincount((chosen + offset).ravel(), minlength=ng * batch).reshape(
            batch, ng
        )
        counts = (freq @ sums.reshape(ng, -1)).reshape(batch, len(masks), m + 1)
        np.divide(
            counts[:, :, :-1],
            counts[:, :, -1:],
            out=samples[start : start + batch],
            where=counts[:, :, -1:] != 0,
        )
        samples[start : start + batch][counts[:, :, -1] == 0] = np.nan
    return samples


def analyze(correct, groups, edges, draws=10000, seed=42):
    correct = np.asarray(correct, dtype=bool)
    groups, edges = np.asarray(groups), np.asarray(edges)
    n = len(correct)
    if (
        correct.shape != (n, len(MODELS))
        or groups.shape != (n,)
        or edges.shape != (n,)
        or n == 0
    ):
        raise ValueError("Expected paired observations for all nine models")
    masks = {
        "all": np.ones(n, dtype=bool),
        "edge<=224": edges <= 224,
        "225<=edge<=383": (edges > 224) & (edges < 384),
        "edge>=384": edges >= 384,
    }
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("Empty native resolution slice")
    samples = group_means(correct, groups, list(masks.values()), draws, seed)
    effects = []
    for i, (name, mask) in enumerate(masks.items()):
        mean = correct[mask].mean(axis=0)
        for term, weight in contrasts().items():
            if i and not term.startswith("resolution/"):
                continue
            dist = (samples[:, i] @ weight) * 100
            lo, hi = np.nanquantile(dist, [0.025, 0.975])
            effects.append(
                {
                    "term": term,
                    "sample": name,
                    "n": int(mask.sum()),
                    "groups": len(set(groups[mask])),
                    "delta_pp": float(100 * (mean @ weight)),
                    "low_pp": float(lo),
                    "high_pp": float(hi),
                }
            )
    return effects
