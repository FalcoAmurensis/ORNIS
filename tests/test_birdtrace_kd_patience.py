"""Regression smoke for strict FT stopping and checkpoint restoration."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from train_birdtrace_kd_patience import LIMIT, CheckpointMonitor, epoch_result, snapshot


def run_curve(curve, probe_f1=0.1):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    probe = epoch_result(
        {"loss": 1.0, "accuracy": probe_f1, "macro_f1": probe_f1}, "linear-probe", 24
    )
    monitor = CheckpointMonitor((probe, snapshot(model), []))
    for epoch, (f1, ce) in enumerate(curve, 1):
        with torch.no_grad():
            model.weight.fill_(epoch)
        record = epoch_result(
            {"loss": ce, "accuracy": f1, "macro_f1": f1}, "full-uniform", epoch
        )
        if monitor.observe(model, record):
            break
    monitor.restore(model)
    return monitor, epoch, model.weight.item()


def test_lower_ce_tie_updates_state_without_resetting_patience():
    curve = [
        (0.5, 0.4),
        (0.55, 0.5),
        (0.55, 0.6),
        (0.55, 0.4),
        (0.5, 0.3),
        (0.51, 0.2),
        (0.54, 0.2),
        (0.8, 0.5),
    ]
    monitor, stopped, restored = run_curve(curve)
    assert (stopped, monitor.highest_ft_epoch, monitor.stale) == (7, 2, 5)
    assert monitor.best["epoch"] == restored == 4


def test_strict_improvement_resets_counter_and_caps_at_30():
    curve = [(0.5, 0.4)] * 5 + [(0.5 + k / 100, 0.4) for k in range(1, LIMIT - 4)]
    monitor, stopped, restored = run_curve(curve)
    assert stopped == restored == LIMIT
    assert monitor.highest_ft_epoch == LIMIT and monitor.stale == 0


def test_restore_a_better_selected_probe_if_finetuning_degrades():
    monitor, stopped, restored = run_curve([(0.3, 0.4)] * 10, probe_f1=0.9)
    assert stopped == 6 and monitor.best["stage"] == "linear-probe"
    assert restored == 0.0
