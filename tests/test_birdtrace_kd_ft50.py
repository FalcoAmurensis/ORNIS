"""Exercise seven-epoch patience and exact AdamW/dropout resume through the native hook."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from train_birdtrace_kd_ft50 import (
    ARMS,
    LIMIT,
    OptimizerCheckpoint,
    SevenEpochMonitor,
    atomic_torch_save,
    epoch_result,
    restore_rng,
    rng_state,
    snapshot,
)


def test_only_two_arms_and_patience_seven_with_ce_tiebreak():
    assert ARMS == ("KD02", "KD03") and LIMIT == 50
    model = torch.nn.Linear(1, 1, bias=False)
    initial = epoch_result(
        {"loss": 1.0, "accuracy": 0.2, "macro_f1": 0.2}, "linear_probe", 24
    )
    watcher = SevenEpochMonitor((initial, snapshot(model), []))
    sequence = (
        [(0.5, 0.3)] * 6 + [(0.7, 0.3)] + [(0.7, 0.3), (0.7, 0.2)] + [(0.6, 0.2)] * 5
    )
    for epoch, (f1, ce) in enumerate(sequence, 1):
        with torch.no_grad():
            model.weight.fill_(epoch)
        stop = watcher.observe(
            model,
            epoch_result(
                {"loss": ce, "accuracy": f1, "macro_f1": f1}, "full-uniform", epoch
            ),
        )
        assert stop == (epoch == 14)
    watcher.restore(model)
    assert watcher.best["epoch"] == model.weight.item() == 9
    assert watcher.highest_ft_epoch == 7 and watcher.stale == 7


def test_interrupted_adamw_rng_and_post_resume_update_exact(tmp_path):
    device = torch.device("cpu")
    torch.manual_seed(421)
    model = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(4, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)

    def step(model, opt):
        opt.zero_grad(set_to_none=True)
        loss = model(torch.rand(5, 4)).square().mean()
        loss.backward()
        opt.step()
        return loss.item()

    with OptimizerCheckpoint() as capture:
        step(model, opt)
        step(model, opt)
        atomic_torch_save(
            tmp_path / "resume.pt",
            {
                "model": snapshot(model),
                "adamw": capture.optimizer.state_dict(),
                "rng": rng_state(device),
            },
        )
        uninterrupted = [step(model, opt) for _ in range(3)]
    saved = torch.load(tmp_path / "resume.pt", map_location="cpu", weights_only=True)
    resumed = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(4, 2))
    resumed.load_state_dict(saved["model"])
    fresh_opt = torch.optim.AdamW(resumed.parameters(), lr=0.03)
    restore_rng(saved["rng"], device)
    with OptimizerCheckpoint(saved["adamw"]):
        assert [step(resumed, fresh_opt) for _ in range(3)] == uninterrupted
    for key, t in model.state_dict().items():
        assert torch.equal(t, resumed.state_dict()[key])
    for a, b in zip(opt.state.values(), fresh_opt.state.values(), strict=True):
        for key, t in a.items():
            assert torch.equal(t, b[key])
