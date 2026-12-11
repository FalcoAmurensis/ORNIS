"""Loss, teacher freeze, branch switches and calibration isolation for B0 KD."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from birdtrace_kd_loss import calibrate, kd_terms, logit_loss, relational_loss


def test_exact_losses_and_frozen_teacher():
    g = torch.Generator().manual_seed(27)
    s = torch.randn(6, 11, generator=g, requires_grad=True)
    t = torch.randn(6, 7, generator=g, requires_grad=True)
    student = torch.randn(6, 3, generator=g, requires_grad=True)
    teacher = torch.randn(6, 3, generator=g, requires_grad=True)
    y = torch.tensor([0, 1, 2, 0, 1, 2])
    total, ce, kl, rel = kd_terms(
        student,
        s,
        y,
        teacher,
        t,
        torch.nn.CrossEntropyLoss(),
        temperature=2,
        alpha=0.5,
        beta=5,
    )
    p = (teacher.detach() / 2).softmax(1)
    expected_kl = (
        4 * (p * (p.log() - (student.detach() / 2).log_softmax(1))).sum(1).mean()
    )
    gram_s = torch.nn.functional.cosine_similarity(s[:, None], s[None, :], dim=2)
    gram_t = torch.nn.functional.cosine_similarity(t[:, None], t[None, :], dim=2)
    torch.testing.assert_close(kl, expected_kl)
    torch.testing.assert_close(rel, (gram_s - gram_t).square().mean())
    torch.testing.assert_close(total, ce + 0.5 * kl + 5 * rel)
    total.backward()
    assert s.grad.norm() > 0 and student.grad.norm() > 0
    assert teacher.grad is None and t.grad is None
    order = torch.tensor([5, 1, 2, 0, 4, 3])
    torch.testing.assert_close(relational_loss(s[order], t[order]), rel)
    assert not torch.isclose(relational_loss(s[order], t), rel)


@pytest.mark.parametrize(("alpha", "beta"), [(0, 0), (1, 0), (0, 1)])
def test_independent_objectives_and_native_ce(alpha, beta):
    student = torch.tensor([[0.3, -0.5], [0.4, 1.0]], requires_grad=True)
    s = torch.tensor([[1.0, 0.0], [1.0, 1.0]], requires_grad=True)
    t = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    y = torch.tensor([0, 1])
    ce = torch.nn.CrossEntropyLoss()
    total, raw_ce, _, _ = kd_terms(
        student,
        s,
        y,
        -student.detach() if alpha else None,
        t if beta else None,
        ce,
        temperature=4,
        alpha=alpha,
        beta=beta,
    )
    if not alpha and not beta:
        assert total is raw_ce
        assert torch.equal(
            torch.autograd.grad(total, student, retain_graph=True)[0],
            torch.autograd.grad(ce(student, y), student)[0],
        )
    total.backward()
    assert (s.grad is not None) == bool(beta)
    with pytest.raises(ValueError):
        logit_loss(student, t, 2)
    with pytest.raises(ValueError):
        relational_loss(s[:1], t)


def test_calibration_preserves_student_rng_and_uses_only_declared_candidates():
    from torch import nn

    seed = torch.Generator().manual_seed(23)
    model = nn.Module()
    model.features = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.ReLU())
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(4, 3))
    images = torch.randint(0, 256, (8, 3, 12, 12), dtype=torch.uint8, generator=seed)
    y = torch.arange(8) % 3
    targets = torch.randn(8, 2, 3, generator=seed)
    features = torch.randn(8, 2, 7, generator=seed)

    class Cache:
        def gather(self, idx, flips):
            return targets[idx, flips.long()], features[idx, flips.long()]

    cfg = {
        "calibration": {
            "batch_size": 4,
            "batches": 2,
            "seed": 15,
            "temperatures": [1, 2, 4],
            "alphas": [0.1, 0.5, 1.0],
            "betas": [1, 5, 10],
            "target_gradient_ratio": 0.5,
            "target_effective_classes": 2,
        }
    }
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    report = calibrate(model, images, y, Cache(), nn.CrossEntropyLoss(), "cpu", cfg)
    assert report["temperature"] in cfg["calibration"]["temperatures"]
    assert report["alpha"] in cfg["calibration"]["alphas"]
    assert report["beta"] in cfg["calibration"]["betas"]
    assert len(report["batches"]) == 2 and report["split"] == "train"
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
    assert all(p.grad is None for p in model.parameters())
