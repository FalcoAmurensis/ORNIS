"""Factorial objective parity, spatial contracts and gradients."""

import itertools
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from birdcam_factorial_losses import (
    CurriculumTemperature,
    FactorialLoss,
    ea_weight,
    kd_per_vector,
    pooled_regions,
    raw_entropy,
    standardize,
    student_local_logits,
)
from birdtrace_kd_loss import kd_terms


def config(flags, base_logit=False, relation=False):
    s, c, l, e = flags
    return {
        "distillation": {
            "ce_weight": 1.0,
            "logit_enabled": any(flags) or base_logit,
            "logit_weight": 0.5,
            "default_temperature": 2.0,
            "relation_loss": {"enabled": relation, "weight": 10.0},
            "sdd": {"enabled": s},
            "ctkd": {"enabled": c},
            "logit_standardization": {"enabled": l},
            "eakd": {"enabled": e},
        }
    }


def inputs():
    gen = torch.Generator().manual_seed(313)

    def random(*shape):
        return torch.randn(shape, generator=gen, requires_grad=True)

    return (
        random(3, 50),
        random(3, 8),
        torch.tensor([4, 1, 2]),
        random(3, 50),
        random(3, 5),
        torch.nn.CrossEntropyLoss(weight=torch.linspace(0.7, 1.3, 50)),
    )


@pytest.mark.parametrize("flags", itertools.product((False, True), repeat=4))
@pytest.mark.parametrize("baseline", [0, 1])
def test_all_32_cells_forward_backward(flags, baseline):
    # A resolved KD02-like B1 exercises inherited relation plus conditional logits.
    engine = FactorialLoss(config(flags, relation=bool(baseline)))
    args = inputs()
    local_s = torch.randn(3, 20, 50, requires_grad=True)
    local_t = torch.randn_like(local_s, requires_grad=True)
    loss, stats = engine(
        *args, student_local=local_s, teacher_local=local_t, progress=0.65
    )
    loss.backward()
    assert all(torch.isfinite(x) and not x.requires_grad for x in stats.values())
    assert torch.isfinite(args[0].grad).all()
    assert args[3].grad is None and args[4].grad is None and local_t.grad is None
    assert ("weighted_kd_loss" in stats) == any(flags)
    assert ("relation_loss" in stats) == bool(baseline)
    assert (local_s.grad is not None) == flags[0]
    if flags[1]:
        assert torch.isfinite(engine.ctkd.raw.grad) and engine.ctkd.raw.grad.abs() > 0


@pytest.mark.parametrize("logit,rel", itertools.product((False, True), repeat=2))
def test_all_legacy_objectives_and_gradients(logit, rel):
    args = inputs()
    historical = kd_terms(*args, temperature=2.0, alpha=0.5 * logit, beta=10.0 * rel)[0]
    loss, _ = FactorialLoss(config((False,) * 4, logit, rel))(*args)
    torch.testing.assert_close(loss, historical, rtol=0, atol=0)
    a = torch.autograd.grad(loss, args[0])[0]
    b = torch.autograd.grad(historical, args[0])[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_ctkd_gradient_sign_schedule_state_and_bounds():
    module = CurriculumTemperature()
    for progress, signed in ((0.0, 0.0), (0.5, -0.5), (1.0, -1.0)):
        t, coeff = module(progress)
        natural = 20 * module.raw.sigmoid() * (1 - module.raw.sigmoid())
        assert coeff == pytest.approx(signed)
        torch.testing.assert_close(
            torch.autograd.grad(t, module.raw)[0], signed * natural
        )
        assert 1 < t < 21
    opt = torch.optim.AdamW(module.parameters(), lr=0.001, weight_decay=0)
    y, _ = module(0.9)
    y.backward()
    opt.step()
    restored = CurriculumTemperature()
    restored.load_state_dict(module.state_dict())
    assert restored(0.9)[0].item() == module(0.9)[0].item()


def test_ls_each_vector_and_gradients():
    gen = torch.Generator().manual_seed(23)
    logits = torch.randn(3, 20, 50, requires_grad=True, generator=gen)
    z = standardize(logits, 1e-7)
    torch.testing.assert_close(standardize(7 * logits + 5, 1e-7), z)
    pattern = torch.randn(logits.shape, generator=gen)
    gradient = torch.autograd.grad((z * pattern).sum(), logits)[0]
    torch.testing.assert_close(
        gradient.sum(-1), torch.zeros_like(gradient.sum(-1)), atol=6e-6, rtol=0
    )
    # Scale invariance needs derivatives through the sample standard deviation.
    torch.testing.assert_close(
        (gradient * logits.detach()).sum(-1),
        torch.zeros_like(z[..., 0]),
        atol=2e-5,
        rtol=0,
    )
    equal = torch.full((1, 50), 7.0, requires_grad=True)
    standardize(equal, 1e-7).sum().backward()
    assert torch.isfinite(equal.grad).all()


def test_eakd_detach_unnormalized_entropy_weight_and_independent_temperature():
    args = inputs()
    s, _, _, t, _, _ = args
    ht, hs = raw_entropy(t, 3.0), raw_entropy(s, 3.0)
    weights = ea_weight(hs, ht, s.size(-1))
    expected_weights = (ht + ht * hs / math.log(50)) / 2
    torch.testing.assert_close(weights, expected_weights)
    assert not weights.requires_grad
    loss, stats = FactorialLoss(config((0, 1, 1, 1)))(*args, progress=1.0)
    per = kd_per_vector(
        standardize(s, 1e-7),
        standardize(t.detach(), 1e-7),
        stats["effective_temperature"],
    )
    want = args[-1](s, args[2]) + 0.5 * (per * expected_weights).mean()
    torch.testing.assert_close(loss, want)
    assert stats["eakd_weight_mean"] > 1
    bins = torch.stack([stats[f"eakd_weight_bin_{i}_fraction"] for i in range(8)])
    torch.testing.assert_close(bins.sum(), torch.tensor(1.0))


def test_sdd_ground_truth_correctness_weights_global_once_and_ea_after_regions():
    s = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, -2.0]], requires_grad=True)
    t = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    y = torch.zeros(2, dtype=torch.long)
    local_t = torch.zeros(2, 20, 3)
    # Different incorrect top classes on sample 2 still have matching correctness.
    local_t[:, :, 2] = 2
    local_t[:, 0, 0] = 3
    local_s = torch.randn_like(local_t)
    ce = torch.nn.CrossEntropyLoss()
    loss, stats = FactorialLoss(config((1, 0, 0, 1)))(
        s, None, y, t, None, ce, student_local=local_s, teacher_local=local_t
    )
    expected_local_weights = torch.ones(2, 20)
    expected_local_weights[0, 1:] = 2
    expected_local_weights[1, 0] = 2
    weights = ea_weight(raw_entropy(s, 3), raw_entropy(t, 3), 3)
    sample = (
        kd_per_vector(s, t, 2.0)
        + (kd_per_vector(local_s, local_t, 2.0) * expected_local_weights).sum(1)
    ) / 21
    torch.testing.assert_close(loss, ce(s, y) + 0.5 * (sample * weights).mean())
    torch.testing.assert_close(
        stats["sdd_consistent_loss"] + stats["sdd_complementary_loss"], sample.mean()
    )
    torch.testing.assert_close(
        stats["sdd_local_loss"] + stats["sdd_global_loss"], sample.mean()
    )


def test_spatial_order_classifier_and_student_inference_contract():
    from torchvision.models import mobilenet_v2

    model = mobilenet_v2(num_classes=50).eval()
    signature = tuple(model.state_dict())
    with torch.no_grad():
        pixels = torch.randn(1, 3, 224, 224)
        spatial = model.features(pixels)
        assert spatial.shape == (1, 1280, 7, 7)
        target = model(pixels)
        torch.testing.assert_close(target, model.classifier(spatial.mean((-1, -2))))
        fine = torch.nn.functional.adaptive_avg_pool2d(spatial, 4)
        coarse = torch.nn.functional.adaptive_avg_pool2d(fine, 2)
        expected = torch.cat((coarse.flatten(2), fine.flatten(2)), dim=2).transpose(
            1, 2
        )
        torch.testing.assert_close(
            student_local_logits(spatial, model.classifier),
            model.classifier[1](expected),
        )
        torch.testing.assert_close(
            pooled_regions(spatial.flip(-1))[:, 4:].reshape(1, 4, 4, 1280),
            expected[:, 4:].reshape(1, 4, 4, 1280).flip(2),
        )
        assert signature == tuple(model.state_dict())
        torch.testing.assert_close(model(pixels), target)


def test_invalid_local_tensor_rejected():
    with pytest.raises(ValueError, match="aligned"):
        FactorialLoss(config((1, 0, 0, 0)))(
            *inputs(),
            student_local=torch.ones(3, 21, 50),
            teacher_local=torch.ones(3, 20, 50),
        )
