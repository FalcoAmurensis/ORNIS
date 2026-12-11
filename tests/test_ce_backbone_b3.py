"""The late-added B3 cell uses the same CE student, views and KD objectives."""

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("kd_calibration")

torch = pytest.importorskip("torch")
models = pytest.importorskip("torchvision.models")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_b3 as b3
import ce_backbone_kd_train as kd
import ce_backbone_train as ce
from birdtrace_kd_cache import SplitCache


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    registry = ce.ARCHITECTURES.copy()
    registry.pop(b3.BACKBONE, None)
    monkeypatch.setattr(ce, "ARCHITECTURES", registry)


def test_registration_is_additive_and_detects_conflicting_architecture():
    other = ce.ARCHITECTURES.copy()
    b3.register_b3()
    b3.register_b3()
    assert ce.ARCHITECTURES == {**other, b3.BACKBONE: models.efficientnet_b3}
    assert b3.WEIGHTS_URL == models.EfficientNet_B3_Weights.IMAGENET1K_V1.url
    assert len(b3.WEIGHTS_SHA256) == 64 and b3.WEIGHTS_SHA256.startswith("b3899882")
    ce.ARCHITECTURES[b3.BACKBONE] = models.efficientnet_b2
    with pytest.raises(ValueError, match="conflicting|different"):
        b3.register_b3()


def test_kd_refuses_unpinned_b3_initialization(tmp_path):
    path = tmp_path / "different.pth"
    path.write_bytes(b"wrong state")
    with pytest.raises(ValueError, match="initialization hash"):
        kd._identities(
            b3.BACKBONE, {"train": [], "val": []}, path, torch.device("cpu"), 32
        )


@pytest.mark.parametrize("arm", kd.ARMS)
def test_b3_pooled_features_and_all_original_kd_objectives(arm):
    ce.configure_runtime()
    b3.register_b3()
    assert b3.BACKBONE in kd.BACKBONES
    network = ce.build_model(b3.BACKBONE, 50).eval()
    assert network.classifier[0].p == 0.2
    generator = torch.Generator().manual_seed(132)
    pixels = torch.randint(256, (2, 3, 64, 64), dtype=torch.uint8, generator=generator)
    labels = torch.tensor([17, 22])
    with torch.no_grad():
        normalized = ce.prepare(pixels, "cpu")
        pooled = network.pooled_features(normalized)
        assert pooled.shape == (2, 1536)
        assert torch.equal(network.classify(pooled), network(normalized))
    teacher = SplitCache(
        torch.randn(2, 2, 50, generator=generator).numpy(),
        torch.randn(2, 2, 1216, generator=generator).numpy(),
    )
    before = network.classifier[-1].weight.detach().clone()
    result = kd._kd_epoch(
        network,
        ce.FT,
        1,
        42,
        pixels,
        labels,
        None,
        ce._optimizer(network, ce.FT),
        torch.nn.CrossEntropyLoss(),
        2,
        "cpu",
        teacher,
        kd.coefficients(arm),
    )
    assert result["relation_raw"] > 0 and result["kl_raw"] > 0
    assert (result["relation_weighted"] > 0) == (arm in ("KD02B2", "KD03B2"))
    assert (result["kl_weighted"] > 0) == (arm in ("KD01B2", "KD03B2"))
    assert result["total"] == pytest.approx(
        result["ce"] + result["kl_weighted"] + result["relation_weighted"]
    )
    assert not torch.equal(before, network.classifier[-1].weight)
