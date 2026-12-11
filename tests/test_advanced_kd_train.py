import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import advanced_kd_train as train
import ce_backbone_train as ce
from advanced_kd_features import frozen_regions, region_features
from birdcam_factorial_losses import FactorialLoss
from birdtrace_kd_cache import SplitCache
from train_baseline import prepare


class SmallNative(torch.nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        from torchvision.models.convnext import LayerNorm2d

        self.features = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 3, stride=2))
        self.classifier = torch.nn.Sequential(LayerNorm2d(5), torch.nn.Linear(5, 10))


def selected():
    return {"backbone": "convnext_tiny", "size": 384, "arm": "KD03", "seed": 42}


def test_cached_region_features_match_native_head_both_views(tmp_path):
    model = ce.Student(SmallNative(), 4, "convnext_tiny").eval()
    dev = torch.device("cpu")
    imgs = torch.randint(256, (3, 3, 16, 16), dtype=torch.uint8)
    cached = frozen_regions(model, imgs, dev, 2, tmp_path, "example")
    reused = frozen_regions(model, imgs, dev, 2, tmp_path, "example")
    torch.testing.assert_close(reused, cached)
    for v in (0, 1):
        spatial = model.features(prepare(imgs.flip(-1) if v else imgs, dev))
        from birdcam_factorial_losses import pooled_regions

        pooled = pooled_regions(spatial)
        native_logits = torch.stack(
            [
                model.classifier[-1](
                    model.pool_norm(pooled[:, i, :, None, None]).flatten(1)
                )
                for i in range(20)
            ],
            dim=1,
        )
        block = cached[v * len(imgs) : (v + 1) * len(imgs)]
        torch.testing.assert_close(model.classifier[-1](block), native_logits)
        torch.testing.assert_close(region_features(model, spatial), block)


def test_resumed_head_and_finetune_match_uninterrupted(tmp_path, monkeypatch):
    ce.configure_runtime()
    monkeypatch.setattr(train, "LIMITS", {"head": 2, "finetune": 2})
    monkeypatch.setattr(train.b1, "BATCH", 3)
    keys = ["a", "b", "c"]
    dev = torch.device("cpu")
    images, labels, rows, targets = {}, {}, {}, {}
    for split in ("train", "val"):
        n = 6 if split == "train" else 3
        views = 2 if split == "train" else 1
        images[split] = torch.randint(256, (n, 3, 16, 16), dtype=torch.uint8)
        labels[split] = torch.arange(n) % 3
        rows[split] = [
            {
                "photo_id": i,
                "group_id": str(i),
                "sha256": str(i),
                "training_label": keys[i % 3],
            }
            for i in range(n)
        ]
        targets[split] = SplitCache(
            torch.randn(n, views, 3).numpy(), torch.randn(n, views, 7).numpy()
        )
    local = torch.randn(6, 2, 20, 3).numpy()
    config = train.recipe(selected(), "1111", 42)
    identity = {"fingerprint": "same", "mask": "1111"}

    def invoke(path, phase, max_epochs):
        torch.manual_seed(42)
        model = ce.Student(SmallNative(), 3, "convnext_tiny")
        state = (
            torch.load(path / "resume.pt", weights_only=True)
            if (path / "resume.pt").exists()
            else {}
        )
        args = SimpleNamespace(
            seed=42, phase=phase, max_epochs=max_epochs, scratch=tmp_path / "cache"
        )
        return train.fit(
            args,
            path,
            model,
            FactorialLoss(config),
            config,
            images,
            labels,
            keys,
            rows,
            targets,
            local,
            "key",
            identity,
            dev,
            state,
        )

    full = tmp_path / "full"
    partial = tmp_path / "partial"
    full.mkdir()
    partial.mkdir()
    assert invoke(full, "all", None) == "complete"
    for phase, expected in (
        ("head", "head"),
        ("head", "finetune"),
        ("finetune", "finetune"),
        ("finetune", "complete"),
    ):
        assert invoke(partial, phase, 1) == expected
    left = train.read_json(full / "metrics.json")
    right = train.read_json(partial / "metrics.json")
    assert left["selected_epoch"] == right["selected_epoch"]
    assert left["validation"] == right["validation"]
    assert [row["optimizer_batches"] for row in left["history"]] == [
        row["optimizer_batches"] for row in right["history"]
    ]
    for key, value in torch.load(full / "weights.pt", weights_only=True).items():
        assert torch.equal(
            value, torch.load(partial / "weights.pt", weights_only=True)[key]
        )
    progress = train.read_json(partial / "progress.json")
    assert progress["phase"] == "complete" and len(progress["epochs"]) == 4
    assert all(row["started_at"] < row["finished_at"] for row in progress["epochs"])


@pytest.mark.parametrize("mask", [f"{i:04b}" for i in range(16)])
def test_masks_preserve_selected_relation_and_logit_switches(mask):
    for arm in train.b1.ARMS:
        config = train.recipe(dict(selected(), arm=arm), mask, 42)
        objective = FactorialLoss(config)
        assert objective.logit_enabled == (int(mask, 2) != 0 or arm in ("KD01", "KD03"))
        assert objective.relation_enabled == (arm in ("KD02", "KD03"))
