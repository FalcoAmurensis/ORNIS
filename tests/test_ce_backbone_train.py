"""CPU regression checks for the held-out CE backbone experiment's training path."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_train as training


@pytest.mark.parametrize("name", list(training.ARCHITECTURES))
def test_native_adapter_and_optimizer_stages(name):
    # Random local initialization exercises each genuine torchvision architecture without a download.
    g = torch.Generator().manual_seed(5)
    pixels = torch.randint(256, (2, 3, 48, 48), dtype=torch.uint8, generator=g)
    result = training.smoke_batch(name, 3, None, pixels, [0, 2], device="cpu")
    assert result["logit_shape"] == [2, 3]
    assert result["torchvision_direct_max_abs"] == result["cached_direct_max_abs"] == 0
    assert result[training.PROBE]["backbone_max_update"] == 0
    assert result[training.FT]["backbone_max_update"] > 0
    assert result[training.PROBE]["head_max_update"] > 0
    assert result[training.FT]["head_max_update"] > 0
    assert (result["unchanged_bn_buffers"] == 0) == (name == "convnext_tiny")


def test_view_schedule_is_paired_independently_of_model_rng():
    for stage in (training.PROBE, training.FT):
        order, flip = training._schedule(42, stage, 1, 64)
        torch.rand(259)  # Simulate a different architecture's initialization/dropout.
        again, flip_again = training._schedule(42, stage, 1, 64)
        assert torch.equal(again, order)
        assert torch.equal(
            order.sort().values, torch.arange(128 if stage == training.PROBE else 64)
        )
        if stage == training.PROBE:
            assert flip is None and flip_again is None
        else:
            assert torch.equal(flip, flip_again) and 0 < int(flip.sum()) < 64
        assert not torch.equal(order, training._schedule(42, stage, 2, 64)[0])
        assert not torch.equal(order, training._schedule(43, stage, 1, 64)[0])


class TinyNet(torch.nn.Module):
    def __init__(self, *, weights=None):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, 3, 2), torch.nn.BatchNorm2d(6)
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(), torch.nn.Linear(6, 10)
        )


@pytest.fixture
def tiny_run(monkeypatch, tmp_path):
    monkeypatch.setitem(training.ARCHITECTURES, "tiny", TinyNet)
    monkeypatch.setitem(training.PREPROCESS, "size", 12)
    keys = ["a", "b"]
    g = torch.Generator().manual_seed(218)
    images = {
        "train": torch.randint(256, (8, 3, 12, 12), generator=g, dtype=torch.uint8),
        # Equal pixels and balanced labels guarantee equal Macro-F1 every epoch.
        "val": torch.zeros((4, 3, 12, 12), dtype=torch.uint8),
    }
    rows = {
        s: [
            {
                "class_index": i % 2,
                "training_label": keys[i % 2],
                "photo_id": f"{s}-{i}",
                "sha256": f"{s}-hash-{i}",
                "group_id": f"{s}-group-{i}",
            }
            for i in range(len(x))
        ]
        for s, x in images.items()
    }
    weights = tmp_path / "pretrained.pt"
    torch.save(TinyNet().state_dict(), weights)
    return {
        "backbone": "tiny",
        "seed": 42,
        "rows": rows,
        "keys": keys,
        "image_root": tmp_path,
        "weights_path": weights,
        "device": "cpu",
        "probe_epochs": 2,
        "ft_epochs": 4,
        "patience": 1,
        "batch_size": 4,
        "cache_dir": tmp_path / "features",
        "images": images,
        "fingerprint": "locked_study",
    }


def test_finetune_applies_scheduled_flips_to_matching_photos_and_labels(tiny_run):
    model = training.build_model("tiny", 2, weights_path=tiny_run["weights_path"])
    pixels = tiny_run["images"]["train"]
    original = pixels.clone()
    y = torch.tensor([r["class_index"] for r in tiny_run["rows"]["train"]])
    batches, targets = [], []
    opt = training._optimizer(model, training.FT)

    def capture_labels(logits, target):
        targets.append(target.clone())
        return torch.nn.functional.cross_entropy(logits, target)

    with model.register_forward_pre_hook(
        lambda _, args: batches.append(args[0].clone())
    ):
        training._epoch(
            model, training.FT, 1, 42, pixels, y, None, opt, capture_labels, 4, "cpu"
        )
    order, flips = training._schedule(42, training.FT, 1, len(y))
    assert flips.any() and not flips.all()
    expected = original.clone()
    expected[flips] = original[flips].flip(-1)
    assert torch.equal(torch.cat(batches), training.prepare(expected[order], "cpu"))
    assert torch.equal(torch.cat(targets), y[order])
    assert torch.equal(pixels, original)


def test_feature_cache_reuses_only_pretrained_views_and_verifies_integrity(
    tiny_run, tmp_path
):
    one = training.train_run(output=tmp_path / "one", **tiny_run)
    two = training.train_run(output=tmp_path / "two", **dict(tiny_run, seed=43))
    cache = one["resources"]["feature_cache"]
    assert not cache["hit"] and two["resources"]["feature_cache"]["hit"]
    assert two["resources"]["feature_cache"]["key"] == cache["key"]
    path = tiny_run["cache_dir"] / (cache["key"] + ".pt")
    features = torch.load(path, weights_only=True)
    pixels = tiny_run["images"]["train"]
    adapter = training.build_model(
        "tiny", 2, weights_path=tiny_run["weights_path"], seed=981
    ).eval()
    with torch.no_grad():
        for view, expected in zip(
            features["train"].chunk(2), (pixels, pixels.flip(-1)), strict=True
        ):
            torch.testing.assert_close(
                view, adapter.pooled_features(training.prepare(expected, "cpu"))
            )
    assert features["val"].shape[0] == len(tiny_run["rows"]["val"])
    with path.open("ab") as file:
        file.write(b"corrupt cache")
    with pytest.raises(ValueError, match="Invalid cached embeddings"):
        training.train_run(output=tmp_path / "three", **dict(tiny_run, seed=44))


@pytest.mark.parametrize(
    "stage,epoch",
    [(training.PROBE, 1), (training.PROBE, 2), (training.FT, 1), (training.FT, 2)],
)
def test_resume_and_patience_match_uninterrupted_checkpoint(
    tiny_run, tmp_path, monkeypatch, stage, epoch
):
    full = tmp_path / "full"
    interrupted = tmp_path / "interrupted"
    expected = training.train_run(output=full, **tiny_run)
    save = training.atomic_torch_save

    def save_and_stop(path, state):
        save(path, state)
        if path.name == "resume.pt" and (state["stage"], state["epoch"]) == (
            stage,
            epoch,
        ):
            raise InterruptedError("after atomic epoch checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(training, "atomic_torch_save", save_and_stop)
        with pytest.raises(InterruptedError, match="epoch checkpoint"):
            training.train_run(output=interrupted, **tiny_run)
    assert not (interrupted / "metrics.json").exists()
    with pytest.raises(ValueError, match="incompatible resume checkpoint"):
        training.train_run(output=interrupted, **dict(tiny_run, seed=43))
    actual = training.train_run(output=interrupted, **tiny_run)
    assert actual["selected_epoch"] == expected["selected_epoch"]
    assert actual["validation"] == expected["validation"]
    assert actual["stop_reason"] == "patience" and actual["stopped_epoch"] == 2
    assert len(actual["history"]) == 4
    for a, b in zip(actual["history"], expected["history"], strict=True):
        for field in ("stage", "epoch", "train", "validation", "optimizer_batches"):
            assert a[field] == b[field]
    states = [
        torch.load(path / "weights.pt", weights_only=True)
        for path in (full, interrupted)
    ]
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(v, states[1][k]) for k, v in states[0].items())
    assert not (interrupted / "resume.pt").exists()
