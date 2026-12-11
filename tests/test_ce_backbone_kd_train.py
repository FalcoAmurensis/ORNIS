"""Fast local regression tests for transferring the three 50-species KD objectives."""

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("kd_calibration")

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_kd_train as kd
import ce_backbone_train as ce
from birdtrace_kd_cache import SplitCache


@pytest.mark.parametrize(
    "arm,alpha,beta", [("KD01B2", 0.5, 0), ("KD02B2", 0, 10), ("KD03B2", 0.5, 10)]
)
def test_archive_arm_mapping(arm, alpha, beta):
    assert kd.coefficients(arm) == {"temperature": 2, "alpha": alpha, "beta": beta}


class TinyNative(torch.nn.Module):
    def __init__(self, *, weights=None):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, 3, 2), torch.nn.BatchNorm2d(6)
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(), torch.nn.Linear(6, 10)
        )


@pytest.fixture
def example(tmp_path, monkeypatch):
    name = "efficientnet_b0"
    gen = torch.Generator().manual_seed(7)
    monkeypatch.setitem(ce.ARCHITECTURES, name, TinyNative)
    monkeypatch.setitem(ce.PREPROCESS, "size", 12)
    keys = ["x", "y"]
    rows, images, targets = {}, {}, {}
    for split, n, views in (("train", 8, 2), ("val", 4, 1)):
        images[split] = torch.randint(
            256, (n, 3, 12, 12), dtype=torch.uint8, generator=gen
        )
        rows[split] = [
            {
                "class_index": i % 2,
                "training_label": keys[i % 2],
                "group_id": f"{split}-{i}",
                "photo_id": f"{split}-{i}",
                "sha256": f"{split}-{i}",
            }
            for i in range(n)
        ]
        targets[split] = SplitCache(
            torch.randn(n, views, 2, generator=gen).numpy(),
            torch.randn(n, views, 11, generator=gen).numpy(),
        )
    # Constant validation input and balanced labels make F1 flat, including when argmax changes.
    images["val"].zero_()
    monkeypatch.setattr(kd, "_open_targets", lambda path, rows, keys: targets)
    teacher_cache = tmp_path / "teacher"
    teacher_cache.mkdir()
    (teacher_cache / "cache.json").write_text("synthetic")
    monkeypatch.setattr(
        kd, "TEACHER_CACHE_SHA", ce._file_digest(teacher_cache / "cache.json")
    )
    weights_path = tmp_path / "pretrained.pt"
    torch.save(TinyNative().state_dict(), weights_path)
    return {
        "backbone": name,
        "seed": 42,
        "rows": rows,
        "keys": keys,
        "images": images,
        "weights_path": weights_path,
        "teacher_cache": teacher_cache,
        "batch_size": 4,
        "probe_epochs": 2,
        "ft_epochs": 4,
        "patience": 1,
        "cache_dir": tmp_path / "features",
        "device": "cpu",
        "fingerprint": "fixture",
    }, targets


@pytest.mark.parametrize("stage", [ce.PROBE, ce.FT])
def test_kd_targets_use_ce_control_photo_and_flip_for_every_batch(
    example, stage, monkeypatch
):
    kwargs, targets = example
    x = kwargs["images"]["train"]
    n, batch_size = len(x), kwargs["batch_size"]
    y = torch.arange(n) % 2
    model = ce.build_model(kwargs["backbone"], 2, weights_path=kwargs["weights_path"])
    frozen = ce._build_features(model, kwargs["images"], batch_size, "cpu")
    opt = ce._optimizer(model, stage)
    cache = targets["train"]
    get = cache.gather
    indices, flips = [], []

    def record(ids, views):
        indices.extend(ids.tolist())
        flips.extend(views.tolist())
        return get(ids, views)

    monkeypatch.setattr(cache, "gather", record)
    result = kd._kd_epoch(
        model,
        stage,
        1,
        42,
        x,
        y,
        frozen,
        opt,
        torch.nn.CrossEntropyLoss(),
        batch_size,
        "cpu",
        cache,
        kd.coefficients("KD03B2"),
    )
    order, flags = ce._schedule(42, stage, 1, n)
    assert indices == ((order % n).tolist() if stage == ce.PROBE else order.tolist())
    assert flips == (
        (order >= n).tolist() if stage == ce.PROBE else flags[order].tolist()
    )
    assert result["total"] == pytest.approx(
        result["ce"] + 0.5 * result["kl_raw"] + 10 * result["relation_raw"]
    )
    assert result["optimizer_steps"] == len(order) // batch_size


def _assert_states(path1, path2):
    first, second = (torch.load(p, weights_only=True) for p in (path1, path2))
    assert first.keys() == second.keys()
    assert all(torch.equal(v, second[k]) for k, v in first.items())


def test_relational_probe_matches_paired_ce_head_and_shares_control_cache(
    example, tmp_path
):
    kwargs, _ = example
    ce_kwargs = {k: v for k, v in kwargs.items() if k != "teacher_cache"}
    reference = ce.train_run(output=tmp_path / "ce", image_root=tmp_path, **ce_kwargs)
    arm = kd.train_kd_run(arm="KD02B2", output=tmp_path / "kd", **kwargs)
    assert not reference["resources"]["feature_cache"]["hit"]
    assert arm["resources"]["feature_cache"]["hit"]
    assert (
        arm["resources"]["feature_cache"]["key"]
        == reference["resources"]["feature_cache"]["key"]
    )
    for a, b in zip(reference["history"][:2], arm["history"][:2], strict=True):
        assert a["train"] == b["train"] and a["validation"] == b["validation"]
        assert b["optimizer_batches"]["relation_weighted"] > 0
        assert b["optimizer_batches"]["kl_weighted"] == 0
    assert (
        arm["history"][2]["train"]["loss"] != reference["history"][2]["train"]["loss"]
    )


@pytest.mark.parametrize("arm,stage", [("KD01B2", ce.PROBE), ("KD03B2", ce.FT)])
def test_resume_keeps_selected_weights_losses_and_patience(
    example, tmp_path, monkeypatch, arm, stage
):
    kwargs, _ = example
    full, resumed = tmp_path / "full", tmp_path / "interrupted"
    report = kd.train_kd_run(arm=arm, output=full, **kwargs)
    original = kd.atomic_torch_save

    def stop_after_save(path, value):
        original(path, value)
        if path.name == "resume.pt" and value["stage"] == stage and value["epoch"] == 1:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(kd, "atomic_torch_save", stop_after_save)
        with pytest.raises(InterruptedError):
            kd.train_kd_run(arm=arm, output=resumed, **kwargs)
    with pytest.raises(ValueError, match="incompatible KD continuation"):
        kd.train_kd_run(arm="KD02B2", output=resumed, **kwargs)
    actual = kd.train_kd_run(arm=arm, output=resumed, **kwargs)
    assert actual["stop_reason"] == "patience" and actual["stopped_epoch"] == 2
    assert actual["selected_epoch"] == report["selected_epoch"]
    assert actual["validation"] == report["validation"]
    assert len(actual["history"]) == 4
    for one, two in zip(report["history"], actual["history"], strict=True):
        for key in ("train", "validation", "optimizer_batches"):
            assert one[key] == two[key]
    _assert_states(full / "weights.pt", resumed / "weights.pt")
    assert kd.train_kd_run(arm=arm, output=resumed, **kwargs) == actual
    assert not (resumed / "resume.pt").exists()
    (kwargs["teacher_cache"] / "cache.json").write_text("changed")
    with pytest.raises(ValueError, match="Teacher cache differs"):
        kd.train_kd_run(arm=arm, output=resumed, **kwargs)
