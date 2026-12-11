import hashlib
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("kd_calibration")

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import b1_resolution_data as data
import b1_resolution_fit as fit
import b1_resolution_train as training
import ce_backbone_train as ce
from birdtrace_kd_cache import SplitCache


def test_factorial_maps_independent_loss_switches():
    knobs = [training.objective(arm) for arm in training.ARMS]
    assert [(k["alpha"], k["beta"]) for k in knobs] == [(0, 0), (0.5, 0), (0, 10), (0.5, 10)]
    assert {k["temperature"] for k in knobs} == {2}


def test_384_cache_decodes_native_and_detects_tamper(tmp_path):
    image = Image.new("RGB", (384, 130))
    image.putdata([(255 * (i % 2), 0, 0) for i in range(384 * 130)])
    image.save(tmp_path / "source.png")
    raw = (tmp_path / "source.png").read_bytes()
    row = {
        "photo_id": 1, "class_index": 0, "group_id": "a", "split": "train",
        "relative_path": "source.png", "sha256": hashlib.sha256(raw).hexdigest(),
    }
    cache = tmp_path / "cache"
    for size in (224, 384):
        pixels = data.pixels_at_size([row], size, cache, tmp_path)
        assert pixels.shape == (1, 3, size, size)
        assert torch.equal(pixels[0], data.decode_row(row, size, tmp_path))
        if size == 384:
            assert pixels[0, 0, 192, 1::2].min() == 255
            assert pixels[0, 0, 192, 0::2].max() == 0
        del pixels
    assert len(list(cache.glob("*/pixels.json"))) == 2
    cached_file, = [p for p in cache.glob("*/pixels.uint8") if p.stat().st_size == 3 * 384**2]
    with cached_file.open("r+b") as f:
        f.write(b"!")
    with pytest.raises(ValueError, match="verification failed"):
        data.pixels_at_size([row], 384, cache, tmp_path)


class TinyConvNeXt(torch.nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.AvgPool2d(16), torch.nn.Conv2d(3, 4, 1), torch.nn.ReLU()
        )
        self.classifier = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(4, 10))


def test_real_code_checkpoint_gradients_and_completed_cell_resume(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from train_phase_experiments import read

    name = training.BACKBONE
    device = torch.device("cpu")
    ce.configure_runtime()
    monkeypatch.setitem(ce.ARCHITECTURES, name, TinyConvNeXt)
    artifact = tmp_path / "init.pt"
    torch.save(TinyConvNeXt().state_dict(), artifact)
    monkeypatch.setitem(training.INITIAL, name, (artifact.name, ce._file_digest(artifact)))
    monkeypatch.setattr(training, "WEIGHTS", tmp_path)
    monkeypatch.setattr(fit, "WEIGHTS", tmp_path)
    torch.manual_seed(93)
    keys, inputs, targets, rows = ["one", "two"], {}, {}, {}
    for split, n, views in (("train", 6, 2), ("val", 4, 1)):
        inputs[split] = torch.randint(256, (n, 3, 384, 384), dtype=torch.uint8)
        targets[split] = SplitCache(torch.randn(n, views, 2).numpy(), torch.randn(n, views, 7).numpy())
        rows[split] = [{
            "split": split, "photo_id": i, "sha256": f"{split}{i}", "group_id": f"{split}{i}",
            "class_index": i % 2, "training_label": keys[i % 2],
        } for i in range(n)]
    parity = training.checkpoint_parity(
        inputs["train"][:2], torch.tensor([0, 1]), torch.tensor([0, 1]),
        torch.tensor([False, True]), targets["train"], training.objective("KD03"), 42, device, 2,
    )
    assert parity["verified_parameter_tensors"] > 0
    monkeypatch.setattr(training, "verified_targets", lambda _rows, _keys: targets)
    monkeypatch.setattr(data, "pixels_at_size", lambda rs, size, cache: inputs[rs[0]["split"]])
    monkeypatch.setattr(fit, "PROBE_EPOCHS", 1)
    monkeypatch.setattr(fit, "FT_EPOCHS", 1)
    args = SimpleNamespace(size=384, arm="KD03", seed=42, device="cpu", scratch=tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    cell = training.cell_id(384, "KD03", 42)
    completed = fit.fit(args, rows, keys, cell, run, True)
    assert fit.fit(args, rows, keys, cell, run, True) == completed
    assert read(run / "metrics.json")["resources"]["inference_parameters"] > 0
    with pytest.raises(ValueError, match="Completed B1 cell differs"):
        fit.fit(args, rows, keys, cell, run, False)
