"""Check placement reporting even when ORT advertises CUDA in both sessions."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from evaluate_bioclip2_50 import make_ort, norm


@pytest.mark.parametrize(
    ("executed", "placement"),
    [
        (["CUDAExecutionProvider"], "CUDA"),
        (["CPUExecutionProvider"], "CPU"),
        (["CPUExecutionProvider", "CUDAExecutionProvider"], "혼합"),
    ],
)
def test_placement_follows_profile(monkeypatch, tmp_path, executed, placement):
    advertised = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    profile = tmp_path / "trace.json"
    profile.write_text(json.dumps([{"args": {"provider": p}} for p in executed]))
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="image")],
        run=lambda _, inputs: [inputs["image"]],
        get_providers=lambda: advertised,
        end_profiling=lambda: str(profile),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            __version__="test",
            SessionOptions=SimpleNamespace,
            get_available_providers=lambda: advertised,
            InferenceSession=lambda *args, **kwargs: session,
        ),
    )
    sample = np.ones((1, 3), np.float32)
    forward, receipt = make_ort(tmp_path / "model.onnx", sample, tmp_path)
    assert receipt["provider"] == placement
    assert sum(receipt["nodes"].values()) == len(executed)
    np.testing.assert_array_equal(forward(sample), sample)


def test_cosine_uses_fp32_unit_vectors_and_rejects_empty_embeddings():
    x = np.array([[3, 4], [-4, 3]], np.float16)
    unit = norm(x)
    assert unit.dtype == np.float32
    np.testing.assert_allclose(unit @ unit.T, np.eye(2), atol=1e-7)
    with pytest.raises(ValueError, match="Invalid embedding"):
        norm(np.zeros_like(x))
