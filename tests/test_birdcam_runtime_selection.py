import hashlib
import io
import json
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from birdcam.edge.config import prepare_config
from birdcam.edge.deployment import ModelManager
from birdcam.edge.observation import Observations
from birdcam.edge.storage import EdgeStore
from birdcam.export import export_mock
from birdcam.inference import load_backend


def local_config(tmp_path, classifier_version):
    return prepare_config({
        "device": {"id": "local"},
        "capture": {"source": "synthetic"},
        "deployment": {"enabled": False},
        "registry": {"root": "packages"},
        "detector": {"model_id": "mock-detector", "version": "1", "backend": "mock"},
        "classifier": {"model_id": "mock-classifier", "version": classifier_version, "backend": "mock"},
        "inference": {"warmup_iterations": 2},
    }, tmp_path)


def test_role_pins_restart_and_failed_pair_preserves_last_good_bindings(tmp_path, monkeypatch):
    from birdcam.edge import deployment

    export_mock(tmp_path / "packages", "1")
    export_mock(tmp_path / "packages", "2")
    loads, warmups = [], []

    def tracked(path, device, **options):
        backend = load_backend(path, device, **options)
        identity = (backend.manifest["role"], backend.manifest["version"])
        loads.append(identity)
        warmup = backend.smoke_test

        def record():
            warmups.append(identity)
            warmup()

        backend.smoke_test = record
        return backend

    monkeypatch.setattr(deployment, "load_backend", tracked)
    cfg = local_config(tmp_path, "1")
    store = EdgeStore(**cfg["storage"])

    def open_pair(cfg):
        return ModelManager(cfg, store, Observations(cfg, store))

    pair = open_pair(cfg)
    for tick in range(5):
        pair.process(tick, np.zeros((16, 32, 3), dtype=np.uint8))
    assert loads == [("detector", "1"), ("classifier", "1")]
    assert warmups == [loads[0], loads[0], loads[1], loads[1]]
    pair.close()
    changed = local_config(tmp_path, "2")
    pair = open_pair(changed)
    assert pair.actual()["detector"] == "mock-detector@1"
    assert pair.actual()["classifier"] == "mock-classifier@2"
    pair.close()
    last_good = store.load_state("local")
    changed["classifier"]["backend"] = "onnxruntime"
    with pytest.raises(ValueError, match="Unsupported inference backend"):
        open_pair(changed)
    assert store.load_state("local") == last_good


def test_fixed_graph_session_reuses_runtime_and_validates_buffers(monkeypatch):
    from types import SimpleNamespace
    from birdcam import onnx_runtime

    events = []
    class Runtime:
        def get_inputs(self):
            return [SimpleNamespace(name="x", type="tensor(float)", shape=[1, 3])]

        def get_outputs(self):
            return [SimpleNamespace(name="y", type="tensor(float)", shape=[1, 3])]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, outputs, inputs):
            events.append("run")
            return [inputs["x"] * 2]

        def close(self):
            events.append("close")

    def open_runtime(*args, **kwargs):
        events.append("open")
        return Runtime()

    monkeypatch.setattr(onnx_runtime, "open_model_session", open_runtime)
    session = onnx_runtime.GraphSession(Path("fixture.onnx"), "cpu", "x", (1, 3), "y", (1, 3))
    batch = np.ones((1, 3), dtype=np.float32)
    first = session.infer(batch)
    batch.fill(3)
    np.testing.assert_array_equal(session.infer(batch), [[6, 6, 6]])
    np.testing.assert_array_equal(first, [[2, 2, 2]])
    with pytest.raises(ValueError, match="contiguous float32"):
        session.infer(batch[:, ::-1])
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.infer(batch)
    assert events == ["open", "run", "run", "close"]


def test_local_pins_cannot_compete_with_management(tmp_path):
    cfg = local_config(tmp_path, "1")
    cfg["deployment"]["enabled"] = True
    with pytest.raises(ValueError, match="deployment.enabled=false"):
        prepare_config(cfg, tmp_path)


@pytest.mark.skipif(os.getenv("BIRDCAM_REAL_DEVICE") != "cuda", reason="requires opt-in CUDA runtime")
def test_cuda_session_reuses_input_and_owns_each_result():
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from birdcam.sessions import TorchSession

    pointers = []
    class Double(torch.nn.Module):
        def forward(self, pixels):
            pointers.append(pixels.data_ptr())
            return pixels * 2

    session = TorchSession(Double(), torch.device("cuda"), (1, 3), (1, 3))
    stages = []
    session.set_stage_observer(lambda name, elapsed: stages.append((name, elapsed)))
    batches = [np.full((1, 3), i, dtype=np.float32) for i in range(8)]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(session.infer, batches))
        for batch, output in zip(batches, outputs):
            np.testing.assert_array_equal(output, batch * 2)
        assert len(set(pointers)) == 1
        assert [name for name, _ in stages] == ["h2d", "forward", "d2h"] * len(batches)
        assert all(elapsed >= 0 for _, elapsed in stages)
    finally:
        session.close()


@pytest.mark.skipif(not os.getenv("BIRDCAM_REAL_DEVICE"), reason="requires the archived YOLO package and validation photos")
def test_detector_torch_and_ort_preserve_legacy_predict_on_archived_photos(tmp_path):
    from PIL import Image, ImageOps
    from bird_data.bird_detect_v0 import load_model

    root = Path(__file__).resolve().parents[1]
    source = root / "bird_baseline/v2"
    package = root / "models/detector/bird-detect-v0/2.0.0"
    reference = load_model(root / "workspace/models/bird_detect_v0.pt", tmp_path / "yolo")
    device = os.environ["BIRDCAM_REAL_DEVICE"]
    engines = [load_backend(package, device, backend="pytorch"), load_backend(package, "cpu", backend="onnxruntime")]
    counts, box_delta, score_delta = [], [0., 0.], [0., 0.]
    try:
        with (source / "dataset/manifest.jsonl").open(encoding="utf-8") as rows:
            for row in islice((r for r in map(json.loads, rows) if r["split"] == "val"), 6):
                data = (source / row["relative_path"]).read_bytes()
                assert hashlib.sha256(data).hexdigest() == row["sha256"]
                with Image.open(io.BytesIO(data)) as file:
                    image = ImageOps.exif_transpose(file).convert("RGB")
                rgb = np.asarray(image)
                result, = reference.predict([image], imgsz=640, conf=.5, iou=.70, rect=False, half=False,
                                            device=device, verbose=False)
                rows_out = result.boxes.data.cpu().numpy()
                expected = rows_out[(rows_out[:, 2] > rows_out[:, 0]) & (rows_out[:, 3] > rows_out[:, 1])]
                assert np.all(expected[:, 5] == 0)
                counts.append(len(expected))
                for idx, engine in enumerate(engines):
                    hits = engine.detect(rgb, .5)
                    assert len(hits) == len(expected)
                    if hits:
                        boxes, confidence = map(np.asarray, zip(*hits))
                        box_delta[idx] = max(box_delta[idx], float(np.max(np.abs(boxes - expected[:, :4]))))
                        score_delta[idx] = max(score_delta[idx], float(np.max(np.abs(confidence - expected[:, 4]))))
                        np.testing.assert_allclose(boxes, expected[:, :4], atol=.05, rtol=.0002)
                        np.testing.assert_allclose(confidence, expected[:, 4], atol=1e-5, rtol=.0002)
    finally:
        for engine in engines:
            engine.close()
    assert len(counts) == 6 and sum(counts) > 0
    print(f"frames={len(counts)} positive_frames={sum(bool(n) for n in counts)} boxes={sum(counts)} "
          f"max_box_px(torch,ort)={box_delta} max_score_delta(torch,ort)={score_delta}")
