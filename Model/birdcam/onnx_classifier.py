"""Batch-one B0 ONNX export, CPU inference and board-side reference tensors."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .export import _export, _write_json, baseline_classifier_sources, classifier_spec
from .inference import ClassifierTask, classifier_policy, normalized_batch
from .onnx_runtime import GraphSession
from .packages import sha256


INPUT = "normalized_rgb"
OUTPUT = "logits"


def classifier_session(path, device, size, classes, trt_build=None):
    return GraphSession(path, device, INPUT, (1, 3, size, size), OUTPUT, (1, classes), trt_build=trt_build)


class OnnxClassifier(ClassifierTask):
    def __init__(self, package, manifest, device, labels, trt_build=None):
        super().__init__(manifest, labels)
        size = self.policy["size"]
        if manifest["schema_version"] == 1:
            inp = {"name": INPUT, "shape": [1, 3, size, size]}
            out = {"name": OUTPUT, "shape": [1, len(labels)]}
        else:
            inp, out = manifest["input_spec"], manifest["output_spec"]
        if manifest.get("onnx") != {"opset": 13, "input": inp["name"], "output": out["name"], "batch": 1}:
            raise ValueError("Unsupported ONNX classifier tensor contract")
        self.session = GraphSession(package / manifest["model_file"], device, inp["name"], inp["shape"],
                                    out["name"], out["shape"], trt_build=trt_build)
        self.runtime_provenance = self.session.get_runtime_info()


def _verify_vectors(graph, reference, policy, classes, folder):
    import torch

    model = torch.jit.load(str(reference), map_location="cpu").eval()
    size = policy["size"]
    session = classifier_session(graph, "cpu", size, classes)
    rng = np.random.default_rng(41)
    inputs = [
        np.zeros((size, size, 3), dtype=np.uint8),
        rng.integers(0, 256, (143, 231, 3), dtype=np.uint8),
        rng.integers(0, 256, (239, 117, 3), dtype=np.uint8),
    ]
    cases = []
    worst = 0.0
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            for i, rgb in enumerate(inputs):
                batch = normalized_batch(rgb, policy)
                expected = model(torch.from_numpy(batch)).numpy()
                actual, = session.run([OUTPUT], {INPUT: batch})
                if (expected.shape != (1, classes) or not np.isfinite(expected).all()
                        or not np.isfinite(actual).all() or actual.argmax() != expected.argmax()
                        or not np.allclose(actual, expected, atol=2e-4, rtol=2e-4)):
                    raise ValueError(f"B0 ONNX and TorchScript disagree on generated input {i}")
                worst = max(worst, float(np.abs(expected - actual).max()))
                input_file, logits_file = folder / f"input-{i}.f32", folder / f"logits-{i}.f32"
                batch.astype("<f4", copy=False).tofile(input_file)
                expected.astype("<f4", copy=False).tofile(logits_file)
                cases.append({"input": input_file.name, "logits": logits_file.name,
                              "input_sha256": sha256(input_file), "logits_sha256": sha256(logits_file),
                              "top1_index": int(expected.argmax())})
    finally:
        session.close()
        torch.set_num_threads(previous)
    _write_json(folder / "parity.json", {
        "schema_version": 1, "model_sha256": sha256(graph), "reference_sha256": sha256(reference),
        "dtype": "float32-le", "input_name": INPUT, "output_name": OUTPUT,
        "input_shape": [1, 3, size, size], "output_shape": [1, classes], "cases": cases,
    })
    return worst


def _publish_vectors(stage, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (not destination.is_dir()
                or {p.name for p in destination.iterdir()} != {p.name for p in stage.iterdir()}
                or any(not (destination / p.name).is_file() or sha256(destination / p.name) != sha256(p)
                       for p in stage.iterdir())):
            raise ValueError(f"Different parity fixtures already exist at {destination}")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged_copy = Path(temp) / "vectors"
        shutil.copytree(stage, staged_copy)
        staged_copy.rename(destination)


def export_b0_onnx(output, repository, exporter_python=None, fixtures=None, version="1.0.0"):
    repository = Path(repository).resolve()
    source, evaluation, lock = baseline_classifier_sources(repository)
    spec, _, labels = classifier_spec(source, "birdcam-b0-onnx", version, evaluation)
    reference = source / "model.torchscript.pt"
    ref_digest = sha256(reference)
    if ref_digest != lock["sha256"][reference.relative_to(repository).as_posix()]:
        raise ValueError("B0 TorchScript checksum mismatch")
    spec.update(backend="onnxruntime", format="onnx", onnx={"opset": 13, "input": INPUT, "output": OUTPUT, "batch": 1})
    spec["source"]["torchscript_sha256"] = ref_digest
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        graph = work / "model.onnx"
        # The checkout's existing exporter writes only the graph when invoked this
        # way. It can run in another environment from ONNX Runtime and the Edge.
        command = [exporter_python or sys.executable, str(repository / "src/tools/verify_baseline_onnx.py"),
                   "--write-graph", str(source), str(graph)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"ONNX exporter failed: {result.stderr or result.stdout}")
        export_info = json.loads(result.stdout)
        if export_info["opset"] != 13:
            raise ValueError("Expected an opset 13 exporter")
        spec["source"]["exporter_torch"] = export_info["pytorch"]
        stage = work / "vectors"
        stage.mkdir()
        error = _verify_vectors(graph, reference, classifier_policy(spec), len(labels), stage)
        package = _export(output, spec, graph, labels, model_filename="model.onnx")
        if fixtures is not None:
            _publish_vectors(stage, fixtures)
        print(f"ONNX CPU vs B0 TorchScript on 3 generated crops: max absolute logit error {error:.8g}")
        return package
