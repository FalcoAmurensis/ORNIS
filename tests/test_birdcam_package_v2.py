import copy
import io
import json

import pytest

from birdcam.export import export_mock
from birdcam.packages import find_package, list_packages, pack_package, resolve_artifact, sha256, validate_package


@pytest.fixture
def sample(tmp_path):
    _, p = export_mock(tmp_path)
    manifest = validate_package(p)
    for field in ("backend", "model_file", "format"):
        del manifest[field]
    # Metadata tests do not need a loadable graph. Validation during session
    # opening is independently covered by the ONNX runtime tests.
    graph = p / "model.onnx"
    graph.write_bytes(b"test graph placeholder")
    manifest["files"][graph.name] = sha256(graph)
    manifest.update(schema_version=2, preferred_backend="mock",
                    artifacts={"mock": {"path": "model.json", "format": "json"},
                               "onnx": {"path": graph.name, "format": "onnx"}},
                    output="logits", onnx={"batch": 1, "opset": 13, "input": "rgb", "output": "logits"},
                    input_spec={"name": "rgb", "shape": [1, 3, 64, 96], "dtype": "float32"},
                    output_spec={"name": "logits", "shape": [1, 3], "dtype": "float32"})
    (p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return p, manifest


def test_registry_mixed_versions_and_artifact_selection(sample, tmp_path):
    path, metadata = sample
    models = list_packages(tmp_path)
    assert [m["schema_version"] for m in models] == [2, 1]
    assert find_package(tmp_path, "classifier", "mock-classifier", "1.0.0") == path
    assert resolve_artifact(metadata)["model_file"] == "model.json"
    assert resolve_artifact(metadata, "onnxruntime")["model_file"] == "model.onnx"
    assert resolve_artifact(metadata, "tensorrt")["model_file"] == "model.onnx"
    assert "model_file" not in metadata
    with pytest.raises(ValueError, match="Unsupported inference"):
        resolve_artifact(metadata, "pytorch")
    with pytest.raises(ValueError):
        find_package(tmp_path, "classifier", "../", "1.0.0")
    renamed = path.rename(path.with_name("2.0.0"))
    with pytest.raises(ValueError, match="identity"):
        find_package(tmp_path, "classifier", "mock-classifier", renamed.name)


@pytest.mark.parametrize(("section", "field", "value"), [
    ("input_spec", "shape", [2, 3, 64, 96]),
    ("output_spec", "shape", [1, 4]),
    ("input_spec", "dtype", "float16"),
    ("onnx", "input", "undeclared"),
    ("artifacts", "mock", {"path": "labels.json", "format": "json"}),
    ("artifacts", "onnx", {"path": "../model.onnx", "format": "onnx"}),
    ("artifacts", "onnx", {"path": "model.onnx", "format": []}),
])
def test_reject_bad_artifact_or_tensor_contract(sample, section, field, value):
    path, manifest = sample
    invalid = copy.deepcopy(manifest)
    invalid[section][field] = value
    (path / "manifest.json").write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_package(path)


def test_raw_manifest_roundtrips_through_management_registry(sample, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from birdcam.server import create_app

    package, manifest = sample
    blob = io.BytesIO()
    pack_package(package, blob)
    with TestClient(create_app(tmp_path / "registry", "upload-key")) as client:
        url = "/api/v1/models"
        for _ in range(2):
            result = client.post(url, headers={"Authorization": "Bearer upload-key"},
                                 files={"package": ("model.zip", blob.getvalue(), "application/zip")})
            assert result.status_code == 200, result.text
            assert result.json()["backend"] == "mock"
        assert client.get(url + "/mock-classifier@1.0.0/manifest").json() == manifest
        assert len(client.get(url).json()["items"]) == 1
