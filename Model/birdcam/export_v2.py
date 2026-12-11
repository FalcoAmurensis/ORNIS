"""Build immutable multi-artifact packages from existing verified training outputs."""

import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .export import _write_json
from .packages import check_name, publish_package, read_labels, sha256, validate_package


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _finish(stage, destination, metadata, artifacts):
    parity = _json(stage / "parity.json")
    manifest = {k: v for k, v in metadata.items() if k not in ("backend", "format", "model_file", "derived_from")}
    manifest.update(schema_version=2, artifacts=artifacts, preferred_backend="onnxruntime",
                    files={p.name: sha256(p) for p in stage.iterdir()})
    for kind in ("input", "output"):
        manifest[kind + "_spec"] = {"name": parity[kind + "_name"], "dtype": "float32",
                                    "shape": parity[kind + "_shape"]}
    _write_json(stage / "manifest.json", manifest)
    publish_package(stage, destination)
    return destination


def combine_packages(pytorch, onnx, output, model_id, version):
    """Repackage matching v1 artifacts. Preserve both immutable source directories."""
    from .jetson_board import load_bundle

    pytorch, onnx = Path(pytorch), Path(onnx)
    left, right = validate_package(pytorch), validate_package(onnx)
    if (left["schema_version"], left["backend"], right["schema_version"], right["backend"]) != (
            1, "pytorch", 1, "onnxruntime"):
        raise ValueError("Expected a v1 PyTorch and a qualified v1 ONNX package")
    if (not left["source"].get("weights_sha256") or
            left["files"][left["model_file"]] != left["source"]["weights_sha256"] or
            left["source"]["weights_sha256"] != right["source"].get("weights_sha256")):
        raise ValueError("The ONNX graph must derive from the supplied PyTorch weights")
    if (any(left.get(k) != right.get(k) for k in ("role", "architecture", "input_resolution",
            "confidence_threshold", "crop_margin", "nms_iou", "dataset_version", "private_noncommercial"))
            or read_labels(pytorch) != read_labels(onnx)):
        raise ValueError("Source packages disagree on task, class ordering or model policy")
    if any(right["preprocessing"].get(k) != v for k, v in left["preprocessing"].items()):
        raise ValueError("Source packages disagree on preprocessing")
    if left["role"] == "classifier" and left.get("output") != right.get("output"):
        raise ValueError("Source packages disagree on classifier output")
    load_bundle(onnx, onnx)
    model_id, version = check_name(model_id), check_name(version)
    destination = Path(output) / right["role"] / model_id / version
    for source in (pytorch, onnx):
        if destination.resolve().is_relative_to(source.resolve()):
            raise ValueError("Choose a destination outside the source packages")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "package"
        stage.mkdir()
        for name in right["files"]:
            shutil.copyfile(onnx / name, stage / name)
        weights = left["model_file"]
        if (stage / weights).exists():
            raise ValueError("PyTorch and ONNX package member names collide")
        shutil.copyfile(pytorch / weights, stage / weights)
        metadata = {**right, "model_id": model_id, "version": version, "source": {
            **right["source"], "package_manifest_sha256": {
                "pytorch": sha256(pytorch / "manifest.json"), "onnx": sha256(onnx / "manifest.json")}}}
        return _finish(stage, destination, metadata, {
            "pytorch": {"path": weights, "format": left["format"]},
            "onnx": {"path": right["model_file"], "format": "onnx"}})


def export_ce_classifier(repository, output, version):
    """Export the frozen 224-pixel, 50-class CE checkpoint as a validation candidate."""
    import torch
    from torchvision.models import efficientnet_b2

    from .onnx_classifier import INPUT, OUTPUT, _verify_vectors

    repository = Path(repository).resolve()
    study = repository / "bird_baseline/experiments/expansion-50-ce-backbones"
    selected_path, study_path = study / "selection-15.json", study / "study-15.json"
    selection, definition = _json(selected_path), _json(study_path)
    taxonomy_path = repository / "configs/species-50.json"
    classes = _json(taxonomy_path)["classes"]
    keys = [r["key"] for r in classes]
    if (selection["study_sha256"] != sha256(study_path) or keys != selection["class_order"]
            or keys != definition["class_order"] or len(keys) != 50
            or selection["manifest_sha256"] != definition["manifest_sha256"]):
        raise ValueError("Frozen study, selection and indexed taxonomy must agree")
    (run,) = [r for r in selection["runs"] if (r["backbone"], r["seed"]) == ("efficientnet_b2", 42)]
    weights = study / "runs/efficientnet_b2_seed42/weights.pt"
    if (run["run_dir"] != "runs/efficientnet_b2_seed42" or run["weights"] != weights.name
            or sha256(weights) != run["weights_sha256"]):
        raise ValueError("The selected CE weights changed")
    labels = [{"index": r["index"], "species_id": "birdcam:" + check_name(r["key"]), "name": r["ko"]}
              for r in classes]
    policy = definition["preprocess"]
    size = policy["size"]
    destination = Path(output) / "classifier" / "efficientnet-b2-ce-s42" / check_name(version)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = {"selection_sha256": sha256(selected_path), "study_sha256": sha256(study_path),
              "taxonomy_sha256": sha256(taxonomy_path), "weights_sha256": sha256(weights),
              "training": "CE", "seed": 42}
    # The training tools are dev-only. The packaged runtime consumes a plain
    # state_dict; strict loading and the independent native forward are checked below.
    sys.path.insert(0, str(repository / "src/tools"))
    try:
        from ce_backbone_train import build_model
    finally:
        sys.path.pop(0)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(previous_threads, 4))
        state = torch.load(weights, weights_only=True, map_location="cpu")
        teacher = build_model("efficientnet_b2", len(keys)).eval()
        teacher.load_state_dict(state, strict=True)
        native = efficientnet_b2(weights=None, num_classes=len(keys)).eval()
        native.load_state_dict(state, strict=True)
        batch = torch.randn((1, 3, size, size), generator=torch.Generator().manual_seed(42))
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch, torch.inference_mode():
            work = Path(scratch)
            stage = work / "package"
            stage.mkdir()
            torch.testing.assert_close(native(batch), teacher(batch))
            reference = work / "reference.pt"
            torch.jit.trace(teacher, batch).save(str(reference))
            graph = stage / "model.onnx"
            torch.onnx.export(native, batch, str(graph), input_names=[INPUT], output_names=[OUTPUT],
                              opset_version=13, dynamo=False)
            error = _verify_vectors(graph, reference, policy, len(keys), stage)
            shutil.copyfile(weights, stage / "model.pt")
            _write_json(stage / "labels.json", labels)
            now = datetime.now(timezone.utc).isoformat()
            if destination.exists():
                now = validate_package(destination)["created_at"]
            metadata = {
                "created_at": now, "role": "classifier", "model_id": destination.parent.name, "version": version,
                "architecture": "torchvision.efficientnet_b2", "labels_file": "labels.json",
                "input_resolution": [size, size], "preprocessing": policy, "output": "logits",
                "crop_margin": 0, "confidence_threshold": None, "dataset_version": "sha256:" + definition["manifest_sha256"],
                "evaluation": None, "source": {**source, "torchscript_sha256": sha256(reference),
                                              "exporter_torch": str(torch.__version__)},
                "onnx": {"batch": 1, "opset": 13, "input": INPUT, "output": OUTPUT},
            }
            print(f"CE PyTorch and ONNX parity on 3 generated crops, maximum absolute logit error {error:.8g}")
            return _finish(stage, destination, metadata, {
                "pytorch": {"path": "model.pt", "format": "state_dict"}, "onnx": {"path": graph.name, "format": "onnx"}})
    finally:
        torch.set_num_threads(previous_threads)
