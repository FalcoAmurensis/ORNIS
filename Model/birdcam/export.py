"""Export BirdCam model packages from the existing training outputs or tiny fixtures."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from bird_data.bird_detect_v0 import REVISION, SHA256, ULTRALYTICS_VERSION

from .packages import check_name, pack_package, publish_package, sha256, validate_package


def _write_json(path, value, previous=None):
    # Keep an already published, validated payload byte-identical across hosts.
    if previous is not None and previous.is_file():
        if json.loads(previous.read_text(encoding="utf-8")) == value:
            shutil.copyfile(previous, path)
            return
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _export(output, spec, model, labels, *, model_filename=None):
    role, model_id, version = [check_name(spec[k]) for k in ("role", "model_id", "version")]
    destination = Path(output) / role / model_id / version
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = validate_package(destination) if destination.is_dir() else None
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "package"
        stage.mkdir()
        if isinstance(model, Path):
            model_file = check_name(model_filename or "model.pt")
            shutil.copyfile(model, stage / model_file)
        else:
            model_file = "model.json"
            _write_json(stage / model_file, model, destination / model_file)
        _write_json(stage / "labels.json", labels, destination / "labels.json")
        created_at = existing["created_at"] if existing else datetime.now(timezone.utc).isoformat()
        manifest = {
            "schema_version": 1, "created_at": created_at, "dataset_version": None,
            "evaluation": None, "confidence_threshold": None, "crop_margin": 0,
            **spec, "model_file": model_file, "labels_file": "labels.json",
            "files": {p.name: sha256(p) for p in stage.iterdir()},
        }
        _write_json(stage / "manifest.json", manifest)
        publish_package(stage, destination)
    return destination


def export_mock(output, version="1.0.0"):
    common = {"version": version, "backend": "mock", "format": "json",
              "input_resolution": [96, 64], "preprocessing": {"color": "RGB", "dtype": "uint8"},
              "source": "Synthetic system test fixture"}
    detector = _export(output, {**common, "role": "detector", "model_id": "mock-detector",
                                "architecture": "bright-region", "confidence_threshold": 0.5},
                       {"min_brightness": 128, "confidence": 0.98},
                       [{"index": 0, "species_id": "group:bird", "name": "Bird"}])
    classes = [("tree_sparrow", "참새"), ("brown_eared_bulbul", "직박구리"), ("japanese_tit", "박새")]
    labels = [{"index": i, "species_id": "birdcam:" + key, "name": name}
              for i, (key, name) in enumerate(classes)]
    classifier = _export(output, {**common, "role": "classifier", "model_id": "mock-classifier",
                                  "architecture": "rgb-channel", "confidence_threshold": 0.7},
                         {"channel_indices": [0, 1, 2]}, labels)
    return detector, classifier


def classifier_spec(source, model_id, version, evaluation=None):
    """Read the training package metadata and verify its recorded weight digest."""
    source = Path(source)
    meta = json.loads((source / "model.json").read_text(encoding="utf-8"))
    if meta.get("output") != "logits" or meta.get("architecture") != "torchvision.mobilenet_v2":
        raise ValueError("Unsupported training package architecture or output")
    model = source / "weights.pt"
    if sha256(model) != meta["weights_sha256"]:
        raise ValueError("Trained classifier weights differ from model.json")
    labels = [{"index": row["index"], "species_id": "birdcam:" + check_name(row["key"]),
               "name": row["ko"]} for row in meta["classes"]]
    policy = meta["preprocessing"]
    dataset = meta.get("manifest_sha256")
    return {
        "role": "classifier", "model_id": model_id, "version": version, "backend": "pytorch",
        "architecture": meta["architecture"], "format": "state_dict",
        "input_resolution": [policy["size"], policy["size"]], "preprocessing": policy,
        "output": meta["output"], "dataset_version": f"sha256:{dataset}" if dataset else None,
        "evaluation": evaluation, "source": {"model_json_sha256": sha256(source / "model.json"),
                                            "weights_sha256": meta["weights_sha256"]},
        **{k: meta[k] for k in ("private_noncommercial", "teacher_license", "usage") if k in meta},
    }, model, labels


def export_classifier(source, output, model_id, version, evaluation=None):
    """Export a trained BirdCam classifier with indexed labels and preprocessing metadata."""
    spec, model, labels = classifier_spec(source, model_id, version, evaluation)
    return _export(output, spec, model, labels)


def baseline_classifier_sources(repository):
    repository = Path(repository)
    lock = json.loads((repository / "bird_baseline/B0.lock.json").read_text(encoding="utf-8"))
    source = repository / lock["model_package"]
    results = source.parent / "results.json"
    for path in (source / "model.json", source / "weights.pt", results):
        if sha256(path) != lock["sha256"][path.relative_to(repository).as_posix()]:
            raise ValueError(f"B0 lock checksum mismatch: {path.name}")
    policies = json.loads(results.read_text(encoding="utf-8"))["policies"]
    evaluation = {scope: {k: policy["candidate"][k] for k in
                          ("images", "correct", "accuracy", "macro_f1", "misses")}
                  for scope, policy in policies.items()}
    return source, evaluation, lock


def export_baseline(output, repository):
    repository = Path(repository)
    source, evaluation, lock = baseline_classifier_sources(repository)
    weights = repository / "workspace/models/bird_detect_v0.pt"
    if sha256(weights) != SHA256 or lock["sha256"][weights.relative_to(repository).as_posix()] != SHA256:
        raise ValueError("Expected the pinned bird-detect-v0 checkpoint")
    detector = _export(output, {
        "role": "detector", "model_id": "bird-detect-v0", "version": "0.1.0",
        "backend": "pytorch", "architecture": "ultralytics.yolo11n", "format": "bird-detect-v0",
        "input_resolution": [640, 640],
        "preprocessing": {"color": "RGB", "resize": "ultralytics_letterbox", "rect": False,
                          "scale": 255.0, "precision": "float32"},
        "confidence_threshold": 0.50, "nms_iou": 0.70, "crop_margin": 0.20,
        "source": {"model": "synthet/bird-detect-v0", "revision": REVISION,
                   "ultralytics_version": ULTRALYTICS_VERSION, "weights_sha256": SHA256},
    }, weights, [{"index": 0, "species_id": "group:bird", "name": "Bird"}])
    classifier = export_classifier(source, output, "birdcam-b0", "1.0.0", evaluation)
    return detector, classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("mock", "baseline", "classifier", "baseline-onnx"):
        command = commands.add_parser(name)
        command.add_argument("--output", default="models", type=Path)
        if name in ("baseline", "baseline-onnx"):
            command.add_argument("--repository", default=Path.cwd(), type=Path)
            if name == "baseline-onnx":
                command.add_argument("--exporter-python", help="Python containing the PyTorch ONNX exporter")
                command.add_argument("--fixtures", type=Path, help="write target-side parity inputs and reference logits")
                command.add_argument("--version", default="1.0.0",
                                     help="New package version when changing the ONNX exporter or graph")
        elif name == "mock":
            command.add_argument("--version", default="1.0.0")
        else:
            command.add_argument("source", type=Path)
            command.add_argument("--model-id", required=True)
            command.add_argument("--version", required=True)
    combine = commands.add_parser("combine", help="Combine matching v1 PyTorch and qualified ONNX packages into v2")
    combine.add_argument("pytorch", type=Path)
    combine.add_argument("onnx", type=Path)
    combine.add_argument("--model-id", required=True)
    combine.add_argument("--version", required=True)
    combine.add_argument("--output", default=Path("models"), type=Path)
    ce = commands.add_parser("ce-classifier", help="Export the frozen EfficientNet-B2 CE seed-42 validation candidate")
    ce.add_argument("--version", default="1.0.0")
    ce.add_argument("--output", default=Path("models"), type=Path)
    ce.add_argument("--repository", default=Path.cwd(), type=Path)
    archive = commands.add_parser("archive")
    archive.add_argument("package", type=Path)
    archive.add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.command == "archive":
        # Avoid truncating a package member or an existing archive on operator error.
        with args.archive.open("xb") as target:
            try:
                pack_package(args.package, target)
            except Exception:
                target.close()
                args.archive.unlink()
                raise
        paths = [args.archive]
    elif args.command == "combine":
        from .export_v2 import combine_packages
        paths = [combine_packages(args.pytorch, args.onnx, args.output, args.model_id, args.version)]
    elif args.command == "ce-classifier":
        from .export_v2 import export_ce_classifier
        paths = [export_ce_classifier(args.repository, args.output, args.version)]
    elif args.command == "mock":
        paths = export_mock(args.output, args.version)
    elif args.command == "baseline":
        paths = export_baseline(args.output, args.repository)
    elif args.command == "baseline-onnx":
        from .onnx_classifier import export_b0_onnx

        paths = [export_b0_onnx(args.output, args.repository, args.exporter_python, args.fixtures, args.version)]
    else:
        paths = [export_classifier(args.source, args.output, args.model_id, args.version)]
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
