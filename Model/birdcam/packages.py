"""Portable, immutable BirdCam packages. Archives contain flat, regular files only."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import stat
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path, PureWindowsPath

MAX_PACKAGE_BYTES = 256 * 1024 * 1024
MAX_JSON_BYTES = 2 * 1024 * 1024
TRANSFER_CHUNK_BYTES = 64 * 1024
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def check_name(value):
    if (not isinstance(value, str) or not _NAME.fullmatch(value)
            or value.endswith(".") or PureWindowsPath(value).is_reserved()):
        raise ValueError(f"Invalid package name: {value!r}")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        buffer = memoryview(bytearray(TRANSFER_CHUNK_BYTES))
        while size := stream.readinto(buffer):
            digest.update(buffer[:size])
    return digest.hexdigest()


def _read_json(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"Missing or oversized JSON file: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_labels(directory):
    directory = Path(directory)
    return _read_labels(directory, _read_json(directory / "manifest.json"))


def _read_labels(directory, manifest):
    labels = _read_json(directory / check_name(manifest["labels_file"]))
    if not isinstance(labels, list) or not labels:
        raise ValueError("Expected an ordered, non-empty label list")
    seen = set()
    for index, label in enumerate(labels):
        if not isinstance(label, dict) or type(label.get("index")) is not int or label["index"] != index:
            raise ValueError("Labels must follow consecutive output indices, starting at zero")
        key = label.get("species_id")
        if not isinstance(key, str) or not key.strip() or len(key) > 192 or key in seen:
            raise ValueError("Expected unique, nonempty taxonomy IDs")
        if not isinstance(label.get("name"), str) or not label["name"].strip():
            raise ValueError(f"Missing display name for {key}")
        seen.add(key)
    return labels


_ARTIFACT_KEY = {"pytorch": "pytorch", "onnxruntime": "onnx", "tensorrt": "onnx", "mock": "mock"}


def resolve_artifact(manifest, backend=None):
    """Select an artifact without modifying the signed/hashed package identity.

    TensorRT is an executor of an ONNX source graph. Its device-specific
    derived engine never becomes a member of the distributed package.
    """
    if manifest["schema_version"] == 1:
        stored = manifest["backend"]
        if backend == "tensorrt" and (stored, manifest["format"]) == ("onnxruntime", "onnx"):
            return dict(manifest)
        if backend is not None and backend != stored:
            raise ValueError(f"Unsupported inference backend {backend} for {manifest['model_id']}")
        return dict(manifest)
    backend = backend or manifest["preferred_backend"]
    key = _ARTIFACT_KEY.get(backend)
    artifact = manifest["artifacts"].get(key)
    if artifact is None:
        raise ValueError(f"Unsupported inference backend {backend} for {manifest['model_id']}")
    return {**manifest, "backend": "onnxruntime" if key == "onnx" else backend,
            "format": artifact["format"], "model_file": artifact["path"]}


def _validate_v2(manifest, labels):
    if any(name in manifest for name in ("backend", "format", "model_file")):
        raise ValueError("Schema v2 stores executable files only in artifacts")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts or not artifacts.keys() <= set(_ARTIFACT_KEY.values()):
        raise ValueError("Invalid package artifacts")
    paths = {manifest["labels_file"]}
    formats = {"onnx": {"onnx"}, "pytorch": {"state_dict", "bird-detect-v0"}, "mock": {"json"}}
    for key, artifact in artifacts.items():
        if (not isinstance(artifact, dict) or not isinstance(artifact.get("format"), str)
                or artifact["format"] not in formats[key]):
            raise ValueError(f"Invalid {key} artifact format")
        path = check_name(artifact.get("path"))
        if path not in manifest["files"] or path in paths:
            raise ValueError(f"Unlisted or duplicate artifact: {path}")
        paths.add(path)
    if not isinstance(manifest.get("preferred_backend"), str) or manifest["preferred_backend"] not in _ARTIFACT_KEY:
        raise ValueError("Invalid preferred_backend")
    resolve_artifact(manifest)
    specs = []
    for key in ("input_spec", "output_spec"):
        spec = manifest.get(key)
        if not isinstance(spec, dict) or spec.get("dtype") != "float32":
            raise ValueError(f"Expected a float32 tensor for {key}")
        check_name(spec.get("name"))
        shape = spec.get("shape")
        if (not isinstance(shape, list) or not 1 <= len(shape) <= 4 or
                any(type(d) is not int or d <= 0 for d in shape) or shape[0] != 1):
            raise ValueError(f"Invalid static batch-one tensor for {key}")
        specs.append(spec)
    inp, out = specs
    width, height = manifest["input_resolution"]
    if inp["shape"] != [1, 3, height, width]:
        raise ValueError("Input tensor shape differs from input_resolution")
    if manifest["role"] == "classifier" and (out["shape"] != [1, len(labels)] or manifest.get("output") != "logits"):
        raise ValueError("Classifier logits must match the ordered label count")
    if manifest["role"] == "detector":
        check_name(manifest.get("output"))
        if manifest["output"] == "decoded_xywh_bird_probability":
            if (len(out["shape"]) != 3 or out["shape"][:2] != [1, 5]
                    or [row["species_id"] for row in labels] != ["group:bird"]):
                raise ValueError("Expected a single-bird detector with xywh and probability channels")
            iou = manifest.get("nms_iou")
            if type(iou) not in (float, int) or not 0 <= iou <= 1:
                raise ValueError("Expected the detector NMS IoU threshold")
    if "onnx" in artifacts:
        onnx = manifest.get("onnx")
        if (not isinstance(onnx, dict) or type(onnx.get("opset")) is not int or onnx["opset"] < 1
                or type(onnx.get("batch")) is not int or onnx["batch"] != 1 or
                (onnx.get("input"), onnx.get("output")) != (inp["name"], out["name"])):
            raise ValueError("ONNX binding names differ from the declared tensor specification")


def validate_package(directory):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing model package directory")
    manifest = _read_json(directory / "manifest.json")
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] not in (1, 2)):
        raise ValueError("Unsupported BirdCam manifest version")
    fields = ["model_id", "version", "architecture", "labels_file"]
    if manifest["schema_version"] == 1:
        fields.extend(("backend", "format", "model_file"))
    for field in fields:
        check_name(manifest.get(field))
    if manifest.get("role") not in ("detector", "classifier"):
        raise ValueError("Expected detector or classifier")
    if not isinstance(manifest.get("preprocessing"), dict):
        raise ValueError("Missing preprocessing specification")
    resolution = manifest.get("input_resolution")
    if (not isinstance(resolution, list) or len(resolution) != 2
            or any(type(n) is not int or not 0 < n <= 8192 for n in resolution)):
        raise ValueError("Invalid input resolution")
    for key in ("confidence_threshold", "crop_margin"):
        number = manifest.get(key)
        if number is None and key == "confidence_threshold":
            continue
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= 1:
            raise ValueError(f"Invalid {key}")
    try:
        created = datetime.fromisoformat(manifest["created_at"].replace("Z", "+00:00"))
        if created.utcoffset() is None:
            raise ValueError("Package timestamp needs a timezone")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid package creation timestamp") from error
    files = manifest.get("files")
    if not isinstance(files, dict) or not 2 <= len(files) <= 15:
        raise ValueError("Missing package checksum inventory")
    if manifest["labels_file"] not in files or (manifest["schema_version"] == 1 and
            (manifest["model_file"] not in files or manifest["model_file"] == manifest["labels_file"])):
        raise ValueError("Missing model or label file checksum")
    expected = {"manifest.json", *files}
    if len(expected) != len(files) + 1 or len({name.lower() for name in expected}) != len(expected):
        raise ValueError("Package file names must be unambiguous")
    if {f.name for f in directory.iterdir()} != expected:
        raise ValueError("Package inventory differs from actual files")
    total = 0
    for filename, digest in files.items():
        path = directory / check_name(filename)
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f"Invalid SHA-256 for {filename}")
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected regular file: {filename}")
        total += path.stat().st_size
        if total > MAX_PACKAGE_BYTES or sha256(path) != digest:
            raise ValueError(f"Package size or SHA-256 mismatch: {filename}")
    labels = _read_labels(directory, manifest)
    if manifest["schema_version"] == 2:
        _validate_v2(manifest, labels)
    return manifest


def find_package(root, role, model_id, version):
    """Resolve an exact local identity and reject mislabeled directories."""
    if role not in ("classifier", "detector"):
        raise ValueError("Expected detector or classifier")
    root = Path(root).resolve()
    path = root / role / check_name(model_id) / check_name(version)
    if path.resolve() != path:
        raise ValueError("Package registry must contain regular directories")
    manifest = validate_package(path)
    if (manifest["role"], manifest["model_id"], manifest["version"]) != (role, model_id, version):
        raise ValueError("Package manifest identity differs from its registry path")
    return path


def list_packages(root, role=None):
    root = Path(root)
    roles = ("classifier", "detector") if role is None else (role,)
    result = []
    for kind in roles:
        if kind not in ("classifier", "detector"):
            raise ValueError("Expected detector or classifier")
        for path in sorted((root / kind).glob("*/*/manifest.json")):
            package = find_package(root, kind, path.parent.parent.name, path.parent.name)
            result.append(_read_json(package / "manifest.json"))
    return result


def publish_package(stage, destination):
    """Validate a private staging directory and publish it on the same filesystem."""
    stage, destination = Path(stage), Path(destination)
    manifest = validate_package(stage)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        try:
            stage.rename(destination)
            return manifest
        except OSError:
            if not destination.exists():
                raise
    if validate_package(destination) != manifest:
        raise ValueError("Model ID/version already exists with different contents")
    return manifest


def pack_package(directory, archive, *, reproducible=False):
    directory = Path(directory)
    manifest = validate_package(directory)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as bundle:
        for name in ("manifest.json", *sorted(manifest["files"])):
            if reproducible:
                # Stable ZIP headers across filesystems, time zones and extraction dates.
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                with (directory / name).open("rb") as src, bundle.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst, length=TRANSFER_CHUNK_BYTES)
            else:
                bundle.write(directory / name, name)


def unpack_package(archive, destination):
    """Validate in a sibling staging directory before exposing the package."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "package"
        stage.mkdir()
        try:
            with zipfile.ZipFile(archive) as bundle:
                entries = bundle.infolist()
                if not 3 <= len(entries) <= 16 or sum(i.file_size for i in entries) > MAX_PACKAGE_BYTES:
                    raise ValueError("Archive exceeds package limits")
                seen = set()
                for item in entries:
                    name = check_name(item.orig_filename)
                    kind = stat.S_IFMT(item.external_attr >> 16)
                    if name.lower() in seen or kind not in (0, stat.S_IFREG) or item.flag_bits & 1:
                        raise ValueError("Archive contains an invalid or duplicate file")
                    seen.add(name.lower())
                    with bundle.open(item) as source, (stage / name).open("xb") as target:
                        shutil.copyfileobj(source, target, length=TRANSFER_CHUNK_BYTES)
        except (zipfile.BadZipFile, NotImplementedError, EOFError) as error:
            raise ValueError("Invalid model archive") from error
        return publish_package(stage, destination)
