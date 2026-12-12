"""Inspect the local docker-save archive and issue the Nano kit's source receipt."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import tomllib
from pathlib import Path


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def inspect(root, archive):
    tag = "birdcam-edge-trt82:nano-2gb"
    adapter = "opt/birdcam-native/libbirdcam_trt82.so"
    sources = {}
    native = root / "build/birdcam-jetson-native"
    audit = json.loads((native / "elf-inspection.json").read_bytes())
    source_hash = sha(root / "Edge/native/jetson/trt82.cpp")
    if audit["source_sha256"] != source_hash or "bc_open_shared" not in audit["exported_interface"]:
        raise ValueError("Expected the inspected Nano adapter for this source")
    with tarfile.open(archive, "r:") as image:
        (entry,) = json.load(image.extractfile("manifest.json"))
        if tag not in entry["RepoTags"]:
            raise ValueError("Unexpected Docker image tag")
        config = json.load(image.extractfile(entry["Config"]))
        if (config["architecture"], config["os"]) != ("arm64", "linux"):
            raise ValueError("Not an ARM64 Linux image")
        if config["config"]["Cmd"] != ["-m", "birdcam.edge", "--config", "/etc/birdcam/edge.toml"]:
            raise ValueError("Unexpected Edge command")
        for name in entry["Layers"]:
            with tarfile.open(fileobj=image.extractfile(name), mode="r|*") as layer:
                for member in layer:
                    key = member.name.removeprefix("./")
                    if member.isfile() and (key.startswith("opt/birdcam/") or key == adapter):
                        sources[key] = hashlib.file_digest(layer.extractfile(member), "sha256").hexdigest()
    library_hash = sources.pop(adapter)
    if not library_hash == audit["sha256"] == sha(native / "libbirdcam_trt82.so"):
        raise ValueError("Native library mismatch")
    packages = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-dir"]
    expected = {"opt/birdcam/" + module.replace(".", "/") + "/" + file.relative_to(root / folder).as_posix(): sha(file)
                for module, folder in packages.items() for file in (root / folder).rglob("*")
                if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc"}
    if sources != expected:
        raise ValueError(f"Stale image sources: {sorted(sources.items() ^ expected.items())[:4]}")
    return {"tag": tag, "platform": "linux/arm64", "adapter_sha256": library_hash,
            "native_source_sha256": source_hash, "source_sha256": sources,
            "dockerfile_sha256": sha(root / "Edge/docker/Dockerfile.jetson-trt"),
            "image_config": entry["Config"], "layers": len(entry["Layers"])}


def main():
    root = Path(__file__).resolve().parents[2]
    out = root / "build/nano-2gb"
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, nargs="?", default=out / "ornis-nano-arm64.tar")
    args = cli.parse_args()
    report = inspect(root, args.archive)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "ornis-nano-arm64.tar.gz"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / destination.name
        with (args.archive.open("rb") as src, staged.open("wb") as raw,
              gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=3, mtime=0) as compressed):
            shutil.copyfileobj(src, compressed, length=1024 * 1024)
        report.update(archive_sha256=sha(staged), archive_bytes=staged.stat().st_size)
        receipt = Path(tmp) / "edge-image.json"
        receipt.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(staged, destination)
        os.replace(receipt, out / receipt.name)
    print(f"{len(report['source_sha256'])} source files checked, SHA256 {report['archive_sha256']}")


if __name__ == "__main__":
    main()
