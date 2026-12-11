"""Build the separate, relocatable Cortex-A57 CPU runtime on Linux/WSL with Python 3.12+."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_input(entry, cache, offline):
    path = cache / entry["filename"]
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Missing verified input for offline assembly: {path}")
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "BirdCam-Runtime-Builder"})
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            downloaded = Path(temp) / path.name
            with urllib.request.urlopen(request, timeout=60) as response, downloaded.open("xb") as out:
                shutil.copyfileobj(response, out)
            if downloaded.stat().st_size != entry["bytes"] or sha256(downloaded) != entry["sha256"]:
                raise ValueError(f"Download failed checksum verification: {path.name}")
            os.replace(downloaded, path)
    elif path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
        raise ValueError(f"Cached input failed checksum verification: {path}")
    return path


def unpack_wheel(wheel, python):
    site = python / "lib/python3.11/site-packages"
    with zipfile.ZipFile(wheel) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid wheel member: {path}")
            destination = site / path
            if path.parts[0].endswith(".data"):
                # The locked wheels use the data scheme for SymPy's man page.
                if path.parts[1] != "data":
                    raise ValueError(f"Unrecognized data scheme in locked wheel: {path}")
                destination = python.joinpath(*path.parts[2:])
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, destination.open("xb") as out:
                shutil.copyfileobj(source, out)
            destination.chmod(0o755 if item.external_attr >> 16 & 0o111 else 0o644)


def archive_metadata(item):
    item.mtime = item.uid = item.gid = 0
    item.uname = item.gname = ""
    return item


def build(lock_file, cache, output, offline):
    if os.name != "posix":
        raise RuntimeError("Run this packager on Linux or WSL to preserve POSIX symlinks and permissions")
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    cache.mkdir(parents=True, exist_ok=True)
    interpreter = verified_input(lock["interpreter"], cache, offline)
    licenses = verified_input(lock["interpreter_license_source"], cache, offline)
    wheels = [verified_input(item, cache, offline) for item in lock["wheels"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory(dir=output.parent) as destination:
        runtime = Path(work) / "birdcam-cpu-runtime"
        runtime.mkdir()
        with tarfile.open(interpreter, "r:gz") as archive:
            archive.extractall(runtime, filter="data")
        with tarfile.open(licenses, "r:gz") as archive:
            notices = runtime / "interpreter-licenses"
            notices.mkdir()
            for member in archive:
                path = PurePosixPath(member.name)
                if member.isfile() and len(path.parts) == 2 and (
                    path.name.startswith("LICENSE") or path.name == "python-licenses.rst"
                ):
                    with archive.extractfile(member) as source, (notices / path.name).open("xb") as out:
                        shutil.copyfileobj(source, out)
            if not (notices / "LICENSE.cpython.txt").is_file():
                raise ValueError("Missing upstream interpreter licenses")
        for wheel in wheels:
            unpack_wheel(wheel, runtime / "python")
        shutil.copyfile(lock_file, runtime / "runtime-lock.json")
        archive_path = Path(destination) / "runtime.tar.gz"
        with archive_path.open("xb") as out, gzip.GzipFile(
            filename="", fileobj=out, mode="wb", compresslevel=4, mtime=0
        ) as compressed, tarfile.open(fileobj=compressed, mode="w|") as archive:
            archive.add(runtime, arcname=runtime.name, filter=archive_metadata)
        digest = sha256(archive_path)
        os.replace(archive_path, output)
    return {"archive": str(output), "sha256": digest, "bytes": output.stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "Edge/docker/jetson-cpu-runtime-lock.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "build/jetson-runtime-inputs")
    parser.add_argument("--output", type=Path, default=ROOT / "build/birdcam-jetson-cpu-runtime-aarch64.tar.gz")
    parser.add_argument("--offline", action="store_true", help="Require all locked inputs to exist in --cache")
    args = parser.parse_args()
    print(json.dumps(build(args.lock, args.cache, args.output, args.offline), indent=2))
