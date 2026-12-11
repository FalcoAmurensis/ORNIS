"""Publish a registry-ready ONNX package with the reference tensors for an on-device build."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from birdcam.packages import check_name, pack_package, publish_package, sha256, validate_package
from birdcam.jetson_board import load_bundle


def build(package, fixtures, version, output):
    """Return the immutable model directory and matching ZIP; safe to run again."""
    package, fixtures, output = Path(package), Path(fixtures), Path(output)
    if any(output.resolve().is_relative_to(src.resolve()) for src in (package, fixtures)):
        raise ValueError("Choose an output directory outside the source package and fixtures")
    manifest = validate_package(package)
    version = check_name(version)
    if version.casefold() == manifest["version"].casefold():
        raise ValueError("Choose a new package version for the embedded qualification data")
    _, _, parity = load_bundle(package, fixtures)
    role, model_id = manifest["role"], manifest["model_id"]
    destination = output / role / model_id / version
    archive = output / f"{model_id}-{version}.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        temp = Path(scratch)
        stage = temp / "package"
        stage.mkdir()
        # Keep the exported model's creation timestamp and original weight provenance.
        # Retain the source manifest digest so independent runs produce the same release.
        updated = {**manifest, "version": version, "files": dict(manifest["files"]),
                   "derived_from": {"version": manifest["version"], "manifest_sha256": sha256(package / "manifest.json")}}
        for name in manifest["files"]:
            shutil.copyfile(package / name, stage / name)
        names = {"parity.json"}
        for case in parity["cases"]:
            names.update((case["input"], case["logits"]))
        model_files = ([a["path"] for a in manifest["artifacts"].values()]
                       if manifest["schema_version"] == 2 else [manifest["model_file"]])
        reserved = {name.casefold() for name in ("manifest.json", *model_files, manifest["labels_file"])}
        for name in sorted(names):
            check_name(name)
            if name.casefold() in reserved:
                raise ValueError(f"Reference tensor collides with a package member: {name}")
            target = stage / name
            digest = sha256(fixtures / name)
            if target.exists():
                if updated["files"].get(name) != digest:
                    raise ValueError(f"Conflicting package member: {name}")
            else:
                shutil.copyfile(fixtures / name, target)
            updated["files"][name] = digest
        (stage / "manifest.json").write_text(
            json.dumps(updated, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n")
        load_bundle(stage, stage)
        candidate = temp / "deployment.zip"
        pack_package(stage, candidate, reproducible=True)
        candidate_digest = sha256(candidate)
        if archive.exists() and (archive.is_symlink() or sha256(archive) != candidate_digest):
            raise ValueError(f"Different archive already exists: {archive}")
        publish_package(stage, destination)
        # Publish complete bytes in one step. A concurrent publisher may win the race.
        try:
            if os.name == "nt":
                candidate.rename(archive)
            else:
                os.link(candidate, archive)
        except FileExistsError:
            if archive.is_symlink() or sha256(archive) != candidate_digest:
                raise ValueError(f"Different archive already exists: {archive}") from None
    return destination, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--version", required=True, help="New immutable registry version")
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    try:
        directory, archive = build(args.package, args.fixtures, args.version, args.output)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"Package export failed: {exc}\n")
    print(f"{directory}\n{archive}\nSHA-256 {sha256(archive)}")


if __name__ == "__main__":
    main()
