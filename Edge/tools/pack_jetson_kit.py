"""Assemble the local Nano/TX2 bring-up kit from verified model packages."""
import argparse
import json
import os
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from .jetson_board import digest, load_bundle
else:
    from jetson_board import digest, load_bundle


def bundle_files(archives, destination, prefix):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "kit.zip"
        with ZipFile(staging, "x", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
            for name, path in sorted(archives.items()):
                bundle.write(path, prefix + name)
        with ZipFile(staging) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("ZIP CRC verification failed")
        os.replace(staging, destination)
    return {"archive": str(destination), "files": len(archives), "bytes": destination.stat().st_size,
            "sha256": digest(destination)}


NANO_FILES = ("Edge/configs/jetson-nano-2gb.toml", "Edge/docker/jetson-nano.compose.yaml",
              "docs/jetson-nano-2gb.md", "docs/nano-comparison.md")


def build(root, models, destination, *, docker=False, nano=False):
    archives = {}
    def include(path, relative):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular input: {path}")
        archives[str(relative).replace(os.sep, "/")] = path

    packaging = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    packages = packaging["package-dir"]
    for package, directory in packages.items():
        for path in (root / directory).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in {
                ".py", ".sql", ".toml", ".json", ".css", ".js", ".html"
            }:
                include(path, path.relative_to(root))
                if not docker:
                    import_path = Path(*package.split(".")) / path.relative_to(root / directory)
                    include(path, import_path)
    for package in (() if nano else ("Atlas", "Atlas.tools", "Atlas.tools.ornis")):
        folder = root.joinpath(*package.split("."))
        for pattern in ("*.py", *packaging["package-data"].get(package, [])):
            for path in folder.glob(pattern):
                include(path, path.relative_to(root))
    common_files = ("pyproject.toml", ".dockerignore", "Edge/tools/jetson_board.py", "docker/Dockerfile",
                    "Edge/docker/jetson-csi.compose.yaml",
                    "Edge/docker/jetson-usb.compose.yaml", "Edge/native/jetson/trt82.cpp", "Edge/docker/jetson-cpu-constraints.txt")
    if docker:
        files = ("compose.yaml", "compose.jetson-trt.yaml", "Edge/configs/jetson-trt.toml",
                 "Edge/configs/jetson-local-trt.toml", "Edge/docker/jetson-local.compose.yaml",
                 "Edge/docker/Dockerfile.jetson-trt", "Edge/docker/Dockerfile.jetson-trt.dockerignore",
                 "build/birdcam-jetson-cpu-runtime-aarch64.tar.gz")
        runtime = root / "build/birdcam-jetson-cpu-runtime-aarch64.tar.gz"
        if digest(runtime) != "3269288f62f7f3f66d7ffe10c14daeb28b73c4fb38541f864ab25a0a1774e34e":
            raise ValueError("The Docker build input differs from the validated ARM64 Python runtime")
        guide = "jetson-docker-deployment.md"
    else:
        files = ("Edge/configs/jetson.toml", "compose.jetson-cpu.yaml", "Edge/native/jetson/cross-build.sh",
                 "Edge/tools/jetson_onnx_check.py", "Edge/tools/pack_jetson_cpu_runtime.py", "Edge/docker/jetson-cpu-runtime-lock.json")
        guide = "jetson-nano-tx2.md"
    for name in (*common_files, *files):
        include(root / name, name)
    if nano:
        for name in NANO_FILES:
            include(root / name, name)
        include(root / "docs/nano-comparison.md", "nano-comparison.md")
    guide_path = root / "docs/jetson-nano-2gb.md" if nano else root / "docs" / guide
    include(guide_path if guide_path.is_file() else root / "README.md", "README.md")
    if not docker and (root / "docs/jetson-docker-deployment.md").is_file():
        include(root / "docs/jetson-docker-deployment.md", "jetson-docker-deployment.md")
        for evidence in (root / "docs/birdcam-assets").glob("jetson-*"):
            if evidence.suffix in {".json", ".xml"}:
                include(evidence, Path("birdcam-assets") / evidence.name)
    native = root / "build/birdcam-jetson-native"
    if native.exists():
        library = native / "libbirdcam_trt82.so"
        report = native / "elf-inspection.json"
        inspected = json.loads(report.read_text(encoding="utf-8"))
        if (digest(library) != inspected["sha256"] or digest(root / "Edge/native/jetson/trt82.cpp") != inspected["source_sha256"]):
            raise ValueError("The inspected Jetson adapter does not match the library or native source")
        for path in (library, report):
            folder = Path("build/birdcam-jetson-native") if docker else Path("Edge/native/jetson/prebuilt")
            include(path, folder / path.name)
    elif docker:
        raise ValueError("The Docker deployment kit requires the inspected native adapter")
    packages = () if docker else (("detector", "bird-detect-v0-onnx", "0.1.0"),
                                  ("classifier", "birdcam-b0-onnx", "1.0.0"))
    for role, model, version in packages:
        package = models / role / model / version
        fixtures = models / "jetson-parity" / (model + "-" + version)
        manifest, _, parity = load_bundle(package, fixtures)
        if (manifest["role"], manifest["model_id"], manifest["version"]) != (role, model, version):
            raise ValueError(f"Unexpected identity in {package}")
        for name in ["manifest.json", *manifest["files"]]:
            include(package / name, Path("models") / package.relative_to(models) / name)
        names = {"parity.json"} | {case[k] for case in parity["cases"] for k in ("input", "logits")}
        for name in names:
            include(fixtures / name, Path("models") / fixtures.relative_to(models) / name)
    prefix = "birdcam-jetson-docker/" if docker else "birdcam-jetson/"
    return {**bundle_files(archives, destination, prefix), "prebuilt_adapter": native.exists()}


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, default=repo / "models")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--docker", action="store_true", help="Package the registry-first GPU build context")
    mode.add_argument("--compose-only", action="store_true", help="Board launch files for a prebuilt GPU image")
    cli.add_argument("--nano-2gb", action="store_true", help="Use the Nano GPU image, settings and CSI overlay")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.nano_2gb and not (args.docker or args.compose_only):
        cli.error("--nano-2gb requires --docker or --compose-only")
    if args.compose_only:
        launch = {name: repo / name for name in (
            "compose.jetson-trt.yaml", "Edge/configs/jetson-trt.toml", "Edge/configs/jetson-local-trt.toml",
            "Edge/docker/jetson-local.compose.yaml", "Edge/docker/jetson-usb.compose.yaml",
            "Edge/docker/jetson-csi.compose.yaml")}
        launch["README.md"] = repo / "docs/jetson-docker-deployment.md"
        if not launch["README.md"].is_file():
            launch["README.md"] = repo / "README.md"
        inspected = repo / "build/jetson-validation/docker-gpu-image-0.2.json"
        tag = "birdcam-edge-trt82:0.2"
        if args.nano_2gb:
            launch.update({name: repo / name for name in NANO_FILES})
            launch["README.md"] = repo / "docs/jetson-nano-2gb.md"
            launch["nano-comparison.md"] = repo / "docs/nano-comparison.md"
            tag = "birdcam-edge-trt82:nano-2gb"
            inspected = repo / "build/nano-2gb/edge-image.json"
            if not inspected.is_file():
                raise ValueError("Inspect the current ARM64 Nano image before packaging")
            baseline = repo / "build/nano-2gb/baseline"
            if baseline.is_dir():
                for name in ("birdcam/inference.py", "birdcam/onnx_detector.py", "birdcam/edge/storage.py",
                             "birdcam/edge/observation.py", "birdcam/edge/argus.py", "birdcam/edge/capture.py",
                             "native/libbirdcam_trt82.so"):
                    launch["baseline/" + name] = baseline / name
        if inspected.exists():
            report = json.loads(inspected.read_text(encoding="utf-8"))
            hashes = report.get("source_sha256", {})
            packages = tomllib.loads((repo / "pyproject.toml").read_text())["tool"]["setuptools"]["package-dir"]
            current_sources = {"opt/birdcam/" + pkg.replace(".", "/") + "/" + file.relative_to(repo / top).as_posix(): digest(file)
                               for pkg, top in packages.items() for file in (repo / top).rglob("*")
                               if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc"}
            if (report.get("tag") != tag or hashes != current_sources
                    or report.get("dockerfile_sha256") != digest(repo / "Edge/docker/Dockerfile.jetson-trt")):
                raise ValueError(f"The inspected {tag} image is stale. Build and inspect the current image first.")
            if args.nano_2gb and (report["platform"] != "linux/arm64" or
                    report["archive_sha256"] != digest(repo / "build/nano-2gb/ornis-nano-arm64.tar.gz") or
                    report["adapter_sha256"] != digest(repo / "build/birdcam-jetson-native/libbirdcam_trt82.so") or
                    report["native_source_sha256"] != digest(repo / "Edge/native/jetson/trt82.cpp")):
                raise ValueError("The Nano adapter or platform differs from the inspected image")
            launch["image-inspection.json"] = inspected
        output = args.output or repo / ("build/nano-2gb/ornis-nano-config.zip" if args.nano_2gb
                                         else "build/birdcam-jetson-config-0.2.zip")
        receipt = bundle_files(launch, output.resolve(), "birdcam-jetson-docker/")
    else:
        output = args.output or repo / "build" / ("birdcam-jetson-docker-0.2.zip" if args.docker else "birdcam-jetson-kit.zip")
        if args.nano_2gb and not args.output:
            output = repo / "build/nano-2gb/ornis-nano-docker.zip"
        receipt = build(repo, args.models.resolve(), output.resolve(), docker=args.docker, nano=args.nano_2gb)
    print(json.dumps(receipt, indent=2))
