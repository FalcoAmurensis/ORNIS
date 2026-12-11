"""Pack frozen 50-class training inputs and restore verified shards on GPU workers."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import uuid
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

from birdcam_factorial_registry import CACHE, MANIFEST, ROOT, TAXONOMY, file_sha
from birdtrace_kd_taxonomy import NATIVE, NATIVE_SHA
from run_ce_backbones import INITIAL, WEIGHTS

MANIFEST_SHA = "03540ab9b01f9e2efc2c404facd33e0cd4b27add3f48e9963dba8d127599c5b7"
ROSTER_SHA = "18142ad46f41f43c6c6ba1bc0ac48bcd4ad26a58703f4859cd6653311d8763a3"
CACHE_SHA = "201fb259f5f75db0d80caba20391aff12fca69f272b92e3156cbce9b2c44fa0b"
TEACHER_SHA = "0f2c02591ac1e85146b8964d33a174f29ecfb52334bf42e3e3bcf91743a46e31"
CALIBRATION_SHA = "cc6c59b791b0b5bf06c2806568053a66b061073e28113534c8a1487eca775e44"


def training_files():
    calibration = ROOT / "bird_baseline/experiments/expansion-50-birdtrace-kd/calibration.json"
    name, weights_sha = INITIAL["convnext_tiny"]
    yield from ((MANIFEST, MANIFEST_SHA), (TAXONOMY, ROSTER_SHA), (NATIVE, NATIVE_SHA),
                (NATIVE.with_name("model.onnx"), TEACHER_SHA), (WEIGHTS / name, weights_sha),
                (calibration, CALIBRATION_SHA), (CACHE / "cache.json", CACHE_SHA))
    meta = json.loads((CACHE / "cache.json").read_bytes())
    for name, expected in sorted(meta["files"].items()):
        yield CACHE / name, expected
    counts = Counter()
    with MANIFEST.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] in ("train", "val"):
                counts[row["split"]] += 1
                yield ROOT / row["relative_path"], row["sha256"]
    if counts != {"train": 60000, "val": 4455}:
        raise ValueError(f"Unexpected split counts: {counts}")


def supplement_files():
    """Additional fixed test crops and archived 384px baseline evidence for the Pod."""
    if file_sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Unexpected test manifest")
    count = 0
    with MANIFEST.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "test":
                count += 1
                yield ROOT / row["relative_path"], row["sha256"]
    if count != 4451:
        raise ValueError(f"Expected 4451 test photos, found {count}")
    study = ROOT / "bird_baseline/experiments/b1-kd-resolution-factorial"
    for arm in ("KD00", "KD01"):
        folder = study / "runs" / f"B1-384-{arm}-s42"
        for name in ("metrics.json", "recipe.json", "val_predictions.json", "weights.pt"):
            path = folder / name
            if path.is_file():
                yield path, file_sha(path)


def sdd_files():
    directory = CACHE.with_name("sdd")
    meta = directory / "cache.json"
    data = json.loads(meta.read_bytes())
    if data["identity"]["global_cache_sha256"] != CACHE_SHA:
        raise ValueError("The SDD cache uses different global targets")
    yield meta, file_sha(meta)
    yield directory / "train-local.npy", data["sha256"]


def result_files(study, layout):
    from advanced_kd_worker import assignments

    selection_sha = file_sha(study / "selection.json")
    yield study / "selection.json", selection_sha
    for mask in assignments("pod", layout):
        folder = study / "runs" / f"{mask}-s42"
        receipt = folder / "metrics.json"
        metrics = json.loads(receipt.read_bytes())
        if metrics["status"] != "completed" or metrics["mask"] != mask or metrics["selection_sha256"] != selection_sha:
            raise ValueError(f"Unfinished or mismatched result for {mask}")
        yield folder / "weights.pt", metrics["weights_sha256"]
        yield folder / "val_predictions.json", metrics["val_predictions_sha256"]
        for name in ("metrics.json", "recipe.json", "progress.json"):
            yield folder / name, file_sha(folder / name)
    pilot = study / "worker/pod-pilot.json"
    yield pilot, file_sha(pilot)


def safe_relative(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid bundle path: {name}")
    return path


@contextlib.contextmanager
def publication_dir(output):
    # A private Windows TemporaryDirectory gives published shards an owner-only ACL.
    stage = output.with_name(f".{output.name}-{uuid.uuid4().hex}.partial")
    stage.mkdir()
    try:
        yield stage
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def pack(output, files, shard_bytes=512 * 1024**2):
    """Publish only after all source checks and complete archive writes succeed."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Bundle already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with publication_dir(output) as stage:
        shards = []
        seen = set()
        with contextlib.ExitStack() as stack:
            archive = None
            size = 0
            for path, expected in files:
                name = path.resolve().relative_to(ROOT).as_posix()
                safe_relative(name)
                if name in seen or file_sha(path) != expected:
                    raise ValueError(f"Duplicate or changed input: {name}")
                seen.add(name)
                length = path.stat().st_size
                if archive is None or size + length > shard_bytes:
                    stack.close()
                    target = stage / f"part-{len(shards):03d}.tar"
                    archive = stack.enter_context(tarfile.open(target, "w", format=tarfile.PAX_FORMAT))
                    shards.append(target)
                    size = 0
                item = tarfile.TarInfo(name)
                item.size = length
                item.pax_headers["birdcam.sha256"] = expected
                with path.open("rb") as stream:
                    archive.addfile(item, stream)
                size += length
        entries = [{"name": p.name, "size": p.stat().st_size, "sha256": file_sha(p)} for p in shards]
        index = {"version": 1, "files": len(seen), "shards": entries}
        (stage / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return file_sha(output / "index.json")


def restore_shard(archive_path, root):
    restored = 0
    with tarfile.open(archive_path, "r:") as archive:
        for item in archive:
            name = safe_relative(item.name)
            expected = item.pax_headers.get("birdcam.sha256", "")
            if not item.isfile() or not re.fullmatch("[0-9a-f]{64}", expected):
                raise ValueError(f"Invalid archive entry: {name}")
            restored += 1
            if root is None:
                digest = hashlib.sha256()
                with archive.extractfile(item) as stream:
                    for block in iter(lambda: stream.read(4 * 1024**2), b""):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Changed archive contents: {name}")
                continue
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Outside restore directory: {target}")
            if target.exists():
                if target.stat().st_size != item.size or file_sha(target) != expected:
                    raise ValueError(f"Different file already exists: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                temp = Path(out.name)
            try:
                with archive.extractfile(item) as stream, temp.open("wb") as out:
                    shutil.copyfileobj(stream, out, length=4 * 1024**2)
                if file_sha(temp) != expected:
                    raise ValueError(f"Changed archive contents: {name}")
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
    return restored


def restore(source, expected, root):
    if root is not None:
        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)
    remote = source.startswith("https://")
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        def locate(name):
            if not remote:
                return Path(source) / name
            local = Path(scratch) / name
            with urlopen(source.rstrip("/") + "/" + name, timeout=90) as stream, local.open("wb") as out:
                shutil.copyfileobj(stream, out, length=4 * 1024**2)
            return local

        receipt = locate("index.json")
        if file_sha(receipt) != expected:
            raise ValueError("Bundle index SHA-256 mismatch")
        index = json.loads(receipt.read_bytes())
        if index["version"] != 1 or not index["shards"]:
            raise ValueError("Unknown or empty bundle")
        count = 0
        for number, shard in enumerate(index["shards"]):
            if shard["name"] != f"part-{number:03d}.tar":
                raise ValueError("Unexpected shard name")
            path = locate(shard["name"])
            if path.stat().st_size != shard["size"] or file_sha(path) != shard["sha256"]:
                raise ValueError(f"Corrupt bundle shard: {shard['name']}")
            count += restore_shard(path, root)
            if remote:
                path.unlink()
        if count != index["files"]:
            raise ValueError("Wrong number of files in bundle")
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    publish = actions.add_parser("pack")
    publish.add_argument("--kind", choices=("inputs", "supplement", "sdd", "results"), default="inputs")
    publish.add_argument("--output", type=Path, required=True)
    publish.add_argument("--study", type=Path, default=ROOT / "bird_baseline/experiments/advanced-kd-50")
    publish.add_argument("--layout", choices=("hybrid", "pod-only"), default="hybrid")
    for mode in ("restore", "verify"):
        receive = actions.add_parser(mode)
        receive.add_argument("--source", required=True, help="Local bundle directory or HTTPS directory URL")
        receive.add_argument("--index-sha256", required=True)
        if mode == "restore":
            receive.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.action == "pack":
        if args.kind == "supplement":
            files = supplement_files()
        elif args.kind == "results":
            files = result_files(args.study.resolve(), args.layout)
        else:
            files = training_files() if args.kind == "inputs" else sdd_files()
        print("index_sha256", pack(args.output, files), flush=True)
    else:
        print("verified_files", restore(args.source, args.index_sha256, getattr(args, "root", None)), flush=True)


if __name__ == "__main__":
    main()
