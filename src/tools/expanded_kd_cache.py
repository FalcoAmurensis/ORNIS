"""Create BirdTrace targets for an ordered BirdCam roster and a frozen photo manifest."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from birdtrace_kd_cache import (
    FEATURE,
    INPUT,
    MODEL_REVISION,
    OFFICIAL_SHA,
    PACKAGE,
    WIDTH,
    SplitCache,
    build_split,
    check_native_batch,
    decoded,
    expected_files,
    gpu_used_bytes,
    index_rows,
    open_graph,
    rendered,
    session,
    sha,
    write_json,
)
from birdtrace_kd_taxonomy import NATIVE, NATIVE_SHA


def read_roster(path):
    data = json.loads(Path(path).read_bytes())
    if (
        data["revision"] != MODEL_REVISION
        or data["native_classes_sha256"] != NATIVE_SHA
    ):
        raise ValueError("Unrecognized BirdTrace revision or label inventory")
    if sha(NATIVE) != NATIVE_SHA:
        raise ValueError("Teacher label file differs from pinned release")
    catalog = json.loads(NATIVE.read_bytes())
    classes = data["classes"]
    keys = [r["key"] for r in classes]
    slots = [r["native_index"] for r in classes]
    if (
        len(keys) < 2
        or len(set(keys)) != len(keys)
        or len(set(slots)) != len(slots)
        or [r["index"] for r in classes] != list(range(len(keys)))
    ):
        raise ValueError("Roster keys and teacher targets must be unique and ordered")
    for row, slot in zip(classes, slots, strict=True):
        if not isinstance(slot, int) or not 0 <= slot < len(catalog):
            raise ValueError(f"Invalid teacher output for {row['key']}")
        if (
            catalog[slot]["index"] != slot
            or catalog[slot]["species_name"] != row["native_name"]
        ):
            raise ValueError(f"Teacher output label mismatch for {row['key']}")
    return keys, slots


def open_cache(path, split, records, class_keys, manifest_sha256, *, taxonomy_path):
    """Verify origin, row order and array bytes before providing training targets."""
    if split not in ("train", "val"):
        raise ValueError("Only train and val have KD targets")
    path = Path(path)
    keys, slots = read_roster(taxonomy_path)
    meta = json.loads((path / "cache.json").read_bytes())
    ident = meta["identity"]
    expected = {
        "format": 2,
        "manifest_sha256": manifest_sha256,
        "revision": MODEL_REVISION,
        "teacher_sha256": OFFICIAL_SHA,
        "taxonomy_sha256": sha(taxonomy_path),
        "class_keys": keys,
        "native_indices": slots,
        "feature_output": FEATURE,
        "input": INPUT,
    }
    if (
        list(class_keys) != keys
        or any(ident.get(k) != v for k, v in expected.items())
        or set(meta["files"]) != expected_files()
    ):
        raise ValueError("Cache does not match manifest, class order, teacher or input")
    for name, fingerprint in meta["files"].items():
        if name.startswith(split + "-") and sha(path / name) != fingerprint:
            raise ValueError(f"Changed cache file {name}")
    if json.loads((path / f"{split}-index.json").read_bytes()) != index_rows(records):
        raise ValueError(f"Cache row identities/order differ for {split}")
    arrays = []
    for name, width in (("logits", len(keys)), ("features", WIDTH)):
        a = np.load(path / f"{split}-{name}.npy", mmap_mode="r", allow_pickle=False)
        if (
            a.shape != (len(records), 2 if split == "train" else 1, width)
            or a.dtype != np.float32
        ):
            raise ValueError(f"Invalid cache dimension or dtype for {name}")
        arrays.append(a)
    return SplitCache(*arrays)


def build(args):
    import fcntl

    import onnx
    import onnxruntime as ort
    import PIL

    if args.batch_size < 2 or PIL.__version__ != "12.2.0":
        raise ValueError("Use Pillow 12.2.0 and at least two rendered views per batch")
    root = args.image_root.resolve()
    keys, slots = read_roster(args.taxonomy)
    input_bytes = args.manifest.read_bytes()
    manifest_sha = hashlib.sha256(input_bytes).hexdigest()
    rows = [json.loads(line) for line in input_bytes.splitlines()]
    splits = {s: [] for s in ("train", "val", "test")}
    seen = set()
    for row in rows:
        idx = row["class_index"]
        if (
            not 0 <= idx < len(keys)
            or keys[idx] != row["training_label"]
            or row["photo_id"] in seen
        ):
            raise ValueError(f"Incorrect label or duplicate photo {row['photo_id']}")
        splits[row["split"]].append(row)
        seen.add(row["photo_id"])
    for s, members in splits.items():
        if {r["training_label"] for r in members} != set(keys):
            raise ValueError(f"Absent classes in {s}")
    del splits["test"]
    model = PACKAGE / "model.onnx"
    if sha(model) != OFFICIAL_SHA:
        raise ValueError("Unexpected BirdTrace weights")
    identity = {
        "format": 2,
        "manifest_sha256": manifest_sha,
        "teacher_sha256": OFFICIAL_SHA,
        "revision": MODEL_REVISION,
        "taxonomy_sha256": sha(args.taxonomy),
        "class_keys": keys,
        "native_indices": slots,
        "feature_output": FEATURE,
        "dtype": "float32",
        "input": INPUT,
        "pillow": PIL.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "builder_sha256": {
            name: sha(Path(__file__).with_name(name))
            for name in (
                "expanded_kd_cache.py",
                "birdtrace_kd_cache.py",
                "birdtrace_kd_graph.py",
            )
        },
    }
    final = args.output
    final.parent.mkdir(parents=True, exist_ok=True)
    stage = final.with_name("." + final.name + ".building")
    started = time.monotonic()
    with final.with_name("." + final.name + ".lock").open("a+b") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            for s, members in splits.items():
                open_cache(
                    final, s, members, keys, manifest_sha, taxonomy_path=args.taxonomy
                )
            print(f"Verified existing cache {final}")
            return
        stage.mkdir(exist_ok=True)
        progress_file = stage / "progress.json"
        if progress_file.exists():
            progress = json.loads(progress_file.read_bytes())
            if progress["identity"] != identity:
                raise ValueError("Partial cache provenance differs")
        else:
            progress = {
                "identity": identity,
                "blocks": {s: {} for s in splits},
                "device_baseline_used_bytes": gpu_used_bytes(),
                "device_peak_used_bytes": 0,
            }
            write_json(progress_file, progress)
        blob, weight, bias = open_graph(model)
        net = session(blob)
        del blob
        train = splits["train"]
        samples = [train[i] for i in (0, len(train) // 2, -1)]
        parity = check_native_batch(
            model, net, weight, bias, rendered([decoded(r, root) for r in samples], 2)
        )
        parity["photo_ids_both_orientations"] = [r["photo_id"] for r in samples]
        del weight, bias
        with ThreadPoolExecutor(max_workers=6) as pool:
            for s, members in splits.items():
                build_split(
                    stage, s, members, root, net, slots, args.batch_size, progress, pool
                )
        files = {name: sha(stage / name) for name in sorted(expected_files())}
        write_json(
            stage / "cache.json",
            {
                "identity": identity,
                "files": files,
                "official_parity": parity,
                "photo_counts": {s: len(m) for s, m in splits.items()},
                "batch_size": args.batch_size,
                "bytes": sum((stage / n).stat().st_size for n in files),
                "elapsed_seconds_this_invocation": time.monotonic() - started,
            },
        )
        for s, members in splits.items():
            open_cache(
                stage, s, members, keys, manifest_sha, taxonomy_path=args.taxonomy
            )
        os.rename(stage, final)
        (final / "progress.json").unlink()
        print(f"Published and verified {final}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "image-root", "taxonomy", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    build(parser.parse_args())
