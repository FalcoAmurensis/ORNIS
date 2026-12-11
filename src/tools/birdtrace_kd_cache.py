"""Build and verify B0's train/validation BirdTrace targets; read them by image and flip."""

import argparse
import ctypes
import hashlib
import io
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from birdtrace_kd_graph import (
    FEATURE,
    NATIVE,
    WIDTH,
    check_native_batch,
    open_graph,
    session,
)
from birdtrace_kd_taxonomy import ARTIFACT, MODEL_REVISION, load_mapping

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "workspace/models/birdtrace-fastvit-ma36"
OFFICIAL_SHA = "0f2c02591ac1e85146b8964d33a174f29ecfb52334bf42e3e3bcf91743a46e31"
B0_SHA = "e41e821b75849780f2fc7e9844eea0d26f093a5f9eae9de4416e222f83778240"
INDEX_FIELDS = ("photo_id", "sha256", "group_id", "class_index", "training_label")
CACHE_ROOT = ROOT / "workspace/birdtrace-kd-cache"
INPUT = {
    "resolution": [384, 384],
    "orientation": "EXIF transpose",
    "color": "RGB",
    "resize": "PIL.ImageOps.pad",
    "resampling": "BILINEAR",
    "centering": [0.5, 0.5],
    "padding_rgb": [124, 116, 104],
    "pixel_scale": "uint8 / 255 in float32",
    "flip": "reverse padded image width after rendering",
    "normalization": "embedded in official ONNX",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, path)


def select_rows(rows, split, smoke=False):
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported cache split: {split}")
    eligible = [r for r in rows if r["split"] == split]
    if not smoke:
        return eligible
    selected = []
    counts = Counter()
    for row in eligible:
        k = row["class_index"]
        if counts[k] < (4 if split == "train" else 2):
            selected.append(row)
            counts[k] += 1
    return selected


def index_rows(rows):
    return [{k: r[k] for k in INDEX_FIELDS} for r in rows]


def expected_files():
    return {
        f"{s}-{ending}"
        for s in ("train", "val")
        for ending in ("index.json", "logits.npy", "features.npy")
    }


class SplitCache:
    def __init__(self, logits, features):
        self.logits, self.features = logits, features

    def gather(self, indices_cpu, flips_cpu):
        import torch

        ids, flips = np.asarray(indices_cpu), np.asarray(flips_cpu)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or flips.dtype.kind != "b":
            raise ValueError("Expected 1D integer indices and boolean flip flags")
        if flips.ndim == 0:
            flips = np.full(ids.shape, bool(flips), dtype=bool)
        if (
            flips.shape != ids.shape
            or np.any(ids < 0)
            or np.any(ids >= len(self.logits))
        ):
            raise IndexError("Cache sample indices or flips are out of range")
        if self.logits.shape[1] == 1 and flips.any():
            raise ValueError("Validation cache has only canonical views")
        orient = flips.astype(np.intp, copy=False)
        return torch.from_numpy(self.logits[ids, orient]), torch.from_numpy(
            self.features[ids, orient]
        )


def open_cache(path, split, records, class_keys, manifest_sha256):
    """Open verified, ordered targets for one split, without importing teacher inference libraries."""
    path = Path(path)
    if split not in ("train", "val"):
        raise ValueError("Only train and validation have KD targets")
    meta = json.loads((path / "cache.json").read_bytes())
    identity = meta["identity"]
    if (
        identity["manifest_sha256"] != manifest_sha256
        or manifest_sha256 != B0_SHA
        or identity["class_keys"] != list(class_keys)
        or identity["teacher_sha256"] != OFFICIAL_SHA
        or identity["taxonomy_sha256"] != sha(ARTIFACT)
        or identity["input"] != INPUT
        or identity["feature_output"] != FEATURE
        or identity["format"] != 1
        or identity["native_indices"] != [r["native_index"] for r in load_mapping()]
        or set(meta["files"]) != expected_files()
    ):
        raise ValueError(
            "Incompatible cache manifest, class map, teacher or input policy"
        )
    for name, expected in meta["files"].items():
        if name.startswith(split + "-") and sha(path / name) != expected:
            raise ValueError(f"Corrupt cache artifact: {name}")
    members = json.loads((path / f"{split}-index.json").read_bytes())
    if members != index_rows(records):
        raise ValueError(f"{split} cache identity/order mismatch")
    arrays = [
        np.load(path / f"{split}-{k}.npy", mmap_mode="r", allow_pickle=False)
        for k in ("logits", "features")
    ]
    for a, width in zip(arrays, (len(class_keys), WIDTH), strict=True):
        if (
            a.shape != (len(members), 2 if split == "train" else 1, width)
            or a.dtype != np.float32
        ):
            raise ValueError("Cache dimensions or dtype mismatch")
    return SplitCache(*arrays)


def decoded(row, root):
    from PIL import Image, ImageOps

    path = (root / row["relative_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image outside B0 root")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"B0 source hash mismatch: {path}")
    with Image.open(io.BytesIO(data)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(
            ImageOps.pad(
                rgb,
                (384, 384),
                method=Image.Resampling.BILINEAR,
                color=tuple(INPUT["padding_rgb"]),
                centering=tuple(INPUT["centering"]),
            )
        )


def rendered(images, orientations):
    batch = np.stack(images)
    if orientations == 2:
        batch = np.stack([batch, batch[:, :, ::-1, :]], axis=1).reshape(-1, 384, 384, 3)
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0


def gpu_used_bytes():
    lib = ctypes.CDLL("libcudart.so.13")
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    code = lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    if code:
        raise RuntimeError(f"cudaMemGetInfo failed: {code}")
    return total.value - free.value


def block_hash(logits, features):
    h = hashlib.sha256()
    for array in (logits, features):
        h.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return h.hexdigest()


def build_split(stage, split, members, root, net, slots, batch_size, progress, pool):
    orientations = 2 if split == "train" else 1
    receipt = progress["blocks"][split]
    path = stage / f"{split}-index.json"
    if not path.exists():
        write_json(path, index_rows(members))
    elif json.loads(path.read_bytes()) != index_rows(members):
        raise ValueError("Partial cache row identity changed")

    arrays = []
    for name, dim in (("logits", len(slots)), ("features", WIDTH)):
        p = stage / f"{split}-{name}.npy"
        shape = (len(members), orientations, dim)
        mode = "r+" if p.exists() else "w+"
        a = np.lib.format.open_memmap(p, mode=mode, dtype=np.float32, shape=shape)
        if a.shape != shape or a.dtype != np.float32:
            raise ValueError(f"Partial cache dimension mismatch {p}")
        arrays.append(a)
    logits, features = arrays

    block_size = 256
    for start in range(0, len(members), block_size):
        end = min(start + block_size, len(members))
        key = str(start)
        if key in receipt:
            if block_hash(logits[start:end], features[start:end]) != receipt[key]:
                raise ValueError("Previously completed cache block failed verification")
            continue
        for lo in range(start, end, batch_size // orientations):
            hi = min(lo + batch_size // orientations, end)
            pixels = rendered(
                list(pool.map(lambda r: decoded(r, root), members[lo:hi])), orientations
            )
            native, feat = net.run([NATIVE, FEATURE], {"image": pixels})
            if not np.isfinite(native).all() or not np.isfinite(feat).all():
                raise ValueError("Nonfinite BirdTrace output")
            logits[lo:hi] = native[:, slots].reshape(hi - lo, orientations, len(slots))
            features[lo:hi] = feat.reshape(hi - lo, orientations, WIDTH)
            progress["device_peak_used_bytes"] = max(
                progress["device_peak_used_bytes"], gpu_used_bytes()
            )
        for a in arrays:
            a.flush()
        receipt[key] = block_hash(logits[start:end], features[start:end])
        write_json(stage / "progress.json", progress)
        if end == len(members) or start % 1024 == 0:
            print(f"BirdTrace {split} targets {end}/{len(members)} photos", flush=True)


def build(root_out, smoke, batch_size):
    import fcntl

    import onnx
    import onnxruntime as ort
    import PIL

    if batch_size < 2:
        raise ValueError("Batch size must accommodate both train orientations")
    if PIL.__version__ != "12.2.0":
        raise ValueError("Use Pillow 12.2.0 to match B0's image renderer")
    start = time.monotonic()
    lock = json.loads((ROOT / "bird_baseline/B0.lock.json").read_bytes())
    manifest = ROOT / lock["object_manifest"]
    data = manifest.read_bytes()
    if (
        hashlib.sha256(data).hexdigest() != B0_SHA
        or lock["sha256"][lock["object_manifest"]] != B0_SHA
    ):
        raise ValueError("Frozen B0 manifest changed")
    model = PACKAGE / "model.onnx"
    if sha(model) != OFFICIAL_SHA:
        raise ValueError("Changed BirdTrace graph")
    mapping = load_mapping()
    keys = [r["key"] for r in mapping]
    slots = [r["native_index"] for r in mapping]
    root = (ROOT / lock["image_root"]).resolve()
    rows = [json.loads(line) for line in data.splitlines()]
    splits = {s: select_rows(rows, s, smoke) for s in ("train", "val")}
    if [len(r) for r in splits.values()] != ([84, 42] if smoke else [25200, 1907]):
        raise ValueError("B0 split coverage mismatch")
    for members in splits.values():
        if len({r["photo_id"] for r in members}) != len(members) or any(
            keys[r["class_index"]] != r["training_label"] for r in members
        ):
            raise ValueError("B0 IDs or labels changed")
    identity = {
        "format": 1,
        "manifest_sha256": B0_SHA,
        "teacher_sha256": OFFICIAL_SHA,
        "revision": MODEL_REVISION,
        "taxonomy_sha256": sha(ARTIFACT),
        "class_keys": keys,
        "native_indices": slots,
        "feature_output": FEATURE,
        "dtype": "float32",
        "input": INPUT,
        "smoke": smoke,
        "pillow": PIL.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "graph_script_sha256": sha(Path(__file__).with_name("birdtrace_kd_graph.py")),
        "cache_script_sha256": sha(Path(__file__)),
    }
    run = "smoke" if smoke else "full"
    root_out.mkdir(parents=True, exist_ok=True)
    final = root_out / run
    with (root_out / f".{run}.lock").open("a+b") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            if json.loads((final / "cache.json").read_bytes())["identity"] != identity:
                raise ValueError("Existing published cache has different provenance")
            for s, members in splits.items():
                open_cache(final, s, members, keys, B0_SHA)
            print(f"Verified existing cache {final}", flush=True)
            return
        stage = root_out / f".{run}.building"
        stage.mkdir(exist_ok=True)
        progress_file = stage / "progress.json"
        if progress_file.exists():
            progress = json.loads(progress_file.read_bytes())
            if progress["identity"] != identity:
                raise ValueError("Partial cache has different provenance")
        else:
            progress = {
                "identity": identity,
                "blocks": {"train": {}, "val": {}},
                "device_baseline_used_bytes": gpu_used_bytes(),
                "device_peak_used_bytes": 0,
            }
            write_json(progress_file, progress)
        blob, weight, bias = open_graph(model)
        net = session(blob)
        del blob
        probes = [
            splits["train"][i]
            for i in (0, len(splits["train"]) // 2, len(splits["train"]) - 1)
        ]
        pixels = rendered([decoded(r, root) for r in probes], 2)
        parity = check_native_batch(model, net, weight, bias, pixels)
        parity["photo_ids_both_orientations"] = [r["photo_id"] for r in probes]
        del weight, bias
        with ThreadPoolExecutor(max_workers=4) as pool:
            for s, members in splits.items():
                build_split(
                    stage, s, members, root, net, slots, batch_size, progress, pool
                )
        files = {name: sha(stage / name) for name in sorted(expected_files())}
        meta = {
            "identity": identity,
            "files": files,
            "official_parity": parity,
            "batch_size": batch_size,
            "elapsed_seconds_this_invocation": time.monotonic() - start,
            "bytes": sum((stage / n).stat().st_size for n in files),
            "device_baseline_used_bytes": progress["device_baseline_used_bytes"],
            "device_peak_used_bytes": progress["device_peak_used_bytes"],
            "vram_measurement": "device-wide cudaMemGetInfo, sampled after each inference batch; includes other processes",
        }
        write_json(stage / "cache.json", meta)
        for s, members in splits.items():
            open_cache(stage, s, members, keys, B0_SHA)
        stage.rename(final)
        (final / "progress.json").unlink()
        print(
            json.dumps(
                {k: v for k, v in meta.items() if k not in ("identity", "files")}
            ),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-root", type=Path, default=CACHE_ROOT)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Maximum number of rendered views per ONNX call",
    )
    args = cli.parse_args()
    build(args.output_root, args.smoke, args.batch_size)
