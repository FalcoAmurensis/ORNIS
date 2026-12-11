"""Extract and evaluate the frozen BirdTrace teacher on the student diagnostic cohorts."""

import argparse
import io
import json
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from birdtrace_kd_cache import (
    B0_SHA,
    CACHE_ROOT,
    INPUT,
    OFFICIAL_SHA,
    PACKAGE,
    ROOT,
    decoded,
    rendered,
    sha,
    write_json,
)
from birdtrace_kd_graph import FEATURE, NATIVE, open_graph, session
from birdtrace_kd_taxonomy import load_mapping

RUN = ROOT / "bird_baseline/experiments/b0-birdtrace-kd"
TEACHER = ROOT / "bird_baseline/experiments/birdtrace-fastvit-ma36-teacher"
BOXES = "bird_baseline/v2-object-centric/evaluation-v0-supplement/predictions.json"
DEST = RUN / "diagnostics/teacher"


def field_view(row, src, raw_dir):
    import hashlib

    from PIL import Image, ImageOps

    file = raw_dir / src["relative_path"]
    raw = file.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != src["sha256"]
        or src["sha256"] != row["sha256"]
    ):
        raise ValueError("Field source hash mismatch")
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        x0, y0, x1, y1 = row["v0_boxes"][0]["xyxy"]
        dx, dy = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
        box = (
            max(0, math.floor(x0 - dx)),
            max(0, math.floor(y0 - dy)),
            min(rgb.width, math.ceil(x1 + dx)),
            min(rgb.height, math.ceil(y1 + dy)),
        )
        return np.asarray(
            ImageOps.pad(
                rgb.crop(box),
                (384, 384),
                method=Image.Resampling.BILINEAR,
                color=tuple(INPUT["padding_rgb"]),
                centering=tuple(INPUT["centering"]),
            )
        )


def extract():
    lock = json.loads((ROOT / "bird_baseline/B0.lock.json").read_bytes())
    for name in (lock["object_manifest"], lock["raw_manifest"], BOXES):
        if sha(ROOT / name) != lock["sha256"][name]:
            raise ValueError(f"Frozen input changed: {name}")
    if sha(PACKAGE / "model.onnx") != OFFICIAL_SHA:
        raise ValueError("Teacher checkpoint changed")

    def test_index(name):
        return {
            r["photo_id"]: r
            for line in (ROOT / name).read_bytes().splitlines()
            if (r := json.loads(line))["split"] == "test"
        }

    test, original = (
        test_index(lock["object_manifest"]),
        test_index(lock["raw_manifest"]),
    )
    boxes = json.loads((ROOT / BOXES).read_bytes())
    external = json.loads(
        (RUN / "postselection/external_predictions.json").read_bytes()
    )
    ids = [r["photo_id"] for r in boxes]
    if (
        set(ids) != test.keys()
        or set(ids) != original.keys()
        or len(ids) != len(set(ids))
        or len(external) != 13
    ):
        raise ValueError("Held-out or external identity mismatch")
    for r in boxes:
        source = test[r["photo_id"]]
        if (r["offline_sha256"], r["true_label"], r["group_id"]) != (
            source["sha256"],
            source["training_label"],
            source["group_id"],
        ):
            raise ValueError("Teacher view source mismatch")
    mapping = load_mapping()
    keys = [m["key"] for m in mapping]
    slots = [m["native_index"] for m in mapping]
    sealed = np.load(TEACHER / "logits.npz", allow_pickle=False)
    if sealed["classes"].tolist() != keys or sealed["photo_id"].tolist() != ids:
        raise ValueError("Native 21-way reference order mismatch")
    graph, w, b = open_graph(PACKAGE / "model.onnx")
    net = session(graph)
    del graph, w, b
    root = (ROOT / lock["image_root"]).resolve()
    raw_dir = ROOT / "bird_baseline/v2"

    def inputs(r):
        pid = r["photo_id"]
        return decoded(test[pid], root), field_view(r, original[pid], raw_dir) if r[
            "v0_boxes"
        ] else None

    def infer(views):
        zs, fs = net.run([NATIVE, FEATURE], {"image": rendered(views, 1)})
        if not np.isfinite(zs).all() or not np.isfinite(fs).all():
            raise ValueError("Nonfinite teacher output")
        return zs[:, slots], fs

    arrays = {
        k: []
        for k in ("test_logits", "test_features", "field_logits", "field_features")
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pos in range(0, len(boxes), 8):
            views = list(pool.map(inputs, boxes[pos : pos + 8]))
            for j, k in enumerate(("test", "field")):
                batch = [v[j] for v in views if v[j] is not None]
                if batch:
                    z, f = infer(batch)
                    arrays[k + "_logits"].append(z)
                    arrays[k + "_features"].append(f)
            if pos % 400 == 0:
                print(
                    f"BirdTrace diagnostics {pos + len(views)} / {len(boxes)}",
                    flush=True,
                )
    arr = {k: np.concatenate(v) for k, v in arrays.items()}
    hits = np.array([bool(r["v0_boxes"]) for r in boxes])
    if len(ids) != 1903 or hits.sum() != 1428:
        raise ValueError("Unexpected test coverage")
    parity = {}
    for key, ref in (("test", sealed["offline"]), ("field", sealed["field"][hits])):
        x = arr[key + "_logits"]
        np.testing.assert_allclose(x, ref, rtol=1e-4, atol=5e-4)
        assert np.array_equal(x.argmax(1), ref.argmax(1))
        parity[key] = {
            "top1_matches": len(ref),
            "max_abs": float(np.abs(x - ref).max()),
        }
    ext_in = [
        decoded(
            {"relative_path": r["path"], "sha256": r["sha256"]},
            (raw_dir / "research").resolve(),
        )
        for r in external
    ]
    ext = [infer(ext_in[i : i + 8]) for i in range(0, len(ext_in), 8)]
    arr["external_logits"], arr["external_features"] = [
        np.concatenate(v) for v in zip(*ext, strict=True)
    ]
    arr.update(
        test_photo_ids=np.array(ids),
        field_photo_ids=np.array(ids)[hits],
        external_sha256=np.array([r["sha256"] for r in external]),
        test_labels=np.array([keys.index(r["true_label"]) for r in boxes]),
        field_labels=np.array([keys.index(r["true_label"]) for r in boxes])[hits],
        external_labels=np.array([keys.index(r["true_label"]) for r in external]),
        class_keys=np.array(keys),
    )
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DEST, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(tmp, **arr)
    os.replace(tmp.name, DEST / "features-and-logits.npz")
    write_json(
        DEST / "extraction.json",
        {
            "checkpoint_sha256": OFFICIAL_SHA,
            "native_logit_parity": parity,
            "model": "warden123/BirdTrace-FastViT-MA36-10K",
            "npz_sha256": sha(DEST / "features-and-logits.npz"),
            "full_cache_metadata_sha256": sha(CACHE_ROOT / "full/cache.json"),
            "external_images": len(external),
            "external_sources_sha256": sha(
                RUN / "postselection/external_predictions.json"
            ),
            "preprocessing": INPUT,
            "frozen_v0_field_box_margin_per_side": 0.20,
        },
    )
    print(parity, flush=True)


def score(device):
    import torch
    from bird_classification_metrics import classification_metrics
    from evaluate_bird_diagnostics import representation_metrics

    torch.set_num_threads(4)
    cache = CACHE_ROOT / "full"
    rec = json.loads((DEST / "extraction.json").read_bytes())
    if (
        rec["checkpoint_sha256"] != OFFICIAL_SHA
        or rec["npz_sha256"] != sha(DEST / "features-and-logits.npz")
        or rec["full_cache_metadata_sha256"] != sha(cache / "cache.json")
    ):
        raise ValueError("Teacher diagnostic identity mismatch")
    meta = json.loads((cache / "cache.json").read_bytes())
    identity = meta["identity"]
    if (
        identity["teacher_sha256"] != OFFICIAL_SHA
        or identity["manifest_sha256"] != B0_SHA
        or identity["feature_output"] != FEATURE
        or identity["input"] != INPUT
        or identity["class_keys"] != [r["key"] for r in load_mapping()]
    ):
        raise ValueError("Training reference differs from the locked teacher protocol")
    for name, checksum in meta["files"].items():
        if sha(cache / name) != checksum:
            raise ValueError("Changed training or validation cache artifact")
    train_index = json.loads((cache / "train-index.json").read_bytes())
    val_index = json.loads((cache / "val-index.json").read_bytes())
    train_ids = {r["photo_id"] for r in train_index}
    train_groups = {r["group_id"] for r in train_index}
    train_sha = {r["sha256"] for r in train_index}
    if (
        len(train_ids) != len(train_index)
        or len(train_index) != 25200
        or len(val_index) != 1907
        or not train_ids.isdisjoint(r["photo_id"] for r in val_index)
        or not train_groups.isdisjoint(r["group_id"] for r in val_index)
    ):
        raise ValueError("Train/validation cache overlap")
    # PyTorch needs a writable view; private mappings preserve the frozen cache.
    ref = np.load(cache / "train-features.npy", mmap_mode="c")[:, 0, :]
    ref_y = np.array([r["class_index"] for r in train_index])
    z_val = np.load(cache / "val-logits.npy", mmap_mode="r")[:, 0, :]
    f_val = np.load(cache / "val-features.npy", mmap_mode="c")[:, 0, :]
    keys = identity["class_keys"]
    with np.load(DEST / "features-and-logits.npz", allow_pickle=False) as a:
        heldout = json.loads((RUN / "postselection/predictions.json").read_bytes())
        if (
            a["class_keys"].tolist() != keys
            or not train_ids.isdisjoint(a["test_photo_ids"].tolist())
            or not train_groups.isdisjoint(r["group_id"] for r in heldout)
        ):
            raise ValueError("Train/test class map or identity mismatch")
        if [r["photo_id"] for r in heldout] != a["test_photo_ids"].tolist() or [
            r["photo_id"] for r in heldout if r["teacher_field"] is not None
        ] != a["field_photo_ids"].tolist():
            raise ValueError("Heldout order mismatch")
        ext = json.loads((RUN / "postselection/external_predictions.json").read_bytes())
        if (
            not train_sha.isdisjoint(a["external_sha256"].tolist())
            or not train_groups.isdisjoint(r["group_id"] for r in ext)
            or [r["sha256"] for r in ext] != a["external_sha256"].tolist()
        ):
            raise ValueError("External subset identity mismatch")
        views = {
            "val": (z_val, f_val, np.array([r["class_index"] for r in val_index])),
            "test": (a["test_logits"], a["test_features"], a["test_labels"]),
            "external": (
                a["external_logits"],
                a["external_features"],
                a["external_labels"],
            ),
            "field_detected": (
                a["field_logits"],
                a["field_features"],
                a["field_labels"],
            ),
        }
        splits = {}
        for name, (z, f, y) in views.items():
            metrics = {
                **classification_metrics(z, y),
                **representation_metrics(ref, ref_y, f, y, device=device, k=5),
            }
            metrics["worst_class_keys"] = [
                keys[i] for i in metrics["worst_class_indices"]
            ]
            splits[name] = metrics
            print(
                name,
                metrics["correct"],
                metrics["n"],
                metrics["silhouette_score"],
                metrics["knn_accuracy"],
                flush=True,
            )
    field = splits["field_detected"]
    result = {
        "models": {
            "BirdTrace": {
                "splits": splits,
                "field_strict": {
                    "n": 1903,
                    "detected": field["n"],
                    "misses": 1903 - field["n"],
                    "correct": field["correct"],
                    "accuracy": field["correct"] / 1903,
                },
            }
        },
        "class_keys": keys,
        "checkpoint_sha256": OFFICIAL_SHA,
        "full_cache_metadata_sha256": rec["full_cache_metadata_sha256"],
        "representation_reference": {
            "split": "train",
            "images": len(train_index),
            "orientation": "canonical only",
            "width": ref.shape[1],
            "device": device,
            "knn_k": 5,
        },
        "probabilities": "Softmax over the 21 original mapped logits at T=1",
        "heldout_replay": {
            "reference": (TEACHER / "logits.npz").relative_to(ROOT).as_posix(),
            "columns": "All 21 project species selected from the 10,480 native logits",
            "cohorts": rec["native_logit_parity"],
        },
        "teacher_used_in_student_selection": False,
        "feature_output": FEATURE,
        "extraction_sha256": sha(DEST / "extraction.json"),
    }
    write_json(DEST / "metrics.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", action="store_true")
    mode.add_argument("--score", action="store_true")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    if args.extract:
        extract()
    else:
        score(args.device)
