"""Evaluate BirdTrace on exactly the offline and deployment test views of the selected students."""

import argparse
import fcntl
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bird_classification_metrics import classification_metrics
from birdtrace_kd_cache import (
    INPUT,
    NATIVE,
    OFFICIAL_SHA,
    PACKAGE,
    check_native_batch,
    decoded,
    open_graph,
    rendered,
    session,
    sha,
    write_json,
)
from expanded_kd_cache import read_roster
from PIL import Image, ImageOps


def field_pixels(root, row, box):
    path = (root / row["source_relative_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Source outside the dataset root: {path}")
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != row["source_sha256"]:
        raise ValueError(f"Changed field input: {path}")
    with Image.open(io.BytesIO(source)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    left, top, right, bottom = box
    if not (0 <= left < right <= rgb.width and 0 <= top < bottom <= rgb.height):
        raise ValueError(f"Invalid field crop for {row['photo_id']}")
    return np.asarray(
        ImageOps.pad(
            rgb.crop(box),
            tuple(INPUT["resolution"]),
            method=Image.Resampling.BILINEAR,
            color=tuple(INPUT["padding_rgb"]),
        )
    )


def evaluate(args):
    root = args.image_root.resolve()
    run = args.experiment
    results = run / "postselection"
    metrics = json.loads((results / "metrics.json").read_bytes())
    selection = json.loads((run / "selected.json").read_bytes())
    classes, slots = read_roster(args.taxonomy)
    manifest_sha = sha(args.manifest)
    if (
        metrics["manifest_sha256"] != manifest_sha
        or selection["manifest_sha256"] != manifest_sha
        or metrics["run_fingerprint"] != selection["run_fingerprint"]
        or metrics["class_order"] != classes
    ):
        raise ValueError("Published student selection differs from requested test data")
    boxes = results / "field-boxes.json"
    field_sha = sha(boxes)
    if (
        field_sha != metrics["field_detector"]["boxes_sha256"]
        or sha(PACKAGE / "model.onnx") != OFFICIAL_SHA
    ):
        raise ValueError("Field boxes or teacher weights do not match")
    provenance = {
        "manifest_sha256": manifest_sha,
        "taxonomy_sha256": sha(args.taxonomy),
        "teacher_sha256": OFFICIAL_SHA,
        "class_order": classes,
        "field_boxes_sha256": field_sha,
        "run_fingerprint": selection["run_fingerprint"],
    }
    out = results / "teacher-test.json"
    arrays = results / "teacher-test-logits.npz"
    if out.is_file():
        previous = json.loads(out.read_bytes())
        if any(previous[k] != v for k, v in provenance.items()) or previous[
            "logits_sha256"
        ] != sha(arrays):
            raise ValueError(
                "Existing teacher test evidence differs from this selection"
            )
        print(f"Verified existing teacher test {out}")
        return
    rows = [
        r
        for line in args.manifest.read_bytes().splitlines()
        if (r := json.loads(line))["split"] == "test"
    ]
    detections = json.loads(boxes.read_bytes())
    if [(r["photo_id"], r["source_sha256"]) for r in rows] != [
        (r["photo_id"], r["source_sha256"]) for r in detections
    ]:
        raise ValueError("Deployment detector and test rows differ")
    field_ids = [i for i, b in enumerate(detections) if b["crop_xyxy"] is not None]
    if len(field_ids) != metrics["field_detector"]["detected"]:
        raise ValueError("Deployment detection count differs")
    started = time.monotonic()
    model = PACKAGE / "model.onnx"
    blob, weight, bias = open_graph(model)
    teacher = session(blob)
    del blob
    parity = check_native_batch(
        model,
        teacher,
        weight,
        bias,
        rendered([decoded(rows[i], root) for i in (0, len(rows) // 2, -1)], 1),
    )
    del weight, bias

    with ThreadPoolExecutor(max_workers=6) as pool:

        def infer(indices, load):
            batches = []
            for start in range(0, len(indices), 8):
                rgb = list(pool.map(load, indices[start : start + 8]))
                (native,) = teacher.run([NATIVE], {"image": rendered(rgb, 1)})
                batches.append(native[:, slots])
            return (
                np.concatenate(batches)
                if batches
                else np.empty((0, len(slots)), dtype=np.float32)
            )

        offline = infer(range(len(rows)), lambda i: decoded(rows[i], root))
        field = infer(
            field_ids, lambda i: field_pixels(root, rows[i], detections[i]["crop_xyxy"])
        )
    labels = np.array([r["class_index"] for r in rows])
    cascade = np.array([r["crop_status"] != "no_detection" for r in rows])
    test_scores = {}
    for name, logits, y in (
        ("test", offline, labels),
        ("cascade_detected", offline[cascade], labels[cascade]),
        ("fallback", offline[~cascade], labels[~cascade]),
        ("field_detected", field, labels[field_ids]),
    ):
        if len(y):
            test_scores[name] = classification_metrics(logits, y)
        else:
            test_scores[name] = {"n": 0, "correct": 0, "accuracy": None}
    hits = test_scores["field_detected"]["correct"]
    test_scores["field_strict"] = {
        "n": len(rows),
        "correct": hits,
        "accuracy": hits / len(rows),
    }
    tmp = arrays.with_suffix(".new")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            photo_id=[r["photo_id"] for r in rows],
            class_order=classes,
            labels=labels,
            test_logits=offline,
            cascade_detected=cascade,
            field_indices=field_ids,
            field_logits=field,
        )
    tmp.replace(arrays)
    write_json(
        out,
        {
            **provenance,
            **test_scores,
            "official_parity": parity,
            "logits_sha256": sha(arrays),
            "teacher_input": INPUT,
            "elapsed_seconds": time.monotonic() - started,
        },
    )
    print(
        f"Teacher fixed test {test_scores['test']['correct']}/{len(rows)}, operational detections {hits}/{len(field_ids)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("experiment", "manifest", "taxonomy"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with (args.experiment / "postselection/.teacher-test.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(args)
