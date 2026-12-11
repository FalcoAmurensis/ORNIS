"""Evaluate BirdTrace's official ONNX on the frozen BirdCam test views."""

import argparse
import io
import json
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from audit_detector_crop import DATA, decode, expand
from evaluate_bioclip_teacher import checked, read_holdout, summarize
from evaluate_crop_retraining import DERIVED
from PIL import Image, ImageOps
from train_baseline import PREPROCESS, ROOT, digest, write_json

REVISION = "134a1f8702fe439e99cf936e496777ec8464b352"
PACKAGE = ROOT / "workspace/models/birdtrace-fastvit-ma36"
REFERENCE = ROOT / "bird_baseline/experiments/bioclip-v1-teacher"
OUTPUT = ROOT / "bird_baseline/experiments/birdtrace-fastvit-ma36-teacher"
MODEL_SHA = "0f2c02591ac1e85146b8964d33a174f29ecfb52334bf42e3e3bcf91743a46e31"
CLASS_SHA = "db040636f828b4d676d2cd7754ca02a56784f58fa4108309fa039dde46394daa"


def normalize_name(name):
    return re.sub(r"[^a-z]", "", name.lower())


def class_mapping(classes, native):
    common = json.loads((DATA / "research/public_dataset_coverage.json").read_bytes())[
        "LaSBiRD"
    ]["entries"]
    mapping = []
    for cls in classes:
        key = cls["key"]
        name = common[key]["common"]
        relation = "project common name"
        if key == "japanese_tit":
            name = "Asian Tit"
            relation = "parent species of Japanese Tit in Clements 2024"
        if key == "feral_pigeon":
            relation = "Rock Pigeon species includes the project feral group"
        matches = [
            c
            for c in native
            if normalize_name(c["species_name"]) == normalize_name(name)
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one BirdTrace output for {key}: {matches}")
        record = matches[0]
        mapping.append(
            {
                **cls,
                "native_index": record["index"],
                "native_label": record["species_name"],
                "relation": relation,
            }
        )
    return mapping


def pixels(image):
    square = ImageOps.pad(
        image,
        (384, 384),
        method=Image.Resampling.BILINEAR,
        color=tuple(PREPROCESS["padding_rgb"]),
        centering=(0.5, 0.5),
    )
    return np.asarray(square).copy()


def run(output, threads, provider, session=None, runtime_version=None):
    if output.exists():
        raise FileExistsError(output)
    model = checked(PACKAGE / "model.onnx", MODEL_SHA)
    native = json.loads(checked(PACKAGE / "classes.json", CLASS_SHA).read_bytes())
    assert len(native) == 10480 and all(i == c["index"] for i, c in enumerate(native))
    classes, records, originals, offline, lock = read_holdout()
    mapping = class_mapping(classes, native)
    keys = [r["key"] for r in mapping]
    slots = np.array([r["native_index"] for r in mapping])
    native_to_key = {r["native_index"]: r["key"] for r in mapping}
    reference = json.loads((REFERENCE / "predictions.json").read_bytes())
    if len(records) != len(reference):
        raise ValueError("Reference test size mismatch")
    rows = []
    arrays = {
        name: np.full((len(records), len(keys)), np.nan, dtype=np.float32)
        for name in ("offline", "field")
    }
    for r, other in zip(records, reference, strict=True):
        if any(r[k] != other[k] for k in ("photo_id", "group_id", "true_label")):
            raise ValueError("Paired test identity mismatch")
        rows.append(
            {
                **{
                    k: other[k]
                    for k in (
                        "photo_id",
                        "group_id",
                        "true_label",
                        "phase1_offline",
                        "phase1_field",
                        "phase3_offline",
                        "phase3_field",
                        "offline_detector",
                        "detected",
                    )
                },
                "native_field": None,
                "native_correct_field": False,
                "teacher_field": None,
            }
        )

    if session is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Unavailable ONNX Runtime provider: {provider}")
        session = ort.InferenceSession(
            str(model), sess_options=opts, providers=[provider]
        )
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"ONNX Runtime fell back from {provider}")
    assert session.get_inputs()[0].shape == [1, 3, 384, 384]
    assert session.get_outputs()[0].shape == [1, 10480]

    def read_views(r):
        pid = r["photo_id"]
        crop = offline[pid]
        raw = (DERIVED / crop["relative_path"]).read_bytes()
        if digest(raw) != crop["sha256"]:
            raise ValueError(f"Offline crop SHA mismatch: {pid}")
        with Image.open(io.BytesIO(raw)) as image:
            off = pixels(ImageOps.exif_transpose(image).convert("RGB"))
        field = None
        if r["v0_boxes"]:
            rgb = decode(originals[pid])
            field = pixels(rgb.crop(expand(r["v0_boxes"][0]["xyxy"], rgb.size)))
        return off, field

    started = time.monotonic()
    same = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(rows), 32):
            batch = records[start : start + 32]
            for i, (off, field) in enumerate(pool.map(read_views, batch), start=start):
                row = rows[i]
                offline_logits = None
                for name, view in (("offline", off), ("field", field)):
                    if view is None:
                        continue
                    if name == "field" and np.array_equal(off, field):
                        # Both pipelines returned byte-for-byte identical rendered pixels.
                        assert offline_logits is not None
                        logits = offline_logits
                        same += 1
                    else:
                        tensor = (
                            np.ascontiguousarray(
                                view.transpose(2, 0, 1)[None], dtype=np.float32
                            )
                            / 255.0
                        )
                        logits = session.run(["visual_logits"], {"image": tensor})[0][0]
                    if not np.isfinite(logits).all():
                        raise ValueError(f"Non-finite logits: {row['photo_id']}")
                    if name == "offline":
                        offline_logits = logits
                    best = int(logits.argmax())
                    arrays[name][i] = logits[slots]
                    row[f"native_{name}"] = native[best]["species_name"]
                    row[f"native_correct_{name}"] = (
                        native_to_key.get(best) == row["true_label"]
                    )
                    row[f"teacher_{name}"] = keys[arrays[name][i].argmax()]
            if (start // 32) % 4 == 0 or start + len(batch) == len(rows):
                print(
                    f"BirdTrace {start + len(batch)}/{len(rows)} photos ({time.monotonic() - started:.1f}s)",
                    flush=True,
                )
    policies = summarize(rows, keys)
    native_correct = {
        name: sum(r[f"native_correct_{view}"] for r in items)
        for name, view, items in (
            ("offline", "offline", rows),
            ("field", "field", rows),
            ("detected", "field", [r for r in rows if r["detected"]]),
        )
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "evaluation"
        stage.mkdir()
        write_json(stage / "predictions.json", rows)
        np.savez_compressed(
            stage / "logits.npz",
            classes=np.array(keys),
            photo_id=np.array([r["photo_id"] for r in rows]),
            **arrays,
        )
        write_json(
            stage / "results.json",
            {
                "model": "warden123/BirdTrace-FastViT-MA36-10K",
                "revision": REVISION,
                "weights_sha256": MODEL_SHA,
                "taxonomy_sha256": CLASS_SHA,
                "native_class_count": len(native),
                "class_mapping": mapping,
                "taxonomy_reference": "https://www.birds.cornell.edu/clementschecklist/updates-and-corrections-october-2024/",
                "provider": session.get_providers(),
                "onnxruntime": runtime_version or ort.__version__,
                "threads": threads,
                "elapsed_seconds": time.monotonic() - started,
                "identical_pixel_views_reused": same,
                "image_policy": "Same frozen box or offline fallback and padding as MobileNetV2, rendered directly at 384x384 from source. ONNX input float32 RGB [0,1], embedded normalization. Field misses always incorrect.",
                "reference": REFERENCE.relative_to(ROOT).as_posix(),
                "manifest_sha256": lock["sha256"][lock["object_manifest"]],
                "policies": policies,
                "native_top1_correct": native_correct,
            },
        )
        stage.rename(output)
    print({k: p["teacher"]["correct"] for k, p in policies.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--provider", default="CPUExecutionProvider")
    args = cli.parse_args()
    run(args.output, args.threads, args.provider)
