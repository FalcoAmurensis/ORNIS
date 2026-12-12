"""Streaming KD11001 fixed-test evaluation and repeated timed crop inference."""
import csv
import hashlib
import io
import json
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from .benchmark import summary

DATASET_SHA256 = "4ffe605ddcb2f372d36ec32803be59ab7f75a93b2df17d0bbdbb1a210dfba975"


def fixed_dataset(path, classifier):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATASET_SHA256:
        raise ValueError("Expected the archived KD11001 dataset.json for the fixed 4,451-photo test")
    meta = json.loads(raw)
    labels = [row["species_id"].removeprefix("birdcam:") for row in classifier.labels]
    if (meta["class_order"] != labels or len(labels) != 50 or len(meta["photos"]) != 4451
            or len(set(meta["benchmark_indices"])) != 256 or len(meta["benchmark_indices"]) != 256
            or classifier.manifest["source"]["weights_sha256"] != meta["weights_sha256"]):
        raise ValueError("KD11001 dataset, model weights or label order changed")
    return meta


def accuracy_metrics(labels, predictions, classes):
    table = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(table, (labels, predictions), 1)
    correct = table.diagonal()
    totals = table.sum(axis=0) + table.sum(axis=1)
    f1 = np.divide(2 * correct, totals, out=np.zeros(classes), where=totals != 0)
    return {"n": len(labels), "correct": int(correct.sum()), "top1": float(correct.sum() / len(labels)),
            "macro_f1": float(f1.mean())}


def _read(directory, photo):
    data = (directory / photo["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != photo["sha256"]:
        raise ValueError(f"Changed fixed-test image {photo['photo_id']}")
    return data


def _infer(backend, data):
    # Exclude I/O and digest validation. Include decoding and all production model stages.
    start = perf_counter()
    with Image.open(io.BytesIO(data)) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    decoded = perf_counter()
    batch = backend.preprocess(rgb)
    prepared = perf_counter()
    logits = backend.infer_logits(batch)
    inferred = perf_counter()
    predictions = backend.rank_logits(logits, 3)
    ranked = perf_counter()
    return logits[0], predictions[0]["confidence"], {
        "decode": (decoded - start) * 1000, "preprocess": (prepared - decoded) * 1000,
        "infer": (inferred - prepared) * 1000, "postprocess": (ranked - inferred) * 1000,
        "total": (ranked - start) * 1000,
    }


def evaluate(backend, dataset, output, monitor):
    meta = fixed_dataset(dataset, backend)
    photos = meta["photos"]
    classes = len(meta["class_order"])
    labels = np.array([p["label"] for p in photos], dtype=np.int32)
    logits = np.empty((len(photos), classes), np.float32)
    confidence = np.empty(len(photos), np.float64)
    monitor.phase("accuracy")
    # The archive is ~393 MB. Keep only one compressed image and the output matrix in RAM.
    for index, photo in enumerate(photos):
        logits[index], confidence[index], _ = _infer(backend, _read(dataset.parent, photo))
    predictions = logits.argmax(axis=1)
    np.savez_compressed(output / "predictions.npz", labels=labels, logits=logits, confidence=confidence,
                        photo_ids=np.array([p["photo_id"] for p in photos]))
    rounds, stages = [], {}
    order_digest = hashlib.sha256()
    with (output / "timings.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "index", "photo_id", "decode_ms", "preprocess_ms",
                         "inference_ms", "postprocess_ms", "total_ms", "top1"])
        for repeat in range(3):
            # Match the archived TX2 study's deterministic, identical order for each cell.
            indices = list(meta["benchmark_indices"])
            np.random.default_rng(120 + repeat).shuffle(indices)
            order_digest.update(np.asarray(indices, dtype="<i4").tobytes())
            monitor.phase(f"warmup_{repeat}")
            first = _read(dataset.parent, photos[indices[0]])
            for _ in range(16):
                _infer(backend, first)
            monitor.phase(f"timing_{repeat}")
            elapsed = []
            for index in indices:
                photo = photos[index]
                output_logits, _, timings = _infer(backend, _read(dataset.parent, photo))
                if output_logits.argmax() != predictions[index]:
                    raise ValueError(f"Timed Top-1 differs from accuracy pass for photo {photo['photo_id']}")
                for stage, ms in timings.items():
                    stages.setdefault(stage, []).append(ms)
                elapsed.append(timings["total"])
                writer.writerow([repeat, index, photo["photo_id"], *timings.values(), predictions[index]])
            rounds.append(summary(elapsed))
    return {**accuracy_metrics(labels, predictions, classes), "dataset_sha256": DATASET_SHA256,
            "order_sha256": order_digest.hexdigest(), "warmup_per_round": 16, "rounds": rounds,
            "timed_unique": len(indices), "batch_size": 1,
            "stages": {key: summary(values) for key, values in stages.items()},
            "images_per_s": 1000 * len(stages["total"]) / sum(stages["total"])}
