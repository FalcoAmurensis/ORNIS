"""Paired, post-selection test of v2 and crop-trained classifiers on identical inputs."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from audit_confusion import draw, select_korean_font
from audit_detector_crop import DATA, decode, expand, letterbox, paired
from experiment_bird_detect_v0 import predict_boxes
from load_bird_detect_v0 import REVISION, SHA256, load_detector
from torchvision.models import mobilenet_v2
from train_baseline import PREPROCESS, WEIGHTS, digest, prepare, read_rgb, write_json

DERIVED = DATA.parent / "v2-object-centric"
MODELS = {"original": DATA / "model", "retrained": DERIVED / "model-v0-supplement"}
OUT = DERIVED / "evaluation-v0-supplement"


def test_rows(path, expected_sha):
    raw = path.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError(f"Unexpected manifest hash: {path}")
    rows = [
        r for line in raw.splitlines() if (r := json.loads(line))["split"] == "test"
    ]
    index = {r["photo_id"]: r for r in rows}
    if len(index) != len(rows) or len(index) != 1903:
        raise ValueError("Unexpected frozen test membership")
    return index


def load_models():
    packages, nets = {}, {}
    for name, model_path in MODELS.items():
        pkg = json.loads((model_path / "model.json").read_bytes())
        if pkg["preprocessing"] != PREPROCESS:
            raise ValueError("Preprocessing mismatch")
        path = model_path / "weights.pt"
        if digest(path.read_bytes()) != pkg["weights_sha256"]:
            raise ValueError(f"Classifier hash mismatch: {name}")
        net = mobilenet_v2(weights=None, num_classes=len(pkg["classes"]))
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        packages[name] = pkg
        nets[name] = net.eval().to("cuda")
    if packages["original"]["classes"] != packages["retrained"]["classes"]:
        raise ValueError("Class-map mismatch")
    return packages, nets


def read_offline(row):
    raw = (DERIVED / row["relative_path"]).read_bytes()
    if digest(raw) != row["sha256"]:
        raise ValueError(f"Corrupt offline crop: {row['photo_id']}")
    return read_rgb(raw, PREPROCESS)


def classify(nets, inputs, keys):
    return {
        name: [keys[i] for i in net(inputs).argmax(1).tolist()]
        for name, net in nets.items()
    }


@torch.inference_mode()
def collect():
    torch.set_num_threads(2)
    classifier_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    packages, nets = load_models()
    keys = [c["key"] for c in packages["original"]["classes"]]
    original = test_rows(
        DATA / "dataset/manifest.jsonl", packages["original"]["manifest_sha256"]
    )
    offline = test_rows(
        DERIVED / "supplement-v0/manifest-with-v0.jsonl",
        packages["retrained"]["manifest_sha256"],
    )
    if original.keys() != offline.keys():
        raise ValueError("Frozen test sets differ")
    detector = load_detector()
    center = WEIGHTS.transforms()
    rows = list(original.values())
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            derived = [offline[r["photo_id"]] for r in batch]
            for r, d in zip(batch, derived, strict=True):
                if d["source_sha256"] != r["sha256"] or any(
                    d[k] != r[k]
                    for k in (
                        "group_id",
                        "observation_id",
                        "class_index",
                        "training_label",
                    )
                ):
                    raise ValueError(f"Changed test identity: {r['photo_id']}")
            images = list(pool.map(decode, batch))
            # Reproduce the published detector and each trainer's native CUDA
            # evaluation settings independently, including their batch shapes.
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(False)
            boxes = []
            for offset in range(0, len(images), 16):
                boxes.extend(predict_boxes(detector, images[offset : offset + 16]))
            torch.backends.cudnn.allow_tf32 = classifier_tf32
            torch.use_deterministic_algorithms(True)
            full = prepare(torch.stack([letterbox(im) for im in images]), "cuda")
            crops = prepare(torch.stack(list(pool.map(read_offline, derived))), "cuda")
            runtime = torch.stack(
                [
                    prepare(
                        letterbox(im.crop(expand(hits[0]["xyxy"], im.size))).unsqueeze(
                            0
                        ),
                        "cpu",
                    )[0]
                    if hits
                    else center(im)
                    for im, hits in zip(images, boxes, strict=True)
                ]
            ).to("cuda")
            predictions = {
                policy: classify(nets, inputs, keys)
                for policy, inputs in (
                    ("full", full),
                    ("offline", crops),
                    ("v0_or_center", runtime),
                )
            }
            for i, (r, d, hits) in enumerate(zip(batch, derived, boxes, strict=True)):
                record = {
                    "photo_id": r["photo_id"],
                    "sha256": r["sha256"],
                    "group_id": r["group_id"],
                    "true_label": r["training_label"],
                    "offline_detector": d["detector"],
                    "offline_sha256": d["sha256"],
                    "v0_boxes": hits,
                }
                for policy, by_model in predictions.items():
                    for name, guesses in by_model.items():
                        record[f"{name}_{policy}"] = guesses[i]
                for name in nets:
                    record[f"{name}_v0"] = (
                        record[f"{name}_v0_or_center"] if hits else None
                    )
                records.append(record)
            if (start + len(batch)) % 320 == 0:
                print(f"Compared {len(records)} test photos", flush=True)
    return packages, records


def score(rows, keys, field):
    index = {k: i for i, k in enumerate(keys)}
    counts = np.zeros((len(keys), len(keys) + 1), dtype=int)
    for r in rows:
        counts[index[r["true_label"]], index.get(r[field], len(keys))] += 1
    support = counts.sum(axis=1)
    tp = np.diag(counts)
    predicted = counts.sum(axis=0)[:-1]
    f1 = np.divide(
        2 * tp,
        support + predicted,
        out=np.zeros(len(keys)),
        where=support + predicted > 0,
    )
    return {
        "images": len(rows),
        "correct": int(tp.sum()),
        "accuracy": float(tp.sum() / len(rows)),
        "macro_f1": float(f1.mean()),
        "misses": int(counts[:, -1].sum()),
        "confusion": counts.tolist(),
        "per_class": {
            k: {"correct": int(tp[i]), "support": int(support[i]), "f1": float(f1[i])}
            for i, k in enumerate(keys)
        },
    }


def publish_frame_default():
    package = MODELS["retrained"]
    cfg = json.loads((package / "model.json").read_bytes())
    evaluated = json.loads((OUT / "metrics.json").read_bytes())
    weights_sha = digest((package / "weights.pt").read_bytes())
    script_sha = digest((package / "model.torchscript.pt").read_bytes())
    if (
        weights_sha != cfg["weights_sha256"]
        or weights_sha != evaluated["weights_sha256"]["retrained"]
        or script_sha != cfg["torchscript_sha256"]
        or evaluated["manifest_sha256"]["retrained"] != cfg["manifest_sha256"]
        or evaluated["detector"]["sha256"] != SHA256
        or evaluated["reference_top1_agreements"]["retrained"] != 1903
    ):
        raise ValueError("Published evaluation does not match this model package")
    policy = {
        "default_detector": "bird-detect-v0",
        "torchscript_sha256": script_sha,
        "detector_sha256": SHA256,
    }
    with tempfile.TemporaryDirectory(dir=package) as folder:
        path = Path(folder) / "frame-pipeline.json"
        write_json(path, policy)
        path.replace(package / path.name)


def main():
    packages, records = collect()
    classes = packages["original"]["classes"]
    keys = [c["key"] for c in classes]
    results = {}
    checks = {}
    for name, policy in (("original", "full"), ("retrained", "offline")):
        own = json.loads((MODELS[name] / "test_predictions.json").read_bytes())
        known = {r["photo_id"]: r["top3"][0]["key"] for r in own}
        changes = [
            r["photo_id"]
            for r in records
            if known[r["photo_id"]] != r[f"{name}_{policy}"]
        ]
        if changes:
            raise ValueError(f"Reference predictions changed: {name}, {changes}")
        checks[name] = len(known)
    for name, policy, rows in (
        ("full", "full", records),
        ("offline", "offline", records),
        ("v0_miss_as_error", "v0", records),
        ("v0_hits_only", "v0", [r for r in records if r["v0_boxes"]]),
        ("v0_or_center", "v0_or_center", records),
    ):
        old, new = [f"{n}_{policy}" for n in MODELS]
        left = score(rows, keys, old)
        right = score(rows, keys, new)
        pair = paired(rows, old, new)
        pair["both_correct"] = left["correct"] - pair["first_only"]
        pair["both_wrong"] = (
            len(rows) - pair["both_correct"] - pair["first_only"] - pair["second_only"]
        )
        results[name] = {"original": left, "retrained": right, "paired": pair}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "predictions.json", records)
    write_json(
        OUT / "metrics.json",
        {
            "policies": results,
            "reference_top1_agreements": checks,
            "classes": classes,
            "detector": {
                "model": "synthet/bird-detect-v0/bird_detect_v0.pt",
                "sha256": SHA256,
                "revision": REVISION,
                "score": 0.50,
                "iou": 0.70,
                "imgsz": 640,
                "rect": False,
                "margin_per_side": 0.20,
                "batch": 16,
            },
            "weights_sha256": {n: p["weights_sha256"] for n, p in packages.items()},
            "manifest_sha256": {n: p["manifest_sha256"] for n, p in packages.items()},
        },
    )
    plot_confusions(classes, results)
    publish_frame_default()
    print(
        json.dumps(
            {m: {n: r[n]["correct"] for n in MODELS} for m, r in results.items()}
        )
    )


def plot_confusions(classes, results):
    select_korean_font()
    labels = [c["ko"] for c in classes]
    for name, title in (
        ("original", "기존 분류기"),
        ("retrained", "크롭 재학습 분류기"),
    ):
        draw(
            np.array(results["offline"][name]["confusion"])[:, : len(labels)],
            labels,
            f"동일한 오프라인 입력 · {title}",
            OUT / f"confusion-offline-{name}.png",
        )
        draw(
            np.array(results["v0_miss_as_error"][name]["confusion"]),
            labels,
            f"bird-detect-v0 + {title}",
            OUT / f"confusion-v0-{name}.png",
            include_misses=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    if parser.parse_args().plot_only:
        saved = json.loads((OUT / "metrics.json").read_bytes())
        plot_confusions(saved["classes"], saved["policies"])
    else:
        main()
