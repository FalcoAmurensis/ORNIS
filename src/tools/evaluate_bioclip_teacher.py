"""Evaluate frozen BioCLIP v1 and two MobileNetV2 students on matched test pixels."""

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from audit_detector_crop import DATA, decode, expand, letterbox, paired
from evaluate_crop_retraining import read_offline, score, test_rows
from evaluate_phase_candidate import load_net
from torch.nn.functional import normalize
from train_baseline import ROOT, prepare, write_json

REVISION = "ce901ab3c6a913f9e9ef94ce6d27761069f4f01c"
WEIGHTS_SHA = "e380384f0c30d425d8c6c40f24471f9dd497fbdfa734a89c461a94aee95f0ef4"
PHASE3 = ROOT / "bird_baseline/experiments/phase3"
LOCK = ROOT / "bird_baseline/phase1-baseline.lock.json"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def checked(path, expected_hash):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected_hash != actual:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    return path


def class_prompts(classes):
    seed = json.loads((ROOT / "src/bird_data/seed.json").read_bytes())
    scientific = {item["key"]: item["scientific"] for item in seed}
    english = json.loads((DATA / "research/public_dataset_coverage.json").read_bytes())[
        "LaSBiRD"
    ]["entries"]
    prompts = []
    for index, cls in enumerate(classes):
        if cls["index"] != index:
            raise ValueError("Class indices out of order")
        key = cls["key"]
        # The local registry annotates the Rock Pigeon binomial with "(feral)".
        latin = scientific[key].removesuffix(" (feral)")
        common = english[key]["common"]
        names = [common, latin]
        prompts.append(
            dict(
                cls,
                common=common,
                scientific=latin,
                prompts=[f"a photo of {name}." for name in names],
            )
        )
    return prompts


def read_holdout():
    lock = json.loads(LOCK.read_bytes())
    hashes = lock["sha256"]
    package = lock["model_package"] + "/model.json"
    classes = json.loads(checked(ROOT / package, hashes[package]).read_bytes())[
        "classes"
    ]
    raw, crop = lock["raw_manifest"], lock["object_manifest"]
    original = test_rows(ROOT / raw, hashes[raw])
    offline = test_rows(ROOT / crop, hashes[crop])
    path = lock["test_predictions"]
    records = json.loads(checked(ROOT / path, hashes[path]).read_bytes())
    ids = {r["photo_id"] for r in records}
    if len(records) != len(ids) or ids != original.keys() or ids != offline.keys():
        raise ValueError("Test membership mismatch")
    for r in records:
        src, obj = original[r["photo_id"]], offline[r["photo_id"]]
        if not (
            src["sha256"] == obj["source_sha256"] == r["sha256"]
            and obj["sha256"] == r["offline_sha256"]
            and src["group_id"] == obj["group_id"] == r["group_id"]
            and src["training_label"] == obj["training_label"] == r["true_label"]
        ):
            raise ValueError(f"Changed test identity for photo {r['photo_id']}")
    return classes, records, original, offline, lock


def summarize(rows, keys):
    policies = {}
    for name, policy, items in (
        ("offline", "offline", rows),
        ("field", "field", rows),
        ("detected", "field", [r for r in rows if r["teacher_field"] is not None]),
    ):
        models = {
            model: score(items, keys, f"{model}_{policy}")
            for model in ("phase1", "phase3", "teacher")
        }
        comparisons = {}
        for model in ("phase1", "phase3"):
            pair = paired(items, f"{model}_{policy}", f"teacher_{policy}")
            both = models[model]["correct"] - pair["first_only"]
            comparisons[model] = {
                **pair,
                "both_correct": both,
                "both_wrong": len(items)
                - both
                - pair["first_only"]
                - pair["second_only"],
            }
        policies[name] = {**models, "student_vs_teacher": comparisons}
    return policies


@torch.inference_mode()
def run(weights, output, device, batch_size):
    import open_clip

    if output.exists():
        raise FileExistsError(output)
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    checked(weights, WEIGHTS_SHA)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    classes, records, originals, offline, lock = read_holdout()
    selection = json.loads((PHASE3 / "selected.json").read_bytes())
    if selection["manifest_sha256"] != lock["sha256"][lock["object_manifest"]]:
        raise ValueError("Phase 3 and Phase 1 use different manifests")
    student = load_net(
        PHASE3 / selection["weights"], selection["weights_sha256"], classes, device
    )
    # ViT-B-16 matches the official v1 open_clip_config.json. Use the trained scale.
    teacher = open_clip.create_model(
        "ViT-B-16", pretrained=str(weights), device=device
    ).eval()
    tokenize = open_clip.get_tokenizer("ViT-B-16")
    prompts = class_prompts(classes)
    tokens = tokenize([p for cls in prompts for p in cls["prompts"]]).to(device)
    text = normalize(teacher.encode_text(tokens).float(), dim=-1)
    text = normalize(text.reshape(len(classes), 2, -1).mean(dim=1), dim=-1)
    scale = teacher.logit_scale.exp().float()
    clip_policy = {"scale": 255.0, "mean": CLIP_MEAN, "std": CLIP_STD}
    keys = [c["key"] for c in classes]
    arrays = {
        key: np.full((len(records), len(keys)), np.nan, dtype=np.float32)
        for key in ("offline", "field", "phase3_offline", "phase3_field")
    }
    rows = [
        {
            "photo_id": r["photo_id"],
            "group_id": r["group_id"],
            "true_label": r["true_label"],
            "offline_detector": r["offline_detector"],
            "detected": bool(r["v0_boxes"]),
            "phase1_offline": r["retrained_offline"],
            "phase1_field": r["retrained_v0"],
            "phase3_field": None,
            "teacher_field": None,
        }
        for r in records
    ]

    def read_pixels(r):
        pid = r["photo_id"]
        field = None
        if r["v0_boxes"]:
            rgb = decode(originals[pid])
            field = letterbox(rgb.crop(expand(r["v0_boxes"][0]["xyxy"], rgb.size)))
        return read_offline(offline[pid]), field

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            offline_views, field_views = zip(*pool.map(read_pixels, batch), strict=True)
            for name, views in (("offline", offline_views), ("field", field_views)):
                available = [i for i, view in enumerate(views) if view is not None]
                if not available:
                    continue
                pixels = torch.stack([views[i] for i in available]).to(device)
                features = normalize(
                    teacher.encode_image(prepare(pixels, device, clip_policy)).float(),
                    dim=-1,
                )
                teacher_logits = (features @ text.T) * scale
                student_logits = student(prepare(pixels, device))
                indices = np.array(available) + start
                for model, logits, array in (
                    ("teacher", teacher_logits, name),
                    ("phase3", student_logits, f"phase3_{name}"),
                ):
                    if not torch.isfinite(logits).all():
                        raise ValueError(f"Non-finite {model} logits")
                    values = logits.cpu().numpy()
                    arrays[array][indices] = values
                    for index, predicted in zip(
                        indices, values.argmax(axis=1), strict=True
                    ):
                        rows[index][f"{model}_{name}"] = keys[predicted]
            if (start // batch_size) % 10 == 0 or start + len(batch) == len(rows):
                print(f"Compared {start + len(batch)}/{len(rows)} photos", flush=True)

    hits = np.array([row["detected"] for row in rows])
    if hits.sum() != lock["test"]["v0_hits_only"]["images"]:
        raise ValueError("Frozen detector hit count mismatch")
    policies = summarize(rows, keys)
    for name, locked in (
        ("offline", "offline"),
        ("field", "v0_miss_as_error"),
        ("detected", "v0_hits_only"),
    ):
        if policies[name]["phase1"]["correct"] != lock["test"][locked]["correct"]:
            raise ValueError(f"Phase 1 reference mismatch: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "evaluation"
        stage.mkdir()
        np.savez_compressed(
            stage / "logits.npz",
            photo_id=np.array([r["photo_id"] for r in rows]),
            classes=np.array(keys),
            detected=hits,
            **arrays,
        )
        write_json(stage / "predictions.json", rows)
        write_json(
            stage / "results.json",
            {
                "model": "imageomics/bioclip",
                "revision": REVISION,
                "weights_sha256": WEIGHTS_SHA,
                "scale": float(scale),
                "prompts": prompts,
                "prompt_ensemble": "Mean of L2-normalized common-name and scientific-name embeddings, then L2-normalize per class.",
                "image_policy": "Both models use the same 224 px RGB aspect-fit bilinear padded image. BioCLIP uses its own mean/std. Offline uses the saved crop or fallback original. Field uses the frozen v0 best box, expanded by 20% per side. A field miss is always incorrect.",
                "phase1_lock": LOCK.relative_to(ROOT).as_posix(),
                "phase1_predictions_sha256": lock["sha256"][lock["test_predictions"]],
                "manifest_sha256": lock["sha256"][lock["object_manifest"]],
                "phase3": {
                    key: selection[key]
                    for key in ("variant", "weights_sha256", "validation")
                },
                "versions": {
                    "open_clip_torch": version("open_clip_torch"),
                    "torch": str(torch.__version__),
                },
                "device": torch.cuda.get_device_name(torch.device(device))
                if device.startswith("cuda")
                else device,
                "precision": "float32",
                "batch_size": batch_size,
                "policies": policies,
            },
        )
        stage.rename(output)
    print(f"Saved paired evaluation in {output}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Official v1 open_clip_pytorch_model.bin",
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--batch-size", type=int, default=32)
    args = cli.parse_args()
    run(args.weights.resolve(), args.output, args.device, args.batch_size)
