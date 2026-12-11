"""Score official BioCLIP 2.5 Huge on the same images and prompts as the v1 evaluation."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import open_clip
import torch
from audit_detector_crop import decode, expand, letterbox
from evaluate_bioclip_teacher import CLIP_MEAN, CLIP_STD, checked, read_holdout
from evaluate_crop_retraining import read_offline, score
from summarize_bioclip_teacher import (
    logit_summary,
    paired_summary,
    read_inputs,
    summarize_policy,
)
from torch.nn.functional import normalize
from train_baseline import prepare, write_json

MODEL = "imageomics/bioclip-2.5-vith14"
ARCH = "ViT-H-14"
REVISION = "a72708440d6ddaf1adebec0dbc383f59c279c4c1"
SHA256 = "ac2e37c2f89ef8e6b889176a9a3f418970ad9db15a218bd29e3321e95c46ae97"
POST_RELEASE = "2026-02-11"


def load_towers(path, prompts, device):
    # Encode 42 strings once, then transfer just the vision tower onto the shared GPU.
    model = open_clip.create_model(
        ARCH, pretrained=str(checked(path, SHA256)), device="cpu"
    ).eval()
    tokenize = open_clip.get_tokenizer(ARCH)
    words = [p for cls in prompts for p in cls["prompts"]]
    encoded = normalize(model.encode_text(tokenize(words)).float(), dim=-1)
    text = normalize(encoded.reshape(len(prompts), 2, -1).mean(dim=1), dim=-1)
    scale = float(model.logit_scale.exp())
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    visual = model.visual.to(device=device, dtype=dtype)
    return visual, text.to(device), scale, dtype


def statistics(rows, keys, dates, logits):
    hits = np.array([r["teacher_field"] is not None for r in rows])
    truth = np.array([keys.index(r["true_label"]) for r in rows])
    full = np.ones(len(rows), dtype=bool)
    policies = {}
    for name, view, mask in (
        ("offline", "offline", full),
        ("field_detected", "field", hits),
        ("field_strict", "field", full),
        ("offline_post_release", "offline", dates >= POST_RELEASE),
    ):
        subset = [rows[i] for i in np.flatnonzero(mask)]
        policy = summarize_policy(subset, keys, view)
        v1 = score(subset, keys, f"v1_{view}")
        policy["models"]["v1"] = {
            k: v1[k] for k in ("images", "correct", "accuracy", "macro_f1", "misses")
        }
        policy["teacher_minus"]["v1"] = paired_summary(
            subset, f"v1_{view}", f"teacher_{view}"
        )
        policy["represented_classes"] = len(set(truth[mask].tolist()))
        if name != "field_strict":
            policy["teacher_logits"] = logit_summary(logits[view][mask], truth[mask])
            errors = mask & np.array(
                [r[f"phase3_{view}"] != r["true_label"] for r in rows]
            )
            policy["teacher_logits_on_phase3_errors"] = logit_summary(
                logits[view][errors], truth[errors]
            )
        policies[name] = policy
    return policies


@torch.inference_mode()
def run(weights, v1_folder, output, device, batch_size):
    if output.exists():
        raise FileExistsError(output)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    saved, mapping, dates, baseline_logits = read_inputs(v1_folder)
    classes, reference, original, offline, lock = read_holdout()
    records = {r["photo_id"]: r for r in reference}
    prior = json.loads((v1_folder / "results.json").read_bytes())
    if (
        mapping != classes
        or prior["model"] != "imageomics/bioclip"
        or prior["manifest_sha256"] != lock["sha256"][lock["object_manifest"]]
        or [r["key"] for r in prior["prompts"]] != [c["key"] for c in classes]
    ):
        raise ValueError("Incompatible v1 comparison")
    keys = [c["key"] for c in classes]
    rows = [
        dict(r, v1_offline=r["teacher_offline"], v1_field=r["teacher_field"])
        for r in saved
    ]
    scores = {
        k: np.full((len(rows), len(keys)), np.nan, np.float32)
        for k in ("offline", "field")
    }
    clip_policy = {"scale": 255.0, "mean": CLIP_MEAN, "std": CLIP_STD}
    print(
        f"Loading {MODEL} on CPU and preparing the image tower for {device}", flush=True
    )
    visual, text, scale, dtype = load_towers(weights, prior["prompts"], device)

    def pixels(r):
        pid = r["photo_id"]
        boxes = records[pid]["v0_boxes"]
        field = None
        if boxes:
            rgb = decode(original[pid])
            field = letterbox(rgb.crop(expand(boxes[0]["xyxy"], rgb.size)))
        return read_offline(offline[pid]), field

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            dataset_views, field_views = zip(*pool.map(pixels, batch), strict=True)
            for view, images in (("offline", dataset_views), ("field", field_views)):
                valid = [i for i, image in enumerate(images) if image is not None]
                if not valid:
                    continue
                inputs = prepare(
                    torch.stack([images[i] for i in valid]), device, clip_policy
                )
                features = normalize(visual(inputs.to(dtype=dtype)).float(), dim=-1)
                values = ((features @ text.T) * scale).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite {view} scores at {start}")
                scores[view][start + np.array(valid)] = values
                for i, label in zip(valid, values.argmax(axis=1), strict=True):
                    batch[i][f"teacher_{view}"] = keys[label]
            if start // batch_size % 15 == 0 or start + len(batch) == len(rows):
                print(f"Compared {start + len(batch)}/{len(rows)}", flush=True)

    del visual
    if device.type == "cuda":
        torch.cuda.empty_cache()
    hits = np.array([r["v1_field"] is not None for r in rows])
    if not np.isfinite(scores["offline"]).all() or not np.array_equal(
        np.isfinite(scores["field"]).all(1), hits
    ):
        raise ValueError("Incomplete predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    policies = statistics(rows, keys, dates, scores)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "evaluation"
        stage.mkdir()
        write_json(stage / "predictions.json", rows)
        np.savez_compressed(
            stage / "logits.npz",
            photo_id=np.array([r["photo_id"] for r in rows]),
            classes=np.array(keys),
            detected=hits,
            **scores,
            phase3_offline=baseline_logits["phase3_offline"].astype(np.float32),
            phase3_field=baseline_logits["phase3_field"].astype(np.float32),
        )
        write_json(
            stage / "results.json",
            {
                "model": MODEL,
                "revision": REVISION,
                "weights_sha256": SHA256,
                "scale": scale,
                "architecture": ARCH,
                "prompts": prior["prompts"],
                "image_policy": prior["image_policy"],
                "phase3": prior["phase3"],
                "phase1_lock": prior["phase1_lock"],
                "manifest_sha256": prior["manifest_sha256"],
                "v1_revision": prior["revision"],
                "v1_weights_sha256": prior["weights_sha256"],
                "versions": {
                    "open_clip_torch": version("open_clip_torch"),
                    "torch": str(torch.__version__),
                },
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else str(device),
                "vision_dtype": str(dtype),
                "text_and_similarity_dtype": "torch.float32",
                "batch_size": batch_size,
                "observed_on_post_release_from": POST_RELEASE,
                "policies": policies,
            },
        )
        stage.rename(output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--v1", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args.weights, args.v1, args.output, torch.device(args.device), args.batch_size)
