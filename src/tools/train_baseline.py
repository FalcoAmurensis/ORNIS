"""Train the BirdCam species-only baseline, or classify a photograph with its package."""

import argparse
import hashlib
import io
import json
import os
import platform
import random
import sys
import tempfile
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torchvision.transforms.functional import normalize, pil_to_tensor

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
WEIGHTS = MobileNet_V2_Weights.IMAGENET1K_V2
WEIGHTS_SHA256 = "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"
PREPROCESS = {
    "size": 224,
    "resize": "fit_inside_and_center_pad",
    "resampling": "bilinear",
    "exif_orientation": True,
    "color": "RGB",
    "padding_rgb": [124, 116, 104],
    "layout": "NCHW",
    "scale": 255.0,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
BATCH_SIZE = 32
PROBE_EPOCHS = 24
FINE_TUNE_EPOCHS = 8


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def classification_tensor(rgb, policy):
    square = ImageOps.pad(
        rgb,
        (policy["size"], policy["size"]),
        method=Image.Resampling.BILINEAR,
        color=tuple(policy["padding_rgb"]),
        centering=(0.5, 0.5),
    )
    return pil_to_tensor(square)


def read_rgb(data, policy):
    with Image.open(io.BytesIO(data)) as image:
        return classification_tensor(
            ImageOps.exif_transpose(image).convert("RGB"), policy
        )


def prepare(images, device, policy=PREPROCESS):
    return normalize(
        images.to(device=device, dtype=torch.float32) / policy["scale"],
        policy["mean"],
        policy["std"],
    )


def load_data(manifest_bytes, root, classes):
    labels = {entry["key"]: i for i, entry in enumerate(classes)}
    records = {split: [] for split in SPLITS}
    images = {split: [] for split in SPLITS}
    groups, seen_hashes = {}, set()
    for line in manifest_bytes.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        split, group, sha = row["split"], row["group_id"], row["sha256"]
        if split not in records or row["training_label"] not in labels:
            raise ValueError(f"Unexpected split or species for {sha}")
        if row.get("review_status", "approved") != "approved":
            raise ValueError(f"Unapproved photograph: {sha}")
        if "class_index" in row and row["class_index"] != labels[row["training_label"]]:
            raise ValueError(f"Unexpected class index for {sha}")
        if not group or groups.setdefault(group, split) != split or sha in seen_hashes:
            raise ValueError(f"Repeated asset or group crosses splits: {sha} / {group}")
        seen_hashes.add(sha)
        path = (root / row["relative_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Image outside root: {path}")
        data = path.read_bytes()
        if digest(data) != sha:
            raise ValueError(f"Image hash mismatch: {path}")
        images[split].append(read_rgb(data, PREPROCESS))
        records[split].append(row)
    tensors, targets, counts = {}, {}, {}
    for split, rows in records.items():
        each = Counter(r["training_label"] for r in rows)
        if set(each) != set(labels):
            raise ValueError(
                f"{split} misses species: {sorted(set(labels) - set(each))}"
            )
        counts[split] = {
            "images": len(rows),
            "groups": len({r["group_id"] for r in rows}),
            "per_class_images": dict(sorted(each.items())),
            "per_class_groups": {
                key: len({r["group_id"] for r in rows if r["training_label"] == key})
                for key in labels
            },
        }
        tensors[split] = torch.stack(images[split])
        targets[split] = torch.tensor([labels[r["training_label"]] for r in rows])
    return tensors, targets, records, counts


@torch.no_grad()
def scores(model, pixels, device):
    model.eval()
    return torch.cat(
        [model(prepare(batch, device)).cpu() for batch in pixels.split(BATCH_SIZE)]
    )


def evaluate(logits, target, keys):
    n = len(keys)
    top = logits.topk(min(3, n), dim=1).indices
    confusion = torch.bincount(target * n + top[:, 0], minlength=n * n).reshape(n, n)
    per_class = {}
    for i, key in enumerate(keys):
        tp = int(confusion[i, i])
        support, predicted = int(confusion[i].sum()), int(confusion[:, i].sum())
        per_class[key] = {
            "support": support,
            "correct": tp,
            "precision": tp / max(1, predicted),
            "recall": tp / support,
            "f1": 2 * tp / max(1, support + predicted),
        }
    return {
        "images": len(target),
        "correct": int((top[:, 0] == target).sum()),
        "accuracy": (top[:, 0] == target).float().mean().item(),
        "top3_accuracy": (top == target[:, None]).any(dim=1).float().mean().item(),
        "macro_f1": sum(r["f1"] for r in per_class.values()) / n,
        "loss": nn.functional.cross_entropy(logits, target).item(),
        "per_class": per_class,
        "confusion_true_rows_predicted_columns": confusion.tolist(),
    }


def train(args, out):
    started = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    classes = json.loads((ROOT / "src/bird_data/seed.json").read_text(encoding="utf-8"))
    keys = [s["key"] for s in classes]
    manifest = args.manifest.read_bytes()
    pixels, targets, records, counts = load_data(
        manifest, args.image_root.resolve(), classes
    )
    torch.hub.set_dir(str(args.weights_cache.resolve()))
    state = WEIGHTS.get_state_dict(progress=False, check_hash=True)
    weights_file = args.weights_cache / "checkpoints" / WEIGHTS.url.split("/")[-1]
    if digest(weights_file.read_bytes()) != WEIGHTS_SHA256:
        raise ValueError("ImageNet weights failed full SHA-256 check")
    model = mobilenet_v2(weights=None)
    model.load_state_dict(state)
    model.classifier[1] = nn.Linear(model.last_channel, len(keys))
    model.to(device)
    model.features.requires_grad_(False)
    model.eval()
    # Cache both orientations for the linear probe. Frozen batch norm also avoids tiny-batch drift.
    with torch.no_grad():
        probe_x = torch.cat(
            [
                model.features(
                    prepare(batch.flip(-1) if flipped else batch, device)
                ).mean((2, 3))
                for flipped in (False, True)
                for batch in pixels["train"].split(BATCH_SIZE)
            ]
        )
        val_x = torch.cat(
            [
                model.features(prepare(batch, device)).mean((2, 3))
                for batch in pixels["val"].split(BATCH_SIZE)
            ]
        )
    train_y = targets["train"].to(device)
    class_weights = len(train_y) / (
        len(keys) * train_y.bincount(minlength=len(keys)).float()
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    best_rank = None
    best_state = None
    selected = None
    history = []

    def consider(stage, epoch, val_scores):
        nonlocal best_rank, best_state, selected
        report = evaluate(val_scores.detach().cpu(), targets["val"], keys)
        rank = (report["macro_f1"], -report["loss"])
        history.append(
            {
                "stage": stage,
                "epoch": epoch,
                **{k: report[k] for k in ("loss", "accuracy", "macro_f1")},
            }
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            selected = history[-1]

    head_opt = torch.optim.AdamW(
        model.classifier.parameters(), lr=0.003, weight_decay=0.01
    )
    probe_y = train_y.repeat(2)
    for epoch in range(1, PROBE_EPOCHS + 1):
        model.classifier.train()
        for indices in torch.randperm(len(probe_y)).split(BATCH_SIZE):
            head_opt.zero_grad(set_to_none=True)
            loss_fn(model.classifier(probe_x[indices]), probe_y[indices]).backward()
            head_opt.step()
        with torch.no_grad():
            consider("linear_probe", epoch, model.classifier.eval()(val_x))

    model.load_state_dict(best_state)
    tail = model.features[-4:]
    tail.requires_grad_(True)
    fine_opt = torch.optim.AdamW(
        [
            {"params": tail.parameters(), "lr": 3e-5},
            {"params": model.classifier.parameters(), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    for epoch in range(1, FINE_TUNE_EPOCHS + 1):
        model.features.eval()
        model.classifier.train()
        for indices in torch.randperm(len(train_y)).split(BATCH_SIZE):
            batch = pixels["train"][indices]
            flip = torch.rand(len(indices)) < 0.5
            batch[flip] = batch[flip].flip(-1)
            fine_opt.zero_grad(set_to_none=True)
            loss_fn(model(prepare(batch, device)), train_y[indices]).backward()
            fine_opt.step()
        consider("last_four_blocks", epoch, scores(model, pixels["val"], device))

    model.load_state_dict(best_state)
    model.eval()
    metrics = {}
    for split in SPLITS:
        logits = scores(model, pixels[split], device)
        metrics[split] = evaluate(logits, targets[split], keys)
        if split == "test":
            predictions = []
            for row, probability in zip(records[split], logits.softmax(dim=1)):
                pred = probability.topk(3).indices.tolist()
                predictions.append(
                    {
                        "sha256": row["sha256"],
                        "group_id": row["group_id"],
                        "relative_path": row["relative_path"],
                        "true_label": row["training_label"],
                        "top3": [
                            {"key": keys[i], "score": float(probability[i])}
                            for i in pred
                        ],
                    }
                )
            write_json(out / "test_predictions.json", predictions)
    torch.save(best_state, out / "weights.pt")
    model = model.cpu().eval()
    traced = torch.jit.trace(model, prepare(pixels["val"][:1], "cpu"))
    traced.save(str(out / "model.torchscript.pt"))
    reopened = torch.jit.load(str(out / "model.torchscript.pt")).eval()
    example = prepare(pixels["val"][:3], "cpu")
    with torch.no_grad():
        torch.testing.assert_close(reopened(example), model(example))
    write_json(
        out / "model.json",
        {
            "architecture": "torchvision.mobilenet_v2",
            "task": "closed_set_species_only",
            "classes": [
                {"index": i, "key": r["key"], "ko": r["ko"]}
                for i, r in enumerate(classes)
            ],
            "preprocessing": PREPROCESS,
            "output": "logits",
            "manifest_sha256": digest(manifest),
            "weights_sha256": digest((out / "weights.pt").read_bytes()),
            "torchscript_sha256": digest((out / "model.torchscript.pt").read_bytes()),
        },
    )
    write_json(
        out / "metrics.json",
        {
            "dataset": counts,
            "elapsed_seconds_through_torchscript_check": round(
                time.monotonic() - started, 3
            ),
            "metrics": metrics,
            "selected_epoch": selected,
            "validation_history": history,
            "selection_rule": "maximum validation macro-F1, then minimum validation cross-entropy",
            "seed": args.seed,
            "batch_size": BATCH_SIZE,
            "pretraining": {
                "id": "MobileNet_V2_Weights.IMAGENET1K_V2",
                "url": WEIGHTS.url,
                "sha256": WEIGHTS_SHA256,
            },
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "loss": "inverse-frequency weighted cross-entropy",
            "linear_probe": {
                "epochs": PROBE_EPOCHS,
                "lr": 0.003,
                "augmentation": "original and horizontal flip",
            },
            "fine_tune": {
                "epochs": FINE_TUNE_EPOCHS,
                "backbone_lr": 3e-5,
                "head_lr": 3e-4,
                "flip_probability": 0.5,
                "batch_norm": "running statistics frozen",
            },
            "manifest_sha256": digest(manifest),
            "training_script_sha256": digest(Path(__file__).read_bytes()),
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else str(device),
            },
        },
    )
    print(
        json.dumps(
            {
                "selected": selected,
                "test": {
                    k: metrics["test"][k]
                    for k in (
                        "images",
                        "correct",
                        "accuracy",
                        "macro_f1",
                        "top3_accuracy",
                    )
                },
            }
        )
    )


class FramePredictor:
    """Load a species package once and reuse it for successive PIL image frames."""

    def __init__(self, package, detector=None, device="cpu"):
        package = Path(package)
        cfg = json.loads((package / "model.json").read_text(encoding="utf-8"))
        model_file = package / "model.torchscript.pt"
        if digest(model_file.read_bytes()) != cfg["torchscript_sha256"]:
            raise ValueError("TorchScript hash differs from the package metadata")
        pipeline = None
        if detector is None:
            sidecar = package / "frame-pipeline.json"
            if sidecar.exists():
                pipeline = json.loads(sidecar.read_bytes())
                if pipeline["torchscript_sha256"] != cfg["torchscript_sha256"]:
                    raise ValueError("Frame pipeline and classifier hashes differ")
                detector = pipeline["default_detector"]
            else:
                detector = "raw"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("frame prediction supports cpu or cuda devices")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.classifier = torch.jit.load(
            str(model_file), map_location=self.device
        ).eval()
        self.classes = cfg["classes"]
        self.policy = cfg["preprocessing"]
        self.detector = None
        if detector == "bird-detect-v0":
            if __package__:
                from .load_bird_detect_v0 import SHA256, load_detector
            else:
                from load_bird_detect_v0 import SHA256, load_detector

            if pipeline is not None and pipeline["detector_sha256"] != SHA256:
                raise ValueError("Frame pipeline and bird-detect-v0 hashes differ")
            self.detector = load_detector()
        elif detector != "raw":
            raise ValueError(f"Unknown detector: {detector}")

    def species_scores(self, images, topk):
        pixels = torch.stack([classification_tensor(im, self.policy) for im in images])
        x = prepare(pixels, self.device, self.policy)
        scores = self.classifier(x).softmax(dim=1)
        values, indices = scores.topk(topk, dim=1)
        return [
            [{**self.classes[i], "score": v} for i, v in zip(ids, vals, strict=True)]
            for ids, vals in zip(indices.tolist(), values.tolist(), strict=True)
        ]

    @torch.inference_mode()
    def predict_frame(self, frame, topk=3):
        if not 1 <= topk <= len(self.classes):
            raise ValueError("top-k must fit the model's class count")
        rgb = ImageOps.exif_transpose(frame).convert("RGB")
        if self.detector is None:
            return self.species_scores([rgb], topk)[0]
        from bird_data.bird_detect_v0 import expanded_box, infer_boxes

        detector_device = (
            str(self.device.index) if self.device.type == "cuda" else "cpu"
        )
        (hits,) = infer_boxes(self.detector, [rgb], detector_device)
        boxes = [
            {**hit, "crop_xyxy": expanded_box(hit["xyxy"], rgb.size)} for hit in hits
        ]
        for start in range(0, len(boxes), BATCH_SIZE):
            group = boxes[start : start + BATCH_SIZE]
            scores = self.species_scores(
                [rgb.crop(b["crop_xyxy"]) for b in group], topk
            )
            for box, species in zip(group, scores, strict=True):
                box["species"] = species
        return {
            "detector": "bird-detect-v0",
            "image_size": list(rgb.size),
            "detections": boxes,
        }


def predict(package, image, topk, *, detector=None, device="cpu"):
    predictor = FramePredictor(package, detector, device)
    with Image.open(image) as frame:
        return predictor.predict_frame(frame, topk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--manifest", type=Path, required=True)
    fit.add_argument("--image-root", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument(
        "--weights-cache", type=Path, default=ROOT / "workspace/torch-cache"
    )
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    infer = commands.add_parser("predict")
    infer.add_argument("package", type=Path)
    infer.add_argument("image", type=Path)
    infer.add_argument("--top-k", type=int, default=3)
    infer.add_argument(
        "--detector",
        choices=("raw", "bird-detect-v0"),
        help="Override the package's default frame detector",
    )
    infer.add_argument(
        "--device", default="cpu", help="cpu, cuda or cuda:N (default: cpu)"
    )
    args = parser.parse_args()
    if args.command == "predict":
        with redirect_stdout(sys.stderr):
            result = predict(
                args.package,
                args.image,
                args.top_k,
                detector=args.detector,
                device=args.device,
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(
            f"Choose a new immutable model destination: {args.output}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".training-", dir=args.output.parent
    ) as stage:
        package = Path(stage) / "package"
        package.mkdir()
        train(args, package)
        package.rename(args.output)


if __name__ == "__main__":
    main()
