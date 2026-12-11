"""Compare fine-tuning depths and layer-wise learning rates on a frozen bird dataset."""

import argparse
import json
import platform
import random
import tempfile
import time
from pathlib import Path

from train_baseline import (
    BATCH_SIZE,
    FINE_TUNE_EPOCHS,
    PREPROCESS,
    PROBE_EPOCHS,
    ROOT,
    WEIGHTS,
    WEIGHTS_SHA256,
    digest,
    evaluate,
    mobilenet_v2,
    nn,
    prepare,
    torch,
    torchvision,
    write_json,
)
from train_large_baseline import check_and_cache, run_chunks

DATA = ROOT / "bird_baseline/v2-object-centric"
MANIFEST = DATA / "supplement-v0/manifest-with-v0.jsonl"
BASELINE = DATA / "model-v0-supplement"
VARIANTS = ("partial", "partial-llrd", "full-uniform", "full-llrd")
DECAY = 0.85
SEED = 42


def read(path):
    return json.loads(path.read_bytes())


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def rank(scores):
    return (scores["macro_f1"], -scores["loss"])


def epoch_result(scores, stage, epoch):
    return {
        "stage": stage,
        "epoch": epoch,
        **{k: scores[k] for k in ("loss", "accuracy", "macro_f1")},
    }


def train_summary(logits, target, keys):
    scores = evaluate(logits, target, keys)
    return {
        name: scores[name]
        for name in ("images", "correct", "accuracy", "macro_f1", "loss")
    }


def predictions(logits, rows, keys):
    return [
        {
            "photo_id": row["photo_id"],
            "group_id": row["group_id"],
            "sha256": row["sha256"],
            "true_label": row["training_label"],
            "predicted_label": keys[index],
        }
        for row, index in zip(rows, logits.argmax(1).tolist(), strict=True)
    ]


def head_probe(model, images, labels, loss, device, keys, track_train):
    model.features.requires_grad_(False)
    x = torch.cat(
        [
            run_chunks(
                model.features, images["train"], device, features=True, flip=flip
            )
            for flip in (False, True)
        ]
    ).to(device)
    y = labels["train"].to(device).repeat(2)
    val_x = run_chunks(model.features, images["val"], device, features=True).to(device)
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=0.003, weight_decay=0.01)
    best, history = None, []
    for epoch in range(1, PROBE_EPOCHS + 1):
        model.classifier.train()
        for idx in torch.randperm(len(x)).split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            loss(model.classifier(x[idx]), y[idx]).backward()
            opt.step()
        with torch.no_grad():
            val = evaluate(model.classifier.eval()(val_x).cpu(), labels["val"], keys)
        entry = epoch_result(val, "linear_probe", epoch)
        recorded = entry.copy()
        if track_train:
            with torch.no_grad():
                unflipped = x[: len(labels["train"])]
                logits = torch.cat(
                    [
                        model.classifier(batch).cpu()
                        for batch in unflipped.split(BATCH_SIZE)
                    ]
                )
            recorded["train"] = train_summary(logits, labels["train"], keys)
        history.append(recorded)
        if best is None or rank(entry) > rank(best):
            best, state = entry, snapshot(model)
    return best, state, history


def optimizer(model, variant):
    depth = len(model.features)
    start = depth - 4 if variant.startswith("partial") else 0
    decay = DECAY if variant.endswith("llrd") else 1.0
    model.features.requires_grad_(False)
    groups, rates = [], {}
    for i in range(start, depth):
        block = model.features[i]
        block.requires_grad_(True)
        lr = 3e-5 * decay ** (depth - 1 - i)
        rates[f"features.{i}"] = lr
        groups.append({"params": block.parameters(), "lr": lr})
    groups.append({"params": model.classifier.parameters(), "lr": 3e-4})
    rates["classifier"] = 3e-4
    return torch.optim.AdamW(groups, weight_decay=0.01), rates


def train_branch(
    model, variant, probe, images, labels, loss, device, keys, track_train
):
    best, state, _ = probe
    model.load_state_dict(state)
    opt, rates = optimizer(model, variant)
    y = labels["train"].to(device)
    history = []
    for epoch in range(1, FINE_TUNE_EPOCHS + 1):
        model.features.eval()
        model.classifier.train()
        for idx in torch.randperm(len(y)).split(BATCH_SIZE):
            batch = images["train"][idx]
            flip = torch.rand(len(idx)) < 0.5
            batch[flip] = batch[flip].flip(-1)
            opt.zero_grad(set_to_none=True)
            loss(model(prepare(batch, device)), y[idx]).backward()
            opt.step()
        scores = evaluate(run_chunks(model, images["val"], device), labels["val"], keys)
        entry = epoch_result(scores, variant, epoch)
        recorded = entry.copy()
        if track_train:
            recorded["train"] = train_summary(
                run_chunks(model, images["train"], device), labels["train"], keys
            )
        history.append(recorded)
        print(json.dumps(entry), flush=True)
        if rank(entry) > rank(best):
            best, state = entry, snapshot(model)
    model.load_state_dict(state)
    return best, state, history, rates


def run(args, scratch):
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    package = read(BASELINE / "model.json")
    if package["preprocessing"] != PREPROCESS:
        raise ValueError("Baseline image preprocessing changed")
    keys = [c["key"] for c in package["classes"]]
    data = args.manifest.read_bytes()
    fingerprint = digest(data)
    reference = MANIFEST.read_bytes()
    if digest(reference) != package["manifest_sha256"]:
        raise ValueError("Baseline manifest changed")

    def holdout(body):
        return {
            (r["split"], r["photo_id"], r["sha256"], r["training_label"], r["group_id"])
            for line in body.splitlines()
            if (r := json.loads(line))["split"] != "train"
        }

    if holdout(data) != holdout(reference):
        raise ValueError("Validation or test photos differ from the frozen holdout")
    images, labels, counts, records = check_and_cache(
        args.root.resolve(), scratch, data, keys
    )
    pretrained = (
        ROOT / "workspace/torch-cache/checkpoints" / WEIGHTS.url.rsplit("/", 1)[1]
    )
    if digest(pretrained.read_bytes()) != WEIGHTS_SHA256:
        raise ValueError("Unexpected ImageNet initialization")
    model = mobilenet_v2(weights=None)
    model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    model.classifier[1] = nn.Linear(model.last_channel, len(keys))
    model.to(device)
    y = labels["train"].to(device)
    loss = nn.CrossEntropyLoss(
        weight=len(y) / (len(keys) * y.bincount(minlength=len(keys)).float())
    )
    started = time.monotonic()
    probe = head_probe(model, images, labels, loss, device, keys, args.track_train)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    elapsed = time.monotonic() - started
    shared = {
        "manifest_sha256": fingerprint,
        "dataset": counts,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "python": platform.python_version(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "pretrained_sha256": WEIGHTS_SHA256,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "probe_seconds": elapsed,
        "probe_history": probe[2],
        "selected_probe": probe[0],
        "selection_rule": "highest validation macro-F1, then lowest cross-entropy",
        "track_train": args.track_train,
        "epoch_metrics": "End-of-epoch eval mode, canonical unflipped image, unweighted cross-entropy",
        "script_sha256": digest(Path(__file__).read_bytes()),
    }
    if fingerprint == package["manifest_sha256"]:
        baseline_history = read(BASELINE / "metrics.json")["validation_history"][
            :PROBE_EPOCHS
        ]
        shared["baseline_probe_max_abs_difference"] = {
            key: max(
                abs(a[key] - b[key])
                for a, b in zip(probe[2], baseline_history, strict=True)
            )
            for key in ("loss", "accuracy", "macro_f1")
        }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "shared.json", shared)
    candidates = []
    for variant in args.variants:
        started = time.monotonic()
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        best, state, history, rates = train_branch(
            model, variant, probe, images, labels, loss, device, keys, args.track_train
        )
        logits = run_chunks(model, images["val"], device)
        val = evaluate(logits, labels["val"], keys)
        if val["macro_f1"] != best["macro_f1"]:
            raise ValueError("Selected validation metric failed replay")
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".fit-") as tmp:
            dest = Path(tmp) / variant
            dest.mkdir()
            torch.save(state, dest / "weights.pt")
            file_hash = digest((dest / "weights.pt").read_bytes())
            write_json(
                dest / "val_predictions.json", predictions(logits, records["val"], keys)
            )
            write_json(
                dest / "metrics.json",
                {
                    "variant": variant,
                    "manifest_sha256": fingerprint,
                    "selected_epoch": best,
                    "validation": val,
                    "history": history,
                    "learning_rates": rates,
                    "trainable_parameters": trainable,
                    "weights_sha256": file_hash,
                    "fine_tune_eval_seconds": time.monotonic() - started,
                },
            )
            dest.rename(args.output / variant)
        candidates.append(
            {
                "variant": variant,
                "weights": f"{variant}/weights.pt",
                "weights_sha256": file_hash,
                "validation": best,
            }
        )
    selected = max(candidates, key=lambda row: rank(row["validation"]))
    write_json(
        args.output / "selected.json",
        {**selected, "candidates": candidates, "manifest_sha256": fingerprint},
    )
    print(json.dumps(selected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "bird_baseline/experiments/phase3"
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=["full-uniform", "full-llrd", "partial-llrd"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--track-train",
        action="store_true",
        help="Score original, unflipped training images in eval mode after every epoch",
    )
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants) or any(
        (args.output / name).exists()
        for name in (*args.variants, "shared.json", "selected.json")
    ):
        parser.error("Specify distinct variants and a fresh output directory")
    with tempfile.TemporaryDirectory(prefix="bird-phase-pixels-") as tmp:
        run(args, Path(tmp))
