"""Train the 500-photos-per-species experiment and compare both models on identical photos."""

import argparse
import hashlib
import json
import platform
import random
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_baseline import (
    BATCH_SIZE,
    FINE_TUNE_EPOCHS,
    PREPROCESS,
    PROBE_EPOCHS,
    ROOT,
    SPLITS,
    WEIGHTS,
    WEIGHTS_SHA256,
    digest,
    evaluate,
    mobilenet_v2,
    nn,
    prepare,
    read_rgb,
    torch,
    torchvision,
    write_json,
)


def check_and_cache(root, temp, manifest_bytes, class_keys):
    """Decode and verify once to a disk-backed store. Batch reads alone enter GPU memory."""
    rows = {s: [] for s in SPLITS}
    seen, photos, pins, obs = set(), set(), {}, {}
    for line in manifest_bytes.splitlines():
        row = json.loads(line)
        split, sha, group = row["split"], row["sha256"], row["group_id"]
        if split not in rows or not group or pins.setdefault(group, split) != split:
            raise ValueError(f"Unexpected split or group leakage in {sha}")
        marks = (
            (seen, sha),
            (photos, str(row["photo_id"])),
        )
        if any(key in used for used, key in marks):
            raise ValueError(f"Repeated photo: {sha}")
        if obs.setdefault(str(row["observation_id"]), group) != group:
            raise ValueError(f"Observation appears in different groups: {sha}")
        for used, key in marks:
            used.add(key)
        if class_keys[row["class_index"]] != row["training_label"] or (
            row.get("v1_split") and split != row["v1_split"]
        ):
            raise ValueError(f"Invalid class map or v1 membership: {sha}")
        if row["label_basis"] not in {"v1_visual", "v2_visual", "source_community_qc"}:
            raise ValueError(f"Missing label evidence {sha}")
        rows[split].append(row)
    images, labels, counts = {}, {}, {}

    def decode(row):
        path = (root / row["relative_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Outside the dataset root: {path}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"File hash mismatch {path}")
        return read_rgb(raw, PREPROCESS).numpy()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for split, members in rows.items():
            per = Counter(r["training_label"] for r in members)
            if set(per) != set(class_keys) or (
                split == "train" and min(per.values()) < 500
            ):
                raise ValueError(f"Insufficient per-class support in {split}: {per}")
            mmap = np.memmap(
                temp / f"{split}.uint8",
                mode="w+",
                dtype=np.uint8,
                shape=(len(members), 3, 224, 224),
            )
            for start in range(0, len(members), 128):
                batch = members[start : start + 128]
                for i, im in enumerate(pool.map(decode, batch), start):
                    mmap[i] = im
            mmap.flush()
            images[split] = torch.from_numpy(mmap)
            labels[split] = torch.tensor([r["class_index"] for r in members])
            counts[split] = {
                "images": len(members),
                "per_class_images": per,
                "groups": len({r["group_id"] for r in members}),
                "observations": len({r["observation_id"] for r in members}),
            }
            print(f"verified + cached {split}: {len(members)}", flush=True)
    return images, labels, counts, rows


@torch.no_grad()
def run_chunks(module, images, device, *, features=False, flip=False):
    module.eval()
    blocks = []
    for batch in images.split(BATCH_SIZE):
        x = prepare(batch.flip(-1) if flip else batch, device)
        y = module(x)
        if features:
            y = y.mean((2, 3))
        blocks.append(y.cpu())
    return torch.cat(blocks)


def metrics_for(logits, labels, keys):
    if len(labels) == 0:
        return None
    # Some extra-only holdouts can omit a genuinely scarce class; distinguish unseen support.
    if set(labels.tolist()) == set(range(len(keys))):
        return evaluate(logits, labels, keys)
    ranks = logits.topk(3, dim=1).indices
    return {
        "images": len(labels),
        "correct": int((ranks[:, 0] == labels).sum()),
        "accuracy": float((ranks[:, 0] == labels).float().mean()),
        "top3_accuracy": float((ranks == labels[:, None]).any(dim=1).float().mean()),
        "support": Counter(keys[i] for i in labels.tolist()),
        "macro_f1": None,
    }


def train(args, out, temp):
    start = time.monotonic()
    device = torch.device(args.device)
    random.seed(42)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    classes = json.loads((ROOT / "src/bird_data/seed.json").read_text(encoding="utf-8"))
    keys = [c["key"] for c in classes]
    manifest = args.manifest or args.root / "dataset/manifest.jsonl"
    data = manifest.read_bytes()
    images, labels, counts, records = check_and_cache(args.root, temp, data, keys)
    # Same architecture, pretrained weights, transform, optimizer schedule and selection as v1.
    torch.hub.set_dir(str(args.weights_cache.resolve()))
    state = WEIGHTS.get_state_dict(progress=False, check_hash=True)
    weight_path = args.weights_cache / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[1]
    if digest(weight_path.read_bytes()) != WEIGHTS_SHA256:
        raise ValueError("ImageNet initialization hash mismatch")
    model = mobilenet_v2(weights=None)
    model.load_state_dict(state)
    model.classifier[1] = nn.Linear(model.last_channel, len(keys))
    model.to(device)
    model.features.requires_grad_(False)
    x = torch.cat(
        [
            run_chunks(
                model.features, images["train"], device, features=True, flip=flip
            )
            for flip in (False, True)
        ]
    ).to(device)
    val_x = run_chunks(model.features, images["val"], device, features=True).to(device)
    train_y = labels["train"].to(device)
    doubled_y = train_y.repeat(2)
    loss_fn = nn.CrossEntropyLoss(
        weight=len(train_y)
        / (len(keys) * train_y.bincount(minlength=len(keys)).float())
    )
    best, best_state, best_epoch = None, None, None
    history = []

    def consider(stage, epoch, logits):
        nonlocal best, best_state, best_epoch
        scores = evaluate(logits.detach().cpu(), labels["val"], keys)
        entry = {
            "stage": stage,
            "epoch": epoch,
            **{k: scores[k] for k in ("loss", "accuracy", "macro_f1")},
        }
        history.append(entry)
        rank = (scores["macro_f1"], -scores["loss"])
        if best is None or rank > best:
            best = rank
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            best_epoch = entry
        print(json.dumps(entry), flush=True)

    opt = torch.optim.AdamW(model.classifier.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(1, PROBE_EPOCHS + 1):
        model.classifier.train()
        for indices in torch.randperm(len(x)).split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            loss_fn(model.classifier(x[indices]), doubled_y[indices]).backward()
            opt.step()
        with torch.no_grad():
            consider("linear_probe", epoch, model.classifier.eval()(val_x))
    del x, val_x
    model.load_state_dict(best_state)
    tail = model.features[-4:]
    tail.requires_grad_(True)
    opt = torch.optim.AdamW(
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
            batch = images["train"][indices]
            flip = torch.rand(len(indices)) < 0.5
            batch[flip] = batch[flip].flip(-1)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(prepare(batch, device)), train_y[indices]).backward()
            opt.step()
        consider("last_four_blocks", epoch, run_chunks(model, images["val"], device))
    model.load_state_dict(best_state)
    model.eval()
    metrics = {}
    for split in SPLITS:
        logits = run_chunks(model, images[split], device)
        metrics[split] = evaluate(logits, labels[split], keys)
        if split == "test":
            test_logits = logits
    preds = []
    for r, p in zip(records["test"], test_logits.softmax(1)):
        preds.append(
            {
                "sha256": r["sha256"],
                "group_id": r["group_id"],
                "photo_id": r["photo_id"],
                "observation_id": r["observation_id"],
                "label_basis": r["label_basis"],
                "benchmark": "frozen_v1" if r.get("v1_split") == "test" else "new_only",
                "relative_path": r["relative_path"],
                "true_label": r["training_label"],
                "top3": [
                    {"key": keys[i], "score": float(p[i])}
                    for i in p.topk(3).indices.tolist()
                ],
            }
        )
    oldinfo = json.loads((args.v1 / "model/model.json").read_text(encoding="utf-8"))
    oldfile = args.v1 / "model/model.torchscript.pt"
    if (
        digest(oldfile.read_bytes()) != oldinfo["torchscript_sha256"]
        or oldinfo["preprocessing"] != PREPROCESS
        or [c["key"] for c in oldinfo["classes"]] != keys
    ):
        raise ValueError("v1 package incompatible with paired evaluation")
    prior = torch.jit.load(str(oldfile), map_location=device).eval()
    prior_logits = run_chunks(prior, images["test"], device)
    for entry, p in zip(preds, prior_logits.softmax(1)):
        entry["v1_top3"] = [
            {"key": keys[i], "score": float(p[i])} for i in p.topk(3).indices.tolist()
        ]
    write_json(out / "test_predictions.json", preds)
    masks = {
        "all": list(range(len(records["test"]))),
        "frozen_v1": [
            i for i, r in enumerate(records["test"]) if r.get("v1_split") == "test"
        ],
        "new_only": [i for i, r in enumerate(records["test"]) if not r.get("v1_split")],
    }
    if len(masks["frozen_v1"]) != 69:
        raise ValueError("Incomplete frozen benchmark")
    paired = {}
    for name, idx in masks.items():
        y = labels["test"][idx]
        v1_correct = prior_logits[idx].argmax(1) == y
        v2_correct = test_logits[idx].argmax(1) == y
        paired[name] = {
            "v1": metrics_for(prior_logits[idx], y, keys),
            "v2": metrics_for(test_logits[idx], y, keys),
            "both_correct": int((v1_correct & v2_correct).sum()),
            "only_v1_correct": int((v1_correct & ~v2_correct).sum()),
            "only_v2_correct": int((~v1_correct & v2_correct).sum()),
            "both_incorrect": int((~v1_correct & ~v2_correct).sum()),
            "label_basis": Counter(records["test"][i]["label_basis"] for i in idx),
            "photos_sha256": digest(
                ("\n".join(records["test"][i]["sha256"] for i in idx)).encode()
            ),
        }
    write_json(out / "paired_test.json", paired)
    torch.save(best_state, out / "weights.pt")
    model = model.cpu().eval()
    example = prepare(images["val"][:3], "cpu")
    traced = torch.jit.trace(model, example[:1])
    traced.save(str(out / "model.torchscript.pt"))
    with torch.no_grad():
        torch.testing.assert_close(
            torch.jit.load(str(out / "model.torchscript.pt")).eval()(example),
            model(example),
        )
    md = digest(data)
    nc = any(
        r["photo_license"] == "cc-by-nc" for split in SPLITS for r in records[split]
    )
    write_json(
        out / "model.json",
        {
            **{
                k: oldinfo[k]
                for k in ("architecture", "task", "classes", "preprocessing", "output")
            },
            "manifest_sha256": md,
            "weights_sha256": digest((out / "weights.pt").read_bytes()),
            "torchscript_sha256": digest((out / "model.torchscript.pt").read_bytes()),
            "private_noncommercial": nc,
        },
    )
    write_json(
        out / "metrics.json",
        {
            "dataset": counts,
            "metrics": metrics,
            "selected_epoch": best_epoch,
            "validation_history": history,
            "seed": 42,
            "batch_size": BATCH_SIZE,
            "linear_probe_epochs": PROBE_EPOCHS,
            "fine_tune_epochs": FINE_TUNE_EPOCHS,
            "selection_rule": "highest validation macro-F1, then lowest cross-entropy",
            "pretrained_sha256": WEIGHTS_SHA256,
            "manifest_sha256": md,
            "training_script_sha256": digest(Path(__file__).read_bytes()),
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "private_noncommercial": nc,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "device": str(device),
                "gpu": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None,
            },
        },
    )
    print(
        json.dumps(
            {
                "selected": best_epoch,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "bird_baseline/v2")
    parser.add_argument("--manifest", type=Path, help="Manifest override; image paths remain relative to --root")
    parser.add_argument("--v1", type=Path, default=ROOT / "bird_baseline/v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--weights-cache", type=Path, default=ROOT / "workspace/torch-cache"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    args.root = args.root.resolve()
    output = args.output or args.root / "model"
    if output.exists():
        raise ValueError(f"select a new immutable package directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="birdcam-pixels-") as cache,
        tempfile.TemporaryDirectory(dir=output.parent, prefix=".fit-") as stage,
    ):
        package = Path(stage) / "model"
        package.mkdir()
        train(args, package, Path(cache))
        package.rename(output)
