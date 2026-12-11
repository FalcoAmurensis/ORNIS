"""Run a 30-epoch cosine fine-tune on the frozen BirdCam v2 dataset."""

import argparse
import json
import platform
import random
import tempfile
import time
from pathlib import Path

from train_baseline import (
    BATCH_SIZE,
    PREPROCESS,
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

DATA = ROOT / "bird_baseline/v2"
EPOCHS = 30
LR = 1e-3
SEED = 42
EXPERIMENT = DATA / "experiments/cosine-lr1e-3-e30"


def summary(scores):
    return {
        k: scores[k]
        for k in ("images", "correct", "accuracy", "top3_accuracy", "macro_f1", "loss")
    }


def train(out, scratch):
    start = time.monotonic()
    device = torch.device("cuda")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    ref = json.loads((DATA / "model/model.json").read_text(encoding="utf-8"))
    manifest = (DATA / "dataset/manifest.jsonl").read_bytes()
    if digest(manifest) != ref["manifest_sha256"] or ref["preprocessing"] != PREPROCESS:
        raise ValueError("The v2 data or preprocessing changed")
    keys = [c["key"] for c in ref["classes"]]
    images, labels, counts, records = check_and_cache(DATA, scratch, manifest, keys)
    cache = ROOT / "workspace/torch-cache"
    torch.hub.set_dir(str(cache))
    pretrained = cache / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[1]
    if digest(pretrained.read_bytes()) != WEIGHTS_SHA256:
        raise ValueError("Incorrect ImageNet weights")
    model = mobilenet_v2(weights=None)
    model.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
    model.classifier[1] = nn.Linear(model.last_channel, len(keys))
    model.to(device)
    model.features.requires_grad_(False)
    model.features[-4:].requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=0)
    y = labels["train"].to(device)
    loss_fn = nn.CrossEntropyLoss(
        weight=len(y) / (len(keys) * y.bincount(minlength=len(keys)).float())
    )
    epochs = []
    best = None
    selected = None
    for epoch in range(1, EPOCHS + 1):
        lr = opt.param_groups[0]["lr"]
        model.features.eval()
        model.classifier.train()
        for idx in torch.randperm(len(y)).split(BATCH_SIZE):
            batch = images["train"][idx]
            flip = torch.rand(len(idx)) < 0.5
            batch[flip] = batch[flip].flip(-1)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(prepare(batch, device)), y[idx]).backward()
            opt.step()
        scheduler.step()
        val = evaluate(run_chunks(model, images["val"], device), labels["val"], keys)
        row = {"epoch": epoch, "lr": lr, "val": summary(val)}
        epochs.append(row)
        rank = (val["macro_f1"], -val["loss"])
        if best is None or rank > best:
            best = rank
            selected = epoch
        torch.save(model.state_dict(), scratch / f"epoch-{epoch}.pt")
        print(
            f"epoch {epoch:02}/{EPOCHS}: lr={lr:.8f} val_acc={val['accuracy']:.4f} val_f1={val['macro_f1']:.4f}",
            flush=True,
        )

    print(
        f"Validation selected epoch {selected}; evaluating stored checkpoints.",
        flush=True,
    )
    results = {}
    for row in epochs:
        epoch = row["epoch"]
        state = torch.load(
            scratch / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state)
        for split in ("train", "test"):
            logits = run_chunks(model, images[split], device)
            scores = evaluate(logits, labels[split], keys)
            row[split] = summary(scores)
            if epoch == selected:
                results[split] = scores
                if split == "test":
                    predictions = []
                    for record, probs in zip(
                        records["test"], logits.softmax(1), strict=True
                    ):
                        top3 = [
                            {"key": keys[i], "score": float(probs[i])}
                            for i in probs.topk(3).indices.tolist()
                        ]
                        predictions.append(
                            {
                                "photo_id": record["photo_id"],
                                "sha256": record["sha256"],
                                "group_id": record["group_id"],
                                "true_label": record["training_label"],
                                "relative_path": record["relative_path"],
                                "top3": top3,
                            }
                        )
                    write_json(out / "test_predictions.json", predictions)
        if epoch == selected:
            val = evaluate(
                run_chunks(model, images["val"], device), labels["val"], keys
            )
            if summary(val) != row["val"]:
                raise ValueError("Selected validation result is not reproducible")
            results["val"] = val
            torch.save(state, out / "weights.pt")
        if epoch % 5 == 0:
            print(f"Scored train/test {epoch}/{EPOCHS}", flush=True)
    if not all(
        row["test"]["images"] == 1903 and row["train"]["images"] == 14949
        for row in epochs
    ):
        raise ValueError("Incomplete evaluation")
    model.cpu().load_state_dict(
        torch.load(out / "weights.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    example = prepare(images["val"][:3], "cpu")
    traced = torch.jit.trace(model, example[:1])
    ts = out / "model.torchscript.pt"
    traced.save(str(ts))
    with torch.inference_mode():
        torch.testing.assert_close(
            torch.jit.load(str(ts)).eval()(example), model(example)
        )
    write_json(
        out / "model.json",
        {
            **ref,
            "weights_sha256": digest((out / "weights.pt").read_bytes()),
            "torchscript_sha256": digest(ts.read_bytes()),
        },
    )
    write_json(
        out / "metrics.json",
        {
            "selected_epoch": selected,
            "epochs": epochs,
            "metrics": results,
            "dataset": counts,
            "manifest_sha256": ref["manifest_sha256"],
            "pretrained_sha256": WEIGHTS_SHA256,
            "training_script_sha256": digest(Path(__file__).read_bytes()),
            "selection_rule": "highest validation macro-F1, then lowest unweighted validation CE",
            "test_timing": "all epoch test metrics computed after selection was complete",
            "settings": {
                "epochs": EPOCHS,
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "initial_lr": LR,
                "T_max": EPOCHS,
                "eta_min": 0,
                "lr_after_last_step": scheduler.get_last_lr()[0],
                "schedule": "CosineAnnealingLR stepped after each epoch, no restarts/warmup",
                "optimizer": "AdamW",
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "trainable": "features[-4:] plus classifier from epoch 1, BN statistics frozen",
                "trainable_parameters": sum(p.numel() for p in params),
                "initialization": "ImageNet V2 backbone + newly initialized head",
                "training_loss": "class-weighted CE",
                "eval_loss": "unweighted CE",
                "horizontal_flip_probability": 0.5,
            },
            "environment": {
                "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "python": platform.python_version(),
            },
            "elapsed_seconds": round(time.monotonic() - start, 2),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXPERIMENT)
    output = parser.parse_args().output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="birdcam-cosine-") as tmp,
        tempfile.TemporaryDirectory(dir=output.parent) as stage,
    ):
        package = Path(stage) / "model"
        package.mkdir()
        train(package, Path(tmp))
        package.rename(output)
    print(f"Published {output}", flush=True)


if __name__ == "__main__":
    main()
