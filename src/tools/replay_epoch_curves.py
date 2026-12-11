"""Replay the published BirdCam v2 training run and measure its temporary epoch checkpoints."""

import importlib.util
import json
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from train_baseline import ROOT, SPLITS, digest, torch, write_json


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_trainer(root, expected_sha):
    path = root / "research/frozen-trainer/train_large_baseline.py"
    if digest(path.read_bytes()) != expected_sha:
        raise ValueError("Frozen trainer differs from the recorded run")
    spec = importlib.util.spec_from_file_location("frozen_birdcam_v2_trainer", path)
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    return training


def replay(training, root, scratch, history):
    """Observe each validation call without modifying the frozen trainer or its random state."""
    package = scratch / "package"
    package.mkdir()
    checkpoints = []
    net = None
    make_model, evaluate = training.mobilenet_v2, training.evaluate

    def capture_model(*args, **kwargs):
        nonlocal net
        net = make_model(*args, **kwargs)
        return net

    def record_epoch(logits, labels, keys):
        metrics = evaluate(logits, labels, keys)
        # The original trainer calls evaluate on validation once per epoch. Later calls
        # produce its final metrics. The complete history and selected weights are checked below.
        if len(checkpoints) < len(history):
            entry = history[len(checkpoints)]
            checkpoint = scratch / f"{entry['stage']}-{entry['epoch']}.pt"
            torch.save(net.state_dict(), checkpoint)
            checkpoints.append(checkpoint)
        return metrics

    args = Namespace(
        root=root,
        v1=root.parent / "v1",
        device="cuda",
        weights_cache=training.ROOT / "workspace/torch-cache",
    )
    with (
        patch.object(training, "mobilenet_v2", capture_model),
        patch.object(training, "evaluate", record_epoch),
    ):
        training.train(args, package, scratch)
    if len(checkpoints) != len(history):
        raise ValueError("Incomplete checkpoint capture")
    return package, checkpoints


def verify_replay(original, package, reference):
    result = load_json(package / "metrics.json")
    for key in (
        "environment",
        "manifest_sha256",
        "pretrained_sha256",
        "training_script_sha256",
        "selected_epoch",
        "validation_history",
        "metrics",
        "dataset",
    ):
        if result[key] != reference[key]:
            raise ValueError(f"Replay differs from published run: {key}")
    old = torch.load(original / "weights.pt", map_location="cpu", weights_only=True)
    new = torch.load(package / "weights.pt", map_location="cpu", weights_only=True)
    if old.keys() != new.keys() or not all(torch.equal(old[k], new[k]) for k in old):
        raise ValueError("Selected state tensors differ")
    if load_json(package / "test_predictions.json") != load_json(
        original / "test_predictions.json"
    ):
        raise ValueError("Final test predictions differ")
    return len(old)


def measure(training, root, scratch, reference, checkpoints):
    keys = [r["key"] for r in load_json(training.ROOT / "src/bird_data/seed.json")]
    labels = {s: [] for s in SPLITS}
    for line in (root / "dataset/manifest.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        labels[row["split"]].append(row["class_index"])
    labels = {s: torch.tensor(v) for s, v in labels.items()}
    images = {
        s: torch.from_numpy(
            np.memmap(
                scratch / f"{s}.uint8",
                dtype=np.uint8,
                mode="c",
                shape=(len(labels[s]), 3, 224, 224),
            )
        )
        for s in SPLITS
    }
    model = training.mobilenet_v2(weights=None, num_classes=len(keys)).to("cuda").eval()
    features = {}
    epochs = []
    for index, (path, entry) in enumerate(
        zip(checkpoints, reference["validation_history"]), 1
    ):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        record = {
            "global_epoch": index,
            "stage": entry["stage"],
            "epoch": entry["epoch"],
        }
        for split in SPLITS:
            if entry["stage"] == "linear_probe":
                # The backbone is identical across all 24 head-only checkpoints.
                if split not in features:
                    features[split] = training.run_chunks(
                        model.features, images[split], "cuda", features=True
                    ).to("cuda")
                logits = model.classifier(features[split]).cpu()
            else:
                logits = training.run_chunks(model, images[split], "cuda")
            scored = training.evaluate(logits, labels[split], keys)
            record[split] = {
                "n": scored["images"],
                **{
                    k: scored[k]
                    for k in (
                        "correct",
                        "accuracy",
                        "loss",
                        "macro_f1",
                        "top3_accuracy",
                    )
                },
            }
        for metric in ("accuracy", "macro_f1", "loss"):
            if record["val"][metric] != entry[metric]:
                raise ValueError(f"Re-evaluated val {metric} differs at epoch {index}")
        if entry == reference["selected_epoch"]:
            for split in SPLITS:
                for metric in (
                    "correct",
                    "accuracy",
                    "loss",
                    "macro_f1",
                    "top3_accuracy",
                ):
                    if record[split][metric] != reference["metrics"][split][metric]:
                        raise ValueError(f"Published final {split} {metric} differs")
        epochs.append(record)
        print(
            f"scored {index:2d}/{len(checkpoints)}  {entry['stage']}/{entry['epoch']}",
            flush=True,
        )
    return epochs


def main():
    root = ROOT / "bird_baseline/v2"
    original = root / "model"
    reference = load_json(original / "metrics.json")
    source_sha = reference["training_script_sha256"]
    training = frozen_trainer(root, source_sha)
    config = load_json(original / "model.json")
    if digest((original / "weights.pt").read_bytes()) != config["weights_sha256"]:
        raise ValueError("Original model weights failed SHA verification")
    with tempfile.TemporaryDirectory(prefix="birdcam-epoch-replay-") as folder:
        scratch = Path(folder)
        package, checkpoints = replay(
            training, root, scratch, reference["validation_history"]
        )
        tensor_count = verify_replay(original, package, reference)
        print(
            "Exact replay validated. Computing retrospective split metrics.", flush=True
        )
        with torch.no_grad():
            epochs = measure(training, root, scratch, reference, checkpoints)
    output = root / "diagnostics/epoch_curves.json"
    output.parent.mkdir(exist_ok=True)
    temp = output.with_suffix(".tmp")
    write_json(
        temp,
        {
            "epochs": epochs,
            "selected_epoch": reference["selected_epoch"],
            "linear_probe_restart_from_epoch": max(
                (
                    r
                    for r in reference["validation_history"]
                    if r["stage"] == "linear_probe"
                ),
                key=lambda r: (r["macro_f1"], -r["loss"]),
            )["epoch"],
            "metric_definition": "Unaugmented images in eval mode, top-1 single-label accuracy and unweighted mean cross entropy.",
            "timing": "The original training and validation-only checkpoint selection finished before retrospective train/val/test scoring.",
            "manifest_sha256": reference["manifest_sha256"],
            "training_script_sha256": source_sha,
            "original_weights_sha256": config["weights_sha256"],
            "environment": reference["environment"],
            "verification": {
                "validation_epochs_exact": len(epochs),
                "selected_state_tensors_exact": tensor_count,
                "published_test_prediction_records_exact": reference["metrics"]["test"][
                    "images"
                ],
                "all_original_final_split_metrics_exact": True,
            },
        },
    )
    temp.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
