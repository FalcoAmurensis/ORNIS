"""Restore pinned inputs and audit the two historical 384px reference models."""

import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from advanced_kd_bundle import (
    MANIFEST_SHA,
    ROSTER_SHA,
    restore,
    safe_relative,
    training_files,
)
from birdcam_factorial_registry import MANIFEST, ROOT, file_sha, read_json, write_json


def unpack_outer(path, folder, pin):
    index = read_json(pin)
    allowed = {s["name"]: (s["size"], s["sha256"]) for s in index["shards"]}
    allowed["index.json"] = (pin.stat().st_size, file_sha(pin))
    with tarfile.open(path, "r|gz") as tar:
        for item in tar:
            rel = safe_relative(item.name)
            if item.isdir() and rel.parts == (folder.name,):
                continue
            if len(rel.parts) != 2 or rel.parts[0] != folder.name or not item.isfile():
                raise ValueError(f"Unexpected input bundle entry {rel}")
            size, sha = allowed.pop(rel.name)
            if size != item.size:
                raise ValueError(f"Invalid size for {rel}")
            target = folder / rel.name
            if target.exists() and file_sha(target) == sha:
                continue
            out = tempfile.NamedTemporaryFile(dir=folder, delete=False)
            tmp = Path(out.name)
            try:
                with out:
                    with tar.extractfile(item) as src:
                        shutil.copyfileobj(src, out, 4 << 20)
                if file_sha(tmp) != sha:
                    raise ValueError(f"Corrupt {rel}")
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
    if allowed:
        raise ValueError("Incomplete input archive")


def prepare_inputs(volume, pins):
    for name in ("advanced-kd-50-inputs", "advanced-kd-50-supplement"):
        folder = volume / "import" / name
        pin = pins / (name + ".json")
        folder.mkdir(parents=True, exist_ok=True)
        if name.endswith("inputs") and MANIFEST.exists():
            # Previously unpacked volume. A partial extraction is repaired from its shards.
            try:
                for path, expected in training_files():
                    if file_sha(path) != expected:
                        raise ValueError(f"Input hash mismatch: {path}")
                continue
            except FileNotFoundError:
                pass
        archive = folder.with_suffix(".tar.gz")
        if archive.exists():
            required = ["index.json", *(s["name"] for s in read_json(pin)["shards"])]
            if not all((folder / child).is_file() for child in required):
                unpack_outer(archive, folder, pin)
        restore(str(folder), file_sha(pin), ROOT)


def require_equal(actual, expected, field):
    if actual != expected:
        raise ValueError(f"Incompatible {field}")


def audit_reference(mask, selection, rows, keys, study, scratch, device):
    import advanced_kd_train as train
    import b1_resolution_data as data
    import b1_resolution_train as b1
    import ce_backbone_kd_train as kd
    import ce_backbone_train as ce
    import torch
    from advanced_kd_report import verify_validation
    from birdtrace_kd_loss import kd_terms
    from run_ce_backbones import INITIAL, WEIGHTS
    from train_baseline import evaluate
    from train_phase_experiments import predictions

    arm = "KD00" if mask == "ce" else "KD01"
    folder = (
        ROOT
        / "bird_baseline/experiments/b1-kd-resolution-factorial/runs"
        / f"B1-384-{arm}-s42"
    )
    recipe, metrics = (read_json(folder / f) for f in ("recipe.json", "metrics.json"))
    _, identity = kd._identities(
        b1.BACKBONE, rows, WEIGHTS / INITIAL[b1.BACKBONE][0], device, b1.BATCH
    )
    for field, value in identity.items():
        if field == "runtime":
            for key in value.keys() - {"device"}:
                require_equal(metrics[field][key], value[key], key)
        else:
            require_equal(metrics[field], value, field)
        require_equal(recipe["identity"][field], metrics[field], field)
    knobs = b1.objective(arm)
    controls = {
        "backbone": b1.BACKBONE,
        "cell": folder.name,
        "seed": 42,
        "arm": arm,
        "size": 384,
        "preprocess": data.policy(384),
        "coefficients": knobs,
        "batch_size": 32,
        "probe_epochs": 24,
        "ft_epochs": 30,
        "patience": 5,
        "activation_checkpointing": True,
        "manifest_sha256": MANIFEST_SHA,
        "roster_sha256": ROSTER_SHA,
    }
    for field, value in controls.items():
        require_equal(recipe[field], value, field)
        require_equal(metrics[field], value, field)
    for name in (
        "b1_resolution_fit.py",
        "b1_resolution_train.py",
        "b1_resolution_data.py",
    ):
        require_equal(
            recipe["source_files"][name], file_sha(Path(__file__).with_name(name)), name
        )
    require_equal(metrics["status"], "completed", "status")
    require_equal(metrics["class_order"], keys, "class order")
    require_equal(file_sha(folder / "weights.pt"), metrics["weights_sha256"], "weights")
    # Both trainers use the same pixel reader, update schedule, optimizer and evaluation functions.
    # Exercise the historical and current objective, including its gradient, on identical logits.
    x = torch.linspace(-2, 3, 150, device=device).reshape(3, 50).requires_grad_()
    teacher = x.detach().flip((1,))
    y = torch.tensor([0, 23, 49], device=device)
    loss = torch.nn.CrossEntropyLoss()
    old = kd_terms(x, x, y, teacher, teacher, loss, **knobs)[0]
    obj = train.FactorialLoss(train.recipe(selection, mask, 42)).to(device)
    new = obj(x, x, y, teacher, teacher, loss)[0]
    torch.testing.assert_close(old, new)
    torch.testing.assert_close(
        torch.autograd.grad(old, x)[0], torch.autograd.grad(new, x)[0]
    )
    # Replay the selected weights on the complete frozen validation panel with the new evaluator.
    model = b1.build_student(len(keys), 42, device, False)
    model.load_state_dict(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    )
    pixels = data.pixels_at_size(rows["val"], 384, scratch / "pixels")
    logits = ce._forward_in_batches(model.eval(), pixels, 32, device, pixels=True)
    labels = torch.tensor([r["class_index"] for r in rows["val"]])
    score = evaluate(logits, labels, keys)
    train.b1_fit.verify_selected(score, metrics["selected_epoch"])
    pred = predictions(logits, rows["val"], keys)
    verify_validation(metrics, pred, keys)
    names = ("true_label", "predicted_label", "photo_id", "group_id", "sha256")
    old_pred = folder / "val_predictions.json"
    if old_pred.exists():
        require_equal(
            file_sha(old_pred), metrics["val_predictions_sha256"], "prediction digest"
        )
        historical = read_json(old_pred)
        require_equal(len(historical), len(pred), "validation membership")
        if any(any(a[k] != b[k] for k in names) for a, b in zip(historical, pred)):
            raise ValueError("Validation membership or classifications changed")
    run = study / "references" / f"{mask}-s42"
    run.mkdir(parents=True, exist_ok=True)
    for name in ("weights.pt", "metrics.json", "recipe.json"):
        shutil.copyfile(folder / name, run / name)
    if old_pred.exists():
        shutil.copyfile(old_pred, run / old_pred.name)
    else:
        write_json(run / old_pred.name, pred)
    return {
        "origin": "reused",
        "source": folder.name,
        "weights_sha256": metrics["weights_sha256"],
        "validation_predictions_sha256": file_sha(run / old_pred.name),
        "checks": [
            "split and training identity",
            "optimizer and epoch selection",
            "precision",
            "loss and gradient parity",
            "full validation replay",
        ],
    }
