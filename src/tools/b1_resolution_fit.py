"""Bind the original CE reference and train the seven new B1 cells on train/validation."""

import math
from pathlib import Path

import b1_resolution_data as data
import b1_resolution_train as b1
import ce_backbone_kd_train as kd
import ce_backbone_train as ce
import torch
from ce_backbone_data import MANIFEST_SHA, ROSTER_SHA
from filelock import FileLock
from run_ce_backbones import INITIAL, ROOT, STUDY as ORIGINAL_STUDY, WEIGHTS
from train_baseline import evaluate
from train_birdtrace_kd import atomic_json, canonical_teacher
from train_birdtrace_kd_ft50 import atomic_torch_save
from train_phase_experiments import predictions, read

ORIGINAL_SELECTION_SHA = "de3a62601af30b40da9edb0eaa1343be2aaeb1d676f5d5a4d9f1f44cc2cea3dc"
PROBE_EPOCHS, FT_EPOCHS, PATIENCE = 24, 30, 5


def verify_selected(validation, best):
    if validation["macro_f1"] != best["macro_f1"] or not math.isclose(
        validation["loss"], best["loss"], abs_tol=2e-6, rel_tol=1e-5
    ):
        raise ValueError("B1 checkpoint does not reproduce the validation selection")


def replay_original(args, rows, keys):
    selection = ORIGINAL_STUDY / "selection-15.json"
    if ce._file_digest(selection) != ORIGINAL_SELECTION_SHA:
        raise ValueError("Original 15-cell selection changed")
    frozen = read(selection)
    if frozen["manifest_sha256"] != MANIFEST_SHA or frozen["class_order"] != keys:
        raise ValueError("Original B1 class order or manifest changed")
    selected, = (
        item for item in frozen["runs"]
        if item["backbone"] == b1.BACKBONE and item["seed"] == args.seed
    )
    run = ORIGINAL_STUDY / selected["run_dir"]
    weights, report, val = run / "weights.pt", run / "metrics.json", run / "val_predictions.json"
    if (ce._file_digest(weights), ce._file_digest(report)) != (
        selected["weights_sha256"], selected["metrics_sha256"]
    ):
        raise ValueError("Original B1 weights or report changed")
    source = read(report)
    if ce._file_digest(val) != source["val_predictions_sha256"]:
        raise ValueError("Original B1 validation predictions changed")
    device = torch.device(args.device)
    model = ce.build_model(b1.BACKBONE, len(keys), seed=args.seed).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    pixels = data.pixels_at_size(rows["val"], 224, args.scratch / "pixels")
    logits = ce._forward_in_batches(model, pixels, b1.BATCH, device, pixels=True)
    if predictions(logits, rows["val"], keys) != read(val):
        raise ValueError("Original B1 validation photo identities or predictions differ")
    scores = evaluate(logits, torch.tensor([r["class_index"] for r in rows["val"]]), keys)
    verify_selected(scores, source["selected_epoch"])
    result = {
        "status": "passed", "run_dir": run.relative_to(ROOT).as_posix(),
        "size": 224, "seed": args.seed, "arm": "KD00", "source": "archived",
        "validation_photos_replayed": len(logits), "test_photos_decoded": 0,
        "matched_predictions": len(logits), "selection_sha256": ORIGINAL_SELECTION_SHA,
        "weights_sha256": selected["weights_sha256"], "metrics_sha256": selected["metrics_sha256"],
        "val_predictions_sha256": source["val_predictions_sha256"],
        "validation_macro_f1": scores["macro_f1"], "validation_ce": scores["loss"],
    }
    args.study.mkdir(parents=True, exist_ok=True)
    atomic_json(args.study / "archive-parity.json", result)
    return result


def checkpointing_mode(args):
    if args.size != 384:
        if args.activation_checkpointing:
            raise ValueError("224px uses the archived ordinary training method")
        return False
    receipt = args.study / "smoke" / (b1.cell_id(384, "KD03", args.seed) + ".json")
    if not receipt.is_file():
        raise FileNotFoundError(f"Run smoke --size 384 --arm KD03 first: {receipt}")
    record = read(receipt)
    if (
        record.get("status") != "passed" or record["batch_size"] != 32
        or record["manifest_sha256"] != MANIFEST_SHA or record["teacher_cache_sha256"] != kd.TEACHER_CACHE_SHA
        or record["cell"] != b1.cell_id(384, "KD03", args.seed)
        or record.get("device") != args.device
        or (record["activation_checkpointing"] and not record.get("checkpoint_gradient_parity"))
    ):
        raise ValueError("384px feasibility receipt does not match the study")
    if args.activation_checkpointing and not record["activation_checkpointing"]:
        raise ValueError("Repeat smoke with --activation-checkpointing to verify this mode")
    return record["activation_checkpointing"]


def train(args, rows, keys):
    if (args.size, args.arm) == (224, "KD00"):
        return replay_original(args, rows, keys)
    mode = checkpointing_mode(args)
    cell = b1.cell_id(args.size, args.arm, args.seed)
    run = args.study / "runs" / cell
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run / ".training.lock"), timeout=0):
        return fit(args, rows, keys, cell, run, mode)


def fit(args, rows, keys, cell, run, checkpointing):
    device = torch.device(args.device)
    filename, expected = INITIAL[b1.BACKBONE]
    historical_key, identity = kd._identities(
        b1.BACKBONE, rows, WEIGHTS / filename, device, b1.BATCH
    )
    if identity["pretrained_sha256"] != expected:
        raise ValueError("Unexpected ConvNeXt-Tiny initialization")
    preprocess = data.policy(args.size)
    feature_key = historical_key if args.size == 224 else ce._digest([historical_key, preprocess])
    knobs = b1.objective(args.arm)
    recipe = {
        "cell": cell, "backbone": b1.BACKBONE, "seed": args.seed, "arm": args.arm,
        "size": args.size, "preprocess": preprocess, "coefficients": knobs,
        "batch_size": b1.BATCH, "probe_epochs": PROBE_EPOCHS, "ft_epochs": FT_EPOCHS,
        "patience": PATIENCE, "activation_checkpointing": checkpointing,
        "manifest_sha256": MANIFEST_SHA, "roster_sha256": ROSTER_SHA,
        "source_files": {
            p.name: ce._file_digest(p)
            for p in (Path(__file__), Path(b1.__file__), Path(data.__file__))
        },
    }
    fingerprint = ce._digest([recipe, feature_key, identity, keys])
    weights, val, report, checkpoint = (
        run / name for name in ("weights.pt", "val_predictions.json", "metrics.json", "resume.pt")
    )
    if report.exists():
        saved = read(report)
        if saved["fingerprint"] != fingerprint or (
            ce._file_digest(weights), ce._file_digest(val)
        ) != (saved["weights_sha256"], saved["val_predictions_sha256"]):
            raise ValueError(f"Completed B1 cell differs from the requested run: {cell}")
        return {"cell": cell, "status": saved["status"], "selected_epoch": saved["selected_epoch"]}
    state = {}
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError(f"Refusing incompatible B1 checkpoint: {checkpoint}")
    atomic_json(run / "recipe.json", dict(recipe, fingerprint=fingerprint, identity=identity))
    print(f"Verifying inputs for {cell}", flush=True)
    targets = b1.verified_targets(rows, keys)
    images = {
        s: data.pixels_at_size(rows[s], args.size, args.scratch / "pixels")
        for s in ("train", "val")
    }
    labels = {s: torch.tensor([r["class_index"] for r in rows[s]]) for s in images}
    for s, x in images.items():
        if x.dtype != torch.uint8 or x.shape != (len(labels[s]), 3, args.size, args.size):
            raise ValueError(f"Unexpected {s} pixels in {cell}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = b1.build_student(len(keys), args.seed, device, checkpointing)
    print(f"Training {cell} with logical batch {b1.BATCH}", flush=True)
    best, best_state, history, resources, reason = kd._fit(
        model, labels, images, keys, targets, knobs,
        arm=args.arm, seed=args.seed, device=device, batch_size=b1.BATCH,
        limits=((ce.PROBE, PROBE_EPOCHS), (ce.FT, FT_EPOCHS)), patience=PATIENCE,
        output=run, state=state, fingerprint=fingerprint, cache_dir=args.scratch / "features",
        feature_key=feature_key,
    )
    logits = ce._forward_in_batches(model, images["val"], b1.BATCH, device, pixels=True)
    validation = evaluate(logits, labels["val"], keys)
    verify_selected(validation, best)
    validation["teacher_agreement"] = float(
        (logits.argmax(1) == canonical_teacher(targets["val"], len(logits))).double().mean()
    )
    atomic_torch_save(weights, best_state)
    atomic_json(val, predictions(logits, rows["val"], keys))
    atomic_json(report, {
        **recipe, **identity, "status": "completed", "fingerprint": fingerprint,
        "variant": args.arm, "class_order": keys, "validation": validation,
        "selected_epoch": best, "stopped_epoch": sum(h["stage"] == ce.FT for h in history),
        "stop_reason": reason, "history": history, "resources": resources,
        "weights_sha256": ce._file_digest(weights), "val_predictions_sha256": ce._file_digest(val),
    })
    checkpoint.unlink(missing_ok=True)
    return {"status": "completed", "cell": cell, "selected_epoch": best}
