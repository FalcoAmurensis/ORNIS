"""Matched post-selection scoring for native 224/384 ConvNeXt and native BirdTrace."""

import argparse
import hashlib
import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from bird_classification_metrics import classification_metrics
from ce_backbone_analysis import FIELD_BOXES_SHA, SLICES, _json, _read, _sha, _strict

PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENTS = PROJECT / "bird_baseline/experiments"
DEFAULT_ROOT = EXPERIMENTS / "b1-kd-resolution-factorial"
CE = EXPERIMENTS / "expansion-50-ce-backbones/evaluation"
DIAGNOSTICS = CE / "diagnostics/runs/convnext_tiny-s42"
ORIGINAL = CE / "runs/convnext_tiny-s42"
HISTORICAL = EXPERIMENTS / "expansion-50-birdtrace-kd/postselection"
MANIFEST = PROJECT / "bird_baseline/expansion-50/manifest.jsonl"
ROSTER = PROJECT / "configs/species-50.json"
EXTERNAL_ROOT = PROJECT / "bird_baseline/v2/research"
CACHE = PROJECT / "workspace/birdtrace-kd-cache/expansion-50/full"
MANIFEST_SHA = "03540ab9b01f9e2efc2c404facd33e0cd4b27add3f48e9963dba8d127599c5b7"
ROSTER_SHA = "18142ad46f41f43c6c6ba1bc0ac48bcd4ad26a58703f4859cd6653311d8763a3"
DIAGNOSTICS_SHA = "1b563ec261fd0ee5f4ca5fe5461a7a0e8a565494f5a0fb5930a9fb61f9fd0cc3"
PANELS = ("val", "test", "field_detected", "external")
STUDENTS = tuple(f"B1-{s}-KD0{k}-s42" for s in (224, 384) for k in range(4))
TEACHER_ID = "birdtrace"


def fixed_inputs():
    """The published manifest and diagnostic receipt fix the four evaluation panels."""
    from expanded_kd_cache import read_roster

    for path, expected in (
        (MANIFEST, MANIFEST_SHA),
        (ROSTER, ROSTER_SHA),
        (HISTORICAL / "field-boxes.json", FIELD_BOXES_SHA),
        (DIAGNOSTICS / "receipt.json", DIAGNOSTICS_SHA),
    ):
        if _sha(path) != expected:
            raise ValueError(f"Changed frozen evaluation input: {path}")
    keys, _slots = read_roster(ROSTER)
    rows = {k: [] for k in ("train", "val", "test")}
    with MANIFEST.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["split"]].append(row)
    boxes = _read(HISTORICAL / "field-boxes.json")
    field = []
    for row, box in zip(rows["test"], boxes, strict=True):
        if (row["photo_id"], row["source_sha256"]) != (
            box["photo_id"],
            box["source_sha256"],
        ):
            raise ValueError("Frozen field boxes differ from test photos")
        if box["crop_xyxy"] is not None:
            # The same source bytes and frozen rectangle identify this view at either size.
            field.append(
                {**row, "sha256": row["source_sha256"], "crop_xyxy": box["crop_xyxy"]}
            )
    rows["field_detected"] = field
    rows["external"] = _read(DIAGNOSTICS / "receipt.json")["binding"]["external"]
    counts = (60000, 4455, 4451, 3257, 13)
    if tuple(len(rows[k]) for k in ("train", *PANELS)) != counts:
        raise ValueError("Locked diagnostic membership changed")
    return keys, rows


def selection(root, keys):
    frozen = _read(root / "selection.json")
    entries = {r["id"]: r for r in frozen["runs"]}
    if (
        set(entries) != set(STUDENTS)
        or len(frozen["runs"]) != len(STUDENTS)
        or frozen["manifest_sha256"] != MANIFEST_SHA
        or frozen["class_order"] != keys
        or frozen["seed"] != 42
    ):
        raise ValueError(
            "Scoring requires all eight validation-selected cells on the fixed cohort"
        )
    for tag, r in entries.items():
        if tag != f"B1-{r['size']}-{r['arm']}-s{r['seed']}" or r["seed"] != 42:
            raise ValueError(f"Invalid selection identity for {tag}")
        for key in ("weights", "metrics"):
            path = (PROJECT / r[key + "_path"]).resolve()
            if not path.is_relative_to(PROJECT) or _sha(path) != r[key + "_sha256"]:
                raise ValueError(f"Selection changed: {tag} {key}")
        training = _read(PROJECT / r["metrics_path"])
        if (
            training["status"] != "completed"
            or training["weights_sha256"] != r["weights_sha256"]
            or training["class_order"] != keys
            or training["seed"] != r["seed"]
            or training["backbone"] != "convnext_tiny"
        ):
            raise ValueError(f"Checkpoint and training metadata differ: {tag}")
        if tag != STUDENTS[0] and (
            training["cell"] != tag
            or training["arm"] != r["arm"]
            or training["size"] != r["size"]
            or training["manifest_sha256"] != MANIFEST_SHA
        ):
            raise ValueError(f"Training objective, resolution or data differ: {tag}")
    return entries


def identity(rows, keys, split):
    ids = {
        "class_order": np.asarray(keys),
        "photo_id": np.asarray([str(r["photo_id"]) for r in rows]),
        "group_id": np.asarray([r["group_id"] for r in rows]),
        "input_sha256": np.asarray([r["sha256"] for r in rows]),
        "labels": np.asarray([r["class_index"] for r in rows], dtype=np.int64),
    }
    if split == "test":
        ids["crop_status"] = np.asarray([r["crop_status"] for r in rows])
    return ids


def check_identity(saved, ids, fields):
    for key in fields:
        actual = saved[key]
        if key == "photo_id":
            actual = actual.astype(str)
        if not np.array_equal(actual, ids[key]):
            raise ValueError(f"Frozen and current evaluation examples differ in {key}")


def field_or_external(row, split, size):
    from PIL import Image, ImageOps

    if split == "field_detected":
        base, relative = PROJECT, row["source_relative_path"]
    elif split == "external":
        base, relative = EXTERNAL_ROOT, row["photo_id"]
    else:
        raise ValueError(f"Unexpected raw input panel {split}")
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Image outside panel root: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed panel source: {path}")
    with Image.open(io.BytesIO(data)) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        if split == "field_detected":
            left, top, right, bottom = row["crop_xyxy"]
            if not (0 <= left < right <= rgb.width and 0 <= top < bottom <= rgb.height):
                raise ValueError(f"Invalid detector box for {row['photo_id']}")
            rgb = rgb.crop(row["crop_xyxy"])
        return np.asarray(
            ImageOps.pad(
                rgb,
                (size, size),
                method=Image.Resampling.BILINEAR,
                color=(124, 116, 104),
                centering=(0.5, 0.5),
            )
        )


def raw_batches(rows, loader, batch_size):
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in range(0, len(rows), batch_size):
            yield list(pool.map(loader, rows[i : i + batch_size]))


def strict_scores(test_rows, field_rows, field_predictions, keys):
    positions = {str(r["photo_id"]): i for i, r in enumerate(test_rows)}
    hits = [positions[str(r["photo_id"])] for r in field_rows]
    if len(set(hits)) != len(hits) or hits != sorted(hits):
        raise ValueError("Field examples must occur once in fixed test order")
    strict = np.full(len(test_rows), -1)
    strict[hits] = field_predictions
    return _strict(np.asarray([r["class_index"] for r in test_rows]), strict, keys)


def check_receipt(dest, binding, names):
    receipt = _read(dest / "receipt.json")
    if receipt["binding"] != binding or set(receipt["files"]) != set(names):
        raise ValueError(f"Published evaluation provenance differs: {dest}")
    for name, expected in receipt["files"].items():
        if _sha(dest / name) != expected:
            raise ValueError(f"Evaluation artifact changed: {dest / name}")
    return receipt


def archived_outputs(keys, rows, weight_sha):
    """Use original CE classification logits and the published diagnostic features."""
    receipt = _read(DIAGNOSTICS / "receipt.json")
    info = receipt["binding"]
    original = ORIGINAL / "predictions.npz"
    if (
        info["weights_sha256"] != weight_sha
        or info["field_boxes_sha256"] != FIELD_BOXES_SHA
        or info["manifest_sha256"] != MANIFEST_SHA
        or _sha(original) != info["ce_predictions_sha256"]
    ):
        raise ValueError("Original B1 checkpoint or prediction archive differs")
    for name, digest in receipt["files"].items():
        if _sha(DIAGNOSTICS / name) != digest:
            raise ValueError(f"Original B1 diagnostics changed: {name}")
    prior = _read(DIAGNOSTICS / "metrics.json")
    outputs = {}
    with np.load(original, allow_pickle=False) as ce:
        test_ids = identity(rows["test"], keys, "test")
        check_identity(
            ce,
            test_ids,
            ("photo_id", "group_id", "class_order", "labels", "input_sha256"),
        )
        if not np.array_equal(
            test_ids["photo_id"][ce["field_indices"]],
            identity(rows["field_detected"], keys, "field_detected")["photo_id"],
        ):
            raise ValueError("Original B1 detector hits changed")
        for split in PANELS:
            ids = identity(rows[split], keys, split)
            with np.load(DIAGNOSTICS / (split + ".npz"), allow_pickle=False) as panel:
                fields = ["photo_id", "group_id", "labels", "class_order"]
                # Legacy field NPZ identifies the preprocessed 224 tensor by its hash.
                if split != "field_detected":
                    fields.append("input_sha256")
                check_identity(panel, ids, fields)
                fname = {
                    "test": "offline_logits",
                    "field_detected": "field_logits",
                }.get(split)
                logits = ce[fname] if fname else panel["logits"]
                if not np.array_equal(logits.argmax(1), panel["logits"].argmax(1)):
                    raise ValueError(
                        f"Original CE and diagnostic decisions differ on {split}"
                    )
                outputs[split] = logits, panel["features"]
    return outputs, prior


def student_outputs(
    entry, rows, keys, cache_dir, device, batch_size, pixel_loader=None
):
    import torch
    from b1_resolution_data import pixels_at_size
    from ce_backbone_diagnostics import _forward_features
    from ce_backbone_kd_analysis import _features
    from ce_backbone_train import build_model
    from train_baseline import prepare

    size = entry["size"]
    model = build_model("convnext_tiny", len(keys))
    model.load_state_dict(
        torch.load(
            PROJECT / entry["weights_path"], map_location="cpu", weights_only=True
        )
    )
    model.to(device).eval()
    load_pixels = pixel_loader or pixels_at_size
    train = load_pixels(rows["train"], size, cache_dir)
    reference = _features(model, train, device, batch_size)
    outputs = {}
    with torch.inference_mode():
        for split in PANELS:
            if split in ("val", "test"):
                pixels = load_pixels(rows[split], size, cache_dir)
                batches = pixels.split(batch_size)
            else:
                source = raw_batches(
                    rows[split],
                    partial(field_or_external, split=split, size=size),
                    batch_size,
                )
                batches = (
                    torch.from_numpy(np.stack(a).transpose(0, 3, 1, 2).copy())
                    for a in source
                )
            logits, features = [], []
            for batch in batches:
                z, f = _forward_features(model, prepare(batch, device))
                logits.append(z)
                features.append(f)
            outputs[split] = np.concatenate(logits), np.concatenate(features)
    return outputs, reference


def validation_replay(path, rows, keys, predictions, *, require_match):
    archived = _read(path)
    if len(archived) != len(rows) or len(predictions) != len(rows):
        raise ValueError("Validation predictions have different membership")
    differences = []
    for saved, row, predicted in zip(archived, rows, predictions, strict=True):
        if (
            any(saved[k] != row[k] for k in ("photo_id", "group_id", "sha256"))
            or saved["true_label"] != row["training_label"]
            or saved["predicted_label"] not in keys
        ):
            raise ValueError(f"Frozen validation identity changed on {row['photo_id']}")
        if saved["predicted_label"] != keys[predicted]:
            differences.append(str(row["photo_id"]))
    if require_match and differences:
        raise ValueError(f"Selected validation decisions changed on {differences[:10]}")
    return {
        "n": len(rows),
        "changed": len(differences),
        "changed_photo_ids": differences,
    }


def evaluate_cell(
    root, tag, entry, rows, keys, args, *, rolling=False, pixel_loader=None
):
    from birdtrace_kd_cache import OFFICIAL_SHA

    binding = {
        "schema_version": 1,
        "id": tag,
        "weights_sha256": OFFICIAL_SHA if entry is None else entry["weights_sha256"],
        "manifest_sha256": MANIFEST_SHA,
        "field_boxes_sha256": FIELD_BOXES_SHA,
        "class_order": keys,
        "training_reference_n": len(rows["train"]),
        "external_receipt_sha256": DIAGNOSTICS_SHA,
        "device": args.device,
        "batch_size": args.batch_size,
    }
    if rolling:
        if entry is None or args.device != "cpu":
            raise ValueError("Rolling evaluation requires a completed student on CPU")
        folder = root / "evaluation/rolling" / tag
        dest = folder / "full"
        binding["individual_selection_sha256"] = _sha(folder / "selection.json")
        binding["metrics_sha256"] = entry["metrics_sha256"]
    else:
        dest = root / "evaluation/runs" / tag
        binding["selection_sha256"] = _sha(root / "selection.json")
    names = ["metrics.json", *(s + ".npz" for s in PANELS)]
    if dest.exists():
        check_receipt(dest, binding, names)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    prior = None
    replay = None
    if tag == STUDENTS[0]:
        outputs, prior = archived_outputs(keys, rows, binding["weights_sha256"])
    elif tag == TEACHER_ID:
        from b1_resolution_teacher import teacher_outputs

        outputs, reference = teacher_outputs(root, rows, keys)
    else:
        outputs, reference = student_outputs(
            entry, rows, keys, args.cache, args.device, args.batch_size, pixel_loader
        )
        metrics_path = PROJECT / entry["metrics_path"]
        val_path = metrics_path.parent / "val_predictions.json"
        if _sha(val_path) != _read(metrics_path)["val_predictions_sha256"]:
            raise ValueError(f"Validation predictions changed: {tag}")
        replay = validation_replay(
            val_path,
            rows["val"],
            keys,
            outputs["val"][0].argmax(1),
            require_match=not rolling,
        )
    if prior is None:
        from evaluate_bird_diagnostics import representation_metrics

        train_labels = np.asarray([r["class_index"] for r in rows["train"]])
    scores = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        for split in PANELS:
            logits, features = outputs[split]
            ids = identity(rows[split], keys, split)
            labels = ids["labels"]
            if (
                logits.shape != (len(labels), len(keys))
                or features.ndim != 2
                or len(features) != len(labels)
            ):
                raise ValueError(f"Incomplete native {split} outputs: {tag}")
            metrics = classification_metrics(logits, labels)
            if prior is not None:
                metrics.update(
                    {
                        k: v
                        for k, v in prior[split].items()
                        if k.startswith(("knn_", "silhouette_"))
                    }
                )
            else:
                metrics.update(
                    representation_metrics(
                        reference, train_labels, features, labels, device=args.device
                    )
                )
            scores[split] = metrics
            np.savez_compressed(
                staging / (split + ".npz"), **ids, logits=logits, features=features
            )
            if split == "test":
                crop = ids["crop_status"]
                scores["offline_crops"] = {
                    s: classification_metrics(logits[crop == s], labels[crop == s])
                    for s in SLICES
                }
        scores["field_strict"] = strict_scores(
            rows["test"],
            rows["field_detected"],
            outputs["field_detected"][0].argmax(1),
            keys,
        )
        _json(staging / "metrics.json", scores)
        _json(
            staging / "receipt.json",
            {
                "binding": binding,
                "validation_replay": replay,
                "files": {name: _sha(staging / name) for name in names},
            },
        )
        staging.rename(dest)
    print(f"{tag} Top-1 {scores['test']['correct']}/{scores['test']['n']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("teacher-extract", "evaluate"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cell", choices=(*STUDENTS, TEACHER_ID))
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Student scoring batch size"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50/pixels",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.action == "evaluate" or (args.root / "selection.json").is_file():
        from run_b1_resolution import freeze

        freeze(args.root.resolve())
    keys, rows = fixed_inputs()
    if args.action == "teacher-extract":
        from b1_resolution_teacher import extract

        extract(args.root, rows, keys)
        return
    entries = selection(args.root, keys)
    tags = (args.cell,) if args.cell else (*STUDENTS, TEACHER_ID)
    if any(tag != STUDENTS[0] for tag in tags):
        from ce_backbone_train import configure_runtime

        configure_runtime()
    from filelock import FileLock

    for tag in tags:
        folder = args.root / "evaluation/runs"
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(str(folder / (tag + ".lock"))):
            evaluate_cell(args.root, tag, entries.get(tag), rows, keys, args)
            rolling = args.root / "evaluation/rolling" / tag
            if (rolling / "metrics.json").is_file() and args.device == "cuda":
                from b1_resolution_progressive import compare_final

                compare_final(args.root, tag)


if __name__ == "__main__":
    main()
