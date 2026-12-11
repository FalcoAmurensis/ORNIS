"""Post-selection evaluation of the registered CE backbones on the locked 50-species test."""

import hashlib
import io
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from bird_classification_metrics import classification_metrics

BACKBONES = ("mobilenet_v2", "efficientnet_b0", "efficientnet_b2", "convnext_tiny")
LABELS = ("MobileNetV2", "EfficientNet-B0", "EfficientNet-B2", "ConvNeXt-Tiny")
EXTENDED_BACKBONES = (*BACKBONES[:3], "efficientnet_b3", BACKBONES[-1])
DISPLAY = dict(zip(BACKBONES, LABELS, strict=True), efficientnet_b3="EfficientNet-B3")
SEEDS = (42, 43, 44)
SLICES = ("detected_single", "detected_multiple", "no_detection")
DRAW_SEED = 42
SCHEMA = 1
FIELD_BOXES_SHA = "71963b92d43048be05ecd4c2aa37c12c2affc24fd84bb4d1aa4995a4353809d9"


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
        try:
            temp.write(data)
        except BaseException:
            temp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def _json(path, value):
    _atomic(
        path,
        (
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode(),
    )


def _read(path):
    return json.loads(path.read_bytes())


def _check_inputs(study, manifest, frozen):
    extended = (study / "study-15.json").exists() or frozen.get(
        "study_file"
    ) == "study-15.json"
    backbones = EXTENDED_BACKBONES if extended else BACKBONES
    entries = frozen["runs"]
    cells = {(r["backbone"], r["seed"]): r for r in entries}
    expected = {(name, seed) for name in backbones for seed in SEEDS}
    if set(cells) != expected or len(entries) != len(expected):
        raise ValueError(
            f"Test access requires one frozen validation selection for each of the {len(expected)} cells"
        )
    study_file, selection_file = (
        ("study-15.json", "selection-15.json")
        if extended
        else ("study.json", "selection.json")
    )
    if (
        frozen.get("study_file", study_file) != study_file
        or frozen.get("selection_file", selection_file) != selection_file
        or frozen != _read(study / selection_file)
        or _sha(study / study_file) != frozen["study_sha256"]
    ):
        raise ValueError(
            "The recorded validation selection or study definition changed"
        )
    original_sha = _sha(study / "study.json") if extended else frozen["study_sha256"]
    if extended:
        spec = _read(study / study_file)
        if (
            frozen.get("study_file") != study_file
            or frozen.get("selection_file") != selection_file
            or any(
                doc.get("base_study_sha256") != original_sha
                or len(doc.get("backbones", ())) != len(backbones)
                or set(doc.get("backbones", ())) != set(backbones)
                for doc in (spec, frozen)
            )
            or spec["manifest_sha256"] != frozen["manifest_sha256"]
            or spec["class_order"] != frozen["class_order"]
            or spec["seeds"] != list(SEEDS)
        ):
            raise ValueError(
                "Extended roster, original study hash, or locked split changed"
            )
    if _sha(manifest) != frozen["manifest_sha256"]:
        raise ValueError("Frozen selection and input manifest differ")
    keys = frozen["class_order"]
    if len(keys) != 50 or len(set(keys)) != len(keys):
        raise ValueError("Expected the ordered 50-species roster")
    metrics = {}
    for cell in sorted(cells):
        entry = cells[cell]
        fingerprint = (
            frozen["study_sha256"] if cell[0] == "efficientnet_b3" else original_sha
        )
        if extended and entry.get("study_fingerprint") != fingerprint:
            raise ValueError(f"Frozen run is bound to the wrong study for {cell}")
        run_dir = study / entry["run_dir"]
        weights = run_dir / entry.get("weights", "weights.pt")
        if _sha(weights) != entry["weights_sha256"]:
            raise ValueError(f"Frozen weights changed for {cell}")
        metrics_path = run_dir / "metrics.json"
        if _sha(metrics_path) != entry["metrics_sha256"]:
            raise ValueError(f"Frozen training metrics changed for {cell}")
        record = _read(metrics_path)
        if (record["backbone"], record["seed"]) != cell or record[
            "weights_sha256"
        ] != entry["weights_sha256"]:
            raise ValueError(f"Training record differs from frozen weights for {cell}")
        if (
            record["selected_epoch"] != entry["selected_epoch"]
            or record["class_order"] != keys
            or record["study_fingerprint"] != fingerprint
            or record["status"] != "completed"
        ):
            raise ValueError(f"Frozen validation selection differs for {cell}")
        metrics[cell] = record
    rows = []
    with manifest.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["split"] == "test":
                    rows.append(row)
    if (len(rows), len({r["group_id"] for r in rows})) != (4451, 3248):
        raise ValueError("The 50-species test must have 4,451 photos in 3,248 groups")
    if len({str(r["photo_id"]) for r in rows}) != len(rows) or any(
        not (0 <= r["class_index"] < len(keys))
        or keys[r["class_index"]] != r["training_label"]
        or r["crop_status"] not in SLICES
        for r in rows
    ):
        raise ValueError("Invalid test identity, roster, or crop status")
    return cells, rows, metrics


def _field_inputs(output, rows, image_root, manifest_hash):
    """Restore the archived detector boxes and preprocess each field input once."""
    import torch
    from load_bird_detect_v0 import SHA256
    from PIL import Image, ImageOps
    from train_baseline import PREPROCESS, classification_tensor

    image_root = image_root.resolve()
    archive = (
        image_root / "bird_baseline/experiments/expansion-50-birdtrace-kd/postselection"
    )
    box_bytes = (archive / "field-boxes.json").read_bytes()
    if hashlib.sha256(box_bytes).hexdigest() != FIELD_BOXES_SHA:
        raise ValueError("Historical detector boxes changed")
    boxes = json.loads(box_bytes)
    if len(boxes) != len(rows) or any(
        b["photo_id"] != r["photo_id"] or b["source_sha256"] != r["source_sha256"]
        for b, r in zip(boxes, rows)
    ):
        raise ValueError("Frozen field boxes differ from test photos")
    hit = np.asarray(
        [i for i, b in enumerate(boxes) if b["crop_xyxy"] is not None], dtype=np.int64
    )
    archive_metrics = _read(archive / "metrics.json")
    detector = archive_metrics["field_detector"]
    if (
        archive_metrics["manifest_sha256"] != manifest_hash
        or detector["boxes_sha256"] != FIELD_BOXES_SHA
        or detector["weights_sha256"] != SHA256
        or detector["threshold"] != 0.5
        or detector["crop_margin"] != 0.2
        or detector["total"] != len(rows)
        or detector["detected"] != len(hit)
        or detector["misses"] != len(rows) - len(hit)
    ):
        raise ValueError("Historical detector receipt differs from locked test")

    def decode(i):
        row = rows[i]
        path = (image_root / row["source_relative_path"]).resolve()
        if not path.is_relative_to(image_root):
            raise ValueError(f"Field source outside image root: {path}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError(f"Field source checksum mismatch: {path}")
        with Image.open(io.BytesIO(raw)) as im:
            crop = (
                ImageOps.exif_transpose(im).convert("RGB").crop(boxes[i]["crop_xyxy"])
            )
            return classification_tensor(crop, PREPROCESS).numpy()

    dest = output / "shared_field"
    size = PREPROCESS["size"]
    shape = (len(hit), 3, size, size)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            staging = Path(tmp) / "field"
            staging.mkdir()
            (staging / "field-boxes.json").write_bytes(box_bytes)
            pixels = np.lib.format.open_memmap(
                staging / "pixels.npy", mode="w+", dtype=np.uint8, shape=shape
            )
            with ThreadPoolExecutor(max_workers=6) as pool:
                for start in range(0, len(hit), 64):
                    for j, img in enumerate(
                        pool.map(decode, hit[start : start + 64]), start
                    ):
                        pixels[j] = img
            pixels.flush()
            del pixels
            _json(
                staging / "receipt.json",
                {
                    "schema_version": SCHEMA,
                    "manifest_sha256": manifest_hash,
                    "detector": detector,
                    "photo_ids": [str(rows[i]["photo_id"]) for i in hit],
                    "preprocess": PREPROCESS,
                    "pixels_sha256": _sha(staging / "pixels.npy"),
                },
            )
            staging.rename(dest)
    receipt = _read(dest / "receipt.json")
    if (
        receipt["schema_version"] != SCHEMA
        or receipt["manifest_sha256"] != manifest_hash
        or receipt["preprocess"] != PREPROCESS
        or receipt["detector"] != detector
        or _sha(dest / "field-boxes.json") != FIELD_BOXES_SHA
        or _sha(dest / "pixels.npy") != receipt["pixels_sha256"]
    ):
        raise ValueError(
            "Shared detector test inputs differ from their locked provenance"
        )
    pixels = np.load(dest / "pixels.npy", mmap_mode="c", allow_pickle=False)
    if (
        receipt["photo_ids"] != [str(rows[i]["photo_id"]) for i in hit]
        or pixels.dtype != np.uint8
        or pixels.shape != shape
    ):
        raise ValueError("Shared detector pixels differ from the recorded hits")
    return torch.from_numpy(pixels), hit, detector


def _infer(model, pixels, device, batch_size, num_classes):
    import torch
    from train_baseline import prepare

    with torch.inference_mode():
        parts = [
            model(prepare(batch, device)).detach().float().cpu().numpy()
            for batch in pixels.split(batch_size)
            if len(batch)
        ]
    logits = (
        np.concatenate(parts) if parts else np.empty((0, num_classes), dtype=np.float32)
    )
    if logits.shape != (len(pixels), num_classes) or not np.isfinite(logits).all():
        raise ValueError(
            "Expected one finite vector of logits per photo in class order"
        )
    return logits


def _strict(labels, field_pred, keys):
    """The extra confusion column holds detector misses, which are errors for Top-1."""
    from evaluate_birdcam_factorial import class_scores

    n = len(keys)
    matrix = np.zeros((n, n + 1), dtype=int)
    np.add.at(matrix, (labels, np.where(field_pred < 0, n, field_pred)), 1)
    good = int(matrix.diagonal().sum())
    scores = class_scores(matrix, keys)
    return {
        **scores,
        "n": len(labels),
        "correct": good,
        "accuracy": good / len(labels),
        "macro_f1": float(
            np.mean([r["f1"] for r in scores["per_class"] if r["f1"] is not None])
        ),
        "confusion": matrix.tolist(),
        "detector_misses": int(matrix[:, -1].sum()),
    }


def _run_predictions(
    output,
    entry,
    load_model,
    device,
    batch_size,
    pixels,
    field,
    hit,
    rows,
    keys,
    manifest_hash,
    detector_hash,
):
    name = f"{entry['backbone']}-s{entry['seed']}"
    dest = output / "runs" / name
    dest.parent.mkdir(exist_ok=True)
    binding = {
        "schema_version": SCHEMA,
        "weights_sha256": entry["weights_sha256"],
        "manifest_sha256": manifest_hash,
        "field_boxes_sha256": detector_hash,
        "class_order": keys,
        "seed": entry["seed"],
        "backbone": entry["backbone"],
    }
    if not dest.exists():
        import torch

        model = load_model(entry).to(device).eval()
        try:
            logits = _infer(model, pixels, device, batch_size, len(keys))
            field_logits = _infer(model, field, device, batch_size, len(keys))
        finally:
            del model
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
        labels = np.asarray([r["class_index"] for r in rows])
        crop = np.asarray([r["crop_status"] for r in rows])
        field_pred = np.full(len(labels), -1)
        field_pred[hit] = field_logits.argmax(axis=1)
        scores = {
            "offline": classification_metrics(logits, labels),
            "field_detected": classification_metrics(field_logits, labels[hit])
            if len(hit)
            else None,
            "field_strict": _strict(labels, field_pred, keys),
            "crops": {},
        }
        for status in SLICES:
            keep = crop == status
            scores["crops"][status] = (
                classification_metrics(logits[keep], labels[keep])
                if keep.any()
                else None
            )
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp) / "predictions"
            staging.mkdir()
            archive = staging / "predictions.npz"
            np.savez_compressed(
                archive,
                class_order=keys,
                photo_id=[str(r["photo_id"]) for r in rows],
                group_id=[r["group_id"] for r in rows],
                input_sha256=[r["sha256"] for r in rows],
                labels=labels,
                crop_status=crop,
                offline_logits=logits,
                field_indices=hit,
                field_logits=field_logits,
            )
            _json(staging / "metrics.json", scores)
            _json(
                staging / "receipt.json",
                {
                    **binding,
                    "predictions_sha256": _sha(archive),
                    "metrics_sha256": _sha(staging / "metrics.json"),
                },
            )
            staging.rename(dest)
    receipt = _read(dest / "receipt.json")
    archive = dest / "predictions.npz"
    if (
        any(receipt.get(k) != v for k, v in binding.items())
        or _sha(archive) != receipt["predictions_sha256"]
        or _sha(dest / "metrics.json") != receipt["metrics_sha256"]
    ):
        raise ValueError(
            f"Saved evaluation differs from its frozen selection for {name}"
        )
    with np.load(archive, allow_pickle=False) as data:
        return _read(dest / "metrics.json"), data["offline_logits"].argmax(axis=1)


def paired_top1(correct, groups, draws=10000):
    """Bootstrap group weights once per draw, averaging paired seed effects on the same photos."""
    correct = np.asarray(correct)
    groups = np.asarray(groups)
    if (
        correct.ndim != 3
        or correct.dtype != np.bool_
        or groups.shape != (correct.shape[-1],)
    ):
        raise ValueError(
            "Expected Boolean [backbone, seed, photo] and one group id per photo"
        )
    if min(correct.shape) < 1 or correct.shape[0] < 2 or draws < 1:
        raise ValueError(
            "Paired comparisons require two backbones, seeds, photos and draws"
        )
    n = len(groups)
    unique, group_index = np.unique(groups, return_inverse=True)
    group_size = np.bincount(group_index)
    diff = correct[1:].astype(np.int8) - correct[0]
    gain = np.stack(
        [np.bincount(group_index, weights=d.mean(axis=0)) for d in diff], axis=1
    )
    rng = np.random.default_rng(DRAW_SEED)
    sampled = np.empty((draws, len(diff)), dtype=float)
    for start in range(0, draws, 64):
        stop = min(start + 64, draws)
        idx = rng.integers(len(unique), size=(stop - start, len(unique)))
        sampled[start:stop] = (
            100 * gain[idx].sum(axis=1) / group_size[idx].sum(axis=1)[:, None]
        )
    intervals = np.quantile(sampled, (0.025, 0.975), axis=0)
    results = []
    for i, delta in enumerate(diff):
        per_seed = []
        for values in delta:
            fixed, lost = int((values == 1).sum()), int((values == -1).sum())
            per_seed.append(
                {
                    "corrected": fixed,
                    "regressed": lost,
                    "net": fixed - lost,
                    "delta_pp": (fixed - lost) * 100 / n,
                }
            )
        delta_pp = [r["delta_pp"] for r in per_seed]
        results.append(
            {
                "seeds": per_seed,
                "mean_delta_pp": float(np.mean(delta_pp)),
                "paired_seed_sd_pp": float(np.std(delta_pp, ddof=1))
                if len(delta_pp) > 1
                else None,
                "group_ci95_pp": intervals[:, i].tolist(),
            }
        )
    return results


def _training_summary(record):
    ft = [r for r in record["history"] if r["stage"] == "full-uniform"]
    probe = [r for r in record["history"] if r["stage"] == "linear_probe"]
    best_head = max(
        probe, key=lambda r: (r["validation"]["macro_f1"], -r["validation"]["loss"])
    )
    selected = record["selected_epoch"]
    final = ft[-1]
    selected_record = next(
        r
        for r in record["history"]
        if r["stage"] == selected["stage"] and r["epoch"] == selected["epoch"]
    )
    return {
        "selected_stage": selected["stage"],
        "selected_epoch": selected["epoch"],
        "head_best_epoch": best_head["epoch"],
        "head_validation_top1": best_head["validation"]["accuracy"],
        "selected_validation_top1": selected["accuracy"],
        "selected_validation_macro_f1": selected["macro_f1"],
        "selected_validation_ce": selected["loss"],
        "selected_train_top1": selected_record["train"]["accuracy"],
        "selected_train_ce": selected_record["train"]["loss"],
        "last_ft_epoch": final["epoch"],
        "last_validation_top1": final["validation"]["accuracy"],
        "last_validation_ce": final["validation"]["loss"],
        "last_validation_macro_f1": final["validation"]["macro_f1"],
        "last_minus_previous_val_macro_f1": (
            final["validation"]["macro_f1"] - ft[-2]["validation"]["macro_f1"]
        )
        if len(ft) > 1
        else None,
        **record["resources"],
    }


def _summarize(runs, predictions, labels, keys, groups, backbones=BACKBONES):
    correct = predictions == labels
    comparisons = {}
    for idx, paired in enumerate(paired_top1(correct, groups), 1):
        for seed, result in zip(SEEDS, paired["seeds"], strict=True):
            result["seed"] = seed
        fixed = (correct[idx] & ~correct[0]).sum(axis=0)
        lost = (~correct[idx] & correct[0]).sum(axis=0)
        per_class = []
        for j, key in enumerate(keys):
            mask = labels == j
            n = int(mask.sum())
            recovered = int(fixed[mask].sum())
            regressed = int(lost[mask].sum())
            per_class.append(
                {
                    "class_key": key,
                    "n": n,
                    "corrected_across_seeds": recovered,
                    "regressed_across_seeds": regressed,
                    "mean_recall_delta_pp": 100
                    * (recovered - regressed)
                    / (len(SEEDS) * n),
                }
            )
        confusion = np.zeros((len(keys), len(keys)), dtype=int)
        for pred in predictions[idx]:
            wrong = pred != labels
            np.add.at(confusion, (labels[wrong], pred[wrong]), 1)
        frequent = np.argsort(-confusion.ravel(), kind="stable")
        pairs = []
        for flat in frequent[:5]:
            j, k = divmod(int(flat), len(keys))
            if confusion[j, k]:
                pairs.append(
                    {
                        "true": keys[j],
                        "predicted": keys[k],
                        "across_seeds": int(confusion[j, k]),
                    }
                )
        paired.update(per_class=per_class, most_frequent_confusions=pairs)
        comparisons[backbones[idx]] = paired
    means = {}
    for backbone in backbones:
        per_seed = [runs[(backbone, s)] for s in SEEDS]
        means[backbone] = {}
        for split in ("offline", "field_detected", "field_strict", *SLICES):
            items = [
                r["crops"][split] if split in SLICES else r[split] for r in per_seed
            ]
            if items[0] is None:
                means[backbone][split] = None
                continue
            means[backbone][split] = {
                "n": items[0]["n"],
                "correct_per_seed": [item["correct"] for item in items],
                "mean_accuracy": float(np.mean([item["accuracy"] for item in items])),
                "sd_accuracy": float(
                    np.std([item["accuracy"] for item in items], ddof=1)
                ),
                "mean_macro_f1": float(np.mean([item["macro_f1"] for item in items])),
            }
    return comparisons, means


def _plots(output, history, comparisons):
    from plot_baseline_epochs import plt

    backbones = (BACKBONES[0], *comparisons)
    fig, axes = plt.subplots(
        len(backbones),
        3,
        figsize=(13, 2.5 * len(backbones)),
        sharex=True,
        layout="constrained",
    )
    for i, backbone in enumerate(backbones):
        for j, (metric, title) in enumerate(
            (("accuracy", "Top-1"), ("loss", "Cross entropy"), ("macro_f1", "Macro-F1"))
        ):
            ax = axes[i, j]
            for seed in SEEDS:
                rows = history[(backbone, seed)]["history"]
                for stage in ("linear_probe", "full-uniform"):
                    panel = [r for r in rows if r["stage"] == stage]
                    x = [
                        r["epoch"] + (24 if stage == "full-uniform" else 0)
                        for r in panel
                    ]
                    for split, color, style in (
                        ("train", "#88939d", "--"),
                        ("validation", "#006b72", "-"),
                    ):
                        ax.plot(
                            x,
                            [r[split][metric] for r in panel],
                            linestyle=style,
                            color=color,
                            alpha=0.75,
                            linewidth=1.1,
                        )
            ax.axvline(24.5, color="#a35424", linestyle=":", linewidth=1.4)
            ax.grid(axis="y", alpha=0.18)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(DISPLAY[backbone])
            if i == len(backbones) - 1:
                ax.set_xlabel("Epoch (head 1–24, fine-tuning 25–54)")
    fig.suptitle(
        "CE backbone learning curves  |  train (dashed), validation (solid); each line is one seed"
    )
    fig.savefig(output / "curves.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    for i, backbone in enumerate(comparisons):
        r = comparisons[backbone]
        lower, upper = r["group_ci95_pp"]
        ax.hlines(i, lower, upper, color="#1a6470", linewidth=3)
        ax.scatter([r["mean_delta_pp"]], [i], color="#1a6470", marker="D", zorder=3)
        for j, item in enumerate(r["seeds"]):
            ax.scatter(
                item["delta_pp"], i + (j - 1) * 0.09, color="#c0672b", s=22, zorder=4
            )
    ax.axvline(0, color="#747a84", linestyle="--")
    ax.set_yticks(range(len(comparisons)), [DISPLAY[name] for name in comparisons])
    ax.invert_yaxis()
    ax.set_xlabel("Offline Top-1 change vs MobileNetV2 (percentage points)")
    ax.set_title(
        "Seed differences (points), mean (diamond) and group-bootstrap 95% intervals"
    )
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(output / "paired-top1.png", dpi=140)
    plt.close(fig)


def _report(result):
    means, comparisons, trainings = (
        result["scores"],
        result["comparisons"],
        result["training"],
    )
    d = result["field_detector"]
    backbones = tuple(means)
    display_names = [DISPLAY[name] for name in backbones]
    lines = [
        "# BirdCam 50종 CE 백본 교체 결과",
        "",
        (
            f"백본별로 같은 테스트 사진 {result['test_photos']:,}장, 촬영 그룹 {result['test_groups']:,}개를 "
            "평가했다. 표의 백분율은 시드 42, 43, 44에서 각각 얻은 점수의 산술평균이다."
        ),
        "",
        "## 백본별 성능",
        "",
        (
            f"운영 탐지기는 전체 중 {d['detected']:,}장을 검출했고 {d['misses']:,}장을 놓쳤다. "
            "운영 전체 정확도는 미검출을 오답으로 계산한다."
        ),
        "",
        "| 백본 | 오프라인 Top-1 ± 시드 SD | 오프라인 Macro-F1 | 운영 검출 성공 Top-1 | 운영 전체 Top-1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, display in zip(backbones, display_names, strict=True):
        scores = means[name]
        detected = scores["field_detected"]
        conditional = f"{detected['mean_accuracy']:.2%}" if detected else "N/A"
        off = scores["offline"]
        lines.append(
            f"| {display} | {off['mean_accuracy']:.2%} ± {100 * off['sd_accuracy']:.2f}%p | "
            f"{off['mean_macro_f1']:.4f} | {conditional} | {scores['field_strict']['mean_accuracy']:.2%} |"
        )
    lines += [
        "",
        "## 같은 사진에서 바뀐 정답",
        "",
        (
            "시드별 복구/퇴행/순증은 기준 모델과 후보의 정답 여부가 바뀐 사진 수다. "
            "그룹 95% 구간은 세 시드의 사진별 평균 차이에서 같은 촬영 그룹을 10,000회 대응 재표집한 값이다. "
            "모든 후보는 같은 재표집을 사용한다. 시드 SD는 세 쌍 사이의 학습 변동을 나타낸다. 각 구간은 개별 비교 기준이다."
        ),
        "",
        "| 후보 | 시드 42 | 시드 43 | 시드 44 | 평균 차이 (%p) | 시드 SD (%p) | 그룹 95% 구간 (%p) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in comparisons:
        display = DISPLAY[name]
        r = comparisons[name]
        cells = [f"{s['corrected']}/{s['regressed']}/{s['net']:+d}" for s in r["seeds"]]
        lo, hi = r["group_ci95_pp"]
        lines.append(
            f"| {display} | " + " | ".join(cells) + f" | {r['mean_delta_pp']:+.2f} | "
            f"{r['paired_seed_sd_pp']:.2f} | {lo:+.2f} ~ {hi:+.2f} |"
        )
    lines += [
        "",
        "![동일 사진과 시드의 백본별 Top-1 차이](paired-top1.png)",
        "",
        "## 크롭별 오프라인 정확도",
        "",
        "| 입력 | 사진 수 | " + " | ".join(display_names) + " |",
        "|---|" + "---:|" * (1 + len(backbones)),
    ]
    for status, label in zip(
        SLICES, ("단일 검출 크롭", "복수 검출 크롭", "미검출 원본"), strict=True
    ):
        scores = [means[name][status] for name in backbones]
        if scores[0]:
            lines.append(
                f"| {label} | {scores[0]['n']:,} | "
                + " | ".join(f"{s['mean_accuracy']:.2%}" for s in scores)
                + " |"
            )
    lines += [
        "",
        "## 종별 개선과 혼동",
        "",
        "종별 차이는 정답 종의 재현율 차이를 세 시드에서 평균했다. 혼동 빈도는 세 시드의 예측 건수 합계다.",
        "",
        "| 후보 | 재현율 차이 최대 | 재현율 차이 최소 | 가장 잦은 오분류 |",
        "|---|---|---|---|",
    ]

    def class_cell(row):
        return f"{row['class_key']} {row['mean_recall_delta_pp']:+.2f}%p (n={row['n']})"

    for name in comparisons:
        display = DISPLAY[name]
        r = comparisons[name]
        ordered = sorted(r["per_class"], key=lambda row: row["mean_recall_delta_pp"])
        pair = next(iter(r["most_frequent_confusions"]), None)
        mistake = (
            f"{pair['true']} → {pair['predicted']} ({pair['across_seeds']}건)"
            if pair
            else "0건"
        )
        lines.append(
            f"| {display} | {class_cell(ordered[-1])} | {class_cell(ordered[0])} | {mistake} |"
        )
    lines += [
        "",
        "## 학습 곡선과 계산 비용",
        "",
        (
            "헤드 Top-1은 헤드 단계에서 검증으로 선택한 epoch의 정확도다. "
            "종료 F1은 마지막 미세조정 epoch의 검증 Macro-F1이며 괄호 안은 직전 epoch 대비 변화다. "
            "검증 점수가 미세조정 30 epoch 상한에서도 증가하는 셀은 최적화 예산을 원인 후보로 남긴다."
        ),
        "",
        "| 백본 · 시드 | 선택 | 헤드 Top-1 | 선택 학습/검증 Top-1 | 종료 FT | 종료 F1 (직전 Δ) | 시간 (h) | 피크 VRAM (GiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for record in trainings:
        shift = record["last_minus_previous_val_macro_f1"]
        inc = f"{shift:+.4f}" if shift is not None else "N/A"
        peak = record["peak_vram_bytes"]
        memory = f"{peak / (1 << 30):.2f}" if peak is not None else "N/A"
        lines.append(
            f"| {record['backbone']} · {record['seed']} | {record['selected_stage']} {record['selected_epoch']} | "
            f"{record['head_validation_top1']:.2%} | {record['selected_train_top1']:.2%} / "
            f"{record['selected_validation_top1']:.2%} | {record['last_ft_epoch']} | "
            f"{record['last_validation_macro_f1']:.4f} ({inc}) | {record['total_training_seconds'] / 3600:.2f} | {memory} |"
        )
    lines += ["", "![백본별 학습·검증 곡선](curves.png)", "", "## 정확도 정체 해석", ""]
    for name in comparisons:
        display = DISPLAY[name]
        r = comparisons[name]
        low, high = r["group_ci95_pp"]
        agree = all(s["net"] > 0 for s in r["seeds"])
        if low > 0 and agree:
            judgment = "세 시드 모두 개선됐고 그룹 구간의 하한도 양수다. 이 입력·학습 조건에서는 백본 선택이 정확도 정체에 기여했다는 근거가 있다."
        elif high < 0:
            judgment = "평균 차이와 그룹 구간의 상한이 음수다. 이 학습 조건에서는 기준 백본의 정체를 해소하지 못했다."
        else:
            judgment = "시드 방향과 그룹 구간을 함께 보면 이 조건에서 백본 교체 효과를 일관된 양의 차이로 판정하기 어렵다."
        lines.append(f"- **{display}** {judgment}")
    lines += [
        "",
        (
            "관측된 차이에는 ImageNet 초기 가중치와 백본 기본 구조가 함께 포함된다. 고정 224 입력, 60,000장과 동일 CE 레시피에서 측정했다. "
            "모든 시드의 원시 점수, 종별 지표와 혼동행렬은 실행별 지표와 사진 예측에서 재검산할 수 있다. "
            "[전체 통계](study-results.json) · [시드별 지표와 사진 예측](runs/)"
        ),
    ]
    return "\n".join(lines) + "\n"


def evaluate_study(
    study_root, manifest, image_root, frozen, load_model, device, *, batch_size=32
):
    """Verify all registered checkpoints before first test decode, then publish paired analysis."""
    from ce_backbone_data import cached_pixels
    from filelock import FileLock

    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    study_root, manifest, image_root = map(Path, (study_root, manifest, image_root))
    output = study_root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".evaluation.lock")):
        cells, rows, history = _check_inputs(study_root, manifest, frozen)
        backbones = (
            EXTENDED_BACKBONES if ("efficientnet_b3", SEEDS[0]) in cells else BACKBONES
        )
        keys, manifest_hash = frozen["class_order"], frozen["manifest_sha256"]
        pixels = cached_pixels(rows, image_root)
        field, hit, detector = _field_inputs(output, rows, image_root, manifest_hash)
        runs, preds, train = {}, [], []
        for backbone in backbones:
            seed_predictions = []
            for seed in SEEDS:
                cell = backbone, seed
                scores, pred = _run_predictions(
                    output,
                    cells[cell],
                    load_model,
                    device,
                    batch_size,
                    pixels,
                    field,
                    hit,
                    rows,
                    keys,
                    manifest_hash,
                    detector["boxes_sha256"],
                )
                runs[cell] = scores
                seed_predictions.append(pred)
                train.append(
                    {
                        "backbone": backbone,
                        "seed": seed,
                        **_training_summary(history[cell]),
                    }
                )
            preds.append(seed_predictions)
        predictions = np.asarray(preds)
        labels = np.asarray([r["class_index"] for r in rows])
        groups = np.asarray([r["group_id"] for r in rows])
        comparisons, means = _summarize(
            runs, predictions, labels, keys, groups, backbones
        )
        result = {
            "schema_version": SCHEMA,
            "manifest_sha256": manifest_hash,
            "backbones": list(backbones),
            "study_sha256": frozen["study_sha256"],
            "selection_sha256": _sha(
                study_root / frozen.get("selection_file", "selection.json")
            ),
            "class_order": keys,
            "seeds": list(SEEDS),
            "test_photos": len(rows),
            "test_groups": len(set(groups)),
            "field_detector": detector,
            "bootstrap": {
                "draws": 10000,
                "seed": DRAW_SEED,
                "unit": "group_id",
                "statistic": "mean paired seed Top-1 difference (percentage points)",
            },
            "scores": means,
            "comparisons": comparisons,
            "training": train,
        }
        _plots(output, history, comparisons)
        _json(output / "study-results.json", result)
        _atomic(output / "report.md", _report(result).encode())
    return result
