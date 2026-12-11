"""Verify the 16 validation-selected checkpoints before scoring the fixed test panel."""

import math
import os
import tempfile
from pathlib import Path

import numpy as np
from birdcam_factorial_registry import MODULES, make_config, write_json
from filelock import FileLock
from run_advanced_kd import MASKS, select
from run_ce_backbones import assert_or_write, read, sha

NUMERICAL_FIELDS = (
    "dtype",
    "amp",
    "matmul_tf32",
    "cudnn_tf32",
    "deterministic_algorithms",
)
PLATFORM_FIELDS = ("device", "torch", "torchvision", "cudnn_version")


def verify_validation(metrics, preds, keys):
    history = metrics["history"]
    head_epochs, limit, patience = 24, 30, 5
    ft_epochs = len(history) - head_epochs
    expected = [("linear_probe", i + 1) for i in range(head_epochs)] + [
        ("full-uniform", i + 1) for i in range(ft_epochs)
    ]
    if (
        not 1 <= ft_epochs <= limit
        or [(v["stage"], v["epoch"]) for v in history] != expected
    ):
        raise ValueError("Incomplete head or fine-tuning history")
    high, stale = -math.inf, 0
    for v in history[head_epochs:]:
        if stale >= patience:
            raise ValueError("Unexpected epochs after early stop")
        f1 = v["macro_f1"]
        stale = 0 if f1 > high else stale + 1
        high = max(high, f1)
    if stale < patience and ft_epochs < limit:
        raise ValueError("Fine-tuning ended before patience or epoch limit")
    if not all(math.isfinite(v[k]) for v in history for k in ("macro_f1", "loss")):
        raise ValueError("Non-finite validation history")
    best = metrics["selected_epoch"]
    top = max(history, key=lambda r: (r["macro_f1"], -r["loss"]))
    if any(best[k] != top[k] for k in ("stage", "epoch", "macro_f1", "loss")):
        raise ValueError("Checkpoint selection mismatch")
    index = {k: i for i, k in enumerate(keys)}
    confusion = np.zeros((len(keys), len(keys)), dtype=np.int64)
    for p in preds:
        confusion[index[p["true_label"]], index[p["predicted_label"]]] += 1
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(
        2 * confusion.diagonal(), denom, out=np.zeros(len(keys)), where=denom > 0
    ).mean()
    if not math.isclose(f1, best["macro_f1"], abs_tol=1e-6):
        raise ValueError("Validation predictions do not reproduce selected Macro-F1")
    return best


def validated_runs(study, selection, rows, keys):
    selection_sha = sha(study / "selection.json")
    runs = []
    common = None
    region_cache = None
    baseline = {
        "baselines": {"B1": {"source_experiment": selection["arm"]}},
        "study_controls": {},
    }
    for mask in MASKS:
        folder = study / "runs" / f"{mask}-s42"
        metrics = read(folder / "metrics.json")
        expected = dict(
            mask=mask,
            status="completed",
            class_order=keys,
            batch_size=32,
            selection_sha256=selection_sha,
            **{
                k: selection[k]
                for k in (
                    "backbone",
                    "size",
                    "arm",
                    "seed",
                    "manifest_sha256",
                    "activation_checkpointing",
                )
            },
        )
        if any(metrics.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{mask}: run differs from frozen selection")
        intended = make_config("KD" + mask + "1", baseline, selection["seed"])[
            "distillation"
        ]
        if metrics.get("distillation") != intended:
            raise ValueError(
                f"{mask}: distillation objective differs from its mask or base recipe"
            )
        runtime = metrics.get("runtime", {})
        if any(k not in runtime for k in NUMERICAL_FIELDS + PLATFORM_FIELDS):
            raise ValueError(f"{mask}: missing numerical policy or training platform")
        inputs = {
            k: metrics[k]
            for k in (
                "teacher_cache_sha256",
                "pretrained_sha256",
                "source_hashes",
                "roster_sha256",
                "limits",
                "preprocess",
                "patience",
            )
        }
        inputs["numerical_policy"] = {k: runtime[k] for k in NUMERICAL_FIELDS}
        if common is not None and inputs != common:
            raise ValueError(f"{mask}: unmatched study inputs or implementation")
        common = inputs
        if mask.startswith("1"):
            checksum = metrics["sdd_cache_sha256"]
            if not checksum or (region_cache is not None and checksum != region_cache):
                raise ValueError(f"{mask}: incompatible regional teacher targets")
            region_cache = checksum
        for filename, field in (
            ("weights.pt", "weights_sha256"),
            ("val_predictions.json", "val_predictions_sha256"),
        ):
            if sha(folder / filename) != metrics[field]:
                raise ValueError(f"{mask}: changed {filename}")
        preds = read(folder / "val_predictions.json")
        if len(preds) != len(rows) or any(
            (p["photo_id"], p["group_id"], p["sha256"], p["true_label"])
            != (r["photo_id"], r["group_id"], r["sha256"], r["training_label"])
            or p["predicted_label"] not in keys
            for p, r in zip(preds, rows)
        ):
            raise ValueError(f"{mask}: validation membership changed")
        best = verify_validation(metrics, preds, keys)
        if (
            not math.isfinite(metrics["elapsed_seconds"])
            or metrics["elapsed_seconds"] <= 0
        ):
            raise ValueError(f"{mask}: invalid training time")
        runs.append(
            {
                "mask": mask,
                "weights_sha256": metrics["weights_sha256"],
                "metrics_sha256": sha(folder / "metrics.json"),
                "selected_epoch": best,
                "elapsed_seconds": metrics["elapsed_seconds"],
                "runtime": runtime,
            }
        )
    return runs


def score(study, out, run, selection, keys, rows, pixels, device):
    import torch
    from bird_classification_metrics import classification_metrics
    from ce_backbone_train import _forward_in_batches, build_model

    mask = run["mask"]
    receipt = out / f"{mask}.json"
    path = out / f"{mask}.npz"
    evidence = {k: run[k] for k in ("weights_sha256", "metrics_sha256")}
    evidence.update(selection_sha256=sha(study / "selection.json"))
    if receipt.exists():
        existing = read(receipt)
        if (
            existing["source"] != evidence
            or sha(path) != existing["predictions_sha256"]
        ):
            raise ValueError(f"Test evidence changed: {mask}")
        return existing["scores"]
    model = build_model(selection["backbone"], len(keys))
    weights = run.get("weights_file", study / "runs" / f"{mask}-s42" / "weights.pt")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    logits = _forward_in_batches(
        model.to(device).eval(), pixels, 32, device, pixels=True
    ).numpy()
    labels = np.array([r["class_index"] for r in rows])
    scores = classification_metrics(logits, labels)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / path.name
        np.savez_compressed(
            staged,
            logits=logits,
            labels=labels,
            class_order=keys,
            photo_id=[r["photo_id"] for r in rows],
            group_id=[r["group_id"] for r in rows],
        )
        os.replace(staged, path)
    write_json(
        receipt, {"source": evidence, "predictions_sha256": sha(path), "scores": scores}
    )
    return scores


def report(study, scratch, device):
    import torch
    from b1_resolution_data import pixels_at_size
    from ce_backbone_data import locked_rows
    from ce_backbone_train import configure_runtime

    selection = select(study)
    keys, splits = locked_rows()
    out = study / "evaluation"
    out.mkdir(exist_ok=True)
    with FileLock(str(out / ".lock"), timeout=0):
        runs = validated_runs(study, selection, splits["val"], keys)
        assert_or_write(out / "checkpoints.json", runs)
        configure_runtime()
        rows = splits["test"]
        pixels = pixels_at_size(rows, selection["size"], scratch / "pixels")
        table = []
        for run in runs:
            s = score(
                study, out, run, selection, keys, rows, pixels, torch.device(device)
            )
            if not table:
                base = s
            table.append(
                {
                    "mask": run["mask"],
                    "modules": [
                        k for k, bit in zip(MODULES, run["mask"]) if bit == "1"
                    ],
                    "validation": run["selected_epoch"],
                    "test_photos": s["n"],
                    "correct": s["correct"],
                    "accuracy": s["accuracy"],
                    "macro_f1": s["macro_f1"],
                    "delta_correct": s["correct"] - base["correct"],
                    "delta_accuracy_pp": 100 * (s["accuracy"] - base["accuracy"]),
                    "delta_macro_f1": s["macro_f1"] - base["macro_f1"],
                    "hours": run["elapsed_seconds"] / 3600,
                    "runtime": run["runtime"],
                }
            )
        winner = max(
            table[1:],
            key=lambda r: (r["validation"]["macro_f1"], -r["validation"]["loss"]),
        )
        write_json(
            out / "results.json",
            {
                "selection": selection,
                "results": table,
                "validation_winner": winner["mask"],
            },
        )
        lines = [
            "# 50종 Advanced KD",
            "",
            (
                f"{selection['backbone']} {selection['size']} · {selection['arm']} · seed 42 · "
                f"검증 선정 조합 {winner['mask']} · 고정 테스트 {len(rows):,}장"
            ),
            "",
            "| 조합 | 모듈 | 검증 Macro-F1 | 정답 | 정답 차이 | 정확도 | 정확도 차이(%p) | Macro-F1 | F1 차이 | 학습(h) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in table:
            lines.append(
                f"| {r['mask']} | {', '.join(r['modules']) or '기본 대조군'} | "
                f"{r['validation']['macro_f1']:.4f} | {r['correct']} | {r['delta_correct']:+d} | "
                f"{r['accuracy']:.2%} | {r['delta_accuracy_pp']:+.2f} | {r['macro_f1']:.4f} | "
                f"{r['delta_macro_f1']:+.4f} | {r['hours']:.2f} |"
            )
        lines.extend(
            [
                "",
                "## 학습 실행 환경",
                "",
                "| 조합 | GPU | PyTorch | torchvision | cuDNN |",
                "|---|---|---|---|---|",
            ]
        )
        platforms = {}
        for r in table:
            platform = tuple(r["runtime"][k] for k in PLATFORM_FIELDS)
            platforms.setdefault(platform, []).append(r["mask"])
        for (gpu, torch_version, vision_version, cudnn), masks in platforms.items():
            lines.append(
                f"| {', '.join(masks)} | {gpu} | {torch_version} | {vision_version} | {cudnn} |"
            )
        precision = table[0]["runtime"]
        lines.extend(
            [
                "",
                "공통 수치 설정은 "
                + ", ".join(f"{k}={precision[k]}" for k in NUMERICAL_FIELDS)
                + "입니다.",
            ]
        )
        tmp = out / "report.md.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf8")
        tmp.replace(out / "report.md")
        print(out / "report.md")
