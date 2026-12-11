"""Autonomous RunPod entrypoint for the 50-species 384px Advanced KD study."""

import html
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from advanced_kd_bundle import (
    CACHE_SHA,
    MANIFEST_SHA,
    ROSTER_SHA,
    TEACHER_SHA,
    safe_relative,
)
from birdcam_factorial_registry import ROOT, file_sha, read_json, write_json
from filelock import FileLock
from pod_factorial_inputs import audit_reference, prepare_inputs
from pod_factorial_jobs import (
    CELLS,
    MASKS,
    contrasts,
    decide_cells,
    experiment,
    schedule,
)
from run_ce_backbones import assert_or_write

VOLUME = Path("/workspace")
STUDY = VOLUME / "advanced-kd-50-s42"
TOOLS = Path(__file__).resolve().parent


def index_path(study, name):
    return study / "exports" / (name + ".json")


def publish_index(study, name, files):
    records = []
    for path in sorted(set(files)):
        rel = path.resolve().relative_to(study.resolve()).as_posix()
        records.append(
            {"path": rel, "bytes": path.stat().st_size, "sha256": file_sha(path)}
        )
    value = {
        "version": 1,
        "unit": name,
        "manifest_sha256": file_sha(study / "manifest.json"),
        "files": records,
    }
    target = index_path(study, name)
    target.parent.mkdir(exist_ok=True)
    assert_or_write(target, value)


def verify_index(study, name):
    path = index_path(study, name)
    if not path.exists():
        return False
    record = read_json(path)
    if record["unit"] != name or record["manifest_sha256"] != file_sha(
        study / "manifest.json"
    ):
        raise ValueError(f"Stale export {name}")
    if not record["files"]:
        raise ValueError(f"Empty export {name}")
    for item in record["files"]:
        target = study / safe_relative(item["path"])
        if target.stat().st_size != item["bytes"] or file_sha(target) != item["sha256"]:
            raise ValueError(f"Damaged export {target}")
    return True


def storage_check(study, scratch, rows):
    # Pixels, two orientation-specific frozen feature banks and the 20 SDD regions.
    pixels = sum(len(split) for split in rows.values()) * 3 * 384**2
    features = (2 * len(rows["train"]) * 21 + len(rows["val"])) * 768 * 4
    # Per cell: selected weights plus model, best model and both Adam moments in resume.pt.
    # Leave room for two atomically staged checkpoints and persistent teacher regions.
    weights = 111_489_107
    outputs = (
        (17 * 5 + 2 * 4) * weights + 2 * len(rows["train"]) * 20 * 50 * 4 + (1 << 30)
    )
    needed = {}
    for directory, budget in ((scratch, pixels + features), (study, outputs)):
        existing = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
        device = directory.stat().st_dev
        path, total = needed.get(device, (directory, 0))
        needed[device] = (path, total + max(0, budget - existing))
    for path, budget in needed.values():
        free = shutil.disk_usage(path).free
        if free < budget:
            raise OSError(
                f"{path}: {free} bytes available; estimated remaining output {budget} bytes"
            )


def publish_cell(study, mask, decision, keys, rows):
    from advanced_kd_report import verify_validation
    from advanced_kd_train import recipe

    run = (
        study
        / ("references" if decision["origin"] == "reused" else "runs")
        / f"{mask}-s42"
    )
    names = ["recipe.json", "metrics.json", "weights.pt", "val_predictions.json"]
    metrics = read_json(run / "metrics.json")
    pred = read_json(run / names[-1])
    if len(pred) != len(rows) or any(
        (p["photo_id"], p["group_id"], p["sha256"], p["true_label"])
        != (r["photo_id"], r["group_id"], r["sha256"], r["training_label"])
        for p, r in zip(pred, rows)
    ):
        raise ValueError("Validation split mismatch")
    verify_validation(metrics, pred, keys)
    expected = decision.get(
        "validation_predictions_sha256", metrics["val_predictions_sha256"]
    )
    if (file_sha(run / "weights.pt"), file_sha(run / names[-1])) != (
        metrics["weights_sha256"],
        expected,
    ):
        raise ValueError("Invalid selected checkpoint or predictions")
    if metrics["status"] != "completed" or metrics["class_order"] != keys:
        raise ValueError("Incomplete training receipt")
    if decision["origin"] != "reused":
        import torch

        config = recipe(read_json(study / "selection.json"), mask, 42)
        if (
            metrics["selection_sha256"] != file_sha(study / "selection.json")
            or metrics["distillation"] != config["distillation"]
            or metrics["mask"] != mask
        ):
            raise ValueError("Objective or study mismatch")
        state = torch.load(
            run / "resume.pt", map_location="cpu", weights_only=True, mmap=True
        )
        if (
            state["fingerprint"] != metrics["fingerprint"]
            or state["history"] != metrics["history"]
        ):
            raise ValueError("Invalid final resume checkpoint")
        names += ["resume.pt", "progress.json"]
    publish_index(
        study,
        experiment(mask),
        [run / name for name in names] + list((study / "logs").glob(mask + "-*.log")),
    )


def report(study, scratch, manifest, keys, rows, device):
    from advanced_kd_report import score
    from advanced_kd_train import recipe
    from b1_resolution_data import pixels_at_size

    out = study / "evaluation"
    out.mkdir(exist_ok=True)
    pixels = pixels_at_size(rows, 384, scratch / "pixels")
    selection = read_json(study / "selection.json")
    table = {}
    for mask in CELLS:
        origin = manifest["cells"][mask]["origin"]
        run = study / ("references" if origin == "reused" else "runs") / f"{mask}-s42"
        metrics = read_json(run / "metrics.json")
        ref = {
            "weights_file": run / "weights.pt",
            "weights_sha256": metrics["weights_sha256"],
            "metrics_sha256": file_sha(run / "metrics.json"),
            "mask": mask,
        }
        result = score(study, out, ref, selection, keys, rows, pixels, device)
        elapsed = metrics.get(
            "elapsed_seconds", metrics["resources"].get("total_training_seconds")
        )
        if elapsed is None:
            elapsed = sum(h["elapsed_seconds"] for h in metrics["history"])
        table[mask] = {
            "id": experiment(mask),
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "val_macro_f1": metrics["selected_epoch"]["macro_f1"],
            "val_ce": metrics["selected_epoch"]["loss"],
            "hours": elapsed / 3600,
            "origin": manifest["cells"][mask]["origin"],
            "loss": recipe(selection, mask, 42)["distillation"],
        }
    for r in table.values():
        for k in ("accuracy", "macro_f1"):
            for ref in ("ce", "0000"):
                r[f"{k}_delta_{ref}"] = r[k] - table[ref][k]
    effects = {
        k: contrasts({m: table[m][k] for m in MASKS}) for k in ("accuracy", "macro_f1")
    }
    write_json(out / "results.json", {"seed": 42, "cells": table, "effects": effects})
    lines = [
        "<!doctype html><html lang=en><meta charset=utf-8><title>BirdCam Advanced KD</title>",
        "<style>body{font:16px system-ui;margin:3rem}table{border-collapse:collapse}td,th{padding:.4rem;border-bottom:1px solid #bbb;text-align:left}</style>",
        "<h1>BirdCam · Advanced KD · Seed 42</h1><p>ConvNeXt-Tiny 384 · BirdTrace FastViT · 4,451 fixed test images.</p>",
        "<table><tr><th>Cell<th>Origin<th>Val F1<th>Test accuracy<th>Test F1<th>Δ accuracy vs Vanilla<th>Δ F1 vs Vanilla<th>Δ F1 vs CE<th>Training hours<th>Loss",
    ]
    for mask, r in table.items():
        modules = [
            n for bit, n in zip(mask, ("SDD", "CTKD", "LS", "EA-KD")) if bit == "1"
        ]
        loss = (
            "CE"
            if mask == "ce"
            else "CE + 0.5 × T² KL"
            + (" (" + ", ".join(modules) + ")" if modules else " (T=2)")
        )
        lines.append(
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(v))
                for v in (
                    r["id"],
                    r["origin"],
                    *(
                        f"{r[k]:.5f}"
                        for k in (
                            "val_macro_f1",
                            "accuracy",
                            "macro_f1",
                            "accuracy_delta_0000",
                            "macro_f1_delta_0000",
                            "macro_f1_delta_ce",
                        )
                    ),
                    round(r["hours"], 2),
                    loss,
                )
            )
        )
    lines += [
        "</table><h2>Single-seed factorial effects</h2><table><tr><th>Term<th>Accuracy difference<th>Macro-F1 difference"
    ]
    for term, value in effects["accuracy"].items():
        lines.append(
            f"<tr><td>{term}<td>{value:+.6f}<td>{effects['macro_f1'][term]:+.6f}"
        )
    lines.append(
        "</table><p><a href='results.json'>Machine-readable results and loss parameters</a></p></html>"
    )
    (out / "report.html").write_text("\n".join(lines), encoding="utf-8")
    publish_index(
        study,
        "final",
        [p for p in out.iterdir() if p.is_file()]
        + [study / name for name in ("manifest.json", "selection.json", "queue.json")],
    )


def terminate_self():
    if os.environ.get("BIRDCAM_AUTO_TERMINATE", "0") != "1":
        return
    pod = os.environ["RUNPOD_POD_ID"]
    if not pod.isalnum():
        raise ValueError("Invalid Pod ID")
    req = Request(
        "https://api.runpod.io/v2/pods/" + pod,
        method="DELETE",
        headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]},
    )
    with urlopen(req, timeout=30) as response:
        print("Termination requested", response.status, flush=True)


def main():
    import torch
    from advanced_kd_worker import measure_gpu
    from ce_backbone_data import locked_rows
    from ce_backbone_train import configure_runtime

    expected_gpu = os.environ.get("BIRDCAM_EXPECTED_GPU", "NVIDIA GeForce RTX 4090")
    if expected_gpu not in {"NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 5090"}:
        raise ValueError("Unsupported study GPU")
    if not os.environ.get("RUNPOD_POD_ID") or not VOLUME.is_mount():
        raise RuntimeError("Expected RunPod with /workspace mounted")
    if measure_gpu()["gpu"] != expected_gpu:
        raise RuntimeError(f"Expected one {expected_gpu}")
    if ROOT.resolve() != VOLUME / "import/advanced-kd-50-inputs":
        raise RuntimeError("Unexpected input workdir")
    STUDY.mkdir(exist_ok=True)
    scratch = Path(os.environ.get("BIRDCAM_SCRATCH", "/tmp/birdcam-cache"))
    scratch.mkdir(parents=True, exist_ok=True)
    with FileLock(str(STUDY / ".supervisor.lock"), timeout=0):
        if not index_path(STUDY, "final").exists():
            prepare_inputs(VOLUME, Path("/opt/birdcam/pins"))
            configure_runtime()
            keys, rows = locked_rows()
            storage_check(STUDY, scratch, rows)
            sel = {
                "protocol": "pod-factorial-v1",
                "backbone": "convnext_tiny",
                "size": 384,
                "arm": "KD01",
                "activation_checkpointing": True,
                "seed": 42,
                "class_order": keys,
                "manifest_sha256": MANIFEST_SHA,
            }
            assert_or_write(STUDY / "selection.json", sel)
            path = STUDY / "manifest.json"
            code = {p.name: file_sha(p) for p in sorted(TOOLS.glob("*.py"))}
            if path.exists():
                manifest = read_json(path)
                if manifest["code"] != code or manifest["selection_sha256"] != file_sha(
                    STUDY / "selection.json"
                ):
                    raise ValueError("Study implementation or protocol changed")
            else:
                cells = decide_cells(
                    lambda m: audit_reference(
                        m, sel, rows, keys, STUDY, scratch, torch.device("cuda")
                    )
                )
                manifest = {
                    "selection_sha256": file_sha(STUDY / "selection.json"),
                    "code": code,
                    "cells": cells,
                    "seed": 42,
                    "backbone": "convnext_tiny",
                    "size": 384,
                    "dataset_sha256": MANIFEST_SHA,
                    "roster_sha256": ROSTER_SHA,
                    "split_counts": {s: len(rs) for s, rs in rows.items()},
                    "teacher_sha256": TEACHER_SHA,
                    "global_targets_sha256": CACHE_SHA,
                    "vanilla": {"temperature": 2, "ce": 1, "logit": 0.5, "relation": 0},
                    "index_sha256": {
                        p.stem: file_sha(p)
                        for p in Path("/opt/birdcam/pins").glob("*.json")
                    },
                    "planned_trainings": sum(
                        d["origin"] == "train" for d in cells.values()
                    ),
                    "gpu": expected_gpu,
                }
                write_json(path, manifest)

            def publish(m):
                publish_cell(STUDY, m, manifest["cells"][m], keys, rows["val"])

            for m in CELLS:
                if manifest["cells"][m]["origin"] == "reused" and not verify_index(
                    STUDY, experiment(m)
                ):
                    publish(m)
            subprocess.run(
                [
                    "birdcam-teacher",
                    "src/tools/factorial_local_cache.py",
                    "--device",
                    "cuda",
                ],
                check=True,
            )
            schedule(
                STUDY,
                scratch,
                [m for m in CELLS if manifest["cells"][m]["origin"] != "reused"],
                lambda m: verify_index(STUDY, experiment(m)),
                publish,
                slots=3 if expected_gpu == "NVIDIA GeForce RTX 5090" else 2,
            )
            report(STUDY, scratch, manifest, keys, rows["test"], torch.device("cuda"))
        for unit in [experiment(m) for m in CELLS] + ["final"]:
            if not verify_index(STUDY, unit):
                raise ValueError(f"Missing export {unit}")
        terminate_self()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
