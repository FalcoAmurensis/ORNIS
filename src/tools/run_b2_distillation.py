"""Register the strongest eligible BirdCam CE backbone and run matched BirdTrace KD arms."""

from study_documents import study_document, receipt_document


import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

from run_ce_backbones import (
    INITIAL,
    MANIFEST,
    ROOT,
    SEEDS,
    WEIGHTS,
    assert_or_write,
    read,
    sha,
    write_json,
)
from run_ce_backbones import STUDY as CE_STUDY

STUDY = ROOT / "bird_baseline/experiments/expansion-50-b2-distillation"
REGISTER = ROOT / "bird_baseline/B2.lock.json"
METRICS_REPORT = ROOT / "doc/b2-candidate-review.md"
METRICS_RECEIPT = Path("evaluation/metrics-review.json")
TEACHER = ROOT / "workspace/birdtrace-kd-cache/expansion-50/full"
HISTORICAL = ROOT / "bird_baseline/experiments/expansion-50-birdtrace-kd"
ELIGIBLE = ("mobilenet_v2", "efficientnet_b0", "efficientnet_b2", "efficientnet_b3")
BACKBONES = (*INITIAL, "efficientnet_b3")
CE_STUDY_FILE = "study-15.json"
CE_SELECTION_FILE = "selection-15.json"
CE_COUNT = len(BACKBONES) * len(SEEDS)
ARMS = ("KD01B2", "KD02B2", "KD03B2")
DEFAULT_METRIC = "test-top1"
BASIS = "maximum total fixed offline test correct across CE seeds 42,43,44, then maximum mean validation Macro-F1, minimum mean validation CE, fixed eligible order"
PINNED_MANIFEST = "03540ab9b01f9e2efc2c404facd33e0cd4b27add3f48e9963dba8d127599c5b7"
PINNED_CACHE = "201fb259f5f75db0d80caba20391aff12fca69f272b92e3156cbce9b2c44fa0b"
PINNED_CALIBRATION = "cc6c59b791b0b5bf06c2806568053a66b061073e28113534c8a1487eca775e44"
PINNED_TEACHER = "0f2c02591ac1e85146b8964d33a174f29ecfb52334bf42e3e3bcf91743a46e31"


def location(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def progress(study, stage, **fields):
    record = dict(
        stage=stage,
        updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **fields,
    )
    write_json(study / "progress.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def ce_progress(ce_study):
    path = ce_study / "progress.json"
    return read(path) if path.exists() else {"stage": "pending"}


class ReviewPending(RuntimeError):
    """The user has reserved the registration decision for personal review."""


def hold_marker(study, registration_path):
    # A separate output directory cannot bypass a hold on the permanent project B2.
    scope = STUDY if registration_path.resolve() == REGISTER.resolve() else study
    return scope / "review-hold.json"


def check_hold(marker, review=None):
    if marker is None or not marker.exists():
        return
    record = read(marker)
    if record.get("status") == "waiting-for-user":
        raise ReviewPending(
            "B2 registration and KD are on hold until the user reviews the candidate report"
        )
    if record.get("status") != "released-by-user" or not record.get("approved"):
        raise ValueError("Unrecognized personal review hold state")
    if review is not None and record["approved"] != review_approval(review):
        raise ReviewPending(
            "The released report, selection or publication receipt changed; user review is required"
        )


def review_approval(review):
    return {
        key: review[key]
        for key in ("report_sha256", "selection_sha256", "receipt_sha256")
    }


def set_review_state(action, study, ce_study, registration_path, report, requested):
    from filelock import FileLock

    marker = hold_marker(study, registration_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    scope = {
        "schema_version": 1,
        "ce_study": location(ce_study),
        "registration": location(registration_path),
        "report_path": location(report),
    }
    with FileLock(str(marker) + ".lock"):
        old = read(marker) if marker.exists() else None
        if old and "report_path" in old:
            old["report_path"] = location(receipt_document(old["report_path"]))
        if old and any(old.get(key) != value for key, value in scope.items()):
            raise ValueError(
                "Personal review hold belongs to another CE study, report or B2 registration"
            )
        if action == "hold-for-review":
            if not old or old["status"] != "waiting-for-user":
                write_json(
                    marker,
                    {
                        **scope,
                        "status": "waiting-for-user",
                        "held_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
            progress(
                study,
                "waiting-for-user",
                hold=location(marker),
                ce_progress=ce_progress(ce_study),
                required_review=location(report),
            )
            return
        if not old:
            raise ValueError("B2 has no personal review hold to release")
        if ce_progress(ce_study) != {"stage": "complete", "checkpoints": CE_COUNT}:
            raise ValueError(
                "Personal review release requires the completed 15-checkpoint CE evaluation"
            )
        review = verified_metrics_review(ce_study, report)
        if requested != review_approval(review):
            raise ValueError(
                "Explicit release must match the reviewed report, CE selection and publication receipt"
            )
        if old.get("status") != "released-by-user" or old.get("approved") != requested:
            write_json(
                marker,
                {
                    **scope,
                    "status": "released-by-user",
                    "approved": requested,
                    "held_utc": old["held_utc"],
                    "released_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
        progress(study, "review-released", hold=location(marker), approved=requested)


def verified_metrics_review(ce_study, report):
    """Bind the published review to this 15-cell selection and its final diagnostics."""
    receipt_path = ce_study / METRICS_RECEIPT
    if not report.is_file() or not receipt_path.is_file():
        raise FileNotFoundError(
            "Final CE candidate review and its publication receipt are required"
        )
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    results = ce_study / "evaluation/study-results.json"
    diagnostics = ce_study / "evaluation/diagnostics/metrics.json"
    binding = {
        "schema_version": 1,
        "status": "complete",
        "report_sha256": sha(report),
        "study_sha256": sha(ce_study / CE_STUDY_FILE),
        "selection_sha256": sha(ce_study / CE_SELECTION_FILE),
        "results_sha256": sha(results),
        "diagnostics_sha256": sha(diagnostics),
    }
    if (
        not report.stat().st_size
        or receipt_document(receipt.get("report_path", "")) != report
        or any(receipt.get(key) != value for key, value in binding.items())
    ):
        raise ValueError(
            "Published candidate review differs from the report, diagnostics, selection, or CE results"
        )
    recorded = read(diagnostics)
    if any(
        recorded.get(key) != binding[source]
        for key, source in (
            ("study_sha256", "study_sha256"),
            ("selection_sha256", "selection_sha256"),
            ("ce_results_sha256", "results_sha256"),
        )
    ):
        raise ValueError("Candidate review diagnostics describe different CE results")
    return {
        "report_path": location(report),
        "receipt_path": location(receipt_path),
        "receipt_sha256": hashlib.sha256(raw).hexdigest(),
        **binding,
    }


def wait_for_ce(
    study, ce_study, enabled, metric, seeds, report=METRICS_REPORT, marker=None
):
    previous = None
    while True:
        check_hold(marker)
        current = ce_progress(ce_study)
        stage = "waiting-for-ce"
        if current.get("stage") == "complete":
            count = current.get("checkpoints")
            if count == CE_COUNT:
                if report.is_file() and (ce_study / METRICS_RECEIPT).is_file():
                    verified_metrics_review(ce_study, report)
                    return
                stage = "waiting-for-metrics-review"
            elif count != 12:
                raise ValueError(
                    f"CE completion receipt must contain {CE_COUNT} checkpoints"
                )
        if not enabled:
            if stage == "waiting-for-metrics-review":
                raise FileNotFoundError(
                    "Final CE candidate review and its publication receipt are required"
                )
            raise RuntimeError(f"CE evaluation has not completed: {current}")
        if (stage, current) != previous:
            progress(
                study,
                stage,
                ce=location(ce_study),
                ce_progress=current,
                selection_metric=metric,
                requested_seeds=seeds,
                required_ce_checkpoints=CE_COUNT,
                required_review=location(report),
                required_review_receipt=location(ce_study / METRICS_RECEIPT),
            )
            previous = (stage, current)
        time.sleep(60)


def choose(candidates):
    """Choose by integer correct counts, deterministic tie breaks and a fixed eligibility list."""

    def rank(name):
        item = candidates[name]
        return (
            -item["test_correct_total"],
            -item["mean_validation_macro_f1"],
            item["mean_validation_ce"],
            ELIGIBLE.index(name),
        )

    return min(ELIGIBLE, key=rank)


def registration(ce_study, report=METRICS_REPORT, marker=None):
    if marker is None and ce_study.resolve() == CE_STUDY.resolve():
        marker = hold_marker(STUDY, REGISTER)
    check_hold(marker)
    import numpy as np
    from ce_backbone_analysis import FIELD_BOXES_SHA, _check_inputs

    if ce_progress(ce_study) != {"stage": "complete", "checkpoints": CE_COUNT}:
        raise ValueError(
            f"CE registration requires its completed {CE_COUNT}-checkpoint evaluation"
        )
    review = verified_metrics_review(ce_study, report)
    check_hold(marker, review)
    selection_path = ce_study / CE_SELECTION_FILE
    frozen = read(selection_path)
    study_sha, selection_sha = sha(ce_study / CE_STUDY_FILE), sha(selection_path)
    if frozen["study_sha256"] != study_sha:
        raise ValueError("Expanded CE selection does not match the 15-cell study")
    if frozen["manifest_sha256"] != PINNED_MANIFEST:
        raise ValueError("Unrecognized 50-species source manifest in CE selection")
    cells, rows, metrics = _check_inputs(ce_study, MANIFEST, frozen)
    if set(cells) != {(name, seed) for name in BACKBONES for seed in SEEDS}:
        raise ValueError(
            "B2 selection requires five completed backbones at all three CE seeds"
        )
    result_path = ce_study / "evaluation/study-results.json"
    report_path = study_document(ce_study / "evaluation/report.md", original=True)
    summary = read(result_path)
    if (
        not report_path.stat().st_size
        or summary["manifest_sha256"] != PINNED_MANIFEST
        or summary["class_order"] != frozen["class_order"]
        or summary["seeds"] != list(SEEDS)
        or summary["test_photos"] != len(rows)
        or summary["field_detector"]["boxes_sha256"] != FIELD_BOXES_SHA
        or summary["study_sha256"] != study_sha
        or summary["selection_sha256"] != selection_sha
        or set(summary["scores"]) != set(BACKBONES)
    ):
        raise ValueError("CE evaluation report does not describe the locked study")
    targets = np.asarray([r["class_index"] for r in rows])
    photo_ids = np.asarray([str(r["photo_id"]) for r in rows])
    candidates, references = {}, {}
    for name in BACKBONES:
        per_seed, refs = [], {}
        for seed in SEEDS:
            entry = cells[name, seed]
            record = metrics[name, seed]
            dest = ce_study / "evaluation/runs" / f"{name}-s{seed}"
            receipt = read(dest / "receipt.json")
            binding = {
                "backbone": name,
                "seed": seed,
                "class_order": frozen["class_order"],
                "weights_sha256": entry["weights_sha256"],
                "manifest_sha256": PINNED_MANIFEST,
                "field_boxes_sha256": FIELD_BOXES_SHA,
            }
            if (
                any(receipt[key] != value for key, value in binding.items())
                or receipt["metrics_sha256"] != sha(dest / "metrics.json")
                or receipt["predictions_sha256"] != sha(dest / "predictions.npz")
            ):
                raise ValueError(f"CE evaluation receipts changed: {name}/{seed}")
            score = read(dest / "metrics.json")["offline"]
            with np.load(dest / "predictions.npz", allow_pickle=False) as pred:
                logits = pred["offline_logits"]
                if (
                    not np.array_equal(pred["photo_id"], photo_ids)
                    or not np.array_equal(pred["labels"], targets)
                    or not np.array_equal(pred["class_order"], frozen["class_order"])
                    or logits.shape != (len(rows), len(frozen["class_order"]))
                    or not np.isfinite(logits).all()
                ):
                    raise ValueError(
                        f"Fixed test membership/logits differ for {name}/{seed}"
                    )
                correct = int((logits.argmax(axis=1) == targets).sum())
            if score["n"] != len(rows) or score["correct"] != correct:
                raise ValueError(
                    f"Fixed test Top-1 differs from predictions for {name}/{seed}"
                )
            val = record["validation"]
            per_seed.append(
                {
                    "seed": seed,
                    "test_correct": correct,
                    "validation_correct": val["correct"],
                    "validation_macro_f1": val["macro_f1"],
                    "validation_ce": val["loss"],
                }
            )
            if not (
                val["images"] == 4455
                and all(math.isfinite(val[k]) for k in ("macro_f1", "loss"))
            ):
                raise ValueError(f"Invalid frozen validation score for {name}/{seed}")
            refs[str(seed)] = {
                **entry,
                "weights": location(ce_study / entry["run_dir"] / entry["weights"]),
                "metrics": location(ce_study / entry["run_dir"] / "metrics.json"),
                "evaluation_receipt_sha256": sha(dest / "receipt.json"),
            }
        offline = summary["scores"][name]["offline"]
        counts = [s["test_correct"] for s in per_seed]
        if (
            counts != offline["correct_per_seed"]
            or offline["n"] != len(rows)
            or not math.isclose(
                offline["mean_accuracy"],
                sum(counts) / (len(SEEDS) * len(rows)),
                abs_tol=1e-12,
            )
        ):
            raise ValueError(f"CE report and paired test predictions differ for {name}")
        candidates[name] = {
            "eligible": name in ELIGIBLE,
            "test_correct_total": sum(counts),
            "test_decisions": len(SEEDS) * len(rows),
            "mean_test_top1": sum(counts) / (len(SEEDS) * len(rows)),
            "validation_correct_total": sum(s["validation_correct"] for s in per_seed),
            "mean_validation_macro_f1": sum(s["validation_macro_f1"] for s in per_seed)
            / len(SEEDS),
            "mean_validation_ce": sum(s["validation_ce"] for s in per_seed)
            / len(SEEDS),
            "by_seed": per_seed,
        }
        references[name] = refs
    backbone = choose(candidates)
    return {
        "schema_version": 1,
        "model_id": "B2",
        "backbone": backbone,
        "recipe": "CE",
        "eligible": list(ELIGIBLE),
        "excluded": ["convnext_tiny"],
        "ce_seeds": list(SEEDS),
        "selection_metric": DEFAULT_METRIC,
        "selection_basis": BASIS,
        "test_used_for_b2_selection": True,
        "canonical_seed": 42,
        "weights": references[backbone]["42"]["weights"],
        "weights_sha256": references[backbone]["42"]["weights_sha256"],
        "ce_references": references[backbone],
        "class_order": frozen["class_order"],
        "manifest_sha256": PINNED_MANIFEST,
        "ce_study": location(ce_study),
        "ce_study_file": CE_STUDY_FILE,
        "ce_study_sha256": study_sha,
        "ce_selection_file": CE_SELECTION_FILE,
        "ce_selection_sha256": selection_sha,
        "ce_report_sha256": sha(report_path),
        "ce_results_sha256": sha(result_path),
        "candidate_review": review,
        "candidates": candidates,
    }


def initialization(backbone):
    if backbone == "efficientnet_b3":
        from ce_backbone_b3 import WEIGHTS_SHA256, WEIGHTS_URL

        return WEIGHTS_URL.rsplit("/", 1)[-1], WEIGHTS_SHA256
    return INITIAL[backbone]


def training_spec(lock, registration_path, seeds):
    controls = read(HISTORICAL / "controls.json")
    calibration = HISTORICAL / "calibration.json"
    meta = TEACHER / "cache.json"
    teacher_model = ROOT / "workspace/models/birdtrace-fastvit-ma36/model.onnx"
    init_name, init_digest = initialization(lock["backbone"])
    if (
        sha(meta) != PINNED_CACHE
        or sha(calibration) != PINNED_CALIBRATION
        or sha(teacher_model) != PINNED_TEACHER
        or sha(WEIGHTS / init_name) != init_digest
    ):
        raise ValueError(
            "Pinned BirdTrace cache, calibration, model or ImageNet initialization changed"
        )
    cache = read(meta)
    coeff = read(calibration)
    if (
        controls["run_fingerprint"] != coeff["run_fingerprint"]
        or controls["cache_metadata_sha256"] != PINNED_CACHE
        or controls["manifest_sha256"] != PINNED_MANIFEST
        or cache["identity"]["teacher_sha256"] != PINNED_TEACHER
        or cache["identity"]["manifest_sha256"] != PINNED_MANIFEST
        or cache["identity"]["class_keys"] != lock["class_order"]
        or coeff["split"] != "train"
        or [coeff[k] for k in ("temperature", "alpha", "beta")] != [2, 0.5, 10]
    ):
        raise ValueError(
            "Historical 50-species train-only calibration is not the pinned CE/KD experiment"
        )
    return {
        "model_id": "B2",
        "backbone": lock["backbone"],
        "registration": location(registration_path),
        "registration_sha256": sha(registration_path),
        "ce_study_file": lock["ce_study_file"],
        "ce_study_sha256": lock["ce_study_sha256"],
        "ce_selection_file": lock["ce_selection_file"],
        "ce_selection_sha256": lock["ce_selection_sha256"],
        "candidate_review": lock["candidate_review"],
        "class_order": lock["class_order"],
        "manifest_sha256": PINNED_MANIFEST,
        "selection_metric": lock["selection_metric"],
        "selection_basis": lock["selection_basis"],
        "test_used_for_b2_selection": lock["test_used_for_b2_selection"],
        "seeds": list(seeds),
        "variants": list(ARMS),
        "checkpoint_selection": "maximum validation Macro-F1, then minimum validation CE",
        "initialization": {
            "path": location(WEIGHTS / init_name),
            "sha256": init_digest,
            "head": "seed-specific random initialization",
        },
        "student_input": 224,
        "teacher_input": 384,
        "batch_size": 32,
        "probe_epochs": 24,
        "ft_epochs": 30,
        "patience": 5,
        "teacher": {
            "path": location(teacher_model),
            "sha256": PINNED_TEACHER,
            "cache": location(TEACHER),
            "cache_metadata_sha256": PINNED_CACHE,
            "revision": cache["identity"]["revision"],
        },
        "calibration": {
            "source": location(calibration),
            "sha256": PINNED_CALIBRATION,
            "split": "train",
        },
        "coefficients": {
            arm: {
                "temperature": 2,
                "alpha": 0 if arm == "KD02B2" else 0.5,
                "beta": 0 if arm == "KD01B2" else 10,
            }
            for arm in ARMS
        },
        "training_source_sha256": {
            name: sha(ROOT / "src/tools" / name)
            for name in (
                "ce_backbone_kd_train.py",
                "ce_backbone_train.py",
                "ce_backbone_data.py",
                "birdtrace_kd_loss.py",
                "expanded_kd_cache.py",
                "ce_backbone_b3.py",
            )
        },
    }


def publish_registration(study, registration_path, lock):
    """Both the permanent alias and the study-local copy refer to the same selected weights."""
    from filelock import FileLock

    registration_path.parent.mkdir(parents=True, exist_ok=True)
    local = study / "B2.lock.json"
    marker = hold_marker(study, registration_path)
    with (
        FileLock(str(marker) + ".lock"),
        FileLock(str(registration_path) + ".registration.lock"),
    ):
        review = lock["candidate_review"]
        check_hold(marker, review)
        if (
            verified_metrics_review(
                ROOT / lock["ce_study"], receipt_document(review["report_path"])
            )
            != review
        ):
            raise ValueError(
                "Candidate review changed after ranking and before B2 registration"
            )
        if local.is_file() and read(local) != lock:
            raise ValueError("Existing study-local B2 registration differs")
        assert_or_write(registration_path, lock)
        if not local.exists():
            tmp = study / ".B2.lock.json.tmp"
            tmp.write_bytes(registration_path.read_bytes())
            tmp.replace(local)
        if sha(local) != sha(registration_path):
            raise ValueError("B2 registrations have different file hashes")


def cells(seeds):
    for seed in seeds:
        for arm in ARMS:
            yield arm, seed, f"runs/{arm}_seed{seed}"


def freeze(study, spec):
    fingerprint = sha(study / "study.json")
    entries = []
    for arm, seed, folder in cells(spec["seeds"]):
        path = study / folder / "metrics.json"
        state = read(path)
        if (
            state["status"] != "completed"
            or state["arm"] != arm
            or state["backbone"] != spec["backbone"]
            or state["seed"] != seed
            or state["class_order"] != spec["class_order"]
            or state["study_fingerprint"] != fingerprint
            or state["coefficients"] != spec["coefficients"][arm]
            or state["weights_sha256"] != sha(study / folder / "weights.pt")
        ):
            raise ValueError(f"KD validation selection is inconsistent in {folder}")
        entries.append(
            {
                "variant": arm,
                "backbone": spec["backbone"],
                "seed": seed,
                "run_dir": folder,
                "weights": "weights.pt",
                "weights_sha256": state["weights_sha256"],
                "metrics_sha256": sha(path),
                "selected_epoch": state["selected_epoch"],
            }
        )
    frozen = {
        key: spec[key]
        for key in (
            "backbone",
            "seeds",
            "class_order",
            "manifest_sha256",
            "selection_metric",
            "selection_basis",
            "test_used_for_b2_selection",
            "registration_sha256",
            "ce_study_file",
            "ce_study_sha256",
            "ce_selection_file",
            "ce_selection_sha256",
            "candidate_review",
        )
    }
    frozen.update(study_sha256=fingerprint, runs=entries)
    assert_or_write(study / "selection.json", frozen)
    return frozen


def run(study, ce_study, scratch, registration_path, lock, seeds, device):
    import torch
    from ce_backbone_data import cached_pixels, locked_rows
    from ce_backbone_kd_analysis import evaluate_b2_kd
    from ce_backbone_kd_train import train_kd_run
    from ce_backbone_train import build_model

    if lock["backbone"] == "efficientnet_b3":
        from ce_backbone_b3 import register_b3

        register_b3()
    spec = training_spec(lock, registration_path, seeds)
    assert_or_write(study / "study.json", spec)
    fingerprint = sha(study / "study.json")
    device = torch.device(device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for the requested KD training")
    keys, all_rows = locked_rows()
    if keys != lock["class_order"]:
        raise ValueError("B2 class order differs from the locked KD dataset")
    rows = {s: all_rows[s] for s in ("train", "val")}
    del all_rows
    images = {s: cached_pixels(rows[s], ROOT, scratch / "pixels") for s in rows}
    for arm, seed, folder in cells(seeds):
        progress(study, "training", variant=arm, seed=seed, backbone=lock["backbone"])
        train_kd_run(
            arm=arm,
            backbone=lock["backbone"],
            seed=seed,
            rows=rows,
            keys=keys,
            images=images,
            output=study / folder,
            weights_path=ROOT / spec["initialization"]["path"],
            device=device,
            cache_dir=scratch / "features",
            fingerprint=fingerprint,
            teacher_cache=TEACHER,
        )
    del images
    frozen = freeze(study, spec)

    def load_model(entry):
        net = build_model(lock["backbone"], len(keys), seed=entry["seed"])
        net.load_state_dict(
            torch.load(
                study / entry["run_dir"] / entry["weights"],
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        return net.to(device).eval()

    progress(study, "evaluation", checkpoints=len(frozen["runs"]))
    evaluate_b2_kd(
        study, ce_study, MANIFEST, ROOT, frozen, load_model, device, batch_size=32
    )
    progress(
        study,
        "complete",
        checkpoints=len(frozen["runs"]),
        registration_sha256=sha(registration_path),
        selection_sha256=sha(study / "selection.json"),
        report_sha256=sha(study / "evaluation/report.md"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("register", "run", "status", "hold-for-review", "release-review"),
    )
    parser.add_argument(
        "--report-sha256",
        help="SHA-256 of the personally reviewed candidate report for explicit release",
    )
    parser.add_argument(
        "--selection-sha256",
        help="SHA-256 of the frozen CE selection for explicit release",
    )
    parser.add_argument(
        "--receipt-sha256",
        help="SHA-256 of the reviewed candidate report's publication receipt for explicit release",
    )
    parser.add_argument("--wait-for-ce", action="store_true")
    parser.add_argument("--ce-study", type=Path, default=CE_STUDY)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--registration", type=Path, default=REGISTER)
    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path(tempfile.gettempdir()) / "birdcam-ce-backbones-50",
    )
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[42])
    parser.add_argument(
        "--selection-metric", choices=(DEFAULT_METRIC,), default=DEFAULT_METRIC
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    requested = {
        "report_sha256": args.report_sha256,
        "selection_sha256": args.selection_sha256,
        "receipt_sha256": args.receipt_sha256,
    }
    if args.action == "release-review" and not all(requested.values()):
        parser.error(
            "release-review requires --report-sha256, --selection-sha256 and --receipt-sha256"
        )
    if args.action != "release-review" and any(requested.values()):
        parser.error("review digests apply only to release-review")
    study, ce_study, registration_path = (
        args.study.resolve(),
        args.ce_study.resolve(),
        args.registration.resolve(),
    )
    if args.seeds != [42]:
        parser.error(
            "the registered B2 distillation protocol requires exactly --seeds 42"
        )
    if (
        study.is_relative_to(ce_study)
        or ce_study.is_relative_to(study)
        or study.is_relative_to(HISTORICAL)
        or registration_path.is_relative_to(ce_study)
        or registration_path.is_relative_to(HISTORICAL)
    ):
        parser.error("use a separate KD study and registration path")
    if args.action == "status":
        state = (
            read(study / "progress.json")
            if (study / "progress.json").exists()
            else {"stage": "pending"}
        )
        marker = hold_marker(study, registration_path)
        print(
            json.dumps(
                {
                    "progress": state,
                    "ce": ce_progress(ce_study),
                    "registered": registration_path.is_file(),
                    "frozen": (study / "selection.json").is_file(),
                    "review_hold": read(marker) if marker.exists() else None,
                },
                indent=2,
            )
        )
        return
    from filelock import FileLock

    study.mkdir(parents=True, exist_ok=True)
    marker = hold_marker(study, registration_path)
    if args.action in ("hold-for-review", "release-review"):
        set_review_state(
            args.action, study, ce_study, registration_path, METRICS_REPORT, requested
        )
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with FileLock(study / ".study.lock", timeout=0):
        try:
            wait_for_ce(
                study,
                ce_study,
                args.wait_for_ce,
                args.selection_metric,
                args.seeds,
                marker=marker,
            )
            lock = registration(ce_study, marker=marker)
            publish_registration(study, registration_path, lock)
            print(
                f"Registered B2 = {lock['backbone']} ({lock['weights_sha256']})",
                flush=True,
            )
            if args.action == "run":
                check_hold(marker, lock["candidate_review"])
                run(
                    study,
                    ce_study,
                    args.scratch.resolve(),
                    registration_path,
                    lock,
                    args.seeds,
                    args.device,
                )
            elif not (study / "progress.json").exists() or read(
                study / "progress.json"
            ).get("stage") in (
                "waiting-for-ce",
                "waiting-for-metrics-review",
                "failed",
            ):
                progress(
                    study,
                    "registered",
                    backbone=lock["backbone"],
                    registration_sha256=sha(registration_path),
                )
        except ReviewPending as ex:
            progress(study, "waiting-for-user", hold=location(marker), reason=str(ex))
            raise SystemExit(str(ex)) from ex
        except Exception as ex:
            progress(study, "failed", error=f"{type(ex).__name__}: {ex}")
            raise


if __name__ == "__main__":
    main()
