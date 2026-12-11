"""Bind the 2^5 BirdCam design to the validation-selected 50-species training recipes."""

import hashlib
import itertools
import json
import math
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "bird_baseline/experiments/expansion-50-birdtrace-kd"
STUDY = LEGACY.with_name("expansion-50-factorial")
MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
TAXONOMY = ROOT / "configs/species-50.json"
CACHE = ROOT / "workspace/birdtrace-kd-cache/expansion-50/full"
MODULES = ("sdd", "ctkd", "logit_standardization", "eakd")
ARMS = ("KD00", "KD01", "KD02", "KD03")
IDS = tuple("KD" + "".join(bits) for bits in itertools.product("01", repeat=5))
DEFAULTS = {
    "sdd": {"scales": [2, 4], "complementary_weight": 2.0},
    "ctkd": {"temperature_min": 1.0, "temperature_max": 21.0, "lr": 0.001},
    "logit_standardization": {"epsilon": 1e-7},
    "eakd": {"entropy_temperature": 3.0, "entropy_source": "raw_global_logits"},
}


def read_json(path):
    return json.loads(Path(path).read_bytes())


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf8"
    ) as tmp:
        name = tmp.name
        try:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
        except BaseException:
            tmp.close()
            os.unlink(name)
            raise
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def choose_b1(candidates):
    """Apply the original candidate order and validation-only rank after all three finish."""
    if any(candidates[arm]["status"] != "complete" for arm in ARMS[1:]):
        return None

    def rank(arm):
        scores = candidates[arm]["selected_epoch"]
        return scores["macro_f1"], -scores["loss"]

    return max(ARMS[1:], key=rank)


def validation_identities(path, classes, expected_hash):
    """Collect only ordered validation identities from the same bytes whose hash is pinned."""
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] == "val":
                index = row["class_index"]
                if (
                    not 0 <= index < len(classes)
                    or classes[index] != row["training_label"]
                ):
                    raise ValueError(
                        "Validation class index differs from the 50-species roster"
                    )
                rows.append(
                    (
                        row["photo_id"],
                        row["group_id"],
                        row["sha256"],
                        row["training_label"],
                    )
                )
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Legacy controls differ from {path}")
    return rows


def replay_validation(path, identities, classes, validation):
    predictions = read_json(path)
    if len(predictions) != len(identities) or len(predictions) != validation["images"]:
        raise ValueError(f"Validation prediction count differs in {path}")
    lookup = {label: index for index, label in enumerate(classes)}
    confusion = [[0] * len(classes) for _ in classes]
    for i, (expected, row) in enumerate(zip(identities, predictions, strict=True)):
        actual = (row["photo_id"], row["group_id"], row["sha256"], row["true_label"])
        if actual != expected or row["predicted_label"] not in lookup:
            raise ValueError(
                f"Validation prediction identity, order or class differs at row {i} in {path}"
            )
        confusion[lookup[row["true_label"]]][lookup[row["predicted_label"]]] += 1
    correct = sum(counts[i] for i, counts in enumerate(confusion))
    accuracy = correct / len(predictions)
    macro_f1 = sum(
        2 * counts[i] / max(1, sum(counts) + sum(col[i] for col in confusion))
        for i, counts in enumerate(confusion)
    ) / len(classes)
    if (
        confusion != validation["confusion_true_rows_predicted_columns"]
        or correct != validation["correct"]
        or not math.isclose(accuracy, validation["accuracy"], rel_tol=0, abs_tol=1e-7)
        or not math.isclose(macro_f1, validation["macro_f1"], rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError(
            f"Validation predictions disagree with archived scores in {path}"
        )
    return {
        "images": len(predictions),
        "correct": correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def scan_baselines():
    controls = read_json(LEGACY / "controls.json")
    calibration = read_json(LEGACY / "calibration.json")
    roster = read_json(TAXONOMY)["classes"]
    cached = read_json(CACHE / "cache.json")["identity"]
    counts = {s: sum(v.values()) for s, v in controls["split_images_by_class"].items()}
    if (
        controls["run_fingerprint"]
        != "2254bd3200a75fb1f027acaeb777b8f28ea04ced649292280b9d3b9840e3d826"
        or calibration["run_fingerprint"] != controls["run_fingerprint"]
        or calibration["split"] != "train"
        or controls["test_used_for_selection"] is not False
        or controls["selection"]
        != "maximum validation macro-F1 then minimum validation CE"
        or counts != {"train": 60000, "val": 4455, "test": 4451}
        or len(roster) != 50
        or controls["class_order"] != [r["key"] for r in roster]
        or [r["index"] for r in roster] != list(range(50))
        or cached["class_keys"] != controls["class_order"]
        or cached["native_indices"] != [r["native_index"] for r in roster]
        or (calibration["temperature"], calibration["alpha"], calibration["beta"])
        != (2, 0.5, 10)
    ):
        raise ValueError(
            "Wrong legacy run, taxonomy, training budget, selection or calibration"
        )
    for path, key in (
        (TAXONOMY, "taxonomy_sha256"),
        (CACHE / "cache.json", "cache_metadata_sha256"),
    ):
        if file_sha(path) != controls[key]:
            raise ValueError(f"Legacy controls differ from {path}")
    identities = validation_identities(
        MANIFEST, controls["class_order"], controls["manifest_sha256"]
    )
    candidates = {}
    for arm in ARMS:
        metrics, weights = (LEGACY / arm / p for p in ("metrics.json", "weights.pt"))
        if not metrics.exists() and not weights.exists():
            candidates[arm] = {"status": "pending"}
            continue
        report = read_json(metrics)
        selected, val = report["selected_epoch"], report["validation"]
        knobs = {
            "temperature": 2.0,
            "alpha": 0.5 if arm in ("KD01", "KD03") else 0.0,
            "beta": 10.0 if arm in ("KD02", "KD03") else 0.0,
        }
        if (
            report["variant"] != arm
            or report["run_fingerprint"] != controls["run_fingerprint"]
            or report["manifest_sha256"] != controls["manifest_sha256"]
            or report["coefficients"] != knobs
            or report["weights_sha256"] != file_sha(weights)
            or val["images"] != counts["val"]
            or set(val["per_class"]) != set(controls["class_order"])
            or any(
                not math.isfinite(val[k])
                or not math.isclose(selected[k], val[k], rel_tol=1e-5, abs_tol=2e-6)
                for k in ("macro_f1", "loss", "accuracy")
            )
        ):
            raise ValueError(
                f"Invalid completed checkpoint or validation record for {arm}"
            )
        replay_validation(
            LEGACY / arm / "val_predictions.json",
            identities,
            controls["class_order"],
            val,
        )
        candidates[arm] = {
            "status": "complete",
            "metrics": metrics.relative_to(ROOT).as_posix(),
            "checkpoint": weights.relative_to(ROOT).as_posix(),
            "weights_sha256": report["weights_sha256"],
            "coefficients": knobs,
            "selected_epoch": selected,
            "validation": {
                k: val[k] for k in ("images", "correct", "accuracy", "macro_f1", "loss")
            },
        }
    if candidates["KD00"]["status"] != "complete":
        raise ValueError("50-species CE reference is missing")
    b1 = choose_b1(candidates)
    if b1 is not None:
        selection = LEGACY / "selected.json"
        if selection.exists() and read_json(selection)["validation_selected_kd"] != b1:
            raise ValueError("Legacy selection disagrees with validation records")
    shared = {
        k: controls[k]
        for k in (
            "manifest_sha256",
            "taxonomy_sha256",
            "cache_metadata_sha256",
            "batch_size",
            "probe_epochs",
            "max_ft_epochs",
            "patience",
            "optimizer",
            "probe_lr",
            "backbone_lr",
            "head_ft_lr",
            "weight_decay",
            "selection",
        )
    }
    shared.update(
        legacy_run_fingerprint=controls["run_fingerprint"],
        class_count=50,
        split_counts=counts,
        initialization_pretrained_sha256="7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f",
        teacher_sha256=cached["teacher_sha256"],
        teacher_revision=cached["revision"],
        student_input_size=224,
        teacher_input_size=384,
        scheduler="constant within stage",
    )
    return {
        "schema_version": 1,
        "source_directory": LEGACY.relative_to(ROOT).as_posix(),
        "controls": controls,
        "controls_sha256": file_sha(LEGACY / "controls.json"),
        "calibration_sha256": file_sha(LEGACY / "calibration.json"),
        "study_controls": shared,
        "candidates": candidates,
        "baselines": {
            "B0": {"source_experiment": "KD00", "status": "frozen"},
            "B1": {"source_experiment": b1, "status": "frozen" if b1 else "pending"},
        },
        "selection_policy": controls["selection"],
        "test_used_for_selection": False,
        "mode": "training_recipe",
        "historical_results_used_as_factorial_cells": False,
    }


def reconcile_registry(previous, current):
    for key in ("study_controls", "controls_sha256", "calibration_sha256"):
        if previous[key] != current[key]:
            raise ValueError(f"Locked baseline evidence changed: {key}")
    for arm, old in previous["candidates"].items():
        if old["status"] == "complete" and old != current["candidates"][arm]:
            raise ValueError(f"Published legacy result changed for {arm}")
    for selector, old in previous["baselines"].items():
        if old["status"] == "frozen" and old != current["baselines"][selector]:
            raise ValueError(f"Frozen {selector} cannot change during the study")


def parse_id(experiment_id):
    if not isinstance(experiment_id, str) or not re.fullmatch(
        r"KD[01]{5}", experiment_id
    ):
        raise ValueError(
            f"Expected KD followed by five bits, received {experiment_id!r}"
        )
    return {
        m: b == "1" for m, b in zip(MODULES, experiment_id[2:6])
    }, "B" + experiment_id[-1]


def config_id(config):
    enabled = [config["distillation"][m]["enabled"] for m in MODULES]
    base = config["baseline"]["selector"]
    if base not in ("B0", "B1") or any(type(b) is not bool for b in enabled):
        raise ValueError("Expected a baseline selector and four boolean module flags")
    return "KD" + "".join(str(int(b)) for b in enabled) + base[-1]


def method_profile(overrides=None):
    # The initial factorial fixes these settings across cells. Follow-up studies
    # may change scalar method parameters in a separate directory.
    values = deepcopy(DEFAULTS)
    for module, options in (overrides or {}).items():
        if module not in values or not isinstance(options, dict):
            raise ValueError(f"Unknown module {module}")
        for key, val in options.items():
            if (
                key not in values[module]
                or type(values[module][key]) is not float
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError(f"Unsupported method setting {module}.{key}")
            values[module][key] = float(val)
    if values["ctkd"]["temperature_min"] >= values["ctkd"]["temperature_max"]:
        raise ValueError("CTKD bounds must increase")
    return values


def make_config(experiment_id, registry, seed=42, profile=None):
    flags, selector = parse_id(experiment_id)
    base = registry["baselines"][selector]
    source = base["source_experiment"]
    profile = deepcopy(DEFAULTS if profile is None else profile)
    run_id = f"{experiment_id}_seed{seed}"
    if profile != DEFAULTS:
        run_id += "_" + fingerprint(profile)[:12]
    distillation = {m: dict(profile[m], enabled=flags[m]) for m in MODULES}
    inherited_logit = source in ("KD01", "KD03") if source else None
    relation = source in ("KD02", "KD03") if source else None
    distillation.update(
        ce_weight=1.0,
        logit_weight=0.5,
        default_temperature=2.0,
        logit_enabled=any(flags.values()) or inherited_logit,
        relation_loss={
            "inherit_from_baseline": True,
            "enabled": relation,
            "weight": 10.0,
        },
    )
    return {
        "experiment": {"id": experiment_id, "seed": seed, "run_id": run_id},
        "baseline": dict(base, selector=selector, mode="training_recipe"),
        "distillation": distillation,
        "study_controls": dict(registry["study_controls"], method_profile=profile),
    }


def validate_config(config):
    exp, base, kd = config["experiment"], config["baseline"], config["distillation"]
    flags, selector = parse_id(exp["id"])
    if config_id(config) != exp["id"]:
        raise ValueError("Experiment ID and module configuration disagree")
    source = base["source_experiment"]
    if (
        base["status"] != "frozen"
        or base["mode"] != "training_recipe"
        or source not in (("KD00",) if selector == "B0" else ARMS[1:])
    ):
        raise ValueError(f"{selector} has no frozen 50-class training recipe")
    if type(exp["seed"]) is not int or not 0 <= exp["seed"] < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    expected = any(flags.values()) or source in ("KD01", "KD03")
    if (
        kd["logit_enabled"] is not expected
        or kd["relation_loss"]
        != {
            "inherit_from_baseline": True,
            "enabled": source in ("KD02", "KD03"),
            "weight": 10.0,
        }
        or (kd["ce_weight"], kd["logit_weight"], kd["default_temperature"])
        != (1.0, 0.5, 2.0)
    ):
        raise ValueError(
            "Loss branches or legacy coefficients disagree with the recipe"
        )
    profile = config["study_controls"]["method_profile"]
    if {
        m: {k: v for k, v in kd[m].items() if k != "enabled"} for m in MODULES
    } != profile:
        raise ValueError("Method configuration differs from the study profile")
    expected_run = f"{exp['id']}_seed{exp['seed']}"
    if profile != DEFAULTS:
        expected_run += "_" + fingerprint(profile)[:12]
    if exp["run_id"] != expected_run:
        raise ValueError("Run ID does not match seed and method settings")
