"""Post-selection, student-only test of a B0 BirdTrace KD experiment."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from audit_detector_crop import decode, expand, letterbox, paired
from birdtrace_kd_cache import open_cache
from birdtrace_kd_taxonomy import load_mapping
from check_external_birds import LEDGER, RESEARCH, session
from evaluate_crop_retraining import read_offline, score, test_rows
from evaluate_phase_candidate import load_net
from train_baseline import (
    BATCH_SIZE,
    PREPROCESS,
    ROOT,
    WEIGHTS,
    digest,
    prepare,
    read_rgb,
    write_json,
)
from train_phase_experiments import rank
from verify_b0 import BOXES, file_sha256

ARMS = ("KD00", "KD01", "KD02", "KD03")
EXPERIMENT = ROOT / "bird_baseline/experiments/b0-birdtrace-kd"
TEACHER = (
    ROOT / "bird_baseline/experiments/birdtrace-fastvit-ma36-teacher/predictions.json"
)
TEACHER_SHA = "8e91d424a02219f899e5fd2ec9f8ff3785ef4b8acfc0a73b9f46ad7ad9a79882"
TEACHER_DIAGNOSTICS_SHA = (
    "092fdff8b9be50c8830996a5688dce988d76ab128ee5d397c1e49b237c566b50"
)
LEDGER_SHA = "f602e021f3e49edadddf41f6290d81f2db56bc9701b2fe8abdcfef40ff2ff4f5"
FT30 = EXPERIMENT.parent / (EXPERIMENT.name + "-ft30-p5")
FT30_HASHES = {
    "selected.json": "7053208b6564d4330c370a787e0aad32df05ec3ccbb73158650f0c6f8858a049",
    "postselection/metrics.json": "fd1406fdef5d874f731a67b64da8aabf197c1ecff6c3c2cf176887da32a416e5",
    "postselection/predictions.json": "9653a20e59cecf78a90e1a277b7496a8267d37673ac70111abe8b601716cfeda",
    "postselection/external_predictions.json": "b677b9ca4fd0fcf8dfdfa913f7c98238e3df3c14a49f798a9b60bc174421aaf4",
}


def read(path):
    return json.loads(path.read_bytes())


def checked(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"Verified input hash mismatch: {path}")
    return path


def protocol_arms(protocol):
    if protocol == "ft50-p7":
        return ("KD02", "KD03")
    if protocol in ("ft8", "ft30-p5"):
        return ARMS
    raise ValueError(f"Unsupported B0 fine-tuning protocol {protocol}")


def networks(folder, device, selection, classes, lock):
    protocol = selection.get("training_protocol", "ft8")
    arms = protocol_arms(protocol)
    expected = lock["sha256"][lock["object_manifest"]]
    if selection["manifest_sha256"] != expected:
        raise ValueError("Selection used another manifest")
    candidates = {c["variant"]: c for c in selection["candidates"]}
    if len(selection["candidates"]) != len(arms) or set(candidates) != set(arms):
        raise ValueError(f"{protocol} requires these validation-selected arms: {arms}")
    best = max(arms, key=lambda a: rank(candidates[a]["validation"]))
    kd = max(
        (a for a in arms if a != "KD00"),
        key=lambda a: rank(candidates[a]["validation"]),
    )
    if (
        selection["variant"] != best
        or selection["weights"] != candidates[best]["weights"]
        or selection["validation"] != candidates[best]["validation"]
        or selection["weights_sha256"] != candidates[best]["weights_sha256"]
        or selection["validation_selected_kd"] != kd
    ):
        raise ValueError("Combined validation winner is inconsistent")
    nets = {}
    for arm in arms:
        c = candidates[arm]
        package, metrics = (
            read(folder / arm / "model.json"),
            read(folder / arm / "metrics.json"),
        )
        if (
            c["weights"] != f"{arm}/weights.pt"
            or package["classes"] != classes
            or package["manifest_sha256"] != expected
            or package["weights_sha256"] != c["weights_sha256"]
            or metrics["variant"] != arm
            or metrics["weights_sha256"] != c["weights_sha256"]
            or metrics["run_fingerprint"] != selection["run_fingerprint"]
            or metrics.get("training_protocol", "ft8") != protocol
            or metrics["smoke"]
            or c["validation"] != metrics["selected_epoch"]
        ):
            raise ValueError(f"Changed selected checkpoint metadata for {arm}")
        nets[arm] = load_net(
            folder / c["weights"], c["weights_sha256"], classes, device
        )
    if protocol == "ft8":
        ref_path = lock["model_package"] + "/weights.pt"
        ref = load_net(ROOT / ref_path, lock["sha256"][ref_path], classes, device)
        frozen = ref.state_dict()
        if not all(
            torch.equal(frozen[k], v) for k, v in nets["KD00"].state_dict().items()
        ):
            raise ValueError("KD00 state tensors do not match the frozen B0 baseline")
    return nets


def external_rows(lock):
    ledger = read(checked(LEDGER, LEDGER_SHA))
    if ledger["v2_manifest_sha256"] != lock["sha256"][lock["raw_manifest"]]:
        raise ValueError("External review no longer matches the locked source corpus")
    raw_path = checked(ROOT / lock["raw_manifest"], ledger["v2_manifest_sha256"])
    raw = {
        r["photo_id"]: r
        for line in raw_path.read_bytes().splitlines()
        if (r := json.loads(line))
    }
    path = checked(
        ROOT / lock["object_manifest"], lock["sha256"][lock["object_manifest"]]
    )
    derived = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(derived) != 29010 or len({r["photo_id"] for r in derived}) != len(derived):
        raise ValueError("Unexpected B0 dataset")
    for r in derived:
        src = raw.get(r["photo_id"])
        if src and (
            r["source_sha256"] != src["sha256"]
            or any(r[k] != src[k] for k in ("split", "training_label", "group_id"))
        ):
            raise ValueError(
                "External review was performed against different source pixels"
            )
    training = [r for r in derived if r["split"] == "train"]
    if len(training) != 25200:
        raise ValueError("Unexpected B0 training set")
    sha = {r["source_sha256"] for r in training}
    ph = [int(r["source_phash"], 16) for r in training]
    sessions = {
        session(r["photographer"], r["observed_on"][:10])
        for r in training
        if r["photographer"]
    }
    canon = lambda url: (
        urlsplit(url).netloc.casefold().removeprefix("www."),
        urlsplit(url).path.rstrip("/"),
    )
    urls = {
        canon(r[k])
        for r in training
        for k in ("source_page", "photo_page", "media_url")
    }
    photo_ids = {int(r["photo_id"]) for r in training}
    obs_ids = {int(r["observation_id"]) for r in training}
    source_coverage = {}
    for label, subset in (
        ("original_v2", [r for r in training if r["photo_id"] in raw]),
        ("additions", [r for r in training if r["photo_id"] not in raw]),
    ):
        source_coverage[label] = {
            "training_images": len(subset),
            **{
                k: sum(bool(r.get(k)) for r in subset)
                for k in (
                    "source_sha256",
                    "source_phash",
                    "photo_id",
                    "observation_id",
                    "media_url",
                    "source_page",
                    "observed_on",
                    "photographer",
                )
            },
        }
    rows, images = [], []
    for r in ledger["records"]:
        if r["exclusion"] is not None:
            continue
        data = checked(RESEARCH / r["path"], r["sha"]).read_bytes()
        group = session(r["author"], r["date"])
        nearest = min((int(r["phash"], 16) ^ h).bit_count() for h in ph)
        direct_urls = {canon(r["source"]), canon(r["url"])}
        credit = " ".join([r["source"], r["url"], r.get("credit", "")]).lower()
        linked = re.findall(
            r"(?:[a-z0-9.-]*inaturalist[.a-z0-9-]*)/(photos|observations)/(\d+)", credit
        )
        matched_id = any(
            int(ident) in (photo_ids if typ == "photos" else obs_ids)
            for typ, ident in linked
        )
        if (
            r["sha"] in sha
            or group in sessions
            or nearest <= 4
            or urls & direct_urls
            or matched_id
            or "inaturalist" in credit
        ):
            raise ValueError(
                "Previously eligible external image overlaps B0 training data"
            )
        rows.append(
            {
                "group_id": "/".join(group),
                "true_label": r["training_label"],
                "sha256": r["sha"],
                "path": r["path"],
                "source": r["source"],
                "publisher": r["publisher"],
                "nearest_train_phash_distance": nearest,
            }
        )
        images.append(read_rgb(data, PREPROCESS))
    report = {
        "training_by_source": source_coverage,
        "training_total": len(training),
        "candidate_rows": len(ledger["records"]),
        "previous_exclusions": dict(
            Counter(r["exclusion"] for r in ledger["records"] if r["exclusion"])
        ),
        "eligible": len(rows),
        "external_publisher_counts": dict(Counter(r["publisher"] for r in rows)),
        "external_species_counts": dict(Counter(r["true_label"] for r in rows)),
        "checks": "All B0 train source SHA-256, pHash within four bits, canonical source/media URLs, linked iNaturalist photo/observation ID or repost credit, and available author/date pairs. Missing authors and uncredited transformations limit detection.",
    }
    return rows, torch.stack(images), report


def predict(nets, inputs, keys, rows, policy, active=None):
    for arm, net in nets.items():
        logits = net(inputs)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite logits in {arm}")
        ranks = logits.argsort(dim=1, descending=True, stable=True)[:, :3].tolist()
        for i, (row, ranks_i) in enumerate(zip(rows, ranks, strict=True)):
            prediction = (
                [keys[c] for c in ranks_i] if active is None or active[i] else []
            )
            row[f"{arm}_{policy}"] = prediction[0] if prediction else None
            row[f"{arm}_{policy}_top3"] = prediction


def metrics(rows, keys, policy, teacher=False, *, arms=ARMS):
    by_arm = {}
    represented = {r["true_label"] for r in rows}
    for arm in arms:
        field = f"{arm}_{policy}"
        m = score(rows, keys, field)
        matrix = np.asarray(m["confusion"])
        for i, key in enumerate(keys):
            tp, pred, actual = matrix[i, i], matrix[:, i].sum(), matrix[i].sum()
            m["per_class"][key].update(
                precision=float(tp / pred) if pred else 0.0,
                recall=float(tp / actual) if actual else None,
                predicted=int(pred),
            )
        m["macro_f1_observed_classes"] = float(
            np.mean([m["per_class"][key]["f1"] for key in sorted(represented)])
        )
        m["top3_correct"] = sum(r["true_label"] in r[field + "_top3"] for r in rows)
        m["top3_accuracy"] = m["top3_correct"] / len(rows)
        if teacher:
            classified = [r for r in rows if r[f"teacher_{policy}"] is not None]
            agree = sum(r[field] == r[f"teacher_{policy}"] for r in classified)
            m["teacher_agreement_on_classified_images"] = {
                "correctly_or_incorrectly_agree": agree,
                "images": len(classified),
                "fraction": agree / len(classified),
            }
        by_arm[arm] = m
    result = {
        "models": by_arm,
        "represented_classes": len(represented),
        "confusion_columns": [*keys, "no_detection"],
    }
    if "KD00" in arms:
        result["paired_vs_KD00"] = {
            arm: paired(rows, f"KD00_{policy}", f"{arm}_{policy}")
            for arm in arms
            if arm != "KD00"
        }
    if teacher:
        result["teacher"] = score(rows, keys, f"teacher_{policy}")
    return result


def add_ft30_context(rows, keys, filename, identity, views):
    """Attach only archived predictions from the matching photo, label and group."""
    path = "postselection/" + filename
    previous = read(checked(FT30 / path, FT30_HASHES[path]))
    lookup = {r[identity]: r for r in previous}
    if (
        len(lookup) != len(previous)
        or len(rows) != len(previous)
        or {r[identity] for r in rows} != lookup.keys()
    ):
        raise ValueError(f"Current and previous sample sets differ: {path}")
    for row in rows:
        old = lookup[row[identity]]
        if any(row[k] != old[k] for k in ("true_label", "group_id")):
            raise ValueError(
                f"Current and previous labels or groups differ: {row[identity]}"
            )
        for view in views:
            for arm in ARMS:
                value = old[f"{arm}_{view}"]
                if view == "field" and row["teacher_field"] is None:
                    if value is not None:
                        raise ValueError("Different historical detector coverage")
                elif value not in keys:
                    raise ValueError(
                        "Invalid historical prediction or detector coverage"
                    )
                row[f"ft30_p5_{arm}_{view}"] = value


def ft30_policy(policy, rows, view, archive, arms, keys):
    old = archive["policies"][policy]["models"]
    for arm in ARMS:
        actual = score(rows, keys, f"ft30_p5_{arm}_{view}")
        if actual["confusion"] != old[arm]["confusion"]:
            raise ValueError(f"Historical {policy}/{arm} confusion did not replay")
    result = {"ft30_p5_models": old}
    for reference in ("same_arm", "KD00", "KD01"):
        result["paired_vs_ft30_p5_" + reference] = {
            arm: paired(
                rows,
                f"ft30_p5_{arm if reference == 'same_arm' else reference}_{view}",
                f"{arm}_{view}",
            )
            for arm in arms
        }
    return result


def teacher_validation(cache, keys, lock):
    manifest_sha = lock["sha256"][lock["object_manifest"]]
    src = checked(ROOT / lock["object_manifest"], manifest_sha)
    rows = [
        r
        for line in src.read_bytes().splitlines()
        if (r := json.loads(line))["split"] == "val"
    ]
    logits = open_cache(cache, "val", rows, keys, manifest_sha).logits[:, 0, :]
    if len(rows) != 1907 or not np.isfinite(logits).all():
        raise ValueError("Invalid canonical validation cache")
    records = [
        {"true_label": r["training_label"], "teacher": keys[i]}
        for r, i in zip(rows, logits.argmax(1), strict=True)
    ]
    return {
        **score(records, keys, "teacher"),
        "orientation": "canonical",
        "cache_sha256": digest((cache / "cache.json").read_bytes()),
    }


@torch.inference_mode()
def evaluate(folder, device, cache):
    output = folder / "postselection"
    if output.exists():
        raise FileExistsError(output)
    # Validate selection before reading held-out labels and before any inference.
    selection_path = folder / "selected.json"
    selection = read(selection_path)
    protocol = selection.get("training_protocol", "ft8")
    arms = protocol_arms(protocol)
    lock = read(ROOT / "bird_baseline/B0.lock.json")
    package = lock["model_package"] + "/model.json"
    classes = read(checked(ROOT / package, lock["sha256"][package]))["classes"]
    nets = networks(folder, device, selection, classes, lock)
    original = test_rows(
        ROOT / lock["raw_manifest"], lock["sha256"][lock["raw_manifest"]]
    )
    offline = test_rows(
        ROOT / lock["object_manifest"], lock["sha256"][lock["object_manifest"]]
    )
    records = read(checked(ROOT / BOXES, lock["sha256"][BOXES.as_posix()]))
    if (
        len(records) != len(offline)
        or {r["photo_id"] for r in records} != offline.keys()
        or offline.keys() != original.keys()
        or [c["key"] for c in classes] != lock["architecture"]["class_order"]
    ):
        raise ValueError("B0 and the frozen detector have different held-out inputs")
    for r in records:
        pid = r["photo_id"]
        if (
            original[pid]["sha256"] != r["sha256"]
            or r["sha256"] != offline[pid]["source_sha256"]
            or r["offline_sha256"] != offline[pid]["sha256"]
            or r["true_label"] != offline[pid]["training_label"]
            or r["group_id"] != offline[pid]["group_id"]
        ):
            raise ValueError(f"Changed B0 view or label for {pid}")
    replay_path = lock["test_predictions"]
    ref = read(checked(ROOT / replay_path, lock["sha256"][replay_path]))
    baseline = {r["photo_id"]: r for r in ref}
    if len(ref) != len(baseline) or baseline.keys() != offline.keys():
        raise ValueError("B0 replay membership differs")
    keys = [c["key"] for c in classes]
    if [r["key"] for r in load_mapping()] != keys:
        raise ValueError("Taxonomy order changed")
    val_teacher = teacher_validation(cache, keys, lock)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    teacher_rows = read(checked(TEACHER, TEACHER_SHA))
    teacher = {r["photo_id"]: r for r in teacher_rows}
    if len(teacher) != len(records) or len(teacher_rows) != len(records):
        raise ValueError("Unexpected teacher reference membership")
    center = WEIGHTS.transforms()

    def pixels(r):
        pid = r["photo_id"]
        rgb = decode(original[pid])
        if r["v0_boxes"]:
            box = expand(r["v0_boxes"][0]["xyxy"], rgb.size)
            field = prepare(letterbox(rgb.crop(box)).unsqueeze(0), "cpu")[0]
        else:
            # Preserve the pinned B0 evaluation batch layout; strict scoring discards this prediction.
            field = center(rgb)
        return read_offline(offline[pid]), field

    predictions = []
    historical_control = protocol == "ft8"
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(records), BATCH_SIZE):
            batch = records[start : start + BATCH_SIZE]
            rows = []
            for r in batch:
                b = teacher[r["photo_id"]]
                if any(b[k] != r[k] for k in ("group_id", "true_label")) or (
                    b["teacher_field"] is not None
                ) != bool(r["v0_boxes"]):
                    raise ValueError("Changed reference prediction identity")
                rows.append(
                    {
                        k: b[k]
                        for k in (
                            "group_id",
                            "photo_id",
                            "true_label",
                            "teacher_offline",
                            "teacher_field",
                        )
                    }
                )
            off, field = zip(*pool.map(pixels, batch), strict=True)
            predict(nets, prepare(torch.stack(off), device), keys, rows, "offline")
            predict(
                nets,
                torch.stack(field).to(device),
                keys,
                rows,
                "field",
                [bool(r["v0_boxes"]) for r in batch],
            )
            for r, s in zip(rows, batch, strict=True):
                b0 = baseline[r["photo_id"]]
                if (
                    r["true_label"] != b0["true_label"]
                    or r["group_id"] != b0["group_id"]
                    or (
                        historical_control
                        and (
                            r["KD00_offline"] != b0["candidate_offline"]
                            or r["KD00_field"] != b0["candidate_field"]
                        )
                    )
                ):
                    raise ValueError(
                        f"Frozen B0 reference mismatch for photo {r['photo_id']}"
                    )
                r["B0_offline"], r["B0_field"] = (
                    b0["candidate_offline"],
                    b0["candidate_field"],
                )
            predictions.extend(rows)
    detected = [r for r in predictions if r["teacher_field"] is not None]
    if len(predictions) != 1903 or len(detected) != 1428:
        raise ValueError("Unexpected holdout view membership")
    external, images, screen = external_rows(lock)
    predict(nets, prepare(images, device), keys, external, "full_frame")
    archive = None
    if protocol == "ft50-p7":
        checked(FT30 / "selected.json", FT30_HASHES["selected.json"])
        old_metrics = "postselection/metrics.json"
        archive = read(checked(FT30 / old_metrics, FT30_HASHES[old_metrics]))
        if (
            archive["selection_sha256"] != FT30_HASHES["selected.json"]
            or archive["training_protocol"] != "ft30-p5"
            or archive["manifest_sha256"] != selection["manifest_sha256"]
            or archive["classes"] != classes
            or archive["teacher_validation"]["cache_sha256"]
            != val_teacher["cache_sha256"]
        ):
            raise ValueError(
                "Previous protocol, taxonomy, teacher cache or source manifest differs"
            )
        add_ft30_context(
            predictions, keys, "predictions.json", "photo_id", ("offline", "field")
        )
        add_ft30_context(
            external, keys, "external_predictions.json", "sha256", ("full_frame",)
        )
    policies = {}
    for policy, subset, view in (
        ("offline", predictions, "offline"),
        ("field_strict", predictions, "field"),
        ("field_detected", detected, "field"),
        ("external_full", external, "full_frame"),
    ):
        with_teacher = policy != "external_full"
        value = metrics(subset, keys, view, with_teacher, arms=arms)
        if with_teacher:
            value["frozen_B0"] = score(subset, keys, f"B0_{view}")
            value["paired_vs_frozen_B0"] = {
                arm: paired(subset, f"B0_{view}", f"{arm}_{view}") for arm in arms
            }
        if archive is not None:
            value.update(ft30_policy(policy, subset, view, archive, arms, keys))
        policies[policy] = value
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / "postselection"
        stage.mkdir()
        write_json(stage / "predictions.json", predictions)
        write_json(stage / "external_predictions.json", external)
        write_json(
            stage / "metrics.json",
            {
                "selection_sha256": digest(selection_path.read_bytes()),
                "selection": selection,
                "teacher_predictions_sha256": TEACHER_SHA,
                "external_ledger_sha256": LEDGER_SHA,
                "student_runtime": "torchvision MobileNetV2 only",
                "training_protocol": selection.get("training_protocol", "ft8"),
                "B0_state_tensors_equal_KD00": True if historical_control else None,
                "B0_offline_and_field_top1_replay": sum(
                    r["KD00_offline"] == r["B0_offline"]
                    and r["KD00_field"] == r["B0_field"]
                    for r in predictions
                )
                if "KD00" in arms
                else None,
                **(
                    {"ft30_p5_input_hashes": FT30_HASHES} if archive is not None else {}
                ),
                "classes": classes,
                "manifest_sha256": selection["manifest_sha256"],
                "policies": policies,
                "external_screen": screen,
                "B0_reference_sha256": lock["sha256"][replay_path],
                "teacher_validation": val_teacher,
                "external_scope": "Eligible source-traced two-species photographs. Each student receives the same full frame with B0 aspect-fit padding. Interpret F1 averaged over represented species for this subset.",
                "field_agreement": "Student versus previously saved 21-way BirdTrace predictions on classified images only. Missing detector boxes count as errors for strict accuracy and F1.",
            },
        )
        stage.rename(output)
    print(f"Saved {protocol} post-selection comparison to {output}", flush=True)


def evaluate_with_diagnostics(folder, device, cache):
    """Record the held-out scores and the standard BirdCam metrics for the selected checkpoints."""
    selection = folder / "selected.json"
    previous = folder / "postselection" / "metrics.json"
    if previous.is_file():
        if read(previous)["selection_sha256"] != digest(selection.read_bytes()):
            raise ValueError(
                "Existing test results belong to another checkpoint selection"
            )
    else:
        evaluate(folder, device, cache)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("evaluate_bird_diagnostics.py")),
            "--run-dir",
            str(folder),
            "--device",
            str(device),
        ],
        check=True,
    )
    from report_bird_diagnostics import write_report

    protocol = read(selection).get("training_protocol")
    teacher_file = folder / "diagnostics/teacher/metrics.json"
    if not teacher_file.is_file() and protocol in ("ft30-p5", "ft50-p7"):
        teacher_file = EXPERIMENT / "diagnostics/teacher/metrics.json"
    if protocol == "ft50-p7":
        checked(teacher_file, TEACHER_DIAGNOSTICS_SHA)
    write_report(folder / "diagnostics", teacher_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=EXPERIMENT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "workspace/birdtrace-kd-cache/full"
    )
    args = parser.parse_args()
    evaluate_with_diagnostics(args.root, args.device, args.cache)
