"""Run the B0 classification and representation diagnostics on all 15 frozen CE students."""

from study_documents import study_document


import hashlib
import tempfile
from pathlib import Path

import numpy as np
from ce_backbone_analysis import (
    EXTENDED_BACKBONES,
    FIELD_BOXES_SHA,
    SEEDS,
    _check_inputs,
    _field_inputs,
    _json,
    _read,
    _sha,
)
from ce_backbone_kd_analysis import _cell, _external, _replay_ce


def _completed_evaluation(study, frozen, cells, training):
    """Bind diagnostic inputs to the completed comparison before opening any image."""
    output = study / "evaluation"
    selection_sha = _sha(study / "selection-15.json")
    scores_path = output / "study-results.json"
    scores = _read(scores_path)
    if (
        scores["selection_sha256"] != selection_sha
        or scores["study_sha256"] != frozen["study_sha256"]
        or scores["manifest_sha256"] != frozen["manifest_sha256"]
        or scores["class_order"] != frozen["class_order"]
        or tuple(scores["backbones"]) != EXTENDED_BACKBONES
        or tuple(scores["seeds"]) != SEEDS
        or not study_document(output / "report.md").is_file()
        or not (output / "shared_field/receipt.json").is_file()
    ):
        raise ValueError(
            "Diagnostics require the completed 15-cell CE analysis on the same photos"
        )
    artifacts = {}
    for (arch, seed), entry in cells.items():
        run_dir = output / "runs" / f"{arch}-s{seed}"
        receipt = _read(run_dir / "receipt.json")
        val_path = study / entry["run_dir"] / "val_predictions.json"
        archive = run_dir / "predictions.npz"
        metrics = run_dir / "metrics.json"
        if (
            (receipt["backbone"], receipt["seed"]) != (arch, seed)
            or receipt["weights_sha256"] != entry["weights_sha256"]
            or receipt["manifest_sha256"] != frozen["manifest_sha256"]
            or receipt["field_boxes_sha256"] != FIELD_BOXES_SHA
            or receipt["class_order"] != frozen["class_order"]
            or _sha(archive) != receipt["predictions_sha256"]
            or _sha(metrics) != receipt["metrics_sha256"]
            or _sha(val_path) != training[arch, seed]["val_predictions_sha256"]
        ):
            raise ValueError(f"Frozen CE evidence changed for {arch}/seed {seed}")
        artifacts[arch, seed] = (archive, metrics, val_path, receipt)
    return _sha(scores_path), selection_sha, artifacts


def _check_validation(path, rows, keys, predictions):
    original = _read(path)
    if len(original) != len(rows) or len(predictions) != len(rows):
        raise ValueError("Frozen CE validation membership differs")
    for reference, row, pred in zip(original, rows, predictions, strict=True):
        if (
            reference["photo_id"] != row["photo_id"]
            or reference["group_id"] != row["group_id"]
            or reference["sha256"] != row["sha256"]
            or reference["true_label"] != row["training_label"]
            or reference["predicted_label"] != keys[pred]
        ):
            raise ValueError(
                f"Frozen CE validation prediction differs on photo {row['photo_id']}"
            )


_CE_ATOL = 2e-5
_CE_RTOL = 1e-5


class UnconfirmedBatchReplay(ValueError):
    """Identities and Top-1/Top-3 match; at least one old numeric vector could not be reproduced."""


def _forward_features(model, normalized):
    features = []

    def capture(_module, args):
        features.append(args[0].detach())

    hook = model.classifier.register_forward_pre_hook(capture)
    try:
        logits = model(normalized)
    finally:
        hook.remove()
    if len(features) != 1:
        raise ValueError("Expected one native classifier call for the CE batch")
    return logits.float().cpu().numpy(), features[0].float().cpu().numpy()


def _witness_batches(model, batch, device):
    """Exercise the normal CE forward and the diagnostic pooled-feature/host/head route."""
    import torch
    from train_baseline import prepare

    with torch.inference_mode():
        yield "ce_forward", *_forward_features(model, prepare(batch, device))
        pooled = model.pooled_features(prepare(batch, device)).float().cpu()
        logits = model.classify(pooled.to(device))
        yield "pooled_host_roundtrip", logits.float().cpu().numpy(), pooled.numpy()


def _matches(reference, actual):
    return bool(np.allclose(reference, actual, atol=_CE_ATOL, rtol=_CE_RTOL))


def _max_delta(reference, actual):
    return float(np.abs(reference.astype(np.float64) - actual).max())


def _certify_replay(
    archive, folder, hit, panels, load, device, batch_size, evidence_path, binding
):
    """Leave the archived CE scores locked. Certify a non-identical replay only with forward witnesses."""
    import torch

    receipt = {
        "schema_version": 1,
        "binding": binding,
        "atol": _CE_ATOL,
        "rtol": _CE_RTOL,
        "batch_size": batch_size,
        "splits": {},
        "failed_cases": [],
    }
    try:
        _replay_ce(archive, folder, hit)
    except ValueError as exc:
        receipt["strict_replay_message"] = str(exc)
    model = None
    try:
        with np.load(archive, allow_pickle=False) as ce:
            if not np.array_equal(ce["field_indices"], hit):
                raise ValueError("Frozen and diagnostic detector hit indices differ")
            for split, raw in (
                ("test", "offline_logits"),
                ("field_detected", "field_logits"),
            ):
                identities, pixels = panels[split]
                subset = slice(None) if split == "test" else hit
                with np.load(folder / (split + ".npz"), allow_pickle=False) as sidecar:
                    if (
                        not np.array_equal(ce["class_order"], sidecar["class_order"])
                        or any(
                            not np.array_equal(ce[k][subset], sidecar[k])
                            for k in ("photo_id", "group_id", "labels")
                        )
                        or (
                            split == "test"
                            and not np.array_equal(
                                ce["input_sha256"], sidecar["input_sha256"]
                            )
                        )
                        or not np.array_equal(
                            sidecar["input_sha256"], [r["sha256"] for r in identities]
                        )
                        or not np.array_equal(
                            sidecar["group_id"], [r["group_id"] for r in identities]
                        )
                        or not np.array_equal(
                            sidecar["labels"], [r["class_index"] for r in identities]
                        )
                        or not np.array_equal(
                            sidecar["photo_id"],
                            [str(r["photo_id"]) for r in identities],
                        )
                    ):
                        raise ValueError(
                            f"{split} source, photo identities, targets or class order differ"
                        )
                    old, new = ce[raw], sidecar["logits"]
                    if (
                        old.shape != new.shape
                        or not np.isfinite(old).all()
                        or not np.isfinite(new).all()
                    ):
                        raise ValueError(f"{split} logit shape or finiteness differs")
                    old_rank = np.argsort(-old, axis=1, kind="stable")[:, :3]
                    new_rank = np.argsort(-new, axis=1, kind="stable")[:, :3]
                    within = np.isclose(old, new, atol=_CE_ATOL, rtol=_CE_RTOL)
                    mismatches = np.flatnonzero(~within.all(1))
                    top1_diff = old_rank[:, 0] != new_rank[:, 0]
                    top3_diff = (
                        np.sort(old_rank, axis=1) != np.sort(new_rank, axis=1)
                    ).any(1)
                    details = {
                        "n": len(old),
                        "rows_outside_tolerance": len(mismatches),
                        "logits_outside_tolerance": int((~within).sum()),
                        "max_abs": _max_delta(old, new),
                        "top1_changed": int(top1_diff.sum()),
                        "top3_set_changed": int(top3_diff.sum()),
                        "top3_order_changed": int((old_rank != new_rank).any(1).sum()),
                        "cases": [],
                    }
                    receipt["splits"][split] = details
                    if top1_diff.any() or top3_diff.any():
                        ids = [
                            str(identities[i]["photo_id"])
                            for i in np.flatnonzero(top1_diff | top3_diff)
                        ]
                        receipt["failed_cases"].extend(
                            {
                                "split": split,
                                "photo_id": pid,
                                "reason": "top1_or_top3_changed",
                            }
                            for pid in ids
                        )
                        raise ValueError(
                            f"{split} CE and diagnostics Top-1 or Top-3 differ"
                        )
                    if len(mismatches) == 0:
                        continue
                    embedding = sidecar["features"]
                    if model is None:
                        model = load().to(device).eval()
                    for batch_index in np.unique(mismatches // batch_size):
                        start = int(batch_index) * batch_size
                        batch = pixels[start : start + batch_size]
                        indices = mismatches[mismatches // batch_size == batch_index]
                        batch_digest = hashlib.sha256(
                            memoryview(batch.contiguous().cpu().numpy())
                        ).hexdigest()
                        cases = {}
                        for i in indices:
                            case = {
                                "photo_id": str(identities[i]["photo_id"]),
                                "index": int(i),
                                "batch_start": start,
                                "slot": int(i) - start,
                                "batch_uint8_sha256": batch_digest,
                                "archived_top3": old_rank[i].tolist(),
                                "diagnostic_top3": new_rank[i].tolist(),
                                "max_abs": _max_delta(old[i], new[i]),
                                "witnesses": [],
                            }
                            cases[i] = case
                            details["cases"].append(case)
                        for context, output, features in _witness_batches(
                            model, batch, device
                        ):
                            if (
                                output.shape != old[start : start + batch_size].shape
                                or features.shape
                                != embedding[start : start + batch_size].shape
                            ):
                                raise ValueError(
                                    "Replay witness output dimensions differ"
                                )
                            for i, case in cases.items():
                                measured = output[i - start]
                                measured_feature = features[i - start]
                                case["witnesses"].append(
                                    {
                                        "context": context,
                                        "top3": np.argsort(-measured, kind="stable")[
                                            :3
                                        ].tolist(),
                                        "archived_logits_match": _matches(
                                            old[i], measured
                                        ),
                                        "diagnostic_logits_match": _matches(
                                            new[i], measured
                                        ),
                                        "diagnostic_features_match": _matches(
                                            embedding[i], measured_feature
                                        ),
                                        "archived_max_abs": _max_delta(
                                            old[i], measured
                                        ),
                                        "diagnostic_max_abs": _max_delta(
                                            new[i], measured
                                        ),
                                        "feature_max_abs": _max_delta(
                                            embedding[i], measured_feature
                                        ),
                                    }
                                )
                        for case in cases.values():
                            probe = case["witnesses"]
                            archived = any(w["archived_logits_match"] for w in probe)
                            diagnostic = any(
                                w["diagnostic_logits_match"]
                                and w["diagnostic_features_match"]
                                for w in probe
                            )
                            if not (archived and diagnostic):
                                receipt["failed_cases"].append(
                                    {
                                        "split": split,
                                        "photo_id": case["photo_id"],
                                        "archived_witness": archived,
                                        "diagnostic_witness": diagnostic,
                                    }
                                )
            if receipt["failed_cases"]:
                raise UnconfirmedBatchReplay(
                    f"Unconfirmed archived or diagnostic forward for {len(receipt['failed_cases'])} rows"
                )
        mode = (
            "matched_batch_witnesses"
            if "strict_replay_message" in receipt
            else "strict"
        )
        receipt.update(status="verified", mode=mode)
    except Exception as exc:
        receipt.update(status="failed", mode="matched_batch_witnesses", error=str(exc))
        _json(evidence_path, receipt)
        raise
    finally:
        if model is not None:
            del model
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    _json(evidence_path, receipt)
    return receipt


def _panel_forward(model, pixels, device, batch_size):
    import torch
    from train_baseline import prepare

    logits, features = [], []
    with torch.inference_mode():
        for batch in pixels.split(batch_size):
            output, pooled = _forward_features(model, prepare(batch, device))
            logits.append(output)
            features.append(pooled)
    return np.concatenate(logits), np.concatenate(features)


def _top_changes(a, b):
    left, right = [np.argsort(-x, axis=1, kind="stable")[:, :3] for x in (a, b)]
    return (left != right).any(1)


def _certified_panel(model, pixels, photo_ids, device, batch_size):
    """Select the first two jointly matching observations. Selection never sees labels or archived vectors."""
    first, features = _panel_forward(model, pixels, device, batch_size)
    second, repeat_features = _panel_forward(model, pixels, device, batch_size)
    if not all(
        np.isfinite(x).all() for x in (first, features, second, repeat_features)
    ):
        raise ValueError(
            "Nonfinite logits or pooled features from the original two forwards"
        )
    changed = _top_changes(first, second)
    if changed.any():
        raise ValueError(
            f"Top-3 rank changed between first and second observations on {[photo_ids[i] for i in np.flatnonzero(changed)]}"
        )
    failed = ~np.isclose(first, second, atol=_CE_ATOL, rtol=_CE_RTOL).all(
        1
    ) | ~np.isclose(features, repeat_features, atol=_CE_ATOL, rtol=_CE_RTOL).all(1)
    evidence = {
        "max_observations": 5,
        "rows": len(first),
        "first_pair_confirmed_rows": int((~failed).sum()),
        "initial_logits_max_abs": _max_delta(first, second),
        "initial_features_max_abs": _max_delta(features, repeat_features),
        "retried_batches": [],
    }
    for batch_id in np.unique(np.flatnonzero(failed) // batch_size):
        start = int(batch_id) * batch_size
        window = slice(start, start + batch_size)
        ids = photo_ids[window]
        batch = pixels[window]
        observations = [
            (first[window].copy(), features[window].copy()),
            (second[window].copy(), repeat_features[window].copy()),
        ]
        details = {
            "start": start,
            "photo_ids": list(ids),
            "batch_uint8_sha256": hashlib.sha256(
                memoryview(batch.contiguous().cpu().numpy())
            ).hexdigest(),
            "observations": 2,
            "rows": [],
        }
        evidence["retried_batches"].append(details)
        pending = {}
        for slot in np.flatnonzero(failed[window]):
            slot = int(slot)
            row = {
                "photo_id": ids[slot],
                "index": start + slot,
                "slot": slot,
                "pair": None,
                "comparisons": [
                    {
                        "observations": [1, 2],
                        "logits_max_abs": _max_delta(
                            observations[0][0][slot], observations[1][0][slot]
                        ),
                        "features_max_abs": _max_delta(
                            observations[0][1][slot], observations[1][1][slot]
                        ),
                        "match": False,
                    }
                ],
            }
            pending[slot] = row
            details["rows"].append(row)
        for number in range(3, 6):
            current = _panel_forward(model, batch, device, batch_size)
            details["observations"] = number
            for actual, reference in zip(current, observations[0], strict=True):
                if actual.shape != reference.shape or not np.isfinite(actual).all():
                    raise ValueError(
                        f"Invalid observation {number} on identical input batch {ids}"
                    )
            drift = _top_changes(observations[0][0], current[0])
            if drift.any():
                changed_ids = [ids[i] for i in np.flatnonzero(drift)]
                raise ValueError(
                    f"Top-3 rank changed on observation {number} for {changed_ids}"
                )
            for slot, row in list(pending.items()):
                for prev, (old_logits, old_features) in enumerate(observations, 1):
                    logits_match = _matches(old_logits[slot], current[0][slot])
                    features_match = _matches(old_features[slot], current[1][slot])
                    row["comparisons"].append(
                        {
                            "observations": [prev, number],
                            "logits_max_abs": _max_delta(
                                old_logits[slot], current[0][slot]
                            ),
                            "features_max_abs": _max_delta(
                                old_features[slot], current[1][slot]
                            ),
                            "match": logits_match and features_match,
                        }
                    )
                    if logits_match and features_match:
                        row["pair"] = [prev, number]
                        i = start + slot
                        first[i], features[i] = old_logits[slot], old_features[slot]
                        second[i], repeat_features[i] = (
                            current[0][slot],
                            current[1][slot],
                        )
                        del pending[slot]
                        break
            if not pending:
                break
            observations.append(current)
        if pending:
            err = ValueError(
                f"No two jointly matching forward observations among five on {[r['photo_id'] for r in pending.values()]}"
            )
            err.replay_evidence = evidence
            raise err
    evidence.update(
        confirmed_logits_max_abs=_max_delta(first, second),
        confirmed_features_max_abs=_max_delta(features, repeat_features),
    )
    return first, features, second, repeat_features, evidence


def _independent_features(
    destination,
    archive,
    original_folder,
    panels,
    train_pixels,
    train_labels,
    keys,
    load,
    device,
    batch_size,
    strict_receipt,
    binding,
):
    """Keep historical logits immutable; certify newly captured query features as independent evidence."""
    import torch
    from ce_backbone_kd_analysis import _features
    from evaluate_bird_diagnostics import representation_metrics

    affected = [
        s for s, v in strict_receipt["splits"].items() if v["rows_outside_tolerance"]
    ]
    identity = {
        "binding": binding,
        "splits": affected,
        "batch_size": batch_size,
        "protocol": 2,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "data"
            staged.mkdir()
            model = load().to(device).eval()
            try:
                ref = _features(model, train_pixels, device, batch_size)
                provenance = {
                    "identity": identity,
                    "train_reference_n": len(ref),
                    "train_labels_sha256": hashlib.sha256(
                        np.asarray(train_labels, dtype="<i8").tobytes()
                    ).hexdigest(),
                    "train_pooled_features_sha256": hashlib.sha256(
                        memoryview(ref.contiguous().numpy())
                    ).hexdigest(),
                    "initial_diagnostic_verification": strict_receipt,
                    "torch_version": str(torch.__version__),
                    "device": str(device),
                    "splits": {},
                }
                with np.load(archive, allow_pickle=False) as ce:
                    for split in affected:
                        rows, pixels = panels[split]
                        labels = np.asarray([r["class_index"] for r in rows])
                        raw = ce[
                            "offline_logits" if split == "test" else "field_logits"
                        ]
                        first, features, repeat, rep_features, observations = (
                            _certified_panel(
                                model,
                                pixels,
                                [str(r["photo_id"]) for r in rows],
                                device,
                                batch_size,
                            )
                        )
                        with np.load(
                            original_folder / (split + ".npz"), allow_pickle=False
                        ) as old:
                            diagnostic_logits, diagnostic_features = (
                                old["logits"],
                                old["features"],
                            )
                            if (
                                not np.array_equal(
                                    old["photo_id"], [str(r["photo_id"]) for r in rows]
                                )
                                or not np.array_equal(
                                    old["input_sha256"], [r["sha256"] for r in rows]
                                )
                                or not np.array_equal(
                                    old["group_id"], [r["group_id"] for r in rows]
                                )
                                or not np.array_equal(old["labels"], labels)
                                or not np.array_equal(old["class_order"], keys)
                                or diagnostic_features.shape != features.shape
                                or raw.shape != first.shape
                            ):
                                raise ValueError(
                                    f"Independent evidence panel identity differs in {split}"
                                )
                        changed = np.logical_or.reduce(
                            [
                                _top_changes(before, after)
                                for before in (raw, diagnostic_logits)
                                for after in (first, repeat)
                            ]
                        )
                        if changed.any():
                            ids = [
                                str(rows[i]["photo_id"])
                                for i in np.flatnonzero(changed)
                            ]
                            raise ValueError(
                                f"Independent Top-1 or Top-3 differs from an archived panel in {split} on {ids}"
                            )
                        scored = representation_metrics(
                            ref, train_labels, features, labels, device=device
                        )
                        rescored = representation_metrics(
                            ref, train_labels, rep_features, labels, device=device
                        )
                        if (
                            scored["knn_correct"] != rescored["knn_correct"]
                            or scored["knn_k"] != rescored["knn_k"]
                            or scored["knn_tie_count"] != rescored["knn_tie_count"]
                            or not _matches(
                                np.asarray(scored["silhouette_score"]),
                                np.asarray(rescored["silhouette_score"]),
                            )
                        ):
                            raise ValueError(
                                f"Independent representation metrics disagree across fresh forwards in {split}"
                            )
                        bad_old = ~np.isclose(
                            raw, first, atol=_CE_ATOL, rtol=_CE_RTOL
                        ).all(1)
                        bad_dlog = ~np.isclose(
                            diagnostic_logits, first, atol=_CE_ATOL, rtol=_CE_RTOL
                        ).all(1)
                        bad_feat = ~np.isclose(
                            diagnostic_features, features, atol=_CE_ATOL, rtol=_CE_RTOL
                        ).all(1)
                        detail = []
                        for i in np.flatnonzero(bad_old | bad_dlog | bad_feat):
                            detail.append(
                                {
                                    "index": int(i),
                                    "photo_id": str(rows[i]["photo_id"]),
                                    "archived_top3": np.argsort(-raw[i], kind="stable")[
                                        :3
                                    ].tolist(),
                                    "fresh_top3": np.argsort(-first[i], kind="stable")[
                                        :3
                                    ].tolist(),
                                    "archived_logits_match": not bool(bad_old[i]),
                                    "original_diagnostic_logits_match": not bool(
                                        bad_dlog[i]
                                    ),
                                    "original_diagnostic_features_match": not bool(
                                        bad_feat[i]
                                    ),
                                    "archived_max_abs": _max_delta(raw[i], first[i]),
                                    "original_diagnostic_logits_max_abs": _max_delta(
                                        diagnostic_logits[i], first[i]
                                    ),
                                    "original_diagnostic_features_max_abs": _max_delta(
                                        diagnostic_features[i], features[i]
                                    ),
                                }
                            )
                        np.savez_compressed(
                            staged / (split + ".npz"),
                            class_order=keys,
                            photo_id=[str(r["photo_id"]) for r in rows],
                            input_sha256=[r["sha256"] for r in rows],
                            group_id=[r["group_id"] for r in rows],
                            labels=labels,
                            logits=first,
                            features=features,
                        )
                        provenance["splits"][split] = {
                            "n": len(labels),
                            "metrics": scored,
                            "repeat_metrics": rescored,
                            "forward_observations": observations,
                            "top1_changes": 0,
                            "top3_set_changes": 0,
                            "repeat_logits_max_abs": _max_delta(first, repeat),
                            "repeat_features_max_abs": _max_delta(
                                features, rep_features
                            ),
                            "archived_max_abs": _max_delta(raw, first),
                            "original_diagnostic_logits_max_abs": _max_delta(
                                diagnostic_logits, first
                            ),
                            "original_diagnostic_features_max_abs": _max_delta(
                                diagnostic_features, features
                            ),
                            "archived_rows_outside_tolerance": int(bad_old.sum()),
                            "diagnostic_logits_rows_outside_tolerance": int(
                                bad_dlog.sum()
                            ),
                            "diagnostic_features_rows_outside_tolerance": int(
                                bad_feat.sum()
                            ),
                            "differing_rows": detail,
                            "file_sha256": _sha(staged / (split + ".npz")),
                        }
                _json(staged / "receipt.json", provenance)
                staged.rename(destination)
            finally:
                del model
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
    provenance = _read(destination / "receipt.json")
    if (
        provenance["identity"] != identity
        or set(provenance["splits"]) != set(affected)
        or any(
            _sha(destination / (s + ".npz")) != provenance["splits"][s]["file_sha256"]
            for s in affected
        )
    ):
        raise ValueError(
            "Independent representation artifacts differ from their recorded identity"
        )
    return provenance


def run_diagnostics(
    study,
    manifest,
    image_root,
    frozen,
    load_model,
    device,
    *,
    batch_size=32,
    cache_dir=None,
    allow_independent_artifacts=False,
):
    """Return B0-equivalent split metrics and persist resumable evidence inside evaluation/diagnostics."""
    from ce_backbone_data import DEFAULT_CACHE, cached_pixels
    from filelock import FileLock
    from train_expanded_kd import manifest_rows

    if frozen.get("selection_file") != "selection-15.json":
        raise ValueError(
            "Candidate diagnostics require the extended 15-cell frozen selection"
        )
    if batch_size < 1:
        raise ValueError("Diagnostic batch size must be positive")
    study, manifest, image_root = map(Path, (study, manifest, image_root))
    cells, test, training = _check_inputs(study, manifest, frozen)
    ce_sha, selection_sha, artifacts = _completed_evaluation(
        study, frozen, cells, training
    )
    keys, manifest_sha = frozen["class_order"], frozen["manifest_sha256"]
    output = study / "evaluation/diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".diagnostics.lock")):
        rows = manifest_rows(manifest.read_bytes(), keys)
        if (
            rows["test"] != test
            or len(rows["train"]) != 60000
            or len(rows["val"]) != 4455
        ):
            raise ValueError(
                "Training reference or held-out membership differs from the locked CE study"
            )
        field, hit, detector = _field_inputs(
            study / "evaluation", test, image_root, manifest_sha
        )
        field_rows = [
            {
                **test[i],
                "sha256": hashlib.sha256(memoryview(field[j].numpy())).hexdigest(),
            }
            for j, i in enumerate(hit)
        ]
        ext, external_pixels, overlap = _external(
            [r for split in rows.values() for r in split], keys
        )
        cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
        panels = {
            s: (rows[s], cached_pixels(rows[s], image_root, cache))
            for s in ("val", "test")
        }
        panels["field_detected"] = field_rows, field
        if ext:
            panels["external"] = ext, external_pixels
        train_pixels = cached_pixels(rows["train"], image_root, cache)
        train_labels = np.asarray([r["class_index"] for r in rows["train"]])
        result = {
            "schema_version": 1,
            "selection_sha256": selection_sha,
            "study_sha256": frozen["study_sha256"],
            "ce_results_sha256": ce_sha,
            "manifest_sha256": manifest_sha,
            "class_order": keys,
            "backbones": list(EXTENDED_BACKBONES),
            "seeds": list(SEEDS),
            "train_reference_n": len(train_labels),
            "field_detector": detector,
            "external": {"rows": ext, "overlap": overlap},
            "protocol": {
                "classification": "Original 50-way logits at temperature 1; test and detector hits use the locked CE scores.",
                "representation": "Head input after pooling and any final norm, in eval mode. Exact cosine silhouette within each query split; exact cosine 5-NN against all unflipped training examples of this checkpoint.",
                "strict_field": "Detector misses are false negatives. Probability and representation statistics are undefined for this split.",
            },
            "runs": [],
        }
        pending_replays = []
        for arch in EXTENDED_BACKBONES:
            for seed in SEEDS:
                entry = cells[arch, seed]
                archive, metrics, val_path, receipt = artifacts[arch, seed]
                binding = {
                    "protocol_version": 1,
                    "backbone": arch,
                    "seed": seed,
                    "selection_sha256": selection_sha,
                    "weights_sha256": entry["weights_sha256"],
                    "ce_predictions_sha256": receipt["predictions_sha256"],
                    "ce_metrics_sha256": receipt["metrics_sha256"],
                    "manifest_sha256": manifest_sha,
                    "val_predictions_sha256": training[arch, seed][
                        "val_predictions_sha256"
                    ],
                    "field_boxes_sha256": detector["boxes_sha256"],
                    "external": ext,
                }
                print(
                    f"CE representation and classification diagnostics: {arch}, seed {seed}",
                    flush=True,
                )
                scores, decisions = _cell(
                    output,
                    arch,
                    seed,
                    lambda e=entry: load_model(e),
                    binding,
                    panels,
                    train_pixels,
                    train_labels,
                    keys,
                    hit,
                    archive,
                    device,
                    batch_size,
                )
                folder = output / "runs" / f"{arch}-s{seed}"
                pending_replays.append((arch, seed, folder, decisions["val"]))
                source = _read(metrics)
                # Retain the exact classification numbers originally computed from
                # the CE logits. The four replayed representation values and k are new.
                split_scores = {
                    "val": scores["val"],
                    "external": scores.get("external"),
                    "field_strict": source["field_strict"],
                }
                for split, raw in (
                    ("test", "offline"),
                    ("field_detected", "field_detected"),
                ):
                    representation = {
                        k: scores[split][k]
                        for k in (
                            "silhouette_score",
                            "knn_accuracy",
                            "knn_correct",
                            "knn_k",
                            "knn_tie_count",
                        )
                    }
                    split_scores[split] = {**source[raw], **representation}
                result["runs"].append(
                    {
                        "backbone": arch,
                        "seed": seed,
                        "weights_sha256": entry["weights_sha256"],
                        "metrics": split_scores,
                        "receipt_path": (folder / "receipt.json")
                        .relative_to(study)
                        .as_posix(),
                        "receipt_sha256": _sha(folder / "receipt.json"),
                    }
                )
        evidence_dir = output / "replay"
        evidence_dir.mkdir(exist_ok=True)
        for record, (arch, seed, folder, validation_predictions) in zip(
            result["runs"], pending_replays, strict=True
        ):
            archive, _, val_path, ce_receipt = artifacts[arch, seed]
            _check_validation(val_path, rows["val"], keys, validation_predictions)
            source = {
                "study_selection_sha256": selection_sha,
                "weights_sha256": record["weights_sha256"],
                "archived_predictions_sha256": ce_receipt["predictions_sha256"],
                "diagnostic_receipt_sha256": record["receipt_sha256"],
                "field_boxes_sha256": detector["boxes_sha256"],
            }
            proof = evidence_dir / f"{arch}-s{seed}.json"

            def load(entry=cells[arch, seed]):
                return load_model(entry)

            try:
                verification = _certify_replay(
                    archive,
                    folder,
                    hit,
                    panels,
                    load,
                    device,
                    batch_size,
                    proof,
                    source,
                )
            except UnconfirmedBatchReplay:
                if not allow_independent_artifacts:
                    raise
                verification = _read(proof)
                independent = output / "independent-replay" / f"{arch}-s{seed}"
                try:
                    verified = _independent_features(
                        independent,
                        archive,
                        folder,
                        panels,
                        train_pixels,
                        train_labels,
                        keys,
                        load,
                        device,
                        batch_size,
                        verification,
                        source,
                    )
                except Exception as exc:
                    _json(
                        evidence_dir / f"{arch}-s{seed}.independent-failure.json",
                        {
                            "status": "failed",
                            "binding": source,
                            "error": str(exc),
                            "forward_observations": getattr(
                                exc, "replay_evidence", None
                            ),
                            "strict_evidence": proof.name,
                            "strict_sha256": _sha(proof),
                        },
                    )
                    raise
                split_summary = {
                    s: {
                        "changed_rows": v["rows_outside_tolerance"],
                        "max_abs_logit_difference": v["max_abs"],
                    }
                    for s, v in verification["splits"].items()
                }
                for split, info in verified["splits"].items():
                    record["metrics"][split].update(info["metrics"])
                    split_summary[split] = {
                        "changed_rows": info["archived_rows_outside_tolerance"],
                        "max_abs_logit_difference": info["archived_max_abs"],
                    }
                proof = independent / "receipt.json"
                record["replay"] = {
                    "status": "independent",
                    "evidence_path": proof.relative_to(study).as_posix(),
                    "evidence_sha256": _sha(proof),
                    "splits": split_summary,
                }
            else:
                split_summary = {
                    s: {
                        "changed_rows": v["rows_outside_tolerance"],
                        "max_abs_logit_difference": v["max_abs"],
                    }
                    for s, v in verification["splits"].items()
                }
                status = "strict" if verification["mode"] == "strict" else "witnessed"
                record["replay"] = {
                    "status": status,
                    "evidence_path": proof.relative_to(study).as_posix(),
                    "evidence_sha256": _sha(proof),
                    "splits": split_summary,
                }
        _json(output / "metrics.json", result)
    return result
