"""Post-selection diagnostics for a single factorial student on the locked 50-species splits."""

import hashlib
import json

import numpy as np
from bird_classification_metrics import classification_metrics


def class_scores(confusion, keys):
    """Accept the optional final detector-miss column in the strict field matrix."""
    matrix = np.asarray(confusion)
    classes = len(keys)
    if matrix.shape not in {(classes, classes), (classes, classes + 1)}:
        raise ValueError("Confusion dimensions differ from the ordered class roster")
    support = matrix.sum(axis=1)
    predicted = matrix[:, :classes].sum(axis=0)
    tp = matrix.diagonal()
    present = support > 0
    active = support + predicted > 0
    precision = np.divide(tp, predicted, out=np.zeros(classes), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=present)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(classes), where=active)
    return {
        "macro_precision": float(precision[active].mean()),
        "macro_recall": float(recall[present].mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "worst_class_f1": float(f1[present].min()),
        "represented_classes": int(present.sum()),
        "per_class": [
            {
                "index": i,
                "key": key,
                "support": int(support[i]),
                "predicted": int(predicted[i]),
                "correct": int(tp[i]),
                "precision": float(precision[i]) if active[i] else None,
                "recall": float(recall[i]) if present[i] else None,
                "f1": float(f1[i]) if active[i] else None,
            }
            for i, key in enumerate(keys)
        ],
    }


def membership(rows):
    members = [
        (r["photo_id"], r["sha256"], r["group_id"], r["class_index"]) for r in rows
    ]
    return hashlib.sha256(
        json.dumps(members, separators=(",", ":")).encode()
    ).hexdigest()


def score_logits(logits, truth, keys):
    if logits.shape != (len(truth), len(keys)):
        raise ValueError("Student output shape differs from roster or target count")
    result = classification_metrics(logits, truth)
    result.update(class_scores(result["confusion"], keys), class_order=list(keys))
    return result


def evaluate_student(model, rows, images, labels, keys, image_root, run_dir, device):
    """Evaluate only after the trainer has restored its validation-selected checkpoint."""
    import torch
    from evaluate_bird_diagnostics import representation_metrics
    from evaluate_crop_retraining import score
    from evaluate_expanded_kd import external_examples
    from expanded_field_inputs import field_crops
    from train_birdtrace_kd import atomic_json, run_chunks

    output = run_dir / "evaluation"
    output.mkdir(exist_ok=True)
    model.eval()
    queries = {s: (rows[s], images[s]) for s in ("val", "test")}
    ext, external_pixels, overlap = external_examples(
        [r for split in rows.values() for r in split], keys
    )
    if ext:
        queries["external"] = ext, external_pixels
    detected, field_rows, detector = field_crops(rows["test"], image_root, output)
    if field_rows:
        queries["field_detected"] = field_rows, detected

    field_predictions = {}
    scores = {}
    with torch.inference_mode():
        train_features = run_chunks(
            model.features, images["train"], device, features=True
        )
        for split, (members, pixels) in queries.items():
            features = run_chunks(model.features, pixels, device, features=True)
            logits = torch.cat(
                [model.classifier(x.to(device)).cpu() for x in features.split(32)]
            ).numpy()
            truth = np.asarray([r["class_index"] for r in members])
            result = score_logits(logits, truth, keys)
            result.update(
                representation_metrics(
                    train_features,
                    labels["train"],
                    features.numpy(),
                    truth,
                    device=device,
                )
            )
            result["membership_sha256"] = membership(members)
            if split == "field_detected":
                result["field_boxes_sha256"] = detector["boxes_sha256"]
                field_predictions = dict(
                    zip(
                        [r["photo_id"] for r in members],
                        logits.argmax(1).tolist(),
                        strict=True,
                    )
                )
            np.savez_compressed(
                output / (split + ".npz"),
                photo_id=[r["photo_id"] for r in members],
                class_order=keys,
                labels=truth,
                logits=logits,
                features=features.numpy(),
            )
            scores[split] = result

    strict_rows = []
    for r in rows["test"]:
        index = field_predictions.get(r["photo_id"])
        strict_rows.append(
            {
                "true_label": r["training_label"],
                "decision": keys[index] if index is not None else None,
            }
        )
    strict = score(strict_rows, keys, "decision")
    strict.update(
        class_scores(strict["confusion"], keys),
        n=len(strict_rows),
        class_order=list(keys),
        membership_sha256=membership(rows["test"]),
        field_boxes_sha256=detector["boxes_sha256"],
        nll=None,
        ece=None,
    )
    scores["field_strict"] = strict
    atomic_json(
        output / "inputs.json",
        {
            "external_overlap": overlap,
            "external_records": ext,
            "field_detector": detector,
            "unavailable_splits": {
                s: reason
                for s, reason in [
                    ("external", "No overlap-screened external photos"),
                    ("field_detected", "Detector missed every test image"),
                ]
                if s not in scores
            },
        },
    )
    return scores
