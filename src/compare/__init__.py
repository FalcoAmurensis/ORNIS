"""Compare two executors on identical fixed test crops or annotated frames."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from birdcam.inference import load_backend
from birdcam.packages import read_labels


def read_cases(manifest, root, split, per_class):
    cases = []
    counts = Counter()
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split", "test") != split:
                continue
            species = row.get("species_id")
            if species is None and "training_label" in row:
                species = "birdcam:" + row["training_label"]
            if per_class and counts[species] >= per_class:
                continue
            cases.append((root / row["relative_path"], species, row.get("sha256"), row.get("boxes")))
            counts[species] += 1
    if not cases:
        raise ValueError("No samples matched the requested split")
    return cases


def evaluate(package, backend, device, precision, cases, threshold, workspace):
    options = {}
    if backend == "tensorrt":
        options["trt_build"] = {"tensorrt_build_on_load": False, "tensorrt_precision": precision,
                                "tensorrt_workspace_mib": workspace}
    with closing(load_backend(package, device, backend=backend, precision=precision, **options)) as task:
        task.smoke_test()
        manifest = task.manifest
        role = manifest["role"]
        outputs = []
        hashes = []
        for path, _, checksum, _ in cases:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if checksum and digest != checksum:
                raise ValueError(f"Sample checksum mismatch: {path}")
            hashes.append(digest)
            with Image.open(io.BytesIO(data)) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            if role == "classifier":
                batch = task.preprocess(rgb)
                result = task.infer_logits(batch)
                outputs.append((hashlib.sha256(batch.tobytes()).digest(), result[0].copy()))
            else:
                outputs.append(task.detect(rgb, threshold))
        info = {"model_id": manifest["model_id"], "version": manifest["version"], "role": role,
                "runtime": getattr(task, "runtime_provenance", None), "precision_requested": precision}
    return outputs, hashes, info


def accuracy(scores, truth, classes):
    predictions = scores.argmax(axis=1)
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (truth, predictions), 1)
    totals = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * matrix.diagonal(), totals, out=np.zeros(classes), where=totals > 0)
    return {"accuracy": float((predictions == truth).mean()), "macro_f1_all_package_classes": float(f1.mean())}


def classifier_metrics(left, right, ids, truth, k):
    if any(a[0] != b[0] for a, b in zip(left, right)):
        raise ValueError("Classifier preprocessing differs on the same decoded input")
    a, b = (np.stack([row[1] for row in outputs]).astype(np.float64) for outputs in (left, right))
    if a.shape != b.shape or a.shape[1] != len(ids) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid classifier output dimensions or nonfinite logits")
    k = min(k, len(ids))
    order_a, order_b = (np.argsort(-scores, axis=1, kind="stable")[:, :k] for scores in (a, b))
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide((a*b).sum(axis=1), norms, out=np.zeros(len(a)), where=norms > 0)
    result = {"preprocessing_identical": True, "logits_max_abs": float(np.abs(a-b).max()),
              "cosine_mean": float(cosine[norms > 0].mean()) if np.any(norms > 0) else None,
              "cosine_defined_samples": int((norms > 0).sum()), "top_k": k,
              "top1_agreement": float((order_a[:, 0] == order_b[:, 0]).mean()),
              "topk_set_agreement": float((np.sort(order_a, axis=1) == np.sort(order_b, axis=1)).all(axis=1).mean())}
    if any(label is not None for label in truth):
        indices = {label: i for i, label in enumerate(ids)}
        if any(label not in indices for label in truth):
            raise ValueError("Missing or unknown ground truth species_id")
        targets = np.array([indices[label] for label in truth])
        before, after = (accuracy(scores, targets, len(ids)) for scores in (a, b))
        result.update(reference=before, candidate=after, delta={key: after[key]-val for key, val in before.items()})
    return result


def match_boxes(reference, candidate):
    from birdcam.common.geometry import overlap as iou

    pairs = sorted(((iou(a[0], b[0]), i, j) for i, a in enumerate(reference) for j, b in enumerate(candidate)),
                   reverse=True)
    used_i, used_j, matches = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < .5:
            break
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            matches.append((i, j))
    return matches


def detector_metrics(left, right, cases):
    counts = {"reference_boxes": 0, "candidate_boxes": 0, "matched": 0}
    max_xy = max_score = 0.
    positives = {"reference": 0, "candidate": 0}
    annotated_count = sum(case[3] is not None for case in cases)
    if annotated_count not in (0, len(cases)):
        raise ValueError("Provide boxes (including [] for empty frames) for all frames or none")
    gt_count = 0
    for reference, candidate, (_, _, _, truth) in zip(left, right, cases):
        counts["reference_boxes"] += len(reference)
        counts["candidate_boxes"] += len(candidate)
        matches = match_boxes(reference, candidate)
        counts["matched"] += len(matches)
        for i, j in matches:
            max_xy = max(max_xy, float(np.abs(np.subtract(reference[i][0], candidate[j][0])).max()))
            max_score = max(max_score, abs(reference[i][1] - candidate[j][1]))
        if truth is not None:
            annotated = [(box, 1.) for box in truth]
            gt_count += len(annotated)
            for key, hits in (("reference", reference), ("candidate", candidate)):
                positives[key] += len(match_boxes(annotated, hits))
    counts.update(reference_only=counts["reference_boxes"]-counts["matched"],
                  candidate_only=counts["candidate_boxes"]-counts["matched"],
                  matched_max_abs_px=max_xy if counts["matched"] else None,
                  matched_max_abs_score=max_score if counts["matched"] else None)
    if annotated_count:
        counts["ground_truth"] = {"boxes": gt_count}
        for key, tp in positives.items():
            counts["ground_truth"][key] = {"tp": tp, "fn": gt_count-tp, "fp": counts[key+"_boxes"]-tp}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL rows with relative_path, optional split/sha256/species_id/boxes")
    parser.add_argument("--image-root", type=Path)
    for side in ("reference", "candidate"):
        parser.add_argument("--" + side, type=Path, required=True, metavar="PACKAGE")
        parser.add_argument("--" + side + "-backend", required=True, choices=["pytorch", "onnxruntime", "tensorrt"])
        parser.add_argument("--" + side + "-device", default="auto")
        parser.add_argument("--" + side + "-precision", default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--per-class", type=int, help="First N samples per species in manifest order")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--workspace-mib", type=int, default=256)
    parser.add_argument("--output", type=Path, help="Write the completed JSON report to this path")
    args = parser.parse_args()
    if (args.per_class is not None and args.per_class < 1 or args.top_k < 1
            or not 0 <= args.threshold <= 1 or args.workspace_mib < 1):
        parser.error("Invalid sample limit, top-k, workspace or confidence threshold")
    cases = read_cases(args.manifest, args.image_root or args.manifest.parent, args.split, args.per_class)
    results = [evaluate(getattr(args, side), getattr(args, side+"_backend"), getattr(args, side+"_device"),
                        getattr(args, side+"_precision"), cases, args.threshold, args.workspace_mib)
               for side in ("reference", "candidate")]
    (left, hashes, ref), (right, other, cand) = results
    if hashes != other or ref["role"] != cand["role"]:
        raise ValueError("Inputs changed between passes or model roles differ")
    if ref["role"] == "classifier":
        ids, other_ids = ([r["species_id"] for r in read_labels(path)] for path in (args.reference, args.candidate))
        if ids != other_ids:
            raise ValueError("Class index order differs")
        metrics = classifier_metrics(left, right, ids, [case[1] for case in cases], args.top_k)
    else:
        metrics = detector_metrics(left, right, cases)
        metrics["confidence_threshold"] = args.threshold
    report = json.dumps({"samples": len(cases), "split": args.split, "per_class_limit": args.per_class,
                      "ordered_images_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
                      "reference": ref, "candidate": cand, "metrics": metrics}, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
