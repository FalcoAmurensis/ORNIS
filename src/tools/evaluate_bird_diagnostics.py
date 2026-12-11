"""Compute held-out classifier and representation diagnostics against the locked B0 train set."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from audit_detector_crop import decode, expand, letterbox
from evaluate_birdtrace_kd import EXPERIMENT, checked, external_rows, networks, read
from evaluate_crop_retraining import read_offline, score, test_rows
from evaluate_phase_candidate import load_net
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
from train_baseline import BATCH_SIZE, PREPROCESS, ROOT, WEIGHTS, prepare, write_json
from verify_b0 import BOXES, file_sha256

LOCK = ROOT / "bird_baseline/B0.lock.json"
SPLITS = ("val", "test", "field_detected", "external")


def representation_metrics(
    train_features, train_labels, features, labels, *, device="cuda", k=5
):
    """Exact cosine 5-NN against a disjoint reference, and cosine silhouette within the queries."""
    labels = np.asarray(labels)
    train_labels = np.asarray(train_labels)
    train = torch.as_tensor(train_features, dtype=torch.float32, device=device)
    query = torch.as_tensor(features, dtype=torch.float32, device=device)
    if (
        train.ndim != 2
        or query.ndim != 2
        or train.shape[1] != query.shape[1]
        or len(train) != len(train_labels)
        or len(query) != len(labels)
        or len(train) < k
        or not len(query)
        or k < 1
    ):
        raise ValueError("Invalid reference/query feature dimensions")
    for x in (train, query):
        if not torch.isfinite(x).all() or torch.any(x.norm(dim=1) == 0):
            raise ValueError("Cosine metrics require finite, nonzero feature vectors")
    train = F.normalize(train, dim=1)
    query = F.normalize(query, dim=1)
    correct, ties = 0, 0
    for start in range(0, len(query), 128):
        sim = query[start : start + 128] @ train.T
        # Equal similarities at the k-neighbor boundary retain locked reference order.
        nearest = sim.argsort(dim=1, descending=True, stable=True)[:, :k]
        values = sim.gather(1, nearest).cpu().numpy()
        candidates = train_labels[nearest.cpu().numpy()]
        for neighbors, weights, truth in zip(
            candidates, values, labels[start : start + 128], strict=True
        ):
            counts = np.bincount(neighbors)
            tied = np.flatnonzero(counts == counts.max())
            ties += int(len(tied) > 1)
            sums = np.bincount(neighbors, weights=weights, minlength=len(counts))
            predicted = tied[np.argmax(sums[tied])]
            correct += int(predicted == truth)
    distinct = len(np.unique(labels))
    with threadpool_limits(limits=4, user_api="blas"):
        silhouette = (
            float(silhouette_score(np.asarray(features), labels, metric="cosine"))
            if 1 < distinct < len(labels)
            else None
        )
    return {
        "silhouette_score": silhouette,
        "knn_accuracy": correct / len(labels),
        "knn_correct": correct,
        "knn_k": k,
        "knn_tie_count": ties,
    }


def load_inputs(lock):
    manifest = checked(
        ROOT / lock["object_manifest"], lock["sha256"][lock["object_manifest"]]
    )
    rows = {k: [] for k in ("train", "val", "test")}
    groups, photos = {}, set()
    for line in manifest.read_bytes().splitlines():
        r = json.loads(line)
        split, key, pid = r["split"], r["group_id"], r["photo_id"]
        if pid in photos or groups.setdefault(key, split) != split:
            raise ValueError("Photo or group leaks across reference and evaluation")
        photos.add(pid)
        rows[split].append(r)
    if tuple(map(len, rows.values())) != (25200, 1907, 1903):
        raise ValueError("Unexpected B0 split size")
    records = read(checked(ROOT / BOXES, lock["sha256"][BOXES.as_posix()]))
    test = {r["photo_id"]: r for r in rows["test"]}
    if len(records) != len(test) or {r["photo_id"] for r in records} != test.keys():
        raise ValueError("Frozen detector membership mismatch")
    rows["test"] = [test[r["photo_id"]] for r in records]
    for b, r in zip(records, rows["test"], strict=True):
        if (
            r["sha256"] != b["offline_sha256"]
            or r["source_sha256"] != b["sha256"]
            or r["training_label"] != b["true_label"]
            or r["group_id"] != b["group_id"]
        ):
            raise ValueError("Detector view and offline source differ")
    selected = [bool(r["v0_boxes"]) for r in records]
    rows["field_detected"] = [
        r for r, hit in zip(rows["test"], selected, strict=True) if hit
    ]
    external, external_pixels, screen = external_rows(lock)
    rows["external"] = [
        {
            "photo_id": r["sha256"],
            "sha256": r["sha256"],
            "training_label": r["true_label"],
            "group_id": r["group_id"],
        }
        for r in external
    ]
    return rows, records, external_pixels, screen


def dataset_index(rows, keys):
    index = {}
    for split, records in rows.items():
        members = []
        for r in records:
            label = keys.index(r["training_label"])
            if r.get("class_index", label) != label:
                raise ValueError("Manifest label indexing differs from model classes")
            members.append(
                {
                    "id": r["photo_id"],
                    "class_index": label,
                    "group_id": r["group_id"],
                    "offline_sha256": r["sha256"],
                }
            )
        index[split] = members
    return index


@torch.inference_mode()
def collect(nets, rows, records, external_pixels, lock, device):
    raw = test_rows(ROOT / lock["raw_manifest"], lock["sha256"][lock["raw_manifest"]])
    center = WEIGHTS.transforms()

    def field_pixels(r):
        rgb = decode(raw[r["photo_id"]])
        if r["v0_boxes"]:
            region = expand(r["v0_boxes"][0]["xyxy"], rgb.size)
            return prepare(letterbox(rgb.crop(region)).unsqueeze(0), "cpu")[0]
        return center(rgb)

    outputs = {tag: {} for tag in nets}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for split in ("train", *SPLITS):
            members = records if split == "field_detected" else rows[split]
            n = len(rows[split])
            for tag, net in nets.items():
                width = net.classifier[-1].in_features
                outputs[tag][split] = (
                    np.empty((n, width), np.float32),
                    np.empty((n, net.classifier[-1].out_features), np.float32),
                )
            offset = 0
            for start in range(0, len(members), BATCH_SIZE):
                batch = members[start : start + BATCH_SIZE]
                keep = None
                if split == "field_detected":
                    x = torch.stack(list(pool.map(field_pixels, batch))).to(device)
                    keep = np.asarray([bool(r["v0_boxes"]) for r in batch])
                elif split == "external":
                    x = prepare(external_pixels[start : start + len(batch)], device)
                else:
                    x = prepare(
                        torch.stack(list(pool.map(read_offline, batch))), device
                    )
                length = len(batch) if keep is None else int(keep.sum())
                for tag, net in nets.items():
                    pooled = F.adaptive_avg_pool2d(net.features(x), (1, 1)).flatten(1)
                    logits = net.classifier(pooled)
                    vec, pred = outputs[tag][split]
                    v, y = pooled.cpu().numpy(), logits.cpu().numpy()
                    vec[offset : offset + length] = v if keep is None else v[keep]
                    pred[offset : offset + length] = y if keep is None else y[keep]
                offset += length
                if start and start % 4096 == 0:
                    print(
                        f"Scored {start}/{len(members)} {split} photos with {len(nets)} students",
                        flush=True,
                    )
            if offset != n:
                raise ValueError(f"Incomplete {split} extraction")
            print(f"Scored {n} {split} photos with {len(nets)} students", flush=True)
    return outputs


def verify_saved_predictions(run_dir, tag, index, scores, keys):
    with np.load(run_dir / tag / "val_logits.npz", allow_pickle=False) as prior:
        ids = prior["photo_id"].tolist()
        if prior["classes"].tolist() != keys or len(set(ids)) != len(ids):
            raise ValueError("Incompatible saved validation logits")
        val = {
            pid: keys[i] for pid, i in zip(ids, prior["logits"].argmax(1), strict=True)
        }
    post = run_dir / "postselection"
    test = read(post / "predictions.json")
    external = read(post / "external_predictions.json")
    expected = {
        "val": val,
        "test": {r["photo_id"]: r[tag + "_offline"] for r in test},
        "field_detected": {
            r["photo_id"]: r[tag + "_field"]
            for r in test
            if r[tag + "_field"] is not None
        },
        "external": {r["sha256"]: r[tag + "_full_frame"] for r in external},
    }
    replay = {}
    for split, wanted in expected.items():
        records = index[split]
        if len(records) != len(wanted) or any(
            wanted[row["id"]] != keys[p]
            for row, p in zip(records, scores[split][1].argmax(1), strict=True)
        ):
            raise ValueError(
                f"Previously recorded {tag}/{split} top-1 predictions differ"
            )
        replay[split] = len(records)
    return replay


def fingerprint(lock, run_dir, package):
    code = ["evaluate_bird_diagnostics.py", "bird_classification_metrics.py"]
    files = {"B0.lock": file_sha256(LOCK)}
    for name, path in (
        ("object_manifest", lock["object_manifest"]),
        ("raw_manifest", lock["raw_manifest"]),
        ("boxes", BOXES.as_posix()),
    ):
        expected = lock["sha256"][path]
        checked(ROOT / path, expected)
        files[name] = expected
    files.update({name: file_sha256(ROOT / "src/tools" / name) for name in code})
    if package:
        files.update(
            {
                "model.json": file_sha256(package / "model.json"),
                "weights.pt": file_sha256(package / "weights.pt"),
            }
        )
    else:
        files.update(
            {
                f: file_sha256(run_dir / f)
                for f in (
                    "selected.json",
                    "postselection/predictions.json",
                    "postselection/external_predictions.json",
                )
            }
        )
        for c in read(run_dir / "selected.json")["candidates"]:
            tag = c["variant"]
            for name in ("weights.pt", "model.json", "metrics.json", "val_logits.npz"):
                files[f"{tag}/{name}"] = file_sha256(run_dir / tag / name)
    return files


def run(run_dir, output, package, device):
    from bird_classification_metrics import classification_metrics

    lock = read(LOCK)
    identity = fingerprint(lock, run_dir, package)
    assets = output / "students"
    target = output / "metrics.json"
    if target.exists():
        saved = read(target)
        if saved != read(assets / "metrics.json"):
            raise ValueError("Published diagnostics differ from the student bundle")
        if saved["input_hashes"] != identity:
            raise ValueError(
                "Inputs differ from existing diagnostics; choose a fresh --output"
            )
        for name, sha in saved["artifact_hashes"].items():
            checked(output / name, sha)
        print(f"Verified existing diagnostics at {target}", flush=True)
        return
    if assets.exists():
        # The final JSON is also in the student bundle, for recovery after interrupted publication.
        bundled = read(assets / "metrics.json")
        if bundled["input_hashes"] != identity:
            raise ValueError("Existing student assets belong to different inputs")
        for name, sha in bundled["artifact_hashes"].items():
            checked(output / name, sha)
        publish_summary(target, bundled)
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    pkg_path = lock["model_package"] + "/model.json"
    canonical = read(checked(ROOT / pkg_path, lock["sha256"][pkg_path]))
    classes = canonical["classes"]
    keys = [c["key"] for c in classes]
    if package:
        pkg = read(package / "model.json")
        if (
            pkg["classes"] != classes
            or pkg["preprocessing"] != PREPROCESS
            or pkg["architecture"] != canonical["architecture"]
        ):
            raise ValueError(
                "Package must use the B0 MobileNetV2 architecture, classes, and preprocessing"
            )
        nets = {
            package.name: load_net(
                package / "weights.pt", pkg["weights_sha256"], classes, device
            )
        }
    else:
        nets = networks(run_dir, device, read(run_dir / "selected.json"), classes, lock)
    rows, records, external_pixels, screen = load_inputs(lock)
    index = dataset_index(rows, keys)
    arrays = collect(nets, rows, records, external_pixels, lock, device)
    labels = {
        split: np.array([r["class_index"] for r in group], np.int64)
        for split, group in index.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "students"
        stage.mkdir()
        write_json(stage / "sample-index.json", index)
        summary = {
            "classes": classes,
            "class_order": keys,
            "input_hashes": identity,
            "models": {},
            "external_screen": screen,
            "versions": {
                m: version(m) for m in ("torch", "torchvision", "numpy", "scikit-learn")
            },
            "device": str(device),
            "method": {
                "features": "1,280D global average pooled MobileNetV2 features before dropout and final linear head",
                "reference": "25,200 canonical training views only; every query photo is external to the reference",
                "knn": "Exact cosine, k=5, majority vote. Tied vote uses the sum of neighbor cosine similarities, then project class order. Equal-distance neighbors retain manifest order.",
                "silhouette": "Exact cosine distances within each evaluation split; labels are ground-truth classes.",
                "field_strict": "475 detector misses have no classifier logits or embeddings; report strict coverage, accuracy and F1 using an extra confusion column.",
                "index": "Field rows refer to source photo IDs; offline_sha256 identifies the offline crop. SHA-pinned source and detector records determine field pixels.",
            },
        }
        for tag, evaluated in arrays.items():
            model_dir = stage / tag
            model_dir.mkdir()
            replay = (
                verify_saved_predictions(run_dir, tag, index, evaluated, keys)
                if not package
                else None
            )
            reference = evaluated["train"][0]
            np.save(model_dir / "train-features.npy", reference, allow_pickle=False)
            splits = {}
            for split in SPLITS:
                feature, logits = evaluated[split]
                out = classification_metrics(logits, labels[split])
                out.update(
                    representation_metrics(
                        reference,
                        labels["train"],
                        feature,
                        labels[split],
                        device=device,
                    )
                )
                ids = np.asarray([r["id"] for r in index[split]])
                np.savez(
                    model_dir / f"{split}.npz",
                    sample_id=ids,
                    labels=labels[split],
                    logits=logits,
                    features=feature,
                )
                splits[split] = out
            field = evaluated["field_detected"][1].argmax(1)
            guesses = {
                r["id"]: keys[i]
                for r, i in zip(index["field_detected"], field, strict=True)
            }
            strict = [
                {
                    "true_label": keys[r["class_index"]],
                    "prediction": guesses.get(r["id"]),
                }
                for r in index["test"]
            ]
            splits["field_strict"] = score(strict, keys, "prediction")
            splits["field_strict"]["coverage"] = len(field) / len(strict)
            summary["models"][tag] = {
                "splits": splits,
                "verified_top1_by_split": replay,
                "reference_count": len(reference),
            }
            print(f"Verified and scored {tag}", flush=True)
        summary["artifact_hashes"] = {
            p.relative_to(Path(tmp)).as_posix(): file_sha256(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        write_json(stage / "metrics.json", summary)
        stage.rename(assets)
        publish_summary(target, summary)
    print(f"Saved {target}", flush=True)


def publish_summary(path, data):
    draft = path.with_suffix(".tmp")
    write_json(draft, data)
    draft.replace(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--run-dir", type=Path, default=EXPERIMENT)
    source.add_argument(
        "--package",
        type=Path,
        help="Explicitly selected, compatible student checkpoint package",
    )
    cli.add_argument("--output", type=Path)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    if args.package and args.output is None:
        cli.error("--package requires a fresh --output directory")
    run(
        args.run_dir,
        args.output or args.run_dir / "diagnostics",
        args.package,
        args.device,
    )
