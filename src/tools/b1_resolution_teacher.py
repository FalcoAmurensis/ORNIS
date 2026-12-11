"""Extract native BirdTrace features in its ORT environment, then score in PyTorch."""

import tempfile
from functools import partial
from pathlib import Path

import numpy as np
from b1_resolution_eval import (
    CACHE,
    DIAGNOSTICS_SHA,
    HISTORICAL,
    MANIFEST_SHA,
    PROJECT,
    ROSTER,
    ROSTER_SHA,
    check_identity,
    check_receipt,
    field_or_external,
    identity,
    raw_batches,
)
from birdtrace_kd_cache import (
    FEATURE,
    NATIVE,
    OFFICIAL_SHA,
    PACKAGE,
    WIDTH,
    decoded,
    rendered,
)
from ce_backbone_analysis import FIELD_BOXES_SHA, _json, _read, _sha
from expanded_kd_cache import open_cache, read_roster

ARCHIVE_SHA = "1826db0ee6eee60470971936b34953e2a135b8e16719e05740edb2a8ea484451"
CACHE_SHA = "201fb259f5f75db0d80caba20391aff12fca69f272b92e3156cbce9b2c44fa0b"
EXTRACTED = ("test", "field_detected", "external")


def source_binding(keys):
    archived = HISTORICAL / "teacher-test.json"
    if _sha(archived) != ARCHIVE_SHA or _sha(PACKAGE / "model.onnx") != OFFICIAL_SHA:
        raise ValueError("Frozen BirdTrace model or archived test receipt changed")
    historical = _read(archived)
    if (
        historical["class_order"] != keys
        or historical["field_boxes_sha256"] != FIELD_BOXES_SHA
        or historical["manifest_sha256"] != MANIFEST_SHA
        or historical["taxonomy_sha256"] != ROSTER_SHA
        or _sha(HISTORICAL / "teacher-test-logits.npz") != historical["logits_sha256"]
    ):
        raise ValueError("BirdTrace reference archive differs from the student cohort")
    return {
        "manifest_sha256": MANIFEST_SHA,
        "taxonomy_sha256": ROSTER_SHA,
        "class_order": keys,
        "weights_sha256": OFFICIAL_SHA,
        "feature": FEATURE,
        "field_boxes_sha256": FIELD_BOXES_SHA,
        "reference_sha256": historical["logits_sha256"],
        "external_receipt_sha256": DIAGNOSTICS_SHA,
    }


def extract(root, rows, keys):
    import fcntl

    from birdtrace_kd_graph import check_native_batch, open_graph, session

    dest = root / "evaluation/birdtrace-native"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ".birdtrace-native.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding = source_binding(keys)
        names = [s + ".npz" for s in EXTRACTED]
        if dest.exists():
            check_receipt(dest, binding, names)
            return
        model = PACKAGE / "model.onnx"
        graph, weight, bias = open_graph(model)
        net = session(graph)
        del graph
        probe = [
            decoded(rows["test"][i], PROJECT) for i in (0, len(rows["test"]) // 2, -1)
        ]
        parity = check_native_batch(model, net, weight, bias, rendered(probe, 1))
        del weight, bias
        _, slots = read_roster(ROSTER)
        with (
            tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
            np.load(
                HISTORICAL / "teacher-test-logits.npz", allow_pickle=False
            ) as archived,
        ):
            staging = Path(tmp) / "native"
            staging.mkdir()
            test_ids = identity(rows["test"], keys, "test")
            check_identity(archived, test_ids, ("class_order", "photo_id", "labels"))
            field_ids = identity(rows["field_detected"], keys, "field_detected")[
                "photo_id"
            ]
            if not np.array_equal(
                test_ids["photo_id"][archived["field_indices"]], field_ids
            ):
                raise ValueError("Archived BirdTrace operational photo IDs differ")
            for split in EXTRACTED:
                loader = (
                    partial(decoded, root=PROJECT)
                    if split == "test"
                    else partial(field_or_external, split=split, size=384)
                )
                logits, features = [], []
                for batch in raw_batches(rows[split], loader, 8):
                    native, pooled = net.run(
                        [NATIVE, FEATURE], {"image": rendered(batch, 1)}
                    )
                    if (
                        native.shape != (len(batch), 10480)
                        or pooled.shape != (len(batch), WIDTH)
                        or not np.isfinite(native).all()
                        or not np.isfinite(pooled).all()
                    ):
                        raise ValueError("Invalid BirdTrace native outputs")
                    logits.append(native[:, slots])
                    features.append(pooled)
                z, f = np.concatenate(logits), np.concatenate(features)
                if split in ("test", "field_detected"):
                    original = archived[
                        "test_logits" if split == "test" else "field_logits"
                    ]
                    np.testing.assert_allclose(z, original, atol=5e-4, rtol=1e-4)
                    if not np.array_equal(z.argmax(1), original.argmax(1)):
                        raise ValueError(f"Archived BirdTrace Top-1 differs on {split}")
                    parity[split] = {
                        "rows": len(z),
                        "max_abs": float(np.max(np.abs(z - original))),
                    }
                    z = original
                np.savez_compressed(
                    staging / (split + ".npz"),
                    **identity(rows[split], keys, split),
                    logits=z,
                    features=f,
                )
                print(f"BirdTrace native {split}: {len(z)} rows", flush=True)
            _json(
                staging / "receipt.json",
                {
                    "binding": binding,
                    "parity": parity,
                    "files": {name: _sha(staging / name) for name in names},
                },
            )
            staging.rename(dest)


def teacher_outputs(root, rows, keys):
    """Return all four panels and 60,000 train-only canonical reference features."""
    dest = root / "evaluation/birdtrace-native"
    if not dest.exists():
        raise FileNotFoundError(
            f"Missing {dest}. Run teacher-extract in the BirdTrace ORT environment."
        )
    check_receipt(dest, source_binding(keys), [s + ".npz" for s in EXTRACTED])
    if _sha(CACHE / "cache.json") != CACHE_SHA:
        raise ValueError("The native BirdTrace train/validation cache changed")
    caches = {
        s: open_cache(CACHE, s, rows[s], keys, MANIFEST_SHA, taxonomy_path=ROSTER)
        for s in ("train", "val")
    }
    outputs = {"val": (caches["val"].logits[:, 0], caches["val"].features[:, 0])}
    for split in EXTRACTED:
        ids = identity(rows[split], keys, split)
        with np.load(dest / (split + ".npz"), allow_pickle=False) as data:
            check_identity(data, ids, ids)
            outputs[split] = data["logits"], data["features"]
    return outputs, caches["train"].features[:, 0]
