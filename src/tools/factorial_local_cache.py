"""Build SDD targets for the exact two training views in the 50-species global cache."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from birdcam_factorial_registry import (
    CACHE,
    MANIFEST,
    ROOT,
    TAXONOMY,
    file_sha,
    read_json,
    write_json,
)
from birdcam_factorial_teacher import (
    REGION_COUNT,
    SCALES,
    SPATIAL,
    BirdTraceLocalTeacher,
)
from birdtrace_kd_cache import decoded, index_rows, rendered
from expanded_kd_cache import open_cache, read_roster
from run_birdcam_factorial import exclusive

LOCAL = CACHE.with_name("sdd")
ARRAY = "train-local.npy"


def identity(global_cache, records, manifest_sha256, taxonomy_path, scales):
    meta = read_json(global_cache / "cache.json")
    keys, slots = read_roster(taxonomy_path)
    origin = meta["identity"]
    if (
        tuple(scales) != SCALES
        or len(keys) != 50
        or keys != origin["class_keys"]
        or slots != origin["native_indices"]
        or file_sha(taxonomy_path) != origin["taxonomy_sha256"]
        or manifest_sha256 != origin["manifest_sha256"]
        or read_json(global_cache / "train-index.json") != index_rows(records)
    ):
        raise ValueError(
            "Local targets must match train rows, orientations, class order and split"
        )
    return {
        "format": 1,
        "global_cache_sha256": file_sha(global_cache / "cache.json"),
        "manifest_sha256": manifest_sha256,
        "taxonomy_sha256": origin["taxonomy_sha256"],
        "teacher_sha256": origin["teacher_sha256"],
        "teacher_revision": origin["revision"],
        "feature": SPATIAL,
        "scales": list(scales),
        "orientations": ["canonical", "horizontal_flip"],
        "region_order": "scale ascending, row-major",
        "class_keys": keys,
        "native_indices": slots,
        "input": origin["input"],
        "extractor_sha256": file_sha(
            Path(__file__).with_name("birdcam_factorial_teacher.py")
        ),
        "builder_sha256": file_sha(Path(__file__)),
        "rows": len(records),
    }


def open_local_cache(
    path, records, *, manifest_sha256, taxonomy_path, global_cache, scales
):
    path = Path(path)
    meta = read_json(path / "cache.json")
    if meta["identity"] != identity(
        global_cache, records, manifest_sha256, taxonomy_path, scales
    ):
        raise ValueError("Incompatible SDD cache")
    if file_sha(path / ARRAY) != meta["sha256"]:
        raise ValueError("SDD array checksum mismatch")
    data = np.load(path / ARRAY, mmap_mode="r", allow_pickle=False)
    if data.shape != (len(records), 2, REGION_COUNT, 50) or data.dtype != np.float32:
        raise ValueError("Unexpected SDD array shape or dtype")
    return data


def produce(teacher, records, indices, cached_logits):
    local, global_logits = teacher(
        rendered([decoded(records[i], ROOT) for i in indices], 2)
    )
    expected = cached_logits[indices].reshape(-1, 50)
    np.testing.assert_allclose(global_logits, expected, atol=5e-4, rtol=1e-4)
    if not np.isfinite(local).all():
        raise FloatingPointError("Nonfinite training targets")
    return local.reshape(len(indices), 2, REGION_COUNT, 50), float(
        np.abs(global_logits - expected).max()
    )


def main():
    import PIL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-photos", type=int, default=4)
    parser.add_argument(
        "--verify-sample",
        action="store_true",
        help="check three real train images and flips; write no cache",
    )
    parser.add_argument(
        "--sample-output",
        type=Path,
        help="optional new NPZ for the bounded student smoke",
    )
    args = parser.parse_args()
    if args.batch_photos < 1:
        parser.error("batch size must be positive")
    if args.sample_output and not args.verify_sample:
        parser.error("--sample-output requires --verify-sample")
    expected_pillow = read_json(CACHE / "cache.json")["identity"]["pillow"]
    if PIL.__version__ != expected_pillow:
        raise ValueError(
            f"Renderer must match the global cache (Pillow {expected_pillow})"
        )
    with MANIFEST.open(encoding="utf8") as f:
        train = [r for line in f if (r := json.loads(line))["split"] == "train"]
    keys, _ = read_roster(TAXONOMY)
    manifest_sha = file_sha(MANIFEST)
    kwargs = {
        "manifest_sha256": manifest_sha,
        "taxonomy_path": TAXONOMY,
        "global_cache": CACHE,
        "scales": SCALES,
    }
    cache = open_cache(
        CACHE, "train", train, keys, manifest_sha, taxonomy_path=TAXONOMY
    )
    if args.verify_sample:
        teacher = BirdTraceLocalTeacher(TAXONOMY, args.device)
        indices = [0, len(train) // 2, len(train) - 1]
        local, diff = produce(teacher, train, indices, cache.logits)
        if args.sample_output:
            with args.sample_output.open("xb") as stream:
                np.savez(
                    stream,
                    local=local,
                    global_logits=cache.logits[indices],
                    photo_ids=[train[i]["photo_id"] for i in indices],
                    indices=indices,
                    manifest_sha256=manifest_sha,
                    taxonomy_sha256=file_sha(TAXONOMY),
                    teacher_sha256=read_json(CACHE / "cache.json")["identity"][
                        "teacher_sha256"
                    ],
                    max_abs_vs_cached_global=diff,
                )
        print(
            json.dumps(
                {
                    "photo_ids": [train[i]["photo_id"] for i in indices],
                    "shape": local.shape,
                    "max_abs_vs_cached_global": diff,
                }
            )
        )
        return
    with exclusive(LOCAL.parent / ".sdd-cache.lock"):
        if LOCAL.exists():
            open_local_cache(LOCAL, train, **kwargs)
            print(f"Verified {LOCAL}")
            return
        stage = LOCAL.with_name(".sdd-building")
        stage.mkdir(exist_ok=True)
        ident = identity(CACHE, train, manifest_sha, TAXONOMY, SCALES)
        progress = stage / "progress.json"
        state = (
            read_json(progress)
            if progress.exists()
            else {"identity": ident, "device": args.device, "blocks": {}}
        )
        if state["identity"] != ident or state["device"] != args.device:
            raise ValueError("Partial SDD cache uses different inputs or producer")
        write_json(progress, state)
        teacher = BirdTraceLocalTeacher(TAXONOMY, args.device)
        path = stage / ARRAY
        shape = (len(train), 2, REGION_COUNT, 50)
        array = np.lib.format.open_memmap(
            path, mode="r+" if path.exists() else "w+", dtype=np.float32, shape=shape
        )
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError("Partial SDD array layout changed")
        for start in range(0, len(train), 256):
            end = min(start + 256, len(train))
            block = array[start:end]
            key = str(start)
            if key in state["blocks"]:
                if hashlib.sha256(block).hexdigest() != state["blocks"][key]:
                    raise ValueError(f"Corrupt completed cache block {start}")
                continue
            for lo in range(start, end, args.batch_photos):
                hi = min(lo + args.batch_photos, end)
                local, _ = produce(teacher, train, list(range(lo, hi)), cache.logits)
                array[lo:hi] = local
            array.flush()
            state["blocks"][key] = hashlib.sha256(block).hexdigest()
            write_json(progress, state)
            print(f"SDD train photos {end}/{len(train)}", flush=True)
        del block, array
        write_json(
            stage / "cache.json",
            {"identity": ident, "sha256": file_sha(path), "device": args.device},
        )
        open_local_cache(stage, train, **kwargs)
        stage.rename(LOCAL)


if __name__ == "__main__":
    main()
