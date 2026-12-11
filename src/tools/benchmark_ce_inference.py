"""Compare the five selected CE classifiers on one RTX GPU and identical real photos."""

import ctypes
import platform
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from ce_backbone_b3 import register_b3
from ce_backbone_data import MANIFEST_SHA, cached_pixels, locked_rows
from ce_backbone_train import build_model, configure_runtime
from filelock import FileLock
from run_ce_backbones import EXPANDED, STUDY, read, sha, write_json
from train_baseline import prepare

SEED = 42
N_UNIQUE = 256
BATCH_SIZES = (1, 32)
MIN_BLOCK_SECONDS = 3.0
WARMUP_CALLS = {1: 32, 32: 12}
OUTPUT = STUDY / "evaluation/inference-benchmark.json"


def select_photos(rows, n_species):
    """Draw five per species and one extra for six random species, then shuffle."""
    labels = np.array([row["class_index"] for row in rows])
    rng = np.random.default_rng(SEED)
    n_each, extra = divmod(N_UNIQUE, n_species)
    indices = []
    for order, species in enumerate(rng.permutation(n_species)):
        pool = np.flatnonzero(labels == species)
        indices.extend(rng.choice(pool, n_each + (order < extra), replace=False))
    return rng.permutation(indices)


@contextmanager
def nvml_counter():
    """Read the physical device's cumulative, gross board energy in millijoules."""
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    handle = ctypes.c_void_p()
    lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.nvmlDeviceGetTotalEnergyConsumption.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong),
    ]

    def checked(code):
        if code != 0:
            raise RuntimeError(f"NVML call failed with status {code}")

    def counter():
        value = ctypes.c_ulonglong()
        checked(lib.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(value)))
        return value.value

    checked(lib.nvmlInit_v2())
    try:
        count = ctypes.c_uint()
        checked(lib.nvmlDeviceGetCount_v2(ctypes.byref(count)))
        if count.value != 1 or torch.cuda.device_count() != 1:
            raise ValueError("This benchmark expects exactly one physical and CUDA GPU")
        checked(lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)))
        driver = ctypes.create_string_buffer(96)
        checked(lib.nvmlSystemGetDriverVersion(driver, len(driver)))
        yield counter, driver.value.decode()
    finally:
        checked(lib.nvmlShutdown())


def conv_linear_macs(model, image):
    macs = 0

    def add(module, _inputs, output):
        nonlocal macs
        if isinstance(module, torch.nn.Conv2d):
            macs += output.numel() * module.weight[0].numel()
        else:
            macs += output.numel() * module.in_features

    hooks = [
        mod.register_forward_hook(add)
        for mod in model.modules()
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))
    ]
    try:
        model(image)
    finally:
        for hook in hooks:
            hook.remove()
    return macs


def archived_predictions(entry, selection, rows, indices):
    folder = STUDY / "evaluation/runs" / f"{entry['backbone']}-s{SEED}"
    receipt = read(folder / "receipt.json")
    archive = folder / "predictions.npz"
    if (
        receipt["weights_sha256"] != entry["weights_sha256"]
        or receipt["class_order"] != selection["class_order"]
        or receipt["manifest_sha256"] != MANIFEST_SHA
        or receipt["backbone"] != entry["backbone"]
        or receipt["seed"] != SEED
        or receipt["predictions_sha256"] != sha(archive)
    ):
        raise ValueError(
            f"Archived evaluation differs from selection for {entry['backbone']}"
        )
    with np.load(archive, allow_pickle=False) as data:
        expected = {
            "photo_id": [str(rows[i]["photo_id"]) for i in indices],
            "group_id": [rows[i]["group_id"] for i in indices],
            "labels": [rows[i]["class_index"] for i in indices],
            "input_sha256": [rows[i]["sha256"] for i in indices],
        }
        if any(
            not np.array_equal(data[key][indices], value)
            for key, value in expected.items()
        ):
            raise ValueError("Benchmark photos differ from the selected test photos")
        return receipt["predictions_sha256"], data["offline_logits"][indices]


def footprint(model, pixels, size):
    """Measure actual allocated memory with just one model and one same-size batch resident."""
    batch = pixels[:size].cuda()
    model(batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    output = model(batch)
    torch.cuda.synchronize()
    if output.shape != (size, 50):
        raise ValueError(f"Unexpected output shape {output.shape}")
    return torch.cuda.max_memory_allocated()


def load_models(selection, rows, indices, pixels):
    entries = {row["backbone"]: row for row in selection["runs"] if row["seed"] == SEED}
    if set(entries) != set(EXPANDED) or len(selection["runs"]) != 15:
        raise ValueError("Incomplete frozen backbone selection")
    models, records = {}, {}
    for name in EXPANDED:
        entry = entries[name]
        path = STUDY / entry["run_dir"] / entry["weights"]
        if sha(path) != entry["weights_sha256"]:
            raise ValueError(f"Changed weights for {name}")
        archive_sha, expected_logits = archived_predictions(
            entry, selection, rows, indices
        )
        model = build_model(name, len(selection["class_order"]), seed=SEED).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.cuda()
        record = {
            "weights_sha256": entry["weights_sha256"],
            "predictions_sha256": archive_sha,
            "parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_bytes": path.stat().st_size,
            "macs_per_image": conv_linear_macs(model, pixels[:1].cuda()),
            "parity": {"n": len(indices)},
        }
        for size in BATCH_SIZES:
            peak = footprint(model, pixels, size)
            outputs = torch.cat(
                [model(batch.cuda()).cpu() for batch in pixels.split(size)]
            ).numpy()
            correct = int((outputs.argmax(1) == expected_logits.argmax(1)).sum())
            if not np.isfinite(outputs).all() or correct != len(indices):
                raise ValueError(
                    f"{name} batch {size} reproduced {correct}/{len(indices)} predictions"
                )
            record["parity"][f"batch{size}_top1_matches"] = correct
            record["parity"][f"batch{size}_max_abs_logit_delta"] = float(
                np.abs(outputs - expected_logits).max()
            )
            record[f"batch{size}"] = {
                "batch_size": size,
                "peak_allocated_bytes": peak,
                "rounds": [],
            }
        record["parity"]["top1_matches"] = record["parity"]["batch32_top1_matches"]
        records[name] = record
        models[name] = model.cpu()
        torch.cuda.empty_cache()
    return models, records


def timed_block(model, batches, size, counter, round_number):
    for i in range(WARMUP_CALLS[size]):
        model(batches[i % len(batches)])
    torch.cuda.synchronize()
    timings = []
    energy_start = counter()
    start = time.perf_counter_ns()
    while True:
        for batch in batches:
            before = time.perf_counter_ns()
            model(batch)
            torch.cuda.synchronize()
            timings.append((time.perf_counter_ns() - before) / 1e6)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if elapsed >= MIN_BLOCK_SECONDS * 1000 and len(timings) >= (
            32 if size == 32 else N_UNIQUE
        ):
            break
    energy_end = counter()
    if energy_end <= energy_start:
        raise RuntimeError("GPU board energy counter did not advance")
    return {
        "round": round_number,
        "wall_ms": elapsed,
        "call_ms": timings,
        "energy_start_mj": energy_start,
        "energy_end_mj": energy_end,
        "energy_mj": energy_end - energy_start,
    }


def summarize(size, record):
    blocks = record["rounds"]
    times = np.concatenate([b["call_ms"] for b in blocks])
    wall_s = sum(b["wall_ms"] for b in blocks) / 1000
    images = len(times) * size
    record.update(
        calls=len(times),
        images=images,
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        throughput_images_s=images / wall_s,
        gpu_seconds_per_10000=wall_s * 10000 / images,
        board_wh_per_1000=sum(b["energy_mj"] for b in blocks) / 3600 / images,
    )


@torch.inference_mode()
def benchmark():
    configure_runtime()
    register_b3()
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for the matched-device benchmark")
    keys, split_rows = locked_rows()
    rows = split_rows["test"]
    selection_path = STUDY / "selection-15.json"
    selection = read(selection_path)
    if (
        selection["study_sha256"] != sha(STUDY / "study-15.json")
        or selection["manifest_sha256"] != MANIFEST_SHA
        or selection["class_order"] != keys
    ):
        raise ValueError("Study identity differs from the locked dataset")
    indices = select_photos(rows, len(keys))
    # Stage on CPU for the isolated one-batch memory measurements.
    pixels = prepare(cached_pixels(rows)[indices], "cuda").cpu()
    models, records = load_models(selection, rows, indices, pixels)
    device_images = pixels.cuda()
    batches = {size: device_images.split(size) for size in BATCH_SIZES}
    schedules = []
    with nvml_counter() as (counter, driver):
        for r in range(len(EXPANDED)):
            order = EXPANDED[r:] + EXPANDED[:r]
            schedules.append(order)
            for position, name in enumerate(order):
                model = models[name].cuda()
                sizes = BATCH_SIZES if (r + position) % 2 == 0 else BATCH_SIZES[::-1]
                for size in sizes:
                    result = timed_block(model, batches[size], size, counter, r + 1)
                    records[name][f"batch{size}"]["rounds"].append(result)
                print(f"Round {r + 1}/{len(EXPANDED)}: {name}", flush=True)
                model.cpu()
                torch.cuda.empty_cache()
    for metrics in records.values():
        for size in BATCH_SIZES:
            summarize(size, metrics[f"batch{size}"])
    return {
        "schema_version": 1,
        "measured_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 -- CUDA environment uses Python 3.10.
        "selection_sha256": sha(selection_path),
        "study_sha256": selection["study_sha256"],
        "manifest_sha256": MANIFEST_SHA,
        "script_sha256": sha(Path(__file__)),
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "driver": driver,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "dtype": "float32",
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "host_torch_threads": torch.get_num_threads(),
        },
        "protocol": {
            "seed": SEED,
            "rounds": len(schedules),
            "order": schedules,
            "batch_sizes": BATCH_SIZES,
            "n_unique": N_UNIQUE,
            "warmup_calls": WARMUP_CALLS,
            "min_block_seconds": MIN_BLOCK_SECONDS,
            "samples": [
                {
                    "test_index": int(i),
                    "photo_id": str(rows[i]["photo_id"]),
                    "class_index": rows[i]["class_index"],
                }
                for i in indices
            ],
            "sample_selection": "Balanced seeded sample spanning all 50 classes, same shuffled order in every full cycle.",
            "timing": "Eval/inference mode, pre-normalized FP32 NCHW 224x224 inputs on GPU, classifier forward to 50 logits, one synchronized request at a time. No preprocessing, transfer, detector, queues or postprocessing in timed window.",
            "throughput": "Total photos across timed blocks divided by synchronized wall time including Python dispatch. Latency percentiles pool individual requests. Whole sample cycles per block.",
            "memory": "Peak allocated PyTorch CUDA tensor bytes during isolated forward after warm-up with one resident model and one input batch. No sample bank, driver context or reserved allocator cache in this metric.",
            "energy": "Gross GPU board cumulative NVML energy difference during each timed block, before/after CUDA synchronization boundaries; includes board base draw, excludes host system. No idle subtraction.",
            "macs": "One multiplication and accumulation is one MAC. Executed Conv2d (groups/depthwise and squeeze-excitation included) and Linear only. Bias, normalization, pooling, activation, and other elementwise operations excluded.",
        },
        "models": records,
    }


if __name__ == "__main__":
    with FileLock(str(OUTPUT.with_suffix(".lock")), timeout=0):
        write_json(OUTPUT, benchmark())
        print(OUTPUT)
