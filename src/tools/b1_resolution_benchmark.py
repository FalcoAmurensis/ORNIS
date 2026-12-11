"""Benchmark the eight frozen seed-42 B1 cells and BirdTrace on the same 256 photos."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import sysconfig
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from birdtrace_kd_cache import NATIVE, OFFICIAL_SHA, PACKAGE, ROOT, sha, write_json

STUDY = ROOT / "bird_baseline/experiments/b1-kd-resolution-factorial"
CE_BENCHMARK = (
    ROOT
    / "bird_baseline/experiments/expansion-50-ce-backbones/evaluation/inference-benchmark.json"
)
BATCHES = (1, 32)
ROUNDS = 5
MEMORY_REPEATS = 3
TEACHER = "birdtrace"


def read(path):
    return json.loads(path.read_bytes())


def archived_logits(
    study, name, source, selection_sha, keys, rows, indices, manifest_sha
):
    folder = study / "evaluation/runs" / name
    receipt = read(folder / "receipt.json")
    binding = receipt["binding"]
    archive = folder / "test.npz"
    digest = sha(archive)
    if (
        receipt["files"]["test.npz"] != digest
        or binding["weights_sha256"] != source["weights_sha256"]
        or binding["manifest_sha256"] != manifest_sha
        or binding["selection_sha256"] != selection_sha
        or binding["id"] != name
        or binding["class_order"] != keys
    ):
        raise ValueError(f"Benchmark archive provenance differs for {name}")
    with np.load(archive, allow_pickle=False) as data:
        expected = {
            "photo_id": [str(row["photo_id"]) for row in rows],
            "group_id": [row["group_id"] for row in rows],
            "labels": [row["class_index"] for row in rows],
            "input_sha256": [row["sha256"] for row in rows],
            "class_order": keys,
        }
        if any(not np.array_equal(data[k], v) for k, v in expected.items()):
            raise ValueError(
                f"Benchmark photo identity or class order differs for {name}"
            )
        logits = data["logits"]
        if logits.shape != (len(rows), len(keys)) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid archived logits in {archive}")
        return logits[indices], digest


def stage_inputs(study, temp):
    import torch
    from b1_resolution_data import decode_row
    from b1_resolution_eval import selection
    from benchmark_ce_inference import select_photos
    from birdtrace_kd_cache import decoded, rendered
    from ce_backbone_data import MANIFEST_SHA, ROSTER, locked_rows
    from train_baseline import prepare

    torch.set_num_threads(2)
    keys, splits = locked_rows()
    rows = splits["test"]
    original = read(CE_BENCHMARK)
    selected = study / "selection.json"
    selection_sha = sha(selected)
    entries = selection(study, keys)
    if original["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Benchmark photos differ from the locked CE study")
    indices = select_photos(rows, len(keys))
    samples = [
        {
            "test_index": int(i),
            "class_index": rows[i]["class_index"],
            "photo_id": str(rows[i]["photo_id"]),
        }
        for i in indices
    ]
    if samples != original["protocol"]["samples"]:
        raise ValueError(
            "Historical 256-photo fixture differs from the locked test set"
        )
    models = {
        name: {
            "weights": str(ROOT / run["weights_path"]),
            "weights_sha256": run["weights_sha256"],
            "resolution": run["size"],
        }
        for name, run in entries.items()
    }
    weights = PACKAGE / "model.onnx"
    if sha(weights) != OFFICIAL_SHA:
        raise ValueError("BirdTrace ONNX differs from the frozen native teacher")
    models[TEACHER] = {
        "weights": str(weights),
        "weights_sha256": OFFICIAL_SHA,
        "resolution": 384,
    }
    for name, source in models.items():
        expected, digest = archived_logits(
            study, name, source, selection_sha, keys, rows, indices, MANIFEST_SHA
        )
        np.save(temp / f"{name}-logits.npy", expected)
        source["predictions_sha256"] = digest
    photos = [rows[i] for i in indices]
    for view, size in (("224", 224), ("384", 384), (TEACHER, 384)):
        dest = np.lib.format.open_memmap(
            temp / f"{view}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(photos), 3, size, size),
        )
        for start in range(0, len(photos), 16):
            chunk = photos[start : start + 16]
            if view == TEACHER:
                pixels = rendered([decoded(row, ROOT) for row in chunk], 1)
            else:
                pixels = prepare(
                    torch.stack([decode_row(row, size) for row in chunk]), "cpu"
                ).numpy()
            dest[start : start + len(chunk)] = pixels
        dest.flush()
        del dest
    roster = read(ROSTER)["classes"]
    if keys != [item["key"] for item in roster]:
        raise ValueError("Unexpected native BirdTrace class mapping")
    write_json(
        temp / "inputs.json",
        {
            "models": models,
            "native_indices": [item["native_index"] for item in roster],
        },
    )
    return models, samples, selection_sha, MANIFEST_SHA


def parity(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Benchmark generated invalid logits")
    matches = int(np.sum(actual.argmax(1) == expected.argmax(1)))
    if matches != len(expected):
        raise ValueError(
            f"Benchmark reproduced {matches}/{len(expected)} frozen predictions"
        )
    return {
        "top1_matches": matches,
        "n": len(expected),
        "max_abs_logit_delta": float(np.max(np.abs(actual - expected))),
    }


def student_worker(source, host, expected, batch, repeat):
    import torch
    import torchvision
    from benchmark_ce_inference import conv_linear_macs, nvml_counter, timed_block
    from ce_backbone_train import build_model, configure_runtime
    from ce_inference_memory import FORWARDS, CudaMemory

    configure_runtime()
    model = build_model("convnext_tiny", 50, seed=42).eval()
    model.load_state_dict(
        torch.load(source["weights"], map_location="cpu", weights_only=True)
    )
    mem = CudaMemory()
    base = mem.used()
    with torch.inference_mode():
        model.cuda()
        one = torch.from_numpy(host[:batch].copy()).cuda()
        usage = []
        if repeat <= MEMORY_REPEATS:
            for i in range(FORWARDS):
                if i == 1:
                    torch.cuda.reset_peak_memory_stats()
                output = model(one)
                usage.append(mem.used())
                del output
        peak = torch.cuda.max_memory_allocated() if usage else None
        macs = conv_linear_macs(model, one[:1]) if repeat == 1 and batch == 1 else None
        del one
        inputs = torch.from_numpy(host.copy()).cuda().split(batch)
        actual = torch.cat([model(data).cpu() for data in inputs]).numpy()
        check = parity(actual, expected)
        with nvml_counter() as (energy, driver):
            timing = timed_block(model, inputs, batch, energy, repeat)
    return {
        "timing": timing,
        "parity": check,
        "baseline_bytes": base,
        "memory_bytes": usage,
        "peak_allocated_bytes": peak,
        "macs_per_image": macs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "runtime": {
            "engine": "PyTorch",
            "version": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "gpu": torch.cuda.get_device_name(),
            "driver": driver,
        },
    }


def teacher_worker(source, host, expected, slots, batch, repeat):
    import onnxruntime as ort
    from benchmark_teacher_inference import (
        gpu_name_driver,
        kernel_providers,
        slab_bindings,
        timed_block,
    )
    from birdtrace_kd_graph import open_graph, session
    from ce_inference_memory import FORWARDS, CudaMemory
    from teacher_inference_complexity import graph_complexity

    path = Path(source["weights"])
    graph = str(path) if batch == 1 else open_graph(path)[0]
    mem = CudaMemory()
    base = mem.used()
    net = session(graph)
    out = ort.OrtValue.ortvalue_from_shape_and_type(
        [batch, 10480], np.float32, "cuda", 0
    )
    one = ort.OrtValue.ortvalue_from_numpy(host[:batch].copy(), "cuda", 0)
    bound = net.io_binding()
    bound.bind_ortvalue_input("image", one)
    bound.bind_ortvalue_output(NATIVE, out)
    usage = []
    if repeat <= MEMORY_REPEATS:
        for _ in range(FORWARDS):
            net.run_with_iobinding(bound)
            usage.append(mem.used())
    del bound, one
    chunks = np.split(host, len(host) // 32)
    slab = ort.OrtValue.ortvalue_from_shape_and_type(
        chunks[0].shape, np.float32, "cuda", 0
    )
    bounds = slab_bindings(net, slab, out, batch, host)

    def sync():
        mem.check(mem.lib.cudaDeviceSynchronize())

    actual = []
    for chunk in chunks:
        slab.update_inplace(chunk)
        sync()
        for bound in bounds:
            net.run_with_iobinding(bound)
            actual.append(out.numpy()[:, slots].copy())
    actual = np.concatenate(actual)
    check = parity(actual, expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=5e-4)
    timing = timed_block(
        net,
        bounds,
        slab,
        chunks,
        batch,
        {"warmup_calls": {"1": 32, "32": 12}, "min_block_seconds": 3},
        sync,
        repeat,
    )
    del bounds, bound, net, out, slab
    gpu, driver = gpu_name_driver()
    return {
        "timing": timing,
        "parity": check,
        "baseline_bytes": base,
        "memory_bytes": usage,
        "complexity": graph_complexity(path) if repeat == 1 and batch == 1 else None,
        "kernel_placement": kernel_providers(graph, host[:batch])
        if repeat == 1
        else None,
        "runtime": {
            "engine": "ONNX Runtime CUDA",
            "version": ort.__version__,
            "tf32": False,
            "gpu": gpu,
            "driver": driver,
        },
    }


def worker(temp, name, batch, repeat):
    info = read(temp / "inputs.json")
    source = info["models"][name]
    if sha(Path(source["weights"])) != source["weights_sha256"]:
        raise ValueError(f"Selected weights changed before benchmarking {name}")
    view = TEACHER if name == TEACHER else str(source["resolution"])
    host = np.load(temp / f"{view}.npy", mmap_mode="r", allow_pickle=False)
    expected = np.load(temp / f"{name}-logits.npy", allow_pickle=False)
    if name == TEACHER:
        return teacher_worker(
            source, host, expected, info["native_indices"], batch, repeat
        )
    return student_worker(source, host, expected, batch, repeat)


def worker_env(teacher):
    libs = Path(
        os.environ.get(
            "BIRDCAM_CUDA_LIBS", Path(sysconfig.get_path("purelib")) / "nvidia"
        )
    )
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [
            str(libs / "cu13/lib"),
            str(libs / "cudnn/lib"),
            "/usr/lib/wsl/lib",
            env.get("LD_LIBRARY_PATH", ""),
        ]
    )
    if teacher:
        packages = Path(env.get("BIRDCAM_TEACHER_LIBS", PACKAGE)).resolve()
        env.update(
            OPENBLAS_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(
                [str(packages / "ort-cu13-py312"), str(packages / "kd-graph-py312")]
            ),
        )
    return env


def summarize_batch(runs, batch):
    times = np.concatenate([row["timing"]["call_ms"] for row in runs])
    wall_ms = sum(row["timing"]["wall_ms"] for row in runs)
    observed = [
        max(r["memory_bytes"]) - r["baseline_bytes"] for r in runs if r["memory_bytes"]
    ]
    if (
        len(runs) != ROUNDS
        or len(observed) != MEMORY_REPEATS
        or min(observed) <= 0
        or wall_ms <= 0
    ):
        raise ValueError("Incomplete benchmark timings or memory measurements")
    return {
        "batch_size": batch,
        "calls": len(times),
        "images": len(times) * batch,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "throughput_images_s": len(times) * batch * 1000 / wall_ms,
        "observed_peak_increment_bytes": int(statistics.median(observed)),
        "rounds": runs,
    }


def benchmark(study, temp):
    models, samples, selection_sha, manifest_sha = stage_inputs(study, temp)
    names = [*sorted(set(models) - {TEACHER}), TEACHER]
    timings = {name: {batch: [] for batch in BATCHES} for name in names}
    schedules = []
    for r in range(ROUNDS):
        offset = 2 * r
        order = names[offset:] + names[:offset]
        schedules.append(order)
        for pos, name in enumerate(order):
            teacher = name == TEACHER
            python = (
                os.environ.get("BIRDCAM_TEACHER_PYTHON", "/usr/bin/python3")
                if teacher
                else sys.executable
            )
            for batch in BATCHES if (r + pos) % 2 == 0 else reversed(BATCHES):
                result_path = temp / "worker.json"
                result_path.unlink(missing_ok=True)
                subprocess.run(
                    [
                        python,
                        "-B",
                        __file__,
                        "--worker",
                        str(temp),
                        name,
                        str(batch),
                        str(r + 1),
                    ],
                    env=worker_env(teacher),
                    check=True,
                )
                timings[name][batch].append(read(result_path))
            print(f"Benchmark round {r + 1}/{ROUNDS}: {name}", flush=True)
    records = {}
    devices = set()
    for name, by_batch in timings.items():
        first = by_batch[1][0]
        runtime = first["runtime"]
        if any(
            row["runtime"] != runtime for batch in by_batch.values() for row in batch
        ):
            raise ValueError(f"Runtime changed between measurements for {name}")
        devices.add((runtime["gpu"], runtime["driver"]))
        source = models[name]
        c = first.get("complexity")
        records[name] = {
            "resolution": source["resolution"],
            "weights_sha256": source["weights_sha256"],
            "predictions_sha256": source["predictions_sha256"],
            "checkpoint_bytes": Path(source["weights"]).stat().st_size,
            "runtime": runtime,
            "parameters": c["deployed_parameters"] if c else first["parameters"],
            "macs_per_image": c["conv_linear_macs"] if c else first["macs_per_image"],
            "macs_including_attention_per_image": c["total_macs"]
            if c
            else first["macs_per_image"],
            **{
                f"batch{batch}": summarize_batch(runs, batch)
                for batch, runs in by_batch.items()
            },
        }
    if len(devices) != 1 or selection_sha != sha(study / "selection.json"):
        raise ValueError(
            "Benchmark device, driver or frozen checkpoint selection changed"
        )
    gpu, driver = devices.pop()
    return {
        "schema_version": 1,
        "measured_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 -- WSL student Python 3.10
        "selection_sha256": selection_sha,
        "manifest_sha256": manifest_sha,
        "sample_source_sha256": sha(CE_BENCHMARK),
        "script_sha256": sha(Path(__file__)),
        "environment": {
            "gpu": gpu,
            "driver": driver,
            "os": platform.platform(),
            "dtype": "float32",
        },
        "protocol": {
            "samples": samples,
            "n_unique": len(samples),
            "rounds": ROUNDS,
            "order": schedules,
            "batch_sizes": list(BATCHES),
            "warmup_calls": {"1": 32, "32": 12},
            "min_block_seconds": 3,
            "memory_repeats": MEMORY_REPEATS,
            "timing": "One synchronized forward, GPU-resident native input to logits. Decode, resize, transfer, detector and postprocessing excluded.",
            "memory": "Median of three fresh processes. In each process take maximum device-wide synchronized post-forward usage across 12 calls minus pre-load CUDA context baseline.",
            "macs": "One multiply-accumulate per Conv/Linear reduction. Teacher attention also included in the separate total.",
        },
        "models": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument(
        "--worker",
        nargs=4,
        metavar=("TEMP", "MODEL", "BATCH", "ROUND"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.worker:
        directory, name, batch, repeat = args.worker
        temp = Path(directory)
        write_json(temp / "worker.json", worker(temp, name, int(batch), int(repeat)))
        return
    from filelock import FileLock

    study = args.study.resolve()
    output = study / "evaluation/inference-benchmark.json"
    with (
        FileLock(str(output.with_suffix(".lock")), timeout=0),
        tempfile.TemporaryDirectory(prefix="b1-bench-") as tmp,
    ):
        write_json(output, benchmark(study, Path(tmp)))
    print(output)


if __name__ == "__main__":
    main()
