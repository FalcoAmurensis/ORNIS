"""Time the frozen BirdTrace classifier on the same GPU-resident photos as the CE study.

Run under the teacher Python and CUDA library environment in run_expansion_kd.sh.
"""

import ctypes
import fcntl
import json
import platform
import subprocess
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from birdtrace_kd_cache import (
    INPUT,
    MODEL_REVISION,
    NATIVE,
    OFFICIAL_SHA,
    PACKAGE,
    ROOT,
    decoded,
    gpu_used_bytes,
    open_graph,
    rendered,
    session,
    sha,
    write_json,
)
from expanded_kd_cache import read_roster

STUDY = ROOT / "bird_baseline/experiments/expansion-50-ce-backbones"
OUTPUT = STUDY / "evaluation/teacher-inference-benchmark.json"
STUDENT = OUTPUT.with_name("inference-benchmark.json")
PRIOR = STUDY.parent / "expansion-50-birdtrace-kd/postselection"
MANIFEST = ROOT / "bird_baseline/expansion-50/manifest.jsonl"
TAXONOMY = ROOT / "configs/species-50.json"
MODEL = PACKAGE / "model.onnx"
BATCH_SIZES = (1, 32)


def read(path):
    return json.loads(path.read_bytes())


def inputs(student, teacher_record):
    classes, slots = read_roster(TAXONOMY)
    if (
        student["manifest_sha256"] != sha(MANIFEST)
        or teacher_record["manifest_sha256"] != student["manifest_sha256"]
        or teacher_record["taxonomy_sha256"] != sha(TAXONOMY)
        or teacher_record["teacher_sha256"] != OFFICIAL_SHA
        or sha(MODEL) != OFFICIAL_SHA
        or teacher_record["teacher_input"] != INPUT
        or classes != teacher_record["class_order"]
        or student["selection_sha256"] != sha(STUDY / "selection-15.json")
    ):
        raise ValueError("Teacher evidence, student study or test membership changed")
    with MANIFEST.open(encoding="utf-8-sig") as f:
        test = [r for line in f if (r := json.loads(line))["split"] == "test"]
    samples = student["protocol"]["samples"]
    indices = [s["test_index"] for s in samples]
    selected = [test[i] for i in indices]
    if (
        len(test) != teacher_record["test"]["n"]
        or len(set(indices)) != 256
        or len(samples) != 256
        or len({s["class_index"] for s in samples}) != 50
        or any(
            (str(r["photo_id"]), r["class_index"]) != (s["photo_id"], s["class_index"])
            for r, s in zip(selected, samples, strict=True)
        )
    ):
        raise ValueError("Benchmark photo IDs or target labels differ")
    archive = PRIOR / "teacher-test-logits.npz"
    if teacher_record["logits_sha256"] != sha(archive):
        raise ValueError("Teacher logit archive differs from evaluation receipt")
    with np.load(archive, allow_pickle=False) as data:
        if (
            data["photo_id"].tolist() != [r["photo_id"] for r in test]
            or data["class_order"].tolist() != classes
            or data["labels"].tolist() != [r["class_index"] for r in test]
        ):
            raise ValueError("Archived teacher output order differs")
        targets = data["test_logits"][indices]
    return rendered([decoded(r, ROOT) for r in selected], 1), slots, targets


def gpu_name_driver():
    raw = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(raw) != 1:
        raise ValueError("This benchmark expects a single physical GPU")
    return raw[0].split(", ")


def slab_bindings(net, slab, output, size, pixels):
    """Point every input to a slice in one reusable 32-photo GPU buffer."""
    bindings = []
    for offset in range(0, 32, size):
        bound = net.io_binding()
        address = slab.data_ptr() + offset * pixels[0].nbytes
        bound.bind_input(
            "image", "cuda", 0, np.float32, (size, *pixels.shape[1:]), address
        )
        bound.bind_ortvalue_output(NATIVE, output)
        bindings.append(bound)
    return bindings


def kernel_providers(model, sample):
    """Check actual kernel placement in a separate session so profiling cannot affect timing."""
    with tempfile.TemporaryDirectory() as d:
        opts = ort.SessionOptions()
        opts.profile_file_prefix = str(Path(d) / "teacher")
        opts.enable_profiling = True
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        profiled = ort.InferenceSession(
            model,
            sess_options=opts,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"},
                )
            ],
        )
        profiled.run([NATIVE], {"image": sample})
        events = read(Path(profiled.end_profiling()))
    grouped = {}
    for event in events:
        args = event.get("args", {})
        if event.get("cat") == "Node" and args.get("provider"):
            grouped.setdefault(args["provider"], Counter())[args["op_name"]] += 1
    heavy = {
        "Conv",
        "FusedConv",
        "NhwcConv",
        "Gemm",
        "MatMul",
        "FusedMatMul",
        "Attention",
    }
    if not any(op in heavy for op in grouped.get("CUDAExecutionProvider", {})) or (
        heavy & grouped.get("CPUExecutionProvider", {}).keys()
    ):
        raise ValueError(f"Unexpected execution placement for heavy kernels: {grouped}")
    return {p: dict(v) for p, v in grouped.items()}


def timed_block(net, bindings, slab, chunks, size, protocol, sync, round_index):
    slab.update_inplace(chunks[0])
    sync()
    for i in range(protocol["warmup_calls"][str(size)]):
        net.run_with_iobinding(bindings[i % len(bindings)])
    sync()
    durations = []
    elapsed = 0.0
    while True:
        for chunk in chunks:
            slab.update_inplace(chunk)
            sync()
            start = time.perf_counter_ns()
            for batch in bindings:
                before = time.perf_counter_ns()
                net.run_with_iobinding(batch)
                sync()
                durations.append((time.perf_counter_ns() - before) / 1e6)
            elapsed += (time.perf_counter_ns() - start) / 1e6
        min_calls = 32 if size == 32 else 256
        if (
            elapsed >= 1000 * protocol["min_block_seconds"]
            and len(durations) >= min_calls
        ):
            return {"round": round_index, "call_ms": durations, "wall_ms": elapsed}


def summarize(size, rounds, parity, placement):
    ms = np.concatenate([r["call_ms"] for r in rounds])
    return {
        "batch_size": size,
        "calls": len(ms),
        "images": len(ms) * size,
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "throughput_images_s": len(ms)
        * size
        * 1000
        / sum(r["wall_ms"] for r in rounds),
        "parity": parity,
        "kernel_placement": placement,
        "rounds": rounds,
    }


def benchmark():
    student = read(STUDENT)
    protocol = student["protocol"]
    teacher = read(PRIOR / "teacher-test.json")
    pixels, slots, archived = inputs(student, teacher)
    gpu, driver = gpu_name_driver()
    if (gpu, driver) != (
        student["environment"]["gpu"],
        student["environment"]["driver"],
    ):
        raise ValueError(
            f"GPU or driver differs from the student measurement: {gpu}/{driver}"
        )
    cudart = ctypes.CDLL("libcudart.so.13")

    def sync():
        status = cudart.cudaDeviceSynchronize()
        if status:
            raise RuntimeError(f"CUDA synchronization failed: {status}")

    dynamic, head, bias = open_graph(MODEL)
    del head, bias
    measured = {}
    chunks = np.split(pixels, len(pixels) // 32)
    refs = []
    for size, graph in ((1, str(MODEL)), (32, dynamic)):
        print(
            f"Checking GPU kernel placement and frozen predictions, batch {size}",
            flush=True,
        )
        placement = kernel_providers(graph, pixels[:size])
        net = session(graph)
        output = ort.OrtValue.ortvalue_from_shape_and_type(
            [size, 10480], np.float32, "cuda", 0
        )
        slab = ort.OrtValue.ortvalue_from_shape_and_type(
            chunks[0].shape, np.float32, "cuda", 0
        )
        bounds = slab_bindings(net, slab, output, size, pixels)
        native = []
        for chunk in chunks:
            slab.update_inplace(chunk)
            sync()
            for bound in bounds:
                net.run_with_iobinding(bound)
                native.append(output.numpy().copy())
        del bound
        native = np.concatenate(native)
        if not np.isfinite(native).all():
            raise ValueError(f"Non-finite native logits for batch {size}")
        matched = native[:, slots]
        parity = {
            "n": len(archived),
            "top1_matches": int((matched.argmax(1) == archived.argmax(1)).sum()),
            "max_abs_logit_delta": float(np.abs(matched - archived).max()),
        }
        if parity["top1_matches"] != len(archived):
            raise ValueError(f"Batch {size} archived prediction mismatch: {parity}")
        np.testing.assert_allclose(matched, archived, rtol=1e-4, atol=5e-4)
        refs.append(native)
        used = [gpu_used_bytes()]
        rounds = []
        for i in range(protocol["rounds"]):
            rounds.append(
                timed_block(net, bounds, slab, chunks, size, protocol, sync, i + 1)
            )
            used.append(gpu_used_bytes())
            print(
                f"Timed round {i + 1}/{protocol['rounds']} batch {size}; device usage {used[-1] / 2**20:.0f} MiB",
                flush=True,
            )
        measured[f"batch{size}"] = summarize(size, rounds, parity, placement)
        measured[f"batch{size}"]["device_used_bytes_after_blocks"] = used
        del bounds, slab, output, net
    np.testing.assert_allclose(refs[1], refs[0], rtol=1e-4, atol=5e-4)
    native_match = int((refs[0].argmax(1) == refs[1].argmax(1)).sum())
    if native_match != len(pixels):
        raise ValueError("Native top-1 differs between original and dynamic inference")
    native_delta = float(np.abs(refs[0] - refs[1]).max())
    del refs, dynamic
    from teacher_inference_complexity import graph_complexity

    return {
        "schema_version": 1,
        "model": "BirdTrace-FastViT-MA36-10K",
        "revision": MODEL_REVISION,
        "weights_sha256": OFFICIAL_SHA,
        "checkpoint_bytes": MODEL.stat().st_size,
        "student_benchmark_sha256": sha(STUDENT),
        "teacher_evaluation_sha256": sha(PRIOR / "teacher-test.json"),
        "teacher_predictions_sha256": teacher["logits_sha256"],
        "selection_sha256": student["selection_sha256"],
        "manifest_sha256": student["manifest_sha256"],
        "script_sha256": sha(Path(__file__)),
        "test_correct": teacher["test"]["correct"],
        "test_n": teacher["test"]["n"],
        "complexity": graph_complexity(MODEL),
        "environment": {
            "gpu": gpu,
            "driver": driver,
            "os": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "provider": "CUDAExecutionProvider",
            "use_tf32": False,
            "dtype": "float32",
            "cudnn_conv_algo_search": "HEURISTIC",
            "measured_utc": datetime.now(UTC).isoformat(),
        },
        "protocol": {
            "samples": protocol["samples"],
            "rounds": protocol["rounds"],
            "min_block_seconds": protocol["min_block_seconds"],
            "n_unique": len(pixels),
            "warmup_calls": protocol["warmup_calls"],
            "batch_sizes": list(BATCH_SIZES),
            "input": INPUT,
            "native_outputs": 10480,
            "mapped_outputs": len(slots),
            "batch1_graph": "official ONNX",
            "batch32_graph": "same weights, verified dynamic batch reshapes",
            "dynamic_graph_code_sha256": sha(
                Path(__file__).with_name("birdtrace_kd_graph.py")
            ),
            "timing": "FP32 input resident on GPU, ORT CUDA I/O binding with preallocated native GPU logits, wall clock through cudaDeviceSynchronize. One forward per photo; crop, resize, transfer, matching 50 slots, detector, cache and horizontal flip excluded.",
            "residency": "One teacher session at a time. One 32-image device buffer; upload each 32-image slab and synchronize before its timed block. Batch 1 times 32 sequential calls in each slab, batch 32 times one. Wall time accumulates only the inference intervals and excludes the staged copies.",
        },
        "parity": {
            "native_top1_matches": native_match,
            "n": len(pixels),
            "native_batch32_vs_batch1_max_abs": native_delta,
        },
        **measured,
    }


if __name__ == "__main__":
    with OUTPUT.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = benchmark()
        write_json(OUTPUT, result)
        print(OUTPUT, flush=True)
