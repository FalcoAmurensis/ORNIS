"""Compare post-forward CUDA device memory across the actual student and teacher runtimes."""

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from birdtrace_kd_cache import (
    NATIVE,
    OFFICIAL_SHA,
    PACKAGE,
    ROOT,
    decoded,
    rendered,
    sha,
    write_json,
)

STUDY = ROOT / "bird_baseline/experiments/expansion-50-ce-backbones"
SOURCE = STUDY / "evaluation/inference-benchmark.json"
OUTPUT = STUDY / "evaluation/teacher-inference-memory.json"
REPEATS = 3
FORWARDS = 12


class CudaMemory:
    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so.13")
        self.check(self.lib.cudaSetDevice(0))
        self.check(
            self.lib.cudaFree(None)
        )  # establish the device's primary context first

    def check(self, status):
        if status:
            raise RuntimeError(f"CUDA runtime memory query failed with error {status}")

    def used(self):
        self.check(self.lib.cudaDeviceSynchronize())
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        self.check(self.lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)))
        return total.value - free.value


def measure(arch, size, directory):
    host = np.load(
        directory / ("teacher.npy" if arch == "birdtrace" else "student.npy")
    )[:size]
    if arch == "birdtrace":
        import onnxruntime as ort
        from birdtrace_kd_graph import open_graph, session

        model_file = PACKAGE / "model.onnx"
        if sha(model_file) != OFFICIAL_SHA:
            raise ValueError("Official BirdTrace source hash differs")
        graph = str(model_file) if size == 1 else open_graph(model_file)[0]
        mem = CudaMemory()
        baseline = mem.used()
        net = session(graph)
        runtime = f"ONNX Runtime {ort.__version__} / {net.get_providers()[0]}"
        inp = ort.OrtValue.ortvalue_from_numpy(host, "cuda", 0)
        out = ort.OrtValue.ortvalue_from_shape_and_type(
            [size, 10480], np.float32, "cuda", 0
        )
        binding = net.io_binding()
        binding.bind_ortvalue_input("image", inp)
        binding.bind_ortvalue_output(NATIVE, out)
        loaded = mem.used()
        samples = []
        for _ in range(FORWARDS):
            net.run_with_iobinding(binding)
            samples.append(mem.used())
        slots = json.loads((directory / "metadata.json").read_bytes())["native_indices"]
        predictions = out.numpy()[:, slots].argmax(1)
    else:
        import torch
        from ce_backbone_b3 import register_b3
        from ce_backbone_train import build_model, configure_runtime

        configure_runtime()
        register_b3()
        runtime = f"PyTorch {torch.__version__}"
        frozen = json.loads((STUDY / "selection-15.json").read_bytes())
        entry = next(
            r for r in frozen["runs"] if r["seed"] == 42 and r["backbone"] == arch
        )
        path = STUDY / entry["run_dir"] / entry["weights"]
        if sha(path) != entry["weights_sha256"]:
            raise ValueError(f"Checkpoint differs for {arch}")
        model = build_model(arch, 50, seed=42).eval()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        mem = CudaMemory()
        baseline = mem.used()
        model.cuda()
        with torch.inference_mode():
            inp = torch.from_numpy(host).cuda()
            loaded = mem.used()
            samples = []
            for _ in range(FORWARDS):
                logits = model(inp)
                samples.append(mem.used())
                if len(samples) == FORWARDS:
                    predictions = logits.cpu().numpy().argmax(1)
                del logits
    expected = json.loads((directory / "metadata.json").read_bytes())["top1"][arch][
        :size
    ]
    if predictions.tolist() != expected:
        raise ValueError(
            f"Memory probe failed to reproduce {arch} top-1 at batch {size}"
        )
    return {
        "runtime": runtime,
        "context_baseline_used_bytes": baseline,
        "loaded_and_input_used_bytes": loaded,
        "post_forward_used_bytes": samples,
        "observed_peak_increment_bytes": max(samples) - baseline,
        "verified_photo_count": size,
    }


def inputs(directory, student_bench):
    from ce_backbone_data import cached_pixels, locked_rows
    from train_baseline import prepare

    photos = student_bench["protocol"]["samples"][:32]
    indices = [s["test_index"] for s in photos]
    keys, splits = locked_rows()
    test = splits["test"]
    rows = [test[i] for i in indices]
    ids = [str(row["photo_id"]) for row in rows]
    if ids != [s["photo_id"] for s in photos]:
        raise ValueError("The locked student benchmark sample list changed")
    classes = json.loads((ROOT / "configs/species-50.json").read_bytes())["classes"]
    if keys != [row["key"] for row in classes]:
        raise ValueError("Changed teacher class order")
    np.save(
        directory / "student.npy", prepare(cached_pixels(test)[indices], "cpu").numpy()
    )
    np.save(
        directory / "teacher.npy", rendered([decoded(row, ROOT) for row in rows], 1)
    )
    top1 = {}
    for arch, info in student_bench["models"].items():
        archive = STUDY / "evaluation/runs" / (arch + "-s42") / "predictions.npz"
        if sha(archive) != info["predictions_sha256"]:
            raise ValueError(f"Student scores changed for {arch}")
        with np.load(archive, allow_pickle=False) as data:
            top1[arch] = data["offline_logits"][indices].argmax(1).tolist()
    teacher = STUDY.parent / "expansion-50-birdtrace-kd/postselection"
    archive = teacher / "teacher-test-logits.npz"
    receipt = json.loads((teacher / "teacher-test.json").read_bytes())
    if (
        sha(archive) != receipt["logits_sha256"]
        or receipt["teacher_sha256"] != OFFICIAL_SHA
    ):
        raise ValueError("Frozen teacher evaluation changed")
    with np.load(archive, allow_pickle=False) as data:
        if (
            data["photo_id"][indices].astype(str).tolist() != ids
            or data["class_order"].tolist() != keys
        ):
            raise ValueError(
                "Teacher comparison evaluated different photos or class slots"
            )
        top1["birdtrace"] = data["test_logits"][indices].argmax(1).tolist()
    write_json(
        directory / "metadata.json",
        {"native_indices": [r["native_index"] for r in classes], "top1": top1},
    )
    return ids


def benchmark():
    import sysconfig

    source = json.loads(SOURCE.read_bytes())
    gpu, driver = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .split(", ")
    )
    if [gpu, driver] != [source["environment"][key] for key in ("gpu", "driver")]:
        raise ValueError(
            "Expected one GPU and driver matching the earlier inference benchmark"
        )
    architectures = [*source["models"], "birdtrace"]
    models = {arch: {} for arch in architectures}
    libs = Path(
        os.environ.get(
            "BIRDCAM_CUDA_LIBS", str(Path(sysconfig.get_path("purelib")) / "nvidia")
        )
    )
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=os.pathsep.join(
            [
                str(libs / "cu13/lib"),
                str(libs / "cudnn/lib"),
                "/usr/lib/wsl/lib",
                os.environ.get("LD_LIBRARY_PATH", ""),
            ]
        ),
    )
    teacher_env = dict(
        env,
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(
            [str(PACKAGE / "ort-cu13-py312"), str(PACKAGE / "kd-graph-py312")]
        ),
    )
    with tempfile.TemporaryDirectory(prefix="ce-memory-") as temp:
        directory = Path(temp)
        ids = inputs(directory, source)
        for repeat in range(REPEATS):
            for arch in architectures[repeat:] + architectures[:repeat]:
                for size in (1, 32) if repeat % 2 == 0 else (32, 1):
                    teacher = arch == "birdtrace"
                    python = (
                        os.environ.get("BIRDCAM_TEACHER_PYTHON", "/usr/bin/python3")
                        if teacher
                        else sys.executable
                    )
                    args = [
                        python,
                        "-B",
                        __file__,
                        "--worker",
                        arch,
                        str(size),
                        str(directory),
                    ]
                    result = json.loads(
                        subprocess.check_output(
                            args, env=teacher_env if teacher else env, text=True
                        )
                    )
                    models[arch].setdefault(f"batch{size}", {"runs": []})[
                        "runs"
                    ].append(result)
                print(f"Measured {arch}, repeat {repeat + 1}/{REPEATS}", flush=True)
    for batches in models.values():
        for cell in batches.values():
            increments = [v["observed_peak_increment_bytes"] for v in cell["runs"]]
            cell.update(
                observed_peak_increment_bytes=int(statistics.median(increments)),
                min_increment_bytes=min(increments),
                max_increment_bytes=max(increments),
            )
    write_json(
        OUTPUT,
        {
            "schema_version": 1,
            "environment": {"gpu": gpu, "driver": driver},
            "student_benchmark_sha256": sha(SOURCE),
            "teacher_sha256": OFFICIAL_SHA,
            "script_sha256": sha(Path(__file__)),
            "protocol": {
                "repeats": REPEATS,
                "forwards_per_worker": FORWARDS,
                "photo_ids": ids,
                "memory": "Each model/batch/repeat runs in a fresh process. Initialize the CUDA primary context, record total-minus-free via cudaMemGetInfo before loading GPU weights, then run that same batch repeatedly. Sample device-wide memory after each synchronized forward with logits live. Report the median over workers of their maximum post-forward reading minus the worker baseline. Includes runtime allocations, retained allocator arenas and workspace; excludes released intermediate peaks between samples. Other GPU processes may affect readings.",
                "students": "Frozen seed 42, PyTorch FP32, 224x224, same runtime flags as student timing.",
                "teacher": "BirdTrace FP32 ORT CUDA, 384x384, 10480 native logits; official graph at batch1, verified dynamic graph at batch32; GPU inputs/outputs, no feature output requested.",
            },
            "models": models,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, metavar=("MODEL", "BATCH", "DIRECTORY"))
    args = parser.parse_args()
    if args.worker:
        arch, size, directory = args.worker
        print(json.dumps(measure(arch, int(size), Path(directory))))
    else:
        from filelock import FileLock

        with FileLock(str(OUTPUT.with_suffix(".lock")), timeout=0):
            benchmark()
