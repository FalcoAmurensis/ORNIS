"""Measure one offline Edge run against the configured input and model packages."""
import argparse
import hashlib
import io
import json
import math
import platform
import re
import sqlite3
import tempfile
import threading
import time
from collections import Counter
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from .benchmark_metrics import ResourceMonitor
from .capture import frames
from .config import load_config
from .deployment import ModelManager
from .observation import Observations
from .storage import EdgeStore


def summary(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    return {"count": len(values), "mean_ms": sum(values) / len(values),
            "p50_ms": ordered[math.ceil(len(values) * .5) - 1],
            "p95_ms": ordered[math.ceil(len(values) * .95) - 1]}


def measure(call, samples, failures=None, role=None):
    def measured(*args, **kwargs):
        start = perf_counter()
        try:
            result = call(*args, **kwargs)
        except Exception:
            if failures is not None:
                failures[role] += 1
            raise
        samples.append((perf_counter() - start) * 1000)
        return result
    return measured


def peak_process_kib():
    try:
        match = re.search(r"^VmHWM:\s*(\d+) kB", Path("/proc/self/status").read_text(), re.MULTILINE)
        return int(match.group(1)) if match else None
    except OSError:
        try:
            import psutil
            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return peak // 1024 if peak else None
        except (ImportError, OSError):
            return None


def seed_managed_state(cfg, store, required):
    """Copy only the selected device's binding state into the isolated benchmark DB."""
    database = Path(cfg["storage"]["database"])
    row = None
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='deployment_state'").fetchone()
            if table:
                row = db.execute("SELECT state FROM deployment_state WHERE device_id=?", (cfg["device"]["id"],)).fetchone()
    state = json.loads(row[0]) if row else {}
    if not all(state.get("bindings", {}).get(role) for role in ("detector", "classifier")):
        if required or state:
            raise ValueError("Registry benchmark needs both active roles in the Edge database")
        return
    store.set_state(cfg["device"]["id"], {**state, "previous": None})
    return state["bindings"]


def torch_cuda_devices(model_pair):
    return {m["execution"]["device"] for m in model_pair.values()
            if m.get("execution", {}).get("executor") == "pytorch"
            and m["execution"]["device"].startswith("cuda")}


def gpu_memory(model_pair):
    import os
    tree = Path(os.getenv("BIRDCAM_DEVICE_TREE", "/sys/firmware/devicetree/base"))
    if (tree / "compatible").is_file() and b"nvidia,tegra" in (tree / "compatible").read_bytes():
        values = {}
        for key, size in re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.MULTILINE):
            values[key] = int(size)
        return {"kind": "tegra_system_shared", "system_kib": values}
    devices = torch_cuda_devices(model_pair)
    if devices:
        import torch
        return {"kind": "torch_cuda_allocator", "peak_allocated_bytes":
                {device: torch.cuda.max_memory_allocated(device) for device in sorted(devices)}}
    return None


def memory_sample(frames_seen, model_pair):
    try:
        status = Path("/proc/self/status").read_text()
        rss = int(re.search(r"^VmRSS:\s*(\d+) kB", status, re.MULTILINE).group(1))
    except (OSError, AttributeError):
        try:
            import psutil
            rss = psutil.Process().memory_info().rss // 1024
        except (ImportError, OSError):
            rss = None
    devices = torch_cuda_devices(model_pair)
    allocated = {}
    if devices:
        import torch
        allocated = {device: torch.cuda.memory_allocated(device) for device in sorted(devices)}
    return {"frames": frames_seen, "rss_kib": rss, "torch_cuda_allocated_bytes": allocated}


def replay_manifest(path, fps, limit, passes):
    """Replay an ordered list of frame files using a synthetic sampling clock."""
    import numpy as np
    from PIL import Image, ImageOps

    count = 0
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if not rows:
        raise ValueError("The replay manifest contains no frames")
    start = time.time() - (min(limit, len(rows) * passes) - 1) / fps
    for _ in range(passes):
        for row in rows:
            image_path = path.parent / row["relative_path"]
            data = image_path.read_bytes()
            if row.get("sha256") and hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Frame checksum mismatch: {image_path}")
            with Image.open(io.BytesIO(data)) as image:
                yield start + count / fps, np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            count += 1
            if count >= limit:
                return


def benchmark(config, limit, work, frame_manifest=None, passes=1, *, monitor=None, duration_s=None):
    if monitor is None:
        with ResourceMonitor() as sampler:
            return benchmark(config, limit, work, frame_manifest, passes, monitor=sampler, duration_s=duration_s)
    cfg = deepcopy(config)
    cfg["runtime"]["_phase"] = monitor.phase
    dropped = 0

    def on_drop(count):
        nonlocal dropped
        dropped += count

    cfg["capture"]["_on_frame_drop"] = on_drop
    cfg["deployment"]["cache"] = work / "models"
    store = EdgeStore(work / "observations.db", work / "images")
    expected = None
    if cfg["deployment"].get("enabled"):
        expected = seed_managed_state(cfg, store, required=cfg["deployment"].get("bootstrap") == "registry")
    samples = {k: [] for k in ("wait_for_frame", "frame_processing", "frame_end_to_end", "detect", "classify_crop", "save_event")}
    store.save = measure(store.save, samples["save_event"])
    started = perf_counter()
    manager = ModelManager(cfg, store, Observations(cfg, store))
    startup = (perf_counter() - started) * 1000
    if not manager.models or expected and any(
        manager.state["bindings"][role]["key"] != binding["key"]
        for role, binding in expected.items()
    ):
        manager.close()
        raise ValueError("The active model pair could not be loaded for the benchmark")
    detector = manager.models["detector"]
    classifier = manager.models["classifier"]
    model_pair = {}
    failures = {"detector": 0, "classifier": 0}
    for role, backend in manager.models.items():
        manifest = backend.manifest
        model_pair[role] = {"id": manifest["model_id"], "version": manifest["version"],
                            "package_backend": manifest.get("preferred_backend", manifest.get("backend")),
                            "startup_ms": getattr(backend, "startup_timings_ms", {})}
        if getattr(backend, "runtime_provenance", None):
            model_pair[role]["execution"] = dict(backend.runtime_provenance)
        def observe(stage, elapsed, role=role):
            samples.setdefault(f"{role}.{stage}", []).append(elapsed)
        backend.set_stage_observer(observe)
    detector.detect = measure(detector.detect, samples["detect"], failures, "detector")
    classifier.classify = measure(classifier.classify, samples["classify_crop"], failures, "classifier")
    resolutions = Counter()
    stop = threading.Event()
    stream = (replay_manifest(frame_manifest, cfg["capture"]["sample_fps"], limit, passes) if frame_manifest
              else frames(cfg["capture"], stop))
    process = measure(manager.process, samples["frame_processing"])
    monitor.phase("steady")
    start = perf_counter()
    error = None
    memory = [memory_sample(0, model_pair)]
    try:
        while len(samples["frame_processing"]) < limit:
            before = perf_counter()
            if duration_s and before - start >= duration_s:
                break
            try:
                timestamp, rgb = next(stream)
            except StopIteration:
                break
            if rgb is None:
                manager.process(timestamp, None)
                continue
            samples["wait_for_frame"].append((perf_counter() - before) * 1000)
            resolutions[f"{rgb.shape[1]}x{rgb.shape[0]}"] += 1
            try:
                process(timestamp, rgb)
            except Exception as exc:
                if not any(failures.values()):
                    raise
                error = f"{type(exc).__name__}: {exc}"
                break
            samples["frame_end_to_end"].append((perf_counter() - before) * 1000)
            count = len(samples["frame_processing"])
            if count % 100 == 0:
                memory.append(memory_sample(count, model_pair))
    finally:
        elapsed = perf_counter() - start
        monitor.phase("shutdown")
        stop.set()
        stream.close()
        try:
            manager.flush()
        finally:
            count = len(samples["frame_processing"])
            if count != memory[-1]["frames"]:
                memory.append(memory_sample(count, model_pair))
            manager.close()
    budget = 1000 / cfg["capture"]["sample_fps"]
    return {
        "platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
        "source": "frame_manifest" if frame_manifest else cfg["capture"]["source"],
        "sample_fps": cfg["capture"]["sample_fps"], "frame_sizes": resolutions,
        "runtime_device": cfg["runtime"]["device"],
        "frame_manifest": str(frame_manifest) if frame_manifest else None,
        "replay_passes": passes if frame_manifest else None, "memory_samples": memory,
        "model_pair": model_pair,
        "model_startup_ms": startup, "capture_and_processing_seconds": elapsed,
        "processed_fps": count / elapsed if elapsed else None, "resources": monitor.report,
        "latest_frame_drops": dropped if (cfg["capture"].get("_nano_2gb") and
                                          cfg["capture"]["source"].startswith("csi:") and not frame_manifest) else None,
        "stages": {k: summary(v) for k, v in samples.items()}, "saved_events": store.pending_count(),
        "frame_budget_ms": budget, "processing_over_budget": sum(v > budget for v in samples["frame_processing"]),
        "process_peak_rss_kib": peak_process_kib(),
        "gpu_memory": gpu_memory(model_pair), "inference_failures": failures, "error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--frame-manifest", type=Path,
                        help="Replay JSONL relative_path and optional sha256 in recorded order")
    parser.add_argument("--replay-passes", type=int, default=1,
                        help="Number of passes through the same manifest; --frames caps the total")
    parser.add_argument("--work-dir", type=Path, help="Parent directory on the filesystem to benchmark")
    parser.add_argument("--output", type=Path, help="Save the JSON report")
    args = parser.parse_args()
    if args.frames < 1 or args.replay_passes < 1 or args.replay_passes != 1 and not args.frame_manifest:
        parser.error("Use positive frame/pass counts and supply --frame-manifest for repeated passes")
    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        report = benchmark(load_config(args.config), args.frames, Path(tmp), args.frame_manifest, args.replay_passes)
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
    if report["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
