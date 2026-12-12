"""Run one isolated Nano comparison phase per process. See docs/nano-comparison.md."""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from contextlib import closing, nullcontext
from pathlib import Path
from time import perf_counter

from .benchmark_metrics import ResourceMonitor

CELLS = {
    "A": ("default", "fp32", 256, "default"),
    "B": ("default", "fp16", 256, "default"),
    "C": ("nano_2gb", "fp16", 64, "default"),
    "D": ("nano_2gb", "fp16", 64, "internal"),
}
PHASES = ("cold", "replay", "classifier", "soak")
MODELS = {"detector": ("bird-detect-v0-onnx", "0.1.1"), "classifier": ("ornis-kd11001-onnx", "1.0.0")}
MODULES = ("inference", "onnx_detector", "edge.storage", "edge.observation", "edge.argus", "edge.capture")
BASELINE_SHA256 = "69d2743879acd67bbfdbcc8dae230c1e53512b07a8f4456aebc08f32708c4d37"


def _runtime(baseline):
    """Select only the frozen data path. Keep the comparison and qualification code identical."""
    digest = hashlib.sha256()
    if baseline:
        modules = {}
        for name in MODULES:
            path = baseline / "birdcam" / (name.replace(".", "/") + ".py")
            modules["birdcam." + name] = path, path.read_bytes()
            digest.update(modules["birdcam." + name][1])
        if digest.hexdigest() != BASELINE_SHA256:
            raise ValueError("The archived A/B source files differ from the frozen runtime")
        if modules.keys() & sys.modules.keys():
            raise RuntimeError("Start each cell in a fresh Python process")
        for name, (path, data) in modules.items():
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            # Execute precisely the SHA-pinned snapshot rather than stale local bytecode.
            exec(compile(data, str(path), "exec"), module.__dict__)  # noqa: S102
            parent, attr = name.rsplit(".", 1)
            setattr(sys.modules[parent], attr, module)
        archived = baseline / "native/libbirdcam_trt82.so"
        if archived.is_file():
            if hashlib.sha256(archived.read_bytes()).hexdigest() != (
                    "3478abb6e64076df61756e441d4efa4824cc40485f765c36310a67798e12d0a4"):
                raise ValueError("Unexpected archived TensorRT adapter")
            os.environ["BIRDCAM_TRT_LIBRARY"] = str(archived.resolve())
    else:
        for name in MODULES:
            module = importlib.import_module("birdcam." + name)
            digest.update(Path(module.__file__).read_bytes())
    library = Path(os.environ["BIRDCAM_TRT_LIBRARY"])
    return {"data_path_sha256": digest.hexdigest(),
            "adapter_sha256": hashlib.sha256(library.read_bytes()).hexdigest()}


def frame_manifest(path):
    """Pin order and content. The replay reader checks the file hash again at decode."""
    raw = path.read_bytes()
    count = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        relative = Path(row["relative_path"])
        frame = (path.parent / relative).resolve()
        if (relative.is_absolute() or not frame.is_relative_to(path.parent.resolve())
                or not re.fullmatch("[0-9a-f]{64}", row.get("sha256", ""))):
            raise ValueError("Each replay frame needs a relative path inside the manifest tree and SHA-256")
        if hashlib.sha256(frame.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Frame checksum mismatch: {relative}")
        count += 1
    if not count:
        raise ValueError("Frame manifest is empty")
    return {"count": count, "sha256": hashlib.sha256(raw).hexdigest()}


def freeze_frames(path):
    """Freeze sibling frame files in lexical order without touching the originals."""
    from birdcam.jetson_board import digest
    from PIL import Image, ImageOps

    rows = []
    for frame in sorted(path.parent.iterdir()):
        if frame.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp") or not frame.is_file():
            continue
        with Image.open(frame) as image:
            if frame.is_symlink() or ImageOps.exif_transpose(image).size != (1280, 720):
                raise ValueError(f"Expected a regular 1280x720 frame: {frame}")
        rows.append({"relative_path": frame.name, "sha256": digest(frame)})
    if not rows:
        raise ValueError("No replay images found")
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return frame_manifest(path)


def configuration(args, work, plans):
    from .config import prepare_config

    profile, precision, workspace, tactics = CELLS[args.cell]
    runtime = {"profile": profile, "device": "tensorrt", "tensorrt_build_on_load": args.phase == "cold",
               "tensorrt_cache_dir": plans, "tensorrt_workspace_mib": workspace,
               "tensorrt_tactic_sources": tactics}
    cfg = {"device": {"id": "nano-benchmark"}, "runtime": runtime,
           "capture": {"source": args.source if args.phase == "soak" else "synthetic", "width": 1280,
                       "height": 720, "sample_fps": args.fps, "frame_count": 1, "max_retries": 3},
           "sync": {"enabled": False}, "storage": {"database": plans.parent / "cold" / "observations.db"},
           "deployment": {"enabled": args.phase != "cold", "activation_mode": "unload_first",
                          "bootstrap": "local" if args.phase == "cold" else "registry", "cache": work / "models"},
           "registry": {"root": args.models.resolve()}}
    for role, (model, version) in MODELS.items():
        cfg[role] = {"backend": "tensorrt", "precision": "fp32" if role == "detector" else precision}
        if args.phase == "cold":
            cfg[role].update(model_id=model, version=version)
    cfg["classifier"]["top_k"] = 3
    return prepare_config(cfg, work)


def _classifier(cfg, dataset, work, output, monitor):
    from .benchmark import seed_managed_state
    from .deployment import ModelManager
    from .nano_classification import evaluate
    from .observation import Observations
    from .storage import EdgeStore

    store = EdgeStore(work / "observations.db", work / "images")
    cfg["runtime"]["_phase"] = monitor.phase
    seed_managed_state(cfg, store, required=True)
    started = perf_counter()
    with closing(ModelManager(cfg, store, Observations(cfg, store))) as manager:
        startup = (perf_counter() - started) * 1000
        pair = {role: {"execution": backend.get_runtime_info()} for role, backend in manager.models.items()}
        result = evaluate(manager.models["classifier"], dataset, output, monitor)
        monitor.phase("shutdown")
    return {"model_pair": pair, "model_startup_ms": startup, "classifier": result}


def _measure(args, output, monitor, record):
    from birdcam.jetson_board import board_identity, command, digest

    record["board"] = board_identity()
    record["power_mode"] = command(["nvpmodel", "-q"])
    record["runtime"] = _runtime(args.baseline)
    from .benchmark import benchmark

    os.environ.pop("BIRDCAM_TRT_LEGACY_PLANS", None)
    plans = output.parent / "plans"
    if args.phase == "cold":
        plans.mkdir()
    elif not plans.is_dir():
        raise ValueError("Run the cold phase for this cell first")
    os.environ["BIRDCAM_TRT_PLANS"] = str(plans)
    # Keep only the isolated cold cache and binding DB. Warm phases copy those
    # bindings into disposable stores, including each role's 128 MiB fallback.
    with (nullcontext(output) if args.phase == "cold" else tempfile.TemporaryDirectory(dir=output)) as scratch:
        work = Path(scratch)
        cfg = configuration(args, work, plans)
        record["manifest_sha256"] = {role: digest(cfg["registry"]["root"] / role / model / version / "manifest.json")
                                    for role, (model, version) in MODELS.items()}
        if args.phase == "classifier":
            record.update(_classifier(cfg, args.dataset, work, output, monitor))
        else:
            count = 1
            if args.phase == "replay":
                record["inputs"] = frame_manifest(args.frames)
                count = record["inputs"]["count"]
            if args.phase == "soak":
                count = sys.maxsize
            record.update(benchmark(cfg, count, work, args.frames, monitor=monitor,
                                    duration_s=1800 if args.phase == "soak" else None))
            if record["error"]:
                raise ValueError(record["error"])
            actual = record["stages"]["frame_processing"]["count"]
            if (not actual or set(record["frame_sizes"]) != {"1280x720"} or
                    (args.phase == "soak" and record["capture_and_processing_seconds"] < 1800) or
                    (args.phase != "soak" and actual != count)):
                raise ValueError("Incomplete 720p frame sequence")
            if args.frames and digest(args.frames) != record["inputs"]["sha256"]:
                raise ValueError("Frame manifest changed during replay")
    for role, item in record["model_pair"].items():
        actual = item["execution"]
        if actual["executor"] != "tensorrt" or actual["requested_precision"] != cfg[role]["precision"]:
            raise ValueError("Unexpected inference runtime or precision")
    record["qualification"] = {}
    for path in plans.glob("auto/*/qualified/report.json"):
        report = json.loads(path.read_bytes())
        record["qualification"][report["model_id"]] = {
            "engine_build_ms": report["engine_build_ms"], "workspace_mib": report["workspace_mib"],
            "tactic_sources": report.get("tactic_sources", "default"), "engine_sha256": report["engine_sha256"],
            "cases": report["cases"],
        }


def run(args):
    output = args.out.resolve() / args.cell / args.phase
    output.mkdir(parents=True, exist_ok=False)
    record = {"cell": args.cell, "phase": args.phase, "status": "running", "sample_fps": args.fps,
              "profile": CELLS[args.cell][0], "classifier_precision": CELLS[args.cell][1],
              "workspace_mib": CELLS[args.cell][2], "tactic_sources": CELLS[args.cell][3]}

    def save():
        staging = output / "result.part"
        staging.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staging.replace(output / "result.json")

    save()
    monitor = ResourceMonitor(output)
    try:
        with monitor:
            _measure(args, output, monitor, record)
        record["status"] = "complete"
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["resources"] = monitor.report
        save()
    return output / "result.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    freeze = sub.add_parser("freeze", help="Create JSONL next to ordered 720p image files")
    freeze.add_argument("--frames", type=Path, required=True)
    report = sub.add_parser("report", help="Summarize completed, missing and interrupted phases")
    report.add_argument("--out", type=Path, required=True)
    cell = sub.add_parser("run", help="Run a single measurement in this process")
    cell.add_argument("--out", type=Path, required=True)
    cell.add_argument("--models", type=Path, required=True)
    cell.add_argument("--cell", choices=CELLS, required=True)
    cell.add_argument("--phase", choices=PHASES, required=True)
    cell.add_argument("--baseline", type=Path)
    cell.add_argument("--dataset", type=Path, help="Frozen dataset.json next to images/")
    cell.add_argument("--frames", type=Path, help="Ordered, checksummed 1280x720 JSONL manifest")
    cell.add_argument("--source", default="csi:0")
    cell.add_argument("--fps", choices=(1, 2), type=int, default=2)
    args = parser.parse_args()
    if args.action == "freeze":
        print(json.dumps(freeze_frames(args.frames)))
        return
    if args.action == "report":
        from .nano_report import generate
        print(generate(args.out, CELLS, PHASES))
        return
    if (args.cell in "AB") != bool(args.baseline):
        parser.error("Use --baseline only and always for A/B")
    if bool(args.dataset) != (args.phase == "classifier") or bool(args.frames) != (args.phase == "replay"):
        parser.error("Supply --dataset only for classifier and --frames only for replay")
    if args.phase == "soak" and not re.fullmatch(r"(?:csi|v4l2):[0-9]+", args.source):
        parser.error("The soak requires a CSI or V4L2 camera")
    print(run(args))


if __name__ == "__main__":
    main()
