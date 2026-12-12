#!/usr/bin/env python3
"""Bring-up and TensorRT 8.2 qualification on Nano/TX2. Uses Python 3.6 stdlib only."""
import argparse
import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_LOGIT_ATOL = .1
DEFAULT_BOX_ATOL = 2.0
DEFAULT_SCORE_ATOL = .01
TACTIC_SOURCES = ("default", "internal")
KD11001_GRAPH = "7845e153d1ea2a17ea5f87b84761527b5557128e1aeb9e37bb6735de2b075700"


class WorkspaceError(ValueError):
    """An engine build ran out of viable tactics under the configured workspace."""


def _workspace_failure(log, exc):
    # Inspect only failed builds. Successful ones routinely mention skipped tactics.
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - 65536))
            tail = stream.read(65536).decode("utf-8", errors="replace")
    except OSError:
        return False
    detail = str(exc) + "\n" + tail
    if re.search(r"out[ _-]*of[ _-]*memory|\boom\b|bad_alloc|failed to allocate|allocation failed|"
                 r"cudaErrorMemoryAllocation|cuda (?:runtime(?: error)?|error):?\s*\(?2\b|exit (?:-9|137)\b|"
                 r"\bsigkill\b|failed to parse|parser error|unsupported node|no importer registered",
                 detail, re.I):
        return False
    return bool(re.search(
        r"(?:insufficient|not (?:have )?(?:enough|sufficient)) workspace|"
        r"workspace(?: memory| size)? (?:is )?(?:insufficient|too small|exceeded)|"
        r"(?:no (?:viable |valid |available |supported )?|could not find (?:any |a )?)"
        r"(?:tactics?|implementation)\b", detail, re.I))


def _diagnostic_logits(manifest, graph_hash, precision):
    return (manifest["role"] == "classifier" and manifest["model_id"] == "ornis-kd11001-onnx"
            and manifest["version"] == "1.0.0" and graph_hash == KD11001_GRAPH and precision == "fp16")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return ""


def command(args):
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                universal_newlines=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def board_family(model, compatible):
    ids = " ".join(compatible).lower()
    name = model.lower().replace("-", " ")
    if "nvidia,tegra210" in compatible and ("jetson nano" in name or "p3448-" in ids):
        return "Jetson Nano"
    if "nvidia,tegra186" in compatible and ("tx2" in name or any(p in ids for p in ("p3310-", "p3489-", "p3636-"))):
        return "Jetson TX2"
    return None


def board_identity():
    dt = Path(os.environ.get("BIRDCAM_DEVICE_TREE", "/proc/device-tree"))
    model = read(dt / "model").rstrip("\0")
    serial = read(dt / "serial-number").rstrip("\0")
    compatible = list(filter(None, read(dt / "compatible").split("\0")))
    release = read(os.environ.get("BIRDCAM_L4T_RELEASE_FILE", "/etc/nv_tegra_release")).splitlines()
    release = release[0] if release else None

    def find_package(name):
        args = ["dpkg-query"]
        if os.environ.get("BIRDCAM_HOST_DPKG_DIR"):
            args.append("--admindir=" + os.environ["BIRDCAM_HOST_DPKG_DIR"])
        detail = command(args + ["-W", "-f=${db:Status-Status}|${Version}", name])
        if detail and detail.startswith("installed|"):
            return detail.partition("|")[2]
        return None

    return {"machine": platform.machine(), "model": model or None, "compatible": compatible,
            "family": board_family(model, compatible), "l4t_release": release,
            "board_serial_sha256": hashlib.sha256(serial.encode()).hexdigest() if serial else None,
            "packages": {name: find_package(name) for name in (
                "nvidia-l4t-core", "libnvinfer8", "libnvinfer-plugin8", "libnvonnxparsers8")}}


def inspect_board():
    trtexec = shutil.which("trtexec")
    packaged_tool = "/usr/src/tensorrt/bin/trtexec"
    if not trtexec and os.access(packaged_tool, os.X_OK):
        trtexec = packaged_tool
    meminfo = {}
    for key, value in re.findall(r"^(MemTotal|MemAvailable|SwapTotal|SwapFree):\s*(\d+) kB", read("/proc/meminfo"), re.M):
        meminfo[key] = int(value)
    elements = ("nvarguscamerasrc", "nvvidconv", "v4l2src", "videoconvert", "appsink")
    has_inspect = shutil.which("gst-inspect-1.0")
    return {**board_identity(), "timestamp_utc": now(), "kernel": platform.release(),
            "python": platform.python_version(),
            "trtexec": trtexec, "tegrastats": shutil.which("tegrastats"),
            "power_mode": command(["nvpmodel", "-q"]), "memory_kib": meminfo,
            "free_bytes_in_cwd": shutil.disk_usage(".").free,
            "video_nodes": sorted(str(p) for p in Path("/dev").glob("video[0-9]*")),
            "gstreamer_plugins": {p: command([has_inspect, p]) is not None if has_inspect else None for p in elements}}


def digest(path):
    total = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        block = memoryview(bytearray(128 * 1024))
        while True:
            count = stream.readinto(block)
            if not count:
                break
            total.update(block[:count])
    return total.hexdigest()


def validate_report(report, board, model_path, graph_hash):
    cases = report.get("cases")
    if (report.get("status") != "passed" or not isinstance(cases, list) or not cases
            or not all(isinstance(case, dict) and case.get("passed") is True for case in cases)):
        raise ValueError("A successful on-device qualification report is required")
    if report.get("precision_requested") not in ("fp32", "fp16"):
        raise ValueError("Missing qualified TensorRT precision")
    if (report.get("graph_sha256") != graph_hash
            or report.get("manifest_sha256") != digest(model_path.parent / "manifest.json")
            or not re.fullmatch("[0-9a-f]{64}", str(report.get("engine_sha256")))):
        raise ValueError("Qualification hashes do not match the ONNX model package")
    if report.get("tactic_sources", "default") not in TACTIC_SOURCES:
        raise ValueError("Invalid qualified TensorRT tactic sources")
    if report.get("logit_policy") == "diagnostic":
        manifest = json.loads((model_path.parent / "manifest.json").read_text(encoding="utf-8"))
        if not _diagnostic_logits(manifest, graph_hash, report["precision_requested"]):
            raise ValueError("Diagnostic logit policy differs from the qualified model")
        if manifest["files"].get("parity.json"):
            fixtures = json.loads(member(model_path.parent, "parity.json").read_text(encoding="utf-8"))
            if len(cases) != len(fixtures["cases"]):
                raise ValueError("Incomplete diagnostic classifier qualification")
        for case in cases:
            error = case.get("max_abs_logits")
            if (type(case.get("top1_index")) is not int or type(case.get("reference_top1_index")) is not int
                    or not 0 <= case["top1_index"] == case["reference_top1_index"] < 50
                    or type(error) not in (float, int) or not math.isfinite(error) or error < 0):
                raise ValueError("Invalid diagnostic classifier qualification")
    saved = report.get("board", {})
    soc = {"Jetson Nano": "nvidia,tegra210", "Jetson TX2": "nvidia,tegra186"}.get(saved.get("family"))
    if (board.get("machine") != "aarch64" or not board.get("model") or not soc
            or soc not in board.get("compatible", [])
            or any(board.get(k) != saved.get(k) for k in ("machine", "model", "compatible", "l4t_release"))):
        raise ValueError("Qualification board or L4T release differs from this device")
    if saved.get("board_serial_sha256") and saved["board_serial_sha256"] != board.get("board_serial_sha256"):
        raise ValueError("Qualification belongs to a different board serial number")
    versions = board.get("packages", {})
    if (not str(versions.get("nvidia-l4t-core")).startswith("32.")
            or versions.get("libnvinfer-plugin8") != versions.get("libnvinfer8")
            or any(saved.get("packages", {}).get(k) != versions.get(k)
                   for k in ("nvidia-l4t-core", "libnvinfer8", "libnvinfer-plugin8", "libnvonnxparsers8"))):
        raise ValueError("Qualification and installed L4T/TensorRT packages differ")
    version = re.fullmatch(r"(?:\d+:)?8\.2\.(\d+)(?:[.\-+~].*)?", str(versions.get("libnvinfer8")))
    if not version:
        raise ValueError("Qualified JetPack libnvinfer8 8.2.x is required")
    return 8200 + int(version.group(1))


def member(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Expected a flat package or fixture filename")
    path = root / name
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing regular file: " + name)
    return path


def tensor_count(shape):
    if not isinstance(shape, list) or not shape or len(shape) > 4:
        raise ValueError("Expected static tensor shape")
    count = 1
    for dim in shape:
        if type(dim) is not int or dim <= 0:
            raise ValueError("Expected positive static dimensions")
        count *= dim
    return count


def load_bundle(package, fixtures):
    manifest = json.loads(member(package, "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") == 2:
        artifact = manifest.get("artifacts", {}).get("onnx")
        if not isinstance(artifact, dict) or artifact.get("format") != "onnx":
            raise ValueError("Package has no ONNX artifact for TensorRT")
        graph = member(package, artifact.get("path"))
    else:
        if manifest.get("format") != "onnx":
            raise ValueError("Expected a BirdCam ONNX package")
        graph = member(package, manifest["model_file"])
    if (manifest["role"] not in ("detector", "classifier")
            or manifest["labels_file"] not in manifest["files"] or graph.name not in manifest["files"]):
        raise ValueError("Expected a BirdCam ONNX package")
    for name, expected in manifest["files"].items():
        if digest(member(package, name)) != expected:
            raise ValueError("Package SHA-256 mismatch: " + name)
    checks = json.loads(member(fixtures, "parity.json").read_text(encoding="utf-8"))
    source_key = "torchscript_sha256" if manifest["role"] == "classifier" else "weights_sha256"
    if (checks["schema_version"] != 1 or checks["dtype"] != "float32-le" or not checks["cases"]
            or manifest["files"][graph.name] != checks["model_sha256"]
            or checks["reference_sha256"] != manifest["source"][source_key]
            or manifest["onnx"] != {"opset": 13, "batch": 1, "input": checks["input_name"], "output": checks["output_name"]}):
        raise ValueError("Fixture contract does not match model")
    for field in ("input_name", "output_name"):
        if not re.fullmatch(r"[A-Za-z0-9_]+", checks[field]):
            raise ValueError("Invalid binding name")
    width, height = manifest["input_resolution"]
    labels = json.loads(member(package, manifest["labels_file"]).read_text(encoding="utf-8"))
    if checks["input_shape"] != [1, 3, height, width]:
        raise ValueError("Input shape differs from package")
    shape = checks["output_shape"]
    if manifest.get("schema_version") == 2:
        for binding in ("input", "output"):
            spec = manifest[binding + "_spec"]
            if (spec["name"] != checks[binding + "_name"] or spec["shape"] != checks[binding + "_shape"]
                    or spec["dtype"] != "float32"):
                raise ValueError("Fixture differs from declared " + binding + " tensor")
    if manifest["role"] == "classifier" and shape != [1, len(labels)]:
        raise ValueError("Classifier output shape differs from labels")
    if manifest["role"] == "detector" and (len(shape) != 3 or shape[:2] != [1, 5]):
        raise ValueError("Expected single-bird xywh and score channels")
    for case in checks["cases"]:
        for name, dims in (("input", checks["input_shape"]), ("logits", shape)):
            path = member(fixtures, case[name])
            if path.stat().st_size != 4 * tensor_count(dims) or digest(path) != case[name + "_sha256"]:
                raise ValueError("Invalid reference tensor: " + path.name)
    return manifest, graph, checks


def compare_output(role, values, reference, shape, args, *, diagnostic=False, confidence_threshold=None):
    if len(reference) != tensor_count(shape) or len(values) != len(reference):
        raise ValueError("Unexpected output tensor length")
    if not all(type(v) in (int, float) and math.isfinite(v) for tensor in (values, reference) for v in tensor):
        raise ValueError("Expected finite numeric model output")
    if role == "classifier":
        top = max(range(len(values)), key=values.__getitem__)
        expected = max(range(len(reference)), key=reference.__getitem__)
        error = max(abs(a - b) for a, b in zip(values, reference))
        result = {"top1_index": top, "reference_top1_index": expected, "max_abs_logits": error,
                  "passed": top == expected and (diagnostic or error <= args.logit_atol)}
        if diagnostic:
            # Stable softmax for diagnostics only. Runtime scoring remains authoritative.
            confidence = 1.0 / math.fsum(math.exp(v - values[top]) for v in values)
            baseline = 1.0 / math.fsum(math.exp(v - reference[expected]) for v in reference)
            result.update(confidence=confidence, reference_confidence=baseline)
            if confidence_threshold is not None:
                result.update(accepted=confidence >= confidence_threshold,
                              reference_accepted=baseline >= confidence_threshold)
            if error > args.logit_atol:
                result["warning"] = "max_abs_logits exceeds the diagnostic tolerance"
        return result
    cut = 4 * shape[-1]
    box_error = max(abs(values[i] - reference[i]) for i in range(cut))
    score_error = max(abs(values[i] - reference[i]) for i in range(cut, len(reference)))
    return {"max_abs_xywh_pixels": box_error, "max_abs_score": score_error,
            "passed": box_error <= args.box_atol and score_error <= args.score_atol}


def save_json(path, data):
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(str(temp), str(path))


def run_tool(argv, log, stop=None):
    with log.open("w") as stream:
        if stop is not None and stop.is_set():
            raise InterruptedError("TensorRT qualification interrupted")
        with subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT) as proc:
            try:
                if stop is None:
                    proc.wait()
                else:
                    while proc.poll() is None:
                        if stop.wait(.25):
                            raise InterruptedError("TensorRT qualification interrupted")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            if proc.returncode != 0:
                name = "TensorRT validation" if "--verify-candidate" in argv else "trtexec"
                raise ValueError("{} failed (exit {}). See {}".format(name, proc.returncode, log))


def timings(path):
    samples = json.loads(path.read_text())
    stats = {"samples": len(samples)}
    for key in ("computeMs", "latencyMs"):
        ordered = sorted(row[key] for row in samples)
        if not ordered or not all(math.isfinite(v) and v >= 0 for v in ordered):
            raise ValueError("Invalid trtexec timing samples")
        stats[key] = {label: ordered[math.ceil(len(ordered) * p) - 1] for label, p in (("p50", .5), ("p95", .95))}
    return stats


def _f32(path, shape):
    count = tensor_count(shape)
    if path.stat().st_size != count * 4:
        raise ValueError("Unexpected output tensor length")
    values = array("f")
    with path.open("rb") as stream:
        values.fromfile(stream, count)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def _trtexec_output(execute, plan, src, checks, index):
    tensor = plan.parent / ("output-%d.json" % index)
    execute(["--loadEngine=" + str(plan), "--loadInputs=" + checks["input_name"] + ":" + str(src),
             "--warmUp=0", "--iterations=1", "--duration=0", "--exportOutput=" + str(tensor)], "case-%d.log" % index)
    outputs = json.loads(tensor.read_text())
    if (not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict)
            or outputs[0].get("name") != checks["output_name"]
            or not isinstance(outputs[0].get("dimensions"), str)
            or not isinstance(outputs[0].get("values"), list)):
        raise ValueError("Output binding differs from fixture")
    if [int(v) for v in re.findall(r"-?\d+", outputs[0]["dimensions"])] != checks["output_shape"]:
        raise ValueError("Engine output shape differs from fixture")
    return outputs[0]["values"]


def qualify(args):
    if args.output is None and getattr(args, "cache", None) is not None:
        from birdcam.trt_build import precompile
        return precompile(args)
    manifest, graph, checks = load_bundle(args.package, args.fixtures)
    tactics = getattr(args, "tactic_sources", "default")
    if tactics not in TACTIC_SOURCES:
        raise ValueError("Invalid TensorRT tactic sources")
    diagnostic = _diagnostic_logits(manifest, checks["model_sha256"], args.precision)
    nano = getattr(args, "profile", None) == "nano_2gb"
    board = inspect_board()
    version = board["packages"].get("libnvinfer8")
    l4t = board["l4t_release"] or board["packages"].get("nvidia-l4t-core") or ""
    if not (board["machine"] == "aarch64" and board["family"] and re.search(r"(R32\b|^32\.)", l4t)):
        raise ValueError("Build on the target Nano/TX2 running L4T R32; use check-files on the host")
    version_match = re.match(r"^(?:\d+:)?8\.2\.(\d+)", version or "")
    if not version_match:
        raise ValueError("Expected NVIDIA's installed libnvinfer8 8.2.x package")
    if board["packages"].get("libnvinfer-plugin8") != version:
        raise ValueError("Install matching libnvinfer8 and libnvinfer-plugin8 packages before qualification")
    tool = args.trtexec or board["trtexec"]
    if not tool:
        raise ValueError("Could not locate trtexec; pass --trtexec PATH")
    if not (args.workspace_mib > 0 and all(math.isfinite(v) and v >= 0 for v in (args.logit_atol, args.box_atol, args.score_atol))):
        raise ValueError("Invalid workspace or numeric tolerances")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = out / "candidate.plan"
    report = {"status": "building", "board": board, "model_id": manifest["model_id"], "model_version": manifest["version"],
              "graph_sha256": checks["model_sha256"], "manifest_sha256": digest(args.package / "manifest.json"),
              "parity_sha256": digest(args.fixtures / "parity.json"),
              "reference_sha256": checks["reference_sha256"], "precision_requested": args.precision,
              "workspace_mib": args.workspace_mib, "tactic_sources": tactics,
              "free_bytes_before_build": shutil.disk_usage(str(out)).free,
              "thresholds": {"max_abs_logits": args.logit_atol, "xywh_pixels": args.box_atol, "score": args.score_atol},
              "commands": [], "cases": []}
    if diagnostic:
        report.update(logit_policy="diagnostic", confidence_threshold=manifest.get("confidence_threshold"))
    def execute(options, log, executable=tool):
        argv = [executable] + options
        report["commands"].append(argv)
        save_json(out / "report.json", report)
        stop = getattr(args, "stop", None)
        if stop is None:
            run_tool(argv, out / log)
        else:
            run_tool(argv, out / log, stop)
    telemetry = None
    telemetry_log = None
    try:
        if board.get("tegrastats"):
            telemetry_log = (out / "tegrastats.log").open("wb")
            try:
                telemetry = subprocess.Popen([board["tegrastats"], "--interval", "1000"],
                                             stdout=telemetry_log, stderr=subprocess.STDOUT)
            except OSError as exc:
                report["tegrastats_error"] = str(exc)
        options = ["--onnx=" + str(graph.resolve()), "--saveEngine=" + str(plan), "--buildOnly",
                   "--workspace=" + str(args.workspace_mib)]
        if args.precision == "fp16":
            options.append("--fp16")
        if tactics == "internal":
            options.append("--tacticSources=-CUBLAS,-CUBLAS_LT,-CUDNN")
        started = time.perf_counter()
        try:
            execute(options, "build.log")
        except ValueError as exc:
            if _workspace_failure(out / "build.log", exc):
                raise WorkspaceError("No viable TensorRT implementation with {} MiB workspace ({})".format(
                    args.workspace_mib, exc)) from exc
            raise
        finally:
            report["engine_build_ms"] = (time.perf_counter() - started) * 1000
        if not plan.stat().st_size:
            raise ValueError("Empty serialized engine")
        report["status"] = "validating"
        if nano:
            # The builder is gone. Keep CUDA out of the supervisor and load the
            # candidate just once for all fixtures in a disposable adapter process.
            report.update(engine_sha256=digest(plan), verification="native_shared_fp32_io")
            execute(["-s", "-B", "-m", "birdcam.trt82", "--verify-candidate", str(out),
                     str(args.package.resolve()), str(args.fixtures.resolve()), str(8200 + int(version_match.group(1)))],
                    "validation.log", sys.executable)
        for i, case in enumerate(checks["cases"]):
            dimensions = checks["output_shape"]
            if nano:
                values = _f32(member(out, "output-%d.f32" % i), dimensions)
            else:
                values = _trtexec_output(execute, plan, member(args.fixtures, case["input"]).resolve(), checks, i)
            reference = _f32(member(args.fixtures, case["logits"]), dimensions)
            result = compare_output(manifest["role"], values, reference, dimensions, args,
                                    diagnostic=diagnostic, confidence_threshold=manifest.get("confidence_threshold"))
            report["cases"].append(result)
            if "warning" in result:
                logging.getLogger(__name__).warning("%s FP16 case %d: max_abs_logits %.8f > %.8f (diagnostic)",
                                                    manifest["model_id"], i, result["max_abs_logits"], args.logit_atol)
            if not result["passed"]:
                raise ValueError("Engine predictions failed parity for case %d" % i)
        if not nano:
            trace = out / "times.json"
            execute(["--loadEngine=" + str(plan), "--warmUp=500", "--duration=3", "--iterations=20",
                     "--exportTimes=" + str(trace)], "benchmark.log")
            report["engine_timing_ms"] = timings(trace)
            report["engine_sha256"] = digest(plan)
        elif digest(plan) != report["engine_sha256"]:
            raise ValueError("TensorRT candidate changed during verification")
        plan.rename(out / "model.plan")
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc) or type(exc).__name__)
        raise
    finally:
        if telemetry is not None:
            telemetry.terminate()
            try:
                telemetry.wait(timeout=3)
            except subprocess.TimeoutExpired:
                telemetry.kill()
                telemetry.wait()
        if telemetry_log is not None:
            telemetry_log.close()
            report["tegrastats_log_bytes"] = (out / "tegrastats.log").stat().st_size
        save_json(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command")
    subs.add_parser("inspect", help="Read board identity, packages, camera nodes and resources")
    for name in ("check-files", "qualify"):
        sub = subs.add_parser(name)
        sub.add_argument("package", type=Path)
        sub.add_argument("fixtures", type=Path)
        if name == "qualify":
            sub.add_argument("output", type=Path, nargs="?", help="New directory for the plan, logs and report")
            sub.add_argument("--cache", type=Path, help="Reuse or publish a compatible, qualified engine in the Edge cache")
            sub.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
            sub.add_argument("--workspace-mib", type=int, default=256)
            sub.add_argument("--tactic-sources", choices=TACTIC_SOURCES, default="default",
                             help="Use internal tactics only to exclude cuBLAS, cuBLAS LT and cuDNN")
            sub.add_argument("--logit-atol", type=float, default=DEFAULT_LOGIT_ATOL)
            sub.add_argument("--box-atol", type=float, default=DEFAULT_BOX_ATOL)
            sub.add_argument("--score-atol", type=float, default=DEFAULT_SCORE_ATOL)
            sub.add_argument("--trtexec")
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            result = inspect_board()
        elif args.command == "check-files":
            manifest, graph, checks = load_bundle(args.package, args.fixtures)
            result = {"model_id": manifest["model_id"], "graph_sha256": checks["model_sha256"],
                      "cases": len(checks["cases"]), "input_shape": checks["input_shape"],
                      "output_shape": checks["output_shape"], "verified": "input files"}
        elif args.command == "qualify":
            if (args.output is None) == (args.cache is None):
                parser.error("qualify requires either a new output directory or --cache DIR")
            result = qualify(args)
        else:
            parser.error("select inspect, check-files, or qualify")
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, "BirdCam board check: {}\n".format(exc))
