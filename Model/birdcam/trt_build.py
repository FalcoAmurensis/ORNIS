"""Build fixed-shape TensorRT plans in the device's persistent local cache."""

import hashlib
import json
import logging
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from . import jetson_board
from .jetson_board import digest as sha256, validate_report

LOG = logging.getLogger(__name__)


@contextmanager
def _builder_lock(path, stop):
    # Only one local trtexec should consume a Nano's builder workspace at a time.
    import fcntl

    with path.open("a+b") as lock:
        if stop is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while not stop.is_set():
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    stop.wait(.25)
            else:
                raise InterruptedError("Stopped while waiting for the TensorRT builder")
        yield


def _qualified(folder, graph, identity, parity, limits):
    plan, record = folder / "model.plan", folder / "report.json"
    if folder.is_symlink() or plan.is_symlink() or record.is_symlink() or not plan.is_file() or not record.is_file():
        return False
    try:
        report = json.loads(record.read_text(encoding="utf-8"))
        validate_report(report, identity["board"], graph, identity["graph"])
        return (report["precision_requested"] == identity["precision"]
                and report["workspace_mib"] == identity["workspace_mib"]
                and report.get("tactic_sources", "default") == identity.get("tactic_sources", "default")
                and (not parity or report.get("parity_sha256") == parity)
                and all(0 <= report["thresholds"][k] <= maximum for k, maximum in limits.items()
                        if not (k == "max_abs_logits" and report.get("logit_policy") == "diagnostic"))
                and sha256(plan) == report["engine_sha256"])
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return False


def resolve_plan(graph, graph_hash, plans, board, runtime, qualification=None):
    """Return the verified directory and this build's milliseconds, or None on a read-only hit."""
    precision = runtime.get("tensorrt_precision", "fp16")
    workspace = runtime.get("tensorrt_workspace_mib", 256)
    tactics = runtime.get("tensorrt_tactic_sources", "default")
    if tactics not in jetson_board.TACTIC_SOURCES:
        raise ValueError("Invalid TensorRT tactic sources")
    manifest = json.loads((graph.parent / "manifest.json").read_text(encoding="utf-8"))
    args = qualification or SimpleNamespace(package=graph.parent, fixtures=graph.parent,
        precision=precision, workspace_mib=workspace, tactic_sources=tactics, trtexec=None,
        logit_atol=jetson_board.DEFAULT_LOGIT_ATOL,
        box_atol=jetson_board.DEFAULT_BOX_ATOL, score_atol=jetson_board.DEFAULT_SCORE_ATOL)
    limits = {"max_abs_logits": args.logit_atol, "xywh_pixels": args.box_atol, "score": args.score_atol}
    if (precision not in ("fp16", "fp32") or type(workspace) is not int or workspace <= 0
            or any(not math.isfinite(value) or value < 0 for value in limits.values())):
        raise ValueError("Invalid TensorRT precision, workspace or numeric tolerances")
    # An unchanged graph can be repackaged with different labels, fixtures or
    # preprocessing. Retain a distinct qualified plan for each manifest/board.
    identity = {
        "graph": graph_hash, "manifest": sha256(graph.parent / "manifest.json"),
        "parity": manifest["files"].get("parity.json"),
        "board": board, "precision": precision, "workspace_mib": workspace,
    }
    # Retain the exact pre-existing cache key for default TensorRT tactics.
    if tactics != "default":
        identity["tactic_sources"] = tactics
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cache = plans / "auto" / key
    candidate = cache / "qualified"
    parity = sha256(args.fixtures / "parity.json") if qualification else identity["parity"]
    if identity["parity"] and identity["parity"] != parity:
        raise ValueError("Fixtures differ from the parity SHA-256 in the model package")
    candidates = [candidate, plans / graph_hash]
    legacy = os.getenv("BIRDCAM_TRT_LEGACY_PLANS")
    if legacy:
        previous = Path(legacy)
        if not previous.is_absolute():
            raise ValueError("BIRDCAM_TRT_LEGACY_PLANS requires an absolute directory")
        candidates.extend((previous / "auto" / key / "qualified", previous / graph_hash))

    def find():
        return next((folder for folder in candidates if _qualified(folder, graph, identity, parity, limits)), None)

    hit = find()
    if hit is not None:
        return hit, None
    if not runtime.get("tensorrt_build_on_load", True):
        raise ValueError("No qualified TensorRT plan matches the package SHA-256, board, precision and workspace; "
                         "precompile it or enable tensorrt_build_on_load")
    cache.mkdir(parents=True, exist_ok=True)
    with _builder_lock(plans / "builder.lock", runtime.get("stop")):
        hit = find()
        if hit is not None:
            return hit, None
        if not qualification and not parity:
            raise ValueError("Automatic TensorRT conversion requires parity.json and reference tensors in the ONNX package")
        # A failed/interrupted attempt keeps its logs under a unique name. A retry
        # starts in a new directory. Readers only open the qualified directory.
        staging = cache / ("attempt-" + uuid4().hex)
        args = SimpleNamespace(**dict(vars(args), output=staging, stop=runtime.get("stop"),
                                      profile=runtime.get("profile", "default")))
        LOG.info("Building local %s TensorRT engine for %s@%s (%s)",
                 precision, manifest["model_id"], manifest["version"], staging)
        phase = runtime.get("_phase")
        if phase:
            phase("build_" + manifest["role"])
        try:
            report = jetson_board.qualify(args)
            if phase:
                phase("load_" + manifest["role"])
            if not _qualified(staging, graph, identity, parity, limits):
                raise ValueError("Built engine or board identity differs from its qualification")
        except (InterruptedError, jetson_board.WorkspaceError):
            raise
        except Exception as exc:
            raise ValueError(f"TensorRT build or qualification failed: {exc} (attempt {staging})") from exc
        if candidate.exists() or candidate.is_symlink():
            candidate.rename(cache / ("invalid-" + uuid4().hex))
        staging.rename(candidate)
        return candidate, report["engine_build_ms"]


def ensure_plan(graph, graph_hash, plans, board, runtime):
    return resolve_plan(graph, graph_hash, plans, board, runtime)[0]


def precompile(args):
    """Entry point used by the Python 3.6 board tool with packaged or external fixtures."""
    manifest, graph, _ = jetson_board.load_bundle(args.package, args.fixtures)
    if args.cache.resolve() == args.package.resolve() or args.package.resolve() in args.cache.resolve().parents:
        raise ValueError("Use a TensorRT cache outside the model package")
    settings = {"tensorrt_precision": args.precision, "tensorrt_workspace_mib": args.workspace_mib,
                "tensorrt_tactic_sources": getattr(args, "tactic_sources", "default")}
    folder, build_ms = resolve_plan(graph, manifest["files"][graph.name], args.cache.resolve(),
                                    jetson_board.board_identity(), settings, args)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    return dict(report, qualified_folder=str(folder), cache_hit=build_ms is None)
