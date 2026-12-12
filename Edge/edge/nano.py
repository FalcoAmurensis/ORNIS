"""Nano supervisor: the camera and CUDA live in one disposable worker.

Only control messages cross the process boundary. The supervisor never loads a
CUDA library and keeps registry, heartbeat and queued uploads alive during builds.
"""
import json
import logging
import multiprocessing
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import requests
from birdcam.jetson_board import WorkspaceError
from birdcam.packages import resolve_artifact, validate_package
from birdcam.trt82 import prepare_plan

from . import nano_memory
from .benchmark_metrics import ResourceMonitor
from .deployment import (
    ROLES,
    ModelManager,
    ModelRecoveryError,
    PairLoader,
    close_backend,
    fingerprint,
    model_key,
)
from .remote import Remote
from .storage import EdgeStore

LOG = logging.getLogger(__name__)


def _prepare_engine(graph, options, binding):
    """Resolve one production policy to a concrete cache identity. Never retry OOM or parity errors."""
    workspace = options["tensorrt_workspace_mib"]
    search = options.get("tensorrt_tactic_sources", "default")
    sources = ("internal", "default") if search == "auto" else (search,)
    if search == "auto" and "nano_tactic_sources" in binding:
        chosen = binding["nano_tactic_sources"]
        if chosen not in sources:
            raise ValueError("Invalid saved Nano tactic source")
        sources = (chosen,)
    sizes = (workspace,)
    if workspace == 64:
        if binding.get("nano_workspace_mib") == 128:
            sizes = (128,)
        elif options["tensorrt_build_on_load"]:
            sizes = (64, 128)
    attempts = [(source, size) for source in sources for size in sizes]
    for index, (source, size) in enumerate(attempts):
        settings = dict(options, tensorrt_tactic_sources=source, tensorrt_workspace_mib=size)
        try:
            folder, build_ms = prepare_plan(graph, settings)
            return folder, build_ms, source, size
        except WorkspaceError:
            if not options["tensorrt_build_on_load"] or index + 1 == len(attempts):
                raise
            LOG.warning("No viable tactic for %s at %s/%d MiB, trying %s/%d MiB",
                        graph.name, source, size, *attempts[index + 1])


def prepare_pair(cfg, bindings, stop=None, *, rollback=None):
    """Qualify both graphs before opening either session. Never rebuild during rollback."""
    runtime = cfg["runtime"]
    prepared = {}
    for role in ROLES:
        if stop is not None and stop.is_set():
            raise InterruptedError("Nano activation interrupted")
        if runtime.get("_phase"):
            runtime["_phase"]("prepare_" + role)
        binding = bindings[role]
        path = Path(binding["path"])
        manifest = validate_package(path)
        if (manifest["role"] != role or model_key(manifest) != binding["key"]
                or fingerprint(manifest) != binding["digest"]):
            raise ValueError(f"Unexpected {role} package or modified manifest")
        graph = path / resolve_artifact(manifest, "tensorrt")["model_file"]
        options = dict(runtime, stop=stop,
                       tensorrt_precision=cfg[role].get("precision", runtime["tensorrt_precision"]))
        if rollback is not None:
            options["tensorrt_build_on_load"] = False
        folder, build_ms, tactics, workspace = _prepare_engine(graph, options, binding)
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        engine = report["engine_sha256"]
        if rollback is not None and engine != rollback[role].engine_sha256:
            raise ValueError(f"Active {role} rollback engine changed")
        if workspace == 128 and runtime["tensorrt_workspace_mib"] == 64:
            binding["nano_workspace_mib"] = workspace
        binding["nano_tactic_sources"] = tactics
        if rollback is None:
            LOG.info("Nano %s tactics=%s workspace=%d MiB engine=%s build_ms=%.1f",
                     role, tactics, workspace, engine, build_ms or 0.)
        prepared[role] = {"manifest": manifest, "workspace_mib": workspace, "tactic_sources": tactics,
                          "engine_sha256": engine, "plan_bytes": (folder / "model.plan").stat().st_size,
                          "build_ms": build_ms or 0.0}
    return prepared


def _capture(cfg, models, events, stop, preserve, connected, limit):
    from .capture import frames
    from .observation import Observations
    from .settings import Settings

    store = EdgeStore(**cfg["storage"])
    visits = Observations(cfg, store)
    source = cfg["capture"]["source"]
    budget = nano_memory.FrameBudget(visits)
    managed = limit is None and (
        source.startswith(("csi:", "v4l2:", "webcam:"))
        or (source == "synthetic" and cfg["capture"]["eof"] == "loop"))
    settings = Settings(cfg) if managed else None
    remote = Remote(cfg) if connected else SimpleNamespace()
    if settings and connected:
        threading.Thread(target=settings.exchange, args=(remote, stop), daemon=True).start()
    context = SimpleNamespace(lock=threading.Lock(), observations=visits)
    stream = settings.observe(context, remote, stop) if settings else frames(cfg["capture"], stop)
    count, revision = 0, None
    try:
        for timestamp, rgb in stream:
            if settings and revision != settings.revision:
                revision = settings.revision
                events.send(("sync", dict(cfg["sync"])))
            if rgb is None:
                visits.process(timestamp, None, models)
                continue
            try:
                requested = cfg["capture"]["sample_fps"]
                if managed and not budget.accept(requested):
                    continue
                started = time.monotonic()
                visits.process(timestamp, rgb, models)
                if managed:
                    budget.completed(requested, time.monotonic() - started)
            finally:
                del rgb
            count += 1
            if limit is not None and count >= limit:
                break
    finally:
        try:
            stream.close()
        finally:
            visits.flush(preserve=preserve.is_set())
    return count


def _worker(cfg, bindings, prepared, events, begin, stop, preserve, connected, limit):
    logging.basicConfig(level=logging.INFO)
    loader = PairLoader()
    loader.cfg = cfg
    models = {}
    try:
        if cfg["runtime"].get("profile") == "nano_2gb" and cfg["runtime"]["device"] == "tensorrt":
            import cv2
            cv2.setNumThreads(1)
        models = loader.load_pair(bindings, prepared=prepared)
        events.send(("ready", None))
        while not begin.wait(.1):
            if stop.is_set():
                return
        if not stop.is_set():
            count = _capture(cfg, models, events, stop, preserve, connected, limit)
            events.send(("done", count))
    except Exception as exc:
        LOG.exception("Nano observation worker failed")
        events.send(("error", str(exc)[:1000] or type(exc).__name__))
    finally:
        stop.set()
        for model in models.values():
            close_backend(model)
        events.close()


class CaptureWorker:
    def __init__(self, cfg, bindings, prepared, connected, limit, stop):
        ctx = multiprocessing.get_context("spawn")
        self.events, tx = ctx.Pipe(duplex=False)
        self.begin, self.stop, self.preserve = ctx.Event(), ctx.Event(), ctx.Event()
        self.process = ctx.Process(
            target=_worker, name="ornis-camera-inference",
            args=(cfg, bindings, prepared, tx, self.begin, self.stop, self.preserve, connected, limit),
        )
        self.process.start()
        tx.close()
        try:
            while not stop.is_set():
                if self.events.poll(.25):
                    kind, _ = self.receive()
                    if kind != "ready":
                        raise RuntimeError(f"Unexpected startup response: {kind}")
                    return
            raise InterruptedError("Stopped during camera worker startup")
        except BaseException:
            self.close()
            raise

    def receive(self):
        try:
            kind, value = self.events.recv()
        except (EOFError, BrokenPipeError) as exc:
            raise ModelRecoveryError(f"Camera worker exited (code {self.process.exitcode})") from exc
        if kind == "error":
            raise RuntimeError(value)
        return kind, value

    def close(self, *, preserve=False):
        if preserve:
            self.preserve.set()
        self.stop.set()
        self.process.join(timeout=20)
        try:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(3)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join()
                raise ModelRecoveryError("Camera worker timed out during shutdown")
            count = 0
            # The only writer has exited. Read to EOF (poll can raise on a
            # closed Windows named pipe after the final notification).
            while True:
                try:
                    kind, value = self.events.recv()
                except (EOFError, BrokenPipeError):
                    break
                if kind == "done":
                    count = value
                elif kind == "error":
                    raise ModelRecoveryError("Camera shutdown: " + value)
            if preserve and self.process.exitcode:
                raise ModelRecoveryError(f"Camera worker exited with code {self.process.exitcode}")
            return count
        finally:
            self.events.close()
            self.process.close()


class NanoManager(ModelManager):
    whole_pair = True

    def __init__(self, cfg, store, remote, stop, limit):
        self.stop, self.remote, self.limit = stop, remote, limit
        self.worker = None
        self.count = 0
        super().__init__(cfg, store, None)
        if self.worker:
            self.worker.begin.set()

    def load_pair(self, bindings, *, rollback=None):
        # Sample the system during cold build, cache reuse and paired warm-up.
        # Only the supervisor owns the monitor. Never pickle it into the worker.
        monitor = ResourceMonitor(interval=.5)
        try:
            with monitor:
                runtime = dict(self.cfg["runtime"], _phase=monitor.phase)
                prepared = prepare_pair(dict(self.cfg, runtime=runtime), bindings, self.stop, rollback=rollback)
                monitor.phase("pair_warmup")
                limit = None if self.limit is None else max(1, self.limit - self.count)
                self.worker = CaptureWorker(self.cfg, bindings, prepared, self.remote is not None, limit, self.stop)
        finally:
            LOG.info("Nano startup rollback=%s memory=%s", rollback is not None, monitor.report["phases"])
        return {role: SimpleNamespace(**info) for role, info in prepared.items()}

    def upload_limit(self, configured):
        busy = self.state["status"] in {"downloading", "validating", "activating"}
        room = nano_memory.headroom()["room_kib"]
        limit = nano_memory.upload_limit(configured, room, busy)
        if not limit:
            LOG.warning("Deferring uploads for one interval at %d KiB headroom", room)
        return limit

    def close(self, *, preserve=False):
        with self.lock:
            worker, self.worker = self.worker, None
            self.models = {}
            if worker is not None:
                self.count += worker.close(preserve=preserve)

    def activate_unloaded(self, paths, bindings, remote, revision, stop):
        old = self.state["bindings"]
        prior = self.models
        for path in paths.values():
            resolve_artifact(validate_package(path), "tensorrt")
        if old:
            prepare_pair(self.cfg, old, stop, rollback=prior)
        if stop.is_set() or remote.desired()["revision"] != revision:
            raise InterruptedError("Superseded before pausing observation")
        try:
            self.close(preserve=True)
        except ModelRecoveryError as exc:
            self.fatal_error = str(exc)
            raise
        try:
            self.models = self.load_pair(bindings)
            if stop.is_set() or remote.desired()["revision"] != revision:
                raise InterruptedError("Superseded during Nano activation")
            self.commit_activation(bindings)
        except Exception as exc:
            self.close()
            if old and not stop.is_set():
                try:
                    self.models = self.load_pair(old, rollback=prior)
                    self.worker.begin.set()
                except Exception as recovery:
                    self.fatal_error = f"Activation failed ({exc}); cannot restore previous engines ({recovery})"
                    raise ModelRecoveryError(self.fatal_error) from recovery
            if isinstance(exc, (requests.RequestException, InterruptedError)):
                raise InterruptedError(str(exc)) from exc
            raise ValueError(str(exc)) from exc
        self.worker.begin.set()

    def wait_for_capture(self):
        while not self.stop.wait(.1):
            with self.lock:
                if self.worker is None or not self.worker.events.poll():
                    continue
                kind, value = self.worker.receive()
                if kind == "sync":
                    self.cfg["sync"].update(value)
                    if self.remote:
                        self.remote.timeout = value["timeout_sec"]
                elif kind == "done":
                    self.count += value
                    break
        if self.stop.is_set():
            self.close()
        return self.count
