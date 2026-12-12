"""Stage packages off the capture path and activate a complete pair at a frame boundary."""

import gc
import hashlib
import json
import logging
import shutil
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import requests
from birdcam.packages import (
    find_package,
    publish_package,
    resolve_artifact,
    unpack_package,
    validate_package,
)

LOG = logging.getLogger(__name__)
ROLES = ("detector", "classifier")


def load_backend(*args, **kwargs):
    # The Nano supervisor only verifies packages. Keep NumPy and all inference
    # dependencies in the worker that executes the pair.
    from birdcam.inference import load_backend as create_backend

    return create_backend(*args, **kwargs)


class ModelRecoveryError(RuntimeError):
    """Local inference cannot resume with a complete verified pair."""


def model_key(manifest):
    return manifest["model_id"] + "@" + manifest["version"]


def fingerprint(manifest):
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def close_backend(backend):
    close = getattr(backend, "close", None)
    if close is not None:
        try:
            close()
        except Exception:  # Release the remaining native contexts after a cleanup error.
            LOG.exception("Failed to release inference backend")


class PairLoader:
    """Load and warm verified model pairs in the process that owns inference."""

    def load(self, role, path, expected=None, expected_digest=None, *, stop=None, prepared=None):
        started = perf_counter()
        manifest = json.loads((Path(path) / "manifest.json").read_text(encoding="utf-8"))
        if expected_digest and fingerprint(manifest) != expected_digest:
            raise ValueError(f"Cached {role} manifest differs from its last activation")
        runtime = self.cfg["runtime"]
        options = self.cfg[role]
        # A legacy global 'tensorrt' combines executor and device. Explicit
        # per-role backend selection replaces that alias for the selected role.
        default_device = "auto" if "backend" in options and runtime["device"] == "tensorrt" else runtime["device"]
        device = options.get("device", default_device)
        kwargs = {key: options[key] for key in ("backend", "precision") if key in options}
        executor = options.get("backend") or ("tensorrt" if device == "tensorrt" else manifest.get("preferred_backend"))
        if executor == "tensorrt":
            kwargs["trt_build"] = {**runtime, "stop": stop,
                                   "tensorrt_precision": options.get("precision", runtime["tensorrt_precision"])}
            if prepared is not None:
                kwargs["trt_build"].update(tensorrt_build_on_load=False,
                                           tensorrt_tactic_sources=prepared["tactic_sources"],
                                           tensorrt_workspace_mib=prepared["workspace_mib"])
        phase = runtime.get("_phase")
        if phase:
            phase("load_" + role)
        backend = load_backend(Path(path), device, **kwargs)
        try:
            loaded = perf_counter()
            manifest = backend.manifest
            if prepared is not None and backend.runtime_provenance["engine_sha256"] != prepared["engine_sha256"]:
                raise ValueError(f"Prepared {role} engine changed before activation")
            if manifest["role"] != role or (expected and model_key(manifest) != expected):
                raise ValueError(f"Unexpected {role} package identity")
            if self.cfg[role].get("confidence_threshold", manifest.get("confidence_threshold")) is None:
                raise ValueError(f"Set {role}.confidence_threshold for a package without a threshold")
            if phase:
                phase("warmup_" + role)
            for _ in range(self.cfg.get("inference", {}).get("warmup_iterations", 1)):
                backend.smoke_test()
            backend.startup_timings_ms = {
                "load": (loaded - started) * 1000,
                "warmup": (perf_counter() - loaded) * 1000,
                "build": (prepared["build_ms"] if prepared is not None else
                          getattr(getattr(backend, "session", None), "engine_build_ms", 0.0)),
            }
        except BaseException:
            close_backend(backend)
            raise
        return backend

    def load_pair(self, bindings, prepared=None):
        if prepared is None and self.cfg["runtime"].get("profile") == "nano_2gb":
            from .nano import prepare_pair
            prepared = prepare_pair(self.cfg, bindings)
        # Deserialize the larger plan while the smaller context is still absent.
        # Keep the established role order for all other runtimes and when tied.
        order = ROLES if prepared is None else sorted(
            ROLES, key=lambda role: prepared[role]["plan_bytes"], reverse=True)
        models = {}
        try:
            for role in order:
                binding = bindings[role]
                kwargs = {"prepared": prepared[role]} if prepared is not None else {}
                models[role] = self.load(role, binding["path"], binding.get("key"), binding.get("digest"), **kwargs)
                digest = fingerprint(models[role].manifest)
                if binding.get("digest", digest) != digest:
                    raise ValueError(f"Cached {role} manifest differs from its last activation")
                binding["key"] = model_key(models[role].manifest)
                binding["digest"] = digest
        except BaseException:
            for backend in models.values():
                close_backend(backend)
            raise
        return models


class ModelManager(PairLoader):
    whole_pair = False

    def __init__(self, cfg, store, observations):
        self.cfg = cfg
        self.store = store
        self.observations = observations
        self.device_id = cfg["device"]["id"]
        self.cache = Path(cfg["deployment"]["cache"])
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.fatal_error = None
        saved = store.load_state(self.device_id)
        self.state = {
            "revision": 0,
            "status": "active",
            "error": None,
            "previous": None,
            "target": {},
        }
        explicit_local = any("model_id" in cfg[role] for role in ROLES)
        explicit_execution = any(key in cfg[role] for role in ROLES for key in ("backend", "device", "precision"))
        policy = {
            role: {"backend": cfg[role].get("backend"), "device": cfg[role].get("device", cfg["runtime"]["device"]),
                   "precision": cfg[role].get("precision"), "default_trt_precision": cfg["runtime"]["tensorrt_precision"]}
            for role in ROLES
        }
        if saved:
            self.state.update(saved)
            if cfg["runtime"].get("tensorrt_tactic_sources") == "auto":
                # Older Nano installations persisted only workspace. Reopen their
                # qualified default plans offline, even with the new auto profile.
                for pair in (self.state.get("bindings"), self.state.get("previous")):
                    for binding in (pair or {}).values():
                        binding.setdefault("nano_tactic_sources", "default")
        previous_policy = self.state.get("execution_policy")
        same_policy = previous_policy == policy if previous_policy is not None else not explicit_execution
        if explicit_local:
            # User-selected local pins own the pair on every restart. Candidate
            # loading completes before we publish the new bindings to SQLite.
            previous = self.state.get("bindings")
            selected = self.bootstrap()
            for role, binding in (previous or {}).items():
                if binding.get("key") == selected[role]["key"]:
                    digest = binding.get("digest") or fingerprint(validate_package(binding["path"]))
                    if digest != selected[role]["digest"]:
                        raise ValueError(f"Immutable package identity conflict: {binding['key']}")
                    if cfg["runtime"].get("profile") == "nano_2gb":
                        for key in ("nano_workspace_mib", "nano_tactic_sources"):
                            if key in binding:
                                selected[role][key] = binding[key]
            if previous and previous != selected:
                self.state["previous"] = previous
            self.state.update(bindings=selected, revision=0, target={}, status="active", error=None)
        elif not saved and cfg["deployment"].get("bootstrap") == "registry":
            self.state.update(bindings={}, status="pending")
        elif not saved:
            self.state["bindings"] = self.bootstrap()
        try:
            self.models = self.load_pair(self.state["bindings"]) if self.state["bindings"] else {}
        except InterruptedError:
            raise
        except Exception as exc:
            if not saved or explicit_local or not same_policy:
                raise
            load_error = str(exc)
        else:
            load_error = None
        if load_error is not None:
            # Release the failed loader's traceback before restoring another pair.
            self.collect_model_memory()
            previous = self.state.get("previous")
            if not previous and cfg["deployment"].get("bootstrap") != "registry":
                previous = self.bootstrap(self.state["bindings"])
            self.models = self.load_pair(previous) if previous else {}
            self.state.update(
                bindings=previous or {},
                previous=None,
                status="rolled_back" if previous else "failed",
                error=f"Could not restore active models: {load_error}"[:500],
            )
        try:
            self.state["execution_policy"] = policy
            self.store.set_state(self.device_id, self.state)
            if self.models:
                self.ready.set()
        except BaseException:
            self.close()
            raise

    def cache_destination(self, manifest):
        self.cache.mkdir(parents=True, exist_ok=True)
        key = model_key(manifest)
        dest = self.cache / hashlib.sha256(key.encode()).hexdigest()
        if dest.exists():
            try:
                cached = validate_package(dest)
            except (OSError, ValueError):
                # Preserve the damaged copy for inspection. A healthy replacement can
                # be used even if an older model still has the original directory open.
                return dest.with_name(dest.name + "-" + uuid4().hex)
            if cached != manifest:
                raise ValueError(f"Immutable package identity conflict: {key}")
        return dest

    def bootstrap(self, expected=None):
        result = {}
        for role in ROLES:
            options = self.cfg[role]
            source = (find_package(self.cfg["registry"]["root"], role, options["model_id"], options["version"])
                      if "model_id" in options else options["model_package"])
            manifest = validate_package(source)
            digest = fingerprint(manifest)
            if manifest["role"] != role or (expected and expected[role].get("digest", digest) != digest):
                raise ValueError(f"Bootstrap {role} differs from its last activation")
            dest = self.cache_destination(manifest)
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=self.cache) as temp:
                    stage = Path(temp) / "package"
                    shutil.copytree(source, stage)
                    if publish_package(stage, dest) != manifest:
                        raise ValueError(f"Bootstrap {role} changed during capture")
            result[role] = {
                "key": model_key(manifest),
                "path": str(dest),
                "digest": digest,
            }
        return result

    def close(self):
        with self.lock:
            for backend in self.models.values():
                close_backend(backend)
            self.models.clear()

    def process(self, timestamp, rgb):
        with self.lock:
            if self.fatal_error:
                raise ModelRecoveryError(self.fatal_error)
            self.observations.process(timestamp, rgb, self.models)

    def flush(self):
        with self.lock:
            self.observations.flush()

    def heartbeat(self):
        # The uploader must keep sending heartbeats and queued visits even if a
        # candidate takes minutes to compile while the capture lock is held.
        models = self.models.copy()
        state = self.state
        if state["status"] == "activating":
            models = {role: model for role, model in models.items()
                      if not state.get("target", {}).get(role)
                      or state["target"][role] == state.get("bindings", {}).get(role, {}).get("key")}
        return {
            "device_id": self.device_id,
            **{role + "_id": model.manifest["model_id"] for role, model in models.items()},
            **{role + "_version": model.manifest["version"] for role, model in models.items()},
        }

    def actual(self):
        with self.lock:
            return {field: self.state[field] for field in ("revision", "status", "error")} | {
                role: model_key(self.models[role].manifest) if role in self.models else None for role in ROLES
            }

    def report(self, remote):
        try:
            remote.report(self.actual())
            return True
        except requests.RequestException as exc:
            LOG.warning("Deployment status not acknowledged: %s", exc)
            return False

    def mark(self, revision, target, status, error=None):
        with self.lock:
            state = {
                **self.state,
                "revision": revision,
                "target": target,
                "status": status,
                "error": error,
            }
            self.store.set_state(self.device_id, state)
            self.state = state

    def stage(self, key, expected, remote, stop):
        dest = self.cache_destination(expected)
        if dest.exists():
            return dest
        with tempfile.TemporaryDirectory(dir=self.cache) as scratch:
            work = Path(scratch)
            archive = work / "download.zip"
            remote.download(key, archive, stop)
            manifest = unpack_package(archive, work / "verified")
            if manifest != expected:
                raise ValueError(f"Downloaded package differs from registry manifest for {key}")
            (work / "verified").rename(dest)
        return dest

    def collect_model_memory(self):
        gc.collect()
        torch = sys.modules.get("torch")
        if self.cfg["runtime"]["device"] != "cpu" and torch and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def commit_activation(self, bindings):
        state = {
            **self.state,
            "previous": self.state["bindings"],
            "bindings": bindings,
            "status": "active",
            "error": None,
        }
        self.store.set_state(self.device_id, state)
        self.state = state

    def activate_unloaded(self, paths, bindings, remote, revision, stop):
        """Called under the frame lock. Keep the old disk bindings until the new pair commits."""
        old = self.state["bindings"]
        for role in paths:
            close_backend(self.models.pop(role))
        try:
            self.collect_model_memory()
            for role, path in paths.items():
                binding = bindings[role]
                self.models[role] = self.load(role, path, binding["key"], binding["digest"], stop=stop)
            if self.cfg["runtime"].get("tensorrt_build_on_load") and (
                stop.is_set() or remote.desired()["revision"] != revision
            ):
                raise InterruptedError("Deployment was stopped or superseded during TensorRT conversion")
            self.commit_activation(bindings)
            return
        except Exception as exc:  # noqa: BLE001 - any backend or storage failure needs a restored pair.
            reason = str(exc) or type(exc).__name__
            retryable = isinstance(exc, (requests.RequestException, InterruptedError))

        # A failed load/smoke test can retain model references in its traceback.
        # Leave its exception handler before collecting candidates and restoring.
        for role in paths:
            close_backend(self.models.pop(role, None))
        try:
            self.collect_model_memory()
            for role in paths:
                binding = old[role]
                self.models[role] = self.load(role, binding["path"], binding["key"], binding["digest"])
        except Exception as exc:
            self.close()
            self.fatal_error = f"Candidate failed ({reason}); previous models could not be restored ({exc})"
            raise ModelRecoveryError(self.fatal_error) from exc
        if retryable:
            raise InterruptedError(reason)
        raise ValueError(reason)

    def poll(self, remote, stop):
        desired = remote.desired()
        revision = desired["revision"]
        target = {role: desired.get(role) for role in ROLES}
        if revision == 0:
            if self.state["revision"] != 0:
                self.mark(0, target, "active" if self.ready.is_set() else "pending")
            self.report(remote)
            return
        if (
            self.state["revision"] == revision
            and self.state.get("target") == target
            and self.state["status"] in {"active", "rolled_back", "failed"}
        ):
            self.report(remote)
            return
        bindings = self.state["bindings"].copy()
        if not bindings and not all(target.values()):
            self.mark(revision, target, "failed", "Select both detector and classifier for the first deployment")
            self.report(remote)
            return
        changes = {role: key for role, key in target.items() if key and key != bindings.get(role, {}).get("key")}
        runtime_validation = False
        unload_first = self.whole_pair or (bool(bindings) and self.cfg["deployment"]["activation_mode"] == "unload_first")
        candidates = {}
        try:
            expected = {}
            for role, key in target.items():
                if key:
                    manifest = remote.manifest(key)
                    if model_key(manifest) != key or manifest["role"] != role:
                        raise ValueError(f"Registry returned the wrong {role} identity")
                    if key == bindings.get(role, {}).get("key") and fingerprint(manifest) != bindings[role]["digest"]:
                        raise ValueError(f"Immutable package identity conflict: {key}")
                    expected[role] = manifest
            if not changes:
                self.mark(revision, target, "active")
                self.report(remote)
                return
            self.mark(revision, target, "downloading")
            self.report(remote)
            paths = {role: self.stage(key, expected[role], remote, stop) for role, key in changes.items()}
            self.mark(revision, target, "validating")
            self.report(remote)
            runtime_validation = True
            for role, path in paths.items():
                if unload_first and not self.whole_pair:
                    # Refuse to evict the live model if its rollback copy is already damaged.
                    old = bindings[role]
                    saved = validate_package(old["path"])
                    if fingerprint(saved) != old["digest"]:
                        raise ValueError(f"Previous {role} package differs from its activation")
                    verify = getattr(getattr(self.models[role], "session", None), "verify_rollback", None)
                    if verify is not None and getattr(self.models[role], "runtime_provenance", {}).get("executor") == "tensorrt":
                        artifact = resolve_artifact(saved, "tensorrt")
                        verify(Path(old["path"]) / artifact["model_file"])
                elif not unload_first:
                    candidates[role] = self.load(role, path, changes[role], stop=stop)
                bindings[role] = {
                    "key": changes[role],
                    "path": str(path),
                    "digest": fingerprint(expected[role]),
                }
            if stop.is_set() or remote.desired()["revision"] != revision:
                return
            self.mark(revision, target, "activating")
            if not self.report(remote):
                # A newer desired revision or a disconnected server may reject
                # the activation. Keep using the running pair until the next poll.
                return
            with self.lock:
                if not self.whole_pair:
                    self.observations.flush(preserve=True)
                if unload_first:
                    self.activate_unloaded(paths, bindings, remote, revision, stop)
                else:
                    self.commit_activation(bindings)
                    for role in list(candidates):
                        close_backend(self.models.get(role))
                        self.models[role] = candidates.pop(role)
                self.ready.set()
        except ModelRecoveryError as exc:
            stop.set()
            with self.lock:
                self.state = dict(self.state, status="failed", error=str(exc)[:500])
                try:
                    self.store.set_state(self.device_id, self.state)
                except (OSError, sqlite3.Error) as state_error:
                    LOG.error("Could not persist recovery failure: %s", state_error)
        except requests.RequestException as exc:
            # Network/5xx are retryable even without a new desired revision.
            permanent = (
                isinstance(exc, requests.HTTPError)
                and exc.response is not None
                and exc.response.status_code in {400, 404, 422}
            )
            self.mark(revision, target, "failed" if permanent else "pending", str(exc)[:500])
        except InterruptedError as exc:
            self.mark(revision, target, "pending", str(exc)[:500])
        except Exception as exc:  # noqa: BLE001 - isolate third-party inference/activation failures.
            LOG.warning("Candidate deployment rejected: %s", exc)
            self.mark(
                revision,
                target,
                "rolled_back" if runtime_validation and self.ready.is_set() else "failed",
                str(exc)[:500],
            )
        finally:
            for backend in candidates.values():
                close_backend(backend)
        self.report(remote)

    def control_loop(self, remote, stop):
        while not stop.is_set():
            try:
                self.poll(remote, stop)
            except (OSError, KeyError, ValueError, requests.RequestException) as exc:
                LOG.warning("Deployment polling failed: %s", exc)
            stop.wait(self.cfg["deployment"]["poll_interval_sec"])
