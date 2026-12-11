"""Exercise Edge plan publication and rollback with a simulated Jetson/trtexec."""
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from birdcam import jetson_board, trt82, trt_build
from birdcam.edge import deployment
from birdcam.packages import sha256, validate_package
from test_birdcam_edge import config, pipeline
from test_birdcam_resource_budget import Registry


def package(root, role, version):
    path = root / role / version
    path.mkdir(parents=True)
    output = [.5, .2] if role == "classifier" else [1., 2., 3., 4., .8]
    shape = [1, 2] if role == "classifier" else [1, 5, 1]
    (path / "model.onnx").write_bytes(role.encode())  # Deliberately identical across versions.
    labels = [{"index": i, "species_id": "test:s" + str(i), "name": "Bird " + str(i)}
              for i in range(2 if role == "classifier" else 1)]
    (path / "labels.json").write_text(json.dumps(labels))
    (path / "input.f32").write_bytes(struct.pack("<3f", 0, 0, 0))
    (path / "output.f32").write_bytes(struct.pack("<%df" % len(output), *output))
    graph = sha256(path / "model.onnx")
    checks = {"schema_version": 1, "dtype": "float32-le", "model_sha256": graph, "reference_sha256": "a"*64,
              "input_name": "in", "input_shape": [1, 3, 1, 1], "output_name": "out", "output_shape": shape,
              "cases": [{"input": "input.f32", "logits": "output.f32", "input_sha256": sha256(path/"input.f32"),
                         "logits_sha256": sha256(path/"output.f32")}]}
    (path / "parity.json").write_text(json.dumps(checks))
    manifest = {"schema_version": 1, "model_id": role, "version": version, "role": role,
                "architecture": "test", "backend": "onnxruntime", "format": "onnx", "preprocessing": {},
                "created_at": "2026-01-01T00:00:00Z", "input_resolution": [1, 1], "confidence_threshold": .5,
                "crop_margin": 0, "model_file": "model.onnx", "labels_file": "labels.json",
                "onnx": {"opset": 13, "batch": 1, "input": "in", "output": "out"},
                "source": {"weights_sha256": "a"*64, "torchscript_sha256": "a"*64},
                "files": {p.name: sha256(p) for p in path.iterdir()}}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture
def jetson(tmp_path, monkeypatch):
    board = {"family": "Jetson Nano", "machine": "aarch64", "model": "fixture Nano", "compatible": ["nvidia,tegra210"],
             "board_serial_sha256": "b"*64, "l4t_release": "# R32 (release), REVISION: 7.6", "trtexec": "trtexec",
             "packages": {"nvidia-l4t-core": "32.7.6-1", "libnvinfer8": "8.2.1-1", "libnvinfer-plugin8": "8.2.1-1"}}
    monkeypatch.setattr(jetson_board, "inspect_board", lambda: board)
    monkeypatch.setattr(trt82, "current_board", lambda: board)
    if os.name != "posix":  # The physical builder lock is tested on Linux.
        monkeypatch.setattr(trt_build, "_builder_lock", lambda path, stop: nullcontext())
    result = SimpleNamespace(board=board, builds=[], fail=False, before_build=lambda: None)

    def tool(argv, log, stop=None):
        opts = dict(item.split("=", 1) for item in argv if "=" in item)
        if "--buildOnly" in argv:
            result.before_build()
            source = Path(opts["--onnx"]).parent
            manifest = json.loads((source / "manifest.json").read_text())
            result.builds.append((manifest["role"], manifest["version"], "--fp16" in argv))
            if result.fail:
                raise ValueError("simulated parser failure")
            Path(opts["--saveEngine"]).write_bytes(b"fixture:" + sha256(source / "manifest.json").encode())
        elif "--exportOutput" in opts:
            source = Path(opts["--loadInputs"].split(":", 1)[1]).parent
            raw = (source / "output.f32").read_bytes()
            shape = json.loads((source / "parity.json").read_text())["output_shape"]
            output = {"name": "out", "dimensions": "x".join(map(str,shape)),
                      "values": struct.unpack("<%df" % (len(raw)//4), raw)}
            Path(opts["--exportOutput"]).write_text(json.dumps([output]))
        else:
            Path(opts["--exportTimes"]).write_text('[{"computeMs":1,"latencyMs":2}]')

    monkeypatch.setattr(jetson_board, "run_tool", tool)
    return result


def test_plan_reuse_manifest_precision_board_and_corruption(tmp_path, jetson, monkeypatch):
    plans = tmp_path/"plans"
    settings = {"tensorrt_precision": "fp16", "tensorrt_workspace_mib": 256}
    one, two = (package(tmp_path, "classifier", version)/"model.onnx" for version in ("1", "2"))

    def ensure(graph, **changes):
        return trt_build.ensure_plan(graph, sha256(graph), plans, jetson.board, {**settings, **changes})

    original = ensure(one)
    assert ensure(one) == original and len(jetson.builds) == 1
    replacement = ensure(two)
    assert replacement != original
    assert ensure(one, tensorrt_precision="fp32") not in (replacement, original)
    jetson.board["board_serial_sha256"] = "c"*64
    assert ensure(one) != original
    jetson.board["board_serial_sha256"] = "b"*64
    (replacement/"model.plan").write_bytes(b"corrupt")
    jetson.fail = True
    with pytest.raises(ValueError, match="simulated parser failure"):
        ensure(two)
    assert ensure(one) == original and (replacement/"model.plan").read_bytes() == b"corrupt"
    jetson.fail = False
    assert ensure(two) == replacement and list(replacement.parent.glob("invalid-*/model.plan"))
    assert len(jetson.builds) == 6

    # Enter the real TensorRT loader up to the native ABI boundary. The test
    # has no GPU; the adapter stub deliberately stops before deserialization.
    library = tmp_path/"adapter.so"
    library.write_bytes(b"test")
    monkeypatch.setenv("BIRDCAM_TRT_LIBRARY", str(library))
    monkeypatch.setenv("BIRDCAM_TRT_PLANS", str(plans))
    def unavailable(lib, version):
        assert lib == library and version == 8201
        raise RuntimeError("reached adapter")
    monkeypatch.setattr(trt82, "_library", unavailable)
    with pytest.raises(RuntimeError, match="reached adapter"):
        trt82.TensorRTSession(one, trt_build=settings)
    assert len(jetson.builds) == 6


def test_precompile_cache_only_startup_and_upgrade_from_one_volume(tmp_path, jetson, monkeypatch):
    monkeypatch.setattr(jetson_board, "board_identity", lambda: jetson.board)
    package_dir = package(tmp_path, "classifier", "1")
    graph = package_dir / "model.onnx"
    plans = tmp_path / "old_volume" / "plans"
    args = SimpleNamespace(package=package_dir, fixtures=package_dir, cache=plans, output=None, trtexec=None,
                           precision="fp16", workspace_mib=256, logit_atol=.1, box_atol=2, score_atol=.01)
    cached = {"tensorrt_build_on_load": False}
    def lookup(root, **changes):
        return trt_build.resolve_plan(graph, sha256(graph), root, jetson.board, dict(cached, **changes))

    with pytest.raises(ValueError, match="precompile"):
        lookup(plans)
    assert not plans.exists()
    built = trt_build.precompile(args)
    assert not built["cache_hit"] and built["engine_build_ms"] >= 0
    assert trt_build.precompile(args)["cache_hit"]
    folder = Path(built["qualified_folder"])
    assert lookup(plans) == (folder, None)
    monkeypatch.setenv("BIRDCAM_TRT_LEGACY_PLANS", str(plans))
    assert lookup(tmp_path / "new_volume") == (folder, None)
    legacy = plans / sha256(graph)
    folder.rename(legacy)
    assert lookup(plans) == (legacy, None)
    for mismatch in ({"tensorrt_precision": "fp32"}, {"tensorrt_workspace_mib": 128}):
        with pytest.raises(ValueError, match="precompile"):
            lookup(plans, **mismatch)
    assert len(jetson.builds) == 1


@pytest.mark.skipif(os.name != "posix", reason="the Linux Jetson builder uses flock")
def test_simultaneous_requests_publish_one_verified_plan(tmp_path, jetson):
    graph = package(tmp_path, "classifier", "1") / "model.onnx"
    settings = {"tensorrt_precision": "fp16", "tensorrt_workspace_mib": 256}
    started, finish = threading.Event(), threading.Event()
    def building():
        started.set()
        assert finish.wait(3)
    jetson.before_build = building
    def ensure():
        return trt_build.ensure_plan(graph, sha256(graph), tmp_path / "plans", jetson.board, settings)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(ensure)
        assert started.wait(3)
        second = pool.submit(ensure)
        finish.set()
        assert first.result(timeout=4) == second.result(timeout=4)
    assert jetson.builds == [("classifier", "1", True)]


def test_model_manager_builds_after_unload_and_recovers(tmp_path, monkeypatch, jetson):
    cfg = config(tmp_path)
    cfg["runtime"].update(device="tensorrt", tensorrt_build_on_load=True)
    cfg["deployment"]["activation_mode"] = "unload_first"
    for role in ("detector", "classifier"):
        cfg[role]["model_package"] = package(tmp_path/"initial", role, "1")

    def load(path, device, *, trt_build):
        from birdcam.trt_build import ensure_plan
        assert device == "tensorrt" and trt_build["tensorrt_precision"] == "fp16"
        manifest = validate_package(path)
        graph = path/manifest["model_file"]
        folder = ensure_plan(graph, sha256(graph), tmp_path/"plans", jetson.board, trt_build)
        return SimpleNamespace(manifest=manifest, smoke_test=lambda: None, folder=folder)

    monkeypatch.setattr(deployment, "load_backend", load)
    store, manager = pipeline(cfg)
    old = manager.state["bindings"].copy()
    remote = Registry([package(tmp_path/"remote","classifier","2")])
    # The upload thread can inspect the unchanged detector while the
    # provisioning thread holds the inference lock for the entire build.
    def building():
        beats = []
        worker = threading.Thread(target=lambda: beats.append(manager.heartbeat()))
        worker.start()
        worker.join(2)
        assert not worker.is_alive() and beats[0]["detector_id"] == "detector"
        assert "classifier_id" not in beats[0]
    jetson.before_build = building
    jetson.fail = True
    manager.poll(remote, threading.Event())
    assert remote.reports[-1]["status"] == "rolled_back" and manager.state["bindings"] == old
    jetson.fail = False
    remote.target["revision"] = 2
    manager.poll(remote, threading.Event())
    assert remote.reports[-1]["status"] == "active" and manager.actual()["classifier"] == "classifier@2"
    builds = list(jetson.builds)
    _, restored = pipeline(cfg)
    assert restored.actual()["classifier"] == "classifier@2" and jetson.builds == builds

    newer = Registry([package(tmp_path/"remote","classifier","3")])
    newer.target["revision"] = 3
    jetson.before_build = lambda: newer.target.update(revision=4)
    manager.poll(newer, threading.Event())
    assert manager.actual()["classifier"] == "classifier@2" and store.load_state("test-edge")["status"] == "pending"
    jetson.before_build = lambda: None
    manager.poll(newer, threading.Event())
    assert manager.actual()["classifier"] == "classifier@3" and jetson.builds.count(("classifier", "3", True)) == 1
