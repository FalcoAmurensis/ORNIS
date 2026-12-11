import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from Edge.tools import jetson_board as board


def bundle(root):
    package = root / "package"
    package.mkdir()
    graph = package / "model.onnx"
    graph.write_bytes(b"test-only-placeholder")
    labels = package / "labels.json"
    labels.write_text('[{"index":0},{"index":1}]')
    fixtures = root / "fixtures"
    fixtures.mkdir()
    (fixtures / "input.f32").write_bytes(struct.pack("<3f", -1, 0, 1))
    (fixtures / "output.f32").write_bytes(struct.pack("<2f", .5, .2))
    reference = hashlib.sha256(b"fixture-reference").hexdigest()
    manifest = {"format": "onnx", "role": "classifier", "model_id": "test", "version": "1",
                "input_resolution": [1, 1], "model_file": graph.name, "labels_file": labels.name,
                "source": {"torchscript_sha256": reference},
                "onnx": {"opset": 13, "batch": 1, "input": "rgb", "output": "logits"},
                "files": {path.name: board.digest(path) for path in (graph, labels)}}
    (package / "manifest.json").write_text(json.dumps(manifest))
    checks = {"schema_version": 1, "model_sha256": board.digest(graph), "reference_sha256": reference,
              "input_name": "rgb", "output_name": "logits", "input_shape": [1, 3, 1, 1], "output_shape": [1, 2],
              "dtype": "float32-le", "cases": [{"input": "input.f32", "logits": "output.f32",
                  "input_sha256": board.digest(fixtures / "input.f32"), "logits_sha256": board.digest(fixtures / "output.f32")}]}
    (fixtures / "parity.json").write_text(json.dumps(checks))
    return package, fixtures


def test_board_identification_and_fixture_integrity(tmp_path):
    assert board.board_family("Jetson Nano Developer Kit", ["nvidia,tegra210"]) == "Jetson Nano"
    assert board.board_family("Carrier", ["nvidia,p3310-1000", "nvidia,tegra186"]) == "Jetson TX2"
    assert board.board_family("Jetson Orin Nano", ["nvidia,tegra234"]) is None
    assert board.board_family("Jetson TX1", ["nvidia,tegra210"]) is None
    package, fixtures = bundle(tmp_path)
    board.load_bundle(package, fixtures)
    (fixtures / "input.f32").write_bytes(b"x" * 12)
    with pytest.raises(ValueError, match="reference tensor"):
        board.load_bundle(package, fixtures)


def test_container_identity_reads_host_dts_and_separate_dpkg_inventory(tmp_path, monkeypatch):
    dt = tmp_path / "device-tree"
    dt.mkdir()
    (dt / "model").write_bytes(b"Jetson Nano Developer Kit\0")
    (dt / "compatible").write_bytes(b"nvidia,tegra210\0")
    (dt / "serial-number").write_bytes(b"serial-for-test\0")
    release = tmp_path / "nv_tegra_release"
    release.write_text("# R32 (release), REVISION: 7.6\n")
    admindir = tmp_path / "dpkg"
    monkeypatch.setenv("BIRDCAM_L4T_RELEASE_FILE", str(release))
    monkeypatch.setenv("BIRDCAM_DEVICE_TREE", str(dt))
    monkeypatch.setenv("BIRDCAM_HOST_DPKG_DIR", str(admindir))

    def host_query(args):
        assert args[:-1] == ["dpkg-query", "--admindir=" + str(admindir), "-W",
                             "-f=${db:Status-Status}|${Version}"]
        return "config-files|8.2.1-1" if args[-1] == "libnvonnxparsers8" else "installed|8.2.1-1"

    monkeypatch.setattr(board, "command", host_query)
    identity = board.board_identity()
    assert identity["family"] == "Jetson Nano" and identity["l4t_release"].endswith("7.6")
    assert identity["board_serial_sha256"] == hashlib.sha256(b"serial-for-test").hexdigest()
    assert identity["packages"]["libnvinfer8"] == "8.2.1-1"
    assert identity["packages"]["libnvonnxparsers8"] is None


def test_qualification_lifecycle_with_simulated_trtexec(tmp_path, monkeypatch):
    package, fixtures = bundle(tmp_path)
    args = SimpleNamespace(package=package, fixtures=fixtures, output=tmp_path/"good", precision="fp16",
                           workspace_mib=256, trtexec="trtexec", logit_atol=.1, box_atol=2, score_atol=.01)
    results = [.5, .2]
    def simulated_tool(argv, log):
        opts = dict(arg.split("=", 1) for arg in argv if "=" in arg)
        if "--buildOnly" in argv:
            assert "--fp16" in argv
            Path(opts["--saveEngine"]).write_bytes(b"simulated engine")
        elif "--exportOutput" in opts:
            assert opts["--loadInputs"] == "rgb:" + str((fixtures / "input.f32").resolve())
            Path(opts["--exportOutput"]).write_text(json.dumps([{"name": "logits", "dimensions": "1x2", "values": results}]))
        else:
            Path(opts["--exportTimes"]).write_text('[{"computeMs":3,"latencyMs":4}]')
    monkeypatch.setattr(board, "run_tool", simulated_tool)
    info = {"machine": "x86_64", "family": "Jetson Nano", "l4t_release": "# R32 (release), REVISION: 7.6",
            "packages": {"libnvinfer8": "8.2.1-1"}}
    monkeypatch.setattr(board, "inspect_board", lambda: info)
    with pytest.raises(ValueError, match="target Nano"):
        board.qualify(args)
    assert not args.output.exists()
    info["machine"] = "aarch64"
    with pytest.raises(ValueError, match="libnvinfer-plugin8"):
        board.qualify(args)
    info["packages"]["libnvinfer-plugin8"] = info["packages"]["libnvinfer8"]
    report = board.qualify(args)
    assert report["status"] == "passed" and report["engine_sha256"] == board.digest(args.output / "model.plan")
    assert report["engine_timing_ms"]["computeMs"]["p95"] == 3
    with pytest.raises(FileExistsError):
        board.qualify(args)
    args.output = tmp_path / "bad"
    results.reverse()
    with pytest.raises(ValueError, match="parity"):
        board.qualify(args)
    assert json.loads((args.output / "report.json").read_text())["status"] == "failed"
    assert not (args.output / "model.plan").exists()
    assert (tmp_path / "good" / "model.plan").is_file()


def test_detector_parity_uses_pixels_and_scores_separately():
    args = SimpleNamespace(box_atol=1.0, score_atol=.01)
    reference = [1, 2, 3, 4, .8]
    assert board.compare_output("detector", [1.5,2,3,4,.802], reference, [1,5,1], args)["passed"]
    assert not board.compare_output("detector", [1,2,3,4,.82], reference, [1,5,1], args)["passed"]
    with pytest.raises(ValueError, match="finite"):
        board.compare_output("detector", [1,2,3,4,float("nan")], reference, [1,5,1], args)
