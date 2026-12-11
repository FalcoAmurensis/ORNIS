"""Qualification gates and a host C ABI fixture. These tests execute no TensorRT engine."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from birdcam.onnx_runtime import open_model_session
from birdcam.export import export_mock
from birdcam.inference import load_backend
from birdcam.packages import sha256
from birdcam.trt82 import current_board, validate_report


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        folder = self.root / "package"
        folder.mkdir()
        self.graph = folder / "model.onnx"
        self.graph.write_bytes(b"fixture graph")
        (folder / "manifest.json").write_text('{"files": {}}', encoding="utf-8")
        self.board = {
            "machine": "aarch64", "family": "Jetson Nano", "model": "Demo Jetson Nano",
            "compatible": ["nvidia,tegra210"], "l4t_release": "# R32 (release), REVISION: 7.6",
            "board_serial_sha256": "1" * 64,
            "packages": {"libnvinfer8": "8.2.1-1+cuda10.2", "libnvinfer-plugin8": "8.2.1-1+cuda10.2",
                         "nvidia-l4t-core": "32.7.6-1"},
        }
        self.report = {
            "status": "passed", "precision_requested": "fp16", "cases": [{"passed": True}], "board": self.board,
            "workspace_mib": 256, "thresholds": {"max_abs_logits": .1, "xywh_pixels": 2, "score": .01},
            "graph_sha256": sha256(self.graph), "manifest_sha256": sha256(folder / "manifest.json"),
            "engine_sha256": hashlib.sha256(b"fixture plan").hexdigest(),
        }

    def check(self, report, board):
        return validate_report(report, board, self.graph, sha256(self.graph))

    def test_report_is_bound_to_graph_manifest_device_and_installed_runtime(self):
        self.assertEqual(self.check(self.report, self.board), 8201)
        for key, value in (("status", "failed"), ("cases", []), ("cases", [{"passed": False}]),
                           ("graph_sha256", "a" * 64), ("manifest_sha256", "f" * 64)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.check({**self.report, key: value}, self.board)
        for key, value in (("machine", "x86_64"), ("board_serial_sha256", "0" * 64),
                           ("l4t_release", "# R32 REVISION: 7.5"), ("compatible", ["nvidia,tegra186"]),
                           ("packages", {**self.board["packages"], "libnvinfer8": "8.4.0-1"})):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.check(self.report, {**self.board, key: value})
        with patch("platform.machine", return_value="x86_64"), self.assertRaisesRegex(ValueError, "aarch64"):
            current_board()
        detector, _ = export_mock(self.root / "mock")
        with self.assertRaisesRegex(ValueError, "requires a qualified ONNX"):
            load_backend(detector, "tensorrt")

    @unittest.skipUnless(platform.system() == "Linux" and shutil.which("cc"), "Linux host C ABI test")
    def test_native_buffer_shape_error_and_release_contract(self):
        # Exercise real ctypes marshaling with a tiny, deterministic CPU test
        # library. The production TensorRT library uses the identical signatures.
        source = self.root / "fixture.c"
        source.write_text("""
#include <stdint.h>
#include <stddef.h>
#include <string.h>
static int closes = 0;
int bc_abi(void) { return 1; }
int bc_compiled_trt(void) { return 8201; }
int bc_loaded_trt(void) { return 8201; }
int bc_loaded_cuda(void) { return 10020; }
const char *bc_error(void) { return "fixture error"; }
void *bc_open(const void *p, size_t n) { return n == 12 && !memcmp(p,"fixture plan",12) ? &closes : NULL; }
int bc_binding(void *p, int input, char *name, size_t cap, int32_t *shape) {
    if (!p || cap < 8) return -1;
    strcpy(name, input ? "image" : "logits"); shape[0]=1; shape[1]=input ? 3 : 2; return 2;
}
int bc_run(void *p, const float *src, size_t n, float *dst, size_t m) {
    if (!p || n != 3 || m != 2 || src[0] < 0) return -1;
    dst[0]=src[0]+src[1]; dst[1]=src[2]; return 0;
}
void bc_close(void *p) { if (p) ++closes; }
int close_count(void) { return closes; }
""", encoding="utf-8")
        lib = self.root / "libfixture.so"
        subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(lib)], check=True)
        plans = self.root / "plans"
        qualified = plans / self.report["graph_sha256"]
        qualified.mkdir(parents=True)
        plan = qualified / "model.plan"
        plan.write_bytes(b"fixture plan")
        (qualified / "report.json").write_text(json.dumps(self.report), encoding="utf-8")
        env = {"BIRDCAM_TRT_LIBRARY": str(lib), "BIRDCAM_TRT_PLANS": str(plans)}
        with patch.dict(os.environ, env), patch("birdcam.trt82.current_board", return_value=self.board):
            session = open_model_session(self.graph, "tensorrt")
            self.addCleanup(session.close)
            session.verify_rollback(self.graph)
            self.assertEqual(session.get_inputs()[0].shape, [1, 3])
            self.assertEqual(session.get_outputs()[0].name, "logits")
            self.assertEqual(session.provenance, {"executor": "tensorrt", "requested_precision": "fp16",
                                                  "engine_sha256": self.report["engine_sha256"]})
            feed = {"image": np.array([[1, 2, 3]], dtype=np.float32)}
            out, = session.run(["logits"], feed)
            np.testing.assert_array_equal(out, [[3, 3]])
            with self.assertRaisesRegex(ValueError, "FP32"):
                session.run(["logits"], {"image": feed["image"].astype(np.float16)})
            with self.assertRaisesRegex(RuntimeError, "fixture error"):
                session.run(["logits"], {"image": -feed["image"]})
            session.close()
            session.close()
            self.assertEqual(session._lib.close_count(), 1)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                session.run(["logits"], feed)
            plan.write_bytes(b"changed plan")
            with self.assertRaisesRegex(ValueError, "rollback plan"):
                session.verify_rollback(self.graph)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                open_model_session(self.graph, "tensorrt")
