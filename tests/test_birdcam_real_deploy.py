"""Opt in with BIRDCAM_REAL_DEPLOY_DEVICE=cpu (or cuda) on a machine with the B0 artifacts."""
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(os.getenv("BIRDCAM_REAL_DEPLOY_DEVICE"), "requires real detector, B0 and HTTP dependencies")
class LiveDeploymentTest(unittest.TestCase):
    def test_registered_weights_activated_and_scored_on_edge(self):
        import numpy as np
        import requests
        import torch
        import uvicorn
        from PIL import Image

        from birdcam.edge.__main__ import run
        from birdcam.edge.config import prepare_config
        from birdcam.export import export_baseline, export_mock
        from birdcam.packages import pack_package
        from birdcam.server import create_app
        from src.tools.train_baseline import classification_tensor, prepare

        repository = Path(__file__).resolve().parents[1]
        device = os.environ["BIRDCAM_REAL_DEPLOY_DEVICE"]
        token = "isolated-deployment-test"
        with tempfile.TemporaryDirectory() as temp, socket.socket() as listener:
            root = Path(temp)
            real_det, real_cls = export_baseline(root / "exports", repository)
            mock_det, mock_cls = export_mock(root / "fixtures")
            # A procedural rectangular colour gradient gives the mock detector one
            # exact box. Repeated visits have identical crops before JPEG encoding.
            crop = np.full((37, 48, 3), [185, 12, 50], dtype=np.uint8)
            crop[:, :, 1] += np.arange(48, dtype=np.uint8)
            positive = np.zeros((90, 120, 3), dtype=np.uint8)
            positive[10:47, 33:81] = crop
            replay = root / "generated"
            replay.mkdir()
            for i in range(6):
                frame = positive if i < 3 else np.zeros_like(positive)
                Image.fromarray(frame).save(replay / f"{i}.png")
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            base_url = f"http://127.0.0.1:{port}"
            app = create_app(root / "server", token)
            server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error"))
            server_thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
            server_thread.start()
            def shutdown_server():
                server.should_exit = True
                server_thread.join(10)
            try:
                expires = time.monotonic() + 10
                while not server.started and time.monotonic() < expires:
                    time.sleep(0.025)
                self.assertTrue(server.started)
                def api(method, path, **kwargs):
                    response = requests.request(method, base_url + "/api/v1" + path, timeout=30,
                                                headers={"Authorization": "Bearer " + token}, **kwargs)
                    self.assertTrue(response.ok, f"{method} {path}: {response.status_code} {response.text[:500]}")
                    return response.json()

                for package in (real_det, real_cls, mock_det):
                    stream = io.BytesIO()
                    pack_package(package, stream)
                    stream.seek(0)
                    api("POST", "/models", files={"package": ("package.zip", stream, "application/zip")})
                desired = "/devices/real-deploy-check/desired-state"
                pair = {"detector": "bird-detect-v0@0.1.0", "classifier": "birdcam-b0@1.0.0"}
                first_revision = api("PUT", desired, json=pair)["revision"]
                cfg = prepare_config({
                    "device": {"id": "real-deploy-check"},
                    "capture": {"source": str(replay), "eof": "loop", "sample_fps": 8},
                    "observation": {"min_duration_sec": 0, "lost_timeout_sec": 0.2},
                    "detector": {"model_package": mock_det},
                    "classifier": {"model_package": mock_cls, "confidence_threshold": 0, "top_k": 5},
                    "sync": {"server_url": base_url, "retry_interval_sec": 0.1, "heartbeat_interval_sec": 0.2},
                    "deployment": {"poll_interval_sec": 0.1,
                                   "activation_mode": os.getenv("BIRDCAM_TEST_ACTIVATION_MODE", "staged")},
                    "runtime": {"device": device},
                }, root)
                stopped = threading.Event()
                with patch.dict(os.environ, BIRDCAM_API_TOKEN=token), ThreadPoolExecutor(1) as pool:
                    edge = pool.submit(run, cfg, stop=stopped)
                    def wait_for(read, message):
                        expires = time.monotonic() + 60
                        while time.monotonic() < expires:
                            if edge.done():
                                self.fail(f"Edge exited during {message}: {edge.result()}")
                            result = read()
                            if result:
                                return result
                            time.sleep(0.1)
                        self.fail(f"Timed out during {message}: {api('GET', '/devices')}")

                    def active(revision, expected):
                        item = api("GET", "/devices")["items"][0]
                        state = item["actual_state"] or {}
                        if state.get("status") in {"failed", "rolled_back"}:
                            self.fail(f"Deployment failed: {state}")
                        return (state.get("revision") == revision and state.get("status") == "active"
                                and all(state[k] == v for k, v in expected.items())
                                and item["detector_id"] == expected["detector"].split("@")[0]
                                and item["classifier_id"] == expected["classifier"].split("@")[0])

                    try:
                        wait_for(lambda: active(first_revision, pair), "real pair activation and heartbeat")
                        # The second request changes only the detector, keeping
                        # the B0 classifier downloaded by the previous deployment.
                        mixed = {**pair, "detector": "mock-detector@1.0.0"}
                        revision = api("PUT", desired, json=mixed)["revision"]
                        wait_for(lambda: active(revision, mixed), "independent detector switch")
                        def mixed_records():
                            return [r for r in api("GET", "/observations")["items"]
                                    if r["classifier_id"] == "birdcam-b0" and r["detector_id"] == "mock-detector"]
                        observation = wait_for(mixed_records, "mixed event upload")[0]
                    finally:
                        stopped.set()
                    result = edge.result(timeout=30)
                self.assertGreater(result["frames"], 0)
                detail = api("GET", "/observations/" + observation["observation_id"])
                self.assertEqual((detail["detector_version"], detail["classifier_version"]), ("1.0.0", "1.0.0"))
                original = repository / "bird_baseline/experiments/phase2/1200/test/model"
                meta = json.loads((original / "model.json").read_text(encoding="utf-8"))
                canonical = torch.jit.load(str(original / "model.torchscript.pt"), map_location=device).eval()
                pixels = classification_tensor(Image.fromarray(crop), meta["preprocessing"])
                with torch.inference_mode():
                    expected = canonical(prepare(pixels.unsqueeze(0), device)).softmax(1)[0].cpu().numpy()
                indices = np.argsort(-expected)[:5]
                top = detail["top_k_predictions"]
                ids = ["birdcam:" + meta["classes"][i]["key"] for i in indices]
                self.assertEqual(detail["predicted_species_id"], ids[0])
                self.assertEqual([row["species_id"] for row in top], ids)
                scores = [row["confidence"] for row in top]
                np.testing.assert_allclose(scores, expected[indices], rtol=2e-4, atol=1e-6)
                uploaded = requests.get(base_url + detail["image_url"], timeout=10)
                uploaded.raise_for_status()
                with Image.open(io.BytesIO(uploaded.content)) as image:
                    self.assertEqual((image.format, image.size), ("JPEG", (48, 37)))
                print(f"{device}: revisions={first_revision},{revision} frames={result['frames']} "
                      f"event_frames={detail['frame_count']} top1={ids[0]} "
                      f"max_top5_abs_error={np.max(np.abs(expected[indices] - scores)):.8g}")
            finally:
                shutdown_server()
