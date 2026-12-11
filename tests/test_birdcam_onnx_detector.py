import os
from pathlib import Path

import numpy as np
import pytest

from birdcam.onnx_detector import OUTPUT_SHAPE, decode_predictions, detector_input


def candidate_head():
    # Two overlapping birds, one separate box, one below threshold in the padding.
    result = np.zeros(OUTPUT_SHAPE, dtype=np.float32)
    result[0, :, :4] = np.array([
        [100, 240, 100, 80, .95], [101, 241, 100, 80, .80],
        [610, 400, 100, 100, .75], [200, 10, 5, 5, .5],
    ], dtype=np.float32).T
    return result


def test_onnx_detector_decodes_single_class_overlapping_boxes_and_clips():
    shape = (100, 200, 3.2, 0, 160)
    hits = decode_predictions(candidate_head(), shape, 0.5)
    np.testing.assert_allclose(hits[0][0], (15.625, 12.5, 46.875, 37.5))
    np.testing.assert_allclose(hits[1][0], (175, 59.375, 200, 90.625))
    np.testing.assert_allclose([h[1] for h in hits], [.95, .75])
    assert decode_predictions(candidate_head(), shape, 1) == []
    malformed = candidate_head()
    malformed[0, 4, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        decode_predictions(malformed, shape, 0.5)


def test_arm64_sigmoid_roundoff_and_invalid_probabilities():
    raw = candidate_head()
    raw[0, 4, 0] = np.nextafter(np.float32(1), np.float32(np.inf))
    raw[0, 4, 1] = -5.960464477539063e-8  # ARM64 ORT 1.16.3 on this detector's smoke input.
    geometry = (100, 200, 3.2, 0, 160)
    assert [p for _, p in decode_predictions(raw, geometry, 0.5)] == [1, 0.75]
    assert decode_predictions(raw, geometry, 1) == []
    for channel, value in ((4, -1e-6), (4, 1.000001), (2, -.01)):
        malformed = raw.copy()
        malformed[0, channel, 0] = value
        with pytest.raises(ValueError, match="probability or box size"):
            decode_predictions(malformed, geometry, 0.5)


def test_letterbox_stays_rgb_with_asymmetric_padding():
    pytest.importorskip("cv2")
    frame = np.full((112, 201, 3), [200, 50, 25], dtype=np.uint8)
    batch, (height, width, gain, left, top) = detector_input(frame)
    assert (height, width, left, top) == (112, 201, 0, 141)
    assert gain == pytest.approx(640 / 201)
    assert batch.shape == (1, 3, 640, 640) and batch.flags.c_contiguous
    np.testing.assert_allclose(batch[0, :, 0, 0], np.array([114] * 3) / 255)
    np.testing.assert_allclose(batch[0, :, 141, 100], frame[0, 0] / 255)
    np.testing.assert_allclose(batch[0, :, -142, 100], np.array([114] * 3) / 255)


@pytest.mark.skipif(os.environ.get("BIRDCAM_ONNX_DETECTOR_TEST") != "1", reason="requires pinned YOLO and ONNX exporter")
def test_real_export_and_ultralytics_postprocessing(tmp_path):
    # Ultralytics CPU predict hides CUDA devices process-wide. Run the CPU
    # reference in its own process so subsequent GPU tests see the real driver.
    from multiprocessing import get_context

    process = get_context("spawn").Process(target=_check_export_against_cpu_reference, args=(tmp_path,))
    process.start()
    process.join()
    assert process.exitcode == 0, "CPU ONNX export/reference comparison failed"


def _check_export_against_cpu_reference(tmp_path):
    import torch
    from PIL import Image
    from bird_data.bird_detect_v0 import load_model
    from birdcam.inference import load_backend
    from birdcam.onnx_detector import export_detector
    from birdcam.packages import pack_package, unpack_package

    root = Path(__file__).resolve().parents[1]
    package, report = export_detector(tmp_path / "models", root, tmp_path / "checks")
    assert report["opset"] == 13 and report["output_shape"] == list(OUTPUT_SHAPE)
    archive = tmp_path / "detector.zip"
    pack_package(package, archive)
    unpack_package(archive, tmp_path / "cache")
    backend = load_backend(tmp_path / "cache", "cpu")
    backend.smoke_test()
    from ultralytics.utils import ops
    from ultralytics.utils.nms import non_max_suppression

    frame = np.random.default_rng(41).integers(0, 256, size=(179, 317, 3), dtype=np.uint8)
    batch, geometry = detector_input(frame)
    raw = backend.session.run(["predictions"], {"images": batch})[0]
    diagnostic_threshold = float(raw[0, 4].max()) * .5
    model = load_model(root / "workspace/models/bird_detect_v0.pt", tmp_path / "ultralytics")
    for threshold in (0.5, diagnostic_threshold):
        (prediction,) = model.predict([Image.fromarray(frame)], imgsz=640, rect=False, conf=threshold,
                                      iou=0.70, half=False, device="cpu", verbose=False)
        rows = prediction.boxes.data.cpu().numpy()
        expected = rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
        hits = backend.detect(frame, threshold)
        assert len(hits) == len(expected)
        if threshold == diagnostic_threshold:
            assert hits, "diagnostic comparison must exercise actual coordinate recovery"
        if hits:
            np.testing.assert_allclose([h[0] for h in hits], expected[:, :4], atol=.05, rtol=.0002)
            np.testing.assert_allclose([h[1] for h in hits], expected[:, 4], atol=1e-5, rtol=.0002)
        print(f"threshold={threshold:.8g}, host_hits={len(hits)}")
    boxes = non_max_suppression(torch.from_numpy(candidate_head()), .5, .70, nc=1)[0]
    boxes[:, :4] = ops.scale_boxes((640, 640), boxes[:, :4], frame.shape[:2])
    hits = decode_predictions(candidate_head(), geometry, .5)
    np.testing.assert_allclose([h[0] for h in hits], boxes[:, :4].numpy(), atol=1e-4)
    np.testing.assert_allclose([h[1] for h in hits], boxes[:, 4].numpy(), atol=1e-6)


@pytest.mark.skipif(os.environ.get("BIRDCAM_ONNX_PAIR_TEST") != "1", reason="requires both exported ONNX packages")
def test_real_onnx_pair_stores_one_diagnostic_event(tmp_path):
    import json
    from birdcam.edge.jetson_smoke import diagnostic

    root = Path(__file__).resolve().parents[1]
    config = root / "Edge/configs/jetson.toml"
    report = diagnostic(config, tmp_path)
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == report
    assert report["status"] == "passed" and report["frames"] == report["pending"] == 1
    (event,) = report["observations"]
    assert event["frame_count"] == 1
    assert event["models"] == report["active_models"] == {"detector": "bird-detect-v0-onnx@0.1.0", "classifier": "birdcam-b0-onnx@1.0.0"}
    assert event["inference_runtime"] == {role: {"executor": "onnxruntime", "provider": "CPUExecutionProvider"}
                                          for role in ("detector", "classifier")}
    predictions = event["top_k_predictions"]
    assert len(predictions) == 3
    assert all(p["species_id"].startswith("birdcam:") and 0 <= p["confidence"] <= 1 for p in predictions)
    assert event["confidence"] == predictions[0]["confidence"]
    assert event["uncertain"] and event["predicted_species_id"] is None
    assert (tmp_path / event["image_path"]).is_file()
    height, width, channels = event["image_shape_hwc"]
    assert 0 < width <= 317 and 0 < height < 179 and channels == 3
    with pytest.raises(ValueError, match="must be empty"):
        diagnostic(config, tmp_path)
