"""Portable bird-detect-v0 head. Export on a workstation, use CPU ORT for reference."""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from bird_data.bird_detect_v0 import REVISION, SHA256, ULTRALYTICS_VERSION
from .inference import DetectorTask, _rgb
from .packages import check_name, sha256


SIZE = 640
INPUT_SHAPE = (1, 3, SIZE, SIZE)
OUTPUT_SHAPE = (1, 5, 8400)
MODEL_ID = "bird-detect-v0-onnx"
POLICY = {
    "color": "RGB", "resize": "ultralytics_letterbox", "rect": False, "interpolation": "opencv_linear",
    "padding_rgb": [114, 114, 114], "scale": 255.0, "precision": "float32", "layout": "NCHW",
}
OUTPUT = "decoded_xywh_bird_probability"
CONTRACT = {"opset": 13, "input": "images", "output": "predictions", "batch": 1}


def detector_input(rgb):
    """Match Ultralytics LetterBox(auto=False) for oriented RGB input."""
    return _detector_input(rgb, None)


def _detector_input(rgb, batch):
    """Fill the detector's private input directly, without a padded HWC copy."""
    import cv2

    height, width = _rgb(rgb).shape[:2]
    gain = min(SIZE / width, SIZE / height)
    resized_width, resized_height = round(width * gain), round(height * gain)
    if min(resized_width, resized_height) < 1:
        raise ValueError("Frame aspect ratio cannot be represented by the detector letterbox")
    left = (SIZE - resized_width) // 2
    top = (SIZE - resized_height) // 2
    if (resized_width, resized_height) != (width, height):
        rgb = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    if batch is None:
        batch = np.empty(INPUT_SHAPE, dtype=np.float32)
    if resized_width != SIZE or resized_height != SIZE:
        batch.fill(np.float32(114) / np.float32(255))
    region = batch[0, :, top:top + resized_height, left:left + resized_width]
    region[:] = rgb.transpose(2, 0, 1)
    region /= 255.0
    return batch, (height, width, gain, left, top)


def decode_predictions(raw, geometry, threshold):
    """Filter, apply class-agnostic NMS for the single bird class, and undo padding."""
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid detection threshold")
    if raw.shape != OUTPUT_SHAPE or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Unexpected detector output, expected finite FP32 [1,5,8400]")
    predictions = raw[0].T
    scores = predictions[:, 4]
    # ARM64 ORT's sigmoid can return -5.96e-8 near zero. Permit at most one
    # float32 epsilon at the probability limits, retaining strict box validation.
    epsilon = np.finfo(np.float32).eps
    if np.any((scores < -epsilon) | (scores > 1 + epsilon)) or np.any(predictions[:, 2:4] < 0):
        raise ValueError("Invalid detector probability or box size")
    scores = np.clip(scores, 0, 1)
    indices = np.flatnonzero(scores > threshold)
    if not indices.size:
        return []
    # Validate the entire head above, but only construct boxes for candidates.
    predictions = predictions[indices]
    scores = scores[indices]
    order = np.argsort(-scores, kind="stable")
    half_size = predictions[:, 2:4] / 2
    corners = np.concatenate((predictions[:, :2] - half_size, predictions[:, :2] + half_size), axis=1)
    area = predictions[:, 2] * predictions[:, 3]
    kept = []
    # Compare in letterbox coordinates, exactly before clipping to the source frame.
    while order.size and len(kept) < 300:
        best = order[0]
        kept.append(best)
        rest = order[1:]
        overlap = np.maximum(0, np.minimum(corners[best, 2:], corners[rest, 2:])
                             - np.maximum(corners[best, :2], corners[rest, :2]))
        intersection = overlap[:, 0] * overlap[:, 1]
        union = area[best] + area[rest] - intersection
        order = rest[intersection <= 0.70 * union]
    height, width, gain, left, top = geometry
    xyxy = corners[kept]
    xyxy -= np.array([left, top, left, top], dtype=np.float32)
    xyxy /= gain
    np.clip(xyxy, 0, [width, height, width, height], out=xyxy)
    return [(tuple(box.tolist()), float(scores[i])) for i, box in zip(kept, xyxy)
            if box[2] > box[0] and box[3] > box[1]]


class OnnxDetector(DetectorTask):
    def __init__(self, package, manifest, device, labels, trt_build=None):
        from .onnx_runtime import GraphSession

        if manifest["schema_version"] == 1:
            inp = {"name": CONTRACT["input"], "shape": list(INPUT_SHAPE)}
            out = {"name": CONTRACT["output"], "shape": list(OUTPUT_SHAPE)}
        else:
            inp, out = manifest["input_spec"], manifest["output_spec"]
        contract = {**CONTRACT, "input": inp["name"], "output": out["name"]}
        if ((manifest["schema_version"] == 1 and manifest["architecture"] != "ultralytics.yolo11n")
                or manifest["preprocessing"] != POLICY or tuple(inp["shape"]) != INPUT_SHAPE or tuple(out["shape"]) != OUTPUT_SHAPE
                or manifest["input_resolution"] != [SIZE, SIZE] or manifest.get("output") != OUTPUT
                or manifest.get("onnx") != contract or manifest.get("nms_iou") != 0.70
                or [row["species_id"] for row in labels] != ["group:bird"]):
            raise ValueError("Unsupported ONNX detector contract")
        super().__init__(manifest)
        self.session = GraphSession(package / manifest["model_file"], device,
                                    inp["name"], inp["shape"], out["name"], out["shape"],
                                    trt_build=trt_build)
        self.runtime_provenance = self.session.get_runtime_info()


def _write_fixtures(directory, batch, reference, graph):
    """Publish the graph input and original FP32 result for a board-side comparison."""
    destination = Path(directory)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "fixtures"
        stage.mkdir()
        input_file, result_file = stage / "input-0.f32", stage / "predictions-0.f32"
        batch.astype("<f4", copy=False).tofile(input_file)
        reference.astype("<f4", copy=False).tofile(result_file)
        info = {
            "schema_version": 1, "model_sha256": sha256(graph), "reference_sha256": SHA256,
            "input_name": "images", "output_name": "predictions",
            "input_shape": list(INPUT_SHAPE), "output_shape": list(OUTPUT_SHAPE), "dtype": "float32-le",
            "cases": [{"input": input_file.name, "logits": result_file.name,
                       "input_sha256": sha256(input_file), "logits_sha256": sha256(result_file)}],
        }
        (stage / "parity.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
        if destination.exists():
            if (not destination.is_dir() or {p.name for p in destination.iterdir()} != {p.name for p in stage.iterdir()}
                    or any(not (destination / p.name).is_file() or sha256(destination / p.name) != sha256(p)
                           for p in stage.iterdir())):
                raise ValueError(f"Different verification fixtures already exist at {destination}")
        else:
            stage.rename(destination)


def export_detector(output, repository, fixtures=None, *, version="0.1.0"):
    import onnx
    import torch
    from PIL import Image
    from bird_data.bird_detect_v0 import load_model
    from .export import _export
    from .onnx_runtime import check_binding, open_cpu_session

    version = check_name(version)
    weights = Path(repository) / "workspace/models/bird_detect_v0.pt"
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as cleanup:
        original_threads = torch.get_num_threads()
        cleanup.callback(torch.set_num_threads, original_threads)
        torch.set_num_threads(min(original_threads, 4))
        work = Path(temporary)
        original_open = Image.open
        try:
            wrapper = load_model(weights, Path(tempfile.gettempdir()) / "birdcam-ultralytics")
        finally:
            if getattr(Image.open, "__module__", None) == "ultralytics.utils.patches":
                Image.open = original_open
        from ultralytics.nn.modules import C2f, Detect
        from ultralytics.data.augment import LetterBox

        network = wrapper.model.cpu().float().eval()
        head = network.model[-1]
        if type(head) is not Detect or head.nc != 1 or head.end2end or head.xyxy:
            raise ValueError("Unexpected bird-detect-v0 head")
        frame = np.random.default_rng(41).integers(0, 256, size=(179, 317, 3), dtype=np.uint8)
        batch, geometry = detector_input(frame)
        canonical = LetterBox(new_shape=(SIZE, SIZE), auto=False)(image=frame)
        np.testing.assert_array_equal((batch[0].transpose(1, 2, 0) * 255).round().astype(np.uint8), canonical)
        image_tensor = torch.from_numpy(batch)
        graph = work / "model.onnx"
        with torch.no_grad():
            reference = network(image_tensor)[0].cpu().numpy()
            if reference.shape != OUTPUT_SHAPE:
                raise ValueError("Unexpected raw detector head shape")
            # Pin static anchors and use the same ONNX-friendly C2f split strategy as Ultralytics.
            head.export, head.format, head.dynamic = True, "onnx", False
            for module in network.modules():
                if isinstance(module, C2f):
                    module.forward = module.forward_split
            torch.onnx.export(network, image_tensor, graph, opset_version=13, dynamo=False,
                              input_names=["images"], output_names=["predictions"])
        model = onnx.load(str(graph), load_external_data=False)
        onnx.checker.check_model(model)
        if ([(op.domain, op.version) for op in model.opset_import] != [("", 13)]
                or any(node.domain or node.op_type == "NonMaxSuppression" for node in model.graph.node)
                or any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer)):
            raise ValueError("Expected one standalone opset-13 head without embedded NMS or plugins")
        session = open_cpu_session(graph, "cpu")
        (input_binding,), (output_binding,) = session.get_inputs(), session.get_outputs()
        check_binding(input_binding, "images", list(INPUT_SHAPE))
        check_binding(output_binding, "predictions", list(OUTPUT_SHAPE))
        (actual,) = session.run(["predictions"], {"images": batch})
        np.testing.assert_allclose(actual[:, :4], reference[:, :4], rtol=1e-4, atol=0.003)
        np.testing.assert_allclose(actual[:, 4], reference[:, 4], rtol=1e-4, atol=1e-5)
        candidate = _export(output, {
            "role": "detector", "model_id": MODEL_ID, "version": version,
            "backend": "onnxruntime", "architecture": "ultralytics.yolo11n", "format": "onnx",
            "input_resolution": [SIZE, SIZE], "preprocessing": POLICY, "output": OUTPUT, "onnx": CONTRACT,
            "confidence_threshold": 0.50, "crop_margin": 0.20, "nms_iou": 0.70,
            "source": {"model": "synthet/bird-detect-v0", "revision": REVISION,
                       "weights_sha256": SHA256, "ultralytics_version": ULTRALYTICS_VERSION},
        }, graph, [{"index": 0, "species_id": "group:bird", "name": "Bird"}], model_filename="model.onnx")
        if fixtures is not None:
            _write_fixtures(fixtures, batch, reference, graph)
        error = np.abs(actual - reference)
        return candidate, {
            "box_max_abs_error_pixels": float(error[:, :4].max()),
            "score_max_abs_error": float(error[:, 4].max()),
            "synthetic_hits_at_0.5": len(decode_predictions(actual, geometry, 0.5)),
            "opset": 13, "output_shape": list(actual.shape), "graph_sha256": sha256(graph),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--version", default="0.1.0", help="package version for this immutable graph")
    parser.add_argument("--fixtures", type=Path, help="write immutable generated input and FP32 reference tensors")
    args = parser.parse_args()
    package, report = export_detector(args.output, args.repository, args.fixtures, version=args.version)
    print(package)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
