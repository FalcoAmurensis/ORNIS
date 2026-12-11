"""Exercise both supplied ONNX packages on generated pixels through the offline Edge runtime."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .__main__ import run
from .config import load_config
from .storage import EdgeStore


def diagnostic(config, directory):
    cfg = load_config(config)
    roles = {"detector": "bird-detect-v0-onnx", "classifier": "birdcam-b0-onnx"}
    for role, model_id in roles.items():
        manifest = json.loads((cfg[role]["model_package"] / "manifest.json").read_text(encoding="utf-8"))
        if manifest["model_id"] != model_id or manifest["format"] != "onnx":
            raise ValueError(f"This generated-input diagnostic requires {model_id}")
    work = Path(directory).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError(f"Diagnostic output directory must be empty: {work}")
    frame = np.random.default_rng(41).integers(0, 256, size=(179, 317, 3), dtype=np.uint8)
    source = work / "noise.png"
    with source.open("xb") as file:
        Image.fromarray(frame).save(file, format="PNG")
    cfg["capture"]["source"] = str(source)
    cfg["detector"]["confidence_threshold"] = 0.000065
    cfg["observation"]["min_duration_sec"] = 0
    cfg["deployment"].update(enabled=False, cache=work / "cache")
    cfg["sync"]["enabled"] = False
    cfg["storage"].update(database=work / "observations.db", images=work / "images")

    result = run(cfg, max_frames=1)
    store = EdgeStore(**cfg["storage"])
    observations = []
    for event, jpeg in store.replay(16):
        with Image.open(jpeg) as image:
            image.load()
            if image.format != "JPEG" or image.mode != "RGB":
                raise ValueError("Invalid representative JPEG")
            width, height = image.size
        observations.append({
            "observation_id": event["observation_id"], "frame_count": event["frame_count"],
            "models": {role: event[role + "_id"] + "@" + event[role + "_version"] for role in roles},
            "inference_runtime": event["inference_runtime"], "image_path": jpeg.relative_to(work).as_posix(),
            "image_shape_hwc": [height, width, 3], "predicted_species_id": event["predicted_species_id"],
            "uncertain": event["predicted_species_id"] is None, "confidence": event["confidence"],
            "top_k_predictions": event["top_k_predictions"],
        })
    passed = result["frames"] == result["pending"] == len(observations) == 1
    report = {
        "status": "passed" if passed else "failed", "input": "generated_noise", "seed": 41,
        "diagnostic_detection_threshold": cfg["detector"]["confidence_threshold"], "runtime_device": cfg["runtime"]["device"],
        "frames": result["frames"], "pending": result["pending"], "active_models": {r: result["actual"][r] for r in roles},
        "observations": observations,
    }
    with (work / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="retain the generated input, cache, database, JPEG and report in an empty directory")
    args = parser.parse_args()
    if args.output is not None:
        report = diagnostic(args.config, args.output)
    else:
        with tempfile.TemporaryDirectory(prefix="birdcam-jetson-smoke-") as temporary:
            report = diagnostic(args.config, temporary)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
