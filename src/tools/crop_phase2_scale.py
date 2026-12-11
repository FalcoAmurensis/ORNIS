"""Run the frozen three-detector crop policy on the new Phase 2 training sources."""

import argparse
import gc
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from audit_detector_crop import COCO, DETECTOR_SHA, SCORE
from experiment_bird_detect_v0 import predict_boxes
from filelock import FileLock
from load_bird_detect_v0 import SHA256, load_detector
from materialize_bird_crops import PRIMARY, RECOVERY
from PIL import Image, ImageOps
from recover_bird_boxes import WEIGHT_SHA, WEIGHTS
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import pil_to_tensor

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "bird_baseline/v2-object-centric/phase2-scale"
YOLO = "bird_detect_v0"


def read_image(row, image_root=ROOT):
    path = (image_root / row["relative_path"]).resolve()
    if not path.is_relative_to(image_root):
        raise ValueError(f"Image outside source root: {path}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed source {row['photo_id']}")
    with Image.open(io.BytesIO(raw)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load(name):
    if name == YOLO:
        return load_detector()
    if name == PRIMARY:
        factory, package, sha = ssdlite320_mobilenet_v3_large, COCO, DETECTOR_SHA
    else:
        factory, package, sha = fasterrcnn_resnet50_fpn_v2, WEIGHTS, WEIGHT_SHA
    path = PROJECT / "workspace/torch-cache/checkpoints" / Path(package.url).name
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected detector weights at {path}")
    model = factory(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().cuda()


def predict(name, model, images):
    if name == YOLO:
        return list(predict_boxes(model, images))
    bird = (COCO if name == PRIMARY else WEIGHTS).meta["categories"].index("bird")
    inputs = [
        pil_to_tensor(im).to("cuda", dtype=torch.float32, non_blocking=True).div_(255)
        for im in images
    ]
    outputs = model(inputs)
    # One transfer per batch avoids synchronizing the GPU for every filter and
    # photo. COCO categorical indices are exactly representable in float32.
    packed = [
        torch.cat((o["scores"][:, None], o["labels"][:, None], o["boxes"]), dim=1)
        for o in outputs
    ]
    cpu = torch.cat(packed).cpu().split([len(member) for member in packed])
    results = []
    for image, output in zip(images, cpu, strict=True):
        keep = (output[:, 1] == bird) & (output[:, 0] >= SCORE)
        hits = []
        for score, _, x0, y0, x1, y1 in output[keep].tolist():
            if not (
                0 <= x0 < x1 <= image.width + 0.001
                and 0 <= y0 < y1 <= image.height + 0.001
            ):
                raise ValueError("Invalid detector bounds")
            hits.append(
                {
                    "score": score,
                    "xyxy": [x0, y0, min(image.width, x1), min(image.height, y1)],
                }
            )
        results.append(sorted(hits, key=lambda hit: -hit["score"]))
    return results


def read_cache(path, *, repair_tail=False):
    if not path.exists():
        return {}
    records = []
    with path.open("rb+" if repair_tail else "rb") as stream:
        while line := stream.readline():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if not repair_tail or line.endswith(b"\n"):
                    raise
                stream.truncate(stream.tell() - len(line))
                break
            records.append(record)
            if repair_tail and not line.endswith(b"\n"):
                stream.write(b"\n")
    indexed = {r["photo_id"]: r for r in records}
    if len(records) != len(indexed):
        raise ValueError(f"Duplicate cache records {path}")
    return indexed


def record_run(name, path, previous, batch_size, source_digest, *, has_pending):
    policy = {
        "name": name,
        "weights_sha256": {PRIMARY: DETECTOR_SHA, RECOVERY: WEIGHT_SHA, YOLO: SHA256}[
            name
        ],
        "source_selection_sha256": source_digest,
        "score_threshold": SCORE,
        "cudnn_tf32": name != YOLO,
        "matmul_tf32": name == RECOVERY,
        "precision": "float32",
        "torch": str(torch.__version__),
        "image_orientation": "exif_rgb",
    }
    if name == YOLO:
        policy.update(imgsz=640, nms_iou=0.70, rect=False, half=False)
    descriptor = path.with_suffix(".run.json")
    if descriptor.exists():
        log = json.loads(descriptor.read_bytes())
        if log["policy"] != policy:
            raise ValueError(f"Resume policy mismatch for {name}")
        if not has_pending:
            return
    else:
        if previous:
            raise ValueError(f"Missing detector policy for existing output {path}")
        log = {"policy": policy, "runs": []}
    if has_pending:
        log["runs"].append({"first_output_index": previous, "batch_size": batch_size})
    else:
        path.touch(exist_ok=True)
    tmp = descriptor.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    tmp.replace(descriptor)


def run(name, rows, batch_size, source_digest, *, image_root=ROOT, output_root=ROOT):
    path = output_root / "detections" / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_cache(path, repair_tail=True)
    sources = {r["photo_id"]: r for r in rows}
    if any(
        sources.get(pid, {}).get("sha256") != r["sha256"] for pid, r in done.items()
    ):
        raise ValueError(f"Cache differs from selected sources at {path}")
    pending = [r for r in rows if r["photo_id"] not in done]
    pending.sort(key=lambda row: (row["width"] / row["height"], row["photo_id"]))
    record_run(
        name, path, len(done), batch_size, source_digest, has_pending=bool(pending)
    )
    if pending:
        model = load(name)
        started = time.monotonic()
        with (
            torch.inference_mode(),
            ThreadPoolExecutor(max_workers=6) as pool,
            path.open("a", encoding="utf-8") as out,
        ):
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                images = list(pool.map(lambda row: read_image(row, image_root), batch))
                for row, hits in zip(batch, predict(name, model, images), strict=True):
                    saved = {
                        "photo_id": row["photo_id"],
                        "sha256": row["sha256"],
                        "boxes": hits,
                    }
                    print(json.dumps(saved, separators=(",", ":")), file=out)
                    done[row["photo_id"]] = saved
                out.flush()
                at = start + len(batch)
                # Faster R-CNN allocates different feature map shapes across aspect
                # ratios. Return stale cached blocks before WSL has to page them.
                if (
                    name == RECOVERY
                    and at % 32 == 0
                    and torch.cuda.mem_get_info()[0] < 2 * 1024**3
                ):
                    torch.cuda.empty_cache()
                if start // 500 != at // 500 or at == len(pending):
                    print(
                        f"{name} {at}/{len(pending)} {at / (time.monotonic() - started):.1f} photos/s",
                        flush=True,
                    )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return [row for row in rows if not done[row["photo_id"]]["boxes"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-batch", type=int, default=12)
    parser.add_argument("--recovery-batch", type=int, default=2)
    parser.add_argument("--v0-batch", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    sources_path = ROOT / "selected-sources.jsonl"
    source_digest = hashlib.sha256(sources_path.read_bytes()).hexdigest()
    rows = list(read_cache(sources_path).values())
    if not rows:
        raise ValueError("Run Phase 2 source selection first")
    batches = {
        PRIMARY: args.primary_batch,
        RECOVERY: args.recovery_batch,
        YOLO: args.v0_batch,
    }
    if min(batches.values()) <= 0:
        parser.error("Batch sizes must be positive")
    for name, batch in batches.items():
        # SSDLite used torch defaults (cuDNN on, matmul off), recovery enabled
        # both, and the published bird-detect-v0 trial disabled both.
        torch.backends.cuda.matmul.allow_tf32 = name == RECOVERY
        torch.backends.cudnn.allow_tf32 = name != YOLO
        rows = run(name, rows, batch, source_digest)
    report = {
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "weight_sha256": {PRIMARY: DETECTOR_SHA, RECOVERY: WEIGHT_SHA, YOLO: SHA256},
        "score_threshold": SCORE,
        "per_side_margin": 0.20,
        "v0_nms_iou": 0.70,
        "stage_run_logs": {name: f"{name}.run.json" for name in batches},
        "cudnn_tf32": {name: name != YOLO for name in batches},
        "matmul_tf32": {name: name == RECOVERY for name in batches},
        "selected_sources_sha256": hashlib.sha256(
            (ROOT / "selected-sources.jsonl").read_bytes()
        ).hexdigest(),
        "final_misses": len(rows),
    }
    path = ROOT / "detections" / "summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"{len(rows)} final fallbacks", flush=True)


if __name__ == "__main__":
    with FileLock(str(ROOT / ".crop.lock"), timeout=0):
        main()
