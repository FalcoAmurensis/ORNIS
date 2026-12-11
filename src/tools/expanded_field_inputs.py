"""Make held-out bird-detect-v0 crops from source photos for post-selection evaluation."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from load_bird_detect_v0 import SHA256, load_detector
from PIL import Image, ImageOps
from train_baseline import PREPROCESS, ROOT, classification_tensor
from verify_b0 import BOXES, LOCK

from bird_data.bird_detect_v0 import expanded_box, infer_boxes


@torch.inference_mode()
def field_crops(rows, image_root, out_dir):
    """Return detected uint8 model inputs in test order, their rows, and detector coverage."""
    root = Path(image_root).resolve()
    fixed = (ROOT / BOXES).read_bytes()
    if (
        hashlib.sha256(fixed).hexdigest()
        != json.loads(LOCK.read_bytes())["sha256"][BOXES.as_posix()]
    ):
        raise ValueError("Frozen B0 deployment detector predictions changed")
    legacy = {r["photo_id"]: r for r in json.loads(fixed)}
    boxes = {}
    pixels, detected, receipts = [], [], []
    frozen_count = 0
    model = None

    def load_original(r):
        path = (root / r["source_relative_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Field image outside source root: {path}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["source_sha256"]:
            raise ValueError(f"Field source checksum mismatch: {path}")
        with Image.open(io.BytesIO(raw)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    mm, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0, len(rows), 8):
                batch = rows[start : start + 8]
                images = list(pool.map(load_original, batch))
                todo = []
                for i, r in enumerate(batch):
                    pid = r["photo_id"]
                    if r["split"] != "test" or pid in boxes:
                        raise ValueError(f"Expected a unique held-out image: {pid}")
                    if pid in legacy:
                        b = legacy[pid]
                        if (
                            b["sha256"] != r["source_sha256"]
                            or b["true_label"] != r["training_label"]
                            or b["group_id"] != r["group_id"]
                        ):
                            raise ValueError(f"Frozen test identity differs: {pid}")
                        boxes[pid] = b["v0_boxes"]
                        frozen_count += 1
                    else:
                        todo.append(i)
                if todo:
                    if model is None:
                        model = load_detector()
                    device = "0" if torch.cuda.is_available() else "cpu"
                    hits = infer_boxes(model, [images[i] for i in todo], device)
                    boxes.update(
                        (batch[i]["photo_id"], h)
                        for i, h in zip(todo, hits, strict=True)
                    )
                for r, im in zip(batch, images, strict=True):
                    hits = boxes[r["photo_id"]]
                    crop = None
                    if hits:
                        crop = expanded_box(hits[0]["xyxy"], im.size)
                        pixels.append(classification_tensor(im.crop(crop), PREPROCESS))
                        detected.append(r)
                    receipts.append(
                        {
                            "photo_id": r["photo_id"],
                            "source_sha256": r["source_sha256"],
                            "boxes": hits,
                            "crop_xyxy": crop,
                        }
                    )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = mm
        torch.backends.cudnn.allow_tf32 = cudnn
    out = Path(out_dir) / "field-boxes.json"
    tmp = out.with_suffix(".new")
    tmp.write_text(json.dumps(receipts, separators=(",", ":")), encoding="utf8")
    tmp.replace(out)
    report = {
        "total": len(rows),
        "detected": len(pixels),
        "misses": len(rows) - len(pixels),
        "frozen_legacy_boxes": frozen_count,
        "new_inferences": len(rows) - frozen_count,
        "detector": "bird-detect-v0",
        "weights_sha256": SHA256,
        "threshold": 0.5,
        "crop_margin": 0.2,
        "boxes_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    tensor = (
        torch.stack(pixels)
        if pixels
        else torch.empty(
            (0, 3, PREPROCESS["size"], PREPROCESS["size"]), dtype=torch.uint8
        )
    )
    return tensor, detected, report
