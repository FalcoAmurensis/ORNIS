"""Evaluate PlumaDINO's frozen global bird head on the locked project test photos."""

import hashlib
import importlib
import io
import json
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from audit_detector_crop import decode, expand
from evaluate_bioclip_teacher import checked, read_holdout, summarize
from evaluate_crop_retraining import DERIVED
from PIL import Image, ImageOps
from safetensors.torch import load_file
from train_baseline import ROOT, write_json

MODEL = ROOT / "workspace/models/plumadino-vits16plus-r2"
OUT = ROOT / "bird_baseline/experiments/plumadino-vits16plus-r2-teacher"
REFERENCE = ROOT / "bird_baseline/experiments/bioclip-v1-teacher/predictions.json"
REVISION = "9ba74213857943cccbda954aecfbb935977ae54f"
FILES = {
    "model.safetensors": "5ceddd0188011978cc325d5759788824a49ab0337dbf52b36a4d286d6196f644",
    "config.json": "f42db176844805526c8949b9ac13657dedc9f02a5ea39a64171d4da3fbdbc2a4",
    "labels.json": "273acb365fb28d1a23f3f29aa37e5568e20b8f5f3d829c89228616789fb76d8e",
    "configuration_bird_dinov3.py": "47462ef5777736f1a063fb99182a84e323d7cd265951446ee5a10fbcda1267e9",
    "modeling_bird_dinov3.py": "4a084facd6ade0da2b221e278d54af235c79a52e4bcd881d68b6f718ab1e3cf2",
    "native_bird_backbone.py": "17e9becfabb98e1dad09e7799abbd0bffebb6a74956989f8249621b7cff2a75e",
    "image_processing_bird_dinov3.py": "050d5bfd4f9ec2ab17b86f3ca024b91959899f8ef9c4afe0e972701ebb95d66d",
}
REF_HASH = "29580ff173877286b3e585c78a68ef764e96400d5ee8dffb6b2ceea81d84b89e"


def load_local():
    for name, sha in FILES.items():
        checked(MODEL / name, sha)
    # Only these reviewed, pinned local modules are loaded. No Hub code loader.
    sys.path.insert(0, str(MODEL.parent))
    config_module = importlib.import_module(f"{MODEL.name}.configuration_bird_dinov3")
    model_module = importlib.import_module(f"{MODEL.name}.modeling_bird_dinov3")
    image_module = importlib.import_module(f"{MODEL.name}.image_processing_bird_dinov3")
    config = config_module.BirdDINOv3Config.from_json_file(MODEL / "config.json")
    net = model_module.BirdDINOv3ForImageClassification(config)
    net.load_state_dict(load_file(str(MODEL / "model.safetensors")), strict=True)
    return net.float().eval().cuda(), image_module.render_evaluation


def taxonomy(classes):
    published = json.loads((MODEL / "labels.json").read_bytes())
    active = {r["scientific_name"]: r for r in published["classes"] if r["active"]}
    scientific = {
        r["key"]: r["scientific"]
        for r in json.loads((ROOT / "src/bird_data/seed.json").read_bytes())
    }
    # https://www.birds.cornell.edu/clementschecklist/updates-and-corrections-october-2024/
    aliases = {"japanese_tit": "Parus cinereus", "feral_pigeon": "Columba livia"}
    mapping = []
    for c in classes:
        key = c["key"]
        name = scientific[key]
        r = active[aliases.get(key, name)]
        mapping.append({"project_key": key, "project_scientific": name, **r})
    if len(mapping) != len({r["class_index"] for r in mapping}) or len(active) != 10911:
        raise ValueError("Unexpected species mapping")
    return mapping, {r["class_index"]: r["scientific_name"] for r in active.values()}


def render_views(row, src, obj, render):
    rgb = decode(src)
    data = (DERIVED / obj["relative_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != obj["sha256"]:
        raise ValueError(f"Changed offline pixels: {row['photo_id']}")
    with Image.open(io.BytesIO(data)) as file:
        offline = ImageOps.exif_transpose(file).convert("RGB")
    field_box = (
        expand(row["v0_boxes"][0]["xyxy"], rgb.size) if row["v0_boxes"] else None
    )
    if field_box and tuple(obj["crop_xyxy"] or (0, 0, *rgb.size)) == field_box:
        same_region = np.array_equal(
            np.asarray(offline), np.asarray(rgb.crop(field_box))
        )
    else:
        same_region = False
    offline_tensor, _ = render(offline, [0, 0, *offline.size])
    if same_region:
        return [(("offline", "field"), offline_tensor)]
    views = [(("offline",), offline_tensor)]
    if field_box:
        field_tensor, _ = render(rgb, field_box)
        views.append((("field",), field_tensor))
    return views


@torch.inference_mode()
def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    net, render = load_local()
    classes, records, originals, offline, lock = read_holdout()
    keys = [r["key"] for r in classes]
    mapping, global_names = taxonomy(classes)
    slots = [r["class_index"] for r in mapping]
    active = torch.nonzero(net.active_mask).flatten().cpu().tolist()
    if set(global_names) != set(active):
        raise ValueError("Unexpected model active mask")
    reference = json.loads(checked(REFERENCE, REF_HASH).read_bytes())
    rows = []
    for r, ref in zip(records, reference, strict=True):
        if any(ref[k] != r[k] for k in ("photo_id", "group_id", "true_label")) or ref[
            "detected"
        ] != bool(r["v0_boxes"]):
            raise ValueError("Phase 3 reference identity mismatch")
        rows.append(
            {
                **ref,
                "teacher_offline": None,
                "teacher_field": None,
                "global_offline": None,
                "global_field": None,
            }
        )
    arrays = {
        k: np.full((len(rows), len(keys)), np.nan, dtype=np.float32)
        for k in ("offline", "field")
    }
    start = time.monotonic()

    def prepare_item(i):
        r = records[i]
        photo = r["photo_id"]
        return i, render_views(r, originals[photo], offline[photo], render)

    views_scored = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for begin in range(0, len(rows), 24):
            indices = range(begin, min(begin + 24, len(rows)))
            groups = defaultdict(list)
            for i, views in pool.map(prepare_item, indices):
                for policies, image in views:
                    groups[tuple(image.shape)].append((i, policies, image))
            for group in groups.values():
                for offset in range(0, len(group), 4):
                    batch = group[offset : offset + 4]
                    pixels = torch.stack([item[2] for item in batch]).cuda()
                    logits = net(pixel_values=pixels, return_dict=True).logits
                    scores = logits[:, slots].cpu().numpy()
                    if not np.isfinite(scores).all():
                        raise ValueError("Invalid mapped logits")
                    ranked = logits.topk(3, dim=1).indices.cpu().tolist()
                    views_scored += len(batch)
                    for (i, policies, _), score, global_top in zip(
                        batch, scores, ranked, strict=True
                    ):
                        for policy in policies:
                            arrays[policy][i] = score
                            rows[i][f"teacher_{policy}"] = keys[int(score.argmax())]
                            rows[i][f"global_{policy}"] = global_names[global_top[0]]
                            rows[i][f"global_{policy}_top3"] = [
                                global_names[x] for x in global_top
                            ]
            if begin % 120 == 0 or indices.stop == len(rows):
                print(
                    f"Scored {indices.stop}/{len(rows)}, elapsed {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    hit = np.array([r["detected"] for r in rows])
    if (
        not np.isfinite(arrays["offline"]).all()
        or not np.isfinite(arrays["field"][hit]).all()
        or not np.isnan(arrays["field"][~hit]).all()
    ):
        raise ValueError("Unexpected prediction coverage")
    global_results = {}
    for name, policy, subset in (
        ("offline", "offline", rows),
        ("field", "field", rows),
        ("detected", "field", [r for r in rows if r["detected"]]),
    ):
        global_results[name] = {"total": len(subset), "active_classes": len(active)}
        for k in (1, 3):
            correct = sum(
                mapping[keys.index(r["true_label"])]["scientific_name"]
                in r.get(f"global_{policy}_top3", [])[:k]
                for r in subset
            )
            global_results[name][f"correct_top{k}"] = correct
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp) / "score"
        stage.mkdir()
        np.savez_compressed(
            stage / "logits.npz",
            photo_id=np.array([r["photo_id"] for r in rows]),
            classes=np.array(keys),
            detected=hit,
            **arrays,
        )
        write_json(stage / "predictions.json", rows)
        write_json(
            stage / "results.json",
            {
                "model": "yxsi/PlumaDINO-vits16plus-r2",
                "revision": REVISION,
                "weights_sha256": FILES["model.safetensors"],
                "manifest_sha256": lock["sha256"][lock["object_manifest"]],
                "phase3_reference_sha256": REF_HASH,
                "phase3_reference": str(REFERENCE.relative_to(ROOT)),
                "precision": "float32",
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "transformers": version("transformers"),
                "wall_seconds": time.monotonic() - start,
                "unique_evaluated_views": views_scored,
                "mapping": mapping,
                "global_rank": global_results,
                "policies": summarize(rows, keys),
                "preprocessing": "Audited release PyTorch native sizing, bicubic aspect-preserving, 102400 to 1000000 pixels. Exact stored offline crop or full original and frozen v0 box with 20% margin per side for field. Detection misses scored as incorrect.",
            },
        )
        stage.rename(OUT)


if __name__ == "__main__":
    run()
