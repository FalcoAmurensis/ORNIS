"""Inspect a fixed validation sample or measure v2 at three full-frame input sizes."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

BASE = Path(__file__).resolve().parents[2] / "bird_baseline/v2"
OUTPUT = BASE / "diagnostics/checklist"
SIZES = (224, 320, 448)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, data):
    (OUTPUT / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def visual_sample(rows, classes, policy):
    sample = []
    for item in classes:
        members = [r for r in rows if r["training_label"] == item["key"]]
        members.sort(
            key=lambda r: hashlib.sha256(
                f"birdcam-checklist-val-v1/{r['photo_id']}".encode()
            ).digest()
        )
        sample.extend(members[:3])
    save("visual-sample.json", sample)
    for start in range(0, len(sample), 9):
        for size, name in [(224, "input"), (500, "source")]:
            cell = size + 12
            sheet = Image.new("RGB", (3 * cell, 3 * (size + 27)), "white")
            draw = ImageDraw.Draw(sheet)
            for j, row in enumerate(sample[start : start + 9]):
                with Image.open(BASE / row["relative_path"]) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    if name == "input":
                        thumb = ImageOps.pad(
                            rgb,
                            (size, size),
                            method=Image.Resampling.BILINEAR,
                            color=tuple(policy["padding_rgb"]),
                        )
                    else:
                        rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
                        thumb = rgb
                x, y = j % 3 * cell + 6, j // 3 * (size + 27)
                sheet.paste(
                    thumb,
                    (x + (size - thumb.width) // 2, y + (size - thumb.height) // 2),
                )
                draw.text(
                    (x, y + size + 2),
                    f"{start + j + 1:02}  {row['photo_id']}",
                    fill="black",
                )
            sheet.save(OUTPUT / f"review-{name}-{start // 9 + 1}.jpg", quality=95)


def score(rows, classes, policy):
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from train_baseline import (
        digest,
        evaluate,
        mobilenet_v2,
        nn,
        prepare,
        read_rgb,
        torch,
    )

    metadata = read_json(BASE / "model/model.json")
    weights = BASE / "model/weights.pt"
    assert digest(weights.read_bytes()) == metadata["weights_sha256"]
    assert (
        digest((BASE / "dataset/manifest.jsonl").read_bytes())
        == metadata["manifest_sha256"]
    )
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    keys = [row["key"] for row in classes]
    targets = torch.tensor([keys.index(r["training_label"]) for r in rows])
    predictions = []
    summary = {}
    with ThreadPoolExecutor(max_workers=5) as pool, torch.inference_mode():
        for size in SIZES:
            transform = {**policy, "size": size}

            def decode(row, transform=transform):
                data = (BASE / row["relative_path"]).read_bytes()
                if digest(data) != row["sha256"]:
                    raise ValueError(row["relative_path"])
                return read_rgb(data, transform)

            logits = []
            for i in range(0, len(rows), 32):
                images = torch.stack(list(pool.map(decode, rows[i : i + 32])))
                logits.append(model(prepare(images, device, transform)).cpu())
            logits = torch.cat(logits)
            predictions.append(logits.argmax(dim=1).numpy())
            metrics = evaluate(logits, targets, keys)
            summary[size] = {
                k: metrics[k]
                for k in ("images", "correct", "accuracy", "macro_f1", "loss")
            }
            print(size, summary[size], flush=True)
    truth = targets.numpy()
    original = read_json(BASE / "model/metrics.json")["metrics"]["val"]
    if (
        summary[224]["correct"] != original["correct"]
        or abs(summary[224]["macro_f1"] - original["macro_f1"]) > 1e-7
    ):
        raise ValueError(
            "The 224px validation result must reproduce the published baseline"
        )
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group_id"]].append(i)
    for size, pred in zip(SIZES[1:], predictions[1:]):
        base_ok = predictions[0] == truth
        now_ok = pred == truth
        diff = now_ok.astype(int) - base_ok.astype(int)
        rng = np.random.default_rng(42)
        deltas = np.array([diff[indices].sum() for indices in groups.values()])
        counts = np.array([len(indices) for indices in groups.values()])
        draws = rng.integers(len(counts), size=(4000, len(counts)))
        rates = deltas[draws].sum(1) / counts[draws].sum(1)
        summary[size].update(
            only_224=int((base_ok & ~now_ok).sum()),
            only_larger=int((~base_ok & now_ok).sum()),
            delta_pp=float(diff.mean() * 100),
            grouped_delta_95pct_pp=(np.quantile(rates, [0.025, 0.975]) * 100).tolist(),
        )
    save(
        "resolution.json",
        {
            "split": "val",
            "groups": len(groups),
            "device": str(device),
            "sizes": summary,
        },
    )
    records = []
    for i, r in enumerate(rows):
        records.append(
            {
                "photo_id": r["photo_id"],
                "label": r["training_label"],
                "top1": {size: keys[int(p[i])] for size, p in zip(SIZES, predictions)},
            }
        )
    save("resolution-predictions.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["sample", "score"])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model_info = read_json(BASE / "model/model.json")
    manifest = [
        json.loads(line)
        for line in (BASE / "dataset/manifest.jsonl").read_bytes().splitlines()
    ]
    validation = [r for r in manifest if r["split"] == "val"]
    action = visual_sample if args.mode == "sample" else score
    action(validation, model_info["classes"], model_info["preprocessing"])
