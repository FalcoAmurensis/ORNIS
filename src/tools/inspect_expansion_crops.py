"""Render one deterministic training example per species, with its source and actual student input."""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]


def read_image(row, prefix):
    path = (ROOT / row[prefix + "relative_path"]).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row[prefix + "sha256"]:
        raise ValueError(f"Image hash differs from manifest at {path}")
    with Image.open(io.BytesIO(raw)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def render(manifest, roster, out, font_file):
    classes = json.loads(roster.read_bytes())["classes"]
    policy = json.loads(
        (
            ROOT / "bird_baseline/experiments/phase2/1200/test/model/model.json"
        ).read_bytes()
    )["preprocessing"]
    size = policy["size"]
    if size != 224:
        raise ValueError("Expected the B0 student input size")
    rows = {}
    for line in manifest.read_bytes().splitlines():
        r = json.loads(line)
        if r["split"] == "train":
            # No image content, prediction or detection outcome influences selection.
            rank = hashlib.sha256(f"crop-audit-50|{r['photo_id']}".encode()).hexdigest()
            if r["training_label"] not in rows or rank < rows[r["training_label"]][0]:
                rows[r["training_label"]] = (rank, r)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(font_file), 19)
    small = ImageFont.truetype(str(font_file), 14)
    ledger = []
    for start in range(0, len(classes), 10):
        members = classes[start : start + 10]
        page = Image.new("RGB", (982, 58 + 253 * ((len(members) + 1) // 2)), "#fcfcfa")
        draw = ImageDraw.Draw(page)
        draw.text(
            (18, 14),
            "학습 사진 원본과 224×224 입력    ·    청록색 상자는 잘라낸 영역",
            fill="#182f34",
            font=font,
        )
        for j, species in enumerate(members):
            row = rows[species["key"]][1]
            original = read_image(row, "source_")
            actual = read_image(row, "")
            box = row["crop_xyxy"]
            if box:
                ImageDraw.Draw(original).rectangle(
                    box, outline="#00ffcb", width=max(2, original.width // 130)
                )
            view = ImageOps.pad(
                actual,
                (size, size),
                method=Image.Resampling.BILINEAR,
                color=tuple(policy["padding_rgb"]),
            )
            x, y = 15 + (j % 2) * 486, 52 + (j // 2) * 253
            short_status = {
                "detected_single": "단일 탐지",
                "detected_multiple": "복수 탐지",
                "no_detection": "미검출·원본 사용",
            }[row["crop_status"]]
            draw.text(
                (x, y), species["ko"] + "   " + short_status, fill="#182f34", font=small
            )
            thumb = ImageOps.contain(
                original, (222, 222), method=Image.Resampling.LANCZOS
            )
            page.paste(
                thumb,
                (x + (222 - thumb.width) // 2, y + 22 + (224 - thumb.height) // 2),
            )
            page.paste(view, (x + 231, y + 22))
            ledger.append(
                {
                    k: row[k]
                    for k in (
                        "class_index",
                        "training_label",
                        "photo_id",
                        "source_relative_path",
                        "relative_path",
                        "source_sha256",
                        "sha256",
                        "crop_xyxy",
                        "crop_status",
                        "detector",
                        "photo_license",
                        "attribution",
                        "source_page",
                    )
                }
            )
        page.save(
            out / f"species-{start + 1:03d}-{start + len(members):03d}.jpg", quality=91
        )
    (out / "samples.json").write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "roster", "output", "font"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    render(a.manifest, a.roster, a.output, a.font)
