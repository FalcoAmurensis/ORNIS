"""Freeze per-species samples for contact-sheet review, then export signed-off decisions."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2] / "bird_baseline/v2"
AUDIT = ROOT / "dataset" / "visual_samples"
SAMPLE = 12


def export_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def sample_species(media):
    index = AUDIT / f"{media.stem}.json"
    if index.exists():
        return
    rows = []
    for line in media.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:  # Another process appends to the file.
            continue
        if row["media_qc"]["species_eligible"]:
            rows.append(row)
    if len(rows) < 650:
        return
    # Reproducible even when the rest of the species is still downloading.
    pool = rows[:650]
    ranked = sorted(
        pool,
        key=lambda r: hashlib.sha256(
            f"birdcam-v2-audit-1/{r['photo_id']}".encode()
        ).digest(),
    )
    groups = {}
    for row in ranked:
        groups.setdefault(row["observation_id"], row)
    selected = list(groups.values())[:SAMPLE]
    if len(selected) < SAMPLE:
        raise ValueError(media.stem)
    sheet = Image.new("RGB", (248 * 4, 215 * math.ceil(SAMPLE / 4)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(selected):
        x, y = i % 4 * 248, i // 4 * 215
        with Image.open(ROOT / row["relative_path"]) as im:
            thumb = ImageOps.contain(ImageOps.exif_transpose(im), (244, 192))
            sheet.paste(thumb, (x + (248 - thumb.width) // 2, y))
        draw.text(
            (x + 5, y + 193),
            f"{i + 1:02}  {row['photo_id']}   {row['photo_license']}",
            fill="black",
        )
    sheet.save(index.with_suffix(".jpg"), quality=90)
    export_json(index, selected)


def finalize():
    decisions = json.loads((AUDIT / "decisions.json").read_text(encoding="utf-8-sig"))
    indexes = sorted((ROOT / "media").glob("*.jsonl"))
    if len(indexes) != 21 or set(decisions) != {p.stem for p in indexes}:
        raise ValueError("all 21 sheets need explicit review")
    ledger = []
    for index in indexes:
        sample = json.loads(
            (AUDIT / (index.stem + ".json")).read_text(encoding="utf-8")
        )
        holds = decisions[index.stem]
        if not set(holds) <= {str(i + 1) for i in range(len(sample))}:
            raise ValueError(holds)
        for i, row in enumerate(sample, 1):
            reason = holds.get(str(i))
            ledger.append(
                {
                    "photo_id": row["photo_id"],
                    "training_label": row["training_label"],
                    "observation_id": row["observation_id"],
                    "sha256": row["sha256"],
                    "photo_license": row["photo_license"],
                    "source_page": row["photo_page"],
                    "reviewer": "Codex visual sample review",
                    "index": i,
                    "decision": "hold" if reason else "approved",
                    "reason": reason or "대상 조류와 라벨에 부합하는 외형이 보임",
                }
            )
    out = ROOT / "dataset/visual_audit.jsonl"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ledger),
        encoding="utf-8",
    )
    tmp.replace(out)
    print(Counter(r["decision"] for r in ledger))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    if args.finalize:
        finalize()
    else:
        for file in sorted((ROOT / "media").glob("*.jsonl")):
            sample_species(file)
        print(
            "Sheets available:", ", ".join(p.stem for p in sorted(AUDIT.glob("*.jpg")))
        )
