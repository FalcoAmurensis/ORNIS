"""Create model- and label-blind contact sheets and bind visual decisions to source IDs."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

DATA = Path(__file__).resolve().parents[2] / "bird_baseline/v2-object-centric"
ROOT = DATA / "phase2-scale"
OUT = ROOT / "visual-review"


def rank(pid):
    return hashlib.sha256(f"phase2-visual-audit-01|{pid}".encode()).digest()


def sample(key):
    path = ROOT / "media" / f"{key}.jsonl"
    if not path.exists():
        return []
    eligible = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row["media_qc"]["species_eligible"]:
            eligible.setdefault(row["observation_id"], row)
            if len(eligible) == 256:
                break
    if len(eligible) < 256:
        return []
    return sorted(eligible.values(), key=lambda row: rank(row["photo_id"]))[:3]


def sheets():
    classes = json.loads((DATA / "model-v0-supplement/model.json").read_bytes())[
        "classes"
    ]
    OUT.mkdir(exist_ok=True)
    for first in range(0, len(classes), 3):
        target = OUT / f"sheet-{first // 3 + 1}.jpg"
        if target.is_file():
            continue
        rows = [r for c in classes[first : first + 3] for r in sample(c["key"])]
        if len(rows) != 9:
            continue
        sheet = Image.new("RGB", (1200, 960), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(sorted(rows, key=lambda r: rank(r["photo_id"]))):
            x, y = 400 * (i % 3), 320 * (i // 3)
            with Image.open(ROOT / row["relative_path"]) as source:
                thumb = ImageOps.contain(
                    ImageOps.exif_transpose(source).convert("RGB"), (394, 292)
                )
            sheet.paste(
                thumb, (x + (400 - thumb.width) // 2, y + (292 - thumb.height) // 2)
            )
            draw.text((x + 5, y + 297), str(row["photo_id"]), fill="black")
        sheet.save(target, quality=92)
        print(target.name)


def publish():
    decisions = json.loads((OUT / "decisions.json").read_bytes())
    records = []
    classes = json.loads((DATA / "model-v0-supplement/model.json").read_bytes())[
        "classes"
    ]
    for c in classes:
        for r in sample(c["key"]):
            pid = str(r["photo_id"])
            if pid not in decisions:
                continue
            decision, note = decisions[pid]
            if decision not in ("approve", "hold", "reject") or not note.strip():
                raise ValueError(pid)
            record = {
                k: r[k]
                for k in (
                    "photo_id",
                    "observation_id",
                    "training_label",
                    "sha256",
                    "source_page",
                    "relative_path",
                    "observed_taxon_name",
                )
            }
            record.update(
                decision=decision,
                reason=note,
                reviewer="Codex visual review of original image",
            )
            records.append(record)
    if len(records) != len(decisions):
        raise ValueError("Decision ID outside frozen sample")
    target = ROOT / "visual-audit.jsonl"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    tmp.replace(target)
    print(
        f"Published {len(records)} reviews, {sum(r['decision'] != 'approve' for r in records)} excluded"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sheets", "publish"])
    if parser.parse_args().action == "sheets":
        sheets()
    else:
        publish()
