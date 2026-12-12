"""Build the portable seasonal world-art gallery from the release atlases and catalogue."""

import argparse
import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).parent
SEASONS = ("spring", "summer", "autumn", "winter")
INDICATORS = {"brush_outline", "placement_anchor", "palette_thumbnail"}
SCENE_BIRDS = ("mallard", "white_wagtail", "common_kingfisher")


def data_png(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scene_birds(base=ROOT / "assets/birds"):
    manifest = load_json(base / "manifest.json")
    anchor = manifest["animations"]["idle"]["anchor"]
    by_key = {s["key"]: s for s in manifest["species"]}
    with Image.open(base / "atlas/birds.png") as atlas:
        entries = []
        for key in SCENE_BIRDS:
            row = by_key[key]
            x, y, width, height = row["frames"]["idle"][0]
            image = atlas.crop((x, y, x + width, y + height))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            entries.append(
                {"key": key, "label": row["ko"], "anchor": anchor, "image": data_png(buffer.getvalue())}
            )
    return entries


def render(world, *, birds=ROOT / "assets/birds", omitted=()):
    with (ROOT / "assets/world/ornis-world-asset-list.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    meta = load_json(world / "manifest.json")
    expected = {r["에셋 키"] for r in rows if r["에셋 키"] not in INDICATORS}
    variants = meta.get("treeVariants", {})
    available = (expected - set(omitted)) | set(variants)
    if len(rows) != 52 or len(expected) != 49 or set(meta["assets"]) - INDICATORS != available:
        raise ValueError("World atlas and catalogue disagree")
    # Additional trees inherit the catalogue entry of their original tree type.
    # Keep the shared V1/V2 catalogue independent of the selected art pack.
    trees = {row["에셋 키"]: row for row in rows if row["에셋 키"].endswith("_tree")}
    for key, base in variants.items():
        if base not in trees or key in expected or not key.endswith("_tree"):
            raise ValueError(f"Invalid gallery tree variant: {key}/{base}")
        rows.append({**trees[base], "에셋 키": key})
    if list(meta["seasons"]) != list(SEASONS):
        raise ValueError("Expected spring, summer, autumn, winter")
    # The packed roster is present in both an installed server and the source tree.
    species = {item["index"]: item["ko"] for item in load_json(birds / "manifest.json")["species"]}
    atlas_bytes = (world / "atlas.png").read_bytes()
    catalogue = []
    with Image.open(io.BytesIO(atlas_bytes)) as atlas:
        for row in rows:
            key = row["에셋 키"]
            if key in omitted:
                continue
            entry = {
                "key": key,
                "label": row["한글 이름"],
                "category": row["분류"],
                "placement": row["배치 방식"],
                "size": row["권장 크기(px)"],
                "birds": [species[int(i)] for i in row["배치 예시 종(모델 인덱스)"].split()],
            }
            if key not in INDICATORS:
                packed = meta["assets"][key]
                entry["label"] = packed.get("label", entry["label"])
                entry["placement"] = packed.get("placement", entry["placement"])
                if key in variants and "species" in packed:
                    entry["birds"] = [species[i] for i in packed["species"]]
                if "size" in packed:
                    entry["size"] = "×".join(str(n) for n in packed["size"])
                entry["anchor"] = packed["anchor"]
                entry["frames"] = {}
                for season in SEASONS:
                    rect = packed["frames"].get(season)
                    if rect is None:
                        entry["frames"][season] = None
                        continue
                    x, y, w, h = rect
                    if min(w, h) < 1 or min(x, y) < 0 or x + w > atlas.width or y + h > atlas.height:
                        raise ValueError(f"Frame outside world atlas: {key}/{season}/{rect}")
                    visible = atlas.crop((x, y, x + w, y + h)).convert("RGBA").getchannel("A").getbbox()
                    entry["frames"][season] = rect if visible else None
            catalogue.append(entry)
    bloom_bytes = (world / "cherry-bloom.png").read_bytes()
    width, height = meta["assets"]["cherry_tree"]["size"]
    with Image.open(io.BytesIO(bloom_bytes)) as plate:
        if plate.mode != "RGBA" or plate.size != (width * 2, height * 2):
            raise ValueError("Cherry blossom variants must match the four native cherry tree frames")
    payload = {
        "entries": catalogue,
        "treeVariants": variants,
        "atlas": data_png(atlas_bytes),
        "bloom": {"image": data_png(bloom_bytes), "width": width, "height": height},
        "birds": scene_birds(birds),
    }
    packed = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (TEMPLATES / "world_gallery.html").read_text(encoding="utf-8")
    js = (TEMPLATES / "world_gallery.js").read_text(encoding="utf-8")
    content = template.replace("<!--WORLD_DATA-->", f'<script id="world-data" type="application/json">{packed}</script>')
    return content.replace("<!--WORLD_GALLERY-->", f"<script>\n{js}\n</script>")


def build(world, output, *, birds=ROOT / "assets/birds", omitted=()):
    content = render(world, birds=birds, omitted=omitted)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=ROOT / "assets/world")
    parser.add_argument("--output", type=Path, default=ROOT / "previews/ornis-world-assets.html")
    args = parser.parse_args()
    build(args.world, args.output)
