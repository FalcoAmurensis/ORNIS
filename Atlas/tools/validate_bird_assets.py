"""Verify model identity, every RGBA source tile and the offline releases."""

import base64
import hashlib
import json
import re
from pathlib import Path

from ornis.package import ANIMATIONS, ASSETS, PREVIEWS, ROOT, read_json
from PIL import Image


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate():
    roster = read_json(ROOT.parent / "configs/species-50.json")["classes"]
    profiles = read_json(ASSETS / "profiles.json")["species"]
    manifest = read_json(ASSETS / "manifest.json")
    coords = read_json(ASSETS / "atlas/birds.json")
    rows = manifest["species"]
    check(
        manifest.get("world_size") == 48 and manifest.get("portrait_size") == 64,
        "Physical tile dimensions",
    )
    check(len(roster) == len(profiles) == len(rows) == 50, "Roster length")
    check([p["index"] for p in roster] == list(range(50)), "Model index")
    check(len({p["native_index"] for p in rows}) == 50, "Teacher class collision")
    check(list(manifest["animations"]) == list(ANIMATIONS), "Animation order")
    png = ASSETS / manifest["atlas"]
    source_keys = {p.stem for p in (ASSETS / "source").glob("*.png")}
    check(
        source_keys == {r["key"] for r in roster},
        "Missing or unexpected original master PNG",
    )
    seen, owned, count = set(), set(), 0
    with Image.open(png) as atlas:
        check(
            atlas.mode == "RGBA" and atlas.size == (coords["width"], coords["height"]),
            "Atlas metadata",
        )
        # Atlas rectangles are aligned to a 16-pixel grid shared by 48px world art and 64px portraits.
        for ref, profile, row in zip(roster, profiles, rows):
            for key in ("index", "key", "ko", "scientific", "native_index"):
                check(row[key] == profile[key] == ref[key], f"Roster mismatch: {key}")
            key = row["key"]
            check(row["species_id"] == profile["species_id"] == "birdcam:" + key, key)
            check(row["frames"] == coords["frames"][key], key + " atlas JSON")
            check(
                bool(
                    profile["references"]
                    and profile["field_marks"]
                    and profile["silhouette"]
                ),
                key + " research",
            )
            for action, (length, _) in ANIMATIONS.items():
                rects = row["frames"][action]
                check(len(rects) == length, key + " " + action)
                size = 64 if action == "portrait" else 48
                rel = Path("sprites") / key / (action + ".png")
                check(Path(row["sheets"][action]) == rel, str(rel))
                seen.add(rel)
                with Image.open(ASSETS / rel) as sheet:
                    check(
                        sheet.mode == "RGBA" and sheet.size == (length * size, size),
                        str(rel),
                    )
                    hashes = set()
                    for frame, (x, y, w, h) in enumerate(rects):
                        check(
                            (w, h) == (size, size)
                            and x % 16 == y % 16 == 0
                            and x >= 0
                            and y >= 0
                            and x + w <= atlas.width
                            and y + h <= atlas.height,
                            f"{rel} rect",
                        )
                        cells = {
                            (cx, cy)
                            for cx in range(x, x + w, 16)
                            for cy in range(y, y + h, 16)
                        }
                        check(owned.isdisjoint(cells), "Overlapping atlas rectangles")
                        owned.update(cells)
                        src = sheet.crop((frame * w, 0, (frame + 1) * w, h))
                        alphas = set(src.getchannel("A").getdata())
                        check(alphas == {0, 255}, f"{rel}:{frame} alpha")
                        left, top, right, bottom = src.getchannel("A").getbbox()
                        check(
                            left > 0 and top > 0 and right < w and bottom < h,
                            f"{rel}:{frame} edge clipping",
                        )
                        pixels = src.tobytes()
                        check(
                            pixels == atlas.crop((x, y, x + w, y + h)).tobytes(),
                            f"{rel}:{frame} atlas mismatch",
                        )
                        hashes.add(hashlib.sha256(pixels).digest())
                        count += 1
                    check(len(hashes) == length, f"Repeated frames: {rel}")
    check(count == 1000 and len(seen) == 400, "Incomplete output")
    check(
        {p.relative_to(ASSETS) for p in (ASSETS / "sprites").glob("*/*.png")} == seen,
        "Unexpected sheets",
    )
    for name in ("bird_asset_viewer", "ornis_atlas"):
        html = (PREVIEWS / (name + ".html")).read_text("utf8")
        check("<!--ORNIS_" not in html, name + " unexpanded markers")
        match = re.search(r"window\.ORNIS=(.+?)\n</script>", html, re.DOTALL)
        check(match is not None, name + " missing payload")
        data = json.loads(match[1])
        check(
            data["manifest"] == manifest
            and base64.b64decode(data["atlas"].split(",")[1]) == png.read_bytes(),
            name + " stale data",
        )
    return {
        "species": len(rows),
        "sheets": len(seen),
        "frames": count,
        "offline_pages": 2,
    }


if __name__ == "__main__":
    print(json.dumps(validate()))
