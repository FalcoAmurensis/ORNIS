"""Check the standalone art candidate against the current Atlas renderer contract."""

import json
from pathlib import Path

from PIL import Image

ASSETS = Path(__file__).resolve().parents[3] / "assets"
CANDIDATE = ASSETS / "art-v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches(candidate, reference, keys, context):
    for field in keys:
        require(candidate[field] == reference[field], f"{context}: {field} differs")


def frame(atlas, rect, name):
    x, y, w, h = rect
    require(
        x >= 0 and y >= 0 and x + w <= atlas.width and y + h <= atlas.height,
        f"{name}: rectangle outside the atlas",
    )
    return atlas.crop((x, y, x + w, y + h))


def load_png(root, relative, *, size=None):
    with Image.open(root / relative) as image, Image.open(ASSETS / relative) as ref:
        require(
            image.format == "PNG" and image.mode == "RGBA",
            f"{relative}: expected RGBA PNG",
        )
        expected = size or ref.size
        require(image.size == expected, f"{relative}: expected {expected}")
        return image.copy()


def check_birds(root, warnings):
    reference = read(ASSETS / "birds/manifest.json")
    data = read(root / "birds/manifest.json")
    matches(
        data, reference, ("world_size", "portrait_size", "animations", "atlas"), "birds"
    )
    atlas = load_png(root, Path("birds") / data["atlas"])
    roster = read(ASSETS.parents[1] / "configs/species-50.json")["classes"]
    require(
        len(roster) == len(data["species"]) == len(reference["species"]) == 50, "Roster"
    )
    seen = {}
    count = 0
    for bird, ref, model in zip(
        data["species"], reference["species"], roster, strict=True
    ):
        key = model["key"]
        matches(bird, model, ("key", "index", "ko", "scientific", "native_index"), key)
        matches(bird, ref, ("species_id", "frames"), key)
        require(bird["species_id"] == f"birdcam:{key}", f"{key}: species ID")
        for action, animation in data["animations"].items():
            rects = bird["frames"][action]
            require(len(rects) == animation["count"], f"{key}/{action}: length")
            for i, rect in enumerate(rects):
                name = f"{key}/{action}/{i}"
                tile = frame(atlas, rect, name)
                alpha = tile.getchannel("A")
                require(
                    alpha.getextrema() == (0, 255),
                    f"{name}: missing opacity or transparency",
                )
                if sum(alpha.histogram()[1:255]):
                    warnings.setdefault("partial bird alpha", []).append(name)
                left, top, right, bottom = alpha.getbbox()
                if (
                    left == 0
                    or top == 0
                    or right == tile.width
                    or (bottom == tile.height and action != "portrait")
                ):
                    warnings.setdefault("possible clipping", []).append(name)
                if action == "idle" and abs(bottom - animation["anchor"][1]) > 3:
                    warnings.setdefault("idle feet off anchor", []).append(name)
                # Premultiplication ignores otherwise invisible RGB changes at alpha zero.
                pixels = (action, tile.convert("RGBa").tobytes())
                if pixels in seen:
                    raise ValueError(f"{name}: duplicates {seen[pixels]}")
                seen[pixels] = name
                count += 1
    require(count == 1000, f"Expected 1000 bird frames, found {count}")
    return {"species": len(roster), "bird_frames": count}


def check_world(root, warnings, *, omitted=(), trees=None):
    reference = read(ASSETS / "world/manifest.json")
    data = read(root / "world/manifest.json")
    matches(data, reference, ("seasons", "atlas"), "world")
    tree_keys = set(trees or {})
    if trees:
        require(data.get("treeVariants") == trees, "Tree variant catalogue")
    atlas = load_png(
        root, Path("world") / data["atlas"], size=(512, 768) if trees else None
    )
    require(list(atlas.size) == data["atlasSize"], "World atlas dimensions")
    require(
        data["assets"].keys() == (reference["assets"].keys() - set(omitted)) | tree_keys,
        "World asset roster",
    )
    for key in omitted:
        for rect in reference["assets"][key]["frames"].values():
            require(
                frame(atlas, rect, key).getbbox() is None,
                f"Unexpected pixels for {key}",
            )
    shown = hidden = 0
    tree_frames = set()
    for key, item in data["assets"].items():
        if key in tree_keys:
            require(item["category"] == "수목" and item["size"] == [48, 60], key)
            require(0 <= item["anchor"][0] < 48 and item["anchor"][1] == 59, key)
        else:
            ref = reference["assets"][key]
            matches(item, ref, ("size", "anchor", "frames", "visibility", "category"), key)
        seen = set()
        for season in data["seasons"]:
            name = f"{key}/{season}"
            if key in tree_keys:
                x, y, w, h = item["frames"][season]
                require(
                    x % 64 == 1 and y >= 364 and (y - 364) % 62 == 0
                    and (w, h) == (48, 60) and (x, y) not in tree_frames
                    and item["visibility"][season] == "shown",
                    f"{name}: tree slot",
                )
                tree_frames.add((x, y))
            tile = frame(atlas, item["frames"][season], name)
            alpha = tile.getchannel("A")
            bounds = alpha.getbbox()
            require(
                item["bounds"][season] == (list(bounds) if bounds else None),
                f"{name}: bounds",
            )
            if item["visibility"][season] == "hidden":
                require(bounds is None, f"{name}: hidden sprite has pixels")
                hidden += 1
                continue
            require(bounds is not None, f"{name}: missing seasonal sprite")
            if item["category"] == "바닥":
                require(alpha.getextrema() == (255, 255), f"{name}: hole in ground")
            else:
                require(alpha.getextrema()[0] == 0, f"{name}: opaque prop background")
            pixels = tile.convert("RGBa").tobytes()
            if pixels in seen:
                warnings.setdefault("identical seasonal variant", []).append(name)
            seen.add(pixels)
            shown += 1
    bloom = load_png(root, "world/cherry-bloom.png")
    require(bloom.size == (96, 112), "Cherry plate dimensions")
    stages = set()
    for i in range(4):
        rect = (i % 2 * 48, i // 2 * 56, 48, 56)
        tile = frame(bloom, rect, f"cherry/{i}")
        require(tile.getchannel("A").getextrema() == (0, 255), f"cherry/{i}: alpha")
        stages.add(tile.convert("RGBa").tobytes())
    require(len(stages) == 4, "Duplicate cherry stages")
    return {
        "world_assets": len(data["assets"]),
        "visible_world_frames": shown,
        "hidden_world_frames": hidden,
        "cherry_stages": len(stages),
    }


def validate(root=CANDIDATE, *, omitted=(), trees=None):
    warnings = {}
    return {
        **check_birds(root, warnings),
        **check_world(root, warnings, omitted=omitted, trees=trees),
        "warnings": warnings,
    }


if __name__ == "__main__":
    print(json.dumps(validate(), ensure_ascii=False, indent=2))
