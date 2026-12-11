"""Extract original 2×2 seasonal masters into native ORNIS sheets and an independent atlas."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

if __package__:
    from .ornis.package import ROOT, publish, rgba_png_bytes
else:
    from ornis.package import ROOT, publish, rgba_png_bytes


SEASONS = ("spring", "summer", "autumn", "winter")
KOREAN_SEASONS = ("봄", "여름", "가을", "겨울")
SPEC = ROOT / "assets/world/ornis-world-asset-list.csv"
WORLD = ROOT / "assets/world"
REVIEW = ROOT.parent / "build/ornis-check/world-review"
NEAREST = Image.Resampling.NEAREST
BOX = Image.Resampling.BOX
TILES = "바닥"
OVERLAYS = "계절 효과"
BRANCHES = {"high_perch", "overwater_perch"}
SNOW = {"ground_snow", "object_snow", "shore_ice"}


def read_catalog(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["분류"] != "편집 도구"]
    catalog = {}
    for row in rows:
        key = row["에셋 키"]
        if key in catalog or not re.fullmatch(r"[a-z][a-z0-9_]+", key):
            raise ValueError(f"Invalid or duplicate asset key {key}")
        if key == "object_snow":
            w, h = 48, 56
        else:
            w, h = map(int, row["권장 크기(px)"].split("×"))
        descriptions = dict(zip(SEASONS, (row[s] for s in KOREAN_SEASONS)))
        visibility = {}
        for season, state in descriptions.items():
            if "숨김" in state and "또는" not in state:
                visibility[season] = "hidden"
            elif key in SNOW or any(
                token in state for token in ("선택", "때만", "또는 숨김")
            ):
                visibility[season] = "optional"
            else:
                visibility[season] = "shown"
        if key == "floating_leaves":
            visibility["autumn"] = "optional"
        catalog[key] = {
            "label": row["한글 이름"],
            "category": row["분류"],
            "size": [w, h],
            "placement": row["배치 방식"],
            "priority": row["제작 순서"],
            "descriptions": descriptions,
            "visibility": visibility,
            "species": [int(i) for i in row["배치 예시 종(모델 인덱스)"].split()],
        }
    return catalog


def cells(image):
    w, h = image.size
    return [
        (i % 2 * w // 2, i // 2 * h // 2, (i % 2 + 1) * w // 2, (i // 2 + 1) * h // 2)
        for i in range(4)
    ]


def edge_samples(a):
    return np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))


def unmatte(image, mode="auto"):
    """Remove only edge-connected white backing. Enclosed snow/highlights survive."""
    array = np.asarray(image)
    alpha = array[:, :, 3]
    edge = edge_samples(array)
    if mode == "glow":
        # An edge-connected flood cannot reach a white glow inside a forked
        # crown. The original cool snow and green leaves have stronger chroma.
        rgb = array[:, :, :3]
        erase = ((rgb.min(axis=2) > 199) & (np.ptp(rgb, axis=2) < 27)) | (alpha < 170)
        result = array.copy()
        result[erase] = 0
        return Image.fromarray(result)
    if mode == "keep" or (mode == "auto" and np.mean(edge[:, 3] < 96) > 0.66):
        return image
    rgb = array[:, :, :3]
    light = (rgb.min(axis=2) >= 237) & (np.ptp(rgb, axis=2) <= 15)
    candidate = light | (alpha < 64)
    # Some generators bake a pale two-colour checkerboard into opaque RGB.
    # Only adopt inferred swatches when they explain most perimeter pixels.
    if np.mean(edge[:, 3] >= 200) > 0.85:
        edge_rgb = edge[:, :3]
        neutral = (np.ptp(edge_rgb, axis=1) < 12) & (edge_rgb.min(axis=1) >= 165)
        if neutral.mean() > 0.8:
            values, counts = np.unique(edge_rgb[neutral], axis=0, return_counts=True)
            common = np.argsort(counts)[-2:]
            if counts[common].sum() / len(edge) > 0.76:
                for swatch in values[common]:
                    candidate |= (
                        np.max(np.abs(rgb.astype("int16") - swatch), axis=2) <= 5
                    )
    if mode == "auto" and np.mean(edge_samples(candidate)) < 0.69:
        return image
    # Apply the fill from one transparent ring around all four sides. The fill
    # class must also include transparent pixels inside the source image.
    field = np.pad(candidate.astype("uint8"), 1, constant_values=1)
    flood = Image.fromarray(field).copy()
    ImageDraw.floodfill(flood, (0, 0), 2)
    result = array.copy()
    result[np.asarray(flood)[1:-1, 1:-1] == 2] = 0
    return Image.fromarray(result)


def tile_content(image):
    """Discard only uniform outside gutters surrounding an actual textured swatch."""
    a = np.asarray(image)
    rgb = a[:, :, :3]
    content = (a[:, :, 3] >= 180) & ~(
        (rgb.min(axis=2) >= 242) & (np.ptp(rgb, axis=2) <= 10)
    )
    if (edge_samples(content)).mean() < 0.85:
        yy = np.flatnonzero(content.mean(axis=1) > 0.40)
        xx = np.flatnonzero(content.mean(axis=0) > 0.40)
        if len(xx) > image.width * 0.30 and len(yy) > image.height * 0.30:
            image = image.crop(
                (int(xx[0]), int(yy[0]), int(xx[-1] + 1), int(yy[-1] + 1))
            )
    if np.mean(np.asarray(image)[:, :, 3] < 220) > 0.02:
        raise ValueError("Ground swatch contains transparent holes; check the crop")
    return image.convert("RGB").convert("RGBA")


def native(image, size, cutoff=104, colors=32, ground=False, contrast=1):
    """Use covered source color and binary coverage at the final pixel grid."""
    # Premultiplied area sampling preserves the colours of thin branch/stem edges.
    scaled = image.convert("RGBa").resize(size, BOX).convert("RGBA")
    a = np.array(scaled)
    if ground:
        # Large hand-painted textures otherwise lose the separation between
        # adjacent blades and pebbles when projected onto a 16px tile.
        rgb = scaled.convert("RGB").filter(
            ImageFilter.UnsharpMask(radius=0.9, percent=115, threshold=2)
        )
        a[:, :, :3] = np.asarray(rgb)
        if contrast != 1:
            values = a[:, :, :3].astype("float32")
            mean = values.mean(axis=(0, 1))
            a[:, :, :3] = np.clip(
                np.rint(mean + (values - mean) * contrast), 0, 255
            ).astype("uint8")
    visible = a[:, :, 3] >= cutoff
    if np.any(visible):
        swatch = Image.fromarray(a[:, :, :3][visible].reshape(-1, 1, 3))
        palette = swatch.quantize(colors=colors, dither=Image.Dither.NONE)
        a[:, :, :3][visible] = np.asarray(palette.convert("RGB")).reshape(-1, 3)
    a[:, :, 3] = visible.astype("uint8") * 255
    a[~visible] = 0
    return Image.fromarray(a)


def cropped_prop(image, key, override):
    alpha = image.getchannel("A")
    box = alpha.point(lambda v: 255 if v >= 110 else 0).getbbox()
    if not box:
        return None
    if np.mean(edge_samples(np.asarray(alpha)) >= 120) > 0.8 and not override.get(
        "allowOpaque"
    ):
        raise ValueError(
            "Object still has an opaque rectangular backing; check the source"
        )
    left, top = box[:2]
    image = image.crop(box)
    a = np.asarray(image)[:, :, 3] >= 112
    h, w = a.shape
    if "sourceAnchor" in override:
        ox, oy = override["sourceAnchor"]
        return image, (ox - left, oy - top)
    if key in BRANCHES:
        # The mounting end of a side branch is identified by its local mass.
        band = max(1, w // 7)
        mount_left = a[:, :band].sum() >= a[:, -band:].sum()
        y, _ = np.nonzero(a[:, :band] if mount_left else a[:, -band:])
        return image, (0 if mount_left else w, float(np.median(y)) + 0.5)
    if key in {"twig_branch", "hanging_nest", "mud_nest"}:
        return image, (w / 2, 0 if key != "twig_branch" else h / 2)
    if key in {
        "floating_petals",
        "floating_leaves",
        "fallen_leaves",
        "object_snow",
        "ground_snow",
        "shore_ice",
        "blossom",
        "mast",
        "cone",
        "aquatic_plants",
    }:
        return image, (w / 2, h / 2)
    # Root the trunk/stem in its lowest occupied band; using the crown's
    # bounding-box midpoint would move the trunk as leaves change.
    base = a[max(0, int(h * 0.94)) :]
    x = np.nonzero(base)[1]
    return image, (float(np.median(x)) + 0.5 if x.size else w / 2, h)


def aligned_frames(props, size, overrides, key):
    w, h = size
    available = [p for p in props if p]
    if not available:
        raise ValueError("All four source seasons are blank")
    extents = [(ax, im.width - ax, ay, im.height - ay) for im, (ax, ay) in available]
    left, right, up, down = np.max(extents, axis=0)
    pad = int(min(size) >= 24)
    rw, rh = w - 2 * pad, h - 2 * pad
    # A single scale and output anchor apply to the entire year. Gaps and
    # seasonal changes in the original silhouettes are kept at this scale.
    factor = min(rw / max(1, left + right), rh / max(1, up + down))
    if "anchor" in overrides:
        ax, ay = overrides["anchor"]
    else:
        ax = round(pad + left * factor + (rw - (left + right) * factor) * 0.5)
        if down == 0:
            ay = h - pad
        elif up == 0:
            ay = pad
        else:
            ay = round(pad + up * factor + (rh - (up + down) * factor) * 0.5)
    frames = []
    for season, prop in zip(SEASONS, props):
        result = Image.new("RGBA", size)
        if prop is not None:
            im, (ox, oy) = prop
            sw, sh = max(1, round(im.width * factor)), max(1, round(im.height * factor))
            x, y = round(ax - ox * sw / im.width), round(ay - oy * sh / im.height)
            x, y = min(max(x, 0), w - sw), min(max(y, 0), h - sh)
            settings = overrides.get("seasons", {}).get(season, {})
            tiny = native(
                im,
                (sw, sh),
                settings.get("cutoff", overrides.get("cutoff", 90)),
                overrides.get("colors", 32),
            )
            if not tiny.getbbox():
                raise ValueError(f"{key} {season} disappeared at native size")
            result.paste(tiny, (x, y))
        frames.append(result)
    return frames, [ax, ay]


def extract(source, key, meta, overrides):
    ground = meta["category"] == TILES
    size = tuple(meta["size"])
    props = []
    with Image.open(source) as raw:
        image = raw.convert("RGBA")
    boxes = dict(zip(SEASONS, cells(image)))
    for season in SEASONS:
        if meta["visibility"][season] == "hidden":
            props.append(None)
            continue
        opts = overrides.get("seasons", {}).get(season, {})
        region = opts.get("crop", boxes[opts.get("sourceSeason", season)])
        if not (
            0 <= region[0] < region[2] <= image.width
            and 0 <= region[1] < region[3] <= image.height
        ):
            raise ValueError(f"{key} {season} crop falls outside the source")
        cell = image.crop(region)
        crop = opts.get("sourceWindow", overrides.get("sourceWindow"))
        if crop:
            cell = cell.crop(tuple(round(k * r) for k, r in zip(crop, cell.size * 2)))
        if not ground:
            cell = unmatte(cell, opts.get("matte", overrides.get("matte", "auto")))
        # Use a coloured original of the same object when the winter master
        # has painted snow baked into it. Snow depth is a separate map layer.
        if opts.get("grade") == "cool-dry":
            a = np.array(cell)
            rgb = a[:, :, :3].astype("float32")
            luminance = rgb @ np.array([0.27, 0.58, 0.15], dtype="float32")
            a[:, :, :3] = np.clip(
                np.rint(
                    rgb * 0.74
                    + luminance[:, :, None] * 0.26
                    + np.array([-4.0, -2.0, 5.0])
                ),
                0,
                255,
            ).astype("uint8")
            cell = Image.fromarray(a)
        elif opts.get("grade") == "bare-wood":
            # Keep the unleafed winter skeleton. Replace the painted snow
            # highlight with a bark swatch sampled from this same original.
            a = np.array(cell)
            rgb = a[:, :, :3].astype("int16")
            red, green, blue = rgb.transpose(2, 0, 1)
            brown = (
                (a[:, :, 3] > 180)
                & (red > green + 4)
                & (red > blue - 4)
                & (red > 65)
                & (red < 170)
            )
            if not brown.any():
                raise ValueError(f"{key}: no source bark found for a winter wood grade")
            wood = np.median(rgb[brown], axis=0)
            where = (
                (a[:, :, 3] > 55)
                & (red > 137)
                & (green > 140)
                & (blue >= red - 7)
                & (blue >= green - 5)
            )
            brightness = (rgb[where].mean(axis=1) - 175) * 0.18
            a[:, :, :3][where] = np.clip(wood + brightness[:, None], 0, 255).astype(
                "uint8"
            )
            cell = Image.fromarray(a)
        if ground:
            swatch = tile_content(cell)
            window = opts.get("window", overrides.get("window"))
            if window:
                swatch = swatch.crop(
                    tuple(round(k * r) for k, r in zip(window, swatch.size * 2))
                )
            props.append(
                native(
                    swatch,
                    size,
                    colors=opts.get("colors", overrides.get("colors", 20)),
                    ground=True,
                    contrast=opts.get("contrast", overrides.get("contrast", 0.79)),
                )
            )
            continue
        prop = cropped_prop(cell, key, opts)
        if prop is None and meta["visibility"][season] == "shown":
            raise ValueError(f"{key} {season} is missing on the master")
        props.append(prop)
    if ground:
        return props, [0, 0]
    return aligned_frames(props, size, overrides, key)


def make_sheet(frames):
    w, h = frames[0].size
    result = Image.new("RGBA", (2 * w, 2 * h))
    for i, frame in enumerate(frames):
        result.paste(frame, (i % 2 * w, i // 2 * h))
    return result


def write_once(path, content):
    if not path.exists() or path.read_bytes() != content:
        publish(path, content)


def cherry_bloom_sheet(source, dest, reference, review=None):
    """Register spring bud, early, full and petal-fall stages to the published cherry tree."""
    w, h = reference["size"]
    ax, ay = reference["anchor"]
    with Image.open(dest / reference["sheet"]) as sheet:
        full = sheet.crop((0, 0, w, h))
    with Image.open(source) as raw:
        image = raw.convert("RGBA")
    props = [
        cropped_prop(unmatte(image.crop(box)), "cherry_tree", {})
        for box in cells(image)
    ]
    if not all(props):
        raise ValueError("The cherry bloom sheet requires four complete source trees")
    original, _ = props[2]
    left, top, right, bottom = full.getchannel("A").getbbox()
    scale = min((right - left) / original.width, (bottom - top) / original.height)
    # Reserve identical root coordinates in every frame. The permitted canopy
    # width depends on which side of the asymmetrical trunk it falls on.
    for art, (root_x, root_y) in props:
        scale = min(
            scale,
            (ax - 1) / max(1, root_x),
            (w - 1 - ax) / max(1, art.width - root_x),
            (ay - 1) / max(1, root_y),
        )
    frames = []
    for i, (art, (root_x, _root_y)) in enumerate(props):
        if i == 2:
            frames.append(full)
            continue
        width = max(1, round(art.width * scale))
        height = max(1, round(art.height * scale))
        frame = Image.new("RGBA", (w, h))
        frame.paste(
            native(art, (width, height), cutoff=54),
            (round(ax - root_x * width / art.width), ay - height),
        )
        frames.append(frame)
    result = make_sheet(frames)
    write_once(dest / "cherry-bloom.png", rgba_png_bytes(result))
    if review:
        board = Image.new("RGB", (w * 4 * 4, (h + 6) * 4 + 14), "#a8b5a1")
        pen = ImageDraw.Draw(board)
        for i, (label, frame) in enumerate(
            zip(("buds", "early", "full", "petal-fall"), frames)
        ):
            large = frame.resize((w * 4, h * 4), NEAREST)
            board.paste(large, (i * w * 4, 12), large)
            pen.text((i * w * 4 + 4, 2), label, fill="#223e34")
        board.save(review / "cherry-bloom-4x.png")
    return result


def pack(dest, assets):
    width = 512
    x = y = row_height = 0
    tiles = {}
    # Keep the four seasons adjacent but leave a transparent gutter between
    # atlas entries to isolate texture sampling.
    for key in sorted(
        assets, key=lambda k: (-assets[k]["size"][1], -assets[k]["size"][0], k)
    ):
        meta = assets[key]
        w, h = meta["size"]
        if x + 2 * (w + 2) > width:
            x, y, row_height = 0, y + row_height, 0
        meta["frames"] = {}
        for i, season in enumerate(SEASONS):
            meta["frames"][season] = [
                x + 1 + i % 2 * (w + 2),
                y + 1 + i // 2 * (h + 2),
                w,
                h,
            ]
        tiles[key] = dest / meta["sheet"]
        x += 2 * (w + 2)
        row_height = max(row_height, 2 * (h + 2))
    height = 2 ** math.ceil(math.log2(max(1, y + row_height)))
    atlas = Image.new("RGBA", (width, height))
    for key, sheet in tiles.items():
        with Image.open(sheet) as src:
            for season, box in zip(SEASONS, cells(src)):
                rect = assets[key]["frames"][season]
                atlas.paste(src.crop(box), tuple(rect[:2]))
    write_once(dest / "atlas.png", rgba_png_bytes(atlas))
    manifest = {
        "schemaVersion": 1,
        "seasons": list(SEASONS),
        "atlas": "atlas.png",
        "atlasSize": [width, height],
        "assets": assets,
    }
    write_once(
        dest / "manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(),
    )
    return manifest


def validate(manifest, dest):
    """Read the published PNGs back and compare native pixels with every packed cell."""
    counts = {
        "assets": 0,
        "frames": 0,
        "paintedFrames": 0,
        "hiddenFrames": 0,
        "optionalEmptyFrames": 0,
        "identicalPaintedSeasons": [],
    }
    with Image.open(dest / manifest["atlas"]) as atlas:
        if atlas.mode != "RGBA" or list(atlas.size) != manifest["atlasSize"]:
            raise ValueError("Published atlas format/size mismatch")
        occupied = Image.new("1", atlas.size)
        for key, meta in manifest["assets"].items():
            counts["assets"] += 1
            w, h = meta["size"]
            if not (0 <= meta["anchor"][0] <= w and 0 <= meta["anchor"][1] <= h):
                raise ValueError(f"{key}: anchor outside the native frame")
            with Image.open(dest / meta["sheet"]) as sheet:
                if sheet.mode != "RGBA" or sheet.size != (w * 2, h * 2):
                    raise ValueError(f"{key}: invalid native sheet")
                seen = {}
                for season, box in zip(SEASONS, cells(sheet)):
                    x, y, rw, rh = meta["frames"][season]
                    rect = (x, y, x + rw, y + rh)
                    if (
                        (rw, rh) != (w, h)
                        or x < 0
                        or y < 0
                        or rect[2] > atlas.width
                        or rect[3] > atlas.height
                        or occupied.crop(rect).getbbox()
                    ):
                        raise ValueError(
                            f"{key} {season}: overlapping or invalid atlas rectangle"
                        )
                    occupied.paste(255, rect)
                    frame = sheet.crop(box)
                    if frame.tobytes() != atlas.crop(rect).tobytes():
                        raise ValueError(f"{key} {season}: sheet and atlas differ")
                    alpha = frame.getchannel("A")
                    if any(alpha.histogram()[1:255]):
                        raise ValueError(
                            f"{key} {season}: partial alpha at native resolution"
                        )
                    if meta["category"] == TILES and alpha.getextrema() != (255, 255):
                        raise ValueError(f"{key} {season}: transparent ground")
                    bounds = alpha.getbbox()
                    if (list(bounds) if bounds else None) != meta["bounds"][season]:
                        raise ValueError(f"{key} {season}: manifest bounds mismatch")
                    visibility = meta["visibility"][season]
                    if (visibility == "hidden" and bounds) or (
                        visibility == "shown" and not bounds
                    ):
                        raise ValueError(f"{key} {season}: wrong seasonal visibility")
                    counts["frames"] += 1
                    if bounds:
                        counts["paintedFrames"] += 1
                        digest = hashlib.sha256(frame.tobytes()).digest()
                        if digest in seen:
                            counts["identicalPaintedSeasons"].append(
                                [key, seen[digest], season]
                            )
                        seen[digest] = season
                    elif visibility == "hidden":
                        counts["hiddenFrames"] += 1
                    else:
                        counts["optionalEmptyFrames"] += 1
    return counts


def review_sheets(manifest, dest, output, bird_dir):
    output.mkdir(parents=True, exist_ok=True)
    keys = list(manifest["assets"])
    with Image.open(bird_dir / "sprites/tree_sparrow/idle.png") as src:
        bird = src.crop((0, 0, 48, 48))
    for page in range(0, len(keys), 7):
        group = keys[page : page + 7]
        # First panel shows true map scale beside a native 48px passerine
        # sheet. The enlarged panels use the exact published atlas rectangles.
        board = Image.new("RGB", (148 + 4 * 204, 23 + len(group) * 97), "#eeeade")
        pen = ImageDraw.Draw(board)
        for i, season in enumerate(SEASONS):
            pen.text((150 + 204 * i, 5), season, fill="#263831")
        with Image.open(dest / manifest["atlas"]) as atlas:
            for j, key in enumerate(group):
                meta = manifest["assets"][key]
                y = 22 + 97 * j
                pen.text((4, y + 4), key, fill="#293a31")
                for i, season in enumerate(SEASONS):
                    x = 148 + 204 * i
                    pen.rectangle(
                        (x, y, x + 201, y + 93),
                        fill="#9fae9b" if i % 2 == 0 else "#bac5b7",
                    )
                    rx, ry, w, h = meta["frames"][season]
                    frame = atlas.crop((rx, ry, rx + w, ry + h))
                    board.paste(frame, (x + 8, y + 78 - h), frame)
                    board.paste(bird, (x + max(12, w - 9), y + 78 - 42), bird)
                    zoom = min(4, (201 - max(w + 36, 63)) // w, 90 // h)
                    zoom = max(1, zoom)
                    large = frame.resize((w * zoom, h * zoom), NEAREST)
                    board.paste(
                        large, (x + 197 - large.width, y + 81 - large.height), large
                    )
                    if not frame.getbbox():
                        pen.text((x + 100, y + 36), "hidden", fill="#435343")
        board.save(output / f"world-{page // 7 + 1:02d}.png")
        # Dedicated real 4× comparison for even the tallest tree or structure.
        cw = max(160, 4 * max(manifest["assets"][k]["size"][0] for k in group) + 12)
        heights = [4 * manifest["assets"][k]["size"][1] + 24 for k in group]
        board = Image.new("RGB", (4 * cw, sum(heights)), "#c2c6b5")
        pen = ImageDraw.Draw(board)
        for j, key in enumerate(group):
            with Image.open(dest / manifest["assets"][key]["sheet"]) as sheet:
                for i, (season, box) in enumerate(zip(SEASONS, cells(sheet))):
                    frame = sheet.crop(box).resize(
                        ((box[2] - box[0]) * 4, (box[3] - box[1]) * 4), NEAREST
                    )
                    ch = heights[j]
                    px, py = i * cw, sum(heights[:j])
                    pen.text((px + 2, py + 1), f"{key} / {season}", fill="#293a31")
                    board.paste(
                        frame,
                        (px + (cw - frame.width) // 2, py + ch - 4 - frame.height),
                        frame,
                    )
        board.save(output / f"world-{page // 7 + 1:02d}-4x.png")
    required = {
        "short_grass",
        "open_water",
        "shallow_water",
        "cherry_tree",
        "overwater_perch",
    }
    if required <= manifest["assets"].keys():
        world_scene(manifest, dest, output, bird_dir)


def world_scene(manifest, dest, output, bird_dir):
    """Compare seasons in one unchanged scene using only the two published atlases' art."""
    w, h = 176, 118
    layout = Image.new("RGB", (2 * w, 2 * (h + 14)), "#eeeade")
    pen = ImageDraw.Draw(layout)
    with Image.open(dest / manifest["atlas"]) as atlas:
        for i, season in enumerate(SEASONS):
            scene = Image.new("RGBA", (w, h))

            def part(key, x, y, anchor=True, target=scene, frame_season=season):
                if key not in manifest["assets"]:
                    return
                meta = manifest["assets"][key]
                rx, ry, rw, rh = meta["frames"][frame_season]
                art = atlas.crop((rx, ry, rx + rw, ry + rh))
                ax, ay = meta["anchor"] if anchor else (0, 0)
                target.alpha_composite(art, (x - ax, y - ay))

            for y in range(0, h, 16):
                for x in range(0, w, 16):
                    edge = 64 if 48 <= x < 144 else 80
                    key = (
                        "short_grass"
                        if y < edge
                        else "shallow_water"
                        if y == edge
                        else "open_water"
                    )
                    part(key, x, y, False)
            part("conifer_tree", 150, 49)
            part("cherry_tree", 41, 61)
            part("dense_scrub", 84, 53)
            part("fallen_leaves", 42, 63)
            part("reed_clump", 160, 85)
            part("crevice_rock", 81, 79)
            part("overwater_perch", 58, 76)
            if season == "spring":
                part("floating_petals", 48, 84)
            if season == "autumn":
                part("floating_leaves", 51, 84)
            for key, x, y in [
                ("tree_sparrow", 23, 65),
                ("common_kingfisher", 80, 73),
                ("mallard", 150, 76),
            ]:
                with Image.open(bird_dir / f"sprites/{key}/idle.png") as sheet:
                    scene.alpha_composite(sheet.crop((0, 0, 48, 48)), (x - 24, y - 42))
            dx = (i % 2) * w
            dy = (i // 2) * (h + 14)
            pen.text((dx + 3, dy), season, fill="#20352d")
            layout.paste(scene, (dx, dy + 14))
    layout.save(output / "scene-1x.png")
    layout.resize((layout.width * 4, layout.height * 4), NEAREST).save(
        output / "scene-4x.png"
    )


def run(source_dir, dest, *, spec=SPEC, selects=(), partial=False, review=None):
    catalog = read_catalog(spec)
    unknown = set(selects) - catalog.keys()
    if unknown:
        raise ValueError("Unknown assets: " + ", ".join(sorted(unknown)))
    missing = [k for k in catalog if not (source_dir / f"{k}.png").is_file()]
    if missing and not partial:
        raise ValueError("Missing masters: " + ", ".join(missing))
    missing_selection = set(selects) & set(missing)
    if missing_selection:
        raise ValueError(
            "Missing selected masters: " + ", ".join(sorted(missing_selection))
        )
    configs = source_dir / "import.json"
    recipes = (
        json.loads(configs.read_text(encoding="utf-8")) if configs.exists() else {}
    )
    if recipes.keys() - catalog.keys():
        raise ValueError("Unknown keys in world source/import.json")
    prior_path = dest / "manifest.json"
    prior = (
        json.loads(prior_path.read_text(encoding="utf-8"))["assets"]
        if prior_path.exists()
        else {}
    )
    assets = {}
    for key, meta in catalog.items():
        if key in missing:
            continue
        path = source_dir / f"{key}.png"
        sheet = f"sprites/{key}.png"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cfg = recipes.get(key, {})
        recipe_hash = hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode()
        ).hexdigest()
        old = prior.get(key, {})
        if (
            selects
            and key not in selects
            and old.get("sourceSha256") == digest
            and old.get("recipeSha256") == recipe_hash
            and (dest / sheet).is_file()
            and all(old.get(k) == v for k, v in meta.items())
        ):
            assets[key] = old
            continue
        try:
            frames, anchor = extract(path, key, meta, cfg)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        write_once(dest / sheet, rgba_png_bytes(make_sheet(frames)))
        assets[key] = dict(
            meta,
            sheet=sheet,
            anchor=anchor,
            source=f"source/{key}.png",
            sourceSha256=digest,
            recipeSha256=recipe_hash,
            bounds={
                s: list(f.getbbox()) if f.getbbox() else None
                for s, f in zip(SEASONS, frames)
            },
        )
    if not assets:
        raise ValueError("No source masters are available")
    manifest = pack(dest, assets)
    counts = validate(manifest, dest)
    if review:
        review_sheets(manifest, dest, review, ROOT / "assets/birds")
        write_once(
            review / "pixel-checks.json", (json.dumps(counts, indent=2) + "\n").encode()
        )
    companion = source_dir.parent / "variation-source/cherry-bloom.png"
    if "cherry_tree" in assets and companion.is_file():
        cherry_bloom_sheet(companion, dest, assets["cherry_tree"], review)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=WORLD / "source")
    cli.add_argument("--output", type=Path, default=WORLD)
    cli.add_argument(
        "--asset",
        action="append",
        default=[],
        help="Rebuild a specific asset and the atlas; repeat to select more.",
    )
    cli.add_argument(
        "--allow-partial",
        action="store_true",
        help="Stage the currently available masters while production is in progress.",
    )
    cli.add_argument(
        "--review",
        nargs="?",
        const=REVIEW,
        type=Path,
        help="Write visual QA pages with a native 48px bird.",
    )
    args = cli.parse_args()
    try:
        result = run(
            args.source,
            args.output,
            selects=args.asset,
            partial=args.allow_partial,
            review=args.review,
        )
    except (OSError, ValueError) as err:
        cli.exit(1, f"{err}\n")
    print(
        f"{len(result['assets'])} environmental assets, {len(SEASONS)} seasons, atlas {result['atlasSize']}"
    )
