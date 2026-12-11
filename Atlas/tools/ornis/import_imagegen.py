"""Extract an ORNIS 5-column × 4-row original sprite sheet on its native alpha.

Run directly, or import import_species from the packaging script. The original
is retained as assets/birds/source/<class key>.png. Rows are read left to right.
"""

import argparse
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

if __package__:
    from .package import ANIMATIONS, ASSETS, publish, read_json, rgba_png_bytes
else:
    from package import ANIMATIONS, ASSETS, publish, read_json, rgba_png_bytes


WORLD = 48
PORTRAIT = 64
GROUND = (24, 42)
FLIGHT = (24, 24)
NEAREST = Image.Resampling.NEAREST

# The maximum resting dimension, in world pixels. Real size differences are
# compressed enough to keep the smallest passerines readable at map scale.
REST_SPANS = {
    "tree_sparrow": 25,
    "brown_eared_bulbul": 32,
    "japanese_tit": 25,
    "oriental_magpie": 39,
    "oriental_turtle_dove": 36,
    "feral_pigeon": 35,
    "daurian_redstart": 26,
    "varied_tit": 26,
    "marsh_tit": 23,
    "azure_winged_magpie": 36,
    "vinous_throated_parrotbill": 25,
    "long_tailed_tit": 28,
    "large_billed_crow": 40,
    "eurasian_nuthatch": 26,
    "oriental_greenfinch": 27,
    "coal_tit": 22,
    "japanese_pygmy_woodpecker": 26,
    "eurasian_jay": 36,
    "brambling": 27,
    "yellow_throated_bunting": 26,
    "warbling_white_eye": 23,
    "carrion_crow": 39,
    "great_spotted_woodpecker": 32,
    "gray_headed_woodpecker": 34,
    "white_backed_woodpecker": 34,
    "ring_necked_pheasant": 41,
    "white_cheeked_starling": 30,
    "bull_headed_shrike": 29,
    "pale_thrush": 31,
    "naumanns_thrush": 32,
    "dusky_thrush": 32,
    "gray_backed_thrush": 31,
    "whites_thrush": 34,
    "chinese_grosbeak": 30,
    "hawfinch": 29,
    "rustic_bunting": 26,
    "meadow_bunting": 27,
    "black_faced_bunting": 26,
    "eurasian_wren": 22,
    "goldcrest": 21,
    "yellow_browed_warbler": 23,
    "eastern_crowned_warbler": 24,
    "barn_swallow": 31,
    "black_naped_oriole": 34,
    "oriental_dollarbird": 35,
    "eurasian_kestrel": 37,
    "white_wagtail": 30,
    "common_kingfisher": 29,
    "eastern_spot_billed_duck": 40,
    "mallard": 40,
}


def foreground(raw):
    rgba = np.array(raw.convert("RGBA"))
    opaque = rgba[:, :, 3]
    # Transparent sheets may carry nonzero RGB in their transparent pixels.
    if np.mean(opaque < 80) > 0.14:
        usable = opaque >= 145
    else:
        rgb = rgba[:, :, :3].astype(np.int16)
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        bg = np.median(border, axis=0)
        dist = np.max(np.abs(rgb - bg), axis=2)
        # Remove only backdrop reached from the outer canvas. White cheeks,
        # wing panels and eye-rings inside a dark outline must remain opaque.
        similar = dist <= max(
            20,
            min(46, float(np.percentile(np.max(np.abs(border - bg), axis=1), 90)) + 10),
        )
        padded = np.pad(np.uint8(similar) * 255, 1, constant_values=255)
        flood = Image.fromarray(padded).copy()
        ImageDraw.floodfill(flood, (0, 0), 127)
        usable = np.asarray(flood)[1:-1, 1:-1] != 127
        usable &= opaque >= 145
    if not 0.015 < usable.mean() < 0.80:
        raise ValueError("Cannot isolate sprite foreground from the sheet backdrop")
    rgba[:, :, 3] = usable.astype(np.uint8) * 255
    rgba[~usable, :3] = 0
    return Image.fromarray(rgba)


def dividers(projection, n):
    """Choose minimum-ink cuts near the grid, preferring the middle of empty gutters."""
    length = len(projection)
    pitch = length / n
    radius = max(1, round(pitch * 0.035))
    density = np.convolve(
        projection.astype(float),
        np.ones(2 * radius + 1) / (2 * radius + 1),
        mode="same",
    )
    norm = max(1.0, float(np.percentile(density, 82)))
    boundaries = [0]
    for i in range(1, n):
        centre = i * pitch
        places = np.arange(
            max(1, round(centre - 0.44 * pitch)),
            min(length, round(centre + 0.44 * pitch) + 1),
        )
        score = density[places] / norm + 0.10 * ((places - centre) / pitch) ** 2
        boundaries.append(int(places[np.argmin(score)]))
    return boundaries + [length]


def isolate(cell, minimum_part=0.025):
    """Remove tiny isolated remnants while retaining separated feet and primaries."""
    alpha = np.asarray(cell.getchannel("A"))
    if not alpha.any():
        raise ValueError("Empty sprite cell")
    # Horizontal runs connected across adjacent scanlines form one outline.
    components = []
    parents = []

    def root(k):
        while k != parents[k]:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    prev = []
    for y, row in enumerate(alpha):
        changes = np.flatnonzero(np.diff(np.r_[False, row > 0, False]))
        current = []
        p = 0
        for lx, rx in changes.reshape(-1, 2):
            left, right = int(lx), int(rx)
            while p < len(prev) and prev[p][1] < left:
                p += 1
            j = p
            labels = []
            while j < len(prev) and prev[j][0] <= right:
                labels.append(root(prev[j][2]))
                j += 1
            if labels:
                label = labels[0]
                for other in labels[1:]:
                    parents[other] = label
            else:
                label = len(parents)
                parents.append(label)
            current.append((left, right, label))
            components.append((y, left, right, label))
        prev = current
    groups = {}
    for y, x, right, label in components:
        k = root(label)
        info = groups.setdefault(k, [0, x, y, right, y + 1])
        info[0] += right - x
        info[1] = min(info[1], x)
        info[2] = min(info[2], y)
        info[3] = max(info[3], right)
        info[4] = max(info[4], y + 1)
    k = max(groups, key=lambda x: groups[x][0])
    area, x0, y0, x1, y1 = groups[k]
    if area < max(12, alpha.size * 0.015):
        raise ValueError("No coherent bird silhouette in cell")
    margin = max(3, round(max(x1 - x0, y1 - y0) * 0.08))
    keep = {
        idx
        for idx, (mass, left, top, right, bottom) in groups.items()
        # Deliberately discard free-floating action strokes and water flecks.
        # Detached anatomy has to be a substantial, nearby part of the bird.
        if mass >= max(3, area * minimum_part)
        and left < x1 + margin
        and right > x0 - margin
        and top < y1 + margin
        and bottom > y0 - margin
    }
    cleaned = np.zeros_like(alpha)
    for y, left, right, label in components:
        if root(label) in keep:
            cleaned[y, left:right] = 255
    mask = Image.fromarray(cleaned)
    result = cell.copy()
    result.putalpha(mask)
    return result.crop(mask.getbbox())


def extract(raw, boxes=None, minimum_part=0.025):
    source = foreground(raw)
    if boxes is None:
        mask = np.asarray(source.getchannel("A")) > 0
        rows = dividers(mask.sum(axis=1), 4)
        boxes = []
        for y0, y1 in itertools.pairwise(rows):
            cols = dividers(mask[y0:y1].sum(axis=0), 5)
            boxes.extend((x0, y0, x1, y1) for x0, x1 in itertools.pairwise(cols))
        # A nonempty cut through a thick column is a truncated character, even
        # when the remaining fragment is large enough to pass cell validation.
        # For an irregular original the artist can supply twenty exact boxes
        # alongside the source in <key>.json without changing the original PNG.
        for n, (x0, y0, x1, y1) in enumerate(boxes):
            region = mask[y0:y1, x0:x1]
            if (
                (x0 and region[:, 0].sum() > max(5, region.shape[0] * 0.085))
                or (
                    x1 < raw.width
                    and region[:, -1].sum() > max(5, region.shape[0] * 0.085)
                )
                or (y0 and region[0].sum() > max(5, region.shape[1] * 0.085))
                or (
                    y1 < raw.height
                    and region[-1].sum() > max(5, region.shape[1] * 0.085)
                )
            ):
                raise ValueError(
                    f"Automatic grid cuts a sprite at cell {n + 1}; supply source/<key>.json boxes"
                )
    if len(boxes) != 20:
        raise ValueError("Expected twenty source boxes in row-major animation order")
    crops = []
    for n, box in enumerate(boxes):
        if not (
            0 <= box[0] < box[2] <= raw.width and 0 <= box[1] < box[3] <= raw.height
        ):
            raise ValueError(f"Source box {n + 1} outside the image: {box}")
        try:
            crops.append(isolate(source.crop(box), minimum_part))
        except ValueError as e:
            raise ValueError(f"Source cell {n + 1}, box {box}: {e}") from e
    return crops, boxes


def alpha_array(sprite):
    return np.asarray(sprite.getchannel("A")) > 0


def extend_tail(sprite, factor, lift=0):
    """Lengthen the isolated thin tail up to its junction with the rump."""
    w, h = sprite.size
    columns = alpha_array(sprite).sum(axis=0)
    junctions = np.flatnonzero(columns > h * 0.235)
    if not len(junctions):
        return sprite
    joint = min(int(junctions[0]), round(w * 0.42))
    if joint < 4:
        return sprite
    longer = round(joint * factor)
    tail = sprite.crop((0, 0, joint, h)).resize((longer, h), NEAREST)
    rise = round(h * lift)
    result = Image.new("RGBA", (w + longer - joint, h + rise))
    if rise:
        for x in range(longer):
            y = round(rise * x / max(1, longer - 1))
            result.paste(tail.crop((x, 0, x + 1, h)), (x, y))
    else:
        result.paste(tail, (0, 0))
    result.paste(sprite.crop((joint, 0, w, h)), (longer, rise))
    return result.crop(result.getchannel("A").getbbox())


def foot_x(mask):
    h, w = mask.shape
    # Infer the near foot from the lowest pixels below the central torso.
    # Long tails and lowered bills at the outer extremes are excluded first.
    region = mask[:, round(w * 0.29) : max(round(w * 0.82), 1)]
    ys, xs = np.nonzero(region)
    if not len(ys):
        return w * 0.52, h - 1
    bottom = int(ys.max())
    near = ys >= bottom - max(1, round(h * 0.045))
    return float(np.median(xs[near])) + round(w * 0.29), bottom


def flight_anchor(mask):
    h, w = mask.shape
    # Use the forward trunk as the anchor. Wing tips travel much farther
    # vertically than the head during a stroke.
    region = mask[:, round(w * 0.61) : max(round(w * 0.87), 1)]
    yy, _xx = np.nonzero(region)
    if len(yy):
        return w * 0.53, float(np.median(yy))
    return w * 0.5, h * 0.5


def frame_at(
    crop,
    scale,
    source_anchor,
    target_anchor,
    size,
    outline_luma,
    tail_alpha=None,
    gold_mark=None,
):
    w, h = crop.size
    ax, ay = source_anchor
    tx, ty = target_anchor
    # Some long tails/bills need a lateral anchor adjustment to fit the cell.
    # Bound the painted dimensions, then retain the desired anchor whenever possible.
    scale = min(scale, (size - 2) / w, (size - 2) / h)
    dims = (max(1, round(w * scale)), max(1, round(h * scale)))
    # Coverage from the original selects each native pixel. Nearest sampling
    # alone can miss a narrow beak or eye. Quantization below restores flat
    # ink clusters and the alpha channel becomes fully binary here.
    small = crop.resize(dims, Image.Resampling.BOX)
    array = np.array(small)
    visible = array[:, :, 3] >= 112
    if tail_alpha:
        # Permit thin, real streamers to survive coverage sampling in the
        # trailing part of the bird only. Final world alpha stays binary.
        edge = round(dims[0] * tail_alpha["width_fraction"])
        visible[:, :edge] = array[:, :edge, 3] >= tail_alpha["coverage"]
    neighbors = np.pad(visible, 1, constant_values=False)
    interior = (
        neighbors[1:-1, 2:]
        & neighbors[1:-1, :-2]
        & neighbors[2:, 1:-1]
        & neighbors[:-2, 1:-1]
    )
    outline = visible & ~interior
    # A coloured one-pixel contour improves pale breast and cheek readability
    # against light ground. Dark source ink keeps its existing colour.
    rgb = array[:, :, :3].astype(float)
    lum = rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    tint = np.minimum(1, outline_luma / np.maximum(lum, 1))
    rgb[outline] *= tint[outline, None]
    if gold_mark:
        # Small peripheral field marks (a goldcrest's crown stripe or a
        # spot-billed duck's bill tip) must survive the one-pixel outline.
        src = np.asarray(crop, dtype=np.int16)
        r, g, b, a = np.moveaxis(src, 2, 0)
        selection = (a > 0) & (r > 153) & (g > 124) & (r - b > 69) & (g - b > 45)
        if selection.any():
            coverage = Image.fromarray(np.uint8(selection) * 255).resize(
                dims, Image.Resampling.BOX
            )
            marked = (np.asarray(coverage) >= gold_mark) & visible
            rgb[marked] = (
                np.median(src[selection, :3], axis=0) * 0.78 + array[marked, :3] * 0.22
            )
    array[:, :, :3] = np.uint8(np.rint(rgb))
    array[:, :, 3] = np.uint8(visible) * 255
    array[~visible, :3] = 0
    small = Image.fromarray(array)
    x = max(1, min(size - dims[0] - 1, round(tx - ax * dims[0] / w)))
    y = max(1, min(size - dims[1] - 1, round(ty - ay * dims[1] / h)))
    frame = Image.new("RGBA", (size, size))
    frame.alpha_composite(small, (x, y))
    return frame


def shared_palette(frames, limit, original_palette=False, accent_inks=()):
    colors = []
    for im in frames:
        a = np.asarray(im)
        colors.append(a[a[:, :, 3] > 0, :3])
    strip = np.concatenate(colors)
    # Padding with a sampled foreground color avoids allocating a palette
    # index to transparent black. One palette spans all nineteen animations.
    pad = (-len(strip)) % 256
    if pad:
        strip = np.concatenate((strip, np.tile(strip[0], (pad, 1))))
    slots = limit - len(accent_inks)
    table = Image.fromarray(strip.reshape((-1, 256, 3))).quantize(
        colors=slots, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    values = table.getpalette()[: slots * 3]
    for swatch in accent_inks:
        values.extend(bytes.fromhex(swatch.lstrip("#")))
    ink = np.asarray(values, dtype=np.int32).reshape(-1, 3)
    result = []
    for frame in frames:
        pixels = np.array(frame)
        visible = pixels[:, :, 3] != 0
        # Assign the exact nearest palette entry. Pillow's RGB lookup-cache
        # rounding changed between versions; explicit ties use the first ink.
        if original_palette:
            cached = frame.convert("RGB").quantize(
                palette=table, dither=Image.Dither.NONE
            )
            pixels[visible, :3] = np.asarray(cached.convert("RGB"))[visible]
        else:
            distances = ((pixels[visible, :3, None].astype(np.int32) - ink.T) ** 2).sum(
                axis=1
            )
            pixels[visible, :3] = ink[np.argmin(distances, axis=1)]
        pixels[~visible, :3] = 0
        result.append(Image.fromarray(pixels))
    return result


def render(
    crops,
    key,
    asset_root=ASSETS,
    original_palette=False,
    accent_inks=(),
    tail_alpha=None,
    gold_mark=None,
):
    cfg_path = asset_root / "palette.json"
    cfg = read_json(cfg_path) if cfg_path.is_file() else {}
    world_count = cfg.get("world_colors", 36)
    portrait_count = cfg.get("portrait_colors", 64)
    outline_luma = cfg.get("outline_luma", 84)
    masks = [alpha_array(c) for c in crops]
    idle_span = float(np.median([max(c.size) for c in crops[:2]]))
    size = REST_SPANS[key] / idle_span
    idle_area = float(np.median([m.sum() for m in masks[:2]]))
    world = []
    for i, (c, mask) in enumerate(zip(crops[:19], masks[:19])):
        # Modest compensation suppresses unintentional scaling in the source,
        # keeping compact sleep and extended flight distinct from resting art.
        ratio = math.sqrt(idle_area / max(1, mask.sum()))
        correction = (
            max(0.89, min(1.14, ratio))
            if i < 15
            else max(0.85, min(1.15, ratio * 1.15))
        )
        anchor = foot_x(mask) if i < 15 else flight_anchor(mask)
        world.append(
            frame_at(
                c,
                size * correction,
                anchor,
                GROUND if i < 15 else FLIGHT,
                WORLD,
                outline_luma,
                tail_alpha,
                gold_mark.get("world") if gold_mark else None,
            )
        )
    world = shared_palette(world, world_count, original_palette, accent_inks)
    portrait = crops[-1]
    w, h = portrait.size
    full = frame_at(
        portrait,
        60 / max(w, h),
        (w / 2, h / 2),
        (32, 32),
        64,
        outline_luma,
        gold_mark=gold_mark.get("portrait") if gold_mark else None,
    )
    frames = world + shared_palette(
        [full],
        portrait_count,
        original_palette,
        accent_inks if gold_mark and gold_mark.get("portrait") else (),
    )
    sheets = {}
    index = 0
    for action, (count, _) in ANIMATIONS.items():
        cell_size = PORTRAIT if action == "portrait" else WORLD
        sheet = Image.new("RGBA", (cell_size * count, cell_size))
        for n in range(count):
            sheet.paste(frames[index], (n * cell_size, 0))
            index += 1
        sheets[action] = sheet
    return sheets


def recipe_signature(asset_root, edits):
    """Tie pixel corrections to the exact geometry and palette they were checked with."""
    path = asset_root / "palette.json"
    cfg = read_json(path) if path.is_file() else {}
    color_params = [
        cfg.get("world_colors", 36),
        cfg.get("portrait_colors", 64),
        cfg.get("outline_luma", 84),
    ]
    geometry = {k: edits[k] for k in ("boxes", "tail_scale", "tail_lift") if k in edits}
    return hashlib.sha256(
        json.dumps([color_params, geometry], sort_keys=True).encode()
    ).hexdigest()


def import_species(profile, actions=None, source=None, asset_root=ASSETS):
    key = profile["key"]
    dest = asset_root / "source" / f"{key}.png"
    raw_path = Path(source) if source else dest
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing original 20-frame sheet: {raw_path}")
    sidecar = dest.with_suffix(".json")
    edits = read_json(sidecar) if sidecar.is_file() else {}
    boxes = edits.get("boxes")
    raw_bytes = raw_path.read_bytes()
    settings_path = asset_root / "original-extractions.json"
    frozen = read_json(settings_path).get(key, {}) if settings_path.is_file() else {}
    original_palette = (
        frozen.get("source_sha256") == hashlib.sha256(raw_bytes).hexdigest()
    )
    with Image.open(io.BytesIO(raw_bytes)) as raw:
        if raw.format != "PNG":
            raise ValueError("The retained original must be a PNG")
        crops, boxes = extract(
            raw, boxes, minimum_part=0.001 if original_palette else 0.025
        )
    if "tail_scale" in edits:
        crops = [
            extend_tail(
                c, edits["tail_scale"], edits.get("tail_lift", 0) if i < 15 else 0
            )
            for i, c in enumerate(crops[:-1])
        ] + crops[-1:]
    sheets = render(
        crops,
        key,
        asset_root,
        original_palette,
        edits.get("world_inks", ()),
        edits.get("tail_alpha"),
        edits.get("gold_mark"),
    )
    for action, coordinates in edits.get("clear_pixels", {}).items():
        for x, y in coordinates:
            sheets[action].putpixel((x, y), (0, 0, 0, 0))
    if original_palette and frozen.get("recipe_sha256") == recipe_signature(
        asset_root, edits
    ):
        for action, adjustments in frozen.get("palette_ties", {}).items():
            for x, y, rgb in adjustments:
                sheets[action].putpixel((x, y), (*bytes.fromhex(rgb), 255))
    selected = list(actions or sheets)
    if set(selected) - sheets.keys():
        raise ValueError("Unknown action")
    if source is not None and raw_path.resolve() != dest.resolve():
        publish(dest, raw_bytes)
    for name in selected:
        target = asset_root / "sprites" / key / f"{name}.png"
        if target.is_file():
            try:
                with Image.open(target) as existing:
                    current = sheets[name]
                    if (
                        existing.mode == current.mode
                        and existing.size == current.size
                        and existing.tobytes() == current.tobytes()
                    ):
                        # Pillow/zlib versions can encode identical RGBA pixels as different PNG bytes.
                        continue
            except OSError:
                pass  # Replace an unreadable previous render from the retained source.
        publish(target, rgba_png_bytes(sheets[name]))
    return boxes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--species",
        nargs="+",
        help="Class key, internal ID, Korean name or zero-based class index",
    )
    cli.add_argument(
        "--source",
        type=Path,
        help="Import a PNG and retain it under the canonical key (single species)",
    )
    cli.add_argument("--action", "--animation", nargs="+", choices=ANIMATIONS)
    cli.add_argument(
        "--asset-root",
        type=Path,
        default=ASSETS,
        help="Alternate isolated asset directory",
    )
    args = cli.parse_args()
    profiles = read_json(args.asset_root / "profiles.json")["species"]
    if args.species:
        lookup = {
            alias: r
            for r in profiles
            for alias in (r["key"], str(r["index"]), r["species_id"], r["ko"])
        }
        unknown = set(args.species) - lookup.keys()
        if unknown:
            cli.error("Unknown species: " + ", ".join(sorted(unknown)))
        keys = {lookup[sp]["key"] for sp in args.species}
        profiles = [r for r in profiles if r["key"] in keys]
    if args.source and len(profiles) != 1:
        cli.error("--source requires exactly one species")
    for profile in profiles:
        import_species(profile, args.action, args.source, args.asset_root)
        print(profile["key"])


if __name__ == "__main__":
    main()
