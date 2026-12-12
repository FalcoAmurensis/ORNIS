"""Assemble the offline ORNIS releases directly from the untrimmed source sheets."""

import base64
import csv
import hashlib
import io
import json
import os
import struct
import zlib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "birds"
TEMPLATES = Path(__file__).parent
PREVIEWS = ROOT / "previews"
# Frame rate is intentionally independent of visit timing and movement speed.
ANIMATIONS = {
    "idle": (2, 2),
    "move": (4, 7),
    "sleep": (1, 1),
    "drink": (3, 3),
    "peck": (2, 5),
    "preen": (3, 4),
    "fly": (4, 9),
    "portrait": (1, 1),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def publish(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(content)
    os.replace(temp, path)


def json_bytes(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode()


def rgba_png_bytes(image):
    """Encode native RGBA with the original sheet compressor across the tested Pillow builds."""
    if image.mode != "RGBA":
        raise ValueError("Expected an 8-bit RGBA image")
    # Pillow 9 and 13 select identical scanline filters but bundle different
    # DEFLATE implementations. Keep their filter selection and explicitly use
    # the original encoder's zlib parameters so source-derived PNG hashes match.
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", compress_level=9)
        png = buffer.getvalue()
    cursor = 8
    compressed = bytearray()
    while cursor < len(png):
        size = struct.unpack_from(">I", png, cursor)[0]
        if png[cursor + 4 : cursor + 8] == b"IDAT":
            compressed.extend(png[cursor + 8 : cursor + 8 + size])
        cursor += size + 12
    compressor = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_FILTERED)
    payload = compressor.compress(zlib.decompress(compressed)) + compressor.flush()

    def chunk(name, data):
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data))
        )

    header = struct.pack(">IIBBBBB", image.width, image.height, 8, 6, 0, 0, 0)
    blocks = [png[:8], chunk(b"IHDR", header)]
    for start in range(0, len(payload), 65536):
        blocks.append(chunk(b"IDAT", payload[start : start + 65536]))
    blocks.append(chunk(b"IEND", b""))
    return b"".join(blocks)


def sheet_digest(row):
    digest = hashlib.sha256()
    for action in ANIMATIONS:
        with Image.open(ASSETS / row["sheets"][action]) as image:
            digest.update(image.tobytes())
    return digest.hexdigest()


def pack():
    roster = read_json(ASSETS / "profiles.json")["species"]
    species = []
    n = len(roster)
    atlas_width = 1536
    portraits_per_row = atlas_width // 64
    world_per_row = atlas_width // 48
    portrait_rows = (n + portraits_per_row - 1) // portraits_per_row
    world_count = sum(
        count for name, (count, _) in ANIMATIONS.items() if name != "portrait"
    )
    atlas = Image.new(
        "RGBA",
        (
            atlas_width,
            portrait_rows * 64
            + ((n * world_count + world_per_row - 1) // world_per_row) * 48,
        ),
    )
    cell = 0
    for row in roster:
        key = row["key"]
        item = {
            name: row[name]
            for name in (
                "index",
                "key",
                "ko",
                "scientific",
                "species_id",
                "native_index",
                "plumage",
                "silhouette",
                "field_marks",
            )
        }
        item.update(frames={}, sheets={})
        for name, (count, _) in ANIMATIONS.items():
            size = 64 if name == "portrait" else 48
            path = Path("sprites", key, name + ".png")
            with Image.open(ASSETS / path) as sheet:
                if sheet.size != (size * count, size) or sheet.mode != "RGBA":
                    raise ValueError(f"Incorrect RGBA sheet dimensions or mode: {path}")
                frames = []
                for i in range(count):
                    if name == "portrait":
                        x, y = (
                            row["index"] % portraits_per_row * 64,
                            row["index"] // portraits_per_row * 64,
                        )
                    else:
                        x, y = (
                            cell % world_per_row * 48,
                            portrait_rows * 64 + cell // world_per_row * 48,
                        )
                        cell += 1
                    atlas.paste(sheet.crop((i * size, 0, (i + 1) * size, size)), (x, y))
                    frames.append([x, y, size, size])
            item["frames"][name] = frames
            item["sheets"][name] = path.as_posix()
        species.append(item)
    dest = ASSETS / "atlas"
    dest.mkdir(parents=True, exist_ok=True)
    publish(dest / "birds.png", rgba_png_bytes(atlas))
    manifest = {
        "version": 2,
        "art_source": "ImageGen",
        "world_size": 48,
        "portrait_size": 64,
        "atlas": "atlas/birds.png",
        "species": species,
        "animations": {
            name: {
                "count": count,
                "fps": fps,
                "anchor": [32, 32]
                if name == "portrait"
                else [24, 24 if name == "fly" else 42],
            }
            for name, (count, fps) in ANIMATIONS.items()
        },
    }
    publish(ASSETS / "manifest.json", json_bytes(manifest))
    publish(
        dest / "birds.json",
        json_bytes(
            {
                "image": "birds.png",
                "width": atlas.width,
                "height": atlas.height,
                "coordinates": "x,y,width,height",
                "frames": {s["key"]: s["frames"] for s in species},
            }
        ),
    )
    return manifest


def world_bundle():
    folder = ASSETS.parent / "world"
    meta = read_json(folder / "manifest.json")
    with (ROOT / "assets/world/ornis-world-asset-list.csv").open(encoding="utf-8-sig", newline="") as stream:
        expected = {row["에셋 키"] for row in csv.DictReader(stream) if row["분류"] != "편집 도구"}
    if set(meta["assets"]) != expected or meta["seasons"] != ["spring", "summer", "autumn", "winter"]:
        raise ValueError("The seasonal atlas must cover the whole world-art catalogue before packaging")
    png = (folder / meta["atlas"]).read_bytes()
    with Image.open(io.BytesIO(png)) as atlas:
        if atlas.mode != "RGBA" or list(atlas.size) != meta["atlasSize"]:
            raise ValueError("The world atlas dimensions or pixel format differ from its manifest")
        for key, item in meta["assets"].items():
            w, h = item["size"]
            with Image.open(folder / item["sheet"]) as sheet:
                if sheet.size != (2 * w, 2 * h) or sheet.mode != "RGBA":
                    raise ValueError(f"{key}: invalid seasonal sheet")
                for i, season in enumerate(meta["seasons"]):
                    x, y, rw, rh = item["frames"][season]
                    if [rw, rh] != [w, h] or min(x, y) < 0 or x+w > atlas.width or y+h > atlas.height:
                        raise ValueError(f"{key}/{season}: invalid world atlas frame")
                    sx, sy = i % 2 * w, i // 2 * h
                    if atlas.crop((x, y, x+w, y+h)).tobytes() != sheet.crop((sx, sy, sx+w, sy+h)).tobytes():
                        raise ValueError(f"{key}/{season}: atlas and seasonal sheet differ")
    data = {"manifest": meta, "png": "data:image/png;base64," + base64.b64encode(png).decode()}
    bloom = folder / "cherry-bloom.png"
    if bloom.exists():
        plate = bloom.read_bytes()
        with Image.open(io.BytesIO(plate)) as image:
            if image.mode != "RGBA" or image.size != (96, 112):
                raise ValueError("The cherry blossom plate must contain four 48 × 56 RGBA frames")
        data["bloomPng"] = "data:image/png;base64," + base64.b64encode(plate).decode()
    return data


def render_previews(manifest, templates=("viewer", "atlas")):
    qa_file = ASSETS / "review.json"
    review = read_json(qa_file) if qa_file.exists() else {}
    qa = {
        row["key"]: review[row["key"]]
        for row in manifest["species"]
        if row["key"] in review
        and review[row["key"]].get("rgba_sha256") == sheet_digest(row)
    }
    data = {
        "manifest": manifest,
        "qa": qa,
        "atlas": "data:image/png;base64,"
        + base64.b64encode((ASSETS / "atlas/birds.png").read_bytes()).decode(),
    }
    yield from render_art_templates(data, world_bundle(), templates)


def render_art_templates(data, world, templates=("viewer", "atlas"), *, cartography=""):
    """Render a complete matched pair of atlases, without changing the default release."""
    terrain_data = json_bytes(world).decode().replace("<", "\\u003c")
    js_data = json_bytes(data).decode().replace("<", "\\u003c")
    shared = (TEMPLATES / "renderer.js").read_text(encoding="utf8")
    for template in templates:
        html = (TEMPLATES / f"{template}.html").read_text(encoding="utf-8-sig")
        scripts = [
            ("DATA", "window.ORNIS=" + js_data),
            ("RENDERER", shared),
            (
                template.upper() + "_LOGIC",
                (TEMPLATES / f"{template}.js").read_text(encoding="utf-8-sig"),
            ),
        ]
        if template == "atlas":
            habitats = json_bytes(read_json(ASSETS / "habitats.json")).decode().replace("<", "\\u003c")
            scripts.extend(
                [
                    (
                        "ENVIRONMENT",
                        f"ORNIS.habitats={habitats};\nORNIS.worldArt={terrain_data};\n"
                        + (TEMPLATES / "terrain.js").read_text("utf8")
                        + "\n"
                        + (TEMPLATES / "environment.js").read_text("utf8")
                        + "\n"
                        + cartography,
                    ),
                    ("WEATHER", (TEMPLATES / "weather.js").read_text("utf8")),
                    (
                        "STUDIO",
                        (TEMPLATES / "world_painter.js").read_text("utf8")
                        + "\n"
                        + (TEMPLATES / "studio.js").read_text("utf8"),
                    ),
                ]
            )
        for marker, script in scripts:
            tag = f"<!--ORNIS_{marker}-->"
            if tag not in html:
                raise ValueError(f"Missing {tag} in {template}.html")
            html = html.replace(tag, "<script>\n" + script + "\n</script>")
        yield template, html


def build_previews(manifest):
    names = {"viewer": "bird_asset_viewer", "atlas": "ornis_atlas"}
    for template, html in render_previews(manifest):
        publish(PREVIEWS / (names[template] + ".html"), html.replace("<!--ORNIS_DASHBOARD-->", "").encode())
