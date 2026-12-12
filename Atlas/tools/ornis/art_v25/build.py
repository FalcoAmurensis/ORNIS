"""Render ORNIS Atlas 2.5 for BirdCam and build the offline preview and comparison."""

import argparse
import gzip
import zipfile
from pathlib import Path

from PIL import Image

from .. import build_world_gallery, package
from ..art_v2 import build as v2
from ..world_config import (
    TREE_FADE_DAYS,
    TREE_GAP_DAYS,
    TREE_MAX_DAYS,
    TREE_RETENTION,
    TREE_SCALE,
)

HERE = Path(__file__).resolve().parent
SOURCE = v2.ASSETS / "art-v25"
OUTPUT = package.PREVIEWS / "art-v25"
COMPARISON = "ornis_art_v25_comparison.html"
NAMES = ("ornis_atlas", "bird_asset_viewer", "ornis-world-assets")
OMITTED = ("eaves", "building_ledge")


def picker():
    reviews = package.read_json(package.ASSETS / "review.json")
    original = package.read_json(package.ASSETS / "manifest.json")
    qa = {}
    for row in original["species"]:
        entry = reviews.get(row["key"], {})
        if entry.get("rgba_sha256") == package.sheet_digest(row):
            qa[row["key"]] = {
                k: entry[k] for k in ("automatic", "visual") if k in entry
            }
    data = {
        "v1": {"atlas": v2.data_url(package.ASSETS / "atlas/birds.png"), "qa": qa},
        "v2": {"atlas": v2.data_url(v2.V2 / "birds/atlas/birds.png")},
    }
    component = (HERE / "bird_styles.html").read_text("utf-8")
    return component.replace(
        "/*BIRD_SHEETS*/", package.json_bytes(data).decode().replace("<", "\\u003c")
    )


def map_manifest():
    """Scale map geometry around the roots, leaving sheet crops and gallery intact."""
    manifest = package.read_json(SOURCE / "world/manifest.json")
    manifest["treeRetention"] = TREE_RETENTION
    manifest["treeCycle"] = {
        "minDays": TREE_MAX_DAYS * 2 // 3,
        "maxDays": TREE_MAX_DAYS,
        "fadeDays": TREE_FADE_DAYS,
        "gapDays": TREE_GAP_DAYS,
    }

    def scaled(values):
        return [int(value * TREE_SCALE + 0.5) for value in values]

    for key, asset in manifest["assets"].items():
        if not key.endswith("_tree"):
            continue
        asset["size"] = scaled(asset["size"])
        asset["anchor"] = scaled(asset["anchor"])
        asset["bounds"] = {s: scaled(box) for s, box in asset["bounds"].items()}
    return manifest


def plates(templates, *, dashboard_link=""):
    """Return the unmodified comparison plates before adding the bird picker."""
    landscape = {}
    for key in (("ground", "rice") if "atlas" in templates else ()):
        path = SOURCE / "landscape" / (key + ".png")
        with Image.open(path) as sheet:
            if sheet.size != (1536, 1024):
                raise ValueError(f"Unexpected sheet geometry: {path}")
        landscape[key] = v2.data_url(path)

    extension = [
        (HERE / file).read_text("utf-8")
        for file in ("cartography.js", "planting.js", "stream.js")
    ]
    if "atlas" in templates:
        # Keep this pack out of the gallery and the regular Atlas bird picker.
        # Inline raw tiles so the offline comparison can draw its first frozen
        # frame immediately, without an asynchronous texture load.
        pack = v2.ASSETS / "terrarium/birds/sprites.json.gz"
        sprites = gzip.decompress(pack.read_bytes()).decode("ascii")
        extension.append("window.DioramaSheet=" + sprites + ";")
        extension.extend(
            (HERE.parent / "diorama" / file).read_text("utf-8")
            for file in (
                "raster.js", "sprites.js", "props.js", "biomes.js", "land.js",
                "render.js", "terrarium.js", "lab.js",
            )
        )
    return v2.pages(
        SOURCE,
        templates,
        map_manifest=map_manifest(),
        dashboard_link=dashboard_link,
        landscape=landscape,
        extension="\n".join(extension),
    )


def interactive(plate, selector):
    page = plate.replace("<title>ORNIS-Atlas", "<title>ORNIS-Atlas 2.5", 1)
    if page.count("<!--BIRD_STYLE_PICKER-->") != 1:
        raise ValueError("Missing bird art selector")
    return page.replace("<!--BIRD_STYLE_PICKER-->", selector)


def render_page(template, *, dashboard_link=""):
    """Render an installed asset pack in memory, without rebuilding source art."""
    if template == "gallery":
        return build_world_gallery.render(
            SOURCE / "world", birds=SOURCE / "birds", omitted=OMITTED
        )
    plate = plates((template,), dashboard_link=dashboard_link)[template]
    return interactive(plate, picker())


def build():
    from .. import build_time_simulation
    from ..art_v2 import check_art

    trees = {
        row["key"]: row["base"]
        for sheet in package.read_json(HERE / "trees.json").values()
        for row in sheet
    }
    # Validate the shared frame layout once when building, not on web requests.
    check_art.check_birds(v2.V2, {})
    print(check_art.validate(SOURCE, omitted=OMITTED, trees=trees))
    release = plates(("atlas", "viewer"))
    # Keep the comparison fixed even if a different bird set was saved.
    selector = picker()
    for template, name in zip(("atlas", "viewer"), NAMES[:2], strict=True):
        page = interactive(release[template], selector)
        package.publish(OUTPUT / (name + ".html"), page.encode())
    build_time_simulation.build(
        OUTPUT / "ornis_atlas.html", OUTPUT / "ornis_time_simulation.html"
    )
    package.publish(OUTPUT / "ornis-world-assets.html", render_page("gallery").encode())
    v2.comparison(
        [v2.pages(v2.V2, ("atlas",))["atlas"], release["atlas"]],
        filename=COMPARISON,
        editions=(("V2", "픽셀 드로잉", "art-v2/"), ("V2.5", "ImageGen", "art-v25/")),
    )


def archive():
    files = [package.PREVIEWS / COMPARISON, OUTPUT / "ornis_time_simulation.html"]
    if (OUTPUT / "visits.mp4").is_file():
        files.append(OUTPUT / "visits.mp4")
    for root in (v2.OUTPUT, OUTPUT):
        files.extend(root / (name + ".html") for name in NAMES)
    target = package.PREVIEWS / "ORNIS-Atlas-2.5.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(package.PREVIEWS))
    with zipfile.ZipFile(target) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Incomplete preview archive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip", action="store_true", help="Include the existing V2 previews"
    )
    args = parser.parse_args()
    build()
    if args.zip:
        archive()
