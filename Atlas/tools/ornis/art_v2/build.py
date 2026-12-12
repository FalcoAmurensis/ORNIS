"""Publish the independent V2 release and a portable two-edition comparison.

Run from the repository root with python -m Atlas.tools.ornis.art_v2.build.
The V1 release assets and the user's Atlas settings are never written.
"""

import argparse
import base64
import zipfile
from pathlib import Path

from .. import build_world_gallery, package

HERE = Path(__file__).resolve().parent
ASSETS = package.ROOT / "assets"
V2 = ASSETS / "art-v2"
OUTPUT = package.PREVIEWS / "art-v2"


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )


def bird_manifest():
    # Keep the identity and animation contract. The previous release's
    # sheet paths and review stamps do not describe these drawings.
    manifest = package.read_json(ASSETS / "birds/manifest.json")
    manifest["art_source"] = (
        "ORNIS Atlas II | original pixel drawings in Atlas/tools/ornis/art_v2/birds.py"
    )
    for row in manifest["species"]:
        row.pop("sheets", None)
    package.publish(V2 / "birds/manifest.json", package.json_bytes(manifest))


def pages(
    root, templates, *, landscape=None, extension="", dashboard_link="", map_manifest=None
):
    manifest = package.read_json(root / "birds/manifest.json")
    checks = (
        {row["key"]: {"automatic": "통과"} for row in manifest["species"]}
        if root != ASSETS
        else {}
    )
    bird_data = {
        "manifest": manifest,
        "qa": checks,
        "atlas": data_url(root / "birds/atlas/birds.png"),
    }
    world_data = {
        "manifest": map_manifest or package.read_json(root / "world/manifest.json"),
        "png": data_url(root / "world/atlas.png"),
        "bloomPng": data_url(root / "world/cherry-bloom.png"),
    }
    if landscape:
        world_data["landscape"] = landscape
    art = (HERE / "cartography.js").read_text("utf-8") if root != ASSETS else ""
    return {
        name: html.replace("<!--ORNIS_DASHBOARD-->", dashboard_link)
        for name, html in package.render_art_templates(
            bird_data, world_data, templates, cartography=art + extension
        )
    }


def comparison(plates, *, filename="ornis_art_comparison.html", editions=None):
    # Both isolated documents run the actual atlas drawing code. Replace only
    # startup, before scheduling the ordinary moving, randomly placed visitors.
    start = "  // The art comparison build supplies its own fixed clock at this entry point.\n  requestAnimationFrame(animationLoop);"
    fixture = (HERE / "scene.js").read_text("utf-8")
    documents = []
    for page in plates:
        if page.count(start) != 1:
            raise ValueError(
                "Atlas startup changed. Check the fixed-scene entry point."
            )
        documents.append(page.replace(start, fixture))
    data = package.json_bytes(documents).decode().replace("<", "\\u003c")
    html = (HERE / "compare.html").read_text("utf-8")
    if editions:
        (a, label_a, path_a), (b, label_b, path_b) = editions
        html = (
            html.replace("기존판 ↗", a + " ↗")
            .replace("2안 ↗", b + " ↗")
            .replace("01</b> 기존", a + "</b> " + label_a)
            .replace("02</b> 새 디자인", b + "</b> " + label_b)
            .replace("01　기존", a + "　" + label_a)
            .replace("02　새 디자인", b + "　" + label_b)
            .replace("왼쪽은 기존, 오른쪽은 새 디자인", "왼쪽 " + a + " · 오른쪽 " + b)
            .replace("기존 지도", a + " 지도")
            .replace("새 지도", b + " 지도")
            .replace("아트 비교</title>", f"{a} × {b}</title>")
            .replace('id="openA"', f'id="openA" data-root="{path_a}"')
            .replace('id="openB"', f'id="openB" data-root="{path_b}"')
        )
    html = html.replace("<!--COMPARE_JS-->", (HERE / "compare.js").read_text("utf-8"))
    html = html.replace("<!--COMPARE_PAGES-->", data)
    package.publish(package.PREVIEWS / filename, html.encode())


def archive():
    """Include the two sets of relative links and no user state or local paths."""
    files = [package.PREVIEWS / "ornis_art_comparison.html"]
    for root in (package.PREVIEWS, OUTPUT):
        for page in ("ornis_atlas", "bird_asset_viewer", "ornis-world-assets"):
            files.append(root / (page + ".html"))
    target = package.PREVIEWS / "ORNIS-Atlas-art-comparison.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(package.PREVIEWS))
    with zipfile.ZipFile(target) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Incomplete comparison archive")


def build(*, redraw=True):
    from . import check_art

    if redraw:
        from . import birds, world

        birds.build()
        world.build()
    bird_manifest()
    result = check_art.validate()
    print(result)
    release = pages(V2, ("atlas", "viewer"))
    for template, filename in (
        ("atlas", "ornis_atlas"),
        ("viewer", "bird_asset_viewer"),
    ):
        page = release[template].replace(
            "<title>ORNIS-Atlas", "<title>ORNIS-Atlas Ⅱ", 1
        )
        package.publish(OUTPUT / (filename + ".html"), page.encode())
    build_world_gallery.build(
        V2 / "world", OUTPUT / "ornis-world-assets.html", birds=V2 / "birds"
    )
    comparison([pages(ASSETS, ("atlas",))["atlas"], release["atlas"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-art",
        action="store_true",
        help="Validate and package already-drawn PNGs",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Include the current V1 previews in a portable ZIP",
    )
    args = parser.parse_args()
    build(redraw=not args.reuse_art)
    if args.zip:
        archive()
