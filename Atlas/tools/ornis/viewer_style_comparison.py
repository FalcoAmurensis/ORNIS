"""Package the matched ORNIS pilot revisions into a self-contained HTML sheet."""
import argparse
import base64
import json
from pathlib import Path

from PIL import Image

from .package import ASSETS, PREVIEWS, ROOT, publish, read_json


def png(path, dimensions):
    with Image.open(path) as source:
        if source.mode != "RGBA" or source.size != dimensions:
            raise ValueError(f"{path} must be {dimensions} RGBA")
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def compare(old, new, output):
    rows = read_json(ASSETS / "profiles.json")["species"]
    by_index = {r["index"]:r for r in rows}
    data = []
    for i in (0, 2, 7, 1, 3):
        row = by_index[i]
        entry = {key: row[key] for key in ("key", "ko", "scientific")}
        for variant, directory in (("old", old), ("new", new)):
            path = directory / row["key"]
            entry[variant] = {
                "portrait": png(path / "portrait.png", (64, 64)),
                "idle": png(path / "idle.png", (96, 48)),
            }
        if entry["old"] == entry["new"]:
            raise ValueError(f"{row['key']} has identical releases")
        data.append(entry)
    html = Path(__file__).with_name("viewer_style_comparison.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    publish(output, html.replace("/*ORNIS_PILOTS*/", encoded).encode("utf-8"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--old", type=Path, default=ROOT.parent / "build/ornis-review/pilot-checked/release-assets/sprites")
    cli.add_argument("--new", type=Path, default=ROOT.parent / "build/ornis-review/v2/sprites")
    cli.add_argument("--output", type=Path, default=PREVIEWS / "ornis_style_revision.html")
    args = cli.parse_args()
    compare(args.old, args.new, args.output)
