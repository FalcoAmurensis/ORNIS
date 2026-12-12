"""Build a standalone, reproducible comparison without replacing the Atlas preview."""

from pathlib import Path

from ..art_v25 import build as atlas
from ..package import publish

HERE = Path(__file__).parent
OUTPUT = atlas.OUTPUT / "ornis_terrarium.html"


def build():
    page = atlas.render_page("atlas")
    marker = "  // The art comparison build supplies its own fixed clock at this entry point.\n  requestAnimationFrame(animationLoop);"
    if page.count(marker) != 1:
        raise RuntimeError("Atlas startup changed")
    preview = (HERE / "preview.js").read_text("utf-8")
    publish(OUTPUT, page.replace(marker, preview).encode("utf-8"))
    print(OUTPUT)


if __name__ == "__main__":
    build()
