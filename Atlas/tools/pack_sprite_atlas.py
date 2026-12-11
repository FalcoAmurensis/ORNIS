"""Repack all sheets and rebuild both self-contained offline HTML applications."""

from ornis.package import build_previews, pack

if __name__ == "__main__":
    build_previews(pack())
