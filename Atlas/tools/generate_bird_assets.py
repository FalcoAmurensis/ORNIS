"""Rebuild native-pixel RGBA sheets from the archived ImageGen master artwork. Run from any directory with Python and Pillow."""

import argparse

from ornis.import_imagegen import import_species
from ornis.package import ANIMATIONS, ASSETS, build_previews, pack, read_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--species",
        nargs="+",
        help="Model key, ID, zero-based class index or Korean name",
    )
    cli.add_argument("--animation", nargs="+", choices=ANIMATIONS)
    args = cli.parse_args()
    roster = read_json(ASSETS / "profiles.json")["species"]
    lookup = {
        alias: row["key"]
        for row in roster
        for alias in (row["key"], row["species_id"], str(row["index"]), row["ko"])
    }
    unknown = set(args.species or ()) - lookup.keys()
    if unknown:
        cli.error("Unknown species: " + ", ".join(sorted(unknown)))
    keys = {lookup[k] for k in args.species} if args.species else set(lookup.values())
    for row in roster:
        if row["key"] not in keys:
            continue
        import_species(row, args.animation)
    build_previews(pack())


if __name__ == "__main__":
    main()
