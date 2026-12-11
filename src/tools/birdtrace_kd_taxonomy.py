"""Rebuild or validate the fixed species-to-BirdTrace output mapping for B0 KD."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "bird_baseline/birdtrace-kd-taxonomy.json"
NATIVE = ROOT / "workspace/models/birdtrace-fastvit-ma36/classes.json"
SEED = ROOT / "src/bird_data/seed.json"
BASE_LOCK = ROOT / "bird_baseline/B0.lock.json"
CORNELL = "https://www.birds.cornell.edu/clementschecklist/wp-content/uploads/2026/11/eBird_Taxonomy_v2026-october-2026.csv"
CORNELL_SHA = "dcabf48e85abb2494e80780258a21da0c6ec0425fbe0577a7cbb5e0e61b9c4ab"
NATIVE_SHA = "db040636f828b4d676d2cd7754ca02a56784f58fa4108309fa039dde46394daa"
FROZEN_SHA = "32368b39d0e2cb5ac3ab1ad550cc79e745815de95d1247cc8eaa21c1287f9c31"
MODEL_REVISION = "134a1f8702fe439e99cf936e496777ec8464b352"
MODEL_URL = "https://huggingface.co/warden123/BirdTrace-FastViT-MA36-10K"
POLICY = {
    "Parus minor": (
        "Parus cinereus [minor Group]",
        "broader species head for Japanese group",
    ),
    "Columba livia (feral)": (
        "Columba livia (Feral Pigeon)",
        "broader species head for feral group",
    ),
    "Emberiza elegans": ("Schoeniclus elegans", "genus reassignment, same species"),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def normalize(name):
    return re.sub(r"[^a-z]", "", name.casefold())


def prepare(cornell_rows):
    native = NATIVE.read_bytes()
    if sha(native) != NATIVE_SHA:
        raise ValueError("BirdTrace classes.json hash mismatch")
    catalog = json.loads(native)
    if len(catalog) != 10480 or any(r["index"] != i for i, r in enumerate(catalog)):
        raise ValueError("Unexpected BirdTrace output order")
    species = {r["species_code"]: r for r in cornell_rows if r["category"] == "species"}
    seed = {r["key"]: r["scientific"] for r in json.loads(SEED.read_bytes())}
    mapping = []
    selected_rows = {}
    lock = json.loads(BASE_LOCK.read_bytes())
    pkg = lock["model_package"] + "/model.json"
    package = (ROOT / pkg).read_bytes()
    if sha(package) != lock["sha256"][pkg]:
        raise ValueError("B0 class-order source changed")
    for cls in json.loads(package)["classes"]:
        key = cls["key"]
        source = seed[key]
        lookup, relation = POLICY.get(source, (source, "same species"))
        matches = [r for r in cornell_rows if r["sci_name"] == lookup]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous eBird scientific name {lookup}")
        row = matches[0]
        head = species[
            row["species_code"] if row["category"] == "species" else row["report_as"]
        ]
        slots = [
            r
            for r in catalog
            if normalize(r["species_name"]) == normalize(head["primary_com_name"])
        ]
        if len(slots) != 1:
            raise ValueError(f"Ambiguous BirdTrace output for {source}")
        slot = slots[0]
        for item in (row, head):
            selected_rows[item["species_code"]] = {
                k: item[k]
                for k in (
                    "species_code",
                    "sci_name",
                    "primary_com_name",
                    "category",
                    "report_as",
                )
            }
        mapping.append(
            {
                **cls,
                "scientific_name": source,
                "taxonomy_relation": relation,
                "eBird_project_concept_code": row["species_code"],
                "eBird_species_code": head["species_code"],
                "teacher_species_scientific": head["sci_name"],
                "teacher_species_common": head["primary_com_name"],
                "native_index": slot["index"],
                "native_label": slot["species_name"],
                "native_species_id": slot["species_id"],
            }
        )
    if [r["index"] for r in mapping] != list(range(21)) or len(
        {r["native_index"] for r in mapping}
    ) != 21:
        raise ValueError(
            "Project taxonomy does not map uniquely to 21 BirdTrace outputs"
        )
    return mapping, list(selected_rows.values())


def build():
    request = Request(CORNELL, headers={"User-Agent": "BirdCam taxonomy verification"})
    with urlopen(request, timeout=30) as response:
        raw = response.read()
    if sha(raw) != CORNELL_SHA:
        raise ValueError("eBird v2026 source hash mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    mapping, crosswalk = prepare(rows)
    data = {
        "model": "warden123/BirdTrace-FastViT-MA36-10K",
        "revision": MODEL_REVISION,
        "native_classes_sha256": NATIVE_SHA,
        "native_classes_url": f"{MODEL_URL}/blob/{MODEL_REVISION}/classes.json",
        "license": "BirdTrace weights: CC BY-NC 4.0 to the extent of BirdTrace's rights; commercial use requires separate authorization.",
        "license_source": f"{MODEL_URL}/blob/{MODEL_REVISION}/README.md",
        "source": "Cornell Lab of Ornithology eBird Taxonomy v2026",
        "source_url": CORNELL,
        "source_sha256": CORNELL_SHA,
        "eBird_corrections": [
            "https://www.birds.cornell.edu/clementschecklist/updates-and-corrections-october-2024/",
            "https://www.birds.cornell.edu/clementschecklist/updates-and-corrections-october-2026-page-2/",
        ],
        "note": "BirdTrace publishes English labels and integer output positions. Cornell row relationships bridge project scientific names to the published English labels.",
        "crosswalk_rows": crosswalk,
        "classes": mapping,
    }
    ARTIFACT.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
        newline="\r\n",
    )


def load_mapping():
    raw = ARTIFACT.read_bytes()
    if sha(raw) != FROZEN_SHA:
        raise ValueError("Frozen BirdTrace taxonomy artifact hash mismatch")
    data = json.loads(raw)
    if (data["source_sha256"], data["native_classes_sha256"], data["revision"]) != (
        CORNELL_SHA,
        NATIVE_SHA,
        MODEL_REVISION,
    ):
        raise ValueError("Unrecognized taxonomy provenance")
    records, _ = prepare(data["crosswalk_rows"])
    if records != data["classes"]:
        raise ValueError("Frozen KD mapping and local taxonomies disagree")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Fetch pinned Cornell CSV and regenerate the crosswalk",
    )
    if parser.parse_args().rebuild:
        build()
    print(f"Verified {len(load_mapping())} unique outputs in {ARTIFACT}")
