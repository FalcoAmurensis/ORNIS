"""Create and score a small, source-traced two-species external check."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT / "bird_baseline"
RESEARCH = BASE / "v2/research"
LEDGER = RESEARCH / "external_review.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def reviewed_examples():
    for key, rows in read(RESEARCH / "observation_org/downloaded.json").items():
        for row in rows:
            yield {
                "training_label": key,
                "publisher": "Observation.org",
                "author": row["creator"],
                "date": row["event_date"][:10],
                "source": row["occurrenceID"],
                "license": row["license"],
                "url": row["identifier"],
                "path": "observation_org/" + row["local_file"],
                "sha": row["local_sha256"],
                "visual": "live_bird",
            }
    for key, group in read(RESEARCH / "commons/file_metadata.json").items():
        for row in group["examples"]:
            date = row["date_original"][:10]
            if row["page_id"] == 71589296:
                date = "2016-12-18"
            yield {
                "training_label": key,
                "publisher": "Wikimedia Commons",
                "author": row["author"].split(" from Seaford")[0],
                "date": date,
                "source": row["source_page"],
                "license": row["license"],
                "url": row["url"],
                "path": "commons/" + row["relative_path"],
                "sha": row["local_sha256"],
                "visual": "museum_specimen"
                if row["page_id"] in (57979835, 57979836, 57979837)
                else "live_bird",
                "credit": row["credit_text"],
            }


def session(author, date):
    return (re.sub(r"[\W_]+", "", author.casefold()), date)


def freeze():
    sys.path.insert(0, str(PROJECT))
    from bird_data.pool import inspect_image

    manifest = BASE / "v2/dataset/manifest.jsonl"
    photos = [
        json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
    ]
    sessions = {
        session(r["photographer"] or "", (r["observed_on"] or "")[:10]) for r in photos
    }
    hashes = [int(r["phash"], 16) for r in photos]
    shas = {r["sha256"] for r in photos}
    records = []
    for row in reviewed_examples():
        path = RESEARCH / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha"]:
            raise ValueError(path)
        phash = int(inspect_image(path, 32000000)[3], 16)
        group = session(row["author"], row["date"])
        reason = None
        if row["visual"] == "museum_specimen":
            reason = "museum_specimen"
        elif "inaturalist.org" in row.get("credit", "").casefold():
            reason = "iNaturalist_repost"
        elif group in sessions:
            reason = "same_photographer_and_date"
        elif row["sha"] in shas or any(
            (phash ^ other).bit_count() <= 4 for other in hashes
        ):
            reason = "exact_or_near_duplicate"
        if not reason:
            sessions.add(group)
            shas.add(row["sha"])
            hashes.append(phash)
        records.append(dict(row, phash=f"{phash:016x}", exclusion=reason))
    save(
        LEDGER,
        {
            "v2_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "records": records,
        },
    )
    print(
        "Reviewed",
        len(records),
        "included",
        sum(r["exclusion"] is None for r in records),
    )


def score():
    from train_baseline import digest, prepare, read_rgb, torch

    frozen = read(LEDGER)
    if (
        digest((BASE / "v2/dataset/manifest.jsonl").read_bytes())
        != frozen["v2_manifest_sha256"]
    ):
        raise ValueError("changed reference data")
    rows = [dict(r) for r in frozen["records"] if r["exclusion"] is None]
    torch.set_num_threads(2)
    for version in ("v1", "v2"):
        out = BASE / version / "model"
        cfg = read(out / "model.json")
        model_file = out / "model.torchscript.pt"
        if digest(model_file.read_bytes()) != cfg["torchscript_sha256"]:
            raise ValueError(model_file)
        policy = cfg["preprocessing"]
        model = torch.jit.load(str(model_file), map_location="cpu").eval()
        imgs = []
        for r in rows:
            data = (RESEARCH / r["path"]).read_bytes()
            if digest(data) != r["sha"]:
                raise ValueError(r["path"])
            imgs.append(read_rgb(data, policy))
        with torch.inference_mode():
            predicted = (
                model(prepare(torch.stack(imgs), "cpu", policy))
                .topk(3)
                .indices.tolist()
            )
        for row, ranks in zip(rows, predicted):
            row[version] = [cfg["classes"][i]["key"] for i in ranks]
        print(
            version,
            sum(r[version][0] == r["training_label"] for r in rows),
            "/",
            len(rows),
        )
    save(RESEARCH / "external_predictions.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "score"))
    if parser.parse_args().step == "freeze":
        freeze()
    else:
        score()
