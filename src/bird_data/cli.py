from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import shutil
import sqlite3
import sys
import tomllib
from collections import Counter
from contextlib import closing
from pathlib import Path

from . import core, crops, dataset, detector, jobs, pool
from .core import (
    Incomplete,
    Invalid,
    Verification,
    encode,
    key,
    now,
    one,
    rows,
    safe,
    transaction,
)
from .inat import REGIONS, INaturalist, Network


def parser():
    p = argparse.ArgumentParser(
        prog="bird-data", description="Reviewed and versioned bird image datasets"
    )
    p.add_argument("--workspace", default=os.environ.get("BIRD_DATA_WORKSPACE", "workspace"))

    def group(parent, name):
        return parent.add_subparsers(dest=name, required=True)

    cmd = group(p, "command")
    cmd.add_parser("init")
    cmd.add_parser("doctor").add_argument("--repair", action="store_true")
    det = group(cmd.add_parser("detector"), "action")
    det.add_parser("status")
    det.add_parser("install").add_argument("--weights", type=Path, help="Copy a local v0 checkpoint")
    group(cmd.add_parser("crop"), "action").add_parser("run").add_argument(
        "--asset",
        help="Process a single asset; otherwise process all permitted originals",
    )
    sp = group(cmd.add_parser("species"), "action")
    sp.add_parser("list")
    add = sp.add_parser("add")
    add.add_argument("--stable-key")
    add.add_argument("--ko-name", required=True)
    add.add_argument("--scientific-name", required=True)
    add.add_argument("--english-name", default="")
    add.add_argument("--alias", action="append", default=[])
    for name in ("resolve", "activate", "disable"):
        sub = sp.add_parser(name)
        sub.add_argument("--species", required=True)
        if name == "resolve":
            sub.add_argument("--source", choices=["inaturalist"], default="inaturalist")
            sub.add_argument("--query")
            sub.add_argument("--select-id", type=int)
            sub.add_argument("--reason")
    for name in ("scan", "collect"):
        sub = cmd.add_parser(name)
        sub.add_argument("--species", required=True)
        sub.add_argument("--source", choices=["inaturalist", "local"], default="inaturalist")
        sub.add_argument("--region", choices=REGIONS)
        sub.add_argument("--target", type=int, default=100)
        sub.add_argument("--d1")
        sub.add_argument("--d2")
        sub.add_argument("--count-photos", action="store_true")
        sub.add_argument("--format", choices=["csv", "json"], default="json")
        sub.add_argument("--dry-run", action="store_true")
    js = group(cmd.add_parser("jobs"), "action")
    js.add_parser("list")
    js.add_parser("resume").add_argument("job_id")
    imp = group(cmd.add_parser("import"), "action").add_parser("local")
    imp.add_argument("path")
    imp.add_argument("--species")
    imp.add_argument("--scene", choices=["empty", "non_bird", "bird", "mixed", "uncertain"])
    imp.add_argument("--session-id")
    imp.add_argument("--rights", required=True)
    imp.add_argument("--author", default=getpass.getuser())
    imp.add_argument("--origin")
    imp.add_argument("--domain", choices=["personal", "field", "public"], default="personal")
    group(cmd.add_parser("qc"), "action").add_parser("run").add_argument(
        "--pending", action="store_true"
    )
    rv = group(cmd.add_parser("review"), "action")
    rv.add_parser("list").add_argument(
        "--status", choices=["pending", "approved", "rejected", "needs_review"]
    )
    for name in ("approve", "reject", "relabel", "hold"):
        sub = rv.add_parser(name)
        sub.add_argument("asset")
        sub.add_argument("--species")
        sub.add_argument("--unknown-bird", action="store_true")
        sub.add_argument("--scene", choices=["empty", "non_bird", "bird", "mixed", "uncertain"])
        sub.add_argument("--provenance-id")
        sub.add_argument("--reason", required=True)
        sub.add_argument("--reviewer", default=getpass.getuser())
    batch = rv.add_parser("import")
    batch.add_argument("path")
    batch.add_argument("--reviewer", default=getpass.getuser())
    dup = group(cmd.add_parser("duplicates"), "action")
    dup.add_parser("list")
    for name in ("confirm", "distinct"):
        sub = dup.add_parser(name)
        sub.add_argument("a")
        sub.add_argument("b")
        sub.add_argument("--reason", required=True)
    hold = cmd.add_parser("holdout")
    h = hold.add_mutually_exclusive_group(required=True)
    h.add_argument("--asset")
    h.add_argument("--species")
    hold.add_argument("--split", choices=["val", "test", "openset", "field_test"], required=True)
    hold.add_argument("--reason", required=True)
    hold.add_argument("--lineage")
    ds = group(cmd.add_parser("dataset"), "action")
    for name in ("plan", "build"):
        sub = ds.add_parser(name)
        sub.add_argument("--type", choices=dataset.TYPES, default="unified")
        sub.add_argument("--seed", type=int)
        sub.add_argument("--lineage")
        sub.add_argument("--config", help="TOML with [dataset] overrides")
        sub.add_argument("--image-input", choices=["auto", "raw", detector.NAME])
        if name == "build":
            sub.add_argument("--version", required=True)
            sub.add_argument("--allow-partial", action="store_true")
            sub.add_argument("--parent")
            sub.add_argument("--lineage-reason")
    for name in ("validate", "stats", "export", "revoke"):
        sub = ds.add_parser(name)
        sub.add_argument("dataset_id")
        if name == "export":
            sub.add_argument("--format", choices=["jsonl"], default="jsonl")
        if name == "stats":
            sub.add_argument("--format", choices=["json"], default="json")
        if name == "revoke":
            sub.add_argument("--reason", required=True)
    return p


def taxonomy_command(db, adapter, a):
    if a.action == "list":
        return rows(
            db,
            "SELECT s.*,m.taxon_id,m.checked FROM species s LEFT JOIN mappings m ON m.species_id=s.id ORDER BY s.id",
        )
    if a.action == "add":
        stable = a.stable_key or a.scientific_name.strip().lower().replace(" ", "_")
        return core.register(db, stable, a.ko_name, a.scientific_name, a.english_name, a.alias)
    if a.action == "resolve":
        s = core.species(db, a.species)
        query = a.query or s["scientific"].removesuffix(" (feral)")
        return core.resolve(db, a.species, adapter.resolve_taxon(query), a.select_id, a.reason)
    return core.set_state(db, a.species, {"activate": "active", "disable": "disabled"}[a.action])


def discover(root, db, cfg, adapter, a):
    if a.source == "local":
        return [
            {
                "species": a.species,
                "source": "local",
                "target": a.target,
                "status": "unsupported",
                "observation_count": None,
                "photo_count": None,
                "shortage": None,
                "error": "use import local",
            }
        ], 4
    if a.command == "collect" and not a.dry_run:
        if a.species == "active":
            raise Invalid("select one verified species per collection job")
        q = jobs.query(db, cfg, a.species, a.target, a.region, a.d1, a.d2)
        jid = jobs.create(db, q)
        try:
            report = jobs.resume(root, db, cfg, adapter, jid)
        except Network as exc:
            raise Network(f"job {jid}: {exc}", exc.retryable, exc.retry_at) from exc
        return report, 0 if report["status"] == "complete" else 4
    selected = (
        [r[0] for r in db.execute("SELECT stable_key FROM species WHERE state='active' ORDER BY id")]
        if a.species == "active"
        else [a.species]
    )
    records = []
    for stable in selected:
        try:
            q = jobs.query(db, cfg, stable, a.target, a.region, a.d1, a.d2)
        except Invalid as exc:
            records.append(
                {
                    "species": stable,
                    "source": "inaturalist",
                    "target": a.target,
                    "region": a.region,
                    "status": "unavailable",
                    "error": str(exc),
                    "observation_count": None,
                    "photo_count": None,
                    "shortage": None,
                }
            )
            continue
        for region in q["regions"]:
            for license in q["licenses"]:
                records.append(adapter.scan(q, region, license, a.count_photos))
    code = 0 if records and all(r["status"] == "ok" for r in records) else 4
    return records, code


def qc(root, db, cfg, pending):
    result = []
    for a in pool.review_list(db, cfg):
        if pending and a["status"] not in ("pending", "needs_review"):
            continue
        path = safe(root, a["path"])
        if not path.is_file() or core.file_hash(path) != a["id"]:
            result.append(
                {
                    "asset": a["id"],
                    "status": "error",
                    "error": "missing or modified raw object",
                }
            )
            continue
        _, _, _, phash, blur, exp = pool.inspect_image(path, cfg["quality"]["max_pixels"])
        with transaction(db):
            db.execute(
                "UPDATE assets SET phash=?,blur=?,exposure=? WHERE id=?",
                (phash, blur, exp, a["id"]),
            )
            pool.refresh_similar(db, a["id"], phash, cfg["quality"]["phash_distance"])
        result.append(
            {
                "asset": a["id"],
                "status": "ok",
                **pool.quality({**a, "blur": blur, "exposure": exp}, cfg),
            }
        )
    return result


def dataset_command(root, db, cfg, a):
    if a.action in ("plan", "build"):
        if a.config:
            cfg["dataset"].update(tomllib.loads(Path(a.config).read_text("utf-8"))["dataset"])
        if a.image_input is not None:
            cfg["dataset"]["image_input"] = a.image_input
        seed = a.seed if a.seed is not None else cfg["dataset"]["seed"]
        lineage = key(a.lineage or cfg["dataset"]["lineage"])
        if a.action == "plan":
            mode = detector.image_input(root, cfg, a.type)
            return {
                **dataset.plan(db, cfg, a.type, seed, lineage)[2],
                "image_input": mode,
            }, 0
        result = dataset.build(
            root,
            db,
            cfg,
            a.type,
            a.version,
            seed,
            lineage,
            a.allow_partial,
            a.parent,
            a.lineage_reason,
        )
        return result, 4 if result["status"] == "partial" else 0
    did = key(a.dataset_id)
    if a.action == "revoke":
        if not a.reason.strip():
            raise Invalid("revocation reason required")
        one(db, "SELECT id FROM datasets WHERE id=?", (did,))
        with transaction(db):
            db.execute(
                "UPDATE datasets SET status='revoked',updated=? WHERE id=?",
                (now(), did),
            )
            db.execute(
                "INSERT INTO rights_events(source,external_id,detail,created) VALUES('dataset',?,?,?)",
                (did, a.reason, now()),
            )
        return {"dataset_id": did, "status": "revoked"}, 0
    info = dataset.validate(root, db, did)
    if a.action == "validate":
        return info, 0
    if a.action == "stats":
        return json.loads(safe(root, f"manifests/{did}/stats.json").read_bytes()), 0
    with safe(root, f"manifests/{did}/manifest.jsonl").open("rb") as f:
        shutil.copyfileobj(f, sys.stdout.buffer)
    return None, 0


def permitted_assets(db, cfg, asset=None, job=None):
    sql = "SELECT p.asset,p.source,p.license,p.author FROM provenance p WHERE p.blocked=0"
    values = ()
    if asset:
        sql += " AND p.asset=?"
        values = (asset,)
    elif job:
        sql += " AND p.asset IN (SELECT asset FROM items WHERE job=? AND status='ok')"
        values = (job,)
    return sorted(
        {
            r["asset"]
            for r in db.execute(sql, values)
            if pool.allowed(cfg, r["source"], r["license"], r["author"])
        }
    )


def crop_counts(records):
    return {
        "processed": len(records),
        "outcomes": dict(Counter(r["status"] for r in records.values())),
    }


def crop_job(root, db, cfg, report):
    if detector.image_input(root, cfg, "unified") == detector.NAME:
        ids = permitted_assets(db, cfg, job=report["id"])
        report["bird_detection"] = crop_counts(crops.ensure(root, db, cfg, ids))
    return report


def dispatch(root, db, cfg, a):
    adapter = INaturalist(cfg)
    if a.command == "init":
        return {
            "workspace": str(root),
            "schema_version": db.execute("PRAGMA user_version").fetchone()[0],
            "species": db.execute("SELECT COUNT(*) FROM species").fetchone()[0],
        }, 0
    if a.command == "doctor":
        result = dataset.doctor(root, db, a.repair)
        return result, 0 if result["ok"] else 5
    if a.command == "detector":
        if a.action == "install":
            return detector.install(root, a.weights), 0
        return detector.status(root), 0
    if a.command == "crop":
        ids = permitted_assets(db, cfg, asset=a.asset)
        if a.asset and not ids:
            raise Invalid("missing asset or no eligible source rights")
        results = crops.ensure(root, db, cfg, ids)
        return results[a.asset] if a.asset else crop_counts(results), 0
    if a.command == "species":
        result = taxonomy_command(db, adapter, a)
        return result, 4 if isinstance(result, dict) and result.get("status") == "needs_review" else 0
    if a.command in ("scan", "collect"):
        report, code = discover(root, db, cfg, adapter, a)
        if a.command == "collect" and isinstance(report, dict):
            crop_job(root, db, cfg, report)
        return report, code
    if a.command == "jobs":
        if a.action == "list":
            return [
                jobs.summary(db, r[0]) for r in db.execute("SELECT id FROM jobs ORDER BY created")
            ], 0
        result = jobs.resume(root, db, cfg, adapter, a.job_id)
        return crop_job(root, db, cfg, result), 0 if result["status"] == "complete" else 4
    if a.command == "import":
        out = pool.local_import(
            root,
            db,
            cfg,
            a.path,
            a.species,
            a.scene,
            a.session_id,
            a.rights,
            a.author,
            a.origin,
            a.domain,
        )
        if detector.image_input(root, cfg, "unified") == detector.NAME:
            eligible = [r for r in out if r["status"] in {"stored", "existing", "linked"}]
            detections = crops.ensure(root, db, cfg, [r["asset"] for r in eligible])
            for r in eligible:
                r["bird_detection"] = detections[r["asset"]]
        return out, 4 if any(r["status"] in ("metadata_only", "error") for r in out) else 0
    if a.command == "qc":
        out = qc(root, db, cfg, a.pending)
        return out, 5 if any(r["status"] == "error" for r in out) else 0
    if a.command == "review":
        if a.action == "list":
            items = pool.review_list(db, cfg, a.status)
            for row in items:
                record = crops.fetch(db, row["id"])
                if record:
                    row["bird_detection"] = record
            return items, 0
        if a.action == "import":
            return pool.batch_review(db, cfg, a.path, a.reviewer), 0
        if a.unknown_bird and (a.species or a.scene not in ("bird", None)):
            raise Invalid("--unknown-bird requires a bird scene without an identified species")
        with transaction(db):
            return pool.review(
                db,
                cfg,
                a.asset,
                a.action,
                a.reason,
                a.reviewer,
                "" if a.unknown_bird else a.species,
                "bird" if a.unknown_bird else a.scene,
                a.provenance_id,
            ), 0
    if a.command == "duplicates":
        if a.action == "list":
            return rows(db, "SELECT * FROM similar ORDER BY status,distance,a,b"), 0
        return pool.compare(db, a.a, a.b, a.action == "confirm", a.reason), 0
    if a.command == "holdout":
        return dataset.reserve(
            db,
            key(a.lineage or cfg["dataset"]["lineage"]),
            a.split,
            a.reason,
            a.asset,
            a.species,
        ), 0
    return dataset_command(root, db, cfg, a)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # argparse normally accepts global flags only before the subcommand.
    if "--workspace" in argv and argv.index("--workspace") > 0:
        i = argv.index("--workspace")
        argv = argv[i : i + 2] + argv[:i] + argv[i + 2 :]
    a = parser().parse_args(argv)
    root = Path(a.workspace).resolve()
    try:
        with (
            core.writer(root, a.command == "init"),
            closing(core.connect(root, a.command == "init")) as db,
        ):
            cfg = core.config(root)
            event = {
                "command": a.command,
                "action": getattr(a, "action", None),
                "time": now(),
            }
            try:
                result, code = dispatch(root, db, cfg, a)
                event["exit_code"] = code
            except Exception as exc:
                event["error"] = str(exc)
                raise
            finally:
                with safe(root, "logs/events.jsonl").open("a", encoding="utf-8") as log:
                    log.write(encode(event) + "\n")
        if result is not None:
            if getattr(a, "format", None) == "csv" and isinstance(result, list):
                fields = list(dict.fromkeys(k for row in result for k in row))
                w = csv.DictWriter(sys.stdout, fieldnames=fields)
                w.writeheader()
                for row in result:
                    w.writerow(
                        {k: encode(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
                    )
            else:
                print(encode(result))
        return code
    except (Network, Invalid, OSError, sqlite3.Error, KeyError, ValueError) as exc:
        code = (
            3
            if isinstance(exc, Network)
            else 4
            if isinstance(exc, Incomplete)
            else 5
            if isinstance(exc, Verification)
            else 2
        )
        print(encode({"error": str(exc), "code": code}), file=sys.stderr)
        return code
