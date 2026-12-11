from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from . import __version__, crops, detector
from .core import (
    AUX,
    Incomplete,
    Invalid,
    Verification,
    encode,
    file_hash,
    fingerprint,
    key,
    now,
    one,
    rows,
    safe,
    species,
    transaction,
)
from .pool import allowed, group_history, quality

TYPES = ("unified", "species", "presence", "openset", "field_test")
SPLITS = ("train", "val", "test")
FILES = ("manifest.jsonl", "dataset.json", "attribution.jsonl", "classes.json", "stats.json")
CROP_METADATA_FIELDS = (
    "detection_id",
    "detection_policy_id",
    "crop_status",
    "crop_xyxy",
    "bird_detections",
    "source_sha256",
    "source_relative_path",
)


def reserve(db, lineage, split, reason, asset=None, stable=None):
    if not reason.strip():
        raise Invalid("holdout designation requires a reason")
    with transaction(db):
        if stable:
            s = species(db, stable)
            if s["state"] == "active" or split != "openset":
                raise Invalid("open-set unknown must be a non-target species")
            used = db.execute(
                """SELECT 1 FROM members m JOIN datasets d ON d.id=m.dataset
                JOIN annotations n ON n.id=m.annotation JOIN heads h ON h.asset=m.asset
                JOIN annotations current ON current.id=h.annotation
                WHERE d.lineage=? AND m.split='train' AND ? IN (n.species_id,current.species_id) LIMIT 1""",
                (lineage, s["id"]),
            ).fetchone()
            if used:
                raise Invalid("species already trained in this benchmark lineage")
            assets = rows(
                db,
                "SELECT g.asset,g.gid FROM groups g JOIN heads h ON h.asset=g.asset "
                "JOIN annotations n ON n.id=h.annotation WHERE n.species_id=? AND n.status='approved'",
                (s["id"],),
            )
            history = group_history(db, lineage)
            if any(history.get(a["gid"], set()) - {"openset"} for a in assets):
                raise Invalid("a species group is already assigned to another split")
            db.execute(
                "INSERT OR IGNORE INTO holdout_species VALUES(?,?,?,?)",
                (lineage, s["id"], reason, now()),
            )
            db.executemany(
                "INSERT OR IGNORE INTO holdouts VALUES(?,?,'openset',?,'manual',?)",
                [(lineage, a["asset"], reason, now()) for a in assets],
            )
        else:
            gid = one(db, "SELECT gid FROM groups WHERE asset=?", (asset,))["gid"]
            history = group_history(db, lineage).get(gid, set())
            if history - {split}:
                raise Invalid(f"group already assigned to {sorted(history)}")
            db.execute(
                "INSERT OR IGNORE INTO holdouts VALUES(?,?,?,?,?,?)",
                (lineage, asset, split, reason, "manual", now()),
            )
    return {"lineage": lineage, "split": split, "asset": asset, "species": stable}


def labels(db, kind):
    active = rows(db, "SELECT id,stable_key FROM species WHERE state='active' ORDER BY id")
    entries = [(s["stable_key"], s["id"]) for s in active]
    if kind == "presence":
        entries = [("bird", None), ("no_bird", None)]
    elif kind == "openset":
        entries = [("known", None), ("unknown", None)]
    elif kind != "species":
        entries += [(name, None) for name in AUX]
    return [
        {"class_index": i, "stable_label": name, "species_id": sid}
        for i, (name, sid) in enumerate(entries)
    ]


def classify(row, kind, active, reserved):
    sid = row["species_id"]
    if kind == "presence":
        return row["presence"] if row["presence"] != "uncertain" else None
    if row["scene"] == "bird" and sid is not None:
        if kind == "openset":
            return "known" if sid in active else ("unknown" if sid in reserved else None)
        return active.get(sid, "other_bird" if kind != "species" else None)
    if kind in ("field_test", "unified") and row["scene"] in AUX[1:]:
        return row["scene"]
    return None


def assign(groups, pins, ratios, seed):
    total = Counter(row["training_label"] for group in groups.values() for row in group)
    actual = defaultdict(Counter)
    result = dict(pins)

    def weight(gid):
        return Counter(row["training_label"] for row in groups[gid])

    for gid, split in pins.items():
        actual[split].update(weight(gid))
    order = sorted(groups.keys() - pins.keys(), key=lambda g: (-len(groups[g]), fingerprint([seed, g])))
    for gid in order:
        counts = weight(gid)

        def cost(split, counts=counts):
            # Incremental squared class error for assigning this entire group.
            target = ratios[SPLITS.index(split)]
            return sum(
                (2 * (actual[split][k] - target * total[k]) * n + n * n) / total[k]
                for k, n in counts.items()
            )

        split = min((s for s, r in zip(SPLITS, ratios) if r > 0), key=cost)
        result[gid] = split
        actual[split].update(counts)
    return result


def plan(db, cfg, kind, seed, lineage):
    settings = cfg["dataset"]
    ratios = settings["ratios"]
    if len(ratios) != 3 or any(not 0 <= r <= 1 for r in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise Invalid("three split ratios must sum to one")
    cls = labels(db, kind)
    targets = {
        c["stable_label"]: settings.get("targets", {}).get(c["stable_label"], settings["target"])
        for c in cls
    }
    if any(type(v) != int or v <= 0 for v in targets.values()):
        raise Invalid("class targets must be positive integers")
    if type(settings.get("max_per_group", 0)) != int or settings.get("max_per_group", 0) < 0:
        raise Invalid("max_per_group must be a nonnegative integer")
    index = {c["stable_label"]: c["class_index"] for c in cls}
    active = {r[0]: r[1] for r in db.execute("SELECT id,stable_key FROM species WHERE state='active'")}
    reserved = {
        r[0] for r in db.execute("SELECT species_id FROM holdout_species WHERE lineage=?", (lineage,))
    }
    trained = {
        sid
        for row in db.execute(
            """SELECT n.species_id,current.species_id FROM members m
        JOIN datasets d ON d.id=m.dataset JOIN annotations n ON n.id=m.annotation JOIN heads h ON h.asset=m.asset
        JOIN annotations current ON current.id=h.annotation WHERE d.lineage=? AND m.split='train'""",
            (lineage,),
        )
        for sid in row
        if sid is not None
    }
    history = group_history(db, lineage)
    conflict = {g: sorted(s) for g, s in history.items() if len(s) > 1}
    # Group-level exclusion keeps companions of an open-set species out of training.
    species_groups = {
        r[0]
        for r in db.execute(
            """SELECT DISTINCT g.gid FROM groups g JOIN heads h ON g.asset=h.asset
        JOIN annotations n ON n.id=h.annotation JOIN holdout_species s ON s.species_id=n.species_id
        JOIN species sp ON sp.id=s.species_id WHERE s.lineage=? AND sp.state!='active'""",
            (lineage,),
        )
    }
    # Freeze historical open-set groups even if the annotation or active class changes later.
    ambiguous = {v for row in db.execute("SELECT a,b FROM similar WHERE status='pending'") for v in row}
    groups = defaultdict(list)
    excluded = Counter()
    pins = {}
    candidates = rows(
        db,
        """SELECT a.*,n.id AS annotation_id,n.status,n.species_id,n.presence,n.scene,n.provenance_id,
        g.gid,p.source,p.license,p.author,p.domain,p.region,p.blocked FROM assets a JOIN groups g ON g.asset=a.id
        JOIN heads h ON h.asset=a.id JOIN annotations n ON n.id=h.annotation
        LEFT JOIN provenance p ON p.id=n.provenance_id ORDER BY a.id""",
    )
    for r in candidates:
        gid, aid = r["gid"], r["id"]
        label = classify(r, kind, active, reserved - trained if kind == "openset" else reserved)
        pin = next(iter(history.get(gid, ())), None)
        flags = quality(r, cfg)
        why = None
        if gid in conflict:
            why = "cross_split_group"
        elif any(
            settings.get(plural) and r[field] not in settings[plural]
            for plural, field in (("sources", "source"), ("regions", "region"), ("domains", "domain"))
        ):
            why = "dataset_filter"
        elif r["status"] != "approved":
            why = r["status"]
        elif r["blocked"] or not allowed(cfg, r["source"], r["license"], r["author"]):
            why = "rights"
        elif aid in ambiguous:
            why = "pending_duplicate"
        elif not label:
            why = "label_ineligible"
        elif not flags["presence_eligible"] or (kind != "presence" and not flags["species_eligible"]):
            why = "quality"
        elif kind in ("field_test", "openset"):
            # Unknown species designation reserves groups before any export.
            if kind == "openset" and gid in species_groups and not pin:
                pin = "openset"
            if pin != kind or (kind == "field_test" and r["domain"] != "field"):
                why = "evaluation_group_required"
        elif pin in ("field_test", "openset") or gid in species_groups:
            why = "reserved_for_evaluation"
        if why:
            excluded[why] += 1
            continue
        if pin:
            pins[gid] = pin
        groups[gid].append(
            {
                "asset_id": aid,
                "relative_path": r["path"],
                "sha256": aid,
                "annotation_id": r["annotation_id"],
                "species_id": r["species_id"],
                "training_label": label,
                "class_index": index[label],
                "group_id": gid,
                "domain": r["domain"],
                "source": r["source"],
                "provenance_id": r["provenance_id"],
                "derived_id": None,
                "region": r["region"],
            }
        )
    # Sample before stratification. Allocating the entire pool first could fill a
    # small target exclusively with evaluation images when the pool is large.
    fixed_eval = {r[0] for r in db.execute("SELECT asset FROM holdouts WHERE lineage=?", (lineage,))}
    population = sorted(
        (r for group in groups.values() for r in group),
        key=lambda r: (r["asset_id"] not in fixed_eval, fingerprint([seed, r["asset_id"]])),
    )
    actual = Counter({label: 0 for label in index})
    chosen = defaultdict(list)
    cap = settings.get("max_per_group", 0)
    for r in population:
        label = r["training_label"]
        gid = r["group_id"]
        if r["asset_id"] not in fixed_eval:
            if actual[label] >= targets[label]:
                excluded["class_target_cap"] += 1
                continue
            if cap and len(chosen[gid]) >= cap:
                excluded["group_cap"] += 1
                continue
        actual[label] += 1
        chosen[gid].append(r)
    allocation = assign(chosen, {g: s for g, s in pins.items() if g in chosen}, ratios, seed)
    selected = [dict(r, split=allocation[g]) for g, group in chosen.items() for r in group]
    selected.sort(key=lambda r: r["asset_id"])
    split_counts = Counter(r["split"] for r in selected)
    domain_labels = defaultdict(Counter)
    split_labels = defaultdict(Counter)
    for r in selected:
        domain_labels[r["domain"]][r["training_label"]] += 1
        split_labels[r["split"]][r["training_label"]] += 1
    warnings = []
    if any(
        abs(split_counts[s] - ratios[i] * len(selected)) > 0.5 for i, s in enumerate(SPLITS)
    ) and kind not in ("openset", "field_test"):
        warnings.append(
            "Grouped allocation, fixed assignments and class caps constrain realized split ratios."
        )
    if (
        any(set(c) <= {"empty", "non_bird", "no_bird"} for c in domain_labels.values())
        and len(domain_labels) > 1
    ):
        warnings.append(
            "Background labels are concentrated in a source domain; inspect domain shortcut risk."
        )
    stats = {
        "targets": targets,
        "actual": dict(actual),
        "shortage": {k: max(0, n - actual[k]) for k, n in targets.items()},
        "missing_classes": [k for k, n in actual.items() if not n],
        "total": len(selected),
        "splits": split_counts,
        "split_fractions": {s: n / len(selected) for s, n in split_counts.items()},
        "split_classes": split_labels,
        "domains": domain_labels,
        "sources": Counter(r["source"] for r in selected),
        "regions": Counter(r["region"] or "unspecified" for r in selected),
        "excluded": excluded,
        "group_conflicts": conflict,
        "warnings": warnings,
    }
    return cls, selected, stats


def write_json(path, obj):
    path.write_bytes((encode(obj) + "\n").encode())


def write_lines(path, data):
    with path.open("wb") as f:
        for obj in data:
            f.write((encode(obj) + "\n").encode())


def crop_fields(record, asset, raw_path, policy_id):
    if not record or record["asset"] != asset or record["policy_id"] != policy_id:
        raise Verification("missing linked detector record for " + asset)
    boxes = record["boxes"]
    if not isinstance(boxes, list):
        raise Verification("invalid detector boxes for " + asset)
    status = "no_detection"
    if boxes:
        status = "detected_single" if len(boxes) == 1 else "detected_multiple"
    if (
        record["status"] != status
        or not record["id"]
        or any(bool(record[field]) != bool(boxes) for field in ("crop_xyxy", "path", "sha256"))
    ):
        raise Verification("inconsistent detector result for " + asset)
    return {
        "detection_id": record["id"],
        "detection_policy_id": policy_id,
        "crop_status": status,
        "bird_detections": boxes,
        "crop_xyxy": record["crop_xyxy"],
        "source_relative_path": raw_path,
        "source_sha256": asset,
        "derived_id": record["id"] if boxes else None,
        "relative_path": record["path"] if boxes else raw_path,
        "sha256": record["sha256"] if boxes else asset,
    }


def build_plan(db, cfg, kind, seed, lineage, partial):
    cls, members, stats = plan(db, cfg, kind, seed, lineage)
    if not members or (stats["missing_classes"] and not partial):
        raise Incomplete(
            encode(
                {
                    "status": "incomplete",
                    "missing_classes": stats["missing_classes"],
                    "total": stats["total"],
                    "excluded": stats["excluded"],
                }
            )
        )
    return cls, members, stats


def build(root, db, cfg, kind, version, seed, lineage, partial=False, parent=None, lineage_reason=None):
    did = kind + "-" + key(version)
    final = safe(root, "manifests/" + did)
    if final.exists() or db.execute("SELECT 1 FROM datasets WHERE id=?", (did,)).fetchone():
        raise Invalid("dataset version already exists; run doctor for orphaned artifacts")
    existing_lineages = {r[0] for r in db.execute("SELECT DISTINCT lineage FROM datasets")}
    if existing_lineages and lineage not in existing_lineages and not (lineage_reason or "").strip():
        raise Invalid("a new benchmark lineage requires --lineage-reason")
    if parent is None:
        last = db.execute(
            "SELECT id FROM datasets WHERE type=? AND lineage=? ORDER BY rowid DESC LIMIT 1",
            (kind, lineage),
        ).fetchone()
        parent = last[0] if last else None
    if parent:
        one(db, "SELECT id FROM datasets WHERE id=? AND lineage=? AND type=?", (parent, lineage, kind))
    image_input = detector.image_input(root, cfg, kind)
    preprocessing = {"input": image_input, "quality": cfg["quality"]}
    derived = {}
    if image_input == "bird-detect-v0":
        preprocessing.update(detector_policy=detector.POLICY, detector_policy_id=detector.POLICY_ID)
        # Detection commits its cache independently. Recheck membership inside the dataset transaction.
        _, selected, _ = build_plan(db, cfg, kind, seed, lineage, partial)
        bird_ids = [r["asset_id"] for r in selected if r["training_label"] not in AUX[1:]]
        if bird_ids:
            derived = crops.ensure(root, db, cfg, bird_ids)
    stage = Path(tempfile.mkdtemp(prefix="dataset-", dir=safe(root, "staging")))
    try:
        with transaction(db):
            cls, members, stats = build_plan(db, cfg, kind, seed, lineage, partial)
            if image_input == "bird-detect-v0":
                bird_members = [r for r in members if r["training_label"] not in AUX[1:]]
                if derived.keys() != {r["asset_id"] for r in bird_members}:
                    raise Verification("selected bird assets changed during detection; retry build")
                for r in bird_members:
                    aid = r["asset_id"]
                    r.update(crop_fields(derived[aid], aid, r["relative_path"], detector.POLICY_ID))
                stats["crop_counts"] = Counter(r.get("crop_status", "raw_negative") for r in members)
            status = "partial" if stats["missing_classes"] else "complete"
            registry = rows(
                db,
                "SELECT s.*,m.taxon_id,m.name,m.evidence,m.checked FROM species s LEFT JOIN mappings m "
                "ON m.species_id=s.id ORDER BY s.id",
            )
            attribution = []
            for r in members:
                attribution.append(
                    one(
                        db,
                        "SELECT id AS provenance_id,asset AS asset_id,source,external_id,url,license,"
                        "author,checked,meta FROM provenance WHERE id=?",
                        (r["provenance_id"],),
                    )
                )
            write_lines(stage / "manifest.jsonl", members)
            write_lines(stage / "attribution.jsonl", attribution)
            write_json(stage / "classes.json", cls)
            write_json(stage / "stats.json", stats)
            manifest_digest = file_hash(stage / "manifest.jsonl")
            previous = rows(
                db,
                "SELECT class_index,label FROM classes WHERE dataset=? ORDER BY class_index",
                (parent,),
            )
            new_index = {c["stable_label"]: c["class_index"] for c in cls}
            created = now()
            meta = {
                "schema_version": 1,
                "dataset_id": did,
                "version": version,
                "dataset_type": kind,
                "created_at": created,
                "parent_version": parent,
                "status": status,
                "taxonomy_snapshot": registry,
                "class_map_hash": file_hash(stage / "classes.json"),
                "policy": cfg["license"],
                "license_policy_fingerprint": fingerprint(cfg["license"]),
                "preprocessing_policy": preprocessing,
                "split_algorithm": "grouped-squared-error-v1",
                "seed": seed,
                "ratios": cfg["dataset"]["ratios"],
                "selection_policy": cfg["dataset"],
                "taxonomy_fingerprint": fingerprint(registry),
                "input_snapshot_fingerprint": fingerprint(
                    [
                        registry,
                        cls,
                        cfg,
                        rows(
                            db,
                            "SELECT asset,annotation,gid FROM heads JOIN groups USING(asset) ORDER BY asset",
                        ),
                        rows(db, "SELECT id,license,blocked FROM provenance ORDER BY id"),
                        rows(db, "SELECT id,blur,exposure,phash FROM assets ORDER BY id"),
                        rows(db, "SELECT * FROM similar ORDER BY a,b"),
                        rows(
                            db,
                            "SELECT asset,split FROM holdouts WHERE lineage=? ORDER BY asset",
                            (lineage,),
                        ),
                        [(r["asset_id"], r["provenance_id"]) for r in members],
                        preprocessing,
                        manifest_digest,
                    ]
                ),
                "holdout_policy": {
                    "lineage": lineage,
                    "lineage_reason": lineage_reason,
                    "group_pinning": True,
                    "open_set_species": rows(
                        db,
                        "SELECT h.species_id,h.reason,s.state AS current_state FROM holdout_species h JOIN species s "
                        "ON s.id=h.species_id WHERE h.lineage=? ORDER BY h.species_id",
                        (lineage,),
                    ),
                    "promotion_rule": "Previously reserved assets stay in evaluation. Active taxa are known comparisons. "
                    "Previously trained species cannot become unseen ground truth.",
                },
                "requested_class_counts": stats["targets"],
                "actual_class_counts": stats["actual"],
                "code_version": __version__,
                "manifest_digest": manifest_digest,
                "previous_indices": [
                    {
                        "stable_label": c["label"],
                        "old": c["class_index"],
                        "new": new_index.get(c["label"]),
                    }
                    for c in previous
                ],
            }
            write_json(stage / "dataset.json", meta)
            write_json(stage / "checksums.json", {f: file_hash(stage / f) for f in FILES})
            db.execute(
                "INSERT INTO datasets VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    did,
                    kind,
                    version,
                    lineage,
                    parent,
                    status,
                    manifest_digest,
                    file_hash(stage / "checksums.json"),
                    created,
                    created,
                ),
            )
            db.executemany(
                "INSERT INTO classes VALUES(?,?,?,?)",
                [(did, c["class_index"], c["stable_label"], c["species_id"]) for c in cls],
            )
            for r in members:
                db.execute(
                    "INSERT INTO members VALUES(?,?,?,?,?,?,?,?)",
                    (
                        did,
                        r["asset_id"],
                        r["annotation_id"],
                        r["provenance_id"],
                        r["split"],
                        r["group_id"],
                        r["training_label"],
                        r["class_index"],
                    ),
                )
                if r["split"] != "train":
                    db.execute(
                        "INSERT OR IGNORE INTO holdouts VALUES(?,?,?,?,?,?)",
                        (lineage, r["asset_id"], r["split"], "frozen evaluation", did, created),
                    )
            verify_files(root, db, did, stage)
            stage.rename(final)
        return {
            "dataset_id": did,
            "status": status,
            "members": len(members),
            "digest": manifest_digest,
            "path": str(final),
        }
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_files(root, db, did, folder, verify_assets=True):
    d = one(db, "SELECT * FROM datasets WHERE id=?", (did,))
    if d["status"] in ("revoked", "unavailable"):
        raise Verification("dataset is " + d["status"])

    def artifact(name):
        path = safe(root, (folder / name).relative_to(root).as_posix())
        if not path.is_file():
            raise Verification("missing artifact: " + name)
        return path

    if file_hash(artifact("checksums.json")) != d["checksums_hash"]:
        raise Verification("checksum index does not match database commit")
    checks = json.loads(artifact("checksums.json").read_bytes())
    if set(checks) != set(FILES) or any(file_hash(artifact(f)) != checks[f] for f in FILES):
        raise Verification("artifact checksum mismatch")
    meta = json.loads(artifact("dataset.json").read_bytes())
    if checks["manifest.jsonl"] != d["digest"] or meta["class_map_hash"] != checks["classes.json"]:
        raise Verification("dataset metadata mismatch")
    preprocessing = meta.get("preprocessing_policy", {"input": "raw"})
    image_input = preprocessing.get("input")
    frozen_policy = preprocessing.get("detector_policy")
    policy_id = preprocessing.get("detector_policy_id")
    if image_input not in ("raw", "bird-detect-v0") or (
        image_input == "bird-detect-v0"
        and (
            d["type"] not in ("species", "unified")
            or not isinstance(frozen_policy, dict)
            or frozen_policy.get("model") != "synthet/bird-detect-v0"
            or policy_id != fingerprint(frozen_policy)
        )
    ):
        raise Verification("invalid frozen preprocessing policy")
    classes = json.loads(artifact("classes.json").read_bytes())
    db_classes = rows(
        db,
        "SELECT class_index,label AS stable_label,species_id FROM classes WHERE dataset=? ORDER BY class_index",
        (did,),
    )
    if db_classes != classes:
        raise Verification("class map mismatch")
    stored = {
        r["asset"]: r
        for r in rows(
            db,
            """SELECT m.*,n.asset AS ann_asset,n.species_id,n.scene,p.asset AS src_asset,p.source,p.domain,
        p.blocked,a.path FROM members m JOIN annotations n ON n.id=m.annotation JOIN provenance p ON p.id=m.provenance_id
        JOIN assets a ON a.id=m.asset WHERE m.dataset=?""",
            (did,),
        )
    }
    count = len(stored)
    splits = {}
    with artifact("manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            aid = r["asset_id"]
            s = stored.pop(aid, None)
            if not s or s["blocked"] or (s["ann_asset"], s["src_asset"]) != (aid, aid):
                raise Verification("invalid asset/provenance linkage")
            pairs = (
                ("annotation", "annotation_id"),
                ("provenance_id", "provenance_id"),
                ("label", "training_label"),
                ("class_index", "class_index"),
                ("gid", "group_id"),
                ("split", "split"),
                ("source", "source"),
                ("domain", "domain"),
                ("species_id", "species_id"),
            )
            if (
                any(s[a] != r[b] for a, b in pairs)
                or classes[r["class_index"]]["stable_label"] != r["training_label"]
            ):
                raise Verification("frozen member mismatch")
            if splits.setdefault(r["group_id"], r["split"]) != r["split"]:
                raise Verification("group leakage")
            raw = safe(root, s["path"])
            if not raw.is_file() or (verify_assets and file_hash(raw) != aid):
                raise Verification("missing or damaged raw asset " + aid)
            if image_input == "bird-detect-v0" and s["scene"] == "bird":
                if s["label"] in AUX[1:]:
                    raise Verification("detector linkage on a negative class " + aid)
                expected = crop_fields(crops.fetch(db, aid, policy_id), aid, s["path"], policy_id)
                if any(k not in r or r[k] != v for k, v in expected.items()):
                    raise Verification("frozen detector result mismatch for " + aid)
                if r["derived_id"]:
                    path = safe(root, r["relative_path"])
                    if not path.is_file() or (verify_assets and file_hash(path) != r["sha256"]):
                        raise Verification("missing or damaged detector crop " + aid)
            elif (
                r["relative_path"] != s["path"]
                or r["sha256"] != aid
                or r.get("derived_id") is not None
                or any(k in r for k in CROP_METADATA_FIELDS)
                or (image_input == "bird-detect-v0" and s["label"] != s["scene"])
            ):
                raise Verification("invalid raw member input for " + aid)
    if stored:
        raise Verification("manifest missing members")
    history = group_history(db, d["lineage"])
    conflicts = {g: sorted(s) for g, s in history.items() if len(s) > 1}
    changed = [
        r[0]
        for r in db.execute(
            "SELECT m.asset FROM members m JOIN heads h ON h.asset=m.asset "
            "WHERE m.dataset=? AND m.split!='train' AND m.annotation!=h.annotation",
            (did,),
        )
    ]
    return {
        "dataset_id": did,
        "status": d["status"],
        "members": count,
        "digest": d["digest"],
        "current_group_conflicts": conflicts,
        "revised_eval_assets": changed,
    }


def validate(root, db, did):
    return verify_files(root, db, did, safe(root, "manifests/" + key(did)))


def doctor(root, db, repair=False):
    issues = []

    def issue(kind, path, movable=False):
        row = {"issue": kind, "path": path.relative_to(root).as_posix()}
        if repair and movable and not path.is_symlink():
            safe(root, row["path"])
            dest = safe(root, "quarantine/" + uuid.uuid4().hex + "-" + path.name)
            path.rename(dest)
            row["quarantined"] = dest.relative_to(root).as_posix()
        issues.append(row)

    expected = set()
    for r in rows(db, "SELECT id,path FROM assets"):
        expected.add(r["path"])
        path = safe(root, r["path"])
        if not path.is_file() or file_hash(path) != r["id"]:
            issue("missing_or_corrupt_asset", path)
    for path in sorted(safe(root, "raw").rglob("*")):
        if path.is_file() and path.relative_to(root).as_posix() not in expected:
            issue("orphan_raw", path, True)
    crops.audit(root, db, issue)
    existing = {r[0] for r in db.execute("SELECT id FROM datasets")}
    for path in safe(root, "manifests").iterdir():
        if path.name not in existing:
            issue("uncommitted_manifest", path, True)
    for path in safe(root, "staging").iterdir():
        issue("interrupted_staging", path, True)
    for did in sorted(existing):
        try:
            result = validate(root, db, did)
            if result["current_group_conflicts"]:
                issues.append(
                    {
                        "dataset": did,
                        "issue": "current_group_conflict",
                        "groups": result["current_group_conflicts"],
                    }
                )
        except (Invalid, OSError) as exc:
            issues.append({"dataset": did, "issue": str(exc)})
    integrity = db.execute("PRAGMA quick_check").fetchone()[0]
    foreign = rows(db, "PRAGMA foreign_key_check")
    return {
        "ok": not issues and not foreign and integrity == "ok",
        "issues": issues,
        "foreign_keys": foreign,
        "db_check": integrity,
    }
