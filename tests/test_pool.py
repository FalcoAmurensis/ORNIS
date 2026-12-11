import io
import sqlite3
from dataclasses import replace

import pytest
from conftest import add, mapped, picture

from bird_data import core, dataset, pool


def test_init_and_taxonomy(setup):
    root, db, _cfg = setup
    core.connect(root, True).close()
    assert len(dataset.labels(db, "unified")) == 24
    assert [r["stable_label"] for r in dataset.labels(db, "unified")][-3:] == list(core.AUX)
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    crow = core.species(db, "large_billed_crow")
    t = {
        "id": 99,
        "name": crow["scientific"],
        "rank": "species",
        "is_active": True,
        "iconic_taxon_name": "Aves",
    }
    for candidates in (
        [],
        [t, t],
        [dict(t, name="Old alias")],
        [dict(t, rank="genus")],
        [dict(t, is_active=False)],
    ):
        assert core.resolve(db, crow["stable_key"], candidates)["status"] == "needs_review"
    alias = dict(t, name="Another bird")
    assert core.resolve(db, crow["stable_key"], [alias], 99, "reviewed synonym")["taxon_id"] == 99
    assert core.resolve(db, "feral_pigeon", [dict(t, name="Columba livia")])["status"] == "needs_review"
    for _ in range(2):
        core.register(db, "grosbeak", "밀화부리", "Eophona migratoria", aliases=["alias"])
    with pytest.raises(core.Invalid):
        core.set_state(db, "grosbeak", "active")
    mapped(db, "grosbeak", 101)
    core.set_state(db, "grosbeak", "active")
    assert len(dataset.labels(db, "unified")) == 25
    core.set_state(db, "grosbeak", "disabled")
    core.connect(root, True).close()
    assert core.species(db, "grosbeak")["state"] == "disabled"


def test_corruption_limits_and_recovery(setup):
    root, db, cfg = setup
    c = pool.Candidate(
        "local", "1", None, "bird", None, "bird", "owned", "me", "local:test", "personal"
    )
    for payload in (b"<html>", picture()[:100], picture(size=(400, 400))):
        cfg["quality"]["max_pixels"] = 50000
        with pytest.raises(core.Invalid):
            pool.ingest(root, db, cfg, c, io.BytesIO(payload))
    cfg["http"]["max_bytes"] = 20
    with pytest.raises(core.Invalid):
        pool.ingest(root, db, cfg, c, io.BytesIO(picture()))
    assert not list((root / "staging").iterdir())
    cfg["http"]["max_bytes"] = 100000
    db.execute("CREATE TRIGGER fault BEFORE INSERT ON assets BEGIN SELECT RAISE(ABORT,'fixture'); END")
    with pytest.raises(sqlite3.IntegrityError):
        pool.ingest(root, db, cfg, c, io.BytesIO(picture()))
    assert dataset.doctor(root, db)["issues"][0]["issue"] == "orphan_raw"
    (root / "staging" / "part").write_bytes(b"x")
    assert len(dataset.doctor(root, db, True)["issues"]) == 2
    assert dataset.doctor(root, db)["ok"]
    db.execute("DROP TRIGGER fault")
    r = pool.ingest(root, db, cfg, c, io.BytesIO(picture()))
    path = core.one(db, "SELECT path FROM assets WHERE id=?", (r["asset"],))["path"]
    (root / path).unlink()
    assert not dataset.doctor(root, db)["ok"]
    pool.ingest(root, db, cfg, c, io.BytesIO(picture()))
    assert dataset.doctor(root, db)["ok"]


def test_provenance_revisions_and_conflict(setup):
    root, db, cfg = setup
    aid = add(setup, 1)
    sid = core.species(db, "japanese_tit")["id"]
    c = pool.Candidate(
        "inaturalist",
        "2",
        "1",
        "Parus minor",
        sid,
        "bird",
        "cc-by",
        "photographer",
        "https://www.inaturalist.org/observations/1",
        "public",
    )
    assert pool.ingest(root, db, cfg, c, io.BytesIO(picture(1)))["status"] == "linked"
    assert db.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 1
    (row,) = pool.review_list(db, cfg, "needs_review")
    assert len(row["sources"]) == 2
    with pytest.raises(core.Invalid):
        pool.review(db, cfg, aid, "approve", "yes", "tester")
    for action in ("relabel", "reject", "approve"):
        with core.transaction(db):
            pool.review(db, cfg, aid, action, "inspected", "tester", "japanese_tit", pid=c.pid)
    assert db.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 6
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE annotations SET reason='overwrite'")
    version = dataset.build(root, db, cfg, "unified", "1", 42, "yard", True)
    changed = replace(c, license="all-rights-reserved")
    assert pool.ingest(root, db, cfg, changed, None)["status"] == "metadata_only"
    with pytest.raises(core.Verification, match="revoked"):
        dataset.validate(root, db, version["dataset_id"])


def test_near_duplicate_and_transitive_groups(setup):
    _root, db, cfg = setup
    add(setup, 1, session="a")
    b = add(setup, 2, session="a")
    c = add(setup, 3, session="b", content=picture(2, fmt="JPEG"))
    add(setup, 4, session="b")
    assert (
        db.execute("SELECT distance FROM similar WHERE a=? AND b=?", sorted((b, c))).fetchone()[0] <= 4
    )
    assert dataset.plan(db, cfg, "unified", 42, "lineage")[2]["excluded"]["pending_duplicate"] >= 2
    pool.compare(db, b, c, True, "same original after compression")
    assert len({r[0] for r in db.execute("SELECT gid FROM groups")}) == 1
    assert len({m["split"] for m in dataset.plan(db, cfg, "unified", 42, "lineage")[1]}) == 1


def test_quality_and_unknown(setup):
    _root, db, cfg = setup
    add(setup, 1, stable=None, scene="bird")
    add(setup, 2, content=picture(2, size=(64, 64)))
    add(setup, 3, scene="mixed", stable=None)
    add(setup, 4, approve=False)
    for k, count in (("presence", 3), ("unified", 0), ("species", 0), ("openset", 0)):
        assert len(dataset.plan(db, cfg, k, 42, "test")[1]) == count
    assert pool.review_list(db, cfg, "pending")[0]["reason"] == "source label"
