import json

import pytest
from conftest import add, mapped

from bird_data import core, dataset, pool


def test_fixed_splits_mapping_and_expansion(setup):
    root, db, cfg = setup
    core.register(db, "grosbeak", "밀화부리", "Eophona migratoria")
    old = add(setup, 51, "grosbeak")
    for i in range(20):
        add(setup, i + 1)
    with pytest.raises(core.Incomplete):
        dataset.build(root, db, cfg, "unified", "strict", 42, "yard")
    assert not (root / "manifests/unified-strict").exists()
    v1 = dataset.build(root, db, cfg, "unified", "v1", 42, "yard", True)
    md = root / "manifests/unified-v1/manifest.jsonl"
    lines = [json.loads(line) for line in md.read_text().splitlines()]
    m = {r["asset_id"]: r for r in lines}
    assert m[old]["training_label"] == "other_bird"
    assert {r["split"] for r in lines} == {"train", "val", "test"}
    snap = md.read_bytes()
    v2 = dataset.build(root, db, cfg, "unified", "v2", 42, "yard", True)
    assert v1["digest"] == v2["digest"]
    mapped(db, "grosbeak", 1001)
    core.set_state(db, "grosbeak", "active")
    add(setup, 62)
    v3 = dataset.build(root, db, cfg, "unified", "v3", 333, "yard", True)
    assert md.read_bytes() == snap
    new = {
        r["asset_id"]: r
        for r in map(
            json.loads, (root / "manifests/unified-v3/manifest.jsonl").read_text().splitlines()
        )
    }
    assert new[old]["training_label"] == "grosbeak"
    assert all(new[aid]["split"] == r["split"] for aid, r in m.items())
    assert dataset.validate(root, db, v3["dataset_id"])["members"] == 22
    a = next(r["asset_id"] for r in lines if r["split"] == "train")
    b = next(r["asset_id"] for r in lines if r["split"] == "val")
    pool.compare(db, a, b, True, "new duplicate evidence")
    stats = dataset.plan(db, cfg, "unified", 42, "yard")[2]
    assert stats["group_conflicts"] and stats["excluded"]["cross_split_group"] == 2
    assert dataset.validate(root, db, v1["dataset_id"])["current_group_conflicts"]


def test_open_set_reservations_survive_activation(setup):
    root, db, cfg = setup
    core.register(db, "grosbeak", "밀화부리", "Eophona migratoria")
    before = add(setup, 1, "grosbeak")
    dataset.reserve(db, "yard", "openset", "unknown species", stable="grosbeak")
    after = add(setup, 2, "grosbeak")
    known = add(setup, 3)
    dataset.reserve(db, "yard", "openset", "known comparison", asset=known)
    add(setup, 4, stable=None, scene="bird")
    data = dataset.plan(db, cfg, "openset", 1, "yard")[1]
    assert {r["asset_id"] for r in data} == {before, after, known}
    assert {r["training_label"] for r in data} == {"known", "unknown"}
    v = dataset.build(root, db, cfg, "openset", "v1", 1, "yard")
    assert v["status"] == "complete"
    assert not dataset.plan(db, cfg, "unified", 1, "yard")[1]
    mapped(db, "grosbeak", 333)
    core.set_state(db, "grosbeak", "active")
    fresh = add(setup, 5, "grosbeak")
    assert [r["asset_id"] for r in dataset.plan(db, cfg, "unified", 1, "yard")[1]] == [fresh]


def test_historical_other_bird_cannot_be_unseen(setup):
    root, db, cfg = setup
    core.register(db, "grosbeak", "밀화부리", "Eophona migratoria")
    add(setup, 1, "grosbeak")
    dataset.build(root, db, cfg, "unified", "one", 1, "yard", True)
    with pytest.raises(core.Invalid, match="trained"):
        dataset.reserve(db, "yard", "openset", "unseen", stable="grosbeak")


def test_field_and_manifest_integrity(setup):
    root, db, cfg = setup
    a = add(setup, 1)
    with pytest.raises(core.Incomplete):
        dataset.build(root, db, cfg, "field_test", "v1", 42, "yard", True)
    dataset.reserve(db, "yard", "field_test", "independent camera sampling", asset=a)
    v = dataset.build(root, db, cfg, "field_test", "v1", 42, "yard", True)
    path = root / "manifests" / v["dataset_id"] / "manifest.jsonl"
    with core.transaction(db):
        pool.review(db, cfg, a, "relabel", "corrected", "me", "japanese_tit")
    assert dataset.validate(root, db, v["dataset_id"])["revised_eval_assets"] == [a]
    with pytest.raises(core.Invalid):
        dataset.build(root, db, cfg, "field_test", "v1", 42, "yard", True)
    raw = core.one(db, "SELECT path FROM assets WHERE id=?", (a,))["path"]
    data = (root / raw).read_bytes()
    (root / raw).write_bytes(b"tampered")
    with pytest.raises(core.Verification):
        dataset.validate(root, db, v["dataset_id"])
    (root / raw).write_bytes(data)
    with path.open("ab") as f:
        f.write(b"{}")
    with pytest.raises(core.Verification):
        dataset.validate(root, db, v["dataset_id"])
    for rel in ("../outside", "C:/outside", "a/../../traversal"):
        with pytest.raises(core.Verification):
            core.safe(root, rel)
