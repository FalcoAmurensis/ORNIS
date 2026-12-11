import pytest
from conftest import add, picture

from bird_data import core, dataset, pool


def test_complete_seed_dataset_with_all_classes(setup):
    root, db, cfg = setup
    for i, (stable,) in enumerate(db.execute("SELECT stable_key FROM species ORDER BY id"), 1):
        add(setup, i, stable)
    core.register(db, "outside", "기타", "Synthetic species")
    add(setup, 22, "outside")
    add(setup, 23, stable=None, scene="empty")
    add(setup, 24, stable=None, scene="non_bird")
    result = dataset.build(root, db, cfg, "unified", "full", 1, "yard")
    assert result["status"] == "complete"
    assert dataset.validate(root, db, result["dataset_id"])["members"] == 24
    stats = dataset.plan(db, cfg, "unified", 1, "yard")[2]
    assert not stats["missing_classes"] and all(n == 1 for n in stats["actual"].values())
    assert all(n > 0 for n in stats["shortage"].values())


def test_small_target_precedes_grouped_allocation(setup):
    root, db, cfg = setup
    for i in range(30):
        add(setup, i + 1)
    cfg["dataset"]["target"] = 8
    first = dataset.plan(db, cfg, "species", 7, "yard")
    assert len(first[1]) == 8 and set(first[2]["splits"]) == {"train", "val", "test"}
    v = dataset.build(root, db, cfg, "species", "small", 7, "yard", True)
    same = dataset.build(root, db, cfg, "species", "repeat", 7, "yard", True)
    assert v["digest"] == same["digest"]
    with pytest.raises(core.Invalid, match="lineage-reason"):
        dataset.build(root, db, cfg, "species", "alternate", 7, "new-benchmark", True)
    dataset.build(
        root,
        db,
        cfg,
        "species",
        "alternate",
        7,
        "new-benchmark",
        True,
        lineage_reason="independent experiment",
    )
    cfg["dataset"]["domains"] = ["public"]
    assert len(dataset.plan(db, cfg, "species", 7, "yard")[1]) == 0


def test_failed_dataset_commit_is_recoverable(setup, monkeypatch):
    root, db, cfg = setup
    add(setup, 1)
    v = dataset.build(root, db, cfg, "unified", "old", 1, "yard", True)

    def fail(*args, **kwargs):
        raise core.Verification("fixture commit failure")

    with monkeypatch.context() as patch:
        patch.setattr(dataset, "verify_files", fail)
        with pytest.raises(core.Verification):
            dataset.build(root, db, cfg, "unified", "new", 1, "yard", True)
    assert not list((root / "staging").iterdir()) and not (root / "manifests/unified-new").exists()
    orphan = root / "manifests/unified-orphan"
    orphan.mkdir()
    assert dataset.doctor(root, db, True)["issues"][0]["issue"] == "uncommitted_manifest"
    assert dataset.validate(root, db, v["dataset_id"])["members"] == 1


def test_local_denied_provenance_reuses_hash_without_copy(setup, tmp_path):
    root, db, cfg = setup
    aid = add(setup, 1)
    f = tmp_path / "no-rights.png"
    f.write_bytes(picture(1))
    (result,) = pool.local_import(
        root, db, cfg, f, "tree_sparrow", None, None, "unknown", "tester", "unlicensed", "public"
    )
    assert result["status"] == "metadata_only"
    assert db.execute("SELECT COUNT(*) FROM provenance WHERE asset=?", (aid,)).fetchone()[0] == 2
    assert pool.review_list(db, cfg, "needs_review")[0]["id"] == aid
    candidates = pool.review_list(db, cfg)[0]["sources"]
    denied = next(x for x in candidates if x["blocked"])
    with pytest.raises(core.Invalid):
        pool.review(db, cfg, aid, "approve", "why", "reviewer", pid=denied["id"])
