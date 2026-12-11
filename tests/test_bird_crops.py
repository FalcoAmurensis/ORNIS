import io
import sqlite3

import pytest
from conftest import add, picture
from PIL import Image, ImageChops, ImageOps

from bird_data import core, crops


def test_v1_migration_preserves_rows(tmp_path):
    root = tmp_path.resolve()
    registry = root / "registry.sqlite"
    old = sqlite3.connect(registry)
    old.executescript((core.PACKAGE / "001.sql").read_text("utf-8") + "\nPRAGMA user_version=1;")
    old.execute(
        "INSERT INTO species VALUES(1,'demo','demo','Demo bird','','[]','active','then','then')"
    )
    old.commit()
    old.close()
    db = core.connect(root)
    try:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("SELECT stable_key FROM species").fetchone()[0] == "demo"
        assert db.execute("SELECT count(*) FROM bird_crops").fetchone()[0] == 0
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        db.close()


def test_oriented_crop_cache_miss_and_repair(setup, monkeypatch):
    root, db, cfg = setup
    exif = Image.Exif()
    exif[274] = 6
    with Image.open(io.BytesIO(picture(4, (110, 140)))) as source:
        buffer = io.BytesIO()
        source.save(buffer, format="JPEG", exif=exif)
    original = buffer.getvalue()
    hit = add(setup, 4, content=original)
    miss = add(setup, 5)
    before = db.execute("SELECT * FROM heads ORDER BY asset").fetchall()
    calls = []

    def factory(root, cfg):
        def predict(images):
            calls.append([im.size for im in images])
            return [
                [
                    {"score": 0.67, "xyxy": [0, 20, 27, 42]},
                    {"score": 0.88, "xyxy": [50, 10, 105, 70]},
                ],
                [],
            ]

        return predict

    monkeypatch.setattr(crops, "create_predictor", factory)
    assert crops.ensure(root, db, cfg, []) == {}
    result = crops.ensure(root, db, cfg, [hit, miss, hit])
    assert calls == [[(110, 140), (128, 128)]]
    assert result[hit]["status"] == "detected_multiple"
    assert [b["score"] for b in result[hit]["boxes"]] == [0.88, 0.67]
    assert result[miss]["status"] == "no_detection" and result[miss]["path"] is None
    assert result[hit]["crop_xyxy"] == [39, 0, 110, 82]
    path = root / result[hit]["path"]
    with Image.open(path) as png, Image.open(io.BytesIO(original)) as raw:
        expected = ImageOps.exif_transpose(raw).convert("RGB").crop((39, 0, 110, 82))
        assert png.format == "PNG" and ImageChops.difference(png, expected).getbbox() is None
    assert db.execute("SELECT * FROM heads ORDER BY asset").fetchall() == before
    monkeypatch.setattr(crops, "create_predictor", lambda *_: pytest.fail("reloaded detector"))
    assert crops.ensure(root, db, cfg, [hit, miss]) == result
    path.write_bytes(b"bad crop")
    with pytest.raises(core.Verification, match="damaged derived"):
        crops.ensure(root, db, cfg, [hit])
    issues = []
    crops.audit(root, db, lambda kind, p, movable=False: issues.append((kind, p, movable)))
    assert ("missing_or_corrupt_crop", path, True) in issues
    path.unlink()
    assert crops.ensure(root, db, cfg, [hit])[hit] == result[hit]
    assert core.file_hash(path) == result[hit]["sha256"]
    source_rel = core.one(db, "SELECT path FROM assets WHERE id=?", (miss,))["path"]
    (root / source_rel).write_bytes(b"corrupt original")
    with pytest.raises(core.Verification, match="damaged raw asset"):
        crops.ensure(root, db, cfg, [miss])


def test_batch_failure_retry_and_evidence_integrity(setup, monkeypatch):
    root, db, cfg = setup
    ids = [add(setup, 11), add(setup, 12)]
    output = [[{"score": 0.8, "xyxy": [6, 5, 55, 57]}], []]
    monkeypatch.setattr(crops, "create_predictor", lambda *_: lambda images: output)
    db.execute(
        "CREATE TRIGGER fault BEFORE INSERT ON bird_crops WHEN new.status='no_detection' "
        "BEGIN SELECT RAISE(ABORT,'fixture'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        crops.ensure(root, db, cfg, ids)
    assert db.execute("SELECT count(*) FROM bird_crops").fetchone()[0] == 0
    assert not list((root / "derived").rglob("*.png")) and not list((root / "staging").iterdir())
    db.execute("DROP TRIGGER fault")
    output[1] = [{"score": float("nan"), "xyxy": [0, 0, 7, 9]}]
    with pytest.raises(core.Invalid, match="score or coordinates"):
        crops.ensure(root, db, cfg, ids)
    assert db.execute("SELECT count(*) FROM bird_crops").fetchone()[0] == 0
    output[1] = []
    assert len(crops.ensure(root, db, cfg, ids)) == 2
    db.execute("UPDATE bird_crops SET boxes='[]' WHERE asset=?", (ids[0],))
    with pytest.raises(core.Verification, match="damaged detector evidence"):
        crops.fetch(db, ids[0])
