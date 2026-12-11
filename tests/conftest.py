import io

import numpy as np
import pytest
from PIL import Image

from bird_data import core, pool


def picture(seed=1, size=(128, 128), fmt="PNG"):
    pixels = np.random.default_rng(seed).integers(0, 256, size=size, dtype=np.uint8)
    f = io.BytesIO()
    Image.fromarray(pixels).save(f, format=fmt)
    return f.getvalue()


@pytest.fixture
def setup(tmp_path):
    root = (tmp_path / "workspace").resolve()
    with core.writer(root, True):
        db = core.connect(root, True)
    yield root, db, core.config(root)
    db.close()


def add(
    setup,
    i,
    stable="tree_sparrow",
    session=None,
    approve=True,
    content=None,
    scene=None,
    domain="field",
):
    root, db, cfg = setup
    sid = core.species(db, stable)["id"] if stable else None
    scene = scene or ("bird" if stable else "empty")
    c = pool.Candidate(
        "local",
        str(i),
        session,
        stable or scene,
        sid,
        scene,
        "owned",
        "fixture",
        "local:synthetic",
        domain,
    )
    r = pool.ingest(root, db, cfg, c, io.BytesIO(content or picture(i)))
    if approve:
        with core.transaction(db):
            pool.review(db, cfg, r["asset"], "approve", "synthetic fixture", "tester", pid=c.pid)
    return r["asset"]


def mapped(db, stable, tid):
    s = core.species(db, stable)
    return core.resolve(
        db,
        stable,
        [
            {
                "id": tid,
                "name": s["scientific"],
                "rank": "species",
                "iconic_taxon_name": "Aves",
                "is_active": True,
            }
        ],
    )


@pytest.fixture
def kd_calibration(tmp_path, monkeypatch):
    import hashlib
    import ce_backbone_kd_train as kd

    if kd.CALIBRATION.is_file():
        return
    fixture = tmp_path / "calibration.json"
    fixture.write_bytes(b'{"split":"train","temperature":2,"alpha":0.5,"beta":10}')
    monkeypatch.setattr(kd, "CALIBRATION", fixture)
    monkeypatch.setattr(kd, "CALIBRATION_SHA", hashlib.sha256(fixture.read_bytes()).hexdigest())
