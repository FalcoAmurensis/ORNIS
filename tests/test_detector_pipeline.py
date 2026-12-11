import json

from conftest import picture

from bird_data import core, crops, detector
from bird_data.cli import main


def test_registered_detector_drives_import_build_and_export(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "registry"

    def run(*args, code=0, lines=False):
        result = main(["--workspace", str(workspace), *map(str, args)])
        capture = capsys.readouterr()
        assert result == code, capture
        if code not in (0, 4):
            return json.loads(capture.err)
        return (
            [json.loads(line) for line in capture.out.splitlines()]
            if lines
            else json.loads(capture.out)
        )

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"pinned-test-weights")
    monkeypatch.setattr(detector, "SHA256", core.file_hash(ckpt))
    seen_batches = []

    def factory(root, cfg):
        def detect(images):
            seen_batches.append(len(images))
            return [[{"score": 0.9, "xyxy": [10, 25, 49, 80]}] for _ in images]

        return detect

    monkeypatch.setattr(crops, "create_predictor", factory)
    run("init")
    path = tmp_path / "first.png"
    path.write_bytes(picture(seed=91))
    original = run("import", "local", path, "--species", "tree_sparrow", "--rights", "owned")[0]
    assert "bird_detection" not in original
    run("review", "approve", original["asset"], "--reason", "fixture bird")
    run(
        "dataset",
        "build",
        "--type",
        "species",
        "--version",
        "before",
        "--allow-partial",
        code=4,
    )
    before = run("dataset", "export", "species-before", lines=True)
    assert before[0]["derived_id"] is None

    ckpt_bad = tmp_path / "bad.pt"
    ckpt_bad.write_bytes(b"different")
    assert run("detector", "install", "--weights", ckpt_bad, code=5)["code"] == 5
    assert run("detector", "install", "--weights", ckpt)["weights_verified"]
    hit = run("crop", "run", "--asset", original["asset"])
    assert hit["status"] == "detected_single"
    extra = tmp_path / "new.png"
    extra.write_bytes(picture(seed=123))
    added = run("import", "local", extra, "--scene", "empty", "--rights", "owned")[0]
    assert added["bird_detection"]["status"] == "detected_single"
    review = run("review", "list", "--status", "pending")[0]
    assert (
        review["scene"] == "empty" and review["bird_detection"]["id"] == added["bird_detection"]["id"]
    )
    run("review", "approve", added["asset"], "--reason", "fixture background")
    run("dataset", "build", "--version", "after", "--allow-partial", code=4)
    results = {r["asset_id"]: r for r in run("dataset", "export", "unified-after", lines=True)}
    bird = results[original["asset"]]
    assert bird["source_sha256"] == original["asset"] and bird["derived_id"] == hit["id"]
    assert bird["relative_path"] == hit["path"] and bird["crop_xyxy"] == [2, 14, 57, 91]
    negative = results[added["asset"]]
    assert negative["training_label"] == "empty" and negative["derived_id"] is None
    assert negative["relative_path"].startswith("raw/") and negative["sha256"] == added["asset"]
    assert run("dataset", "export", "species-before", lines=True) == before
    assert run("crop", "run")["processed"] == 2
    assert seen_batches == [1, 1]
    assert run("doctor")["ok"]
    (workspace / hit["path"]).write_bytes(b"tampered")
    assert run("dataset", "export", "unified-after", code=5)["code"] == 5
    assert run("dataset", "validate", "species-before")["members"] == 1
