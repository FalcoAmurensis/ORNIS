import csv
import json

import pytest
from conftest import picture

from bird_data.cli import main


def test_offline_cli_flow(tmp_path, capsys):
    root = tmp_path / "work"

    def run(*args, code=0, jsonl=False):
        result = main([*map(str, args), "--workspace", str(root)])
        output = capsys.readouterr()
        assert result == code, output
        if code not in (0, 4) or not output.out.strip():
            return output
        if jsonl:
            return [json.loads(line) for line in output.out.splitlines()]
        return json.loads(output.out)

    assert run("init")["species"] == 21
    assert run("doctor")["ok"]
    path = tmp_path / "sample.png"
    path.write_bytes(picture())
    (item,) = run("import", "local", path, "--species", "tree_sparrow", "--rights", "owned")
    aid = item["asset"]
    assert run("qc", "run", "--pending")[0]["species_eligible"]
    assert run("review", "list", "--status", "pending")[0]["id"] == aid
    assert run("dataset", "plan")["total"] == 0
    batch = tmp_path / "batch.csv"
    with batch.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(
            [
                ["asset", "action", "reason"],
                [aid, "approve", "checked"],
                ["missing", "approve", "checked"],
            ]
        )
    run("review", "import", batch, code=2)
    assert run("review", "list", "--status", "pending")[0]["id"] == aid
    run("review", "approve", aid, "--reason", "checked")
    assert (
        run("dataset", "build", "--version", "demo", "--allow-partial", code=4)["status"] == "partial"
    )
    assert run("dataset", "validate", "unified-demo")["members"] == 1
    assert run("dataset", "stats", "unified-demo")["missing_classes"]
    assert run("dataset", "export", "unified-demo", jsonl=True)[0]["asset_id"] == aid
    run("dataset", "revoke", "unified-demo", "--reason", "withdrawn")
    run("dataset", "export", "unified-demo", code=5)
    assert run("scan", "--species", "active", "--source", "local", code=4)[0]["status"] == "unsupported"


def test_live_smoke_opt_in(tmp_path, monkeypatch):
    import os

    if os.environ.get("BIRD_DATA_LIVE_SMOKE") not in ("metadata", "one-photo"):
        pytest.skip("explicit BIRD_DATA_LIVE_SMOKE opt-in required")
    from contextlib import closing

    from bird_data import core, inat, jobs

    with core.writer(tmp_path, True), closing(core.connect(tmp_path, True)) as db:
        cfg = core.config(tmp_path)
        api = inat.INaturalist(cfg)
        taxa = api.resolve_taxon("Passer montanus")
        exact = [
            t
            for t in taxa
            if t["name"] == "Passer montanus" and t["rank"] == "species" and t["is_active"]
        ]
        assert len(exact) == 1
        core.resolve(db, "tree_sparrow", taxa, exact[0]["id"], "smoke: verified exact species")
        q = jobs.query(db, cfg, "tree_sparrow", 1, "world")
        assert api.scan(q, "world", "cc-by")["status"] == "ok"
        if os.environ["BIRD_DATA_LIVE_SMOKE"] == "one-photo":
            assert jobs.resume(tmp_path, db, cfg, api, jobs.create(db, q))["unique_assets"] == 1
