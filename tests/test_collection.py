import copy
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest
from conftest import mapped, picture

from bird_data import core, inat, jobs

OBS = json.loads((Path(__file__).parent / "fixtures/observation.json").read_text())


class FixtureHTTP:
    def __init__(self):
        self.requests = []
        self.downloads = []
        self.down = None
        self.fail_asset = None

    def json(self, url, params):
        self.requests.append((url, params))
        if self.down:
            raise self.down
        if url == "/places/autocomplete":
            return {"results": [{"id": 3, "admin_level": 0, "name": "South Korea"}], "total_results": 1}
        if url == "/taxa":
            return {
                "results": [
                    {
                        "id": 100,
                        "name": "Passer montanus",
                        "rank": "species",
                        "is_active": True,
                        "iconic_taxon_name": "Aves",
                    }
                ],
                "total_results": 1,
            }
        if "id_above" not in params:
            return {"total_results": 51, "results": [OBS]}
        if params["id_above"] >= 551:
            return {"total_results": 0, "results": []}
        if params["id_above"] == 550:
            tail = copy.deepcopy(OBS)
            tail["id"] = 551
            tail["photos"] = [
                dict(
                    tail["photos"][0],
                    id=900,
                    url="https://inaturalist-open-data.s3.amazonaws.com/photos/900/square.jpg",
                )
            ]
            return {"results": [tail], "total_results": 1}
        return {"results": [dict(OBS, id=i) for i in range(501, 551)], "total_results": 51}

    def open(self, url, hosts):
        pid = int(url.split("/")[-2])
        self.downloads.append(pid)
        if pid == self.fail_asset:
            raise inat.Network("fixture timeout", True)
        return io.BytesIO(picture(pid))

    def retry(self, fn):
        return fn()


def test_availability_photo_counts_and_resume(setup):
    root, db, cfg = setup
    http = FixtureHTTP()
    adapter = inat.INaturalist(cfg, http)
    with pytest.raises(core.Invalid):
        jobs.query(db, cfg, "tree_sparrow", 3)
    core.resolve(db, "tree_sparrow", adapter.resolve_taxon("Passer montanus"))
    q = jobs.query(db, cfg, "tree_sparrow", 3)
    row = adapter.scan(q, "kr", "cc-by")
    assert row["observation_count"] == 51 and row["photo_count"] is None
    row = adapter.scan(q, "kr", "cc-by", True)
    assert row["photo_count"] == 2 and row["shortage"] == 1 and not http.downloads
    http.down = inat.Network("timeout", True)
    row = adapter.scan(q, "kr", "cc-by")
    assert row["status"] == "unavailable" and row["observation_count"] is None
    http.down = None
    jid = jobs.create(db, q)
    http.fail_asset = 900
    with pytest.raises(inat.Network):
        jobs.resume(root, db, cfg, adapter, jid)
    saved = jobs.summary(db, jid)
    assert saved["status"] == "retry" and saved["unique_assets"] == 1 and saved["approved"] == 0
    http.fail_asset = None
    final = jobs.resume(root, db, cfg, adapter, jid)
    assert final["status"] == "partial" and final["unique_assets"] == 2
    assert http.downloads == [800, 900, 900] and final["items"] == {"ok": 2, "denied": 2}
    assert jobs.resume(root, db, cfg, adapter, jid)["items"] == final["items"]
    assert db.execute("SELECT COUNT(*) FROM assets").fetchone()[0] == 2
    assert db.execute("SELECT COUNT(*) FROM provenance").fetchone()[0] == 2


def test_permanent_errors_are_not_retried(setup, monkeypatch):
    root, db, cfg = setup
    mapped(db, "tree_sparrow", 100)
    http = FixtureHTTP()

    def denied(url, hosts):
        http.downloads.append(url)
        raise inat.Network("HTTP 403")

    monkeypatch.setattr(http, "open", denied)
    jid = jobs.create(db, jobs.query(db, cfg, "tree_sparrow", 3, region="world"))
    state = jobs.resume(root, db, cfg, inat.INaturalist(cfg, http), jid)
    assert state["items"] == {"failed": 2, "denied": 2}
    assert len(http.downloads) == 2 and state["unique_assets"] == 0


def test_conflicting_rights_on_rediscovery(setup):
    root, db, cfg = setup
    mapped(db, "tree_sparrow", 100)

    class ChangedRights(FixtureHTTP):
        def json(self, url, params):
            result = super().json(url, params)
            if params.get("id_above") == 550:
                revised = copy.deepcopy(OBS["photos"][0])
                revised["license_code"] = None
                result["results"][0]["photos"].append(revised)
            return result

    http = ChangedRights()
    jid = jobs.create(db, jobs.query(db, cfg, "tree_sparrow", 3, "world"))
    state = jobs.resume(root, db, cfg, inat.INaturalist(cfg, http), jid)
    assert state["unique_assets"] == 1 and state["items"] == {"denied": 3, "ok": 1}
    assert db.execute("SELECT blocked FROM provenance WHERE external_id='800'").fetchone()[0] == 1


@pytest.mark.parametrize("problem", [429, 503, "timeout"])
def test_transport_backoff(problem, monkeypatch):
    opts = {"attempts": 3, "interval": 1.1, "timeout": 10}
    transport = inat.HTTP(opts)
    calls, sleeps = [], []
    monkeypatch.setattr(inat.time, "sleep", sleeps.append)
    monkeypatch.setattr(
        inat.socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("8.8.8.8", 443))]
    )

    def fake(req, timeout):
        calls.append(req)
        if len(calls) == 1:
            if problem == "timeout":
                raise URLError(TimeoutError())
            raise HTTPError(req.full_url, problem, "fixture", {"Retry-After": "5"}, io.BytesIO())
        return io.BytesIO(b'{"results":[],"total_results":0}')

    monkeypatch.setattr(transport.opener, "open", fake)
    assert transport.json("/observations", {})["total_results"] == 0
    assert len(calls) == 2 and max(sleeps) >= (1 if problem == "timeout" else 4)


def test_limits_and_urls(monkeypatch):
    h = inat.HTTP({"attempts": 3, "interval": 1.1, "timeout": 10})
    calls = []

    def transient():
        calls.append(1)
        raise inat.Network("fixture", True)

    monkeypatch.setattr(inat.time, "sleep", lambda _: None)
    with pytest.raises(inat.Network):
        h.retry(transient)
    assert len(calls) == 3
    for url in (
        "https://127.0.0.1/photo",
        "http://static.inaturalist.org/photos/1/square.jpg",
        "https://user@static.inaturalist.org/photos/1/square.jpg",
        "https://static.inaturalist.org:42/photos/1/square.jpg",
    ):
        with pytest.raises(core.Invalid):
            inat.media_url(url, "large")
    monkeypatch.setattr(
        inat.socket, "getaddrinfo", lambda *a, **k: [(None, None, None, None, ("127.0.0.1", 443))]
    )
    with pytest.raises(core.Invalid, match="private"):
        h.json("/taxa", {})
