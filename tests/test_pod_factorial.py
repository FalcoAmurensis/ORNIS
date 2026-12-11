import hashlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import pod_factorial as pod
import pod_factorial_jobs as jobs
import pod_factorial_receiver as receiver
from advanced_kd_train import recipe
from birdcam_factorial_registry import write_json


@pytest.mark.parametrize("reused", [(), ("ce",), ("ce", "0000")])
def test_scope_and_losses(reused):
    def audit(m):
        if m not in reused:
            raise ValueError("different training protocol")
        return {"origin": "reused"}

    manifest = jobs.decide_cells(audit)
    masks = [m for m in manifest if manifest[m]["origin"] == "train"]
    assert len(masks) == 17 - len(reused)
    assert len({jobs.experiment(m) for m in jobs.CELLS}) == 17
    selection = {
        "backbone": "convnext_tiny",
        "size": 384,
        "arm": "KD01",
        "seed": 42,
        "protocol": "pod-factorial-v1",
    }
    for m in jobs.CELLS:
        conf = recipe(selection, m, 42)
        assert conf["experiment"]["id"] == jobs.experiment(m)
        spec = conf["distillation"]
        assert spec["ce_weight"] == 1 and not spec["relation_loss"]["enabled"]
        assert bool(spec["logit_enabled"]) == (m != "ce")


def test_known_contrasts():
    values = {}
    for m in jobs.MASKS:
        s, c, l, e = [2 * int(b) - 1 for b in m]
        values[m] = 0.5 + 0.1 * s + 0.05 * l * e + 0.02 * s * c * l * e
    result = jobs.contrasts(values)
    assert len(result) == 15
    assert result["SDD"] == pytest.approx(0.2)
    assert result["LS × EA-KD"] == pytest.approx(0.1)
    assert result["SDD × CTKD × LS × EA-KD"] == pytest.approx(0.04)
    with pytest.raises(ValueError):
        jobs.contrasts(dict(values, ce=0.9))


def test_queue_fill_oom_and_resume(tmp_path):
    events, runs, live, completed = [], {}, set(), set()

    def launch(study, scratch, m, log):
        runs[m] = runs.get(m, 0) + 1
        events.append((m, set(live)))
        live.add(m)
        proc = Mock()
        checkpoints = study / (m + ".ckpt")
        if m == "1000" and runs[m] == 2:
            assert checkpoints.read_text() == "epoch 1"
        rc = 1 if m == "1000" and runs[m] == 1 else 0
        checkpoints.write_text("epoch 1")
        log.write_text("CUDA out of memory" if rc else "")
        remaining = 3 if m == "0001" else 0

        def poll():
            nonlocal remaining
            if remaining:
                remaining -= 1
                return None
            live.discard(m)
            return rc

        proc.poll = poll
        return proc

    # Refill after a short successful cell; drain both slots for a failed OOM cell.
    masks = ["0001", "1010", "1000", "0011", "0101"]
    jobs.schedule(
        tmp_path, tmp_path, masks, completed.__contains__, completed.add, launch, 0
    )
    assert completed == set(masks)
    assert events[2][1] == {"0001"}
    assert [peers for m, peers in events if m == "1000"][-1] == set()
    assert runs["1000"] == 2
    jobs.schedule(
        tmp_path,
        tmp_path,
        masks,
        completed.__contains__,
        completed.add,
        lambda *_: pytest.fail(),
        0,
    )


def test_retry_budget_persists(tmp_path):
    calls = []

    def launch(study, scratch, m, log):
        calls.append(m)
        log.write_text("I/O timeout")
        return Mock(poll=lambda: 1 if m == "0001" else 0)

    done = set()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="retry budget"):
            jobs.schedule(
                tmp_path,
                tmp_path,
                ["0001", "1000"],
                done.__contains__,
                done.add,
                launch,
                0,
            )
    assert calls.count("0001") == 3 and calls.count("1000") == 1 and done == {"1000"}


def test_four_slots_balanced_and_oom_cap(tmp_path):
    active = set()
    starts = []
    finished = set()

    def launch(study, scratch, mask, log):
        peers = active.copy()
        starts.append((mask, peers))
        active.add(mask)
        oom = mask == "0001" and sum(m == mask for m, _ in starts) == 1
        log.write_text("CUDA out of memory" if oom else "")
        calls = 0

        def poll():
            nonlocal calls
            calls += 1
            if calls == 1:
                return None
            active.discard(mask)
            return 1 if oom else 0

        return Mock(poll=poll)

    masks = ["0001", "0010", "0011", "0100", "1000", "1001", "1010", "1011"]
    jobs.schedule(
        tmp_path,
        tmp_path,
        masks,
        finished.__contains__,
        finished.add,
        launch,
        0,
        slots=4,
    )
    assert len(starts[3][1]) == 3
    assert sum(m.startswith("1") for m, _ in starts[:4]) == 2
    assert starts[4] == ("0001", set())
    assert max(len(peers) for _, peers in starts[4:]) <= 2
    assert finished == set(masks)


def test_lower_cap_preserves_four_active_jobs_and_refills_at_three(tmp_path):
    active = {}
    live = set(jobs.CELLS[:4])
    done = set()
    launches = []

    def process(mask, remaining):
        def poll():
            nonlocal remaining
            if remaining:
                remaining -= 1
                return None
            live.discard(mask)
            return 0

        return Mock(poll=poll)

    for i, m in enumerate(jobs.CELLS[:4]):
        active[m] = process(m, i + 1)
    write_json(
        tmp_path / "queue.json",
        {
            m: {"status": "running", "launches": 1, "failures": 0, "solo": False}
            for m in active
        },
    )

    def spawn(study, scratch, m, log):
        assert m not in active and len(live) < 3
        launches.append((m, len(done), len(live)))
        live.add(m)
        return process(m, 2)

    jobs.schedule(
        tmp_path,
        tmp_path,
        jobs.CELLS[:8],
        done.__contains__,
        done.add,
        spawn,
        0,
        slots=3,
        active=active,
    )
    assert launches[0][1:] == (2, 2)
    assert done == set(jobs.CELLS[:8])
    assert all(
        s["launches"] == 1 for s in jobs.read_json(tmp_path / "queue.json").values()
    )


def test_export_receiver_partial_repair_and_duplicate(tmp_path):
    study = tmp_path / "volume"
    study.mkdir()
    write_json(study / "manifest.json", {"seed": 42})
    artifact = study / "weights.pt"
    artifact.write_bytes(b"1234567890")
    pod.publish_index(study, "KD00001", [artifact])
    assert pod.verify_index(study, "KD00001")
    root = tmp_path / "local"

    class Source:
        def __init__(self):
            self.ranges = []

        def indexes(self):
            return ["KD00001.json"]

        def open(self, name, offset=0):
            if name.startswith("exports"):
                return (study / name).open("rb")
            self.ranges.append(offset)
            data = artifact.read_bytes()[offset:]
            if len(self.ranges) == 1:
                data = data[:4]
            return io.BytesIO(data)

    src = Source()
    with pytest.raises(OSError, match="Incomplete"):
        receiver.receive(src, root)
    assert not (root / "exports/KD00001.json").exists()
    receiver.receive(src, root)
    receiver.receive(src, root)
    assert src.ranges == [0, 4]
    (root / "weights.pt").write_bytes(b"xxxxxxxxxx")
    receiver.receive(src, root)
    assert (root / "weights.pt").read_bytes() == artifact.read_bytes()
    artifact.write_bytes(b"BAD")
    with pytest.raises(ValueError, match="Damaged"):
        pod.verify_index(study, "KD00001")


def test_bad_download_not_published(tmp_path):
    rec = {
        "path": "results/test.json",
        "bytes": 3,
        "sha256": hashlib.sha256(b"abc").hexdigest(),
    }
    with pytest.raises(ValueError, match="SHA-256"):
        receiver.fetch(Mock(open=lambda *_: io.BytesIO(b"bad")), tmp_path, rec, None)
    assert not (tmp_path / rec["path"]).exists()
    with pytest.raises(ValueError):
        receiver.safe_dest(tmp_path, "../elsewhere")


def test_first_boot_resumes_after_only_index_was_unpacked(tmp_path, monkeypatch):
    import tarfile

    import pod_factorial_inputs as inputs
    from advanced_kd_bundle import file_sha

    pins = tmp_path / "pins"
    pins.mkdir()
    extracted = tmp_path / "root"
    monkeypatch.setattr(inputs, "ROOT", extracted)
    monkeypatch.setattr(inputs, "MANIFEST", extracted / "missing")
    for name in ("advanced-kd-50-inputs", "advanced-kd-50-supplement"):
        folder = tmp_path / "import" / name
        folder.mkdir(parents=True)
        shard = tmp_path / "part-000.tar"
        data = name.encode()
        with tarfile.open(shard, "w") as archive:
            entry = tarfile.TarInfo(name + ".txt")
            entry.pax_headers["birdcam.sha256"] = hashlib.sha256(data).hexdigest()
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        pin = pins / (name + ".json")
        write_json(
            pin,
            {
                "version": 1,
                "files": 1,
                "shards": [
                    {
                        "name": shard.name,
                        "size": shard.stat().st_size,
                        "sha256": file_sha(shard),
                    }
                ],
            },
        )
        (folder / "index.json").write_bytes(pin.read_bytes())
        with tarfile.open(folder.with_suffix(".tar.gz"), "w:gz") as archive:
            archive.add(pin, arcname=name + "/index.json")
            archive.add(shard, arcname=name + "/" + shard.name)
    inputs.prepare_inputs(tmp_path, pins)
    assert len(list(extracted.glob("*.txt"))) == 2


def test_termination_opt_in(monkeypatch):
    monkeypatch.delenv("BIRDCAM_AUTO_TERMINATE", raising=False)
    monkeypatch.setattr(
        pod, "urlopen", lambda *_a, **_kw: pytest.fail("Unexpected shutdown")
    )
    pod.terminate_self()


def test_interrupted_checkpoint_keeps_previous_epoch(tmp_path, monkeypatch):
    import torch
    from train_birdtrace_kd_ft50 import atomic_torch_save

    checkpoint = tmp_path / "resume.pt"
    atomic_torch_save(checkpoint, {"epoch": 12})

    def interrupted(state, stage):
        stage.write_bytes(b"incomplete epoch 13")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError):
        atomic_torch_save(checkpoint, {"epoch": 13})
    assert torch.load(checkpoint, weights_only=True)["epoch"] == 12


def test_supervisor_lock_and_template_render(tmp_path, monkeypatch):
    import runpod_deploy
    from filelock import FileLock, Timeout

    lock = tmp_path / ".supervisor.lock"
    with FileLock(str(lock)), pytest.raises(Timeout), FileLock(str(lock), timeout=0):
        pytest.fail("duplicate supervisor")
    real = Path(runpod_deploy.__file__).resolve().parents[2]
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker/runpod-advanced-kd.json").write_bytes(
        (real / "docker/runpod-advanced-kd.json").read_bytes()
    )
    monkeypatch.setattr(runpod_deploy, "ROOT", tmp_path)
    image = "registry.example/team/birds@sha256:" + "f" * 64
    runpod_deploy.render(image, "private")
    folder = tmp_path / "build/runpod-deployment"
    assert json.loads((folder / "template.json").read_bytes())["image"] == image
    p = json.loads((folder / "pod.json").read_bytes())
    assert (
        p["gpu"]["count"] == 1 and p["mounts"]["network"][0]["volumeId"] == "oiz6kofny6"
    )


def test_cpu_receiver_fallback_and_remote_only_lifecycle(tmp_path, monkeypatch):
    from types import SimpleNamespace

    d = tmp_path / "remote"
    d.mkdir()
    write_json(d / "manifest.json", {"seed": 42})
    (d / "report.html").write_text("<h1>Finished</h1>")
    pod.publish_index(d, "final", [d / "report.html"])

    class Cpu:
        closed = False

        def open(self, name, offset=0):
            f = (d / name).open("rb")
            f.seek(offset)
            return f

        def indexes(self):
            return ["final.json"]

        def close(self):
            self.closed = True

    src = Cpu()
    monkeypatch.setattr(receiver, "S3", Mock(side_effect=OSError("S3 unavailable")))
    monkeypatch.setattr(receiver, "CpuSFTP", lambda _: src)
    args = SimpleNamespace(
        cpu_host="cpu", profile=None, status=False, output=tmp_path / "local"
    )
    receiver.sync_once(args)
    assert src.closed
    assert (args.output / "report.html").read_bytes() == (
        d / "report.html"
    ).read_bytes()


def test_report_contains_all_cells_and_export(tmp_path, monkeypatch):
    import advanced_kd_report
    import b1_resolution_data

    sel = {
        "protocol": "pod-factorial-v1",
        "size": 384,
        "arm": "KD01",
        "backbone": "convnext_tiny",
        "seed": 42,
    }
    write_json(tmp_path / "selection.json", sel)
    cells = {
        m: {"origin": "reused" if m in ("ce", "0000") else "train"} for m in jobs.CELLS
    }
    manifest = {"cells": cells}
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "queue.json", {})
    for m in cells:
        run = (
            tmp_path
            / ("references" if cells[m]["origin"] == "reused" else "runs")
            / (m + "-s42")
        )
        write_json(
            run / "metrics.json",
            {
                "weights_sha256": "x",
                "resources": {"total_training_seconds": 3600},
                "selected_epoch": {"macro_f1": 0.81, "loss": 0.3},
            },
        )
    monkeypatch.setattr(b1_resolution_data, "pixels_at_size", lambda *_: object())

    def score(study, out, ref, *_):
        n = 0 if ref["mask"] == "ce" else int(ref["mask"], 2)
        return {"accuracy": 0.75 + n * 0.01, "macro_f1": 0.72 + n * 0.01}

    monkeypatch.setattr(advanced_kd_report, "score", score)
    pod.report(tmp_path, tmp_path, manifest, [], [], "cpu")
    results = json.loads((tmp_path / "evaluation/results.json").read_bytes())
    assert len(results["cells"]) == 17 and len(results["effects"]["accuracy"]) == 15
    assert results["cells"]["1111"]["accuracy_delta_0000"] == pytest.approx(0.15)
    assert all(
        jobs.experiment(m) in (tmp_path / "evaluation/report.html").read_text()
        for m in cells
    )
    assert pod.verify_index(tmp_path, "final")
