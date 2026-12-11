import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import advanced_kd_worker as worker


def test_disjoint_roles_and_pairing():
    local = set(worker.assignments("local", "hybrid"))
    pod = set(worker.assignments("pod", "hybrid"))
    assert local.isdisjoint(pod) and local | pod == set(worker.MASKS)
    assert "0000" in local and set(worker.PILOTS) <= pod
    assert worker.assignments("pod", "pod-only") == worker.MASKS
    groups = list(worker.phase_groups(worker.MASKS, 2))
    assert len(groups) == 8
    assert all(a[0] != b[0] for a, b in groups)


def test_benchmark_retains_epochs_and_switches_by_phase(tmp_path, monkeypatch):
    args = SimpleNamespace(study=tmp_path)
    path = tmp_path / "pilot.json"
    state = {"trials": {}, "policy": {}}
    calls = []

    def train(args, masks, phase, limit=None, sample_gpu=False):
        calls.append((masks, phase, limit))
        for mask in masks:
            p = worker.progress(args.study, mask)
            assert p["phase"] == phase
            count = worker.epoch_count(args.study, mask, phase)
            total = 4
            end = count + 1 if limit else total
            for epoch in range(count + 1, end + 1):
                seconds = 10 if len(masks) == 1 else 12 if phase == "head" else 21
                p["epochs"].append(
                    {
                        "phase": phase,
                        "epoch": epoch,
                        "samples": 320,
                        "seconds": seconds,
                        "started_at": 10,
                        "finished_at": 10 + seconds,
                    }
                )
            p["phase"] = (
                phase
                if end < total
                else ("finetune" if phase == "head" else "complete")
            )
            worker.write_json(args.study / "runs" / f"{mask}-s42/progress.json", p)
        return {"oom_logs": [], "peak_used_mib": 16_000}

    monkeypatch.setattr(worker, "launch", train)
    worker.benchmark(args, path, state)
    assert state["policy"]["head"]["slots"] == 2
    assert state["policy"]["finetune"]["slots"] == 1
    assert len(calls) == 7
    worker.benchmark(args, path, worker.read_json(path))
    assert len(calls) == 7
    for mask in worker.PILOTS:
        assert worker.epoch_count(tmp_path, mask, "head") == 4
        assert worker.epoch_count(tmp_path, mask, "finetune") == 2
    worker.phase_run(args, worker.PILOTS, "finetune", 1)
    assert all(
        worker.progress(tmp_path, m)["phase"] == "complete" for m in worker.PILOTS
    )


def test_pair_oom_retains_successful_partner(tmp_path, monkeypatch):
    args = SimpleNamespace(study=tmp_path)
    calls = []

    def train(args, masks, phase):
        calls.append(masks)
        m = masks[-1]
        worker.write_json(
            args.study / "runs" / f"{m}-s42/progress.json",
            {"phase": "finetune", "phase_epoch": 0, "epochs": []},
        )
        return {"oom_logs": ["oom.log"] if len(masks) == 2 else []}

    monkeypatch.setattr(worker, "launch", train)
    assert worker.phase_run(args, worker.PILOTS, "head", 2) == 1
    assert calls == [worker.PILOTS, (worker.PILOTS[0],)]


def test_no_overlap_or_missing_receipt_cannot_enable_two():
    assert worker.benchmark_policy({"dual": {"unmeasured": True}})["slots"] == 1
    a, b = worker.PILOTS
    epoch = {"seconds": 12, "samples": 32, "started_at": 0, "finished_at": 10}
    trials = {m: {"epochs": {m: epoch}} for m in worker.PILOTS}
    trials["dual"] = {
        "epochs": {a: epoch, b: dict(epoch, started_at=10, finished_at=20)}
    }
    assert worker.benchmark_policy(trials)["slots"] == 1
    trials["dual"]["epochs"][b] = dict(epoch, samples=31)
    with pytest.raises(ValueError, match="sample counts"):
        worker.benchmark_policy(trials)


def test_worker_entry_recovers_interrupted_pilot_and_both_children_oom(tmp_path, monkeypatch):
    # Exercise the actual CLI, OS child processes, logs, epoch checkpoint files, and locks.
    # The trainer below replaces only CUDA training, and commits four epochs per phase.
    trainer = tmp_path / "fake_trainer.py"
    trainer.write_text(dedent("""
        import argparse, sys, time
        from pathlib import Path
        from advanced_kd_pilot import wait_for_peer
        from birdcam_factorial_registry import read_json, write_json

        p = argparse.ArgumentParser()
        p.add_argument('--study', type=Path)
        p.add_argument('--scratch')
        p.add_argument('--mask')
        p.add_argument('--seed')
        p.add_argument('--device')
        p.add_argument('--phase')
        p.add_argument('--prepare-only', action='store_true')
        p.add_argument('--max-epochs', type=int)
        a = p.parse_args()
        if a.prepare_only:
            sys.exit(0)
        path = a.study / 'runs' / (a.mask+'-s42') / 'progress.json'
        state = read_json(path) if path.exists() else {'phase':'head', 'phase_epoch':0, 'epochs':[]}
        assert state['phase'] == a.phase
        wait_for_peer(a.mask)
        for i in range(a.max_epochs or 4):
            epoch = state['phase_epoch'] + 1
            start = time.time()
            if a.max_epochs:
                time.sleep(0.18)
            stop = time.time()
            state['epochs'].append(dict(phase=a.phase, epoch=epoch, started_at=start,
                                        finished_at=stop, seconds=stop-start, samples=320))
            state['phase_epoch'] = epoch
            if epoch == 4:
                state.update(phase='finetune' if a.phase=='head' else 'complete', phase_epoch=0)
            write_json(path, state)
            if (not a.max_epochs and a.mask in ('1000','0001') and a.phase=='finetune'
                    and epoch == 3):
                print('torch.OutOfMemoryError: CUDA out of memory.', file=sys.stderr)
                sys.exit(1)
            if epoch == 4:
                break
        """), encoding="utf8")
    monkeypatch.setenv("PYTHONPATH", str(worker.HERE.parent))
    monkeypatch.setattr(worker, "TRAINER", trainer)
    monkeypatch.setattr(worker, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(worker, "measure_gpu", lambda: {
        "gpu": "simulated", "used_mib": 15_000, "total_mib": 24_576, "util_pct": 90})
    study = tmp_path / "study"
    worker.write_json(study / "selection.json", {"seed": 42})
    cmd = [str(worker.HERE), "run", "--study", str(study), "--scratch", str(tmp_path / "scratch")]
    monkeypatch.setattr(sys, "argv", [*cmd, "--role", "pod"])
    launch = worker.launch

    def interrupt_after_durable_pair(args, masks, phase, limit=None, sample_gpu=False):
        result = launch(args, masks, phase, limit, sample_gpu)
        if phase == "head" and len(masks) == 2:
            raise KeyboardInterrupt()
        return result

    monkeypatch.setattr(worker, "launch", interrupt_after_durable_pair)
    with pytest.raises(KeyboardInterrupt):
        worker.main()
    receipt = study / "worker" / "pod-pilot.json"
    assert worker.read_json(receipt)["trials"]["head"]["dual"]["pending"]
    monkeypatch.setattr(worker, "launch", launch)
    worker.main()
    policy = worker.read_json(receipt)["policy"]
    assert policy["head"]["slots"] == 1
    assert policy["finetune"]["speedup"] > 1 and policy["finetune"]["fallback"] == "pair OOM"
    monkeypatch.setattr(sys, "argv", [*cmd, "--role", "local"])
    worker.main()
    logs = list((study / "worker" / "logs").glob("*.log"))
    assert sum("CUDA out of memory" in p.read_text() for p in logs) == 2
    for mask in worker.MASKS:
        status = worker.progress(study, mask)
        assert status["phase"] == "complete"
        assert [r["epoch"] for r in status["epochs"]] == [1, 2, 3, 4] * 2
