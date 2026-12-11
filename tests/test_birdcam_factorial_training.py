"""Short CPU integrations for the real factorial stage/optimizer/checkpoint code."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import train_birdcam_factorial as training
from birdcam_factorial_losses import FactorialLoss
from birdcam_factorial_registry import make_config
from birdtrace_kd_cache import SplitCache
from train_birdtrace_kd import canonical_teacher, finetune, head_epochs, snapshot


class TinyStudent(torch.nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 5, 1), torch.nn.BatchNorm2d(5)
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(0.2), torch.nn.Linear(5, classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


def inputs():
    g = torch.Generator().manual_seed(15)
    images = {
        s: torch.randint(0, 256, (n, 3, 7, 7), dtype=torch.uint8, generator=g)
        for s, n in (("train", 36), ("val", 6))
    }
    labels = {s: torch.arange(len(x)) % 3 for s, x in images.items()}
    caches = {}
    for s, x in images.items():
        dims = [len(x), 2 if s == "train" else 1]
        caches[s] = SplitCache(
            *(torch.randn(*dims, d, generator=g).numpy() for d in (3, 9))
        )
    regions = torch.randn(36, 2, 20, 3, generator=g).numpy()
    return images, labels, caches, regions


def config(experiment, b1="KD03"):
    return make_config(
        experiment,
        {
            "baselines": {
                "B0": {"status": "frozen", "source_experiment": "KD00"},
                "B1": {"status": "frozen", "source_experiment": b1},
            },
            "study_controls": {"probe_epochs": 2, "max_ft_epochs": 2, "patience": 5},
        },
        seed=22,
    )


def start(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["experiment"]["seed"])
    model = TinyStudent()
    rng = torch.get_rng_state()
    objective = FactorialLoss(cfg)
    torch.set_rng_state(rng)
    return model, objective


@pytest.mark.parametrize(
    "stage,epoch",
    [(training.PROBE, 1), (training.PROBE, 2), (training.FT, 1), (training.FT, 2)],
)
def test_resume_restores_student_temperature_optimizer_rng_and_selection(
    tmp_path, monkeypatch, stage, epoch
):
    cfg = config("KD11111")
    images, labels, caches, regions = inputs()
    device = torch.device("cpu")

    def run(path):
        model, objective = start(cfg)
        training.fit(
            cfg,
            path,
            model,
            objective,
            images,
            labels,
            caches,
            regions,
            ["a", "b", "c"],
            device,
            "same fingerprint",
        )
        return torch.load(path / "resume.pt", weights_only=True)

    full, part = tmp_path / "full", tmp_path / "part"
    full.mkdir()
    part.mkdir()
    expected = run(full)
    save = training.atomic_torch_save

    def interrupt(path, state):
        save(path, state)
        if (state["stage"], state["epoch"]) == (stage, epoch):
            raise InterruptedError("test epoch boundary")

    monkeypatch.setattr(training, "atomic_torch_save", interrupt)
    with pytest.raises(InterruptedError):
        run(part)
    monkeypatch.setattr(training, "atomic_torch_save", save)
    actual = run(part)
    assert actual["best"] == expected["best"]
    for key in ("objective", "model", "best_objective", "best_student"):
        assert actual[key].keys() == expected[key].keys()
        for name in actual[key]:
            assert torch.equal(actual[key][name], expected[key][name]), (key, name)
    assert torch.equal(actual["rng"][0], expected["rng"][0])
    for one, two in zip(actual["history"], expected["history"], strict=True):
        assert one["optimizer_batches"] == two["optimizer_batches"]
        assert one["validation"] == two["validation"]


@pytest.mark.parametrize(
    "experiment,b1,alpha,beta",
    [
        ("KD00000", "KD03", 0.0, 0.0),
        ("KD00001", "KD01", 0.5, 0.0),
        ("KD00001", "KD02", 0.0, 10.0),
        ("KD00001", "KD03", 0.5, 10.0),
    ],
)
def test_no_module_stages_replay_legacy_cpu_updates(
    tmp_path, experiment, b1, alpha, beta
):
    cfg = config(experiment, b1)
    images, labels, caches, _ = inputs()
    keys = ["a", "b", "c"]
    device = torch.device("cpu")
    model, objective = start(cfg)
    training.fit(
        cfg,
        tmp_path,
        model,
        objective,
        images,
        labels,
        caches,
        None,
        keys,
        device,
        "parity",
    )
    actual = torch.load(tmp_path / "resume.pt", weights_only=True)
    model, _ = start(cfg)
    frozen = training.frozen_features(model, images, device)
    teachers = {s: canonical_teacher(c, len(labels[s])) for s, c in caches.items()}
    ce = torch.nn.CrossEntropyLoss(weight=torch.ones(len(keys)))
    knobs = {"temperature": 2.0, "alpha": alpha, "beta": beta}
    probe = head_epochs(
        model,
        frozen,
        labels,
        caches["train"],
        ce,
        keys,
        device,
        2,
        teachers,
        knobs,
        lambda _: None,
    )
    native = []

    def capture(record):
        native.append((snapshot(model), record))

    finetune(
        model,
        probe,
        images,
        labels,
        caches["train"],
        ce,
        keys,
        device,
        2,
        teachers,
        knobs,
        capture,
    )
    for name, tensor in native[-1][0].items():
        torch.testing.assert_close(actual["model"][name], tensor, rtol=1e-5, atol=2e-7)
    for new, old in zip(
        actual["history"], probe[2] + [r for _, r in native], strict=True
    ):
        assert new["macro_f1"] == old["macro_f1"]
        assert np.isclose(new["loss"], old["loss"], rtol=1e-6, atol=1e-7)


def test_worker_evaluation_retry_reloads_selected_student_only(tmp_path, monkeypatch):
    import evaluate_birdcam_factorial
    import evaluate_expanded_kd
    import expanded_field_inputs
    from analyze_birdcam_factorial import analyze, load_runs
    from run_birdcam_factorial import run_one

    lock = tmp_path / "model.lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(training, "LOCK", lock)
    cfg = config("KD01010")
    cfg["study_controls"]["manifest_sha256"] = training.json_digest("synthetic")
    keys = [f"bird-{i}" for i in range(50)]
    g = torch.Generator().manual_seed(19)
    rows, images, caches = {}, {}, {}
    for s in ("train", "val", "test"):
        images[s] = torch.randint(0, 256, (50, 3, 7, 7), generator=g, dtype=torch.uint8)
        rows[s] = [
            {
                "photo_id": f"{s}-{i}",
                "group_id": f"group-{s}-{i}",
                "class_index": i,
                "training_label": key,
                "sha256": training.json_digest([s, i]),
            }
            for i, key in enumerate(keys)
        ]
        if s != "test":
            dims = (50, 2 if s == "train" else 1)
            caches[s] = SplitCache(
                *(torch.randn(*dims, d, generator=g).numpy() for d in (50, 9))
            )
    monkeypatch.setattr(training, "open_inputs", lambda _: (keys, rows, caches, None))
    monkeypatch.setattr(training, "build_model", lambda *args: TinyStudent(50))
    monkeypatch.setattr(
        training, "decode_split", lambda members, root, tmp, s: images[s]
    )
    monkeypatch.setattr(
        evaluate_expanded_kd, "external_examples", lambda *_: ([], None, {})
    )
    monkeypatch.setattr(
        expanded_field_inputs,
        "field_crops",
        lambda *_: (images["test"][:3], rows["test"][:3], {"boxes_sha256": "a" * 64}),
    )
    selected = {}
    native_evaluate = evaluate_birdcam_factorial.evaluate_student

    def evaluate(model, samples, pixels, targets, classes, root, run_dir, device):
        assert (run_dir / "weights.pt").exists()
        assert "test" in samples and not model.training
        state = torch.load(run_dir / "weights.pt", weights_only=True)
        assert state.keys() == TinyStudent(50).state_dict().keys()
        if not selected:
            selected.update(state)
            raise InterruptedError("post-selection evaluator interrupted")
        assert all(torch.equal(v, selected[k]) for k, v in state.items())
        return native_evaluate(
            model, samples, pixels, targets, classes, root, run_dir, device
        )

    monkeypatch.setattr(evaluate_birdcam_factorial, "evaluate_student", evaluate)
    with pytest.raises(InterruptedError):
        run_one(tmp_path, cfg, "cpu", False, False)
    assert not list(tmp_path.rglob("result.json"))
    attempt = run_one(tmp_path, cfg, "cpu", True, False)
    assert analyze(tmp_path, tmp_path / "analysis") == 1
    (result,) = load_runs(tmp_path)
    assert result["status"] == "completed" and len(result["history"]) == 4
    assert result["sdd_cache_sha256"] is None
    assert result["metrics"]["test"]["n"] == 50
    assert result["metrics"]["field_strict"]["misses"] == 47
    assert result["resources"]["peak_vram_bytes"] is None
    assert all(
        r["optimizer_batches"]["teacher_effective_temperature"] is None
        for r in result["history"]
    )
    assert (
        result["resources"]["trainable_parameters"]
        == result["resources"]["inference_parameters"] + 1
    )
    receipt = training.sha(attempt / "result.json")
    assert run_one(tmp_path, cfg, "cpu", True, False) == attempt
    assert training.sha(attempt / "result.json") == receipt
