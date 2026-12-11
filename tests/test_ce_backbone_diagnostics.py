"""Check supplemental CE diagnostics without opening the project's held-out photos."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import ce_backbone_diagnostics as diag


def test_older_selection_rejected_before_any_input(tmp_path):
    with pytest.raises(ValueError, match="15-cell frozen selection"):
        diag.run_diagnostics(tmp_path, tmp_path / "absent", tmp_path, {}, None, "cpu")
    assert not (tmp_path / "evaluation").exists()


def test_validation_predictions_must_replay_every_photo(tmp_path):
    row = {"photo_id": 8, "sha256": "input", "group_id": "group", "training_label": "b"}
    record = {
        "photo_id": 8,
        "sha256": "input",
        "group_id": "group",
        "true_label": "b",
        "predicted_label": "a",
    }
    path = tmp_path / "val.json"
    diag._json(path, [record])
    diag._check_validation(path, [row], ["a", "b"], [0])
    for key, value in (("photo_id", 99), ("group_id", "other"), ("sha256", "edited")):
        with pytest.raises(ValueError, match="differs on photo"):
            diag._check_validation(path, [{**row, key: value}], ["a", "b"], [0])
    with pytest.raises(ValueError, match="differs on photo"):
        diag._check_validation(path, [row], ["a", "b"], [1])


def test_exact_pooled_features_and_sidecar_logits_replay(tmp_path):
    import torch
    from evaluate_bird_diagnostics import representation_metrics
    from train_baseline import prepare

    class Student(torch.nn.Module):
        def pooled_features(self, x):
            return x.mean(dim=(2, 3))

        def classify(self, x):
            return x[:, :2]

    torch.set_num_threads(1)
    rng = np.random.default_rng(90)
    keys = ["a", "b"]
    model = Student().eval()
    images = torch.from_numpy(rng.integers(0, 255, (12, 3, 8, 8), dtype=np.uint8))
    labels = np.arange(len(images)) % 2
    crop = ("detected_single", "detected_multiple", "no_detection")
    source = [
        {
            "photo_id": str(i),
            "sha256": "h" + str(i),
            "group_id": "g" + str(i // 2),
            "class_index": int(y),
            "crop_status": crop[i % 3],
        }
        for i, y in enumerate(labels)
    ]
    train = torch.from_numpy(rng.integers(0, 255, (18, 3, 8, 8), dtype=np.uint8))
    train_y = np.arange(len(train)) % 2
    hit = np.array([0, 2, 4, 5, 7, 10])
    panels = {
        "test": (source, images),
        "val": (source, images),
        "field_detected": ([source[i] for i in hit], images[hit]),
    }
    with torch.no_grad():
        feat = model.pooled_features(prepare(images, "cpu"))
        ref = model.pooled_features(prepare(train, "cpu"))
        logits = model.classify(feat).numpy()
    archive = tmp_path / "original.npz"
    np.savez(
        archive,
        class_order=keys,
        photo_id=[r["photo_id"] for r in source],
        group_id=[r["group_id"] for r in source],
        input_sha256=[r["sha256"] for r in source],
        labels=labels,
        field_indices=hit,
        offline_logits=logits,
        field_logits=logits[hit],
    )
    args = (tmp_path, "efficientnet_b3", 42)
    tail = (
        {"weights_sha256": "fixture"},
        panels,
        train,
        train_y,
        keys,
        hit,
        archive,
        "cpu",
        4,
    )
    scores, _ = diag._cell(*args, lambda: model, *tail)
    folder = tmp_path / "runs/efficientnet_b3-s42"
    diag._replay_ce(archive, folder, hit)
    measured = representation_metrics(ref, train_y, feat, labels, device="cpu")
    for key in ("knn_accuracy", "knn_correct", "silhouette_score"):
        assert scores["test"][key] == pytest.approx(measured[key], abs=1e-6)
    assert scores["field_strict"]["detector_misses"] == len(images) - len(hit)
    assert "knn_accuracy" not in scores["field_strict"]

    def should_skip():
        raise AssertionError("reopened a completed model")

    resumed, _ = diag._cell(*args, should_skip, *tail)
    assert scores == resumed


@pytest.fixture
def replay_inputs(tmp_path):
    """Use synthetic, normalized real forward passes and an immutable 4-class CE archive."""
    import torch

    class NativeStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = torch.nn.Linear(3, 4, bias=False)
            with torch.no_grad():
                self.classifier.weight.copy_(
                    torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]])
                )

        def pooled_features(self, x):
            return x.mean((2, 3))

        def classify(self, x):
            return self.classifier(x)

        def forward(self, x):
            return self.classify(self.pooled_features(x))

    model = NativeStudent().eval()
    keys = ["a", "b", "c", "d"]
    rng = np.random.default_rng(77)
    train, images = [
        torch.from_numpy(rng.integers(0, 255, (n, 3, 8, 8), dtype=np.uint8))
        for n in (25, 20)
    ]
    train_labels = np.arange(len(train)) % 4
    hit = np.array([0, 2, 3, 5, 7, 10, 11, 12, 15, 18])
    rows = [
        {
            "photo_id": str(i),
            "sha256": str(i),
            "group_id": "g" + str(i),
            "class_index": i % 4,
        }
        for i in range(len(images))
    ]
    panels = {
        "test": (rows, images),
        "field_detected": ([rows[i] for i in hit], images[hit]),
    }
    folder = tmp_path / "diagnostic"
    folder.mkdir()
    arrays = {}
    for split, (split_rows, pixels) in panels.items():
        logits, features = diag._panel_forward(model, pixels, "cpu", 4)
        identity = {
            "photo_id": [r["photo_id"] for r in split_rows],
            "input_sha256": [r["sha256"] for r in split_rows],
            "labels": [r["class_index"] for r in split_rows],
            "group_id": [r["group_id"] for r in split_rows],
            "class_order": keys,
        }
        np.savez(
            folder / (split + ".npz"), **identity, features=features, logits=logits
        )
        if split == "test":
            arrays.update(identity, offline_logits=logits)
        else:
            arrays["field_logits"] = logits
    archive = tmp_path / "frozen.npz"
    np.savez(archive, **arrays, field_indices=hit)
    args = (
        archive,
        folder,
        hit,
        panels,
        NativeStudent,
        "cpu",
        4,
        tmp_path / "witness.json",
        {"weights_sha256": "fixture"},
    )
    return args, keys, train, train_labels


def _alter_npz(path, change):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    change(arrays)
    np.savez(path, **arrays)


def test_unconfirmed_vector_requires_independent_proof(replay_inputs, tmp_path):
    args, keys, train, train_labels = replay_inputs
    archive, folder, _hit, panels, load, device, batch_size, evidence, binding = args
    assert diag._certify_replay(*args)["mode"] == "strict"

    def alter_old(arrays):
        arrays["field_logits"][0] += 0.01

    def alter_sidecar(arrays):
        arrays["features"][7] += 0.01
        arrays["logits"][7] += 0.01

    _alter_npz(archive, alter_old)
    _alter_npz(folder / "test.npz", alter_sidecar)
    originals = [
        diag._sha(path)
        for path in (archive, folder / "test.npz", folder / "field_detected.npz")
    ]
    with pytest.raises(diag.UnconfirmedBatchReplay, match="2 rows"):
        diag._certify_replay(*args)
    strict = diag._read(evidence)
    assert [
        (r["split"], r["photo_id"], r["archived_witness"], r["diagnostic_witness"])
        for r in strict["failed_cases"]
    ] == [("test", "7", True, False), ("field_detected", "0", False, True)]
    query = strict["splits"]["test"]["cases"][0]
    assert (
        query["batch_start"] == 4
        and query["slot"] == 3
        and len(query["batch_uint8_sha256"]) == 64
    )

    destination = tmp_path / "independent"
    audit = diag._independent_features(
        destination,
        archive,
        folder,
        panels,
        train,
        train_labels,
        keys,
        load,
        device,
        batch_size,
        strict,
        binding,
    )
    assert audit["initial_diagnostic_verification"] == strict
    assert audit["train_reference_n"] == len(train)
    for split, report in audit["splits"].items():
        assert report["metrics"] == report["repeat_metrics"]
        assert report["repeat_features_max_abs"] == 0
        assert report["archived_rows_outside_tolerance"] == int(
            split == "field_detected"
        )
        assert report["diagnostic_features_rows_outside_tolerance"] == int(
            split == "test"
        )
        assert report["top3_set_changes"] == 0
        assert len(report["differing_rows"]) == 1
        assert report["file_sha256"] == diag._sha(destination / (split + ".npz"))

    def no_reload():
        raise AssertionError("Fresh features have already been published")

    replayed = diag._independent_features(
        destination,
        archive,
        folder,
        panels,
        train,
        train_labels,
        keys,
        no_reload,
        device,
        batch_size,
        strict,
        binding,
    )
    assert replayed == audit
    assert originals == [
        diag._sha(path)
        for path in (archive, folder / "test.npz", folder / "field_detected.npz")
    ]


def test_top3_or_source_changes_never_qualify_for_independent_mode(replay_inputs):
    args, *_ = replay_inputs
    archive, folder = args[:2]

    def alter_rank(arrays):
        row = arrays["offline_logits"][0]
        third, fourth = np.argsort(-row, kind="stable")[2:4]
        row[third], row[fourth] = row[fourth], row[third]

    _alter_npz(archive, alter_rank)
    with pytest.raises(ValueError, match="Top-1 or Top-3 differ") as err:
        diag._certify_replay(*args)
    assert type(err.value) is ValueError
    assert diag._read(args[-2])["failed_cases"][0]["photo_id"] == "0"
    _alter_npz(archive, alter_rank)

    def alter_source(arrays):
        arrays["group_id"][0] = "x"

    _alter_npz(folder / "field_detected.npz", alter_source)
    with pytest.raises(ValueError, match="identities") as err:
        diag._certify_replay(*args)
    assert type(err.value) is ValueError


def test_witness_needs_matching_features_and_logits_together(
    replay_inputs, monkeypatch
):
    args, *_ = replay_inputs
    archive = args[0]

    def alter_field(arrays):
        arrays["field_logits"][0] += 0.02

    _alter_npz(archive, alter_field)
    original_forward = diag._witness_batches

    def witnesses(*runtime):
        for context, output, features in original_forward(*runtime):
            if context == "ce_forward":
                output = output.copy()
                output[0] += 0.02
            yield context, output, features

    monkeypatch.setattr(diag, "_witness_batches", witnesses)
    verified = diag._certify_replay(*args)
    assert verified["mode"] == "matched_batch_witnesses"
    evidence = verified["splits"]["field_detected"]["cases"][0]["witnesses"]
    assert [w["archived_logits_match"] for w in evidence] == [True, False]
    assert [w["diagnostic_logits_match"] for w in evidence] == [False, True]

    def split_witnesses(*runtime):
        for context, output, features in witnesses(*runtime):
            if context == "pooled_host_roundtrip":
                features = features.copy()
                features[0] += 0.03
            yield context, output, features

    monkeypatch.setattr(diag, "_witness_batches", split_witnesses)
    with pytest.raises(diag.UnconfirmedBatchReplay, match="1 rows"):
        diag._certify_replay(*args)


@pytest.mark.parametrize("outcome", ["confirm", "never", "rank"])
def test_bounded_forward_repeats_require_joint_witnesses(
    replay_inputs, monkeypatch, outcome
):
    args, *_ = replay_inputs
    pixels = args[3]["test"][1]
    photo_ids = [str(i) for i in range(len(pixels))]
    forward = diag._panel_forward
    clean_logits, clean_features = forward(args[4](), pixels, "cpu", 4)
    lengths = []

    def observe(model, batch, device, size):
        lengths.append(len(batch))
        logits, features = forward(model, batch, device, size)
        number = len(lengths)
        if number == 1:
            return logits, features
        offset = 4 if number == 2 else 0
        if number > 2:
            assert np.array_equal(batch.numpy(), pixels[4:8].numpy())
        if outcome in ("confirm", "rank"):
            logits[offset] += 0.1
            features[offset] += 0.1
            if number == 2:
                features[offset + 1] += 0.1
            elif number == 3:
                logits[offset + 1] += 0.1
                if outcome == "rank":
                    rank = np.argsort(-logits[offset + 2], kind="stable")
                    a, b = rank[1:3]
                    logits[offset + 2, a], logits[offset + 2, b] = (
                        logits[offset + 2, b],
                        logits[offset + 2, a],
                    )
        else:
            # These ten pair comparisons never reproduce logits and features jointly.
            logits[offset] += number * 0.1
        return logits, features

    monkeypatch.setattr(diag, "_panel_forward", observe)
    invoke = (args[4](), pixels, photo_ids, "cpu", 4)
    if outcome == "never":
        with pytest.raises(ValueError, match="among five") as err:
            diag._certified_panel(*invoke)
        row = err.value.replay_evidence["retried_batches"][0]["rows"][0]
        assert (
            row["pair"] is None
            and len(row["comparisons"]) == 10
            and row["photo_id"] == "4"
        )
        assert lengths == [20, 20, 4, 4, 4]
    elif outcome == "rank":
        with pytest.raises(ValueError, match="Top-3 rank changed on observation 3.*6"):
            diag._certified_panel(*invoke)
    else:
        a, f, b, g, receipt = diag._certified_panel(*invoke)
        assert np.array_equal(a, b) and np.array_equal(f, g)
        entries = receipt["retried_batches"][0]
        assert entries["observations"] == 4 and entries["photo_ids"] == photo_ids[4:8]
        assert [entry["pair"] for entry in entries["rows"]] == [[2, 3], [1, 4]]
        assert np.allclose(a[4], clean_logits[4] + 0.1) and np.array_equal(
            a[5], clean_logits[5]
        )
        assert np.allclose(f[4], clean_features[4] + 0.1) and np.array_equal(
            f[5], clean_features[5]
        )
        assert lengths == [20, 20, 4, 4]
