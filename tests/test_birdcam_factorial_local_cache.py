"""Local target cache protocol with distinct photo/view/region/class values."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
import factorial_local_cache as cache


def logits(view_ids):
    return (10 * np.asarray(view_ids)[:, None] + np.arange(50)).astype(np.float32)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    global_dir = tmp_path / "global"
    global_dir.mkdir()
    manifest = tmp_path / "train.jsonl"
    taxonomy = tmp_path / "classes.json"
    keys = [f"bird_{i}" for i in range(50)]
    slots = list(range(100, 150))
    cache.write_json(taxonomy, {"keys": keys, "slots": slots})
    # Cross the producer's 256-photo recovery boundary by three photos.
    rows = [
        {
            "photo_id": i,
            "group_id": f"group{i}",
            "class_index": i % 50,
            "training_label": keys[i % 50],
            "sha256": str(i),
            "split": "train",
        }
        for i in range(259)
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
    origin = {
        "pillow": PIL.__version__,
        "class_keys": keys,
        "native_indices": slots,
        "input": "fixture",
        "taxonomy_sha256": cache.file_sha(taxonomy),
        "manifest_sha256": cache.file_sha(manifest),
        "teacher_sha256": "fixture",
        "revision": "fixture",
    }
    cache.write_json(global_dir / "cache.json", {"identity": origin})
    cache.write_json(global_dir / "train-index.json", cache.index_rows(rows))
    cached = logits(range(2 * len(rows))).reshape(-1, 2, 50)
    seen = []

    def teacher(view_ids):
        seen.extend(view_ids.tolist())
        global_values = logits(view_ids)
        local = (
            global_values[:, None, :] + np.arange(20, dtype=np.float32)[None, :, None]
        )
        return local, global_values

    local_dir = tmp_path / "sdd"
    monkeypatch.setattr(cache, "CACHE", global_dir)
    monkeypatch.setattr(cache, "MANIFEST", manifest)
    monkeypatch.setattr(cache, "TAXONOMY", taxonomy)
    monkeypatch.setattr(cache, "LOCAL", local_dir)
    monkeypatch.setattr(cache, "read_roster", lambda _: (keys, slots))
    monkeypatch.setattr(
        cache, "open_cache", lambda *a, **kw: SimpleNamespace(logits=cached)
    )
    monkeypatch.setattr(cache, "decoded", lambda row, root: row["photo_id"])
    monkeypatch.setattr(
        cache,
        "rendered",
        lambda ids, n: (np.asarray(ids)[:, None] * 2 + np.arange(n)).flatten(),
    )
    monkeypatch.setattr(cache, "BirdTraceLocalTeacher", lambda *_: teacher)

    def run(*args):
        monkeypatch.setattr(
            sys, "argv", ["factorial_local_cache", "--device", "cpu", *map(str, args)]
        )
        cache.main()

    kwargs = {
        "manifest_sha256": origin["manifest_sha256"],
        "taxonomy_path": taxonomy,
        "global_cache": global_dir,
        "scales": cache.SCALES,
    }
    return SimpleNamespace(
        rows=rows,
        cache=cached,
        kwargs=kwargs,
        run=run,
        local=local_dir,
        partial=tmp_path / ".sdd-building",
        seen=seen,
        teacher=teacher,
    )


def interrupt_after_first_block(dataset, monkeypatch):
    def interrupt(view_ids):
        if view_ids[0] >= 512:
            raise RuntimeError("simulated stop")
        return dataset.teacher(view_ids)

    with monkeypatch.context() as patch:
        patch.setattr(cache, "BirdTraceLocalTeacher", lambda *_: interrupt)
        with pytest.raises(RuntimeError, match="simulated stop"):
            dataset.run("--batch-photos", 31)
    state = cache.read_json(dataset.partial / "progress.json")
    assert set(state["blocks"]) == {"0"}
    assert not dataset.local.exists()
    assert dataset.seen == list(range(512))
    dataset.seen.clear()


def test_interrupted_build_resumes_with_new_batch_size_and_reads_completed_cache(
    dataset, monkeypatch
):
    interrupt_after_first_block(dataset, monkeypatch)
    dataset.run("--batch-photos", 2)
    assert dataset.seen == list(range(512, 518))
    assert not dataset.partial.exists()
    complete = cache.open_local_cache(dataset.local, dataset.rows, **dataset.kwargs)
    expected = (
        dataset.cache[:, :, None, :]
        + np.arange(20, dtype=np.float32)[None, None, :, None]
    )
    np.testing.assert_array_equal(complete, expected)
    dataset.seen.clear()
    dataset.run()
    assert not dataset.seen


def test_corrupt_receipted_block_rejected_before_more_inference(dataset, monkeypatch):
    interrupt_after_first_block(dataset, monkeypatch)
    with (dataset.partial / cache.ARRAY).open("r+b") as stream:
        layout = np.load(stream, allow_pickle=False)
    layout[100, 0, 1, 2] += 1
    np.save(dataset.partial / cache.ARRAY, layout, allow_pickle=False)
    with pytest.raises(ValueError, match="Corrupt completed cache block 0"):
        dataset.run()
    assert not dataset.seen
    assert not dataset.local.exists()


def test_final_array_checksum_and_row_order_rejected(dataset):
    dataset.run("--batch-photos", 96)
    with pytest.raises(ValueError, match="rows"):
        cache.open_local_cache(dataset.local, dataset.rows[::-1], **dataset.kwargs)
    with (dataset.local / cache.ARRAY).open("r+b") as stream:
        stream.seek(-1, 2)
        old = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([old[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        dataset.run()


def test_sample_output_ids_views_and_no_clobber(dataset, tmp_path):
    out = tmp_path / "audit.npz"
    dataset.run("--verify-sample", "--sample-output", out)
    frozen = out.read_bytes()
    with np.load(out, allow_pickle=False) as contents:
        ids = [0, 129, 258]
        assert contents["photo_ids"].tolist() == contents["indices"].tolist() == ids
        np.testing.assert_array_equal(contents["global_logits"], dataset.cache[ids])
        np.testing.assert_array_equal(
            contents["local"][:, :, 1, :], dataset.cache[ids] + 1
        )
        assert contents["max_abs_vs_cached_global"].item() == 0
    with pytest.raises(FileExistsError):
        dataset.run("--verify-sample", "--sample-output", out)
    assert out.read_bytes() == frozen
    assert not dataset.partial.exists() and not dataset.local.exists()


def test_producer_rejects_incorrect_global_view_and_nonfinite_locals(dataset):
    def wrong_global(view_ids):
        local, actual = dataset.teacher(view_ids)
        return local, actual[::-1]

    with pytest.raises(AssertionError):
        cache.produce(wrong_global, dataset.rows, [0, 8], dataset.cache)

    def bad_local(view_ids):
        local, actual = dataset.teacher(view_ids)
        local[0, 0, 0] = np.nan
        return local, actual

    with pytest.raises(FloatingPointError, match="Nonfinite"):
        cache.produce(bad_local, dataset.rows, [0, 8], dataset.cache)
