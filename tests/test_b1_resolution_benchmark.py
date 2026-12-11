import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/tools"))
from b1_resolution_benchmark import (
    archived_logits,
    parity,
    sha,
    summarize_batch,
    write_json,
)


def test_summary_uses_wall_time_and_fresh_process_deltas():
    runs = [
        {
            "timing": {"call_ms": [2, 3], "wall_ms": 8},
            "baseline_bytes": i * 100,
            "memory_bytes": [i * 100 + delta] if delta else [],
        }
        for i, delta in enumerate((120, 110, 150, None, None))
    ]
    cell = summarize_batch(runs, 32)
    assert cell["median_ms"] == 2.5
    assert cell["images"] == 320
    assert cell["throughput_images_s"] == 8000
    assert cell["observed_peak_increment_bytes"] == 120
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_batch(runs[:-1], 32)


def test_logit_binding_checks_photo_order_and_selection(tmp_path):
    folder = tmp_path / "evaluation/runs/test"
    folder.mkdir(parents=True)
    rows = [
        {"photo_id": 8, "class_index": 0, "group_id": "x", "sha256": "a"},
        {"photo_id": 3, "class_index": 1, "group_id": "y", "sha256": "b"},
    ]
    keys = ["first", "second"]
    logits = np.asarray([[1.0, 0], [0, 1.0]])
    path = folder / "test.npz"
    np.savez(
        path,
        photo_id=["8", "3"],
        group_id=["x", "y"],
        labels=[0, 1],
        input_sha256=["a", "b"],
        class_order=keys,
        logits=logits,
    )
    source = {"weights_sha256": "weights"}
    binding = {
        **source,
        "selection_sha256": "selection",
        "manifest_sha256": "manifest",
        "class_order": keys,
        "id": "test",
    }
    write_json(
        folder / "receipt.json", {"binding": binding, "files": {"test.npz": sha(path)}}
    )

    def checked(member, selection):
        return archived_logits(
            tmp_path, "test", source, selection, keys, member, [1, 0], "manifest"
        )[0]

    assert parity(checked(rows, "selection"), logits[::-1])["top1_matches"] == 2
    with pytest.raises(ValueError, match="photo identity"):
        checked(rows[::-1], "selection")
    with pytest.raises(ValueError, match="provenance"):
        checked(rows, "unrelated")
    with pytest.raises(ValueError, match="0/2"):
        parity(checked(rows, "selection"), logits)
