"""Render the 21 validation species against species predictions and missing detections."""

import json
from pathlib import Path

import numpy as np
from audit_confusion import draw, select_korean_font

ROOT = Path(__file__).resolve().parents[2] / "bird_baseline/v2"
OUT = ROOT / "diagnostics/object-crop"


def main():
    rows = json.loads((OUT / "boxes-and-predictions.json").read_bytes())
    report = json.loads((OUT / "validation.json").read_bytes())
    labels = json.loads((ROOT / "model/model.json").read_bytes())["classes"]
    index = {c["key"]: c["index"] for c in labels}
    names = [c["ko"] for c in sorted(labels, key=lambda r: r["index"])]
    matrix = np.zeros((len(index), len(index) + 1), dtype=int)
    for r in rows:
        j = index[r["roi"]] if r["roi"] is not None else len(index)
        matrix[index[r["true_label"]], j] += 1
    checks = (matrix.sum(), matrix.trace(), matrix[:, -1].sum())
    expected = (
        report["all"]["images"],
        report["all"]["roi"]["correct"],
        report["miss"]["images"],
    )
    if checks != expected or checks != (1907, 1007, 715):
        raise ValueError(f"Unexpected validation matrix counts {checks}")
    select_korean_font()
    draw(
        matrix,
        names,
        "새 검출 후 종 분류 결과",
        OUT / "confusion-with-misses.png",
        split="검증",
        include_misses=True,
    )


if __name__ == "__main__":
    main()
