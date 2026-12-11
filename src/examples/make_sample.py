"""Build a tiny synthetic dataset through the installed CLI in a new directory."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def demo(destination):
    destination.mkdir(parents=True, exist_ok=False)
    workspace = destination / "workspace"
    env = {**os.environ, "BIRD_DATA_WORKSPACE": str(workspace), "PYTHONUTF8": "1"}

    def run(*args, partial=False):
        proc = subprocess.run(
            [sys.executable, "-m", "bird_data", *map(str, args)],
            capture_output=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        if proc.returncode != (4 if partial else 0):
            raise RuntimeError(f"{args}: exit={proc.returncode}, {proc.stderr} {proc.stdout}")
        return json.loads(proc.stdout)

    run("init")
    for i, (label, kind) in enumerate(
        [("tree_sparrow", "species"), ("empty", "scene"), ("non_bird", "scene")]
    ):
        sample = destination / f"fixture-{i}.png"
        pixels = np.random.default_rng(i).integers(0, 256, (128, 128), dtype=np.uint8)
        Image.fromarray(pixels).save(sample)
        (record,) = run(
            "import",
            "local",
            sample,
            "--" + kind,
            label,
            "--session-id",
            f"synthetic-{i}",
            "--rights",
            "owned",
            "--origin",
            "synthetic-fixture",
            "--author",
            "Fixture generator",
            "--domain",
            "field",
        )
        run(
            "review",
            "approve",
            record["asset"],
            "--reason",
            "Synthetic integration fixture",
            "--reviewer",
            "fixture",
        )
    run("qc", "run")
    built = run("dataset", "build", "--version", "demo", "--allow-partial", partial=True)
    validated = run("dataset", "validate", built["dataset_id"])
    assert validated["members"] == 3
    print(json.dumps({"workspace": str(workspace), **built}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    demo(parser.parse_args().new_directory.resolve())
