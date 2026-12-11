"""Publish each completed B1 cell while the remaining training cells are running."""

import argparse
import subprocess
import sys
import time

from filelock import FileLock, Timeout
from run_b1_resolution import CELLS, DEFAULT_SCRATCH, ROOT, STUDY, identifier, read


def follow(study, scratch, mode, threads):
    rolling = study / "evaluation/rolling"
    rolling.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(rolling / f".{mode}-queue.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        print(f"Another {mode} queue is already running", flush=True)
        return
    try:
        pending = {identifier(*cell) for cell in CELLS[1:]}
        while pending:
            if (study / "evaluation/review-receipt.json").is_file():
                return
            for tag in sorted(pending):
                if not (study / "runs" / tag / "metrics.json").is_file():
                    continue
                args = (
                    [
                        "b1_resolution_offline.py",
                        "--study",
                        str(study),
                        "--scratch",
                        str(scratch),
                        "--cells",
                        tag,
                    ]
                    if mode == "offline"
                    else [
                        "b1_resolution_progressive.py",
                        "--root",
                        str(study),
                        "--cache",
                        str(scratch / "pixels"),
                        "--cell",
                        tag,
                    ]
                )
                cmd = [
                    sys.executable,
                    "-Bu",
                    str(ROOT / "src/tools" / args[0]),
                    *args[1:],
                    "--threads",
                    str(threads),
                ]
                with (rolling / f"{mode}-queue.log").open("a", encoding="utf8") as log:
                    print(f"Scoring {tag} on CPU", file=log, flush=True)
                    subprocess.run(
                        cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
                    )
                pending.remove(tag)
            state = study / "progress.json"
            if state.exists() and read(state)["stage"] == "failed":
                return
            if pending:
                time.sleep(30)
    finally:
        lock.release()


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "full"))
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--scratch", type=Path, default=DEFAULT_SCRATCH)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    follow(args.study.resolve(), args.scratch, args.mode, args.threads)


if __name__ == "__main__":
    main()
