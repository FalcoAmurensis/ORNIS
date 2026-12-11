"""Align the timed epoch of the two retained pilot jobs after their cache setup."""

import os
import time
from pathlib import Path


def wait_for_peer(mask):
    barrier = os.environ.get("BIRDCAM_KD_PILOT_BARRIER")
    if not barrier:
        return
    path = Path(barrier)
    if mask not in ("0001", "1000"):
        raise ValueError("Only the two matched pilot cells may join the barrier")
    (path / mask).touch()
    peer = path / ("1000" if mask == "0001" else "0001")
    deadline = time.monotonic() + 3600
    while not peer.exists():
        if (path / "peer-exited").exists():
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("The other pilot failed to reach its timed epoch")
        time.sleep(0.025)
