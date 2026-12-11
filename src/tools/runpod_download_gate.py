"""Acknowledge a verified Windows download and stop only the matching GPU Pod."""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pod_factorial_receiver import safe_dest, sha


MASKS = ("ce", *(f"{i:04b}" for i in range(16)))
ARM = ".stop-after-download.json"


def read(path):
    return json.loads(path.read_bytes())


def receipt_key(arm):
    pod, request, manifest = (arm[k] for k in ("pod", "request", "manifest_sha256"))
    if not (re.fullmatch("[a-z0-9]+", pod) and re.fullmatch("[0-9a-f]{32}", request)
            and re.fullmatch("[0-9a-f]{64}", manifest)):
        raise ValueError("Invalid stop request identity")
    return f"control/stop-after-download/{pod}/{request}/windows-verified.json"


def verified_receipt(root, arm):
    """Read the actual file bytes on this machine, independently of the receiver ledger."""
    receipt_key(arm)
    manifest = read(root / "manifest.json")
    if sha(root / "manifest.json") != arm["manifest_sha256"] or set(manifest["cells"]) != set(MASKS):
        raise ValueError("Study manifest changed")
    queue = read(root / "queue.json")
    if set(queue) != set(MASKS) or any(q["status"] != "complete" for q in queue.values()):
        raise ValueError("Experiment queue is incomplete")

    required = {"final": {"manifest.json", "selection.json", "queue.json",
                          "evaluation/results.json", "evaluation/report.html"}}
    for mask in MASKS:
        unit = "KD00000" if mask == "ce" else "KD" + mask + "1"
        cell = manifest["cells"][mask]
        if cell["experiment"] != unit or cell["origin"] != "train":
            raise ValueError(f"Unexpected cell in this 17-training study: {mask}")
        required[unit] = {f"runs/{mask}-s42/{n}" for n in (
            "weights.pt", "resume.pt", "metrics.json", "recipe.json", "progress.json",
            "val_predictions.json",
        )}
        required["final"].update({f"evaluation/{mask}.npz", f"evaluation/{mask}.json"})

    indexes = {}
    count = size = 0
    for unit, needed in required.items():
        raw = (root / "exports" / (unit + ".json")).read_bytes()
        idx = json.loads(raw)
        if (idx["unit"] != unit or idx["version"] != 1
                or idx["manifest_sha256"] != arm["manifest_sha256"]):
            raise ValueError("Wrong export identity: " + unit)
        paths = [r["path"] for r in idx["files"]]
        if len(set(paths)) != len(paths) or not needed.issubset(paths):
            raise ValueError("Incomplete export: " + unit)
        for record in idx["files"]:
            p = safe_dest(root, record["path"])
            if (p.stat().st_size != record["bytes"] or sha(p) != record["sha256"]
                    or (record["path"] in needed and not record["bytes"])):
                raise ValueError("File verification failed: " + record["path"])
            count += 1
            size += record["bytes"]
        indexes[unit] = hashlib.sha256(raw).hexdigest()
    results = read(root / "evaluation" / "results.json")
    if (results["seed"] != 42 or set(results["cells"]) != set(MASKS)
            or any(len(results["effects"][k]) != 15 for k in ("accuracy", "macro_f1"))):
        raise ValueError("Incomplete factorial analysis")
    return {**arm, "indexes": indexes, "files": count, "bytes": size}


def acknowledge_download(source, root):
    if not (root / ARM).is_file() or not (root / "exports/final.json").is_file():
        return
    arm = read(root / ARM)
    key = receipt_key(arm)
    local = safe_dest(root, key)
    if local.is_file():
        return
    data = json.dumps(verified_receipt(root, arm), sort_keys=True).encode()
    source.publish_receipt(key, data)
    local.parent.mkdir(exist_ok=True, parents=True)
    temp = local.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(local)
    print("Windows download verified and acknowledged:", arm["pod"], flush=True)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def wait_for_download(root, arm):
    import fcntl

    key = receipt_key(arm)
    folder = (root / key).parent
    folder.mkdir(parents=True, exist_ok=True)
    if (os.environ.get("RUNPOD_POD_ID") != arm["pod"] or not os.environ.get("RUNPOD_API_KEY")
            or not Path("/workspace").is_mount() or sha(root / "manifest.json") != arm["manifest_sha256"]):
        raise ValueError("Pod or study identity mismatch")
    with (folder / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("Waiting for verified Windows download", arm["pod"], flush=True)
        while True:
            if (root / key).is_file() and (root / "exports/final.json").is_file():
                try:
                    if read(root / key) != verified_receipt(root, arm):
                        raise ValueError("Windows receipt and volume differ")
                    # The controller holds this lock through its own post-export checks.
                    with (root / ".supervisor.lock").open("a") as controller:
                        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        request = Request(
                            "https://api.runpod.io/v2/pods/" + arm["pod"] + "/action",
                            data=b'{"action":"stop"}', method="POST",
                            headers={"Content-Type": "application/json",
                                     "Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]},
                        )
                        print("All files verified on Windows and volume; requesting STOP", flush=True)
                        with build_opener(NoRedirect()).open(request, timeout=20) as res:
                            if not 200 <= res.status < 300:
                                raise OSError("Stop was not accepted")
                            print("RunPod accepted STOP", res.status, flush=True)
                        return
                except (OSError, ValueError, KeyError) as exc:
                    print("Holding stop:", type(exc).__name__, str(exc), flush=True)
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", type=Path)
    args = parser.parse_args()
    wait_for_download(Path("/workspace/advanced-kd-50-s42"), read(args.arm))
