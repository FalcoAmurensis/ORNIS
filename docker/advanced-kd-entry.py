#!/usr/bin/env python3
"""Install one image's training code on the persistent volume before running a Pod command."""
import fcntl
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def install(source, root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".advanced-kd-code.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for directory in ("src/tools", "src/bird_data", "birdcam"):
            for item in sorted((source / directory).rglob("*")):
                if not item.is_file() or "__pycache__" in item.parts:
                    continue
                target = root / item.relative_to(source)
                if target.exists():
                    if sha(target) != sha(item):
                        raise ValueError(f"Different code at {target}; use a fresh BIRDCAM_WORKDIR")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                    tmp = Path(out.name)
                try:
                    shutil.copyfile(item, tmp)
                    tmp.replace(target)
                finally:
                    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    root = Path(os.environ.get("BIRDCAM_WORKDIR", "/workspace/import/advanced-kd-50-inputs")).resolve()
    command = sys.argv[1:] or ["python", "-u", "src/tools/pod_factorial.py"]
    if "src/tools/pod_factorial.py" in command and not Path("/workspace").is_mount():
        raise SystemExit("RunPod Network Volume must be mounted at /workspace")
    install(Path("/opt/birdcam"), root)
    os.chdir(root)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), str(root / "src"), os.environ.get("PYTHONPATH"))))
    os.execvp(command[0], command)
