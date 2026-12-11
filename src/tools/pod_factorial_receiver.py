"""Fetch immutable per-cell exports from RunPod S3 or a CPU Pod's SFTP endpoint."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import time
from pathlib import Path, PurePosixPath

PREFIX = "advanced-kd-50-s42/"
VOLUME = "oiz6kofny6"
BLOCK = 4 << 20


def stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(BLOCK), b""):
        digest.update(block)
    return digest.hexdigest()


def sha(path):
    with path.open("rb") as f:
        return stream_sha(f)


def safe_dest(root, name):
    parts = PurePosixPath(name).parts
    if not parts or any(c in name for c in ("\\", ":")) or ".." in parts:
        raise ValueError("Invalid export path")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Path outside receiver directory")
    return path


class S3:
    def __init__(self, profile):
        import boto3
        from botocore.config import Config

        self.client = boto3.Session(profile_name=profile).client(
            "s3",
            region_name="eu-ro-1",
            endpoint_url="https://s3api-eu-ro-1.runpod.io",
            config=Config(
                connect_timeout=10,
                read_timeout=90,
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                retries={"mode": "standard", "max_attempts": 3},
            ),
        )

    def indexes(self):
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=VOLUME, Prefix=PREFIX + "exports/"):
            for obj in page.get("Contents", []):
                yield obj["Key"].removeprefix(PREFIX + "exports/")

    def publish_receipt(self, name, data):
        self.client.put_object(Bucket=VOLUME, Key=PREFIX + name, Body=data)
        with self.open(name) as stream:
            if stream.read() != data:
                raise OSError("Windows receipt readback mismatch")

    def open(self, name, offset=0):
        extra = {"Range": f"bytes={offset}-"} if offset else {}
        res = self.client.get_object(Bucket=VOLUME, Key=PREFIX + name, **extra)
        body = res["Body"]
        if offset and not res.get("ContentRange", "").startswith(f"bytes {offset}-"):
            body.close()
            raise OSError("Server did not honor the requested range")
        return contextlib.closing(body)


class CpuSFTP:
    def __init__(self, args):
        import paramiko

        self.ssh = paramiko.SSHClient()
        self.ssh.load_system_host_keys()
        if args.known_hosts:
            self.ssh.load_host_keys(args.known_hosts)
        self.ssh.connect(
            args.cpu_host,
            port=args.cpu_port,
            username=args.cpu_user,
            key_filename=args.cpu_key,
            timeout=15,
        )
        self.sftp = self.ssh.open_sftp()
        self.base = "/workspace/" + PREFIX

    def indexes(self):
        try:
            return self.sftp.listdir(self.base + "exports")
        except FileNotFoundError:
            return []

    def open(self, name, offset=0):
        stream = self.sftp.open(self.base + name, "rb")
        stream.seek(offset)
        return stream

    def close(self):
        self.sftp.close()
        self.ssh.close()

    def publish_receipt(self, name, data):
        # The GPU watcher creates the request-specific directory when it is armed.
        path = self.base + name
        with self.sftp.open(path + ".tmp", "wb") as out:
            out.write(data)
        self.sftp.posix_rename(path + ".tmp", path)
        with self.open(name) as stream:
            if stream.read() != data:
                raise OSError("Windows receipt readback mismatch")


def fetch(source, root, record, previous):
    name, length, digest = record["path"], record["bytes"], record["sha256"]
    if (
        not re.fullmatch("[0-9a-f]{64}", digest)
        or type(length) is not int
        or length < 0
    ):
        raise ValueError("Malformed export record")
    path = safe_dest(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == length:
        stamp = [digest, length, path.stat().st_mtime_ns]
        if previous == stamp or sha(path) == digest:
            return stamp
    partial = path.with_name(path.name + "." + digest + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > length:
        partial.unlink()
        offset = 0
    if offset < length or not partial.exists():
        with source.open(name, offset) as stream, partial.open("ab") as out:
            while block := stream.read(BLOCK):
                out.write(block)
    if partial.stat().st_size < length:
        raise OSError(f"Incomplete transfer of {name}")
    if partial.stat().st_size != length or sha(partial) != digest:
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {name}")
    os.replace(partial, path)
    print("Received", name, flush=True)
    return [digest, length, path.stat().st_mtime_ns]


def receive(source, root):
    from filelock import FileLock

    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".receiver.lock"), timeout=0):
        ledger = root / ".verified.json"
        verified = json.loads(ledger.read_bytes()) if ledger.exists() else {}
        for name in sorted(source.indexes()):
            if not re.fullmatch(r"(?:KD[01]{5}|final)\.json", name):
                continue
            with source.open("exports/" + name) as stream:
                raw = stream.read()
            index = json.loads(raw)
            if (
                index["unit"] + ".json" != name
                or index["version"] != 1
                or not index["files"]
            ):
                raise ValueError("Invalid export index")
            for record in index["files"]:
                key = record["path"]
                verified[key] = fetch(source, root, record, verified.get(key))
            for path, data in (
                (ledger, json.dumps(verified).encode()),
                (root / "exports" / name, raw),
            ):
                path.parent.mkdir(exist_ok=True)
                temp = path.with_suffix(".tmp")
                temp.write_bytes(data)
                temp.replace(path)
        if (root / ".stop-after-download.json").is_file():
            from runpod_download_gate import acknowledge_download

            acknowledge_download(source, root)


def show_status(source):
    try:
        with source.open("queue.json") as stream:
            states = json.load(stream)
    except Exception as exc:
        details = getattr(exc, "response", {}).get("ResponseMetadata", {})
        if isinstance(exc, FileNotFoundError) or details.get("HTTPStatusCode") == 404:
            print("Waiting for the Pod to publish its queue.")
            return
        raise
    for mask, s in states.items():
        print(mask, s["status"], "launches", s["launches"], "failures", s["failures"])


def sync_once(args):
    def run(source):
        if args.status:
            show_status(source)
        else:
            receive(source, args.output)

    try:
        run(S3(args.profile))
    except Exception:
        if not args.cpu_host:
            raise
        with contextlib.closing(CpuSFTP(args)) as cpu:
            run(cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default=os.getenv("AWS_PROFILE"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--cpu-host", default=os.getenv("BIRDCAM_CPU_HOST"))
    parser.add_argument(
        "--cpu-port", type=int, default=int(os.getenv("BIRDCAM_CPU_PORT", "22"))
    )
    parser.add_argument("--cpu-user", default=os.getenv("BIRDCAM_CPU_USER", "root"))
    parser.add_argument("--cpu-key", default=os.getenv("BIRDCAM_CPU_KEY"))
    parser.add_argument("--known-hosts", default=os.getenv("BIRDCAM_KNOWN_HOSTS"))
    args = parser.parse_args()
    while True:
        try:
            sync_once(args)
        except Exception as exc:
            if not args.watch:
                raise
            print("Receiver will retry:", exc, flush=True)
        if not args.watch:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
