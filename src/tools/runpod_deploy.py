"""Prepare a digest-pinned RunPod configuration, or publish the supplement on the volume."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from pod_factorial_receiver import S3, VOLUME, sha, stream_sha

ROOT = Path(__file__).resolve().parents[2]
TAG = "birdcam/advanced-kd:pod-s42"


def supplement(profile):
    from boto3.s3.transfer import TransferConfig
    from botocore.exceptions import ClientError

    client = S3(profile).client
    src = ROOT / "build/advanced-kd-50-supplement"
    index = json.loads((src / "index.json").read_bytes())
    shards = index["shards"]
    for item in shards:
        if sha(src / item["name"]) != item["sha256"]:
            raise ValueError("Local supplement changed")
    for name in [p["name"] for p in shards] + ["index.json"]:
        key = "import/" + src.name + "/" + name
        path = src / name
        try:
            info = client.head_object(Bucket=VOLUME, Key=key)
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
        else:
            # Verify an existing object before allowing it into a newly published bundle.
            with client.get_object(Bucket=VOLUME, Key=key)["Body"] as body:
                digest = stream_sha(body)
            if info["ContentLength"] != path.stat().st_size or digest != sha(path):
                raise ValueError("Existing remote object differs: " + key)
            continue
        client.upload_file(
            str(path), VOLUME, key, Config=TransferConfig(multipart_chunksize=32 << 20)
        )
        print("Published", key, path.stat().st_size, flush=True)


def render(image, auth):
    if not re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("Use a pullable repository@sha256:digest")
    config = json.loads((ROOT / "docker/runpod-advanced-kd.json").read_bytes())
    template, pod = config["template"], config["pod"]
    template.update(image=image, registry=auth)
    out = ROOT / "build/runpod-deployment"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("template", template), ("pod", pod)):
        (out / (name + ".json")).write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf8"
        )
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("upload-supplement").add_argument(
        "--profile", default=os.getenv("AWS_PROFILE")
    )
    for action in ("render", "push"):
        parser = sub.add_parser(action)
        parser.add_argument(
            "image",
            help="Repository@digest for render, private repository:tag for push",
        )
        parser.add_argument("--registry-auth-id", required=True)
    args = ap.parse_args()
    if args.action == "upload-supplement":
        return supplement(args.profile)
    image = args.image
    if args.action == "push":
        subprocess.run(["docker", "tag", TAG, image], check=True)
        subprocess.run(["docker", "push", image], check=True)
        digests = json.loads(
            subprocess.check_output(
                ["docker", "inspect", "--format", "{{json .RepoDigests}}", image]
            )
        )
        repo = image.rsplit("/", 1)[-1].split(":")[0]
        repository = image[: len(image) - len(image.rsplit("/", 1)[-1])] + repo
        image = next(d for d in digests if d.split("@")[0] == repository)
    render(image, args.registry_auth_id)


if __name__ == "__main__":
    main()
