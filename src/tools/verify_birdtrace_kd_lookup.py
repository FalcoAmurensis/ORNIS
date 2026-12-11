"""Compare shuffled cached targets with direct, official batch-1 inference on student-rendered views."""

import argparse
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from birdtrace_kd_cache import (
    B0_SHA,
    CACHE_ROOT,
    PACKAGE,
    ROOT,
    open_cache,
    select_rows,
)
from birdtrace_kd_graph import FEATURE, NATIVE, WIDTH, session
from birdtrace_kd_taxonomy import load_mapping


def direct():
    import onnx
    from onnx import TensorProto, helper

    # Original batch-1 graph: only expose an existing value, retain all official nodes.
    model = onnx.load(PACKAGE / "model.onnx")
    model.graph.output.append(
        helper.make_tensor_value_info(FEATURE, TensorProto.FLOAT, [1, WIDTH])
    )
    net = session(model.SerializeToString())
    del model
    slots = [m["native_index"] for m in load_mapping()]
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        native_logits, pooled = [], []
        for pixels in data["pixels"]:
            result, vector = net.run(
                [NATIVE, FEATURE], {"image": pixels[None].astype(np.float32) / 255.0}
            )
            native_logits.append(result[0, slots])
            pooled.append(vector[0])
        logits, features = np.stack(native_logits), np.stack(pooled)
        np.testing.assert_allclose(logits, data["logits"], rtol=1e-4, atol=5e-4)
        np.testing.assert_allclose(features, data["features"], rtol=1e-4, atol=5e-4)
        report = {
            "photo_ids": data["ids"].tolist(),
            "flips": data["flips"].tolist(),
            "lookup_logits_max_abs": float(np.abs(logits - data["logits"]).max()),
            "lookup_features_max_abs": float(np.abs(features - data["features"]).max()),
            "native_21_top1_matches": int(
                (logits.argmax(1) == data["logits"].argmax(1)).sum()
            ),
            "reference": "Official batch-1 ONNX with extra view_19 graph output; student read_rgb at 384 before chosen width flip",
        }
    print(json.dumps(report), flush=True)


def verify(folder, interpreter):
    import torch
    from train_baseline import PREPROCESS, read_rgb

    meta = json.loads((folder / "cache.json").read_bytes())
    lock = json.loads((ROOT / "bird_baseline/B0.lock.json").read_bytes())
    rows = [
        json.loads(line)
        for line in (ROOT / lock["object_manifest"]).read_bytes().splitlines()
    ]
    keys = [m["key"] for m in load_mapping()]
    members = select_rows(rows, "train", meta["identity"]["smoke"])
    targets = open_cache(folder, "train", members, keys, B0_SHA)
    indices = torch.tensor(
        [len(members) * 3 // 4, 4, len(members) // 2, 4, len(members) * 3 // 4, 0]
    )
    flips = torch.tensor([False, True, False, False, True, True])
    logits, features = targets.gather(indices, flips)
    try:
        open_cache(folder, "train", members[::-1], keys, B0_SHA)
    except ValueError:
        pass
    else:
        raise AssertionError("Cache accepted a different student photo order")
    val = open_cache(
        folder, "val", select_rows(rows, "val", meta["identity"]["smoke"]), keys, B0_SHA
    )
    try:
        val.gather([0], True)
    except ValueError:
        pass
    else:
        raise AssertionError("Flipped validation lookup was accepted")
    images = []
    for i, flip in zip(indices.tolist(), flips.tolist(), strict=True):
        raw = (ROOT / lock["image_root"] / members[i]["relative_path"]).read_bytes()
        pixels = read_rgb(raw, {**PREPROCESS, "size": 384})
        images.append((pixels.flip(-1) if flip else pixels).numpy())
    message = io.BytesIO()
    np.savez(
        message,
        pixels=np.stack(images),
        ids=[members[i]["photo_id"] for i in indices],
        flips=flips.numpy(),
        logits=logits.numpy(),
        features=features.numpy(),
    )
    nvidia = Path(torch.__file__).resolve().parents[1] / "nvidia"
    env = dict(
        os.environ,
        PYTHONPATH=f"{PACKAGE}/ort-cu13-py312:{PACKAGE}/kd-graph-py312",
        LD_LIBRARY_PATH=f"{nvidia}/cu13/lib:{nvidia}/cudnn/lib:/usr/lib/wsl/lib",
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [interpreter, __file__, "--direct"],
        env=env,
        input=message.getvalue(),
        stdout=subprocess.PIPE,
        check=True,
    )
    report = {
        **json.loads(result.stdout),
        "shuffled_student_order_rejected": True,
        "flipped_validation_rejected": True,
    }
    destination = folder.parent / f"{folder.name}-lookup-verification.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=CACHE_ROOT / "smoke")
    cli.add_argument("--python", default="/usr/bin/python3")
    cli.add_argument("--direct", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.direct:
        direct()
    else:
        verify(args.cache, args.python)
