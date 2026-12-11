"""Export the frozen BirdCam package at batch 1 and compare logits on every test photograph."""

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def export_graph(package, out):
    import torch

    model = torch.jit.load(
        str(package / "model.torchscript.pt"), map_location="cpu"
    ).eval()
    options = (
        {"dynamo": False}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters
        else {}
    )
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 224, 224),
        str(out),
        input_names=["normalized_rgb"],
        output_names=["logits"],
        opset_version=13,
        **options,
    )
    print(json.dumps({"pytorch": torch.__version__, "opset": 13}))


def verify(args, out):
    import numpy as np
    import onnxruntime as ort
    import torch
    from train_baseline import digest, prepare, read_rgb, write_json

    info = json.loads((args.package / "model.json").read_text(encoding="utf-8"))
    data = args.manifest.read_bytes()
    if digest(data) != info["manifest_sha256"]:
        raise ValueError("Select the same manifest used for training")
    model_file = args.package / "model.torchscript.pt"
    if digest(model_file.read_bytes()) != info["torchscript_sha256"]:
        raise ValueError("TorchScript hash differs from package")
    graph = out / "model.onnx"
    process = subprocess.run(
        [
            args.exporter_python,
            __file__,
            "--write-graph",
            str(args.package),
            str(graph),
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    if process.returncode:
        raise RuntimeError(process.stderr or process.stdout)
    exporter = json.loads(process.stdout)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    runtime = ort.InferenceSession(
        str(graph), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    model = torch.jit.load(str(model_file), map_location="cpu").eval()
    torch.set_num_threads(2)
    n, same, max_error = 0, 0, 0.0
    recorded = {
        r["sha256"]: r["top3"][0]["key"]
        for r in json.loads(
            (args.package / "test_predictions.json").read_text(encoding="utf-8")
        )
    }
    same_as_training, correct = 0, 0
    for line in data.decode("utf-8-sig").splitlines():
        record = json.loads(line)
        if record["split"] != "test":
            continue
        image = (args.image_root / record["relative_path"]).read_bytes()
        if digest(image) != record["sha256"]:
            raise ValueError("Test image hash mismatch")
        policy = info["preprocessing"]
        x = prepare(read_rgb(image, policy)[None], "cpu", policy)
        with torch.no_grad():
            expected = model(x).numpy()
        observed = runtime.run(["logits"], {"normalized_rgb": x.numpy()})[0]
        np.testing.assert_allclose(observed, expected, atol=2e-4, rtol=2e-4)
        n += 1
        same += int(expected.argmax() == observed.argmax())
        label = info["classes"][int(observed.argmax())]["key"]
        same_as_training += int(label == recorded[record["sha256"]])
        correct += int(label == record["training_label"])
        max_error = max(max_error, float(np.abs(expected - observed).max()))
    if n == 0 or same != n:
        raise ValueError(f"ONNX top-1 parity: {same}/{n}")
    report = {
        "manifest_sha256": info["manifest_sha256"],
        "onnx_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "torchscript_sha256": info["torchscript_sha256"],
        "exporter": exporter,
        "runtime": ort.__version__,
        "provider": "CPUExecutionProvider",
        "input_shape": [1, 3, 224, 224],
        "checked_test_images": n,
        "matching_top1": same,
        "matching_training_evaluation_top1": same_as_training,
        "correct_against_test_labels": correct,
        "maximum_absolute_logit_error": max_error,
        "rtol": 2e-4,
        "atol": 2e-4,
    }
    write_json(out / "onnx-verification.json", report)
    print(json.dumps(report))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--write-graph":
        export_graph(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--exporter-python", default=sys.executable)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".onnx-", dir=args.package) as stage:
        out = Path(stage)
        verify(args, out)
        for name in ("model.onnx", "onnx-verification.json"):
            (out / name).replace(args.package / name)


if __name__ == "__main__":
    main()
