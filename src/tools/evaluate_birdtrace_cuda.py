"""Run the fixed BirdTrace evaluator using a CUDA 13 ONNX Runtime in a second Python."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def worker(model):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    providers = [
        (
            "CUDAExecutionProvider",
            {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"},
        )
    ]
    session = ort.InferenceSession(model, sess_options=opts, providers=providers)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution provider could not be loaded")
    input_meta, output_meta = session.get_inputs()[0], session.get_outputs()[0]
    print(
        json.dumps(
            {
                "input": input_meta.shape,
                "output": output_meta.shape,
                "providers": session.get_providers(),
                "version": ort.__version__,
            }
        ),
        flush=True,
    )
    size = int(np.prod(input_meta.shape)) * np.dtype(np.float32).itemsize
    while raw := sys.stdin.buffer.read(size):
        x = np.frombuffer(raw, dtype=np.float32).reshape(input_meta.shape)
        result = session.run([output_meta.name], {input_meta.name: x})[0]
        sys.stdout.buffer.write(result.tobytes())
        sys.stdout.buffer.flush()


class CudaSession:
    def __init__(self, process):
        self.process = process
        self.meta = json.loads(process.stdout.readline())

    def get_inputs(self):
        return [SimpleNamespace(shape=self.meta["input"])]

    def get_outputs(self):
        return [SimpleNamespace(shape=self.meta["output"])]

    def get_providers(self):
        return self.meta["providers"]

    def run(self, outputs, feed):
        if outputs != ["visual_logits"] or set(feed) != {"image"}:
            raise ValueError("Unexpected BirdTrace ONNX interface")
        x = feed["image"]
        if x.dtype != np.float32 or list(x.shape) != self.meta["input"]:
            raise ValueError("Unexpected BirdTrace input dimensions or dtype")
        self.process.stdin.write(x.tobytes())
        self.process.stdin.flush()
        size = int(np.prod(self.meta["output"])) * np.dtype(np.float32).itemsize
        raw = self.process.stdout.read(size)
        return [np.frombuffer(raw, dtype=np.float32).reshape(self.meta["output"])]


def launch(args):
    import onnxruntime as ort
    from evaluate_birdtrace_teacher import (
        DERIVED,
        MODEL_SHA,
        PACKAGE,
        checked,
        pixels,
        read_holdout,
        run,
    )
    from PIL import Image, ImageOps

    model = checked(PACKAGE / "model.onnx", MODEL_SHA)
    import torch

    nvidia = Path(torch.__file__).resolve().parents[1] / "nvidia"
    env = dict(
        os.environ,
        PYTHONPATH=str((PACKAGE / "ort-cu13-py312").resolve()),
        LD_LIBRARY_PATH=":".join(
            [
                str(nvidia / "cu13/lib"),
                str(nvidia / "cudnn/lib"),
                "/usr/lib/wsl/lib",
                os.environ.get("LD_LIBRARY_PATH", ""),
            ]
        ),
    )
    with subprocess.Popen(
        [args.python, "-B", __file__, "--worker", str(model)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            gpu = CudaSession(proc)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            cpu = ort.InferenceSession(
                str(model), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            _, records, _, offline, _ = read_holdout()
            checks = []
            for record in (records[0], records[len(records) // 2], records[-1]):
                row = offline[record["photo_id"]]
                with Image.open(DERIVED / row["relative_path"]) as image:
                    view = pixels(ImageOps.exif_transpose(image).convert("RGB"))
                x = (
                    np.ascontiguousarray(
                        view.transpose(2, 0, 1)[None], dtype=np.float32
                    )
                    / 255
                )
                expected = cpu.run(["visual_logits"], {"image": x})[0]
                actual = gpu.run(["visual_logits"], {"image": x})[0]
                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)
                assert actual.argmax() == expected.argmax()
                checks.append(
                    {
                        "photo_id": row["photo_id"],
                        "top1": int(actual.argmax()),
                        "max_abs": float(np.abs(expected - actual).max()),
                    }
                )
            print(f"CPU/GPU score checks: {checks}", flush=True)
            del cpu
            run(
                args.output,
                1,
                "CUDAExecutionProvider",
                session=gpu,
                runtime_version=gpu.meta["version"],
            )
            (args.output / "cuda-parity.json").write_text(
                json.dumps(checks, indent=2) + "\n", encoding="utf8"
            )
        finally:
            proc.stdin.close()
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--python", default="/usr/bin/python3")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bird_baseline/experiments/birdtrace-fastvit-ma36-cuda-teacher"),
    )
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        launch(args)
