"""Measure one frozen classifier in an isolated single-thread Linux process."""

import io
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from PIL import Image, ImageOps


def timing(times):
    ms = np.asarray(times) / 1e6
    return {
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "photos_per_second": float(1000 / ms.mean()),
    }


def benchmark(spec):
    path = Path(spec["weights"])
    if spec["name"] == "birdtrace":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        slots = spec["slots"]

        def prepare(raw):
            with Image.open(io.BytesIO(raw)) as im:
                image = ImageOps.pad(
                    ImageOps.exif_transpose(im).convert("RGB"),
                    (384, 384),
                    method=Image.Resampling.BILINEAR,
                    color=(124, 116, 104),
                )
                return (
                    np.ascontiguousarray(
                        np.asarray(image).transpose(2, 0, 1)[None], dtype=np.float32
                    )
                    / 255
                )

        def forward(x):
            return session.run(["visual_logits"], {"image": x})[0][0, slots]

        engine = f"ONNX Runtime CPU {ort.__version__}"
    else:
        import torch
        from train_baseline import PREPROCESS, read_rgb
        from train_baseline import prepare as normalize

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        if spec["name"].startswith("Z"):
            from atto_study import Atto

            model = Atto()
        else:
            from ce_backbone_train import build_model

            model = build_model("convnext_tiny", 50)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval()
        policy = dict(PREPROCESS, size=384)

        def prepare(raw):
            return normalize(read_rgb(raw, policy)[None], "cpu", policy)

        def forward(x):
            return model(x)[0].numpy()

        engine = f"PyTorch CPU {torch.__version__}"
    samples = spec["samples"]
    warmup = prepare(Path(samples[0]["path"]).read_bytes())
    for _ in range(16):
        forward(warmup)
    pre, inference, outputs = [], [], []
    for sample in samples:
        raw = Path(sample["path"]).read_bytes()
        start = perf_counter_ns()
        x = prepare(raw)
        mid = perf_counter_ns()
        logits = forward(x)
        end = perf_counter_ns()
        outputs.append(logits)
        pre.append(mid - start)
        inference.append(end - mid)
    actual = np.stack(outputs)
    expected = np.array(spec["expected"])
    if not np.isfinite(actual).all() or actual.shape != expected.shape:
        raise ValueError("Invalid CPU inference outputs")
    matches = int(np.sum(actual.argmax(1) == expected.argmax(1)))
    if matches != len(samples):
        raise ValueError(
            f"CPU top-1 replay differed on {len(samples) - matches} samples"
        )
    # ru_maxrss can include the parent's resident pages at fork, before exec.
    hwm = next(
        line
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    return {
        "name": spec["name"],
        "engine": engine,
        "threads": 1,
        "batch": 1,
        "warmup": 16,
        "samples": len(samples),
        "matches": matches,
        "max_logit_delta": float(abs(actual - expected).max()),
        "preprocess": timing(pre),
        "inference": timing(inference),
        "combined": timing(np.add(pre, inference)),
        "weights_bytes": path.stat().st_size,
        "peak_rss_bytes": int(hwm.split()[1]) * 1024,
        "platform": platform.platform(),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.machine(),
        ),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(json.loads(Path(sys.argv[1]).read_bytes()))))
