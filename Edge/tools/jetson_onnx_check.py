#!/usr/bin/env python3
"""Compare a BirdCam ONNX CPU graph with saved reference tensors on Python 3.6+."""
import argparse
import json
import math
import platform
from pathlib import Path

if __package__:
    from . import jetson_board as board
else:
    import jetson_board as board


def check(package, fixtures, args):
    if args.threads < 1 or not all(math.isfinite(v) and v >= 0 for v in
                                   (args.logit_atol, args.box_atol, args.score_atol)):
        raise ValueError("Expected positive threads and finite, nonnegative tolerances")
    manifest, graph, reference = board.load_bundle(package, fixtures)
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Expected CPUExecutionProvider only")
    for direction, descriptors in (("input", session.get_inputs()), ("output", session.get_outputs())):
        if (len(descriptors) != 1 or descriptors[0].name != reference[direction + "_name"]
                or descriptors[0].shape != reference[direction + "_shape"] or descriptors[0].type != "tensor(float)"):
            raise ValueError(f"Unexpected ONNX {direction} tensor contract")
    results = []
    for case in reference["cases"]:
        inputs = np.fromfile(str(fixtures / case["input"]), dtype="<f4").reshape(reference["input_shape"])
        expected = np.fromfile(str(fixtures / case["logits"]), dtype="<f4")
        values, = session.run([reference["output_name"]], {reference["input_name"]: inputs})
        if list(values.shape) != reference["output_shape"] or values.dtype != np.float32:
            raise ValueError("Unexpected inference output shape or dtype")
        result = board.compare_output(manifest["role"], values.ravel().tolist(), expected.tolist(),
                                      reference["output_shape"], args)
        result["input"] = case["input"]
        results.append(result)
    return {
        "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
        "onnxruntime": ort.__version__, "providers": session.get_providers(), "intra_op_threads": args.threads,
        "model_id": manifest["model_id"], "version": manifest["version"], "graph_sha256": reference["model_sha256"],
        "input_shape": reference["input_shape"], "output_shape": reference["output_shape"],
        "thresholds": {"max_abs_logits": args.logit_atol, "xywh_pixels": args.box_atol, "score": args.score_atol},
        "cases": results, "passed": all(case["passed"] for case in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--logit-atol", type=float, default=0.001)
    parser.add_argument("--box-atol", type=float, default=0.02)
    parser.add_argument("--score-atol", type=float, default=0.0001)
    args = parser.parse_args()
    try:
        result = check(args.package, args.fixtures, args)
    except Exception as exc:  # noqa: BLE001 - native ORT releases expose multiple error types.
        parser.exit(1, f"BirdCam ONNX CPU check: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
