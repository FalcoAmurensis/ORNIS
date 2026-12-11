"""Extract ordered local class logits from the frozen BirdTrace ONNX classifier."""

from math import ceil

import numpy as np

SCALES = (2, 4)
REGION_COUNT = sum(size**2 for size in SCALES)
SPATIAL = "gelu_45"


def grid_cells(height, width, size):
    """Adaptive average pooling windows, from top left to bottom right."""
    if min(height, width) < size:
        raise ValueError("Spatial feature map is smaller than the requested grid")
    for row in range(size):
        for col in range(size):
            yield (
                slice(row * height // size, ceil((row + 1) * height / size)),
                slice(col * width // size, ceil((col + 1) * width / size)),
            )


class BirdTraceLocalTeacher:
    """Project the 12×12 pre-pool feature through the selected native head rows."""

    def __init__(self, taxonomy_path, device="cuda"):
        import onnx
        from birdtrace_kd_cache import OFFICIAL_SHA, PACKAGE, sha
        from birdtrace_kd_graph import FEATURE, NATIVE, WIDTH, open_graph, session
        from expanded_kd_cache import read_roster
        from onnx import TensorProto, helper

        original = PACKAGE / "model.onnx"
        if sha(original) != OFFICIAL_SHA:
            raise ValueError("BirdTrace checkpoint hash mismatch")
        self.keys, self.native_slots = read_roster(taxonomy_path)
        if len(self.keys) != 50:
            raise ValueError(
                "The factorial teacher requires the ordered 50-class roster"
            )
        binary, weight, bias = open_graph(original)
        self.weight = np.ascontiguousarray(weight[self.native_slots])
        self.bias = bias[self.native_slots]
        model = onnx.load_from_string(binary)
        producers = {output: n for n in model.graph.node for output in n.output}
        flatten = producers[FEATURE]
        pool = producers[flatten.input[0]]
        if (flatten.op_type, pool.op_type, pool.input[0]) != (
            "Reshape",
            "ReduceMean",
            SPATIAL,
        ):
            raise ValueError("Unexpected link between spatial map and BirdTrace head")
        model.graph.output.append(
            helper.make_tensor_value_info(
                SPATIAL, TensorProto.FLOAT, ["batch", WIDTH, 12, 12]
            )
        )
        onnx.checker.check_model(model)
        binary = model.SerializeToString()
        self.native_output = NATIVE
        if device == "cuda":
            self.net = session(binary)
        elif device == "cpu":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.net = ort.InferenceSession(
                binary, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        else:
            raise ValueError(f"Unsupported teacher device {device!r}")

    def __call__(self, pixels):
        if (
            pixels.dtype != np.float32
            or pixels.ndim != 4
            or pixels.shape[1:] != (3, 384, 384)
        ):
            raise ValueError("Expected BirdTrace float32 NCHW pixels at 384×384")
        native, spatial = self.net.run([self.native_output, SPATIAL], {"image": pixels})
        global_logits = native[:, self.native_slots]
        # Linear head commutes with spatial means. Project first so local pooling is cheap.
        if spatial.shape != (len(pixels), self.weight.shape[1], 12, 12):
            raise ValueError("Unexpected teacher feature grid")
        logits_map = spatial.transpose(0, 2, 3, 1) @ self.weight.T + self.bias
        np.testing.assert_allclose(
            logits_map.mean((1, 2)), global_logits, atol=5e-4, rtol=1e-4
        )
        batch, _, _, classes = logits_map.shape
        fine = logits_map.reshape(batch, 4, 3, 4, 3, classes).mean(axis=(2, 4))
        coarse = fine.reshape(batch, 2, 2, 2, 2, classes).mean(axis=(2, 4))
        local = np.concatenate(
            (coarse.reshape(batch, 4, classes), fine.reshape(batch, 16, classes)),
            axis=1,
        )
        return local, global_logits
