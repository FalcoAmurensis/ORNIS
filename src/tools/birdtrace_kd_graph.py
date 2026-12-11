"""Expose the pinned FastViT pooled feature and make its batch reshapes dynamic."""

import numpy as np

FEATURE = "view_19"
NATIVE = "visual_logits"
WIDTH = 1216


def open_graph(path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(path)
    graph = model.graph
    head = graph.node[-1]
    if (
        head.op_type != "Gemm"
        or list(head.input) != [FEATURE, "model.head.weight", "model.head.bias"]
        or list(head.output) != [NATIVE]
    ):
        raise ValueError("Unexpected BirdTrace classifier head")
    attrs = {a.name: helper.get_attribute_value(a) for a in head.attribute}
    if attrs != {"alpha": 1, "beta": 1, "transA": 0, "transB": 1}:
        raise ValueError("Unexpected BirdTrace linear layer orientation")
    weights, bias = (
        numpy_helper.to_array(next(t for t in graph.initializer if t.name == k))
        for k in head.input[1:]
    )
    if weights.shape != (10480, WIDTH) or bias.shape != (10480,):
        raise ValueError("Unexpected BirdTrace head shapes")

    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in graph.value_info
    }
    if shapes[FEATURE] != [1, WIDTH]:
        raise ValueError("Unexpected teacher feature dimensions")
    # The official batch-1 graph hard-codes axis 0 in six attention blocks and
    # the final flatten. Infer the leading dimension from the fixed spatial/channel sizes.
    count = 0
    for n in graph.node:
        if n.op_type != "Reshape" or n.name == "node_view_18":
            continue  # SE view_18 already infers its leading dimension.
        if not n.name.startswith(("node_view", "node__unsafe_view")):
            continue  # Reshape of reduction-axis metadata is independent of image batch.
        dims = shapes[n.output[0]]
        if dims[0] != 1 or any(d < 1 for d in dims):
            raise ValueError(f"Unexpected static view {n.name}: {dims}")
        label = n.name + "_batch_shape"
        graph.initializer.append(
            numpy_helper.from_array(np.array([-1, *dims[1:]], dtype=np.int64), label)
        )
        n.input[1] = label
        count += 1
    if count != 25:
        raise ValueError(f"Unexpected number of fixed batch reshapes: {count}")
    del graph.value_info[
        :
    ]  # Their static batch dimensions belong to the original graph.
    for v in [graph.input[0], graph.output[0]]:
        v.type.tensor_type.shape.dim[0].dim_param = "batch"
    graph.output.append(
        helper.make_tensor_value_info(FEATURE, TensorProto.FLOAT, ["batch", WIDTH])
    )
    onnx.checker.check_model(model)
    return model.SerializeToString(), weights, bias


def session(model):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    providers = [
        (
            "CUDAExecutionProvider",
            {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"},
        )
    ]
    net = ort.InferenceSession(model, sess_options=opts, providers=providers)
    if net.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider failed")
    return net


def check_native_batch(official, expanded, weight, bias, pixels):
    original = session(str(official))
    native = np.concatenate(
        [original.run([NATIVE], {"image": x[None]})[0] for x in pixels]
    )
    actual, features = expanded.run([NATIVE, FEATURE], {"image": pixels})
    reconstructed = features @ weight.T + bias
    np.testing.assert_allclose(actual, native, rtol=1e-4, atol=5e-4)
    np.testing.assert_allclose(reconstructed, native, rtol=1e-4, atol=5e-4)
    if not np.array_equal(actual.argmax(1), native.argmax(1)):
        raise ValueError("Batched model disagreed on native top-1")
    return {
        "images": len(pixels),
        "batched_vs_official_max_abs": float(np.abs(actual - native).max()),
        "head_reconstruction_vs_official_max_abs": float(
            np.abs(reconstructed - native).max()
        ),
        "native_top1_matches": int((actual.argmax(1) == native.argmax(1)).sum()),
    }
