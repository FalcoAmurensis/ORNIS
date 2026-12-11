"""Count deployed BirdTrace coefficients and multiply-accumulates in its native ONNX graph."""

from collections import Counter
from math import prod
from pathlib import Path

from birdtrace_kd_cache import OFFICIAL_SHA, sha


def graph_complexity(path):
    """Audit the frozen batch-one export at its native 384×384 input resolution."""
    import onnx

    path = Path(path)
    graph_sha = sha(path)
    if graph_sha != OFFICIAL_SHA:
        raise ValueError("Expected the pinned BirdTrace inference graph")
    graph = onnx.shape_inference.infer_shapes(onnx.load(path), data_prop=True).graph
    shapes = {
        v.name: tuple(dim.dim_value for dim in v.type.tensor_type.shape.dim)
        for v in (*graph.input, *graph.value_info, *graph.output)
    }
    shapes.update({w.name: tuple(w.dims) for w in graph.initializer})
    if shapes["image"] != (1, 3, 384, 384) or shapes["visual_logits"] != (1, 10480):
        raise ValueError("Unexpected input or output dimensions")

    parameters = 0
    for weight in graph.initializer:
        name = weight.name
        if name in {"birdtrace_input_norm_mean", "birdtrace_input_norm_std"}:
            continue
        if name.endswith((".running_mean", ".running_var")):
            continue
        if not name.endswith(
            (".weight", ".bias", ".layer_scale", ".layer_scale_1", ".layer_scale_2")
        ):
            raise ValueError(f"Unknown BirdTrace inference coefficient: {name}")
        parameters += prod(weight.dims)

    macs, operations = Counter(), Counter()
    for node in graph.node:
        if node.op_type not in {"Conv", "Gemm", "MatMul"}:
            continue
        x, w, y = (shapes[k] for k in (node.input[0], node.input[1], node.output[0]))
        if min(*x, *w, *y) < 1:
            raise ValueError(f"Missing static shape for {node.name}")
        if node.op_type == "Conv":
            # ONNX kernel axes already reflect the number of channels in each group.
            kind, reduction = "conv", prod(w[1:])
        elif node.op_type == "Gemm":
            attributes = {
                a.name: onnx.helper.get_attribute_value(a) for a in node.attribute
            }
            if attributes["transA"] != 0 or attributes["transB"] != 1 or x[-1] != w[1]:
                raise ValueError("Unexpected BirdTrace linear output head")
            kind, reduction = "linear", x[-1]
        else:
            # 2-D right operands project channels; batched 4-D products form QK and AV.
            if len(w) not in (2, 4) or x[-1] != w[-2]:
                raise ValueError(f"Unexpected BirdTrace matrix multiply: {node.name}")
            kind, reduction = ("linear" if len(w) == 2 else "attention"), x[-1]
        macs[kind] += prod(y) * reduction
        operations[kind] += 1

    return {
        "onnx_sha256": graph_sha,
        "onnx_bytes": path.stat().st_size,
        "deployed_parameters": parameters,
        "conv_macs": macs["conv"],
        "linear_macs": macs["linear"],
        "attention_macs": macs["attention"],
        "conv_linear_macs": macs["conv"] + macs["linear"],
        "total_macs": sum(macs.values()),
        "operation_counts": dict(operations),
        "method": (
            "FP32 weights, biases and layer scales of the deployed ONNX, excluding stored "
            "batch statistics and fixed RGB normalization. One MAC per output element and "
            "reduction channel for Conv, linear Gemm/MatMul and attention QK/AV MatMul. "
            "The conv_linear subtotal uses the same Conv/Linear convention as the CE students. "
            "Elementwise operations, normalization, pooling, bias additions and softmax excluded."
        ),
    }
