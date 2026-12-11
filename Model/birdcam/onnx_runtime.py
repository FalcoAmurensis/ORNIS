"""Open and identify the executor for a single-file ONNX edge package."""

from .sessions import check_tensor


class GraphSession:
    """Fixed single-input/single-output adapter for ORT and qualified TensorRT."""

    def __init__(self, model_path, device, input_name, input_shape, output_name, output_shape, *, trt_build=None):
        self.input_name, self.output_name = input_name, output_name
        self.input_shape, self.output_shape = tuple(input_shape), tuple(output_shape)
        self.runtime = open_model_session(model_path, device, trt_build=trt_build)
        try:
            inputs, outputs = self.runtime.get_inputs(), self.runtime.get_outputs()
            if len(inputs) != 1 or len(outputs) != 1:
                raise ValueError("Expected one fixed graph input and output")
            check_binding(inputs[0], input_name, input_shape)
            check_binding(outputs[0], output_name, output_shape)
            self.provenance = session_provenance(self.runtime)
            self.engine_build_ms = getattr(self.runtime, "engine_build_ms", 0.0)
        except BaseException:
            self.close()
            raise

    def infer(self, batch):
        if self.runtime is None:
            raise RuntimeError("Graph inference session is closed")
        check_tensor(batch, self.input_shape, "input")
        (output,) = self.runtime.run([self.output_name], {self.input_name: batch})
        check_tensor(output, self.output_shape, "output")
        return output

    def get_runtime_info(self):
        return dict(self.provenance)

    def close(self):
        runtime, self.runtime = self.runtime, None
        if runtime is not None and hasattr(runtime, "close"):
            runtime.close()

    def verify_rollback(self, model_path):
        if hasattr(self.runtime, "verify_rollback"):
            self.runtime.verify_rollback(model_path)

    # Retain the original diagnostics and reference-vector entry points.
    def run(self, output_names, inputs):
        if output_names != [self.output_name] or set(inputs) != {self.input_name}:
            raise ValueError("Requested tensor names differ from the model bindings")
        return [self.infer(inputs[self.input_name])]

    def get_providers(self):
        return self.runtime.get_providers()


def open_model_session(model_path, device, *, trt_build=None):
    if device == "tensorrt":
        from .trt82 import TensorRTSession
        return TensorRTSession(model_path, trt_build=trt_build)
    return open_cpu_session(model_path, device)


def session_provenance(session):
    if hasattr(session, "provenance"):
        # TensorRT supplies its qualified plan identity after verifying the engine bytes.
        return dict(session.provenance)
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise ValueError(f"Unexpected ONNX Runtime execution providers: {providers}")
    return {"executor": "onnxruntime", "provider": providers[0]}


def open_cpu_session(model_path, device):
    if device not in ("auto", "cpu"):
        raise ValueError(f"ONNX CPU execution requires runtime.device=cpu or auto, got {device!r}")
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # A package contains one self-contained graph. Load bytes so external-data
    # references cannot resolve against other files in the model cache.
    return ort.InferenceSession(model_path.read_bytes(), sess_options=options,
                                providers=["CPUExecutionProvider"])


def check_binding(binding, name, shape):
    if binding.name != name or binding.type != "tensor(float)" or binding.shape != list(shape):
        raise ValueError(f"Expected fixed FLOAT {name} {list(shape)}, "
                         f"got {binding.name} {binding.type} {binding.shape}")
