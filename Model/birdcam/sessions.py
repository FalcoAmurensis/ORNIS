"""Batch-one inference over borrowed host arrays and caller-owned host results."""

from __future__ import annotations

import threading
from time import perf_counter
from typing import Protocol

import numpy as np


class InferenceSession(Protocol):
    """One initialized model. The owner serializes calls and closes after the last one."""

    def infer(self, batch: np.ndarray) -> np.ndarray: ...
    def get_runtime_info(self) -> dict: ...
    def close(self) -> None: ...


def check_tensor(value, shape, name):
    if (not isinstance(value, np.ndarray) or value.dtype != np.float32
            or value.shape != tuple(shape) or not value.flags.c_contiguous):
        raise ValueError(f"Expected contiguous float32 {name} with shape {tuple(shape)}")


class TorchSession:
    """A persistent evaluation-mode network with fixed FP32 bindings."""

    def __init__(self, model, device, input_shape, output_shape, *, detector_head=False):
        import torch

        self.device = device
        self.model = model.eval().to(device)
        self.input_shape = tuple(input_shape)
        self.output_shape = tuple(output_shape)
        self.detector_head = detector_head
        self._observer = None
        self._lock = threading.Lock()
        self._device_input = (torch.empty(self.input_shape, device=device, dtype=torch.float32)
                              if device.type == "cuda" else None)

    def set_stage_observer(self, observer):
        self._observer = observer

    def _cuda_stage(self, name, call, *args):
        import torch

        start = perf_counter()
        result = call(*args)
        torch.cuda.synchronize(self.device)
        self._observer(name, (perf_counter() - start) * 1000)
        return result

    def infer(self, batch):
        import torch

        check_tensor(batch, self.input_shape, "input")
        with self._lock, torch.inference_mode():
            if self.model is None:
                raise RuntimeError("PyTorch session is closed")
            host = torch.from_numpy(batch)
            profile_cuda = self._observer is not None and self._device_input is not None
            if profile_cuda:
                torch.cuda.synchronize(self.device)
                pixels = self._cuda_stage("h2d", self._device_input.copy_, host)
                output = self._cuda_stage("forward", self.model, pixels)
            else:
                pixels = self._device_input.copy_(host) if self._device_input is not None else host
                output = self.model(pixels)
            if self.detector_head:
                output = output[0]
            # The host result is complete before return, including on CUDA. A new
            # forward owns its output storage, and numpy keeps that storage alive.
            cpu = self._cuda_stage("d2h", output.detach().cpu) if profile_cuda else output.detach().cpu()
            result = cpu.contiguous().numpy()
        check_tensor(result, self.output_shape, "output")
        return result

    def get_runtime_info(self):
        return {"executor": "pytorch", "device": str(self.device), "precision": "fp32"}

    def close(self):
        with self._lock:
            self.model = None
            self._device_input = None
