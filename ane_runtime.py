"""Fixed-shape Core ML vision MLPs with a native FP16 prediction interface."""

import ctypes as c
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import finalize

import numpy as np


def vision_weights(runner, index):
    import mlx.core as mx

    mlp = runner.model.vision_tower.encoder.layers[index].mlp
    weights = {}
    for name in ("gate", "up", "down"):
        weight = getattr(mlp, f"{name}_proj").linear.weight
        weights[name] = np.asarray(weight.astype(mx.float16))[:, :, None, None]
    return weights


def compile_mlp(weights, tokens):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    from coremltools.models.compute_plan import MLComputePlan

    spec = mb.TensorSpec(shape=(1, 768, 1, tokens), dtype=types.fp16)

    @mb.program(input_specs=[spec], opset_version=ct.target.iOS18)
    def mlp(x):
        gate = mb.conv(x=x, weight=weights["gate"])
        up = mb.conv(x=x, weight=weights["up"])
        activated = mb.gelu(x=gate, mode="TANH_APPROXIMATION")
        return mb.conv(x=mb.mul(x=activated, y=up), weight=weights["down"], name="y")

    units = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(
        mlp,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_units=units,
        compute_precision=ct.precision.FLOAT16,
    )
    plan = MLComputePlan.load_from_path(
        model.get_compiled_model_path(), compute_units=units
    )
    devices = []
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage:
            devices.append(
                (op.operator_name, type(usage.preferred_compute_device).__name__)
            )
    return model, devices


def _build_library(directory):
    source = Path(__file__).with_name("ane_bridge.m")
    output = Path(directory) / "ane_bridge.dylib"
    subprocess.run(
        [
            "/usr/bin/clang",
            "-dynamiclib",
            "-O3",
            "-fobjc-arc",
            "-framework",
            "Foundation",
            "-framework",
            "CoreML",
            str(source),
            "-o",
            str(output),
        ],
        check=True,
    )
    lib = c.CDLL(str(output))
    lib.open_mlp.argtypes = [c.c_char_p, c.c_int, c.c_char_p, c.c_size_t]
    lib.open_mlp.restype = c.c_void_p
    lib.close_mlp.argtypes = [c.c_void_p]
    lib.close_mlp.restype = None
    lib.run_mlp.argtypes = [
        c.c_void_p,
        c.c_void_p,
        c.c_void_p,
        c.c_int,
        c.c_int,
        c.c_char_p,
        c.c_size_t,
    ]
    lib.run_mlp.restype = c.c_int
    return lib


def _checked_call(function, *args):
    message = c.create_string_buffer(1024)
    result = function(*args, message, len(message))
    if not result:
        raise RuntimeError(message.value.decode("utf-8", errors="replace"))
    return result


class CoreMLLayers:
    """One model per offloaded block. Keep compiled assets alive until close()."""

    def __init__(self, runner, indices, tokens):
        self.tokens = tokens
        self.plans = {}
        self._models = []
        self._handles = {}
        self._lock = Lock()
        with ExitStack() as stack:
            directory = stack.enter_context(TemporaryDirectory())
            self._lib = _build_library(directory)
            for index in indices:
                model, plan = compile_mlp(vision_weights(runner, index), tokens)
                if not plan or any(
                    kind != "MLNeuralEngineComputeDevice" for _, kind in plan
                ):
                    raise RuntimeError(
                        f"Core ML did not plan all operations for ANE in block {index + 1}: {plan}"
                    )
                self.plans[index + 1] = plan
                self._models.append(model)
                handle = _checked_call(
                    self._lib.open_mlp,
                    os.fsencode(model.get_compiled_model_path()),
                    tokens,
                )
                self._handles[index] = handle
                stack.callback(self._lib.close_mlp, handle)
            self._cleanup = finalize(self, stack.pop_all().close)

    def predict(self, index, features):
        x = np.asarray(features)
        if (
            x.ndim != 3
            or x.shape[1:] != (768, self.tokens)
            or x.dtype != np.float16
            or not x.flags.c_contiguous
        ):
            raise ValueError(
                f"Expected contiguous [batch, 768, {self.tokens}] FP16 activations"
            )
        out = np.empty_like(x)
        # ctypes releases the GIL. Keep close() from releasing an active MLModel.
        with self._lock:
            if not self._handles:
                raise RuntimeError("Core ML layers are closed")
            _checked_call(
                self._lib.run_mlp,
                self._handles[index],
                x.ctypes.data,
                out.ctypes.data,
                len(x),
                self.tokens,
            )
        return out

    def close(self):
        with self._lock:
            self._cleanup()
            self._handles.clear()
            self._models.clear()
