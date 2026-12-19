"""Interleave real 100-token image batches on MLX and GPU-excluded Core ML."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
import numpy as np

from ane_runtime import CoreMLLayers
from vision_ops import (
    VisionState,
    _stream_batches,
    image_text_stage,
    open_image_rgb,
    pool_vision,
    truncate_and_normalize,
    vision_input,
    vision_layers,
)

DEFAULT_BLOCKS = (5, 7, 9, 11, 13, 15)


@dataclass
class Batch:
    ids: list[int]
    grid: tuple[int, int]
    stage: int
    values: tuple[mx.array, ...]


def block_indices(blocks, runner):
    """Translate 1-based user-facing block numbers into increasing layer indices."""
    arch = runner.vision_arch
    if (
        arch.fast_patch_limit is None
        or arch.selector is None
        or "block3_residual" not in arch.selector.weights
    ):
        raise ValueError("Use a bridge runner with a fixed patch limit")
    count = len(runner.model.vision_tower.encoder.layers)
    if not blocks or any(type(i) is not int or not 4 <= i <= count for i in blocks):
        raise ValueError(f"Choose one or more blocks from 4 to {count}")
    if list(blocks) != sorted(set(blocks)):
        raise ValueError("Blocks must be unique and in increasing order")
    return tuple(i - 1 for i in blocks)


def _gpu_stage(runner, grid, previous, stop):
    """Retain the residual, positions and routing on MLX across an MLP call."""
    model = runner.model
    arch = runner.vision_arch
    layers = model.vision_tower.encoder.layers
    if previous is None:
        geom = runner._get_vision_geom(*grid)
    if stop is None:
        finish = image_text_stage(
            runner, *grid, *runner._build_image_delimiters(None, None)
        )

    def forward(*inputs):
        if previous is None:
            state = vision_input(model, inputs[0], grid, geom, arch)
            start = 0
        else:
            h, restore, bias, *angles, mlp_out = inputs
            ffw = mlp_out.transpose(0, 2, 1).astype(mx.bfloat16)
            h = h + layers[previous].post_feedforward_layernorm(ffw)
            state = VisionState(h, tuple(angles), restore, bias)
            start = previous + 1
        state, _ = vision_layers(
            model, state, grid, arch, start=start, stop_before_mlp=stop
        )
        if stop is None:
            return (finish(pool_vision(model, state.h, state.restore, grid, arch)),)
        features = layers[stop].pre_feedforward_layernorm(state.h)
        x = mx.contiguous(features.transpose(0, 2, 1).astype(mx.float16))
        return state.h, state.restore, state.bias, *state.angles, x

    return mx.compile(forward)


def _prepare_batches(runner, sources, pool, batch_size, workers):
    def prepare(src):
        return runner.resize_for_budget(open_image_rgb(src), 100)

    for items in _stream_batches(pool, prepare, sources, batch_size, workers):
        indices, arrays = zip(*items, strict=True)
        grid = tuple(s // runner.patch_size for s in arrays[0].shape[:2])
        yield Batch(list(indices), grid, 0, (mx.array(np.stack(arrays)),))


class ImagePipeline:
    """Bounded two-batch schedule. Reuse one context for sequential encode calls."""

    def __init__(self, runner, blocks=DEFAULT_BLOCKS):
        self.runner = runner
        self.indices = block_indices(blocks, runner)
        self._stages = {}
        self._coreml = CoreMLLayers(
            runner, self.indices, runner.vision_arch.fast_patch_limit
        )
        self.plans = self._coreml.plans
        self.stats = {}
        self.closed = False

    def close(self):
        self._stages.clear()
        self._coreml.close()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _submit(self, batch):
        pos = batch.stage
        tokens = batch.grid[0] * batch.grid[1]
        limit = self.runner.vision_arch.fast_patch_limit
        if not limit < tokens <= 2 * limit:
            # The checkerboard protects half the grid, so this batch cannot use
            # the fixed Core ML signature. Keep it on the original MLX path.
            forward = self.runner._get_image_forward(
                *batch.grid, *self.runner._build_image_delimiters(None, None)
            )
            batch.values = (forward(*batch.values),)
            batch.stage = len(self.indices)
            mx.async_eval(*batch.values)
            return
        key = batch.grid, pos
        if key not in self._stages:
            prev = self.indices[pos - 1] if pos else None
            stop = self.indices[pos] if pos < len(self.indices) else None
            self._stages[key] = _gpu_stage(self.runner, batch.grid, prev, stop)
        batch.values = self._stages[key](*batch.values)
        mx.async_eval(*batch.values)

    def _schedule(self, batches, output, overlap):
        pending = deque()
        current = next(batches, None)
        coreml_seconds = 0.0
        calls = 0
        scheduled_with_gpu = 0
        while current is not None or pending:
            if current is not None:
                self._submit(current)
                pending.append(current)
                if overlap and len(pending) == 1:
                    current = next(batches, None)
                    if current is not None:
                        continue
            batch = pending.popleft()
            mx.eval(*batch.values)
            if batch.stage == len(self.indices):
                output[batch.ids] = np.asarray(batch.values[0], dtype=np.float32)
                current = next(batches, None)
                continue
            start = perf_counter()
            result = self._coreml.predict(self.indices[batch.stage], batch.values[-1])
            batch.values = (*batch.values[:-1], mx.array(result))
            coreml_seconds += perf_counter() - start
            calls += len(batch.ids)
            if pending:
                scheduled_with_gpu += len(batch.ids)
            batch.stage += 1
            current = batch
        self.stats = {
            "gpu_only_images": len(output) - calls // len(self.indices),
            "coreml_seconds": coreml_seconds,
            "coreml_predictions": calls,
            "predictions_with_gpu_batch_submitted": scheduled_with_gpu,
        }

    def encode_images(self, sources, *, batch_size=16, num_workers=8, overlap=True):
        """Encode 100-token images. Set overlap=False to measure the serial control."""
        if self.closed:
            raise RuntimeError("Pipeline is closed")
        output = np.empty((len(sources), 768), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            batches = _prepare_batches(
                self.runner, sources, pool, batch_size, num_workers
            )
            self._schedule(batches, output, overlap)
        return truncate_and_normalize(output, None)
