"""Distill a local patch metric from a frozen dense encoder on Flickr8k train."""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from adaptive_vision import project_patches
from fast_eg2_mlx import FastEmbeddingGemma2
from vision_ops import _stream_batches, open_image_rgb, vision_hidden_states


def adjacent_cosines(x: mx.array, width: int) -> mx.array:
    """Horizontal and vertical edges, with no row wrap or full Gram matrix."""
    x = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)
    x = x.reshape(x.shape[0], -1, width, x.shape[-1])
    horizontal = (x[:, :, 1:] * x[:, :, :-1]).mean(-1)
    vertical = (x[:, 1:] * x[:, :-1]).mean(-1)
    return mx.concatenate([horizontal.flatten(1), vertical.flatten(1)], axis=1)


def teacher_fn(runner, grid):
    geom = runner._get_vision_geom(*grid)

    def forward(images):
        _, _, states = vision_hidden_states(
            runner.model, images, grid, geom, runner.vision_arch, capture=(1, 8, 16)
        )
        return mx.stack(states).astype(mx.float16)

    return mx.compile(forward)


def collect(runner, images):
    """Keep only the early inputs and the two deeper layers' mean edge scores."""
    cache = {}
    dataset = []

    def prepare(image):
        return runner.resize_for_budget(open_image_rgb(image), 100)

    with ThreadPoolExecutor(8) as pool:
        for batch in _stream_batches(pool, prepare, images, 16, 8):
            pixels = np.stack([array for _, array in batch])
            grid = tuple(size // runner.patch_size for size in pixels.shape[1:3])
            if grid not in cache:
                cache[grid] = teacher_fn(runner, grid)
            x, mid, last = cache[grid](mx.array(pixels))
            mid = mid.astype(mx.float32)
            # Remove the large shared component that dominates block 8 cosines.
            mid = mid - mid.mean(axis=1, keepdims=True)
            width = grid[1]
            target = (
                adjacent_cosines(mid, width) + adjacent_cosines(last, width)
            ) * 0.5
            x = x.astype(mx.bfloat16)
            mx.eval(x, target)
            dataset.append((x, target, width))
    return dataset


def loss(weights, x, target, width):
    predicted = adjacent_cosines(project_patches(x, weights), width)
    return mx.square(predicted - target).mean()


def train(dataset):
    mx.random.seed(42)
    rng = random.Random(42)
    weights = {
        "in_proj": mx.random.normal((768, 128)) / 768**0.5,
        "out_proj": mx.random.normal((64, 128)) / 128**0.5,
    }
    validation = dataset[::20]
    batches = [batch for i, batch in enumerate(dataset) if i % 20]
    if not batches:
        raise ValueError("Need at least two training batches")
    epochs = 5
    schedule = optim.cosine_decay(0.001, epochs * len(batches), end=0.0001)
    optimizer = optim.AdamW(learning_rate=schedule)
    gradient = mx.value_and_grad(loss)
    for epoch in range(epochs):
        rng.shuffle(batches)
        for batch in batches:
            value, grads = gradient(weights, *batch)
            weights = optimizer.apply_gradients(grads, weights)
            mx.eval(weights, optimizer.state, value)
        mse = mx.mean(mx.stack([loss(weights, *batch) for batch in validation])).item()
        if not np.isfinite(mse):
            raise ValueError("Nonfinite selector loss")
        print(f"Epoch {epoch + 1} held-out training MSE {mse:.6f}", flush=True)
    return weights


def training_images(shards):
    import pyarrow.parquet as pq

    images = []
    for path in shards:
        rows = pq.read_table(path, columns=["image", "split"]).to_pylist()
        if any(row["split"] != "train" for row in rows):
            raise ValueError(f"{path} contains non-training rows")
        images.extend(row["image"]["bytes"] for row in rows)
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = training_images(args.shards)
    dataset = collect(FastEmbeddingGemma2(), images)
    mx.save_safetensors(str(args.output), train(dataset))


if __name__ == "__main__":
    main()
