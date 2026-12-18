"""Fit an image projector residual to reconstruct dense features after selection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

from fast_eg2_mlx import FastEmbeddingGemma2
from metal_ops import restore_pool
from train_selector import teacher_fn, training_images
from vision_ops import _stream_batches, open_image_rgb, vision_hidden_states


def feature_moments(runner, grid):
    """Return a compiled accumulator for the ridge regression normal equations."""
    geom = runner._get_vision_geom(*grid)
    arch = runner.vision_arch
    height, width = grid

    def pool(h):
        return (
            h.reshape(h.shape[0], height // 3, 3, width // 3, 3, 768)
            .astype(mx.float32)
            .mean(axis=(2, 4))
            .reshape(h.shape[0], -1, 768)
            .astype(mx.bfloat16)
        )

    def features(h):
        scaled = h * mx.array(arch.vis_root_hidden, dtype=mx.bfloat16)
        x = runner.model.embed_vision.embedding_pre_projection_norm(scaled)
        return x.reshape(-1, 768).astype(mx.float32)

    def forward(pixels, dense):
        h, restore, _ = vision_hidden_states(runner.model, pixels, grid, geom, arch)
        pooled = restore_pool(h, restore, width) if restore is not None else pool(h)
        x = features(pooled)
        y = features(pool(dense))
        return x.T @ x, x.T @ (y - x)

    return mx.compile(forward)


def collect_moments(teacher, student, images, minimum):
    cache = {}
    xx = mx.zeros((768, 768))
    xy = mx.zeros((768, 768))
    count = 0

    def prepare(image):
        return student.resize_for_budget(open_image_rgb(image), 100)

    with ThreadPoolExecutor(8) as pool:
        for i, batch in enumerate(_stream_batches(pool, prepare, images, 16, 8)):
            if i % 20 == 0:
                continue
            pixels = mx.array(np.stack([array for _, array in batch]))
            grid = tuple(size // student.patch_size for size in pixels.shape[1:3])
            if grid not in cache:
                cache[grid] = teacher_fn(teacher, grid), feature_moments(student, grid)
            dense, moments = cache[grid]
            last = dense(pixels)[2].astype(mx.bfloat16)
            a, b = moments(pixels, last)
            xx, xy = xx + a, xy + b
            mx.eval(xx, xy)
            count += len(batch)
            if count >= minimum:
                break
    if not count:
        raise ValueError("No training batches after holding out every twentieth batch")
    print(f"Fitting projector on {count} training images")
    return np.asarray(xx), np.asarray(xy)


def projector_delta(xx, xy, weight, ridge=0.2):
    """Map sparse tokens to dense tokens and fold that map into the linear layer."""
    penalty = ridge * np.diag(xx).mean()
    transform = np.linalg.solve(xx + np.eye(len(xx)) * penalty, xy)
    return (mx.array(transform.astype(np.float32)) @ weight.astype(mx.float32).T).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = mx.load(str(args.selector), format="safetensors")
    if "projector_delta" in state:
        parser.error("Use a selector without a fitted projector")
    teacher = FastEmbeddingGemma2()
    student = FastEmbeddingGemma2(
        fast_patch_limit=576, reduction_layer=1, patch_selector=args.selector
    )
    xx, xy = collect_moments(teacher, student, training_images(args.shards), 2600)
    weight = teacher.model.embed_vision.embedding_projection.weight
    state["projector_delta"] = projector_delta(xx, xy, weight)
    mx.save_safetensors(str(args.output), state)


if __name__ == "__main__":
    main()
