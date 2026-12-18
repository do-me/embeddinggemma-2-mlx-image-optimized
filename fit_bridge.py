"""Replace the third vision block with a learned residual on normalized tokens."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from compress_vision import SELECTOR, collect_grams, reconstructed, training_slice
from vision_ops import vision_hidden_states


def bridge_moments(before, after):
    x = before.astype(mx.float32)
    normalized = mx.fast.rms_norm(x, None, 1e-6).reshape(-1, x.shape[-1])
    delta = (after.astype(mx.float32) - x).reshape(normalized.shape)
    return normalized.T @ normalized, normalized.T @ delta


def bridge_function(runner, grid):
    geom = runner._get_vision_geom(*grid)

    def forward(pixels):
        _, _, states = vision_hidden_states(
            runner.model, pixels, grid, geom, runner.vision_arch, capture=(2, 3)
        )
        return bridge_moments(*states)

    return mx.compile(forward)


def fit_residual(xx, xy):
    gram = np.asarray(xx, dtype=np.float64)
    penalty = 0.005 * gram.diagonal().mean()
    weight = np.linalg.solve(
        gram + penalty * np.eye(len(gram)), np.asarray(xy, dtype=np.float64)
    )
    return mx.array(weight.astype(np.float32)).astype(mx.bfloat16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == SELECTOR.resolve():
        parser.error("Choose a different file from the original selector")
    images = training_slice(args.train, count=256)
    moments = collect_grams(reconstructed(), images, bridge_function)
    state = mx.load(str(SELECTOR), format="safetensors")
    state["block3_residual"] = fit_residual(*moments)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    mx.save_safetensors(str(args.output), state)


if __name__ == "__main__":
    main()
