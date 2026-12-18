"""Numerical and routing checks on synthetic patches. No model download."""

import unittest

import mlx.core as mx
import numpy as np

from adaptive_vision import attention_bias, patch_routes
from fast_eg2_mlx import FastEmbeddingGemma2


def reference_routes(grid, width, fraction):
    """Independent NumPy reference with stable left/right/up/down tie breaking."""
    n = len(grid)
    unit = grid / np.maximum(np.linalg.norm(grid, axis=1, keepdims=True), 1e-10)
    score = np.full(n, -2.0)
    partner = np.arange(n)
    for i, patch in enumerate(unit):
        y, x = divmod(i, width)
        if (x + y) % 2 == 0:
            continue
        adjacent = [
            row * width + col
            for row, col in [(y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)]
            if 0 <= row < n // width and 0 <= col < width
        ]
        similarities = unit[adjacent] @ patch
        partner[i] = adjacent[similarities.argmax()]
        score[i] = similarities.max()
    selected = np.argsort(score, stable=True)[
        : max((n + 1) // 2, round(n * (1 - fraction)))
    ]
    partner[selected] = selected
    return selected, partner


class AdaptiveTests(unittest.TestCase):
    def test_bad_parameters(self):
        for fraction in (-0.1, 0.6, float("nan")):
            with self.assertRaises(ValueError):
                FastEmbeddingGemma2(patch_reduction=fraction)
        for layer in (-1, 16, 2.5):
            with self.assertRaises(ValueError):
                FastEmbeddingGemma2(reduction_layer=layer)

    @unittest.skipUnless(mx.metal.is_available(), "requires Apple GPU")
    def test_routes(self):
        rng = np.random.default_rng(42)
        for h, w, fraction in [(3, 3, 0.5), (3, 6, 0.25), (9, 3, 0.2), (6, 9, 0.25)]:
            data = rng.standard_normal((3, h * w, 768)).astype(np.float32)
            data[-1] = 0
            x = mx.array(data).astype(mx.bfloat16)
            chosen, restore = mx.compile(
                lambda z, width=w, rate=fraction: patch_routes(z, width, rate)
            )(x)
            expected = np.asarray(x.astype(mx.float32))
            for grid, ids, slots in zip(
                expected, np.asarray(chosen), np.asarray(restore), strict=True
            ):
                keep, partners = reference_routes(grid, w, fraction)
                np.testing.assert_array_equal(ids, keep)
                np.testing.assert_array_equal(ids[slots], partners)

    def test_attention_mass(self):
        # Rows have different multiplicities, even though packed lengths agree.
        slots = mx.array([[0, 0, 1, 1, 1, 2], [1, 2, 0, 0, 2, 2]])
        bias = attention_bias(slots, 3, mx.float32)
        logits = mx.array([[0.3, -0.5, 0.1], [-1.0, 1.0, 0.3]])
        values = mx.array([[0.5, 1.5, 3.0], [-4.5, 0.5, 2.0]])
        compressed = mx.softmax(logits + bias[:, 0, 0], axis=-1)
        repeated = mx.softmax(mx.take_along_axis(logits, slots, axis=1), axis=-1)
        expected = (repeated * mx.take_along_axis(values, slots, axis=1)).sum(axis=1)
        actual = (compressed * values).sum(axis=1)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-6)
