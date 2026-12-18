"""Numerical checks for the optional Metal kernels without loading weights."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_vlm.models.embedding_gemma2.config import TextConfig
from mlx_vlm.models.embedding_gemma2.language import Attention

from adaptive_vision import patch_routes
from fast_eg2_mlx import FastEmbeddingGemma2
from metal_ops import gated_gelu, pack_text_weights, restore_pool, text_attention


@unittest.skipUnless(mx.metal.is_available(), "requires Apple GPU")
class MetalTests(unittest.TestCase):
    def test_limit_flags(self):
        for limit in [True, -1, 0, 0.1]:
            with self.assertRaises(ValueError):
                FastEmbeddingGemma2(fast_patch_limit=limit)
        with self.assertRaises(ValueError):
            FastEmbeddingGemma2(fast_patch_limit=512, patch_reduction=0.25)

    def test_bad_kernel_inputs(self):
        patches = mx.zeros((2, 24, 768), dtype=mx.bfloat16)
        with self.assertRaises(ValueError):
            restore_pool(patches, mx.zeros((2, 54), dtype=mx.int32), 12)
        with self.assertRaises(ValueError):
            restore_pool(patches, mx.zeros((1, 54), dtype=mx.int32), 6)
        with self.assertRaises(ValueError):
            gated_gelu(patches, patches[:, :2])

    def test_center_preference(self):
        # On a flat grid the central candidate wins the tie.
        x = mx.ones((1, 63, 768), dtype=mx.bfloat16)
        chosen, restore = patch_routes(x, 9, 30 / 63, preserve_center=True)
        ids = np.asarray(chosen)[0]
        self.assertEqual(len(ids), 33)
        self.assertIn(31, ids)
        self.assertNotIn(1, ids)
        np.testing.assert_array_equal(np.asarray(restore)[0, ids], np.arange(33))

    def test_activation(self):
        values = np.linspace(-12, 12, 1024, dtype=np.float32)
        values[0], values[-1] = -10000, 10000
        x = mx.array(values).astype(mx.bfloat16)
        actual = np.asarray(
            gated_gelu(x, mx.full(x.shape, 2, dtype=x.dtype)).astype(mx.float32)
        )
        g = np.asarray(x.astype(mx.float32))
        expected = g * (1 + np.tanh(np.sqrt(2 / np.pi) * g * (1 + 0.044715 * g * g)))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, expected, rtol=0.005, atol=1e-5)

    def test_gather_pool(self):
        rng = np.random.default_rng(42)
        x = mx.array(rng.standard_normal((3, 42, 768))).astype(mx.bfloat16)
        slots = mx.array(rng.integers(0, 42, size=(3, 54), dtype=np.int32))
        expanded = mx.take_along_axis(x, slots[..., None], axis=1)
        for width in (6, 9):
            pooled = restore_pool(x, slots, width)
            reference = (
                expanded.reshape(3, 18 // width, 3, width // 3, 3, 768)
                .astype(mx.float32)
                .mean(axis=(2, 4))
                .reshape(3, 6, 768)
            )
            np.testing.assert_allclose(
                np.asarray(pooled.astype(mx.float32)),
                np.asarray(reference),
                rtol=0.005,
                atol=1e-6,
            )

    def test_text_attention(self):
        mx.random.seed(42)
        x = mx.random.normal((2, 33, 512)).astype(mx.bfloat16)
        positions = mx.arange(33)[None]
        for index in (0, 5):
            attention = Attention(TextConfig(), index)
            attention.set_dtype(x.dtype)
            (weight,) = pack_text_weights([SimpleNamespace(self_attn=attention)])
            mask = None if index == 5 else mx.abs(positions.T - positions) <= 8
            expected = attention(x, mask, positions).astype(mx.float32)
            actual = text_attention(x, attention, weight, mask, positions).astype(
                mx.float32
            )
            error = mx.linalg.norm(actual - expected) / mx.linalg.norm(expected)
            self.assertLess(float(error.item()), 0.02)
