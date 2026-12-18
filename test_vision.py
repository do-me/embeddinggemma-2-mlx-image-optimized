"""Regression tests for the M3 image path. No model download required."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx import nn
from PIL import Image

from fast_eg2_mlx import FastEmbeddingGemma2, _stream_batches
from fused_vision import pack_projections, packed_heads
from vision_ops import VisionArch, _reference_heads, build_vision_bucket_cache


class VisionTests(unittest.TestCase):
    def test_stream(self):
        def prepare(i):
            shape = (2, 3) if i % 3 else (3, 2)
            return np.full(shape, i), shape

        with ThreadPoolExecutor(2) as pool:
            batches = list(_stream_batches(pool, prepare, range(1031), 8, 2))
        indices = []
        for batch in batches:
            self.assertLessEqual(len(batch), 8)
            self.assertEqual(len({arr.shape for _, arr in batch}), 1)
            for i, arr in batch:
                self.assertEqual(arr[0, 0], i)
                indices.append(i)
        self.assertEqual(sorted(indices), list(range(1031)))

    def test_budget(self):
        runner = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
        runner.patch_size, runner.pool_k = 16, 3
        image = Image.new("RGB", (640, 480))
        for budget in (49, 70, 100, 140, 196, 280, 560, 1120):
            _, (h, w) = runner.resize_for_budget(image, budget)
            self.assertEqual((h % 48, w % 48), (0, 0))
            self.assertLessEqual(h * w, budget * 48**2)
        for budget in (48, 1121, 100.5):
            with self.assertRaises(ValueError):
                runner.resize_for_budget(image, budget)

    @unittest.skipUnless(mx.metal.is_available(), "requires Apple GPU")
    def test_fused_heads(self):
        mx.random.seed(42)
        dtype = mx.bfloat16
        arch = VisionArch(16, 3, 128, 2, 64, 128**0.5, dtype)
        table = mx.zeros((2, 9, 128), dtype)
        angles = build_vision_bucket_cache(3, 9, table, 64, 100, dtype)[1:]

        def projection():
            linear = nn.Linear(128, 128, bias=False)
            linear.set_dtype(dtype)
            return SimpleNamespace(linear=linear, use_clipping=False)

        projections = [projection() for _ in range(3)]
        attn = SimpleNamespace(
            num_heads=2,
            q_proj=projections[0],
            k_proj=projections[1],
            v_proj=projections[2],
            q_norm=nn.RMSNorm(64),
            k_norm=nn.RMSNorm(64),
            _v_norm=SimpleNamespace(eps=1e-5),
        )
        layers = [SimpleNamespace(self_attn=attn)]
        (weights,) = pack_projections(layers)
        projections[0].use_clipping = True
        self.assertEqual(pack_projections(layers), ())
        x = mx.random.normal((3, 27, 128)).astype(dtype)
        attn.q_proj, attn.k_proj, attn.v_proj = [p.linear for p in projections]
        per_image = tuple(
            mx.concatenate([angle, angle[:, ::-1], angle], axis=0) for angle in angles
        )
        for positions in (angles, per_image):
            actual = packed_heads(x, weights, attn, positions, 2)
            expected = _reference_heads(x, attn, positions, arch)
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    np.asarray(a.astype(mx.float32)),
                    np.asarray(b.astype(mx.float32)),
                    atol=0.032,
                    rtol=0.01,
                )
