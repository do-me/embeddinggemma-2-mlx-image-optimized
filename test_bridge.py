"""Numerical and checkpoint tests for the third-block residual."""

import unittest

import mlx.core as mx
import numpy as np

from adaptive_vision import PatchSelector
from fit_bridge import bridge_moments, fit_residual


class BridgeTests(unittest.TestCase):
    def test_fit_predicts_residual_on_normalized_tokens(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 32, 8)).astype(np.float32)
        y = x + rng.normal(size=x.shape).astype(np.float32)
        xx, xy = bridge_moments(mx.array(x), mx.array(y))
        fitted = fit_residual(xx, xy)
        normalized = x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)
        design = normalized.reshape(-1, 8)
        penalty = 0.005 * np.sum(design**2) / 8
        target = (y - x).reshape(-1, 8)
        expected = np.linalg.lstsq(
            np.vstack([design, np.sqrt(penalty) * np.eye(8)]),
            np.vstack([target, np.zeros((8, 8))]),
            rcond=None,
        )[0]
        self.assertEqual(fitted.dtype, mx.bfloat16)
        np.testing.assert_allclose(
            np.asarray(fitted.astype(mx.float32)), expected, rtol=0.005, atol=1e-6
        )

    def test_bridge_requires_projector_and_bfloat16(self):
        state = {
            "in_proj": mx.zeros((768, 128)),
            "out_proj": mx.zeros((64, 128)),
            "block3_residual": mx.eye(768, dtype=mx.bfloat16),
        }
        with self.assertRaises(ValueError):
            PatchSelector(state, 0.25)
        state["projector_delta"] = mx.zeros((512, 768))
        PatchSelector(state, 0.25)
        for residual in [mx.eye(768), mx.eye(32, dtype=mx.bfloat16)]:
            with self.assertRaises(ValueError):
                PatchSelector({**state, "block3_residual": residual}, 0.25)
