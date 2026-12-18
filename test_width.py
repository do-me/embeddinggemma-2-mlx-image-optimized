"""Numerical checks for grouped pruning and projection refitting."""

import unittest

import mlx.core as mx
import numpy as np

from compress_vision import check_projection, refit


class WidthTests(unittest.TestCase):
    def test_refit_matches_direct_solution(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(64, 16))
        x[:, 8:] += x[:, :8]
        gram = x.T @ x
        weight = rng.normal(size=(5, 16))
        for group in (1, 4):
            keep, fitted = refit(gram, weight, 2, group)
            self.assertEqual(len(keep), 16 - 2 * group)
            self.assertTrue(np.all(keep.reshape(-1, group) % group == np.arange(group)))
            # Solve directly on the retained inputs for the missing contribution.
            missing = np.setdiff1d(np.arange(16), keep)
            retained = x[:, keep]
            penalty = 0.01 * np.diag(gram.diagonal()[keep])
            correction = np.linalg.solve(
                retained.T @ retained + penalty,
                retained.T @ x[:, missing] @ weight[:, missing].T,
            )
            expected = weight[:, keep] + correction.T
            np.testing.assert_allclose(fitted, expected, rtol=1e-5, atol=1e-6)

    def test_reject_invalid_width(self):
        for drop, group in [(0, 1), (2, 4), (1, 3)]:
            with self.assertRaises(ValueError):
                refit(np.eye(8), np.ones((3, 8)), drop, group)

    def test_validate_cached_projection(self):
        weight = mx.ones((8, 4), dtype=mx.bfloat16)
        check_projection(mx.array([0, 1, 6, 7]), weight, (8, 8), 2)
        for ids in ([0, 1, 2, 2], [2, 3, 0, 1], [0, 1, 3, 4], [0, 1, 8, 9]):
            with self.assertRaises(ValueError):
                check_projection(mx.array(ids), weight, (8, 8), 2)
        with self.assertRaises(ValueError):
            check_projection(mx.arange(4), weight.astype(mx.float32), (8, 8), 2)
