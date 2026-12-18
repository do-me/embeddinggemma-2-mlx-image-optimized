"""Selector loading, routing and training checks with synthetic tensors."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from adaptive_vision import PatchSelector, patch_routes, project_patches
from fit_projector import projector_delta
from train_selector import adjacent_cosines, loss


class SelectorTests(unittest.TestCase):
    def test_edges(self):
        x = mx.array([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]])
        np.testing.assert_allclose(
            np.asarray(adjacent_cosines(x, 2)), [[1, -1, 0, 0]], atol=1.0e-5
        )

    def test_bad_arguments(self):
        for limit, layer, mix in [
            (None, 1, 0.1),
            (576, 2, 0.1),
            (576, 1, 1.1),
            (576, 1, 0),
        ]:
            with self.assertRaises(ValueError):
                PatchSelector.load("missing.safetensors", mix, limit, layer)

    def test_reconstruct_and_fold(self):
        # A known full-rank map should be recovered exactly without a penalty.
        x = np.array([[1.0, 0.0], [1.0, 1.0], [2.0, 1.0]], dtype=np.float32)
        y = x @ np.array([[2.0, 3.0], [-1.0, 2.0]], dtype=np.float32)
        weight = mx.array([[1.0, 2.0], [0.0, 1.0], [-1.0, 1.0]])
        delta = projector_delta(x.T @ x, x.T @ (y - x), weight, ridge=0.0)
        np.testing.assert_allclose(
            x @ np.asarray(weight + delta).T, y @ np.asarray(weight).T
        )
        state = {
            "in_proj": mx.zeros((768, 128)),
            "out_proj": mx.zeros((64, 128)),
            "projector_delta": mx.ones((512, 768)),
        }
        selector = PatchSelector(state, 0.25)
        before = mx.ones((512, 768), dtype=mx.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(selector.fold_projector(before).astype(mx.float32)), 2
        )
        with self.assertRaises(ValueError):
            selector.fold_projector(weight)

    def test_bad_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selector.safetensors"
            mx.save_safetensors(str(path), {"in_proj": mx.ones((2, 3))})
            with self.assertRaises(ValueError):
                PatchSelector.load(path, 0.25, 576, 1)

    @unittest.skipUnless(mx.metal.is_available(), "requires Apple GPU")
    def test_learned_routing(self):
        mx.random.seed(42)
        weights = {
            "in_proj": mx.random.normal((768, 128)) / 28,
            "out_proj": mx.random.normal((64, 128)) / 11,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selector.safetensors"
            mx.save_safetensors(str(path), weights)
            selector = PatchSelector.load(path, 0.25, 576, 1)
        x = mx.random.normal((2, 36, 768)).astype(mx.bfloat16)
        z = mx.fast.rms_norm(project_patches(x, weights), None, 1.0e-6)
        grads = mx.grad(loss)(weights, x, mx.zeros((2, 60)), 6)
        for grad in grads.values():
            self.assertTrue(mx.all(mx.isfinite(grad)).item())
            self.assertGreater(mx.linalg.norm(grad).item(), 0)
        chosen, restore = patch_routes(x, 6, 0.25, selector=selector)
        for data, metric, ids, slots in zip(x, z, chosen, restore, strict=True):
            data = np.array(data.astype(mx.float32))
            data /= np.linalg.norm(data, axis=1, keepdims=True)
            metric = np.asarray(metric.astype(mx.float32))
            sim = 0.75 * (data @ data.T) + 0.25 * (metric @ metric.T) / 64
            coords = np.array(list(np.ndindex(6, 6)))
            adjacent = np.abs(coords[:, None] - coords[None, :]).sum(-1) == 1
            sim[~adjacent] = -2
            scores = sim.max(-1)
            scores[coords.sum(-1) % 2 == 0] = -2
            keep = scores.argsort(stable=True)[:27]
            partners = sim.argmax(-1)
            partners[keep] = keep
            np.testing.assert_array_equal(np.asarray(ids), keep)
            np.testing.assert_array_equal(np.asarray(ids)[np.asarray(slots)], partners)

    @unittest.skipUnless(mx.metal.is_available(), "requires Apple GPU")
    def test_magnitude_aware_matching(self):
        # All candidates have perfect cosine similarity to their neighbors.
        # The bottom-middle patch is the closest in magnitude.
        values = np.array([1, 8, 1, 6, 1, 4, 1, 1.5, 1], dtype=np.float32)
        x = mx.array(np.broadcast_to(values[None, :, None], (1, 9, 768)).copy())
        selector = PatchSelector(
            {
                "in_proj": mx.zeros((768, 128)),
                "out_proj": mx.zeros((64, 128)),
            },
            0.25,
            magnitude_aware=True,
        )
        chosen, restore = patch_routes(x, 3, 1 / 9, selector=selector)
        ids = np.asarray(chosen)[0]
        self.assertNotIn(7, ids)
        np.testing.assert_array_equal(np.sort(ids), [0, 1, 2, 3, 4, 5, 6, 8])
        self.assertIn(ids[np.asarray(restore)[0, 7]], (4, 6, 8))


if __name__ == "__main__":
    unittest.main()
