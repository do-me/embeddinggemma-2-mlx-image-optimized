"""Check LiteRT benchmarking without loading the optional accelerator SDK."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from benchmark_litert import encode, validate


class EmbeddingBatchTests(unittest.TestCase):
    def test_partial_batch_order(self):
        basis = np.eye(3, 768, dtype=np.float32)
        responses = [SimpleNamespace(embedding=row) for row in basis]
        engine = Mock()
        engine.compute_embedding_batch.side_effect = [responses[:2], responses[2:]]
        options = object()
        vectors, _ = encode(engine, ["one", "two", "three"], 2, options)
        engine.compute_embedding_batch.assert_called_with(["three"], options)
        np.testing.assert_array_equal(vectors, basis)

    def test_reject_invalid_outputs(self):
        for vectors in (
            np.eye(2),
            np.eye(1, 768),
            np.zeros((2, 768)),
            np.full((2, 768), np.nan),
        ):
            with self.assertRaises(ValueError):
                validate(vectors, 2)
