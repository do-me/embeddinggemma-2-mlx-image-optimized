"""Small deterministic retrieval checks without model or dataset downloads."""

import unittest

import numpy as np

from benchmark_retrieval import paired_stats, recall_hits, shortlist_r1
from retrieval import query_bank_bias, refine_top1


class RetrievalTests(unittest.TestCase):
    def test_caption_groups(self):
        scores = np.repeat(np.eye(10), 5, axis=1)
        scores[1, 0] = 2
        hits = recall_hits(scores)
        self.assertAlmostEqual(hits["t2i_r1"][0], 0.8)
        self.assertAlmostEqual(hits["i2t_r1"].mean(), 0.9)
        self.assertEqual(hits["i2t_r5"].mean(), 1)
        self.assertEqual(hits["t2i_r5"].mean(), 1)
        with self.assertRaises(ValueError):
            recall_hits(scores[:, :-1])

    def test_rerank_is_limited_to_candidates(self):
        reference = np.repeat(np.eye(10), 5, axis=1)
        scores = reference.copy()
        scores[1:3, 0] = 2
        self.assertEqual(shortlist_r1(scores, reference, 2), 98)
        self.assertEqual(shortlist_r1(scores, reference, 3), 100)

    def test_paired_difference(self):
        observed = np.array([0.6, 1, 0.8])
        stats = paired_stats(observed, observed)
        self.assertEqual(stats["recall_pct"], 80)
        self.assertEqual(stats["paired_95pct_pp"], [0, 0])

    def test_bias_uses_top_neighbors_per_block(self):
        images = np.eye(3)
        bank = np.vstack([images, images[1]])
        bias = query_bank_bias(images, bank, neighbors=2, block_size=2)
        np.testing.assert_allclose(bias, [0.125, 0.25, 0.125])
        with self.assertRaises(ValueError):
            query_bank_bias(images, bank, neighbors=5)

    def test_refine_deduplicates_and_preserves_confident_winner(self):
        ids = np.array([[8, 2], [4, 3], [3, 4]])
        scores = np.array([[0.7, 0.1], [0.5, 0.49], [0.4, 0.4]])
        text = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)

        def encode(requested):
            np.testing.assert_array_equal(requested, [3, 4])
            return np.eye(2)

        top = refine_top1(text, ids, scores, encode, bank=np.tile(np.eye(2), (5, 1)))
        np.testing.assert_array_equal(top, [8, 3, 4])
        direct = refine_top1(text, ids, scores, self.fail, margin=0)
        np.testing.assert_array_equal(direct, ids[:, 0])
        with self.assertRaises(ValueError):
            refine_top1(text, ids, scores[:, ::-1], self.fail)
