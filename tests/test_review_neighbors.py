import unittest

import numpy as np

from models.tgn.tpnet_components import NeighborSampler
from src.TGB_TPNet.utils.recent_index import RecentIndex


class ReviewNeighborTests(unittest.TestCase):
    def test_exact_strict_prior(self):
        rng = np.random.default_rng(34)
        src, dst = rng.integers(1, 15, size=(2, 500))
        ts = np.sort(rng.integers(1, 12, size=len(src))).astype(float)
        edges = rng.permutation(len(ts)) + 1
        adj = [[] for _ in range(20)]
        for s, d, e, t in zip(src, dst, edges, ts):
            adj[s].append((d, e, t))
            adj[d].append((s, e, t))
        reference = NeighborSampler(adj)
        fast = RecentIndex(src, dst, edges, ts, size=len(adj))
        nodes = np.tile(np.arange(20), 14)
        times = np.repeat(np.arange(14), 20)
        for k in (1, 20, 100):
            expected = reference.get_historical_neighbors(nodes, times, k)
            actual = fast.get_historical_neighbors(nodes, times, k)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b, strict=True)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            RecentIndex([1, 2], [2, 1], [1, 2], [2, 1])
        fast = RecentIndex([1], [2], [1], [1])
        with self.assertRaises(IndexError):
            fast.get_historical_neighbors([3], [1])
        with self.assertRaises(ValueError):
            fast.get_historical_neighbors([1], [])
