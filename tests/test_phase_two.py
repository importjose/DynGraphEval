import unittest

import numpy as np

from scripts.phase_two import histories, layout, rank_metrics


class PhaseTwoTests(unittest.TestCase):
    def test_no_current_or_future_feature_leak(self):
        u = np.ones(4, int)
        t = np.array([1, 2, 2, 3])
        rows = list(histories(u, [4, 7, 7, 7], t))
        self.assertEqual([r[-1] for r in rows], [False, False, False, True])
        self.assertEqual(rows[1], rows[2])
        changed = list(histories(u, [4, 4, 9, 10], t))
        self.assertEqual([r[:-1] for r in rows[:3]], [r[:-1] for r in changed[:3]])

    def test_return_and_discovery(self):
        pos = np.tile(np.arange(9), (2, 20, 1))
        pool = np.array([[0, 1, 2, 3, -1], [4, 5, 6, 7, 8]])
        repeat = np.array([True, False])
        slots, old = layout(pos, repeat, pool, np.random.default_rng(1))
        self.assertTrue((old.sum(-1) == 5).all())
        self.assertTrue(((slots == -1).sum(-1) == 1).all())
        with self.assertRaises(ValueError):
            layout(pos, ~repeat, pool, np.random.default_rng(1))

    def test_midrank_and_hits(self):
        # First draw wins outright. Second has two better pages and one tie.
        p = np.array([[[0, 0, 0, 0], [2, 1, 2, 0]]])
        np.testing.assert_allclose(rank_metrics(p), [[(1 + 1/3.5)/2, .5, .5]])
        np.testing.assert_allclose(rank_metrics(p), rank_metrics(p[..., ::-1]))
