import unittest

import numpy as np
import pandas as pd

from scripts.wiki_candidates import compare, evaluate_lists, history_rows, rr, sample
from scripts.wiki_robustness import paired_intervals, subsets, summarize


class WikiChecks(unittest.TestCase):
    def test_history_commits_whole_timestamp(self):
        src = np.array([4, 4, 4, 4, 4])
        dst = np.array([1, 1, 2, 3, 1])
        ts = np.array([1, 2, 2, 3, 4])
        history = [(i, dict(h), counts.copy(), blocked) for i, h, counts, blocked in
                   history_rows(src, dst, ts, 1, set(range(4)))]
        for i, h, counts, blocked in history[:2]:
            self.assertEqual(h, {1: 1})
            self.assertEqual(blocked, {1, 2})
            self.assertEqual(counts[2], 0)
        self.assertEqual(history[2][1], {1: 2, 2: 2})
        self.assertEqual(history[2][2][1], 2)

    def test_tie_and_random_baseline(self):
        score = compare(1, np.array([1, 0, 2]))
        self.assertEqual(rr(score), .4)
        matrix = evaluate_lists(score[None, None, :], np.array([0]), np.array([[[0, 1], [1, 2]]]))
        self.assertAlmostEqual(matrix[0, 0], (1/1.5 + 1/2)/2)
        self.assertAlmostEqual(matrix[-1, 0], (1 + 1/2 + 1/3)/3)
        with self.assertRaises(ValueError):
            evaluate_lists(score[None, None, :], np.array([0]), np.array([[[-1]]]))

    def test_reproducible_nested_draws(self):
        pool = np.arange(100)
        a = sample(pool, 32, 4, 1)
        np.testing.assert_array_equal(a, sample(pool, 32, 4, 1))
        self.assertEqual(a.shape, (20, 32))
        self.assertTrue(all(len(set(row)) == 32 for row in a))
        self.assertFalse(np.array_equal(a, sample(pool, 32, 5, 1)))

    def test_same_rows_across_mixtures(self):
        lists = dict(recent=np.array([[0, 1, 2, 3]]),
                     unfamiliar=np.array([[[4, 5, 6, 7], [7, 6, 5, 4]]]))
        for i, (name, pos) in enumerate(subsets("mixed", lists, np.array([0]), 4)):
            self.assertEqual(name, f"familiar_{25*i}")
            self.assertEqual(pos.shape, (1, 2, 4))
            for row in pos[0]:
                self.assertEqual(len(set(row)), 4)
                self.assertEqual(sum(row < 4), i)

    def test_cluster_resampling_and_pairing(self):
        # Resampling whole editors preserves the zero mean for the first editor.
        x = np.array([[1., 2.], [-1., -2.], [0., 0.]])
        np.testing.assert_array_equal(paired_intervals([0, 0, 2], x, 500), np.zeros((2, 2)))
        info = pd.DataFrame(dict(src=[0, 1, 2], strict_online_stratum=["explore"]*3))
        old = np.ones((12, 3)) * .3
        new = old.copy()
        new[6:9] += .2
        new[9:12] += .05
        rows = summarize(info, np.arange(3), {"online": new, "standard": old}, "original",
                         0, "eligible", [("online", "standard")], 200)
        primary, = [r for r in rows if r["primary"]]
        for field in ["seed0", "seed1", "seed2", "low", "mean", "high"]:
            self.assertAlmostEqual(primary[field], .15)
