import unittest

import numpy as np

from scripts.phase_three_reviews import threshold, uncertainty
from scripts.phase_three_support import support


class ScreenTests(unittest.TestCase):
    def test_within_and_combined_support(self):
        # One user knows 0..4, a second introduces 5..10.
        users = [1]*5 + [2]*6 + [1, 1, 1, 1]
        pages = list(range(11)) + [4, 5, 0, 1]
        times = [0]*11 + [1, 1, 2, 2]
        rows = list(support(users, pages, times, 11, 15))
        # Both simultaneous answers must be removed from the alternatives.
        self.assertEqual(rows[0], (True, True, True))
        self.assertEqual(rows[1], (False, True, False))
        self.assertEqual(rows[2:], [(True, True, True)]*2)

    def test_no_same_time_or_future_visibility(self):
        rows = list(support([0]*6, [1, 1, 2, 3, 4, 5], [0]*6, 0, 6))
        self.assertEqual(rows, [(False, False, False)]*6)

    def test_highest_f1_threshold(self):
        self.assertAlmostEqual(threshold([0, 1, 0, 1], [.1, .7, .2, .8]), .7)

    def test_paired_user_weighting(self):
        preds = {k: np.zeros(3) for k in ("train", "global_rate", "user_rate")}
        preds["logistic"] = np.array([1., 1., 0.])
        result = uncertainty(np.array([1, 1, 2]), np.ones(3), preds, repetitions=21)
        np.testing.assert_allclose(result.brier_difference, [-2/3]*3 + [-.5]*3)
        self.assertTrue((result.high <= 0).all())
