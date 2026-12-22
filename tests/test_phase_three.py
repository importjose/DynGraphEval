import unittest

import numpy as np

from scripts.phase_three import events


class PhaseThreeTests(unittest.TestCase):
    def test_strict_history_and_pretest_disagree(self):
        rows = list(events([0]*6, [1, 2, 3, 1, 3, 3], np.array([1, 2, 3, 3, 4, 5]), 2))
        # Simultaneous target 1 is blocked. Only 2 competes with 3.
        self.assertEqual(rows[0], (0, False, False, 1, .5, .5, .5))
        self.assertEqual(rows[1], (0, True, True, 1, .5, 2/3, 2/3))
        self.assertEqual(rows[2][1:4], (True, False, 2))
        self.assertAlmostEqual(rows[2][4], 2/3)
        self.assertEqual(rows[3][4], 1)

    def test_no_eligible_alternative(self):
        row, = events([1, 1], [8, 8], np.array([1, 2]), 1)
        self.assertEqual(row[:4], (1, True, True, 0))
        self.assertTrue(np.isnan(row[4:]).all())
