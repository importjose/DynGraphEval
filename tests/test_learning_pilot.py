"""Tiny controlled examples for the dissertation's ranking contrasts."""
import unittest

import numpy as np

from scripts.learning_pilot import summarize
from scripts.wiki_candidates import compare, rr


class LearningPilotTests(unittest.TestCase):
    def test_equal_editor_weight_and_interaction(self):
        cells = np.full((4, 3, 3), .5)
        cells[0, :, :2] += .3
        cells[2, :, 2] += .1
        result = {(r["weight"], r["contrast"]): r
                  for r in summarize(cells, np.array([1, 1, 2]), "return", "within")}
        self.assertAlmostEqual(result["event", "interaction"]["mean"], (.1 - .6) / 3)
        self.assertAlmostEqual(result["source", "interaction"]["mean"], -.1)
        self.assertAlmostEqual(result["source", "A-B"]["mean"], .15)
        self.assertAlmostEqual(result["source", "C-D"]["seed1"], .05)

    def test_group_shift_changes_mixed_rank_only(self):
        # The answer and its two unfamiliar rivals share the same offset.
        def ranks(offset):
            same = compare(1 + offset, np.array([1, 2]) + offset)
            other = compare(1 + offset, np.array([3, 4]))
            return rr(same), rr(np.r_[same, other])

        self.assertEqual(ranks(0)[0], ranks(10)[0])
        self.assertGreater(ranks(10)[1], ranks(0)[1])
