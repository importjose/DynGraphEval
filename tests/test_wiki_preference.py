import unittest
import numpy as np
from scripts.wiki_preference import match, preference, shifts


class TestPreference(unittest.TestCase):
    def test_two_calipers_and_nearest(self):
        count = np.array([10, 100, 10, 12, 11, 30])
        age = np.array([10, 100, 20, 10, 10, 10])
        found = match(count, age, np.array([0, 1]), np.array([2, 3, 4, 5]), 1.25)
        np.testing.assert_array_equal(found, [4, -1])

    def test_tie(self):
        np.testing.assert_array_equal(
            preference(np.array([-2.0, 0.0, 1.0])), [0, 0.5, 1]
        )

    def test_held_editor_cannot_affect_own_offset(self):
        editors = np.repeat(np.arange(10), 2)
        gaps = np.arange(20.0)
        target = np.full(20, 0.5)
        first = shifts(gaps, target, editors)
        gaps[:2] = 100
        target[:2] = 1
        second = shifts(gaps, target, editors)
        np.testing.assert_array_equal(first[:2], second[:2])
