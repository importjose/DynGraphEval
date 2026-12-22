import unittest

import numpy as np
import pandas as pd

from scripts.phase_one import crossed, standardize


class WeightingTests(unittest.TestCase):
    def test_outcome_shares_preserve_original_editor_denominator(self):
        x = pd.DataFrame(dict(src=[1, 1, 1, 2], repeat=[True, True, False, False],
                              A=[1, 1, .5, .5], C=[.5, .5, 1, 1], recency=[1, 1, .5, 1]))
        cells = pd.DataFrame(standardize(x))
        np.testing.assert_allclose(cells.mass, [.5, 2/3, .5, 1/3])
        self.assertAlmostEqual(cells.recency.iloc[1], .875)
        table = pd.DataFrame(crossed(x, repetitions=0))
        np.testing.assert_allclose(table.CA, [0, 1/6, 0, 1/6], atol=1e-12)
        np.testing.assert_allclose(table.recency, [.875, 5/6, .9375, 11/12])
