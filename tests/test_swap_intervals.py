import unittest
import numpy as np
from scripts.swap_intervals import bootstrap


class PairedIntervals(unittest.TestCase):
    def test_source_aggregation_matches_event_replay(self):
        from scripts.review_paired import summarize
        cells = np.random.default_rng(12).normal(size=(2,3,6))
        users = np.array([1,2,2,3,3,3])
        totals = np.stack([cells[:,:,users==i].sum(-1) for i in (1,2,3)])
        for raw,grouped in zip(summarize(users,cells),bootstrap(np.array([1,2,3]),totals)):
            self.assertEqual(raw[0],grouped[0])
            for a,b in zip(raw[1:],grouped[1:]):
                np.testing.assert_allclose(a,b,atol=1e-12)
