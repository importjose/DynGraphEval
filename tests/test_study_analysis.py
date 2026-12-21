import unittest
import numpy as np
import pandas as pd

from scripts.study_analysis import analyze, contrasts, source_bootstrap, GAPS


class StudyAnalysisTests(unittest.TestCase):
    def test_paired_interaction(self):
        v = np.array([[.4, .5, .3], [.3, .4, .2], [.6, .7, .4], [.3, .5, .4]])
        results = contrasts(v)
        np.testing.assert_allclose(results["interaction"], [.2, .1, -.1])
        np.testing.assert_allclose(results["interaction"], results["C-A"] - results["D-B"])

    def test_same_event_comparison_and_bootstrap(self):
        info = pd.DataFrame(dict(src=[1, 1, 1, 1, 2], online=[True]*4+[False],
                                 frozen=[True]*4+[False], online_count=[1]*5,
                                 frozen_count=[1]*5, strict_online_stratum=["explore"]*5,
                                 source_gap_category=GAPS))
        standard = np.ones((4, 3, 5))
        standard[0, :, -1] = .25
        recency = standard.copy()
        recency[:, :, -1] = np.nan
        recency[0, :, :4] = .5
        scores = dict(standard=standard, online=recency, frozen=recency)
        cells, effects = analyze(info, scores)
        a = cells.query("protocol=='online' and novelty=='explore' and gap=='all' and cell=='A'").iloc[0]
        self.assertEqual((a.eligible, a.total, a.matched_standard), (4, 5, 1))
        intervals = source_bootstrap(info, scores, repetitions=10)
        self.assertEqual(intervals.iloc[0].low, .5)
        self.assertEqual(intervals.iloc[-1].estimate, 0)
