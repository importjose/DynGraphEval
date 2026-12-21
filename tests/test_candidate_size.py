import unittest
import numpy as np
import pandas as pd

from scripts.candidate_size import BANDS, candidate_analysis, weights


class CandidateTest(unittest.TestCase):
    def test_eligibility_uses_distinct_editors_in_every_band(self):
        index = pd.MultiIndex.from_product([[1, 2, 3], BANDS])
        support = pd.DataFrame(dict(events=30, editors=15), index=index)
        support.loc[(2, BANDS[-1]), "editors"] = 9
        support = support.drop((3, BANDS[0]))
        target = weights(support)
        np.testing.assert_allclose(target.equal, [1, 0, 0])
        np.testing.assert_allclose(target.overlap, [.5, .5, 0])

    def test_exact_adjustment_removes_pure_count_effect(self):
        rows = [(g, n, i) for j, g in enumerate(BANDS) for n in (1,2)
                for i in range(20 if j == 0 and n == 1 else 40)]
        info = pd.DataFrame(rows, columns=["source_gap_category", "online_count", "src"])
        info["online"] = True
        info["strict_online_stratum"] = "explore"
        scores = np.full((4,3,len(info)), .2)
        scores[2] += .2*info.online_count.to_numpy()
        _, _, results = candidate_analysis(info, {"online": scores}, repeats=100)
        delta = results.query("metric=='interaction' and gap=='week_minus_under_hour'").set_index("method")
        self.assertLess(delta.loc["raw","mean"], 0)
        np.testing.assert_allclose(delta.loc["equal", ["mean","low","high"]].to_numpy(float), 0, atol=1e-12)
