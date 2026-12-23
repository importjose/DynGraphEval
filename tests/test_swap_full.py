import unittest
import numpy as np
from scripts.swap_full import choices, candidates
from scripts.wiki_swap import draw


class FullSwap(unittest.TestCase):
    def test_both_outcomes_match_naive_sampling(self):
        old = np.arange(21, 10, -1)
        visible = np.arange(1, 37)
        excluded = np.r_[0,1,4,10:21,35]
        new = np.delete(visible, excluded)
        for repeat in (False,True):
            same,other = (old,new) if repeat else (new,old)
            expected = np.stack([draw(same,other,repeat,99,k) for k in range(20)])
            np.testing.assert_array_equal(choices(old,visible,excluded,repeat,99),expected)

    def test_cut_through_timestamp(self):
        src = np.r_[np.ones(12,int),np.zeros(20,int),1,1,1]
        dst = np.r_[1:33,3,15,15]
        ts = np.r_[0:32,32,32,33]
        data = (src,dst,ts)
        full = list(candidates(data,3,range(3)))
        self.assertEqual([x[1] for x in full],[True,False,True])
        for i,row in enumerate(full):
            part, = candidates(data,3,range(i,i+1))
            np.testing.assert_array_equal(row[3],part[3])
            if i<2:
                self.assertFalse(np.isin(row[3],[3,15]).any())
