import unittest
import numpy as np
from scripts.wiki_swap import draw, metrics


class SwapTest(unittest.TestCase):
    def test_shared_and_replacements(self):
        for repeat in (False, True):
            args = (np.arange(9),np.arange(9,14),repeat,13,1)
            a = draw(*args)
            np.testing.assert_array_equal(a,draw(*args))
            self.assertEqual(set(a[:9]),set(range(9)))
            self.assertEqual(set(a[9:]),set(range(9,14)))

    def test_midrank_and_shortcut(self):
        p = np.zeros((3,3,20,14))
        p[0,...,0] = 1
        p[1,...,9] = 2
        for repeat in (False,True):
            m = metrics(p,repeat)
            np.testing.assert_allclose(m["gap_same"],1-2/3)
            np.testing.assert_allclose(m["gap_mixed"],.5-2/3)
            np.testing.assert_allclose(m["change"],-.5)
            np.testing.assert_allclose(m["A_new_first"],1/(1.5+5*repeat))
