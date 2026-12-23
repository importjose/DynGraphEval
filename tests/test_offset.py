import unittest
import numpy as np
from scripts.offset_study import curve, choose, GRID


class OffsetTest(unittest.TestCase):
    def test_same_rank_and_opposite_ties(self):
        margins=np.array([[0.,1.,-1.,1.,0.,0.,0.,0.,0.]])
        new=curve(margins,False)
        old=curve(margins,True)
        self.assertAlmostEqual(new[0],1/5)
        self.assertAlmostEqual(old[0],1/5)
        np.testing.assert_allclose(new[1:],1/2.5)
        np.testing.assert_allclose(old[1:],1/7.5)

    def test_explicit_group_adjustment(self):
        scores=np.random.default_rng(3).normal(size=(20,10))
        for repeat in (False,True):
            observed=curve(scores[:,:1]-scores[:,1:],repeat)
            known=np.array([repeat]*5+[not repeat]*5)
            for step,d in enumerate(GRID):
                perturbed=scores-d*known
                expected=np.mean(1/(1+(perturbed[:,1:]>perturbed[:,:1]).sum(1)))
                self.assertAlmostEqual(observed[step],expected)

    def test_selection(self):
        gains=np.array([.2,.3,.3,.4])
        ret=np.array([.7,.699,.697,.68])
        self.assertEqual(choose(gains,ret),1)
