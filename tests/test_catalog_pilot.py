"""Check the budget math against all possible samples, including unequal costs."""
import itertools
from unittest import TestCase

import numpy as np
import pandas as pd

from scripts.catalog_budget import costs

from scripts.catalog_pilot import design, stratified


class CatalogPilotTests(TestCase):
    def test_catalog_excludes_unseen_and_simultaneous_answers(self):
        frame = pd.DataFrame(dict(ts=[0, 0, 0, 1, 1, 1, 1, 2], u=[1]*5 + [2, 3, 3],
                                  i=[1, 2, 3, 1, 2, 4, 4, 4]))
        self.assertEqual(list(costs(frame, 3)), [2, 2, 4])
        with self.assertRaises(ValueError):
            list(costs(frame, 4))

    def test_exact_randomization_error(self):
        y = np.array([0., .3, -.4, .6, .2, -.1])
        z = np.array([.2, .4, -.8, .3, .8, .1])
        cost = np.array([6, 8, 12, 14, 10, 10])
        cheap = np.array([1, 1, 3, 3, 2, 2])
        result = design(y, z, cost, cheap, .6)
        self.assertEqual(result["exact_rows"], 3)
        estimates, costs = [], []
        for sample in itertools.combinations(range(len(y)), 3):
            estimates.append(z.mean() + (y-z)[list(sample)].mean())
            costs.append(cheap.sum() + (cost-cheap)[list(sample)].sum())
        self.assertAlmostEqual(np.mean(estimates), y.mean())
        self.assertAlmostEqual(np.std(estimates), result["audit_rmse"])
        self.assertAlmostEqual(np.mean(costs)/cost.sum(), result["expected_fraction"])
        with self.assertRaises(ValueError):
            design(y, z, cost, cheap, .1)

    def test_strata_and_census(self):
        y = np.arange(9)/10
        cost = np.ones_like(y)
        result = stratified(y, cost, y < .4, .5)
        estimates = [(4*np.mean(a)+5*np.mean(b))/9
                     for a in itertools.combinations(y[:4], 2)
                     for b in itertools.combinations(y[4:], 2)]
        self.assertAlmostEqual(np.std(estimates), result["audit_rmse"])
        self.assertEqual(design(y, -y, cost, 0*cost, 1)["audit_rmse"], 0)
