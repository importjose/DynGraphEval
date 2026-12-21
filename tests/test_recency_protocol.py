"""CPU-only tests for frozen and strict online Recency histories."""
import ast
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "evaluate" / "negative_sampler.py").read_text()
TREE = ast.parse(SOURCE)
FUNCTION = next(node for node in TREE.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "_generate_recency_candidates")
NAMESPACE = {"np": np, "RECENCY_POLICIES": ("frozen", "online")}
exec(compile(ast.Module(body=[FUNCTION], type_ignores=[]), "negative_sampler.py", "exec"),
     NAMESPACE)
generate = NAMESPACE["_generate_recency_candidates"]

EVALUATOR_SOURCE = (ROOT / "evaluate" / "evaluator.py").read_text()
EVALUATOR_TREE = ast.parse(EVALUATOR_SOURCE)
COVERAGE_FUNCTION = next(node for node in EVALUATOR_TREE.body
                         if isinstance(node, ast.FunctionDef) and node.name == "_coverage")
COVERAGE_NAMESPACE = {"np": np, "K_VALUES": [10, 20, 50, 100, 500, 999]}
exec(compile(ast.Module(body=[COVERAGE_FUNCTION], type_ignores=[]),
             "evaluator.py", "exec"), COVERAGE_NAMESPACE)
coverage = COVERAGE_NAMESPACE["_coverage"]


class RecencyProtocolTest(unittest.TestCase):
    def test_frozen_uses_train_and_validation_but_not_test_prefix(self):
        history = [(1, 10, 1.0), (1, 20, 2.0)]
        evaluation = [(1, 30, 3.0), (1, 20, 3.0), (1, 40, 4.0)]
        negatives, reasons = generate(history, evaluation, 999, "frozen")
        self.assertEqual(negatives[(1, 30, 3.0)].tolist(), [10])
        self.assertEqual(negatives[(1, 20, 3.0)].tolist(), [10])
        self.assertEqual(negatives[(1, 40, 4.0)].tolist(), [20, 10])
        self.assertEqual(reasons, {})

    def test_online_adds_only_strictly_earlier_timestamp_groups(self):
        history = [(1, 10, 1.0), (1, 20, 2.0)]
        evaluation = [(1, 30, 3.0), (1, 20, 3.0), (1, 40, 4.0)]
        negatives, _ = generate(history, evaluation, 999, "online")
        # Equal-time positives 30 and 20 cannot become each other's negatives.
        self.assertEqual(negatives[(1, 30, 3.0)].tolist(), [10])
        self.assertEqual(negatives[(1, 20, 3.0)].tolist(), [10])
        # Both are visible to the strictly later event, newest and unique first.
        self.assertEqual(negatives[(1, 40, 4.0)].tolist(), [20, 30, 10])

    def test_online_can_make_a_new_source_eligible_later(self):
        evaluation = [(7, 70, 1.5), (7, 71, 2.5)]
        frozen, frozen_reasons = generate([], evaluation, 10, "frozen")
        online, online_reasons = generate([], evaluation, 10, "online")
        self.assertEqual(frozen[(7, 71, 2.5)].tolist(), [])
        self.assertEqual(online[(7, 71, 2.5)].tolist(), [70])
        self.assertEqual(frozen_reasons[(7, 71, 2.5)], "no_prior_source_history")
        self.assertNotIn((7, 71, 2.5), online_reasons)

    def test_reports_all_forbidden_and_preserves_fractional_times(self):
        history = [(1, 10, 1.1)]
        evaluation = [(1, 10, 2.2)]
        negatives, reasons = generate(history, evaluation, 10, "frozen")
        self.assertIn((1, 10, 2.2), negatives)
        self.assertEqual(reasons[(1, 10, 2.2)], "all_prior_destinations_forbidden")

    def test_coverage_reports_eligibility_reasons_and_saturation(self):
        report = coverage([0, 1, 5, 10],
                          ["no_prior_source_history", None, None, None])
        self.assertEqual(report["n_test"], 4)
        self.assertEqual(report["n_eligible"], 3)
        self.assertEqual(report["n_excluded"], 1)
        self.assertEqual(report["exclusion_reasons"], {"no_prior_source_history": 1})
        self.assertEqual(report["saturation_fraction_eligible"]["k10"], 0.666667)

    def test_rejects_unsorted_evaluation_stream(self):
        with self.assertRaisesRegex(ValueError, "sorted"):
            generate([], [(1, 2, 2.0), (1, 3, 1.0)], 10, "online")


if __name__ == "__main__":
    unittest.main()
