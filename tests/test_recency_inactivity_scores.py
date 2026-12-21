import unittest

from scripts.analyze_recency_inactivity_scores import analyze, validate_join


def row(policy, event, src, dst, ts, rank, eligible=True):
    candidates = [20, 21] if eligible else []
    return {
        "history_policy": policy,
        "event_index": event,
        "src": src,
        "dst": dst,
        "timestamp": ts,
        "eligible": eligible,
        "exclusion_reason": None if eligible else "no_prior_source_history",
        "candidate_count": len(candidates),
        "candidate_ids": candidates,
        "candidate_sha256": "same" if eligible else "empty",
        "rank": rank if eligible else None,
        "reciprocal_rank": 1 / rank if eligible else None,
        "standard_rank": rank,
        "standard_reciprocal_rank": 1 / rank,
    }


class InactivityScoreTests(unittest.TestCase):
    def setUp(self):
        self.annotations = {
            0: {"src": 1, "dst": 10, "timestamp": 5.0, "source_gap_category": "under_1h", "strict_online_stratum": "explore"},
            1: {"src": 2, "dst": 11, "timestamp": 6.0, "source_gap_category": "1h_to_1d", "strict_online_stratum": "return"},
        }
        self.original = {}
        self.zero = {}
        for policy in ("frozen", "online"):
            self.original[(policy, 0)] = row(policy, 0, 1, 10, 5.0, 1)
            self.original[(policy, 1)] = row(policy, 1, 2, 11, 6.0, 2)
            self.zero[(policy, 0)] = row(policy, 0, 1, 10, 5.0, 2)
            self.zero[(policy, 1)] = row(policy, 1, 2, 11, 6.0, 2)

    def test_analysis_reports_cells_and_paired_difference(self):
        result = analyze(self.annotations, {"original": self.original, "zero": self.zero})
        cell = result["models"]["original"]["online"]["cells"]["under_1h|explore"]
        self.assertEqual(cell["n_eligible"], 1)
        self.assertEqual(cell["recency_mrr"], 1.0)
        self.assertEqual(result["models"]["original"]["online"]["by_novelty"]["explore"]["n_total"], 1)
        paired = result["paired"]["online"]["cells"]["under_1h|explore"]
        self.assertEqual(paired["mrr_difference_first_minus_second"], 0.5)
        self.assertEqual(paired["hits_at_1_difference_first_minus_second"], 1.0)

    def test_candidate_mismatch_fails(self):
        self.zero[("online", 0)]["candidate_ids"] = [99]
        with self.assertRaises(ValueError):
            validate_join(self.annotations, {"original": self.original, "zero": self.zero})

    def test_identity_mismatch_fails(self):
        self.zero[("online", 0)]["timestamp"] = 7.0
        with self.assertRaises(ValueError):
            validate_join(self.annotations, {"original": self.original, "zero": self.zero})


if __name__ == "__main__":
    unittest.main()
