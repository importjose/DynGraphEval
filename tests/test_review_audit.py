import unittest
import numpy as np

from scripts.review_audit import audit, report


def run(rows):
    src, dst, ts, split = np.asarray(rows).T
    return audit(src, dst, ts, tuple(split == k for k in range(3)))


class ReviewAuditTest(unittest.TestCase):
    def test_block_all_current_products_and_keep_equal_times_strict(self):
        rows = [(1, 10, 0, 0), (2, 20, 0, 0), (1, 10, 1, 0), (1, 30, 1, 0),
                (2, 30, 2, 0), (1, 40, 3, 1), (1, 10, 4, 2), (1, 30, 4, 2),
                (1, 50, 4, 2), (1, 50, 4, 2)]
        s, _, counts = run(rows)
        self.assertEqual(s["train_retained"], 1)
        self.assertEqual(s["test"]["explore"], 2)
        self.assertEqual(counts.negatives.tolist(), [1])
        self.assertEqual(counts.events.tolist(), [2])
        self.assertEqual(s, run(rows[:6]+rows[6:][::-1])[0])

    def test_online_and_frozen_diverge_for_new_user(self):
        s, g, _ = run([(1, 10, 0, 0), (2, 11, 86400, 1),
                       (3, 10, 172800, 2), (3, 11, 259200, 2)])
        self.assertEqual(s["online_explore_events"], 1)
        self.assertEqual(s["frozen_explore_events"], 0)
        self.assertEqual(s["training_batches"]["empty_loss"], 1)
        self.assertIn("Sub-day", report(s, g))
        self.assertEqual(s["shared_counts"], [])

    def test_no_eligible_events(self):
        s, gaps, counts = run([(1, 10, 0, 0), (2, 11, 1, 1), (3, 12, 2, 2)])
        self.assertTrue(counts.empty)
        self.assertIn("Insufficient events", report(s, gaps))

    def test_reject_split_leakage_and_reversed_time(self):
        for times in ((0, 1, 1), (0, 2, 1)):
            with self.assertRaises(ValueError):
                run([(1, i, t, i) for i, t in enumerate(times)])
