import unittest

import numpy as np

from scripts.analyze_recency_inactivity import (
    annotate_stream,
    gap_category,
    timestamp_group_batches,
)


class RecencyInactivityTests(unittest.TestCase):
    def test_gap_boundaries(self):
        self.assertEqual(gap_category(None), "no_source_history")
        self.assertEqual(gap_category(1), "under_1h")
        self.assertEqual(gap_category(3599), "under_1h")
        self.assertEqual(gap_category(3600), "1h_to_1d")
        self.assertEqual(gap_category(86399), "1h_to_1d")
        self.assertEqual(gap_category(86400), "1d_to_1w")
        self.assertEqual(gap_category(604799), "1d_to_1w")
        self.assertEqual(gap_category(604800), "1w_plus")
        with self.assertRaises(ValueError):
            gap_category(0)

    def test_timestamp_batches_never_split_equal_times(self):
        times = np.array([0, 0, 1, 2, 2, 2, 3], dtype=float)
        self.assertEqual(timestamp_group_batches(times, target=3), [(0, 3), (3, 6), (6, 7)])

    def test_strict_pools_shared_mask_and_same_time_exclusion(self):
        src = np.array([1, 2, 1, 1, 1])
        dst = np.array([10, 11, 12, 10, 13])
        times = np.array([1, 2, 3, 4, 4], dtype=float)
        splits = np.array(["train"] * 5)

        rows, summary = annotate_stream(src, dst, times, splits, batch_target=2)

        self.assertEqual(summary["train_loss"], {
            "both_empty": 1,
            "historical_empty": 1,
            "eligible": 3,
        })
        self.assertFalse(rows[0]["training_loss_eligible"])
        self.assertFalse(rows[1]["training_loss_eligible"])
        self.assertTrue(rows[2]["training_loss_eligible"])
        self.assertEqual(rows[2]["historical_pool_size"], 1)
        self.assertEqual(rows[2]["nonhistorical_pool_size"], 1)

        # Both t=4 events see the same strict-past state. Neither sees the other.
        for row in rows[3:5]:
            self.assertEqual(row["same_timestamp_group_size"], 2)
            self.assertEqual(row["historical_pool_size"], 1)  # {12}; current 10 excluded
            self.assertEqual(row["nonhistorical_pool_size"], 1)  # {11}; current 13 excluded
            self.assertTrue(row["training_loss_eligible"])
        self.assertEqual(rows[3]["strict_online_stratum"], "return")
        self.assertEqual(rows[4]["strict_online_stratum"], "explore")

        self.assertEqual(summary["canonical_train_batches"]["count"], 2)
        self.assertEqual(summary["canonical_train_batches"]["zero_eligible_count"], 1)
        self.assertEqual(summary["canonical_train_batches"]["min_eligible"], 0)
        self.assertEqual(summary["canonical_train_batches"]["max_eligible"], 3)
        self.assertEqual(summary["eligible_train_support"]["by_novelty"]["explore"]["events"], 2)
        self.assertEqual(summary["eligible_train_support"]["by_novelty"]["return"]["events"], 1)
        self.assertEqual(
            summary["eligible_train_support"]["by_gap_and_novelty"]["under_1h|explore"]["events"],
            2,
        )

    def test_split_indices_are_split_local_and_history_crosses_splits(self):
        rows, _ = annotate_stream(
            src=[1, 1, 1],
            dst=[10, 11, 10],
            times=[1, 2, 3],
            splits=["train", "val", "test"],
        )
        self.assertEqual([r["split_event_index"] for r in rows], [0, 0, 0])
        self.assertEqual(rows[1]["source_gap_seconds"], 1)
        self.assertEqual(rows[2]["strict_online_stratum"], "return")
        self.assertFalse(rows[1]["training_loss_eligible"])
        self.assertFalse(rows[2]["training_loss_eligible"])

    def test_invalid_streams_fail(self):
        with self.assertRaises(ValueError):
            annotate_stream([1, 1], [2, 3], [2, 1], ["train", "train"])
        with self.assertRaises(ValueError):
            annotate_stream([1], [2], [1], ["bad"])


if __name__ == "__main__":
    unittest.main()
