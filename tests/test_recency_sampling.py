"""CPU-only contracts for the paired TGAT negative schedules."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.analyze_recency_inactivity import annotate_stream

# Avoid models/__init__.py, which eagerly loads the GPU training dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
try:
    from recency_sampling import build_schedule
finally:
    sys.path.pop(0)


POLICIES = ("historical", "nonhistorical")


def mixed_stream():
    rng = np.random.default_rng(119)
    # Sparse IDs, ties, duplicate rows, new destinations, and saturated histories.
    return rng.integers(1, 8, 480), 101 + 7 * rng.integers(0, 29, 480), np.arange(480) // 4


class RecencySamplingTests(unittest.TestCase):
    def test_excluded_rows_update_history_and_all_simultaneous_positives_are_forbidden(self):
        # At t=2 source 1 has visited {10, 20}, and {30, 40} are globally
        # available. Both 20 and 30 are positives, leaving only 10 and 40.
        # Destination 50 is simultaneous for another source, 60 is future.
        src = [1, 1, 2, 2, 4, 1, 1, 1, 3]
        dst = [10, 20, 30, 40, 50, 20, 30, 30, 60]
        ts = [1, 1, 1, 1, 2, 2, 2, 2, 3]
        for policy, expected in zip(POLICIES, (10, 40)):
            schedule = build_schedule(src, dst, ts, policy, 1)
            np.testing.assert_array_equal(schedule.mask, [False] * 5 + [True] * 3 + [False])
            np.testing.assert_array_equal(schedule.negatives, [0] * 5 + [expected] * 3 + [0])

    def test_no_fallback_when_only_historical_pool_exists(self):
        for policy in POLICIES:
            schedule = build_schedule([1, 1], [10, 20], [1, 2], policy, 0)
            self.assertFalse(schedule.mask.any())
            self.assertFalse(schedule.negatives.any())

    def test_matches_phase_two_audit_and_independent_pool_oracle(self):
        src, dst, ts = mixed_stream()
        rows, audit = annotate_stream(src, dst, ts, ["train"] * len(ts))
        expected = [row["training_loss_eligible"] for row in rows]
        historical, new = [build_schedule(src, dst, ts, p, 19) for p in POLICIES]
        for schedule in (historical, new):
            self.assertEqual(schedule.mask.dtype, np.bool_)
            np.testing.assert_array_equal(schedule.mask, expected)
            np.testing.assert_array_equal(schedule.negatives != 0, expected)
            json.dumps(schedule.metadata, allow_nan=False)
            for key in ("train_loss", "train_eligible_distinct_sources"):
                self.assertEqual(schedule.metadata[key], audit[key])
            self.assertEqual(schedule.metadata["eligible"], sum(expected))
        for key in ("mask_sha256", "stream_sha256"):
            self.assertEqual(historical.metadata[key], new.metadata[key])
        self.assertNotEqual(historical.metadata["policy_sha256"], new.metadata["policy_sha256"])
        for i in np.flatnonzero(expected):
            prior = ts < ts[i]
            same_source = src == src[i]
            universe = set(dst[prior])
            history = set(dst[prior & same_source])
            positives = set(dst[(ts == ts[i]) & same_source])
            self.assertIn(historical.negatives[i], history - positives)
            self.assertIn(new.negatives[i], universe - history - positives)

    def test_paired_replay_and_prefix_invariance(self):
        stream = mixed_stream()
        prefix = tuple(x[:240] for x in stream)
        for policy in POLICIES:
            original = build_schedule(*stream, policy, 17)
            replay = build_schedule(*stream, policy, 17)
            np.testing.assert_array_equal(original.negatives, replay.negatives)
            self.assertEqual(original.metadata, replay.metadata)
            short = build_schedule(*prefix, policy, 17)
            np.testing.assert_array_equal(original.negatives[:240], short.negatives)
            changed = build_schedule(*stream, policy, 18)
            np.testing.assert_array_equal(original.mask, changed.mask)
            self.assertTrue(np.any(original.negatives != changed.negatives))

    def test_epoch_resamples_only_negatives_and_replays_exactly(self):
        stream = mixed_stream()
        for policy in POLICIES:
            first = build_schedule(*stream, policy, 0, epoch=0)
            second = build_schedule(*stream, policy, 0, epoch=1)
            replay = build_schedule(*stream, policy, 0, epoch=1)
            np.testing.assert_array_equal(first.mask, second.mask)
            np.testing.assert_array_equal(second.negatives, replay.negatives)
            self.assertTrue(np.any(first.negatives != second.negatives))
            self.assertEqual(second.metadata, replay.metadata)
            self.assertEqual(second.metadata["epoch"], 1)
            self.assertNotEqual(first.metadata["schedule_sha256"], second.metadata["schedule_sha256"])

    def test_rejects_invalid_streams_and_unknown_policy(self):
        with self.assertRaises(ValueError):
            build_schedule([1, 1], [10, 20], [2, 1], "historical", 0)
        with self.assertRaises(ValueError):
            build_schedule([1], [10, 20], [1, 2], "historical", 0)
        with self.assertRaises(ValueError):
            build_schedule([1], [10], [1], "mixed", 0)
