import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate.score_cache import ScoreCache, quick_indices
from scripts.local_job import test_command as command
from scripts.progress import Progress


class ScoringTests(unittest.TestCase):
    def test_restart_exact_keys_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.sqlite"
            cache = ScoreCache(path, {"model": "A"})
            key = cache.key(7, 8, 1.25, [10, 11])
            cache.put(key, 0.5, np.array([1, 2]))
            cache.flush()
            cache.db.close()
            restored = ScoreCache(path, {"model": "A"})
            pos, neg = restored.get(key, 2)
            self.assertEqual(pos, 0.5)
            np.testing.assert_array_equal(neg, [1, 2])
            for changed in ((7, 8, 1.25, [11, 10]), (7, 8, 1.5, [10, 11]), (1, 8, 1.25, [10, 11])):
                self.assertIsNone(restored.get(restored.key(*changed), 2))
            restored.close()
            with self.assertRaises(ValueError):
                ScoreCache(path, {"model": "B"})

    def test_complete_groups_and_deterministic_selection(self):
        times = np.repeat(np.arange(73), 3)
        indices = quick_indices(times)
        np.testing.assert_array_equal(indices, quick_indices(times))
        groups = np.unique(times[indices])
        np.testing.assert_array_equal(groups // 20, np.arange(4))
        np.testing.assert_array_equal(indices, np.flatnonzero(np.isin(times, groups)))

    def test_isolated_output_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            root = data / "runs/tgbl-wiki/tgat/seed0/local-full-A-fixture"
            root.mkdir(parents=True)
            (root / "checkpoint.pkl").write_bytes(b"weights")
            (root / "training_manifest.json").write_text(json.dumps({
                "artifacts": {"checkpoint": {"sha256": hashlib.sha256(b"weights").hexdigest()}}}))
            with self.assertRaises(ValueError):
                command(data, "test-resume", "")
            quick, qlog = command(data, "test-quick", "")
            (root / "test-scores-joint.sqlite").touch()
            full, flog = command(data, "test-resume", "")
            self.assertIn("--quick-test", quick)
            self.assertNotIn("--quick-test", full)
            self.assertNotEqual(qlog.parent, flog.parent)
            self.assertIn("--standalone", full)
            self.assertIn(str(root / "checkpoint.pkl"), full)
            (root / "checkpoint.pkl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                command(data, "test-full", "")

    def test_progress_distinguishes_passes(self):
        state = Progress()
        state.update("[1/2] Standard MRR")
        state.update("scoring:  10%|# | 1/10 [00:02<00:18, 2s/batch, mrr=0.4678]")
        self.assertIn("Standard", state.render(80))
        self.assertIn("0.4678", state.render(80))
        state.update("[Recency:online] last-999 strict-past candidates")
        self.assertEqual("Recency online", state.render(80))
