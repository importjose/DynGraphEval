import hashlib
import json
import os
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import submit_comment as launcher


class CommentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        cache = self.root / "datasets/tgbl_comment"
        cache.mkdir(parents=True)
        for name in ("ml_tgbl-comment.pkl", "ml_tgbl-comment_edge.pkl"):
            (cache / name).write_text("fixture")
        self.calls = []

    def launch(self, *args, fail=0, dataset="comment"):
        def execute(cmd, **kwargs):
            if cmd[0] == "git":
                return "revision"
            self.calls.append(cmd)
            if len(self.calls) == fail:
                raise subprocess.CalledProcessError(1, cmd)
            return f"{100+len(self.calls)};cluster"

        with patch.dict(os.environ, {"DATA_DIR": str(self.root)}, clear=True), \
                patch.object(sys, "argv", ["submit_comment", *args]), \
                patch.object(subprocess, "run", side_effect=execute), \
                patch.object(subprocess, "check_output", side_effect=execute), \
                patch.object(launcher, "stage"), patch.object(launcher, "require_pilot"):
            launcher.main(dataset)

    def test_plan_and_single_pilot(self):
        self.launch("full")
        self.assertFalse(self.calls)
        self.launch("pilot", "--submit")
        self.assertEqual(len(self.calls), 3)
        self.assertIn("--test-only", self.calls[1])
        self.assertEqual(self.calls[-1][-6:], ["A", "0", str(self.root), "v100", "revision", "comment-pilot"])

    def test_all_cells(self):
        self.launch("full", "--submit")
        jobs = self.calls[2:]
        self.assertEqual(["".join(c[-6:-4]) for c in jobs], list(launcher.GRID))
        self.assertTrue(all(c[-1] == "comment-full" for c in jobs))
        rows = next(self.root.rglob("jobs.tsv")).read_text().splitlines()
        self.assertEqual(len(rows), 13)
        self.assertIn("tgbl-comment/tgat_no_enc/seed2/", rows[-1])

    def test_retry_and_partial_receipt(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch("full", "C1", "B0", "--submit", fail=4)
        self.assertEqual(self.calls[-2][-6:-4], ["C", "1"])
        self.assertEqual(len(next(self.root.rglob("jobs.tsv")).read_text().splitlines()), 2)

    def test_mismatched_result(self):
        m = dict(dataset="tgbl-comment", model="tgat", training_negative_policy="historical",
                 actual_seed=1, test_device="cuda:0", tgat_scoring="joint",
                 evaluator_config=dict(actual_event_counts=dict(train=100001, validation=1000, test=1000)),
                 per_event_artifact=dict(n_records=2000, sha256=hashlib.sha256(b"{}\n"*2000).hexdigest()))
        (self.root/"metrics.json").write_text(json.dumps(m))
        (self.root/"metrics.per_event.jsonl").write_bytes(b"{}\n"*2000)
        launcher.verify(self.root, "C1", "pilot")
        for cell, mode in [("A1", "pilot"), ("C1", "full"), ("D1", "pilot")]:
            with self.assertRaises(ValueError):
                launcher.verify(self.root, cell, mode)

        (self.root/"metrics.per_event.jsonl").write_text("incomplete")
        with self.assertRaises(ValueError):
            launcher.verify(self.root, "C1", "pilot")

    def test_incomplete_pilot_blocks_grid(self):
        run = self.root / "runs/tgbl-comment/tgat/seed0/101"
        run.mkdir(parents=True)
        (run/"mode").write_text("comment-pilot")
        (run/"comment_cell").write_text("A0")
        (run/"status").write_text("FAILED train")
        with self.assertRaises(ValueError):
            launcher.require_pilot(self.root)
        (run/"status").write_text("COMPLETE")
        with patch.object(launcher, "verify") as verify:
            launcher.require_pilot(self.root)
            verify.assert_called_once_with(run, "A0", "pilot", "comment")

    def test_low_space_blocks_uci(self):
        with patch("scripts.run_space.shutil.disk_usage") as usage, patch("scripts.submit_uci.prepare"):
            usage.return_value.free = 4 * 1024**3
            with self.assertRaisesRegex(SystemExit, "Insufficient output storage"):
                self.launch("full", "--submit", dataset="uci")
            self.assertFalse(any("--parsable" in call for call in self.calls))

    @patch("scripts.run_space.shutil.disk_usage", return_value=SimpleNamespace(free=10 * 1024**3))
    def test_uci_routing(self, usage):
        with patch("scripts.submit_uci.prepare") as prepare:
            self.launch("pilot", "--submit", dataset="uci")
            self.assertIn("--mem=32G", self.calls[-1])
            self.assertEqual(self.calls[-1][-1], "uci-pilot")
            self.calls.clear()
            self.launch("full", "--submit", dataset="uci")
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(len(self.calls[2:]), 12)
            self.assertTrue(all(c[-1] == "uci-full" for c in self.calls[2:]))
            receipt, = self.root.glob("submissions/uci-full-*/jobs.tsv")
            self.assertIn("/tgbl-uci/tgat/seed0/", receipt.read_text())

    def test_comment_cannot_unlock_uci(self):
        run = self.root / "runs/tgbl-comment/tgat/seed0/101"
        run.mkdir(parents=True)
        (run/"mode").write_text("comment-pilot")
        (run/"status").write_text("COMPLETE")
        with self.assertRaisesRegex(ValueError, "No successful"):
            launcher.require_pilot(self.root, "uci")
