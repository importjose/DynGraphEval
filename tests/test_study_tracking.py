import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock

from scripts.study_tracking import log_scores


class StudyTrackingTest(unittest.TestCase):
    def test_study_grid_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "hpc/slurm").mkdir(parents=True)
            (root / "src/TGB_TPNet").mkdir(parents=True)
            shutil.copy(Path(__file__).resolve().parents[1] / "scripts/local_tgat_full.sh", root / "scripts")
            (root / "hpc/slurm/_common.sh").write_text("""
REPO_DIR="$PWD"
RUN_DIR="$PWD"
DATASETS_DIR="$PWD"
PYTHON=true
hpc_train() { echo "$1 $TGAT_NEGATIVE_POLICY $SEED $TGAT_STUDY_CONDITION $TGAT_VALIDATION"; }
hpc_eval() { [[ "$1" == "$model" ]]; rmdir "$JOB_REPO_DIR"; }
""")
            for name, model, policy in (("A", "tgat", "nonhistorical"),
                                        ("B", "tgat_no_enc", "nonhistorical"),
                                        ("C", "tgat", "historical"),
                                        ("D", "tgat_no_enc", "historical")):
                for seed in ("0", "1", "2"):
                    out = subprocess.check_output(
                        ["bash", "scripts/local_tgat_full.sh", "--tracked", name, seed],
                        cwd=tmp, text=True, env=dict(os.environ, TGAT_VALIDATION="stratified5"))
                    self.assertIn(f"{model} {policy} {seed} {name} stratified5", out)

    def test_strict_scores_and_counts(self):
        client = MagicMock()
        rows = {k: {"recency_mrr": v, "n_eligible": 2}
                for k, v in (("explore", .25), ("return", .8), ("all", .5))}
        log_scores(client, "id", {"standard_mrr": .4, "online": rows, "frozen": rows,
                                  "checkpoint_sha256": "hash"})
        client.log_metric.assert_any_call("id", "test_online_explore_mrr", .25)
        client.log_metric.assert_any_call("id", "test_online_return_eligible", 2.)
        client.set_tag.assert_any_call("id", "full_test", "verified")
