import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch


class ReviewSubmission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "hpc/slurm").mkdir(parents=True)
        (self.root / ".venv/bin").mkdir(parents=True)
        shutil.copy("hpc/slurm/submit_review.sh", self.root / "hpc/slurm")
        (self.root / "hpc/prefetch.sh").write_text("exit 0")
        cache = self.root / "datasets/tgbl_review"
        cache.mkdir(parents=True)
        for suffix in ("edgelist_v2.csv", "val_ns_v2.pkl", "test_ns_v2.pkl"):
            (cache / ("tgbl-review_" + suffix)).write_text("fixture")
        for command, body in {
            ".venv/bin/python": "exit 0",
            "git": "echo revision",
            "scontrol": 'echo AllowGroups=${GROUP_CHECK:-ALL}',
            "sinfo": 'echo "${GPU_CHECK:-gpu:a100:4}"',
            "sbatch": '''[[ -z "$SBATCH_DEPENDENCY$SBATCH_WAIT" ]] || exit 2
            echo "$@" >> calls
            if [[ $1 == --test-only ]]; then exit "${CHECK_EXIT:-0}"; fi
            count=$(wc -l < calls)
            if [[ $count -eq "${FAIL:-0}" ]]; then exit 1; fi
            echo "$((100 + count));athene"''',
        }.items():
            file = self.root / command
            file.write_text("#!/bin/bash\n" + body)
            file.chmod(0o755)

    def submit(self, *cells, **env):
        return subprocess.run(["bash", "hpc/slurm/submit_review.sh", *cells], cwd=self.root,
                              capture_output=True, text=True, env=dict(
                                  PATH=f"{self.root}:/usr/bin:/bin", DATA_DIR=str(self.root),
                                  REVIEW_ACCOUNT="test", **env))

    def test_selective_retry(self):
        for cells in [("A0", "A0"), ("A3",)]:
            self.assertNotEqual(self.submit(*cells).returncode, 0)
        result = self.submit("A0", "B0")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = next(self.root.rglob("jobs.tsv")).read_text().splitlines()
        self.assertEqual([row.split()[:2] for row in rows[1:]], [["A", "0"], ["B", "0"]])

    def test_grid(self):
        result = self.submit(SBATCH_DEPENDENCY="afterany:10", SBATCH_WAIT="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertTrue(calls[0].startswith("--test-only"))
        self.assertEqual(len(calls), 13)
        for i, call in enumerate(calls[1:]):
            self.assertIn(f"review_job.sh {'ABCD'[i%4]} {i//4} ", call)
            for option in ("--account=test", "--gres=gpu:a100:1", "--partition=longq7-eng",
                           "--time=24:00:00", "--parsable"):
                self.assertIn(option, call)
            for option in ("dependency", "--hold", "--wait", "--array", "--test-only"):
                self.assertNotIn(option, call)
        rows = next(self.root.rglob("jobs.tsv")).read_text().splitlines()
        self.assertEqual(len(rows), 13)
        self.assertIn("tgat_no_enc/seed2/113", rows[-1])

    def test_production_job(self):
        job = Path("hpc/slurm/review_job.sh").resolve()
        (self.root / "hpc/slurm/_common.sh").write_text("""
JOB_ID=$SLURM_JOB_ID
PYTHON=true
RUN_MANIFEST=""
hpc_train() { echo "train $1 $TGAT_RECENT_INDEX ${TGAT_PROFILE:-off} $EPOCHS $TGAT_VALIDATION"; }
hpc_eval() { echo "test $1 $TGAT_RECENT_INDEX"; }
""")
        for i, condition in enumerate("ABCD"):
            model = "tgat_no_enc" if i % 2 else "tgat"
            result = subprocess.run(
                ["bash", str(job), condition, "2", str(self.root), "a100", "revision"],
                env=dict(PATH=f"{self.root}:/usr/bin:/bin", SLURM_SUBMIT_DIR=str(self.root),
                         SLURM_JOB_ID=str(900+i), SLURM_JOB_PARTITION="longq7-eng",
                         TGAT_PROFILE="1", TGAT_RECENT_INDEX="0"),
                text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"train {model} 1 off 50 stratified5", result.stdout)
            self.assertIn(f"test {model} 1", result.stdout)

    def test_preflight(self):
        for env in (dict(GROUP_CHECK="denied"), dict(GPU_CHECK="gpu:v100:1"), dict(CHECK_EXIT="1")):
            self.assertNotEqual(self.submit(**env).returncode, 0)
        self.assertEqual(len((self.root / "calls").read_text().splitlines()), 1)

    def test_partial(self):
        self.assertNotEqual(self.submit(FAIL="4").returncode, 0)
        self.assertEqual(len(next(self.root.rglob("jobs.tsv")).read_text().splitlines()), 3)


class ReviewTracking(unittest.TestCase):
    def test_roundtrip(self):
        from scripts.review_tracking import EXPERIMENT, MlflowClient, export, sync
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "runs/tgbl-review/tgat/seed1/123"
            run.mkdir(parents=True)
            source = MlflowClient(tracking_uri=f"sqlite:///{run}/mlflow.db")
            uid = source.create_run("0", tags={"attempt": "123"}).info.run_id
            source.log_param(uid, "seed", 1)
            source.log_metric(uid, "val_mrr", .3, step=2)
            (run / "mlflow_run_id").write_text(uid)
            from scripts.review_snapshot import snapshot
            from scripts.review_tracking import publish
            uri = f"sqlite:///{root}/target.db"
            target = MlflowClient(tracking_uri=uri)
            (run / "status").write_text("train")
            def poll():
                result = subprocess.run(
                    [os.sys.executable, "-", str(root)], text=True, check=True,
                    input=Path("scripts/review_snapshot.py").read_text(), capture_output=True)
                publish(target, json.loads(result.stdout))
            poll()
            poll()
            eid = target.get_experiment_by_name(EXPERIMENT).experiment_id
            active = target.search_runs([eid])[0]
            self.assertEqual(active.info.status, "RUNNING")
            source.log_metric(uid, "val_mrr", .5, step=3)
            source.set_terminated(uid)
            (run / "status").write_text("test")
            poll()
            self.assertEqual(target.get_run(active.info.run_id).info.status, "RUNNING")
            self.assertEqual(target.get_run(active.info.run_id).data.tags["phase"], "test")
            (run / "checkpoint.pkl").write_bytes(b"model")
            cohort = {"mrr": .5, "return": {"mrr": .3}, "explore": {"mrr": .6}}
            data = dict(dataset="tgbl-review", actual_seed=1, n_test=728919,
                        dataset_identity=dict(product_offset=352637), test_device="cuda:0",
                        per_event_artifact=dict(n_records=1457838), tgat_scoring="joint",
                        checkpoint_sha256=hashlib.sha256(b"model").hexdigest(),
                        standard_mrr=.1, standard_mrr_return=.2, standard_mrr_explore=.1,
                        recency_online=cohort, recency_frozen=cohort)
            (run / "metrics.json").write_text(json.dumps(data))
            export(run)
            self.assertIsNotNone(snapshot(root, run)["end"])
            poll()
            with patch.dict(os.environ, MLFLOW_TRACKING_URI=uri):
                sync(root / "review-exports")
                sync(root / "review-exports")
            target = MlflowClient(tracking_uri=uri)
            runs = target.search_runs([target.get_experiment_by_name(EXPERIMENT).experiment_id])
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].data.metrics["test_online_mrr"], .5)
            self.assertEqual(runs[0].info.status, "FINISHED")
            self.assertEqual(runs[0].data.tags["phase"], "complete")
            self.assertEqual(runs[0].info.run_id, active.info.run_id)
            self.assertCountEqual([m.step for m in target.get_metric_history(active.info.run_id, "val_mrr")], [2, 3])
