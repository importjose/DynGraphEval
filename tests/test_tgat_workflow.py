"""Check study deployment without connecting to the cluster or training."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.TGB_TPNet.utils.tgb_paths import tgb_root
from src.TGB_TPNet.utils.tgat_device import tgat_device, validation_copy

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_tgb_cache_outside_environment_and_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "real cache"
            cache.mkdir()
            link = root / "datasets"
            link.symlink_to(cache)
            package = str(root / "env" / "tgb") + "/"
            with patch.dict(sys.modules, {"tgb.linkproppred.dataset": SimpleNamespace(PROJ_DIR=package)}):
                self.assertEqual(Path(package + tgb_root(link)).resolve(), cache.resolve())

    def test_device_selection_is_explicit(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
                                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
        with patch.dict(os.environ, TGAT_DEVICE="cpu"):
            self.assertEqual(tgat_device(torch), "cpu")
            os.environ["TGAT_DEVICE"] = "mps"
            self.assertEqual(tgat_device(torch), "mps")
            os.environ["TGAT_DEVICE"] = "cuda"
            with self.assertRaises(RuntimeError):
                tgat_device(torch)
            torch.cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
            self.assertEqual(tgat_device(torch), "cuda:0")

    def test_matrix_plan_and_preflight_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "hpc/slurm/submit_tgat_study.sh"
            script.parent.mkdir(parents=True)
            shutil.copy(ROOT / script.relative_to(root), script)
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/bin/bash\necho "$@" >> checks\nexit "$CHECK"\n')
            python.chmod(0o755)
            scheduler = root / "sbatch"
            scheduler.write_text("""#!/bin/bash
set -eu
[[ "$TGAT_DEVICE" == cuda && -z "${MAX_TEST_EVENTS:-}${DYNGRAPHEVAL_MAX_TRAIN_EVENTS:-}" ]]
echo "$SEED $TGAT_NEGATIVE_POLICY $EPOCHS $DATASET ${!#}" >> submitted
""")
            scheduler.chmod(0o755)
            env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], CHECK="1",
                       TGAT_DEVICE="cpu", MAX_TEST_EVENTS="10", DYNGRAPHEVAL_MAX_TRAIN_EVENTS="5")
            log = root / "submitted"
            plan = subprocess.check_output(["bash", script, "--plan"], env=env, text=True)
            self.assertEqual(len(plan.splitlines()), 12)
            self.assertFalse((root / "checks").exists())
            cmd = ["bash", script, "--submit", "10", "11", "12", "13"]
            self.assertNotEqual(subprocess.run(cmd, env=env).returncode, 0)
            self.assertFalse(log.exists())
            subprocess.run(cmd, env=dict(env, CHECK="0"), check=True, stdout=subprocess.PIPE)
            checks = (root / "checks").read_text().splitlines()
            self.assertIn("--require-current", checks[-2])
            self.assertIn("--datasets-dir", checks[-1])
            self.assertCountEqual(log.read_text().splitlines(), [
                f"{seed} {policy} 50 tgbl-wiki hpc/slurm/train_{model}.sh"
                for seed in range(3) for policy in ("historical", "nonhistorical")
                for model in ("tgat", "tgat_no_enc")])


class LocalDeviceTests(unittest.TestCase):
    def test_validation_copy_is_independent_and_moves_plain_features(self):
        import torch
        backbone = torch.nn.Linear(3, 2)
        backbone.node_raw_features = torch.ones(2, 3)
        backbone.edge_raw_features = torch.ones(3, 2)
        backbone.neighbor_sampler = object()
        model = torch.nn.Sequential(backbone, torch.nn.Linear(2, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.ones(1, 3)).sum().backward()
        before = backbone.weight.detach().clone()
        replica = validation_copy(model, "meta")
        self.assertEqual(replica[0].weight.device.type, "meta")
        self.assertEqual(replica[0].node_raw_features.device.type, "meta")
        self.assertEqual(replica[0].edge_raw_features.device.type, "meta")
        self.assertIs(replica[0].neighbor_sampler, backbone.neighbor_sampler)
        self.assertFalse(replica.training)
        self.assertTrue(model.training)
        self.assertIs(optimizer.param_groups[0]["params"][0], backbone.weight)
        self.assertEqual(backbone.node_raw_features.device.type, "cpu")
        torch.testing.assert_close(before, backbone.weight)
        optimizer.step()
        self.assertFalse(torch.equal(model[1].bias.grad, torch.zeros(1)))


    def test_full_job_routes_all_phases_without_starting_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "hpc/slurm").mkdir(parents=True)
            (root / "src/TGB_TPNet").mkdir(parents=True)
            shutil.copy(ROOT / "scripts/local_tgat_full.sh", root / "scripts")
            (root / "hpc/slurm/_common.sh").write_text("""
REPO_DIR=$PWD
PYTHON=true
RUN_DIR=$PWD
DATASETS_DIR=$PWD
mktemp() { mkdir "$PWD/job-$prefix"; echo "$PWD/job-$prefix"; }
hpc_train() { echo "train $1 $TGAT_DEVICE $TGAT_SCORING $JOB_ID val=$TGAT_VALIDATION_DEVICE"; }
hpc_eval() { echo "eval $1 $TGAT_DEVICE $TGAT_SCORING ${MLFLOW_EXPERIMENT_NAME:-}"; }
""")
            for device, mode, prefix in [("cpu", "legacy", "local-full"), ("mps", "joint", "local-mps"),
                                         ("hybrid", "joint", "local-hybrid")]:
                env = dict(os.environ, TGAT_DEVICE=device, DATA_DIR=tmp)
                result = subprocess.run(
                    ["bash", "scripts/local_tgat_full.sh", "--tracked", "D", "2"],
                    env=env, cwd=root, capture_output=True, text=True, check=True)
                train = "cpu" if device == "hybrid" else device
                evaluate = "mps" if device == "hybrid" else device
                self.assertIn(f"val={evaluate}", result.stdout)
                self.assertIn(f"train tgat_no_enc {train} {mode} {prefix}-D-", result.stdout)
                self.assertIn(f"eval tgat_no_enc {evaluate} {mode}", result.stdout)
                if device != "cpu":
                    self.assertIn(f"dyngrapheval-{device}-joint", result.stdout)
