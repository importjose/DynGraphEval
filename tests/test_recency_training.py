import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class ControlledTrainingTests(unittest.TestCase):
    def test_rotate_only_numbered_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", [str(ROOT / "models"), *sys.path]), patch.dict(sys.modules):
            rotate = runpy.run_path(str(ROOT / "models/recency_training.py"))["prune_resume_checkpoints"]
            folder = Path(tmp)
            keep = {"run0_link_tgbl-uci_TGAT_seed0.pkl", "run1_resume_epoch0.pkl",
                    "run0_resume_epoch11.pkl.tmp", "run0_resume_epoch9.pkl", "run0_resume_epoch10.pkl"}
            for name in keep | {"run0_resume_epoch1.pkl", "run0_resume_epoch8.pkl"}:
                (folder/name).write_bytes(b"saved")
            rotate(folder, "run0", 10)
            self.assertEqual({p.name for p in folder.iterdir()}, keep)

    def test_isolated_trainers_preserve_history_and_skip_empty_batches(self):
        hashes = []
        for variant in ("tgat", "tgat_no_enc"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                job = Path(tmp)
                (job / "utils").mkdir()
                wrapper = runpy.run_path(str(ROOT / "models" / variant / "train.py"))
                with patch.dict(os.environ, TGAT_NEGATIVE_POLICY="historical"):
                    wrapper["_apply_patches"](tmp)
                with patch.object(sys, "path", [tmp, *sys.path]), patch.dict(sys.modules):
                    sys.modules.pop("recency_sampling", None)
                    Training = runpy.run_path(str(job / "recency_training.py"))["ControlledTraining"]
                args = SimpleNamespace(model_name="TGAT", num_runs=1, train_neg_num=1,
                                       train_loss_type="pointwise", use_random_projection=False, seed=7)
                out = job / "schedule.json"
                train = Training(args, "historical", out)
                sources = np.array([1, 2, 3, 1, 4, 1, 2])
                times = np.array([1, 1, 1, 2, 2, 3, 3])
                data = SimpleNamespace(src_node_ids=sources, node_interact_times=times,
                                       dst_node_ids=np.array([11, 12, 13, 12, 13, 11, 11]))
                for epoch in range(2):
                    train.start(data, len(times), epoch)
                    def batch(ids):
                        return train.batch(ids, sources[ids], times[ids])
                    self.assertIsNone(batch(np.arange(3)))
                    keep, src, neg, ts = batch(np.arange(3, 5))
                    np.testing.assert_array_equal(keep, [True, False])
                    np.testing.assert_array_equal(src, [1])
                    np.testing.assert_array_equal(neg, [11])  # From skipped batch.
                    np.testing.assert_array_equal(ts, [2])
                    batch(np.arange(5, 7))
                    self.assertEqual(train.mean([1, 4]), 3)
                    train.finish()
                entries = json.loads(out.read_text())["epochs"]
                self.assertEqual([e["epoch"] for e in entries], [0, 1])
                self.assertEqual(entries[0]["retained_events"], 3)
                self.assertEqual(entries[0]["optimizer_steps"], 2)
                hashes.append([e["schedule_sha256"] for e in entries])
                with self.assertRaises(ValueError):
                    Training(args, "historical", out)
        self.assertEqual(hashes[0], hashes[1])

    def test_masked_positive_has_no_gradient(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        with patch.object(sys, "path", [str(ROOT / "models"), *sys.path]), patch.dict(sys.modules):
            Training = runpy.run_path(str(ROOT / "models/recency_training.py"))["ControlledTraining"]
        pos = torch.zeros(3, requires_grad=True)
        neg = torch.zeros(2, requires_grad=True)
        retained = Training.retain_logits(pos, np.array([True, False, True]))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.cat([retained, neg]), torch.tensor([1., 1., 0., 0.]))
        loss.backward()
        torch.testing.assert_close(pos.grad, torch.tensor([-0.125, 0., -0.125]))
        torch.testing.assert_close(neg.grad, torch.tensor([0.125, 0.125]))

    def test_cpu_recovery_preserves_history_and_refuses_changed_conditions(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        with patch.object(sys, "path", [str(ROOT / "models"), *sys.path]), patch.dict(sys.modules):
            helpers = runpy.run_path(str(ROOT / "models/recency_training.py"))
        Training = helpers["ControlledTraining"]
        recover = helpers["recover_local_a"]
        args = SimpleNamespace(model_name="TGAT", dataset_name="tgbl-wiki", device="cpu",
                               num_runs=1, train_neg_num=1, train_loss_type="pointwise",
                               use_random_projection=False, seed=0, num_epochs=50)
        data = SimpleNamespace(src_node_ids=np.array([1, 2, 3, 1]),
                               dst_node_ids=np.array([11, 12, 13, 12]),
                               node_interact_times=np.array([1, 1, 1, 2]))
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            source = Path(tmp) / "local-full-A-fixture"
            trainer = source / "trainer"
            trainer.mkdir(parents=True)
            (source / "manifest.json").write_text(json.dumps({"identity": {
                "variant": "tgat", "dataset": "tgbl-wiki", "requested_seed": 0}}))
            prior = Training(args, "nonhistorical", source / "sampling.json")
            prior.validation = {"mode": "stratified5"}
            prior.start(data, 4, 0)
            prior.batch(np.arange(4), data.src_node_ids, data.node_interact_times)
            prior.finish()
            model = torch.nn.Linear(1, 1)
            opt = torch.optim.Adam(model.parameters(), lr=0.003)
            original = model.weight.detach().clone()
            import random
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": 0,
                        "early_stopping": {"counter": 0, "best_epoch": 0, "best_metrics": {}},
                        "cpu_rng": {"torch": torch.get_rng_state(), "python": random.getstate(),
                                    "numpy": np.random.get_state()}}, trainer / "run0_resume_epoch0.pkl")
            expected_draw = torch.rand(2)
            opt.param_groups[0]["lr"] = 0.2
            model.weight.data.zero_()
            current = Training(args, "nonhistorical", Path(tmp) / "new.json")
            stopping = SimpleNamespace()
            with self.assertRaisesRegex(ValueError, "Validation sample"):
                recover(current, source, args, data, 4, model, opt, stopping)
            current.validation = prior.validation
            self.assertEqual(recover(current, source, args, data, 4, model, opt, stopping), 0)
            torch.testing.assert_close(original, model.weight)
            torch.testing.assert_close(expected_draw, torch.rand(2))
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.003)
            self.assertEqual(current.epochs, prior.epochs)
            current.start(data, 4, 1)
            current.batch(np.arange(4), data.src_node_ids, data.node_interact_times)
            current.finish()
            self.assertEqual([e["epoch"] for e in current.epochs], [0, 1])
