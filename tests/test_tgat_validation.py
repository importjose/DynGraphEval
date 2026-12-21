"""Regression coverage for fixed checkpoint selection and TGAT source reuse."""
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ValidationTest(unittest.TestCase):
    def test_sample_is_fixed_and_preserves_whole_batches_and_indices(self):
        with patch.object(sys, "path", [str(ROOT / "models"), *sys.path]), patch.dict(sys.modules):
            select = runpy.run_path(str(ROOT / "models/recency_training.py"))["validation_batches"]
        batches = [np.arange(i * 3, (i + 1) * 3) for i in range(103)]
        chosen, receipt = select(batches, "stratified5")
        with patch("numpy.random.seed") as seed:
            repeated, second = select(batches, "stratified5")
            seed.assert_not_called()
        self.assertEqual(receipt, second)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(receipt["events"], 18)
        for stratum, batch in enumerate(chosen):
            index = batch[0] // 3
            self.assertEqual(index // 20, stratum)
            self.assertIs(batch, batches[index])
            np.testing.assert_array_equal(batch, repeated[stratum])
        for mode in ("full", "smoke_prefix"):
            self.assertIs(select(batches, mode)[0], batches)
        with self.assertRaises(ValueError):
            select(batches, "prefix5")

    def test_full_mode_comparison_uses_original_event_indices(self):
        with patch.object(sys, "path", [str(ROOT / "models"), *sys.path]), patch.dict(sys.modules):
            helpers = runpy.run_path(str(ROOT / "models/recency_training.py"))
        batches = [np.arange(i, i + 2) for i in range(0, 80, 2)]
        rows = [{"mrr": i / 80} for i in range(80)]
        chosen, receipt = helpers["validation_batches"](batches, "stratified5")
        report = helpers["validation_comparison"](batches, rows, "mrr", 5)
        self.assertAlmostEqual(report["full_mrr"], 39.5 / 80)
        self.assertAlmostEqual(report["sample_mrr"], np.concatenate(chosen).mean() / 80)
        self.assertEqual(report["indices_sha256"], receipt["indices_sha256"])
        with self.assertRaises(ValueError):
            helpers["validation_comparison"](batches, rows[:-1], "mrr", 5)

    def test_reuse_matches_reference_scores_and_only_applies_to_recent_validation(self):
        try:
            import torch
            import tgb
        except ImportError:
            self.skipTest("Requires the training environment")
        with patch.object(sys, "path", [str(ROOT / "src/TGB_TPNet"), *sys.path]), patch.dict(sys.modules):
            fn = runpy.run_path(str(ROOT / "models/shared_patches/evaluate_models_utils.py"))[
                "evaluate_model_link_prediction"]
        class Backbone(torch.nn.Module):
            num_layers = 2

            def set_neighbor_sampler(self, sampler):
                self.count = 0

            def compute_node_temporal_embeddings(self, node_ids, node_interact_times, **kwargs):
                self.count += len(node_ids)
                return torch.tensor(node_ids + node_interact_times, dtype=torch.float32)[:, None]

            def compute_src_dst_node_temporal_embeddings(self, src_node_ids, dst_node_ids,
                                                         node_interact_times, **kwargs):
                return tuple(self.compute_node_temporal_embeddings(nodes, node_interact_times)
                             for nodes in (src_node_ids, dst_node_ids))

        head_batches = []

        class Head(torch.nn.Module):
            random_projections = None

            def forward(self, src_node_embeddings, dst_node_embeddings, **kwargs):
                head_batches.append(len(dst_node_embeddings))
                return src_node_embeddings - dst_node_embeddings

        model = torch.nn.Sequential(Backbone(), Head())
        data = SimpleNamespace(src_node_ids=np.array([1, 9]), dst_node_ids=np.array([5, 6]),
                               node_interact_times=np.array([11, 20]), edge_ids=np.array([1, 2]))
        negatives = SimpleNamespace(query_batch=lambda **kwargs: [[1, 3, 7], [3, 6, 8]])

        def scores(reuse, strategy="recent", split="val"):
            captured = {}
            def record(inputs):
                captured.update(inputs)
                return {"mrr": 0.5}
            fn("toy", "TGAT", model, split, "mrr", SimpleNamespace(sample_neighbor_strategy=strategy),
               [torch.arange(2)], negatives, data, SimpleNamespace(eval=record),
               torch.nn.BCEWithLogitsLoss(), reuse_tgat_source=reuse)
            return captured["y_pred_neg"], model[0].count

        with patch.dict("os.environ", TGAT_SCORING="legacy"):
            original, count = scores(False)
        self.assertEqual(head_batches, [2, 6])
        head_batches.clear()
        with patch.dict("os.environ", TGAT_SCORING="joint"):
            optimized, reduced = scores(True)
        self.assertEqual(head_batches, [8])
        torch.testing.assert_close(original, optimized)
        self.assertEqual((count, reduced), (16, 10))
        self.assertEqual(scores(True, "uniform")[1], count)
        self.assertEqual(scores(True, split="test")[1], count)
