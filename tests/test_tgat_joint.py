import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.tgat.model import TGATModel
from src.TGB_TPNet.utils.tgat_scoring import joint_embeddings, scoring_mode


class Backbone:
    num_layers = 2

    def compute_node_temporal_embeddings(self, node_ids, node_interact_times, **kwargs):
        return torch.tensor(np.column_stack((node_ids, node_interact_times)), dtype=torch.float32)


class JointScoringTests(unittest.TestCase):
    def test_alignment_across_queries(self):
        for reuse in (False, True):
            src, dst = joint_embeddings(Backbone(), np.array([2, 4]), np.array([3, 5]),
                                        np.array([6, 7]), np.array([8, 9, 10, 11]), 20, reuse)
            self.assertEqual(src.tolist(), [[2, 6], [4, 7], [2, 6], [2, 6], [4, 7], [4, 7]])
            self.assertEqual(dst.tolist(), [[3, 6], [5, 7], [8, 6], [9, 6], [10, 7], [11, 7]])

    def test_batch_sensitive_head_does_not_break_ties(self):
        model = TGATModel.__new__(TGATModel)
        model.backbone = Backbone()
        model.num_neighbors = 20
        model.reuse_source = True
        model.scoring_mode = "joint"
        calls = []

        def head(source, destination):
            calls.append(len(destination))
            return destination[:, :1] + (1e-6 if len(destination) == 1 else 0)

        model.link_predictor = head
        pos, neg = model._score_query(2, 3, 4, np.array([3, 5, 3]))
        self.assertEqual(calls, [4])
        self.assertEqual(pos, neg[0])
        np.testing.assert_array_equal(neg, [3, 5, 3])

    def test_mode_rejects_typos(self):
        with patch.dict("os.environ", TGAT_SCORING="typo"):
            with self.assertRaises(ValueError):
                scoring_mode()
