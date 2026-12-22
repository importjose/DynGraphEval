import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts.submit_uci import check_lists
from src.TGB_TPNet.utils import DataLoader as loader


class UCITests(unittest.TestCase):
    def test_forbidden_same_time_and_duplicate_negatives(self):
        rows = pd.DataFrame(dict(u=[1, 1], i=[1901, 1902], ts=[2, 2]))
        ns = {(1, d, 2): np.arange(1903, 2903) for d in rows.i}
        check_lists(rows, ns)
        for value in (1901, 1902, 1904, 3800):
            ns[1, 1901, 2][0] = value
            with self.assertRaises(ValueError):
                check_lists(rows, ns)

    def test_role_gaps_and_zero_features(self):
        ds = Mock()
        ds.full_data = dict(sources=np.array([1, 2, 1]), destinations=np.array([5, 8, 9]),
                            timestamps=np.arange(3), edge_idxs=np.arange(3),
                            edge_label=np.ones(3), edge_feat=np.arange(1, 4)[:, None])
        ds.train_mask, ds.val_mask, ds.test_mask = np.eye(3, dtype=bool)
        with patch.object(loader, "LinkPropPredDataset", return_value=ds), \
                patch.dict(loader.data_num_edges_map, {"tgbl-uci": 3}), \
                patch.dict(loader.data_num_nodes_map, {"tgbl-uci": 5}):
            nodes, edges, full, *_ = loader.get_link_prediction_data("tgbl-uci", Mock())
        self.assertEqual(len(nodes), 11)
        self.assertFalse(edges.any())
        np.testing.assert_array_equal(full.dst_node_ids, [6, 9, 10])
