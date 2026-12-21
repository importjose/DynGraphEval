import ast
import unittest
from pathlib import Path

import numpy as np


class TorchStub:
    long = np.int64

    @staticmethod
    def arange(start, end, dtype=None):
        return np.arange(start, end, dtype=dtype)


ROOT = Path(__file__).resolve().parents[1]


def load_batch_helper():
    path = ROOT / "src" / "TGB_TPNet" / "utils" / "DataLoader.py"
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in {"complete_timestamp_prefix_length",
                                   "get_timestamp_grouped_idx_data_loader"}]
    namespace = {"np": np, "torch": TorchStub}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["get_timestamp_grouped_idx_data_loader"]


class TimestampGroupingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.make_batches = staticmethod(load_batch_helper())

    def test_equal_timestamps_are_never_split(self):
        batches = self.make_batches(np.array([1, 1, 2, 4, 4, 4]), batch_size=3)
        self.assertEqual([batch.tolist() for batch in batches], [[0, 1, 2], [3, 4, 5]])

    def test_batch_may_exceed_target_to_keep_group_whole(self):
        batches = self.make_batches(np.array([1, 1, 2, 3, 3, 4]), batch_size=4)
        self.assertEqual([batch.tolist() for batch in batches], [[0, 1, 2, 3, 4], [5]])

    def test_validation_prefix_extends_to_complete_timestamp(self):
        batches = self.make_batches(np.array([1, 2, 2, 2, 3]), batch_size=10, stop=2)
        self.assertEqual([batch.tolist() for batch in batches], [[0, 1, 2, 3]])

    def test_unsorted_stream_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_batches(np.array([1, 3, 2]), batch_size=2)

    def test_nonpositive_target_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_batches(np.array([1]), batch_size=0)


if __name__ == "__main__":
    unittest.main()
