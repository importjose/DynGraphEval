import ast
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    function = next(
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


class MessageChronologyTest(unittest.TestCase):
    def test_role_changes_preserve_global_event_order(self):
        paths = (
            ROOT / "src" / "TGB_TPNet" / "models" / "MemoryModel.py",
            ROOT / "models" / "tgn" / "tpnet_components.py",
        )
        for path in paths:
            merge = load_function(path, "merge_role_messages_in_event_order", {"np": np})
            node_ids, messages = merge(
                np.array([1, 2]), np.array([2, 3]),
                {1: [("src-row-0", 1)], 2: [("src-row-1", 2)]},
                {2: [("dst-row-0", 1)], 3: [("dst-row-1", 2)]},
            )
            self.assertEqual(node_ids.tolist(), [1, 2, 3], path)
            self.assertEqual([item[0] for item in messages[2]],
                             ["dst-row-0", "src-row-1"], path)
            self.assertEqual(messages[2][-1][0], "src-row-1", path)

    def test_self_loop_orders_source_before_destination(self):
        paths = (
            ROOT / "src" / "TGB_TPNet" / "models" / "MemoryModel.py",
            ROOT / "models" / "tgn" / "tpnet_components.py",
        )
        for path in paths:
            merge = load_function(path, "merge_role_messages_in_event_order", {"np": np})
            _, messages = merge(
                np.array([4]), np.array([4]),
                {4: [("source", 9)]}, {4: [("destination", 9)]},
            )
            self.assertEqual([item[0] for item in messages[4]],
                             ["source", "destination"], path)


class ConstantFeatureTest(unittest.TestCase):
    def test_constant_feature_starts_at_one_and_bias_has_gradient(self):
        try:
            import torch
            from models.tgn.tpnet_components import TimeEncoder
        except ImportError:
            self.skipTest("torch unavailable")

        forward = load_function(
            ROOT / "hpc" / "eval.py", "_constant_input_forward", {"torch": torch})
        encoder = TimeEncoder(4)
        encoder.forward = forward.__get__(encoder, TimeEncoder)
        output = encoder(torch.tensor([[0.0, 7.0], [11.0, 23.0]]))
        self.assertTrue(torch.equal(output, torch.ones_like(output)))
        self.assertTrue(output.is_contiguous())
        output.add_(0)  # downstream GraphMixer performs writes; expanded aliases must not leak through
        output.sum().backward()
        self.assertTrue(torch.equal(encoder.w.bias.grad,
                                    torch.full_like(encoder.w.bias, 4.0)))
        self.assertIsNone(encoder.w.weight.grad)

    def test_core_training_patches_use_same_parameterization(self):
        for model in ("tgn", "tgat", "graphmixer"):
            source = (ROOT / "models" / model / "patches" /
                      "train_link_prediction.py").read_text()
            self.assertIn("1.0 + self.w.bias", source, model)
            self.assertNotIn("return torch.cos(self.w(zeros))", source, model)


if __name__ == "__main__":
    unittest.main()
