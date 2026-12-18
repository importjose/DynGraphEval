import unittest

try:
    import numpy as np
    import torch
    from models.tgn.tpnet_components import MultiHeadAttention
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed in the lightweight test environment")
class AttentionPaddingTest(unittest.TestCase):
    def test_fully_padded_rows_have_zero_attention(self):
        layer = MultiHeadAttention(4, 2, 4, num_heads=2, dropout=0.0)
        layer.eval()
        _, scores = layer(
            torch.randn(1, 4), torch.randn(1, 1, 4),
            torch.randn(1, 3, 4), torch.randn(1, 3, 4),
            torch.randn(1, 3, 2), np.zeros((1, 3), dtype=np.int64))
        self.assertTrue(torch.equal(scores, torch.zeros_like(scores)))

    def test_valid_neighbors_renormalize_to_one(self):
        layer = MultiHeadAttention(4, 2, 4, num_heads=2, dropout=0.0)
        layer.eval()
        _, scores = layer(
            torch.randn(1, 4), torch.randn(1, 1, 4),
            torch.randn(1, 3, 4), torch.randn(1, 3, 4),
            torch.randn(1, 3, 2), np.array([[1, 0, 2]], dtype=np.int64))
        self.assertTrue(torch.allclose(scores.sum(dim=-1), torch.ones_like(scores.sum(dim=-1))))
        self.assertTrue(torch.equal(scores[..., 1], torch.zeros_like(scores[..., 1])))


if __name__ == "__main__":
    unittest.main()
