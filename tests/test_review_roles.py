import unittest
from types import SimpleNamespace
import numpy as np
import torch

from scripts.review_audit import day_category
from src.TGB_TPNet.utils.review_roles import ReviewEvaluation, validation_chunks


class ReviewRolesTests(unittest.TestCase):
    def test_repeated_id_and_unobserved_negative_preserve_query(self):
        data = SimpleNamespace(src=torch.tensor([0, 3]), dst=torch.tensor([0, 2]))

        def query(src, dst, ts, split_mode):
            np.testing.assert_array_equal(dst, [0, 2])
            self.assertEqual(split_mode, "test")
            return [[1, 2], [1, 0]]

        dataset = SimpleNamespace(negative_sampler=SimpleNamespace(query_batch=query),
                                  train_mask=None, val_mask=None, test_mask=None)
        wrapped = ReviewEvaluation(dataset, data)
        self.assertEqual(wrapped.offset, 4)
        for convert in (np.asarray, torch.as_tensor):
            result = wrapped.negative_sampler.query_batch(convert(data.src), convert(data.dst+4),
                                                           convert([1, 2]), split_mode="test")
            self.assertEqual(result, [[5, 6], [5, 4]])
        with self.assertRaises(ValueError):
            wrapped.negative_sampler.query_batch(data.src, data.dst, [1, 2], "test")

    def test_validation_only_chunks_preserve_order(self):
        batches = [torch.arange(4123), torch.arange(5000, 5003)]
        chunks = validation_chunks(batches)
        self.assertLessEqual(max(map(len, chunks)), 16)
        torch.testing.assert_close(torch.cat(chunks), torch.cat(batches))

    def test_first_day_in_each_band(self):
        self.assertEqual([day_category(d*86400) for d in (1,7,30,90)],
                         ["under_1w","1w_to_30d","30d_to_90d","90d_plus"])
