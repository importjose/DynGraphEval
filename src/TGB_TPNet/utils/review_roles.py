"""Separate user and product namespaces while preserving TGB v2 query keys."""


def product_offset(src):
    # Preserve all original IDs including gaps among product IDs. Some official
    # evaluation alternatives are never observed as positive destinations.
    return int(src.max()) + 1


class ReviewNegatives:
    def __init__(self, sampler, offset, max_product):
        self.sampler = sampler
        self.offset = offset
        self.max_product = max_product

    def query_batch(self, pos_src, pos_dst, pos_timestamp, split_mode):
        original = pos_dst - self.offset
        if (original < 0).any() or (original > self.max_product).any():
            raise ValueError("Expected role-separated review products")
        rows = self.sampler.query_batch(pos_src, original, pos_timestamp, split_mode=split_mode)
        return [[self.offset + int(item) for item in row] for row in rows]


class ReviewEvaluation:
    """Expose the standard negative sampler and original split masks to evaluation."""
    def __init__(self, dataset, data):
        self.dataset = dataset
        self.offset = product_offset(data.src)
        self.negative_sampler = ReviewNegatives(dataset.negative_sampler, self.offset, int(data.dst.max()))
        self.train_mask = dataset.train_mask
        self.val_mask = dataset.val_mask
        self.test_mask = dataset.test_mask

    def load_test_ns(self):
        self.dataset.load_test_ns()


def validation_chunks(groups, size=16):
    """Bound inference to 16 queries × 101 candidates without changing selection."""
    return [batch[start:start+size] for batch in groups for start in range(0, len(batch), size)]
