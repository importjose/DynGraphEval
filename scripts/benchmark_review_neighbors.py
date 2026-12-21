"""Compare both TGAT lookup implementations on real Reviews training batches."""
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/TGB_TPNet"))
from utils.DataLoader import get_timestamp_grouped_idx_data_loader
from utils.recent_index import RecentIndex
from utils.utils import get_neighbor_sampler


def probe(index, nodes, times):
    first = index.get_historical_neighbors(nodes, times)
    second = index.get_historical_neighbors(first[0].flatten(), first[2].flatten())
    return first + second


def main(root):
    frame = pd.read_pickle(root / "datasets/tgbl_review/ml_tgbl-review.pkl")
    # v2 split from review-audit, using the same role offsets as DataLoader.
    assert len(frame) == 4873540
    n = 3413837
    src = frame.u.to_numpy()[:n].astype(np.int64) + 1
    dst = frame.i.to_numpy()[:n].astype(np.int64) + int(frame.u.max()) + 2
    ts = frame.ts.to_numpy()[:n].astype(np.float64)
    edges = np.arange(1, n + 1)
    batches = get_timestamp_grouped_idx_data_loader(ts, 200)
    assert len(batches) == 3170
    data = SimpleNamespace(src_node_ids=src, dst_node_ids=dst, node_interact_times=ts, edge_ids=edges)
    start = perf_counter()
    old = get_neighbor_sampler(data, "recent")
    print("Original build seconds", perf_counter() - start)
    start = perf_counter()
    fast = RecentIndex(src, dst, edges, ts)
    probe(fast, src[:2], ts[:2])
    print("Packed build including compilation seconds", perf_counter() - start)
    for step in sorted({200, 400, 2200, 3000, 3170, 1 + max(range(len(batches)), key=lambda i: len(batches[i]))}):
        ids = batches[step - 1].numpy()
        nodes = np.concatenate((src[ids], dst[ids]))
        times = np.tile(ts[ids], 2)
        start = perf_counter()
        reference = probe(old, nodes, times)
        elapsed = perf_counter() - start
        start = perf_counter()
        result = probe(fast, nodes, times)
        optimized = perf_counter() - start
        for a, b in zip(reference, result):
            np.testing.assert_array_equal(a, b, strict=True)
        print(f"step {step} events {len(ids)} exact, {elapsed:.4f}s vs {optimized:.4f}s ({elapsed/optimized:.1f}x)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
