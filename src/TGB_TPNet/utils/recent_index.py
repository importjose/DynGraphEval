"""Read-only TGAT recent history for chronological event streams."""
import numpy as np
from numba import njit


@njit
def _pack(src, dst, edge, ts, size):
    offsets = np.zeros(size + 1, dtype=np.int64)
    for i in range(len(src)):
        offsets[src[i] + 1] += 1
        offsets[dst[i] + 1] += 1
    offsets = offsets.cumsum()
    cursor = offsets.copy()
    neighbors = np.empty(len(src) * 2, dtype=np.int64)
    edges = np.empty_like(neighbors)
    times = np.empty(len(neighbors), dtype=np.float64)
    # Append in stream order, including both orientations of self edges.
    for i in range(len(src)):
        for u, v in ((src[i], dst[i]), (dst[i], src[i])):
            j = cursor[u]
            neighbors[j], edges[j], times[j] = v, edge[i], ts[i]
            cursor[u] += 1
    return offsets, neighbors, edges, times


@njit
def _lookup(offsets, neighbors, edges, times, nodes, query, k):
    ids = np.zeros((len(nodes), k), dtype=np.int64)
    eids = np.zeros_like(ids)
    timestamps = np.zeros((len(nodes), k), dtype=np.float64)
    for i in range(len(nodes)):
        u = nodes[i]
        if u < 0 or u >= len(offsets) - 1:
            raise IndexError("Node outside recent history")
        start = offsets[u]
        lo, hi = start, offsets[u + 1]
        while lo < hi:
            mid = (lo + hi) // 2
            if times[mid] < query[i]:
                lo = mid + 1
            else:
                hi = mid
        for j in range(max(start, lo - k), lo):
            col = k + j - lo
            ids[i, col] = neighbors[j]
            eids[i, col] = edges[j]
            timestamps[i, col] = times[j]
    return ids, eids, timestamps


class RecentIndex:
    sample_neighbor_strategy = "recent"

    def __init__(self, src, dst, edges, times, size=None):
        arrays = [np.asarray(a) for a in (src, dst, edges, times)]
        if any(a.ndim != 1 or len(a) != len(src) for a in arrays):
            raise ValueError("Expected aligned vectors")
        src, dst, edges = [a.astype(np.int64, copy=False) for a in arrays[:3]]
        times = arrays[3].astype(np.float64, copy=False)
        if (times[1:] < times[:-1]).any() or not np.isfinite(times).all():
            raise ValueError("Expected finite sorted interaction times")
        required = int(max(src.max(initial=0), dst.max(initial=0))) + 1
        if size is None:
            size = required
        if size < required or src.min(initial=0) < 0 or dst.min(initial=0) < 0:
            raise ValueError("Invalid node range")
        self.data = _pack(src, dst, edges, times, size)

    def get_historical_neighbors(self, node_ids, node_interact_times, num_neighbors=20):
        nodes = np.asarray(node_ids, dtype=np.int64)
        query = np.asarray(node_interact_times, dtype=np.float64)
        if nodes.ndim != 1 or query.shape != nodes.shape or num_neighbors <= 0:
            raise ValueError("Invalid recent neighbor query")
        return _lookup(*self.data, nodes, query, num_neighbors)
