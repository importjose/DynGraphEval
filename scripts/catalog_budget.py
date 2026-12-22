"""Plan candidate-score work from a chronological stream without any model scores."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd


def costs(frame, start):
    if not frame.ts.is_monotonic_increasing or not 0 < start < len(frame):
        raise ValueError("Expected chronological split")
    if frame.ts.iloc[start-1] >= frame.ts.iloc[start]:
        raise ValueError("Split breaks a timestamp")
    seen = set(frame.i.iloc[:start])
    for _, rows in groupby(frame.iloc[start:].itertuples(), lambda row: row.ts):
        group = list(rows)
        blocked = defaultdict(set)
        for row in group:
            blocked[row.u].add(row.i)
        for row in group:
            if row.i in seen:
                yield len(seen) - len(seen.intersection(blocked[row.u])) + 1
        seen.update(row.i for row in group)


if __name__ == "__main__":
    for dataset in ("wiki", "uci"):
        frame = pd.read_pickle(Path(f"data/datasets/tgbl_{dataset}/ml_tgbl-{dataset}.pkl"))
        start = frame.ts.searchsorted(frame.ts.quantile(.85), side="right")
        sizes = np.array(list(costs(frame, start)))
        proxy = np.minimum(sizes, 33)
        print(dataset, len(sizes), "eligible of", len(frame)-start, "mean", sizes.mean())
        for b in (.05, .10, .20):
            remaining = (sizes-proxy).mean()
            m = int(np.floor((b*sizes.sum()-proxy.sum()) / remaining)) if remaining else 0
            print(b, "uniform", int(b*len(sizes)), "recent32", m if m >= 2 else "infeasible")
