"""Remove each negative family in turn on the same first-time events and draws."""

import argparse
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from scripts.wiki_robustness import (
    load,
    replay,
    MIX_K,
    subsets,
    evaluate_lists,
    paired_intervals,
)


def main(data, out):
    info, scores, _ = load(data)
    lists = dict(np.load(out / "candidates.npz"))
    m = np.load(out / "mixed_events.npz")
    assert np.array_equal(info.src, lists["src"])
    with tempfile.TemporaryDirectory() as t:
        p, _ = replay(data, scores, lists, 0, Path(t))
    rows = []
    for k in MIX_K:
        idx = m[f"k{k}_event"]
        mask = info.strict_online_stratum.iloc[idx].values == "explore"
        idx = idx[mask]
        vals = []
        labels = []
        for name, pos in subsets("mixed", lists, idx, k):
            h = k * int(name.split("_")[1]) // 100
            if h == 0 or h == k:
                continue
            z = evaluate_lists(p, idx, pos)[:12]
            np.testing.assert_allclose(z, m[f"k{k}_{name}"][:12, mask])
            u = evaluate_lists(p, idx, pos[:, :, h:])[:12]
            f = evaluate_lists(p, idx, pos[:, :, :h])[:12]
            for label, x in [
                ("mixed", z),
                ("unfamiliar_only", u),
                ("familiar_only", f),
                ("shift", z - u),
            ]:
                diff = x[6:9] - x[:3]
                vals.append(diff.mean(0))
                labels.append(
                    dict(
                        familiar=h,
                        unfamiliar=k - h,
                        events=len(idx),
                        comparison=label,
                        A=x[:3].mean(),
                        C=x[6:9].mean(),
                        gap=diff.mean(),
                        **dict(zip(["seed0", "seed1", "seed2"], diff.mean(1))),
                    )
                )
        lo, hi = paired_intervals(info.src.iloc[idx].values, np.array(vals).T, 10000)
        for d, l, r in zip(labels, lo, hi):
            rows.append(dict(**d, low=l, high=r))
    df = pd.DataFrame(rows)
    df.to_csv(out / "matched_ac.csv", index=False)
    print(df[df.comparison == "unfamiliar_only"].round(4).to_string(index=False))
    print(df[(df.familiar == 8) & (df.unfamiliar == 8)].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/wiki-robustness/full")
    )
    args = parser.parse_args()
    main(args.data.resolve(), args.out)
