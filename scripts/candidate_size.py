"""Exact-count standardization for eligible strict first-time Online Recency events."""
import numpy as np
import pandas as pd

BANDS = ("under_1h", "1h_to_1d", "1d_to_1w", "1w_plus")
METRICS = ("A", "B", "C", "D", "A-B", "C-D", "C-A", "D-B", "interaction")


def outcomes(block):
    a, b, c, d = block
    return np.stack([a, b, c, d, a-b, c-d, c-a, d-b, (c-d)-(a-b)])


def weights(support, minimum=10):
    """Choose counts from support alone, before looking at scores."""
    n = support.events.unstack().reindex(columns=BANDS, fill_value=0).fillna(0)
    editors = support.editors.unstack().reindex(columns=BANDS, fill_value=0).fillna(0)
    keep = editors.min(axis=1) >= minimum
    if not keep.any():
        raise ValueError("Insufficient shared candidate sizes")
    targets = pd.DataFrame({"equal": keep.astype(float), "pooled": n.sum(axis=1)*keep,
                            "overlap": n.min(axis=1)})
    return targets / targets.sum()


def bootstrap(src, group, y, w, repeats):
    # Keep all events for each sampled editor together, across all four bands.
    # The fixed target mix is applied after recomputing the means in each draw.
    _, ids = np.unique(src, return_inverse=True)
    rng = np.random.default_rng(20261221)
    cells = len(w)*4
    base = np.arange(cells)
    draws = []
    for start in range(0, repeats, 100):
        size = min(100, repeats-start)
        sample = rng.integers(ids.max()+1, size=(size, ids.max()+1))
        multiplicity = np.zeros_like(sample)
        np.add.at(multiplicity, (np.arange(size)[:, None], sample), 1)
        counts = multiplicity[:, ids]
        means = []
        for k in base:
            sub = group == k
            freq = counts[:, sub]
            denom = freq.sum(axis=1, keepdims=True)
            means.append((freq @ y[sub]) / np.where(denom, denom, np.nan))
        arr = np.stack(means, axis=1).reshape(size, 4, len(w), -1)
        draws.append((arr*w[None, None, :, None]).sum(axis=2))
    samples = np.concatenate(draws)
    samples = samples[np.isfinite(samples).all(axis=(1,2))]
    if len(samples) < .99*repeats:
        raise ValueError("Too many empty editor-bootstrap strata")
    return samples


def candidate_analysis(info, scores, repeats=4000):
    eligible = (info.online & info.strict_online_stratum.eq("explore")).to_numpy()
    df = info.loc[eligible, ["online_count", "source_gap_category", "src"]].copy()
    df.columns = ["negatives", "gap", "src"]
    df.reset_index(drop=True, inplace=True)
    if not df.gap.isin(BANDS).all() or (df.negatives < 1).any():
        raise ValueError("Invalid eligible event")
    support = df.groupby(["negatives","gap"]).src.agg(events="size", editors="nunique")
    targets = weights(support)
    grid = targets.index[targets.equal > 0]
    selected = df.negatives.isin(grid).to_numpy()
    vals = outcomes(scores["online"][:, :, eligible])
    if not np.isfinite(vals).all():
        raise ValueError("Missing eligible score")
    rows = []
    exact = {}
    for (count, gap), part in df.groupby(["negatives","gap"]):
        means = vals[:, :, part.index].mean(axis=2)
        exact[count, gap] = means
        rows.append(dict(negatives=count, gap=gap, events=len(part), editors=part.src.nunique(),
                         **dict(zip(METRICS, means.mean(axis=1)))))
    group = np.array([BANDS.index(g)*len(grid)+grid.get_loc(n) for n,g in
                      zip(df.negatives[selected], df.gap[selected])])
    draws = bootstrap(df.src.to_numpy()[selected], group, vals.mean(axis=1)[:,selected].T,
                      targets.loc[grid,"equal"].to_numpy(), repeats)
    summary = []
    for method in ("raw", "restricted", "equal", "pooled", "overlap"):
        use = np.ones(len(df), bool) if method == "raw" else selected
        if method in targets:
            mix = targets[method]
            mix = mix[mix > 0]
            use = df.negatives.isin(mix.index).to_numpy()
        by_gap = []
        for gap in BANDS:
            ix = use & df.gap.eq(gap).to_numpy()
            if method in targets:
                by_gap.append(sum(weight*exact[n,gap] for n,weight in mix.items()))
            else:
                by_gap.append(vals[:,:,ix].mean(axis=2))
        for j, gap in enumerate((*BANDS, "week_minus_under_hour")):
            if j == 4:
                ix = use & df.gap.isin([BANDS[0],BANDS[-1]]).to_numpy()
                estimate, samples = by_gap[-1]-by_gap[0], draws[:,-1]-draws[:,0]
            else:
                ix = use & df.gap.eq(gap).to_numpy()
                estimate, samples = by_gap[j], draws[:,j]
            for k, metric in enumerate(METRICS):
                lo, hi = (np.quantile(samples[:,k],[.025,.975]) if method == "equal"
                          else (np.nan, np.nan))
                summary.append(dict(method=method,gap=gap,events=int(ix.sum()),
                                    editors=df.src[ix].nunique(),metric=metric,
                                    **dict(zip(("seed0","seed1","seed2"), estimate[k])),
                                    mean=estimate[k].mean(),sd=estimate[k].std(ddof=1),low=lo,high=hi))
    return pd.DataFrame(rows), targets, pd.DataFrame(summary)
