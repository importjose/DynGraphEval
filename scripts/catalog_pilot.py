"""Exploratory finite-population audit of archived Wikipedia predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.study_analysis import load, require
from scripts.wiki_candidates import build, history_rows, replay, rr

DATA = Path("data").resolve()
CACHE = Path("reports/catalog-audit")
OUT = Path("docs/dissertation/catalog-pilot")


def masks(lists):
    """Visible prior destinations, own history and globally recent alternatives."""
    df = pd.read_pickle(DATA / "datasets/tgbl_wiki/ml_tgbl-wiki.pkl")
    u, v, t = (df[k].to_numpy(dtype=int) for k in ("u", "i", "ts"))
    start = len(df) - len(lists["event"])
    for values, key in zip((u, v, t), ("src", "dst", "timestamp")):
        require(np.array_equal(values[start:], lists[key]), "Wrong test rows")
    visible, own, hot = [np.zeros_like(lists["official"], bool) for _ in range(3)]
    popular, random, shuffled = [np.zeros_like(hot) for _ in range(3)]
    last = np.full(v.max()+1, -np.inf)
    cursor = 0
    known = np.zeros(len(visible), bool)
    for i, history, counts, forbidden in history_rows(u, v, t, start, set(lists["event"])):
        while t[cursor] < t[start+i]:
            last[v[cursor]] = t[cursor]
            cursor += 1
        ids = lists["official"][i]
        known[i] = counts[v[start+i]] > 0
        visible[i] = (ids >= 0) & (counts[ids] > 0)
        require(visible[i].sum() == np.count_nonzero(counts) - sum(counts[d] > 0 for d in forbidden),
                "Missing prior destination")
        positions = lists["recent"][i]
        own[i, positions[positions >= 0]] = True
        require(own[i].sum() == len(history.keys() - forbidden) and not (own[i] & ~visible[i]).any(),
                "History mismatch")
        pool = np.flatnonzero(visible[i])
        hot[i, pool[np.lexsort((ids[pool], -last[ids[pool]]))[:32]]] = True
        popular[i, pool[np.lexsort((ids[pool], -counts[ids[pool]]))[:32]]] = True
        random[i, np.random.default_rng([2026, i]).choice(pool, 32, replace=False)] = True
        # Shuffle last-use times within ten equal-size prior-frequency groups.
        # The permutation is shared by simultaneous events. ID breaks count ties.
        if i == 0 or t[start+i] != t[start+i-1]:
            eligible = np.flatnonzero(counts > 0)
            groups = np.array_split(eligible[np.lexsort((eligible, counts[eligible]))], 10)
            rng = np.random.default_rng([20261222, int(t[start+i])])
            permuted = last.copy()
            for group in groups:
                permuted[group] = rng.permutation(last[group])
        shuffled[i, pool[np.lexsort((ids[pool], -permuted[ids[pool]]))[:32]]] = True
    return known, visible, own, hot, popular, random, shuffled


def design(y, proxy, full_cost, proxy_cost, budget):
    """Expected pair budget. Uniform exact audit of n rows without replacement."""
    n = len(y)
    m = int(np.floor((budget*full_cost.sum()-proxy_cost.sum()) / (full_cost-proxy_cost).mean()))
    require(1 < m <= n, "Infeasible budget")
    residual = y - proxy
    return dict(exact_rows=m, proxy_gap=proxy.mean(), target_gap=y.mean(),
                audit_rmse=np.sqrt((1/m - 1/n)*residual.var(ddof=1)),
                expected_fraction=(proxy_cost.sum()+m*(full_cost-proxy_cost).mean())/full_cost.sum())


def stratified(y, cost, labels, budget):
    """Proportional exact-event sampling, no model scores required to stratify."""
    var = work = rows = 0
    for label in np.unique(labels):
        idx = labels == label
        size = idx.sum()
        m = int(np.floor(budget * size))
        require(m >= 2, "Sparse stratum")
        var += (size/len(y))**2 * (1/m - 1/size) * y[idx].var(ddof=1)
        work += m * cost[idx].mean()
        rows += m
    return dict(exact_rows=rows, proxy_gap=np.nan, target_gap=y.mean(),
                audit_rmse=np.sqrt(var), expected_fraction=work/cost.sum())


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    info, scores, runs = load(DATA)
    require(pd.DataFrame(runs).equals(pd.read_csv("docs/dissertation/phase-2/inputs.csv")),
            "Input drift")
    lists, baseline = build(DATA, info, np.arange(len(info)), CACHE)
    penalties, _ = replay(DATA, scores, lists, baseline, CACHE)
    known, visible, own, hot, popular, random, shuffled = masks(lists)
    print("Excluded first appearances", (~known).sum())
    options = {"catalog": visible, "own": own, "recent32": hot, "union": own | hot,
               "popular32": popular, "random32": random, "shuffled32": shuffled}
    labels = (info.strict_online_stratum.to_numpy()[known] == "return").astype(int) * 4
    labels += np.digitize(own[known].sum(1), [1, 5, 20])
    costs, ranks = {}, {}
    for name, mask in options.items():
        costs[name] = 1 + mask[known].sum(1)
        ranks[name] = np.array([rr(p * mask)[known] for p in penalties[:12]]).reshape(4, 3, -1).mean(1)
    rows = []
    for i, j in [(2, 0), (0, 1), (2, 3), (3, 1), (0, 3), (2, 1)]:
        target = ranks["catalog"][i] - ranks["catalog"][j]
        pair = "ABCD"[i]+"-"+"ABCD"[j]
        rows.append(dict(pair=pair, method="stratified", events=len(target), proxy_fraction=0.,
                         **stratified(target, costs["catalog"], labels, .1)))
        for name in ("uniform", "own", "recent32", "union", "popular32", "random32", "shuffled32"):
            z = np.zeros_like(target) if name == "uniform" else ranks[name][i]-ranks[name][j]
            cost = np.zeros_like(target) if name == "uniform" else costs[name]
            rows.append(dict(pair=pair, method=name, events=len(z),
                             proxy_fraction=cost.sum()/costs["catalog"].sum(),
                             **design(target, z, costs["catalog"], cost, .1)))
    table = pd.DataFrame(rows)
    table.loc[table.method == "uniform", "proxy_gap"] = np.nan
    print(table.to_string(index=False))
    table.to_csv(OUT / "audit.csv", index=False)


if __name__ == "__main__":
    main()
