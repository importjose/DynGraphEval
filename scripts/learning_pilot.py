"""Exploratory within-group ranking contrasts on archived Wikipedia scores."""
import numpy as np
import pandas as pd

from scripts.catalog_pilot import DATA, OUT, masks
from scripts.study_analysis import contrasts, load, require
from scripts.wiki_candidates import build, replay, rr
from scripts.wiki_robustness import paired_intervals


def summarize(cells, sources, outcome, choice):
    """Inputs are condition x paired training seed x event."""
    effects = {**dict(zip("ABCD", cells)), **contrasts(cells)}
    require(len(sources) == cells.shape[-1] and np.isfinite(cells).all(), "Invalid paired rows")
    values = np.stack(list(effects.values()), axis=-1)
    for weight in ("event", "source"):
        by_event = values.mean(axis=0)
        clusters = sources
        if weight == "source":
            clusters, ids = np.unique(sources, return_inverse=True)
            means = np.zeros((len(clusters), values.shape[0], len(effects)))
            np.add.at(means, ids, values.transpose(1, 0, 2))
            values = (means / np.bincount(ids)[:, None, None]).transpose(1, 0, 2)
            by_event = values.mean(axis=0)
        lo, hi = paired_intervals(clusters, by_event, 10000)
        for j, name in enumerate(effects):
            yield dict(outcome=outcome, choices=choice, weight=weight, contrast=name,
                       events=len(sources), sources=len(np.unique(sources)),
                       mean=by_event[:, j].mean(), low=lo[j], high=hi[j],
                       **{f"seed{k}": v for k, v in enumerate(values[:, :, j].mean(axis=1))})


def main():
    cache = DATA.parent / "reports/learning-pilot"
    cache.mkdir(parents=True, exist_ok=True)
    info, scores, runs = load(DATA)
    require(pd.DataFrame(runs).equals(pd.read_csv("docs/dissertation/phase-2/inputs.csv")),
            "Input drift")
    lists, baseline = build(DATA, info, np.arange(len(info)), cache)
    penalty, _ = replay(DATA, scores, lists, baseline, cache)
    known, visible, own, *_ = masks(lists)
    require(np.array_equal(info.src.to_numpy(), lists["src"]), "Mismatched source order")
    rows = []
    for label, within in (("explore", visible & ~own), ("return", own)):
        selected = known & (info.strict_online_stratum.to_numpy() == label) & within.any(axis=1)
        for name, pool in (("within", within), ("full", visible)):
            cells = np.stack([rr(p * pool)[selected] for p in penalty[:12]]).reshape(4, 3, -1)
            rows.extend(summarize(cells, lists["src"][selected], label, name))
    table = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "learning.csv", index=False)
    print(table.query("contrast == 'interaction'").to_string(index=False))


if __name__ == "__main__":
    main()
