"""Check discovery support independently using first timestamps."""
import numpy as np
import pandas as pd

from scripts.phase_two import CACHE, DATA, OUT, require


def main():
    stream = pd.read_pickle(DATA / "datasets/tgbl_wiki/ml_tgbl-wiki.pkl")
    first = stream.groupby("i").ts.min().to_dict()
    pair = stream.groupby(["u", "i"]).ts.min().to_dict()
    lists = np.load(CACHE / "candidates.npz")
    official = lists["official"]
    draws = lists["unfamiliar"][:, :, :4]
    events = unseen = checked = 0
    for i, (u, v, t) in enumerate(zip(lists["src"], lists["dst"], lists["timestamp"])):
        if pair[u, v] < t:
            continue
        events += 1
        unseen += int(first[v] == t)
        for page in official[i, draws[i]].flat:
            require(first[page] < t < pair.get((u, page), np.inf), "Leaked alternative")
            checked += 1
    table = pd.read_csv(OUT / "ranking.csv")
    row = table.query("task == 'within_discovery' and weight == 'edit' and metric == 'MRR'").iloc[0]
    require(events == row.edits, "Discovery cohort mismatch")
    # Allow rounding in the published gap. The largest possible single-event gap is 1 - 1/5.
    upper = ((row.CA + 5e-8)*events + .8*unseen)/(events-unseen)
    pd.DataFrame([dict(events=events, globally_new=unseen, alternatives=checked,
                       upper_CA_after_exclusion=upper)]).to_csv(OUT / "audit.csv", index=False)


if __name__ == "__main__":
    main()
