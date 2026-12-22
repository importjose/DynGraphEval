"""Explain Wikipedia weighting changes from make wiki-mixed outputs."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_recency_inactivity import annotate_stream, dataset_arrays, sha256_file
from scripts.study_analysis import require, tgb_root
from scripts.wiki_robustness import BASE, RUNS, paired_intervals

ROOT = Path("reports/phase1-replay/full")
OUT = Path("docs/dissertation/phase-1")
MODELS = ["recency", "A", "C"]
PCTS = range(0, 101, 25)


def inputs():
    import json
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

    settings = json.loads((ROOT / "settings.json").read_text())
    require(settings["rows"] == RUNS + list(BASE) and not settings["smoke"], "Wrong run order")
    ds = PyGLinkPropPredDataset(name="tgbl-wiki", root=tgb_root(Path("data/datasets").resolve()))
    rows, _ = annotate_stream(*dataset_arrays(ds))
    stream = pd.DataFrame(rows)
    prior = stream[stream.split != "test"].groupby("src")
    train = stream[stream.split == "train"]
    test = stream[stream.split == "test"].set_index("split_event_index")
    events = pd.read_csv(ROOT / "events.csv").set_index("event").sort_index()
    for col in ["src", "dst", "timestamp", "strict_online_stratum", "global_event_index"]:
        require(events.index.equals(test.index) and events[col].equals(test[col]), col)
    require(events.online.equals(test.historical_pool_size.gt(0)), "Eligibility mismatch")
    events["activity"] = events.src.map(prior.size()).fillna(0)
    events["pages"] = events.src.map(prior.dst.nunique()).fillna(0)
    events["loss"] = events.src.map(train.groupby("src").training_loss_eligible.sum()).fillna(0)
    events["repeat"] = events.strict_online_stratum.eq("return")
    events["complete"] = events.groupby("src").online.transform("all")
    for name, d, mask in [("train", train, train.training_loss_eligible),
                          ("test", events, events.online)]:
        print(name, len(d), d.src.nunique(), mask.sum(), d[mask].src.nunique(),
              "excluded", len(d[~mask]), d[~mask].src.nunique())
    print("excluded repeats", events[~events.online].repeat.sum())
    x = events[events.online].copy()
    base = pd.read_csv(ROOT / "baseline_events.csv").set_index("event").sort_index()
    require(base.index.equals(x.index) and base.slice.equals(x.strict_online_stratum), "Baseline IDs")
    x["recency"] = base.most_recent
    replay = np.load(ROOT / "online_replay.npz")
    require(np.array_equal(events.index, replay["event"]), "Replay IDs")
    for run in RUNS:
        require(np.array_equal(np.isfinite(replay[run]), events.online), run)
        x[run] = replay[run][x.index]
    for model in "AC":
        x[model] = x[[model + str(i) for i in range(3)]].mean(axis=1)
    require((len(x), x.src.nunique()) == (15525, 1453), "Wrong population")
    return x


def summaries(x, group):
    for weight, frame in [("edit", x), ("editor", x.groupby("src").mean(numeric_only=True))]:
        diff = np.column_stack([frame.C-frame.A, frame.C-frame.recency, frame.A-frame.recency])
        ids = frame.src if weight == "edit" else frame.index
        low, high = paired_intervals(ids, diff, 10000)
        yield dict(group=group, weight=weight, edits=len(x), editors=x.src.nunique(),
                   repeat=frame.repeat.mean(), pages=frame.pages.mean(), **frame[MODELS].mean(),
                   **{key+suffix: value for key, point, lo, hi in
                      zip(["CA", "CR", "AR"], diff.mean(0), low, high)
                      for suffix, value in [("", point), ("_low", lo), ("_high", hi)]})


def standardize(x):
    # Preserve each editor's original 1/n weight inside each outcome, then
    # rescale the two outcome totals to match the pooled edit frequencies.
    w = 1 / x.groupby("src").src.transform("size")
    for repeat, part in x.groupby("repeat"):
        for weight, weights in [("edit", np.ones(len(part))), ("editor", w.loc[part.index])]:
            yield dict(repeat=repeat, weight=weight, edits=len(part), editors=part.src.nunique(),
                       mass=weights.sum() / (len(x) if weight == "edit" else x.src.nunique()),
                       **dict(zip(MODELS, np.average(part[MODELS], weights=weights, axis=0))))


def crossed(x, repetitions=10000):
    """Cross within-outcome weights with outcome shares in each editor resample."""
    # Shape: editors x weighting rules x outcomes x (mass and three score sums).
    ids, codes = np.unique(x.src, return_inverse=True)
    totals = np.zeros((len(ids), 2, 4))
    np.add.at(totals, (codes, x.repeat.to_numpy(int)), np.c_[np.ones(len(x)), x[MODELS]])
    sizes = totals[:, :, 0].sum(1)
    cube = np.stack([totals, totals / sizes[:, None, None]], axis=1)
    rng = np.random.default_rng(2026)
    batches = [cube.sum(0, keepdims=True)]
    for start in range(0, repetitions, 100):
        n = min(100, repetitions-start)
        picks = rng.integers(len(ids), size=(n, len(ids)))
        counts = np.bincount((picks + len(ids)*np.arange(n)[:, None]).ravel(),
                             minlength=n*len(ids)).reshape(n, -1)
        batches.append((counts @ cube.reshape(len(ids), -1)).reshape(n, 2, 2, 4))
    stats = np.concatenate(batches)
    mass = stats[..., :1]
    means = stats[..., 1:] / mass
    shares = mass / mass.sum(axis=2, keepdims=True)
    for i, within in enumerate(["edit", "editor"]):
        for j, mix in enumerate(["edit", "editor"]):
            scores = (means[:, i] * shares[:, j]).sum(1)
            row = dict(within=within, mix=mix, **dict(zip(MODELS, scores[0])))
            for label, a, b in [("CA", 2, 1), ("CR", 2, 0), ("AR", 1, 0)]:
                gap = scores[:, a] - scores[:, b]
                row[label] = gap[0]
                if repetitions:
                    row[label+"_low"], row[label+"_high"] = np.quantile(gap[1:], [.025, .975])
            yield row


def composition(x):
    mixed = np.load(ROOT / "mixed_events.npz")
    ids = mixed["k4_event"]
    expected = x.index[(x.online_count >= 4) & (x.nonhistorical_pool_size >= 4)]
    require(np.array_equal(ids, expected), "K=4 eligibility")
    sample = x.loc[ids].copy()
    for pct in PCTS:
        values = mixed[f"k4_familiar_{pct}"]
        require(values.shape == (17, len(ids)) and np.isfinite(values).all(), "Mixed ranks")
        sample["A"], sample["C"], sample["recency"] = (
            values[:3].mean(0), values[6:9].mean(0), values[14])
        yield from summaries(sample, pct)


def plot(frame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.axhline(0, color="#687589", lw=1)
    for name, color, shift in [("edit", "#005F73", -1.2), ("editor", "#AE421E", 1.2)]:
        d = frame[frame.weight == name]
        ax.errorbar(d.group + shift, d.CA, yerr=[d.CA-d.CA_low, d.CA_high-d.CA],
                    fmt="o-", color=color, capsize=4, label="Equal weight per " + name)
    ax.set(xticks=list(PCTS), xlabel="Familiar alternatives (%)", ylabel="MRR difference (C − A)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT / "composition.png", dpi=180)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = inputs()
    x["rate"] = x.groupby("src").repeat.transform("mean")
    sizes = x.groupby("src").size()
    for n in (1, 15, 73):
        print(n, sizes.nlargest(n).sum(), sizes.nlargest(n).min())
    groups = {"online": x, "both outcomes": x[x.rate.between(0, 1, inclusive="neither")], "complete": x[x.complete], "partial": x[~x.complete],
              "first": x[~x.repeat], "repeat": x[x.repeat]}
    for n in (1, 15, 73):
        groups[f"remove {n}"] = x[~x.src.isin(sizes.nlargest(n).index)]
    for col, bins in [("activity", [-1, 0, 9, 49, np.inf]), ("pages", [-1, 1, 4, 9, np.inf]),
                      ("rate", [-1, 0, .5, .9, 1]), ("loss", [-1, 0, np.inf])]:
        for label, part in x.groupby(pd.cut(x[col], bins), observed=True):
            groups[f"{col} {label}"] = part
    estimates = pd.DataFrame(row for key, d in groups.items() for row in summaries(d, key))
    np.testing.assert_array_equal(estimates[MODELS].iloc[:2].round(4).values,
                                  [[.8021, .7688, .7618], [.6499, .6812, .7048]])
    seeds = pd.DataFrame(row for i in range(3) for row in summaries(
        x.assign(A=x[f"A{i}"], C=x[f"C{i}"]), i))
    mix = pd.DataFrame(composition(x))
    for name, table in [("groups", estimates), ("seeds", seeds), ("composition", mix),
                        ("standardize", pd.DataFrame(standardize(x))),
                        ("crossed", pd.DataFrame(crossed(x)))]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8f")
    plot(mix)
    names = ["events.csv", "baseline_events.csv", "online_replay.npz", "mixed_events.npz",
             "inputs.csv", "replay_audit.csv"]
    (OUT / "sha256.txt").write_text("".join(f"{sha256_file(ROOT / f)}  {f}\n" for f in names))
    for f in names[-2:]:
        (OUT / f).write_bytes((ROOT / f).read_bytes())


if __name__ == "__main__":
    main()
