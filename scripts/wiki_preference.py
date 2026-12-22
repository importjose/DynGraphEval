"""Exploratory Wiki preference diagnostics on fixed saved test scores."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from evaluate.score_cache import ScoreCache
from scripts.study_analysis import locate, require
from scripts.wiki_candidates import cache_path, compare, history_rows, rr
from scripts.wiki_robustness import paired_intervals


def match(count, age, old, new, ratio):
    """Nearest global edit count and global time since last edit, with replacement."""
    features = np.log(np.stack([count, age], axis=1).astype(float))
    delta = features[old, None] - features[new]
    valid = np.abs(delta).max(axis=2) <= np.log(ratio) + 1e-10
    dist = np.where(valid, (delta**2).sum(axis=2), np.inf)
    return np.where(valid.any(axis=1), new[dist.argmin(axis=1)], -1)


def controls(data, a, idx):
    stream = pd.read_pickle(data / "datasets/tgbl_wiki/ml_tgbl-wiki.pkl")
    u, v, t = (stream[k].to_numpy(dtype=int) for k in ("u", "i", "ts"))
    start = len(t) - len(a["event"])
    for x, key in zip((u, v, t), ("src", "dst", "timestamp")):
        require(np.array_equal(x[start:], a[key]), "Wiki stream mismatch")
    last = np.full(v.max() + 1, -1)
    cursor = 0
    results = {r: [] for r in (1.25, 2.0)}
    for i, h, pop, _ in history_rows(u, v, t, start, set(idx)):
        now = t[start + i]
        while t[cursor] < now:
            last[v[cursor]] = t[cursor]
            cursor += 1
        pool = a["official"][i, : a["count"][i]]
        old = a["recent"][i, :4]
        valid = pop[pool] > 0
        recent = a["recent"][i]
        valid[recent[recent >= 0]] = False
        new = np.flatnonzero(valid)
        require(
            all(x in h for x in pool[old]) and not set(pool[new]).intersection(h),
            "Familiarity mismatch",
        )
        counts = pop[pool].clip(min=1)
        age = now - last[pool]
        for r in results:
            results[r].append(match(counts, age, old, new, r))
    return {r: np.stack(rows) for r, rows in results.items()}


def read_scores(data, a, idx, run):
    path = locate(data, run[0], int(run[1]))
    m = json.loads(path.read_text())
    cache = cache_path(path, m, data)
    with closing(
        sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        ident = json.loads(
            db.execute("SELECT identity FROM metadata WHERE id=1").fetchone()[0]
        )
        require(
            ident["weights"] == m["checkpoint_sha256"]
            and ident["device"] == "cpu"
            and ident.get("scoring_mode", "legacy") == "legacy"
            and ident["stream"] == a["stream"],
            "Cache mismatch",
        )
        values = np.full((len(idx), 1000), np.nan)
        for j, i in enumerate(idx):
            n = a["count"][i]
            key = ScoreCache.key(
                a["src"][i] + 1,
                a["dst"][i] + 1,
                a["timestamp"][i],
                a["official"][i, :n] + 1,
            )
            row = db.execute("SELECT scores FROM scores WHERE key=?", (key,)).fetchone()
            x = np.frombuffer(row[0], dtype="<f4")
            require(len(x) == n + 1 and np.isfinite(x).all(), "Invalid cache row")
            values[j, : n + 1] = x
    return values


def preference(gaps):
    return (gaps > 0).astype(float) + 0.5 * (gaps == 0)


def shifts(gaps, target, editors):
    # One additive offset per seed/fold to mimic C's overall preference, no MRR tuning.
    unique, ids = np.unique(editors, return_inverse=True)
    folds = (np.random.default_rng(2026).permutation(len(unique)) % 5)[ids]
    offsets = np.empty(len(ids))
    for fold in range(5):
        train = folds != fold
        offsets[~train] = np.quantile(gaps[train], 1 - target[train].mean())
    return offsets


def main(data, out):
    info = pd.read_csv(out / "events.csv")
    with np.load(out / "candidates.npz") as saved:
        a = {
            k: saved[k]
            for k in (
                "src",
                "dst",
                "timestamp",
                "event",
                "recent",
                "official",
                "count",
                "unfamiliar",
                "stream",
            )
        }
    mixed = np.load(out / "mixed_events.npz")
    idx = mixed["k4_event"]
    require(
        np.array_equal(a["event"], np.arange(len(info)))
        and np.array_equal(info.src, a["src"]),
        "Full Wiki results required",
    )
    q = info.iloc[idx]
    repeat = q.strict_online_stratum.to_numpy() == "return"
    matched = controls(data, a, idx)
    record = {}

    def add(name, model, x):
        record.setdefault(name, {}).setdefault(model, []).append(x)

    for seed in range(3):
        for model in ("C", "A"):
            vals = read_scores(data, a, idx, model + str(seed))
            pos, neg = vals[:, 0], vals[:, 1:]
            old = neg[np.arange(len(idx))[:, None], a["recent"][idx, :4]]
            new = neg[np.arange(len(idx))[:, None, None], a["unfamiliar"][idx, :, :4]]
            gaps = old[:, :, None] - new.reshape(len(idx), 1, -1)
            raw = preference(gaps).mean(axis=(1, 2))
            add("raw", model, raw)
            if model == "C":
                target = raw
            else:
                offset = shifts(gaps, target, q.src.to_numpy())
            for ratio, loc in matched.items():
                x = neg[np.arange(len(idx))[:, None], loc.clip(min=0)]
                mask = loc >= 0
                count = mask.sum(axis=1)
                add(
                    f"match_{ratio}",
                    model,
                    (preference(old - x) * mask).sum(axis=1)
                    / np.where(count, count, np.nan),
                )
                if model == "A":
                    adjusted = preference(old - x - offset[:, None])
                    add(
                        f"match_{ratio}",
                        "adjusted",
                        (adjusted * mask).sum(axis=1) / np.where(count, count, np.nan),
                    )
                add(
                    f"paired_raw_{ratio}",
                    model,
                    (preference(gaps).mean(axis=2) * mask).sum(axis=1)
                    / np.where(count, count, np.nan),
                )
            options = [(model, np.zeros(len(idx)))]
            if model == "A":
                options.append(("adjusted", offset))
                add(
                    "raw",
                    "adjusted",
                    preference(gaps - offset[:, None, None]).mean(axis=(1, 2)),
                )
            for label, offset in options:
                true = (pos - repeat * offset)[:, None, None]
                for h in range(5):
                    penalty = np.concatenate(
                        [
                            compare(true, (old - offset[:, None])[:, None, :h]).repeat(
                                new.shape[1], axis=1
                            ),
                            compare(true, new[:, :, : 4 - h]),
                        ],
                        axis=2,
                    )
                    mrr = rr(penalty).mean(axis=1)
                    if label == model:
                        np.testing.assert_allclose(
                            mrr,
                            mixed[f"k4_familiar_{25 * h}"][
                                seed + (6 if model == "C" else 0)
                            ],
                        )
                    if label == "adjusted" and h in (0, 4):
                        same = repeat if h == 4 else ~repeat
                        np.testing.assert_array_equal(
                            mrr[same], record[f"mrr_{h}_familiar"]["A"][seed][same]
                        )
                    add(f"mrr_{h}_familiar", label, mrr)
    rows = []
    for name, values in record.items():
        for group, keep in [
            ("first", ~repeat),
            ("repeat", repeat),
            ("all", np.ones_like(repeat)),
        ]:
            ok = keep & np.isfinite(values["A"][0])
            mean = {k: np.mean(v, axis=0)[ok] for k, v in values.items()}
            diff = mean["C"] - mean["A"]
            lo, hi = paired_intervals(
                q.src.to_numpy()[ok], diff[:, None], 10000
            ).ravel()
            rows.append(
                dict(
                    metric=name,
                    group=group,
                    n=ok.sum(),
                    editors=len(np.unique(q.src.to_numpy()[ok])),
                    **{k: v.mean() for k, v in mean.items()},
                    gap=diff.mean(),
                    low=lo,
                    high=hi,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(out / "preference.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("reports/wiki-robustness/full"))
    args = cli.parse_args()
    main(args.data.resolve(), args.out)
