"""Phase 2 Wikipedia evaluation. Run from the repository root."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from scripts.study_analysis import load, require, sha256_file
from scripts.wiki_candidates import build, replay
from scripts.wiki_robustness import paired_intervals

DATA = Path("data").resolve()
CACHE = Path("reports/phase2")
OUT = Path("docs/dissertation/phase-2")
DRAWS = 20


def histories(u, v, t):
    """Emit features before revealing destinations at each timestamp."""
    require(np.all(np.diff(t) >= 0), "Unsorted stream")
    seen = defaultdict(set)
    counts, returns, last = defaultdict(int), defaultdict(int), {}
    global_returns = 0
    for now, batch in groupby(range(len(t)), t.__getitem__):
        ids = list(batch)
        base = (global_returns + 1) / (ids[0] + 2)
        for i in ids:
            editor = u[i]
            n = counts[editor]
            rate = returns[editor] / n if n else base
            yield (base, rate, np.log1p(n), np.log1p(len(seen[editor])),
                   np.log1p(now - last.get(editor, now)), int(n == 0), v[i] in seen[editor])
        for i in ids:
            hit = v[i] in seen[u[i]]
            returns[u[i]] += hit
            global_returns += hit
            counts[u[i]] += 1
            last[u[i]] = now
        for i in ids:
            seen[u[i]].add(v[i])


def weights(src):
    yield "edit", np.ones(len(src))
    yield "editor", 1 / pd.Series(src).groupby(src).transform("size").to_numpy()


def decision(info):
    stream = pd.read_pickle(DATA / "datasets/tgbl_wiki/ml_tgbl-wiki.pkl")
    u, v, t = (stream[key].to_numpy() for key in ("u", "i", "ts"))
    start = len(t) - len(info)
    for arr, col in zip((u, v, t), ("src", "dst", "timestamp")):
        require(np.array_equal(arr[start:], info[col]), col)
    features = np.array(list(histories(u, v, t)))
    x, y = features[:, :-1], features[:, -1]
    require(np.array_equal(y[start:], info.strict_online_stratum.eq("return")), "Label mismatch")
    train = 110232
    require(start == 133853 and t[train-1] < t[train] and t[start-1] < t[start], "Split mismatch")
    clf = LogisticRegression(max_iter=1000).fit(x[:train], y[:train])
    probs = {"train": np.full(len(info), y[:train].mean()), "global": x[start:, 0],
             "editor_rate": x[start:, 1], "logistic": clf.predict_proba(x[start:])[:, 1]}
    y = y[start:]
    metrics, bins, curve = [], [], []
    for unit, w in weights(info.src.to_numpy()):
        for name, p in probs.items():
            precision, recall, thresholds = precision_recall_curve(y, p, sample_weight=w)
            for target in (.25, .5, .75, .9, 1):
                k = np.flatnonzero(recall >= target)[-1]
                curve.append([unit, name, target, thresholds[k], precision[k], recall[k]])
            metrics.append([unit, name, np.average(y, weights=w), np.average(p, weights=w),
                            average_precision_score(y, p, sample_weight=w),
                            np.average((y-p)**2, weights=w)])
            for b in range(10):
                mask = np.minimum(9, (p*10).astype(int)) == b
                if mask.any():
                    bins.append([unit, name, b/10, mask.sum(), w[mask].sum()/w.sum(),
                                 np.average(p[mask], weights=w[mask]),
                                 np.average(y[mask], weights=w[mask])])
    warm = x[start:, 2] > 0
    for unit, w in weights(u[start:][warm]):
        for name, p in probs.items():
            metrics.append(["warm_"+unit, name, np.average(y[warm], weights=w),
                            np.average(p[warm], weights=w),
                            average_precision_score(y[warm], p[warm], sample_weight=w),
                            np.average((y[warm]-p[warm])**2, weights=w)])
    print("Prior history", warm.sum(), len(np.unique(u[start:][warm])))
    save("decision", metrics, "weight model prevalence mean_prediction AP Brier")
    save("calibration", bins, "weight model lower edits mass predicted observed")
    save("pr", curve, "weight model target_recall threshold precision recall")


def save(name, rows, columns):
    pd.DataFrame(rows, columns=columns.split()).to_csv(OUT / (name+".csv"), index=False,
                                                       float_format="%.7f")


def rank_metrics(penalties):
    rank = 1 + penalties.sum(axis=-1) / 2
    return np.stack([1/rank, rank <= 1, rank <= 3], axis=-1).mean(axis=-2)


def layout(pos, repeat, recent, rng):
    # The answer marker is kept only for evaluation. Shuffle all ten slots jointly.
    full = np.concatenate([np.full((*pos.shape[:2], 1), -1), pos], axis=-1)
    order = rng.random(full.shape).argsort(axis=-1)
    slots = np.take_along_axis(full, order, axis=-1)
    old = np.stack([np.isin(row, pool[pool >= 0]) for row, pool in zip(slots, recent)])
    old |= (slots == -1) & repeat[:, None, None]
    require((old.sum(-1) == 5).all(), "Count leak")
    return slots, old


def audit(slots, old, repeat):
    shuffled = old[:, :, 0]
    # A deliberately broken design adds the answer to five of each type.
    broken = (5 + repeat) > 5
    rows = []
    for name, guess in [("broken_count", broken[:, None]), ("fixed_count", old.sum(-1) > 5),
                        ("first_is_familiar", shuffled)]:
        tpr, tnr = guess[repeat].mean(), 1-guess[~repeat].mean()
        rows.append([name, tpr, tnr, (tpr+tnr)/2])
    save("shortcuts", rows, "rule sensitivity specificity balanced_accuracy")
    save("positions", [[int(r), k+1, (slots[repeat == r, :, k] == -1).mean()]
                       for r in (False, True) for k in range(10)], "repeat position answer_share")


def evaluate(name, ids, src, pos, penalty):
    # All methods see identical alternatives. Pairwise penalties are permutation invariant.
    matrices = []
    for runs in [(0, 1, 2), (6, 7, 8), (14,), (15,)]:
        matrices.append(np.mean([rank_metrics(penalty[i, ids[:, None, None], pos])
                                 for i in runs], axis=0))
    size = pos.shape[-1] + 1
    random = [np.mean(1/np.arange(1, size+1)), 1/size, 3/size]
    scores = np.stack(matrices, axis=1)
    for unit, w in weights(src):
        diff = scores[:, 1] - scores[:, 0]
        clusters = src
        if unit == "editor":
            frame = pd.DataFrame(diff).groupby(src).mean()
            clusters, diff = frame.index, frame.values
        lo, hi = paired_intervals(clusters, diff, 10000)
        means = np.average(scores, axis=0, weights=w)
        for j, metric in enumerate(["MRR", "Hits1", "Hits3"]):
            yield [name, unit, len(ids), len(np.unique(src)), metric, *means[:, j], random[j],
                   means[1, j]-means[0, j], lo[j], hi[j]]


def ranking(info, lists, penalty):
    repeat = info.strict_online_stratum.eq("return").to_numpy()
    recent = lists["recent"]
    new = lists["unfamiliar"]
    old_n = (recent >= 0).sum(1)
    new_n = lists["n_unfamiliar"]
    same = np.where(repeat, old_n, new_n) >= 4
    mixed = (old_n + repeat >= 5) & (new_n + ~repeat >= 5)
    require((same[mixed]).all(), "Mixed outside conditional support")
    # Uniform familiar draws avoid making recency the candidate generator.
    rng = np.random.default_rng(16)
    old = np.full((len(info), DRAWS, 5), -1, dtype=int)
    for i in np.flatnonzero(old_n >= 4):
        n = old_n[i]
        idx = rng.random((DRAWS, n)).argsort(axis=1)[:, :5]
        old[i, :, :idx.shape[1]] = recent[i, idx]
    own = np.where(repeat[:, None, None], old[:, :, :4], new[:, :, :4])
    other = np.where(repeat[:, None, None], new[:, :, :5], old)
    combined = np.concatenate([own, other], axis=2)
    slots, familiar = layout(combined[mixed], repeat[mixed], recent[mixed], np.random.default_rng(150))
    audit(slots, familiar, repeat[mixed])
    combined[mixed] = slots[slots != -1].reshape(-1, DRAWS, 9)
    rows, coverage = [], []
    for label, group in [("return", repeat), ("discovery", ~repeat), ("all", np.ones_like(repeat))]:
        for task, mask, positions in [("within", same, own), ("matched", mixed, own),
                                      ("combined", mixed, combined)]:
            ids = np.flatnonzero(group & mask)
            src = info.src.to_numpy()[ids]
            coverage.append([label, task, group.sum(), len(ids), info.src[group].nunique(),
                             len(np.unique(src))])
            if task != "combined" and label == "all":
                continue
            pos = positions[ids]
            require((pos >= 0).all() and (np.diff(np.sort(pos), axis=-1) > 0).all(),
                    "Invalid alternatives")
            rows.extend(evaluate(task+"_"+label, ids, src, pos, penalty))
    save("coverage", coverage, "outcome task possible_edits scored_edits possible_editors scored_editors")
    save("ranking", rows, "task weight edits editors metric A C recency popularity random CA low high")


def main():
    for path in (CACHE, OUT):
        path.mkdir(parents=True, exist_ok=True)
    info, scores, runs = load(DATA)
    decision(info)
    lists, baseline = build(DATA, info, np.arange(len(info)), CACHE)
    penalty, _ = replay(DATA, scores, lists, baseline, CACHE)
    ranking(info, lists, penalty)
    pd.DataFrame(runs).to_csv(OUT / "inputs.csv", index=False)
    print("Candidates SHA256", sha256_file(CACHE / "candidates.npz"))


if __name__ == "__main__":
    main()
