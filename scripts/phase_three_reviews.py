"""Amazon history-only return prediction and local evidence audit."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from scripts.phase_two import histories, weights
from scripts.phase_three import DATA, OUT, review_runs, require, sha256_file


def audit():
    records = []
    for row in review_runs().dropna(subset=["official"]).itertuples():
        folder, = (DATA / "runs/tgbl-review").glob(f"*/seed{row.seed}/{row.job}")
        meta = json.loads((folder / "manifest.json").read_text())["artifacts"]
        m = json.loads((folder / "metrics.json").read_text())
        require(row.sha256 == meta["metrics"]["sha256"], "Metrics mismatch")
        for name, key in [("checkpoint", "checkpoint_sha256"), ("per_event", None)]:
            item = meta[name]
            expected = m[key] if key else m["per_event_artifact"]["sha256"]
            require(expected == item["sha256"], f"{name} identity mismatch")
            path = folder / item["path"].split("/")[-1]
            if path.exists():
                require(sha256_file(path) == expected, "Local hash mismatch")
            records.append(dict(run=f"{row.cell}{row.seed}", job=row.job, file=path.name,
                                present=path.exists(), bytes=item.get("byte_size"),
                                records=item.get("n_records"), sha256=expected,
                                score_cache_reported="score_cache" in m))
    pd.DataFrame(records).to_csv(OUT / "artifacts.csv", index=False)


def threshold(y, p):
    """Use the highest validation cutoff maximizing event F1."""
    precision, recall, cut = precision_recall_curve(y, p)
    f = 2*precision*recall / np.maximum(precision+recall, 1e-15)
    return cut[np.flatnonzero(f[:-1] == f[:-1].max())[-1]]


def evaluate(users, warm, y, predictions, cuts, out=OUT):
    metrics, bins = [], []
    for cohort, mask in [("all", np.ones(len(y), bool)), ("prior", warm)]:
        target = y[mask]
        for unit, w in weights(users[mask]):
            for name, prediction in predictions.items():
                p = prediction[mask]
                flagged = p >= cuts[name]
                tp = w[flagged & target].sum()
                metrics.append(dict(cohort=cohort, weight=unit, method=name, events=len(p),
                                    sources=len(np.unique(users[mask])), repeats=target.sum(),
                                    prevalence=np.average(target, weights=w), predicted=np.average(p, weights=w),
                                    AP=average_precision_score(target, p, sample_weight=w),
                                    brier=np.average((target-p)**2, weights=w), cutoff=cuts[name],
                                    flags=flagged.sum(), found=(flagged & target).sum(),
                                    precision=tp/w[flagged].sum() if flagged.any() else np.nan,
                                    recall=tp/w[target].sum()))
                bounds = [0, .0001, .0005, .001, .002, .005, .01, .05, .1, .5, 1.01]
                for a, b in zip(bounds, bounds[1:]):
                    idx = (p >= a) & (p < b)
                    if idx.any():
                        bins.append(dict(cohort=cohort, weight=unit, method=name, lower=a,
                                         events=idx.sum(), repeats=target[idx].sum(),
                                         predicted=np.average(p[idx], weights=w[idx]),
                                         observed=np.average(target[idx], weights=w[idx])))
    for file, rows in [("decision", metrics), ("calibration", bins)]:
        pd.DataFrame(rows).to_csv(out / (file+".csv"), index=False, float_format="%.10g")


def uncertainty(users, y, predictions, repetitions=10000):
    """Same bootstrap multiplicities for event- and user-weighted Brier differences."""
    loss = (predictions["logistic"]-y)**2
    names = ["train", "global_rate", "user_rate"]
    diff = np.column_stack([loss-(predictions[k]-y)**2 for k in names])
    _, code = np.unique(users, return_inverse=True)
    sizes = np.bincount(code)
    n = len(sizes)
    total = np.column_stack([np.bincount(code, weights=d) for d in diff.T])
    summary = np.column_stack([sizes, total, total/sizes[:, None]])
    rng = np.random.default_rng(2026)
    stats = np.empty((repetitions, 7))
    for i in range(0, repetitions, 20):
        b = min(20, repetitions-i)
        choices = rng.integers(n, size=(b, n)) + n*np.arange(b)[:, None]
        counts = np.bincount(choices.ravel(), minlength=b*n).reshape(b, n)
        stats[i:i+b] = counts.astype(float) @ summary
    rows = []
    for unit, draws, estimate in [
            ("edit", stats[:, 1:4]/stats[:, :1], diff.mean(0)),
            ("editor", stats[:, 4:]/n, summary[:, 4:].mean(0))]:
        for j, name in enumerate(names):
            low, high = np.quantile(draws[:, j], [.025, .975])
            rows.append(dict(weight=unit, baseline=name, brier_difference=estimate[j],
                             low=low, high=high))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    audit()
    stream = pd.read_pickle(DATA / "datasets/tgbl_review/ml_tgbl-review.pkl")
    u, v, t = (stream[k].to_numpy(dtype=np.int64) for k in ("u", "i", "ts"))
    train, test = np.searchsorted(t, np.quantile(t, [.70, .85]), side="right")
    require((train, test, len(t)) == (3413837, 4144621, 4873540), "Split changed")
    rows = np.empty((len(t), 7))
    for i, row in enumerate(histories(u, v, t)):
        rows[i] = row
    x, y = rows[:, :-1], rows[:, -1].astype(bool)
    require([s.sum() for s in (y[:train], y[train:test], y[test:])] == [6680, 1256, 1215],
            "Repeat count mismatch")
    model = LogisticRegression(max_iter=1000).fit(x[:train], y[:train])
    require(model.n_iter_.max() < 1000, "Fit failed")
    preds = dict(train=np.full(len(t)-train, y[:train].mean()), global_rate=x[train:, 0],
                 user_rate=x[train:, 1], logistic=model.predict_proba(x[train:])[:, 1])
    n = test-train
    cuts = {k: threshold(y[train:test], p[:n]) for k, p in preds.items()}
    scores = {k: p[n:] for k, p in preds.items()}
    evaluate(u[test:], x[test:, 2] > 0, y[test:], scores, cuts)
    # Post-hoc review sensitivity. Keep fitted predictions and threshold fixed.
    first = stream.groupby(["u", "i"], sort=False).ts.transform("min").to_numpy()
    require(np.array_equal(first < t, y), "First-occurrence labels disagree")
    unique = ~stream.iloc[test:].duplicated(["u", "i", "ts"]).to_numpy()
    flagged = scores["logistic"] >= cuts["logistic"]
    checks = []
    for label, mask in [("all", np.ones(len(unique), bool)), ("one_per_pair_day", unique)]:
        target = y[test:][mask]
        pred = scores["logistic"][mask]
        hit = flagged[mask] & target
        checks.append(dict(cohort=label, events=mask.sum(), repeats=target.sum(),
                           formed_in_test=(target & (first[test:][mask] >= t[test])).sum(),
                           flagged=flagged[mask].sum(), hits=hit.sum(),
                           users_found=len(np.unique(u[test:][mask][hit])),
                           AP=average_precision_score(target, pred),
                           brier_gap=np.mean((target-pred)**2-(target-scores["train"][mask])**2)))
    pd.DataFrame(checks).to_csv(OUT / "review_check.csv", index=False)
    uncertainty(u[test:], y[test:], scores).to_csv(OUT / "decision_intervals.csv", index=False)


if __name__ == "__main__":
    main()
