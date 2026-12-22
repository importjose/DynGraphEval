"""Paired Wiki robustness experiments. All input checkpoints and SQLite stores are read-only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.study_analysis import contrasts, load, require, sha256_file
from scripts.wiki_candidates import (BASELINES, DRAW_SEEDS, KS, MIX_K, build,
                                     evaluate_lists, replay, rr)

BOOT_SEED = 2026
BASE = (*BASELINES, "random")
RUNS = [f"{m}{i}" for m in "ABCD" for i in range(3)]


def paired_intervals(editors, values, repetitions):
    """Editor clusters with replacement. Keep every event of each sampled editor."""
    _, ids = np.unique(editors, return_inverse=True)
    n = int(ids.max()) + 1
    if n < 2:
        return np.full((2, values.shape[1]), np.nan)
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, ids, values)
    sizes = np.bincount(ids)
    rng = np.random.default_rng(BOOT_SEED)
    result = np.empty((repetitions, values.shape[1]))
    for i in range(0, repetitions, 100):
        # Only editor multiplicities are needed. One draw covers every paired contrast.
        size = min(100, repetitions-i)
        sample = rng.integers(n, size=(size, n)) + n*np.arange(size)[:, None]
        weights = np.bincount(sample.ravel(), minlength=n*size).reshape(size, n).astype(float)
        result[i:i+size] = (weights @ totals) / (weights @ sizes)[:, None]
    return np.quantile(result, [.025, .975], axis=0)


def summarize(info, rows, methods, family, k, cohort, pairs, repetitions):
    """methods maps names to (12 model and optional 5 baseline rows, events)."""
    results = []
    for label in ("explore", "return", "all"):
        mask = np.ones(len(rows), bool) if label == "all" else (
            info.strict_online_stratum.to_numpy()[rows] == label)
        if not mask.any():
            continue
        editors = info.src.to_numpy()[rows[mask]]
        estimates, effects = {}, {}
        for name, matrix in methods.items():
            require(matrix.shape[1] == len(rows) and np.isfinite(matrix).all(), "Unpaired event matrix")
            cells = matrix[:12, mask].reshape(4, 3, -1)
            effects[name] = contrasts(cells)
            for cell, x in zip("ABCD", cells):
                estimates[name, cell] = x
            for metric, x in effects[name].items():
                estimates[name, metric] = x
            for metric, x in zip(BASE, matrix[12:, mask]):
                estimates[name, metric] = x[None, :]
            if len(matrix) > 12:
                for cell in (0, 2):
                    estimates[name, "ABCD"[cell]+"-unseen_first"] = cells[cell] - matrix[12, mask]
        for left, right in pairs:
            for key in ("C-A", "interaction"):
                estimates[f"{left} minus {right}", key] = effects[left][key] - effects[right][key]
        # Average the same three fitted seeds, then bootstrap their paired event effects.
        keys = [key for key in estimates if key[1] not in (*"ABCD", *BASE)]
        intervals = paired_intervals(editors, np.column_stack([estimates[key].mean(0) for key in keys]),
                                     repetitions)
        by_key = dict(zip(keys, intervals.T))
        for key, array in estimates.items():
            method, metric = key
            means = array.mean(1)
            low, high = by_key.get(key, (np.nan, np.nan))
            primary = (label == "explore" and cohort == "eligible" and (
                (family == "original" and method == "online minus standard" and metric == "interaction")
                or (family == "mixed" and k == 4 and method == "familiar_50" and metric == "C-A")
                or (family == "equal" and k == 4 and method == "recent minus sampled_standard"
                    and metric == "C-A")))
            results.append(dict(family=family, cohort=cohort, k=k, slice=label, method=method,
                                metric=metric, events=len(editors), editors=len(np.unique(editors)),
                                mean=means.mean(), low=low, high=high, primary=primary,
                                **({f"seed{i}": v for i, v in enumerate(means)} if len(means) == 3 else {})))
    return results


def original(info, scores, repetitions, out):
    rows = []
    for mode in ("online", "frozen"):
        idx = np.flatnonzero(info[mode].to_numpy())
        matrices = {name: scores[name][:, :, idx].reshape(12, -1) for name in ("standard", mode)}
        rows += summarize(info, idx, matrices, "original", 0, "eligible" if mode == "online"
                          else "frozen_eligible", [(mode, "standard")], repetitions)
    pd.DataFrame(rows).to_csv(out / "statistics.csv", index=False)


def subsets(family, lists, idx, k):
    recent = lists["recent"][idx, :k]
    if family == "equal":
        yield "sampled_standard", lists["standard"][idx, :, :k]
        yield "prior_standard", lists["prior_standard"][idx, :, :k]
        yield "recent", recent[:, None, :]
    else:
        for pct in (0, 25, 50, 75, 100):
            h = k*pct//100
            new = lists["unfamiliar"][idx, :, :k-h]
            old = np.broadcast_to(recent[:, None, :h], (*new.shape[:2], h))
            yield f"familiar_{pct}", np.concatenate([old, new], axis=2)


def controlled(info, lists, penalty, family, reps, out):
    sizes = KS if family == "equal" else MIX_K
    capacity = (lists["recent"] >= 0).sum(axis=1)
    if family == "mixed":
        capacity = np.minimum(capacity, lists["n_unfamiliar"])
    summary, coverage = [], []
    archive = {}
    for k in tqdm(sizes, desc=family+" lists"):
        idx = np.flatnonzero(capacity >= k)
        coverage.append(dict(k=k, events=len(idx), editors=info.src.iloc[idx].nunique()))
        if not len(idx):
            continue
        matrices = {method: evaluate_lists(penalty, idx, pos)
                    for method, pos in subsets(family, lists, idx, k)}
        archive[f"k{k}_event"] = lists["event"][idx]
        for method, matrix in matrices.items():
            archive[f"k{k}_{method}"] = matrix
        pairs = ([("recent", "sampled_standard"), ("recent", "prior_standard")] if family == "equal" else
                 [(name, "familiar_0") for name in matrices if name != "familiar_0"])
        for cohort, keep in (("eligible", np.ones(len(idx), bool)),
                             ("common", capacity[idx] >= max(sizes))):
            if keep.any():
                summary += summarize(info, idx[keep], {m: v[:, keep] for m, v in matrices.items()},
                                     family, k, cohort, pairs, reps)
    pd.DataFrame(coverage).to_csv(out / f"{family}_coverage.csv", index=False)
    require(summary, f"No supported {family} candidate lists")
    pd.DataFrame(summary).to_csv(out / f"{family}.csv", index=False)
    np.savez_compressed(out / f"{family}_events.npz", **archive)


def check_replay(info, scores, replayed, baseline, lists, out):
    valid = info.online.to_numpy()
    ref = scores["online"][:, :, valid]
    actual = replayed[:, :, valid]
    require(np.isfinite(actual).all(), "Missing reconstructed history scores")
    table = []
    for j, run in enumerate(RUNS):
        delta = (actual-ref).reshape(12, -1)[j]
        table.append(dict(run=run, events=len(delta), changed=int((delta != 0).sum()),
                          mean_rr_change=delta.mean(), max_abs_change=np.abs(delta).max()))
    pd.DataFrame(table).to_csv(out / "replay_audit.csv", index=False)
    # Evaluate the five baselines on original online lists, including repeat edits.
    positions = lists["recent"][valid]
    values = [rr(np.take_along_axis(v[valid], positions, axis=1) * (positions >= 0)) for v in baseline]
    harmonic = np.cumsum(1 / np.arange(1, 1001))
    n = (positions >= 0).sum(1)
    values.append(harmonic[n]/(n+1))
    frame = pd.DataFrame(dict(zip(BASE, values)))
    frame["event"] = lists["event"][valid]
    frame["slice"] = info.strict_online_stratum.to_numpy()[valid]
    require((frame.loc[frame.slice == "explore", "unseen_first"] == 1).all(), "Novelty mismatch")
    frame.to_csv(out / "baseline_events.csv", index=False)
    frame.groupby("slice")[list(BASE)].mean().to_csv(out / "baselines.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("statistics", "candidates", "equal", "mixed", "all", "smoke"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    smoke = args.stage == "smoke"
    reps = 100 if smoke else 10000
    out = args.out.resolve() / ("smoke" if smoke else "full")
    out.mkdir(exist_ok=True, parents=True)
    data = args.data.resolve()
    print("Checking all 12 saved Wiki runs", flush=True)
    info, scores, runs = load(data)
    selected = np.arange(len(info))
    if smoke:
        chosen = info.groupby("strict_online_stratum").online_count.nlargest(5).index.get_level_values(1)
        selected = np.unique(np.r_[chosen, np.linspace(0, len(info)-1, 90, dtype=int)])
        info = info.iloc[selected].reset_index(drop=True)
        scores = {k: v[:, :, selected] for k, v in scores.items()}
    pd.DataFrame(runs).to_csv(out / "inputs.csv", index=False)
    info.assign(event=selected).to_csv(out / "events.csv", index=False)
    meta = dict(smoke=smoke, repetitions=reps, bootstrap_seed=BOOT_SEED,
                draws=DRAW_SEEDS, rows=RUNS+list(BASE), sizes=KS, mix_sizes=MIX_K,
                script_hashes={p.name: sha256_file(p) for p in Path(__file__).parent.glob("wiki_*.py")})
    (out / "settings.json").write_text(json.dumps(meta, indent=2))
    full = args.stage in ("all", "smoke")
    if full or args.stage == "statistics":
        print(f"Paired original-protocol analysis · {reps:,} editor resamples", flush=True)
        original(info, scores, reps, out)
    if args.stage != "statistics":
        lists, baseline = build(data, info, selected, out)
        penalty, replayed = replay(data, scores, lists, baseline, out)
        check_replay(info, scores, replayed, baseline, lists, out)
        for family in ("equal", "mixed"):
            if full or args.stage == family:
                controlled(info, lists, penalty, family, reps, out)
    if full:
        from scripts.wiki_robustness_report import report
        report(out)
    print(f"Completed {args.stage} · {out}", flush=True)


if __name__ == "__main__":
    main()
