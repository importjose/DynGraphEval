"""Phase 3 strict-history baselines and separate pretest-labeled Reviews summaries."""
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.study_analysis import require, sha256_file
from scripts.wiki_robustness import paired_intervals

OUT = Path("docs/dissertation/phase-3")
DATA = Path("data")


def review_runs():
    root = DATA / "runs/tgbl-review"
    rows = []
    identities = set()
    for j, job in enumerate([5019596, 5019597, *range(5016127, 5016137)]):
        seed, idx = divmod(j, 4)
        model = "tgat_no_enc" if idx % 2 else "tgat"
        folder = root / model / f"seed{seed}" / str(job)
        manifest = json.loads((folder / "manifest.json").read_text())
        file = folder / "metrics.json"
        row = dict(cell="ABCD"[idx], seed=seed, job=job, manifest=manifest["status"])
        rows.append(row)
        if not file.exists():
            continue
        m = json.loads(file.read_text())
        policy = "historical" if idx >= 2 else "nonhistorical_random"
        require(manifest["status"] == "succeeded" and (folder / "status").read_text().strip() == "COMPLETE"
                and m["model"] == model and m["dataset"] == "tgbl-review"
                and int(m["job_id"]) == job and m["actual_seed"] == seed
                and m["training_negative_policy"] == policy, f"Mismatch {job}")
        identities.add((m["dataset_identity"]["processed_fingerprint"], m["training_mask_sha256"]))
        row.update(sha256=sha256_file(file), official=m["standard_mrr"],
                   matched=m["standard_mrr_matched_recency_eligibility"]["online"]["mrr"])
        for mode in ("online", "frozen"):
            block = m["recency_"+mode]
            row[mode] = block["mrr"]
            for label in ("explore", "return"):
                row[mode+"_"+label] = block[label]["mrr"]
                row[mode+"_"+label+"_n"] = block[label]["n"]
    require(len(identities) == 1, "Different streams or masks")
    return pd.DataFrame(rows)


def events(u, v, t, start):
    """Group before updating any counts. History stores last time, frequency and first time."""
    require(np.all(t[1:] >= t[:-1]), "Unsorted stream")
    history, pop = {}, Counter()
    for now, group in groupby(range(len(t)), t.__getitem__):
        ids = list(group)
        if ids[-1] >= start:
            blocked = {}
            for i in ids:
                blocked.setdefault(u[i], set()).add(v[i])
            for i in ids:
                if i < start:
                    continue
                user, target = u[i], v[i]
                h = history.get(user, {})
                last, freq, first = h.get(target, (-np.inf, 0, np.inf))
                better = [0, 0, 0]
                n = 0
                for alt in reversed(h):
                    if alt in blocked[user]:
                        continue
                    n += 1
                    for j, (a, b) in enumerate(zip((*h[alt][:2], pop[alt]), (last, freq, pop[target]))):
                        better[j] += 2 if a > b else int(a == b)
                    if n == 999:
                        break
                yield (user, bool(freq), first < t[start], n,
                       *(2/(2+p) if n else np.nan for p in better))
        for i in ids:
            h = history.setdefault(u[i], {})
            target = v[i]
            _, freq, first = h.pop(target, (now, 0, now))
            h[target] = now, freq+1, first
            pop[target] += 1


def summarize(name, u, v, t, start):
    frame = pd.DataFrame(events(u, v, t, start),
                         columns=["user", "repeat", "pretest", "n", "recent", "frequency", "popular"])
    for outcome, group in frame.groupby("repeat"):
        for band, keep in [("all", group.n > 0), ("4-9", group.n.between(4, 9))]:
            d = group[keep]
            scores = d[["recent", "frequency", "popular"]]
            for unit, values in [("event", scores), ("source", scores.groupby(d.user).mean())]:
                intervals = {}
                if outcome:
                    ids = d.user if unit == "event" else values.index
                    gaps = values.recent.to_numpy()[:, None] - values[["frequency", "popular"]].to_numpy()
                    lo, hi = paired_intervals(ids, gaps, 10000)
                    intervals = dict(RF_low=lo[0], RF_high=hi[0], RP_low=lo[1], RP_high=hi[1])
                yield dict(dataset=name, repeat=outcome, band=band, weight=unit,
                           possible=len(group), sources=group.user.nunique(), eligible=len(d),
                           eligible_sources=d.user.nunique(), relabeled=(d.repeat != d.pretest).sum(),
                           **values.mean(), **intervals)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    review_runs().to_csv(OUT / "reviews.csv", index=False)
    rows = []
    for ds in ("wiki", "review"):
        frame = pd.read_pickle(DATA / f"datasets/tgbl_{ds}/ml_tgbl-{ds}.pkl")
        u, v, t = (frame[k].to_numpy(dtype=np.int64) for k in ("u", "i", "ts"))
        start = np.searchsorted(t, np.quantile(t, .85), side="right")
        require(len(t)-start == {"wiki": 23621, "review": 728919}[ds], "Split mismatch")
        rows.extend(summarize(ds, u.tolist(), v.tolist(), t, start))
        if ds == "wiki":
            rows.extend(summarize("wiki_daily", u.tolist(), v.tolist(), t//86400, start))
    pd.DataFrame(rows).to_csv(OUT / "baselines.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
