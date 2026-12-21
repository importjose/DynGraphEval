"""Data-only replication audit. Count strict-prior pools without materializing negatives."""
import argparse
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from scripts.analyze_recency_inactivity import GAP_LABELS, gap_category, sha256_file
from src.TGB_TPNet.utils.tgb_paths import tgb_root

DAY_BANDS = ("under_1w", "1w_to_30d", "30d_to_90d", "90d_plus", "no_source_history")


def day_category(gap):
    if gap is None:
        return DAY_BANDS[-1]
    if gap <= 0:
        raise ValueError("History must be strictly earlier")
    return DAY_BANDS[sum(gap >= days * 86400 for days in (7, 30, 90))]


SPLITS = ("train", "validation", "test")


def audit(src, dst, times, masks, progress=False, daily=False):
    src, dst, times = map(np.asarray, (src, dst, times))
    if (times.ndim != 1 or not len(times) or src.shape != times.shape or dst.shape != times.shape
            or any(a.dtype.kind not in "iu" for a in (src, dst, times))
            or (times[1:] < times[:-1]).any()):
        raise ValueError("Expected aligned integer IDs and sorted integer timestamps")
    split = np.full(len(times), -1, dtype=np.int8)
    for i, mask in enumerate(masks):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != times.shape or not mask.any() or (split[mask] != -1).any():
            raise ValueError("Invalid split masks")
        split[mask] = i
    if (len(masks) != 3 or (split < 0).any() or (np.diff(split) < 0).any()
            or ((np.diff(split) != 0) & (np.diff(times) == 0)).any()):
        raise ValueError("Expected chronological splits with intact timestamp groups")
    boundaries = np.r_[0, np.flatnonzero(np.diff(times)) + 1, len(times)]
    first_test = int(times[np.flatnonzero(split == 2)[0]])
    bands = DAY_BANDS if daily else GAP_LABELS
    category = day_category if daily else gap_category
    gap_index = {name: i for i, name in enumerate(bands)}
    gap_codes = np.empty(len(times), np.int8)
    explore = np.empty(len(times), bool)
    historical = np.empty(len(times), np.int32)
    unfamiliar = np.empty(len(times), np.int32)
    frozen = np.zeros(len(times), np.int32)
    # Only one first timestamp per distinct pair. A source's history may
    # advance inside a timestamp once all its simultaneous targets are known.
    history, last, seen = defaultdict(dict), {}, set()
    frozen_sizes = {}
    for start, end in tqdm(zip(boundaries[:-1], boundaries[1:]), total=len(boundaries)-1,
                           disable=not progress, desc="Checking timestamp groups"):
        t = int(times[start])
        if t == first_test:
            frozen_sizes = {u: len(items) for u, items in history.items()}
        groups = defaultdict(list)
        for i, (u, d) in enumerate(zip(src[start:end].tolist(), dst[start:end].tolist()), int(start)):
            groups[u].append((i, d))
        for u, edits in groups.items():
            blocked = {d for _, d in edits}
            prior = history[u]
            h = len(prior) - sum(d in prior for d in blocked)
            other = len(seen) - sum(d in seen for d in blocked) - h
            gap = gap_index[category(t-last[u] if u in last else None)]
            fixed = (frozen_sizes.get(u, 0) - sum(prior.get(d, first_test) < first_test for d in blocked)
                     if t >= first_test else 0)
            for i, d in edits:
                explore[i] = d not in prior
                historical[i], unfamiliar[i], gap_codes[i], frozen[i] = h, other, gap, fixed
            for d in blocked:
                prior.setdefault(d, t)
            last[u] = t
        seen.update(dst[start:end].tolist())
    del history, seen, last, frozen_sizes

    eligible = (historical > 0) & (unfamiliar > 0)
    online = np.minimum(historical, 999)
    train, test = split == 0, split == 2
    primary = test & explore & (online > 0)
    steps = np.diff(times[boundaries[:-1]])
    summary = dict(events=len(times), sources=len(np.unique(src)), products=len(np.unique(dst)),
                   unique_timestamps=len(boundaries)-1, min_step_seconds=int(steps.min()),
                   timestamp_gcd_seconds=int(np.gcd.reduce(steps)), largest_timestamp_group=int(np.diff(boundaries).max()),
                   train_retained=int((train & eligible).sum()), train_eligible_sources=len(np.unique(src[train & eligible])),
                   train_explore_retained=int((train & eligible & explore).sum()),
                   online_explore_events=int(primary.sum()), online_explore_sources=len(np.unique(src[primary])),
                   frozen_explore_events=int((test & explore & (frozen > 0)).sum()))
    for idx, name in enumerate(SPLITS):
        ix = split == idx
        summary[name] = dict(events=int(ix.sum()), explore=int(explore[ix].sum()),
                             returns=int((~explore[ix]).sum()), no_history=int((gap_codes[ix] == gap_index["no_source_history"]).sum()),
                             online_eligible=int((online[ix] > 0).sum()),
                             max_timestamp_group=int(np.diff(boundaries)[ix[boundaries[:-1]]].max()))
    # Accumulate whole timestamp groups until the existing 200-event target.
    prefix = np.r_[0, np.cumsum(eligible[train])]
    ends = boundaries[1:][boundaries[1:] <= train.sum()]
    start = 0
    batches = []
    for end in ends:
        if end-start >= 200 or end == ends[-1]:
            batches.append((int(end-start), int(prefix[end]-prefix[start])))
            start = end
    summary["training_batches"] = dict(count=len(batches), largest=max(n for n, _ in batches),
                                        empty_loss=sum(k == 0 for _, k in batches))
    sizes = pd.DataFrame(dict(gap=gap_codes[primary], negatives=online[primary], source=src[primary]))
    counts = sizes.groupby(["gap", "negatives"]).source.agg(events="size", sources="nunique").reset_index()
    counts["gap"] = counts.gap.map(dict(enumerate(bands)))
    shared = counts.groupby("negatives").sources.agg(["size", "min"])
    supported = shared.index[(shared["size"] == 4) & (shared["min"] >= 10)]
    summary["shared_counts"] = supported.tolist()
    summary["shared_events"] = int(sizes.negatives.isin(supported).sum())
    gap_rows = []
    for j, label in enumerate(bands):
        ix = gap_codes == j
        sample = primary & ix
        gap_rows.append(dict(gap=label, train=int((train & ix).sum()),
                             train_retained=int((train & eligible & ix).sum()),
                             train_first_time_retained=int((train & eligible & explore & ix).sum()),
                             validation_first_time=int(((split == 1) & explore & ix).sum()),
                             validation_eligible=int(((split == 1) & explore & ix & (online > 0)).sum()),
                             test_first_time=int((test & explore & ix).sum()),
                             online_first_time=int(sample.sum()), sources=len(np.unique(src[sample])),
                             median_negatives=float(np.median(online[sample])) if sample.any() else None,
                             frozen_first_time=int((test & explore & ix & (frozen > 0)).sum())))
    return summary, pd.DataFrame(gap_rows), counts


def report(s, gaps):
    train, test = s["train"]["events"], s["test"]["events"]
    lines = ["# Amazon Reviews replication audit", "",
             f"Training retains {s['train_retained']:,} of {train:,} events ({s['train_retained']/train:.1%}). "
             f"{s['train_explore_retained']:,} retained events are first-time pairs.",
             f"Test contains {test:,} events, including {s['test']['explore']:,} first-time pairs. "
             f"Online Recency can score {s['online_explore_events']:,} of them across {s['online_explore_sources']:,} users.",
             "", "## First-time test events", "",
             "| Inactivity | Total | Online | Users | Median alternatives | Frozen |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in gaps.itertuples():
        med = "–" if pd.isna(r.median_negatives) else f"{r.median_negatives:g}"
        lines.append(f"| {r.gap} | {r.test_first_time:,} | {r.online_first_time:,} | {r.sources:,} | {med} | {r.frozen_first_time:,} |")
    lines += ["", "## Replication checks", "",
              f"- Minimum observed timestamp step is {s['min_step_seconds']:,} seconds, assuming Unix seconds. "
              f"The largest timestamp contains {s['largest_timestamp_group']:,} reviews.",
              f"- {len(s['shared_counts'])} exact negative counts have at least 10 users in all four inactivity bands "
              f"({s['shared_events']:,} first-time queries).",
              f"- Largest training batch is {s['training_batches']['largest']:,} events. "
              f"{s['training_batches']['empty_loss']} batches have no retained examples.",
              f"- Training has {train/110232:.1f}× the Wikipedia events. Testing has {test/23621:.1f}×. "
              "These ratios describe workload size only. Benchmark memory and runtime before full training."]
    if not s["shared_counts"]:
        lines.append("- The four-band candidate-size adjustment cannot be replicated as defined. "
                     "Choose coarser time bands using training and validation support before evaluating any model.")
    if s["min_step_seconds"] >= 86400:
        lines.append("- Sub-day inactivity cannot be resolved. Keep simultaneous reviews grouped.")
    if s["training_batches"]["empty_loss"]:
        lines.append("- Review empty training batches before launching any experiment.")
    if not s["online_explore_events"] or not s["train_retained"]:
        lines.append("- Insufficient events for the primary paired experiment.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from tgb.linkproppred.dataset import LinkPropPredDataset
    from tgb.utils.info import DATA_VERSION_DICT
    args.datasets_dir.mkdir(parents=True, exist_ok=True)
    print("Loading tgbl-review from TGB. The first run downloads and prepares the dataset.", flush=True)
    ds = LinkPropPredDataset(name="tgbl-review", root=tgb_root(args.datasets_dir))
    data = ds.full_data
    s, gaps, counts = audit(data["sources"], data["destinations"], data["timestamps"],
                            (ds.train_mask, ds.val_mask, ds.test_mask), progress=True)
    s.update(dataset="tgbl-review", dataset_version=DATA_VERSION_DICT["tgbl-review"],
             tgb_version=version("py-tgb"), edge_sha256=sha256_file(ds.meta_dict["fname"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(s, indent=2)+"\n")
    gaps.to_csv(args.out / "inactivity.csv", index=False)
    counts.to_csv(args.out / "candidate_counts.csv", index=False)
    text = report(s, gaps)
    (args.out / "REPORT.md").write_text(text)
    print(text, "Saved to", args.out)


if __name__ == "__main__":
    main()
