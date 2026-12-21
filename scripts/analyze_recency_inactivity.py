"""Data-only audit for the Recency–Explore study.

Builds strict-past source-inactivity and pair-novelty annotations, measures the
shared training-loss mask where both historical and source-nonhistorical
negative pools exist, and quantifies expected risks in the legacy unrestricted
random sampler. No model or checkpoint is loaded.

Equal-timestamp events are annotated before any event in that timestamp group
is added to history.
"""

import argparse
import sys
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

SPLITS = ("train", "val", "test")
GAP_LABELS = ("under_1h", "1h_to_1d", "1d_to_1w", "1w_plus", "no_source_history")
POLICY_VERSION = 1


def gap_category(gap):
    if gap is None:
        return "no_source_history"
    if gap <= 0:
        raise ValueError(f"strict-past source gap must be positive, got {gap}")
    if gap < 3600:
        return "under_1h"
    if gap < 86400:
        return "1h_to_1d"
    if gap < 604800:
        return "1d_to_1w"
    return "1w_plus"


def timestamp_group_batches(times, target=200):
    """Return half-open batches matching canonical accumulate-through-target packing."""
    times = np.asarray(times)
    if target < 1:
        raise ValueError("target must be positive")
    if len(times) > 1 and np.any(times[:-1] > times[1:]):
        raise ValueError("times must be sorted")
    batches = []
    batch_start = group_start = count = 0
    while group_start < len(times):
        group_end = group_start + 1
        while group_end < len(times) and times[group_end] == times[group_start]:
            group_end += 1
        count += group_end - group_start
        if count >= target:
            batches.append((batch_start, group_end))
            batch_start, count = group_end, 0
        group_start = group_end
    if batch_start < len(times):
        batches.append((batch_start, len(times)))
    return batches


def _counter_tree():
    return defaultdict(Counter)


def annotate_stream(src, dst, times, splits, batch_target=200):
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    times = np.asarray(times, dtype=np.float64)
    splits = np.asarray(splits)
    n = len(times)
    if not (len(src) == len(dst) == len(splits) == n):
        raise ValueError("stream arrays must have equal length")
    if n and np.any(times[:-1] > times[1:]):
        raise ValueError("stream must be sorted by nondecreasing timestamp")
    if not np.all(np.isin(splits, SPLITS)):
        raise ValueError("invalid split labels")

    train_mask = splits == "train"
    legacy_universe = set(map(int, dst[train_mask]))
    if not legacy_universe:
        raise ValueError("training destination universe is empty")
    first_train_dst_time = {}
    for d, t in zip(dst[train_mask], times[train_mask]):
        first_train_dst_time.setdefault(int(d), float(t))

    legacy_first_times = np.sort(np.fromiter(first_train_dst_time.values(), dtype=np.float64))

    source_dsts = defaultdict(set)
    source_last_time = {}
    seen_pairs = set()
    seen_destinations = set()
    split_indices = Counter()
    rows = []
    summary = {
        "events": Counter(),
        "strict_novelty": _counter_tree(),
        "gap": _counter_tree(),
        "train_loss": Counter(),
        "train_loss_by_gap": _counter_tree(),
        "train_loss_by_novelty": _counter_tree(),
        "legacy_expected": Counter(),
    }

    start = 0
    while start < n:
        end = start + 1
        while end < n and times[end] == times[start]:
            end += 1
        t = float(times[start])
        current_positives = defaultdict(set)
        for k in range(start, end):
            current_positives[int(src[k])].add(int(dst[k]))

        for k in range(start, end):
            s, d, split = int(src[k]), int(dst[k]), str(splits[k])
            prior_dsts = source_dsts[s]
            forbidden = current_positives[s]
            hist_pool = (prior_dsts & seen_destinations) - forbidden
            new_pool = seen_destinations - prior_dsts - forbidden
            eligible = bool(hist_pool and new_pool)
            gap = None if s not in source_last_time else t - source_last_time[s]
            category = gap_category(gap)
            novelty = "return" if (s, d) in seen_pairs else "explore"
            split_index = split_indices[split]
            split_indices[split] += 1

            legacy_size = len(legacy_universe)
            current_in_legacy = len(forbidden & legacy_universe)
            historical_in_legacy = len((prior_dsts - forbidden) & legacy_universe)
            unavailable_in_legacy = legacy_size - int(
                np.searchsorted(legacy_first_times, t, side="left")
            )
            own_positive_collision = int(d in legacy_universe)

            row = {
                "global_event_index": k,
                "split_event_index": split_index,
                "split": split,
                "src": s,
                "dst": d,
                "timestamp": t,
                "same_timestamp_group_size": end - start,
                "source_gap_seconds": None if gap is None else float(gap),
                "source_gap_category": category,
                "strict_online_stratum": novelty,
                "source_prior_event_exists": s in source_last_time,
                "source_prior_unique_destinations": len(prior_dsts),
                "global_prior_destination_count": len(seen_destinations),
                "historical_pool_size": len(hist_pool),
                "nonhistorical_pool_size": len(new_pool),
                "both_pools_nonempty": eligible,
                "training_loss_eligible": bool(split == "train" and eligible),
                "legacy_full_train_destination_count": legacy_size,
                "legacy_positive_collision_probability": own_positive_collision / legacy_size,
                "legacy_any_same_time_positive_probability": current_in_legacy / legacy_size,
                "legacy_historical_noncurrent_probability": historical_in_legacy / legacy_size,
                "legacy_not_yet_observed_destination_probability": unavailable_in_legacy / legacy_size,
            }
            rows.append(row)
            summary["events"][split] += 1
            summary["strict_novelty"][split][novelty] += 1
            summary["gap"][split][category] += 1
            if split == "train":
                reason = "eligible" if eligible else (
                    "both_empty" if not hist_pool and not new_pool else
                    "historical_empty" if not hist_pool else "nonhistorical_empty")
                summary["train_loss"][reason] += 1
                summary["train_loss_by_gap"][category][reason] += 1
                summary["train_loss_by_novelty"][novelty][reason] += 1
                summary["legacy_expected"]["positive_collisions"] += own_positive_collision / legacy_size
                summary["legacy_expected"]["same_time_positive_draws"] += current_in_legacy / legacy_size
                summary["legacy_expected"]["historical_noncurrent_draws"] += historical_in_legacy / legacy_size
                summary["legacy_expected"]["not_yet_observed_draws"] += unavailable_in_legacy / legacy_size

        for k in range(start, end):
            s, d = int(src[k]), int(dst[k])
            source_dsts[s].add(d)
            source_last_time[s] = t
            seen_pairs.add((s, d))
            seen_destinations.add(d)
        start = end

    train_rows = [r for r in rows if r["split"] == "train"]
    zero_eligible_batches = 0
    batch_sizes = []
    for a, b in timestamp_group_batches([r["timestamp"] for r in train_rows], batch_target):
        count = sum(r["training_loss_eligible"] for r in train_rows[a:b])
        batch_sizes.append({"start": a, "end": b, "events": b - a, "eligible_events": count})
        zero_eligible_batches += count == 0

    def plain(value):
        if isinstance(value, Counter):
            return dict(value)
        if isinstance(value, defaultdict):
            return {k: plain(v) for k, v in value.items()}
        return value

    result = plain(summary)
    result["legacy_destination_universe_size"] = len(legacy_universe)
    result["canonical_train_batches"] = {
        "target_events": batch_target,
        "count": len(batch_sizes),
        "zero_eligible_count": zero_eligible_batches,
        "min_eligible": min((x["eligible_events"] for x in batch_sizes), default=0),
        "median_eligible": float(np.median([x["eligible_events"] for x in batch_sizes])) if batch_sizes else 0.0,
        "max_eligible": max((x["eligible_events"] for x in batch_sizes), default=0),
    }
    result["distinct_sources"] = {
        split: len({r["src"] for r in rows if r["split"] == split}) for split in SPLITS
    }
    eligible_train_rows = [r for r in train_rows if r["training_loss_eligible"]]
    result["train_eligible_distinct_sources"] = len({r["src"] for r in eligible_train_rows})

    def support(records):
        def quantiles(field):
            values = [r[field] for r in records]
            return {
                label: float(value) for label, value in zip(
                    ("min", "p25", "median", "p75", "max"),
                    np.quantile(values, (0, .25, .5, .75, 1)),
                )
            } if values else {}
        return {
            "events": len(records),
            "distinct_sources": len({r["src"] for r in records}),
            "historical_pool_size": quantiles("historical_pool_size"),
            "nonhistorical_pool_size": quantiles("nonhistorical_pool_size"),
        }

    result["eligible_train_support"] = {
        "by_gap": {
            label: support([r for r in eligible_train_rows if r["source_gap_category"] == label])
            for label in GAP_LABELS
        },
        "by_novelty": {
            label: support([r for r in eligible_train_rows if r["strict_online_stratum"] == label])
            for label in ("return", "explore")
        },
        "by_gap_and_novelty": {
            f"{gap}|{novelty}": support([
                r for r in eligible_train_rows
                if r["source_gap_category"] == gap and r["strict_online_stratum"] == novelty
            ])
            for gap in GAP_LABELS for novelty in ("return", "explore")
        },
    }
    return rows, result


def dataset_arrays(dataset):
    data = dataset.get_TemporalData()
    src = data.src.cpu().numpy()
    dst = data.dst.cpu().numpy()
    times = data.t.cpu().numpy().astype(np.float64)
    labels = np.full(len(times), "", dtype="<U5")
    total = np.zeros(len(times), dtype=np.int8)
    for split in SPLITS:
        mask = np.asarray(getattr(dataset, f"{split}_mask").cpu(), dtype=bool)
        if len(mask) != len(times):
            raise ValueError(f"{split} mask length mismatch")
        labels[mask] = split
        total += mask.astype(np.int8)
    if not np.all(total == 1):
        raise ValueError("every event must belong to exactly one split")
    return src, dst, times, labels


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="tgbl-wiki")
    parser.add_argument("--datasets-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-target", type=int, default=200)
    args = parser.parse_args()

    from src.TGB_TPNet.utils.tgb_paths import tgb_root
    from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

    dataset = PyGLinkPropPredDataset(name=args.dataset, root=tgb_root(args.datasets_dir))
    src, dst, times, splits = dataset_arrays(dataset)
    rows, summary = annotate_stream(src, dst, times, splits, args.batch_target)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    events_path = out / "event_annotations.jsonl"
    with events_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    summary.update({
        "schema_version": 1,
        "policy_version": POLICY_VERSION,
        "dataset": args.dataset,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "event_annotations": {
            "path": events_path.name,
            "count": len(rows),
            "sha256": sha256_file(events_path),
        },
        "definitions": {
            "history_cutoff": "strict timestamp less than query; timestamp group updated after annotation",
            "historical_pool": "globally strict-prior destinations previously visited by source, excluding all same-time positives",
            "nonhistorical_pool": "globally strict-prior destinations never visited by source, excluding all same-time positives",
            "loss_mask": "both pools nonempty; training split only; events remain in history",
            "legacy_expected_values": "sum of exact per-event probabilities under uniform draws from full training destination universe; categories may overlap",
        },
    })
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Saved {events_path} and {summary_path}")
    print(json.dumps({
        "events": summary["events"],
        "train_loss": summary["train_loss"],
        "canonical_train_batches": summary["canonical_train_batches"],
    }, indent=2))


if __name__ == "__main__":
    main()
