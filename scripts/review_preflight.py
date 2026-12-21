"""Validate Amazon role separation and support for day-scale inactivity bins."""
import argparse
import json
from pathlib import Path

import numpy as np
from tgb.linkproppred.dataset import LinkPropPredDataset
from scripts.review_audit import audit
from src.TGB_TPNet.utils.review_roles import ReviewNegatives, product_offset
from src.TGB_TPNet.utils.tgb_paths import tgb_root


def inspect_negatives(ds, mode, mask, offset, products):
    s, d, t = (ds.full_data[k][mask] for k in ("sources", "destinations", "timestamps"))
    getattr(ds, f"load_{mode}_ns")()
    ns = ds.negative_sampler
    wrapper = ReviewNegatives(ns, offset, len(products)-1)
    keys = ns.eval_set[mode]
    n = missing = affected = 0
    for start in range(0, len(s), 4096):
        sl = slice(start, start+4096)
        raw = np.stack([keys[k] for k in zip(s[sl], d[sl], t[sl])])
        ids = raw.astype(np.int64)
        if not np.array_equal(raw, ids) or ids.min() < 0 or ids.max() >= len(products):
            raise ValueError("Invalid review alternative")
        if start == 0:
            shifted = wrapper.query_batch(s[:32], d[:32]+offset, t[:32], mode)
            np.testing.assert_array_equal(shifted, ids[:32]+offset)
        absent = ~products[ids]
        n += ids.size
        missing += int(absent.sum())
        affected += int(absent.any(axis=1).sum())
    del ns.eval_set[mode]
    return dict(events=len(s), alternatives=n, never_observed_as_product=missing,
                affected_queries=affected, per_query=n / len(s))


def report(summary, gaps):
    s = summary["support"]
    lines = ["# Amazon Reviews preflight", "",
             f"Separating users and products resolves {summary['overlap']:,} overlapping IDs. "
             f"The resulting graph has {summary['distinct_nodes']:,} observed nodes. "
             f"Add {summary['product_offset']:,} to product IDs after TGB loading.",
             "", "## Official alternatives", "",
             "The official lists are preserved in their original order. These IDs describe a custom "
             "bipartite graph representation. Standard results should be labelled accordingly.", ""]
    for mode in ("val", "test"):
        r = summary[mode]
        lines.append(f"- {mode} has {r['per_query']:g} alternatives per query. "
                     f"{r['never_observed_as_product']/r['alternatives']:.2%} of alternative slots "
                     f"have no observed product interaction. This affects {r['affected_queries']:,} "
                     f"of {r['events']:,} events.")
    lines += ["", "## First-time pairs by inactivity", "",
              "| Days | Retained training | Eligible validation | Eligible online test | Test users |",
              "|---|---:|---:|---:|---:|"]
    for label, row in zip(("1–6","7–29","30–89","90+","No history"), gaps.itertuples()):
        lines.append(f"| {label} | {row.train_first_time_retained:,} | {row.validation_eligible:,} | "
                     f"{row.online_first_time:,} | {row.sources:,} |")
    lines += ["", f"{s['shared_events']:,} of {s['online_explore_events']:,} eligible first-time "
              f"queries have one of {len(s['shared_counts'])} exact alternative counts supported by "
              "at least ten users in each band. Compare with Wikipedia at common day-scale boundaries.",
              "", "These are support counts only. No model performance has been measured."]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ds = LinkPropPredDataset(name="tgbl-review", root=tgb_root(args.datasets_dir), download=False)
    data = ds.full_data
    s, d, t = [data[k] for k in ("sources","destinations","timestamps")]
    offset = product_offset(s)
    users, items = np.unique(s), np.unique(d)
    products = np.zeros(d.max()+1, bool)
    products[items] = True
    summary = dict(overlap=len(np.intersect1d(users, items)), product_offset=offset,
                   distinct_nodes=len(users)+len(items), allocated_nodes=offset+len(products),
                   raw_self_loops=int((s == d).sum()))
    for mode, mask in (("val",ds.val_mask), ("test",ds.test_mask)):
        print("Checking official negatives", mode, flush=True)
        summary[mode] = inspect_negatives(ds, mode, mask, offset, products)
    stats, gaps, counts = audit(s, d+offset, t, (ds.train_mask,ds.val_mask,ds.test_mask),
                                progress=True, daily=True)
    summary["support"] = stats
    args.out.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(args.out/"daily_inactivity.csv", index=False)
    counts.to_csv(args.out/"daily_candidates.csv", index=False)
    (args.out/"preflight.json").write_text(json.dumps(summary, indent=2)+"\n")
    (args.out/"PREFLIGHT.md").write_text(report(summary, gaps))
    print(gaps.to_string(index=False))
    print("Saved to", args.out)


if __name__ == "__main__":
    main()
