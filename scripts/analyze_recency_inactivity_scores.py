"""Join Recency per-event evidence to strict inactivity/novelty annotations.

The script fails if model evidence differs in event identity, eligibility, or
candidate sets. Primary tables use Online Recency; Standard MRR is also reported
from the same event records.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GAPS = ("under_1h", "1h_to_1d", "1d_to_1w", "1w_plus", "no_source_history")
NOVELTY = ("explore", "return")
POLICIES = ("frozen", "online")


def load_annotations(path):
    records = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != "test":
                continue
            key = int(row["split_event_index"])
            if key in records:
                raise ValueError(f"duplicate test split_event_index {key}")
            records[key] = row
    if sorted(records) != list(range(len(records))):
        raise ValueError("test annotations are not contiguous split-local indices")
    return records


def load_model_evidence(path):
    records = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            policy = row["history_policy"]
            if policy not in POLICIES:
                raise ValueError(f"unknown history policy {policy}")
            key = (policy, int(row["event_index"]))
            if key in records:
                raise ValueError(f"duplicate evidence key {key}")
            records[key] = row
    return records


def validate_join(annotations, models):
    expected = {(p, i) for p in POLICIES for i in annotations}
    reference_name = next(iter(models))
    reference = models[reference_name]
    if set(reference) != expected:
        raise ValueError(f"{reference_name} evidence keys do not match annotations")

    for name, evidence in models.items():
        if set(evidence) != expected:
            raise ValueError(f"{name} evidence keys differ")
        for key in expected:
            row, ann = evidence[key], annotations[key[1]]
            identity = (int(row["src"]), int(row["dst"]), float(row["timestamp"]))
            expected_identity = (int(ann["src"]), int(ann["dst"]), float(ann["timestamp"]))
            if identity != expected_identity:
                raise ValueError(f"{name} identity mismatch at {key}: {identity} != {expected_identity}")
            ref = reference[key]
            for field in ("eligible", "exclusion_reason", "candidate_count", "candidate_sha256"):
                if row.get(field) != ref.get(field):
                    raise ValueError(f"{name} candidate protocol mismatch at {key}: {field}")
            if row.get("candidate_ids") != ref.get("candidate_ids"):
                raise ValueError(f"{name} candidate IDs mismatch at {key}")
    return reference_name


def quantiles(values):
    if not values:
        return {}
    return {
        label: float(value) for label, value in zip(
            ("min", "p25", "median", "p75", "max"),
            np.quantile(values, (0, .25, .5, .75, 1)),
        )
    }


def summarize(rows):
    eligible = [r for r in rows if r["eligible"]]
    result = {
        "n_total": len(rows),
        "n_eligible": len(eligible),
        "eligibility_fraction": len(eligible) / len(rows) if rows else None,
        "distinct_sources_total": len({r["src"] for r in rows}),
        "distinct_sources_eligible": len({r["src"] for r in eligible}),
        "exclusion_reasons": dict(sorted({
            reason: sum(r.get("exclusion_reason") == reason for r in rows)
            for reason in {r.get("exclusion_reason") for r in rows if r.get("exclusion_reason")}
        }.items())),
        "candidate_count_eligible": quantiles([r["candidate_count"] for r in eligible]),
    }
    if eligible:
        result["recency_mrr"] = float(np.mean([r["reciprocal_rank"] for r in eligible]))
        for k in (1, 3, 5, 10):
            result[f"hits_at_{k}"] = float(np.mean([r["rank"] <= k for r in eligible]))
    else:
        result.update({"recency_mrr": None, **{f"hits_at_{k}": None for k in (1, 3, 5, 10)}})
    standard = [r["standard_reciprocal_rank"] for r in rows if r.get("standard_reciprocal_rank") is not None]
    result["standard_n"] = len(standard)
    result["standard_mrr"] = float(np.mean(standard)) if standard else None
    return result


def analyze(annotations, models):
    validate_join(annotations, models)
    output = {"models": {}, "paired": {}}
    for name, evidence in models.items():
        output["models"][name] = {}
        for policy in POLICIES:
            cells = {}
            for gap in GAPS:
                for novelty in NOVELTY:
                    selected = []
                    for i, ann in annotations.items():
                        if ann["source_gap_category"] == gap and ann["strict_online_stratum"] == novelty:
                            row = dict(evidence[(policy, i)])
                            row["source_gap_category"] = gap
                            row["strict_online_stratum"] = novelty
                            selected.append(row)
                    cells[f"{gap}|{novelty}"] = summarize(selected)
            output["models"][name][policy] = {
                "overall": summarize([evidence[(policy, i)] for i in annotations]),
                "by_novelty": {
                    novelty: summarize([
                        evidence[(policy, i)] for i, ann in annotations.items()
                        if ann["strict_online_stratum"] == novelty
                    ]) for novelty in NOVELTY
                },
                "by_gap": {
                    gap: summarize([
                        evidence[(policy, i)] for i, ann in annotations.items()
                        if ann["source_gap_category"] == gap
                    ]) for gap in GAPS
                },
                "cells": cells,
            }

    names = list(models)
    if len(names) == 2:
        first, second = names
        for policy in POLICIES:
            cells = {}
            for gap in GAPS:
                for novelty in NOVELTY:
                    key = f"{gap}|{novelty}"
                    common = []
                    for i, ann in annotations.items():
                        if ann["source_gap_category"] != gap or ann["strict_online_stratum"] != novelty:
                            continue
                        a, b = models[first][(policy, i)], models[second][(policy, i)]
                        if a["eligible"] and b["eligible"]:
                            common.append((a, b))
                    cells[key] = {
                        "n_matched_eligible": len(common),
                        "mrr_first": float(np.mean([a["reciprocal_rank"] for a, _ in common])) if common else None,
                        "mrr_second": float(np.mean([b["reciprocal_rank"] for _, b in common])) if common else None,
                        "mrr_difference_first_minus_second": (
                            float(np.mean([a["reciprocal_rank"] - b["reciprocal_rank"] for a, b in common]))
                            if common else None
                        ),
                        "hits_at_1_difference_first_minus_second": (
                            float(np.mean([(a["rank"] <= 1) - (b["rank"] <= 1) for a, b in common]))
                            if common else None
                        ),
                    }
            output["paired"][policy] = {"first": first, "second": second, "cells": cells}
    return output


def write_csv(result, path):
    fields = [
        "policy", "gap", "novelty", "model", "n_total", "n_eligible",
        "eligibility_fraction", "recency_mrr", "hits_at_1", "hits_at_3",
        "hits_at_5", "hits_at_10", "standard_mrr", "distinct_sources_eligible",
        "candidate_count_median",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for model, policies in result["models"].items():
            for policy, section in policies.items():
                for key, metrics in section["cells"].items():
                    gap, novelty = key.split("|")
                    writer.writerow({
                        "policy": policy, "gap": gap, "novelty": novelty, "model": model,
                        **{k: metrics.get(k) for k in fields if k in metrics},
                        "candidate_count_median": metrics["candidate_count_eligible"].get("median"),
                    })


def write_markdown(result, path):
    lines = ["# Existing TGAT inactivity analysis", "", "Primary table: Online Recency on strict test-time novelty labels.", ""]
    names = list(result["models"])
    paired = result.get("paired", {}).get("online")
    if paired:
        lines += [
            f"Comparison: `{paired['first']}` minus `{paired['second']}`.", "",
            "| Source inactivity | Stratum | Eligible | " + " | ".join(names) + " | MRR difference | Hits@1 difference |",
            "|---|---:|---:|" + "---:|" * len(names) + "---:|---:|",
        ]
        for gap in GAPS:
            for novelty in NOVELTY:
                key = f"{gap}|{novelty}"
                p = paired["cells"][key]
                vals = [result["models"][n]["online"]["cells"][key]["recency_mrr"] for n in names]
                fmt = lambda x: "—" if x is None else f"{x:.4f}"
                lines.append(
                    f"| {gap} | {novelty} | {p['n_matched_eligible']} | "
                    + " | ".join(fmt(x) for x in vals)
                    + f" | {fmt(p['mrr_difference_first_minus_second'])} | {fmt(p['hits_at_1_difference_first_minus_second'])} |"
                )
    lines += ["", "## Interpretation constraints", "", "- Cells with no Recency candidate are excluded from Recency MRR but remain in Standard MRR.", "- Candidate sets and eligibility are verified identical across models.", "- This is exploratory seed-0 analysis on an already inspected test set.", "- Zero time output removes explicit encoder output, not every temporal signal.", ""]
    Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=metrics.per_event.jsonl; provide two")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    models = {}
    for item in args.model:
        if "=" not in item:
            parser.error("--model must be NAME=PATH")
        name, path = item.split("=", 1)
        if name in models:
            parser.error(f"duplicate model name {name}")
        models[name] = load_model_evidence(path)
    annotations = load_annotations(args.annotations)
    result = analyze(annotations, models)
    result["inputs"] = {"annotations": args.annotations, "models": {x.split("=", 1)[0]: x.split("=", 1)[1] for x in args.model}}

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_csv(result, out / "cells.csv")
    write_markdown(result, out / "REPORT.md")
    print(f"Saved {out / 'summary.json'}, {out / 'cells.csv'}, and {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
